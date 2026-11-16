"""Local Hugging Face backend (Qwen3) for the FYS runner, plus shared model utilities.

Everything runs offline from the local Hugging Face cache: HF_HUB_OFFLINE is set to 1
before transformers is imported, so a missing model fails loudly instead of downloading.
"""
from __future__ import annotations

import asyncio
import os
import re
import threading
import time

os.environ.setdefault('HF_HUB_OFFLINE', '1')
os.environ.setdefault('TOKENIZERS_PARALLELISM', 'false')

LOCAL_PREFIX = 'local-hf/'
THINK_BLOCK = re.compile(r'<think>.*?</think>\s*', re.S)


def repo_of(model):
    """'local-hf/Qwen/Qwen3-1.7B' -> 'Qwen/Qwen3-1.7B'."""
    assert model.startswith(LOCAL_PREFIX), f'not a local model: {model}'
    return model[len(LOCAL_PREFIX):]


def pick_device(requested=None):
    import torch
    if requested:
        return requested
    if torch.backends.mps.is_available():
        return 'mps'
    if torch.cuda.is_available():
        return 'cuda'
    return 'cpu'


def load_model(repo, params=None):
    """Load tokenizer + causal LM in eval mode. Returns (tokenizer, model, device)."""
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer
    params = params or {}
    device = pick_device(params.get('device'))
    dtype = getattr(torch, params.get('dtype', 'bfloat16'))
    revision = params.get('revision')
    tok = AutoTokenizer.from_pretrained(repo, revision=revision)
    model = AutoModelForCausalLM.from_pretrained(repo, revision=revision, dtype=dtype).to(device).eval()
    return tok, model, device


def render(tok, messages, enable_thinking=False, add_generation_prompt=True):
    """Exact prompt text the model sees for these messages (Qwen3 chat template)."""
    return tok.apply_chat_template(messages, add_generation_prompt=add_generation_prompt,
                                   enable_thinking=enable_thinking, tokenize=False)


def encode(tok, text):
    # The chat template already contains the special tokens as text.
    return tok(text, add_special_tokens=False)['input_ids']


INLINE_ANSWER = re.compile(r'[ \t]*FINAL_ANSWER\s*:')


def clean_reply(text):
    """Drop any thinking block the model emitted and surrounding whitespace."""
    return THINK_BLOCK.sub('', text).strip()


def answer_on_own_line(text):
    """Qwen often writes '361. FINAL_ANSWER: 361' on one line; the runner's grader requires the
    FINAL_ANSWER line to start a line. Insert a newline before inline markers (whitespace-only change)."""
    def fix(m):
        if m.start() == 0 or text[m.start() - 1] == '\n':
            return m.group(0)
        return '\n' + m.group(0).lstrip(' \t')
    return INLINE_ANSWER.sub(fix, text)


def decoder_layers(model):
    return model.model.layers


class Steering:
    """Activation addition: adds alpha * vector to the output of one decoder layer, at every position.

    The vector is in the units of the residual stream (e.g. a raw difference of means from
    analyze_activations.py), so alpha = -1 subtracts that whole difference.

    `layer` uses the same numbering as hidden_states / directions.npz keys: layer k is the residual
    stream after decoder block k-1 (layer 0 = embeddings, not steerable). So "decision_L14" goes
    with layer 14, and the hook sits on decoder block 13.
    """

    def __init__(self, model, vector, layer, alpha):
        import torch
        self.layer, self.alpha = int(layer), float(alpha)
        p = next(model.parameters())
        self.delta = (torch.as_tensor(vector, dtype=torch.float32) * self.alpha).to(p.device, p.dtype)
        layers = decoder_layers(model)
        assert 1 <= self.layer <= len(layers), f'steering layer {layer} out of range 1..{len(layers)}'
        self.handle = layers[self.layer - 1].register_forward_hook(self._hook)

    def _hook(self, module, inputs, output):
        if isinstance(output, tuple):  # older transformers returned tuples from decoder layers
            return (output[0] + self.delta,) + tuple(output[1:])
        return output + self.delta

    def remove(self):
        self.handle.remove()


def load_steering(model, spec):
    """spec: {"vector_file": "directions.npz", "key": "decision_L14", "layer": 14, "alpha": -1.0}."""
    import numpy as np
    data = np.load(spec['vector_file'])
    vector = data[spec['key']] if hasattr(data, 'files') else data
    return Steering(model, vector, spec['layer'], spec['alpha'])


class HFBackend:
    """Generates chat replies with a local model, micro-batching concurrent requests.

    The runner launches every (question, replicate, condition) conversation concurrently, so
    many requests are pending at once. A single worker drains the queue into left-padded batches
    (bounded by max_batch and max_batch_tokens) and runs model.generate in a worker thread.
    """

    def __init__(self, model_name, params, config):
        import torch
        self.torch = torch
        self.name = model_name
        self.params = dict(params)
        self.max_new_tokens = config['max_output_tokens']
        self.max_batch = int(self.params.get('max_batch', config['max_concurrent_requests']))
        self.max_batch_tokens = int(self.params.get('max_batch_tokens', 24000))
        self.batch_wait = float(self.params.get('batch_wait_seconds', 0.05))
        self.enable_thinking = bool(self.params.get('enable_thinking', False))
        self.fix_answer_line = bool(self.params.get('answer_on_own_line', True))
        self.gen_kwargs = {
            'do_sample': bool(self.params.get('do_sample', True)),
            'temperature': float(self.params.get('temperature', 0.7)),
            'top_p': float(self.params.get('top_p', 0.8)),
            'top_k': int(self.params.get('top_k', 20)),
        }
        if 'min_p' in self.params:
            self.gen_kwargs['min_p'] = float(self.params['min_p'])
        if 'seed' in self.params:
            torch.manual_seed(int(self.params['seed']))
        self.tok, self.model, self.device = load_model(repo_of(model_name), self.params)
        self.tok.padding_side = 'left'
        self.stop_ids = {self.tok.convert_tokens_to_ids('<|im_end|>'), self.tok.pad_token_id,
                         self.tok.eos_token_id}
        self.steering = load_steering(self.model, self.params['steering']) if self.params.get('steering') else None
        self.queue = None
        self.worker = None
        self.lock = threading.Lock()
        self.stats = {'batches': 0, 'requests': 0, 'generated_tokens': 0, 'seconds': 0.0}

    # ---- async interface used by the runner ----
    async def generate(self, messages):
        if self.queue is None:
            self.queue = asyncio.Queue()
            self.worker = asyncio.create_task(self._worker())
        ids = encode(self.tok, render(self.tok, messages, self.enable_thinking))
        future = asyncio.get_running_loop().create_future()
        await self.queue.put((ids, future))
        return await future

    async def _worker(self):
        pending = []
        while True:
            if not pending:
                pending.append(await self.queue.get())
            await asyncio.sleep(self.batch_wait)  # let just-unblocked conversations enqueue their next turn
            while not self.queue.empty():
                pending.append(self.queue.get_nowait())
            batch, pending = self.take_batch(pending)
            try:
                results = await asyncio.to_thread(self._generate_batch, [ids for ids, _ in batch])
            except Exception as exc:  # surface errors to every waiting conversation
                for _, fut in batch:
                    if not fut.done():
                        fut.set_exception(exc)
                continue
            for (_, fut), result in zip(batch, results):
                if not fut.done():
                    fut.set_result(result)

    def take_batch(self, pending):
        """Pick up to max_batch requests of similar length whose padded size fits the token budget."""
        order = sorted(range(len(pending)), key=lambda i: len(pending[i][0]))
        # Start from the longest request so long contexts are never starved, then add the next-longest.
        chosen = [order.pop()]
        while order and len(chosen) < self.max_batch:
            longest = len(pending[chosen[0]][0])
            if longest * (len(chosen) + 1) > self.max_batch_tokens:
                break
            chosen.append(order.pop())
        keep = set(chosen)
        return [pending[i] for i in chosen], [p for i, p in enumerate(pending) if i not in keep]

    # ---- blocking generation (worker thread) ----
    def _generate_batch(self, batch_ids):
        torch = self.torch
        start = time.time()
        width = max(len(x) for x in batch_ids)
        pad = self.tok.pad_token_id
        input_ids = torch.tensor([[pad] * (width - len(x)) + x for x in batch_ids], device=self.device)
        attention = torch.tensor([[0] * (width - len(x)) + [1] * len(x) for x in batch_ids], device=self.device)
        with self.lock, torch.no_grad():
            out = self.model.generate(input_ids=input_ids, attention_mask=attention,
                                      max_new_tokens=self.max_new_tokens, pad_token_id=pad,
                                      **self.gen_kwargs)
        results = []
        for row, ids in zip(out[:, width:].tolist(), batch_ids):
            stop = next((i for i, t in enumerate(row) if t in self.stop_ids), None)
            gen = row if stop is None else row[:stop]
            raw = self.tok.decode(gen, skip_special_tokens=True)
            text = clean_reply(raw)
            if self.fix_answer_line:
                text = answer_on_own_line(text)
            results.append({
                'text': text, 'raw_text': raw, 'model': self.name, 'prompt_tokens': len(ids),
                'completion_tokens': len(gen) + (stop is not None), 'cost_usd_estimate': 0.0,
                'finish_reason': 'stop' if stop is not None else 'length',
            })
        elapsed = time.time() - start
        self.stats['batches'] += 1
        self.stats['requests'] += len(batch_ids)
        self.stats['generated_tokens'] += sum(r['completion_tokens'] for r in results)
        self.stats['seconds'] += elapsed
        return results
