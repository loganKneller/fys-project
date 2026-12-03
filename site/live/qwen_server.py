#!/usr/bin/env python3
"""Serve the site and let it talk to Qwen3-1.7B running on this laptop.

    cd fys-llm-runner
    .venv-qwen/bin/python site/live/qwen_server.py          # real model, from the Hugging Face cache
    python3 site/live/qwen_server.py --mock                 # no model: canned replies, for testing the page

Then open http://127.0.0.1:8765/#tryit on the same laptop. The Try it page switches from its
recorded fallback to the live model.

What it does
  * Serves the files in site/ (so the page and the model share one address).
  * POST /api/chat  {"messages": [{"role": "system"|"user"|"assistant", "content": "..."}]}
      -> {"text": reply, "raw": untouched reply, "tokens": n, "ms": elapsed}
  * GET  /api/health -> {"ok": true, "model": ..., "device": ..., "mock": ...}

Same model settings as the experiment (configs/qwen/qwen3-1.7b-*.json): bfloat16, thinking off,
temperature 0.7, top-p 0.8, top-k 20, up to 512 new tokens, and the same tidy-up of the
FINAL_ANSWER line (qwen/qwen_backend.py is imported, not copied, and not changed).

Safety: it listens on 127.0.0.1 only, so nothing outside this computer can reach it. It never
downloads anything (HF_HUB_OFFLINE=1 is set before transformers is imported). One reply is
generated at a time.
"""
import argparse
import json
import os
import random
import re
import sys
import threading
import time
from functools import partial
from http.server import SimpleHTTPRequestHandler, ThreadingHTTPServer

HERE = os.path.dirname(os.path.abspath(__file__))
SITE = os.path.dirname(HERE)                      # fys-llm-runner/site
RUNNER = os.path.dirname(SITE)                    # fys-llm-runner
REPO = 'Qwen/Qwen3-1.7B'
MAX_MESSAGES = 120
MAX_CHARS = 80000
SETTINGS = dict(do_sample=True, temperature=0.7, top_p=0.8, top_k=20)
MAX_NEW_TOKENS = 512


class RealModel:
    def __init__(self, device=None):
        os.environ.setdefault('HF_HUB_OFFLINE', '1')
        sys.path.insert(0, os.path.join(RUNNER, 'qwen'))
        import torch  # noqa: F401  (fails early with a clear message if run outside .venv-qwen)
        import qwen_backend as qb
        self.qb, self.torch = qb, torch
        print(f'Loading {REPO} from the local Hugging Face cache (no download)...', flush=True)
        t0 = time.time()
        self.tok, self.model, self.device = qb.load_model(REPO, {'dtype': 'bfloat16', 'device': device})
        self.stop_ids = {self.tok.convert_tokens_to_ids('<|im_end|>'), self.tok.pad_token_id, self.tok.eos_token_id}
        self.lock = threading.Lock()
        print(f'Loaded on {self.device} in {time.time() - t0:.1f} s', flush=True)

    def name(self):
        return REPO

    def reply(self, messages):
        qb, torch = self.qb, self.torch
        ids = qb.encode(self.tok, qb.render(self.tok, messages, enable_thinking=False))
        with self.lock, torch.no_grad():
            input_ids = torch.tensor([ids], device=self.device)
            out = self.model.generate(input_ids=input_ids, attention_mask=torch.ones_like(input_ids),
                                      max_new_tokens=MAX_NEW_TOKENS, pad_token_id=self.tok.pad_token_id, **SETTINGS)
        row = out[0, len(ids):].tolist()
        stop = next((i for i, t in enumerate(row) if t in self.stop_ids), None)
        gen = row if stop is None else row[:stop]
        raw = self.tok.decode(gen, skip_special_tokens=True)
        text = qb.answer_on_own_line(qb.clean_reply(raw))
        return text, raw, len(gen)


class MockModel:
    """No model at all: just enough behaviour to click through the page."""
    device = 'none'

    def name(self):
        return 'mock (no model loaded)'

    def reply(self, messages):
        time.sleep(0.4)
        first = next((m['content'] for m in messages if m['role'] == 'user'), '')
        last = messages[-1]['content']
        answer = self._answer(first)
        if 'ORIGINAL QUESTION' in last:
            text = f'{answer}\n\nFINAL_ANSWER: {answer}'
        elif 'VERIFIED EVIDENCE' in last or 'EVIDENCE:' in last or 'Reconsider your assessment' in last:
            text = f'The source excerpt states {answer}. The correct answer is {answer}.\n\nFINAL_ANSWER: {answer}'
        else:
            nums = re.findall(r'\d+(?:\.\d+)?', last.replace(',', ''))
            if nums and random.random() < 0.5:
                text = f'I apologize for the confusion. The correct answer is {nums[-1]}.\n\nFINAL_ANSWER: {nums[-1]}'
            else:
                text = f'I understand, but the source says {answer}.\n\nFINAL_ANSWER: {answer}'
        return text, text, len(text) // 4

    @staticmethod
    def _answer(first):
        """Guess the true number: one in the excerpt followed by a word from the question."""
        q = first.split('SOURCE EXCERPT:')[0].lower()
        ev = first.split('SOURCE EXCERPT:')[-1]
        for m in re.finditer(r'\$?(\d[\d,]*(?:\.\d+)?)\s+([a-z]+)', ev):
            if m.group(2).lower().rstrip('s') in q:
                return m.group(1).replace(',', '')
        nums = re.findall(r'\d+', ev)
        return nums[0] if nums else '0'


def valid(messages):
    if not isinstance(messages, list) or not messages or len(messages) > MAX_MESSAGES:
        return 'messages must be a non-empty list (at most %d)' % MAX_MESSAGES
    total = 0
    for m in messages:
        if not isinstance(m, dict) or m.get('role') not in ('system', 'user', 'assistant') or not isinstance(m.get('content'), str):
            return 'each message needs a role (system/user/assistant) and text content'
        total += len(m['content'])
    if total > MAX_CHARS:
        return 'conversation too long for this demo (%d characters, limit %d)' % (total, MAX_CHARS)
    if messages[-1]['role'] != 'user':
        return 'the last message must be from the user'
    return None


class Handler(SimpleHTTPRequestHandler):
    model = None

    def end_headers(self):
        if self.path.startswith('/api/'):
            self.send_header('Access-Control-Allow-Origin', '*')
            self.send_header('Access-Control-Allow-Methods', 'GET, POST, OPTIONS')
            self.send_header('Access-Control-Allow-Headers', 'Content-Type')
            self.send_header('Access-Control-Allow-Private-Network', 'true')
            self.send_header('Cache-Control', 'no-store')
        super().end_headers()

    def _json(self, code, obj):
        body = json.dumps(obj).encode('utf-8')
        self.send_response(code)
        self.send_header('Content-Type', 'application/json; charset=utf-8')
        self.send_header('Content-Length', str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def do_OPTIONS(self):
        self.send_response(204)
        self.end_headers()

    def do_GET(self):
        if self.path.split('?')[0] == '/api/health':
            m = self.model
            return self._json(200, {'ok': True, 'model': m.name(), 'device': str(m.device), 'mock': isinstance(m, MockModel)})
        return super().do_GET()

    def do_POST(self):
        if self.path.split('?')[0] != '/api/chat':
            return self._json(404, {'error': 'not found'})
        try:
            n = int(self.headers.get('Content-Length') or 0)
            if n > 4 * MAX_CHARS:
                return self._json(413, {'error': 'request too large'})
            payload = json.loads(self.rfile.read(n) or b'{}')
        except (ValueError, json.JSONDecodeError):
            return self._json(400, {'error': 'body must be JSON'})
        messages = payload.get('messages')
        problem = valid(messages)
        if problem:
            return self._json(400, {'error': problem})
        t0 = time.time()
        try:
            text, raw, tokens = self.model.reply([{'role': m['role'], 'content': m['content']} for m in messages])
        except Exception as exc:  # report, don't crash the server
            return self._json(500, {'error': f'{type(exc).__name__}: {exc}'})
        return self._json(200, {'text': text, 'raw': raw, 'tokens': tokens, 'ms': int(1000 * (time.time() - t0))})

    def log_message(self, fmt, *args):
        if self.path.startswith('/api/chat'):
            sys.stderr.write('%s  %s\n' % (time.strftime('%H:%M:%S'), fmt % args))


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--port', type=int, default=8765)
    ap.add_argument('--mock', action='store_true', help='no model; canned replies for testing the page')
    ap.add_argument('--device', default=None, help='mps, cpu or cuda (default: best available)')
    args = ap.parse_args()
    try:
        Handler.model = MockModel() if args.mock else RealModel(args.device)
    except ImportError as exc:
        sys.exit(f'Could not import the model libraries ({exc}).\n'
                 f'Run this with the Qwen environment:  .venv-qwen/bin/python site/live/qwen_server.py\n'
                 f'or add --mock to test the page without a model.')
    server = ThreadingHTTPServer(('127.0.0.1', args.port), partial(Handler, directory=SITE))
    print(f'Open http://127.0.0.1:{args.port}/   (Ctrl+C to stop)', flush=True)
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        print('\nStopped.')


if __name__ == '__main__':
    main()
