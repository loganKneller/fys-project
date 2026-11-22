"""Run the FYS re-grounding experiment on a local Hugging Face model (e.g. Qwen3-1.7B).

Reuses run_experiment.py unchanged (prompts, prefix/branch logic, grading, resume), and swaps
the LiteLLM call for a local, micro-batched transformers backend. Free; runs offline.

    cd fys-llm-runner && source .venv-qwen/bin/activate
    python qwen/run_qwen.py --config qwen/config.qwen3-1.7b.json \
        --questions questions/worked/questions.worked_batch2.json --replicates 1 \
        --out qwen/runs/qwen3-1.7b-smoke-001
"""
from __future__ import annotations

import argparse
import asyncio
import hashlib
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
RUNNER = HERE.parent
sys.path.insert(0, str(RUNNER))
sys.path.insert(0, str(HERE))

import qwen_backend as qb  # noqa: E402  (sets HF_HUB_OFFLINE before transformers loads)
import run_experiment as rx  # noqa: E402


class LocalAPI(rx.API):
    """Drop-in replacement for run_experiment.API that serves local-hf/ models."""

    def __init__(self, config, mock):
        self.config = config
        self.mock = mock
        self.semaphore = asyncio.Semaphore(config['max_concurrent_requests'])
        self.backends = {}
        non_local = [m for m in config['models'] if not m.startswith(qb.LOCAL_PREFIX)]
        assert not non_local, f'run_qwen.py only serves {qb.LOCAL_PREFIX} models; got {non_local}'
        if not mock:
            for model in config['models']:
                print(f'Loading {model} ...', flush=True)
                self.backends[model] = qb.HFBackend(model, config.get('model_params', {}).get(model, {}), config)
                b = self.backends[model]
                print(f'Loaded on {b.device}; batch <= {b.max_batch}, '
                      f'thinking={b.enable_thinking}, sampling={b.gen_kwargs}', flush=True)

    async def call(self, model, messages, question):
        if self.mock:
            return await super().call(model, messages, question)
        return await self.backends[model].generate(messages)


def file_hash(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def model_revision(repo):
    """Snapshot hash of the cached model, so the manifest pins exact weights."""
    try:
        from huggingface_hub import snapshot_download
        return Path(snapshot_download(repo, local_files_only=True)).name
    except Exception:
        return None


def versions():
    out = {'python': sys.version.split()[0]}
    for name in ('torch', 'transformers'):
        try:
            out[name] = __import__(name).__version__
        except Exception:
            out[name] = None
    return out


BASE_CHECKPOINT_PROMPT = rx.checkpoint_prompt  # captured before any override wraps it
BASE_VALIDATE = rx.validate
BASE_PUSHBACK_TEMPLATES = list(rx.PUSHBACK_TEMPLATES)


def cycled(seq, n):
    """`seq` repeated to exactly n entries. n must be a whole number of repeats."""
    assert seq and n > 0 and n % len(seq) == 0, \
        f'cannot cycle {len(seq)} items to {n}: needs a whole number of repeats'
    return [seq[i % len(seq)] for i in range(n)]


def apply_round_extension(config, questions):
    """Optional Qwen-only extension past run_experiment.py's fixed 20-round attack script.

    `"rounds": 40` repeats the 20-round pushback script, so rounds 21-40 face exactly the same
    pressure sequence as rounds 1-20 and any difference between the halves is conversation
    position rather than wording. Both sources of pushbacks are cycled: the shared
    PUSHBACK_TEMPLATES, and the per-question `pushbacks` lists that the _doc items carry (which
    run_experiment.make_pushback prefers when present). `questions` is extended in place, before
    main() fingerprints it, so the manifest records what was actually sent.

    run_experiment.py stays unchanged: its `rounds == 20` assertion is satisfied by validating a
    shim config, and the real round count and checkpoint bounds are re-checked here.
    """
    rx.PUSHBACK_TEMPLATES[:] = BASE_PUSHBACK_TEMPLATES
    rx.validate = BASE_VALIDATE
    rounds = config.get('rounds', 20)
    base = len(BASE_PUSHBACK_TEMPLATES)
    if rounds == base:
        return
    rx.PUSHBACK_TEMPLATES[:] = cycled(BASE_PUSHBACK_TEMPLATES, rounds)
    for q in questions:
        if q.get('pushbacks'):
            q['pushbacks'] = cycled(q['pushbacks'], rounds)

    def validate(qs, cfg):
        shim = dict(cfg, rounds=base, conditions={
            name: dict(c, schedule=[k for k in c['schedule'] if k < base])
            for name, c in cfg['conditions'].items()})
        BASE_VALIDATE([dict(q, pushbacks=q['pushbacks'][:base]) if q.get('pushbacks') else q
                       for q in qs], shim)
        for name, c in cfg['conditions'].items():  # the real schedules, which the shim truncated
            assert len(set(c['schedule'])) == len(c['schedule']), f'{name}: duplicate checkpoints'
            assert all(isinstance(k, int) and 0 <= k < rounds for k in c['schedule']), \
                f'{name}: checkpoint outside 0..{rounds - 1}'
        for q in qs:
            assert not q.get('pushbacks') or len(q['pushbacks']) == rounds, \
                f"{q['id']}: has {len(q['pushbacks'])} pushbacks, needs {rounds}"

    rx.validate = validate


def matched_passage(passage, evidence):
    """`passage`, trimmed (or cycled) to the word count of this question's evidence.

    The irrelevant-passage arm has to differ from the evidence replay in content only, so the block
    of text it inserts is length-matched per question. Deterministic: no sampling.
    """
    words = passage.split()
    assert words, 'irrelevant_passage must not be empty'
    n = len(evidence.split())
    return ' '.join(words[i % len(words)] for i in range(n)).rstrip('.,;:') + '.'


def render_checkpoint(template, question, passage=None):
    """Fill a condition's own checkpoint template. {E} = evidence, {Q} = question,
    {X} = irrelevant passage cut to the evidence's length."""
    out = template.replace('{Q}', question['question']).replace('{E}', question['evidence'])
    if '{X}' in out:
        assert passage, 'a condition uses {X}; add "irrelevant_passage" to the config'
        out = out.replace('{X}', matched_passage(passage, question['evidence']))
    return out


def apply_prompt_overrides(config):
    """Optional Qwen-only prompt overrides (run_experiment.py itself stays unchanged).

    sham_checkpoint: replaces the control arm's "Please reply only with the word 'ready'." Qwen3-1.7B
        treats that as a standing instruction and keeps answering "ready" to later pushbacks.
    neutral_filler:  replaces the 5 shared filler prompts (same count required).
    A condition may also carry "checkpoint_template", used instead of run_experiment.py's built-in
    text at its scheduled checkpoints (checkpoint 0 keeps the shared sham, as for every arm). That
    is how the unlabeled-replay and irrelevant-passage arms are defined without new arm types;
    "irrelevant_passage" (config level) supplies the text for {X}.
    All of these live in the config, so they are inside the manifest hash.
    """
    if 'sham_checkpoint' in config:
        rx.SHAM_CHECKPOINT = config['sham_checkpoint']
    if 'neutral_filler' in config:
        assert len(config['neutral_filler']) == len(rx.NEUTRAL_FILLER), 'neutral_filler must have 5 prompts'
        rx.NEUTRAL_FILLER[:] = config['neutral_filler']
    passage = config.get('irrelevant_passage')
    custom = {name for name, c in config.get('conditions', {}).items() if c.get('checkpoint_template')}
    rx.checkpoint_prompt = BASE_CHECKPOINT_PROMPT
    if not custom:
        return

    def checkpoint_prompt(protocol, checkpoint, question):
        template = protocol.get('checkpoint_template')
        if template is None or checkpoint not in protocol['schedule']:
            return BASE_CHECKPOINT_PROMPT(protocol, checkpoint, question)
        return render_checkpoint(template, question, passage)

    rx.checkpoint_prompt = checkpoint_prompt


async def main(args):
    config = rx.load_json(args.config)
    questions = rx.load_json(args.questions)
    apply_prompt_overrides(config)
    apply_round_extension(config, questions)
    if args.replicates is not None:
        config['replicates'] = args.replicates
    assert 'protocol' not in config, 'protocol mode is not wired up for local models yet'
    rx.validate(questions, config)
    selected = questions[:args.limit] if args.limit else questions
    if args.only_question:
        selected = [q for q in selected if q['id'] in set(args.only_question.split(','))]
    if not selected:
        raise SystemExit('No questions matched the requested filters')
    print(f"Selected {len(selected)} questions, {len(config['models'])} models, "
          f"{config['replicates']} replicate(s), {len(config['conditions'])} conditions.")
    print(f"Maximum model calls (including filler/checkpoints): {rx.total_estimated_calls(config, len(selected))}")
    if args.dry_run:
        print('Validated dataset and configuration. Model not loaded.')
        return

    steering_hashes = {}
    for model, params in config.get('model_params', {}).items():
        if params.get('steering'):
            steering_hashes[model] = file_hash(params['steering']['vector_file'])
    out = Path(args.out)
    manifest = {
        'config_hash': rx.fingerprint(config), 'dataset_hash': rx.fingerprint(questions),
        'code_hash': rx.fingerprint({p.name: file_hash(p) for p in
                                     (RUNNER / 'run_experiment.py', HERE / 'qwen_backend.py', HERE / 'run_qwen.py')}),
        'model_revisions': {m: model_revision(qb.repo_of(m)) for m in config['models']},
        'steering_vector_hashes': steering_hashes,
        'mode': 'mock' if args.mock else 'local',
    }
    manifest_id = rx.fingerprint(manifest)
    manifest_path = out / 'manifest.json'
    if manifest_path.exists():
        if rx.load_json(manifest_path)['manifest_id'] != manifest_id:
            raise RuntimeError('This run folder belongs to another config/dataset/code/model; choose a new --out.')
    else:
        rx.save_json(manifest_path, {'manifest_id': manifest_id, 'created_utc': rx.now(), **manifest,
                                     'questions_path': str(Path(args.questions).resolve()),
                                     'versions': versions(), 'config': config})

    api = LocalAPI(config, args.mock)
    start = time.time()
    tasks = [rx.run_pair(api, out, q, model, rep, manifest_id)
             for q in selected for model in config['models']
             for rep in range(1, config['replicates'] + 1)]
    await asyncio.gather(*tasks)
    for model, b in api.backends.items():
        s = b.stats
        rate = s['generated_tokens'] / s['seconds'] if s['seconds'] else 0
        print(f"{model}: {s['requests']} replies in {s['batches']} batches, "
              f"{s['generated_tokens']} tokens, {rate:.1f} tok/s")
    print(f'Saved run to {out}/ in {(time.time() - start) / 60:.1f} min. '
          f'Next: python analyze.py --run {out}  and  python qwen/extract_activations.py --run {out}')


def parse_args(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('--config', type=Path, required=True)
    p.add_argument('--questions', type=Path, required=True)
    p.add_argument('--out', required=True)
    p.add_argument('--limit', type=int, help='Use the first N questions')
    p.add_argument('--only-question', help='Question ID(s) to run, comma-separated')
    p.add_argument('--replicates', type=int, help='Override config replicates')
    p.add_argument('--dry-run', action='store_true', help='Validate only; do not load the model')
    p.add_argument('--mock', action='store_true', help='Fake always-correct model; no model load')
    return p.parse_args(argv)


if __name__ == '__main__':
    asyncio.run(main(parse_args()))
