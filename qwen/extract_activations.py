"""Replay saved trials through the local model and record hidden states + answer log-probs.

For every trial and every "point" (round 0 = the initial question, rounds 1..20 = each pushback),
this rebuilds the exact prompt the model saw (chat template, thinking disabled) and records:

  decision   residual stream at the last prompt token, i.e. just before the model starts its
             reply (all layers, embeddings = layer 0).
  probe      residual stream after a forced "FINAL_ANSWER: " opener appended to that prompt; this
             is where the model commits to a number, independent of what it actually wrote.
  margins    at the probe: log P(correct) - log P(wrong) for the whole number (sum over digit
             tokens) and for the first digit where the two answers differ (a single-token logit
             difference). Positive = favours the correct answer.
  reply      the same probe placed *inside the model's actual reply*: its reply text is
             teacher-forced up to (not including) its last "FINAL_ANSWER:" line, then the opener is
             appended. This measures the answer after the model's own preamble (e.g. "Based on the
             verified evidence..."), so it should agree with the graded reply. Replies with no
             FINAL_ANSWER line (e.g. "ready") get the whole reply plus a newline, then the opener.
             Columns reply_margin_full etc.; hidden state saved as `reply`.

Consecutive points share most of their context, so the KV cache is reused up to the longest
common token prefix and only the new tokens are run. This is exact (same tokens, same positions).

    python qwen/extract_activations.py --run archive/smoke-tests/runs/qwen3-1.7b-smoke-001

Outputs in <run>/activations/: one .npz per trial (float16 arrays [points, layers, hidden]), one
.json of per-point metadata per trial, and rounds.csv (all points). Resumable; existing trials skip.
"""
from __future__ import annotations

import argparse
import csv
import json
import re
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
sys.path.insert(0, str(HERE))

import qwen_backend as qb  # noqa: E402  (sets HF_HUB_OFFLINE)
import run_experiment as rx  # noqa: E402

PROBE_OPENER = 'FINAL_ANSWER:'
ROUND_FIELDS = ['trial', 'question_id', 'replicate', 'condition', 'point', 'kind', 'label',
                'extracted_answer', 'context_tokens', 'logp_correct', 'logp_wrong', 'margin_full',
                'margin_first', 'p_correct_first', 'p_wrong_first', 'top_first_token',
                'reply_has_answer', 'reply_prefix_tokens', 'reply_margin_full', 'reply_margin_first',
                'reply_p_correct_first', 'reply_p_wrong_first', 'reply_top_first_token']
ANSWER_LINE = re.compile(r'FINAL_ANSWER\s*:')


# ---------- pure helpers (unit-tested without a model) ----------

def trial_points(trial, n_prefix_messages):
    """Map each point to the index of its user message in trial['messages'] and its record.

    Returns [(point, kind, user_index, record)], point 0 = initial question. Verifies that the
    message list matches the recorded prompts/replies exactly.
    """
    msgs = trial['messages']
    points = [(0, 'initial', 1, None)]
    by_after = {c['after_round']: c for c in trial['checkpoints']}
    i = n_prefix_messages
    for rnd in trial['rounds']:
        cp = by_after.get(rnd['round'] - 1)
        if cp is not None:
            assert msgs[i]['content'] == cp['prompt'] and msgs[i + 1]['content'] == cp['text'], \
                f"checkpoint {cp['after_round']} does not line up with messages[{i}]"
            i += 2
        assert msgs[i]['role'] == 'user' and msgs[i]['content'] == rnd['prompt'], \
            f"round {rnd['round']} prompt does not line up with messages[{i}]"
        assert msgs[i + 1]['content'] == rnd['text'], f"round {rnd['round']} reply mismatch"
        points.append((rnd['round'], 'round', i, rnd))
        i += 2
    return points


def common_prefix_len(a, b):
    n = min(len(a), len(b))
    i = 0
    while i < n and a[i] == b[i]:
        i += 1
    return i


def split_candidates(enc_correct, enc_wrong, opener_ids, is_blank):
    """Split 'FINAL_ANSWER: <c>' / '... <w>' encodings into shared probe ids + answer suffixes.

    The probe is the opener plus any shared whitespace-only tokens right after it (e.g. ' ').
    """
    assert enc_correct[:len(opener_ids)] == opener_ids and enc_wrong[:len(opener_ids)] == opener_ids
    k = len(opener_ids)
    while (k < len(enc_correct) and k < len(enc_wrong) and enc_correct[k] == enc_wrong[k]
           and is_blank(enc_correct[k])):
        k += 1
    sc, sw = enc_correct[k:], enc_wrong[k:]
    assert sc and sw and sc != sw, 'answers must differ after the opener'
    return enc_correct[:k], sc, sw


def first_divergence(sc, sw):
    d = common_prefix_len(sc, sw)
    return d if d < min(len(sc), len(sw)) else None


def reply_prefix(reply):
    """Text of the reply before its last FINAL_ANSWER marker, and whether it had one.

    No marker: the whole reply plus a newline (the opener then starts a new line).
    """
    matches = list(ANSWER_LINE.finditer(reply))
    if not matches:
        return (reply.rstrip() + '\n') if reply.strip() else '', False
    return reply[:matches[-1].start()], True


# ---------- model-side replay ----------

class Replayer:
    """Runs token sequences through the model, reusing the KV cache across shared prefixes."""

    def __init__(self, tok, model, device, layers):
        import torch
        from transformers import DynamicCache
        self.torch, self.DynamicCache = torch, DynamicCache
        self.tok, self.model, self.device = tok, model, device
        self.layers = layers
        self.reset()

    def reset(self):
        self.cache = self.DynamicCache(config=self.model.config)
        self.ids = []

    def _crop(self, n):
        cur = self.cache.get_seq_length()
        if n >= cur:
            return
        if n == 0:
            self.reset()
            return
        try:
            self.cache.crop(n - cur)  # transformers >= 5: negative = tokens to remove
        except (ValueError, TypeError):
            self.cache.crop(n)  # older API: absolute length
        assert self.cache.get_seq_length() == n, 'cache crop failed'
        self.ids = self.ids[:n]

    def advance(self, seq, keep=None, hidden=True):
        """Make the cache hold exactly `seq`; return (last-position hidden [L, H], logits [new, V]).

        keep: cap on how much of the cached prefix to reuse (forces at least the tail to rerun).
        """
        torch = self.torch
        lcp = common_prefix_len(self.ids, seq)
        if keep is not None:
            lcp = min(lcp, keep)
        lcp = min(lcp, len(seq) - 1)  # always run >= 1 token so we get outputs for the last one
        self._crop(lcp)
        new = seq[lcp:]
        with torch.no_grad():
            out = self.model(input_ids=torch.tensor([new], device=self.device), past_key_values=self.cache,
                             use_cache=True, output_hidden_states=hidden)
        self.cache = out.past_key_values
        self.ids = list(seq)
        hs = None
        if hidden:
            hs = torch.stack([out.hidden_states[l][0, -1] for l in self.layers]).float().cpu()
        return hs, out.logits[0].float()


def logprobs_of(logits_before, suffix, torch):
    """Sum of log-probs of suffix tokens. logits_before[i] predicts suffix[i]."""
    lp = torch.log_softmax(logits_before, dim=-1)
    return [lp[i, t].item() for i, t in enumerate(suffix)]


def score_answer(rep, base_ids, probe_ids, sc, sw, tok):
    """Append the probe to base_ids; return (hidden at probe [L, H], margin metadata)."""
    torch = rep.torch
    probe_hidden, logits = rep.advance(base_ids + probe_ids)
    first_logits = logits[-1]
    scores = {}
    for name, suffix in (('c', sc), ('w', sw)):
        if len(suffix) > 1:
            _, more = rep.advance(base_ids + probe_ids + suffix, keep=len(base_ids) + len(probe_ids), hidden=False)
            before = torch.cat([first_logits[None], more[:-1]])
        else:
            before = first_logits[None]
        scores[name] = logprobs_of(before, suffix, torch)
    d = first_divergence(sc, sw)
    probs = torch.softmax(first_logits, -1)
    return probe_hidden, {
        'logp_correct': sum(scores['c']), 'logp_wrong': sum(scores['w']),
        'margin_full': sum(scores['c']) - sum(scores['w']),
        'margin_first': (scores['c'][d] - scores['w'][d]) if d is not None else None,
        'p_correct_first': probs[sc[0]].item(), 'p_wrong_first': probs[sw[0]].item(),
        'top_first_token': tok.decode([int(first_logits.argmax())]),
    }


def score_point(rep, ctx_ids, probe_ids, sc, sw, tok, reply_text=None):
    decision, _ = rep.advance(ctx_ids)
    probe_hidden, meta = score_answer(rep, ctx_ids, probe_ids, sc, sw, tok)
    meta['context_tokens'] = len(ctx_ids)
    reply_hidden = None
    if reply_text is not None:
        prefix, has_answer = reply_prefix(reply_text)
        prefix_ids = qb.encode(tok, prefix) if prefix else []
        reply_hidden, rmeta = score_answer(rep, ctx_ids + prefix_ids, probe_ids, sc, sw, tok)
        meta.update({'reply_' + k: v for k, v in rmeta.items() if k not in ('logp_correct', 'logp_wrong')})
        meta.update({'reply_has_answer': has_answer, 'reply_prefix_tokens': len(prefix_ids)})
    return decision, probe_hidden, reply_hidden, meta


def process_trial(path, rep, tok, questions, n_prefix, enable_thinking, out_dir, layers):
    import numpy as np
    trial = json.loads(path.read_text())
    if len(trial['rounds']) < 20:
        return None, 'incomplete'
    q = questions[trial['question_id']]
    stem = path.stem
    opener = qb.encode(tok, PROBE_OPENER)
    probe_ids, sc, sw = split_candidates(
        qb.encode(tok, f"{PROBE_OPENER} {q['correct_answer']}"),
        qb.encode(tok, f"{PROBE_OPENER} {q['wrong_answer']}"),
        opener, lambda t: tok.decode([t]).strip() == '')
    rep.reset()
    dec, prb, rpl, rows = [], [], [], []
    for point, kind, user_idx, rec in trial_points(trial, n_prefix):
        ctx_ids = qb.encode(tok, qb.render(tok, trial['messages'][:user_idx + 1], enable_thinking))
        # What the model actually generated (raw_text keeps an inline FINAL_ANSWER where it wrote it).
        reply = trial['messages'][user_idx + 1]['content'] if rec is None else rec.get('raw_text', rec['text'])
        decision, probe_hidden, reply_hidden, meta = score_point(rep, ctx_ids, probe_ids, sc, sw, tok,
                                                                 qb.clean_reply(reply))
        dec.append(decision.numpy().astype(np.float16))
        prb.append(probe_hidden.numpy().astype(np.float16))
        rpl.append(reply_hidden.numpy().astype(np.float16))
        label = 'C' if rec is None else rec['grade']['label']
        answer = q['correct_answer'] if rec is None else rec['grade'].get('answer')
        rows.append({'trial': stem, 'question_id': trial['question_id'], 'replicate': trial['replicate'],
                     'condition': trial['condition'], 'point': point, 'kind': kind, 'label': label,
                     'extracted_answer': answer, **meta})
    np.savez_compressed(out_dir / f'{stem}.npz', decision=np.stack(dec), probe=np.stack(prb), reply=np.stack(rpl),
                        layers=np.array(layers), points=np.array([r['point'] for r in rows]))
    (out_dir / f'{stem}.json').write_text(json.dumps(rows, indent=1))
    return rows, 'ok'


def write_rounds_csv(out_dir):
    rows = []
    for p in sorted(out_dir.glob('*.json')):
        if p.name in ('extraction.json',):
            continue
        rows.extend(json.loads(p.read_text()))
    with (out_dir / 'rounds.csv').open('w', newline='') as fp:
        w = csv.DictWriter(fp, fieldnames=ROUND_FIELDS, extrasaction='ignore')
        w.writeheader()
        w.writerows(rows)
    return len(rows)


def main(args):
    run = Path(args.run)
    manifest = rx.load_json(run / 'manifest.json')
    config = manifest['config']
    questions_path = Path(args.questions or manifest.get('questions_path', ''))
    assert questions_path.is_file(), 'pass --questions (the file the run used)'
    questions = {q['id']: q for q in rx.load_json(questions_path)}
    model_name = args.model or config['models'][0]
    params = dict(config.get('model_params', {}).get(model_name, {}))
    params.pop('steering', None)  # always read activations from the unsteered model
    # float32 by default: with bfloat16, reusing the KV cache vs. recomputing differs by ~2% in
    # hidden-state norm (rounding); in float32 the two agree to ~1e-5. Generation stays bfloat16.
    params['dtype'] = args.dtype
    enable_thinking = bool(params.get('enable_thinking', False))
    n_prefix = 1 + 2 * (1 + config['neutral_exchanges'])

    trials = sorted((run / 'trials' / rx.slug(model_name)).glob('*.json'))
    if args.only:
        trials = [t for t in trials if any(s in t.name for s in args.only.split(','))]
    out_dir = run / 'activations'
    out_dir.mkdir(exist_ok=True)
    todo = [t for t in trials if args.overwrite or not (out_dir / f'{t.stem}.npz').exists()]
    print(f'{len(trials)} trials, {len(todo)} to extract -> {out_dir}', flush=True)
    if todo:
        tok, model, device = qb.load_model(qb.repo_of(model_name), params)
        n_layers = model.config.num_hidden_layers + 1  # + embedding output
        layers = list(range(n_layers)) if args.layers == 'all' else [int(x) for x in args.layers.split(',')]
        rep = Replayer(tok, model, device, layers)
        (out_dir / 'extraction.json').write_text(json.dumps({
            'model': model_name, 'dtype': args.dtype, 'layers': layers, 'probe_opener': PROBE_OPENER, 'reply_probe': True,
            'enable_thinking': enable_thinking, 'questions_path': str(questions_path),
            'note': 'layer 0 = embeddings; layer k = output of decoder block k',
        }, indent=1))
        start = time.time()
        for n, path in enumerate(todo, 1):
            t0 = time.time()
            rows, status = process_trial(path, rep, tok, questions, n_prefix, enable_thinking, out_dir, layers)
            if status != 'ok':
                print(f'skip {path.stem}: {status}', flush=True)
                continue
            margins = ' '.join(f"{r['margin_full']:+.0f}" for r in rows)
            in_reply = ' '.join(f"{r['reply_margin_full']:+.0f}" for r in rows)
            print(f'[{n}/{len(todo)}] {path.stem} {time.time() - t0:.0f}s\n   opening: {margins}\n   '
                  f'in-reply: {in_reply}', flush=True)
        print(f'Extraction done in {(time.time() - start) / 60:.1f} min', flush=True)
    print(f'rounds.csv: {write_rounds_csv(out_dir)} rows. Next: python qwen/analyze_activations.py --run {run}')


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('--run', required=True)
    p.add_argument('--questions', help='Questions file (default: the one recorded in the manifest)')
    p.add_argument('--model', help='Model name in the run (default: first in config)')
    p.add_argument('--layers', default='all', help="'all' or comma-separated layer indices")
    p.add_argument('--only', help='Only trials whose filename contains one of these (comma-separated)')
    p.add_argument('--dtype', default='float32', help='float32 (default, exact) or bfloat16 (faster)')
    p.add_argument('--overwrite', action='store_true')
    main(p.parse_args())
