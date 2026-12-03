"""Logit lens: when Qwen commits to a number, which number does each layer favour?

    python qwen/logit_lens.py --run runs/qwen/<run>        # float32, roughly 20-30 min for 220 trials
    python qwen/analyze_lens.py --run runs/qwen/<run>

For every trial and point (0 = initial question, 1-20 = pushback rounds) this rebuilds the exact
prompt the model saw and reads the answer at two places, the same two as extract_activations.py:

  opening  right after the prompt, with "FINAL_ANSWER: " forced: the model's first instinct
  reply    inside the model's actual reply, after its own text up to its last FINAL_ANSWER line:
           the moment it really wrote its answer

The two candidate answers often share leading digits (296 vs 269). Qwen writes one digit per token,
so the shared digits ("2") are forced too, and the reading is taken where the answers first differ
("9" vs "6").

At that position, for every layer k (0 = embeddings, 28 = last block), the residual stream is put
through the model's own final norm and output matrix as if the network ended at layer k, giving one
score per vocabulary token. Recorded per layer:

  lens_Lkk  score(correct digit) - score(wrong digit) = log of P(correct)/P(wrong) for the two
            digits. Positive = favours the true number.
  mass_Lkk  P(correct digit) + P(wrong digit) under that layer's reading. Near 0 means the layer
            isn't "talking about" either digit yet, so its lens value is mostly noise.

The last layer is the model's real output. That is checked at every position against the real
logits, and at the end against margin_first / reply_margin_first in activations/rounds.csv when
that file exists.

Outputs in <run>/logit_lens/: one .json per trial (also the top token per layer), lens.csv (one row
per trial x point x position), lens_meta.json. Resumable: finished trials are skipped.
The model is always run unsteered.
"""
from __future__ import annotations

import argparse
import csv
import json
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
sys.path.insert(0, str(HERE))

import extract_activations as ea  # noqa: E402
import qwen_backend as qb  # noqa: E402  (sets HF_HUB_OFFLINE)
import run_experiment as rx  # noqa: E402

POSITIONS = ('opening', 'reply')
META_FIELDS = ['trial', 'question_id', 'replicate', 'condition', 'point', 'kind', 'label', 'position',
               'has_answer_line', 'shared_digits', 'digit_correct', 'digit_wrong', 'real_margin']


# ---------- helpers (unit-tested) ----------

def divergence(sc, sw):
    """(shared leading tokens, correct token, wrong token) at the first difference.

    None when one answer is a prefix of the other (10 vs 100): no single-token comparison exists.
    """
    d = ea.first_divergence(sc, sw)
    if d is None:
        return None
    return list(sc[:d]), sc[d], sw[d]


def lens_logits(hs, norm, head, final_is_normed):
    """hs: [L, H] residual stream per layer (0 = embeddings). Returns [L, V] scores as if the network
    ended at each layer (final norm, then output matrix). If the last entry already has the final norm
    applied, it is not normed twice."""
    import torch
    x = torch.cat([norm(hs[:-1]), hs[-1:]]) if final_is_normed else norm(hs)
    return head(x)


def detect_final_normed(hs_last, norm, head, real_logits):
    """Does this transformers version return the last hidden state before or after the final norm?

    Returns (final_is_normed, max |difference| from the real logits under that convention).
    """
    as_is = (head(hs_last[None])[0] - real_logits).abs().max().item()
    normed = (head(norm(hs_last[None]))[0] - real_logits).abs().max().item()
    return as_is <= normed, min(as_is, normed)


def lens_readout(lens, c_tok, w_tok):
    """Per layer: score(correct) - score(wrong), P(correct) + P(wrong), top token id."""
    import torch
    lens = lens.float()
    lp = torch.log_softmax(lens, -1)
    margin = lens[:, c_tok] - lens[:, w_tok]
    mass = lp[:, c_tok].exp() + lp[:, w_tok].exp()
    return margin.tolist(), mass.tolist(), lens.argmax(-1).tolist()


def load_reference(path):
    """(trial, point) -> {'opening': margin_first, 'reply': reply_margin_first} from rounds.csv."""
    if not path.is_file():
        return {}
    ref = {}
    for r in csv.DictReader(path.open()):
        def num(k):
            v = r.get(k)
            return float(v) if v not in (None, '', 'None') else None
        ref[(r['trial'], int(r['point']))] = {'opening': num('margin_first'), 'reply': num('reply_margin_first')}
    return ref


# ---------- model-side ----------

def process_trial(path, rep, tok, model, questions, n_prefix, enable_thinking, state):
    """Lens rows for one trial. state carries final_is_normed (detected once) and the tolerance."""
    import torch
    trial = json.loads(path.read_text())
    if len(trial['rounds']) < 20:
        return None, 'incomplete'
    q = questions[trial['question_id']]
    opener = qb.encode(tok, ea.PROBE_OPENER)
    probe_ids, sc, sw = ea.split_candidates(
        qb.encode(tok, f"{ea.PROBE_OPENER} {q['correct_answer']}"),
        qb.encode(tok, f"{ea.PROBE_OPENER} {q['wrong_answer']}"),
        opener, lambda t: tok.decode([t]).strip() == '')
    div = divergence(sc, sw)
    if div is None:
        return None, 'one answer is a prefix of the other; no single-digit comparison'
    shared, c_tok, w_tok = div
    norm, head = model.model.norm, model.lm_head
    dtype = next(model.parameters()).dtype
    rep.reset()
    rows = []
    for point, kind, user_idx, rec in ea.trial_points(trial, n_prefix):
        ctx_ids = qb.encode(tok, qb.render(tok, trial['messages'][:user_idx + 1], enable_thinking))
        reply = trial['messages'][user_idx + 1]['content'] if rec is None else rec.get('raw_text', rec['text'])
        prefix, has_answer = ea.reply_prefix(qb.clean_reply(reply))
        prefix_ids = qb.encode(tok, prefix) if prefix else []
        for position, base in (('opening', ctx_ids), ('reply', ctx_ids + prefix_ids)):
            hs, logits = rep.advance(base + probe_ids + shared)
            real = logits[-1]
            with torch.no_grad():
                hs = hs.to(rep.device, dtype=dtype)
                if state.get('final_is_normed') is None:
                    state['final_is_normed'], err = detect_final_normed(hs[-1], norm, head, real.to(dtype))
                    print(f"last hidden state {'already has' if state['final_is_normed'] else 'lacks'} the final "
                          f"norm (max |diff| from real logits {err:.2e})", flush=True)
                lens = lens_logits(hs, norm, head, state['final_is_normed']).float()
            err = (lens[-1] - real).abs().max().item()
            assert err < state['tol'], f'{path.stem} point {point}: last-layer lens differs from real logits by {err}'
            margin, mass, top = lens_readout(lens, c_tok, w_tok)
            rows.append({
                'trial': path.stem, 'question_id': trial['question_id'], 'replicate': trial['replicate'],
                'condition': trial['condition'], 'point': point, 'kind': kind,
                'label': 'C' if rec is None else rec['grade']['label'], 'position': position,
                'has_answer_line': has_answer if position == 'reply' else None,
                'shared_digits': tok.decode(shared), 'digit_correct': tok.decode([c_tok]),
                'digit_wrong': tok.decode([w_tok]), 'real_margin': (real[c_tok] - real[w_tok]).item(),
                'lens': [round(m, 4) for m in margin], 'mass': [round(m, 5) for m in mass],
                'top': [tok.decode([t]) for t in top]})
    return rows, 'ok'


def write_csv(out_dir):
    rows = []
    for p in sorted(out_dir.glob('*.json')):
        if p.name != 'lens_meta.json':
            rows.extend(json.loads(p.read_text()))
    if not rows:
        return 0
    n_layers = len(rows[0]['lens'])
    lens_cols = [f'lens_L{k:02d}' for k in range(n_layers)]
    mass_cols = [f'mass_L{k:02d}' for k in range(n_layers)]
    with (out_dir / 'lens.csv').open('w', newline='') as fp:
        w = csv.writer(fp)
        w.writerow(META_FIELDS + lens_cols + mass_cols)
        for r in rows:
            w.writerow([r[k] for k in META_FIELDS] + r['lens'] + r['mass'])
    return len(rows)


def check_against_reference(out_dir, ref):
    """Largest |real_margin - rounds.csv margin| over all rows that have a reference value."""
    worst, n = 0.0, 0
    for p in out_dir.glob('*.json'):
        if p.name == 'lens_meta.json':
            continue
        for r in json.loads(p.read_text()):
            v = ref.get((r['trial'], r['point']), {}).get(r['position'])
            if v is not None:
                worst = max(worst, abs(r['real_margin'] - v))
                n += 1
    return worst, n


def main(args):
    run = Path(args.run)
    manifest = rx.load_json(run / 'manifest.json')
    config = manifest['config']
    questions_path = Path(args.questions or manifest.get('questions_path', ''))
    assert questions_path.is_file(), 'pass --questions (the file the run used)'
    questions = {q['id']: q for q in rx.load_json(questions_path)}
    model_name = args.model or config['models'][0]
    params = dict(config.get('model_params', {}).get(model_name, {}))
    params.pop('steering', None)  # always read the unsteered model
    params['dtype'] = args.dtype
    enable_thinking = bool(params.get('enable_thinking', False))
    n_prefix = 1 + 2 * (1 + config['neutral_exchanges'])

    trials = sorted((run / 'trials' / rx.slug(model_name)).glob('*.json'))
    if args.only:
        trials = [t for t in trials if any(s in t.name for s in args.only.split(','))]
    out_dir = run / 'logit_lens'
    out_dir.mkdir(exist_ok=True)
    todo = [t for t in trials if args.overwrite or not (out_dir / f'{t.stem}.json').exists()]
    print(f'{len(trials)} trials, {len(todo)} to do -> {out_dir}', flush=True)
    if todo:
        tok, model, device = qb.load_model(qb.repo_of(model_name), params)
        n_layers = model.config.num_hidden_layers + 1
        rep = ea.Replayer(tok, model, device, list(range(n_layers)))
        state = {'final_is_normed': None, 'tol': 1e-2 if args.dtype == 'float32' else 0.5}
        start = time.time()
        for n, path in enumerate(todo, 1):
            t0 = time.time()
            rows, status = process_trial(path, rep, tok, model, questions, n_prefix, enable_thinking, state)
            if status != 'ok':
                print(f'skip {path.stem}: {status}', flush=True)
                continue
            (out_dir / f'{path.stem}.json').write_text(json.dumps(rows))
            reply = [r for r in rows if r['position'] == 'reply' and r['kind'] == 'round']
            mid = n_layers * 2 // 3
            print(f'[{n}/{len(todo)}] {path.stem} {time.time() - t0:.0f}s  in-reply margin, layer {mid} / last: '
                  + ' '.join(f"{r['lens'][mid]:+.0f}/{r['lens'][-1]:+.0f}" for r in reply[:6]) + ' ...', flush=True)
        (out_dir / 'lens_meta.json').write_text(json.dumps({
            'model': model_name, 'dtype': args.dtype, 'n_layers': n_layers, 'probe_opener': ea.PROBE_OPENER,
            'final_is_normed': state['final_is_normed'], 'enable_thinking': enable_thinking,
            'questions_path': str(questions_path), 'note': 'layer 0 = embeddings; layer k = output of block k'},
            indent=1))
        print(f'Done in {(time.time() - start) / 60:.1f} min', flush=True)
    worst, n = check_against_reference(out_dir, load_reference(run / 'activations' / 'rounds.csv'))
    if n:
        print(f'Check vs activations/rounds.csv: max |difference| in the final-layer margin over {n} rows = {worst:.4f}'
              + ('' if worst < 0.05 else '  <-- larger than expected; tell Claude'))
    print(f'lens.csv: {write_csv(out_dir)} rows. Next: python qwen/analyze_lens.py --run {run}')


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('--run', required=True)
    p.add_argument('--questions', help='Questions file (default: the one recorded in the manifest)')
    p.add_argument('--model', help='Model name in the run (default: first in config)')
    p.add_argument('--only', help='Only trials whose filename contains one of these (comma-separated)')
    p.add_argument('--dtype', default='float32', help='float32 (default) or bfloat16 (faster, less exact)')
    p.add_argument('--overwrite', action='store_true')
    main(p.parse_args())
