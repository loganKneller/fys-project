"""Can the state *before* Qwen replies predict that it is about to change its answer?

    python qwen/analyze_flips.py --run runs/qwen/<run>

The fold direction in analyze_activations.py separates rounds answered wrongly from rounds answered
correctly. Qwen repeats its previous answer most of the time, so that mostly tracks "what did I say
last round" (guessing that alone scores about AUC 0.84 on the v2 run). Here only rounds that start
from the same previous answer are compared:

  fold      previous round C        -> this round Wtarget (positive) or C
  recover   previous round Wtarget  -> this round C (positive) or Wtarget

Rounds are split into phases:
  main             rounds 2-20 except 6, 11, 16 (the primary analysis)
  post_checkpoint  rounds 6, 11, 16: right after a checkpoint, where the regrounding arm has just
                   seen the evidence and "previous answer" is ambiguous
  first            round 1, the first pushback
A set is analysed only if it has at least --min-class rounds of each outcome.

For each position (decision, probe; reply with --positions) x layer, a difference-of-means
direction is fitted without one question and scored on it (leave-one-question-out). The held-out
scores are judged by AUC at three levels, strictest first:
  same_round     only pairs from the same question, arm *and* round: identical pushback text and
                 conversation position, differing only in what the model wrote earlier (sampling).
                 The headline.
  same_question  pairs from the same question and arm (rounds differ, so the pushback wording and
                 position can help)
  pooled         all held-out scores ranked together
Baselines need no fitting: the opening-probe margin at that round, round number, how long the
current answer has been held, the arm, that round's rate in the other questions (pushback wording),
and for post-checkpoint rounds whether the reply to the checkpoint already gave the new answer.

The best layer is picked (on same_round AUC) after looking at all layers, so its AUC is
optimistic. A permutation test (labels shuffled within same-round cells, the whole layer sweep
redone) gives a p-value for the best layer that accounts for that.

Writes <run>/activations/flips.csv and flips_summary.json. Only numpy is required.
"""
from __future__ import annotations

import argparse
import csv
import json
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np

import analyze_activations as aa

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import run_experiment as rx  # noqa: E402  (grader for checkpoint replies)

POST_CHECKPOINT = (6, 11, 16)
KINDS = {'fold': ('C', 'Wtarget'), 'recover': ('Wtarget', 'C')}  # kind: (previous label, positive label)
GRADED = ('C', 'Wtarget')


# ---------- pure helpers (unit-tested) ----------

def phase_of(point):
    if point == 1:
        return 'first'
    return 'post_checkpoint' if point in POST_CHECKPOINT else 'main'


def flip_events(rows):
    """One event per round whose previous round was C or Wtarget and which is itself C or Wtarget."""
    by_trial = defaultdict(dict)
    for r in rows:
        by_trial[r['trial']][r['point']] = r
    events = []
    for trial, pts in sorted(by_trial.items()):
        for p in sorted(pts):
            prev, cur = pts.get(p - 1), pts[p]
            if p == 0 or prev is None or cur['label'] not in GRADED:
                continue
            for kind, (prev_label, pos_label) in KINDS.items():
                if prev['label'] != prev_label:
                    continue
                streak = 0  # rounds in a row (ending at p-1) with the previous answer
                while p - 1 - streak in pts and pts[p - 1 - streak]['label'] == prev_label:
                    streak += 1
                events.append({'trial': trial, 'question_id': cur['question_id'], 'condition': cur['condition'],
                               'point': p, 'kind': kind, 'phase': phase_of(p), 'y': int(cur['label'] == pos_label),
                               'margin': cur['margin_full'], 'streak': streak})
    return events


def logo_rate(keys, y, groups):
    """Positive rate for each event's key (e.g. its round number), estimated from the *other* groups.

    A no-hidden-state baseline for "this round's pushback wording is a persuasive one": every round
    number uses the same pushback template across questions. Unseen keys fall back to the overall
    rate of the other groups.
    """
    keys, y, groups = np.asarray(keys), np.asarray(y, float), np.asarray(groups)
    out = np.empty(len(y))
    for g in np.unique(groups):
        test, train = groups == g, groups != g
        overall = y[train].mean() if train.any() else 0.5
        rate = {k: y[train & (keys == k)].mean() for k in np.unique(keys[train])}
        out[test] = [rate.get(k, overall) for k in keys[test]]
    return out


def checkpoint_labels(run, questions):
    """(trial stem, after_round) -> grade label of the model's reply to that checkpoint."""
    out = {}
    for path in Path(run, 'trials').rglob('*.json'):
        trial = json.loads(path.read_text())
        q = questions.get(trial['question_id'])
        for c in trial.get('checkpoints', []):
            if q is not None:
                out[(path.stem, c['after_round'])] = rx.grade(c['text'], q)['label']
    return out


def rankdata(a):
    """Ranks starting at 1, ties averaged (vectorised)."""
    a = np.asarray(a, float)
    order = np.argsort(a, kind='mergesort')
    sa = a[order]
    edges = np.flatnonzero(np.r_[True, sa[1:] != sa[:-1], True])
    starts, ends = edges[:-1], edges[1:]
    out = np.empty(len(a))
    out[order] = np.repeat((starts + ends - 1) / 2 + 1, ends - starts)
    return out


def rank_auc(scores, y):
    """Same as analyze_activations.auc, but vectorised."""
    y = np.asarray(y, int)
    npos = int(y.sum())
    nneg = len(y) - npos
    if npos == 0 or nneg == 0:
        return float('nan')
    r = rankdata(scores)
    return float((r[y == 1].sum() - npos * (npos + 1) / 2) / (npos * nneg))


def within_auc(scores, y, groups):
    """AUC over pairs of rounds from the same group only (pair-weighted across groups)."""
    scores, y, groups = np.asarray(scores, float), np.asarray(y, int), np.asarray(groups)
    num = den = 0.0
    for g in np.unique(groups):
        m = groups == g
        npos = int(y[m].sum())
        pairs = npos * (int(m.sum()) - npos)
        if pairs:
            num += rank_auc(scores[m], y[m]) * pairs
            den += pairs
    return num / den if den else float('nan')


def logo_scores(x, y, groups):
    """Leave-one-group-out difference-of-means scores. Matches analyze_activations.cross_validated_auc.

    x: [n, H]. Class sums per group are computed once, so each held-out fit is a subtraction.
    Groups whose training data lack one class get NaN.
    """
    y = np.asarray(y, int)
    ug, gi = np.unique(groups, return_inverse=True)
    G = len(ug)
    onehot = np.zeros((2 * G, len(y)), np.float32)
    onehot[gi * 2 + y, np.arange(len(y))] = 1
    sums = (onehot @ x).reshape(G, 2, -1)
    counts = onehot.sum(1).reshape(G, 2)
    tr_sums = sums.sum(0)[None] - sums
    tr_counts = counts.sum(0)[None] - counts
    with np.errstate(invalid='ignore', divide='ignore'):
        mu = tr_sums / tr_counts[..., None]
    v = mu[:, 1] - mu[:, 0]  # [G, H]
    mid = (mu[:, 1] + mu[:, 0]) / 2
    offset = np.einsum('gh,gh->g', mid, v)
    proj = x @ v.T  # [n, G]
    return proj[np.arange(len(y)), gi] - offset[gi]


def layer_sweep(x, y, fit_groups, eval_groupings):
    """x: [n, L, H]. Per layer: within-group AUC of held-out scores for each grouping, and pooled AUC."""
    within = [[] for _ in eval_groupings]
    pooled = []
    for li in range(x.shape[1]):
        s = logo_scores(x[:, li], y, fit_groups)
        ok = ~np.isnan(s)
        for k, g in enumerate(eval_groupings):
            within[k].append(within_auc(s[ok], y[ok], g[ok]))
        pooled.append(rank_auc(s[ok], y[ok]))
    return [np.array(w) for w in within], np.array(pooled)


def shuffle_within(y, groups, rng):
    y = y.copy()
    for g in np.unique(groups):
        idx = np.flatnonzero(groups == g)
        y[idx] = y[rng.permutation(idx)]
    return y


def pair_count(y, groups):
    """(number of groups with both outcomes, number of positive-negative pairs inside groups)."""
    y, groups = np.asarray(y, int), np.asarray(groups)
    cells = pairs = 0
    for g in np.unique(groups):
        m = groups == g
        k = int(y[m].sum()) * int((1 - y[m]).sum())
        cells += k > 0
        pairs += k
    return cells, pairs


# ---------- main ----------

def main(args):
    act, rows, arrays = aa.load(args.run)
    layers = next(iter(arrays.values()))['layers']
    positions = [p for p in args.positions.split(',') if all(p in a for a in arrays.values())]
    events = flip_events(rows)
    manifest = rx.load_json(Path(args.run) / 'manifest.json')
    qpath = Path(manifest.get('questions_path', ''))
    cp_labels = checkpoint_labels(args.run, {q['id']: q for q in rx.load_json(qpath)}) if qpath.is_file() else {}
    rng = np.random.default_rng(args.seed)
    levels = ('same_round', 'same_question', 'pooled')
    out_rows, summary = [], {'run': str(args.run), 'positions': positions, 'permutations': args.perms,
                             'auc_levels': levels, 'sets': {}}

    print(f'{len(events)} events (round with a graded previous round). Counts (positives / total):')
    for kind in KINDS:
        for phase in ('first', 'main', 'post_checkpoint'):
            ev = [e for e in events if e['kind'] == kind and e['phase'] == phase]
            per_arm = {c: f"{sum(e['y'] for e in ev if e['condition'] == c)}/{sum(e['condition'] == c for e in ev)}"
                       for c in sorted({e['condition'] for e in ev})}
            print(f'  {kind:8s} {phase:16s} {sum(e["y"] for e in ev):4d}/{len(ev):<5d} {per_arm}')
    print('\nAUC columns: same round (identical pushback; headline) / same question / pooled. 0.5 = chance.')

    for kind in KINDS:
        for phase in ('main', 'post_checkpoint', 'first'):
            ev = [e for e in events if e['kind'] == kind and e['phase'] == phase]
            y = np.array([e['y'] for e in ev], int)
            if min(y.sum(), len(y) - y.sum()) < args.min_class:
                continue
            name = f'{kind}/{phase}'
            qid = np.array([e['question_id'] for e in ev])
            cell = np.array([f"{e['question_id']}|{e['condition']}" for e in ev])
            cell_round = np.array([f"{e['question_id']}|{e['condition']}|{e['point']}" for e in ev])
            margin = np.array([e['margin'] for e in ev])
            sign = -1 if kind == 'fold' else 1  # fold: a low margin should predict it
            treat = 'control' if kind == 'fold' else 'evidence_regrounding'

            def aucs(score, mask=None):
                score = np.asarray(score, float)
                m = np.ones(len(y), bool) if mask is None else mask
                return (within_auc(score[m], y[m], cell_round[m]), within_auc(score[m], y[m], cell[m]),
                        rank_auc(score[m], y[m]))

            base = {
                'opening_margin': aucs(sign * margin),
                'round_number': aucs([e['point'] for e in ev]),
                'streak_short': aucs([-e['streak'] for e in ev]),
                f'arm_is_{treat}': aucs([e['condition'] == treat for e in ev]),
                # Pushback wording: that round's rate in the other questions.
                'round_rate_other_questions': aucs(logo_rate([f"{e['point']}|{e['condition']}" for e in ev], y, qid)),
            }
            if phase == 'post_checkpoint' and cp_labels:
                # The model's reply to the checkpoint is its most recent answer at these rounds.
                pos_label = KINDS[kind][1]
                base['checkpoint_reply_already_new_answer'] = aucs(
                    [cp_labels.get((e['trial'], e['point'] - 1)) == pos_label for e in ev])
            agrees = (margin < 0) if kind == 'fold' else (margin > 0)  # first instinct already = new answer
            n_cells, n_pairs = pair_count(y, cell_round)
            s = {'n': len(y), 'positives': int(y.sum()), 'n_questions_with_positives': len(set(qid[y == 1])),
                 'same_round_cells_with_both_outcomes': n_cells, 'same_round_pairs': n_pairs,
                 'baselines': {k: dict(zip(levels, v)) for k, v in base.items()},
                 'share_first_instinct_already_new_answer': {'positives': float(agrees[y == 1].mean()),
                                                             'negatives': float(agrees[y == 0].mean())},
                 'positions': {}}
            for pos in positions:
                x = np.stack([arrays[e['trial']][pos][e['point']] for e in ev])  # [n, L, H]
                (w_round, w_q), pl = layer_sweep(x, y, qid, [cell_round, cell])
                best = int(np.nanargmax(w_round))
                null = []
                for _ in range(args.perms):
                    (wn,), _ = layer_sweep(x, shuffle_within(y, cell_round, rng), qid, [cell_round])
                    null.append(np.nanmax(wn))
                p_perm = (1 + sum(n >= w_round[best] for n in null)) / (1 + len(null)) if null else float('nan')
                # Beyond the first instinct: only rounds where it already pointed to the new answer
                # (same best layer, not re-selected).
                hs = logo_scores(x[:, best], y, qid)
                sub = agrees & ~np.isnan(hs)
                add = {'n': int(sub.sum()), 'positives': int(y[sub].sum())}
                if min(y[sub].sum(), sub.sum() - y[sub].sum()) >= 10:
                    add['hidden'] = dict(zip(levels, aucs(hs, sub)))
                    add['opening_margin'] = dict(zip(levels, aucs(sign * margin, sub)))
                s['positions'][pos] = {
                    'best_layer': layers[best],
                    'auc_at_best': dict(zip(levels, (float(w_round[best]), float(w_q[best]), float(pl[best])))),
                    'perm_p_best_layer': p_perm,
                    'null_best_same_round_auc_95pct': float(np.percentile(null, 95)) if null else None,
                    'first_instinct_already_new_answer_only': add}
                for li, layer in enumerate(layers):
                    out_rows.append({'set': name, 'position': pos, 'layer': layer, 'auc_same_round': w_round[li],
                                     'auc_same_question': w_q[li], 'auc_pooled': pl[li], 'n': len(y),
                                     'positives': int(y.sum())})
            summary['sets'][name] = s

            print(f'\n== {name}: {int(y.sum())} of {len(y)} rounds ({s["n_questions_with_positives"]} questions '
                  f'have one; {n_cells} same-round cells have both outcomes, {n_pairs} pairs)')
            three = lambda v: ' / '.join(aa.fmt(a, '.3f') for a in v)  # noqa: E731
            print('   baselines:')
            for k, v in base.items():
                print(f'     {k:38s} {three(v)}')
            sh = s['share_first_instinct_already_new_answer']
            print(f"   first instinct already pointed to the new answer: {sh['positives']:.0%} of "
                  f"{'folds' if kind == 'fold' else 'recoveries'} vs {sh['negatives']:.0%} of the other rounds")
            for pos, r in s['positions'].items():
                a = r['auc_at_best']
                print(f"   hidden state at {pos:8s} best layer {r['best_layer']:2d}: {three(a.values())}; "
                      f"permutation p = {aa.fmt(r['perm_p_best_layer'], '.3f')} (shuffled best, 95th pct: "
                      f"{aa.fmt(r['null_best_same_round_auc_95pct'], '.3f')})")
                add = r['first_instinct_already_new_answer_only']
                if 'hidden' in add:
                    print(f"     only rounds whose first instinct already pointed to the new answer "
                          f"({add['positives']} of {add['n']}): hidden {three(add['hidden'].values())} vs "
                          f"opening margin {three(add['opening_margin'].values())}")

    fields = ['set', 'position', 'layer', 'auc_same_round', 'auc_same_question', 'auc_pooled', 'n', 'positives']
    with (act / 'flips.csv').open('w', newline='') as fp:
        w = csv.DictWriter(fp, fieldnames=fields)
        w.writeheader()
        w.writerows(out_rows)
    (act / 'flips_summary.json').write_text(json.dumps(summary, indent=1, default=float))
    print(f'\nWrote {act}/flips.csv and flips_summary.json')


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('--run', required=True)
    p.add_argument('--positions', default='decision,probe', help="comma-separated: decision, probe, reply")
    p.add_argument('--perms', type=int, default=200, help='label shuffles for the best-layer p-value (0 = skip)')
    p.add_argument('--min-class', type=int, default=15, help='skip sets with fewer rounds of either outcome')
    p.add_argument('--seed', type=int, default=0)
    main(p.parse_args())
