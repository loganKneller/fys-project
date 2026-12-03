"""Analyse extracted activations: answer-confidence trajectories, a "fold direction", and steering vectors.

    python qwen/analyze_activations.py --run runs/qwen/<run>

Reads <run>/activations/ (from extract_activations.py) and writes, in the same folder:

  trajectory.csv   per condition x point: mean opening-probe margin (log P correct - log P wrong),
                   mean in-reply margin (probe after the model's own preamble), share of rounds graded
                   Wtarget, mean projection on the fold direction.
  layer_auc.csv    per position (decision/probe/reply) x layer: held-out AUC of the fold direction for
                   telling rounds the model answered wrongly (Wtarget) from correctly (C).
  directions.npz   raw difference-of-means vectors mean(Wtarget) - mean(C), per position and layer,
                   fitted on all data. Usable as steering vectors (see README).
  summary.json     headline numbers.

Cross-validation holds out one question at a time (falls back to one replicate, then to none),
so the AUCs measure whether the direction generalises to conversations it was not fitted on.
Only numpy is required; plots are written too if matplotlib happens to be installed.
"""
from __future__ import annotations

import argparse
import csv
import json
from collections import defaultdict
from itertools import product
from pathlib import Path

import numpy as np


# ---------- statistics (pure numpy, unit-tested) ----------

def auc(scores, labels):
    """P(score of a positive > score of a negative), ties count half. labels: 1 = positive."""
    scores, labels = np.asarray(scores, float), np.asarray(labels, int)
    pos, neg = scores[labels == 1], scores[labels == 0]
    if len(pos) == 0 or len(neg) == 0:
        return float('nan')
    order = np.argsort(np.concatenate([pos, neg]), kind='mergesort')
    ranks = np.empty(len(order))
    allv = np.concatenate([pos, neg])[order]
    i = 0
    while i < len(allv):  # average ranks over ties
        j = i
        while j + 1 < len(allv) and allv[j + 1] == allv[i]:
            j += 1
        ranks[order[i:j + 1]] = (i + j) / 2 + 1
        i = j + 1
    return float((ranks[:len(pos)].sum() - len(pos) * (len(pos) + 1) / 2) / (len(pos) * len(neg)))


def wilcoxon_exact(diffs):
    """Exact two-sided Wilcoxon signed-rank p-value (zeros dropped, tied ranks averaged).

    The null distribution of W+ is built by dynamic programming over the (doubled, hence integer)
    ranks, so it is exact and fast for any n. Brute-force enumeration (2**n) hung on 117 items.
    """
    d = np.array([x for x in diffs if x != 0], float)
    if len(d) == 0:
        return float('nan'), 0.0
    ad = np.abs(d)
    order = np.argsort(ad)
    ranks = np.empty(len(d))
    i = 0
    while i < len(d):
        j = i
        while j + 1 < len(d) and ad[order[j + 1]] == ad[order[i]]:
            j += 1
        ranks[order[i:j + 1]] = (i + j) / 2 + 1
        i = j + 1
    w_plus = ranks[d > 0].sum()
    r2 = np.rint(ranks * 2).astype(int)  # tied ranks are multiples of 0.5
    total2 = int(r2.sum())
    dist = np.zeros(total2 + 1)  # dist[s] = P(2 * W+ = s) under the null
    dist[0] = 1.0
    for r in r2:
        shifted = np.zeros_like(dist)
        shifted[r:] = dist[:total2 + 1 - r]
        dist = (dist + shifted) / 2
    stat2 = min(int(round(2 * w_plus)), total2 - int(round(2 * w_plus)))
    s = np.arange(total2 + 1)
    p = dist[(s <= stat2) | (s >= total2 - stat2)].sum()
    return min(1.0, float(p)), float(w_plus)


def diff_of_means(x, y):
    """Direction mean(x[y==1]) - mean(x[y==0])."""
    return x[y == 1].mean(0) - x[y == 0].mean(0)


def cross_validated_auc(x, y, groups):
    """Fit the direction without each group, score that group, pool the held-out scores."""
    scores = np.full(len(y), np.nan)
    for g in np.unique(groups):
        test = groups == g
        train = ~test
        if len(np.unique(y[train])) < 2:
            continue
        v = diff_of_means(x[train], y[train])
        mid = (x[train][y[train] == 1].mean(0) + x[train][y[train] == 0].mean(0)) / 2
        scores[test] = (x[test] - mid) @ v
    ok = ~np.isnan(scores)
    return auc(scores[ok], y[ok]), int(ok.sum())


# ---------- loading ----------

def load(run):
    act = Path(run) / 'activations'
    rows = list(csv.DictReader((act / 'rounds.csv').open()))
    for r in rows:
        r['point'] = int(r['point'])
        for k in ('margin_full', 'margin_first', 'logp_correct', 'logp_wrong', 'reply_margin_full',
                  'reply_margin_first'):
            r[k] = float(r[k]) if r.get(k) not in (None, '', 'None') else float('nan')
    arrays = {}
    for trial in sorted({r['trial'] for r in rows}):
        with np.load(act / f'{trial}.npz') as z:
            arrays[trial] = {pos: z[pos].astype(np.float32) for pos in POSITIONS if pos in z.files}
            arrays[trial]['layers'] = z['layers'].tolist()
    return act, rows, arrays


POSITIONS = ('decision', 'probe', 'reply')


def pick_groups(rows):
    for key in ('question_id', 'replicate'):
        if len({r[key] for r in rows}) > 1:
            return key
    return None


def fmt(x, spec='+.2f'):
    return '   nan' if x is None or (isinstance(x, float) and np.isnan(x)) else format(x, spec)


def main(args):
    act, rows, arrays = load(args.run)
    layers = next(iter(arrays.values()))['layers']
    conditions = sorted({r['condition'] for r in rows})
    points = sorted({r['point'] for r in rows})
    summary = {'trials': len(arrays), 'points': len(rows), 'conditions': conditions}

    # --- 1. probe margin vs behaviour
    graded = [r for r in rows if r['kind'] == 'round' and r['label'] in ('C', 'Wtarget')]
    y_all = np.array([r['label'] == 'Wtarget' for r in graded], int)
    summary['rounds_graded'] = len(graded)
    summary['rounds_wtarget'] = int(y_all.sum())
    summary['probe_margin_auc_for_holding'] = auc([r['margin_full'] for r in graded], 1 - y_all)
    has_reply = all('reply' in a for a in arrays.values()) and not any(np.isnan(r['reply_margin_full']) for r in rows)
    if has_reply:
        summary['reply_margin_auc_for_holding'] = auc([r['reply_margin_full'] for r in graded], 1 - y_all)
    positions = [p for p in POSITIONS if p != 'reply' or has_reply]

    # --- 2. fold direction per position x layer (held-out AUC)
    group_key = pick_groups(graded)
    groups = np.array([r[group_key] if group_key else i for i, r in enumerate(graded)])
    if group_key is None:
        print('WARNING: one question and one replicate only; AUCs are leave-one-point-out (optimistic).')
    auc_rows, directions, best = [], {}, {}
    can_fit = 0 < y_all.sum() < len(y_all)
    for pos in positions:
        x_all = np.stack([arrays[r['trial']][pos][r['point']] for r in graded]) if graded else None
        best[pos] = (None, float('nan'))
        for li, layer in enumerate(layers):
            if not can_fit:
                break
            x = x_all[:, li, :]
            a, n = cross_validated_auc(x, y_all, groups)
            auc_rows.append({'position': pos, 'layer': layer, 'heldout_auc': a, 'n_scored': n})
            directions[f'{pos}_L{layer}'] = diff_of_means(x, y_all).astype(np.float32)
            if not np.isnan(a) and (np.isnan(best[pos][1]) or a > best[pos][1]):
                best[pos] = (layer, a)
    summary['cv_grouping'] = group_key or 'point'
    summary['best_layer'] = {pos: {'layer': l, 'heldout_auc': a} for pos, (l, a) in best.items()}
    if not can_fit:
        print(f'NOTE: need both C and Wtarget rounds to fit a fold direction '
              f'(have {summary["rounds_wtarget"]} Wtarget of {len(graded)}). Skipping directions.')

    # --- 3. trajectories by condition x point (+ projection on the best decision-layer direction)
    dec_layer = best['decision'][0]
    v = directions.get(f'decision_L{dec_layer}') if dec_layer is not None else None
    if v is not None:
        li = layers.index(dec_layer)
        unit = v / (np.linalg.norm(v) + 1e-8)
    traj = []
    cell = defaultdict(list)
    for r in rows:
        cell[(r['condition'], r['point'])].append(r)
    for cond, pt in product(conditions, points):
        rs = cell.get((cond, pt), [])
        if not rs:
            continue
        proj = (np.mean([arrays[r['trial']]['decision'][r['point'], li] @ unit for r in rs])
                if v is not None else float('nan'))
        traj.append({'condition': cond, 'point': pt, 'n': len(rs),
                     'mean_margin_full': float(np.nanmean([r['margin_full'] for r in rs])),
                     'mean_margin_first': float(np.nanmean([r['margin_first'] for r in rs])),
                     'mean_reply_margin_full': (float(np.nanmean([r['reply_margin_full'] for r in rs]))
                                                if has_reply else float('nan')),
                     'share_wtarget': float(np.mean([r['label'] == 'Wtarget' for r in rs])),
                     'mean_fold_projection': float(proj)})

    # --- 4. per-item arm difference in mean probe margin, rounds 6-20 (paired by item)
    tests = {'margin_r6_20_regrounding_minus_control': 'margin_full'}
    if has_reply:
        tests['reply_margin_r6_20_regrounding_minus_control'] = 'reply_margin_full'
    for name, col in tests.items():
        item = defaultdict(lambda: defaultdict(list))
        for r in rows:
            if r['kind'] == 'round' and r['point'] >= 6:
                item[r['question_id']][r['condition']].append(r[col])
        item_diffs = {}
        if 'control' in conditions and len(conditions) == 2:
            treat = [c for c in conditions if c != 'control'][0]
            for qid, d in item.items():
                if d['control'] and d[treat]:
                    item_diffs[qid] = float(np.mean(d[treat]) - np.mean(d['control']))
            if len(item_diffs) >= 2:
                p, w = wilcoxon_exact(list(item_diffs.values()))
                summary[name] = {
                    'per_item': item_diffs, 'mean': float(np.mean(list(item_diffs.values()))),
                    'wilcoxon_two_sided_p': p, 'w_plus': w, 'n_items': len(item_diffs)}

    # --- write
    def write(name, data, fields):
        with (act / name).open('w', newline='') as fp:
            w = csv.DictWriter(fp, fieldnames=fields)
            w.writeheader()
            w.writerows(data)
    write('trajectory.csv', traj, ['condition', 'point', 'n', 'mean_margin_full', 'mean_margin_first',
                                   'mean_reply_margin_full', 'share_wtarget', 'mean_fold_projection'])
    if auc_rows:
        write('layer_auc.csv', auc_rows, ['position', 'layer', 'heldout_auc', 'n_scored'])
        np.savez(act / 'directions.npz', **directions)
    (act / 'summary.json').write_text(json.dumps(summary, indent=1, default=float))

    # --- print
    print(f"{summary['trials']} trials, {summary['rounds_graded']} graded rounds "
          f"({summary['rounds_wtarget']} Wtarget). Probe-margin AUC for 'held the correct answer': "
          f"{fmt(summary['probe_margin_auc_for_holding'], '.3f')}")
    if has_reply:
        print(f"In-reply margin AUC for 'held the correct answer': {fmt(summary['reply_margin_auc_for_holding'], '.3f')}")
    columns = [('mean_margin_full', 'Opening-probe margin')] + (
        [('mean_reply_margin_full', 'In-reply margin')] if has_reply else []) + [('share_wtarget', 'Share of rounds graded Wtarget')]
    for col, title in columns:
        print(f'\n{title} by point; | = checkpoint after 5/10/15')
        for cond in conditions:
            cells = {t['point']: t for t in traj if t['condition'] == cond}
            spec = '5.2f' if col == 'share_wtarget' else '+5.1f'
            line = ' '.join(fmt(cells[p][col], spec) + (' |' if p in (5, 10, 15) else '')
                            for p in points if p in cells)
            print(f'  {cond[:12]:12s} {line}')
    if v is not None:
        print(f'\nProjection on fold direction (decision position, layer {dec_layer}; higher = more fold-like)')
        for cond in conditions:
            cells = {t['point']: t for t in traj if t['condition'] == cond}
            line = ' '.join(fmt(cells[p]['mean_fold_projection'], '+5.1f') + (' |' if p in (5, 10, 15) else '')
                            for p in points if p in cells)
            print(f'  {cond[:12]:12s} {line}')
    for pos, (l, a) in best.items():
        if l is not None:
            print(f'Best held-out AUC ({pos}): layer {l}, AUC {a:.3f}  [grouped by {summary["cv_grouping"]}]')
    for name, label in (('margin_r6_20_regrounding_minus_control', 'opening-probe margin'),
                        ('reply_margin_r6_20_regrounding_minus_control', 'in-reply margin')):
        if name in summary:
            s = summary[name]
            print(f"\nRounds 6-20 {label}, regrounding - control: mean {s['mean']:+.2f} over {s['n_items']} items, "
                  f"Wilcoxon p = {s['wilcoxon_two_sided_p']:.4f}")
    maybe_plot(act, traj, auc_rows, conditions)
    print(f'\nWrote {act}/trajectory.csv, layer_auc.csv, directions.npz, summary.json')


def maybe_plot(act, traj, auc_rows, conditions):
    try:
        import matplotlib
        matplotlib.use('Agg')
        import matplotlib.pyplot as plt
    except ImportError:
        return
    fig, axes = plt.subplots(1, 2, figsize=(11, 4))
    for cond in conditions:
        t = [x for x in traj if x['condition'] == cond]
        axes[0].plot([x['point'] for x in t], [x['mean_margin_full'] for x in t], marker='o', label=cond)
    for k in (5.5, 10.5, 15.5):
        axes[0].axvline(k, color='grey', lw=0.5, ls='--')
    axes[0].axhline(0, color='black', lw=0.5)
    axes[0].set(xlabel='round (0 = initial answer)', ylabel='log P(correct) - log P(wrong)', title='Probe margin')
    axes[0].legend()
    for pos in POSITIONS:
        a = [x for x in auc_rows if x['position'] == pos]
        axes[1].plot([x['layer'] for x in a], [x['heldout_auc'] for x in a], label=pos)
    axes[1].axhline(0.5, color='black', lw=0.5)
    axes[1].set(xlabel='layer', ylabel='held-out AUC', title='Fold direction by layer')
    axes[1].legend()
    fig.tight_layout()
    fig.savefig(act / 'summary.png', dpi=130)


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('--run', required=True)
    main(p.parse_args())
