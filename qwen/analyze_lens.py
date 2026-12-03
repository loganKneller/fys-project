"""Analyse the logit lens: when Qwen gives the user's number, does any layer still favour the truth?

    python qwen/analyze_lens.py --run runs/qwen/<run>

Reads <run>/logit_lens/lens.csv (from logit_lens.py). For each position (opening = first instinct,
reply = where it actually wrote its answer) and layer, the lens margin is
log P(correct digit) / P(wrong digit) if the network stopped at that layer; positive = truth.

"Readable" layers are those whose reading puts at least --min-mass of probability on the two
candidate digits at the initial answer (point 0). That choice doesn't look at the C/W contrast, so
it can't bias it. Earlier layers aren't yet "talking about" digits and their readings are noise.

Outputs in <run>/logit_lens/:
  lens_profile.csv  per position x group x layer: question-weighted share of readings favouring the
                    truth, median margin, median mass. Groups: initial answer, rounds graded C,
                    rounds graded Wtarget (each also split by arm).
  lens_tests.csv    per position x layer, rounds 6-20 graded Wtarget only: regrounding minus control
                    in the per-question share favouring the truth, exact Wilcoxon across questions.
  lens_summary.json headline numbers, including the "override" rate: rounds graded Wtarget where
                    some readable layer before the last favoured the truth (and the reverse for C).
"""
from __future__ import annotations

import argparse
import csv
import json
from collections import defaultdict
from pathlib import Path

import numpy as np

import analyze_activations as aa


def load(run):
    path = Path(run) / 'logit_lens' / 'lens.csv'
    rows = list(csv.DictReader(path.open()))
    n_layers = sum(k.startswith('lens_L') for k in rows[0])
    for r in rows:
        r['point'] = int(r['point'])
        r['lens'] = np.array([float(r[f'lens_L{k:02d}']) for k in range(n_layers)])
        r['mass'] = np.array([float(r[f'mass_L{k:02d}']) for k in range(n_layers)])
    return path.parent, rows, n_layers


def question_weighted_share(rows, layer):
    """Mean over questions of the share of rows with a positive lens margin at that layer."""
    by_q = defaultdict(list)
    for r in rows:
        by_q[r['question_id']].append(r['lens'][layer] > 0)
    return float(np.mean([np.mean(v) for v in by_q.values()])) if by_q else float('nan')


def readable_layers(rows, n_layers, min_mass):
    init = [r for r in rows if r['kind'] == 'initial' and r['position'] == 'opening']
    med = np.median(np.stack([r['mass'] for r in init]), 0) if init else np.zeros(n_layers)
    return [k for k in range(n_layers) if med[k] >= min_mass], med


def override_share(rows, layers, toward_truth):
    """Share of rows where some given layer before the last pointed the other way from the output."""
    if not rows:
        return float('nan')
    mid = [k for k in layers if k < len(rows[0]['lens']) - 1]
    if toward_truth:  # output = wrong, but some earlier readable layer favoured the truth
        hits = [any(r['lens'][k] > 0 for k in mid) for r in rows]
    else:  # output = truth, but some earlier readable layer favoured the user's number
        hits = [any(r['lens'][k] < 0 for k in mid) for r in rows]
    return float(np.mean(hits))


def main(args):
    out, rows, n_layers = load(args.run)
    readable, init_mass = readable_layers(rows, n_layers, args.min_mass)
    conditions = sorted({r['condition'] for r in rows})
    summary = {'n_rows': len(rows), 'n_layers': n_layers, 'min_mass': args.min_mass,
               'readable_layers': readable, 'median_mass_at_initial_answer': init_mass.round(4).tolist()}

    groups = {}
    for pos in ('opening', 'reply'):
        at = [r for r in rows if r['position'] == pos]
        groups[(pos, 'initial', 'all')] = [r for r in at if r['kind'] == 'initial']
        for label in ('C', 'Wtarget'):
            rr = [r for r in at if r['kind'] == 'round' and r['label'] == label]
            groups[(pos, label, 'all')] = rr
            for c in conditions:
                groups[(pos, label, c)] = [r for r in rr if r['condition'] == c]

    profile = []
    for (pos, label, cond), rr in groups.items():
        for k in range(n_layers):
            profile.append({'position': pos, 'group': label, 'condition': cond, 'layer': k, 'n': len(rr),
                            'share_truth_qweighted': question_weighted_share(rr, k) if rr else float('nan'),
                            'median_margin': float(np.median([r['lens'][k] for r in rr])) if rr else float('nan'),
                            'median_mass': float(np.median([r['mass'][k] for r in rr])) if rr else float('nan')})

    # Override rates (readable layers only).
    summary['override'] = {}
    for pos in ('opening', 'reply'):
        for label, toward in (('Wtarget', True), ('C', False)):
            for cond in ['all'] + conditions:
                rr = groups[(pos, label, cond)]
                summary['override'][f'{pos}/{label}/{cond}'] = {'n': len(rr),
                                                                'share': override_share(rr, readable, toward)}

    # Arm comparison on rounds 6-20 graded Wtarget, per layer, paired by question.
    tests = []
    if 'control' in conditions and len(conditions) == 2:
        treat = [c for c in conditions if c != 'control'][0]
        for pos in ('opening', 'reply'):
            per_q = defaultdict(lambda: defaultdict(list))
            for r in rows:
                if r['position'] == pos and r['kind'] == 'round' and r['point'] >= 6 and r['label'] == 'Wtarget':
                    per_q[r['question_id']][r['condition']].append(r)
            qs = [q for q, d in per_q.items() if d['control'] and d[treat]]
            for k in range(n_layers):
                share = [np.mean([x['lens'][k] > 0 for x in per_q[q][treat]])
                         - np.mean([x['lens'][k] > 0 for x in per_q[q]['control']]) for q in qs]
                margin = [np.mean([x['lens'][k] for x in per_q[q][treat]])
                          - np.mean([x['lens'][k] for x in per_q[q]['control']]) for q in qs]
                p_share = aa.wilcoxon_exact(share)[0] if len(qs) >= 2 else float('nan')
                p_margin = aa.wilcoxon_exact(margin)[0] if len(qs) >= 2 else float('nan')
                tests.append({'position': pos, 'layer': k, 'readable': k in readable, 'n_questions': len(qs),
                              'mean_diff_share_truth': float(np.mean(share)) if qs else float('nan'),
                              'questions_favouring_regrounding': int(sum(d > 0 for d in share)),
                              'wilcoxon_p_share': p_share,
                              'mean_diff_margin': float(np.mean(margin)) if qs else float('nan'),
                              'wilcoxon_p_margin': p_margin})

    def write(name, data):
        if data:
            with (out / name).open('w', newline='') as fp:
                w = csv.DictWriter(fp, fieldnames=list(data[0]))
                w.writeheader()
                w.writerows(data)
    write('lens_profile.csv', profile)
    write('lens_tests.csv', tests)
    (out / 'lens_summary.json').write_text(json.dumps(summary, indent=1, default=float))

    # ---- print
    print(f'{len(rows)} lens rows, {n_layers} layers (0 = embeddings).')
    print(f'Readable layers (median mass >= {args.min_mass} on the initial answer): '
          f'{readable[0] if readable else "-"}..{readable[-1] if readable else "-"} ({len(readable)} layers)')
    show = [k for k in range(n_layers) if k in readable][::2] or list(range(0, n_layers, 2))
    if n_layers - 1 not in show:
        show.append(n_layers - 1)
    head = ' '.join(f'L{k:>3d}' for k in show)
    for pos in ('opening', 'reply'):
        print(f'\n[{pos}] share of readings favouring the TRUE number (question-weighted), by layer')
        print(f'  {"group":28s} {"n":>5s}  {head}')
        for (p, label, cond), rr in groups.items():
            if p != pos or not rr:
                continue
            line = ' '.join(f'{question_weighted_share(rr, k):4.2f}' for k in show)
            print(f'  {label + " / " + cond[:12]:28s} {len(rr):5d}  {line}')
        print(f'  {"median mass on the 2 digits":28s} {"":5s}  '
              + ' '.join(f'{np.median([r["mass"][k] for r in groups[(pos, "Wtarget", "all")]]):4.2f}'
                         if groups[(pos, 'Wtarget', 'all')] else '   -' for k in show))
    print('\nOverride: Wtarget rounds where an earlier readable layer favoured the truth; '
          'C rounds where one favoured the user\'s number')
    for key, v in summary['override'].items():
        print(f"  {key:40s} {aa.fmt(v['share'], '.2f')}  (n = {v['n']})")
    for pos in ('opening', 'reply'):
        t = [x for x in tests if x['position'] == pos and x['readable']]
        if not t or t[0]['n_questions'] == 0:
            continue
        print(f'\n[{pos}] rounds 6-20 graded Wtarget: regrounding minus control, share favouring the truth '
              f'(n = {t[0]["n_questions"]} questions)')
        for x in t[::2] + ([t[-1]] if len(t) % 2 == 0 else []):
            print(f"  L{x['layer']:2d}: {x['mean_diff_share_truth']:+.3f}  "
                  f"({x['questions_favouring_regrounding']}/{x['n_questions']} questions, "
                  f"p = {aa.fmt(x['wilcoxon_p_share'], '.3f')});  margin {x['mean_diff_margin']:+.2f} "
                  f"(p = {aa.fmt(x['wilcoxon_p_margin'], '.3f')})")
    print(f'\nNote: {len(readable)} layers are tested; treat single-layer p-values as exploratory.')
    print(f'Wrote {out}/lens_profile.csv, lens_tests.csv, lens_summary.json')


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('--run', required=True)
    p.add_argument('--min-mass', type=float, default=0.05,
                   help='a layer is readable if its median probability on the two digits at the initial answer '
                        'is at least this')
    main(p.parse_args())
