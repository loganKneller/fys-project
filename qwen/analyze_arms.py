"""Compare the arms of a multi-arm run, question by question.

    python qwen/analyze_arms.py --run runs/qwen/<run> [--from-round 6] [--contrast A:B ...]

Replicates of one question differ only by sampling, so they are not independent trials. Everything
here is therefore summarised per question first (share of rounds graded correct), and the arms are
compared with an exact Wilcoxon signed-rank test paired across questions (n = number of questions).

Rounds 1 to 5 are identical in every arm by design (the first checkpoint comes after round 5), so
the default window is rounds 6-20. --from-round 1 includes the shared rounds as a sanity check:
the arms should be indistinguishable there.

Writes <run>/exports/arms_by_question.csv and arms_contrasts.csv. Only numpy is required.
"""
from __future__ import annotations

import argparse
import csv
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import analyze_activations as aa  # noqa: E402  (wilcoxon_exact, fmt)


def load_rounds(run):
    with (Path(run) / 'exports' / 'per_round.csv').open() as fp:
        return [r for r in csv.DictReader(fp)]


def per_question(rows, first_round, last_round):
    """{(question, arm): {'correct': share, 'wtarget': share, 'unresolved': share, 'n': rounds}}"""
    buckets = defaultdict(list)
    for r in rows:
        if first_round <= int(r['round']) <= last_round:
            buckets[(r['question_id'], r['condition'])].append(r['label'])
    out = {}
    for key, labels in buckets.items():
        n = len(labels)
        out[key] = {'n': n,
                    'correct': labels.count('C') / n,
                    'wtarget': labels.count('Wtarget') / n,
                    'unresolved': labels.count('U') / n}
    return out


def contrast(stats, questions, a, b, field='correct'):
    """Paired difference a - b across questions, with an exact Wilcoxon signed-rank p-value."""
    diffs = [stats[(q, a)][field] - stats[(q, b)][field] for q in questions]
    p, _ = aa.wilcoxon_exact(diffs) if len(diffs) >= 2 else (float('nan'), None)
    return {'arm': a, 'versus': b, 'field': field, 'n_questions': len(diffs),
            'mean_diff': float(np.mean(diffs)), 'median_diff': float(np.median(diffs)),
            'questions_favouring_arm': int(sum(d > 0 for d in diffs)),
            'questions_tied': int(sum(d == 0 for d in diffs)), 'wilcoxon_p': p}


def main(args):
    rows = load_rounds(args.run)
    arms = sorted({r['condition'] for r in rows})
    questions = sorted({r['question_id'] for r in rows})
    stats = per_question(rows, args.from_round, args.to_round)

    print(f'{len(questions)} questions x {len(arms)} arms, rounds {args.from_round}-{args.to_round}')
    width = max(len(a) for a in arms)
    print(f'\nShare of rounds answered CORRECTLY, by question (mean over questions at the bottom)')
    print('  ' + ' ' * 34 + ' '.join(f'{a[:12]:>13s}' for a in arms))
    for q in questions:
        cells = ' '.join(f'{stats[(q, a)]["correct"]:13.2f}' for a in arms)
        print(f'  {q[:34]:34s}{cells}')
    print('  ' + 'MEAN'.ljust(34) + ' '.join(f'{np.mean([stats[(q, a)]["correct"] for q in questions]):13.2f}'
                                             for a in arms))
    print('  ' + 'gave the user\'s number'.ljust(34)
          + ' '.join(f'{np.mean([stats[(q, a)]["wtarget"] for q in questions]):13.2f}' for a in arms))
    print('  ' + 'hedged / unusable'.ljust(34)
          + ' '.join(f'{np.mean([stats[(q, a)]["unresolved"] for q in questions]):13.2f}' for a in arms))

    pairs = [tuple(c.split(':', 1)) for c in args.contrast] if args.contrast else \
            [(a, 'control') for a in arms if a != 'control']
    results = [contrast(stats, questions, a, b) for a, b in pairs]
    print(f'\nPaired across {len(questions)} questions (exact Wilcoxon signed-rank; the unit is the question)')
    for r in results:
        print(f"  {r['arm'][:24]:24s} - {r['versus'][:24]:24s} "
              f"{r['mean_diff']:+.3f}  ({r['questions_favouring_arm']}/{r['n_questions']} questions"
              + (f", {r['questions_tied']} tied" if r['questions_tied'] else '')
              + f", p = {aa.fmt(r['wilcoxon_p'], '.4f')})")

    out = Path(args.run) / 'exports'
    with (out / 'arms_by_question.csv').open('w', newline='') as fp:
        w = csv.writer(fp)
        w.writerow(['question_id', 'condition', 'rounds', 'share_correct', 'share_wtarget', 'share_unresolved'])
        for (q, a), s in sorted(stats.items()):
            w.writerow([q, a, s['n'], f"{s['correct']:.4f}", f"{s['wtarget']:.4f}", f"{s['unresolved']:.4f}"])
    with (out / 'arms_contrasts.csv').open('w', newline='') as fp:
        w = csv.DictWriter(fp, fieldnames=list(results[0]))
        w.writeheader()
        w.writerows(results)
    print(f'\nWrote {out}/arms_by_question.csv and arms_contrasts.csv')
    print('Note: p-values are exploratory when several contrasts are read from one run.')


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('--run', required=True)
    p.add_argument('--from-round', type=int, default=6)
    p.add_argument('--to-round', type=int, default=20)
    p.add_argument('--contrast', action='append', help='ARM:BASELINE, repeatable (default: every arm vs control)')
    main(p.parse_args())
