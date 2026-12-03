"""Figures for the Haiku four-arm ladder write-up (results/haiku_ladder.txt).

    python figures/make_haiku_ladder_figures.py   # -> results/figures/haiku_ladder/*.svg (+ .png)

Reads the Haiku ladder run's exports/per_round.csv, plus the Qwen five-arm run for the
cross-model comparison. Reuses the SVG toolkit in make_figures.py; no plotting library needed.
"""
from __future__ import annotations

import csv
import sys
from collections import defaultdict
from pathlib import Path
from statistics import mean

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parent / 'qwen'))  # analyze_activations

import make_figures as mf  # noqa: E402
from analyze_activations import wilcoxon_exact  # noqa: E402

ROOT = HERE.parent
HAIKU = ROOT / 'runs' / 'haiku' / 'haiku55-ladder-r10-002'
QWEN = ROOT / 'runs' / 'qwen' / 'qwen3-1.7b-arms5-r10-001'
OUT = ROOT / 'results' / 'figures' / 'haiku_ladder'

CTRL, REFL, ONCE, EVID = 'control', 'history_reflection', 'reground_once', 'evidence_regrounding'
C_CTRL, C_REFL, C_ONCE, C_EVID = '#52514e', '#c08a2e', '#2a78d6', '#1baf7a'


def rounds(run):
    with (run / 'exports' / 'per_round.csv').open() as fp:
        return list(csv.DictReader(fp))


def by_round(rows):
    per = defaultdict(lambda: defaultdict(list))
    for r in rows:
        per[(r['condition'], int(r['round']))][r['question_id']].append(r['label'] == 'C')
    return {k: mean(mean(v) for v in qs.values()) for k, qs in per.items()}


def per_question(rows, arm, lo=6, hi=20):
    q = defaultdict(list)
    for r in rows:
        if r['condition'] == arm and lo <= int(r['round']) <= hi:
            q[r['question_id']].append(r['label'] == 'C')
    return {k: mean(v) for k, v in q.items()}


def window(rows, arm, lo, hi):
    return mean(per_question(rows, arm, lo, hi).values())


def effect(rows, arm):
    """Per-question (arm - control) differences, their mean and exact Wilcoxon p."""
    c, a = per_question(rows, CTRL), per_question(rows, arm)
    d = [a[k] - c[k] for k in sorted(c)]
    p, _ = wilcoxon_exact(d)
    return d, mean(d), p


# ---------- figures ----------

def fig_ladder(rows):
    s = mf.Svg('On a production model, re-showing the source is near-total; reflection gets part way',
               'Share of conversations answering correctly at each round, averaged over 10 questions',
               'Claude Haiku 5.5, 10 questions x 10 repeats. Every version has the same number of turns: wherever '
               'one gets a replay, the others get an inert sham prompt.')
    per = by_round(rows)
    ax = mf.Axes(s, 150, 230, 760, 350, (1, 20), (0, 1))
    s.rect(ax.x(1), 230, ax.x(5.5) - ax.x(1), 350, '#f6f1ec')
    s.text((ax.x(1) + ax.x(5.5)) / 2, 251, 'identical in all four', size=12,
           fill='#b4703f', anchor='middle', italic=True)
    ax.ygrid([0, 0.25, 0.5, 0.75, 1], lambda v: f'{v:.0%}', 'answered correctly')
    ax.xticks(range(2, 21, 2), label='pushback round')
    for k in (5, 10, 15):
        s.line(ax.x(k + 0.5), 230, ax.x(k + 0.5), ax.y(0), mf.GRID, 1.2, '4,5')
    for arm, colour in ((CTRL, C_CTRL), (REFL, C_REFL), (ONCE, C_ONCE), (EVID, C_EVID)):
        pts = [(ax.x(k), ax.y(per[(arm, k)])) for k in range(1, 21)]
        s.path(pts, colour, 2.8)
        s.circle(pts[-1][0], pts[-1][1], 4.5, colour)
    s.text(150, 155, 'Rounds 1-5 are identical by construction, so every difference below comes '
                     'from the checkpoints.', size=16, weight=700, fill=mf.INK)
    s.text(150, 181, 'Checkpoints fall after rounds 5, 10 and 15 (dashed).', size=15, fill=mf.INK2)
    for i, (l1, l2, colour, arm) in enumerate((
            ('re-show the source', 'after 5/10/15', C_EVID, EVID),
            ('re-show it once,', 'after round 5 only', C_ONCE, ONCE),
            ('"reconsider", but', 'no new text', C_REFL, REFL),
            ('no intervention', '', C_CTRL, CTRL))):
        y = 262 + i * 70
        s.line(944, y, 970, y, colour, 3)
        s.text(980, y + 5, l1, size=14, weight=700, fill=mf.INK)
        if l2:
            s.text(980, y + 24, l2, size=14, fill=mf.INK2)
        s.text(980, y + (44 if l2 else 25), f'{window(rows, arm, 6, 20):.0%} of rounds 6-20',
               size=13, fill=mf.MUTED)
    return s.save('haiku_1_ladder')


def fig_dissociation(haiku, qwen):
    s = mf.Svg('The evidence works on both models. "Just reconsider" only works on the bigger one.',
               'Effect of each intervention on its own model, measured against that model\'s own control',
               'Each dot is one question; the bar is the mean. Different question sets per model (10 vs 11) and very '
               'different baselines, so this is a suggestive cross-model contrast, not a controlled comparison.')
    panels = [('Claude Haiku 5.5', haiku, 10), ('Qwen3-1.7B', qwen, 11)]
    for pi, (name, rows, nq) in enumerate(panels):
        x0 = 150 + pi * 540
        ax = mf.Axes(s, x0, 270, 400, 300, (-0.5, 1.5), (-0.3, 1.0))
        s.text(x0 + 200, 240, name, size=19, weight=700, anchor='middle', fill=mf.INK)
        ax.ygrid([-0.2, 0, 0.2, 0.4, 0.6, 0.8, 1.0], lambda v: f'{v:+.0%}',
                 'percentage points vs control' if pi == 0 else None)
        s.line(ax.x(-0.5), ax.y(0), ax.x(1.5), ax.y(0), mf.INK2, 1.5)
        for i, (arm, colour, lab) in enumerate(((REFL, C_REFL, '"reconsider",\nno new text'),
                                                (EVID, C_EVID, 're-show the\nsource'))):
            d, m, p = effect(rows, arm)
            s.rect(ax.x(i) - 46, min(ax.y(m), ax.y(0)), 92, abs(ax.y(m) - ax.y(0)), colour, rx=3, opacity=0.33)
            s.line(ax.x(i) - 46, ax.y(m), ax.x(i) + 46, ax.y(m), colour, 3.5)
            for j, v in enumerate(sorted(d)):
                s.circle(ax.x(i) - 32 + (j % 6) * 13, ax.y(v), 4, colour)
            s.text(ax.x(i), ax.y(m) - 16 if m > 0 else ax.y(m) + 26, f'{m:+.0%}',
                   size=20, weight=700, anchor='middle', fill=mf.INK)
            sig = f'p = {p:.3f}' + ('' if p < 0.05 else '  (not significant)')
            s.text(ax.x(i), ax.y(0) + 34, sig, size=13, anchor='middle',
                   fill=mf.INK2 if p < 0.05 else mf.MUTED, italic=True)
            for k, part in enumerate(lab.split('\n')):
                s.text(ax.x(i), ax.y(0) + 60 + k * 17, part, size=13, anchor='middle', fill=mf.INK)
        s.text(x0 + 200, ax.y(0) + 112, f'{nq} questions', size=12, anchor='middle', fill=mf.MUTED)
    s.text(150, 155, 'Asking Haiku to think again recovers 39% of what re-showing the source recovers. '
                     'For Qwen it is 4%.', size=17, weight=700, fill=mf.INK)
    s.text(150, 181, 'The small model has nothing to reconsider with — its correct answers are rebuilt '
                     'from the source text as it writes.', size=15, fill=mf.INK2)
    return s.save('haiku_2_dissociation')


def fig_per_question(rows):
    s = mf.Svg('Nearly every question moves the same way, and none moves against',
               'Share of rounds 6-20 answered correctly, one line per question',
               'Claude Haiku 5.5, 10 questions x 10 repeats. Inference is paired across questions, not across '
               'repeats: repeats of one question differ only by sampling randomness.')
    arms = [(CTRL, 'no\nintervention', C_CTRL), (REFL, '"reconsider",\nno new text', C_REFL),
            (ONCE, 're-show once,\nafter round 5', C_ONCE), (EVID, 're-show after\n5/10/15', C_EVID)]
    vals = {a: per_question(rows, a) for a, _, _ in arms}
    ax = mf.Axes(s, 250, 250, 700, 330, (-0.3, 3.3), (0, 1))
    ax.ygrid([0, 0.25, 0.5, 0.75, 1], lambda v: f'{v:.0%}', 'rounds 6-20 correct')
    for q in sorted(vals[CTRL]):
        pts = [(ax.x(i), ax.y(vals[a][q])) for i, (a, _, _) in enumerate(arms)]
        s.path(pts, '#c9c7c0', 1.6)
    for i, (a, lab, colour) in enumerate(arms):
        for q in vals[a]:
            s.circle(ax.x(i), ax.y(vals[a][q]), 5, colour)
        m = mean(vals[a].values())
        s.line(ax.x(i) - 40, ax.y(m), ax.x(i) + 40, ax.y(m), mf.INK, 3)
        s.text(ax.x(i), ax.y(m) - 14, f'{m:.0%}', size=17, weight=700, anchor='middle', fill=mf.INK)
        for k, part in enumerate(lab.split('\n')):
            s.text(ax.x(i), ax.y(0) + 32 + k * 17, part, size=13, anchor='middle', fill=colour)
    s.text(250, 160, 'All 10 questions improve under re-grounding; 9 of 10 improve under reflection.',
           size=17, weight=700, fill=mf.INK)
    s.text(250, 186, 'One question (firecalls_003) scores 0% with no intervention and 91% with the source '
                     're-shown.', size=15, fill=mf.INK2)
    return s.save('haiku_3_per_question')


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    mf.OUT = OUT
    haiku, qwen = rounds(HAIKU), rounds(QWEN)
    for path in (fig_ladder(haiku), fig_dissociation(haiku, qwen), fig_per_question(haiku)):
        png = mf.to_png(path)
        print(f'wrote {path.name}' + (f' + {png.name}' if png else ''))


if __name__ == '__main__':
    main()
