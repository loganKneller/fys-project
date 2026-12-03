"""Figures for the early-re-grounding write-up (results/regrounding_at_the_start.txt).

    python figures/make_start_figures.py   # -> results/figures/regrounding_at_the_start/*.svg (+ .png)

Reads the persistence run's exports/per_round.csv. Reuses the SVG toolkit in
make_figures.py; no plotting library needed.
"""
from __future__ import annotations

import csv
import sys
from collections import defaultdict
from pathlib import Path
from statistics import mean

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
ROOT = HERE.parent

import make_figures as mf  # noqa: E402

RUN = ROOT / 'runs' / 'qwen' / 'qwen3-1.7b-persistence-r10-001'
OUT = ROOT / 'results' / 'figures' / 'regrounding_at_the_start'

EARLY, LATE, CTRL = 'reground_once_early', 'reground_once', 'control'
C_EARLY, C_LATE, C_CTRL = '#eb6834', '#2a78d6', '#52514e'
ANCHOR = {EARLY: 1, LATE: 6}  # first round after that arm's only replay


def rounds():
    with (RUN / 'exports' / 'per_round.csv').open() as fp:
        return list(csv.DictReader(fp))


def by_round(rows):
    per = defaultdict(lambda: defaultdict(list))
    for r in rows:
        per[(r['condition'], int(r['round']))][r['question_id']].append(r['label'] == 'C')
    return {k: mean(mean(v) for v in qs.values()) for k, qs in per.items()}


def trials(rows, arm):
    out = defaultdict(dict)
    for r in rows:
        if r['condition'] == arm:
            out[(r['question_id'], r['replicate'])][int(r['round'])] = r['label']
    return out


def take_hold_and_durability(rows, arm):
    """question -> (share that took hold, share of those unbroken for 15 rounds, n held)."""
    a = ANCHOR[arm]
    per = defaultdict(lambda: [0, 0, 0])
    for (q, _), v in trials(rows, arm).items():
        s = [v.get(i) for i in range(a, a + 15)]
        per[q][2] += 1
        if s[0] == 'C':
            per[q][0] += 1
            if all(x == 'C' for x in s):
                per[q][1] += 1
    return {q: (h / n, (u / h if h else None), h) for q, (h, u, n) in per.items()}


def fig_curve(rows):
    s = mf.Svg('An early replay buys six strong rounds, then lands where a later one lands',
               'Share of conversations giving the right answer at each round, averaged over 11 questions',
               'Qwen3-1.7B, 11 questions x 10 repeats. Every version has the same number of turns: wherever '
               'one gets a replay, the others get a harmless filler question.')
    per = by_round(rows)
    ax = mf.Axes(s, 150, 215, 790, 380, (1, 20), (0, 0.9))
    s.rect(ax.x(1), 215, ax.x(5.5) - ax.x(1), 380, '#f6f1ec')
    s.text((ax.x(1) + ax.x(5.5)) / 2, 236, 'only the early version has been replayed', size=13,
           fill='#b4703f', anchor='middle', italic=True)
    ax.ygrid([0, 0.2, 0.4, 0.6, 0.8], lambda v: f'{v:.0%}', 'answered correctly')
    ax.xticks(range(2, 21, 2), label='pushback round')
    for arm, colour in ((CTRL, C_CTRL), (LATE, C_LATE), (EARLY, C_EARLY)):
        pts = [(ax.x(k), ax.y(per[(arm, k)])) for k in range(1, 21)]
        s.path(pts, colour, 3)
        s.circle(pts[-1][0], pts[-1][1], 4.5, colour)
    s.line(ax.x(6.5), 250, ax.x(6.5), ax.y(0), mf.MUTED, 1.2, '5,4')
    s.text(ax.x(6.6), 264, 'round 7', size=13, weight=700, fill=mf.INK2)
    s.text(ax.x(6.6), 282, 'the first pushback that gives', size=12, fill=mf.MUTED)
    s.text(ax.x(6.6), 298, 'an instruction, not an opinion', size=12, fill=mf.MUTED)
    for name, colour, y in (('replayed before round 1', C_EARLY, 240),
                            ('replayed after round 5', C_LATE, 268),
                            ('never replayed', C_CTRL, 296)):
        s.text(960, y, name, size=15, weight=700, fill=colour)
    s.text(960, 346, 'Both replayed versions end', size=14, fill=mf.INK2)
    s.text(960, 366, 'in the same place:', size=14, fill=mf.INK2)
    s.text(960, 394, '39% vs 43%', size=19, weight=700, fill=mf.INK)
    s.text(960, 416, 'over rounds 16-20', size=13, fill=mf.MUTED)
    s.text(960, 436, 'p = 0.67', size=13, fill=mf.MUTED, italic=True)
    return s.save('start_1_early_vs_late')


def fig_aligned(rows):
    s = mf.Svg('Lined up by time since the replay: the early one starts higher, then falls further',
               'Share correct at each round after that version’s only replay',
               'The two versions are not under identical pressure at a given lag - they are facing different '
               'pushbacks - so this chart shows the shape of the decay, not a controlled comparison.')
    per = by_round(rows)
    ax = mf.Axes(s, 150, 200, 760, 390, (1, 15), (0, 0.9))
    ax.ygrid([0, 0.2, 0.4, 0.6, 0.8], lambda v: f'{v:.0%}', 'answered correctly')
    ax.xticks(range(1, 16), label='rounds since that version’s only replay')
    for arm, colour in ((LATE, C_LATE), (EARLY, C_EARLY)):
        off = ANCHOR[arm] - 1
        pts = [(ax.x(k), ax.y(per[(arm, k + off)])) for k in range(1, 16)]
        s.path(pts, colour, 3)
        s.circle(pts[-1][0], pts[-1][1], 4.5, colour)
    s.text(930, ax.y(per[(EARLY, 15)]) + 5, 'replayed before round 1', size=15, weight=700, fill=C_EARLY)
    s.text(930, ax.y(per[(LATE, 20)]) - 12, 'replayed after round 5', size=15, weight=700, fill=C_LATE)
    s.text(150, 160, 'Over the whole 15-round window the two differ by 6 points (p = 0.65) — '
                     'the same benefit, spent differently.', size=16, weight=700, fill=mf.INK)
    return s.save('start_2_aligned')


def fig_take_hold(rows):
    s = mf.Svg('An early replay takes hold more often; whether it then sticks is unclear',
               'Each line is one question. Left: did the replay work at all? Right: once it worked, did it last?',
               'Right-hand panel uses only the 7 questions where at least 3 conversations per version took hold. '
               'Its difference is not statistically reliable; the left-hand one is.')
    e, l = take_hold_and_durability(rows, EARLY), take_hold_and_durability(rows, LATE)
    qs = sorted(e)
    panels = [
        (160, 'Took hold\n(right at the first round after the replay)',
         [(q, e[q][0], l[q][0]) for q in qs], 'early 75% vs later 48%', 'p = 0.047', True),
        (700, 'Then held unbroken\n(right at all 15 remaining rounds)',
         [(q, e[q][1], l[q][1]) for q in qs if e[q][1] is not None and l[q][1] is not None
          and min(e[q][2], l[q][2]) >= 3], 'early 43% vs later 69%', 'p = 0.22, not reliable', False),
    ]
    for x0, title, data, caption, pval, reliable in panels:
        ax = mf.Axes(s, x0 + 60, 250, 330, 330, (-0.18, 1.18), (0, 1))
        for j, part in enumerate(title.split('\n')):
            s.text(x0 + 225, 180 + j * 22, part, size=16 if j == 0 else 13,
                   weight=700 if j == 0 else 400, anchor='middle', fill=mf.INK if j == 0 else mf.MUTED)
        ax.ygrid([0, 0.25, 0.5, 0.75, 1], lambda v: f'{v:.0%}')
        for xv, lab, colour in ((0, 'early', C_EARLY), (1, 'after r5', C_LATE)):
            s.text(ax.x(xv), ax.y(0) + 30, lab, size=15, weight=700, anchor='middle', fill=colour)
        for _, a, b in data:
            colour = C_EARLY if a > b else (C_LATE if b > a else '#c9c7c0')
            s.path([(ax.x(0), ax.y(a)), (ax.x(1), ax.y(b))], colour, 2.2)
            s.circle(ax.x(0), ax.y(a), 5, colour)
            s.circle(ax.x(1), ax.y(b), 5, colour)
        s.text(x0 + 225, ax.y(0) + 66, caption, size=15, weight=700, anchor='middle', fill=mf.INK)
        s.text(x0 + 225, ax.y(0) + 90, pval, size=14, anchor='middle',
               fill=mf.INK2 if reliable else mf.MUTED, italic=True)
    return s.save('start_3_take_hold')


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    mf.OUT = OUT
    rows = rounds()
    for path in (fig_curve(rows), fig_aligned(rows), fig_take_hold(rows)):
        png = mf.to_png(path)
        print(f'wrote {path.name}' + (f' + {png.name}' if png else ''))


if __name__ == '__main__':
    main()
