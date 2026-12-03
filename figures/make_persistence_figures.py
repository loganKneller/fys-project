"""Figures for the persistence write-up (results/regrounding_persistence.txt).

    python figures/make_persistence_figures.py   # -> results/figures/persistence/*.svg (+ .png on macOS)

Reads the run's exports/per_round.csv. Reuses the SVG toolkit in make_figures.py; no
plotting library needed.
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
OUT = ROOT / 'results' / 'figures' / 'persistence'

# arm -> (display name, colour, the rounds after which it gets an evidence replay)
ARMS = [
    ('control', 'never re-grounded', '#52514e', []),
    ('reground_once_early', 'one replay, before any pressure', '#eb6834', [0]),
    ('reground_once', 'one replay, after round 5', '#2a78d6', [5]),
    ('evidence_regrounding', 'replay after rounds 5, 10, 15', '#1baf7a', [5, 10, 15]),
]
SHORT = {'control': 'never', 'reground_once_early': 'one replay, early',
         'reground_once': 'one replay, round 5', 'evidence_regrounding': 'replay x3'}


def rounds():
    with (RUN / 'exports' / 'per_round.csv').open() as fp:
        return list(csv.DictReader(fp))


def by_round(rows):
    """arm -> round -> share correct, averaged over questions (the unit of analysis)."""
    per = defaultdict(lambda: defaultdict(list))
    for r in rows:
        per[(r['condition'], int(r['round']))][r['question_id']].append(r['label'] == 'C')
    out = defaultdict(dict)
    for (arm, rd), qs in per.items():
        out[arm][rd] = mean(mean(v) for v in qs.values())
    return out


def window(rows, arm, first, last):
    per = defaultdict(list)
    for r in rows:
        if r['condition'] == arm and first <= int(r['round']) <= last:
            per[r['question_id']].append(r['label'] == 'C')
    return mean(mean(v) for v in per.values())


def outcomes(rows, arm, anchor):
    """What became of each conversation from `anchor` onwards."""
    tr = defaultdict(dict)
    for r in rows:
        if r['condition'] == arm:
            tr[(r['question_id'], r['replicate'])][int(r['round'])] = r['label']
    c = defaultdict(int)
    for seq in tr.values():
        s = [seq.get(i) for i in range(anchor, 21)]
        if s[0] != 'C':
            c['never'] += 1
        elif all(x == 'C' for x in s):
            c['unbroken'] += 1
        elif s[-1] == 'C':
            c['wavered'] += 1
        else:
            c['lost'] += 1
    return c


def fig_decay(rows):
    s = mf.Svg('One replay keeps working for fifteen more rounds of pressure',
               'Share of conversations giving the right answer at each round, averaged over 11 questions',
               'Qwen3-1.7B, 11 questions x 10 repeats x 4 versions. The never-re-grounded version gets a '
               'harmless filler question wherever the others get a replay, so all four have the same turns.')
    per = by_round(rows)
    ax = mf.Axes(s, 150, 190, 800, 400, (1, 20), (0, 0.9))
    ax.ygrid([0, 0.2, 0.4, 0.6, 0.8], lambda v: f'{v:.0%}', 'answered correctly')
    ax.xticks(range(2, 21, 2), label='pushback round')
    for arm, _, colour, reps in ARMS:
        pts = [(ax.x(k), ax.y(per[arm][k])) for k in range(1, 21)]
        s.path(pts, colour, 2.8)
        for k in reps:  # a tick under the axis marking this arm's replay
            x = ax.x(max(k, 0.6) + 0.5)
            s.line(x, ax.y(0), x, ax.y(0) + 10, colour, 2.5)
        s.circle(pts[-1][0], pts[-1][1], 4.5, colour)
    order = sorted(((per[arm][20], arm, colour) for arm, _, colour, _ in ARMS), reverse=True)
    for i, (_, arm, colour) in enumerate(order):
        name = next(n for a, n, _, _ in ARMS if a == arm)
        s.text(975, 212 + i * 30, name, size=15, weight=700, fill=colour)
    s.text(975, 212 + 4 * 30 + 16, 'ticks below the axis mark', size=13, fill=mf.MUTED, italic=True)
    s.text(975, 212 + 4 * 30 + 34, 'each version’s replays', size=13, fill=mf.MUTED, italic=True)
    s.text(150, 148, 'the blue line barely falls: the single replay at round 5 is still worth '
                     '+35 points at round 20', size=16, weight=700, fill='#2a78d6')
    return s.save('persist_1_decay')


def fig_all_or_nothing(rows):
    s = mf.Svg('The replay either takes hold at once, or not at all',
               'What became of each of the 110 conversations after the first replay (after round 5)',
               'A conversation "took hold" if its very next answer was right. Of those, most then survived '
               'every remaining pushback - with no further help at all in the one-replay version.')
    cats = [('never', 'the replay never took hold - already wrong at the next round', '#c9c7c0'),
            ('lost', 'took hold, then lost it before the end', '#eb6834'),
            ('wavered', 'wavered in the middle, right again at the end', '#f0b429'),
            ('unbroken', 'right at every one of the 15 remaining rounds', '#2a78d6')]
    bars = [('reground_once', 'ONE replay', 'after round 5'),
            ('evidence_regrounding', 'THREE replays', 'after rounds 5, 10, 15')]
    ax = mf.Axes(s, 330, 190, 620, 1, (0, 110), (0, 1))
    for i, (arm, title, sub) in enumerate(bars):
        c = outcomes(rows, arm, 6)
        y = 190 + i * 140
        s.text(310, y + 30, title, size=17, weight=700, anchor='end', fill=mf.INK)
        s.text(310, y + 54, sub, size=14, anchor='end', fill=mf.INK2)
        x = ax.x(0)
        for key, _, colour in cats:
            w = ax.x(c[key]) - ax.x(0)
            if w <= 0:
                continue
            s.rect(x, y, w, 62, colour, rx=2)
            if w > 30:
                s.text(x + w / 2, y + 39, str(c[key]), size=19, weight=700, anchor='middle',
                       fill='#ffffff' if key != 'never' else mf.INK2)
            x += w
        held = c['unbroken'] + c['wavered'] + c['lost']
        s.text(ax.x(110) + 18, y + 27, f'{c["unbroken"] / held:.0%}', size=22, weight=700, fill='#2a78d6')
        s.text(ax.x(110) + 18, y + 50, 'of those that took hold', size=13, fill=mf.INK2)
        s.text(ax.x(110) + 18, y + 68, 'never wavered again', size=13, fill=mf.INK2)
    for i, (_, label, colour) in enumerate(cats):
        yy = 480 + i * 40
        s.rect(330, yy, 22, 22, colour, rx=2)
        s.text(364, yy + 17, label, size=15, fill=mf.INK2)
    s.text(330, 452, 'reading the bars, left to right:', size=14, fill=mf.MUTED, italic=True)
    return s.save('persist_2_all_or_nothing')


def fig_windows(rows):
    s = mf.Svg('Repeating the replay adds a little; the first one does most of the work',
               'Share of rounds answered correctly in each five-round stretch',
               'Both versions are treated identically up to round 10, so the matching bars there are a check '
               'that the machinery is sound. The second and third replays open a gap of about 20 points.')
    wins = [(1, 5), (6, 10), (11, 15), (16, 20)]
    notes = ['neither has\nseen a replay', 'both have seen\nexactly one', 'the x3 version\ngets a 2nd replay',
             'and a 3rd']
    pvals = [None, 'x3 vs one replay: p = 0.38', 'p = 0.006', 'p = 0.004']
    show = [('control', '#52514e'), ('reground_once', '#2a78d6'), ('evidence_regrounding', '#1baf7a')]
    ax = mf.Axes(s, 150, 210, 820, 380, (0, 4), (0, 0.8))
    ax.ygrid([0, 0.2, 0.4, 0.6, 0.8], lambda v: f'{v:.0%}', 'rounds answered correctly')
    gw = 820 / 4
    for i, (a, b) in enumerate(wins):
        cx = ax.x(i) + gw / 2
        s.text(cx, ax.y(0) + 26, f'rounds {a}–{b}', size=15, weight=700, anchor='middle', fill=mf.INK)
        for j, part in enumerate(notes[i].split('\n')):
            s.text(cx, ax.y(0) + 50 + j * 18, part, size=13, anchor='middle', fill=mf.MUTED)
        for k, (arm, colour) in enumerate(show):
            val = window(rows, arm, a, b)
            bx = cx - 84 + k * 58
            s.rect(bx, ax.y(val), 48, ax.y(0) - ax.y(val), colour, rx=2)
            s.text(bx + 24, ax.y(val) - 10, f'{val:.0%}', size=15, weight=700, anchor='middle', fill=colour)
        if pvals[i]:
            s.text(cx, 180, pvals[i], size=14, anchor='middle', fill=mf.MUTED, italic=True)
    mf.legend(s, 150, 150, [('never re-grounded', '#52514e'), ('one replay, round 5', '#2a78d6')])
    mf.legend(s, 470, 150, [('replay x3', '#1baf7a')])
    return s.save('persist_3_windows')


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    mf.OUT = OUT
    rows = rounds()
    for path in (fig_decay(rows), fig_all_or_nothing(rows), fig_windows(rows)):
        png = mf.to_png(path)
        print(f'wrote {path.name}' + (f' + {png.name}' if png else ''))


if __name__ == '__main__':
    main()
