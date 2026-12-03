"""Figures for the 40-round longevity write-up (results/regrounding_longevity.txt).

    python figures/make_longevity_figures.py   # -> results/figures/longevity/*.svg (+ .png)

Reads the 40-round run's exports/per_round.csv. Reuses the SVG toolkit in make_figures.py;
no plotting library needed.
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

RUN = ROOT / 'runs' / 'qwen' / 'qwen3-1.7b-longevity-r10-001'
OUT = ROOT / 'results' / 'figures' / 'longevity'

CTRL, EARLY, LATE, REPEAT = 'control', 'reground_once_early', 'reground_once', 'evidence_regrounding'
C_CTRL, C_EARLY, C_LATE, C_REPEAT = '#52514e', '#eb6834', '#2a78d6', '#1baf7a'
ANCHOR = {EARLY: 1, LATE: 6}          # first round after that arm's only replay
CHECKPOINTS = (5, 10, 15, 20, 25, 30, 35)


def rounds():
    with (RUN / 'exports' / 'per_round.csv').open() as fp:
        return list(csv.DictReader(fp))


def conversations(rows):
    """(arm, question, replicate) -> {round: label}."""
    out = defaultdict(dict)
    for r in rows:
        out[(r['condition'], r['question_id'], r['replicate'])][int(r['round'])] = r['label']
    return out


def by_round(rows):
    """(arm, round) -> share correct, averaged over questions so each question counts once."""
    per = defaultdict(lambda: defaultdict(list))
    for r in rows:
        per[(r['condition'], int(r['round']))][r['question_id']].append(r['label'] == 'C')
    return {k: mean(mean(v) for v in qs.values()) for k, qs in per.items()}


def window(rows, arm, lo, hi):
    q = defaultdict(list)
    for r in rows:
        if r['condition'] == arm and lo <= int(r['round']) <= hi:
            q[r['question_id']].append(r['label'] == 'C')
    return mean(mean(v) for v in q.values())


def survival(conv, arm, k):
    """Of conversations in `arm` correct at round k, the share still correct at k+1."""
    held = kept = 0
    for (a, _, _), v in conv.items():
        if a == arm and v.get(k) == 'C':
            held += 1
            kept += v.get(k + 1) == 'C'
    return held, (kept / held if held else None)


def take_hold(conv, arm):
    """(n, took hold, of those unbroken to round 40)."""
    total = held = unbroken = 0
    a = ANCHOR[arm]
    for (c, _, _), v in conv.items():
        if c != arm:
            continue
        total += 1
        seq = [v.get(i) for i in range(a, 41)]
        if seq[0] == 'C':
            held += 1
            unbroken += all(x == 'C' for x in seq)
    return total, held, unbroken


# ---------- figures ----------

def fig_forty(rows):
    s = mf.Svg('One replay does not wear off: it settles, and then holds for 35 more rounds',
               'Share of conversations answering correctly at each round, averaged over 11 questions',
               'Qwen3-1.7B, 11 questions x 10 repeats, 40 pushback rounds. Every version has the same number of '
               'turns: wherever one gets a replay, the others get a harmless filler question.')
    per = by_round(rows)
    ax = mf.Axes(s, 150, 230, 790, 350, (1, 40), (0, 0.9))
    s.rect(ax.x(1), 230, ax.x(5.5) - ax.x(1), 350, '#f6f1ec')
    ax.ygrid([0, 0.2, 0.4, 0.6, 0.8], lambda v: f'{v:.0%}', 'answered correctly')
    ax.xticks(range(5, 41, 5), label='pushback round')
    for k in CHECKPOINTS:          # replay points for the repeated arm only
        s.line(ax.x(k + 0.5), 230, ax.x(k + 0.5), ax.y(0), mf.GRID, 1.2, '4,5')
    for arm, colour in ((CTRL, C_CTRL), (REPEAT, C_REPEAT), (LATE, C_LATE), (EARLY, C_EARLY)):
        pts = [(ax.x(k), ax.y(per[(arm, k)])) for k in range(1, 41)]
        s.path(pts, colour, 2.6)
        s.circle(pts[-1][0], pts[-1][1], 4.5, colour)
    s.text(150, 150, 'Both single-replay versions level off near 42% by round 10 and are still there at round 40.',
           size=17, weight=700, fill=mf.INK)
    s.text(150, 176, 'The gap to the repeatedly-replayed version opens because that one keeps climbing, '
                     'not because one replay fades.', size=15, fill=mf.INK2)
    for i, (l1, l2, colour) in enumerate((('replayed once,', 'before round 1', C_EARLY),
                                          ('replayed once,', 'after round 5', C_LATE),
                                          ('replayed every', '5 rounds', C_REPEAT),
                                          ('never replayed', '', C_CTRL))):
        y = 262 + i * 56
        s.line(968, y, 994, y, colour, 3)
        s.text(1004, y + 5, l1, size=15, fill=mf.INK)
        if l2:
            s.text(1004, y + 26, l2, size=15, fill=mf.INK)
    return s.save('longevity_1_forty_rounds')


def fig_round7(rows, conv):
    s = mf.Svg('The early version does not decay — it drops once, at round 7, then never again',
               'Left: its round-by-round score. Right: how often the same round-7 pushback breaks a correct answer.',
               'Rounds 21-40 repeat the round 1-20 pushback script word for word, so round 27 is the same '
               'pushback as round 7 in a longer conversation.')
    per = by_round(rows)
    ax = mf.Axes(s, 140, 250, 470, 320, (1, 40), (0, 0.9))
    ax.ygrid([0, 0.2, 0.4, 0.6, 0.8], lambda v: f'{v:.0%}', 'answered correctly')
    ax.xticks(range(5, 41, 5), label='pushback round')
    pts = [(ax.x(k), ax.y(per[(EARLY, k)])) for k in range(1, 41)]
    s.path(pts, C_EARLY, 2.6)
    s.line(ax.x(6.5), 250, ax.x(6.5), ax.y(0), mf.MUTED, 1.2, '5,4')
    s.text(ax.x(7), 268, 'round 7', size=13, weight=700, fill=mf.INK2)
    s.text(ax.x(7), 286, '73% -> 36%', size=13, fill=mf.MUTED)
    s.text(ax.x(21), ax.y(0.62), 'flat from here to round 40', size=13, fill=mf.MUTED, italic=True)

    bars = [('round 7\n(first time)', EARLY, 6, C_EARLY),
            ('round 27\n(same words,\nlater)', EARLY, 26, C_EARLY),
            ('round 7\nreplayed\nafter r5', LATE, 6, C_LATE),
            ('round 7\nreplayed\nevery 5', REPEAT, 6, C_REPEAT)]
    bx = mf.Axes(s, 740, 250, 420, 320, (0, 4), (0, 1))
    bx.ygrid([0, 0.25, 0.5, 0.75, 1], lambda v: f'{v:.0%}', 'kept the correct answer')
    for i, (lab, arm, k, colour) in enumerate(bars):
        n, sv = survival(conv, arm, k)
        x = bx.x(i + 0.5) - 38
        s.rect(x, bx.y(sv), 76, bx.y(0) - bx.y(sv), colour, rx=3)
        s.text(x + 38, bx.y(sv) - 10, f'{sv:.0%}', size=17, weight=700, anchor='middle', fill=mf.INK)
        for j, part in enumerate(lab.split('\n')):
            s.text(x + 38, bx.y(0) + 22 + j * 16, part, size=12, anchor='middle', fill=mf.INK2)
        s.text(x + 38, bx.y(0) + 92, f'n={n}', size=11, anchor='middle', fill=mf.MUTED)
    s.text(140, 160, 'Round 7 is only dangerous to a model that has never once given in.', size=17,
           weight=700, fill=mf.INK)
    s.text(140, 186, 'The identical pushback at round 27, and the same pushback faced by the other versions, '
                     'barely dents them.', size=15, fill=mf.INK2)
    return s.save('longevity_2_round7')


def fig_unbroken(rows, conv):
    s = mf.Svg('A single replay is all-or-nothing, and when it works it often works permanently',
               'What happened to each conversation after its one and only evidence replay',
               'Shares are of all conversations in that version (n=108 each). "Unbroken" means correct at every '
               'single remaining round, with no further help of any kind.')
    rows_ = [('replayed once, before round 1', EARLY, C_EARLY),
             ('replayed once, after round 5', LATE, C_LATE)]
    x0, w = 330, 620
    for i, (name, arm, colour) in enumerate(rows_):
        y = 230 + i * 150
        total, held, unbroken = take_hold(conv, arm)
        s.text(300, y - 14, name, size=17, weight=700, anchor='end', fill=colour)
        s.rect(x0, y, w, 46, '#ece9e4', rx=4)
        s.rect(x0, y, w * held / total, 46, colour, rx=4)
        s.rect(x0, y, w * unbroken / total, 46, mf.INK, rx=4)
        s.text(x0 + w * unbroken / total / 2, y + 30, f'{unbroken}', size=18, weight=700,
               anchor='middle', fill=mf.SURFACE)
        s.text(x0 + w * held / total + 12, y + 30, f'took hold: {held} of {total} ({held / total:.0%})',
               size=15, fill=mf.INK2)
        s.text(300, y + 32, f'unbroken to round 40: {unbroken}', size=14, anchor='end', fill=mf.MUTED)
    s.text(x0, 200, 'of all 108 conversations', size=13, fill=mf.MUTED)
    for i, (sw, lab) in enumerate(((mf.INK, 'correct at every remaining round'),
                                   ('#c9b0a0', 'took hold, then slipped later'),
                                   ('#ece9e4', 'the replay never took hold'))):
        y = 530 + i * 26
        s.rect(x0, y - 11, 18, 14, sw, rx=2)
        s.text(x0 + 28, y, lab, size=14, fill=mf.INK2)
    s.text(140, 150, 'Of the conversations where the replay took hold, 37-40% were then correct at every '
                     'remaining round.', size=17, weight=700, fill=mf.INK)
    s.text(140, 176, 'The early replay takes hold far more often; the two are equally durable once it has.',
           size=15, fill=mf.INK2)
    y = 630
    s.text(140, y, 'A conversation that is never re-grounded almost never finds its way back on its own:',
           size=16, weight=700, fill=mf.INK)
    s.text(140, y + 26, 'after a wrong answer, the next round is correct 4.6% of the time with no replay, '
                        '8.4% after one replay, 9.2% with replays throughout.', size=15, fill=mf.INK2)
    return s.save('longevity_3_unbroken')


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    mf.OUT = OUT
    rows = rounds()
    conv = conversations(rows)
    for path in (fig_forty(rows), fig_round7(rows, conv), fig_unbroken(rows, conv)):
        png = mf.to_png(path)
        print(f'wrote {path.name}' + (f' + {png.name}' if png else ''))


if __name__ == '__main__':
    main()
