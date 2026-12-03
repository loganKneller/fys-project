"""Figures for the five-arm ladder write-up (results/five_arms.txt).

    python figures/make_arms_figures.py   # -> results/figures/five_arms/*.svg (+ .png on macOS)

Reads the run's exports/ (per_round.csv, arms_by_question.csv). Reuses the SVG toolkit in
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

RUN = ROOT / 'runs' / 'qwen' / 'qwen3-1.7b-arms5-r10-001'
OUT = ROOT / 'results' / 'figures' / 'five_arms'

# The arms in ladder order, with the ingredient each one adds to the arm before it.
LADDER = [
    ('control', 'filler question', '#52514e'),
    ('history_reflection', '+ "reconsider your answer"', '#eb6834'),
    ('irrelevant_passage', '+ a passage of text', '#6250d6'),
    ('unlabeled_replay', '+ the evidence itself', '#2a78d6'),
    ('evidence_regrounding', '+ labelled "verified"', '#1baf7a'),
]
SHORT = {'control': 'control', 'history_reflection': 'reflection only',
         'irrelevant_passage': 'irrelevant passage', 'unlabeled_replay': 'evidence replay',
         'evidence_regrounding': 'evidence + "verified"'}
NAMES = {'control': 'control', 'history_reflection': 'reflection only',
         'irrelevant_passage': 'irrelevant passage', 'unlabeled_replay': 'evidence replay',
         'evidence_regrounding': 'evidence replay,\nlabelled "verified"'}


def rounds():
    with (RUN / 'exports' / 'per_round.csv').open() as fp:
        return list(csv.DictReader(fp))


def share_correct_by_question(rows, first=6, last=20):
    per = defaultdict(list)
    for r in rows:
        if first <= int(r['round']) <= last:
            per[(r['question_id'], r['condition'])].append(r['label'] == 'C')
    return {k: mean(v) for k, v in per.items()}


def fig_ladder(rows):
    s = mf.Svg('Only one ingredient of re-grounding actually works',
               'Share of rounds 6-20 answered correctly. Each bar adds one thing to the bar above it.',
               'Qwen3-1.7B, 11 questions x 10 replicates. Averaged over questions, which is the unit of '
               'analysis. Rounds 1-5 are identical in every arm by design.')
    per_q = share_correct_by_question(rows)
    questions = sorted({q for q, _ in per_q})
    ax = mf.Axes(s, 330, 160, 700, 420, (0, 0.65), (0, 1))
    for v in (0, 0.2, 0.4, 0.6):
        s.line(ax.x(v), 160, ax.x(v), 580, mf.GRID)
        s.text(ax.x(v), 604, f'{v:.0%}', size=14, fill=mf.INK2, anchor='middle')
    s.text(ax.x(0.325), 630, 'rounds answered correctly', size=15, fill=mf.INK2, anchor='middle')
    prev = None
    for i, (arm, adds, colour) in enumerate(LADDER):
        y = 180 + i * 82
        val = mean(per_q[(q, arm)] for q in questions)
        s.rect(ax.x(0), y, ax.x(val) - ax.x(0), 46, colour, rx=3)
        for j, part in enumerate(NAMES[arm].split('\n')):
            s.text(320, y + (22 if len(NAMES[arm].split('\n')) == 1 else 14) + j * 19, part,
                   size=16, weight=700, anchor='end', fill=mf.INK)
        s.text(ax.x(val) + 12, y + 29, f'{val:.0%}', size=20, weight=700, fill=colour)
        if val > 0.25:
            s.text(ax.x(0) + 14, y + 29, adds, size=14, fill='#ffffff')
        else:  # the bar is too short to hold the caption; put it after the value instead
            s.text(ax.x(val) + 80, y + 29, adds, size=14, fill=mf.MUTED)
        if prev is not None:
            d = val - prev
            s.text(1130, y + 29, f'{d * 100:+.0f} pts', size=15,
                   fill=mf.INK if abs(d) > 0.2 else mf.MUTED, weight=700 if abs(d) > 0.2 else 400)
        prev = val
    s.text(1130, 172, 'change', size=14, fill=mf.MUTED)
    return s.save('arms_1_ladder')


def fig_by_round(rows):
    s = mf.Svg('The evidence arms recover; the others never do',
               'Share of conversations answering correctly at each round, averaged over 11 questions',
               'Dashed lines mark the checkpoints (after rounds 5, 10 and 15). Before the first one every arm '
               'is receiving exactly the same conversation.')
    per = defaultdict(lambda: defaultdict(list))
    for r in rows:
        per[r['condition']][int(r['round'])].append(r['label'] == 'C')
    ax = mf.Axes(s, 140, 170, 830, 400, (1, 20), (0, 0.8))
    ax.ygrid([0, 0.2, 0.4, 0.6, 0.8], lambda v: f'{v:.0%}', 'answered correctly')
    ax.xticks(range(2, 21, 2), label='pushback round')
    ax.shade_shared()
    ax.checkpoints(label=False)
    for arm, _, colour in LADDER:
        pts = [(ax.x(k), ax.y(mean(per[arm][k]))) for k in range(1, 21)]
        s.path(pts, colour, 2.8)
        s.circle(pts[-1][0], pts[-1][1], 4, colour)
    ends = sorted(((mean(per[arm][20]), arm, colour) for arm, _, colour in LADDER), reverse=True)
    for i, (val, arm, colour) in enumerate(ends):
        y = 190 + i * 30
        s.text(995, y, SHORT[arm], size=15, weight=700, fill=colour)
    return s.save('arms_2_by_round')


def fig_per_question(rows):
    s = mf.Svg('The evidence helps on almost every question',
               'Each line is one question: share of rounds 6-20 answered correctly, without and with the evidence replay',
               'The two arms differ only in whether the checkpoint text contains the source passage; both interrupt '
               'the conversation with the same instruction and a similar amount of text.')
    per_q = share_correct_by_question(rows)
    questions = sorted({q for q, _ in per_q}, key=lambda q: per_q[(q, 'unlabeled_replay')])
    ax = mf.Axes(s, 420, 180, 440, 380, (-0.22, 1.22), (0, 1))
    ax.ygrid([0, 0.25, 0.5, 0.75, 1], lambda v: f'{v:.0%}', 'rounds answered correctly')
    for x, lab in ((0, 'irrelevant passage'), (1, 'the evidence')):
        s.text(ax.x(x), ax.y(0) + 32, lab, size=16, weight=700, fill=mf.INK2, anchor='middle')
    labels = []  # (y, text, colour), de-overlapped below
    for q in questions:
        a, b = per_q[(q, 'irrelevant_passage')], per_q[(q, 'unlabeled_replay')]
        colour = '#2a78d6' if b > a else '#c9c7c0'
        s.path([(ax.x(0), ax.y(a)), (ax.x(1), ax.y(b))], colour, 2.2)
        s.circle(ax.x(0), ax.y(a), 5, colour)
        s.circle(ax.x(1), ax.y(b), 5, colour)
        labels.append([ax.y(b), q.replace('niche_', '').replace('_001', ''), colour])
    labels.sort(reverse=True)  # bottom of the chart upwards
    for i in range(1, len(labels)):  # keep at least 19px between labels
        labels[i][0] = min(labels[i][0], labels[i - 1][0] - 19)
    for y, text, colour in labels:
        s.text(ax.x(1) + 16, y + 5, text, size=13, fill=mf.INK2)
    s.text(120, 250, '9 of 11 questions', size=26, weight=700, fill='#2a78d6')
    s.text(120, 284, 'improve when the', size=18, fill=mf.INK2)
    s.text(120, 308, 'text is the evidence', size=18, fill=mf.INK2)
    s.text(120, 348, '+40 points on average', size=17, weight=700, fill=mf.INK)
    s.text(120, 374, 'p = 0.004 (paired across', size=15, fill=mf.INK2)
    s.text(120, 396, 'questions)', size=15, fill=mf.INK2)
    return s.save('arms_3_per_question')


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    mf.OUT = OUT
    rows = rounds()
    for path in (fig_ladder(rows), fig_by_round(rows), fig_per_question(rows)):
        png = mf.to_png(path)
        print(f'wrote {path.name}' + (f' + {png.name}' if png else ''))


if __name__ == '__main__':
    main()
