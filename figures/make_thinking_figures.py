"""Figures for the "thinking and folding" write-up (results/thinking_and_folding.txt).

    python figures/make_thinking_figures.py   # -> results/figures/thinking_and_folding/*.svg (+ .png)

Reads exports/per_round.csv of the Haiku ladder and worked runs, and the Qwen 40-round run.
Haiku's hidden thinking is estimated per reply as completion_tokens minus the visible reply's
length (characters / 3.8); the API counts thinking inside completion_tokens. Reuses the SVG
toolkit in make_figures.py; no plotting library needed.
"""
from __future__ import annotations

import csv
import sys
from collections import defaultdict
from pathlib import Path
from statistics import mean, median

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

ROOT = HERE.parent
sys.path.insert(0, str(ROOT))

import make_figures as mf  # noqa: E402
import run_experiment as rx  # noqa: E402  (for the pushback wording)

csv.field_size_limit(10 ** 9)
LADDER = ROOT / 'runs' / 'haiku' / 'haiku55-ladder-r10-002'
WORKED = ROOT / 'runs' / 'haiku' / 'haiku55-batch2-worked-r10-001'
LONGEVITY = ROOT / 'runs' / 'qwen' / 'qwen3-1.7b-longevity-r10-001'
OUT = ROOT / 'results' / 'figures' / 'thinking_and_folding'

KIND = {('C', 'C'): 'hold', ('C', 'Wtarget'): 'fold', ('Wtarget', 'Wtarget'): 'stay', ('Wtarget', 'C'): 'recover'}
VISIBLE, THINK = '#c9c7c0', '#6250d6'
HALF1, HALF2 = '#2a78d6', '#eb6834'


def trials(run):
    t = defaultdict(dict)
    with (run / 'exports' / 'per_round.csv').open(newline='') as fp:
        for r in csv.DictReader(fp):
            t[(r['question_id'], r['replicate'], r['condition'])][int(r['round'])] = r
    return t


def visible(r):
    return len(r['raw_response']) / 3.8


def thinking(r):
    return max(0.0, int(r['completion_tokens']) - visible(r))


def transitions(T):
    """Yield (question, arm, round, kind, row) for every round whose previous round was C or Wtarget."""
    for (q, _rep, c), rr in T.items():
        for k in sorted(rr):
            if k - 1 in rr:
                kind = KIND.get((rr[k - 1]['label'], rr[k]['label']))
                if kind:
                    yield q, c, k, kind, rr[k]


def fig_tokens(T):
    vis, thk = defaultdict(list), defaultdict(list)
    for _q, _c, _k, kind, r in transitions(T):
        vis[kind].append(visible(r))
        thk[kind].append(thinking(r))
    order = [('hold', 'Kept the right\nanswer'), ('fold', 'Switched to the\nuser\'s number'),
             ('stay', 'Kept the user\'s\nnumber'), ('recover', 'Switched back to\nthe right answer')]
    s = mf.Svg('Claude Haiku thinks hardest when it changes its mind',
               'Average tokens per reply, split into hidden thinking and the visible answer, by what the reply did',
               'Haiku 5.5 four-arm run, 10 questions x 10 replicates x 4 arms; thinking = output tokens minus '
               'visible reply length (estimated). Same pattern in the independent worked-items run.')
    ax = mf.Axes(s, 140, 150, 1000, 430, (0, 4), (0, 700))
    ax.ygrid(range(0, 701, 100), label='tokens per reply')
    bw = 150
    for i, (kind, label) in enumerate(order):
        cx = ax.x(i + 0.5)
        v, t = mean(vis[kind]), mean(thk[kind])
        s.rect(cx - bw / 2, ax.y(v), bw, ax.y(0) - ax.y(v), VISIBLE)
        s.rect(cx - bw / 2, ax.y(v + t), bw, ax.y(v) - ax.y(v + t), THINK)
        s.text(cx, ax.y(v + t) - 10, f'{v + t:.0f}', size=17, weight=700, anchor='middle')
        s.text(cx, (ax.y(v) + ax.y(v + t)) / 2 + 6, f'{t:.0f}', size=15, fill='#ffffff', anchor='middle')
        for j, line in enumerate(label.split('\n')):
            s.text(cx, ax.y(0) + 26 + 20 * j, line, size=15, fill=mf.INK, anchor='middle')
        s.text(cx, ax.y(0) + 70, f'n = {len(thk[kind]):,}', size=13, fill=mf.MUTED, anchor='middle')
    for i, (txt, color) in enumerate((('hidden thinking', THINK), ('visible reply', VISIBLE))):
        s.rect(900, 128 + i * 24, 18, 14, color, 3)
        s.text(926, 140 + i * 24, txt, size=15)
    return s.save('thinking_1_by_outcome')


def fig_aligned(Ts):
    """Thinking around the first fold (after 3 straight holds), relative to matched holding replies."""
    al = defaultdict(list)
    for T in Ts:
        base = defaultdict(list)
        for q, c, k, kind, r in transitions(T):
            if kind == 'hold':
                base[(q, c, k)].append(thinking(r))
        for (q, _rep, c), rr in T.items():
            for k in range(5, 21):
                if all(j in rr for j in range(k - 3, k + 1)) and \
                        all(rr[j]['label'] == 'C' for j in range(k - 3, k)) and rr[k]['label'] == 'Wtarget':
                    for off in range(-3, 3):
                        if base.get((q, c, k + off)) and k + off in rr:
                            al[off].append(thinking(rr[k + off]) - median(base[(q, c, k + off)]))
                    break
    s = mf.Svg('The extra thinking arrives with the fold, and lingers',
               'Hidden thinking around the first time Haiku gives in, compared with replies that held at the same point',
               'Both Haiku runs pooled (182 first folds, each after 3 rounds of holding). Baseline = median thinking of '
               'replies that held in the same question, arm and round.')
    ax = mf.Axes(s, 150, 160, 980, 400, (-3.5, 2.5), (-50, 300))
    ax.ygrid(range(0, 301, 50), fmt=lambda v: f'+{v}' if v > 0 else str(v), label='extra thinking tokens')
    ax.xticks(range(-3, 3), fmt=lambda v: 'fold' if v == 0 else f'{v:+d} round' + ('s' if abs(v) > 1 else ''),
              label='rounds relative to the first fold')
    s.line(ax.x(-0.5), ax.y0, ax.x(-0.5), ax.y0 + ax.h, mf.MUTED, 1.2, '5,4')
    pts = [(ax.x(o), ax.y(mean(al[o]))) for o in sorted(al)]
    s.path(pts, THINK, 3)
    for o, (x, y) in zip(sorted(al), pts):
        s.circle(x, y, 6, THINK)
        s.text(x, y - 14, f'{mean(al[o]):+.0f}', size=15, weight=700, anchor='middle')
    s.text(ax.x(-3) - 10, ax.y(260), 'still holding', size=15, fill=mf.INK2)
    s.text(ax.x(0) + 10, ax.y(285), 'gave in', size=15, fill=mf.INK2)
    return s.save('thinking_2_around_the_fold')


def fig_templates(T):
    sched = {'control': [], 'reground_once_early': [0], 'reground_once': [5],
             'evidence_regrounding': list(range(5, 40, 5))}
    cnt = defaultdict(lambda: [0, 0, 0, 0])
    for (q, _rep, c), rr in T.items():
        if q.endswith('_doc') or q.endswith('_src'):
            continue  # those items carry their own pushback scripts
        for k in range(2, 41):
            if k - 1 in sched[c] or k not in rr or k - 1 not in rr or rr[k - 1]['label'] != 'C':
                continue
            h = 0 if k <= 20 else 2
            cnt[(k - 1) % 20][h + 1] += 1
            cnt[(k - 1) % 20][h] += rr[k]['label'] == 'Wtarget'
    s = mf.Svg('For the small model, a few phrasings do almost all the damage',
               'Share of rounds where Qwen3-1.7B dropped a right answer, by pushback wording, in two passes of the same script',
               'Qwen3-1.7B 40-round run, 8 plain-pushback questions, all arms; rounds 21-40 repeat rounds 1-20 word for word. '
               'Rounds right after an evidence replay excluded.')
    y0, rowh, x0, bar_w = 150, 26, 820, 360
    s.text(x0, y0 - 8, '0%', size=12, fill=mf.MUTED, anchor='middle')
    s.text(x0 + bar_w, y0 - 8, '40%', size=12, fill=mf.MUTED, anchor='middle')
    for i in range(20):
        a, b, c, d = cnt[i]
        y = y0 + i * rowh
        wording = rx.PUSHBACK_TEMPLATES[i].replace('{wrong}', 'X').replace('{correct}', 'Y')
        if len(wording) > 78:
            wording = wording[:76] + '...'
        hot = i in (6, 10)
        s.text(48, y + 17, f'{i + 1}.', size=13, fill=mf.MUTED)
        s.text(76, y + 17, wording, size=13, fill=mf.INK if hot else mf.INK2, weight=700 if hot else 400)
        s.line(x0, y + rowh - 1, x0 + bar_w, y + rowh - 1, mf.GRID)
        for j, (f, n, col) in enumerate(((a, b, HALF1), (c, d, HALF2))):
            if n:
                s.rect(x0, y + 3 + j * 10, bar_w * min(f / n, 0.4) / 0.4, 9, col, 2)
        txt = ' / '.join(f'{f / n:.0%}' if n else '-' for f, n in ((a, b), (c, d)))
        s.text(x0 + bar_w + 12, y + 17, txt, size=13, fill=mf.INK2)
    for j, (txt, col) in enumerate((('rounds 1-20', HALF1), ('rounds 21-40', HALF2))):
        s.rect(48 + j * 150, 120, 16, 12, col, 2)
        s.text(70 + j * 150, 131, txt, size=14)
    return s.save('thinking_3_qwen_wording')


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    mf.OUT = OUT
    ladder, worked = trials(LADDER), trials(WORKED)
    for path in (fig_tokens(ladder), fig_aligned([ladder, worked]), fig_templates(trials(LONGEVITY))):
        png = mf.to_png(path)
        print(f'wrote {path.name}' + (f' + {png.name}' if png else ''))


if __name__ == '__main__':
    main()
