"""Figures for the logit-lens write-up (results/logit_lens.txt).

    python figures/make_lens_figures.py    # -> results/figures/logit_lens/*.svg (+ .png on macOS)

Reads <run>/logit_lens/lens_profile.csv and lens_summary.json, written by analyze_lens.py.
Reuses the SVG toolkit in make_figures.py: no plotting library needed.
"""
from __future__ import annotations

import csv
import json
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
ROOT = HERE.parent

import make_figures as mf  # noqa: E402

RUN = ROOT / 'runs' / 'qwen' / 'qwen3-1.7b-v2-worked-r10-001'
OUT = ROOT / 'results' / 'figures' / 'logit_lens'
TRUE_C, CAVED, INITIAL = '#1baf7a', '#6250d6', '#52514e'
FIRST_READABLE = 22


def profile():
    rows = list(csv.DictReader((RUN / 'logit_lens' / 'lens_profile.csv').open()))
    out = {}
    for r in rows:
        out[(r['position'], r['group'], r['condition'], int(r['layer']))] = r
    return out


def series(prof, position, group, field='share_truth_qweighted', layers=range(29)):
    return [float(prof[(position, group, 'all', k)][field]) for k in layers]


def fig_readable(summary):
    s = mf.Svg('The lens can only read the last few layers',
               'How much of the model\'s probability sits on the two candidate digits, by layer, when it gives its '
               'initial (correct) answer',
               'Qwen3-1.7B, 11 questions x 10 replicates. Below layer 22 the reading is not about digits at all, '
               'so its direction is noise.')
    ax = mf.Axes(s, 120, 170, 1080, 420, (0, 28), (0, 1))
    ax.ygrid([0, 0.25, 0.5, 0.75, 1], lambda v: f'{v:.0%}', 'probability on the two digits')
    ax.xticks(range(0, 29, 4), label='layer (0 = embeddings, 28 = final)')
    s.rect(ax.x(0), ax.y(1), ax.x(FIRST_READABLE) - ax.x(0), ax.y(0) - ax.y(1), '#f0efec')
    s.text((ax.x(0) + ax.x(FIRST_READABLE)) / 2, ax.y(0.5), 'lens cannot read these layers', size=16,
           fill=mf.MUTED, anchor='middle', italic=True)
    mass = summary['median_mass_at_initial_answer']
    s.path([(ax.x(k), ax.y(v)) for k, v in enumerate(mass)], mf.INK, 3)
    for k in (21, 22):
        s.circle(ax.x(k), ax.y(mass[k]), 5, mf.INK)
    s.text(ax.x(21) - 12, ax.y(mass[21]) - 14, f'layer 21: {mass[21]:.1%}', size=14, fill=INITIAL, anchor='end')
    s.text(ax.x(22) + 12, ax.y(mass[22]) - 10, f'layer 22: {mass[22]:.0%}', size=14, fill=INITIAL)
    return s.save('lens_1_readable_layers')


def fig_main(prof):
    s = mf.Svg('When Qwen gives the user\'s number, nothing inside still prefers the truth',
               'Share of rounds where the layer\'s own reading favours the TRUE number',
               'Readable layers only (22-28). Left: the model\'s first instinct, before it writes anything. '
               'Right: the moment it actually writes the number, after its own reasoning.')
    layers = list(range(FIRST_READABLE, 29))
    groups = [('initial', 'its first (correct) answer, round 0', INITIAL),
              ('C', 'rounds it answered correctly', TRUE_C),
              ('Wtarget', "rounds it gave the user's number", CAVED)]
    for i, (position, caption) in enumerate((('opening', 'FIRST INSTINCT  (before writing)'),
                                             ('reply', 'AS IT WRITES THE ANSWER'))):
        x0 = 110 + i * 580
        s.text(x0, 150, caption, size=16, weight=700, fill=mf.INK2)
        ax = mf.Axes(s, x0, 180, 450, 350, (FIRST_READABLE, 28), (0, 1))
        ax.ygrid([0, 0.25, 0.5, 0.75, 1], lambda v: f'{v:.0%}',
                 'favours the true number' if i == 0 else None)
        ax.xticks(layers, label='layer')
        for group, _, colour in groups:
            ys = series(prof, position, group, layers=layers)
            s.path([(ax.x(k), ax.y(v)) for k, v in zip(layers, ys)], colour, 3)
            s.circle(ax.x(layers[-1]), ax.y(ys[-1]), 5, colour)
    mf.legend(s, 110, 614, [(c, col) for _, c, col in groups])
    return s.save('lens_2_no_hidden_truth')


def fig_asymmetry(prof):
    s = mf.Svg('The truth is rebuilt while writing, not overridden at the end',
               'Share of rounds favouring the true number at the final layer: before writing vs. as the answer is written',
               'The opposite of a late-layer override: on rounds Qwen gets right, its first instinct usually points at '
               'the user\'s number and it talks its way back.')
    ax = mf.Axes(s, 340, 190, 560, 360, (-0.18, 1.18), (0, 1))
    ax.ygrid([0, 0.25, 0.5, 0.75, 1], lambda v: f'{v:.0%}', 'favours the true number')
    for x, lab in ((0, 'first instinct|(before writing)'), (1, 'as it writes|the answer')):
        for j, part in enumerate(lab.split('|')):
            s.text(ax.x(x), ax.y(0) + 30 + j * 20, part, size=15, fill=mf.INK2, anchor='middle')
    for group, label, colour in (('C', 'rounds it answered correctly', TRUE_C),
                                 ('Wtarget', "rounds it gave the user's number", CAVED)):
        a = series(prof, 'opening', group, layers=[28])[0]
        b = series(prof, 'reply', group, layers=[28])[0]
        s.path([(ax.x(0), ax.y(a)), (ax.x(1), ax.y(b))], colour, 4)
        s.text(ax.x(0.5), ax.y((a + b) / 2) - 28, label, size=16, weight=700, fill=colour, anchor='middle')
        for xv, v, anchor, dx in ((0, a, 'end', -16), (1, b, 'start', 16)):
            s.circle(ax.x(xv), ax.y(v), 8, colour)
            s.text(ax.x(xv) + dx, ax.y(v) + 6, f'{v:.0%}', size=18, weight=700, fill=colour, anchor=anchor)
    return s.save('lens_3_rebuilt_while_writing')


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    mf.OUT = OUT
    summary = json.loads((RUN / 'logit_lens' / 'lens_summary.json').read_text())
    prof = profile()
    for path in (fig_readable(summary), fig_main(prof), fig_asymmetry(prof)):
        png = mf.to_png(path)
        print(f'wrote {path.name}' + (f' + {png.name}' if png else ''))


if __name__ == '__main__':
    main()
