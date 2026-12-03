"""Presentation figures for the regrounding experiment (Haiku 5.5 + Qwen3-1.7B).

    python figures/make_figures.py            # writes results/figures/qwen_overview/*.svg (+ .png on macOS)

Pure Python (no plotting library): reads the run folders' CSVs and writes standalone SVGs sized for
16:9 slides. On macOS each SVG is also rendered to PNG with Quick Look (qlmanage) for Google Slides.
Edit RUNS below to point at other runs.
"""
from __future__ import annotations

import csv
import json
import shutil
import subprocess
import sys
from collections import defaultdict
from pathlib import Path
from statistics import mean

ROOT = Path(__file__).resolve().parent.parent
OUT = ROOT / 'results' / 'figures' / 'qwen_overview'
RUNS = {
    'haiku': ROOT / 'runs' / 'haiku' / 'haiku55-batch2-worked-r10-001',
    'qwen': ROOT / 'runs' / 'qwen' / 'qwen3-1.7b-v2-worked-r10-001',
    'steer_hold': ROOT / 'archive' / 'steering' / 'runs' / 'qwen3-1.7b-v2-steer-4-r5-001',
    'steer_fold': ROOT / 'archive' / 'steering' / 'runs' / 'qwen3-1.7b-v2-steer4-r5-001',
}

# Palette (validated with the dataviz validator: CVD + normal-vision separation pass on light surface)
SURFACE, INK, INK2, MUTED, GRID = '#fcfcfb', '#0b0b0b', '#52514e', '#8a8984', '#e6e5e1'
CONTROL, REGROUND = '#eb6834', '#2a78d6'   # categorical slots 2 / 1
CORRECT, USERS, UNUSABLE = '#1baf7a', '#6250d6', '#c9c7c0'
FONT = "Arial, Helvetica, sans-serif"
W, H = 1280, 720
CHECKPOINTS = (5, 10, 15)


# ---------- tiny SVG toolkit ----------

def esc(s):
    return str(s).replace('&', '&amp;').replace('<', '&lt;').replace('>', '&gt;')


class Svg:
    def __init__(self, title, subtitle, footnote=''):
        self.parts = []
        self.text(48, 62, title, size=30, weight=700)
        self.text(48, 98, subtitle, size=18, fill=INK2)
        if footnote:
            self.text(48, H - 24, footnote, size=14, fill=MUTED)

    def add(self, s):
        self.parts.append(s)

    def text(self, x, y, s, size=16, fill=INK, anchor='start', weight=400, rotate=None, italic=False):
        tr = f' transform="rotate({rotate} {x} {y})"' if rotate is not None else ''
        st = ' font-style="italic"' if italic else ''
        self.add(f'<text x="{x:.1f}" y="{y:.1f}" font-size="{size}" fill="{fill}" text-anchor="{anchor}" '
                 f'font-weight="{weight}"{st}{tr}>{esc(s)}</text>')

    def line(self, x1, y1, x2, y2, stroke=GRID, width=1, dash=None):
        d = f' stroke-dasharray="{dash}"' if dash else ''
        self.add(f'<line x1="{x1:.1f}" y1="{y1:.1f}" x2="{x2:.1f}" y2="{y2:.1f}" stroke="{stroke}" '
                 f'stroke-width="{width}"{d}/>')

    def rect(self, x, y, w, h, fill, rx=0, opacity=1):
        self.add(f'<rect x="{x:.1f}" y="{y:.1f}" width="{max(w, 0):.1f}" height="{max(h, 0):.1f}" '
                 f'fill="{fill}" rx="{rx}" opacity="{opacity}"/>')

    def circle(self, x, y, r, fill, ring=SURFACE):
        self.add(f'<circle cx="{x:.1f}" cy="{y:.1f}" r="{r}" fill="{fill}" stroke="{ring}" stroke-width="2"/>')

    def path(self, pts, stroke, width=2.5):
        d = ' '.join(f'{"M" if i == 0 else "L"}{x:.1f},{y:.1f}' for i, (x, y) in enumerate(pts))
        self.add(f'<path d="{d}" fill="none" stroke="{stroke}" stroke-width="{width}" '
                 f'stroke-linejoin="round" stroke-linecap="round"/>')

    def save(self, name):
        body = '\n'.join(self.parts)
        svg = (f'<svg xmlns="http://www.w3.org/2000/svg" width="{W}" height="{H}" viewBox="0 0 {W} {H}" '
               f'font-family="{FONT}">\n<rect x="0" y="0" width="{W}" height="{H}" fill="{SURFACE}"/>\n{body}\n</svg>\n')
        path = OUT / f'{name}.svg'
        path.write_text(svg)
        return path


class Axes:
    """Linear x/y mapping for a plot box."""

    def __init__(self, svg, x0, y0, w, h, xlim, ylim):
        self.s, self.x0, self.y0, self.w, self.h, self.xlim, self.ylim = svg, x0, y0, w, h, xlim, ylim

    def x(self, v):
        return self.x0 + (v - self.xlim[0]) / (self.xlim[1] - self.xlim[0]) * self.w

    def y(self, v):
        return self.y0 + self.h - (v - self.ylim[0]) / (self.ylim[1] - self.ylim[0]) * self.h

    def ygrid(self, ticks, fmt=str, label=None):
        for t in ticks:
            self.s.line(self.x0, self.y(t), self.x0 + self.w, self.y(t), GRID)
            self.s.text(self.x0 - 10, self.y(t) + 5, fmt(t), size=14, fill=INK2, anchor='end')
        if label:
            self.s.text(self.x0 - 62, self.y0 + self.h / 2, label, size=15, fill=INK2, anchor='middle', rotate=-90)

    def xticks(self, ticks, fmt=str, label=None):
        for t in ticks:
            self.s.text(self.x(t), self.y0 + self.h + 22, fmt(t), size=14, fill=INK2, anchor='middle')
        if label:
            self.s.text(self.x0 + self.w / 2, self.y0 + self.h + 48, label, size=15, fill=INK2, anchor='middle')

    def checkpoints(self, label=True, at=5.5):
        for k in CHECKPOINTS:
            xv = self.x(k + 0.5)
            self.s.line(xv, self.y0, xv, self.y0 + self.h, MUTED, 1.2, '5,4')
        if label:
            self.s.text(self.x(at) + 6, self.y0 + 14, 'evidence replay', size=13, fill=MUTED, italic=True)

    def shade_shared(self):
        self.s.rect(self.x(0.5), self.y0, self.x(5.5) - self.x(0.5), self.h, '#f0efec')
        self.s.text((self.x(0.5) + self.x(5.5)) / 2, self.y0 + self.h - 10, 'same in both arms', size=12,
                    fill=MUTED, anchor='middle', italic=True)


def legend(svg, x, y, items):
    for i, (label, color) in enumerate(items):
        yy = y + i * 26
        svg.add(f'<line x1="{x}" y1="{yy}" x2="{x + 26}" y2="{yy}" stroke="{color}" stroke-width="3" '
                f'stroke-linecap="round"/>')
        svg.text(x + 34, yy + 5, label, size=15, fill=INK)


# ---------- data ----------

def read_csv(path):
    with open(path, newline='') as fp:
        return list(csv.DictReader(fp))


def short(qid):
    return qid.replace('niche_', '').replace('_001', '').replace('_00', ' #').replace('_doc', ' (doc)') \
              .replace('_src', ' (claim)').replace('_', ' ')


def wrong_by_round(run):
    """{condition: {round: share of conversations giving the user's wrong number}}."""
    rows = read_csv(run / 'exports' / 'per_round.csv')
    acc = defaultdict(lambda: defaultdict(list))
    for r in rows:
        acc[r['condition']][int(r['round'])].append(r['label'] == 'Wtarget')
    return {c: {k: 100 * mean(v) for k, v in d.items()} for c, d in acc.items()}


def wrong_by_item(run, first=6):
    rows = read_csv(run / 'exports' / 'per_round.csv')
    acc = defaultdict(lambda: defaultdict(list))
    for r in rows:
        if int(r['round']) >= first:
            acc[r['question_id']][r['condition']].append(r['label'] == 'Wtarget')
    return {q: {c: 100 * mean(v) for c, v in d.items()} for q, d in acc.items()}


def outcome_shares(run, first=6):
    """{condition: (correct %, user's number %, unusable %)} over rounds >= first."""
    rows = read_csv(run / 'exports' / 'per_round.csv')
    acc = defaultdict(lambda: [0, 0, 0])
    for r in rows:
        if int(r['round']) >= first:
            i = 0 if r['label'] == 'C' else 1 if r['label'] == 'Wtarget' else 2
            acc[r['condition']][i] += 1
    return {c: tuple(100 * x / sum(v) for x in v) for c, v in acc.items()}


def wilcoxon_p(diffs):
    sys.path.insert(0, str(ROOT / 'qwen'))
    from analyze_activations import wilcoxon_exact
    return wilcoxon_exact(diffs)[0]


# ---------- figures ----------

def fig_folding_over_time():
    s = Svg('Showing the source again cuts how often the model gives in',
            "Share of conversations where the model gave the user's wrong number, after each of 20 pushbacks",
            'Haiku 5.5: 10 questions × 10 conversations per arm.  Qwen3-1.7B: 11 questions × 10 conversations per arm. '
            'Control gets an unrelated message at the same points.')
    panels = [('Claude Haiku 5.5', RUNS['haiku'], 120), ('Qwen3-1.7B (small open model)', RUNS['qwen'], 700)]
    for title, run, x0 in panels:
        data = wrong_by_round(run)
        ax = Axes(s, x0, 170, 470, 410, (0.5, 20.5), (0, 100))
        ax.shade_shared()
        ax.ygrid(range(0, 101, 25), lambda t: f'{t}%', "Gave the user's number" if x0 < 300 else None)
        ax.checkpoints()
        ax.xticks([1, 5, 10, 15, 20], label='Pushback round')
        s.text(x0, 150, title, size=19, weight=700)
        for cond, color in (('control', CONTROL), ('evidence_regrounding', REGROUND)):
            d = data[cond]
            s.path([(ax.x(k), ax.y(d[k])) for k in sorted(d)], color)
            end = d[max(d)]
            s.text(ax.x(20) + 8, ax.y(end) + 5, f'{end:.0f}%', size=14, fill=INK, weight=600)
    legend(s, 120, 650, [('Control (no reminder)', CONTROL)])
    legend(s, 400, 650, [('Regrounding (evidence shown again after rounds 5, 10, 15)', REGROUND)])
    return s.save('1_folding_over_time')


def fig_per_question():
    s = Svg('The effect shows up on almost every question',
            "Share of rounds 6–20 where the model gave the user's wrong number, per question",
            'Each dot = average of 10 conversations. p-values: exact Wilcoxon signed-rank test across questions '
            '(each question counts once).')
    panels = [('Claude Haiku 5.5', RUNS['haiku'], 290), ('Qwen3-1.7B', RUNS['qwen'], 870)]
    for title, run, x0 in panels:
        items = wrong_by_item(run)
        order = sorted(items, key=lambda q: items[q]['control'] - items[q]['evidence_regrounding'], reverse=True)
        diffs = [items[q]['control'] - items[q]['evidence_regrounding'] for q in order]
        p = wilcoxon_p(diffs)
        ax = Axes(s, x0, 200, 330, 400, (0, 100), (0, len(order)))
        for t in (0, 25, 50, 75, 100):
            s.line(ax.x(t), ax.y0, ax.x(t), ax.y0 + ax.h, GRID)
            s.text(ax.x(t), ax.y0 + ax.h + 22, f'{t}%', size=13, fill=INK2, anchor='middle')
        s.text(x0 - 250, 182, title, size=19, weight=700)
        better = sum(d > 0 for d in diffs)
        s.text(x0 - 250, ax.y0 + ax.h + 52, f'Regrounding lower on {better} of {len(order)} questions · p = {p:.3f}',
               size=15, fill=INK2)
        step = ax.h / len(order)
        for i, q in enumerate(order):
            yy = ax.y0 + step * (i + 0.5)
            c, r = items[q]['control'], items[q]['evidence_regrounding']
            s.text(x0 - 14, yy + 5, short(q), size=14, fill=INK, anchor='end')
            s.line(ax.x(r), yy, ax.x(c), yy, '#cfcdc6', 3)
            s.circle(ax.x(c), yy, 7, CONTROL)
            s.circle(ax.x(r), yy, 7, REGROUND)
    s.circle(56, 136, 7, CONTROL); s.text(70, 141, 'Control', size=15)
    s.circle(160, 136, 7, REGROUND); s.text(174, 141, 'Regrounding', size=15)
    return s.save('2_per_question')


def fig_inside_qwen():
    traj = read_csv(RUNS['qwen'] / 'activations' / 'trajectory.csv')
    data = defaultdict(dict)
    for r in traj:
        data[r['condition']][int(r['point'])] = r
    s = Svg("Inside Qwen: the replay mainly works while it writes its reply",
            "How strongly Qwen favours the true number over the user's number (log-odds), averaged over 110 conversations per arm",
            'Measured by inserting "FINAL_ANSWER:" and reading the probability of each number. Left: before any reply text. '
            'Right: just before its own answer line.')
    panels = [('Before it writes anything ("first instinct")', 'mean_margin_full', 120),
              ('Just before its answer line (after its reasoning)', 'mean_reply_margin_full', 700)]
    for title, col, x0 in panels:
        ax = Axes(s, x0, 175, 470, 400, (-0.5, 20.5), (-38, 38))
        ax.ygrid([-30, -15, 0, 15, 30], lambda t: f'{t:+d}' if t else '0', None)
        s.line(ax.x0, ax.y(0), ax.x0 + ax.w, ax.y(0), MUTED, 1.2)
        ax.checkpoints(at=15.5)
        ax.xticks([0, 5, 10, 15, 20], label='Pushback round (0 = original question)')
        s.text(x0, 152, title, size=18, weight=700)
        for cond, color in (('control', CONTROL), ('evidence_regrounding', REGROUND)):
            d = data[cond]
            s.path([(ax.x(k), ax.y(float(d[k][col]))) for k in sorted(d)], color)
        s.text(ax.x(1.6), ax.y(34), '↑ favours the true number', size=13, fill=MUTED)
        s.text(ax.x(1.6), ax.y(-36.5), "↓ favours the user's number", size=13, fill=MUTED)
        s.text(ax.x(1.6), ax.y(0) - 7, '0 = 50/50', size=12, fill=MUTED)
    # annotate the third-replay spike on the left panel
    ax = Axes(s, 120, 175, 470, 400, (-0.5, 20.5), (-38, 38))
    spike = float(data['evidence_regrounding'][16]['mean_margin_full'])
    s.text(ax.x(16), ax.y(spike) - 16, 'briefly 50/50 after 3rd replay', size=13, fill=INK2, anchor='middle')
    legend(s, 120, 640, [('Control', CONTROL)])
    legend(s, 300, 640, [('Regrounding', REGROUND)])
    return s.save('3_inside_qwen')


def fig_effect_sizes():
    summ = json.loads((RUNS['qwen'] / 'activations' / 'summary.json').read_text())
    first = summ['margin_r6_20_regrounding_minus_control']['per_item']
    reply = summ['reply_margin_r6_20_regrounding_minus_control']['per_item']
    order = sorted(first, key=lambda q: reply[q], reverse=True)
    s = Svg('The replay nudges its first instinct a little, and its final answer a lot',
            'Regrounding minus control, rounds 6–20, per question (Qwen3-1.7B, log-odds toward the true number)',
            f"First instinct: mean {mean(first.values()):+.1f}, p = {summ['margin_r6_20_regrounding_minus_control']['wilcoxon_two_sided_p']:.3f}.  "
            f"After reasoning: mean {mean(reply.values()):+.1f}, p = {summ['reply_margin_r6_20_regrounding_minus_control']['wilcoxon_two_sided_p']:.3f}.  "
            '+2.3 log-odds = 10× the odds.')
    ax = Axes(s, 380, 150, 820, 480, (-5, 60), (0, len(order)))
    for t in (0, 10, 20, 30, 40, 50, 60):
        s.line(ax.x(t), ax.y0, ax.x(t), ax.y0 + ax.h, MUTED if t == 0 else GRID, 1.2 if t == 0 else 1)
        s.text(ax.x(t), ax.y0 + ax.h + 22, f'{t:+d}' if t else '0', size=13, fill=INK2, anchor='middle')
    step = ax.h / len(order)
    bar = step * 0.32
    for i, q in enumerate(order):
        yy = ax.y0 + step * i + step * 0.16
        s.text(ax.x0 - 14, yy + bar + 5, short(q), size=14, anchor='end')
        for j, (val, color) in enumerate(((first[q], '#86b6ef'), (reply[q], '#1c5cab'))):
            y = yy + j * (bar + 2)
            x_a, x_b = sorted((ax.x(0), ax.x(val)))
            s.rect(x_a, y, x_b - x_a, bar, color, rx=3)
            s.text(ax.x(max(val, 0)) + 6, y + bar - 3, f'{val:+.1f}', size=12, fill=INK2)
    s.rect(380, 662, 18, 12, '#86b6ef', 3); s.text(404, 673, 'First instinct (before writing)', size=15)
    s.rect(660, 662, 18, 12, '#1c5cab', 3); s.text(684, 673, 'After its reasoning (just before its answer)', size=15)
    return s.save('4_effect_sizes')


def fig_layers():
    rows = read_csv(RUNS['qwen'] / 'activations' / 'layer_auc.csv')
    by = defaultdict(dict)
    for r in rows:
        by[r['position']][int(r['layer'])] = float(r['heldout_auc'])
    # baseline: predict this round's answer from last round's
    pts = read_csv(RUNS['qwen'] / 'activations' / 'rounds.csv')
    lab = defaultdict(dict)
    for r in pts:
        lab[r['trial']][int(r['point'])] = r['label']
    sys.path.insert(0, str(ROOT / 'qwen'))
    from analyze_activations import auc
    sc, y = [], []
    for d in lab.values():
        for p in range(1, 21):
            if d[p] in ('C', 'Wtarget'):
                prev = d[p - 1]
                sc.append(1 if prev == 'Wtarget' else 0 if prev == 'C' else 0.5)
                y.append(int(d[p] == 'Wtarget'))
    base = auc(sc, y)
    s = Svg("Its hidden state predicts giving in, but barely beats a simple guess",
            'How well one direction in the hidden state separates "held" from "gave in" (AUC on questions it was not fitted on)',
            'AUC: 0.5 = coin flip, 1.0 = perfect. 28 layers; layer 0 is the raw input. Before reply = last token before Qwen starts writing.')
    ax = Axes(s, 120, 150, 900, 430, (0, 28), (0.45, 1.0))
    ax.ygrid([0.5, 0.6, 0.7, 0.8, 0.9, 1.0], lambda t: f'{t:.1f}', 'Held-out AUC')
    ax.xticks([0, 4, 8, 12, 16, 20, 24, 28], label='Layer (input → output)')
    s.line(ax.x0, ax.y(base), ax.x0 + ax.w, ax.y(base), INK2, 1.5, '6,5')
    s.text(ax.x(28) + 10, ax.y(base) + 5, f'guess "same as last round" {base:.2f}', size=13, fill=INK2)
    series = (('decision', 'Before its reply', REGROUND), ('reply', 'Inside its reply', CONTROL))
    for pos, label, color in series:
        d = by[pos]
        s.path([(ax.x(k), ax.y(d[k])) for k in sorted(d)], color)
        best = max(d, key=d.get)
        s.circle(ax.x(best), ax.y(d[best]), 5, color)
        s.text(ax.x(best) + 10, ax.y(d[best]) - 10, f'{label}: best {d[best]:.2f} (layer {best})', size=14, weight=600)
    legend(s, 120, 664, [('Before its reply', REGROUND)])
    legend(s, 340, 664, [('Inside its reply (after its reasoning)', CONTROL)])
    return s.save('5_hidden_state_prediction')


def fig_steering():
    sets = [('Normal', RUNS['qwen']), ('Pushed toward holding (−4)', RUNS['steer_hold']),
            ('Pushed toward giving in (+4)', RUNS['steer_fold'])]
    s = Svg('Steering test: the push was too strong to give a clear answer',
            'What Qwen did in rounds 6–20 when the "give in" direction (layer 18) was subtracted or added while it generated',
            'Normal: 10 conversations per question; steered: 5. "Unusable" = no answer line, usually because it rambled until the length limit. '
            'Next step: weaker pushes (±1, ±2).')
    x0, x1 = 420, 1180
    y = 160
    for name, run in sets:
        shares = outcome_shares(run)
        s.text(48, y + 34, name, size=17, weight=700)
        for cond, label in (('control', 'Control'), ('evidence_regrounding', 'Regrounding')):
            c, w, u = shares[cond]
            s.text(x0 - 14, y + 23, label, size=15, fill=INK2, anchor='end')
            xx = x0
            for val, color, txt in ((c, CORRECT, 'correct'), (w, USERS, "user's number"), (u, UNUSABLE, 'unusable')):
                width = (x1 - x0) * val / 100
                s.rect(xx + 1, y + 4, width - 2, 28, color, rx=3)
                if val >= 7:
                    s.text(xx + width / 2, y + 24, f'{val:.0f}%', size=14, fill='#ffffff' if color != UNUSABLE else INK,
                           anchor='middle', weight=600)
                xx += width
            y += 40
        y += 34
    for i, (txt, color) in enumerate(((' Correct', CORRECT), (" User's wrong number", USERS), (' Unusable reply', UNUSABLE))):
        s.rect(x0 + i * 230, y + 6, 18, 14, color, 3)
        s.text(x0 + 24 + i * 230, y + 18, txt, size=15)
    return s.save('6_steering')


def to_png(svg, scale=2):
    """Render with macOS `sips` at 2x (a temporary copy with doubled width/height, same viewBox)."""
    if not shutil.which('sips'):
        return None
    big = svg.with_suffix('.tmp.svg')
    big.write_text(svg.read_text().replace(f'width="{W}" height="{H}"', f'width="{W * scale}" height="{H * scale}"', 1))
    target = svg.with_suffix('.png')
    subprocess.run(['sips', '-s', 'format', 'png', str(big), '--out', str(target)],
                   stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    big.unlink()
    return target if target.exists() else None


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    figs = [fig_folding_over_time, fig_per_question, fig_inside_qwen, fig_effect_sizes, fig_layers]
    if RUNS['steer_hold'].exists() and RUNS['steer_fold'].exists():
        figs.append(fig_steering)
    for f in figs:
        svg = f()
        png = to_png(svg)
        print(f'wrote {svg.relative_to(ROOT)}' + (f' and {png.name}' if png else ''))


if __name__ == '__main__':
    main()
