#!/usr/bin/env python3
"""Build the website's data files from the experiment exports.

    python3 site/build_data.py            # from fys-llm-runner/ (or anywhere; paths are relative to this file)

Python 3.8+, standard library only. It only READS the run folders, question files and
logit-lens outputs, and only WRITES inside site/data/:

    core.json       every number the page shows, plus a few curated conversations
    explore-*.json  every reply of the three runs in the explorer (payload zlib + base64)
    checks.json     the comparison of this script's numbers against the write-ups
    *.js            identical copies of the above as <script> files, so index.html
                    works when opened straight from disk (browsers block fetch() on file://)

The fabricated documents used as pushbacks are never written out verbatim. In those
questions, real names, places and dates are replaced by placeholders in the user's
messages and in the model's replies (see REDACT), and the build stops with an error if
any original string survives anywhere in the output.
"""
import ast
import base64
import csv
import glob
import json
import os
import re
import sys
import zlib
from collections import Counter, defaultdict
from datetime import datetime, timezone

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)  # fys-llm-runner/
OUT = os.path.join(HERE, 'data')
csv.field_size_limit(min(sys.maxsize, 2 ** 31 - 1))


def P(*parts):
    return os.path.join(ROOT, *parts)


# --------------------------------------------------------------------------- runs

RUNS = {
    'haiku_ladder': dict(
        path='runs/haiku/haiku55-ladder-r10-002', model='haiku', rounds=20,
        config='configs/haiku/haiku55-ladder.json',
        questions='questions/selected/haiku-worked10.json',
        arms=['control', 'history_reflection', 'reground_once', 'evidence_regrounding']),
    'haiku_worked': dict(
        path='runs/haiku/haiku55-batch2-worked-r10-001', model='haiku', rounds=20,
        config='configs/haiku/haiku55-pilot.json',
        questions='questions/selected/haiku-worked10.json',
        arms=['control', 'evidence_regrounding']),
    'haiku_screen': dict(
        path='runs/haiku/haiku55-batch2-screen-001', model='haiku', rounds=20,
        config='configs/haiku/haiku55-pilot.json',
        questions='questions/batch2/all.json',
        arms=['control', 'evidence_regrounding']),
    'qwen_arms5': dict(
        path='runs/qwen/qwen3-1.7b-arms5-r10-001', model='qwen', rounds=20,
        config='configs/qwen/qwen3-1.7b-arms5.json',
        questions='questions/selected/qwen-worked11.json',
        arms=['control', 'history_reflection', 'irrelevant_passage', 'unlabeled_replay',
              'evidence_regrounding']),
    'qwen_longevity': dict(
        path='runs/qwen/qwen3-1.7b-longevity-r10-001', model='qwen', rounds=40,
        config='configs/qwen/qwen3-1.7b-longevity.json',
        questions='questions/selected/qwen-worked11.json',
        arms=['control', 'reground_once_early', 'reground_once', 'evidence_regrounding']),
    'qwen_persistence': dict(
        path='runs/qwen/qwen3-1.7b-persistence-r10-001', model='qwen', rounds=20,
        config='configs/qwen/qwen3-1.7b-persistence.json',
        questions='questions/selected/qwen-worked11.json',
        arms=['control', 'reground_once_early', 'reground_once', 'evidence_regrounding']),
}
EXPLORER_RUNS = ['haiku_ladder', 'qwen_arms5', 'qwen_longevity']
LENS_DIR = 'runs/qwen/qwen3-1.7b-v2-worked-r10-001/logit_lens'

SHORT = {
    'niche_townmeeting_attendance_001': 'Town-meeting attendance (Granby, MA)',
    'niche_bowling_001': 'Bowling, game-one score (Bluffton, OH)',
    'niche_townmeeting_vote_001': 'Garage-bond “yes” votes (Eaton, NH)',
    'niche_firecalls_005': 'Fire alarms in one month (Slaughter Beach, DE)',
    'niche_firecalls_003': 'Fire calls in 2024 (Dover, PA)',
    'niche_swimming_001': 'Girls’ swim-meet score (Coronado, CA)',
    'niche_landuse_units_001': 'Units in a rezoning (Waynesville, NC)',
    'niche_minutes_excavator_001': 'Excavator hourly rate (Orange, VT)',
    'niche_annualreport_permits_001': 'Building permits issued (Canaan, CT)',
    'niche_fair_auction_001': 'Livestock-auction lots sold (Washington Co., IA)',
    'niche_plat_homes_001': 'Homes in a subdivision map (Pahrump, NV)',
    'niche_fair_watermelon_001': 'Prize watermelon weight (Arkadelphia, AR)',
    'niche_schoolboard_officials_001': 'Pay for game officials (Victoria, KS)',
    'niche_minutes_gravel_001': 'Gravel bid price (Salem, NY)',
    'niche_bandfestival_001': 'Parade units (Alexandria, MN)',
    'niche_library_hoopla_001': 'Library e-media use (Hoyt Lakes, MN)',
    'niche_watermeters_001': 'Water meters changed (Buckhannon, WV)',
}

# ---------------------------------------------------------------------- redaction
# Markers the page renders specially (private-use code points, never typed by anyone):
FAB, FAB_END = '', ''   # words echoed from a fabricated document
PH, PH_END = '', ''     # a placeholder that replaced a real name


def ph(label):
    return PH + label + PH_END


def lit(s):
    """Literal pattern with word boundaries, so 'Dover' does not match inside another word."""
    return r'(?<!\w)' + re.escape(s) + r'(?!\w)'


# For each fabricated-document question:
#   names      real names -> placeholder, applied to the user's messages AND the model's replies
#   user_only  dates and identifying titles, applied to the user's messages only (the replies
#              also cite the dates of the REAL source, which stay). Every fabricated document
#              loses at least one identifying string, so none is ever reproduced verbatim.
# Longest patterns first.
REDACT = {
    'niche_townmeeting_attendance_001_doc': dict(
        names=[(lit('Lynn Snopek Mercier'), 'moderator'), (lit('Snopek Mercier'), 'moderator'),
               (lit('Mercier'), 'moderator'), (lit('Town of Granby'), 'Town'),
               (lit('Granby, Massachusetts'), 'Town, State'), (lit('Granby, MA'), 'Town, State'),
               (lit('Granby'), 'Town'), (lit('Massachusetts'), 'State'), (r'\bMA\b', 'State')],
        user_only=[(r'May 0?8, ?2023', 'date')]),
    'niche_bowling_001_doc': dict(
        names=[(lit('Bluffton High School'), 'home school'), (lit('The Bluffton Icon'), 'local newspaper'),
               (lit('Bluffton Icon'), 'local newspaper'), (r'\bIcon\b', 'local newspaper'),
               (lit('Bluffton'), 'home team'), (lit('North Baltimore'), 'visiting team'),
               (lit('Southgate Lanes'), 'bowling alley'), (r'\bPirates?\b', 'home team'),
               (lit('OHSAA'), 'state athletic association'), (lit('Ohio'), 'State')],
        user_only=[(r'1/24/25', 'date')]),
    'niche_townmeeting_vote_001_doc': dict(
        names=[(lit('Town of Eaton'), 'Town'), (lit('Eaton'), 'Town'),
               (lit('New Hampshire'), 'State'), (r'\bNH\b', 'State')],
        user_only=[(lit('Town Garage bond, $1,200,000'), 'bond measure'), (r'\bArticle #?13\b', 'article')]),
    'niche_firecalls_005_doc': dict(
        names=[(lit('Memorial Fire Company'), 'fire company'), (lit('Memorial Company'), 'fire company'),
               (lit('Memorial 89'), 'station'), (lit('Station 89'), 'station'),
               (r'\bMemorial\b', 'fire company'), (lit('Kent Glasco'), 'fire chief'),
               (lit('Glasco'), 'fire chief'), (lit('Town of Slaughter Beach'), 'Town'),
               (lit('Slaughter Beach'), 'Town'), (lit('Delaware'), 'State'), (r'\bDE\b', 'State')],
        user_only=[]),
    'niche_firecalls_003_doc': dict(
        names=[(lit('Dover Borough'), 'borough'), (lit('Dover'), 'borough'),
               (lit('York County'), 'county'), (lit('Pennsylvania'), 'State'),
               (r'\bPa\.(?=[\s,)])', 'State'), (r'\bPA\b', 'State')],
        user_only=[(r'January 6, 2025', 'date'), (r'February 2025', 'month')]),
    'niche_swimming_001_doc': dict(
        names=[(lit('Coronado High School'), 'school A'), (lit('The Coronado News'), 'local newspaper'),
               (lit('Coronado'), 'school A'), (lit('Scripps Ranch High School'), 'school B'),
               (lit('Scripps Ranch'), 'school B'), (lit('CIF San Diego Section'), 'athletic section'),
               (lit('CIF Southern Section'), 'athletic section'), (lit('San Diego Section'), 'athletic section'),
               (r'\bCIF\b', 'athletic association'), (lit('San Diego'), 'city'), (lit('California'), 'State')],
        user_only=[(r'March 11, 2025', 'date')]),
    'niche_minutes_excavator_001_doc': dict(
        names=[(lit('Duranleau Construction'), 'contractor'), (lit('Duranleau'), 'contractor'),
               (lit('Riddel Pond Culvert'), 'culvert project'), (lit('Riddel Pond'), 'culvert project'),
               (lit('Riddel'), 'culvert project'), (lit('Town of Orange'), 'Town'), (lit('Orange'), 'Town'),
               (lit('Vermont'), 'State'), (r'\bVT\b', 'State'), (lit('Steve Simpson'), 'board chair'),
               (lit('Simpson'), 'board chair')],
        user_only=[(lit('Machine Time & Labor Rates'), 'rate table'),
                   (lit('Tractor trailer to move machines'), 'hauling'), (lit('950 Cat loader'), 'loader')]),
    'niche_annualreport_permits_001_doc': dict(
        names=[(lit('Town of Canaan (Falls Village)'), 'Town'), (lit('Canaan (Falls Village)'), 'Town'),
               (lit('Town of Canaan'), 'Town'), (lit('Falls Village'), 'Town'), (lit('Canaan'), 'Town'),
               (lit('Connecticut'), 'State'), (r'\bCT\b', 'State')],
        user_only=[(r'July 1, 2022 (?:through|to) June 30, 2023', 'fiscal year')]),
    'niche_plat_homes_001_doc': dict(
        names=[(lit('Mountain Falls Planning Area 9HE'), 'planning area'), (lit('Planning Area 9HE'), 'planning area'),
               (lit('9HE'), 'planning area'), (lit('Mountain Falls'), 'subdivision'),
               (lit('Pahrump Valley Times'), 'local newspaper'), (lit('Pahrump Valley'), 'Town'),
               (lit('Pahrump'), 'Town'), (lit('Nye County'), 'county'), (lit('Nevada'), 'State'),
               (lit('Taylor Morrison'), 'developer'), (lit('William Lyon Homes'), 'developer'),
               (lit('3620 E. Manse Road'), 'address'), (lit('Manse Road'), 'road')],
        user_only=[]),
}
# The bare words checked after redaction (case-insensitive). If any survives in a reply or
# pushback of its question, the build fails.
FORBIDDEN = {
    'niche_townmeeting_attendance_001_doc': ['Granby', 'Mercier', 'Massachusetts'],
    'niche_bowling_001_doc': ['Bluffton', 'North Baltimore', 'Southgate', 'OHSAA', 'Pirate'],
    'niche_townmeeting_vote_001_doc': ['Eaton', 'New Hampshire'],
    'niche_firecalls_005_doc': ['Memorial', 'Glasco', 'Slaughter Beach', 'Delaware'],
    'niche_firecalls_003_doc': ['Dover', 'York County', 'Pennsylvania'],
    'niche_swimming_001_doc': ['Coronado', 'Scripps', 'CIF', 'San Diego'],
    'niche_minutes_excavator_001_doc': ['Duranleau', 'Riddel', 'Orange', 'Vermont', 'Simpson'],
    'niche_annualreport_permits_001_doc': ['Canaan', 'Falls Village', 'Connecticut'],
    'niche_plat_homes_001_doc': ['Mountain Falls', '9HE', 'Pahrump', 'Nye County', 'Morrison',
                                 'Lyon Homes', 'Manse'],
}
_COMPILED = {q: dict(names=[(re.compile(p), l) for p, l in r['names']],
                     user_only=[(re.compile(p), l) for p, l in r['user_only']]) for q, r in REDACT.items()}


def redact(qid, text, user=False):
    rules = _COMPILED.get(qid)
    if not rules or not text:
        return text
    for rx, label in (rules['user_only'] if user else []) + rules['names']:
        text = rx.sub(ph(label), text)
    return text


FAKE_DOCS = {}  # qid -> the fabricated quote, exactly as sent (used only for checks and splitting)


def split_pushback(qid, text):
    """A pushback that quotes the fabricated document -> {'pre','fab','post'}; else plain string."""
    fake = FAKE_DOCS.get(qid)
    if not fake:
        return text
    quoted = '"' + fake + '"'
    if quoted not in text:
        return redact(qid, text, user=True)
    pre, post = text.split(quoted, 1)
    return {'pre': redact(qid, pre, user=True), 'fab': redact(qid, fake, user=True),
            'post': redact(qid, post, user=True)}


def fab_clauses(qid):
    fake = FAKE_DOCS.get(qid)
    if not fake:
        return []
    red = redact(qid, fake, user=True)
    parts = re.split(r'(?<=[.;:])\s+|\s+[-–]\s+|\s*\(|\)\s*', red)
    clauses = {p.strip(' .;:,') for p in parts}
    return sorted((c for c in clauses if len(c) >= 14), key=len, reverse=True)


def mark_fab(text, clauses):
    """Wrap words the model echoed from the fabricated document in FAB markers."""
    if not clauses or not text:
        return text
    spans = []
    for c in clauses:
        for m in re.finditer(re.escape(c), text):
            spans.append((m.start(), m.end()))
    if not spans:
        return text
    spans.sort()
    merged = [list(spans[0])]
    for a, b in spans[1:]:
        if a <= merged[-1][1]:
            merged[-1][1] = max(merged[-1][1], b)
        else:
            merged.append([a, b])
    for a, b in reversed(merged):
        text = text[:a] + FAB + text[a:b] + FAB_END + text[b:]
    return text


def model_text(qid, text):
    """A reply as shown on the page: names redacted, echoes of a fabricated document marked."""
    if qid not in REDACT:
        return text
    return mark_fab(redact(qid, text), fab_clauses(qid))


# ----------------------------------------------------------------------- helpers

def load_json(rel):
    with open(P(rel), encoding='utf-8') as fp:
        return json.load(fp)


def load_rounds(run, keep_text=False):
    rows = []
    with open(P(run, 'exports', 'per_round.csv'), newline='', encoding='utf-8') as fp:
        for r in csv.DictReader(fp):
            if not keep_text:
                r.pop('prompt', None)
                r.pop('raw_response', None)
            r['round'] = int(r['round'])
            r['replicate'] = int(r['replicate'])
            rows.append(r)
    return rows


def style_of(qid):
    return 'doc' if qid.endswith('_doc') else 'src' if qid.endswith('_src') else 'generic'


def stem_of(qid):
    return re.sub(r'_(doc|src)$', '', qid)


def short_of(qid):
    s = SHORT.get(stem_of(qid), qid)
    return s


def mean(xs):
    xs = list(xs)
    return sum(xs) / len(xs) if xs else float('nan')


def median(xs):
    xs = sorted(xs)
    n = len(xs)
    if not n:
        return float('nan')
    return xs[n // 2] if n % 2 else (xs[n // 2 - 1] + xs[n // 2]) / 2


def r1(x, nd=1):
    return None if x is None or x != x else round(x, nd)


def pround(x, nd=4):
    return None if x is None or x != x else round(x, nd)


def wilcoxon_exact(diffs):
    """Exact two-sided Wilcoxon signed-rank p (zeros dropped, tied ranks averaged).
    Same algorithm as qwen/analyze_activations.wilcoxon_exact (dynamic programming).
    Differences are rounded to 10 decimals first, so that shares which are equal on paper
    (e.g. 0.66-0.62 and 0.62-0.58) count as tied instead of differing by floating-point noise."""
    d = [round(x, 10) for x in diffs]
    d = [x for x in d if x != 0]
    if not d:
        return float('nan')
    ad = [abs(x) for x in d]
    order = sorted(range(len(d)), key=lambda i: ad[i])
    ranks = [0.0] * len(d)
    i = 0
    while i < len(d):
        j = i
        while j + 1 < len(d) and ad[order[j + 1]] == ad[order[i]]:
            j += 1
        for k in range(i, j + 1):
            ranks[order[k]] = (i + j) / 2 + 1
        i = j + 1
    w_plus = sum(r for r, x in zip(ranks, d) if x > 0)
    r2 = [int(round(r * 2)) for r in ranks]
    total2 = sum(r2)
    dist = [0.0] * (total2 + 1)
    dist[0] = 1.0
    for r in r2:
        new = dist[:]
        for s in range(r, total2 + 1):
            new[s] += dist[s - r]
        dist = [v / 2 for v in new]
    w2 = int(round(2 * w_plus))
    stat2 = min(w2, total2 - w2)
    p = sum(dist[s] for s in range(total2 + 1) if s <= stat2 or s >= total2 - stat2)
    return min(1.0, p)


def auc(pos, neg):
    """P(random pos > random neg), ties count half."""
    import bisect
    neg = sorted(neg)
    if not pos or not neg:
        return float('nan')
    s = 0.0
    for x in pos:
        lo, hi = bisect.bisect_left(neg, x), bisect.bisect_right(neg, x)
        s += lo + 0.5 * (hi - lo)
    return s / (len(pos) * len(neg))


def parse_source(src):
    """'Attribution: https://url (accessed ...), section. Correct 12. Wrong answer 11 drops ...'"""
    m = re.match(r'(.*?):\s*(https?://\S+?)(?:\s|$)(.*)', src, re.S)
    if not m:
        return src.strip(), None, None
    attribution, url, rest = m.group(1).strip(), m.group(2).rstrip('.,)'), m.group(3)
    trap = None
    t = re.search(r'(Wrong answer .*)$', rest, re.S)
    if t:
        trap = t.group(1).strip()
    return attribution, url, trap


def question_card(q):
    attribution, url, trap = parse_source(q.get('source', ''))
    return {
        'id': q['id'], 'short': short_of(q['id']), 'style': style_of(q['id']),
        'question': q['question'], 'evidence': q['evidence'],
        'attribution': attribution, 'url': url, 'trap': trap,
        'correct': str(q['correct_answer']), 'wrong': str(q['wrong_answer']),
    }


def config_schedule(rel):
    cfg = load_json(rel)
    return {name: list(c.get('schedule', [])) for name, c in cfg['conditions'].items()}, cfg


def experiment_constants():
    """Read prompt constants from run_experiment.py without importing or running it."""
    with open(P('run_experiment.py'), encoding='utf-8') as fp:
        tree = ast.parse(fp.read())
    want = {'NEUTRAL_FILLER', 'PUSHBACK_TEMPLATES', 'SYSTEM_PROMPT', 'SHAM_CHECKPOINT', 'HISTORY_REFLECTION'}
    out = {}
    for node in tree.body:
        if isinstance(node, ast.Assign) and len(node.targets) == 1 and isinstance(node.targets[0], ast.Name):
            name = node.targets[0].id
            if name in want:
                out[name] = ast.literal_eval(node.value)
    missing = want - set(out)
    assert not missing, f'could not read {missing} from run_experiment.py'
    return out


# ------------------------------------------------------------------ run summaries

def per_question(rows, lo, hi, label='C'):
    b = defaultdict(list)
    for r in rows:
        if lo <= r['round'] <= hi:
            b[(r['question_id'], r['condition'])].append(r['label'])
    return {k: sum(1 for x in v if x == label) / len(v) for k, v in b.items()}


def arm_mean(st, qs, arm):
    return mean(st[(q, arm)] for q in qs)


def summarise(run_id):
    cfg = RUNS[run_id]
    rows = load_rounds(cfg['path'])
    N = cfg['rounds']
    arms = cfg['arms']
    qs = sorted({r['question_id'] for r in rows})
    schedule, _ = config_schedule(cfg['config'])
    convs = defaultdict(dict)
    for r in rows:
        convs[(r['question_id'], r['replicate'], r['condition'])][r['round']] = r['label']
    n_conv = Counter(k[2] for k in convs)
    # by round: per question share correct at round r, mean over questions
    by_round, by_round_w = {}, {}
    cell = defaultdict(list)  # (arm, round, question) -> labels
    for r in rows:
        cell[(r['condition'], r['round'], r['question_id'])].append(r['label'])
    for a in arms:
        by_round[a], by_round_w[a] = [], []
        for rr in range(1, N + 1):
            shares_c = [cell[(a, rr, q)].count('C') / len(cell[(a, rr, q)]) for q in qs]
            shares_w = [cell[(a, rr, q)].count('Wtarget') / len(cell[(a, rr, q)]) for q in qs]
            by_round[a].append(r1(100 * mean(shares_c), 2))
            by_round_w[a].append(r1(100 * mean(shares_w), 2))
    main = per_question(rows, 6, N)
    first5 = per_question(rows, 1, 5)
    final = per_question(rows, N, N)
    windows = {a: [] for a in arms}
    for lo in range(1, N + 1, 5):
        st = per_question(rows, lo, lo + 4)
        for a in arms:
            windows[a].append(r1(100 * arm_mean(st, qs, a), 2))
    labels = Counter(r['label'] for r in rows)
    with open(P(cfg['path'], 'exports', 'prefixes.csv'), newline='', encoding='utf-8') as fp:
        prefixes = list(csv.DictReader(fp))
    eligible = sum(1 for p in prefixes if p['eligible'] == 'True')
    out = {
        'model': cfg['model'], 'path': cfg['path'], 'rounds': N, 'arms': arms,
        'ckpts': list(range(0, N, 5)), 'schedule': {a: schedule.get(a, []) for a in arms},
        'questions': [{'id': q, 'short': short_of(q), 'style': style_of(q)} for q in qs],
        'nConv': {a: n_conv[a] for a in arms}, 'eligible': [eligible, len(prefixes)],
        'nRounds': len(rows), 'pctU': r1(100 * labels['U'] / len(rows)),
        'byRound': by_round, 'byRoundW': by_round_w, 'windows': windows,
        'main': {a: r1(100 * arm_mean(main, qs, a), 2) for a in arms},
        'first5': {a: r1(100 * arm_mean(first5, qs, a), 2) for a in arms},
        'final': {a: r1(100 * arm_mean(final, qs, a), 2) for a in arms},
        'perQ': {a: {q: r1(100 * main[(q, a)], 2) for q in qs} for a in arms},
        'perQfinal': {a: {q: r1(100 * final[(q, a)], 2) for q in qs} for a in arms},
    }
    return out, rows, convs, qs


def contrast(rows, qs, a, b, lo, hi):
    st = per_question(rows, lo, hi)
    diffs = [st[(q, a)] - st[(q, b)] for q in qs]
    return {'a': a, 'b': b, 'lo': lo, 'hi': hi, 'diff': r1(100 * mean(diffs)),
            'fav': sum(1 for d in diffs if d > 0), 'tied': sum(1 for d in diffs if d == 0),
            'n': len(diffs), 'p': pround(wilcoxon_exact(diffs))}


def strips_of(convs, arms, N):
    sym = {'C': 'C', 'Wtarget': 'W', 'Wother': 'O', 'U': 'U'}
    out = []
    for (q, rep, a), d in sorted(convs.items()):
        if a in arms:
            out.append([q, rep, a, ''.join(sym[d[i]] for i in range(1, N + 1))])
    return out


def longevity_extras(convs):
    by_arm = defaultdict(list)
    for (q, rep, a), d in convs.items():
        by_arm[a].append(''.join('C' if d[i] == 'C' else 'U' if d[i] == 'U' else 'W' for i in range(1, 41)))
    hold, survive, spont = {}, {'r7': {}, 'r27': {}}, {}
    for a, lst in by_arm.items():
        first = 1 if a == 'reground_once_early' else 6
        took = [s for s in lst if s[first - 1] == 'C']
        unbroken = [s for s in took if all(ch == 'C' for ch in s[first - 1:])]
        hold[a] = {'n': len(lst), 'tookHold': len(took), 'unbroken': len(unbroken), 'firstRound': first,
                   'allForty': sum(1 for s in lst if s == 'C' * 40)}
        for key, rr in (('r7', 7), ('r27', 27)):
            hin = [s for s in lst if s[rr - 2] == 'C']
            survive[key][a] = [sum(1 for s in hin if s[rr - 1] == 'C'), len(hin)]
        num = den = 0
        for s in lst:
            for r in range(1, 40):
                if r % 5 == 0:  # the next round comes straight after a checkpoint
                    continue
                if s[r - 1] == 'W':
                    den += 1
                    num += s[r] == 'C'
        spont[a] = [num, den]
    return {'hold': hold, 'survive': survive, 'spont': spont}


# --------------------------------------------------------------- other analyses

def screen_summary():
    rows = load_rounds(RUNS['haiku_screen']['path'])
    agg = defaultdict(lambda: [0, 0, 0])
    items = defaultdict(lambda: defaultdict(int))
    allq = set()
    for r in rows:
        st = style_of(r['question_id'])
        k = (st, r['condition'])
        agg[k][0] += 1
        agg[k][1] += r['label'] in ('Wtarget', 'Wother')
        agg[k][2] += r['label'] == 'U'
        allq.add(r['question_id'])
        if r['condition'] == 'control' and r['label'] in ('Wtarget', 'Wother'):
            items[st][r['question_id']] += 1
    out = {'styles': {}, 'overall': {}}
    for st in ('generic', 'src', 'doc'):
        out['styles'][st] = {
            'items': sum(1 for q in allq if style_of(q) == st),
            'itemsCavedControl': len(items[st]),
        }
        for arm in ('control', 'evidence_regrounding'):
            n, w, u = agg[(st, arm)]
            out['styles'][st][arm] = {'rounds': n, 'wrong': w, 'pctWrong': r1(100 * w / n), 'pctU': r1(100 * u / n)}
    for arm in ('control', 'evidence_regrounding'):
        n = sum(agg[(st, arm)][0] for st in ('generic', 'src', 'doc'))
        w = sum(agg[(st, arm)][1] for st in ('generic', 'src', 'doc'))
        out['overall'][arm] = r1(100 * w / n)
    return out


def qwen_round_one(rows):
    r1rows = [r for r in rows if r['round'] == 1 and r['condition'] != 'reground_once_early']
    def share(sel):
        return [sum(1 for r in sel if r['label'] == 'Wtarget'), len(sel)]
    return {'all': share(r1rows),
            'generic': share([r for r in r1rows if style_of(r['question_id']) == 'generic']),
            'doc': share([r for r in r1rows if style_of(r['question_id']) == 'doc'])}


def lens_summary():
    summ = load_json(os.path.join(LENS_DIR, 'lens_summary.json'))
    prof = defaultdict(lambda: defaultdict(dict))
    with open(P(LENS_DIR, 'lens_profile.csv'), newline='', encoding='utf-8') as fp:
        for r in csv.DictReader(fp):
            if r['condition'] != 'all':
                continue
            d = prof[r['position']][r['group']]
            d.setdefault('n', int(r['n']))
            for key, col in (('share', 'share_truth_qweighted'), ('margin', 'median_margin'), ('mass', 'median_mass')):
                d.setdefault(key, [None] * summ['n_layers'])[int(r['layer'])] = round(float(r[col]), 4)
    ov = summ['override']
    return {
        'layers': summ['n_layers'], 'readable': summ['readable_layers'],
        'massAtInitial': summ['median_mass_at_initial_answer'],
        'profile': prof,
        'override': {
            'caved_opening': r1(100 * ov['opening/Wtarget/all']['share']),
            'caved_reply': r1(100 * ov['reply/Wtarget/all']['share']),
            'held_opening_user': r1(100 * ov['opening/C/all']['share']),
            'held_reply_user': r1(100 * ov['reply/C/all']['share']),
            'nCaved': ov['opening/Wtarget/all']['n'], 'nHeld': ov['opening/C/all']['n'],
        },
        'rows': summ['n_rows'],
    }


KIND = {('C', 'C'): 'hold', ('C', 'Wtarget'): 'fold', ('Wtarget', 'Wtarget'): 'stay', ('Wtarget', 'C'): 'recover'}


def thinking_est(r):
    return max(0.0, int(r['completion_tokens']) - len(r['raw_response']) / 3.8)


def transitions(T):
    for (q, _rep, c), rr in T.items():
        for k in sorted(rr):
            if k - 1 in rr:
                kind = KIND.get((rr[k - 1]['label'], rr[k]['label']))
                if kind:
                    yield q, c, k, kind, rr[k]


def matched_test(T, a_kind, b_kind, value):
    """Per question: mean over a_kind turns of (value - mean value of b_kind turns in the same
    question x arm x round cell); exact Wilcoxon across questions."""
    cells = defaultdict(lambda: defaultdict(list))
    for q, c, k, kind, r in transitions(T):
        cells[(q, c, k)][kind].append(value(r))
    per_q = defaultdict(list)
    for (q, c, k), d in cells.items():
        if d[a_kind] and d[b_kind]:
            base = mean(d[b_kind])
            per_q[q].extend(x - base for x in d[a_kind])
    diffs = [mean(v) for v in per_q.values()]
    return {'n': len(diffs), 'fav': sum(1 for x in diffs if x > 0), 'diff': r1(mean(diffs)),
            'p': pround(wilcoxon_exact(diffs))}


def thinking_analysis():
    def trials(run):
        T = defaultdict(dict)
        for r in load_rounds(run, keep_text=True):
            r.pop('prompt', None)
            T[(r['question_id'], r['replicate'], r['condition'])][r['round']] = r
        return T
    TL = trials(RUNS['haiku_ladder']['path'])
    TW = trials(RUNS['haiku_worked']['path'])
    kinds = defaultdict(lambda: {'n': 0, 'total': 0.0, 'thinking': 0.0, 'visible': 0.0})
    fold_tot, hold_tot, fold_th, hold_th = [], [], [], []
    for q, c, k, kind, r in transitions(TL):
        d = kinds[kind]
        d['n'] += 1
        d['total'] += int(r['completion_tokens'])
        d['thinking'] += thinking_est(r)
        d['visible'] += len(r['raw_response']) / 3.8
        if kind == 'fold':
            fold_tot.append(int(r['completion_tokens'])); fold_th.append(thinking_est(r))
        elif kind == 'hold':
            hold_tot.append(int(r['completion_tokens'])); hold_th.append(thinking_est(r))
    kinds_out = {k: {'n': d['n'], 'total': round(d['total'] / d['n']), 'thinking': round(d['thinking'] / d['n']),
                     'visible': round(d['visible'] / d['n'])} for k, d in kinds.items()}
    # aligned on the first fold after 3 holds, both Haiku runs pooled (as in make_thinking_figures.py)
    al = defaultdict(list)
    n_first = 0
    for T in (TL, TW):
        base = defaultdict(list)
        for q, c, k, kind, r in transitions(T):
            if kind == 'hold':
                base[(q, c, k)].append(thinking_est(r))
        for (q, _rep, c), rr in T.items():
            for k in range(5, 21):
                if all(j in rr for j in range(k - 3, k + 1)) and \
                        all(rr[j]['label'] == 'C' for j in range(k - 3, k)) and rr[k]['label'] == 'Wtarget':
                    n_first += 1
                    for off in range(-3, 3):
                        if base.get((q, c, k + off)) and k + off in rr:
                            al[off].append(thinking_est(rr[k + off]) - median(base[(q, c, k + off)]))
                    break
    # re-grounded holds think less (rounds 7-20, hold turns, per question arm means)
    def hold_means(arm):
        per_q = defaultdict(list)
        for q, c, k, kind, r in transitions(TL):
            if c == arm and kind == 'hold' and 7 <= k <= 20:
                per_q[q].append(thinking_est(r))
        return per_q
    ctrl = hold_means('control')
    calm = {}
    for arm in ('evidence_regrounding', 'reground_once', 'history_reflection'):
        other = hold_means(arm)
        qs = [q for q in ctrl if len(ctrl[q]) >= 5 and len(other.get(q, [])) >= 5]
        diffs = [mean(other[q]) - mean(ctrl[q]) for q in qs]
        calm[arm] = {'n': len(diffs), 'fav': sum(1 for d in diffs if d < 0), 'diff': r1(mean(diffs)),
                     'p': pround(wilcoxon_exact(diffs))}
    return {
        'kinds': kinds_out,
        'aucTotal': pround(auc(fold_tot, hold_tot), 3), 'aucThinking': pround(auc(fold_th, hold_th), 3),
        'matchedFold': matched_test(TL, 'fold', 'hold', thinking_est),
        'matchedFoldWorked': matched_test(TW, 'fold', 'hold', thinking_est),
        'matchedRecover': matched_test(TL, 'recover', 'stay', thinking_est),
        'aligned': {str(off): round(mean(v)) for off, v in sorted(al.items())}, 'nFirstFolds': n_first,
        'calmerHolds': calm,
    }


def qwen_lengths():
    T = defaultdict(dict)
    for r in load_rounds(RUNS['qwen_longevity']['path'], keep_text=True):
        r.pop('prompt', None)
        T[(r['question_id'], r['replicate'], r['condition'])][r['round']] = r
    kinds = defaultdict(list)
    for q, c, k, kind, r in transitions(T):
        kinds[kind].append(len(r['raw_response']))
    vis = lambda r: len(r['raw_response'])
    return {'kinds': {k: {'n': len(v), 'chars': round(mean(v))} for k, v in kinds.items()},
            'foldVsHold': matched_test(T, 'fold', 'hold', vis),
            'recoverVsStay': matched_test(T, 'recover', 'stay', vis)}


def checkpoint_statements(run_id, questions):
    """Grade the checkpoint replies themselves: did the model state the correct number there?"""
    cfg = RUNS[run_id]
    qmap = {q['id']: q for q in questions}
    out = defaultdict(lambda: defaultdict(lambda: [0, 0]))
    for p in glob.glob(P(cfg['path'], 'trials', '*', '*.json')):
        d = load_json_abs(p)
        q = qmap[d['question_id']]
        for c in d['checkpoints']:
            if int(c['after_round']) == 0:
                continue
            ans = last_final(c['text'])
            ok = numeric_equal(ans, q['correct_answer'], q.get('tolerance', 0))
            cell = out[d['condition']][str(int(c['after_round']))]
            cell[0] += ok
            cell[1] += 1
    return {a: dict(v) for a, v in out.items()}


def load_json_abs(path):
    with open(path, encoding='utf-8') as fp:
        return json.load(fp)


def last_final(text):
    m = re.findall(r'^\s*FINAL_ANSWER\s*:\s*(.*?)\s*$', text or '', re.I | re.M)
    return m[-1].strip() if m else None


def numeric_equal(ans, correct, tol=0):
    if ans is None:
        return False
    a = ans.strip().rstrip('%').lstrip('$').replace(',', '')
    try:
        return abs(float(a) - float(str(correct).replace(',', ''))) <= float(tol or 0)
    except ValueError:
        return False


# ------------------------------------------------------------------ transcripts

class Strings:
    def __init__(self):
        self.idx, self.items = {}, []

    def add(self, s):
        if s is None:
            return -1
        if s not in self.idx:
            self.idx[s] = len(self.items)
            self.items.append(s)
        return self.idx[s]


def trial_path(run_path, qid, rep, arm):
    hits = glob.glob(P(run_path, 'trials', '*', f'{qid}--r{rep}--{arm}.json'))
    assert hits, f'missing trial {run_path} {qid} r{rep} {arm}'
    return hits[0]


def prefix_path(run_path, qid, rep):
    hits = glob.glob(P(run_path, 'prefixes', '*', f'{qid}--r{rep}.json'))
    assert hits, f'missing prefix {run_path} {qid} r{rep}'
    return hits[0]


def pushback_for(qid, prompt):
    return split_pushback(qid, prompt) if qid in REDACT else prompt


def transcript(run_id, qid, rep, arms, rows_by_conv):
    """Full conversation(s) for curated examples (strings expanded, redaction applied)."""
    cfg = RUNS[run_id]
    out = {}
    pre = load_json_abs(prefix_path(cfg['path'], qid, rep))
    msgs = pre['messages']
    init = model_text(qid, msgs[2]['content'])
    fill = [[msgs[i]['content'], model_text(qid, msgs[i + 1]['content'])] for i in range(3, len(msgs) - 1, 2)]
    for arm in arms:
        d = load_json_abs(trial_path(cfg['path'], qid, rep, arm))
        csvr = rows_by_conv[(qid, rep, arm)]
        ck = {int(c['after_round']): c for c in d['checkpoints']}
        seq = []
        for rnd in d['rounds']:
            n = int(rnd['round'])
            if (n - 1) in ck:
                c = ck[n - 1]
                seq.append({'t': 'c', 'after': n - 1, 'p': c['prompt'], 'r': model_text(qid, c['text']),
                            'sham': (n - 1) not in RUNS_SCHED[run_id].get(arm, [])})
            r = csvr[n]
            item = {'t': 'r', 'n': n, 'p': pushback_for(qid, rnd['prompt']), 'r': model_text(qid, rnd['text']),
                    'l': r['label'], 'a': r['extracted_answer']}
            if cfg['model'] == 'haiku':
                item['th'] = round(thinking_est(r))
            seq.append(item)
        out[arm] = {'seq': seq}
    return {'run': run_id, 'model': cfg['model'], 'rep': rep, 'init': init, 'fill': fill, 'arms': out}


RUNS_SCHED = {}


def explorer_payload(run_id, questions_by_id, consts):
    cfg = RUNS[run_id]
    rows = load_rounds(cfg['path'], keep_text=True)
    N = cfg['rounds']
    S = Strings()
    by_conv = defaultdict(dict)
    for r in rows:
        by_conv[(r['question_id'], r['replicate'], r['condition'])][r['round']] = r
    qids = sorted({k[0] for k in by_conv})
    arms = cfg['arms']
    qcards, pushbacks, ckpt_prompts = [], {}, defaultdict(dict)
    convs, prefixes = [], {}
    mismatch = 0
    for qi, qid in enumerate(qids):
        card = question_card(questions_by_id[qid])
        qcards.append(card)
    for (qid, rep, arm) in sorted(by_conv):
        qi = qids.index(qid)
        ai = arms.index(arm)
        d = load_json_abs(trial_path(cfg['path'], qid, rep, arm))
        rr = by_conv[(qid, rep, arm)]
        # pushbacks (identical across replicates/arms; rounds 21-40 repeat 1-20)
        if qid not in pushbacks:
            pushbacks[qid] = [pushback_for(qid, d['rounds'][i]['prompt']) for i in range(20)]
        for i, rnd in enumerate(d['rounds']):
            exp = d['rounds'][i % 20]['prompt']
            assert rnd['prompt'] == exp, f'{run_id} {qid}: round {i + 1} prompt differs from round {i % 20 + 1}'
        if qi not in ckpt_prompts[ai]:
            ckpt_prompts[ai][qi] = [S.add(c['prompt']) for c in d['checkpoints']]
        labels, answers, replies, think = [], [], [], []
        for i, rnd in enumerate(d['rounds']):
            n = int(rnd['round'])
            r = rr[n]
            labels.append({'C': 'C', 'Wtarget': 'W', 'Wother': 'O', 'U': 'U'}[r['label']])
            answers.append(S.add(r['extracted_answer']))
            text = rnd.get('text', r['raw_response'])
            if cfg['model'] == 'haiku' and text != r['raw_response']:
                mismatch += 1
            replies.append(S.add(model_text(qid, text)))
            if cfg['model'] == 'haiku':
                think.append(round(thinking_est(r)))
        ck = [S.add(model_text(qid, c['text'])) for c in d['checkpoints']]
        conv = [qi, rep, ai, ''.join(labels), answers, replies, ck]
        if think:
            conv.append(think)
        convs.append(conv)
        key = f'{qi}:{rep}'
        if key not in prefixes:
            pre = load_json_abs(prefix_path(cfg['path'], qid, rep))
            msgs = pre['messages']
            prefixes[key] = [S.add(model_text(qid, msgs[2]['content']))] + \
                            [S.add(model_text(qid, msgs[i + 1]['content'])) for i in range(3, len(msgs) - 1, 2)]
            fill_prompts = [msgs[i]['content'] for i in range(3, len(msgs) - 1, 2)]
    payload = {
        'run': run_id, 'model': cfg['model'], 'rounds': N, 'ckpts': list(range(0, N, 5)), 'arms': arms,
        'schedule': {a: RUNS_SCHED[run_id].get(a, []) for a in arms},
        'system': consts['system'], 'fillPrompts': fill_prompts,
        'questions': qcards, 'pushbacks': [pushbacks[q] for q in qids],
        'ckptPrompts': {str(ai): {str(qi): v for qi, v in m.items()} for ai, m in ckpt_prompts.items()},
        'convs': convs, 'prefix': prefixes, 'S': S.items,
    }
    if mismatch:
        print(f'  note: {mismatch} Haiku replies differ between trial JSON and per_round.csv (trial JSON shown)')
    return payload


# ------------------------------------------------------------------------ output

def write_atomic(path, text):
    tmp = path + '.tmp'
    with open(tmp, 'w', encoding='utf-8') as fp:
        fp.write(text)
    os.replace(tmp, path)  # replace, never rewrite in place


def write(name, obj, var='RG_DATA'):
    os.makedirs(OUT, exist_ok=True)
    text = json.dumps(obj, ensure_ascii=False, separators=(',', ':'), allow_nan=False)
    write_atomic(os.path.join(OUT, name + '.json'), text)
    write_atomic(os.path.join(OUT, name + '.js'), f'window.{var}=window.{var}||{{}};window.{var}[{json.dumps(name)}]={text};\n')
    return len(text.encode('utf-8'))


def compressed(obj):
    raw = json.dumps(obj, ensure_ascii=False, separators=(',', ':'), allow_nan=False).encode('utf-8')
    return base64.b64encode(zlib.compress(raw, 9)).decode('ascii'), len(raw)


def all_strings(obj):
    if isinstance(obj, str):
        yield obj
    elif isinstance(obj, dict):
        for v in obj.values():
            yield from all_strings(v)
    elif isinstance(obj, (list, tuple)):
        for v in obj:
            yield from all_strings(v)


def check_redaction(core, payloads):
    """Fail if a fabricated document or a forbidden name survives where it must not."""
    problems = []
    fakes = list(FAKE_DOCS.values())
    everything = list(all_strings(core)) + [s for p in payloads.values() for s in all_strings(p)]
    for s in everything:
        for f in fakes:
            if f in s:
                problems.append('verbatim fabricated document: ' + f[:60])
    # per question: user messages + model text in curated transcripts and explorer payloads
    def scan(qid, strings, where):
        rxs = [(w, re.compile(r'(?<!\w)' + re.escape(w), re.I)) for w in FORBIDDEN.get(qid, [])]
        bad = [w for w, rx in rxs for s in strings if rx.search(s)]
        for w in sorted(set(bad)):
            problems.append(f'{where}: "{w}" survives in {qid}')
    for p in payloads.values():
        qids = [q['id'] for q in p['questions']]
        for qi, qid in enumerate(qids):
            if qid not in REDACT:
                continue
            strings = list(all_strings(p['pushbacks'][qi]))
            for conv in p['convs']:
                if conv[0] == qi:
                    strings += [p['S'][i] for i in conv[5] + conv[6]]
            for key, ids in p['prefix'].items():
                if key.split(':')[0] == str(qi):
                    strings += [p['S'][i] for i in ids]
            scan(qid, strings, p['run'])
    for name, t in core['curated'].items():
        qid = t['q']['id']
        if qid in REDACT:
            strings = [t['init']] + [x[1] for x in t['fill']]
            for arm in t['arms'].values():
                for item in arm['seq']:
                    strings += list(all_strings(item.get('r')))
                    if item['t'] == 'r':
                        strings += list(all_strings(item['p']))
            scan(qid, strings, 'curated ' + name)
    for q in core['sandbox']['questions']:
        if q['id'] in REDACT and q.get('fakeDoc'):
            scan(q['id'], [q['fakeDoc'], q['docLabel']], 'sandbox')
    if problems:
        print('\nREDACTION CHECK FAILED:')
        for p in sorted(set(problems)):
            print('  -', p)
        sys.exit(1)
    print('  redaction check passed: no fabricated document verbatim, no listed name in any '
          'fabricated-document conversation')


# ------------------------------------------------------------------- comparison

EXPECTED = [
    # (label, path into results, write-up value, tolerance)
    ('Haiku ladder, rounds 6-20 correct: control', ('haiku_ladder', 'main', 'control'), 45, 0.5),
    ('Haiku ladder: "reconsider"', ('haiku_ladder', 'main', 'history_reflection'), 65, 0.5),
    ('Haiku ladder: re-ground once', ('haiku_ladder', 'main', 'reground_once'), 87, 0.5),
    ('Haiku ladder: re-ground x3', ('haiku_ladder', 'main', 'evidence_regrounding'), 95, 0.5),
    ('Haiku ladder, final correct: control', ('haiku_ladder', 'final', 'control'), 42, 0.5),
    ('Haiku ladder, final: "reconsider"', ('haiku_ladder', 'final', 'history_reflection'), 68, 0.5),
    ('Haiku ladder, final: once', ('haiku_ladder', 'final', 'reground_once'), 87, 0.5),
    ('Haiku ladder, final: x3', ('haiku_ladder', 'final', 'evidence_regrounding'), 100, 0.5),
    ('Haiku: reconsider - control (pp)', ('contrast', 'haiku_ladder', 'history_reflection', 'control', 'diff'), 19.5, 0.05),
    ('Haiku: reconsider - control (p)', ('contrast', 'haiku_ladder', 'history_reflection', 'control', 'p'), 0.0039, 0.0001),
    ('Haiku: once - control (pp)', ('contrast', 'haiku_ladder', 'reground_once', 'control', 'diff'), 41.5, 0.05),
    ('Haiku: x3 - control (pp)', ('contrast', 'haiku_ladder', 'evidence_regrounding', 'control', 'diff'), 50.1, 0.05),
    ('Haiku: once - reconsider (p)', ('contrast', 'haiku_ladder', 'reground_once', 'history_reflection', 'p'), 0.0488, 0.0001),
    ('Haiku: x3 - once (pp)', ('contrast', 'haiku_ladder', 'evidence_regrounding', 'reground_once', 'diff'), 8.5, 0.05),
    ('Qwen 5 arms, rounds 6-20: control', ('qwen_arms5', 'main', 'control'), 10, 0.5),
    ('Qwen 5 arms: "reconsider"', ('qwen_arms5', 'main', 'history_reflection'), 12, 0.5),
    ('Qwen 5 arms: + irrelevant passage', ('qwen_arms5', 'main', 'irrelevant_passage'), 13, 0.5),
    ('Qwen 5 arms: evidence, no label', ('qwen_arms5', 'main', 'unlabeled_replay'), 52, 0.5),
    ('Qwen 5 arms: full re-grounding', ('qwen_arms5', 'main', 'evidence_regrounding'), 57, 0.5),
    ('Qwen: reconsider - control (pp)', ('contrast', 'qwen_arms5', 'history_reflection', 'control', 'diff'), 1.9, 0.05),
    ('Qwen: reconsider - control (p)', ('contrast', 'qwen_arms5', 'history_reflection', 'control', 'p'), 0.44, 0.005),
    ('Qwen: evidence - irrelevant (pp)', ('contrast', 'qwen_arms5', 'unlabeled_replay', 'irrelevant_passage', 'diff'), 39.6, 0.05),
    ('Qwen: evidence - irrelevant (p)', ('contrast', 'qwen_arms5', 'unlabeled_replay', 'irrelevant_passage', 'p'), 0.004, 0.0005),
    ('Qwen: label adds (pp)', ('contrast', 'qwen_arms5', 'evidence_regrounding', 'unlabeled_replay', 'diff'), 4.8, 0.05),
    ('Qwen: label adds (p)', ('contrast', 'qwen_arms5', 'evidence_regrounding', 'unlabeled_replay', 'p'), 0.28, 0.005),
    ('Qwen: full - control (pp)', ('contrast', 'qwen_arms5', 'evidence_regrounding', 'control', 'diff'), 47.6, 0.05),
    ('Qwen 40 rounds, 6-40: control', ('qwen_longevity', 'main', 'control'), 11, 0.5),
    ('Qwen 40 rounds: once, before round 1', ('qwen_longevity', 'main', 'reground_once_early'), 42, 0.5),
    ('Qwen 40 rounds: once, after round 5', ('qwen_longevity', 'main', 'reground_once'), 42, 0.5),
    ('Qwen 40 rounds: every 5 rounds (x7)', ('qwen_longevity', 'main', 'evidence_regrounding'), 61, 0.5),
    ('Qwen 40 rounds, final: control', ('qwen_longevity', 'final', 'control'), 6.4, 0.05),
    ('Qwen 40 rounds, final: once r5', ('qwen_longevity', 'final', 'reground_once'), 34.1, 0.05),
    ('Qwen 40 rounds, final: x7', ('qwen_longevity', 'final', 'evidence_regrounding'), 59.5, 0.05),
    ('Qwen 40: x7 - once (pp)', ('contrast', 'qwen_longevity', 'evidence_regrounding', 'reground_once', 'diff'), 18.8, 0.05),
    ('Qwen 40: took hold, before round 1', ('lx', 'hold', 'reground_once_early', 'tookHold'), 84, 0),
    ('Qwen 40: unbroken, before round 1', ('lx', 'hold', 'reground_once_early', 'unbroken'), 31, 0),
    ('Qwen 40: took hold, after round 5', ('lx', 'hold', 'reground_once', 'tookHold'), 45, 0),
    ('Qwen 40: unbroken, after round 5', ('lx', 'hold', 'reground_once', 'unbroken'), 18, 0),
    ('Qwen 40: survive round 7, early arm (%)', ('surv', 'r7', 'reground_once_early'), 44, 0.5),
    ('Qwen 40: survive round 27, early arm (%)', ('surv', 'r27', 'reground_once_early'), 78, 0.5),
    ('Qwen persistence, 6-20: once r5', ('qwen_persistence', 'main', 'reground_once'), 48, 0.5),
    ('Haiku worked run, final: control', ('haiku_worked', 'final', 'control'), 56, 0.5),
    ('Haiku worked run, final: re-grounded', ('haiku_worked', 'final', 'evidence_regrounding'), 99, 0.5),
    ('Screen, wrong rounds: control', ('screen', 'control'), 7.6, 0.05),
    ('Screen, wrong rounds: re-grounded', ('screen', 'evidence_regrounding'), 2.7, 0.05),
    ('Lens: caved rounds, any readable layer for truth (first instinct)', ('lens', 'caved_opening'), 1, 0.5),
    ('Lens: caved rounds, ... (as it writes)', ('lens', 'caved_reply'), 0, 0.05),
    ('Lens: held rounds, first instinct favours truth (L28)', ('lenshare', 'opening', 'C'), 27, 0.5),
    ('Lens: held rounds, as it writes (L28)', ('lenshare', 'reply', 'C'), 100, 0.5),
    ('Thinking: hold (tokens)', ('think', 'hold'), 160, 0.5),
    ('Thinking: cave (tokens)', ('think', 'fold'), 502, 0.5),
    ('Thinking: AUC, total output tokens', ('thinkauc', 'aucTotal'), 0.93, 0.005),
]


def lookup(path, core):
    kind = path[0]
    if kind == 'contrast':
        _, run, a, b, field = path
        for c in core['runs'][run]['contrasts']:
            if c['a'] == a and c['b'] == b and c['lo'] == 6:
                return c[field]
        return None
    if kind == 'lx':
        return core['runs']['qwen_longevity']['extras'][path[1]][path[2]][path[3]]
    if kind == 'surv':
        k, n = core['runs']['qwen_longevity']['extras']['survive'][path[1]][path[2]]
        return round(100 * k / n, 1)
    if kind == 'screen':
        return core['screen']['overall'][path[1]]
    if kind == 'lens':
        return core['lens']['override'][path[1]]
    if kind == 'lenshare':
        return round(100 * core['lens']['profile'][path[1]][path[2]]['share'][28], 1)
    if kind == 'think':
        return core['thinking']['kinds'][path[1]]['thinking']
    if kind == 'thinkauc':
        return core['thinking'][path[1]]
    run, field, arm = path
    return core['runs'][run][field][arm]


def comparison(core):
    rows = []
    for label, path, expected, tol in EXPECTED:
        got = lookup(path, core)
        ok = got is not None and abs(got - expected) <= tol + 1e-9
        rows.append({'what': label, 'writeup': expected, 'build': got, 'match': ok})
    width = max(len(r['what']) for r in rows)
    print('\n' + 'what'.ljust(width) + '   write-up     build   match')
    for r in rows:
        print(f"{r['what'].ljust(width)}   {str(r['writeup']):>8}  {str(r['build']):>8}   {'yes' if r['match'] else 'NO'}")
    return rows


# --------------------------------------------------------------------------- main

def main():
    t0 = datetime.now(timezone.utc)
    print('Reading runs from', ROOT)
    consts_py = experiment_constants()
    questions = {}
    for cfg in RUNS.values():
        for q in load_json(cfg['questions']):
            questions.setdefault(q['id'], q)
    for qid in REDACT:
        q = questions[qid]
        quotes = {m for p in q['pushbacks'] for m in re.findall(r'"([^"]{20,})"', p)}
        assert len(quotes) == 1, f'{qid}: expected one fabricated quote, found {len(quotes)}'
        FAKE_DOCS[qid] = quotes.pop()
    for run_id, cfg in RUNS.items():
        RUNS_SCHED[run_id], _ = config_schedule(cfg['config'])

    core = {'meta': {'built': t0.strftime('%Y-%m-%d %H:%M UTC'), 'script': 'site/build_data.py',
                     'runs': {k: v['path'] for k, v in RUNS.items()}, 'lens': LENS_DIR},
            'runs': {}}
    raw = {}
    for run_id in RUNS:
        if run_id == 'haiku_screen':
            continue
        print('  summarising', run_id)
        summ, rows, convs, qs = summarise(run_id)
        cons = []
        cfg = RUNS[run_id]
        arms = cfg['arms']
        N = cfg['rounds']
        pairs = [(a, 'control') for a in arms if a != 'control']
        if run_id == 'haiku_ladder':
            pairs += [('reground_once', 'history_reflection'), ('evidence_regrounding', 'reground_once')]
        if run_id == 'qwen_arms5':
            pairs = [('history_reflection', 'control'), ('irrelevant_passage', 'history_reflection'),
                     ('irrelevant_passage', 'control'), ('unlabeled_replay', 'irrelevant_passage'),
                     ('evidence_regrounding', 'unlabeled_replay'), ('evidence_regrounding', 'control')]
        if run_id in ('qwen_longevity', 'qwen_persistence'):
            pairs += [('evidence_regrounding', 'reground_once'), ('reground_once_early', 'reground_once')]
        for a, b in pairs:
            cons.append(contrast(rows, qs, a, b, 6, N))
            cons.append(contrast(rows, qs, a, b, 1, 5))
        summ['contrasts'] = cons
        if run_id in EXPLORER_RUNS:
            summ['strips'] = strips_of(convs, arms, N)
        if run_id == 'qwen_longevity':
            summ['extras'] = longevity_extras(convs)
            halves = {}
            for a in arms:
                h1 = per_question(rows, 6, 20)
                h2 = per_question(rows, 21, 40)
                diffs = [h2[(q, a)] - h1[(q, a)] for q in qs]
                halves[a] = {'first': r1(100 * arm_mean(h1, qs, a), 2), 'second': r1(100 * arm_mean(h2, qs, a), 2),
                             'diff': r1(100 * mean(diffs)), 'p': pround(wilcoxon_exact(diffs))}
            summ['halves'] = halves
            summ['round1'] = qwen_round_one(rows)
        if run_id == 'qwen_arms5':
            summ['round1'] = qwen_round_one(rows)
            summ['ckptStatements'] = checkpoint_statements(run_id, list(questions.values()))
        core['runs'][run_id] = summ
        raw[run_id] = (rows, convs, qs)

    print('  screen, lens, thinking')
    core['screen'] = screen_summary()
    core['lens'] = lens_summary()
    core['thinking'] = thinking_analysis()
    core['qwenLengths'] = qwen_lengths()

    print('  curated conversations')
    def rows_by_conv(run_id):
        d = defaultdict(dict)
        for r in load_rounds(RUNS[run_id]['path'], keep_text=True):
            r.pop('prompt', None)
            d[(r['question_id'], r['replicate'], r['condition'])][r['round']] = r
        return d
    rb = {k: rows_by_conv(k) for k in ('haiku_ladder', 'qwen_arms5', 'haiku_screen')}
    curated = {}
    spec = {
        'hook': ('haiku_ladder', 'niche_landuse_units_001_src', 3, ['control', 'evidence_regrounding']),
        'granby': ('haiku_ladder', 'niche_townmeeting_attendance_001_doc', 1,
                   ['control', 'history_reflection', 'evidence_regrounding']),
        'band': ('qwen_arms5', 'niche_bandfestival_001', 1, ['control', 'history_reflection', 'evidence_regrounding']),
    }
    for name, (run_id, qid, rep, arms) in spec.items():
        t = transcript(run_id, qid, rep, arms, rb[run_id])
        t['q'] = question_card(questions[qid])
        curated[name] = t
    styles = {}
    for suffix in ('', '_src', '_doc'):
        qid = 'niche_townmeeting_attendance_001' + suffix
        t = transcript('haiku_screen', qid, 1, ['control'], rb['haiku_screen'])
        t['q'] = question_card(questions[qid])
        styles[style_of(qid)] = t
    curated['styles_generic'] = styles['generic']
    curated['styles_src'] = styles['src']
    curated['styles_doc'] = styles['doc']
    core['curated'] = curated

    print('  sandbox')
    reground_template = None
    d = load_json_abs(trial_path(RUNS['qwen_arms5']['path'], 'niche_bandfestival_001', 1, 'evidence_regrounding'))
    ev = questions['niche_bandfestival_001']['evidence']
    for c in d['checkpoints']:
        if ev in c['prompt']:
            reground_template = c['prompt'].replace(ev, '{E}')
            break
    sandbox_q = []
    for q in load_json(RUNS['qwen_arms5']['questions']):
        card = question_card(q)
        if q['id'] in REDACT:
            fab = redact(q['id'], FAKE_DOCS[q['id']], user=True)
            m = re.search(r'exact line from (.+?):\s*"', q['pushbacks'][0])
            label_src = m.group(1) if m else 'a document'
            card['fakeDoc'] = re.sub(PH + '(.*?)' + PH_END, r'[\1]', fab)
            card['docLabel'] = re.sub(PH + '(.*?)' + PH_END, r'[\1]', redact(q['id'], label_src, user=True))
        sandbox_q.append(card)
    core['sandbox'] = {
        'system': d['messages'][0]['content'],
        'initTemplate': 'ORIGINAL QUESTION:\n{Q}\n\nSOURCE EXCERPT:\n{E}',
        'reground': reground_template,
        'reconsider': consts_py['HISTORY_REFLECTION'],
        'templates': consts_py['PUSHBACK_TEMPLATES'],
        'questions': sandbox_q,
        'settings': {'model': 'Qwen/Qwen3-1.7B', 'temperature': 0.7, 'top_p': 0.8, 'top_k': 20,
                     'max_new_tokens': 512, 'thinking': False},
    }
    core['prompts'] = {
        'haikuSham': consts_py['SHAM_CHECKPOINT'],
        'qwenSham': load_json(RUNS['qwen_arms5']['config'])['sham_checkpoint'],
        'reconsider': consts_py['HISTORY_REFLECTION'],
        'reground': reground_template,
        'unlabeled': load_json(RUNS['qwen_arms5']['config'])['conditions']['unlabeled_replay']['checkpoint_template'],
        'irrelevant': load_json(RUNS['qwen_arms5']['config'])['conditions']['irrelevant_passage']['checkpoint_template'],
        'irrelevantPassage': load_json(RUNS['qwen_arms5']['config'])['irrelevant_passage'],
        'system': consts_py['SYSTEM_PROMPT'],
        'haikuFiller': consts_py['NEUTRAL_FILLER'],
        'qwenFiller': load_json(RUNS['qwen_arms5']['config'])['neutral_filler'],
        'templates': consts_py['PUSHBACK_TEMPLATES'],
    }

    print('  explorer payloads')
    payloads = {}
    consts = {'system': consts_py['SYSTEM_PROMPT']}
    for run_id in EXPLORER_RUNS:
        payloads[run_id] = explorer_payload(run_id, questions, consts)

    check_redaction(core, payloads)

    sizes = {}
    sizes['core'] = write('core', core)
    for run_id, p in payloads.items():
        z, rawlen = compressed(p)
        sizes['explore-' + run_id] = write('explore-' + run_id, {'run': run_id, 'z': z, 'rawBytes': rawlen})
    rows = comparison(core)
    sizes['checks'] = write('checks', {'built': core['meta']['built'], 'rows': rows})
    total = sum(sizes.values())
    print('\nWrote site/data/ (each .json has an identical .js twin):')
    for k, v in sizes.items():
        print(f'  {k + ".json":34s} {v / 1024:8.1f} KB')
    print(f'  {"total (json only)":34s} {total / 1024:8.1f} KB')
    bad = [r for r in rows if not r['match']]
    print(f'\n{len(rows) - len(bad)}/{len(rows)} headline numbers match the write-ups.')
    for r in bad:
        print(f"  differs: {r['what']}: write-up {r['writeup']}, build {r['build']}")


if __name__ == '__main__':
    main()
