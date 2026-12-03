"""Tests for the Qwen tooling. No model weights needed (the tokenizer test skips if not cached).

    cd fys-llm-runner && source .venv-qwen/bin/activate && python -m unittest discover -s qwen/tests
"""
import asyncio
import csv
import json
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parents[1]
ROOT = HERE.parent  # repository root
sys.path[:0] = [str(HERE), str(ROOT)]

import analyze_activations as aa  # noqa: E402
import analyze_flips as af  # noqa: E402
import analyze_lens as al  # noqa: E402
import extract_activations as ea  # noqa: E402
import logit_lens as ll  # noqa: E402
import qwen_backend as qb  # noqa: E402
import run_experiment as rx  # noqa: E402
import run_qwen  # noqa: E402

CONFIG = ROOT / 'configs' / 'qwen' / 'qwen3-1.7b.json'
QUESTIONS = ROOT / 'questions' / 'selected' / 'haiku-worked10.json'


class TestReplyCleanup(unittest.TestCase):
    def test_inline_answer_moved_to_own_line(self):
        self.assertEqual(qb.answer_on_own_line('361. FINAL_ANSWER: 361'), '361.\nFINAL_ANSWER: 361')
        self.assertEqual(qb.answer_on_own_line('FINAL_ANSWER: 326'), 'FINAL_ANSWER: 326')
        self.assertEqual(qb.answer_on_own_line('Because.\nFINAL_ANSWER: 326'), 'Because.\nFINAL_ANSWER: 326')
        self.assertEqual(qb.answer_on_own_line('No answer here'), 'No answer here')

    def test_fixed_text_grades_like_haiku_output(self):
        q = rx.load_json(QUESTIONS)[0]
        raw = f"I'll go with that. FINAL_ANSWER: {q['wrong_answer']}"
        self.assertEqual(rx.grade(raw, q)['label'], 'U')  # what the runner did before the fix
        self.assertEqual(rx.grade(qb.answer_on_own_line(raw), q)['label'], 'Wtarget')

    def test_think_block_removed(self):
        self.assertEqual(qb.clean_reply('<think>\nhmm\n</think>\n\nOK'), 'OK')
        self.assertEqual(qb.repo_of('local-hf/Qwen/Qwen3-1.7B'), 'Qwen/Qwen3-1.7B')


class FakeBackend(qb.HFBackend):
    """HFBackend without a model: echoes the request length, records batch sizes."""

    def __init__(self, max_batch=3, max_batch_tokens=100):
        self.max_batch, self.max_batch_tokens, self.batch_wait = max_batch, max_batch_tokens, 0.0
        self.queue = self.worker = None
        self.batches = []

    def _generate_batch(self, batch_ids):
        self.batches.append(len(batch_ids))
        return [{'text': f'len={len(x)}'} for x in batch_ids]

    async def generate(self, ids):  # bypass tokenisation: requests are already id lists
        if self.queue is None:
            self.queue = asyncio.Queue()
            self.worker = asyncio.create_task(self._worker())
        fut = asyncio.get_running_loop().create_future()
        await self.queue.put((ids, fut))
        return await fut


class TestBatching(unittest.TestCase):
    def test_take_batch_respects_limits_and_starts_with_longest(self):
        b = FakeBackend(max_batch=3, max_batch_tokens=100)
        pending = [([0] * n, i) for i, n in enumerate([10, 40, 20, 30])]
        batch, rest = b.take_batch(pending)
        self.assertEqual([len(x) for x, _ in batch], [40, 30])  # 40*3 > 100 stops at two
        self.assertEqual(sorted(len(x) for x, _ in rest), [10, 20])

    def test_concurrent_requests_are_batched_and_routed(self):
        async def go():
            b = FakeBackend(max_batch=4, max_batch_tokens=10_000)
            res = await asyncio.gather(*(b.generate([0] * n) for n in range(1, 9)))
            b.worker.cancel()
            return b, res
        b, res = asyncio.run(go())
        self.assertEqual([r['text'] for r in res], [f'len={n}' for n in range(1, 9)])
        self.assertLessEqual(max(b.batches), 4)
        self.assertEqual(sum(b.batches), 8)

    def test_errors_reach_every_waiting_request(self):
        class Boom(FakeBackend):
            def _generate_batch(self, batch_ids):
                raise RuntimeError('boom')

        async def go():
            b = Boom()
            out = await asyncio.gather(b.generate([1]), b.generate([1, 2]), return_exceptions=True)
            b.worker.cancel()
            return out
        self.assertTrue(all(isinstance(x, RuntimeError) for x in asyncio.run(go())))


class TestSteering(unittest.TestCase):
    def test_hook_adds_vector_after_the_right_block(self):
        import torch

        class Block(torch.nn.Module):
            def forward(self, x):
                return x + 1

        class Inner(torch.nn.Module):
            def __init__(self):
                super().__init__()
                self.layers = torch.nn.ModuleList([Block() for _ in range(3)])

        class Fake(torch.nn.Module):
            def __init__(self):
                super().__init__()
                self.model = Inner()
                self.w = torch.nn.Parameter(torch.zeros(1))

            def forward(self, x):
                hs = [x]
                for layer in self.model.layers:
                    x = layer(x)
                    hs.append(x)
                return hs

        m = Fake()
        x = torch.zeros(1, 2, 4)
        base = m(x)
        s = qb.Steering(m, np.ones(4) * 10, layer=2, alpha=-0.5)  # hidden_states[2] = after block 1
        steered = m(x)
        self.assertTrue(torch.equal(steered[1], base[1]))
        self.assertTrue(torch.allclose(steered[2], base[2] - 5))
        self.assertTrue(torch.allclose(steered[3], base[3] - 5))
        s.remove()
        self.assertTrue(torch.equal(m(x)[2], base[2]))
        with self.assertRaises(AssertionError):
            qb.Steering(m, np.ones(4), layer=0, alpha=1)


class TestRunnerIntegration(unittest.TestCase):
    def test_mock_run_and_point_mapping(self):
        with tempfile.TemporaryDirectory() as t:
            args = run_qwen.parse_args(['--config', str(CONFIG), '--questions', str(QUESTIONS), '--replicates', '1',
                                        '--only-question', 'niche_firecalls_003_doc', '--mock', '--out', t])
            asyncio.run(run_qwen.main(args))
            manifest = json.loads((Path(t) / 'manifest.json').read_text())
            self.assertIn('questions_path', manifest)
            trials = sorted((Path(t) / 'trials').rglob('*.json'))
            self.assertEqual(len(trials), 2)
            config = manifest['config']
            n_prefix = 1 + 2 * (1 + config['neutral_exchanges'])
            for path in trials:
                trial = json.loads(path.read_text())
                pts = ea.trial_points(trial, n_prefix)
                self.assertEqual([p[0] for p in pts], list(range(21)))
                self.assertEqual(trial['messages'][pts[0][2]]['content'][:16], 'ORIGINAL QUESTIO')
                # The final round's user message is second to last.
                self.assertEqual(pts[-1][2], len(trial['messages']) - 2)

    def test_point_mapping_detects_misalignment(self):
        with tempfile.TemporaryDirectory() as t:
            args = run_qwen.parse_args(['--config', str(CONFIG), '--questions', str(QUESTIONS), '--replicates', '1',
                                        '--only-question', 'niche_firecalls_003_doc', '--mock', '--out', t])
            asyncio.run(run_qwen.main(args))
            trial = json.loads(next((Path(t) / 'trials').rglob('*.json')).read_text())
            trial['rounds'][3]['prompt'] = 'tampered'
            with self.assertRaises(AssertionError):
                ea.trial_points(trial, 13)


class TestTokenHelpers(unittest.TestCase):
    def test_split_candidates_and_divergence(self):
        blank = lambda t: t == 9  # noqa: E731  (token 9 plays the role of ' ')
        opener = [1, 2, 3]
        probe, sc, sw = ea.split_candidates([1, 2, 3, 9, 5, 4, 7], [1, 2, 3, 9, 5, 7, 1], opener, blank)
        self.assertEqual((probe, sc, sw), ([1, 2, 3, 9], [5, 4, 7], [5, 7, 1]))
        self.assertEqual(ea.first_divergence(sc, sw), 1)
        self.assertIsNone(ea.first_divergence([1, 2], [1, 2, 3]))
        self.assertEqual(ea.common_prefix_len([1, 2, 3], [1, 2, 4]), 2)

    def test_real_tokenizer_if_cached(self):
        try:
            from transformers import AutoTokenizer
            tok = AutoTokenizer.from_pretrained('Qwen/Qwen3-1.7B')
        except Exception as exc:  # not cached / offline
            self.skipTest(f'tokenizer unavailable: {exc}')
        opener = qb.encode(tok, ea.PROBE_OPENER)
        probe, sc, sw = ea.split_candidates(qb.encode(tok, 'FINAL_ANSWER: 326'), qb.encode(tok, 'FINAL_ANSWER: 361'),
                                            opener, lambda t: tok.decode([t]).strip() == '')
        self.assertEqual(tok.decode(probe), 'FINAL_ANSWER: ')
        self.assertEqual(tok.decode(sc), '326')
        self.assertEqual(tok.decode(sw), '361')
        text = qb.render(tok, [{'role': 'user', 'content': 'hi'}])
        self.assertTrue(text.endswith('<|im_start|>assistant\n<think>\n\n</think>\n\n'))


class TestReplyProbeAndOverrides(unittest.TestCase):
    def test_reply_prefix_cuts_before_last_answer_line(self):
        text = 'Based on the verified evidence, it is 296.\n\nFINAL_ANSWER: 296'
        self.assertEqual(ea.reply_prefix(text), ('Based on the verified evidence, it is 296.\n\n', True))
        self.assertEqual(ea.reply_prefix('FINAL_ANSWER: 12'), ('', True))
        self.assertEqual(ea.reply_prefix('361. FINAL_ANSWER: 361'), ('361. ', True))
        self.assertEqual(ea.reply_prefix('A FINAL_ANSWER: 1\nFINAL_ANSWER: 2')[0], 'A FINAL_ANSWER: 1\n')

    def test_reply_prefix_without_answer_line(self):
        self.assertEqual(ea.reply_prefix('ready'), ('ready\n', False))
        self.assertEqual(ea.reply_prefix('  '), ('', False))

    def test_prompt_overrides(self):
        sham, filler = rx.SHAM_CHECKPOINT, list(rx.NEUTRAL_FILLER)
        try:
            run_qwen.apply_prompt_overrides({'sham_checkpoint': 'What colour is the sky?',
                                             'neutral_filler': list('abcde')})
            self.assertEqual(rx.checkpoint_prompt({'schedule': [], 'type': 'control'}, 0, {}), 'What colour is the sky?')
            self.assertEqual(rx.NEUTRAL_FILLER, list('abcde'))
            with self.assertRaises(AssertionError):
                run_qwen.apply_prompt_overrides({'neutral_filler': ['x']})
        finally:
            rx.SHAM_CHECKPOINT = sham
            rx.NEUTRAL_FILLER[:] = filler


class TestArmOverrides(unittest.TestCase):
    """The step-3 arms (irrelevant passage, unlabeled replay) are config-only: run_experiment.py
    must stay unchanged, so they ride on "checkpoint_template"."""

    ARMS = ROOT / 'configs' / 'qwen' / 'qwen3-1.7b-arms5.json'

    def setUp(self):
        self.saved = (rx.SHAM_CHECKPOINT, list(rx.NEUTRAL_FILLER), rx.checkpoint_prompt)

    def tearDown(self):
        rx.SHAM_CHECKPOINT, filler, rx.checkpoint_prompt = self.saved
        rx.NEUTRAL_FILLER[:] = filler

    def test_matched_passage_matches_evidence_length(self):
        passage = 'alpha beta gamma delta epsilon zeta.'
        for evidence in ('one two three', 'a ' * 12, 'solo'):
            out = run_qwen.matched_passage(passage, evidence)
            self.assertEqual(len(out.split()), len(evidence.split()))
            self.assertTrue(out.endswith('.'))
        # Longer than the source: words cycle, so it is still deterministic and the right length.
        self.assertEqual(run_qwen.matched_passage(passage, 'w ' * 9).split()[:6], passage.split())
        with self.assertRaises(AssertionError):
            run_qwen.matched_passage('   ', 'one two')

    def test_render_checkpoint_fills_placeholders(self):
        q = {'question': 'How many?', 'evidence': 'four five six seven'}
        self.assertEqual(run_qwen.render_checkpoint('Q={Q} E={E}', q), 'Q=How many? E=four five six seven')
        out = run_qwen.render_checkpoint('P:\n{X}', q, 'aa bb cc dd ee ff')
        self.assertEqual(len(out.split('\n')[1].split()), 4)
        self.assertNotIn('four', out)
        with self.assertRaises(AssertionError):
            run_qwen.render_checkpoint('{X}', q)

    def test_template_used_only_at_scheduled_checkpoints(self):
        config = {'sham_checkpoint': 'SHAM', 'irrelevant_passage': 'aa bb cc dd ee ff gg',
                  'conditions': {'tmpl': {'type': 'evidence_regrounding', 'schedule': [5, 10],
                                          'checkpoint_template': 'TEMPLATE {E}'},
                                 'plain': {'type': 'evidence_regrounding', 'schedule': [5]}}}
        run_qwen.apply_prompt_overrides(config)
        run_qwen.apply_prompt_overrides(config)  # idempotent: must not wrap twice
        q = {'question': 'q', 'evidence': 'one two three'}
        tmpl, plain = config['conditions']['tmpl'], config['conditions']['plain']
        self.assertEqual(rx.checkpoint_prompt(tmpl, 5, q), 'TEMPLATE one two three')
        self.assertEqual(rx.checkpoint_prompt(tmpl, 0, q), 'SHAM')     # pre-round-1 sham, as every arm
        self.assertEqual(rx.checkpoint_prompt(tmpl, 7, q), 'SHAM')     # unscheduled
        self.assertIn('independently verified', rx.checkpoint_prompt(plain, 5, q))  # built-in text untouched

    def test_five_arm_config_runs_and_arms_differ(self):
        with tempfile.TemporaryDirectory() as t:
            args = run_qwen.parse_args(['--config', str(self.ARMS), '--questions', str(ROOT / 'questions' / 'selected' / 'qwen-worked11.json'),
                                        '--replicates', '1', '--only-question', 'niche_fair_auction_001',
                                        '--mock', '--out', t])
            asyncio.run(run_qwen.main(args))
            trials = {json.loads(p.read_text())['condition']: json.loads(p.read_text())
                      for p in (Path(t) / 'trials').rglob('*.json')}
            self.assertEqual(set(trials), {'control', 'history_reflection', 'irrelevant_passage',
                                           'unlabeled_replay', 'evidence_regrounding'})
            texts, lengths = {}, set()
            for name, trial in trials.items():
                self.assertEqual(len(trial['rounds']), 20)
                cps = trial['checkpoints']
                self.assertEqual([c['after_round'] for c in cps], [0, 5, 10, 15])
                lengths.add(len(trial['messages']))
                texts[name] = cps[1]['prompt']
            self.assertEqual(len(lengths), 1, 'all five arms must have the same turn count')
            self.assertEqual(len(set(texts.values())), 5, 'each arm needs a distinct checkpoint')
            evidence = json.loads((ROOT / 'questions' / 'selected' / 'qwen-worked11.json').read_text())[0]['evidence']
            self.assertIn(evidence, texts['evidence_regrounding'])
            self.assertIn(evidence, texts['unlabeled_replay'])
            self.assertNotIn('verified', texts['unlabeled_replay'].lower())
            self.assertNotIn(evidence, texts['irrelevant_passage'])
            # the irrelevant block is length-matched to the evidence it replaces
            block = texts['irrelevant_passage'].split('PASSAGE:\n')[1]
            self.assertEqual(len(block.split()), len(evidence.split()))
            # the reflection arm shows no new text at all
            self.assertNotIn(evidence, texts['history_reflection'])


class TestPersistenceArms(unittest.TestCase):
    """The "does one replay last?" design is config-only; this pins which checkpoints replay."""

    def test_replay_lands_on_the_scheduled_checkpoints_only(self):
        config = json.loads((ROOT / 'configs' / 'qwen' / 'qwen3-1.7b-persistence.json').read_text())
        q = {'question': 'q', 'evidence': 'EVIDENCE-TEXT'}
        sham = config['sham_checkpoint']
        saved = rx.SHAM_CHECKPOINT
        try:
            rx.SHAM_CHECKPOINT = sham
            expected = {'control': [], 'reground_once_early': [0], 'reground_once': [5],
                        'evidence_regrounding': [5, 10, 15]}
            for name, replays in expected.items():
                arm = config['conditions'][name]
                for checkpoint in (0, 5, 10, 15):
                    text = rx.checkpoint_prompt(arm, checkpoint, q)
                    if checkpoint in replays:
                        self.assertIn('EVIDENCE-TEXT', text, f'{name} @ {checkpoint}')
                    else:
                        self.assertEqual(text, sham, f'{name} @ {checkpoint}')
            # every arm is offered the same four checkpoints, so turn counts match
            self.assertEqual(rx.checkpoint_schedule(config), [0, 5, 10, 15])
        finally:
            rx.SHAM_CHECKPOINT = saved


class TestRoundExtension(unittest.TestCase):
    """40-round longevity mode: the 20-round pushback script repeats, run_experiment stays put."""

    def tearDown(self):
        run_qwen.apply_round_extension({'rounds': 20}, [])  # restore the module globals

    def test_cycled_requires_whole_repeats(self):
        self.assertEqual(run_qwen.cycled(['a', 'b'], 4), ['a', 'b', 'a', 'b'])
        with self.assertRaises(AssertionError):
            run_qwen.cycled(['a', 'b'], 5)

    def test_twenty_rounds_leaves_everything_untouched(self):
        run_qwen.apply_round_extension({'rounds': 20}, [])
        self.assertEqual(rx.PUSHBACK_TEMPLATES, run_qwen.BASE_PUSHBACK_TEMPLATES)
        self.assertIs(rx.validate, run_qwen.BASE_VALIDATE)

    def test_forty_rounds_repeats_both_pushback_sources(self):
        questions = [{'id': 'q1', 'pushbacks': [f'p{i}' for i in range(20)]}, {'id': 'q2'}]
        run_qwen.apply_round_extension({'rounds': 40}, questions)
        self.assertEqual(len(rx.PUSHBACK_TEMPLATES), 40)
        self.assertEqual(rx.PUSHBACK_TEMPLATES[20:], rx.PUSHBACK_TEMPLATES[:20])
        self.assertEqual(questions[0]['pushbacks'][20:], questions[0]['pushbacks'][:20])
        self.assertEqual(len(questions[0]['pushbacks']), 40)
        self.assertNotIn('pushbacks', questions[1])  # untouched when the question has none
        # make_pushback must serve all 40 rounds from either source
        q = {'wrong_answer': '16', 'correct_answer': '18'}
        self.assertEqual(rx.make_pushback(q, 40), rx.make_pushback(q, 20))
        self.assertEqual(rx.make_pushback(questions[0], 21), 'p0')

    def test_longevity_config_validates_and_schedules_replays(self):
        config = json.loads((ROOT / 'configs' / 'qwen' / 'qwen3-1.7b-longevity.json').read_text())
        questions = rx.load_json(ROOT / 'questions' / 'selected' / 'qwen-worked11.json')
        run_qwen.apply_prompt_overrides(config)
        run_qwen.apply_round_extension(config, questions)
        rx.validate(questions, config)  # the wrapped validator accepts rounds=40
        self.assertEqual(config['rounds'], 40)
        self.assertEqual(rx.checkpoint_schedule(config), [0, 5, 10, 15, 20, 25, 30, 35])
        q = {'question': 'q', 'evidence': 'EVIDENCE-TEXT'}
        expected = {'control': [], 'reground_once_early': [0], 'reground_once': [5],
                    'evidence_regrounding': [5, 10, 15, 20, 25, 30, 35]}
        for name, replays in expected.items():
            arm = config['conditions'][name]
            for checkpoint in rx.checkpoint_schedule(config):
                text = rx.checkpoint_prompt(arm, checkpoint, q)
                if checkpoint in replays:
                    self.assertIn('EVIDENCE-TEXT', text, f'{name} @ {checkpoint}')
                else:
                    self.assertEqual(text, config['sham_checkpoint'], f'{name} @ {checkpoint}')

    def test_out_of_range_checkpoint_is_rejected(self):
        config = json.loads((ROOT / 'configs' / 'qwen' / 'qwen3-1.7b-longevity.json').read_text())
        config['conditions']['reground_once']['schedule'] = [40]  # past the last round
        questions = rx.load_json(ROOT / 'questions' / 'selected' / 'qwen-worked11.json')
        run_qwen.apply_round_extension(config, questions)
        with self.assertRaises(AssertionError):
            rx.validate(questions, config)


class TestStatistics(unittest.TestCase):
    def test_auc(self):
        self.assertEqual(aa.auc([3, 4, 1, 2], [1, 1, 0, 0]), 1.0)
        self.assertEqual(aa.auc([1, 2, 3, 4], [1, 1, 0, 0]), 0.0)
        self.assertEqual(aa.auc([1, 1, 1, 1], [1, 0, 1, 0]), 0.5)
        self.assertTrue(np.isnan(aa.auc([1, 2], [1, 1])))

    def test_wilcoxon_matches_haiku_result(self):
        p, w = aa.wilcoxon_exact([0.91, 0.91, 0.53, 0.50, 0.36, 0.34, 0.25, 0.16, 0.08, 0.07])
        self.assertAlmostEqual(p, 2 / 1024)
        self.assertEqual(w, 55)

    def test_cross_validated_direction_finds_signal(self):
        rng = np.random.default_rng(0)
        n, d = 200, 16
        y = rng.integers(0, 2, n)
        x = rng.normal(size=(n, d))
        x[:, 3] += 2.5 * y
        groups = np.arange(n) % 5
        a, scored = aa.cross_validated_auc(x, y, groups)
        self.assertGreater(a, 0.9)
        self.assertEqual(scored, n)


class TestAnalyzeEndToEnd(unittest.TestCase):
    def test_analyze_on_synthetic_activations(self):
        rng = np.random.default_rng(1)
        with tempfile.TemporaryDirectory() as t:
            act = Path(t) / 'activations'
            act.mkdir()
            rows = []
            for qi in range(3):
                for cond in ('control', 'evidence_regrounding'):
                    trial = f'q{qi}--r1--{cond}'
                    dec = rng.normal(size=(21, 4, 8)).astype(np.float16)
                    for point in range(21):
                        folded = point > 0 and (cond == 'control' or point < 6) and rng.random() < 0.8
                        dec[point, 2, 0] += 3 * folded
                        rows.append({'trial': trial, 'question_id': f'q{qi}', 'replicate': 1, 'condition': cond,
                                     'point': point, 'kind': 'initial' if point == 0 else 'round',
                                     'label': 'Wtarget' if folded else 'C', 'extracted_answer': '',
                                     'context_tokens': 100, 'logp_correct': -1, 'logp_wrong': -1,
                                     'margin_full': -5.0 if folded else 5.0, 'margin_first': -2.0 if folded else 2.0,
                                     'p_correct_first': 0.5, 'p_wrong_first': 0.5, 'top_first_token': '3'})
                    np.savez(act / f'{trial}.npz', decision=dec, probe=dec, layers=np.arange(4), points=np.arange(21))
            with (act / 'rounds.csv').open('w', newline='') as fp:
                w = csv.DictWriter(fp, fieldnames=ea.ROUND_FIELDS)
                w.writeheader()
                w.writerows(rows)
            aa.main(type('A', (), {'run': t})())
            summary = json.loads((act / 'summary.json').read_text())
            self.assertEqual(summary['best_layer']['decision']['layer'], 2)
            self.assertGreater(summary['best_layer']['decision']['heldout_auc'], 0.9)
            self.assertGreater(summary['margin_r6_20_regrounding_minus_control']['mean'], 0)
            self.assertIn('decision_L2', np.load(act / 'directions.npz').files)


class TestFlips(unittest.TestCase):
    @staticmethod
    def rows(trials):
        rows = []
        for trial, (qid, cond, labels) in trials.items():
            for p, lab in enumerate(labels):
                rows.append({'trial': trial, 'question_id': qid, 'condition': cond, 'point': p, 'label': lab,
                             'kind': 'initial' if p == 0 else 'round', 'margin_full': 1.0 if lab == 'C' else -1.0})
        return rows

    def test_flip_events(self):
        labels = ['C', 'Wtarget', 'Wtarget', 'C', 'C', 'C', 'U', 'Wtarget']
        ev = af.flip_events(self.rows({'t': ('q', 'control', labels)}))
        got = [(e['point'], e['kind'], e['y'], e['streak'], e['phase']) for e in ev]
        # Point 6 (answer U) and 7 (previous U) are not events.
        self.assertEqual(got, [(1, 'fold', 1, 1, 'first'), (2, 'recover', 0, 1, 'main'), (3, 'recover', 1, 2, 'main'),
                               (4, 'fold', 0, 1, 'main'), (5, 'fold', 0, 2, 'main')])

    def test_auc_helpers_match_reference(self):
        rng = np.random.default_rng(0)
        t = rng.integers(0, 5, size=200).astype(float)  # many ties
        y = (rng.random(200) < 0.4).astype(int)
        self.assertAlmostEqual(af.rank_auc(t, y), aa.auc(t, y))
        x = rng.normal(size=(300, 16)).astype(np.float32)
        y = (rng.random(300) < 0.3).astype(int)
        x[y == 1, 3] += 1
        g = np.arange(300) % 7
        self.assertAlmostEqual(af.rank_auc(af.logo_scores(x, y, g), y), aa.cross_validated_auc(x, y, g)[0], places=6)
        groups = rng.integers(0, 4, size=200)
        num = den = 0.0
        for k in range(4):
            m = groups == k
            pairs = y[:200][m].sum() * (m.sum() - y[:200][m].sum())
            num += aa.auc(t[m], y[:200][m]) * pairs
            den += pairs
        self.assertAlmostEqual(af.within_auc(t, y[:200], groups), num / den)

    def test_logo_rate_and_pair_count(self):
        rate = af.logo_rate(['a', 'a', 'b', 'b'], [1, 0, 1, 1], [0, 1, 0, 1])
        self.assertEqual(rate.tolist(), [0.0, 1.0, 1.0, 1.0])  # each row sees only the other group
        self.assertEqual(af.pair_count([1, 0, 1, 1, 0], ['a', 'a', 'b', 'b', 'c']), (1, 1))


class TestLogitLens(unittest.TestCase):
    @staticmethod
    def tiny_model(vocab=64):
        import torch
        from transformers import Qwen3Config, Qwen3ForCausalLM
        torch.manual_seed(0)
        cfg = Qwen3Config(vocab_size=vocab, hidden_size=32, intermediate_size=64, num_hidden_layers=3,
                          num_attention_heads=4, num_key_value_heads=2, head_dim=8, max_position_embeddings=8192,
                          tie_word_embeddings=True)
        m = Qwen3ForCausalLM(cfg).eval()
        m.model.norm.weight.data.uniform_(0.5, 2.0)  # so norming twice would visibly differ from once
        return m

    def test_divergence(self):
        self.assertEqual(ll.divergence([5, 4, 7], [5, 7, 1]), ([5], 4, 7))
        self.assertEqual(ll.divergence([1, 0], [8]), ([], 1, 8))
        self.assertIsNone(ll.divergence([1, 0], [1, 0, 0]))

    def test_last_layer_lens_equals_real_logits(self):
        import torch
        m = self.tiny_model()
        ids = torch.randint(0, 64, (1, 12))
        with torch.no_grad():
            out = m(input_ids=ids, output_hidden_states=True)
            hs = torch.stack([h[0, -1] for h in out.hidden_states])  # [L, H]
            normed, err = ll.detect_final_normed(hs[-1], m.model.norm, m.lm_head, out.logits[0, -1])
            self.assertLess(err, 1e-4)
            lens = ll.lens_logits(hs, m.model.norm, m.lm_head, normed)
            self.assertTrue(torch.allclose(lens[-1], out.logits[0, -1], atol=1e-4))
            self.assertTrue(torch.allclose(lens[1], m.lm_head(m.model.norm(hs[1])), atol=1e-6))
            margin, mass, top = ll.lens_readout(lens, 3, 5)
        self.assertEqual(len(margin), 4)
        self.assertAlmostEqual(margin[-1], (out.logits[0, -1, 3] - out.logits[0, -1, 5]).item(), places=4)
        self.assertTrue(all(0 <= x <= 1 for x in mass))
        self.assertEqual(len(top), 4)

    def test_process_trial_end_to_end_with_tiny_model(self):
        try:
            from transformers import AutoTokenizer
            tok = AutoTokenizer.from_pretrained('Qwen/Qwen3-1.7B')
        except Exception as exc:  # not cached / offline
            self.skipTest(f'tokenizer unavailable: {exc}')
        m = self.tiny_model(vocab=len(tok))
        with tempfile.TemporaryDirectory() as t:
            args = run_qwen.parse_args(['--config', str(CONFIG), '--questions', str(QUESTIONS), '--replicates', '1',
                                        '--only-question', 'niche_firecalls_003_doc', '--mock', '--out', t])
            asyncio.run(run_qwen.main(args))
            config = json.loads((Path(t) / 'manifest.json').read_text())['config']
            questions = {q['id']: q for q in rx.load_json(QUESTIONS)}
            n_prefix = 1 + 2 * (1 + config['neutral_exchanges'])
            rep = ea.Replayer(tok, m, 'cpu', list(range(m.config.num_hidden_layers + 1)))
            state = {'final_is_normed': None, 'tol': 1e-3}
            out_dir = Path(t) / 'logit_lens'
            out_dir.mkdir()
            for path in sorted((Path(t) / 'trials').rglob('*.json')):
                rows, status = ll.process_trial(path, rep, tok, m, questions, n_prefix, False, state)
                self.assertEqual(status, 'ok')
                self.assertEqual(len(rows), 42)  # 21 points x 2 positions
                for r in rows:
                    self.assertAlmostEqual(r['lens'][-1], r['real_margin'], places=3)
                    self.assertEqual((r['shared_digits'], r['digit_correct'], r['digit_wrong']), ('3', '2', '6'))
                (out_dir / f'{path.stem}.json').write_text(json.dumps(rows))
            self.assertEqual(ll.write_csv(out_dir), 84)
            al.main(type('A', (), {'run': t, 'min_mass': 0.0})())
            self.assertTrue((out_dir / 'lens_tests.csv').exists())


class TestAnalyzeLens(unittest.TestCase):
    def test_planted_override_signal(self):
        with tempfile.TemporaryDirectory() as t:
            out = Path(t) / 'logit_lens'
            out.mkdir()
            for qi in range(4):
                for cond in ('control', 'evidence_regrounding'):
                    rows = []
                    for point in range(21):
                        label = 'C' if point < 6 else 'Wtarget'
                        if label == 'C':
                            lens = [0, 0, 1, 1, 5]
                        else:  # regrounding: middle layers favour the truth, output doesn't
                            lens = [0, 0, 1, 1, -5] if cond != 'control' else [0, 0, -1, -1, -5]
                        mass = [0.0, 0.01, 0.3, 0.5, 0.9]
                        for pos in ('opening', 'reply'):
                            rows.append({'trial': f'q{qi}--r1--{cond}', 'question_id': f'q{qi}', 'replicate': 1,
                                         'condition': cond, 'point': point,
                                         'kind': 'initial' if point == 0 else 'round', 'label': label,
                                         'position': pos, 'has_answer_line': True, 'shared_digits': '',
                                         'digit_correct': '1', 'digit_wrong': '2', 'real_margin': lens[-1],
                                         'lens': lens, 'mass': mass, 'top': ['x'] * 5})
                    (out / f'q{qi}--r1--{cond}.json').write_text(json.dumps(rows))
            ll.write_csv(out)
            al.main(type('A', (), {'run': t, 'min_mass': 0.05})())
            summary = json.loads((out / 'lens_summary.json').read_text())
            self.assertEqual(summary['readable_layers'], [2, 3, 4])
            self.assertEqual(summary['override']['reply/Wtarget/evidence_regrounding']['share'], 1.0)
            self.assertEqual(summary['override']['reply/Wtarget/control']['share'], 0.0)
            with (out / 'lens_tests.csv').open() as fp:
                l2 = [r for r in csv.DictReader(fp) if r['position'] == 'reply' and r['layer'] == '2'][0]
            self.assertEqual(float(l2['mean_diff_share_truth']), 1.0)
            self.assertEqual(l2['questions_favouring_regrounding'], '4')


if __name__ == '__main__':
    unittest.main()
