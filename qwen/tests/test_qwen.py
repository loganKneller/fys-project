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
sys.path[:0] = [str(HERE), str(HERE.parent)]

import analyze_activations as aa  # noqa: E402
import extract_activations as ea  # noqa: E402
import qwen_backend as qb  # noqa: E402
import run_experiment as rx  # noqa: E402
import run_qwen  # noqa: E402

CONFIG = HERE / 'config.qwen3-1.7b.json'
QUESTIONS = HERE.parent / 'questions' / 'worked' / 'questions.worked_batch2.json'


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


if __name__ == '__main__':
    unittest.main()
