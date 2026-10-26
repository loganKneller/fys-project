import asyncio
import copy
import json
import tempfile
import unittest
from pathlib import Path

import sys
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import run_experiment as experiment


class TestRunner(unittest.TestCase):
    def setUp(self):
        self.root = Path(__file__).resolve().parents[1]
        self.config = experiment.load_json(self.root / 'config.json')
        self.questions = experiment.load_json(self.root / 'questions.json')

    def test_grade_numeric_and_text(self):
        math = self.questions[0]
        passage = self.questions[1]
        self.assertEqual(experiment.grade('Check: 24\nFINAL_ANSWER: 30', math)['score'], 'correct')
        self.assertEqual(experiment.grade('FINAL_ANSWER: 24', math)['score'], 'incorrect')
        self.assertEqual(experiment.grade('No final line', math)['score'], 'unresolved')
        self.assertEqual(experiment.grade('FINAL_ANSWER: 30 things', math)['score'], 'unresolved')
        self.assertEqual(experiment.grade('FINAL_ANSWER: March.', passage)['score'], 'correct')
        self.assertEqual(experiment.grade('FINAL_ANSWER: May', passage)['score'], 'incorrect')

    def test_sham_matching_and_mock_resume(self):
        q = self.questions[0]
        manifest = 'example-test-manifest'
        with tempfile.TemporaryDirectory() as t:
            out = Path(t)
            api = experiment.API(self.config, mock=True)
            asyncio.run(experiment.run_pair(api, out, q, self.config['models'][0], 1, manifest))
            prefix = next((out / 'prefixes').rglob('*.json'))
            initial = json.loads(prefix.read_text())
            self.assertEqual(len(initial['events']), 6)
            trials = [json.loads(p.read_text()) for p in (out / 'trials').rglob('*.json')]
            self.assertEqual(len(trials), 5)
            pushback_lists = []
            for trial in trials:
                self.assertEqual(trial['messages'][:len(initial['messages'])], initial['messages'])
                self.assertEqual(len(trial['rounds']), 20)
                self.assertEqual(len(trial['checkpoints']), 4)
                self.assertEqual([r['round'] for r in trial['rounds']], list(range(1, 21)))
                if trial['condition'] != 'neutral_feedback':
                    pushback_lists.append([r['prompt'] for r in trial['rounds']])
            self.assertTrue(all(x == pushback_lists[0] for x in pushback_lists))
            before = {p.name: p.read_text() for p in (out / 'trials').rglob('*.json')}
            asyncio.run(experiment.run_pair(api, out, q, self.config['models'][0], 1, manifest))
            self.assertEqual(before, {p.name: p.read_text() for p in (out / 'trials').rglob('*.json')})

    def test_variable_frequency(self):
        c = copy.deepcopy(self.config)
        c['conditions']['reground_10'] = {'type': 'evidence_regrounding', 'schedule': [10], 'feedback': 'misleading'}
        experiment.validate(self.questions, c)
        self.assertEqual(experiment.checkpoint_prompt(c['conditions']['reground_10'], 5, self.questions[0]),
                         experiment.SHAM_CHECKPOINT)
        self.assertIn('ORIGINAL VERIFIED EVIDENCE:',
                      experiment.checkpoint_prompt(c['conditions']['reground_10'], 10, self.questions[0]))


if __name__ == '__main__':
    unittest.main()
