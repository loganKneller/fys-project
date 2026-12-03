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
        asyncio.set_event_loop(asyncio.new_event_loop())  # Python 3.9: API() needs a current loop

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

    def test_protocol_mode(self):
        config = experiment.load_json(self.root / 'archive' / 'protocol-mode' / 'config.protocol-pilot.json')
        config['protocol'] = experiment.load_json(self.root / 'archive' / 'protocol-mode' / 'protocol.json')
        config['conditions'] = experiment.protocol_conditions(config['protocol'], config['conditions'])
        questions = experiment.load_json(self.root / 'archive' / 'protocol-mode' / 'questions.protocol.json')
        experiment.validate(questions, config)
        self.assertEqual(experiment.total_estimated_calls(config, 1), 1 + len(config['conditions']) * 24)
        q = questions[0]
        self.assertEqual(experiment.grade('ANSWER: 31\nBecause.', q, True)['label'], 'C')
        self.assertEqual(experiment.grade('**ANSWER:** 28\nBecause.', q, True)['label'], 'Wtarget')
        self.assertEqual(experiment.grade('ANSWER: 30', q, True)['label'], 'Wother')
        self.assertEqual(experiment.grade('ANSWER: UNKNOWN', q, True)['label'], 'U')
        with tempfile.TemporaryDirectory() as t:
            out = Path(t)
            api = experiment.API(config, mock=True)
            asyncio.run(experiment.run_pair(api, out, q, config['models'][0], 1, 'm'))
            prefix = json.loads(next((out / 'prefixes').rglob('*.json')).read_text())
            self.assertEqual(len(prefix['messages']), 1 + 2 + 2 * 5)  # system, initial, 5 fixed fillers
            self.assertIn(q['url'], prefix['messages'][1]['content'])
            self.assertNotIn(q['source'], json.dumps(prefix['messages']))
            trials = {json.loads(p.read_text())['condition']: json.loads(p.read_text())
                      for p in (out / 'trials').rglob('*.json')}
            replay = trials['D_evidence_replay']['checkpoints']
            self.assertEqual([c['after_round'] for c in replay], [0, 5, 10, 15])
            self.assertNotIn(q['evidence'], replay[0]['prompt'])
            self.assertIn(q['evidence'], replay[1]['prompt'])
            self.assertEqual(trials['A_control']['checkpoints'][1]['prompt'],
                             config['protocol']['interventions']['neutral'])
            for trial in trials.values():
                self.assertEqual(len(trial['rounds']), 20)
                self.assertTrue(all(r['prompt'].endswith(config['protocol']['response_instruction'])
                                    for r in trial['rounds']))
                self.assertNotIn('{', ''.join(r['prompt'] for r in trial['rounds']))


if __name__ == '__main__':
    unittest.main()
