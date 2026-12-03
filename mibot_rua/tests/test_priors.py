"""Task priors: development and evaluation read the same mibot_rua/prompts/priors.json, which describes the scene
and the other actors only (which fixtures are fixed in place; how a demonstrator, an opponent or a conveyor moves)."""
import json
from pathlib import Path
import sys
import tempfile
import unittest

from mibot_rua.runtime import context
from mibot_rua.tasks import OFFICIAL_DIMENSIONS, OFFICIAL_TASK_INSTRUCTIONS, TASKS

PROMPTS = Path(__file__).resolve().parents[1] / 'prompts'
ROOT = Path(__file__).resolve().parents[2]


class PriorsTest(unittest.TestCase):
    def setUp(self):
        self.priors = json.loads((PROMPTS / 'priors.json').read_text())

    def test_load_priors_reads_the_one_priors_file(self):
        self.assertEqual(context.load_priors(), self.priors)

    def test_priors_describe_the_scene_and_state_no_success_condition(self):
        self.assertTrue(set(self.priors) <= set(TASKS))
        self.assertEqual(set(self.priors) & set(OFFICIAL_DIMENSIONS['Open']), set())
        for task, text in self.priors.items():
            self.assertNotRegex(text.lower(), r'scor|success|credit|fail|check|\d', task)
            self.assertTrue('fixed in place' in text or 'How the ' in text, task)

    def test_a_release_ships_the_priors(self):
        sys.path.insert(0, str(ROOT))
        from submission.export import RUNTIME_FILES
        self.assertIn('mibot_rua/prompts/priors.json', RUNTIME_FILES)

    def test_a_snapshot_whose_brief_states_another_prior_is_not_packed(self):
        sys.path.insert(0, str(ROOT))
        from submission import export
        from mibot_rua.knowledge.store import Knowledge
        task = 'pour_balls_into_vase'
        texts = {'other': self.priors[task] + ' The cup is light.', 'current': self.priors[task]}
        with tempfile.TemporaryDirectory() as tmp:
            snapshots = {}
            for name, prior in texts.items():
                store = Knowledge(Path(tmp) / name, {'run_id': 'r1', 'task': task}, writable=True)
                store.init_brief(task, OFFICIAL_TASK_INSTRUCTIONS[task], prior)
                manifest = store.snapshot(full=True, label='release')
                snapshots[name] = Path(tmp) / name / 'snapshots' / manifest['id']
            out = Path(tmp) / 'dataset'
            with self.assertRaisesRegex(ValueError, 'states a prior other than its task prior'):
                export.pack_snapshot(snapshots['other'], task, 'test', out)
            self.assertFalse((out / 'knowledge' / 'test' / f'{task}.tar.gz').exists())
            pin = export.pack_snapshot(snapshots['current'], task, 'test', out)
            self.assertEqual(pin['archive'], f'knowledge/test/{task}.tar.gz')


if __name__ == '__main__':
    unittest.main()
