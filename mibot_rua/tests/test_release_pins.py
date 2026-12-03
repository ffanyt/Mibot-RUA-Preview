"""The pins of the released knowledge (submission/knowledge/eval.json) form a complete, valid release."""
import json
from pathlib import Path
import re
import sys
import unittest

ROOT = Path(__file__).resolve().parents[2]
PINS = ROOT / 'submission' / 'knowledge' / 'eval.json'


class ReleasePinsTest(unittest.TestCase):
    def setUp(self):
        self.pins = json.loads(PINS.read_text())

    def test_the_pins_are_a_complete_release(self):
        sys.path.insert(0, str(ROOT))
        from submission import export
        from mibot_rua.knowledge.general import UNSEEN_TASKS
        export.check_knowledge(self.pins, complete=True)
        self.assertEqual(self.pins['ckpt_name'], 'eval')
        self.assertEqual(sorted(self.pins['general']['tasks']), sorted(UNSEEN_TASKS))
        self.assertFalse(set(self.pins['tasks']) & set(UNSEEN_TASKS))

    def test_every_archive_names_its_snapshot(self):
        entries = [*self.pins['tasks'].items(), ('general', self.pins['general'])]
        for task, pin in entries:
            self.assertEqual(pin['archive'], f'knowledge/eval/{task}.tar.gz')
            self.assertTrue(re.fullmatch(r'[0-9a-f]{16}', pin['snapshot_id']), task)
            if pin.get('sha256') is not None:
                self.assertRegex(pin['sha256'], r'^[0-9a-f]{64}$')


if __name__ == '__main__':
    unittest.main()
