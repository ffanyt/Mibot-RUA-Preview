import json
import os
from pathlib import Path
import tempfile
import unittest

from mibot_rua import smoke


class SmokeScriptTest(unittest.TestCase):
    def test_script_runs_against_the_fake_simulator(self):
        with tempfile.TemporaryDirectory() as temp:
            saved = os.environ.get('FAKE_ROBOT_OPTIONS')
            os.environ['FAKE_ROBOT_OPTIONS'] = '{}'
            try:
                smoke.main(['--layout', '3', '--campaign', 'smoke_test', '--runs-root', temp, '--fake-simulator',
                            '--lock-file', str(Path(temp) / 'sim.lock')])
            finally:
                if saved is None:
                    os.environ.pop('FAKE_ROBOT_OPTIONS', None)
                else:
                    os.environ['FAKE_ROBOT_OPTIONS'] = saved
            report = json.loads((Path(temp) / 'smoke_test' / 'smoke_report.json').read_text())
            self.assertEqual(report['status'], 'ended')
            self.assertEqual(len(report['episodes']), 2)
            self.assertEqual(report['replay']['planned'], 6)
            self.assertEqual(report['replay']['replayed'], 6)
            self.assertFalse(report['replay']['stopped'])
            for path in Path(temp).rglob('*'):
                if path.is_file() and not path.is_symlink():
                    path.chmod(0o644)


if __name__ == '__main__':
    unittest.main()
