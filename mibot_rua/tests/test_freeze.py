import json
import os
from pathlib import Path
import subprocess
import tempfile
import unittest

import mibot_rua.freeze as freeze_module
from mibot_rua.freeze import freeze, git_state, launch_command, source_identity


def git(directory, *args):
    subprocess.run(['git', *args], cwd=directory, check=True, capture_output=True,
                   env={**os.environ, 'GIT_AUTHOR_NAME': 't', 'GIT_AUTHOR_EMAIL': 't@example.com',
                        'GIT_COMMITTER_NAME': 't', 'GIT_COMMITTER_EMAIL': 't@example.com'})


class FreezeTest(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.root = Path(self.temp.name).resolve()
        self.harness = self.root / 'Mibot-RUA'
        for relative, text in {'mibot_rua/__init__.py': '', 'mibot_rua/run.py': 'print(1)\n', 'mibot_rua/tests/test_x.py': '',
                               'robot_service/robot_sdk.py': 'SDK = 1\n', 'README.md': 'harness\n',
                               '.gitignore': '__pycache__/\n'}.items():
            path = self.harness / relative
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_text(text)
        (self.harness / 'robot_service' / '._robot_sdk.py').write_bytes(b'\x00\x05\x16\x07')  # macOS metadata
        (self.harness / 'mibot_rua' / '__pycache__').mkdir()
        (self.harness / 'mibot_rua' / '__pycache__' / 'run.cpython-311.pyc').write_bytes(b'x')
        git(self.harness, 'init', '-q', '-b', 'main')
        git(self.harness, 'add', 'README.md', '.gitignore', 'robot_service')
        git(self.harness, 'commit', '-q', '-m', 'init')

    def tearDown(self):
        for path in self.root.rglob('*'):
            if path.is_file() and not path.is_symlink():
                path.chmod(0o644)
        self.temp.cleanup()

    def test_freeze_copies_the_source_and_records_both_repositories(self):
        record = freeze('dev1', harness=self.harness)
        target = self.root / 'Mibot-RUA-frozen-dev1'
        self.assertEqual(record['path'], str(target))
        self.assertTrue((target / 'mibot_rua' / 'run.py').is_file())
        self.assertFalse((target / 'mibot_rua' / '__pycache__').exists())
        self.assertFalse((target / 'README.md').exists())
        self.assertFalse((target / 'robot_service' / '._robot_sdk.py').exists())
        self.assertEqual(source_identity(target), source_identity(self.harness))
        saved = json.loads((target / 'FROZEN.json').read_text())
        self.assertEqual(saved['source_identity'], source_identity(self.harness))
        harness = saved['git']['harness']
        self.assertTrue(harness['repository'])
        self.assertEqual(harness['branch'], 'main')
        self.assertRegex(harness['commit'], '^[0-9a-f]{40}$')
        self.assertTrue(harness['dirty'])  # mibot_rua/ is not committed
        self.assertEqual(sorted(harness['changes']), ['?? mibot_rua/__init__.py', '?? mibot_rua/run.py', '?? mibot_rua/tests/test_x.py'])
        self.assertEqual(saved['git']['root'], {'path': str(self.root), 'repository': False})
        self.assertFalse(os.access(target / 'mibot_rua' / 'run.py', os.W_OK))
        with self.assertRaises(ValueError):
            freeze('dev1', harness=self.harness)  # never overwrite a frozen copy
        with self.assertRaises(ValueError):
            freeze('dev2', harness=target)  # a frozen copy is not a source
        with self.assertRaises(ValueError):
            freeze('bad name', harness=self.harness)

    def test_git_state_does_not_borrow_an_enclosing_repository(self):
        inner = self.harness / 'mibot_rua'
        self.assertEqual(git_state(inner), {'path': str(inner), 'repository': False, 'inside': str(self.harness)})
        self.assertEqual(git_state(self.root), {'path': str(self.root), 'repository': False})
        missing = git_state(self.root / 'missing')
        self.assertFalse(missing['repository'])
        self.assertIn('git_error', missing)  # a failing git is not reported as "not a repository"
        (self.harness / 'robot_service' / 'robot_sdk.py').write_text('SDK = 2\n')
        state = git_state(self.harness, ('robot_service',))
        self.assertTrue(state['dirty'])
        self.assertEqual(state['changes'], [' M robot_service/robot_sdk.py'])

    def test_provenance_of_a_frozen_copy_checks_its_source_and_the_robodojo_checkout(self):
        (self.root / 'task').mkdir()
        (self.root / 'task' / 'reward.py').write_text('SUCCESS = 1\n')
        (self.root / '.gitignore').write_text('Mibot-RUA*/\n')
        git(self.root, 'init', '-q', '-b', 'main')
        git(self.root, 'add', '.gitignore', 'task')
        git(self.root, 'commit', '-q', '-m', 'robodojo')
        record = freeze('dev3', harness=self.harness)
        target = Path(record['path'])
        original = freeze_module.HARNESS_ROOT
        freeze_module.HARNESS_ROOT = target
        try:
            state = freeze_module.provenance(self.root)
            self.assertEqual(state['frozen']['name'], 'dev3')
            self.assertTrue(state['frozen_source_matches'])
            self.assertTrue(state['robodojo_same_as_frozen'])
            self.assertEqual(state['robodojo']['commit'], state['frozen']['git']['root']['commit'])
            (self.root / 'task' / 'reward.py').write_text('SUCCESS = 0\n')  # the success check changed
            state = freeze_module.provenance(self.root)
            self.assertFalse(state['robodojo_same_as_frozen'])
            self.assertEqual(state['robodojo']['changes'], [' M task/reward.py'])
            # A checkout frozen with a local patch: changing the patched file again changes its content, not the
            # list of modified files, and is still detected.
            patched = freeze('dev3p', harness=self.harness)
            freeze_module.HARNESS_ROOT = Path(patched['path'])
            self.assertTrue(freeze_module.provenance(self.root)['robodojo_same_as_frozen'])
            (self.root / 'task' / 'reward.py').write_text('SUCCESS = 2\n')
            state = freeze_module.provenance(self.root)
            self.assertEqual(state['robodojo']['changes'], [' M task/reward.py'])
            self.assertFalse(state['robodojo_same_as_frozen'])
            (self.root / 'task' / 'reward.py').write_text('SUCCESS = 0\n')
            self.assertTrue(freeze_module.provenance(self.root)['robodojo_same_as_frozen'])
            (self.root / 'task' / 'extra.py').write_text('X = 1\n')  # an untracked file is part of the state
            self.assertFalse(freeze_module.provenance(self.root)['robodojo_same_as_frozen'])
            (self.root / 'task' / 'extra.py').unlink()
            freeze_module.HARNESS_ROOT = target
            git(self.root, 'commit', '-q', '-am', 'change the reward')
            self.assertFalse(freeze_module.provenance(self.root)['robodojo_same_as_frozen'])
            path = target / 'mibot_rua' / 'run.py'
            path.chmod(0o644)
            path.write_text('print(2)\n')
            self.assertFalse(freeze_module.provenance(self.root)['frozen_source_matches'])
        finally:
            freeze_module.HARNESS_ROOT = original

    def test_a_harness_outside_robodojo_names_the_checkout_it_runs(self):
        robodojo = self.root / 'RoboDojo'
        (robodojo / 'task').mkdir(parents=True)
        (robodojo / 'task' / 'reward.py').write_text('SUCCESS = 1\n')
        git(robodojo, 'init', '-q', '-b', 'main')
        git(robodojo, 'add', 'task')
        git(robodojo, 'commit', '-q', '-m', 'robodojo')
        record = freeze('dev4', harness=self.harness, robodojo=robodojo)
        self.assertEqual(record['git']['root']['path'], str(robodojo))
        target = Path(record['path'])
        self.assertEqual(target.parent, self.root)
        original = freeze_module.HARNESS_ROOT
        freeze_module.HARNESS_ROOT = target
        try:
            self.assertTrue(freeze_module.provenance(robodojo)['robodojo_same_as_frozen'])
            (robodojo / 'task' / 'reward.py').write_text('SUCCESS = 0\n')
            self.assertFalse(freeze_module.provenance(robodojo)['robodojo_same_as_frozen'])
        finally:
            freeze_module.HARNESS_ROOT = original
        # Without --robodojo the parent directory is recorded, which the official check rejects here.
        record = freeze('dev5', harness=self.harness)
        self.assertEqual(record['git']['root']['path'], str(self.root))

    def test_runs_from_a_modified_frozen_copy_do_not_join_the_history(self):
        from mibot_rua.history import ineligible
        record = {'schema': 'mibot_rua_run/1', 'split': 'development', 'seed': 0, 'task': 'deposit_coin',
                  'wall_finished': 'now', 'source_integrity': 'verified', 'git': {'frozen_source_matches': True}}
        self.assertIsNone(ineligible(record, 'deposit_coin'))
        record['git']['frozen_source_matches'] = False
        self.assertIn('modified frozen source', ineligible(record, 'deposit_coin'))

    def test_only_eligible_runs_are_offered_to_curation(self):
        from mibot_rua.knowledge.sessions import development_runs
        record = {'schema': 'mibot_rua_run/1', 'split': 'development', 'seed': 0, 'task': 'insert_key', 'layout_id': 0,
                  'wall_finished': 'now', 'source_integrity': 'verified', 'git': {'frozen_source_matches': True}}
        with tempfile.TemporaryDirectory() as temp:
            for name, extra in (('run_a', {}), ('run_b', {'wall_finished': None})):
                folder = Path(temp) / name
                (folder / 'recording').mkdir(parents=True)
                (folder / 'run.json').write_text(json.dumps({**record, 'run_id': name, **extra}))
            self.assertEqual(list(development_runs(temp, 'insert_key')), ['run_a'])

    def test_launch_command_redacts_key_shaped_text(self):
        import sys
        saved = sys.argv
        sys.argv = ['mibot_rua/run.py', 'develop', '--note', 'sk-abcdefghijklmnop']
        try:
            self.assertEqual(launch_command()[-1], '[redacted]')
        finally:
            sys.argv = saved


if __name__ == '__main__':
    unittest.main()
