"""In-task tools: checks at write time, loading, evidence, snapshots, the worker helpers and an end-to-end
campaign whose evaluation imports a frozen tool."""
import json
import os
from pathlib import Path
import stat
import sys
import tempfile
import unittest

from mibot_rua.knowledge import task_tools
from mibot_rua.knowledge.store import ExperienceLog, Knowledge, KnowledgeError, verify_snapshot
from mibot_rua.knowledge.task_tools import ToolError, check_code
from mibot_rua.runtime.worker import WorkerProcess, child_environment
from mibot_rua.tests.fake_robot import FakeRobot
from mibot_rua.tests.test_knowledge import HARNESS, SKILL, TASK, KnowledgeFixture

TOOL = '''"""Colour statistics of an image region."""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np

WEIGHTS = (1.0, 1.0, 1.0)


@dataclass
class Box:
    x: int
    y: int
    w: int
    h: int


def mean_color(image, box: Box | None = None):
    """image: HxWx3 uint8 array; returns the mean RGB as three floats."""
    a = np.asarray(image, dtype=float)
    if box is not None:
        a = a[box.y:box.y + box.h, box.x:box.x + box.w]
    return [float(v) * w for v, w in zip(a.reshape(-1, 3).mean(axis=0), WEIGHTS)]


def scale(values, k=2.0):
    return [k * v for v in values]
'''
DOC = ('mean_color(image, box=None) -> [r, g, b]: the mean colour of an RGB array (HxWx3) or of a Box in it.\n'
       'scale(values, k) multiplies each value by k. Check: a uniform image returns its own colour.')
FIT = '''import numpy as np


def fit_line(xs, ys):
    """Least-squares slope and intercept."""
    slope, intercept = np.polyfit(np.asarray(xs, float), np.asarray(ys, float), 1)
    return float(slope), float(intercept)
'''


class CheckCodeTest(unittest.TestCase):
    """What write_tool refuses before anything is saved."""

    def test_a_computation_module_passes(self):
        self.assertEqual(check_code(TOOL), ['Box', 'mean_color', 'scale'])
        self.assertEqual(check_code(FIT), ['fit_line'])
        # Common names that are also module or attribute names elsewhere are fine.
        check_code('import numpy as np\n\ndef smooth(signal, select=None, data=None, code=0):\n'
                   '    """x"""\n    return "{0}".format(np.select([signal > 0], [signal]))\n')
        # Everyday image and geometry code passes.
        check_code('''import json
import cv2
import numpy as np
from scipy import ndimage, optimize, signal
from scipy.spatial.transform import Rotation


def blobs(image, k=5):
    mask = cv2.inRange(cv2.cvtColor(image, cv2.COLOR_RGB2HSV), (0, 80, 80), (10, 255, 255))
    mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, np.ones((k, k), np.uint8))
    contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    return [cv2.fitEllipse(c) for c in contours if len(c) >= 5], ndimage.binary_opening(mask > 0)


def pose(points_3d, points_2d, K):
    ok, rvec, tvec = cv2.solvePnP(np.float32(points_3d), np.float32(points_2d), K, None)
    return Rotation.from_rotvec(rvec.ravel()).as_euler("xyz", degrees=True), tvec.ravel()


def fit(xs, ys):
    result = optimize.least_squares(lambda p: p[0] * xs + p[1] - ys, [1.0, 0.0])
    return json.loads(json.dumps(list(result.x))), signal.medfilt(ys, 3), np.random.default_rng(0).normal()
''')

    def test_each_forbidden_construct_is_refused(self):
        cases = {
            'import os\ndef f(): pass': 'imports only from',
            'import subprocess\ndef f(): pass': 'imports only from',
            'import socket\ndef f(): pass': 'imports only from',
            'import importlib\ndef f(): pass': 'imports only from',
            'import pathlib\ndef f(): pass': 'imports only from',
            'import numpy as os\ndef f(): pass': 'os is not allowed',
            'from numpy import load\ndef f(): pass': 'numpy.load is not allowed',
            'from numpy import *\ndef f(): pass': r'import \* is not allowed',
            'from . import helper\ndef f(): pass': 'relative imports',
            'import scipy.io\ndef f(): pass': 'scipy.io is not allowed',
            'from scipy import io\ndef f(): pass': 'scipy.io is not allowed',
            'import numpy.ctypeslib\ndef f(): pass': 'numpy.ctypeslib is not allowed',
            'import numpy as np\ndef f(p): return np.load(p)': 'attribute load',
            'import numpy as np\ndef f(a, p): a.tofile(p)': 'attribute tofile',
            'import cv2\ndef f(p): return cv2.imread(p)': 'attribute imread',
            'import cv2\ndef f(p, a): cv2.imwrite(p, a)': 'attribute imwrite',
            'import cv2\ndef f(p): return cv2.VideoCapture(p)': 'attribute VideoCapture',
            'import cv2\ndef f(p): return cv2.ml.SVM_load(p)': 'attribute SVM_load',
            'import scipy.sparse as sp\ndef f(p): return sp.load_npz(p)': 'attribute load_npz',
            'from scipy.sparse import save_npz\ndef f(): pass': 'scipy.sparse.save_npz is not allowed',
            'def f(p): return open(p).read()': 'open is not allowed',
            'def f(s): return eval(s)': 'eval is not allowed',
            'def f(s): exec(s)': 'exec is not allowed',
            'def f(s): return compile(s, "x", "exec")': 'compile is not allowed',
            'def f(): return __import__("os")': '__import__ is not allowed',
            'def f(x): return getattr(x, "a" + "b")': 'getattr is not allowed',
            'def f(): return globals()': 'globals is not allowed',
            'def f(): return __builtins__': '__builtins__ is not allowed',
            'def f(x): return x.__class__.__mro__': 'attribute __(class|mro)__',
            'def f(x): return x.__globals__': 'attribute __globals__',
            'def f(g): return g.gi_frame.f_back': 'attribute (gi_frame|f_back)',
            # allowed modules re-export system modules
            'import statistics\ndef f(): return statistics.sys.modules["os"].listdir(".")': 'attribute (sys|modules)',
            'import dataclasses\ndef f(x): return dataclasses.inspect.getsource(x)': 'attribute inspect',
            'import collections\ndef f(): return collections._sys._getframe(0)': 'attribute (_sys|_getframe)',
            'import cv2\ndef f(): return cv2.os.environ': 'attribute (os|environ)',
            'from typing import sys\ndef f(): pass': 'typing.sys is not allowed',
            'import numpy as np\ndef f(a): return a.ctypes.data': 'attribute ctypes',
            # code in strings: string annotations evaluated by typing, attributes read by name
            'import typing\ndef g(x: "statistics.sys"):\n    pass\ndef f(): return typing.get_type_hints(g)':
                'attribute get_type_hints',
            'from functools import singledispatch\ndef f(): pass': 'functools.singledispatch is not allowed',
            'import typing\ndef f(x): return typing.operator.attrgetter("a")(x)': 'attribute (operator|attrgetter)',
            'import numpy as np\ndef f(p): return np.compat.py3k.open_latin1(p)': 'attribute (compat|open_latin1)',
            'def go(robot): robot.move_to(0.1)': 'robot is not allowed',
            'def go(self): self.robot.move_to(0.1)': 'attribute robot',
            'def f(): write_skill("a.b", "x", "y")': 'write_skill is not allowed',
            'def f(): add_evidence("a.b", "effective", "frame_000001")': 'add_evidence is not allowed',
            'def f(): log_experience("x", "success")': 'log_experience is not allowed',
            'import numpy as np\nnp.pi = 3\ndef f(): pass': 'does not change what it imports',
            'import numpy as np\ndef f(): np.linalg.inv = None': 'does not change what it imports',
            'print("hello")\ndef f(): pass': 'at the top level',
            'for i in range(3): pass\ndef f(): pass': 'at the top level',
            'if True:\n    X = 1\ndef f(): pass': 'at the top level',
            'try:\n    import cv2\nexcept ImportError:\n    pass\ndef f(): pass': 'at the top level',
            'X = 1\n': 'at least one public function',
            'def _private(): pass': 'at least one public function',
            'def f(:\n    pass': 'does not parse',
            'X = 1\n' * 3000 + 'def f(): pass': 'a tool is at most 16000',
            '': 'Python source',
        }
        for code, message in cases.items():
            with self.subTest(code=code[:50]):
                with self.assertRaisesRegex(ToolError, message):
                    check_code(code)

    def test_names(self):
        for name in ('camera_model', 'fit2', 'ab'):
            self.assertEqual(task_tools.check_name(name), name)
        for name in ('Camera', 'a', 'camera.model', 'camera-model', 'class', '_x', 'x_', 'x' * 49, None):
            with self.assertRaises(ToolError):
                task_tools.check_name(name)
        self.assertTrue(task_tools.is_tool_name('camera_model'))
        self.assertFalse(task_tools.is_tool_name('grasp.cup-side'))  # skill names always contain a dot


class LoadTest(unittest.TestCase):
    def test_the_module_has_its_own_namespace_and_restricted_builtins(self):
        module = task_tools.load('color_stats', TOOL, '/knowledge/tools/color_stats.py', DOC)
        self.assertEqual(module.__doc__, DOC)
        self.assertEqual(module.mean_color([[[10, 20, 30]]]), [10.0, 20.0, 30.0])
        self.assertEqual(module.mean_color([[[1, 1, 1], [3, 3, 3]]], module.Box(1, 0, 1, 1)), [3.0, 3.0, 3.0])
        self.assertEqual(sorted(name for name in vars(module) if not name.startswith('_')),
                         ['Box', 'WEIGHTS', 'dataclass', 'mean_color', 'scale'])  # imported modules are not listed
        namespace = module.mean_color.__globals__
        self.assertNotIn('robot', namespace)
        for name in ('open', 'exec', 'eval', 'compile', 'getattr', 'globals', 'vars'):
            self.assertNotIn(name, namespace['__builtins__'])
        guarded = namespace['__builtins__']['__import__']
        for name, fromlist in (('os', ()), ('subprocess', ()), ('numpy', ('load',)), ('scipy.io', ()),
                               ('mibot_rua.runtime.sdk', ())):
            with self.assertRaises(ImportError):
                guarded(name, fromlist=fromlist)
        self.assertIs(guarded('math'), __import__('math'))

    def test_import_time_errors_and_the_argument_check(self):
        with self.assertRaises(NameError):
            task_tools.load('broken', 'X = undefined_name\n\ndef f(): pass\n', '<test>', register=False)
        self.assertNotIn('task_tool_broken', sys.modules)

        def refuse(value):
            return 'the robot' if value == 'ROBOT' else None
        module = task_tools.load('color_stats', TOOL, '<test>', DOC, refuse=refuse)
        self.assertEqual(module.scale([1.0], k=3), [3.0])
        with self.assertRaisesRegex(ToolError, r'color_stats.scale\(\) was passed the robot'):
            module.scale(['ROBOT'], k='ROBOT')


class StoreToolTest(unittest.TestCase):
    def setUp(self):
        self.fx = KnowledgeFixture()
        self.store = self.fx.store
        self.folder = self.fx.root / 'tools' / TASK

    def tearDown(self):
        self.fx.close()

    def test_write_validates_and_leaves_read_only_logged_files(self):
        for name, code, doc, message in (
                ('Color', TOOL, DOC, 'invalid tool name'),
                ('color.stats', TOOL, DOC, 'invalid tool name'),
                ('color_stats', 'def go(robot): robot.move_to(1)', DOC, 'robot is not allowed'),
                ('color_stats', 'def f(p): return open(p).read()', DOC, 'open is not allowed'),
                ('color_stats', 'import numpy as np\ndef f(p): return np.load(p)', DOC, 'attribute load'),
                ('color_stats', TOOL, '', 'doc must be'),
                ('color_stats', TOOL, 'x' * 4001, 'doc must be')):
            with self.assertRaisesRegex(KnowledgeError, message):
                self.store.write_tool(name, code, doc, 'test')
        self.assertFalse(self.folder.exists())
        self.assertEqual(self.store.write_tool('color_stats', TOOL, DOC, 'measured colours'),
                         'Created tool color_stats (defines Box, mean_color, scale).')
        code, meta = self.folder / 'color_stats.py', self.folder / 'color_stats.json'
        for path in (code, meta):
            self.assertEqual(stat.S_IMODE(path.stat().st_mode), 0o444)
        data = json.loads(meta.read_text())
        self.assertEqual((data['name'], data['task'], data['status'], data['doc']), ('color_stats', TASK, 'active', DOC))
        self.assertEqual(data['sha256'], self.store.read_tool('color_stats')[0]['sha256'])
        record = self.store.changelog()[-1]
        self.assertEqual((record['op'], record['file'], record['tool']), ('create_tool', f'tools/{TASK}/color_stats.json',
                                                                          'color_stats'))
        self.assertEqual(record['code_after_sha256'], data['sha256'])
        self.assertEqual(self.store.problems(), [])

    def test_evidence_revision_versions_and_retirement(self):
        self.store.write_tool('color_stats', TOOL, DOC, 'first')
        self.assertIn('Added effective evidence to color_stats',
                      self.store.add_evidence('color_stats', 'effective', 'frame_000012', 'matched the view'))
        self.assertIn('already recorded', self.store.add_evidence('color_stats', 'effective', 'frame_000012'))
        with self.assertRaisesRegex(KnowledgeError, 'no tool named camera_model'):
            self.store.add_evidence('camera_model', 'effective', 'frame_000012')
        with self.assertRaisesRegex(KnowledgeError, 'invalid name'):
            self.store.add_evidence('Camera', 'effective', 'frame_000012')
        first = self.store.read_tool('color_stats')[0]
        self.assertEqual(first['evidence'][0]['tool_version'], first['sha256'][:16])
        self.store.write_tool('color_stats', TOOL.replace('k=2.0', 'k=3.0'), DOC, 'default factor 3')
        meta, code = self.store.read_tool('color_stats')
        self.assertIn('k=3.0', code)
        self.assertEqual(len(meta['evidence']), 1)  # kept across revisions, as for skills
        versions = self.fx.root / 'versions' / 'tools' / TASK / 'color_stats'
        self.assertEqual(sorted(path.suffix for path in versions.iterdir()), ['.json', '.py'])
        self.assertEqual([r['op'] for r in self.store.changelog()[-3:]], ['create_tool', 'add_evidence', 'revise_tool'])
        self.assertEqual(self.store.retire_tool('color_stats', 'contradicted'), 'Retired tool color_stats.')
        self.assertEqual(self.store.retire_tool('color_stats', 'again'), 'Tool color_stats is already retired.')
        self.assertEqual(self.store.tool_lines(TASK), [])
        self.assertEqual(len(list(versions.iterdir())), 3)
        self.assertEqual(self.store.problems(), [])
        # write_tool brings a retired tool back, as write_skill does for a skill.
        self.store.write_tool('color_stats', TOOL, DOC, 'works again')
        self.assertEqual(self.store.read_tool('color_stats')[0]['status'], 'active')

    def test_index_opening_and_evidence_kinds(self):
        self.assertIn('Tools: none yet.', self.store.prompt_text(TASK))
        self.store.write_tool('color_stats', TOOL, DOC, 'first')
        self.store.add_evidence('color_stats', 'effective', 'frame_000012')
        self.store.write_tool('fit_line', FIT, 'fit_line(xs, ys) -> (slope, intercept).', 'idea')
        self.store.write_skill('grasp.cup-side', SKILL, 'first')
        lines = self.store.tool_lines(TASK)
        self.assertEqual(lines[0], '- color_stats [Box, mean_color, scale] mean_color(image, box=None) -> [r, g, b]: '
                                   'the mean colour of an RGB array (HxWx3) or of a Box in it. — judged effective on '
                                   'layouts 1 (evidence: this episode 1 effective)')
        self.assertEqual(lines[1], '- fit_line [fit_line] fit_line(xs, ys) -> (slope, intercept). — no evidence yet')
        text = self.store.prompt_text(TASK)
        self.assertIn('Tools for this task (import one with tool(name): it returns a Python module', text)
        self.assertLess(text.index('Skills (open one'), text.index('Tools for this task'))
        self.assertEqual(self.store.index_lines(TASK)[0].split(' ')[1], 'grasp.cup-side')  # skills only
        self.store.admit(run_kinds={'run1': 'fresh'})
        later = Knowledge(self.fx.root, {'run_id': 'run2', 'task': TASK})
        self.assertTrue(later.tool_lines(TASK)[0].endswith('(evidence: fresh 1 effective)'))
        self.store.build_generated()
        index = (self.fx.root / 'INDEX.md').read_text()
        self.assertIn('### Tools\n- color_stats', index)
        shown = self.store.show_tool('color_stats')
        self.assertIn('Tool color_stats [pour_balls_into_vase; active; defines Box, mean_color, scale]', shown)
        self.assertIn('Evidence: judged effective on layouts 1', shown)
        self.assertTrue(shown.endswith(DOC))
        # A tool name is also accepted where an experience names what it used.
        log = ExperienceLog(self.fx.root / 'experience' / 'run1.jsonl', {'run_id': 'run1', 'task': TASK})
        log.append('Measured the cup colour.', 'success', skills_used=['color_stats', 'grasp.cup-side'])
        log.close()
        self.assertEqual(self.store.stats()['skills']['color_stats']['uses'], 1)

    def test_snapshots_hold_tools_and_the_release_only_those_with_evidence(self):
        self.store.write_tool('color_stats', TOOL, DOC, 'tested')
        self.store.add_evidence('color_stats', 'effective', 'frame_000012')
        self.store.write_tool('fit_line', FIT, 'fit_line(xs, ys) -> (slope, intercept).', 'untested')
        self.store.write_tool('old_fit', FIT, 'fit_line(xs, ys) -> (slope, intercept).', 'replaced')
        self.store.add_evidence('old_fit', 'effective', 'frame_000012')
        self.store.retire_tool('old_fit', 'replaced by fit_line')
        other = Knowledge(self.fx.root, {'run_id': 'run1', 'task': 'stack_bowls', 'recording': str(self.fx.recording),
                                         'layout_id': 1}, writable=True)
        other.write_tool('bowl_rims', FIT, 'fit_line(xs, ys) for bowl rims.', 'another task')
        other.add_evidence('bowl_rims', 'effective', 'frame_000012')
        development = self.store.snapshot()
        folder = self.fx.root / 'snapshots' / development['id']
        for name in ('color_stats', 'fit_line', 'old_fit'):
            self.assertIn(f'tools/{TASK}/{name}.py', development['files'])
            self.assertIn(f'tools/{TASK}/{name}.json', development['files'])
        self.assertEqual(development['excluded_tools'], [])
        verify_snapshot(folder)
        release = self.store.snapshot(full=True, label='release')
        folder = self.fx.root / 'snapshots' / release['id']
        self.assertEqual(sorted((row['tool'], row['reason']) for row in release['excluded_tools']),
                         [('bowl_rims', 'another task'), ('fit_line', 'no valid evidence'), ('old_fit', 'retired')])
        self.assertEqual(sorted(path.name for path in (folder / 'tools' / TASK).iterdir()),
                         ['color_stats.json', 'color_stats.py'])
        self.assertFalse((folder / 'tools' / 'stack_bowls').exists())
        verify_snapshot(folder)
        frozen = Knowledge(folder)
        self.assertEqual([line.split(' ')[1] for line in frozen.tool_lines(TASK)], ['color_stats'])
        self.assertIn('- color_stats [', frozen.prompt_text(TASK))
        meta, code = frozen.read_tool('color_stats', TASK)
        self.assertEqual(code, TOOL)
        # Evidence whose run no longer checks out leaves the tool out of a release, without blocking it.
        release = self.store.snapshot(full=True, run_checker=lambda entry: 'hash mismatch')
        self.assertIn(('color_stats', 'no valid evidence'),
                      [(row['tool'], row['reason']) for row in release['excluded_tools']])
        self.assertIn({'tool': 'color_stats', 'task': TASK, 'run': 'run1', 'ref': 'frame_000012',
                       'issue': 'hash mismatch'}, release['invalid_evidence'])

    def test_unlogged_edits_to_a_tool_refuse_the_snapshot_and_modified_snapshots_are_detected(self):
        self.store.write_tool('color_stats', TOOL, DOC, 'first')
        manifest = self.store.snapshot()
        code = self.folder / 'color_stats.py'
        code.chmod(0o644)
        code.write_text(TOOL + '\nX = 2\n')
        with self.assertRaisesRegex(KnowledgeError, 'does not match its recorded hash'):
            self.store.snapshot()
        with self.assertRaisesRegex(KnowledgeError, 'does not match its recorded hash'):
            self.store.read_tool('color_stats')
        code.write_text(TOOL)
        meta = self.folder / 'color_stats.json'
        meta.chmod(0o644)
        data = json.loads(meta.read_text())
        data['evidence'].append({'run': 'run1', 'ref': 'frame_000012', 'verdict': 'effective'})
        meta.write_text(json.dumps(data))
        with self.assertRaisesRegex(KnowledgeError, 'changed without the knowledge helpers'):
            self.store.snapshot()
        frozen = self.fx.root / 'snapshots' / manifest['id'] / 'tools' / TASK / 'color_stats.py'
        frozen.chmod(0o644)
        frozen.write_text('def f(): pass\n')
        with self.assertRaisesRegex(KnowledgeError, 'was modified'):
            verify_snapshot(self.fx.root / 'snapshots' / manifest['id'])

    def test_knowledge_without_tools_keeps_its_index(self):
        self.store.write_skill('grasp.cup-side', SKILL, 'first')
        manifest = self.store.snapshot(full=True)
        self.assertNotIn('### Tools', (self.fx.root / 'INDEX.md').read_text())
        self.assertEqual(manifest['excluded_tools'], [])
        self.assertFalse(any(name.startswith('tools/') for name in manifest['files']))


class WorkerToolTest(unittest.TestCase):
    def worker(self, writable=True, knowledge=None):
        self.temp = tempfile.TemporaryDirectory()
        root = Path(self.temp.name)
        self.run_dir = root / 'run1'
        workspace = self.run_dir / 'workspace'
        workspace.mkdir(parents=True)
        self.knowledge = root / 'knowledge'
        store = Knowledge(self.knowledge, {'run_id': 'setup', 'task': TASK}, writable=True)
        store.init_brief(TASK, 'Pour all the balls from the cup into the vase.')
        if knowledge:
            knowledge(store)
        self.robot = FakeRobot(self.run_dir)
        connection = self.robot.start()
        settings = {'MIBOT_RUA_CONNECTION': str(connection), 'MIBOT_RUA_WORKSPACE': str(workspace),
                    'MIBOT_RUA_OUTPUT': str(self.run_dir), 'MIBOT_RUA_RECORDING': str(self.run_dir / 'recording'),
                    'MIBOT_RUA_EPISODE': {'run_id': 'run1', 'task': TASK, 'seed': 0, 'layout_id': 1},
                    'MIBOT_RUA_EXPERIENCE_LOG': str(self.knowledge / 'experience' / 'run1.jsonl'),
                    'MIBOT_RUA_KNOWLEDGE': {'root': str(self.knowledge), 'writable': writable},
                    'MIBOT_RUA_GUARD': {'read': [str(workspace), str(self.run_dir / 'recording'),
                                          str(self.run_dir / 'tool_images'), str(HARNESS / 'mibot_rua'),
                                          str(HARNESS / 'robot_service' / 'robot_sdk.py'), str(connection),
                                          str(self.knowledge)],
                                 'write': [str(workspace), str(self.run_dir / 'tool_images')],
                                 'log': str(self.run_dir / 'guard.jsonl')}}
        env = child_environment(workspace, settings)
        self.proc = WorkerProcess(env, cwd=workspace, stderr_path=self.run_dir / 'worker.stderr')
        return self.proc

    def tearDown(self):
        self.proc.close()
        self.robot.stop()
        for path in self.knowledge.rglob('*'):
            if path.is_file():
                path.chmod(0o644)
        self.temp.cleanup()

    def test_write_import_use_and_evidence_through_the_worker(self):
        worker = self.worker()
        reply = worker.python_exec(f'r = robot.arm("left").move_by(dz_m=0.01)\nimage = rgb(r)\n'
                                   f'print(write_tool("color_stats", {TOOL!r}, {DOC!r}, "measured"))\n'
                                   't = tool("color_stats")\nprint("mean", t.mean_color(image))\n'
                                   'print(add_evidence("color_stats", "effective", r["end_observation_id"]))', 30)
        self.assertFalse(reply['is_error'], reply['text'])
        self.assertIn('Created tool color_stats (defines Box, mean_color, scale).', reply['text'])
        self.assertIn('Tool color_stats [pour_balls_into_vase; active; defines Box, mean_color, scale]', reply['text'])
        self.assertIn('mean [', reply['text'])
        self.assertIn('Added effective evidence to color_stats', reply['text'])
        self.assertEqual(len(reply['knowledge_changes']), 2)
        # Imported once: a later import returns the same module without showing the doc again.
        reply = worker.python_exec('print("same", tool("color_stats") is t)', 30)
        self.assertIn('same True', reply['text'])
        self.assertNotIn('Tool color_stats [', reply['text'])
        # The tool's functions run in their own namespace: no robot, no session helper, restricted builtins.
        reply = worker.python_exec('g = t.mean_color.__wrapped__.__globals__\n'
                                   'print("names", sorted(k for k in g if not k.startswith("__")))\n'
                                   'print("open" in g["__builtins__"], "robot" in g)', 30)
        self.assertIn("names ['Box', 'WEIGHTS', 'annotations', 'dataclass', 'mean_color', 'np', 'scale']",
                      reply['text'])
        self.assertIn('False False', reply['text'])
        # The robot, its parts, the session helpers and functions defined in the session are refused as arguments.
        for argument in ('robot', 'robot.arm("left")', '[1.0, {"r": robot}]', 'display', 'robot.observe',
                         'lambda x: x', 'functools.partial(robot.call, "observe")'):
            reply = worker.python_exec(f'import functools\nt.scale({argument})', 30)
            self.assertTrue(reply['is_error'], argument)
            self.assertIn('ToolError: color_stats.scale() was passed', reply['text'])
        reply = worker.python_exec('import numpy as np\nprint("ok", t.scale(np.array([1.0, 2.0]), k=0.5), '
                                   't.mean_color(image, t.Box(0, 0, 1, 1)))', 30)
        self.assertFalse(reply['is_error'], reply['text'])
        # Revising reloads; the guard still stops direct writes into the tool folder.
        reply = worker.python_exec(f'print(write_tool("color_stats", {TOOL.replace("k=2.0", "k=4.0")!r}, {DOC!r}, '
                                   '"factor 4"))\nprint("again", tool("color_stats").scale([1.0]))', 30)
        self.assertIn('again [4.0]', reply['text'])
        self.assertIn('Tool color_stats [', reply['text'])
        path = self.knowledge / 'tools' / TASK / 'color_stats.py'
        reply = worker.python_exec(f'open({str(path)!r}, "w").write("x")', 30)
        self.assertIn('guard:', reply['text'])
        reply = worker.python_exec('print(retire_tool("color_stats", "replaced"))\ntool("color_stats")', 30)
        self.assertIn('Retired tool color_stats.', reply['text'])
        self.assertIn('tool color_stats is retired', reply['text'])
        self.assertEqual(Knowledge(self.knowledge).problems(), [])

    def test_refused_code_and_failing_imports_save_nothing(self):
        worker = self.worker()
        for code, message in (('def go(robot):\n    robot.arm("left").move_by(dz_m=0.1)\n', 'robot is not allowed'),
                              ('import numpy as np\ndef read(p):\n    return np.load(p)\n', 'attribute load'),
                              ('import cv2\ndef read(p):\n    return cv2.imread(p)\n', 'attribute imread'),
                              ('def leak():\n    return open("/etc/hostname").read()\n', 'open is not allowed'),
                              ('X = undefined_name\ndef f():\n    pass\n',
                               'the import raised NameError: .*undefined_name.* at line 1; nothing was saved')):
            reply = worker.python_exec(f'write_tool("bad_tool", {code!r}, "doc", "test")', 30)
            self.assertTrue(reply['is_error'])
            self.assertRegex(reply['text'], message)
        self.assertFalse((self.knowledge / 'tools').exists())
        reply = worker.python_exec('tool("bad_tool")', 30)
        self.assertIn('no tool named bad_tool', reply['text'])

    def test_a_read_only_session_imports_tools_but_cannot_change_them(self):
        def prepare(store):
            store.write_tool('color_stats', TOOL, DOC, 'tested')
        worker = self.worker(writable=False, knowledge=prepare)
        reply = worker.python_exec('t = tool("color_stats")\nprint("value", t.scale([2.0]))', 30)
        self.assertFalse(reply['is_error'], reply['text'])
        self.assertIn('value [4.0]', reply['text'])
        for call in ('write_tool("x_y", "def f(): pass", "d", "r")', 'retire_tool("color_stats", "r")'):
            reply = worker.python_exec(call, 30)
            self.assertIn('NameError', reply['text'])


class ToolCampaignTest(unittest.TestCase):
    """A development campaign writes a tool, adds evidence and reuses it; the release freezes it; the evaluation
    imports it from the frozen snapshot, and a tool without evidence is left out."""

    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.root = Path(self.temp.name)
        self.saved = os.environ.get('FAKE_ROBOT_OPTIONS')

    def tearDown(self):
        if self.saved is None:
            os.environ.pop('FAKE_ROBOT_OPTIONS', None)
        else:
            os.environ['FAKE_ROBOT_OPTIONS'] = self.saved
        for path in self.root.rglob('*'):
            if path.is_file() and not path.is_symlink():
                path.chmod(0o644)
        self.temp.cleanup()

    def test_a_tool_from_development_is_used_in_evaluation(self):
        from mibot_rua.manager import Campaign
        from mibot_rua.runtime.client import DEFAULTS
        from mibot_rua.tests.evaluation_records import record_official_evaluation
        from mibot_rua.tests.fake_gateway import FakeGateway
        from mibot_rua.tests.scripted_model import call, end_and_confirm, outputs_for, python, response, user_texts
        from mibot_rua.tests.test_manager import Router
        fit_doc = 'fit_line(xs, ys) -> (slope, intercept): a least-squares line.'
        dev = [
            response(python('r = robot.arm("left").move_by(dz_m=0.02)\nimage = rgb(r)')),
            response(call('finish', summary='Lifted.', self_assessment='partial')),
            response(python(f'print(write_tool("color_stats", {TOOL!r}, {DOC!r}, "measured the scene colour"))\n'
                            't = tool("color_stats")\nprint("mean", t.mean_color(image))\n'
                            'print(add_evidence("color_stats", "effective", r["end_observation_id"], "matched"))\n'
                            f'print(write_tool("fit_line", {FIT!r}, {fit_doc!r}, "an idea, untested"))')),
            response(call('plan_next_episode', decision='switch_layout', layout_id=2, replay_to=None,
                          handoff='Use color_stats.')),
            response(python('t = tool("color_stats")\nprint("second", t.mean_color(rgb(robot.observe())))')),
            response(call('finish', summary='Checked.', self_assessment='unclear')),
            *end_and_confirm('Done.'),
        ]
        curation = [response(call('end_session', summary='Looked at the tools.'))]
        release = [response(call('end_session', summary='Nothing to retire.'))]
        evaluation = [
            response(python('t = tool("color_stats")\nprint("eval", t.mean_color(rgb(robot.observe())))\n'
                            'print("file", t.__file__)\nprint("factor", t.scale([1.0]))\n'
                            'try:\n    tool("fit_line")\nexcept Exception as exc:\n    print("missing:", exc)\n'
                            'write_tool("x_y", "def f(): pass", "d", "r")')),
            response(call('finish', summary='Evaluated.', self_assessment='fail')),
        ]
        router = Router({'dev': dev, 'curation': curation, 'release': release, 'eval': evaluation})
        with FakeGateway(router) as gateway:
            config = dict(DEFAULTS, base_url=gateway.base_url, api_key='sk-manager-test-000000', api_retries=0)
            defaults = {'simulator': [sys.executable, '-m', 'mibot_rua.tests.fake_sim'], 'startup_timeout_s': 30,
                        'lock_file': str(self.root / 'sim.lock'), 'model_api_waits_s': ()}
            campaign = Campaign(self.root / 'runs', 'c1', TASK, config, episode_defaults=defaults)
            os.environ['FAKE_ROBOT_OPTIONS'] = '{}'
            state = campaign.develop(start_layout=1, curate_every=1)
            self.assertEqual(state['status'], 'ended', state)
            first = outputs_for(router.payloads['dev'][3], router.payloads['dev'][3]['input'][-2]['call_id'])
            self.assertIn('Created tool color_stats', first)
            self.assertIn('mean [', first)
            self.assertIn('Added effective evidence to color_stats', first)
            second = router.payloads['dev'][4]['instructions']
            self.assertIn('Tools for this task (import one with tool(name): it returns a Python module', second)
            self.assertIn('- color_stats [Box, mean_color, scale] mean_color(image, box=None)', second)
            self.assertIn('judged effective on layouts 1 (evidence: fresh 1 effective)', second)
            self.assertIn('- fit_line [fit_line] fit_line(xs, ys) -> (slope, intercept): a least-squares line. — no '
                          'evidence yet', second)
            used = outputs_for(router.payloads['dev'][5], router.payloads['dev'][5]['input'][-2]['call_id'])
            self.assertIn('second [', used)
            self.assertIn('Current tools (code in', user_texts(router.payloads['curation'][0])[0])
            self.assertEqual(Knowledge(campaign.knowledge_dir).problems(), [])

            manifest = campaign.release()
            self.assertEqual(manifest['excluded_tools'],
                             [{'tool': 'fit_line', 'task': TASK, 'reason': 'no valid evidence'}])
            self.assertIn(f'tools/{TASK}/color_stats.py', manifest['files'])
            # A later change to the live tool does not reach an evaluation of this release: it reads the frozen copy.
            live = Knowledge(campaign.knowledge_dir, {'run_id': 'later', 'task': TASK}, writable=True)
            live.write_tool('color_stats', TOOL.replace('k=2.0', 'k=9.0'), DOC, 'changed after the release')
            record_official_evaluation(campaign.runs_root, campaign.task, manifest['id'])
            os.environ['FAKE_ROBOT_OPTIONS'] = json.dumps({'step_limit': 600})
            results = campaign.evaluate(manifest['id'], episodes=[(1, 27)])
            self.assertEqual(results[0]['status'], 'completed')
            instructions = router.payloads['eval'][0]['instructions']
            self.assertIn("tool(name) imports this task's frozen tools.", instructions)
            self.assertIn('- color_stats [Box, mean_color, scale]', instructions)
            self.assertNotIn('fit_line', instructions)
            output = outputs_for(router.payloads['eval'][1], router.payloads['eval'][1]['input'][-2]['call_id'])
            self.assertIn('eval [', output)
            self.assertIn(f"file {campaign.knowledge_dir / 'snapshots' / manifest['id'] / 'tools' / TASK}", output)
            self.assertIn('factor [2.0]', output)  # the frozen version, not the later k=9.0
            self.assertIn('missing: no tool named fit_line', output)
            self.assertIn("NameError: name 'write_tool' is not defined", output)


if __name__ == '__main__':
    unittest.main()
