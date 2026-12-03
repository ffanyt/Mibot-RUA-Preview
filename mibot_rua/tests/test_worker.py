import json
import os
from pathlib import Path
import re
import sys
import tempfile
import textwrap
import unittest

from mibot_rua.runtime.worker import WorkerError, WorkerProcess, child_environment
from mibot_rua.tests.fake_robot import FakeRobot

HARNESS = Path(__file__).resolve().parents[2]


class WorkerFixture:
    def __init__(self, guard=True, grace_s=None, extra_settings=None, worker_read=(HARNESS / 'mibot_rua',), **robot_options):
        self.temp = tempfile.TemporaryDirectory()
        self.run_dir = Path(self.temp.name) / 'run'
        self.workspace = self.run_dir / 'workspace'
        self.workspace.mkdir(parents=True)
        self.robot = FakeRobot(self.run_dir, **robot_options)
        connection = self.robot.start()
        episode = {'run_id': 'run', 'task': 'pour_balls_into_vase', 'seed': 0, 'layout_id': 1,
                   'step_limit': robot_options.get('step_limit')}
        settings = {'MIBOT_RUA_CONNECTION': str(connection), 'MIBOT_RUA_WORKSPACE': str(self.workspace),
                    'MIBOT_RUA_OUTPUT': str(self.run_dir), 'MIBOT_RUA_RECORDING': str(self.run_dir / 'recording'),
                    'MIBOT_RUA_EPISODE': episode, 'MIBOT_RUA_EXPERIENCE_LOG': str(self.run_dir / 'experience.jsonl')}
        if grace_s is not None:
            settings['MIBOT_RUA_DEADLINE_GRACE_S'] = str(grace_s)
        settings.update(extra_settings or {})
        if guard:
            settings['MIBOT_RUA_GUARD'] = {
                'read': [str(self.workspace), str(self.run_dir / 'recording'), str(self.run_dir / 'tool_images'),
                         *map(str, worker_read), str(HARNESS / 'robot_service' / 'robot_sdk.py'), str(connection)],
                'write': [str(self.workspace), str(self.run_dir / 'tool_images')],
                'log': str(self.run_dir / 'guard.jsonl')}
        os.environ['OPENAI_API_KEY'] = 'sk-parent-secret-should-not-leak'
        try:
            env = child_environment(self.workspace, settings)
        finally:
            del os.environ['OPENAI_API_KEY']
        self.worker = WorkerProcess(env, cwd=self.workspace, stderr_path=self.run_dir / 'worker.stderr')

    def run(self, code, timeout_s=30):
        return self.worker.python_exec(code, timeout_s)

    def close(self):
        self.worker.close()
        self.robot.stop()
        self.temp.cleanup()


class WorkerTest(unittest.TestCase):
    def setUp(self):
        self.fx = WorkerFixture()

    def tearDown(self):
        self.fx.close()

    def test_namespace_persists_and_actions_are_one_line_each(self):
        self.fx.run('left = robot.arm("left")\nheight = 0.01')
        reply = self.fx.run('display(left.move_by(dz_m=height, speed_m_s=0.1))')
        self.assertFalse(reply['is_error'], reply['text'])
        lines = reply['text'].splitlines()
        self.assertTrue(re.match(r'#1 [0-9a-f]{8} move L Δ\(\+0\.0,\+0\.0,\+10\.0\)mm world 100mm/s → reached err 0\.1mm', lines[0]))
        self.assertTrue(lines[1].startswith('after '))
        self.assertIn('L (-300.0,-207.0,930.0)mm', lines[1])
        self.assertEqual(len(reply['images']), 3)
        self.assertTrue(all(Path(image['path']).is_file() for image in reply['images']))
        self.assertEqual(reply['last_frame'], reply['images'][0]['observation_id'])
        self.assertNotIn('png_base64', json.dumps(reply))

    def test_rgb_gives_arrays_for_observations_reports_and_frames(self):
        reply = self.fx.run('obs = robot.observe()\nr = robot.arm("left").move_by(dz_m=0.01)\n'
                            'a, b, c = rgb(obs), rgb(r, "cam_left_wrist"), rgb("frame_000000", "cam_right_wrist")\n'
                            'print(a.shape, a.dtype, b.shape, c[0, 0].tolist())\n'
                            'try:\n    rgb("frame_999999")\nexcept ValueError as exc:\n    print("error:", exc)')
        self.assertFalse(reply['is_error'], reply['text'])
        self.assertIn('(12, 16, 3) uint8 (12, 16, 3) [90, 60, 120]', reply['text'])
        self.assertIn('error: frame frame_999999 has no recorded cam_head image', reply['text'])
        self.assertRegex(reply['text'], r'5steps 0\.2s \(\d+s wall\)')

    def test_partial_motion_and_gripper_contact_are_reported(self):
        reply = self.fx.run('robot.arm("left").move_to([-0.3, -0.2, 0.4])')
        self.assertIn('→ partial ik_failed:left at 50%', reply['text'])
        fx = WorkerFixture(held_object_width_m=0.068)
        try:
            reply = fx.run('robot.arm("right").gripper.set_width(0.02)')
            self.assertIn('partial gripper_width_not_reached_contact_or_tracking_unknown width 68.0mm', reply['text'])
        finally:
            fx.close()

    def test_a_gripper_width_can_change_during_an_arm_motion(self):
        reply = self.fx.run('r = robot.arm("left").move_by(dz_m=0.05, speed_m_s=0.1, gripper_width_m=0.03)\n'
                            't = robot.execute_trajectory([{"left": {"delta_m": [0, 0, 0.02], "gripper_width_m": 0.08},'
                            ' "right": {"gripper_width_m": 0.0}, "duration_s": 0.4}])\n'
                            'print(r["gripper"]["left"]["width_m"], robot.observe()["robot_state"]["right"]["gripper_width_m"])')
        self.assertFalse(reply['is_error'], reply['text'])
        self.assertRegex(reply['text'], r'move L Δ\(\+0\.0,\+0\.0,\+50\.0\)mm world 100mm/s grip→30\.0mm → reached '
                                        r'err [0-9.]+mm, grip 30\.0mm 13steps')
        self.assertIn('trajectory 1 waypoint L grip→80.0mm R grip→0.0mm → reached (1/1 waypoints reached; '
                      'L grip 80.0mm; R grip 0.0mm) 10steps', reply['text'])
        self.assertIn('0.03 0.0', reply['text'])

    def test_a_hold_advances_time_without_moving(self):
        reply = self.fx.run('before = robot.observe()["robot_state"]["left"]["tcp"]["position_m"]\n'
                            'r = robot.hold(0.4)\n'
                            'after = robot.observe()["robot_state"]["left"]["tcp"]["position_m"]\n'
                            'print("same pose", before == after, r["status"])')
        self.assertFalse(reply['is_error'], reply['text'])
        self.assertRegex(reply['text'], r'#1 [0-9a-f]{8} hold 0\.4s → reached 10steps 0\.4s')
        self.assertIn('same pose True reached', reply['text'])

    def test_a_too_fast_trajectory_is_refused_with_a_result_and_the_code_goes_on(self):
        reply = self.fx.run('w = [{"left": {"delta_m": [0, 0, 0.01]}, "duration_s": 0.4},\n'
                            '     {"left": {"delta_m": [0, 0, 0.3]}, "duration_s": 0.2}]\n'
                            'p = robot.execute_trajectory(w, dry_run=True)\n'
                            't = robot.execute_trajectory(w)\n'
                            'print("went on", p["status"], t["status"], t["speed_excess"][0]["required_duration_s"])')
        self.assertFalse(reply['is_error'], reply['text'])
        self.assertRegex(reply['text'], r'dry run trajectory 2 waypoints → rejected exceeds_speed_limit \(waypoint 2 L '
                                        r'1\.50 m/s > [0-9.]+ m/s, needs duration_s ≥[0-9.]+\) \(nothing moved\)')
        self.assertRegex(reply['text'], r'#1 [0-9a-f]{8} trajectory 2 waypoints → rejected exceeds_speed_limit '
                                        r'\(waypoint 2 L 1\.50 m/s')
        self.assertRegex(reply['text'], r'went on rejected rejected [0-9.]+')

    def test_a_dry_run_is_listed_but_moves_nothing_and_uses_no_step(self):
        reply = self.fx.run('left = robot.arm("left")\n'
                            'p = left.move_to([-0.3, -0.2, 0.4], speed_m_s=0.1, dry_run=True)\n'
                            'q = left.move_by(dz_m=0.01, speed_m_s=0.1, dry_run=True)\n'
                            'r = left.move_by(dz_m=0.01, speed_m_s=0.1)\n'
                            'print(p["status"], p["moved"], q["planned_steps"], r["start_observation_id"])')
        self.assertFalse(reply['is_error'], reply['text'])
        self.assertRegex(reply['text'], r'dry run move L to \(-300\.0,-200\.0,400\.0\)mm world 100mm/s → '
                                        r'would_stop ik_failed:left at 50% after \d+steps \(nothing moved\)')
        self.assertIn('dry run move L Δ(+0.0,+0.0,+10.0)mm world 100mm/s → feasible 5steps 0.2s (nothing moved)',
                      reply['text'])
        # Only the executed move is a numbered command, and it starts at step 0.
        self.assertRegex(reply['text'], r'#1 [0-9a-f]{8} move L Δ')
        self.assertNotIn('#2 ', reply['text'])
        self.assertIn('would_stop False 5 frame_000000', reply['text'])

    def test_errors_and_long_output_are_bounded(self):
        reply = self.fx.run('print("x" * 100000)')
        self.assertLess(len(reply['text']), 25000)
        self.assertIn('characters omitted', reply['text'])
        reply = self.fx.run('raise ValueError("bad plan")')
        self.assertTrue(reply['is_error'])
        self.assertIn('ValueError: bad plan', reply['text'])

    def test_observe_inspect_and_region_crops(self):
        reply = self.fx.worker.call('observe', {'cameras': ['cam_head']})
        self.assertEqual([image['camera'] for image in reply['images']], ['cam_head'])
        self.assertIn('frame_000000', reply['text'])
        frame = reply['last_frame']
        reply = self.fx.worker.call('inspect', {'selections': [
            {'observation_id': frame, 'camera': 'cam_left_wrist', 'region': [0, 0, 4, 4]}]})
        self.assertIn('tool_images', reply['images'][0]['path'])
        self.assertIn('region=[0, 0, 4, 4]', reply['images'][0]['label'])

    def test_experience_log_fills_context(self):
        self.fx.run('robot.arm("left").move_by(dz_m=0.01)')
        reply = self.fx.run('log_experience("Lifted the left arm 10 mm in free space.", "success")')
        self.assertEqual(reply['experiences'][0]['result'], 'success')
        record = json.loads((self.fx.run_dir / 'experience.jsonl').read_text().splitlines()[0])
        self.assertEqual((record['run_id'], record['task'], record['layout_id']), ('run', 'pour_balls_into_vase', 1))
        self.assertEqual(len(record['command_ids']), 1)
        self.assertEqual(record['frame_id'], f"frame_{record['step']:06d}")
        reply = self.fx.run('log_experience("x", "great")')
        self.assertTrue(reply['is_error'])

    def test_finish_ends_the_episode_and_later_motion_is_rejected(self):
        reply = self.fx.worker.call('finish', {})
        self.assertTrue(reply['episode_ended'])
        reply = self.fx.run('robot.arm("left").move_by(dz_m=0.01)')
        self.assertIn('→ rejected episode_already_ended', reply['text'])

    def test_guard_blocks_results_and_secrets_are_not_inherited(self):
        (self.fx.run_dir / 'result.json').write_text('{"benchmark_success": true}')
        reply = self.fx.run('open("../result.json").read()')
        self.assertTrue(reply['is_error'])
        self.assertIn('PermissionError', reply['text'])
        reply = self.fx.run('import os\nprint(os.environ.get("OPENAI_API_KEY"), os.environ["HOME"].endswith(".home"))')
        self.assertIn('None True', reply['text'])
        reply = self.fx.run('open("notes.txt", "w").write("ok")\nprint(open("notes.txt").read())')
        self.assertIn('ok', reply['text'])
        # The SDK source is readable; the rest of robot_service (simulator, adapter, catalog) is not.
        reply = self.fx.run(f'print(len(open({str(HARNESS / "robot_service" / "robot_sdk.py")!r}).read()) > 0)')
        self.assertIn('True', reply['text'])
        for name in ('simulator.py', 'robodojo_adapter.py', 'task_catalog.py'):
            reply = self.fx.run(f'open({str(HARNESS / "robot_service" / name)!r}).read()')
            self.assertIn('guard:', reply['text'], name)
        reply = self.fx.run(f'import os\nos.listdir({str(HARNESS / "robot_service")!r})')
        self.assertIn('guard:', reply['text'])


@unittest.skipUnless(__import__('mibot_rua.runtime.landlock', fromlist=['abi_version']).abi_version() >= 1,
                     'the kernel sandbox (layer 2) is only enforced where Landlock is available')
class KernelSandboxTest(unittest.TestCase):
    """Layer 2: native library calls that bypass the in-process guard are stopped by the kernel."""

    def test_native_library_reads_outside_the_roots_are_blocked(self):
        from mibot_rua.tests.fake_robot import png as make_png
        fx = WorkerFixture()
        secret_dir = tempfile.TemporaryDirectory()  # outside every read root
        try:
            png = make_png(4, 4, (200, 30, 30))
            secret_png = Path(secret_dir.name) / 'holdout.png'
            secret_png.write_bytes(png)
            (Path(secret_dir.name) / 'result.json').write_text('{"benchmark_success": true}')
            inside_png = fx.workspace / 'ok.png'
            inside_png.write_bytes(png)
            # cv2 opens the file in native code, so the Python guard never sees it; the kernel does.
            reply = fx.run(f'import cv2\nprint("inside", cv2.imread({str(inside_png)!r}) is not None)\n'
                           f'print("secret", cv2.imread({str(secret_png)!r}) is None)')
            self.assertIn('inside True', reply['text'])
            self.assertIn('secret True', reply['text'])  # imread returns None: the kernel refused the open
            # torch.from_file reads in native code: a workspace file works, a holdout result.json is refused. Checked
            # where torch is installed, as in RoboDojo's environment.
            import importlib.util
            if importlib.util.find_spec('torch') is not None:
                (fx.workspace / 'inside.json').write_text('{"fine": 1}')
                reply = fx.run('import torch\n'
                               f'print("inside", torch.from_file({str(fx.workspace / "inside.json")!r}, size=8, '
                               'dtype=torch.uint8).numel())\n'
                               'try:\n'
                               f'    torch.from_file({str(Path(secret_dir.name) / "result.json")!r}, size=8, '
                               'dtype=torch.uint8)\n    print("secret read")\n'
                               'except RuntimeError:\n    print("secret refused")')
                self.assertIn('inside 8', reply['text'])
                self.assertIn('secret refused', reply['text'])
            # _posixsubprocess.fork_exec starts a process without any audit event, so the Python guard never sees
            # it; the kernel refuses the execve (the child reports errno 13 = 0xd through the error pipe).
            if sys.version_info[:2] == (3, 11) and os.path.exists('/usr/bin/cat'):
                reply = fx.run(textwrap.dedent('''
                    import os, _posixsubprocess
                    r, w = os.pipe()
                    pid = _posixsubprocess.fork_exec([b'/usr/bin/cat', b'/etc/hostname'], [b'/usr/bin/cat'], False,
                                                     (), None, None, -1, -1, -1, -1, -1, -1, r, w, False, False, -1,
                                                     None, None, None, -1, None, False)
                    os.close(w)
                    data = b''
                    while chunk := os.read(r, 100):  # the child writes its error in pieces; read until it exits
                        data += chunk
                    print('exec', data)
                    os.waitpid(pid, 0)
                '''))
                self.assertIn("exec b'OSError:d:", reply['text'])
        finally:
            fx.close()
            secret_dir.cleanup()


class HoldoutIsolationTest(unittest.TestCase):
    """No module a worker loads holds the holdout registration: the knowledge store imports mibot_rua.tasks before
    the sandbox applies, so mibot_rua.tasks must not name a holdout episode."""

    NAMES = ('registered_holdout',)

    def test_the_knowledge_store_does_not_load_the_holdout_registration(self):
        import subprocess
        code = ('import sys, mibot_rua.knowledge.store, mibot_rua.runtime.worker\n'
                'print(sorted(m for m in sys.modules if m.startswith("mibot_rua")))')
        loaded = subprocess.run([sys.executable, '-c', code], cwd=HARNESS, capture_output=True, text=True,
                                check=True).stdout
        self.assertIn("'mibot_rua.tasks'", loaded)
        self.assertNotIn('mibot_rua.holdout', loaded)

    def test_a_worker_session_holds_no_holdout_registration(self):
        from mibot_rua.runtime.worker import WORKER_SOURCE
        knowledge = tempfile.TemporaryDirectory()
        fx = WorkerFixture(worker_read=WORKER_SOURCE, extra_settings={
            'MIBOT_RUA_KNOWLEDGE': {'root': knowledge.name, 'writable': False, 'task': 'pour_balls_into_vase'}})
        try:
            reply = fx.run(textwrap.dedent(f'''
                import sys
                names = set({self.NAMES!r})
                found = sorted(f'{{name}}.{{key}}' for name, module in list(sys.modules.items())
                               for key in names if key in (getattr(module, '__dict__', None) or {{}}))
                print('store', 'mibot_rua.knowledge.store' in sys.modules, 'tasks', 'mibot_rua.tasks' in sys.modules)
                print('holdout module', 'mibot_rua.holdout' in sys.modules, 'found', found)
                import mibot_rua.tasks
                try:
                    mibot_rua.tasks.registered_holdout
                    print('reachable')
                except AttributeError:
                    print('unreachable')
                try:
                    import mibot_rua.holdout
                    print('imported')
                except Exception as exc:
                    print('import refused', type(exc).__name__)
                try:
                    open({str(HARNESS / 'mibot_rua' / 'holdout.json')!r}).read()
                    print('registration read')
                except Exception as exc:
                    print('registration refused', type(exc).__name__)
            '''))
            self.assertFalse(reply['is_error'], reply['text'])
            self.assertIn('store True tasks True', reply['text'])
            self.assertIn('holdout module False found []', reply['text'])
            self.assertIn('unreachable', reply['text'])
            self.assertIn('import refused', reply['text'])
            self.assertIn('registration refused', reply['text'])
        finally:
            fx.close()
            knowledge.cleanup()


class HistoryWatchTest(unittest.TestCase):
    """Reads of history/ are counted per call, so the parent can tell a fresh attempt."""

    def test_reads_and_listings_of_history_are_counted(self):
        with tempfile.TemporaryDirectory() as temp:
            source = Path(temp) / 'ep0' / 'recording'  # an earlier run's recording, linked under history/
            source.mkdir(parents=True)
            (source / 'commands.jsonl').write_text('{}\n')
            run_dir = Path(temp) / 'ep1'
            workspace = run_dir / 'workspace'
            (workspace / 'history' / 'ep0').mkdir(parents=True)
            (workspace / 'history' / 'ep0' / 'commands.jsonl').symlink_to(source / 'commands.jsonl')
            (workspace / 'history' / 'INDEX.md').write_text('# Development history\n')
            settings = {'MIBOT_RUA_WORKSPACE': str(workspace), 'MIBOT_RUA_OUTPUT': str(run_dir),
                        'MIBOT_RUA_EPISODE': {'run_id': 'ep1', 'task': 'pour_balls_into_vase'},
                        'MIBOT_RUA_HISTORY': str(workspace / 'history' / 'INDEX.md'),
                        'MIBOT_RUA_HISTORY_WATCH': [str(workspace / 'history'), str(source / 'commands.jsonl')]}
            worker = WorkerProcess(child_environment(workspace, settings), cwd=workspace,
                                   stderr_path=run_dir / 'worker.stderr')
            try:
                def reads(code):
                    reply = worker.python_exec(code, 30)
                    self.assertFalse(reply['is_error'], reply['text'])
                    return reply['history_reads']
                self.assertEqual(reads('open("notes.txt", "w").write("x")\nprint(open("notes.txt").read())'), 0)
                self.assertEqual(reads('print(open("history/ep0/commands.jsonl").read().strip())'), 1)
                self.assertEqual(reads(f'print(len(open({str(source / "commands.jsonl")!r}).read()))'), 1)  # own path
                self.assertGreaterEqual(reads('history()'), 1)  # the helper reads history/INDEX.md
                # Listing reads nothing: a walk of the workspace passes history/ without opening a file in it.
                self.assertEqual(reads('import os, glob, pathlib\nprint(os.listdir("history"), glob.glob("history/*"))\n'
                                       'print(len(list(os.walk("."))), len(list(pathlib.Path(".").rglob("*"))))'), 0)
                self.assertEqual(reads('print(1)'), 0)
            finally:
                worker.close()


class SkillOutputTest(unittest.TestCase):
    """Opened skills are shown once and whole; those beyond the limit are named."""

    def setUp(self):
        from mibot_rua.knowledge.store import Knowledge
        self.temp = tempfile.TemporaryDirectory()
        root = Path(self.temp.name)
        self.knowledge = root / 'knowledge'
        store = Knowledge(self.knowledge, {'task': 'pour_balls_into_vase', 'run_id': 'r0'}, writable=True)
        for index in range(6):
            body = f'## How\nStep {index}. ' + ' '.join(f'w{index}x{n}' for n in range(1100)) + '\n## Limits\nNone.'
            store.write_skill(f'grasp.case-{index}', f'---\nwhen: case {index}\ntype: manipulation\n'
                                                     f'tasks: [pour_balls_into_vase]\n---\n{body}', 'test')
        self.workspace = root / 'run' / 'workspace'
        self.workspace.mkdir(parents=True)
        settings = {'MIBOT_RUA_WORKSPACE': str(self.workspace), 'MIBOT_RUA_OUTPUT': str(root / 'run'),
                    'MIBOT_RUA_EPISODE': {'run_id': 'r1', 'task': 'pour_balls_into_vase'},
                    'MIBOT_RUA_KNOWLEDGE': {'root': str(self.knowledge), 'writable': False, 'task': 'pour_balls_into_vase'}}
        self.worker = WorkerProcess(child_environment(self.workspace, settings), cwd=self.workspace,
                                    stderr_path=root / 'run' / 'worker.stderr')

    def tearDown(self):
        self.worker.close()
        for path in self.knowledge.rglob('*'):
            if path.is_file():
                path.chmod(0o644)
        self.temp.cleanup()

    def test_print_of_skill_shows_it_once(self):
        reply = self.worker.python_exec('print(skill("grasp.case-0"))\nprint("after")', 30)
        self.assertFalse(reply['is_error'], reply['text'])
        self.assertEqual(reply['text'].count('Step 0.'), 1)
        self.assertIn('[skill grasp.case-0: its text is shown below]\nafter', reply['text'])
        self.assertEqual([entry['name'] for entry in reply['skills_opened']], ['grasp.case-0'])
        reply = self.worker.python_exec('text = skill("grasp.case-1")\nprint(text.startswith("Skill grasp.case-1"))', 30)
        self.assertEqual(reply['text'].count('Step 1.'), 1)
        self.assertTrue(reply['text'].startswith('True'))

    def test_skills_beyond_the_limit_are_named_and_a_long_output_is_saved(self):
        code = ('for n in range(6):\n    print(skill(f"grasp.case-{n}"))\n'
                'print("".join(str(n % 10) for n in range(60000)))')
        reply = self.worker.python_exec(code, 30)
        self.assertFalse(reply['is_error'], reply['text'])
        shown = [entry['name'] for entry in reply['skills_opened']]
        self.assertEqual(shown, [f'grasp.case-{n}' for n in range(len(shown))])
        self.assertGreaterEqual(len(shown), 4)
        for name in shown:  # whole: from the header to the last line of the body
            self.assertIn(f'Skill {name} [manipulation', reply['text'])
        self.assertEqual(reply['text'].count('## Limits\nNone.'), len(shown))
        cut = [f'grasp.case-{n}' for n in range(len(shown), 6)]
        self.assertIn(f"[Not shown: {', '.join(cut)}; one call shows at most 40000 characters of skill text. Open "
                      'them with skill(name) in another call.]', reply['text'])
        saved = re.search(r'\[The full output is saved at (\S+)\.\]', reply['text'])
        self.assertIsNotNone(saved, reply['text'][-3000:])
        self.assertIn('0123456789' * 100, Path(saved.group(1)).read_text())
        self.assertEqual(Path(saved.group(1)).parent, self.workspace / '.outputs')


class FaultTextTest(unittest.TestCase):
    def test_service_tracebacks_are_reduced_to_their_message(self):
        fx = WorkerFixture()
        try:
            reply = fx.run('robot.call("mark_pose", name="initial")')  # the service refuses it
            self.assertTrue(reply['is_error'])
            self.assertIn('ValueError: initial bookmark is reserved', reply['text'])
            self.assertNotIn('fake_robot.py', reply['text'])  # the service's source stays private
            command = re.search(r"'id': '([0-9a-f]{8})'", reply['text']).group(1)
            status = fx.run(f'print(robot.status({command!r}))')
            self.assertIn('initial bookmark is reserved', status['text'])
            self.assertNotIn('Traceback', status['text'])
        finally:
            fx.close()


class SdkConvenienceTest(unittest.TestCase):
    def setUp(self):
        self.fx = WorkerFixture()

    def tearDown(self):
        self.fx.close()

    def test_marking_initial_is_a_note_and_the_rest_of_the_code_runs(self):
        reply = self.fx.run('r = robot.mark_pose("initial")\nprint("after", r["status"])')
        self.assertFalse(reply['is_error'], reply['text'])
        self.assertIn("'initial' is recorded automatically", reply['text'])
        self.assertIn('after unchanged', reply['text'])
        self.assertNotIn('mark_pose', [request['method'] for request in self.fx.robot.requests])

    def test_step_report_is_also_a_robot_method(self):
        reply = self.fx.run('robot.arm("left").move_by(dz_m=0.01)\nrobot.step_report()')
        self.assertFalse(reply['is_error'], reply['text'])
        self.assertIn('Physical steps so far:', reply['text'])

    def test_move_to_mark_takes_an_optional_joint_speed(self):
        reply = self.fx.run('r = robot.arm("left").move_to_mark("initial", speed_rad_s=0.5)\n'
                            'print(r["timing"]["requested_joint_rad_s"])')
        self.assertFalse(reply['is_error'], reply['text'])
        self.assertIn('0.5', reply['text'])
        reply = self.fx.run('robot.arm("left").move_to_mark("initial")')
        self.assertFalse(reply['is_error'], reply['text'])
        marks = [request['params'] for request in self.fx.robot.requests if request['method'] == 'move_to_mark']
        self.assertEqual([('speed_rad_s' in params) for params in marks], [True, False])  # omitted when not given
        reply = self.fx.run('robot.arm("left").move_to_mark("initial", speed_rad_s=50)')
        self.assertTrue(reply['is_error'])
        self.assertIn('speed_rad_s must be in', reply['text'])


    def test_both_arms_return_to_a_mark_in_one_command(self):
        reply = self.fx.run('robot.arm("left").move_by(dz_m=0.02)\nrobot.arm("right").move_by(dz_m=0.02)\n'
                            'r = robot.move_to_mark("initial")\nprint(r["status"])')
        self.assertFalse(reply['is_error'], reply['text'])
        self.assertIn('move_to_mark L+R initial', reply['text'])
        marks = [request['params'] for request in self.fx.robot.requests if request['method'] == 'move_to_mark']
        self.assertEqual(marks[-1]['arm'], 'both')
        self.assertEqual(self.fx.robot.state, self.fx.robot.marks['initial'])
        reply = self.fx.run('print(robot.history(arm="right"))')
        self.assertIn('move_to_mark', reply['text'])  # a both-arm command is listed under either arm


class DeadlineTest(unittest.TestCase):
    def test_time_limit_lets_the_running_motion_finish(self):
        fx = WorkerFixture(sleep_per_step=0.03)
        try:
            reply = fx.run('left = robot.arm("left")\nleft.move_by(dz_m=0.05, speed_m_s=0.02, timeout_s=8)\n'
                           'left.move_by(dz_m=0.05)', timeout_s=1)
            self.assertTrue(reply['is_error'])
            self.assertIn('→ reached', reply['text'].splitlines()[0])
            self.assertIn('time limit reached', reply['text'])
            self.assertEqual(len(reply['actions']), 1)
            self.assertFalse(any(record['cancel'].is_set() for record in fx.robot.server.records.values()))
        finally:
            fx.close()

    def test_swallowing_exceptions_does_not_defeat_the_time_limit(self):
        fx = WorkerFixture(sleep_per_step=0.03)
        try:
            reply = fx.run('left = robot.arm("left")\nfor i in range(12):\n    try:\n'
                           '        left.move_by(dz_m=0.01 if i % 2 == 0 else -0.01)\n'
                           '    except Exception:\n        pass', timeout_s=1)
            self.assertTrue(reply['is_error'])
            self.assertIn('time limit reached', reply['text'])
            self.assertLess(len(reply['actions']), 12)
            reply = fx.run('import time\nwhile True:\n    try:\n        time.sleep(0.05)\n'
                           '    except Exception:\n        pass', timeout_s=1)
            self.assertTrue(reply['is_error'])
            self.assertIn('time limit reached; the code was interrupted at line', reply['text'])
            reply = fx.run('robot.arm("left").move_by(dz_m=0.01)')  # the next call can move again
            self.assertIn('→ reached', reply['text'])
        finally:
            fx.close()

    def test_interrupted_command_is_cancelled_resolved_and_recorded(self):
        # A simulator that makes no recorded step during the grace is treated as stuck.
        fx = WorkerFixture(sleep_per_step=0.05, grace_s=1, record_transitions=False)
        try:
            reply = fx.run('robot.arm("left").move_by(dz_m=0.3, speed_m_s=0.05, timeout_s=10)', timeout_s=1)
            self.assertTrue(reply['is_error'])
            self.assertIn('"resolution": "resolved"', reply['text'])
            self.assertEqual(reply['actions'][0]['status'], 'cancelled')
            self.assertIsNotNone(reply['last_frame'])
            self.assertTrue(any(record['cancel'].is_set() for record in fx.robot.server.records.values()))
        finally:
            fx.close()

    def test_a_motion_longer_than_the_grace_finishes_while_the_simulator_steps(self):
        # 75 steps of 0.05 s: the motion outlasts the 1 s limit and several 1 s grace periods. The parent,
        # told to wait only 1 s + 1 s here, must follow the worker's extensions instead of stopping it.
        from mibot_rua.runtime import worker as worker_module
        saved = worker_module.DEADLINE_GRACE_S, worker_module.RPC_MARGIN_S
        worker_module.DEADLINE_GRACE_S, worker_module.RPC_MARGIN_S = 0, 1
        fx = WorkerFixture(sleep_per_step=0.05, grace_s=1)
        try:
            reply = fx.run('left = robot.arm("left")\nleft.move_by(dz_m=0.3, speed_m_s=0.1, timeout_s=8)\n'
                           'left.move_by(dz_m=0.01)', timeout_s=1)
            self.assertTrue(reply['is_error'])
            self.assertIn('→ reached', reply['text'].splitlines()[0])
            self.assertIn('nothing was cancelled', reply['text'])
            self.assertEqual(len(reply['actions']), 1)
            self.assertFalse(any(record['cancel'].is_set() for record in fx.robot.server.records.values()))
            reply = fx.run('robot.arm("left").move_by(dz_m=0.01)')  # the next call can move again
            self.assertIn('→ reached', reply['text'])
        finally:
            worker_module.DEADLINE_GRACE_S, worker_module.RPC_MARGIN_S = saved
            fx.close()

    def test_a_short_pause_of_the_simulator_is_waited_out_and_a_long_one_is_not(self):
        # Checks every 1 s: a 1.3 s pause without a step covers at most one check, a 3.5 s pause two in a row.
        fx = WorkerFixture(sleep_per_step=0.05, grace_s=1, stall_after_steps=30, stall_s=1.3)
        try:
            reply = fx.run('robot.arm("left").move_by(dz_m=0.3, speed_m_s=0.1, timeout_s=8)', timeout_s=1)
            self.assertEqual(reply['actions'][0]['status'], 'reached', reply['text'])
        finally:
            fx.close()
        fx = WorkerFixture(sleep_per_step=0.05, grace_s=1, stall_after_steps=30, stall_s=3.5)
        try:
            reply = fx.run('robot.arm("left").move_by(dz_m=0.3, speed_m_s=0.1, timeout_s=8)', timeout_s=1)
            self.assertEqual(reply['actions'][0]['status'], 'cancelled', reply['text'])
        finally:
            fx.close()

    def test_no_new_command_starts_after_the_limit_even_without_call(self):
        # Code that submits and polls by itself must not keep the grace going with new commands.
        code = ('import time\nfor i in range(12):\n'
                "    h = robot.submit('move', arm='left', delta_m=[0, 0, 0.005], frame='world', speed_m_s=0.01, "
                'timeout_s=8)\n'
                "    while robot.status(h['id'])['status'] in ('queued', 'running'):\n        time.sleep(0.02)\n")
        fx = WorkerFixture(sleep_per_step=0.05, grace_s=1)
        try:
            reply = fx.run(code, timeout_s=1)
            self.assertTrue(reply['is_error'])
            self.assertIn('time limit reached', reply['text'])
            self.assertLessEqual(len([r for r in fx.robot.requests if r['method'] == 'move']), 3)  # of 12
        finally:
            fx.close()

    def test_the_grace_settings_reach_the_worker_from_the_parent_environment(self):
        with tempfile.TemporaryDirectory() as workspace:
            env = child_environment(workspace, {'MIBOT_RUA_WORKSPACE': 'w'},
                                    base={'MIBOT_RUA_DEADLINE_GRACE_MAX_S': '900', 'OPENAI_API_KEY': 'sk-x'})
        self.assertEqual(env['MIBOT_RUA_DEADLINE_GRACE_MAX_S'], '900')
        self.assertNotIn('OPENAI_API_KEY', env)

    def test_the_wait_for_a_stepping_simulator_is_capped(self):
        fx = WorkerFixture(sleep_per_step=0.05, grace_s=1, extra_settings={'MIBOT_RUA_DEADLINE_GRACE_MAX_S': '2'})
        try:
            reply = fx.run('robot.arm("left").move_by(dz_m=0.3, speed_m_s=0.03, timeout_s=12)', timeout_s=1)
            self.assertTrue(reply['is_error'])
            self.assertIn('"resolution": "resolved"', reply['text'])
            self.assertEqual(reply['actions'][0]['status'], 'cancelled')
            self.assertTrue(any(record['cancel'].is_set() for record in fx.robot.server.records.values()))
        finally:
            fx.close()

    def test_native_stdout_writes_do_not_break_the_protocol(self):
        fx = WorkerFixture()
        try:
            reply = fx.run('import os\nr = robot.arm("left").move_by(dz_m=0.01)\nos.write(1, b"native noise\\n")')
            self.assertFalse(reply['is_error'], reply['text'])
            self.assertIn('→ reached', reply['text'])
            reply = fx.worker.call('finish', {})
            self.assertTrue(reply['episode_ended'])
            self.assertIn('native noise', (fx.run_dir / 'worker.stderr').read_text())
        finally:
            fx.close()

    def test_a_dead_worker_reports_that_nothing_was_sent(self):
        fx = WorkerFixture()
        try:
            fx.run('import os, threading\nthreading.Timer(0.2, lambda: os._exit(0)).start()')
            import time
            time.sleep(1)
            with self.assertRaises(WorkerError) as caught:
                fx.worker.python_exec('print(1)', 5)
            self.assertFalse(caught.exception.delivered)
        finally:
            fx.close()

    def test_environment_termination_is_reported(self):
        fx = WorkerFixture(end_after_steps=5)
        try:
            reply = fx.run('robot.arm("left").move_by(dz_m=0.02, speed_m_s=0.1)')
            self.assertIn('benchmark_terminal', reply['text'])
            self.assertTrue(reply['episode_ended'])
        finally:
            fx.close()

    def test_worker_exit_is_an_error_not_a_replay(self):
        fx = WorkerFixture()
        try:
            with self.assertRaises(WorkerError):
                fx.worker.python_exec('import os\nos._exit(3)', 5)
        finally:
            fx.close()


if __name__ == '__main__':
    unittest.main()
