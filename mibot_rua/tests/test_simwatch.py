"""The simulator watchdog of the submission's robot service (mibot_rua/simwatch.py, AttachedService in mibot_rua/submission.py):
the log lines it acts on (fixture lines of a simulator failure among them), where it reads the log, deferring to
RoboDojo's own PhysX monitor, stalled and slow commands with a fake step counter and clock, the wall limit, and the
way out: records, the session subprocess stopped, rc 99. Offline: fake task environment, scripted model."""
from __future__ import annotations

import contextlib
import io
import json
import os
from pathlib import Path
import re
import subprocess
import sys
import tempfile
import textwrap
import threading
import time
import unittest
from unittest import mock

from mibot_rua import simwatch
from mibot_rua.simwatch import LogTail, SimWatch, log_sources, scan_line
from mibot_rua.tests.scripted_model import call, python, response
from mibot_rua.tests.test_submission import HAVE_DEPS, MOVE, SubmissionFixture, env

try:
    import yaml
except ImportError:  # HAVE_DEPS is False then
    yaml = None

# Fixture lines of a simulator failure, in the order Kit writes them.
STEP = 'env0 step: \x1b[92m1159 / 1300\x1b[0m\r'
ALLOC = ('2026-01-05T10:00:11Z [1,000,451ms] [Error] [omni.physx.plugin] PhysX error: PxgCudaDeviceMemoryAllocator '
         'failed to allocate memory 100000255 bytes! Result = 2, FILE /builds/omniverse/physics/physx/source/gpucommon/'
         'src/PxgCudaMemoryAllocator.cpp, LINE 140\n')
KERNEL = ('2026-01-05T10:00:11Z [1,000,452ms] [Error] [omni.physx.plugin] PhysX error: GPU convexTrimeshMidphase fail '
          'to launch kernel!!\n, FILE /builds/omniverse/physics/physx/source/gpunarrowphase/src/PxgNarrowphaseCore.cpp, '
          'LINE 1662\n')
CUDA2 = ('2026-01-05T10:00:11Z [1,000,571ms] [Error] [omni.physx.plugin] PhysX error: PhysX Internal CUDA error. '
         'Simulation cannot continue! Error code 2!\n')
CUDA700 = ('2026-01-05T10:00:11Z [1,000,571ms] [Error] [omni.physx.plugin] PhysX error: PhysX Internal CUDA error. '
           'Simulation cannot continue! Error code 700!\n')
CORRUPTED = ('2026-01-05T10:00:11Z [1,000,581ms] [Error] [omni.physx.plugin] PhysX error: Scene state is corrupted. '
             'Simulation cannot continue!, FILE /builds/omniverse/physics/physx/source/physx/src/NpScene.cpp, LINE 2812\n')
STOPPED = ('2026-01-05T10:00:18Z [1,007,946ms] [Error] [omni.physxui.scripts.extension] PhysX has reported too many '
           'errors, simulation has been stopped.\n')
# A PhysX error of a healthy run and RoboDojo's broken-env line.
HEALTHY_ERROR = ('2026-01-04T11:15:53Z [1,100,407ms] [Error] [omni.physx.plugin] PhysX error: Non-GPU-compatible '
                 'convex mesh is not able to collide with particles\n')
INVALID = ('2026-01-03T09:30:02Z [1,200,467ms] [Warning] [omni.physx.plugin] Invalid PhysX transform detected for '
           '/World/envs/env_0/robot1/link1.\n')
INVALID_RECORDED = INVALID.replace('2026-01-03T09:30:02Z [1,200,467ms]', '2026-01-05T10:00:11Z [1,000,450ms]')
RECORDED_START = 1767606209.91  # the start of the process that wrote the fixture lines, in Unix seconds
SLOW_MOVE = 'display(robot.arm("left").move_by(dz_m=0.08))'


def here(text):
    """Kit lines re-stamped as if this process's Kit had written them now (for an episode served in this process)."""
    started = simwatch.process_start()
    stamp = time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime())
    ms = f'{int((time.time() - started) * 1000):,}'
    return re.sub(r'\d{4}-\d\d-\d\dT\d\d:\d\d:\d\dZ \[[\d,]+ms\]', f'{stamp} [{ms}ms]', text)


class Clock:
    def __init__(self):
        self.t = 1000.0

    def __call__(self):
        return self.t


def source(path, label='fd1'):
    info = os.stat(path)
    return {'label': label, 'path': str(path), 'target': str(path), 'key': (info.st_dev, info.st_ino)}


def append(path, text):
    with open(path, 'a') as stream:
        stream.write(text)


class Monitor:
    """RoboDojo's PhysXWarningMonitor as the watchdog sees it."""

    def __init__(self, fatal=False):
        self.fatal = fatal

    def is_fatal(self):
        return self.fatal


class PatternTest(unittest.TestCase):
    def test_the_fatal_lines_of_robodojos_monitor_and_physx(self):
        for line, expected in ((KERNEL, '[Error] [omni.physx.plugin] PhysX error: GPU convexTrimeshMidphase fail to '
                                        'launch kernel!!'),
                               (CUDA700, '[Error] [omni.physx.plugin] PhysX error: PhysX Internal CUDA error. '
                                         'Simulation cannot continue! Error code 700!'),
                               (CUDA2, '[Error] [omni.physx.plugin] PhysX error: PhysX Internal CUDA error. '
                                       'Simulation cannot continue! Error code 2!'),
                               (CORRUPTED, '[Error] [omni.physx.plugin] PhysX error: Scene state is corrupted. '
                                           'Simulation cannot continue!'),
                               (STOPPED, '[Error] [omni.physxui.scripts.extension] PhysX has reported too many errors, '
                                         'simulation has been stopped.')):
            self.assertEqual(scan_line(line.splitlines()[0]), ('fatal', expected))
        # Without Kit's stamp at its start a line does not count (Kit stamps every line it writes),
        # nor does Kit's text inside another line, unless after RoboDojo's progress print (next test).
        self.assertIsNone(scan_line('[Error] [omni.physx.plugin] PhysX error: GPU solveBlockUnified fail to launch '
                                    'kernel!!'))
        self.assertIsNone(scan_line('relayed: ' + KERNEL.splitlines()[0]))

    def test_other_lines_do_not_count(self):
        for line in (ALLOC, HEALTHY_ERROR, STEP, '',
                     # printed by Python, not logged by Kit: never acted on, whoever wrote it
                     '[Mibot-RUA] stack_bowls layout 3: simulator log: [Error] [omni.physx.plugin] PhysX error: GPU '
                     'solveBlockUnified fail to launch kernel!!; stopping the session',
                     'PhysX has reported too many errors, simulation has been stopped.',
                     "{'error': 'Scene state is corrupted. Simulation cannot continue!'}",
                     '[FATAL] PhysX kernel failure detected: fail to launch kernel',
                     # the evaluator's per-episode note on a kernel without Landlock
                     "[Mibot-RUA] this kernel has no Landlock: the agent's Python worker runs on the Python audit hook "
                     'alone (native-library calls are not confined by the kernel)'):
            self.assertIsNone(scan_line(line.rstrip('\n')), line)
        self.assertEqual(scan_line(INVALID.rstrip('\n')), ('broken_env', 0))

    def test_a_kit_line_glued_to_a_progress_line(self):
        """Python writes "env0 step: ..." and its "\\r" in two writes; a Kit line written between them follows the
        progress text on the same line."""
        glued = 'env0 step: \x1b[92m1159 / 1300\x1b[0m' + KERNEL.splitlines()[0]
        self.assertEqual(scan_line(glued)[0], 'fatal')
        self.assertIsNone(scan_line('env0 step: 3 / 600 [Error] [omni.physx.plugin] x fail to launch kernel!!'))
        self.assertIsNone(scan_line('env0 step: 3 / 600 ' + KERNEL.splitlines()[0]))  # not RoboDojo's own print

    def test_a_line_of_another_kit_process_sharing_the_file(self):
        """Kit's [N ms] counter runs from its process's start; the fixture lines date from 0.1-0.6 s after it."""
        line = KERNEL.splitlines()[0]
        self.assertEqual(scan_line(line, RECORDED_START)[0], 'fatal')
        self.assertEqual(scan_line(STOPPED.rstrip('\n'), RECORDED_START)[0], 'fatal')
        self.assertEqual(scan_line(line, RECORDED_START - 3600), ('foreign', None))  # an hour apart
        self.assertEqual(scan_line(line, RECORDED_START + 600), ('foreign', None))
        self.assertEqual(scan_line(INVALID.rstrip('\n'), RECORDED_START), ('foreign', None))  # two days earlier: another process
        # The window: origin minus this process's start from -10 s to +60 s (the fixture line is at +0.64 s).
        self.assertEqual(scan_line(line, RECORDED_START - 59)[0], 'fatal')
        self.assertEqual(scan_line(line, RECORDED_START - 61), ('foreign', None))
        self.assertEqual(scan_line(line, RECORDED_START + 10.5)[0], 'fatal')
        self.assertEqual(scan_line(line, RECORDED_START + 11), ('foreign', None))

    def test_the_log_is_read_in_whole_lines_from_where_the_episode_starts(self):
        with tempfile.TemporaryDirectory() as temp:
            log = Path(temp) / 'task.log'
            log.write_text(CORRUPTED)  # before the episode (an earlier process): never read
            tail = LogTail(source(log))
            self.assertEqual(tail.lines(), [])
            append(log, STEP + STEP + ALLOC + KERNEL[:60])  # only lines with a watched text are returned
            self.assertEqual(tail.lines(), [])
            self.assertEqual(tail.resume_offset, len(CORRUPTED) + 2 * len(STEP) + len(ALLOC))
            append(log, KERNEL[60:])
            lines = tail.lines()
            self.assertEqual([scan_line(line)[0] for line in lines], ['fatal'])
            log.write_text(STOPPED)  # truncated and rewritten: read from the start
            self.assertEqual(tail.lines(), [STOPPED.rstrip('\n')])
            tail.close()
            # The next episode of the same process starts where this one stopped reading; an offset beyond the end
            # means the file was truncated since: read from the start.
            append(log, INVALID)
            self.assertEqual(LogTail(source(log), offset=len(STOPPED)).lines(), [INVALID.rstrip('\n')])
            self.assertEqual(len(LogTail(source(log), offset=10 ** 9).lines()), 2)
            append(log, 'healthy line\n' * 3)
            self.assertEqual(LogTail(source(log), offset=len(STOPPED) + len(INVALID)).lines(), [])


class SourceTest(unittest.TestCase):
    def fd_dir(self, temp, links):
        folder = Path(temp) / 'fd'
        folder.mkdir()
        for name, target in links.items():
            (folder / name).symlink_to(target)
        return str(folder)

    def test_the_launchers_log_behind_stdout_and_stderr(self):
        with tempfile.TemporaryDirectory() as temp:
            log = Path(temp) / 'eval' / 'run' / 'task.log'
            log.parent.mkdir(parents=True)
            log.touch()
            kit = Path(temp) / 'logs' / 'Kit' / 'Isaac-Sim' / '5.1' / 'kit_20260101_000000.log'
            kit.parent.mkdir(parents=True)
            kit.touch()
            # fd 1 and fd 2 are the same file (`> task.log 2>&1`): read once; Kit's own log is not needed then.
            found = log_sources(self.fd_dir(temp, {'1': log, '2': log, '13': kit}))
            self.assertEqual([(s['label'], s['target']) for s in found], [('fd1', str(log))])

    def test_kits_own_log_when_output_goes_to_a_terminal_or_pipe(self):
        with tempfile.TemporaryDirectory() as temp:
            kit = Path(temp) / 'logs' / 'Kit' / 'Isaac-Sim' / '5.1' / 'kit_20260101_000000.log'
            kit.parent.mkdir(parents=True)
            kit.touch()
            other = Path(temp) / 'isaaclab.log'
            other.touch()
            found = log_sources(self.fd_dir(temp, {'1': '/dev/null', '2': '/dev/null', '13': kit, '32': other}))
            self.assertEqual([(s['label'], s['target']) for s in found], [('kit_log', str(kit))])

    def test_no_log_at_all(self):
        with tempfile.TemporaryDirectory() as temp:
            self.assertEqual(log_sources(self.fd_dir(temp, {'1': '/dev/null', '2': '/dev/null'})), [])
            self.assertEqual(log_sources(temp + '/missing'), [])

    def test_this_process(self):
        """/proc/self/fd as the evaluator reads it (Linux): whatever fd 1 and 2 are here, the call works."""
        if not Path('/proc/self/fd').is_dir():
            self.skipTest('no /proc')
        for found in log_sources():
            self.assertTrue(Path(found['path']).exists())


class WatchTest(unittest.TestCase):
    def watch(self, progress=None, **kwargs):
        self.clock, self.steps, self.found = Clock(), [0, 0], []
        kwargs.setdefault('sources', [])
        kwargs.setdefault('started_at', RECORDED_START)  # the process that wrote the fixture lines
        kwargs.setdefault('poll_s', 1e9)  # this fake clock jumps between looks; a pause is tested on its own
        return SimWatch(progress or (lambda: tuple(self.steps)), lambda kind, reason: self.found.append((kind, reason)),
                        clock=self.clock, **kwargs)

    def test_a_command_without_progress_is_a_stall(self):
        watch = self.watch()
        watch.command('c0ffee00 (trajectory)')
        self.clock.t += simwatch.STALL_S - 1
        self.assertIsNone(watch.check())
        self.clock.t += 1
        kind, reason = watch.check()
        self.assertEqual(kind, 'simulator_failure')
        self.assertEqual(reason, 'the simulator made no progress for 600 s while running robot command c0ffee00 '
                                 '(trajectory)')
        self.assertEqual(watch.finding, {'check': 'stall', 'evidence': 'progress (steps, physics substeps) stayed (0, 0)'})

    def test_normal_progress_and_slow_progress_never_stall(self):
        watch = self.watch()
        watch.command('a (hold)')
        for _ in range(100):  # a step every second for 100 s
            self.clock.t += 1
            self.steps[0] += 1
            self.assertIsNone(watch.check())
        for _ in range(20):  # a step, or only a physics substep, every 9 minutes: slow, but moving
            self.clock.t += simwatch.STALL_S - 60
            self.steps[1] += 1
            self.assertIsNone(watch.check())
        watch.command(None)
        self.clock.t += 10 * simwatch.STALL_S  # no command running: nothing is expected to move
        self.assertIsNone(watch.check())
        watch.command('b (move)')  # each command starts its own clock
        self.clock.t += simwatch.STALL_S - 1
        self.assertIsNone(watch.check())

    def test_the_next_episode_reads_on_from_a_half_written_line(self):
        """Offsets carried in STATE between the episodes of one process: a line half written at the end of one
        episode is read whole in the next, and lines logged between the episodes are read."""
        with tempfile.TemporaryDirectory() as temp:
            log = Path(temp) / 'task.log'
            log.write_text(CORRUPTED)
            offsets = {}
            first = self.watch(sources=[source(log)], offsets=offsets)
            append(log, STEP + KERNEL[:40])
            self.assertIsNone(first.check())
            self.assertIsNone(first.stop())
            append(log, KERNEL[40:])
            second = self.watch(sources=[source(log)], offsets=offsets)
            self.assertEqual(second.check()[1], 'simulator log: [Error] [omni.physx.plugin] PhysX error: GPU '
                                                'convexTrimeshMidphase fail to launch kernel!!')

    def test_a_paused_process_restarts_the_stall_clock(self):
        """SIGSTOP or a paused container: no thread ran, so the stall counts from the resume."""
        watch = self.watch(poll_s=1.0)
        watch.command('g (move)')
        self.assertIsNone(watch.check())
        self.clock.t += 2 * simwatch.STALL_S  # one look to the next: the whole process was stopped
        self.assertIsNone(watch.check())
        for _ in range(int(simwatch.STALL_S) - 1):  # then a look every second, nothing moving
            self.clock.t += 1
            self.assertIsNone(watch.check())
        self.clock.t += 1
        self.assertEqual(watch.check()[0], 'simulator_failure')

    def test_the_final_look_at_the_episode_end(self):
        """A fatal line logged after the thread's last look, e.g. during the end check, is acted on before the
        episode can be scored."""
        with tempfile.TemporaryDirectory() as temp:
            log = Path(temp) / 'task.log'
            log.touch()
            watch = self.watch(sources=[source(log)])
            append(log, CORRUPTED)
            watch.final_look()
            self.assertEqual(self.found, [('simulator_failure', 'simulator log: [Error] [omni.physx.plugin] PhysX '
                                                                'error: Scene state is corrupted. Simulation cannot '
                                                                'continue!')])
            self.assertEqual(watch.stop()[0], 'simulator_failure')
            quiet = self.watch(sources=[source(log)])
            quiet.final_look()
            self.assertEqual((self.found, quiet.stop()), ([], None))

    def test_lines_of_another_process_are_ignored(self):
        with tempfile.TemporaryDirectory() as temp:
            log = Path(temp) / 'shared.log'
            log.touch()
            watch = self.watch(sources=[source(log)], started_at=RECORDED_START - 7200)
            append(log, KERNEL + CORRUPTED + STOPPED)
            self.assertIsNone(watch.check())
            self.assertEqual(watch.foreign_lines, 3)

    def test_an_unreadable_counter_bounds_the_command_instead(self):
        def broken():
            raise AttributeError('take_action_cnt')
        watch = self.watch(progress=broken)
        watch.command('c (observe)')
        self.clock.t += simwatch.STALL_S - 1
        self.assertIsNone(watch.check())
        self.clock.t += 1
        self.assertEqual(watch.check()[0], 'simulator_failure')

    def test_the_wall_limit_during_a_command(self):
        watch = self.watch(wall_limit_s=21600)
        watch.started = self.clock()
        watch.command('d (trajectory)')
        self.clock.t += 21600 + simwatch.WALL_GRACE_S - 1
        self.steps[0] += 1
        self.assertIsNone(watch.check())
        self.clock.t += 1
        self.steps[0] += 1
        self.assertEqual(watch.check(), ('wall_limit', 'episode wall limit of 21600 s reached'))
        self.assertEqual(watch.finding, {'check': 'wall', 'evidence': None})

    def test_a_fatal_log_line(self):
        with tempfile.TemporaryDirectory() as temp:
            log = Path(temp) / 'task.log'
            log.write_text(STEP)
            watch = self.watch(sources=[source(log)])
            append(log, STEP + ALLOC + HEALTHY_ERROR + INVALID_RECORDED)
            self.assertIsNone(watch.check())
            self.assertEqual(watch.broken_envs, {0})  # counted only
            append(log, KERNEL + CORRUPTED + STOPPED)
            self.assertEqual(watch.check(), ('simulator_failure', 'simulator log: [Error] [omni.physx.plugin] PhysX '
                                             'error: GPU convexTrimeshMidphase fail to launch kernel!!'))
            self.assertEqual(watch.finding['check'], 'log')
            self.assertTrue(watch.finding['evidence'].startswith('2026-01-05T10:00:11Z [1,000,452ms] [Error] '
                                                                 '[omni.physx.plugin] PhysX error: GPU convexTrimesh'))
            self.assertLessEqual(len(watch.finding['evidence']), 300)
            self.assertEqual(watch.describe()['log_sources'], [{'label': 'fd1', 'file': str(log)}])

    def test_robodojos_own_monitor_is_left_to_act(self):
        """Where RoboDojo's PhysX monitor runs for the task, its log lines are its business; a stall is not reported
        while it has seen a fatal line (its watchdog leaves the process within 45 s)."""
        with tempfile.TemporaryDirectory() as temp:
            log = Path(temp) / 'task.log'
            log.touch()
            monitor = Monitor()
            watch = self.watch(sources=[source(log)], official=(True, monitor))
            self.assertEqual(watch.describe()['log_sources'], [])
            self.assertTrue(watch.describe()['official_monitor'])
            append(log, KERNEL + CORRUPTED + STOPPED)
            self.assertIsNone(watch.check())
            watch.command('e (trajectory)')
            monitor.fatal = True
            self.clock.t += 2 * simwatch.STALL_S
            self.assertIsNone(watch.check())
            monitor.fatal = False  # a stall it has not seen is reported
            self.assertEqual(watch.check()[0], 'simulator_failure')

    def test_the_official_monitor_is_found_as_main_py_starts_it(self):
        from mibot_rua.submission import official_physx_monitor
        monitor = Monitor()
        task_env = env()
        self.assertEqual(official_physx_monitor(task_env), (False, None))  # no Articulation section
        task_env.physx_monitor_enabled = True
        self.assertEqual(official_physx_monitor(task_env), (True, None))
        task_env._physx_get_monitor = lambda: monitor  # as EvalEnv keeps it
        self.assertEqual(official_physx_monitor(task_env), (True, monitor))
        del task_env._physx_get_monitor
        module = type(sys)('src.eval_client.physx_warning_monitor')
        module.get_monitor = lambda: monitor
        with mock.patch.dict(sys.modules, {'src.eval_client.physx_warning_monitor': module}):
            self.assertEqual(official_physx_monitor(task_env), (True, monitor))
        self.assertEqual(official_physx_monitor(mock.Mock()), (False, None))

    def test_the_thread_acts_once_and_the_episode_end_waits_for_it(self):
        acting, done = threading.Event(), threading.Event()
        calls = []

        def on_failure(kind, reason):
            calls.append((kind, reason))
            acting.set()
            done.wait(5)
        watch = SimWatch(lambda: (0, 0), on_failure, sources=[], stall_s=0.05, poll_s=0.01)
        watch.start()
        watch.command('f (move)')
        self.assertTrue(acting.wait(5))
        stopped = threading.Event()
        threading.Thread(target=lambda: (watch.stop(), stopped.set()), daemon=True).start()
        self.assertFalse(stopped.wait(0.3))  # the main thread's end waits while the watchdog acts
        done.set()
        self.assertTrue(stopped.wait(5))
        self.assertEqual([kind for kind, _ in calls], ['simulator_failure'])
        self.assertEqual(watch.fired[0], 'simulator_failure')
        self.assertFalse(watch.fire('simulator_failure', 'again'))  # once only

    def test_after_the_episode_end_nothing_fires(self):
        calls = []
        watch = SimWatch(lambda: (0, 0), lambda *args: calls.append(args), sources=[], stall_s=0.05, poll_s=0.01)
        watch.start()
        self.assertIsNone(watch.stop())
        self.assertFalse(watch.fire('simulator_failure', 'late'))
        self.assertEqual(calls, [])


class Wedged(Exception):
    pass


def session_tree(run_dir):
    """The session subprocess serving `run_dir` and every process below it, its Python worker among them (Linux)."""
    from mibot_rua.submission import descendants
    found = []
    for cmdline in Path('/proc').glob('[0-9]*/cmdline'):
        try:
            text = cmdline.read_bytes()
        except OSError:
            continue
        if b'mibot_rua.submission' in text and str(run_dir).encode() in text:
            found += [int(cmdline.parent.name), *descendants(int(cmdline.parent.name))]
    return found


def hanging_env(hang_at, release, delay_s=0.0, on_hang=None):
    """A task environment whose simulator stops inside the step `hang_at` (after RoboDojo counted it, as a wedged simulator does),
    until `release` is set; `delay_s` slows every step; `on_hang()` runs as it stops."""
    task_env = env()
    original = task_env.take_action

    def take_action(action):
        if delay_s:
            time.sleep(delay_s)
        if task_env.take_action_cnt[0] + 1 == hang_at:
            task_env.take_action_cnt[0] += 1
            if on_hang is not None:
                on_hang()
            if not release.wait(60):
                raise Wedged('the test did not release the simulator')
            task_env.take_action_cnt[0] -= 1
        return original(action)
    task_env.take_action = take_action
    return task_env


@unittest.skipUnless(HAVE_DEPS, 'needs numpy, scipy and pyyaml')
class ServiceTest(unittest.TestCase):
    """The watchdog inside a served episode (deploy.py's eval_one_episode with the stand-in environment)."""

    def run_episode(self, fx, task_env, release=None, sources=(), stall_s=3.0):
        """eval_one_episode with stop_process recorded (it leaves the process in an evaluation); the first call
        releases a wedged simulator, as the end of the process would."""
        stops = []

        def stop(env_, failure):
            stops.append(failure)
            if release is not None:
                release.set()
        environ = {key: value for key, value in fx.environ.items() if value is not None}
        with mock.patch.dict(os.environ, environ), mock.patch('mibot_rua.submission.stop_process', side_effect=stop), \
                mock.patch('mibot_rua.simwatch.log_sources', return_value=list(sources)), \
                mock.patch('mibot_rua.simwatch.POLL_S', 0.05), mock.patch('mibot_rua.simwatch.STALL_S', stall_s), \
                contextlib.redirect_stderr(io.StringIO()) as err:
            try:
                outcome, error = fx.deploy.eval_one_episode(task_env, None), None
            except BaseException as exc:  # noqa: B036 - what reaches RoboDojo's main loop
                outcome, error = None, exc
        return outcome, error, stops, err.getvalue()

    def records(self, fx):
        run_dir = fx.episodes()[-1]
        rows = lambda path: [json.loads(line) for line in path.read_text().splitlines()] if path.exists() else []  # noqa
        return {'events': rows(run_dir / 'session' / 'events.jsonl'),
                'reruns': rows(fx.runs / 'submission_reruns.jsonl'), 'index': rows(fx.runs / 'episodes.jsonl'),
                'episode': json.loads((run_dir / 'submission_episode.json').read_text()),
                'session_result': json.loads((run_dir / 'session_result.json').read_text())}

    def assert_stopped(self, pid):
        with self.assertRaises(ProcessLookupError):
            for _ in range(50):
                os.kill(pid, 0)
                time.sleep(0.1)

    def test_a_command_wedged_in_the_simulator_restarts_the_layout(self):
        """A simulator failure: the simulator stopped inside a trajectory and the robot service's thread never came back.
        The watchdog stops the session and its worker, records the failure as the robot service records one and
        leaves (rc 99). Here the worker runs under Landlock where this kernel has it."""
        from mibot_rua.runtime import landlock

        def check(run_dir):
            if landlock.abi_version() >= 1:
                applied = [json.loads(line[len('sandbox: '):])['applied'] for line in
                           (run_dir / 'worker.stderr').read_text().splitlines() if line.startswith('sandbox: ')]
                self.assertEqual(set(applied), {True})
        self.wedged(check=check)

    def test_a_wedged_command_with_the_worker_on_the_audit_hook_alone(self):
        """The same on a kernel without Landlock: the session, and the worker it starts, see Landlock ABI 0, so the
        worker runs on the Python audit hook alone; it is stopped all the same."""
        from mibot_rua.runtime import landlock

        def check(run_dir):
            sandbox = [json.loads(line[len('sandbox: '):]) for line in
                       (run_dir / 'worker.stderr').read_text().splitlines() if line.startswith('sandbox: ')]
            self.assertTrue(sandbox)
            self.assertEqual({(row['applied'], row['abi']) for row in sandbox}, {(False, 0)})
            self.assertEqual(json.loads((run_dir / 'run.json').read_text())['isolation'], landlock.ISOLATION_NONE)
        self.wedged(kernel='none', check=check)

    def no_landlock_runner(self, fx):
        """deploy.yml runner_python: the session and its worker as on a kernel without Landlock."""
        python = sys.executable
        worker = fx.root / 'worker-no-landlock.sh'
        worker.write_text('#!/bin/sh\nexec "%s" -u -s -c \'import runpy; from mibot_rua.runtime import landlock; '
                          'landlock.abi_version = lambda: 0; runpy.run_module("mibot_rua.runtime.worker", '
                          'run_name="__main__")\'\n' % python)
        session = fx.root / 'session-no-landlock.sh'
        session.write_text('#!/bin/sh\nexec "%s" -u -c \'import sys\nfrom mibot_rua.runtime import landlock, worker\n'
                           'landlock.abi_version = lambda: 0\noriginal = worker.WorkerProcess.__init__\n'
                           'def start(self, env, cwd, stderr_path, python=None):\n'
                           '    original(self, env, cwd, stderr_path, python="%s")\n'
                           'worker.WorkerProcess.__init__ = start\nfrom mibot_rua import submission\n'
                           'sys.exit(submission.main(sys.argv[-2:]))\' "$@"\n' % (python, worker))
        for script in (worker, session):
            script.chmod(0o755)
        config = yaml.safe_load((fx.policy / 'deploy.yml').read_text())
        config['runner_python'] = str(session)
        (fx.policy / 'deploy.yml').write_text(yaml.safe_dump(config))

    def wedged(self, kernel='host', check=None):
        from mibot_rua.submission import InfrastructureFailure
        release = threading.Event()
        fx = SubmissionFixture([response(python(MOVE)), response(call('finish', summary='x', self_assessment='fail'))])
        try:
            if kernel == 'none':
                self.no_landlock_runner(fx)
            tree = []
            task_env = hanging_env(2, release, on_hang=lambda: tree.extend(session_tree(fx.episodes()[-1])))
            outcome, error, stops, err = self.run_episode(fx, task_env, release)
            self.assertGreaterEqual(len(tree), 2, tree)  # the session and its worker were running
            for pid in tree:  # all stopped (a killed orphan is reaped by init shortly)
                self.assert_stopped(pid)
            self.assertIsNone(outcome)
            self.assertIsInstance(error, InfrastructureFailure)
            # The watchdog's way out comes first; the main thread's only where the first returned (here).
            first = stops[0]
            self.assertTrue(first.restart)  # rc 99
            self.assertRegex(str(first), r'^simulator_failure: the simulator made no progress for \d+ s while running '
                                         r'robot command [0-9a-f]+ \(move\)$')
            self.assertEqual(str(error), str(first))
            self.assertEqual(task_env.end_flag, [False])  # never scored: the layout runs again
            self.assertEqual(len(fx.model.payloads), 1)  # the session was stopped in its first call
            rec = self.records(fx)
            reason = str(first)[len('simulator_failure: '):]
            audit = {'check': 'stall', 'evidence': 'progress (steps, physics substeps) stayed (2, 10)'}
            self.assertEqual(rec['events'][-1], {'time': rec['events'][-1]['time'], 'event': 'simulator_failure',
                                                 'reason': reason, **audit})
            self.assertEqual(len(rec['reruns']), 1)
            rerun = rec['reruns'][0]
            self.assertEqual(set(rerun), {'episode_id', 'task', 'robodojo_run_id', 'eval_seed', 'layout_id',
                                          'official_index', 'error', 'physical_steps', 'restart', 'time', 'check',
                                          'evidence'})
            self.assertEqual({key: rerun[key] for key in audit}, audit)
            self.assertEqual(rec['episode']['watchdog'], audit)
            self.assertEqual((rerun['layout_id'], rerun['restart'], rerun['physical_steps']), (3, True, 2))
            self.assertEqual(rerun['error'], 'InfrastructureFailure: simulator_failure: ' + reason)
            self.assertEqual([row['event'] for row in rec['index']], ['started', 'finished'])
            for row in (rec['index'][-1], rec['episode']):
                self.assertEqual((row['class'], row['error']), ('simulator_failure', rerun['error']))
                self.assertEqual(row['session_result']['class'], 'simulator_failure')
                self.assertEqual(row['sim_watch']['stall_s'], 3.0)
            self.assertEqual(rec['session_result']['class'], 'simulator_failure')
            self.assertEqual(rec['session_result']['reason'], reason)
            self.assertEqual(rec['session_result']['session_class'], 'infrastructure')  # stopped by SIGTERM
            self.assert_stopped(rec['episode']['runner_pid'])
            self.assertIn('stopping the session and leaving the evaluation process', err)
            if check is not None:
                check(fx.episodes()[-1])
        finally:
            release.set()
            fx.close()

    def test_a_fatal_simulator_log_line_restarts_the_layout(self):
        from mibot_rua.submission import InfrastructureFailure
        with tempfile.TemporaryDirectory() as temp:
            log = Path(temp) / 'task.log'
            log.write_text(CORRUPTED)  # an earlier process's failure, before this episode: not read

            def broken(payload):
                append(log, here(STEP + INVALID + ALLOC + KERNEL + CORRUPTED + STOPPED))
                time.sleep(1)
                return response(python(MOVE))
            fx = SubmissionFixture([response(python(MOVE)), broken, response(python(MOVE)),
                                    response(call('finish', summary='x', self_assessment='fail'))])
            try:
                task_env = env()
                outcome, error, stops, _ = self.run_episode(fx, task_env, sources=[source(log)])
                self.assertIsInstance(error, InfrastructureFailure)
                reason = ('simulator log: [Error] [omni.physx.plugin] PhysX error: GPU convexTrimeshMidphase fail to '
                          'launch kernel!!')
                self.assertEqual(str(stops[0]), 'simulator_failure: ' + reason)
                self.assertEqual(task_env.end_flag, [False])
                rec = self.records(fx)
                self.assertEqual((rec['events'][-1]['event'], rec['events'][-1]['reason']), ('simulator_failure', reason))
                self.assertEqual(rec['episode']['class'], 'simulator_failure')
                for row in (rec['events'][-1], rec['reruns'][0], rec['episode']['watchdog']):
                    self.assertEqual(row['check'], 'log')
                    self.assertIn('PhysX error: GPU convexTrimeshMidphase fail to launch kernel!!', row['evidence'])
                self.assertEqual(rec['episode']['sim_watch']['invalid_transform_envs'], [0])
                self.assertEqual(len(rec['reruns']), 1)
                self.assert_stopped(rec['episode']['runner_pid'])
                # Commands that reached the robot service after the failure were not run.
                errors = fx.episodes()[-1] / 'request_errors.jsonl'
                for row in ([json.loads(line) for line in errors.read_text().splitlines()] if errors.exists() else []):
                    self.assertIn(row['error_type'], ('simulator_failure', 'after_session_end'))
            finally:
                fx.close()

    def test_robodojos_monitor_handles_its_own_tasks(self):
        """A task whose config has an Articulation section: RoboDojo's monitor reads the log (and raises in
        take_action); the watchdog does not act on the same lines."""
        with tempfile.TemporaryDirectory() as temp:
            log = Path(temp) / 'task.log'
            log.touch()

            def logged(payload):
                append(log, here(KERNEL + STOPPED))
                time.sleep(0.5)
                return response(call('finish', summary='x', self_assessment='fail'))
            fx = SubmissionFixture([response(python(MOVE)), logged])
            try:
                task_env = env()
                task_env.physx_monitor_enabled = True
                outcome, error, stops, _ = self.run_episode(fx, task_env, sources=[source(log)])
                self.assertIsNone(error)
                self.assertEqual(stops, [])
                self.assertEqual(fx.record()['class'], 'completed')
                self.assertEqual(fx.record()['sim_watch']['log_sources'], [])
            finally:
                fx.close()

    def test_slow_steps_that_keep_moving_are_left_alone(self):
        """Every step takes 0.5 s (a fifth of the shortened stall limit of 2.5 s), and the move takes more than
        twice that limit: the counters move, so nothing is reported."""
        fx = SubmissionFixture([response(python(SLOW_MOVE)),
                                response(call('finish', summary='x', self_assessment='fail'))])
        try:
            task_env = hanging_env(None, None, delay_s=0.5)
            outcome, error, stops, _ = self.run_episode(fx, task_env, stall_s=2.5)
            self.assertIsNone(error)
            self.assertEqual(stops, [])
            commands = [json.loads(line) for line in
                        (fx.episodes()[-1] / 'recording' / 'commands.jsonl').read_text().splitlines()]
            move = next(row for row in commands if row['request']['method'] == 'move')
            self.assertGreater(move['finished_wall_s'] - move['started_wall_s'], 2 * 2.5)
            self.assertEqual(fx.record()['class'], 'completed')
            self.assertFalse((fx.runs / 'submission_reruns.jsonl').exists())
        finally:
            fx.close()


class ExitTest(unittest.TestCase):
    def test_the_watchdog_leaves_the_process_as_robodojo_restarts_do(self):
        """In the watchdog's thread: the session subprocess (and what it left in a session of its own) is stopped,
        the records are written, the resume manifest is persisted and the process leaves with os._exit(99)."""
        from mibot_rua.submission import AttachedService, RESTART_EXIT_CODE
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            service = AttachedService.__new__(AttachedService)
            service.env = mock.Mock(take_action_cnt=[7], end_flag=[False], success=[True])
            service.runs_root, service.run_dir = root, root / 'stack_bowls' / 'ep-1'
            (service.run_dir / 'session').mkdir(parents=True)
            (service.run_dir / 'session_result.json').write_text(json.dumps(
                {'class': 'infrastructure', 'reason': 'KeyboardInterrupt: SIGTERM', 'usage': {'input_tokens': 5}}))
            service.record = {'episode_id': 'ep-1', 'task': 'stack_bowls', 'robodojo_run_id': 'test-run',
                              'eval_seed': 1, 'layout_id': 16, 'official_index': 16}
            service._recorded = service._finished = False
            service.watch, service._runner_lock = None, threading.Lock()
            service.runner = subprocess.Popen(
                ['sh', '-c', 'setsid sh -c \'trap "" TERM; sleep 60\' & echo $! > "$0"; trap "" TERM; sleep 60',
                 str(root / 'orphan.pid')], start_new_session=True)
            for _ in range(50):
                if (root / 'orphan.pid').exists() and (root / 'orphan.pid').read_text().strip():
                    break
                time.sleep(0.1)
            orphan = int((root / 'orphan.pid').read_text())
            with mock.patch('mibot_rua.submission.RUNNER_STOP_S', 1), \
                    mock.patch.object(os, '_exit', side_effect=SystemExit) as leave, \
                    mock.patch.dict(os.environ, {'ROBODOJO_FATAL_RESTART_COUNT': '0'}), \
                    contextlib.redirect_stderr(io.StringIO()), self.assertRaises(SystemExit):
                service._watchdog_failure('simulator_failure', 'simulator log: [Error] [omni.physx.plugin] x')
            leave.assert_called_once_with(RESTART_EXIT_CODE)
            service.env.persist_resume_manifest.assert_called_once_with(restart_count=0)
            self.assertIsNotNone(service.runner.poll())
            with self.assertRaises(ProcessLookupError):
                for _ in range(50):
                    os.kill(orphan, 0)
                    time.sleep(0.1)
            event = json.loads((service.run_dir / 'session' / 'events.jsonl').read_text())
            self.assertEqual((event['event'], event['reason']),
                             ('simulator_failure', 'simulator log: [Error] [omni.physx.plugin] x'))
            self.assertEqual(oct((service.run_dir / 'session' / 'events.jsonl').stat().st_mode & 0o777), '0o600')
            result = json.loads((service.run_dir / 'session_result.json').read_text())
            self.assertEqual((result['class'], result['session_reason'], result['usage']),
                             ('simulator_failure', 'KeyboardInterrupt: SIGTERM', {'input_tokens': 5}))
            rerun = json.loads((root / 'submission_reruns.jsonl').read_text())
            self.assertEqual((rerun['layout_id'], rerun['physical_steps'], rerun['restart']), (16, 7, True))
            finished = json.loads((root / 'episodes.jsonl').read_text())
            self.assertEqual((finished['event'], finished['class']), ('finished', 'simulator_failure'))

    def test_the_wall_limit_is_recorded_as_the_robot_service_records_it(self):
        from mibot_rua.submission import AttachedService
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            service = AttachedService.__new__(AttachedService)
            service.env = mock.Mock(take_action_cnt=[3], end_flag=[False], success=[True])
            service.runs_root, service.run_dir = root, root / 'stack_bowls' / 'ep-2'
            (service.run_dir / 'session').mkdir(parents=True)
            service.record = {'episode_id': 'ep-2', 'task': 'stack_bowls', 'layout_id': 4}
            service._recorded = service._finished = False
            service.watch, service.runner, service._runner_lock = None, None, threading.Lock()
            with mock.patch('mibot_rua.submission.stop_process') as stops, contextlib.redirect_stderr(io.StringIO()):
                service._watchdog_failure('wall_limit', 'episode wall limit of 21600 s reached')
            failure = stops.call_args.args[1]
            self.assertEqual((str(failure), failure.restart), ('episode wall limit of 21600 s reached', True))
            self.assertFalse((service.run_dir / 'session' / 'events.jsonl').exists())  # not a simulator failure
            rerun = json.loads((root / 'submission_reruns.jsonl').read_text())
            self.assertEqual(rerun['error'], 'InfrastructureFailure: episode wall limit of 21600 s reached')
            self.assertEqual(json.loads((root / 'episodes.jsonl').read_text())['class'], 'infrastructure')


class FiredWatch:
    """A watchdog that has acted (as SimWatch after fire())."""
    fired = ('simulator_failure', 'simulator log: [Error] [omni.physx.plugin] PhysX error: x fail to launch kernel!!')

    def command(self, name):
        raise AssertionError('no simulator work after the watchdog acted')


@unittest.skipUnless(HAVE_DEPS, 'needs numpy, scipy and pyyaml')
class ServiceUnitTest(unittest.TestCase):
    def service(self, temp):
        from mibot_rua.submission import AttachedService
        service = AttachedService.__new__(AttachedService)
        service.run_dir = Path(temp)
        service.watch, service._runner_lock, service.runner = None, threading.Lock(), None
        service._events_offset, service._waits_checked = 0, 0.0
        return service

    def test_no_session_starts_once_the_watchdog_has_acted(self):
        """The watchdog acted while the main thread was still preparing (a fatal line from RoboDojo's reset, read
        at the first look): the session subprocess is not started, so none is left behind with the key."""
        from mibot_rua.submission import InfrastructureFailure
        with tempfile.TemporaryDirectory() as temp:
            service = self.service(temp)
            service.watch = FiredWatch()
            service.env = env()
            service.episode_id = 'ep-x'
            service.knowledge = {'root': temp, 'snapshot_id': 's', 'task': 'stack_bowls'}
            service.settings = {'model_settings': {'api_key_env': 'MIBOT_RUA_API_KEY'}, 'max_model_calls': 1,
                                'model_api_waits_s': []}
            service.environ = {'MIBOT_RUA_API_KEY': 'k', 'MIBOT_RUA_BASE_URL': 'http://127.0.0.1:9'}
            service.record = {}
            with mock.patch('subprocess.Popen') as popen, self.assertRaises(InfrastructureFailure) as caught:
                service._start_runner()
            popen.assert_not_called()
            self.assertIsNone(service.runner)
            self.assertTrue(str(caught.exception).startswith('simulator_failure: simulator log:'))
            service._runner_log.close()

    def test_commands_after_the_watchdog_acted_are_answered_not_run(self):
        import queue

        class Server:
            def __init__(self, records):
                self.jobs, self.results = list(records), {}

            def next(self, timeout=.2):
                if not self.jobs:
                    raise queue.Empty
                return self.jobs.pop(0)

            def complete(self, record, result, status='done'):
                self.results[record['id']] = (status, result)

        class Adapter:
            def execute(self, record):
                raise AssertionError('a command ran on a failed simulator')
        with tempfile.TemporaryDirectory() as temp, \
                mock.patch.object(sys, 'path', [str(Path(simwatch.__file__).parents[1] / 'robot_service'),
                                                *sys.path]):
            service = self.service(temp)
            service.watch = FiredWatch()
            service.settings = {'episode_wall_limit_s': 60}
            service.runner = mock.Mock(**{'poll.side_effect': [None] * 6 + [0] * 10})  # stopped by the watchdog
            server = Server([{'id': 'a', 'request': {'method': 'move'}},
                             {'id': 'b', 'request': {'method': 'observe'}}])
            service._serve(Adapter(), server)
            self.assertEqual({key: (status, result['error_type']) for key, (status, result) in server.results.items()},
                             {'a': ('fault', 'simulator_failure'), 'b': ('fault', 'simulator_failure')})
            logged = [json.loads(line) for line in (Path(temp) / 'request_errors.jsonl').read_text().splitlines()]
            self.assertEqual([row['error_type'] for row in logged], ['simulator_failure'] * 2)

    def test_the_watch_takes_the_wall_limit_as_configured(self):
        """The wall-limit message is the robot service's own ("... of 21600 s reached", not 21600.0); a watchdog
        that cannot start leaves the episode unwatched rather than failing it."""
        with tempfile.TemporaryDirectory() as temp:
            service = self.service(temp)
            service.env, service.settings, service.record = env(), {'episode_wall_limit_s': 21600}, {}
            with mock.patch.dict('mibot_rua.submission.STATE', clear=True), \
                    contextlib.redirect_stderr(io.StringIO()) as err:
                service._watch_start(mock.Mock(low_step=0))
                try:
                    watch = service.watch
                    watch.started = watch.clock() - 21600 - simwatch.WALL_GRACE_S
                    self.assertEqual(watch.check(), ('wall_limit', 'episode wall limit of 21600 s reached'))
                finally:
                    watch.stop()
                self.assertIn('[Mibot-RUA] simulator watchdog: {', err.getvalue())
                with mock.patch('mibot_rua.simwatch.SimWatch.start', side_effect=RuntimeError("can't start new thread")):
                    service._watch_start(mock.Mock(low_step=0))
            self.assertIsNone(service.watch)
            self.assertEqual(service.record['sim_watch'], {'error': "RuntimeError: can't start new thread"})
            self.assertIn("can't start new thread", err.getvalue())


LINUX = sys.platform.startswith('linux') and Path('/proc/self/stat').exists()


class EndWithParentTest(unittest.TestCase):
    @unittest.skipUnless(LINUX, 'prctl(PR_SET_PDEATHSIG) is Linux')
    def test_a_child_ends_when_its_parent_is_force_exited(self):
        child = ('import os, signal, sys, time; sys.path.insert(0, sys.argv[1]); '
                 'from mibot_rua.runtime.worker import end_with_parent; '
                 'print(os.getpid(), end_with_parent(signal.SIGTERM, os.getppid()), flush=True); time.sleep(60)')
        parent = ('import os, subprocess, sys; '
                  'c = subprocess.Popen([sys.executable, "-c", sys.argv[2], sys.argv[1]], stdout=subprocess.PIPE, '
                  'text=True); print(c.stdout.readline().strip(), flush=True); os._exit(99)')
        done = subprocess.run([sys.executable, '-c', parent, str(Path(simwatch.__file__).parents[1]), child],
                              capture_output=True, text=True, timeout=60)
        pid, followed = done.stdout.split()
        self.assertEqual((done.returncode, followed), (99, 'True'))
        with self.assertRaises(ProcessLookupError):
            for _ in range(50):
                os.kill(int(pid), 0)
                time.sleep(0.1)

    def test_a_parent_already_gone_is_noticed(self):
        """In a child process (prctl changes the calling process): its parent, a wrapper's evaluator that still runs
        (a live process that is not its parent), and one that has gone."""
        gone = subprocess.Popen([sys.executable, '-c', 'pass'])
        gone.wait()
        child = ('import os, sys; sys.path.insert(0, sys.argv[1]); from mibot_rua.runtime.worker import end_with_parent; '
                 'print(end_with_parent(0, os.getppid()), end_with_parent(0, 1), end_with_parent(0, int(sys.argv[2])))')
        done = subprocess.run([sys.executable, '-c', child, str(Path(simwatch.__file__).parents[1]), str(gone.pid)],
                              capture_output=True, text=True, timeout=60)
        self.assertEqual(done.stdout.split(), ['True', 'True', 'False'], done.stderr)


def started_row(**fields):
    row = {'episode_id': 'ep-20260101T000000-abcdef', 'task': 'stack_bowls', 'robodojo_run_id': 'test-run',
           'eval_seed': 1, 'layout_id': 16, 'official_index': 16, 'run_dir': '', 'event': 'started',
           'official_physx_monitor': True}
    row.update(fields)
    return row


def identity_of(pid, ticks=None):
    """The identity a process `pid` of this machine, boot and pid namespace records for itself."""
    from mibot_rua.submission import process_identity, start_ticks
    return f"{process_identity().rsplit('/', 2)[0]}/{pid}/{ticks or start_ticks(pid)}"


def dead_process():
    """(pid, identity) of a process that has ended."""
    proc = subprocess.Popen([sys.executable, '-c', 'import time; time.sleep(0.5)'])
    identity = identity_of(proc.pid)
    proc.wait()
    return proc.pid, identity


@unittest.skipUnless(LINUX, 'process identity from /proc')
class RecoveryTest(unittest.TestCase):
    def runs(self, temp, rows):
        root = Path(temp)
        (root / 'episodes.jsonl').write_text(''.join(json.dumps(row) + '\n' for row in rows))
        return root

    @staticmethod
    def kit_log(temp, identity, offset_s, text=CORRUPTED, origin_shift_s=0.0):
        """A dead evaluator's own Kit log with one line stamped `offset_s` after the process started (from its
        identity's start ticks), as that process (origin_shift_s 0) or another one wrote it; and the start ISO."""
        start = simwatch.process_start(ticks=identity.rsplit('/', 1)[1])
        stamp = int(start + offset_s)
        ms = f'{int((stamp - start - origin_shift_s) * 1000):,}'
        line = re.sub(r'^\S+Z \[[\d,]+ms\]', time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime(stamp)) + f' [{ms}ms]',
                      text)
        path = Path(temp) / 'logs' / 'Kit' / 'Isaac-Sim' / '5.1' / 'kit_20260101_000000.log'
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text('2026-01-01T00:00:00Z [0ms] [Info] [carb] Logging to file\n' + line)
        return str(path), time.strftime('%Y-%m-%dT%H:%M:%S+00:00', time.gmtime(int(start + 10)))

    def test_an_episode_left_by_a_force_exited_process_is_recorded_once(self):
        """RoboDojo's PhysX watchdog force-exited it: its own Kit log shows the fatal line during the episode."""
        from mibot_rua.submission import recover_unfinished
        pid, started = dead_process()
        with tempfile.TemporaryDirectory() as temp:
            run_dir = Path(temp) / 'stack_bowls' / 'ep-20260101T000000-abcdef'
            run_dir.mkdir(parents=True)
            kit, wall_started = self.kit_log(temp, started, 30)
            root = self.runs(temp, [started_row(evaluator_pid=pid, evaluator_identity=started, run_dir=str(run_dir),
                                                evaluator_kit_log=kit, wall_started=wall_started)])
            with contextlib.redirect_stderr(io.StringIO()) as err:
                self.assertEqual(recover_unfinished(root, 'test-run', 'stack_bowls'), ['ep-20260101T000000-abcdef'])
                self.assertEqual(recover_unfinished(root, 'test-run', 'stack_bowls'), [])  # once
            self.assertIn('recorded it as simulator_failure', err.getvalue())
            rerun = json.loads((root / 'submission_reruns.jsonl').read_text())
            self.assertEqual(set(rerun), {'episode_id', 'task', 'robodojo_run_id', 'eval_seed', 'layout_id',
                                          'official_index', 'error', 'physical_steps', 'restart', 'time', 'check',
                                          'evidence'})
            self.assertEqual((rerun['layout_id'], rerun['restart'], rerun['check']), (16, True, 'next_start'))
            self.assertIn('[Error] [omni.physx.plugin] PhysX error: Scene state is corrupted. Simulation cannot '
                          'continue!', rerun['evidence'])
            self.assertTrue(rerun['error'].startswith('InfrastructureFailure: simulator_failure: the evaluation '
                                                      'process ended during this episode after its simulator logged: '))
            rows = [json.loads(line) for line in (root / 'episodes.jsonl').read_text().splitlines()]
            self.assertEqual([row['event'] for row in rows], ['started', 'finished'])
            self.assertEqual((rows[1]['class'], rows[1]['error']), ('simulator_failure', rerun['error']))
            self.assertEqual(json.loads((run_dir / 'submission_episode.json').read_text())['class'],
                             'simulator_failure')
            self.assertEqual({key: rows[1][key] for key in ('wall_finished', 'physical_steps', 'end_flag', 'success',
                                                              'session_result')},
                             dict.fromkeys(('wall_finished', 'physical_steps', 'end_flag', 'success', 'session_result')))
            self.assertEqual(rows[1]['evidence'], rerun['evidence'])

    def test_without_a_fatal_line_in_the_dead_process_kit_log_it_was_killed(self):
        """An OOM kill or a crash, on any task (RoboDojo's monitor running for it or not): no fatal line in the dead
        process's Kit log during the episode (none at all, one from before the episode, one of another process
        sharing the file, or no log), so infrastructure."""
        from mibot_rua.submission import recover_unfinished
        pid, started = dead_process()
        for case in ('healthy', 'before the episode', 'another process', 'no log'):
            with tempfile.TemporaryDirectory() as temp:
                kit, wall_started = self.kit_log(temp, started, 5 if case == 'before the episode' else 30,
                                                 text=HEALTHY_ERROR if case == 'healthy' else CORRUPTED,
                                                 origin_shift_s=-3600 if case == 'another process' else 0.0)
                root = self.runs(temp, [started_row(evaluator_pid=pid, evaluator_identity=started,
                                                    wall_started=wall_started, official_physx_monitor=True,
                                                    evaluator_kit_log=None if case == 'no log' else kit)])
                with contextlib.redirect_stderr(io.StringIO()):
                    recover_unfinished(root, 'test-run', 'stack_bowls')
                finished = json.loads((root / 'episodes.jsonl').read_text().splitlines()[-1])
                self.assertEqual((finished['class'], finished['evidence']), ('infrastructure', None), case)
                self.assertIn('without a fatal simulator line in its Kit log', finished['error'])

    def test_damaged_lines_and_rows_already_logged(self):
        """A cut line or a non-object line in the shared index is skipped; an episode whose rerun the watchdog logged
        before the process ended gets its finished row only; the session's own result is kept."""
        from mibot_rua.submission import recover_unfinished
        pid, started = dead_process()
        with tempfile.TemporaryDirectory() as temp:
            run_dir = Path(temp) / 'ep-1'
            run_dir.mkdir()
            (run_dir / 'session_result.json').write_text(json.dumps({'class': 'infrastructure',
                                                                    'reason': 'KeyboardInterrupt: SIGTERM'}))
            root = Path(temp)
            (root / 'episodes.jsonl').write_text('null\n[1, 2]\n{"episode_id": "cut", "ev\n' + json.dumps(
                started_row(episode_id='ep-1', evaluator_pid=pid, evaluator_identity=started, run_dir=str(run_dir)))
                + '\n')
            (root / 'submission_reruns.jsonl').write_text(json.dumps({'episode_id': 'ep-1', 'restart': True}) + '\n')
            with contextlib.redirect_stderr(io.StringIO()):
                self.assertEqual(recover_unfinished(root, 'test-run', 'stack_bowls'), ['ep-1'])
            self.assertEqual(len((root / 'submission_reruns.jsonl').read_text().splitlines()), 1)
            finished = json.loads((root / 'episodes.jsonl').read_text().splitlines()[-1])
            self.assertEqual((finished['event'], finished['session_result']['reason']),
                             ('finished', 'KeyboardInterrupt: SIGTERM'))

    def test_a_live_evaluator_in_another_pid_namespace_is_left_alone(self):
        """An evaluation process that runs, and the next process of the run in another pid namespace (a container
        sharing runs/): it cannot look the first one up, so it records nothing."""
        from mibot_rua.submission import process_identity
        if subprocess.run(['unshare', '-Urpf', '--mount-proc', 'true'], capture_output=True).returncode != 0:
            self.skipTest('no user and pid namespaces here')
        live = subprocess.Popen([sys.executable, '-c', 'import os, sys, time; sys.path.insert(0, sys.argv[1]); '
                                 'from mibot_rua.submission import process_identity; print(process_identity(), flush=True); '
                                 'time.sleep(60)', str(Path(simwatch.__file__).parents[1])],
                                stdout=subprocess.PIPE, text=True)
        try:
            identity = live.stdout.readline().strip()
            self.assertEqual(identity.rsplit('/', 2)[0], process_identity().rsplit('/', 2)[0])
            with tempfile.TemporaryDirectory() as temp:
                root = self.runs(temp, [started_row(evaluator_pid=live.pid, evaluator_identity=identity)])
                code = ('import sys; sys.path.insert(0, sys.argv[1]); from mibot_rua.submission import recover_unfinished; '
                        'print(recover_unfinished(sys.argv[2], "test-run", "stack_bowls"))')
                for prefix in ([], ['unshare', '-Urpf', '--mount-proc']):
                    done = subprocess.run(prefix + [sys.executable, '-c', code, str(Path(simwatch.__file__).parents[1]),
                                                    str(root)], capture_output=True, text=True, timeout=60)
                    self.assertEqual(done.stdout.strip(), '[]', (prefix, done.stderr[-500:]))
                self.assertEqual(len((root / 'episodes.jsonl').read_text().splitlines()), 1)
                self.assertFalse((root / 'submission_reruns.jsonl').exists())
        finally:
            live.kill()
            live.wait()

    def test_only_episodes_of_this_run_and_task_whose_process_is_gone(self):
        from mibot_rua.submission import process_identity, recover_unfinished
        pid, started = dead_process()
        self.assertEqual(process_identity().count('/'), 4)
        rows = [started_row(episode_id='live', evaluator_pid=os.getpid(), evaluator_identity=process_identity()),
                started_row(episode_id='other-run', robodojo_run_id='other-run', evaluator_pid=pid,
                            evaluator_identity=started),
                started_row(episode_id='other-task', task='push_T', evaluator_pid=pid, evaluator_identity=started),
                started_row(episode_id='older-code'),  # written before evaluator_pid was recorded
                started_row(episode_id='done', evaluator_pid=pid, evaluator_identity=started),
                {'episode_id': 'done', 'event': 'finished'},
                started_row(episode_id='reused-pid', evaluator_pid=os.getpid(),
                            evaluator_identity=identity_of(os.getpid(), started.rsplit('/', 1)[1])),
                started_row(episode_id='elsewhere', evaluator_pid=pid,
                            evaluator_identity='0-other-boot/other-host/pid:[1]/%d/1' % pid),
                started_row(episode_id='other-namespace', evaluator_pid=pid, evaluator_identity=started.replace(
                    '/pid:[', '/pid:[9')),
                started_row(episode_id='old-format', evaluator_pid=pid, evaluator_identity='boot/%d/1' % pid)]
        with tempfile.TemporaryDirectory() as temp:
            root = self.runs(temp, rows)
            with contextlib.redirect_stderr(io.StringIO()):
                self.assertEqual(recover_unfinished(root, 'test-run', 'stack_bowls'), ['reused-pid'])
                self.assertEqual(recover_unfinished(root, None, 'stack_bowls'), [])
            self.assertEqual(recover_unfinished(Path(temp) / 'missing', 'test-run', 'stack_bowls'), [])


@unittest.skipUnless(HAVE_DEPS and LINUX, 'needs numpy, scipy, pyyaml and Linux')
class ForceExitTest(unittest.TestCase):
    """RoboDojo's PhysX watchdog force-exits the evaluation process (os._exit(99)) on the tasks its monitor watches;
    the OOM killer ends it as abruptly. The session and its worker must end with the process."""

    CHILD = textwrap.dedent("""
        import importlib.util, os, sys, threading, time
        sys.path.insert(0, sys.argv[1])
        from mibot_rua.tests.fake_task_env import FakeTaskEnv
        spec = importlib.util.spec_from_file_location('deploy_child', sys.argv[2] + '/deploy.py')
        deploy = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(deploy)
        task_env = FakeTaskEnv(step_lim=100000)
        task_env.physx_monitor_enabled = True  # one of the tasks RoboDojo's monitor watches

        def watchdog():  # as RoboDojo's: os._exit(99) from another thread, here once the episode is under way
            while task_env.take_action_cnt[0] < int(sys.argv[3]):
                time.sleep(0.05)
            os._exit(99)
        threading.Thread(target=watchdog, daemon=True).start()
        deploy.eval_one_episode(task_env, None)
    """)

    def test_the_session_ends_with_the_evaluation_process_and_the_next_start_records_the_episode(self):
        stamps = []

        def step(i):
            def reply(payload):
                stamps.append(time.time())
                time.sleep(0.2)
                return response(python(f'display(robot.arm("left").move_by(dz_m={0.01 + 0.001 * (i % 13):.3f}))'))
            return reply
        fx = SubmissionFixture([step(i) for i in range(200)])
        try:
            environ = dict(os.environ, **{key: value for key, value in fx.environ.items() if value is not None})
            done = subprocess.run([sys.executable, '-c', self.CHILD, str(Path(simwatch.__file__).parents[1]),
                                   str(fx.policy), '12'], env=environ, capture_output=True, text=True, timeout=120)
            exited = time.time()
            self.assertEqual(done.returncode, 99, done.stdout[-2000:])
            self.assertGreater(len(stamps), 1)  # the episode was under way
            run_dir = fx.episodes()[-1]
            for _ in range(100):  # the session (SIGTERM) and its worker (SIGKILL) end with it
                if not session_tree(run_dir):
                    break
                time.sleep(0.1)
            self.assertEqual(session_tree(run_dir), [])
            gone = time.time()
            time.sleep(1)
            self.assertLessEqual(len([stamp for stamp in stamps if stamp > exited]), 1)  # one in flight at most
            self.assertLess(gone - exited, 5)
            result = json.loads((run_dir / 'session_result.json').read_text())
            self.assertEqual((result['class'], result['reason']), ('infrastructure', 'KeyboardInterrupt: SIGTERM'))
            # The parent-death signal came once per ending evaluator thread; the session acted on the first only.
            self.assertNotIn('another exception occurred', (run_dir / 'runner.log').read_text())
            index = [json.loads(line) for line in (fx.runs / 'episodes.jsonl').read_text().splitlines()]
            self.assertEqual([row['event'] for row in index], ['started'])
            # The next evaluation process of the run records the episode before its own first one.
            from mibot_rua.submission import recover_unfinished
            with contextlib.redirect_stderr(io.StringIO()):
                self.assertEqual(recover_unfinished(fx.runs, 'test-run', 'stack_bowls'), [run_dir.name])
            rerun = json.loads((fx.runs / 'submission_reruns.jsonl').read_text())
            self.assertEqual((rerun['layout_id'], rerun['restart']), (3, True))
            self.assertEqual(json.loads((run_dir / 'submission_episode.json').read_text())['class'],
                             'infrastructure')  # no Kit log here, so no fatal line to show (see RecoveryTest)
        finally:
            fx.close()

    def test_a_normal_episode_records_who_served_it_and_recovers_at_the_first_episode_only(self):
        from mibot_rua.submission import process_identity
        pid, started = dead_process()
        fx = SubmissionFixture([response(call('finish', summary='x', self_assessment='fail')),
                                response(call('finish', summary='x', self_assessment='fail'))])
        try:
            fx.runs.mkdir(parents=True, exist_ok=True)
            orphan = started_row(evaluator_pid=pid, evaluator_identity=started, task='stack_bowls')
            (fx.runs / 'episodes.jsonl').write_text(json.dumps(orphan) + '\n')
            with contextlib.redirect_stderr(io.StringIO()):
                fx.run(env())
                (fx.runs / 'episodes.jsonl').open('a').write(json.dumps(started_row(
                    episode_id='later', evaluator_pid=pid, evaluator_identity=started)) + '\n')
                fx.run(env())  # the same process: no second recovery
            rows = [json.loads(line) for line in (fx.runs / 'episodes.jsonl').read_text().splitlines()]
            self.assertEqual([(row['episode_id'][:5], row['event']) for row in rows],
                             [('ep-20', 'started'), ('ep-20', 'finished'), ('ep-20', 'started'),
                              ('ep-20', 'finished'), ('later', 'started'), ('ep-20', 'started'),
                              ('ep-20', 'finished')])
            mine = [row for row in rows if row.get('evaluator_pid') == os.getpid()]
            self.assertEqual({(row['evaluator_identity'], row['official_physx_monitor']) for row in mine},
                             {(process_identity(), False)})
            reruns = (fx.runs / 'submission_reruns.jsonl').read_text().splitlines()
            self.assertEqual(len(reruns), 1)
            spec = json.loads((fx.episodes()[-1] / 'session_spec.json').read_text())
            self.assertEqual(spec['worker_settings'], {'MIBOT_RUA_END_WITH_PARENT': '1'})
        finally:
            fx.close()


@unittest.skipUnless(HAVE_DEPS and LINUX, 'needs numpy, scipy, pyyaml and Linux')
class RealExitTest(unittest.TestCase):
    """End to end with nothing in the exit path mocked: an evaluation process whose simulator wedges inside a robot
    command (the main thread blocks for good); the watchdog (stall limit 1.5 s here) stops the session and its
    worker, writes the records once, persists the resume manifest and leaves with os._exit(99)."""

    CHILD = textwrap.dedent("""
        import importlib.util, json, os, sys, threading, time
        sys.path.insert(0, sys.argv[1])
        from mibot_rua import simwatch
        simwatch.STALL_S, simwatch.POLL_S = 1.5, 0.05
        from mibot_rua.tests.fake_task_env import FakeTaskEnv
        spec = importlib.util.spec_from_file_location('deploy_child', sys.argv[2] + '/deploy.py')
        deploy = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(deploy)
        task_env = FakeTaskEnv(step_lim=100000)
        original = task_env.take_action

        def take_action(action):
            if task_env.take_action_cnt[0] + 1 == 2:
                task_env.take_action_cnt[0] += 1
                print('WEDGED', flush=True)
                threading.Event().wait()  # never returns
            return original(action)
        task_env.take_action = take_action

        def persist(restart_count=0):
            with open(sys.argv[3], 'a') as stream:
                stream.write(json.dumps({'restart_count': restart_count}) + '\\n')
        task_env.persist_resume_manifest = persist
        deploy.eval_one_episode(task_env, None)
        print('RETURNED TO ROBODOJO', flush=True)
    """)

    def test_the_watchdog_leaves_a_wedged_evaluation_process_with_rc_99(self):
        fx = SubmissionFixture([response(python(MOVE)), response(call('finish', summary='x', self_assessment='fail'))])
        try:
            manifest = fx.root / 'manifest_persisted.jsonl'
            environ = dict(os.environ, **{key: value for key, value in fx.environ.items() if value is not None})
            done = subprocess.run([sys.executable, '-c', self.CHILD, str(Path(simwatch.__file__).parents[1]),
                                   str(fx.policy), str(manifest)], env=environ, stdout=subprocess.PIPE,
                                  stderr=subprocess.STDOUT, text=True, timeout=180)
            self.assertEqual(done.returncode, 99, done.stdout[-3000:])
            self.assertIn('WEDGED', done.stdout)
            self.assertNotIn('RETURNED TO ROBODOJO', done.stdout)
            self.assertIn('stopping the session and leaving the evaluation process', done.stdout)
            run_dir = fx.episodes()[-1]
            for _ in range(50):
                if not session_tree(run_dir):
                    break
                time.sleep(0.1)
            self.assertEqual(session_tree(run_dir), [])
            self.assertEqual([json.loads(line) for line in manifest.read_text().splitlines()], [{'restart_count': 0}])
            index = [json.loads(line) for line in (fx.runs / 'episodes.jsonl').read_text().splitlines()]
            self.assertEqual([(row['event'], row.get('class')) for row in index],
                             [('started', None), ('finished', 'simulator_failure')])
            reruns = [json.loads(line) for line in (fx.runs / 'submission_reruns.jsonl').read_text().splitlines()]
            self.assertEqual([(row['layout_id'], row['check']) for row in reruns], [(3, 'stall')])
            events = [json.loads(line) for line in (run_dir / 'session' / 'events.jsonl').read_text().splitlines()]
            self.assertEqual([event['check'] for event in events if event['event'] == 'simulator_failure'], ['stall'])
            result = json.loads((run_dir / 'session_result.json').read_text())
            self.assertEqual((result['class'], result['session_class']), ('simulator_failure', 'infrastructure'))
        finally:
            fx.close()


class PhysXFatal(Exception):
    pass


PhysXFatal.__name__ = 'PhysXFatalError'  # RoboDojo's class, as mibot_rua/submission.py tells it by name


@unittest.skipUnless(HAVE_DEPS, 'needs numpy, scipy and pyyaml')
class PhysXRerunTest(unittest.TestCase):
    def test_a_physx_fatal_error_is_logged_as_a_rerun(self):
        """RoboDojo restarts the process after a PhysXFatalError (main.py _exit_for_shell_restart, _restart_or_exit)
        and runs the layout again; only a PhysXBrokenError makes it abandon the layout (test_submission)."""
        fx = SubmissionFixture([response(python(MOVE)), response(call('finish', summary='x', self_assessment='fail'))])
        try:
            task_env = env()
            original = task_env.take_action

            def take_action(action):
                if task_env.take_action_cnt[0] >= 2:
                    raise PhysXFatal('PhysX fatal kernel failure detected')
                return original(action)
            task_env.take_action = take_action
            with self.assertRaises(Exception) as caught:
                fx.run(task_env)
            self.assertEqual(type(caught.exception).__name__, 'PhysXFatalError')
            self.assertEqual(fx.record()['class'], 'simulator_failure')
            reruns = [json.loads(line) for line in (fx.runs / 'submission_reruns.jsonl').read_text().splitlines()]
            self.assertEqual([(row['layout_id'], row['restart'], row['error']) for row in reruns],
                             [(3, True, 'PhysXFatalError: PhysX fatal kernel failure detected')])
        finally:
            fx.close()


@unittest.skipUnless(HAVE_DEPS and LINUX, 'needs numpy, scipy, pyyaml and Linux')
class SessionStartThreadTest(unittest.TestCase):
    def test_the_evaluator_pid_is_passed_only_from_the_main_thread(self):
        """The parent-death signal follows the thread that starts the session: from a thread that ends earlier the
        session would be ended with it, so the session is not told to follow its parent then."""
        from mibot_rua.submission import PARENT_ENV, AttachedService
        seen = {}
        for where in ('main', 'thread'):
            with tempfile.TemporaryDirectory() as temp:
                run_dir = Path(temp)
                script = run_dir / 'runner.sh'
                script.write_text('#!/bin/sh\nenv > "$5/runner.env"\n')
                script.chmod(0o755)
                service = AttachedService.__new__(AttachedService)
                service.run_dir, service.env, service.episode_id, service.record = run_dir, env(), 'ep-x', {}
                service.watch, service._runner_lock, service.runner = None, threading.Lock(), None
                service.knowledge = {'root': temp, 'snapshot_id': 's', 'task': 'stack_bowls'}
                service.settings = {'model_settings': {'api_key_env': 'MIBOT_RUA_API_KEY'}, 'max_model_calls': 1,
                                    'model_api_waits_s': [], 'runner_python': str(script)}
                service.environ = {'MIBOT_RUA_API_KEY': 'k', 'MIBOT_RUA_BASE_URL': 'http://127.0.0.1:9'}
                with contextlib.redirect_stderr(io.StringIO()):
                    if where == 'main':
                        service._start_runner()
                    else:
                        starter = threading.Thread(target=service._start_runner)
                        starter.start()
                        starter.join()
                service.runner.wait(timeout=30)
                service._runner_log.close()
                variables = dict(line.split('=', 1) for line in (run_dir / 'runner.env').read_text().splitlines()
                                 if '=' in line)
                seen[where] = variables.get(PARENT_ENV)
        self.assertEqual(seen, {'main': str(os.getpid()), 'thread': None})


class FailureLogTest(unittest.TestCase):
    def test_a_failure_log_is_caught_at_its_first_fatal_line(self):
        """The order of the fixture failure log: the step line, the allocation failure, the kernel failures, the
        corrupted scene, the stopped simulation. The first kernel failure line is the finding."""
        with tempfile.TemporaryDirectory() as temp:
            log = Path(temp) / 'task.log'
            log.write_text('[main] PhysX monitor enabled=False (task=stack_bowls)\n')
            clock, found = Clock(), []
            watch = SimWatch(lambda: (1159, 11590), lambda *args: found.append(args), sources=[source(log)],
                             clock=clock, started_at=RECORDED_START)
            watch.command('c0ffee00 (trajectory)')
            append(log, STEP + ALLOC)
            self.assertIsNone(watch.check())
            append(log, KERNEL)
            self.assertEqual(watch.check()[1], 'simulator log: [Error] [omni.physx.plugin] PhysX error: GPU '
                                               'convexTrimeshMidphase fail to launch kernel!!')


if __name__ == '__main__':
    unittest.main()
