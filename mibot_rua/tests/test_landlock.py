"""Kernel-enforced isolation.

The degrade test runs everywhere; the startup tests (a Linux worker without Landlock in
the kernel runs on the Python guard and says so; with Landlock that cannot be applied it
refuses) on Linux; the enforcement tests only where Landlock is available. They prove
that native code, which the in-process Python guard cannot see, is still stopped by the
kernel, and that CUDA and /etc still work.
"""
import json
import os
from pathlib import Path
import socket
import subprocess
import sys
import tempfile
import textwrap
import unittest

from mibot_rua.runtime import landlock

HARNESS = Path(__file__).resolve().parents[2]

HAVE_LANDLOCK = landlock.abi_version() >= 1

# A standalone child: apply Landlock, then try to get around it with native syscalls (ctypes libc, raw
# sockets, execve) rather than Python file objects, since those are what slip past the audit hook.
SCRIPT = textwrap.dedent('''
    import ctypes, json, os, socket, subprocess, sys
    sys.path.insert(0, sys.argv[1])
    allowed, secret, catbin = sys.argv[2], sys.argv[3], sys.argv[6]
    ok_port, other_port = int(sys.argv[4]), int(sys.argv[5])
    from mibot_rua.runtime import landlock
    status = landlock.apply([allowed], [allowed], executables=[], endpoints=[("127.0.0.1", ok_port)], require=True)
    libc = ctypes.CDLL(None, use_errno=True)
    O_RDONLY, O_WRONLY, O_CREAT = 0, 1, 0o100
    def native_read(path):
        fd = libc.open(path.encode(), O_RDONLY)
        if fd < 0:
            raise PermissionError(os.strerror(ctypes.get_errno()))
        buf = ctypes.create_string_buffer(64)
        n = libc.read(fd, buf, 64); libc.close(fd)
        return buf.raw[:max(n, 0)]
    def native_write(path):
        fd = libc.open(path.encode(), O_WRONLY | O_CREAT, 0o644)
        if fd < 0:
            raise PermissionError(os.strerror(ctypes.get_errno()))
        libc.close(fd)
    def connect(port):
        s = socket.socket(); s.settimeout(2)
        try:
            s.connect(("127.0.0.1", port))
        finally:
            s.close()
    out = {"status": status}
    def attempt(name, fn):
        try:
            fn(); out[name] = "ok"
        except (PermissionError, OSError) as e:
            out[name] = "blocked"
    attempt("native_read_allowed", lambda: native_read(os.path.join(allowed, "note.txt")))
    attempt("native_read_secret", lambda: native_read(secret))
    attempt("native_write_allowed", lambda: native_write(os.path.join(allowed, "w.txt")))
    attempt("native_write_secret_dir", lambda: native_write(os.path.join(os.path.dirname(secret), "x.txt")))
    attempt("py_read_secret", lambda: open(secret).read())
    attempt("proc_parent_environ", lambda: native_read("/proc/%d/environ" % os.getppid()))
    attempt("connect_robot_port", lambda: connect(ok_port))
    attempt("connect_other_port", lambda: connect(other_port))
    attempt("fork_exec_cat", lambda: subprocess.run([catbin, secret], capture_output=True, timeout=5))
    print(json.dumps(out))
''')


class DegradeTest(unittest.TestCase):
    @staticmethod
    def apply_in_child(require):
        # In a child: on Linux apply() restricts the calling process for good, so never in the test runner.
        code = ('import json, sys; sys.path.insert(0, sys.argv[1]); from mibot_rua.runtime import landlock; '
                f'print(json.dumps(landlock.apply(["/tmp"], ["/tmp"], (), (), require={require})))')
        return subprocess.run([sys.executable, '-c', code, str(HARNESS)], capture_output=True, text=True, timeout=60)

    def test_apply_never_raises_off_linux_and_reports_status(self):
        if sys.platform.startswith('linux') and not HAVE_LANDLOCK:
            # A Linux kernel without Landlock: required, it raises; not required, it reports and restricts nothing.
            self.assertIn('SandboxError: the kernel has no Landlock support', self.apply_in_child(True).stderr)
            done = self.apply_in_child(False)
            self.assertEqual(done.returncode, 0, done.stderr)
            status = json.loads(done.stdout.strip().splitlines()[-1])
            self.assertEqual((status['applied'], status['abi'], status['reason']),
                             (False, 0, 'the kernel has no Landlock support'))
            return
        done = self.apply_in_child(True)
        self.assertEqual(done.returncode, 0, done.stderr)
        status = json.loads(done.stdout.strip().splitlines()[-1])
        if sys.platform.startswith('linux'):
            self.assertTrue(status['applied'])
            self.assertGreaterEqual(status['abi'], 1)
        else:
            # On the Mac the kernel cannot enforce anything; the worker still runs on the Python guard.
            self.assertFalse(status['applied'])
            self.assertIn('unavailable', status['reason'])


@unittest.skipUnless(sys.platform.startswith('linux'), 'the startup rules are those of a Linux worker')
class StartupTest(unittest.TestCase):
    """On Linux, a kernel without Landlock runs the worker on the Python guard alone (as the README says); where
    Landlock is there but cannot be applied the worker refuses to start, unless the test-only override is set."""

    CHILD = textwrap.dedent('''
        import json, sys
        sys.path.insert(0, sys.argv[1])
        from mibot_rua.runtime import landlock, worker
        if sys.argv[3] == 'none':
            landlock.abi_version = lambda: 0  # as on a kernel without Landlock (e.g. 5.4)
        elif sys.argv[3] == 'threaded':  # a Landlock kernel, but the worker already runs a second thread
            import threading, time
            landlock.abi_version = lambda: 4
            threading.Thread(target=time.sleep, args=(30,), daemon=True).start()
        else:  # a Landlock kernel on which applying the rules fails
            landlock.abi_version = lambda: 4
            def fail(*args, **kwargs):
                raise OSError('landlock_create_ruleset: simulated failure')
            landlock._restrict = fail
        try:
            worker.serve(json.loads(sys.argv[2]))
            sys.stderr.write('STARTED\\n')
        except landlock.SandboxError as exc:
            sys.stderr.write('REFUSED %s\\n' % exc)
    ''')

    def start(self, kernel='none', **extra):
        with tempfile.TemporaryDirectory() as root:
            workspace = Path(root, 'workspace')
            workspace.mkdir()
            env = {'MIBOT_RUA_WORKSPACE': str(workspace), 'MIBOT_RUA_OUTPUT': root, 'MIBOT_RUA_EPISODE': '{}',
                   'MIBOT_RUA_GUARD': json.dumps({'read': [str(workspace)], 'write': [str(workspace)],
                                           'log': str(Path(root, 'guard.jsonl'))}), **extra}
            done = subprocess.run([sys.executable, '-c', self.CHILD, str(HARNESS), json.dumps(env), kernel],
                                  stdin=subprocess.DEVNULL, capture_output=True, text=True, timeout=120)
            return done.stdout + done.stderr

    @staticmethod
    def sandbox_line(out):
        lines = [line for line in out.splitlines() if line.startswith('sandbox: ')]
        return json.loads(lines[-1][len('sandbox: '):]) if lines else None

    def test_without_landlock_in_the_kernel_the_worker_runs_on_the_python_guard_and_says_so(self):
        out = self.start('none')
        self.assertIn('STARTED', out)
        status = self.sandbox_line(out)
        self.assertEqual((status['applied'], status['abi'], status['reason']),
                         (False, 0, 'the kernel has no Landlock support'))

    def test_with_landlock_that_cannot_be_applied_the_worker_refuses_to_start(self):
        out = self.start('broken')
        self.assertIn('REFUSED landlock could not be applied: landlock_create_ruleset: simulated failure', out)
        self.assertNotIn('STARTED', out)

    def test_with_landlock_a_worker_that_already_has_threads_refuses_to_start(self):
        out = self.start('threaded')
        self.assertIn('REFUSED the worker already has 2 threads', out)
        self.assertNotIn('STARTED', out)

    def test_the_test_only_override_lets_it_start_on_the_python_guard(self):
        out = self.start('broken', MIBOT_RUA_SANDBOX_OPTIONAL='1')
        self.assertIn('STARTED', out)
        self.assertFalse(self.sandbox_line(out)['applied'])


class IsolationSummaryTest(unittest.TestCase):
    """run.json's isolation line follows what the kernel gives; on ABI 4 it is the full-isolation line."""

    def test_the_line_follows_the_landlock_abi(self):
        self.assertEqual(landlock.isolation_summary(4), landlock.isolation_summary(6))
        self.assertEqual(landlock.isolation_summary(4),
                         'python audit hook; Linux Landlock in the worker (files, TCP, exec; not MPTCP, UDP or Unix '
                         'sockets); see worker.stderr "sandbox:"')
        self.assertIn('kernel ABI < 4, so no TCP rules', landlock.isolation_summary(1))
        self.assertTrue(landlock.isolation_summary(0).startswith('python audit hook only: this kernel has no Landlock'))
        self.assertEqual(landlock.isolation_summary(), landlock.isolation_summary(landlock.abi_version()))


@unittest.skipUnless(HAVE_LANDLOCK, 'Landlock is unavailable on this host')
class HardeningTest(unittest.TestCase):
    """Fail-closed guards: single-threaded only, no symlinked write roots."""

    def run_apply(self, body):
        code = ('import sys, json; sys.path.insert(0, sys.argv[1]); from mibot_rua.runtime import landlock\n'
                'try:\n' + textwrap.indent(textwrap.dedent(body), '    ') +
                '\n    print("APPLIED")\nexcept landlock.SandboxError as e:\n    print("REFUSED", e)')
        done = subprocess.run([sys.executable, '-c', code, str(HARNESS)], capture_output=True, text=True, timeout=60)
        self.assertEqual(done.returncode, 0, done.stderr)
        return done.stdout.strip().splitlines()[-1]

    def test_refuses_to_apply_once_a_thread_has_started(self):
        out = self.run_apply('import threading, time\n'
                             'threading.Thread(target=lambda: time.sleep(5), daemon=True).start()\n'
                             'landlock.apply(["/tmp"], ["/tmp"], (), (), require=True)')
        self.assertIn('REFUSED', out)
        self.assertIn('threads', out)

    def test_refuses_a_symlinked_write_root(self):
        with tempfile.TemporaryDirectory() as root:
            real = Path(root, 'real'); real.mkdir()
            link = Path(root, 'link'); link.symlink_to(real)
            out = self.run_apply(f'landlock.apply([{root!r}], [{str(link)!r}], (), (), require=True)')
            self.assertIn('REFUSED', out)
            self.assertIn('symlink', out)

    def test_a_missing_robot_port_does_not_crash_apply(self):
        out = self.run_apply('landlock.apply(["/tmp"], ["/tmp"], (), [("127.0.0.1", None)], require=True)')
        self.assertEqual(out, 'APPLIED')


@unittest.skipUnless(HAVE_LANDLOCK, 'Landlock is unavailable on this host')
class EnforcementTest(unittest.TestCase):
    def test_native_file_network_and_exec_are_blocked_by_the_kernel(self):
        import shutil
        catbin = shutil.which('cat') or '/bin/cat'
        with tempfile.TemporaryDirectory() as allowed, tempfile.TemporaryDirectory() as other:
            Path(allowed, 'note.txt').write_text('fine')
            secret = Path(other, 'result.json')
            secret.write_text(json.dumps({'benchmark_success': True}))
            robot, elsewhere = socket.socket(), socket.socket()
            for server in (robot, elsewhere):
                server.bind(('127.0.0.1', 0))
                server.listen()
            env = dict(os.environ, PYTHONPATH=str(HARNESS))
            try:
                done = subprocess.run(
                    [sys.executable, '-c', SCRIPT, str(HARNESS), allowed, str(secret),
                     str(robot.getsockname()[1]), str(elsewhere.getsockname()[1]), catbin],
                    capture_output=True, text=True, env=env, timeout=60, start_new_session=True)
            finally:
                robot.close()
                elsewhere.close()
            self.assertEqual(done.returncode, 0, done.stderr)
            out = json.loads(done.stdout.strip().splitlines()[-1])
            self.assertTrue(out['status']['applied'] and out['status']['fs'] and out['status']['net'], out['status'])
            self.assertEqual({k: v for k, v in out.items() if k != 'status'}, {
                'native_read_allowed': 'ok', 'native_read_secret': 'blocked',
                'native_write_allowed': 'ok', 'native_write_secret_dir': 'blocked',
                'py_read_secret': 'blocked', 'proc_parent_environ': 'blocked',
                'connect_robot_port': 'ok', 'connect_other_port': 'blocked',
                'fork_exec_cat': 'blocked'})

    def test_only_the_listed_etc_entries_are_readable(self):
        code = textwrap.dedent('''
            import sys; sys.path.insert(0, sys.argv[1])
            from mibot_rua.runtime import guard, landlock
            landlock.apply(['/tmp'] + list(guard.system_read_roots()), ['/tmp'], (), (), require=True)
            for path in ('/etc/hosts', '/etc/ld.so.cache', '/etc/hostname', '/etc/fstab'):
                try:
                    open(path, 'rb').read(1); print(path, 'ok')
                except PermissionError:
                    print(path, 'blocked')
                except FileNotFoundError:
                    print(path, 'missing')
        ''')
        done = subprocess.run([sys.executable, '-c', code, str(HARNESS)], capture_output=True, text=True, timeout=60)
        self.assertEqual(done.returncode, 0, done.stderr)
        seen = dict(line.split() for line in done.stdout.split('\n') if line.strip())
        self.assertEqual(seen['/etc/hosts'], 'ok')
        self.assertEqual(seen['/etc/ld.so.cache'], 'ok')
        self.assertIn(seen['/etc/hostname'], ('blocked', 'missing'))
        self.assertIn(seen['/etc/fstab'], ('blocked', 'missing'))
        self.assertIn('blocked', (seen['/etc/hostname'], seen['/etc/fstab']))

    def test_cuda_still_initialises_inside_the_sandbox(self):
        # The CUDA driver writes /proc/self/task/<tid>/comm and fails (error 304) if that is refused.
        probe = 'import torch; print(torch.cuda.is_available())'
        try:
            plain = subprocess.run([sys.executable, '-c', probe], capture_output=True, text=True, timeout=120)
        except subprocess.TimeoutExpired:
            self.skipTest('torch did not start')
        if plain.returncode != 0 or plain.stdout.strip().splitlines()[-1:] != ['True']:
            self.skipTest('no CUDA device visible to torch on this host')
        code = ('import sys; sys.path.insert(0, sys.argv[1]); from mibot_rua.runtime import guard, landlock; '
                'landlock.apply(["/tmp"] + list(guard.system_read_roots()), ["/tmp"], (), (), require=True); ' + probe)
        done = subprocess.run([sys.executable, '-c', code, str(HARNESS)], capture_output=True, text=True, timeout=120)
        self.assertEqual(done.stdout.strip().splitlines()[-1:], ['True'], done.stderr[-2000:])


# Applies the sandbox exactly as worker.serve() would from an episode's settings, with the Python guard left out,
# then opens files with plain open(): whatever is refused here is refused by the kernel alone.
EPISODE_CHILD = textwrap.dedent('''
    import json, sys
    sys.path.insert(0, sys.argv[1])
    from mibot_rua.runtime import guard, landlock
    settings, targets = json.loads(sys.argv[2]), json.loads(sys.argv[3])
    config, knowledge = settings['MIBOT_RUA_GUARD'], settings.get('MIBOT_RUA_KNOWLEDGE') or {}
    helpers = [knowledge['root']] if knowledge.get('writable') else []
    open(config['log'], 'a').close()
    landlock.apply(list(config['read']) + list(guard.system_read_roots()), list(config['write']) + helpers,
                   config.get('executables', ()), (), write_files=[config['log']], require=True)
    out = {}
    for name, path in targets.items():
        try:
            open(path, 'rb').read(1)
            out[name] = 'ok'
        except PermissionError:
            out[name] = 'blocked'
    print(json.dumps(out))
''')


@unittest.skipUnless(HAVE_LANDLOCK, 'Landlock is unavailable on this host')
class EpisodeRootsTest(unittest.TestCase):
    """The run directory's developer-only files stay unreadable to the kernel-sandboxed worker."""

    def test_the_run_dirs_results_are_refused_by_the_kernel(self):
        from unittest import mock
        from mibot_rua import episode as episode_module
        from mibot_rua.tests.evaluation_records import record_official_evaluation
        for split, seed, layout in (('development', 0, 1), ('evaluation', 1, 27)):
            with tempfile.TemporaryDirectory() as temp:
                record_official_evaluation(temp, 'pour_balls_into_vase', 'x')
                spec = {'run_id': f'r{seed}', 'campaign': 'c', 'runs_root': temp, 'task': 'pour_balls_into_vase',
                        'seed': seed, 'layout_id': layout, 'split': split, 'snapshot': 'x',
                        'knowledge_dir': str(Path(temp) / 'knowledge') if split == 'development' else None}
                knowledge = {'root': str(Path(temp) / 'knowledge'), 'writable': split == 'development',
                             'snapshot_id': 'x'}
                Path(knowledge['root']).mkdir()
                captured = {}
                original = episode_module.child_environment

                def capture(workspace, settings):
                    captured.update(settings)
                    return original(workspace, settings)
                with mock.patch.object(episode_module, 'child_environment', capture):
                    episode = episode_module.Episode(spec, dict(episode_module.DEFAULTS), knowledge=knowledge)
                    episode._worker_factory(None, None)
                run_dir = episode.run_dir
                (run_dir / 'attempt_result.json').write_text('{"score": 0.4, "benchmark_success": false}')
                (run_dir / 'result.json').write_text('{"benchmark_success": false}')
                (run_dir / 'workspace' / 'notes.txt').write_text('mine')
                targets = {'attempt_result': str(run_dir / 'attempt_result.json'),
                           'result': str(run_dir / 'result.json'),
                           'workspace': str(run_dir / 'workspace' / 'notes.txt')}
                settings = {key: captured[key] for key in ('MIBOT_RUA_GUARD', 'MIBOT_RUA_KNOWLEDGE') if key in captured}
                done = subprocess.run([sys.executable, '-c', EPISODE_CHILD, str(HARNESS), json.dumps(settings),
                                       json.dumps(targets)], capture_output=True, text=True, timeout=60)
                self.assertEqual(done.returncode, 0, done.stderr[-2000:])
                self.assertEqual(json.loads(done.stdout.strip().splitlines()[-1]),
                                 {'attempt_result': 'blocked', 'result': 'blocked', 'workspace': 'ok'}, split)


if __name__ == '__main__':
    unittest.main()
