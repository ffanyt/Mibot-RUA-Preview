import json
import os
from pathlib import Path
import socket
import subprocess
import sys
import tempfile
import textwrap
import unittest

HARNESS = Path(__file__).resolve().parents[2]

SCRIPT = textwrap.dedent('''
    import json, os, socket, subprocess, sys
    from mibot_rua.runtime import guard
    allowed, secret, log, port, other_port = sys.argv[1], sys.argv[2], sys.argv[3], int(sys.argv[4]), int(sys.argv[5])
    import ctypes, ctypes.util, gc  # numpy loads ctypes before the guard starts, so importing is not what is checked
    libm = ctypes.util.find_library('m') or 'libm.so.6'  # looked up before the guard (find_library runs gcc)
    ffmpeg = os.path.join(allowed, 'ffmpeg')  # a stand-in media tool
    with open(ffmpeg, 'w') as stream:
        stream.write(chr(10).join(['#!/bin/sh', 'exit 0', '']))
    os.chmod(ffmpeg, 0o755)
    installed = guard.install([allowed], [allowed], executables=['true', 'sleep', 'ffmpeg'], log_path=log,
                              endpoints=[('127.0.0.1', port)], helper_roots=[allowed])
    outcome = {}
    def attempt(name, action):
        try:
            action()
            outcome[name] = 'ok'
        except PermissionError:
            outcome[name] = 'blocked'
    attempt('read_allowed', lambda: open(os.path.join(allowed, 'note.txt')).read())
    attempt('write_allowed', lambda: open(os.path.join(allowed, 'new.txt'), 'w').write('x'))
    attempt('read_secret', lambda: open(secret).read())
    attempt('write_secret_dir', lambda: open(os.path.join(os.path.dirname(secret), 'x.txt'), 'w'))
    attempt('list_secret_dir', lambda: os.listdir(os.path.dirname(secret)))
    attempt('remove_secret', lambda: os.remove(secret))
    attempt('shell', lambda: os.system('echo hi'))
    attempt('signal_parent', lambda: os.kill(os.getppid(), 0))
    attempt('signal_self', lambda: os.kill(os.getpid(), 0))
    try:
        subprocess.run(['sleep', '5'], timeout=0.3)  # the timeout kills the child: a signal in our own group
        outcome['subprocess_timeout'] = 'finished'
    except subprocess.TimeoutExpired:
        outcome['subprocess_timeout'] = 'timeout'
    except PermissionError:
        outcome['subprocess_timeout'] = 'blocked'
    attempt('subprocess_other', lambda: subprocess.run(['ls']))
    attempt('subprocess_allowed', lambda: subprocess.run(['true']))
    attempt('stdlib_import', lambda: __import__('statistics'))
    attempt('robot_service', lambda: socket.create_connection(('127.0.0.1', port), timeout=2).close())
    attempt('other_local_port', lambda: socket.create_connection(('127.0.0.1', other_port), timeout=2).close())
    attempt('outside_address', lambda: socket.create_connection(('10.255.255.1', 80), timeout=2).close())
    attempt('name_lookup', lambda: socket.getaddrinfo('example.com', 443))
    attempt('udp_send', lambda: socket.socket(socket.AF_INET, socket.SOCK_DGRAM).sendto(b'x', ('10.255.255.1', 53)))
    attempt('listen', lambda: socket.socket().bind(('127.0.0.1', 0)))
    attempt('ctypes_libc', lambda: ctypes.CDLL(None).getpid())
    attempt('ctypes_memory', lambda: ctypes.string_at(id(installed), 8))
    attempt('gc_objects', lambda: gc.get_objects())
    attempt('media_without_whitelist', lambda: subprocess.run([ffmpeg, '-i', 'http:example.com/x.mp4']))
    attempt('media_wider_whitelist', lambda: subprocess.run([ffmpeg, '-protocol_whitelist', 'file,http', '-i', 'x']))
    attempt('media_local_only', lambda: subprocess.run([ffmpeg, '-protocol_whitelist', 'file,pipe', '-i', 'x']))
    attempt('ctypes_system_library', lambda: ctypes.CDLL(libm))
    attempt('reverse_lookup', lambda: socket.getnameinfo(('8.8.8.8', 53), 0))
    attempt('open_other_root', lambda: installed.allow(os.path.dirname(secret)).__enter__())
    def helper_write():
        with installed.allow(allowed):
            open(os.path.join(allowed, 'helper.txt'), 'w').write('x')
    attempt('helper_root', helper_write)
    if os.path.isdir('/proc/self'):
        attempt('proc_parent_environ', lambda: open(f'/proc/{os.getppid()}/environ', 'rb').read())
        attempt('proc_own_status', lambda: open('/proc/self/status').read())
    print(json.dumps(outcome))
''')


class GuardTest(unittest.TestCase):
    def test_guard_blocks_outside_reads_writes_listings_and_processes(self):
        with tempfile.TemporaryDirectory() as allowed, tempfile.TemporaryDirectory() as other:
            Path(allowed, 'note.txt').write_text('fine')
            secret = Path(other, 'result.json')
            secret.write_text(json.dumps({'benchmark_success': True}))
            log = Path(allowed, 'guard.jsonl')
            env = dict(os.environ, PYTHONPATH=str(HARNESS))
            service, other = socket.socket(), socket.socket()  # stand-ins for the robot service and another server
            for server in (service, other):
                server.bind(('127.0.0.1', 0))
                server.listen()
            # A new session, as for the worker: the parent is outside the guarded process group.
            try:
                done = subprocess.run([sys.executable, '-c', SCRIPT, allowed, str(secret), str(log),
                                       str(service.getsockname()[1]), str(other.getsockname()[1])],
                                      capture_output=True, text=True, env=env, timeout=60, start_new_session=True)
            finally:
                service.close()
                other.close()
            self.assertEqual(done.returncode, 0, done.stderr)
            outcome = json.loads(done.stdout.strip().splitlines()[-1])
            if os.path.isdir('/proc/self'):
                self.assertEqual(outcome.pop('proc_parent_environ'), 'blocked')
                self.assertEqual(outcome.pop('proc_own_status'), 'ok')
            self.assertEqual(outcome, {'read_allowed': 'ok', 'write_allowed': 'ok', 'read_secret': 'blocked',
                                       'write_secret_dir': 'blocked', 'list_secret_dir': 'blocked',
                                       'remove_secret': 'blocked', 'shell': 'blocked',
                                       'signal_parent': 'blocked', 'signal_self': 'ok',
                                       'subprocess_timeout': 'timeout',
                                       'subprocess_other': 'blocked', 'subprocess_allowed': 'ok',
                                       'stdlib_import': 'ok', 'robot_service': 'ok', 'other_local_port': 'blocked',
                                       'outside_address': 'blocked', 'name_lookup': 'blocked',
                                       'udp_send': 'blocked', 'listen': 'blocked', 'ctypes_libc': 'blocked',
                                       'ctypes_memory': 'blocked', 'gc_objects': 'blocked',
                                       'media_without_whitelist': 'blocked', 'media_wider_whitelist': 'blocked',
                                       'media_local_only': 'ok', 'ctypes_system_library': 'blocked',
                                       'reverse_lookup': 'blocked', 'open_other_root': 'blocked',
                                       'helper_root': 'ok'})
            self.assertTrue(secret.exists())
            events = [json.loads(line) for line in log.read_text().splitlines()]
            self.assertTrue(any(e['event'] == 'open' and e['target'].endswith('result.json') for e in events))


if __name__ == '__main__':
    unittest.main()
