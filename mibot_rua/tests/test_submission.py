"""The Mibot-RUA submission path (mibot_rua/submission.py, submission/): deploy.py's eval_one_episode driven with a stand-in
for RoboDojo's EvalEnv and a scripted model behind a local gateway (never a real API), the call cap, failure
classes, the refused budget modes, and the runtime and knowledge artifacts. Needs numpy, scipy and pyyaml (the
RoboDojo environment has them)."""
from __future__ import annotations

import ast
import contextlib
import gzip
import io
import hashlib
import importlib.util
import json
import os
from pathlib import Path
import shutil
import stat
import subprocess
import sys
import tempfile
import textwrap
import unittest
from unittest import mock
import urllib.parse

from mibot_rua.tests.fake_gateway import FakeGateway
from mibot_rua.tests.scripted_model import ScriptedModel, call, outputs_for, python, response

try:
    import numpy  # noqa: F401
    import scipy  # noqa: F401
    import yaml
    HAVE_DEPS = True
except ImportError:
    HAVE_DEPS = False

HARNESS = Path(__file__).resolve().parents[2]
TEMPLATE = HARNESS / 'submission' / 'Mibot_RUA'
SECRET = 'sk-submission-test-secret-0000'
MOVE = 'display(robot.arm("left").move_by(dz_m=0.02))'
# Development-only modules: an evaluation must never load them (they are not in the runtime export either).
DEVELOPMENT_MODULES = ('mibot_rua.manager', 'mibot_rua.history', 'mibot_rua.knowledge.sessions', 'mibot_rua.replay',
                       'mibot_rua.probe', 'mibot_rua.holdout', 'mibot_rua.run', 'mibot_rua.smoke', 'mibot_rua.report',
                       'task_catalog', 'render_video', 'simulator',
                       'mibot_rua.knowledge.general', 'mibot_rua.general_campaign')


def harness_imports(root):
    """[(module, file, top_level)] of every harness import (mibot_rua.* and robot_service's flat modules) in the .py files
    under root that root does not hold."""
    flat = {path.stem for path in (HARNESS / 'robot_service').glob('*.py')}
    missing = []
    for path in sorted(Path(root).rglob('*.py')):
        tree = ast.parse(path.read_text())
        top = {id(node) for node in tree.body}
        for node in ast.walk(tree):
            names = []
            if isinstance(node, ast.Import):
                names = [alias.name for alias in node.names]
            elif isinstance(node, ast.ImportFrom) and node.level == 0 and node.module:
                names = [node.module] + [f'{node.module}.{alias.name}' for alias in node.names
                                         if node.module.split('.')[0] == 'mibot_rua']
            for name in names:
                if name.split('.')[0] == 'mibot_rua':
                    relative = Path(*name.split('.'))
                    exists = (Path(root) / relative).with_suffix('.py').is_file() or \
                        (Path(root) / relative / '__init__.py').is_file()
                    is_module = (HARNESS / relative).with_suffix('.py').is_file() or (HARNESS / relative).is_dir()
                    if is_module and not exists:
                        missing.append((name, str(path.relative_to(root)), id(node) in top))
                elif name in flat and not (Path(root) / 'robot_service' / f'{name}.py').is_file():
                    missing.append((name, str(path.relative_to(root)), id(node) in top))
    return missing


def unlock(root):
    for path in [Path(root), *Path(root).rglob('*')]:
        if not path.is_symlink() and path.exists():
            path.chmod(0o755 if path.is_dir() else 0o644)


def tree_digest(root):
    return {str(p.relative_to(root)): hashlib.sha256(p.read_bytes()).hexdigest()
            for p in sorted(Path(root).rglob('*')) if p.is_file()}


def make_snapshot(root, task='stack_bowls'):
    """A full release snapshot of `task`, made by the knowledge store as a campaign's release makes one."""
    from mibot_rua.knowledge.store import Knowledge
    store = Knowledge(Path(root) / 'live', {'run_id': 'r1', 'task': task}, writable=True)
    store.init_brief(task, 'Stack the bowls.')
    store.save_video_analysis('# Analysis\nThe demonstration stacks the small bowl last.', 'video')
    manifest = store.snapshot(full=True, label='release')
    return Path(root) / 'live' / 'snapshots' / manifest['id'], manifest


def record_bytes(path):
    """A record file's bytes, decompressed when it is gzip (the actuator log)."""
    data = Path(path).read_bytes()
    return gzip.decompress(data) if Path(path).suffix == '.gz' else data


def load_deploy(policy_dir, name):
    spec = importlib.util.spec_from_file_location(name, Path(policy_dir) / 'deploy.py')
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


@unittest.skipUnless(HAVE_DEPS, 'needs numpy, scipy and pyyaml')
class SubmissionFixture:
    count = 0

    def __init__(self, steps, deploy=None, task='stack_bowls', knowledge=True, environ=None):
        from mibot_rua import submission
        submission.STATE.clear()  # one evaluation process per test
        self.temp = tempfile.TemporaryDirectory()
        self.root = Path(self.temp.name)
        self.policy = self.root / 'XPolicyLab' / 'policy' / 'Mibot_RUA'
        shutil.copytree(TEMPLATE, self.policy)
        config = yaml.safe_load((self.policy / 'deploy.yml').read_text())
        config['model_api_waits_s'] = []
        config['model_settings']['api_retries'] = 0
        config.update(deploy or {})
        (self.policy / 'deploy.yml').write_text(yaml.safe_dump(config))
        self.model = ScriptedModel(steps)
        self.gateway = FakeGateway(self.model).__enter__()
        self.knowledge = self.root / 'knowledge'
        if knowledge:
            from mibot_rua.tasks import STANDARD_VARIANT
            standard = STANDARD_VARIANT.get(task, task)
            snapshot, self.manifest = make_snapshot(self.root / 'source', standard)
            shutil.copytree(snapshot, self.knowledge / standard)
            self.pin = {'snapshot_id': self.manifest['id']}
            self.pin_knowledge({'ckpt_name': 'fixture', 'tasks': {standard: self.pin}})
        self.environ = {'MIBOT_RUA_HARNESS': str(HARNESS), 'MIBOT_RUA_BASE_URL': self.gateway.base_url,
                        'MIBOT_RUA_API_KEY': SECRET, 'MIBOT_RUA_KNOWLEDGE_DIR': str(self.knowledge),
                        'ROBODOJO_RUN_ID': 'test-run', **(environ or {})}
        SubmissionFixture.count += 1
        self.deploy = load_deploy(self.policy, f'mibot_rua_deploy_{SubmissionFixture.count}')
        self.runs = self.policy / 'runs'
        self.stops = []

    def pin_knowledge(self, knowledge):
        (self.policy / 'release.json').write_text(json.dumps({'schema': 'mibot_rua_release/1', 'knowledge': knowledge}))

    def run(self, env, remove=()):
        """deploy.eval_one_episode; an infrastructure failure is raised here instead of leaving the process
        (stop_process, recorded in self.stops)."""
        environ = {key: value for key, value in self.environ.items() if value is not None}
        with mock.patch.dict(os.environ, environ), mock.patch('mibot_rua.submission.stop_process') as stops:
            for key in remove:
                os.environ.pop(key, None)
            try:
                return self.deploy.eval_one_episode(env, None)
            finally:
                self.stops.extend(call.args[1] for call in stops.call_args_list)

    def episodes(self):
        return sorted(p for p in (self.runs / 'stack_bowls').glob('ep-*')) if (self.runs / 'stack_bowls').is_dir() else []

    def record(self, index=-1):
        return json.loads((self.episodes()[index] / 'submission_episode.json').read_text())

    def close(self):
        self.gateway.__exit__(None, None, None)
        unlock(self.root)
        self.temp.cleanup()


def env(**kwargs):
    from mibot_rua.tests.fake_task_env import FakeTaskEnv
    return FakeTaskEnv(**kwargs)


@unittest.skipUnless(HAVE_DEPS, 'needs numpy, scipy and pyyaml')
class EpisodeTest(unittest.TestCase):
    def test_a_kernel_without_landlock_is_named_on_the_evaluator_console(self):
        # The evaluation process says so; run.json (written by the session subprocess from the same kernel) carries
        # landlock.isolation_summary() (IsolationSummaryTest), and the worker degrades (test_landlock.StartupTest).
        fx = SubmissionFixture([response(call('finish', summary='Done.', self_assessment='fail'))])
        try:
            err = io.StringIO()
            with mock.patch('mibot_rua.runtime.landlock.abi_version', return_value=0), contextlib.redirect_stderr(err):
                self.assertIsNone(fx.run(env()))
            self.assertIn("[Mibot-RUA] this kernel has no Landlock: the agent's Python worker runs on the Python "
                          'audit hook alone', err.getvalue())
            quiet = SubmissionFixture([response(call('finish', summary='Done.', self_assessment='fail'))])
            try:
                err = io.StringIO()
                with mock.patch('mibot_rua.runtime.landlock.abi_version', return_value=4), contextlib.redirect_stderr(err):
                    quiet.run(env())
                self.assertNotIn('no Landlock', err.getvalue())
            finally:
                quiet.close()
        finally:
            fx.close()

    def test_an_early_finish_is_closed_as_a_failure_and_returns(self):
        fx = SubmissionFixture([response(python(MOVE)), response(call('finish', summary='Moved.', self_assessment='fail'))])
        try:
            task_env = env()
            before = tree_digest(fx.knowledge)
            self.assertIsNone(fx.run(task_env))
            # RoboDojo presets success; the end check ran before returning, so the unfinished episode is a failure.
            self.assertEqual((task_env.end_flag, task_env.success), ([True], [False]))
            self.assertFalse(task_env.end_checks[-1]['success_before'])
            transitions = (fx.episodes()[-1] / 'recording' / 'transitions.jsonl').read_text().splitlines()
            self.assertEqual(task_env.take_action_cnt, [len(transitions)])  # one official step per recorded step
            self.assertGreater(len(transitions), 0)
            self.assertEqual(task_env.step_lim_writes, [])
            self.assertEqual(len(fx.model.payloads), 2)
            instructions = fx.model.payloads[0]['instructions']
            self.assertIn('task stack_bowls, evaluation, physical step budget 200', instructions)
            # The knowledge snapshot's text, with its video analysis read from the verified snapshot folder.
            self.assertIn(str(fx.knowledge.resolve() / 'stack_bowls' / 'video' / 'stack_bowls' / 'analysis.md'),
                          instructions)
            self.assertNotIn('layout 3', instructions)
            self.assertNotIn('seed 1', instructions)
            self.assertNotIn('Official description', instructions)  # the fake environment has no detailed text
            record = fx.record()
            self.assertEqual((record['class'], record['layout_id'], record['eval_seed']), ('completed', 3, 1))
            self.assertEqual((record['max_model_calls'], record['step_lim'], record['physical_steps']),
                             (300, 200, len(transitions)))
            self.assertEqual(record['knowledge_snapshot'], fx.manifest['id'])
            self.assertEqual(record['session_result']['model_calls'], 2)
            run_dir = fx.episodes()[-1]
            self.assertEqual(stat.S_IMODE((run_dir / 'connection.json').stat().st_mode), 0o600)
            from mibot_rua.runtime import landlock
            self.assertEqual(json.loads((run_dir / 'run.json').read_text())['isolation'], landlock.isolation_summary())
            # The folder name holds no seed, layout or episode number: a timestamp and a random suffix.
            self.assertRegex(run_dir.name, r'^ep-\d{8}T\d{6}-[0-9a-f]{6}$')
            index = [json.loads(line) for line in (fx.runs / 'episodes.jsonl').read_text().splitlines()]
            self.assertEqual([row['event'] for row in index], ['started', 'finished'])
            # The robot manager is left as it was found, and the knowledge is unchanged.
            self.assertIs(task_env.robot_manager.control_robot.__func__, type(task_env.robot_manager).control_robot)
            self.assertEqual(tree_digest(fx.knowledge), before)
            # Neither the key nor the endpoint is written anywhere (the records keep the endpoint's sha256).
            scanned = 0
            for path in [*fx.runs.rglob('*'), *fx.policy.glob('*')]:
                if path.is_file():
                    data = record_bytes(path)
                    scanned += path.suffix == '.gz'
                    self.assertNotIn(SECRET.encode(), data, str(path))
                    self.assertNotIn(fx.gateway.base_url.encode(), data, str(path))
            self.assertGreater(scanned, 0)  # the actuator log is compressed
        finally:
            fx.close()

    def test_the_detailed_instruction_reaches_the_actor_from_the_observation(self):
        details = '## Description\n\nStack the bowls.\n\n## Scoring\n\n- 100: Stacked.'
        fx = SubmissionFixture([response(call('finish', summary='Stopped.', self_assessment='fail'))])
        try:
            fx.run(env(detailed_instruction=details))
            instructions = fx.model.payloads[0]['instructions']
            self.assertIn('- Instruction: "Stack the bowls."\n- Official description and scoring:\n  ## Description\n'
                          '  Stack the bowls.\n  ## Scoring\n  - 100: Stacked.\n', instructions)
            self.assertEqual(json.loads((fx.episodes()[-1] / 'run.json').read_text())['task_details'], details)
        finally:
            fx.close()

    def test_success_at_the_goal_is_kept(self):
        fx = SubmissionFixture([response(python(MOVE)), response(call('finish', summary='Done.', self_assessment='pass'))])
        try:
            task_env = env()
            start = task_env.left_height()
            task_env.goal = lambda e: e.left_height() > start + 0.015
            fx.run(task_env)
            self.assertEqual((task_env.end_flag, task_env.success), ([True], [True]))
            self.assertEqual(fx.record()['class'], 'completed')
        finally:
            fx.close()

    def test_the_call_cap_from_deploy_yml_ends_the_episode_as_it_stands(self):
        steps = [response(python(MOVE)) for _ in range(4)] + [response(call('finish', summary='x', self_assessment='fail'))]
        fx = SubmissionFixture(steps, deploy={'max_model_calls': 2})
        try:
            task_env = env()
            fx.run(task_env)  # returns normally: a capability end, scored as it stands
            self.assertEqual(len(fx.model.payloads), 2)
            self.assertEqual((task_env.end_flag, task_env.success), ([True], [False]))
            record = fx.record()
            moves = [json.loads(line) for line in (fx.episodes()[-1] / 'recording' / 'commands.jsonl').read_text()
                     .splitlines()]
            self.assertEqual(len(moves), 2)  # the third move was never requested
            self.assertEqual(task_env.take_action_cnt[0], record['physical_steps'])
            self.assertEqual((record['class'], record['max_model_calls']), ('capability_end', 2))
            self.assertEqual(record['session_result']['reason'], 'model call cap reached')
            run = json.loads((fx.episodes()[-1] / 'run.json').read_text())
            self.assertEqual((run['max_model_calls'], run['error']['reason']), (2, 'call_limit'))
            # Nothing about the cap reached the model before it.
            self.assertFalse(any('call' in text.lower() and 'limit' in text.lower()
                                 for payload in fx.model.payloads for item in payload['input']
                                 if isinstance(item.get('content'), list)
                                 for text in [part.get('text', '') for part in item['content']]))
        finally:
            fx.close()

    def test_the_default_cap_is_300(self):
        from mibot_rua.submission import load_settings
        config = yaml.safe_load((TEMPLATE / 'deploy.yml').read_text())
        self.assertEqual(load_settings(config, TEMPLATE, {})['max_model_calls'], 300)
        self.assertEqual(load_settings({**config, 'max_model_calls': None}, TEMPLATE, {})['max_model_calls'], 300)
        from mibot_rua.submission import InfrastructureFailure
        for bad in (0, -1, 2.5, True, 'many'):
            with self.assertRaises(InfrastructureFailure):
                load_settings({**config, 'max_model_calls': bad}, TEMPLATE, {})

    def test_an_infrastructure_failure_stops_the_process_and_is_logged(self):
        from mibot_rua.submission import InfrastructureFailure
        quota = (403, {'error': {'code': 'insufficient_quota', 'message': 'quota exhausted'}})
        fx = SubmissionFixture([quota])
        try:
            task_env = env()
            with self.assertRaises(InfrastructureFailure) as caught:
                try:
                    fx.run(task_env)
                except Exception:  # what RoboDojo's main loop catches (and then skips the layout)
                    self.fail('an infrastructure failure must not be an Exception')
            self.assertNotIsInstance(caught.exception, Exception)
            self.assertIn('quota', str(caught.exception))
            self.assertEqual([stop.restart for stop in fx.stops], [True])  # rc 99: quota errors can be transient
            self.assertEqual(task_env.end_flag, [False])  # not scored: the layout runs again after a restart
            reruns = [json.loads(line) for line in (fx.runs / 'submission_reruns.jsonl').read_text().splitlines()]
            self.assertEqual((len(reruns), reruns[0]['layout_id']), (1, 3))
            self.assertEqual(fx.record()['class'], 'infrastructure')
        finally:
            fx.close()

    def test_an_endpoint_quoted_in_an_error_is_kept_out_of_the_records(self):
        from mibot_rua.submission import InfrastructureFailure
        fx = None
        def refused(payload):  # noqa: E306
            netloc = urllib.parse.urlsplit(fx.gateway.base_url).netloc
            return 403, {'error': {'code': 'insufficient_quota',
                                   'message': f'quota exhausted at {fx.gateway.base_url} (gateway {netloc})'}}
        fx = SubmissionFixture([refused])
        try:
            with self.assertRaises(InfrastructureFailure) as caught:
                fx.run(env())
            netloc = urllib.parse.urlsplit(fx.gateway.base_url).netloc
            self.assertIn('quota', str(caught.exception))
            self.assertIn('[model endpoint]', (fx.episodes()[-1] / 'session' / 'events.jsonl').read_text())
            for path in fx.runs.rglob('*'):
                if path.is_file():
                    self.assertNotIn(netloc.encode(), record_bytes(path), str(path))
        finally:
            fx.close()

    def test_a_session_error_quoting_the_endpoint_is_scrubbed_everywhere(self):
        """Incomplete replies whose reason quotes the endpoint end the session (after one automatic resume): the
        session state, run.json, session_result.json, the events and the raised failure all leave it out."""
        from mibot_rua.submission import InfrastructureFailure
        fx = None
        def incomplete(payload):  # noqa: E306
            return response(status='incomplete', reason=f'upstream {fx.gateway.base_url}/responses was cut')
        fx = SubmissionFixture([incomplete] * 6)
        try:
            with self.assertRaises(InfrastructureFailure) as caught:
                fx.run(env())
            netloc = urllib.parse.urlsplit(fx.gateway.base_url).netloc
            self.assertNotIn(netloc, str(caught.exception))
            self.assertIn('[model endpoint]', str(caught.exception))
            run_dir = fx.episodes()[-1]
            for name in ('session/session.json', 'run.json', 'session_result.json', 'session/events.jsonl'):
                self.assertIn('[model endpoint]', (run_dir / name).read_text(), name)
            for path in fx.runs.rglob('*'):
                if path.is_file():
                    self.assertNotIn(netloc.encode(), record_bytes(path), str(path))
        finally:
            fx.close()

    def test_the_runner_log_and_episode_notes_leave_the_endpoint_out(self):
        from mibot_rua import submission
        url = 'https://gw.example.com:8443/v1'

        class Failing:  # an episode whose session raises an error quoting the endpoint
            def __init__(self, *args, **kwargs):
                pass

            def run(self):
                raise RuntimeError(f'connection to {url}/responses failed')
        with tempfile.TemporaryDirectory() as temp:
            run_dir = Path(temp)
            (run_dir / 'model_settings.json').write_text(json.dumps(submission.MODEL_DEFAULTS))
            (run_dir / 'session_spec.json').write_text(json.dumps({'run_id': 'x', 'task': 'stack_bowls', 'knowledge': {
                'root': temp, 'snapshot_id': 's', 'task': 'stack_bowls'}}))
            stderr = io.StringIO()
            with mock.patch.dict(os.environ, {'MIBOT_RUA_API_KEY': SECRET}), contextlib.redirect_stderr(stderr), \
                    mock.patch.object(submission, 'attached_episode_class', return_value=Failing):
                self.assertEqual(submission.run_session(run_dir, environ={'MIBOT_RUA_BASE_URL': url}), 3)
            result = json.loads((run_dir / 'session_result.json').read_text())
            self.assertIn('[model endpoint]', result['reason'])
            self.assertIn('[model endpoint]', stderr.getvalue())  # the traceback the runner log keeps
            for text in (result['reason'], stderr.getvalue()):
                self.assertNotIn('gw.example.com', text)
            episode = submission.attached_episode_class()({'run_dir': temp}, {'base_url': url}, {})
            episode._note({'event': 'session_error', 'error': f'RuntimeError: failed at {url}/responses'[:40]})
            notes = (run_dir / 'episode_events.jsonl').read_text()
            self.assertIn('[model endpoint]', notes)
            self.assertNotIn('gw.', notes)  # cut inside the host name by the 500-character limit

    def test_the_endpoint_scrub(self):
        from mibot_rua.runtime.loop import scrub_endpoint
        url = 'https://gw.example.com:8443/v1'
        cases = {'quota at https://gw.example.com:8443/v1/responses': 'quota at [model endpoint]/responses',
                 'GW.EXAMPLE.COM:8443 down; host gw.example.com.': '[model endpoint] down; host [model endpoint].',
                 'url=https%3A%2F%2Fgw.example.com%3A8443%2Fv1': 'url=[model endpoint]',
                 'cut at https://gw.exa': 'cut at [model endpoint]',
                 'next=https%3A%2F%2Fgw.example.com%2Fother': 'next=https%3A%2F%2F[model endpoint]%2Fother',
                 'model_api over https': 'model_api over https', 'plain text': 'plain text'}
        for text, expected in cases.items():
            self.assertEqual(scrub_endpoint(text, url), expected)
        # Ordinary words that begin a host name stay; the host as written is replaced whatever its case.
        for text, base in (('switch to the next mode', 'https://model.example.com/v1'),
                           ('502 Bad Gateway', 'http://gateway.internal/v1'), ('took 10.0', 'http://10.0.0.5:9000/v1'),
                           ('id resp_0a9cfd00', 'http://[fd00::1]:80/v1')):
            self.assertEqual(scrub_endpoint(text, base), text)
        self.assertEqual(scrub_endpoint('MyGateway down', 'http://MyGateway:8080/v1'), '[model endpoint] down')
        self.assertEqual(scrub_endpoint({'a': [('x', url)], 'n': 3}, url), {'a': [['x', '[model endpoint]']], 'n': 3})
        self.assertEqual(scrub_endpoint('Bad Gateway from gateway; aggregate', 'http://gateway/v1'),
                         'Bad Gateway from [model endpoint]; aggregate')
        self.assertEqual(scrub_endpoint('x http://[fd00::1/v1 y', 'http://[fd00::1/v1'), 'x [model endpoint] y')
        self.assertEqual(scrub_endpoint('text', ''), 'text')
        self.assertEqual(scrub_endpoint('text', None), 'text')

    def test_a_crashed_or_hung_session_is_an_infrastructure_failure(self):
        from mibot_rua.submission import InfrastructureFailure
        hang = None
        # The stand-in session gets: -u -m mibot_rua.submission session RUN_DIR. 'hang' also leaves a process in a session
        # of its own (as the Python worker is) that ignores SIGTERM; stopping the runner must not leave it behind.
        scripts = {'crash': 'exit 1\n', 'not-a-mapping': 'echo "[]" > "$5/session_result.json"\n',
                   'hang': 'setsid sh -c \'trap "" TERM; sleep 120\' &\necho $! > "$5/../orphan.pid"\n'
                           'trap "" TERM\nsleep 120\n'}
        for case, body in scripts.items():
            fx = SubmissionFixture([])
            try:
                script = fx.root / f'{case}.sh'
                script.write_text('#!/bin/sh\n' + body)
                script.chmod(0o755)
                config = yaml.safe_load((fx.policy / 'deploy.yml').read_text())
                # Only the hung session should reach the watchdog; under load a crash can take a few seconds.
                config.update(runner_python=str(script), episode_wall_limit_s=3 if case == 'hang' else 120)
                (fx.policy / 'deploy.yml').write_text(yaml.safe_dump(config))
                task_env = env()
                with mock.patch('mibot_rua.submission.RUNNER_STOP_S', 2):
                    with self.assertRaises(InfrastructureFailure) as caught:
                        fx.run(task_env)
                self.assertIn('wall limit' if case == 'hang' else 'without a result', str(caught.exception))
                self.assertEqual(task_env.end_flag, [False])
                self.assertEqual([stop.restart for stop in fx.stops], [True])  # rc 99: a new process reruns the layout
                if case == 'hang':
                    hang = fx.record()
                    orphan = int((fx.runs / 'stack_bowls' / 'orphan.pid').read_text())
                    with self.assertRaises(ProcessLookupError):
                        for _ in range(50):  # killed; a zombie is reaped by init shortly
                            os.kill(orphan, 0)
                            import time
                            time.sleep(0.1)
            finally:
                fx.close()
        self.assertEqual(hang['class'], 'infrastructure')

    def test_an_unexpected_error_is_an_infrastructure_failure_not_a_skipped_layout(self):
        from mibot_rua.submission import InfrastructureFailure
        fx = SubmissionFixture([], environ={'MIBOT_RUA_RUNS_ROOT': '/dev/null/runs'})
        try:
            task_env = env()
            with self.assertRaises(InfrastructureFailure) as caught:
                fx.run(task_env)
            self.assertIn('NotADirectoryError', str(caught.exception))
            self.assertEqual(task_env.end_flag, [False])
        finally:
            fx.close()

    def test_a_resumed_session_keeps_the_endpoint_out_of_its_records(self):
        incomplete = lambda: response(status='incomplete', reason='max_output_tokens')  # noqa: E731
        fx = SubmissionFixture([incomplete(), incomplete(), incomplete(),
                                response(call('finish', summary='x', self_assessment='fail'))])
        try:
            fx.run(env())
            run = json.loads((fx.episodes()[-1] / 'run.json').read_text())
            self.assertEqual(run['status'], 'completed')  # resumed once after three incomplete replies
            events = (fx.episodes()[-1] / 'episode_events.jsonl').read_text()
            self.assertIn('auto_resume', events)
            session = json.loads((fx.episodes()[-1] / 'session' / 'session.json').read_text())
            self.assertTrue(session['fingerprint']['base_url'].startswith('sha256:'))
            self.assertTrue(run['model_config']['base_url'].startswith('sha256:'))
        finally:
            fx.close()

    def test_deploy_stops_the_process_when_the_runtime_or_settings_cannot_load(self):
        """With os._exit(1) (patched here to raise): a SystemExit would leave Isaac Sim's shutdown hanging."""
        fx = SubmissionFixture([])
        try:
            empty = fx.root / 'empty'
            empty.mkdir()
            for setup, match in ((lambda: fx.environ.__setitem__('MIBOT_RUA_HARNESS', str(empty)), 'no harness runtime'),
                                 (lambda: (fx.environ.__setitem__('MIBOT_RUA_HARNESS', str(HARNESS)),
                                           (fx.policy / 'deploy.yml').write_text('max_model_calls: [unclosed\n')),
                                  'cannot read deploy.yml')):
                setup()
                stderr = io.StringIO()
                with self.assertRaises(SystemExit), contextlib.redirect_stderr(stderr), \
                        mock.patch.object(os, '_exit', side_effect=SystemExit) as leave:
                    fx.run(env())
                leave.assert_called_once_with(1)
                self.assertIn(match, stderr.getvalue())
        finally:
            fx.close()

    def test_a_refused_key_or_model_restarts(self):
        """A gateway can return 401/403/404 transiently: these leave with rc 99 like other model API failures."""
        from mibot_rua.submission import InfrastructureFailure
        for status in (401, 404):
            fx = SubmissionFixture([(status, {'error': {'code': 'invalid_api_key', 'message': 'refused'}})])
            try:
                with self.assertRaises(InfrastructureFailure) as caught:
                    fx.run(env())
                self.assertIn(f'Model API HTTP {status}', str(caught.exception))
                self.assertEqual([stop.restart for stop in fx.stops], [True])
            finally:
                fx.close()

    def test_refusals_and_quota_errors_are_waited_out_within_the_episode(self):
        """With waits left, a 403 quota or 401 refusal is waited out like an outage: the episode goes on in the same
        process and is scored (without the waits, a long quota outage would restart every layout until the restarts
        run out)."""
        quota = (403, {'error': {'code': 'insufficient_user_quota', 'message': 'balance too low'}})
        key = (401, {'error': {'code': 'invalid_api_key', 'message': 'refused'}})
        steps = [quota, response(python(MOVE)), key, response(call('finish', summary='x', self_assessment='fail'))]
        fx = SubmissionFixture(steps, deploy={'model_api_waits_s': [0, 0]})
        try:
            task_env = env()
            console = io.StringIO()
            with contextlib.redirect_stderr(console):
                fx.run(task_env)
            # The evaluator's console shows each wait, so a wrong key or an exhausted balance is visible there.
            self.assertIn('model API HTTP 403 insufficient_user_quota; waiting 0 s (1/2)', console.getvalue())
            self.assertIn('model API HTTP 401 invalid_api_key; waiting 0 s (1/2)', console.getvalue())
            self.assertNotIn(fx.gateway.base_url, console.getvalue())
            self.assertEqual(fx.stops, [])
            self.assertEqual(task_env.end_flag, [True])
            self.assertEqual(fx.record()['class'], 'completed')
            episode = fx.episodes()[-1]
            self.assertIs(json.loads((episode / 'session_spec.json').read_text())['model_api_wait_refusals'], True)
            events = [json.loads(line) for line in (episode / 'session' / 'events.jsonl').read_text().splitlines()]
            self.assertEqual([e['status'] for e in events if e['event'] == 'model_api_wait'], [403, 401])
        finally:
            fx.close()

    def test_a_refusal_that_outlasts_the_waits_restarts_the_process(self):
        from mibot_rua.submission import InfrastructureFailure
        quota = (403, {'error': {'code': 'insufficient_user_quota', 'message': 'balance too low'}})
        fx = SubmissionFixture([quota, quota], deploy={'model_api_waits_s': [0]})
        try:
            with self.assertRaises(InfrastructureFailure) as caught:
                fx.run(env())
            self.assertIn('quota', str(caught.exception))
            self.assertEqual([stop.restart for stop in fx.stops], [True])
            self.assertEqual(fx.record()['class'], 'infrastructure')
            events = [json.loads(line) for line in
                      (fx.episodes()[-1] / 'session' / 'events.jsonl').read_text().splitlines()]
            self.assertEqual(len([e for e in events if e['event'] == 'model_api_wait']), 1)
        finally:
            fx.close()

    def test_the_reasoning_summary_setting_is_checked_at_setup(self):
        from mibot_rua.submission import InfrastructureFailure, load_settings
        config = yaml.safe_load((TEMPLATE / 'deploy.yml').read_text())
        self.assertEqual(config['model_settings']['reasoning_summary'], 'detailed')  # the template asks for them, as the evaluated deploy.yml did
        self.assertEqual(load_settings(config, TEMPLATE, {})['model_settings']['reasoning_summary'], 'detailed')
        plain = dict(config, model_settings={key: value for key, value in config['model_settings'].items()
                                             if key != 'reasoning_summary'})
        self.assertNotIn('reasoning_summary', load_settings(plain, TEMPLATE, {})['model_settings'])
        for value in ('verbose', False):
            bad = dict(config, model_settings=dict(config['model_settings'], reasoning_summary=value))
            with self.assertRaises(InfrastructureFailure):
                load_settings(bad, TEMPLATE, {})
        off = dict(config, model_settings=dict(config['model_settings'], reasoning_summary=None))
        self.assertIsNone(load_settings(off, TEMPLATE, {})['model_settings']['reasoning_summary'])

    def test_reasoning_summaries_are_requested_only_when_set(self):
        template = yaml.safe_load((TEMPLATE / 'deploy.yml').read_text())['model_settings']
        plain = {key: value for key, value in template.items() if key != 'reasoning_summary'}
        fx = SubmissionFixture([response(call('finish', summary='x', self_assessment='fail'))],
                               deploy={'model_settings': dict(plain, api_retries=0)})
        try:
            fx.run(env())
            self.assertEqual(fx.model.payloads[0]['reasoning'], {'effort': 'xhigh'})
        finally:
            fx.close()
        fx = SubmissionFixture([response(call('finish', summary='x', self_assessment='fail'))])  # the template's
        try:
            fx.run(env())
            self.assertEqual(fx.model.payloads[0]['reasoning'], {'effort': 'xhigh', 'summary': 'detailed'})
            request = json.loads(record_bytes(next((fx.episodes()[-1] / 'session' / 'requests').glob('*.gz'))))
            self.assertEqual(request['reasoning'], {'effort': 'xhigh', 'summary': 'detailed'})
        finally:
            fx.close()

    def test_session_failures_are_classified(self):
        from mibot_rua.submission import classify
        for error, kind in (({'reason': 'quota', 'message': 'model quota exhausted (HTTP 403)'}, 'infrastructure'),
                            ({'reason': 'model_request', 'message': 'model request failed: Model API HTTP 401 after '
                                                                    '1 attempt(s)'}, 'infrastructure'),
                            ({'reason': 'model_api', 'message': 'model request failed: Model API HTTP 503 after 3 '
                                                                'attempt(s)'}, 'infrastructure'),
                            ({'reason': 'protocol', 'message': 'missing or repeated tool call IDs'}, 'infrastructure'),
                            ({'reason': 'call_limit', 'message': 'cap'}, 'capability_end')):
            self.assertEqual(classify({'status': 'needs_attention', 'error': error})[0], kind, error)

    def test_an_infrastructure_failure_leaves_the_process_as_robodojo_restarts_do(self):
        """Resume manifest persisted with the restart count, then os._exit: rc 99 (eval_policy.sh starts a new
        process with the same run ID), rc 1 for a setup failure."""
        from mibot_rua.submission import InfrastructureFailure, stop_process
        for failure, code in ((InfrastructureFailure('api down'), 99),
                              (InfrastructureFailure('no key', restart=False), 1)):
            task_env = mock.Mock()
            with mock.patch.object(os, '_exit', side_effect=SystemExit) as leave, \
                    mock.patch.dict(os.environ, {'ROBODOJO_FATAL_RESTART_COUNT': '2'}), \
                    contextlib.redirect_stderr(io.StringIO()), self.assertRaises(SystemExit):
                stop_process(task_env, failure)
            leave.assert_called_once_with(code)
            task_env.persist_resume_manifest.assert_called_once_with(restart_count=2)

    def test_a_setup_failure_does_not_restart(self):
        """Setup failures a new process would repeat leave with rc 1: a missing key, an unexpected error while
        setting up, a debug wiring failure, a batched environment."""
        from mibot_rua.submission import InfrastructureFailure
        from mibot_rua.tests.fake_task_env import DebugTaskEnv

        class Blind(DebugTaskEnv):
            def get_obs(self):
                obs = super().get_obs()
                obs['vision'].pop('cam_head')
                return obs
        def malformed(fx):
            fx.environ['MIBOT_RUA_BASE_URL'] = 'ftp://gateway.example/v1'
            fx.run(env())

        cases = ((lambda fx: fx.run(env(), remove=('MIBOT_RUA_API_KEY',)), 'MIBOT_RUA_API_KEY'),
                 (lambda fx: fx.run(Blind()), 'debug observation lacks cam_head'),
                 (malformed, 'must be an HTTP(S) API base'))
        for run, match in cases:
            fx = SubmissionFixture([])
            try:
                with self.assertRaises(InfrastructureFailure) as caught:
                    run(fx)
                self.assertIn(match, str(caught.exception))
                self.assertEqual([stop.restart for stop in fx.stops], [False])
            finally:
                fx.close()
        fx = SubmissionFixture([])
        try:
            with mock.patch('mibot_rua.submission.runtime_identity', side_effect=OSError('disk')), \
                    self.assertRaises(InfrastructureFailure) as caught:
                fx.run(env())
            self.assertIn('OSError: disk', str(caught.exception))
            self.assertEqual([stop.restart for stop in fx.stops], [False])
        finally:
            fx.close()
        from mibot_rua import submission
        with mock.patch('mibot_rua.submission.stop_process') as stops, self.assertRaises(InfrastructureFailure):
            submission.eval_one_episode_batch(env(num_envs=2), None, policy_dir=TEMPLATE, deploy_cfg={})
        self.assertEqual([call.args[1].restart for call in stops.call_args_list], [False])

    def test_a_physx_failure_goes_to_robodojo_handling(self):
        fx = SubmissionFixture([response(python(MOVE)), response(call('finish', summary='x', self_assessment='fail'))])
        try:
            task_env = env(physx_after_steps=2)
            with self.assertRaises(Exception) as caught:
                fx.run(task_env)
            self.assertEqual(type(caught.exception).__name__, 'PhysXBrokenError')
            self.assertEqual(len(fx.model.payloads), 1)  # the session ended the physical episode itself
            self.assertEqual(fx.record()['class'], 'simulator_failure')
            self.assertFalse((fx.runs / 'submission_reruns.jsonl').exists())
        finally:
            fx.close()

    def test_a_finished_episode_is_scored_as_robodojo_does_without_a_further_physx_check(self):
        """RoboDojo checks its PhysX monitor in get_obs and take_action only; after the agent's finish nothing checks it
        again, for this entry as for RoboDojo's own."""
        task_env = env()
        task_env.physx_monitor_enabled = True

        def finish(payload):
            task_env.monitor_broken = True
            return response(call('finish', summary='x', self_assessment='fail'))
        fx = SubmissionFixture([response(python(MOVE)), finish])
        try:
            fx.run(task_env)
            self.assertEqual((task_env.end_flag, task_env.success, fx.record()['class']), ([True], [False], 'completed'))
        finally:
            fx.close()

    def test_commands_left_when_the_session_ends_are_answered_not_run(self):
        import queue
        from mibot_rua.submission import AttachedService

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
                raise AssertionError('a command ran after the session ended')
        # The session subprocess has exited before the loop looks, or while it awaits the first command.
        for polls in ([0], [None, 0]):
            with tempfile.TemporaryDirectory() as temp, \
                    mock.patch.object(sys, 'path', [str(HARNESS / 'robot_service'), *sys.path]):
                service = AttachedService.__new__(AttachedService)
                service.settings, service.run_dir = {'episode_wall_limit_s': 60}, Path(temp)
                service.runner = mock.Mock(**{'poll.side_effect': polls + [0] * 10})
                server = Server([{'id': 'a', 'request': {'method': 'move'}},
                                 {'id': 'b', 'request': {'method': 'gripper'}}])
                service._serve(Adapter(), server)
                self.assertEqual({key: (status, result['status']) for key, (status, result) in server.results.items()},
                                 {'a': ('fault', 'rejected'), 'b': ('fault', 'rejected')}, polls)
                logged = [json.loads(line) for line in (Path(temp) / 'request_errors.jsonl').read_text().splitlines()]
                self.assertEqual([row['error_type'] for row in logged], ['after_session_end'] * 2)

    def test_two_episodes_in_one_process_do_not_nest_the_recording_patch(self):
        finish = lambda: response(call('finish', summary='x', self_assessment='fail'))  # noqa: E731
        fx = SubmissionFixture([response(python(MOVE)), finish(), response(python(MOVE)), finish()])
        try:
            task_env = env()
            original = task_env.robot_manager.control_robot
            fx.run(task_env)
            task_env.finish_episode()
            task_env.reset()
            fx.run(task_env)
            self.assertEqual(task_env.robot_manager.control_robot, original)
            episodes = fx.episodes()
            self.assertEqual(len(episodes), 2)
            for folder in episodes:
                steps = len((folder / 'recording' / 'transitions.jsonl').read_text().splitlines())
                with gzip.open(folder / 'recording' / 'actuator_commands.jsonl.gz', 'rt') as stream:
                    substeps = len(stream.read().splitlines())
                self.assertEqual((substeps, steps > 0), (10 * steps, True))  # each substep recorded once
            self.assertEqual(fx.record(-1)['official_index'], 1)
        finally:
            fx.close()

    def test_the_knowledge_is_read_only_to_the_model(self):
        target = None
        def attempt(payload):  # noqa: E306
            return response(python(f'open({str(target)!r}, "w").write("x")'))
        fx = SubmissionFixture([attempt, response(call('finish', summary='x', self_assessment='fail'))])
        try:
            target = fx.knowledge / 'stack_bowls' / 'task_briefs' / 'planted.md'
            before = tree_digest(fx.knowledge)
            fx.run(env())
            first_call = fx.model.payloads[1]['input'][-1]
            self.assertIn('guard:', outputs_for(fx.model.payloads[1], first_call['call_id']))
            self.assertFalse(target.exists())
            self.assertEqual(tree_digest(fx.knowledge), before)
        finally:
            fx.close()

    def test_a_random_variant_reads_its_standard_snapshot(self):
        fx = SubmissionFixture([response(call('finish', summary='x', self_assessment='fail'))], task='stack_bowls_random')
        try:
            task_env = env(task_name='stack_bowls_random')
            fx.run(task_env)
            record = json.loads(next((fx.runs / 'stack_bowls_random').glob('ep-*/submission_episode.json')).read_text())
            self.assertEqual((record['knowledge_task'], record['class']), ('stack_bowls', 'completed'))
            self.assertIn('task stack_bowls_random, evaluation', fx.model.payloads[0]['instructions'])
        finally:
            fx.close()

    def test_the_debug_client_checks_the_wiring_without_a_model(self):
        from mibot_rua.tests.fake_task_env import DebugTaskEnv
        fx = SubmissionFixture([], environ={'MIBOT_RUA_API_KEY': None})
        try:
            debug = DebugTaskEnv()
            fx.run(debug, remove=('MIBOT_RUA_API_KEY',))
            self.assertEqual(len(debug.actions), 20)
            self.assertEqual(fx.model.payloads, [])
            self.assertFalse(fx.runs.exists())
        finally:
            fx.close()


@unittest.skipUnless(HAVE_DEPS, 'needs numpy, scipy and pyyaml')
class RefusalTest(unittest.TestCase):
    """Development-only budget settings cannot be enabled through the submission path."""

    def refused(self, deploy=None, environ=None, remove=(), match=''):
        from mibot_rua.submission import InfrastructureFailure
        fx = SubmissionFixture([response(call('finish', summary='x', self_assessment='fail'))], deploy=deploy,
                               environ=environ)
        try:
            task_env = env()
            with self.assertRaises(InfrastructureFailure) as caught:
                fx.run(task_env, remove=remove)
            self.assertIn(match, str(caught.exception))
            self.assertEqual((task_env.step_lim, task_env.step_lim_writes, task_env.take_action_cnt), (200, [], [0]))
            self.assertEqual(fx.model.payloads, [])
            self.assertFalse(fx.runs.exists())
        finally:
            fx.close()

    def test_budget_settings_in_the_environment(self):
        self.refused(environ={'ROBOT_EXPLORATION_STEP_LIMIT': '1000'}, match='ROBOT_EXPLORATION_STEP_LIMIT')
        self.refused(environ={'ROBOT_BUDGET_MODE': 'exploration'}, match='ROBOT_BUDGET_MODE=exploration')
        self.refused(environ={'ROBOT_BUDGET_MODE': 'unlimited'}, match='ROBOT_BUDGET_MODE=unlimited')

    def test_budget_settings_in_deploy_yml(self):
        self.refused(deploy={'budget_mode': 'exploration'}, match='budget_mode')
        self.refused(deploy={'step_limit_multiplier': 5}, match='step_limit_multiplier')
        self.refused(deploy={'step_limit': 5000}, match='step_limit')
        self.refused(deploy={'model_settings': {'base_url': 'https://example.invalid/v1'}}, match='base_url')

    def test_missing_endpoint_key_or_knowledge(self):
        self.refused(remove=('MIBOT_RUA_API_KEY',), match='MIBOT_RUA_API_KEY')
        self.refused(remove=('MIBOT_RUA_BASE_URL',), match='MIBOT_RUA_BASE_URL')
        self.refused(environ={'MIBOT_RUA_KNOWLEDGE_DIR': '/nonexistent/knowledge'}, match='no knowledge snapshot')

    def test_the_knowledge_must_be_the_snapshot_release_json_pins(self):
        from mibot_rua.submission import InfrastructureFailure
        cases = ((lambda pin: {'ckpt_name': None, 'tasks': {}}, 'pins no knowledge release'),
                 (lambda pin: {'ckpt_name': 'fixture', 'tasks': {'push_T': pin}},
                  'pins no snapshot of stack_bowls in fixture'),
                 (lambda pin: {'ckpt_name': 'fixture', 'tasks': {'stack_bowls': {}}},
                  'pins no snapshot of stack_bowls'),
                 (lambda pin: {'ckpt_name': 'fixture', 'tasks': {'stack_bowls': {**pin, 'snapshot_id': 'other'}}},
                  'but release.json pins other'))
        for knowledge, match in cases:
            fx = SubmissionFixture([response(call('finish', summary='x', self_assessment='fail'))])
            try:
                fx.pin_knowledge(knowledge(fx.pin))
                task_env = env()
                with self.assertRaises(InfrastructureFailure) as caught:
                    fx.run(task_env)
                self.assertIn(match, str(caught.exception))
                self.assertEqual((task_env.take_action_cnt, fx.model.payloads), ([0], []))
                self.assertFalse(fx.runs.exists())
            finally:
                fx.close()

    def test_a_file_outside_the_manifest_is_refused(self):
        """The knowledge reader lists its folders: a planted skill would otherwise reach the model."""
        from mibot_rua.submission import InfrastructureFailure
        fx = SubmissionFixture([])
        try:
            unlock(fx.knowledge)
            (fx.knowledge / 'stack_bowls' / 'skills').mkdir(exist_ok=True)
            (fx.knowledge / 'stack_bowls' / 'skills' / 'extra.md').write_text('# planted\n')
            with self.assertRaises(InfrastructureFailure) as caught:
                fx.run(env())
            self.assertIn('holds files outside its manifest: skills/extra.md', str(caught.exception))
            self.assertEqual(fx.model.payloads, [])
        finally:
            fx.close()

    def test_a_modified_snapshot_is_refused(self):
        from mibot_rua.submission import InfrastructureFailure
        fx = SubmissionFixture([])
        try:
            brief = fx.knowledge / 'stack_bowls' / 'task_briefs' / 'stack_bowls.md'
            brief.chmod(0o644)
            brief.write_text(brief.read_text() + '\nplanted\n')
            with self.assertRaises(InfrastructureFailure) as caught:
                fx.run(env())
            self.assertIn('was modified', str(caught.exception))
            self.assertEqual(fx.model.payloads, [])
        finally:
            fx.close()

    def test_the_adapter_reads_the_budget_and_never_writes_it(self):
        from robodojo_adapter import RoboDojoAdapter
        from episode_budget import configure_budget, read_budget
        from mibot_rua.episode import robot_settings
        task_env = env()
        self.assertEqual(read_budget(task_env), configure_budget(env(), 'benchmark'))
        self.assertEqual(task_env.step_lim_writes, [])
        with tempfile.TemporaryDirectory() as temp:
            for bad in ({'ROBOT_BUDGET_MODE': 'exploration'}, {'ROBOT_EXPLORATION_STEP_LIMIT': '900'}):
                with self.assertRaises(ValueError):
                    RoboDojoAdapter(task_env, Path(temp) / 'bad', environ={**robot_settings('evaluation'), **bad},
                                    submission=True)
            adapter = RoboDojoAdapter(task_env, Path(temp) / 'ok', environ=robot_settings('evaluation'),
                                      submission=True)
            adapter.close()
        self.assertEqual((adapter.budget['budget_mode'], adapter.budget['step_limit']), ('benchmark', 200))
        self.assertEqual(task_env.step_lim_writes, [])

    def test_evaluation_robot_settings_are_unchanged(self):
        """The simulator of an in-process evaluation episode keeps the settings it had before robot_settings()."""
        from mibot_rua.episode import SPEED_LIMITS, simulator_environment
        spec = {'repo': '/robodojo', 'split': 'evaluation', 'layout_id': 26}
        environment = simulator_environment(spec, Path('/runs/x'), 'abc', base={'PATH': '/bin'})
        self.assertEqual({key: environment[key] for key in ('ROBOT_CONTROLLER_OWNER', 'ROBOT_BUDGET_MODE',
                                                            'ROBOT_SPEED_LIMITS', 'ROBOT_GRIPPER_SQUEEZE')},
                         {'ROBOT_CONTROLLER_OWNER': 'coding_agent', 'ROBOT_BUDGET_MODE': 'benchmark',
                          'ROBOT_SPEED_LIMITS': json.dumps(SPEED_LIMITS), 'ROBOT_GRIPPER_SQUEEZE': '1'})
        self.assertNotIn('ROBOT_MOTION_PROFILE', environment)
        self.assertEqual(simulator_environment({**spec, 'split': 'development', 'layout_id': 1}, Path('/r'), None,
                                               base={})['ROBOT_BUDGET_MODE'], 'exploration')


@unittest.skipUnless(HAVE_DEPS, 'needs numpy, scipy and pyyaml')
class ArtifactTest(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.root = Path(self.temp.name)
        self.dataset = self.root / 'dataset'
        self.policy = self.root / 'XPolicyLab' / 'policy' / 'Mibot_RUA'

    def tearDown(self):
        unlock(self.root)
        self.temp.cleanup()

    def artifacts(self, *args, environ=None):
        env = {key: value for key, value in os.environ.items() if not key.startswith('MIBOT_RUA_')}
        env.update({'MIBOT_RUA_ARTIFACTS_DIR': str(self.dataset), **(environ or {})})
        return subprocess.run([sys.executable, str(self.policy / 'artifacts.py'), *args], env=env,
                              capture_output=True, text=True)

    def build(self):
        from submission import export
        snapshot, manifest = make_snapshot(self.root / 'source', 'stack_bowls')
        pin = export.pack_snapshot(snapshot, 'stack_bowls', 'test', self.dataset)
        release = export.write_policy(self.policy, {'ckpt_name': 'test', 'tasks': {'stack_bowls': pin}},
                                      allow_dirty=True, commit='0123456789abcdef0000')
        return release['runtime'], pin, manifest

    def test_every_import_an_evaluation_reaches_is_in_the_export(self):
        """Statically: every harness module the exported files import at module level is exported; the ones they do
        not hold are imported only inside development-only branches (listed here so a new one is noticed)."""
        self.build()
        missing = harness_imports(self.policy / 'runtime')
        self.assertEqual([m for m in missing if m[2]], [])  # nothing at module level
        self.assertEqual(sorted({name for name, _, _ in missing}),
                         ['mibot_rua.history', 'mibot_rua.holdout', 'mibot_rua.knowledge.general', 'mibot_rua.replay',
                          'render_video', 'task_catalog'])
        self.assertTrue(set(name for name, _, _ in missing) <= set(DEVELOPMENT_MODULES))

    def test_the_runtime_folder_is_reproducible_and_eval_only(self):
        from submission import export
        first = export.write_runtime(self.root / 'a', allow_dirty=True, commit='0123456789abcdef0000')
        export.write_runtime(self.root / 'b', allow_dirty=True, commit='0123456789abcdef0000')
        self.assertEqual(tree_digest(self.root / 'a'), tree_digest(self.root / 'b'))
        self.assertEqual(first['files'], len(export.RUNTIME_FILES))
        names = {str(path.relative_to(self.root / 'a')) for path in (self.root / 'a').rglob('*') if path.is_file()}
        self.assertEqual(names, set(export.RUNTIME_FILES) | {'EXPORT.json'})
        for name in names:
            self.assertFalse(any(part in name for part in export.EXCLUDED), name)
        for name in ('mibot_rua/manager.py', 'mibot_rua/holdout.json', 'mibot_rua/replay.py', 'robot_service/simulator.py'):
            self.assertNotIn(name, names)

    def test_install_knowledge_then_run_an_episode_from_the_runtime_folder(self):
        runtime, pin, manifest = self.build()
        installed = self.policy / 'runtime'
        self.assertTrue((installed / 'mibot_rua' / 'submission.py').is_file())
        result = self.artifacts('knowledge', '--ckpt', 'test', '--seeds', '1,2')
        self.assertEqual(result.returncode, 0, result.stderr)
        # One seed-free folder; XPolicyLab's per-seed checkpoint folders link to it.
        real = self.policy / 'checkpoints' / 'mibot-rua-knowledge-test'
        self.assertTrue((real / 'stack_bowls' / 'manifest.json').is_file())
        for seed in (1, 2):
            link = self.policy / 'checkpoints' / f'RoboDojo-test-arx_x5-joint-{seed}'
            self.assertTrue(link.is_symlink() and link.resolve() == real.resolve())
        self.assertEqual(stat.S_IMODE((real / 'stack_bowls' / 'manifest.json').stat().st_mode), 0o444)
        self.assertEqual(self.artifacts('check').returncode, 0)
        missing = self.artifacts('check', '--model-env')
        self.assertNotEqual(missing.returncode, 0)
        self.assertIn('MIBOT_RUA_BASE_URL', missing.stderr)
        # A fresh, isolated interpreter (-I: no PYTHONPATH, no user site, no current directory) in a fresh
        # directory: deploy.py finds the runtime in runtime/ (no MIBOT_RUA_HARNESS) and the knowledge in the
        # checkpoint layout (no MIBOT_RUA_KNOWLEDGE_DIR), seed 2 through its link, for the _random variant. The
        # stand-in environment is a copy; the harness checkout is not on any process's path.
        fresh = self.root / 'fresh'
        fresh.mkdir()
        shutil.copyfile(HARNESS / 'mibot_rua' / 'tests' / 'fake_task_env.py', fresh / 'stand_in_env.py')
        model = ScriptedModel([response(python(MOVE)), response(call('finish', summary='x', self_assessment='fail'))])
        script = textwrap.dedent(f'''
            import importlib.util, json, sys
            def load(name, path):
                spec = importlib.util.spec_from_file_location(name, path)
                module = importlib.util.module_from_spec(spec)
                sys.modules[name] = module
                spec.loader.exec_module(module)
                return module
            fake = load('stand_in_env', {str(fresh / 'stand_in_env.py')!r})
            deploy = load('mibot_deploy', {str(self.policy / 'deploy.py')!r})
            env = fake.FakeTaskEnv(task_name='stack_bowls_random', eval_seed=2)
            deploy.eval_one_episode(env, None)
            files = {{name: str(getattr(module, '__file__', '') or '') for name, module in list(sys.modules.items())}}
            print(json.dumps({{'end_flag': env.end_flag, 'success': env.success, 'steps': env.take_action_cnt,
                               'path': sys.path, 'modules': files}}))
        ''')
        with FakeGateway(model) as gateway:
            environ = {key: value for key, value in os.environ.items() if not key.startswith('MIBOT_RUA_')}
            environ.pop('PYTHONPATH', None)
            environ.update(MIBOT_RUA_BASE_URL=gateway.base_url, MIBOT_RUA_API_KEY=SECRET, ROBODOJO_RUN_ID='t')
            done = subprocess.run([sys.executable, '-I', '-c', script], cwd=str(fresh), env=environ,
                                  capture_output=True, text=True, timeout=300)
        self.assertEqual(done.returncode, 0, done.stdout[-3000:] + done.stderr[-3000:])
        outcome = json.loads(done.stdout.strip().splitlines()[-1])
        self.assertEqual((outcome['end_flag'], outcome['success']), ([True], [False]))
        self.assertGreater(outcome['steps'][0], 0)
        self.assertFalse(any(entry.startswith(str(HARNESS) + os.sep) or entry == str(HARNESS)
                             for entry in outcome['path']), outcome['path'])
        harness = {name: path for name, path in outcome['modules'].items() if name == 'mibot_rua' or name.startswith('mibot_rua.')}
        self.assertIn('mibot_rua.submission', harness)
        self.assertTrue(all(os.path.realpath(path).startswith(str(installed.resolve()) + os.sep)
                            for path in harness.values()), harness)
        for name in DEVELOPMENT_MODULES:
            self.assertNotIn(name, outcome['modules'])
        session = json.loads(next((self.policy / 'runs' / 'stack_bowls_random').glob(
            'ep-*/session_result.json')).read_text())
        self.assertIn('mibot_rua.runtime.loop', session['harness_modules'])
        self.assertFalse(set(DEVELOPMENT_MODULES) & set(session['harness_modules']))
        record = json.loads(next((self.policy / 'runs' / 'stack_bowls_random').glob(
            'ep-*/submission_episode.json')).read_text())
        self.assertEqual((record['class'], record['knowledge_snapshot']), ('completed', manifest['id']))
        self.assertEqual((record['runtime']['kind'], record['runtime']['commit']), ('export', runtime['commit']))
        self.assertEqual(len(model.payloads), 2)
        # The model sees the knowledge under its seed-free folder: no evaluation seed in any path it is shown.
        instructions = model.payloads[0]['instructions']
        self.assertIn('mibot-rua-knowledge-test/stack_bowls/video', instructions)
        self.assertNotIn('joint-2', instructions)
        # The same process refuses a runtime with a changed file or a stray module (the session would import it), or
        # without its EXPORT.json, and leaves with rc 1: a new process would find the same runtime.
        rules = installed / 'mibot_rua' / 'prompts' / 'rules.md'
        original = rules.read_bytes()
        cases = ((lambda: rules.write_bytes(original + b'\nplanted\n'), 'differs from its export: mibot_rua/prompts/rules.md'),
                 (lambda: (rules.write_bytes(original), (installed / 'json.py').write_text('')),
                  'holds files outside its export: json.py'),
                 (lambda: ((installed / 'json.py').unlink(), (installed / 'EXPORT.json').rename(self.root / 'EXPORT.json')),
                  'no harness runtime (with its EXPORT.json)'))
        for change, match in cases:
            change()
            with FakeGateway(ScriptedModel([])) as gateway:
                environ.update(MIBOT_RUA_BASE_URL=gateway.base_url)
                refused = subprocess.run([sys.executable, '-I', '-c', script], cwd=str(fresh), env=environ,
                                         capture_output=True, text=True, timeout=300)
            self.assertEqual(refused.returncode, 1, refused.stdout[-2000:] + refused.stderr[-2000:])
            self.assertIn(match, refused.stderr)

    def test_checkpoint_knowledge_must_be_the_pinned_release(self):
        from mibot_rua import submission
        from mibot_rua.submission import InfrastructureFailure
        self.build()
        self.assertEqual(self.artifacts('knowledge', '--ckpt', 'test').returncode, 0)
        deploy = load_deploy(self.policy, 'mibot_rua_deploy_pins')
        environ = {'MIBOT_RUA_HARNESS': str(HARNESS), 'MIBOT_RUA_BASE_URL': 'http://127.0.0.1:9/v1',
                   'MIBOT_RUA_API_KEY': SECRET}
        for task_env, match in ((env(task_name='push_T'), 'pins no snapshot of push_T in test'),
                                (env(additional_info='ckpt_name=other,action_type=joint'),
                                 'ckpt_name other is not the knowledge release test')):
            submission.STATE.clear()
            with mock.patch.dict(os.environ, environ), mock.patch('mibot_rua.submission.stop_process'):
                os.environ.pop('MIBOT_RUA_KNOWLEDGE_DIR', None)
                with self.assertRaises(InfrastructureFailure) as caught:
                    deploy.eval_one_episode(task_env, None)
            self.assertIn(match, str(caught.exception))
            self.assertEqual(task_env.take_action_cnt, [0])

    def test_a_real_per_seed_knowledge_folder_is_refused(self):
        """Its path would show the model the evaluation seed."""
        from mibot_rua import submission
        from mibot_rua.submission import InfrastructureFailure
        self.build()
        self.assertEqual(self.artifacts('knowledge', '--ckpt', 'test', '--seeds', '1').returncode, 0)
        link = self.policy / 'checkpoints' / 'RoboDojo-test-arx_x5-joint-1'
        link.unlink()
        shutil.copytree(self.policy / 'checkpoints' / 'mibot-rua-knowledge-test', link, symlinks=True)
        deploy = load_deploy(self.policy, 'mibot_rua_deploy_seed_folder')
        submission.STATE.clear()
        environ = {'MIBOT_RUA_HARNESS': str(HARNESS), 'MIBOT_RUA_BASE_URL': 'http://127.0.0.1:9/v1',
                   'MIBOT_RUA_API_KEY': SECRET}
        with mock.patch.dict(os.environ, environ), mock.patch('mibot_rua.submission.stop_process'):
            os.environ.pop('MIBOT_RUA_KNOWLEDGE_DIR', None)
            with self.assertRaises(InfrastructureFailure) as caught:
                deploy.eval_one_episode(env(), None)
        self.assertIn('must link to the seed-free knowledge folder', str(caught.exception))

    def test_an_installed_snapshot_with_a_planted_file_is_replaced(self):
        self.build()
        self.assertEqual(self.artifacts('knowledge', '--ckpt', 'test').returncode, 0)
        folder = self.policy / 'checkpoints' / 'mibot-rua-knowledge-test' / 'stack_bowls'
        unlock(folder)
        planted = folder / 'task_briefs' / 'planted.md'
        planted.write_text('planted\n')
        result = self.artifacts('knowledge', '--ckpt', 'test')
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertIn('holds files outside its manifest: task_briefs/planted.md', result.stdout)
        self.assertFalse(planted.exists())

    def test_a_modified_archive_or_runtime_file_is_refused(self):
        from submission import export
        runtime, pin, _ = self.build()
        archive = self.dataset / pin['archive']
        good_bytes = archive.read_bytes()
        # When optional sha256 is present in release.json, a mismatch is refused before unpacking.
        export.write_policy(self.policy, {'ckpt_name': 'test', 'tasks': {'stack_bowls': {**pin, 'sha256': '0' * 64}}},
                            allow_dirty=True, commit='0123456789abcdef0000')
        bad_sha = self.artifacts('knowledge', '--ckpt', 'test')
        self.assertNotEqual(bad_sha.returncode, 0)
        self.assertIn('sha256', bad_sha.stderr)
        # Without archive sha256, a corrupted tarball still fails unpacking and leaves no installed folder.
        export.write_policy(self.policy, {'ckpt_name': 'test', 'tasks': {'stack_bowls': pin}},
                            allow_dirty=True, commit='0123456789abcdef0000')
        data = bytearray(good_bytes)
        data[len(data) // 2] ^= 0xFF
        archive.write_bytes(bytes(data))
        result = self.artifacts('knowledge', '--ckpt', 'test')
        self.assertNotEqual(result.returncode, 0)
        archive.write_bytes(good_bytes)
        self.assertFalse((self.policy / 'checkpoints' / 'mibot-rua-knowledge-test' / 'stack_bowls').exists())
        self.assertEqual(self.artifacts('check').returncode, 0)
        changed = self.policy / 'runtime' / 'mibot_rua' / 'prompts' / 'rules.md'
        changed.write_text(changed.read_text() + '\nplanted\n')
        result = self.artifacts('check')
        self.assertNotEqual(result.returncode, 0)
        self.assertIn('runtime file mibot_rua/prompts/rules.md does not match EXPORT.json', result.stderr)
        wrong = self.artifacts('knowledge', '--ckpt', 'other')
        self.assertIn("pins knowledge release 'test'", wrong.stderr)

    def test_a_download_needs_the_pinned_release_tag_and_downloads_from_github_releases(self):
        from submission import export
        _, pin, _ = self.build()
        env = {key: value for key, value in os.environ.items() if not key.startswith('MIBOT_RUA_')}
        result = subprocess.run([sys.executable, str(self.policy / 'artifacts.py'), 'knowledge', '--ckpt', 'test'],
                                env=env, capture_output=True, text=True)
        self.assertNotEqual(result.returncode, 0)
        self.assertIn(f"pins no release tag of {export.RELEASE['repo']}", result.stderr)
        # Pin a GitHub release tag and verify fetch() downloads <task>.tar.gz from releases/download/<tag>/<name>.
        export.write_policy(self.policy, tag='knowledge-test', allow_dirty=True, commit='0123456789abcdef0000')
        spec = importlib.util.spec_from_file_location('mibot_rua_artifacts_test', self.policy / 'artifacts.py')
        artifacts = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(artifacts)
        archive_bytes = (self.dataset / pin['archive']).read_bytes()
        seen_urls = []

        def fake_stream(url, dest, headers=None):
            seen_urls.append((url, headers))
            dest.parent.mkdir(parents=True, exist_ok=True)
            dest.write_bytes(archive_bytes)

        with mock.patch.dict(os.environ, env, clear=True), \
                mock.patch.object(artifacts, '_download_stream', side_effect=fake_stream):
            fetched = artifacts.fetch(pin['archive'], pin)
            self.assertEqual(fetched.read_bytes(), archive_bytes)
            # A second call hits the verified cache without re-downloading.
            artifacts.fetch(pin['archive'], pin)
        self.assertEqual(len(seen_urls), 1)
        self.assertEqual(seen_urls[0][0],
                         f"https://github.com/{export.RELEASE['repo']}/releases/download/knowledge-test/stack_bowls.tar.gz")

    def test_the_export_writes_the_adapter_runtime_and_pins(self):
        runtime, pin, _ = self.build()
        from submission import export
        self.assertEqual(sorted(p.name for p in self.policy.iterdir()),
                         sorted([*export.POLICY_FILES, 'release.json', 'runtime']))
        release = json.loads((self.policy / 'release.json').read_text())
        self.assertEqual(release['release'], {'repo': export.RELEASE['repo'], 'tag': None})
        record = json.loads((self.policy / 'runtime' / 'EXPORT.json').read_text())
        self.assertEqual(release['runtime'], {'commit': record['commit'], 'files': len(export.RUNTIME_FILES)})
        keep = {'allow_dirty': True, 'commit': '0123456789abcdef0000'}
        tag = 'knowledge-eval'
        export.write_policy(self.policy, tag=tag, **keep)  # knowledge pins kept, release tag pinned
        again = json.loads((self.policy / 'release.json').read_text())
        self.assertEqual((again['release']['tag'], again['knowledge']), (tag, release['knowledge']))
        (self.policy / 'runtime' / 'stale.py').write_text('')
        export.write_policy(self.policy, **keep)  # the same archives: the release tag is kept
        self.assertEqual(json.loads((self.policy / 'release.json').read_text())['release']['tag'], tag)
        self.assertFalse((self.policy / 'runtime' / 'stale.py').exists())  # runtime/ is replaced as a whole
        other = {'ckpt_name': 'test', 'tasks': {'stack_bowls': {**pin, 'snapshot_id': '1' * 16}}}
        export.write_policy(self.policy, other, **keep)  # other snapshots need the release tag that holds them
        self.assertIsNone(json.loads((self.policy / 'release.json').read_text())['release']['tag'])
        for bad_tag in ('', '../bad', 'tag/with/slash', '-leading-dash'):
            with self.assertRaises(ValueError):
                export.write_policy(self.policy, tag=bad_tag, **keep)
        self.assertEqual(release['knowledge']['tasks']['stack_bowls'], pin)
        for name in export.POLICY_FILES:
            self.assertEqual((self.policy / name).read_bytes(), (TEMPLATE / name).read_bytes())
        self.assertTrue(os.access(self.policy / 'eval.sh', os.X_OK))


if __name__ == '__main__':
    unittest.main()
