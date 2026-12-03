import gzip
import hashlib
import json
from pathlib import Path
import re
import stat
import tempfile
import unittest

from mibot_rua.runtime import context
from mibot_rua.runtime.client import DEFAULTS
from mibot_rua.runtime.loop import NeedsAttention, Session, user_message
from mibot_rua.runtime.worker import WorkerProcess, child_environment
from mibot_rua.tests.fake_gateway import FakeGateway
from mibot_rua.tests.fake_robot import FakeRobot
from mibot_rua.tests.scripted_model import (ScriptedModel, call, compaction, image_urls, message, outputs_for, python,
                                     reasoning, response, user_texts)

SECRET = 'sk-loop-test-secret-000000'
PLAN = [{'step': 'look', 'status': 'completed'}, {'step': 'lift', 'status': 'in_progress'}]


def opening(worker):
    reply = worker.call('observe', {'cameras': None})
    return [user_message(['Episode start.', reply['text']], reply['images'])]


class LoopFixture:
    def __init__(self, steps, mode='evaluation', profile=None, robot_options=None, config=None, hooks=None,
                 consolidation='Update your knowledge, then call plan_next_episode.', worker_wrapper=None,
                 max_model_calls=0, api_waits=(), wait_refusals=False):
        self.temp = tempfile.TemporaryDirectory()
        self.run_dir = Path(self.temp.name) / 'run'
        self.workspace = self.run_dir / 'workspace'
        self.workspace.mkdir(parents=True)
        robot_options = robot_options or {}
        self.robot = FakeRobot(self.run_dir, **robot_options)
        connection = self.robot.start()
        episode = {'run_id': 'run', 'task': 'pour_balls_into_vase', 'seed': 0, 'layout_id': 1,
                   'step_limit': robot_options.get('step_limit')}
        settings = {'MIBOT_RUA_CONNECTION': str(connection), 'MIBOT_RUA_WORKSPACE': str(self.workspace),
                    'MIBOT_RUA_OUTPUT': str(self.run_dir), 'MIBOT_RUA_RECORDING': str(self.run_dir / 'recording'),
                    'MIBOT_RUA_EPISODE': episode, 'MIBOT_RUA_EXPERIENCE_LOG': str(self.run_dir / 'experience.jsonl')}
        self.env = child_environment(self.workspace, settings)
        self.model = ScriptedModel(steps)
        self.gateway = FakeGateway(self.model).__enter__()
        self.config = dict(DEFAULTS, base_url=self.gateway.base_url, api_key=SECRET, api_retries=0,
                           request_timeout_s=30, **(config or {}))
        self.workers = []

        def factory():
            worker = WorkerProcess(self.env, cwd=self.workspace, stderr_path=self.run_dir / 'worker.stderr')
            self.workers.append(worker)
            return worker_wrapper(worker) if worker_wrapper else worker

        self.hooks = hooks
        self.session_args = dict(profile=profile or ('actor_dev' if mode == 'development' else 'actor_eval'),
                                 instructions='INSTRUCTIONS', worker_factory=factory, mode=mode,
                                 workspace=self.workspace, opening=opening, step_limit=robot_options.get('step_limit'),
                                 hooks=hooks, consolidation=consolidation, max_model_calls=max_model_calls,
                                 api_waits=api_waits, wait_refusals=wait_refusals)
        self.output = self.run_dir / 'session'

    def session(self):
        return Session(self.config, self.output, **self.session_args)

    def run(self, resume=False):
        return self.session().run(resume=resume)

    def state(self):
        return json.loads((self.output / 'session.json').read_text())

    def events(self):
        return [json.loads(line) for line in (self.output / 'events.jsonl').read_text().splitlines()]

    def close(self):
        self.gateway.__exit__(None, None, None)
        self.robot.stop()
        self.temp.cleanup()


class EvaluationEpisodeTest(unittest.TestCase):
    def test_tools_run_in_order_and_the_request_shape_is_stable(self):
        observe = call('observe', cameras=None)
        move = python('r = robot.arm("left").move_by(dz_m=0.01)\ndisplay(r, cameras=["cam_head"])')
        plan = call('update_plan', plan=PLAN, explanation=None)
        finish = call('finish', summary='Lifted the left arm.', self_assessment='partial')
        fx = LoopFixture([response(reasoning(), observe), response(move), response(plan),
                          response(message('Done.'), finish)])
        try:
            result = fx.run()
            self.assertEqual(result['status'], 'completed')
            self.assertEqual(result['outcome']['ended_by'], 'finish')
            self.assertEqual(result['outcome']['self_assessment'], 'partial')
            payloads = fx.model.payloads
            self.assertEqual(len(payloads), 4)
            for payload in payloads:
                self.assertEqual(payload['instructions'], 'INSTRUCTIONS')
                self.assertEqual([tool['name'] for tool in payload['tools']],
                                 ['python_exec', 'observe', 'inspect', 'update_plan', 'finish'])
                self.assertIs(payload['store'], False)
                self.assertIs(payload['parallel_tool_calls'], False)
                self.assertEqual(payload['include'], ['reasoning.encrypted_content'])
                self.assertEqual(payload['context_management'],
                                 [{'type': 'compaction', 'compact_threshold': 200000}])
                self.assertEqual(payload['prompt_cache_options'], {'ttl': '30m'})
            first = payloads[0]['input']
            self.assertEqual(len(first), 1)
            self.assertIn('Episode start.', user_texts(payloads[0]))
            self.assertEqual(len(image_urls(payloads[0])), 3)
            self.assertTrue(all(url.startswith('data:image/jpeg;base64,') for url in image_urls(payloads[0])))
            # The reasoning item is carried forward with its encrypted content.
            self.assertTrue(any(item.get('type') == 'reasoning' and item.get('encrypted_content')
                                for item in payloads[1]['input']))
            self.assertIn('frame_000000', outputs_for(payloads[1], observe['call_id']))
            moved = outputs_for(payloads[2], move['call_id'])
            self.assertTrue(re.match(r'#1 [0-9a-f]{8} move L Δ\(\+0\.0,\+0\.0,\+10\.0\)mm world', moved), moved)
            self.assertEqual(outputs_for(payloads[3], plan['call_id']), 'Plan updated.')
            self.assertEqual(json.loads((fx.workspace / 'PLAN.json').read_text())['plan'], PLAN)
            self.assertIn('finish', [request['method'] for request in fx.robot.requests])
            # Private files are 0600 and nothing holds the key.
            for name in ('session.json', 'events.jsonl', 'responses/response_0001.json',
                         'requests/request_0001.json.gz'):
                self.assertEqual(stat.S_IMODE((fx.output / name).stat().st_mode), 0o600, name)
            for path in fx.run_dir.rglob('*'):
                if path.is_file():
                    data = path.read_bytes()
                    if path.suffix == '.gz':
                        data = gzip.decompress(data)
                    self.assertNotIn(SECRET.encode(), data, str(path))
            # The request log: one record per call, the items with their image files, no image bytes.
            names = sorted(path.name for path in (fx.output / 'requests').iterdir())
            self.assertEqual(names, [f'request_{n:04d}.json.gz' for n in range(1, 5)])
            with gzip.open(fx.output / 'requests' / 'request_0002.json.gz', 'rt', encoding='utf-8') as stream:
                record = json.load(stream)
            self.assertEqual((record['model_call'], record['attempt'], record['kind']), (2, 1, 'model'))
            self.assertEqual(record['instructions_sha256'], hashlib.sha256(b'INSTRUCTIONS').hexdigest())
            self.assertEqual(record['instructions_chars'], len('INSTRUCTIONS'))
            self.assertEqual(record['tools'], ['python_exec', 'observe', 'inspect', 'update_plan', 'finish'])
            self.assertNotIn('input', record)
            self.assertNotIn('instructions', record)
            self.assertEqual(record['context_management'], [{'type': 'compaction', 'compact_threshold': 200000}])
            parts = [part for item in record['items'] if isinstance(item.get('content'), list)
                     for part in item['content'] if part.get('type') == 'input_image']
            self.assertTrue(parts)
            self.assertTrue(all('local_image' in part and 'image_url' not in part for part in parts))
            self.assertTrue(all(Path(part['local_image']).is_file() for part in parts))
            self.assertEqual([item['type'] for item in record['items'] if item.get('type') == 'function_call'],
                             ['function_call'])
            summary = json.loads((fx.output / 'session_summary.json').read_text())
            self.assertEqual(summary['stats']['tools'], {'observe': 1, 'python_exec': 1, 'update_plan': 1,
                                                         'finish': 1})
            self.assertEqual(summary['stats']['action_calls'], 2)
            self.assertTrue(list((fx.workspace / '.context_archives').glob('window_*.json')))
            with self.assertRaises(ValueError):
                fx.run(resume=True)
        finally:
            fx.close()

    def test_invalid_arguments_and_unavailable_tools_are_errors_for_the_model(self):
        bad_json = {**call('observe', cameras=None), 'arguments': '{not json'}
        wrong = call('observe', cameras=['cam_top'])
        unavailable = call('plan_next_episode', decision='end', layout_id=None, replay_to=None, handoff='x')
        finish = call('finish', summary='s', self_assessment='unclear')
        fx = LoopFixture([response(bad_json), response(wrong), response(unavailable), response(finish)])
        try:
            fx.run()
            payloads = fx.model.payloads
            self.assertIn('not valid JSON', outputs_for(payloads[1], bad_json['call_id']))
            self.assertIn('cameras must be', outputs_for(payloads[2], wrong['call_id']))
            self.assertIn('not available', outputs_for(payloads[3], unavailable['call_id']))
            self.assertTrue(outputs_for(payloads[3], unavailable['call_id']).startswith('[tool error]'))
        finally:
            fx.close()

    def test_second_text_only_reply_finishes_an_evaluation(self):
        fx = LoopFixture([response(message('I think it is done.')), response(message('Really done.'))])
        try:
            result = fx.run()
            self.assertEqual(result['outcome']['ended_by'], 'text')
            self.assertEqual(result['outcome']['self_assessment'], 'unclear')
            self.assertIn('Really done.', result['outcome']['summary'])
            self.assertTrue(any(text.endswith('Another reply without a tool call ends the episode.')
                                for text in user_texts(fx.model.payloads[1])))
            self.assertIn('finish', [request['method'] for request in fx.robot.requests])
        finally:
            fx.close()

    def test_environment_end_completes_an_evaluation(self):
        move = python('robot.arm("left").move_by(dz_m=0.05, speed_m_s=0.1)')
        fx = LoopFixture([response(move)], robot_options={'end_after_steps': 5, 'step_limit': 600})
        try:
            result = fx.run()
            self.assertEqual(result['outcome']['ended_by'], 'environment')
            self.assertEqual(len(fx.model.payloads), 1)
        finally:
            fx.close()

    def test_budget_reminder_and_plan_echo(self):
        steps = [response(call('update_plan', plan=PLAN, explanation=None))]
        steps += [response(python('robot.arm("left").move_by(dz_m=0.01, speed_m_s=0.1)')) for _ in range(10)]
        steps.append(response(call('finish', summary='s', self_assessment='fail')))
        fx = LoopFixture(steps, robot_options={'step_limit': 16})
        try:
            fx.run()
            texts = [text for payload in fx.model.payloads for text in user_texts(payload)]
            self.assertIn('Physical steps remaining: 6 of 16.', texts)
            self.assertIn('Physical steps remaining: 1 of 16.', texts)
            self.assertTrue(any(text.startswith('Plan (revise with update_plan):') for text in texts))
        finally:
            fx.close()


class DevelopmentEpisodeTest(unittest.TestCase):
    def test_finish_leads_to_consolidation_in_the_same_session(self):
        decisions = []

        def plan_next(args):
            decisions.append(args)
            return 'Next episode: layout 3.'
        early = call('plan_next_episode', decision='end', layout_id=None, replay_to=None, handoff='x')
        finish = call('finish', summary='Explored the grasp.', self_assessment='fail')
        moved = python('robot.arm("left").move_by(dz_m=0.01)')
        refinish = call('finish', summary='again', self_assessment='fail')
        decide = call('plan_next_episode', decision='switch_layout', layout_id=3, replay_to=None,
                      handoff='Try layout 3 with a side grasp.')
        fx = LoopFixture([response(early), response(finish), response(moved), response(refinish), response(decide)],
                         mode='development', hooks={'plan_next_episode': plan_next})
        try:
            result = fx.run()
            payloads = fx.model.payloads
            self.assertIn('call finish first', outputs_for(payloads[1], early['call_id']))
            texts = user_texts(payloads[2])
            self.assertTrue(any(text.startswith('You called finish. The robot can no longer move') and
                                text.endswith('Update your knowledge, then call plan_next_episode.')
                                for text in texts))
            self.assertIn('episode_already_ended', outputs_for(payloads[3], moved['call_id']))
            self.assertIn('already ended', outputs_for(payloads[4], refinish['call_id']))
            self.assertEqual(result['decision']['layout_id'], 3)
            self.assertEqual(decisions[0]['handoff'], 'Try layout 3 with a side grasp.')
            self.assertEqual(result['outcome']['ended_by'], 'finish')
            names = {tuple(tool['name'] for tool in payload['tools']) for payload in payloads}
            self.assertEqual(len(names), 1)
            self.assertIn('plan_next_episode', next(iter(names)))
        finally:
            fx.close()

    def test_rejected_decision_is_returned_to_the_model(self):
        def plan_next(args):
            if args['decision'] == 'reset_same' and args['replay_to'] == 'nonexistent':
                raise ValueError('replay_to must name a command of this episode')
            return 'ok'
        finish = call('finish', summary='s', self_assessment='partial')
        bad = call('plan_next_episode', decision='reset_same', layout_id=None, replay_to='nonexistent', handoff='h')
        good = call('plan_next_episode', decision='end', layout_id=None, replay_to=None, handoff='h')
        fx = LoopFixture([response(finish), response(bad), response(good)], mode='development',
                         hooks={'plan_next_episode': plan_next})
        try:
            result = fx.run()
            self.assertIn('replay_to must name a command', outputs_for(fx.model.payloads[2], bad['call_id']))
            self.assertEqual(result['decision']['decision'], 'end')
        finally:
            fx.close()

    def test_the_first_end_gets_the_readiness_review_once(self):
        decided = []
        hooks = {'plan_next_episode': lambda args: decided.append(args['decision']) or 'Decision recorded.',
                 'end_review': lambda state: f"REVIEW after call {state['calls']}"}
        finish = call('finish', summary='s', self_assessment='partial')
        end = call('plan_next_episode', decision='end', layout_id=None, replay_to=None, handoff='h')
        switch = call('plan_next_episode', decision='switch_layout', layout_id=3, replay_to=None, handoff='h2')
        fx = LoopFixture([response(finish), response(end), response(switch)], mode='development', hooks=hooks)
        try:
            result = fx.run()
            self.assertEqual(outputs_for(fx.model.payloads[2], end['call_id']), 'REVIEW after call 2')
            self.assertEqual(decided, ['switch_layout'])  # the reviewed end was not recorded as a decision
            self.assertEqual(result['decision']['decision'], 'switch_layout')
            self.assertEqual(result['end_review']['outcome'], 'switch_layout')
            self.assertEqual(result['end_review']['text'], 'REVIEW after call 2')
            self.assertIn('end_review', [event['event'] for event in fx.events()])
        finally:
            fx.close()
        # A second end confirms; a session shows the review only once, even after other tool calls.
        decided.clear()
        end2 = call('plan_next_episode', decision='end', layout_id=None, replay_to=None, handoff='h')
        end3 = call('plan_next_episode', decision='end', layout_id=None, replay_to=None, handoff='final')
        fx = LoopFixture([response(call('finish', summary='s', self_assessment='partial')), response(end2),
                          response(python('print(2)')), response(end3)], mode='development', hooks=hooks)
        try:
            result = fx.run()
            self.assertEqual(result['status'], 'completed')
            self.assertEqual(decided, ['end'])
            self.assertEqual(result['decision']['handoff'], 'final')
            self.assertEqual(result['end_review']['outcome'], 'end confirmed')
        finally:
            fx.close()

    def test_other_code_with_the_same_error_is_not_the_same_failure(self):
        from mibot_rua.runtime.loop import failure_signature
        error = 'KnowledgeError: the skill body has 8319 characters; the limit is 8000'
        self.assertNotEqual(failure_signature('python_exec', error, {'code': 'write_skill(a)', 'timeout_s': 60}),
                            failure_signature('python_exec', error, {'code': 'write_skill(b)', 'timeout_s': 60}))
        self.assertEqual(failure_signature('python_exec', error, {'code': 'write_skill(a)\n', 'timeout_s': 60}),
                         failure_signature('python_exec', error, {'code': '  write_skill(a)', 'timeout_s': 30}))
        # finish's summary is free text: another summary is still the same failing call.
        self.assertEqual(failure_signature('finish', 'x', {'summary': 'a', 'self_assessment': 'fail'}),
                         failure_signature('finish', 'x', {'summary': 'b', 'self_assessment': 'fail'}))

    def test_a_stuck_curation_session_ends_and_a_wedged_robot_stops(self):
        stuck = [python('raise ValueError("no")') for _ in range(3)]
        fx = LoopFixture([response(call) for call in stuck], mode=None, profile='curation')
        try:
            result = fx.run()
            self.assertEqual(result['status'], 'completed')
            self.assertEqual(result['end']['ended_by'], 'repeated_failure')
            self.assertIn('python_exec failed the same way 3 times in a row', result['end']['summary'])
        finally:
            fx.close()
        # finish and observe failing with different texts, without a working robot reply in between.
        texts = iter(['alpha', 'beta', 'gamma', 'delta', 'epsilon', 'zeta', 'eta'])

        class Wedged:
            def __init__(self, worker):
                self.worker = worker

            def call(self, method, params=None, timeout=120):
                if method in ('finish', 'observe') and getattr(self, 'started', False):
                    from mibot_rua.runtime.worker import RequestError
                    raise RequestError(f'service wedged: {next(texts)}')
                if method == 'observe':
                    self.started = True
                return self.worker.call(method, params, timeout)

            def __getattr__(self, name):
                return getattr(self.worker, name)
        steps = []
        for _ in range(3):
            steps += [response(call('finish', summary='s', self_assessment='unclear')),
                      response(call('observe', cameras=None))]
        fx = LoopFixture(steps, worker_wrapper=Wedged)
        try:
            with self.assertRaises(NeedsAttention) as caught:
                fx.run()
            self.assertEqual(caught.exception.reason, 'repeated_failure')
            self.assertIn('the robot service failed 6 times without a working reply', str(caught.exception))
        finally:
            fx.close()

    def test_transport_failures_stop_and_refused_arguments_are_the_models_own(self):
        from mibot_rua.runtime.worker import RequestError

        class Transport:
            """python_exec fails on the robot service's transport; finish fails too."""
            def __init__(self, worker):
                self.worker = worker

            def python_exec(self, code, timeout_s):
                return {'text': "RuntimeError: Request outcome uncertain; query robot.status('c1a2b3c4') before "
                                'retrying: timed out', 'is_error': True, 'images': []}

            def call(self, method, params=None, timeout=120):
                if method == 'finish':
                    raise RequestError('service wedged')
                return self.worker.call(method, params, timeout)

            def __getattr__(self, name):
                return getattr(self.worker, name)
        fx = LoopFixture([response(python('robot.arm("left").move_by(dz_m=0.01)')) for _ in range(3)],
                         robot_options={'step_limit': 600}, worker_wrapper=Transport)
        try:
            with self.assertRaises(NeedsAttention) as caught:  # an evaluation stopped this way is run again
                fx.run()
            self.assertEqual(caught.exception.reason, 'repeated_failure')
        finally:
            fx.close()
        # A model failure whose harness finish then fails also stops: the attempt cannot be ended and scored.
        class FinishFails(Transport):
            def python_exec(self, code, timeout_s):
                return self.worker.python_exec(code, timeout_s)
        fx = LoopFixture([response(python('raise ValueError("mine")')) for _ in range(3)],
                         robot_options={'step_limit': 600}, worker_wrapper=FinishFails)
        try:
            with self.assertRaises(NeedsAttention) as caught:
                fx.run()
            self.assertIn('finishing the attempt failed too', str(caught.exception))
        finally:
            fx.close()
        # observe with a camera the tool refuses, three times: the model's own failure, so the attempt just ends.
        bad = [call('observe', cameras=['cam_nose']) for _ in range(3)]
        fx = LoopFixture([response(item) for item in bad], robot_options={'step_limit': 600})
        try:
            result = fx.run()
            self.assertEqual(result['status'], 'completed')
            self.assertEqual(result['outcome']['ended_by'], 'repeated_failure')
            self.assertEqual(result['outcome']['tool'], 'observe')
        finally:
            fx.close()

    def test_a_review_that_cannot_be_built_still_comes_once(self):
        def broken(state):
            raise ValueError('corrupt handoff.json')
        end = call('plan_next_episode', decision='end', layout_id=None, replay_to=None, handoff='first')
        confirm = call('plan_next_episode', decision='end', layout_id=None, replay_to=None, handoff='second')
        fx = LoopFixture([response(call('finish', summary='s', self_assessment='partial')), response(end),
                          response(confirm)], mode='development',
                         hooks={'plan_next_episode': lambda args: 'ok', 'end_review': broken})
        try:
            result = fx.run()
            self.assertTrue(outputs_for(fx.model.payloads[2], end['call_id']).startswith('End is not recorded yet'))
            self.assertEqual(result['end_review']['first_end']['handoff'], 'first')
            self.assertEqual(result['end_review']['outcome'], 'end confirmed')
            self.assertEqual(result['decision']['handoff'], 'second')
        finally:
            fx.close()

    def test_failures_with_other_ids_or_numbers_count_as_the_same(self):
        from mibot_rua.runtime.loop import failure_signature
        first = failure_signature('finish', "finish failed: RuntimeError: {'id': 'c1a2b3c4', 'step': 12, 'wall': 3.5}")
        second = failure_signature('finish', "finish failed: RuntimeError: {'id': 'd9e8f7a6', 'step': 13, 'wall': 4.1}")
        self.assertEqual(first, second)
        self.assertNotEqual(first, failure_signature('observe', "finish failed: RuntimeError: {'id': 'c1a2b3c4'}"))
        self.assertNotEqual(failure_signature('python_exec', 'NameError: x'), failure_signature('python_exec',
                                                                                               'NameError: y'))
        self.assertNotEqual(failure_signature('python_exec', "NameError: name 'cam1' is not defined"),
                            failure_signature('python_exec', "NameError: name 'cam2' is not defined"))

    def test_environment_end_moves_to_consolidation(self):
        move = python('robot.arm("left").move_by(dz_m=0.05, speed_m_s=0.1)')
        decide = call('plan_next_episode', decision='end', layout_id=None, replay_to=None, handoff='h')
        fx = LoopFixture([response(move), response(decide)], mode='development',
                         robot_options={'end_after_steps': 5})
        try:
            result = fx.run()
            self.assertEqual(result['outcome']['ended_by'], 'environment')
            self.assertTrue(any(text.startswith('The environment ended the episode.')
                                for text in user_texts(fx.model.payloads[1])))
            self.assertEqual(result['decision']['decision'], 'end')
        finally:
            fx.close()

    def test_text_only_twice_pauses_and_resume_continues(self):
        finish = call('finish', summary='s', self_assessment='unclear')
        decide = call('plan_next_episode', decision='end', layout_id=None, replay_to=None, handoff='h')
        fx = LoopFixture([response(message('thinking')), response(message('still thinking')),
                          response(finish), response(decide)], mode='development')
        try:
            result = fx.run()
            self.assertEqual(result['status'], 'paused')
            self.assertEqual(fx.state()['phase'], 'paused')
            result = fx.run(resume=True)
            self.assertEqual(result['status'], 'completed')
            texts = user_texts(fx.model.payloads[2])
            self.assertTrue(any(text.startswith('The harness restarted.') for text in texts))
            self.assertTrue(any('| frame_000000' in text for text in texts))
        finally:
            fx.close()

    def test_failure_and_experience_reminders(self):
        log_fail = python('log_experience("Closed on the cup rim; it tipped.", "fail")')
        moves = [python('robot.arm("left").move_by(dz_m=0.001)') for _ in range(10)]
        finish = call('finish', summary='s', self_assessment='fail')
        decide = call('plan_next_episode', decision='end', layout_id=None, replay_to=None, handoff='h')
        fx = LoopFixture([response(log_fail)] + [response(m) for m in moves] + [response(finish), response(decide)],
                         mode='development')
        try:
            fx.run()
            texts = [text for payload in fx.model.payloads for text in user_texts(payload)]
            self.assertTrue(any(text.startswith('You recorded a failure.') for text in texts))
            self.assertTrue(any(text.startswith('You have run 10 robot actions since your last log_experience')
                                for text in texts))
        finally:
            fx.close()


class ContextManagementTest(unittest.TestCase):
    def test_server_compaction_keeps_the_call_and_reattaches_state(self):
        plan = call('update_plan', plan=PLAN, explanation=None)
        define = python('import math\nlift_z = 0.812\ncam = [[1, 0], [0, 1]]\n'
                        'def ray(u, v, depth=1.0):\n    return u, v, depth\nprint("defined")')
        compacted_call = python('print("after compaction")')
        finish = call('finish', summary='s', self_assessment='unclear')
        first_compaction, second_compaction = compaction(), compaction()
        fx = LoopFixture([response(plan), response(define), response(first_compaction, compacted_call,
                                                                      second_compaction, input_tokens=210000),
                          response(finish)])
        try:
            fx.run()
            del fx.model.payloads[1]  # the call that defined names
            last = fx.model.payloads[2]['input']
            self.assertEqual(last[0], second_compaction)
            self.assertEqual(last[1]['call_id'], compacted_call['call_id'])
            self.assertEqual(last[2]['type'], 'function_call_output')
            self.assertIn('after compaction', last[2]['output'])
            texts = user_texts(fx.model.payloads[2])
            self.assertTrue(texts[0].startswith('Earlier context was compacted'))
            self.assertTrue(any(text.startswith('Plan (revise with update_plan):') for text in texts))
            # The Python session outlives the compaction: what the model defined is listed.
            self.assertIn('Your Python session was not reset: these names you defined still hold their values (print '
                          "them to check): lift_z = 0.812; cam: list of 2; ray(u, v, depth=1.0); modules: math",
                          texts)
            self.assertEqual(len(image_urls(fx.model.payloads[2])), 3)
            self.assertFalse(any(item.get('type') == 'reasoning' for item in last))
            state = fx.state()
            self.assertEqual(state['stats']['compactions_server'], 1)
            self.assertFalse(state['local_fallback'])
            archives = sorted((fx.workspace / '.context_archives').glob('window_*.json'))
            first_archive = json.loads(archives[0].read_text())
            self.assertEqual(first_archive['reason'], 'server_compaction')
            self.assertNotIn('opaque-compaction', archives[0].read_text())
        finally:
            fx.close()

    def test_rejected_server_compaction_falls_back_to_local_compaction(self):
        rejected = (400, {'error': {'type': 'invalid_request_error', 'param': 'context_management',
                                    'message': 'Unknown parameter: context_management'}})
        observe = call('observe', cameras=['cam_head'])
        finish = call('finish', summary='s', self_assessment='unclear')
        fx = LoopFixture([rejected, response(observe, input_tokens=250000),
                          response(message('Summary: observed the scene at frame_000000.')),
                          response(finish)])
        try:
            fx.run()
            payloads = fx.model.payloads
            self.assertIn('context_management', payloads[0])
            self.assertNotIn('context_management', payloads[1])
            summary_request = payloads[2]
            self.assertEqual(summary_request['tool_choice'], 'none')
            self.assertIn('Write a handoff summary', user_texts(summary_request)[-1])
            rebuilt = payloads[3]
            texts = user_texts(rebuilt)
            self.assertTrue(texts[0].startswith('Earlier context was compacted locally'))
            self.assertIn('Summary: observed the scene', texts[0])
            self.assertTrue(any('[observe ' in text and 'frame_000000' in text for text in texts))
            self.assertFalse(any(item.get('type') in ('function_call', 'function_call_output')
                                 for item in rebuilt['input']))
            self.assertEqual(fx.state()['stats']['compactions_local'], 1)
        finally:
            fx.close()

    def test_missing_server_compaction_switches_to_local_fallback(self):
        observe = call('observe', cameras=['cam_head'])
        finish = call('finish', summary='s', self_assessment='unclear')
        fx = LoopFixture([response(observe, input_tokens=260000), response(message('Summary.')),
                          response(finish)])
        try:
            fx.run()
            self.assertTrue(fx.state()['local_fallback'])
            self.assertEqual(fx.model.payloads[1]['tool_choice'], 'none')
        finally:
            fx.close()

    def test_the_fallback_starts_before_the_long_context_price_step(self):
        observe = call('observe', cameras=['cam_head'])
        finish = call('finish', summary='s', self_assessment='unclear')
        # 1.2 x 260k would be 312k, above the provider's 272k long-context step, so the fallback starts there.
        fx = LoopFixture([response(observe, input_tokens=280000), response(message('Summary.')),
                          response(finish)], config={'compact_threshold': 260000})
        try:
            fx.run()
            self.assertEqual(fx.model.payloads[0]['context_management'][0]['compact_threshold'], 260000)
            self.assertTrue(fx.state()['local_fallback'])
            self.assertIn('8. Numbers you computed in code and still need', user_texts(fx.model.payloads[1])[-1])
        finally:
            fx.close()

    def test_ineffective_server_compaction_switches_to_local_compaction(self):
        observe = call('observe', cameras=['cam_head'])
        again = call('observe', cameras=['cam_head'])
        finish = call('finish', summary='s', self_assessment='unclear')
        fx = LoopFixture([response(compaction(), observe, compaction(), input_tokens=205000),
                          response(compaction(), again, compaction(), input_tokens=201000),
                          response(message('Summary.')), response(finish)])
        try:
            fx.run()
            state = fx.state()
            self.assertTrue(state['local_fallback'])
            self.assertEqual(state['stats']['compactions_local'], 1)
            self.assertEqual(fx.model.payloads[2]['tool_choice'], 'none')
            self.assertNotIn('context_management', fx.model.payloads[3])
            self.assertTrue(any(e['event'] == 'server_compaction_ineffective' for e in fx.events()))
        finally:
            fx.close()

    def test_old_images_are_evicted_in_one_batch(self):
        steps = [response(call('observe', cameras=['cam_head'])) for _ in range(12)]
        steps.append(response(call('finish', summary='s', self_assessment='unclear')))
        fx = LoopFixture(steps)
        try:
            fx.run()
            counts = [len(image_urls(payload)) for payload in fx.model.payloads]
            # Opening (3 images) + one image per observe; at 13 carriers only the last 3 keep images.
            self.assertEqual(counts[:12], [3 + i for i in range(12)])
            self.assertEqual(counts[12], 3)
            self.assertTrue(any('omitted to save context' in text for text in user_texts(fx.model.payloads[12])))
        finally:
            fx.close()


class ImageLimitTest(unittest.TestCase):
    """The API refuses more than 50 images per request."""

    def test_many_images_per_call_are_capped_and_evicted_by_count(self):
        show = python('import numpy as np\nfor i in range(20):\n'
                      '    display_image(np.full((8, 8, 3), i * 10, dtype=np.uint8), f"frame {i}")')
        steps = [response(dict(show, call_id=f'show{n}')) for n in range(3)]
        steps.append(response(call('finish', summary='s', self_assessment='unclear')))
        fx = LoopFixture(steps)
        try:
            fx.run()
            counts = [len(image_urls(payload)) for payload in fx.model.payloads]
            # Opening 3; each call shows its last 16 of 20; at 51 > 48 only the newest message keeps images.
            self.assertEqual(counts, [3, 19, 35, 16])
            self.assertTrue(all(count <= 48 for count in counts))
            self.assertIn('The first 4 image(s) of this call are not shown',
                          outputs_for(fx.model.payloads[1], 'show0'))
            evicted = [e for e in fx.events() if e['event'] == 'images_evicted']
            self.assertTrue(evicted)
            for event in evicted:  # the eviction names the files (frame/camera or tool_images/hash), as many as it counts
                self.assertEqual(len(event['files']), event['images'])
                self.assertTrue(all(name.count('/') == 1 and name.endswith('.png') for name in event['files']))
            self.assertEqual(context.evicted_files(['a/x.png', 'b/y.png', 'a/x.png'], ['a/x.png']),
                             ['b/y.png', 'a/x.png'])
        finally:
            fx.close()

    def test_eviction_keeps_the_newest_message_and_a_bounded_total(self):
        def carrier(n):
            return {'role': 'user', 'content': [{'type': 'input_image', 'image_url': 'x'} for _ in range(n)]}
        items = [carrier(5) for _ in range(11)]  # 55 images in 11 messages: under the message trigger
        self.assertEqual(context.evict_images(items), 45)
        self.assertEqual([context.image_count(item) for item in items], [0] * 9 + [5, 5])
        items = [carrier(4) for _ in range(12)]  # 48 images: at the limit, not above it
        self.assertEqual(context.evict_images(items), 0)
        items = [carrier(3), carrier(16), carrier(16), carrier(16)]
        context.evict_images(items)
        self.assertEqual([context.image_count(item) for item in items], [0, 0, 0, 16])
        few = [carrier(2) for _ in range(5)]
        self.assertEqual(context.evict_images(few), 0)


REFUSED = (400, {'error': {'type': 'upstream_error', 'code': '400', 'message': 'Request Error',
                           'param': json.dumps({'error': {'message': 'Image processing blocked due to content policy '
                                                                     'violation.', 'type': 'invalid_request_error',
                                                          'param': 'input', 'code': 'content_policy_violation'}})}})


class RefusedImageTest(unittest.TestCase):
    """A content filter refusing a camera frame must not end the episode."""

    def test_the_newest_images_are_withheld_and_the_session_continues(self):
        move = python('display(robot.arm("left").move_by(dz_m=0.01))')
        finish = call('finish', summary='s', self_assessment='unclear')
        fx = LoopFixture([response(move), REFUSED, response(finish)])
        try:
            fx.run()
            state = fx.state()
            self.assertEqual(state['stats']['images_withheld'], 3)
            self.assertEqual(state['outcome']['ended_by'], 'finish')
            last = fx.model.payloads[-1]
            self.assertTrue(any('withheld: the image service refused them' in text for text in user_texts(last)))
            self.assertEqual(len(image_urls(last)), 3)  # the opening frame is still shown
            self.assertEqual(len(fx.model.payloads), 3)  # move, refused, then the same request without them
            self.assertEqual(len(image_urls(fx.model.payloads[1])), 6)
            self.assertTrue(any(e['event'] == 'images_withheld' for e in fx.events()))
            # The repeated attempt of call 2 is logged as its second attempt.
            self.assertEqual(sorted(path.name for path in (fx.output / 'requests').iterdir()),
                             ['request_0001.json.gz', 'request_0002.json.gz', 'request_0002_a2.json.gz'])
        finally:
            fx.close()

    def test_refused_images_are_a_permanent_bad_request(self):
        from mibot_rua.runtime.client import ResponsesClient, image_refused
        detail = REFUSED[1]['error']
        self.assertTrue(image_refused(detail))
        self.assertTrue(ResponsesClient._permanent(detail))
        self.assertFalse(image_refused({'type': 'upstream_error', 'code': '400',
                                        'param': 'Connection prematurely closed BEFORE response'}))
        self.assertFalse(ResponsesClient._permanent({'type': 'upstream_error', 'code': '400',
                                                     'param': 'Connection prematurely closed BEFORE response'}))


TOO_MANY_IMAGES = (400, {'error': {'type': 'invalid_request_error', 'code': None, 'param': 'input',
                                   'message': 'Invalid request: the maximum number of images allowed is 50.'}})


class ImageCountTest(unittest.TestCase):
    """A request refused for its number of images is repeated with fewer images, never by replaying a tool."""

    def test_the_refusal_is_recognized_also_when_a_gateway_wraps_it(self):
        from mibot_rua.runtime.loop import image_count_refused
        self.assertTrue(image_count_refused(TOO_MANY_IMAGES[1]['error']))
        wrapped = {'type': 'upstream_error', 'code': '400', 'message': 'Request Error',
                   'param': json.dumps({'error': {'message': 'Number of images (56) exceeds the maximum number of '
                                                             'images (50).'}})}
        self.assertTrue(image_count_refused(wrapped))
        self.assertFalse(image_count_refused(REFUSED[1]['error']))

    def test_older_images_are_dropped_and_only_the_request_is_repeated(self):
        move = python('display(robot.arm("left").move_by(dz_m=0.01))')
        finish = call('finish', summary='s', self_assessment='unclear')
        fx = LoopFixture([response(move), TOO_MANY_IMAGES, response(finish)])
        try:
            fx.run()
            state = fx.state()
            self.assertEqual(state['outcome']['ended_by'], 'finish')
            self.assertEqual(len(image_urls(fx.model.payloads[1])), 6)  # the opening frame and the move's
            self.assertEqual(len(image_urls(fx.model.payloads[2])), 3)  # only the newest message keeps them
            self.assertTrue(any('omitted to save context' in text for text in user_texts(fx.model.payloads[2])))
            self.assertEqual([r['method'] for r in fx.robot.requests].count('move'), 1)
            self.assertFalse(state['local_fallback'])
            self.assertTrue(any(e['event'] == 'image_count_refused' and e.get('images_evicted') == 3
                                for e in fx.events()))
        finally:
            fx.close()

    def test_otherwise_the_window_is_rebuilt_once_by_a_local_compaction_without_images(self):
        finish = call('finish', summary='s', self_assessment='unclear')
        fx = LoopFixture([TOO_MANY_IMAGES, response(message('Summary: nothing done yet at frame_000000.')),
                          response(finish)])
        try:
            fx.run()
            state = fx.state()
            summary_request = fx.model.payloads[1]
            self.assertEqual(summary_request['tool_choice'], 'none')
            self.assertEqual(image_urls(summary_request), [])
            self.assertTrue(any('omitted to save context' in text for text in user_texts(summary_request)))
            self.assertTrue(user_texts(fx.model.payloads[2])[0].startswith('Earlier context was compacted locally'))
            self.assertTrue(state['local_fallback'])
            self.assertTrue(state['image_count_rebuilt'])
            self.assertEqual(state['stats']['compactions_local'], 1)
            self.assertEqual(state['outcome']['ended_by'], 'finish')
        finally:
            fx.close()

    def test_a_refusal_that_remains_after_the_rebuild_needs_attention(self):
        fx = LoopFixture([TOO_MANY_IMAGES, response(message('Summary: nothing done yet.')), TOO_MANY_IMAGES])
        try:
            with self.assertRaises(NeedsAttention) as caught:
                fx.run()
            self.assertEqual(caught.exception.reason, 'model_request')
            self.assertEqual(len(fx.model.payloads), 3)
        finally:
            fx.close()


class RecoveryTest(unittest.TestCase):
    def test_incomplete_responses_are_retried_then_stop_safely(self):
        incomplete = response(message('partial'), status='incomplete', reason='max_output_tokens')
        finish = call('finish', summary='s', self_assessment='unclear')
        fx = LoopFixture([incomplete, incomplete, response(finish)])
        try:
            result = fx.run()
            self.assertEqual(result['status'], 'completed')
            tokens = [payload['max_output_tokens'] for payload in fx.model.payloads]
            self.assertEqual(tokens, [32768, 65536, 128000])
        finally:
            fx.close()
        fx = LoopFixture([incomplete] * 3 + [response(finish)])
        try:
            with self.assertRaises(NeedsAttention) as caught:
                fx.run()
            self.assertEqual(caught.exception.reason, 'incomplete')
            self.assertEqual(fx.state()['phase'], 'needs_attention')
            self.assertEqual([r['method'] for r in fx.robot.requests].count('finish'), 0)
            result = fx.run(resume=True)
            self.assertEqual(result['outcome']['ended_by'], 'finish')
        finally:
            fx.close()

    def test_interrupted_tool_is_reported_not_rerun(self):
        class Interrupting:
            def __init__(self, worker):
                self.worker = worker

            def call(self, *args, **kwargs):
                return self.worker.call(*args, **kwargs)

            def python_exec(self, code, timeout_s):
                reply = self.worker.python_exec(code, timeout_s)
                if 'move_by' in code and not state['interrupted']:
                    state['interrupted'] = True
                    raise KeyboardInterrupt('operator stop')
                return reply

            def close(self):
                self.worker.close()
        state = {'interrupted': False}
        move = python('robot.arm("left").move_by(dz_m=0.01)')
        finish = call('finish', summary='s', self_assessment='unclear')
        fx = LoopFixture([response(move), response(finish)], worker_wrapper=Interrupting)
        try:
            with self.assertRaises(KeyboardInterrupt):
                fx.run()
            saved = fx.state()
            self.assertEqual(saved['pending_tools'], [move['call_id']])
            self.assertEqual(saved['error']['reason'], 'interrupted')
            moves = [r for r in fx.robot.requests if r['method'] == 'move']
            result = fx.run(resume=True)
            self.assertEqual(result['status'], 'completed')
            self.assertEqual(len([r for r in fx.robot.requests if r['method'] == 'move']), len(moves))
            output = outputs_for(fx.model.payloads[-1], move['call_id'])
            self.assertIn('interrupted when the harness stopped', output)
            self.assertIn('robot.history', output)
        finally:
            fx.close()

    def test_worker_crash_restarts_the_worker(self):
        crash = python('import os\nos._exit(3)')
        check = python('print(sorted(k for k in globals() if not k.startswith("__")))')
        finish = call('finish', summary='s', self_assessment='unclear')
        fx = LoopFixture([response(python('marker = 1')), response(crash), response(check), response(finish)])
        try:
            result = fx.run()
            self.assertEqual(result['stats']['worker_restarts'], 1)
            crashed = outputs_for(fx.model.payloads[2], crash['call_id'])
            self.assertIn('Python worker failed', crashed)
            self.assertNotIn('marker', outputs_for(fx.model.payloads[3], check['call_id']))
            self.assertEqual(len(fx.workers), 2)
        finally:
            fx.close()

    def test_quota_and_protocol_errors_stop_the_session(self):
        quota = (403, {'error': {'code': 'pre_consume_token_quota_failed', 'message': 'quota'}})
        fx = LoopFixture([quota])
        try:
            with self.assertRaises(NeedsAttention) as caught:
                fx.run()
            self.assertEqual(caught.exception.reason, 'quota')
        finally:
            fx.close()
        duplicate = call('observe', cameras=None)
        fx = LoopFixture([response(duplicate, duplicate)])
        try:
            with self.assertRaises(NeedsAttention) as caught:
                fx.run()
            self.assertEqual(caught.exception.reason, 'protocol')
            self.assertEqual([r['method'] for r in fx.robot.requests].count('observe'), 1)  # the opening only
        finally:
            fx.close()
        fx = LoopFixture([response({'type': 'web_search_call', 'id': 'ws_1'})])
        try:
            with self.assertRaises(NeedsAttention) as caught:
                fx.run()
            self.assertIn('web_search_call', str(caught.exception))
        finally:
            fx.close()

    def test_existing_output_requires_resume(self):
        fx = LoopFixture([(500, {'error': {'message': 'down'}})])
        try:
            with self.assertRaises(NeedsAttention):
                fx.run()
            with self.assertRaises(ValueError):
                fx.run()
        finally:
            fx.close()


class RobustnessTest(unittest.TestCase):
    def test_a_worker_that_died_while_idle_is_restarted_and_the_call_reported_not_run(self):
        die = python('import os, threading\nthreading.Timer(0.1, lambda: os._exit(0)).start()')

        def later(payload):
            import time
            time.sleep(0.5)
            return response(probe)
        probe = python('print("hello")')
        finish = call('finish', summary='s', self_assessment='unclear')
        fx = LoopFixture([response(die), later, response(finish)])
        try:
            result = fx.run()
            self.assertEqual(result['stats']['worker_restarts'], 1)
            output = outputs_for(fx.model.payloads[2], probe['call_id'])
            self.assertIn('had stopped, so this python_exec call was not run', output)
            self.assertNotIn('uncertain', output)
        finally:
            fx.close()

    def test_crash_between_saving_a_response_and_running_its_call(self):
        observe = call('observe', cameras=None)
        finish = call('finish', summary='s', self_assessment='unclear')
        fx = LoopFixture([response(observe), response(finish)])
        original = Session._account
        try:
            def crash(self, *args, **kwargs):
                raise KeyboardInterrupt('crash after the response was saved')
            Session._account = crash
            with self.assertRaises(KeyboardInterrupt):
                fx.run()
            Session._account = original
            self.assertEqual(fx.state()['pending_tools'], [observe['call_id']])
            result = fx.run(resume=True)
            self.assertEqual(result['status'], 'completed')
            self.assertIn('was not run', outputs_for(fx.model.payloads[-1], observe['call_id']))
            self.assertEqual([r['method'] for r in fx.robot.requests].count('observe'), 2)  # opening + resume view
        finally:
            Session._account = original
            fx.close()

    def test_refusals_are_waited_out_when_the_session_asks(self):
        # The RoboDojo submission (wait_refusals): 401/403/404 and quota refusals wait like transient failures.
        keep = python('x = 41')
        show = python('print(x + 1)')
        finish = call('finish', summary='s', self_assessment='unclear')
        quota = (403, {'error': {'code': 'insufficient_user_quota', 'message': 'balance too low'}})
        key = (401, {'error': {'code': 'invalid_api_key', 'message': 'refused'}})
        model = (404, {'error': {'code': 'model_not_found', 'message': 'no such model'}})
        fx = LoopFixture([response(keep), quota, key, model, response(show), response(finish)], api_waits=(0, 0, 0),
                         wait_refusals=True)
        try:
            fx.run()
            self.assertEqual(outputs_for(fx.model.payloads[5], show['call_id']), '42')
            self.assertEqual(len(fx.workers), 1)
            waits = [e for e in fx.events() if e['event'] == 'model_api_wait']
            self.assertEqual([(e['status'], e['code'], e['wait'], e['of']) for e in waits],
                             [(403, 'insufficient_user_quota', 1, 3), (401, 'invalid_api_key', 2, 3),
                              (404, 'model_not_found', 3, 3)])
        finally:
            fx.close()
        # A successful call restores the waits: each later refusal gets the full list again.
        fx = LoopFixture([quota, response(keep), quota, response(finish)], api_waits=(0,), wait_refusals=True)
        try:
            fx.run()
            self.assertEqual([e['wait'] for e in fx.events() if e['event'] == 'model_api_wait'], [1, 1])
        finally:
            fx.close()
        # Pre-consume quota failures also wait (they stop the batch without wait_refusals).
        pre = (403, {'error': {'code': 'pre_consume_token_quota_failed', 'message': 'quota'}})
        fx = LoopFixture([pre, response(finish)], api_waits=(0,), wait_refusals=True)
        try:
            fx.run()
            self.assertEqual([e['status'] for e in fx.events() if e['event'] == 'model_api_wait'], [403])
        finally:
            fx.close()

    def test_refusals_stop_without_wait_refusals_or_once_the_waits_are_used(self):
        quota = (403, {'error': {'code': 'insufficient_user_quota', 'message': 'balance too low'}})
        key = (401, {'error': {'code': 'invalid_api_key', 'message': 'refused'}})
        for wait_refusals, steps, reason, waits in ((False, [quota], 'quota', 0), (False, [key], 'model_request', 0),
                                                    (True, [quota, quota], 'quota', 1),
                                                    (True, [key, key], 'model_request', 1)):
            fx = LoopFixture(steps, api_waits=(0,), wait_refusals=wait_refusals)
            try:
                with self.assertRaises(NeedsAttention) as caught:
                    fx.run()
                self.assertEqual(caught.exception.reason, reason, (wait_refusals, steps[0][0]))
                self.assertEqual(len([e for e in fx.events() if e['event'] == 'model_api_wait']), waits)
            finally:
                fx.close()

    def test_a_refused_reasoning_summary_is_dropped_for_the_session(self):
        keep = python('x = 1')
        finish = call('finish', summary='s', self_assessment='unclear')
        refused = (400, {'error': {'type': 'invalid_request_error', 'param': 'reasoning.summary',
                                   'code': 'unsupported_value',
                                   'message': 'Your organization must be verified to generate reasoning summaries.'}})
        fx = LoopFixture([refused, response(keep), response(finish)],
                         config={'reasoning_effort': 'xhigh', 'reasoning_summary': 'detailed'})
        try:
            fx.run()
            self.assertEqual([p['reasoning'] for p in fx.model.payloads],
                             [{'effort': 'xhigh', 'summary': 'detailed'}, {'effort': 'xhigh'}, {'effort': 'xhigh'}])
            self.assertEqual(len([e for e in fx.events() if e['event'] == 'reasoning_summary_refused']), 1)
        finally:
            fx.close()
        # Without the setting the same refusal stops the session, and so does an unrelated 400 that
        # merely mentions a summary.
        unrelated = (400, {'error': {'type': 'invalid_request_error', 'param': 'input[7].summary',
                                     'message': 'Invalid value for summary in a reasoning item.'}})
        for config, steps in (({'reasoning_effort': 'xhigh'}, [refused]),
                              ({'reasoning_effort': 'xhigh', 'reasoning_summary': 'detailed'}, [unrelated])):
            fx = LoopFixture(steps, config=config)
            try:
                with self.assertRaises(NeedsAttention):
                    fx.run()
                self.assertFalse(any(e['event'] == 'reasoning_summary_refused' for e in fx.events()))
            finally:
                fx.close()

    def test_a_refused_reasoning_summary_during_local_compaction_is_dropped(self):
        observe = call('observe', cameras=['cam_head'])
        finish = call('finish', summary='s', self_assessment='unclear')
        refused = (403, {'error': {'param': 'reasoning.summary', 'message': 'reasoning summaries are not available'}})
        fx = LoopFixture([response(observe, input_tokens=260000), refused, response(message('Summary.')),
                          response(finish)], config={'reasoning_effort': 'xhigh', 'reasoning_summary': 'detailed'})
        try:
            fx.run()
            compactions = [p for p in fx.model.payloads if p.get('tool_choice') == 'none']
            self.assertEqual([p['reasoning'] for p in compactions],
                             [{'effort': 'xhigh', 'summary': 'detailed'}, {'effort': 'xhigh'}])
            self.assertEqual(fx.model.payloads[-1]['reasoning'], {'effort': 'xhigh'})
            self.assertTrue(fx.state()['reasoning_summary_off'])  # saved, so a resumed session keeps it
            self.assertEqual(fx.state()['stats']['compactions_local'], 1)
        finally:
            fx.close()

    def test_reasoning_summaries_are_saved_and_passed_back_but_not_archived(self):
        summarised = dict(reasoning(), summary=[{'type': 'summary_text', 'text': 'SUMMARY-MARKER'}])
        keep = python('x = 41')
        finish = call('finish', summary='s', self_assessment='unclear')
        fx = LoopFixture([response(summarised, keep), response(finish)], config={'reasoning_summary': 'detailed'})
        try:
            fx.run()
            self.assertIn('SUMMARY-MARKER', (fx.output / 'responses' / 'response_0001.json').read_text())
            passed = [item for item in fx.model.payloads[1]['input'] if item.get('type') == 'reasoning']
            self.assertEqual(passed[0]['summary'], summarised['summary'])
            folder = fx.run_dir / 'archive'
            stem = context.archive_window(folder, [summarised, message('hi')], 'test', 1)
            self.assertNotIn('SUMMARY-MARKER', (folder / (stem + '.json')).read_text())
        finally:
            fx.close()

    def test_a_reasoning_summary_is_requested_only_when_configured(self):
        finish = call('finish', summary='s', self_assessment='unclear')
        for config, expected in (({'reasoning_effort': 'xhigh'}, {'effort': 'xhigh'}),
                                 ({'reasoning_effort': 'xhigh', 'reasoning_summary': 'auto'},
                                  {'effort': 'xhigh', 'summary': 'auto'})):
            fx = LoopFixture([response(finish)], config=config)
            try:
                fx.run()
                self.assertEqual(fx.model.payloads[0]['reasoning'], expected)
            finally:
                fx.close()

    def test_transient_api_failures_are_waited_out_in_the_same_worker(self):
        keep = python('x = 41')
        show = python('print(x + 1)')
        finish = call('finish', summary='s', self_assessment='unclear')
        fx = LoopFixture([response(keep), (503, {'error': {'message': 'busy'}}), response(show),
                          response(finish)], api_waits=(0, 0))
        try:
            fx.run()
            self.assertEqual(outputs_for(fx.model.payloads[3], show['call_id']), '42')
            self.assertEqual(len(fx.workers), 1)
            self.assertTrue(any(e['event'] == 'model_api_wait' for e in fx.events()))
        finally:
            fx.close()
        fx = LoopFixture([(400, {'error': {'type': 'invalid_request_error', 'message': 'bad'}})], api_waits=(0,))
        try:
            with self.assertRaises(NeedsAttention) as caught:
                fx.run()
            self.assertEqual(caught.exception.reason, 'model_request')
            self.assertEqual(len(fx.model.payloads), 1)
        finally:
            fx.close()

    def test_a_refusal_during_local_compaction_is_waited_out_when_the_session_asks(self):
        observe = call('observe', cameras=['cam_head'])
        finish = call('finish', summary='s', self_assessment='unclear')
        quota = (403, {'error': {'code': 'insufficient_user_quota', 'message': 'balance too low'}})
        fx = LoopFixture([response(observe, input_tokens=260000), quota, response(message('Summary.')),
                          response(finish)], api_waits=(0,), wait_refusals=True)
        try:
            fx.run()
            self.assertEqual(fx.state()['stats']['compactions_local'], 1)
            self.assertEqual([e['status'] for e in fx.events() if e['event'] == 'model_api_wait'], [403])
            self.assertEqual(len(fx.workers), 1)
        finally:
            fx.close()
        fx = LoopFixture([response(observe, input_tokens=260000), quota, quota], api_waits=(0,), wait_refusals=True)
        try:
            with self.assertRaises(NeedsAttention) as caught:
                fx.run()
            self.assertEqual(caught.exception.reason, 'quota')
        finally:
            fx.close()

    def test_a_transient_failure_of_local_compaction_is_waited_out(self):
        observe = call('observe', cameras=['cam_head'])
        finish = call('finish', summary='s', self_assessment='unclear')
        fx = LoopFixture([response(observe, input_tokens=260000), (503, {'error': {'message': 'busy'}}),
                          response(message('Summary.')), response(finish)], api_waits=(0, 0))
        try:
            fx.run()
            state = fx.state()
            self.assertEqual(state['stats']['compactions_local'], 1)
            self.assertEqual([p.get('tool_choice') for p in fx.model.payloads[1:3]], ['none', 'none'])
            self.assertTrue(any(e['event'] == 'model_api_wait' for e in fx.events()))
            self.assertEqual(len(fx.workers), 1)
        finally:
            fx.close()
        fx = LoopFixture([response(observe, input_tokens=260000),
                          (400, {'error': {'type': 'invalid_request_error', 'message': 'bad'}})], api_waits=(0,))
        try:
            with self.assertRaises(NeedsAttention) as caught:
                fx.run()
            self.assertEqual(caught.exception.reason, 'model_request')
        finally:
            fx.close()

    def test_compaction_after_a_call_keeps_its_reasoning(self):
        thought = reasoning()
        act = call('observe', cameras=['cam_head'])
        finish = call('finish', summary='s', self_assessment='unclear')
        last = compaction()
        fx = LoopFixture([response(compaction(), thought, act, last, input_tokens=205000), response(finish)])
        try:
            fx.run()
            items = fx.model.payloads[1]['input']
            self.assertEqual([item.get('type') for item in items[:4]],
                             ['compaction', 'reasoning', 'function_call', 'function_call_output'])
            self.assertEqual(items[1]['id'], thought['id'])
        finally:
            fx.close()


class ContextUnitTest(unittest.TestCase):
    def test_tool_result_items_and_transcript(self):
        items = [python('x = 1')]
        items += context.tool_result_items(items[0]['call_id'], {'text': 'ok', 'images': []})
        items.append(message('I will lift next.'))
        transcript = context.recent_transcript(items, 1000)
        self.assertIn('[python_exec', transcript)
        self.assertIn('x = 1', transcript)
        self.assertIn('[your message]\nI will lift next.', transcript)
        self.assertEqual(context.recent_transcript(items, 10).count('[python_exec'), 0)

    def test_cut_keeps_calls_that_precede_the_latest_compaction(self):
        first = call('observe', cameras=None)
        items = [user_message(['hello']), compaction(), first, compaction()]
        kept, cut = context.cut_at_latest_compaction(items, [first])
        self.assertTrue(cut)
        self.assertEqual([item.get('type') for item in kept], ['compaction', 'function_call'])
        thought = reasoning()
        kept, _ = context.cut_at_latest_compaction([compaction(), thought, first, compaction()],
                                                   [thought, first])
        self.assertEqual([item.get('type') for item in kept], ['compaction', 'reasoning', 'function_call'])
        kept, cut = context.cut_at_latest_compaction([user_message(['hi'])], [])
        self.assertFalse(cut)

    def test_reminders_state_round_trips(self):
        reminders = context.Reminders('evaluation', 100)
        texts = reminders.after_tool('python_exec', {'last_step': 55, 'actions': [{}]}, [])
        self.assertEqual(texts, ['Physical steps remaining: 45 of 100.'])
        again = context.Reminders('evaluation', 100, json.loads(json.dumps(reminders.state)))
        self.assertEqual(again.after_tool('python_exec', {'last_step': 60, 'actions': [{}]}, []), [])
        self.assertEqual(again.after_tool('python_exec', {'last_step': 91, 'actions': [{}]}, []),
                         ['Physical steps remaining: 9 of 100.'])
        self.assertEqual(again.after_tool('python_exec', {'last_step': 95, 'actions': [{}]}, []), [])


if __name__ == '__main__':
    unittest.main()
