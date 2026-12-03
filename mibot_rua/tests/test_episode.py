import json
import os
from pathlib import Path
import re
import sys
import tempfile
import unittest

from mibot_rua.episode import Episode, source_identity, validate
from mibot_rua.runtime.client import DEFAULTS
from mibot_rua.tests.fake_gateway import FakeGateway
from mibot_rua.tests.evaluation_records import record_official_evaluation
from mibot_rua.tests.scripted_model import ScriptedModel, call, outputs_for, python, response, user_texts

SECRET = 'sk-episode-test-secret-0000'


class EpisodeFixture:
    def __init__(self, steps, split='evaluation', robot_options=None, **spec):
        self.temp = tempfile.TemporaryDirectory()
        self.root = Path(self.temp.name)
        self.model = ScriptedModel(steps)
        self.gateway = FakeGateway(self.model).__enter__()
        self.config = dict(DEFAULTS, base_url=self.gateway.base_url, api_key=SECRET, api_retries=0,
                           reasoning_effort='xhigh')
        seed, layout = (0, 1) if split == 'development' else (1, 27)
        self.spec = {'run_id': 'ep1', 'campaign': 'test', 'runs_root': str(self.root / 'runs'),
                     'task': 'pour_balls_into_vase', 'seed': seed, 'layout_id': layout, 'split': split,
                     'simulator': [sys.executable, '-m', 'mibot_rua.tests.fake_sim'], 'startup_timeout_s': 30,
                     'lock_file': str(self.root / 'sim.lock'), 'model_api_waits_s': (), **spec}
        if split == 'evaluation' and not self.spec.get('official'):
            self.spec.setdefault('snapshot', 'snap0000')
            record_official_evaluation(self.spec['runs_root'], self.spec['task'], self.spec['snapshot'])
        self.options = robot_options or ({'step_limit': 600} if split == 'evaluation' else {})
        self.saved = os.environ.get('FAKE_ROBOT_OPTIONS')
        os.environ['FAKE_ROBOT_OPTIONS'] = json.dumps(self.options)
        self.run_dir = self.root / 'runs' / 'test' / 'ep1'

    def run(self, knowledge=None):
        if knowledge is None and self.spec['split'] == 'evaluation':  # an evaluation reads its spec's snapshot
            knowledge = {'snapshot_id': self.spec.get('snapshot')}
        return Episode(self.spec, self.config, knowledge=knowledge).run()

    def close(self):
        if self.saved is None:
            os.environ.pop('FAKE_ROBOT_OPTIONS', None)
        else:
            os.environ['FAKE_ROBOT_OPTIONS'] = self.saved
        self.gateway.__exit__(None, None, None)
        self.temp.cleanup()


class EpisodeTest(unittest.TestCase):
    def test_evaluation_episode_end_to_end(self):
        peek = python('open("../run.json").read()')
        move = python('display(robot.arm("left").move_by(dz_m=0.02))')
        finish = call('finish', summary='Moved once.', self_assessment='fail')
        fx = EpisodeFixture([response(peek), response(move), response(finish)])
        try:
            record = fx.run()
            self.assertEqual(record['status'], 'completed')
            self.assertEqual(record['session']['outcome']['ended_by'], 'finish')
            self.assertEqual(record['step_limit'], 600)
            self.assertEqual(record['instruction'], 'Pour all the balls from the cup into the vase.')
            self.assertEqual(record['source_integrity'], 'verified')
            self.assertEqual(record['external_result']['benchmark_success'], False)
            self.assertEqual(record['simulator_exit_code'], 0)
            self.assertEqual(record['guard_blocks'], 1)
            self.assertIn('guard:', outputs_for(fx.model.payloads[1], peek['call_id']))
            instructions = fx.model.payloads[0]['instructions']
            self.assertIn('Evaluation episode', instructions)
            self.assertNotIn('Development episode', instructions)
            self.assertNotIn('try more than one even if the first works', instructions)
            self.assertIn('## Robot guide', instructions)
            self.assertIn('- Instruction: "Pour all the balls from the cup into the vase."', instructions)
            self.assertIn('fixed in place', instructions)
            # An evaluation episode does not show its seed and layout.
            self.assertIn('task pour_balls_into_vase, evaluation, physical step budget 600', instructions)
            self.assertNotIn('layout 27', instructions)
            self.assertFalse((fx.run_dir / 'attempt_result.json').exists())
            self.assertNotIn('attempt_result', record)
            self.assertFalse(any('Official result' in text for payload in fx.model.payloads
                                 for text in user_texts(payload)))
            self.assertLess(len(instructions), 32000)  # the fixed opening stays within about 8k tokens
            self.assertTrue(all(p['instructions'] == instructions for p in fx.model.payloads))
            self.assertEqual(fx.model.payloads[0]['reasoning'], {'effort': 'xhigh'})
            self.assertEqual(fx.model.payloads[0]['context_management'][0]['compact_threshold'], 200000)
            self.assertTrue(fx.model.payloads[0]['prompt_cache_key'].startswith('rua-test-ep1'))
            self.assertIn('The episode has started. Current observation:', user_texts(fx.model.payloads[0]))
            self.assertIn('step 0/600', ' '.join(user_texts(fx.model.payloads[0])))
            saved = json.loads((fx.run_dir / 'run.json').read_text())
            self.assertEqual(saved['status'], 'completed')
            self.assertNotIn('"api_key":', json.dumps(saved))
            for path in fx.run_dir.rglob('*'):
                if path.is_file():
                    self.assertNotIn(SECRET.encode(), path.read_bytes(), str(path))
            self.assertTrue((fx.run_dir / 'experience.jsonl').exists())
        finally:
            fx.close()

    def test_development_episode_records_the_decision_and_handoff(self):
        move = python('r = robot.arm("left").move_by(dz_m=0.02, speed_m_s=0.1)')

        def decide(payload):
            command = re.search(r'#1 ([0-9a-f]{8}) move', outputs_for(payload, move['call_id'])).group(1)
            return response(call('plan_next_episode', decision='reset_same', layout_id=None, replay_to=command,
                                 handoff='The lift worked; replay it and test the pour.'))
        bad = call('plan_next_episode', decision='reset_same', layout_id=None, replay_to='deadbeef', handoff='h')
        finish = call('finish', summary='Lifted.', self_assessment='partial')
        knowledge = None
        fx = EpisodeFixture([response(move), response(finish), response(bad), decide], split='development',
                            robot_options={'attempt_score': 0.4})
        try:
            knowledge = fx.root / 'knowledge'
            fx.spec['knowledge_dir'] = str(knowledge)
            record = fx.run()
            self.assertEqual(record['status'], 'completed')
            decision = record['session']['decision']
            self.assertEqual(decision['decision'], 'reset_same')
            self.assertIn('is not a command of this episode', outputs_for(fx.model.payloads[3], bad['call_id']))
            handoff = json.loads((fx.run_dir / 'handoff.json').read_text())
            self.assertEqual(handoff['replay_to'], decision['replay_to'])
            self.assertTrue((knowledge / 'handoffs' / 'ep1.json').is_file())
            self.assertTrue((knowledge / 'experience').is_dir())
            instructions = fx.model.payloads[0]['instructions']
            self.assertIn('Development episode', instructions)
            self.assertIn('seed 0, layout 1, development, no physical step limit', instructions)
            # development shows the task prior from mibot_rua/prompts/priors.json, the same file evaluation reads
            from mibot_rua.runtime import context as prompt_context
            self.assertIn('- Authorized prior: ' + prompt_context.load_priors()['pour_balls_into_vase'],
                          instructions)
            # Development asks for compared alternatives early, and skills name the untried ones.
            self.assertIn('try more than one even if the first works, and compare them', instructions)
            self.assertIn("the alternatives you have not tried (including the demo's way of doing a step, if you did it "
                      "differently) in Limits", instructions)
            self.assertEqual(record['step_limit'], None)
            # The consolidation starts with the attempt's official result.
            note = user_texts(fx.model.payloads[2])[-1]
            self.assertIn('You called finish. The robot can no longer move, but python_exec, observe and inspect '
                          'still work. Official result of this development episode: not a success; score 40 of 100; '
                          'it ended at step 6; an evaluation '
                          'episode allows 600 steps. Before choosing the next episode:', note)
            # The state line shows the evaluation budget for reference.
            self.assertIn('step 0 (eval budget 600; return≈20)', ' '.join(user_texts(fx.model.payloads[0])))
            # A development actor compacts later, below the provider's 272k long-context step.
            self.assertEqual(fx.model.payloads[0]['context_management'][0]['compact_threshold'], 260000)
            self.assertEqual(record['attempt_result']['score'], 0.4)
            self.assertNotIn('Official result', ' '.join(user_texts(fx.model.payloads[1])))
        finally:
            fx.close()

    def test_split_rules_and_source_identity(self):
        runs = tempfile.mkdtemp()
        base = {'run_id': 'r1', 'task': 'deposit_coin', 'runs_root': runs}
        validate({**base, 'split': 'development', 'seed': 0, 'layout_id': 25})
        validate({**base, 'split': 'development', 'seed': 0, 'layout_id': 54})  # any seed-0 layout
        evaluation = {**base, 'split': 'evaluation', 'snapshot': 'snapA'}
        with self.assertRaises(ValueError):  # seeds 1 and 2 stay unseen until the snapshot's official evaluation
            validate({**evaluation, 'seed': 2, 'layout_id': 41})
        record_official_evaluation(runs, 'deposit_coin', 'snapA')
        validate({**evaluation, 'seed': 2, 'layout_id': 41})
        validate({**evaluation, 'seed': 1, 'layout_id': 25})  # no layout-number rule
        validate({**evaluation, 'seed': 2, 'layout_id': 40})  # a holdout episode, after the official evaluation
        for bad in ({'split': 'development', 'seed': 1, 'layout_id': 3},
                    {'split': 'evaluation', 'seed': 2, 'layout_id': 41, 'snapshot': 'snapB'},  # another snapshot
                    {'split': 'evaluation', 'seed': 2, 'layout_id': 41, 'snapshot': None},
                    {'split': 'development', 'seed': 0, 'layout_id': -1},
                    {'split': 'evaluation', 'seed': 0, 'layout_id': 30, 'snapshot': 'snapA'},
                    {'split': 'evaluation', 'seed': 1, 'layout_id': -1, 'snapshot': 'snapA'},
                    {'split': 'holdout', 'seed': 1, 'layout_id': 26}):
            with self.assertRaises(ValueError):
                validate({**base, **bad})
        with self.assertRaises(ValueError):
            validate({'run_id': 'bad id', 'task': 'deposit_coin', 'split': 'development', 'seed': 0,
                      'layout_id': 0})
        identity = source_identity()
        self.assertEqual(len(identity['sha256']), 64)
        self.assertGreater(identity['files'], 20)



class SimulatorEnvironmentTest(unittest.TestCase):
    def test_operator_settings_never_reach_a_normal_episode(self):
        from mibot_rua.episode import simulator_environment
        spec = {'repo': '/tmp/robodojo', 'split': 'development', 'layout_id': 3}
        env = simulator_environment(spec, Path('/tmp/run'), None, base={'ROBOT_EXPLORATION_STEP_LIMIT': '600',
                                                                        'OPENAI_API_KEY': 'sk-x', 'PATH': '/bin'})
        self.assertNotIn('ROBOT_EXPLORATION_STEP_LIMIT', env)
        self.assertNotIn('OPENAI_API_KEY', env)
        self.assertEqual(env['PATH'], '/bin')
        self.assertNotIn('HOME', env)

    def test_the_simulator_can_have_a_home_of_its_own(self):
        from mibot_rua.episode import simulator_environment
        with tempfile.TemporaryDirectory() as temp:
            spec = {'repo': '/tmp/robodojo', 'split': 'development', 'layout_id': 3, 'simulator_home': temp + '/sim'}
            env = simulator_environment(spec, Path('/tmp/run'), None, base={'HOME': '/home/shared', 'PATH': '/bin'})
            self.assertEqual(env['HOME'], temp + '/sim')
            self.assertEqual(env['XDG_CACHE_HOME'], temp + '/sim/.cache')
            self.assertTrue(Path(temp, 'sim', '.local', 'share').is_dir())


class StartupHintTest(unittest.TestCase):
    def test_an_exhausted_inotify_limit_is_named(self):
        from mibot_rua.episode import startup_hint
        with tempfile.TemporaryDirectory() as temp:
            log = Path(temp) / 'simulator.log'
            log.write_text('[Error] [carb] Failed to create change watch for `/x/extscache/y`: '
                           'errno=28/No space left on device\n[Fatal] crash\n')
            self.assertIn('fs.inotify.max_user_watches', startup_hint(log))
            log.write_text('[Fatal] some other crash\n')
            self.assertEqual(startup_hint(log), '')
            self.assertEqual(startup_hint(Path(temp) / 'missing.log'), '')


class WorkerReadRootsTest(unittest.TestCase):
    """The actor may read the Robot SDK (robot_service/robot_sdk.py) and no other file of robot_service/."""

    def test_the_actor_reads_only_the_robot_sdk_of_the_robot_service(self):
        import mibot_rua.episode as episode_module
        captured = {}
        original = episode_module.child_environment

        def capture(workspace, settings):
            captured.update(settings)
            return original(workspace, settings)
        episode_module.child_environment = capture
        try:
            with tempfile.TemporaryDirectory() as temp:
                for split, seed, layout in (('development', 0, 1), ('evaluation', 1, 27)):
                    record_official_evaluation(temp, 'pour_balls_into_vase', 'x')
                    spec = {'run_id': f'r{seed}', 'campaign': 'c', 'runs_root': temp, 'task': 'pour_balls_into_vase',
                            'seed': seed, 'layout_id': layout, 'split': split, 'snapshot': 'x',
                            'knowledge_dir': str(Path(temp) / 'knowledge') if split == 'development' else None}
                    knowledge = {'root': str(Path(temp) / 'knowledge'), 'writable': split == 'development',
                                 'snapshot_id': 'x'}
                    Episode(spec, dict(DEFAULTS), knowledge=knowledge)._worker_factory(None, None)
                    read = [Path(path) for path in captured['MIBOT_RUA_GUARD']['read']]
                    self.assertIn(episode_module.SDK_SOURCE, read)
                    for name in ('simulator.py', 'robodojo_adapter.py', 'task_catalog.py'):
                        target = episode_module.ROBOT_CODE / name
                        self.assertFalse(any(target == root or root in target.parents for root in read),
                                         (split, name))
                    # Of mibot_rua/ only the code the worker runs: no holdout notes, priors, tests or task registry.
                    package = episode_module.HARNESS_ROOT / 'mibot_rua'
                    for target in (package / 'holdout.json', package / 'holdout.py',
                                   package / 'prompts' / 'priors.json', package / 'tests' / 'test_steps.py',
                                   package / 'tasks.py'):
                        self.assertFalse(any(target == root or root in target.parents for root in read),
                                         (split, str(target)))
                    self.assertIn(package / 'runtime', read)
        finally:
            episode_module.child_environment = original



class ChainTest(unittest.TestCase):
    def run_pair(self, second_options):
        move = python('r = robot.arm("left").move_by(dz_m=-0.05)\nr2 = robot.arm("left").gripper.set_width(0.03)')

        def decide(payload):
            output = outputs_for(payload, move['call_id'])
            command = re.findall(r'#\d+ ([0-9a-f]{8}) ', output)[-1]
            return response(call('plan_next_episode', decision='reset_same', layout_id=None, replay_to=command,
                                 handoff='Lowered and closed; next test the pour.'))
        finish = call('finish', summary='s', self_assessment='partial')
        peek = python('history()\nimport json\n'
                      'rows = [json.loads(l) for l in open("history/ep1/commands.jsonl")]\n'
                      'print(len(rows), rows[0]["request"]["method"])\n'
                      'print(open("history/ep1/handoff.json").read()[:10])')
        blocked = python('open("history/ep1/workspace/../run.json").read()')
        finish2 = call('finish', summary='s', self_assessment='partial')
        end = call('plan_next_episode', decision='end', layout_id=None, replay_to=None, handoff='done')
        self.end = end
        confirm = call('plan_next_episode', decision='end', layout_id=None, replay_to=None, handoff='done')
        consolidation_read = python('history()')  # after finish: not part of the physical episode
        fx = EpisodeFixture([response(move), response(finish), response(consolidation_read), decide, response(peek),
                             response(blocked), response(finish2), response(end), response(confirm)],
                            split='development')
        try:
            fx.spec['knowledge_dir'] = str(fx.root / 'knowledge')
            first = fx.run()
            self.assertEqual(first['session']['decision']['decision'], 'reset_same')
            os.environ['FAKE_ROBOT_OPTIONS'] = json.dumps(second_options)
            second_spec = dict(fx.spec, run_id='ep2', parent_run='ep1',
                               replay_to=first['session']['decision']['replay_to'])
            second = Episode(second_spec, fx.config).run()
            return fx, first, second
        except BaseException:
            fx.close()
            raise

    def test_history_and_matching_replay(self):
        fx, first, second = self.run_pair({})
        try:
            self.assertEqual(second['status'], 'completed')
            replay = second['replay']
            self.assertEqual((replay['planned'], replay['replayed'], replay['stopped']), (2, 2, False))
            opening = fx.model.payloads[4]
            texts = user_texts(opening)
            self.assertTrue(texts[0].startswith('Before this episode began, the harness replayed 2 of 2 motion'))
            self.assertEqual(len(re.findall(r'source ep1:frame_\d+ cam_', ' '.join(texts))), 3)
            self.assertIn('Handoff from your previous episode (ep1, layout 1):\nLowered and closed',
                          opening['instructions'])
            peeked = outputs_for(fx.model.payloads[5], fx.model.payloads[5]['input'][-2]['call_id'])
            self.assertRegex(peeked, r'- ep1: layout 1, started \S+, official result: not a success '
                                     r'\(score 0 of 100\), \d+/600 steps ; decided to reset the same layout')
            self.assertIn('official result: not a success (score 0 of 100)', opening['instructions'])
            # Every earlier episode is listed with whether it was a fresh attempt: ep1 played a new
            # layout without replay and did not open history/; ep2 read history/ during its physical episode.
            self.assertRegex(opening['instructions'], r'- ep1: layout 1, fresh; official result: not a success '
                                                      r'\(score 0 of 100\), \d+/600 steps; your summary: "s"')
            self.assertEqual(first['session']['stats']['history_reads_in_episode'], 0)  # read after finish
            self.assertGreater(second['session']['stats']['history_reads_in_episode'], 0)
            from mibot_rua.history import episode_kinds
            self.assertEqual(episode_kinds(fx.root / 'runs' / 'test'), {'ep1': 'fresh', 'ep2': 'replay'})
            # The first end is answered with the readiness review; the second confirms it.
            review = outputs_for(fx.model.payloads[8], self.end['call_id'])
            self.assertTrue(review.startswith('End is not recorded yet: this review comes once.'), review)
            self.assertRegex(review, r'(?s)Your development episodes, oldest first \(this one last\):\n- ep1: layout 1, '
                                     r'fresh; official result: not a success \(score 0 of 100\), \d+/600 steps; '
                                     r'your summary: "s"\n- ep2: layout 1, not fresh \(replayed \d+ steps\); official '
                                     r'result: not a success \(score 0 of 100\), \d+/600 steps; your summary: "s"\n\n'
                                     r'Readiness by the rule in your instructions .*?\n\n'
                                     r'Before development ends, check whether the knowledge is ready')
            # The harness judges the end rule for the actor: ep1 is the only fresh attempt, and it failed.
            self.assertRegex(review, r'not met: 1 fresh attempt so far: layout 1 did not succeed \(\d+/600 steps\)\.')
            self.assertIn('Layouts you attempted but never succeeded on: 1.', review)  # both episodes failed on layout 1
            self.assertIn('What have you not tried: the alternatives your skills list under Limits', review)
            self.assertIn('If a gap is worth closing, choose another development episode to test it; otherwise '
                          'confirm end.', review)
            self.assertEqual(second['session']['decision']['decision'], 'end')
            self.assertEqual(second['session']['end_review']['outcome'], 'end confirmed')
            self.assertEqual(second['session']['end_review']['text'], review)
            self.assertIsNone(first['session']['end_review'])  # no review for a decision other than end
            self.assertIn('3 move', peeked)  # move, gripper and finish
            self.assertEqual(peeked.count('# Development history'), 1)
            blocked = fx.model.payloads[6]['input'][-1]
            blocked = blocked if blocked.get('type') == 'function_call_output' else fx.model.payloads[6]['input'][-2]
            self.assertIn('guard:', blocked['output'])
            self.assertTrue((fx.root / 'runs' / 'test' / 'ep2' / 'workspace' / 'history' / 'INDEX.md').is_file())
        finally:
            fx.close()

    def test_divergent_replay_stops_and_says_why(self):
        fx, first, second = self.run_pair({'knock_below_m': 0.9})
        try:
            replay = second['replay']
            self.assertTrue(replay['stopped'])
            self.assertEqual(replay['replayed'], 1)
            self.assertIn('cam_head image differs: 100.0% of pixels changed visibly', replay['reason'])
            texts = user_texts(fx.model.payloads[4])
            self.assertIn('stopped early', texts[0])
        finally:
            fx.close()


class RecoveryConsolidationTest(unittest.TestCase):
    def test_stopped_development_episode_consolidates_without_the_robot(self):
        from mibot_rua.knowledge.store import Knowledge
        from mibot_rua.tests.scripted_model import message
        from mibot_rua.tests.test_knowledge import SKILL
        check = python('print("robot" in globals())\nprint(len(open("../recording/commands.jsonl").readlines()))\n'
                       f'print(write_skill("lift.small-step", {SKILL!r}, "lifted"))\n'
                       'print(add_evidence("lift.small-step", "effective", "frame_000005"))')
        decide = call('plan_next_episode', decision='switch_layout', layout_id=4, replay_to=None,
                      handoff='The previous episode stopped; try layout 4.')
        steps = [response(python('robot.arm("left").move_by(dz_m=0.01)'))]
        steps += [response(message('Let me think.')) for _ in range(4)]
        steps += [response(check), response(decide)]
        fx = EpisodeFixture(steps, split='development')
        try:
            knowledge_dir = fx.root / 'knowledge'
            Knowledge(knowledge_dir, {'task': 'pour_balls_into_vase'}, writable=True).init_brief(
                'pour_balls_into_vase', 'Pour all the balls from the cup into the vase.')
            fx.spec['knowledge_dir'] = str(knowledge_dir)
            record = fx.run(knowledge={'root': str(knowledge_dir), 'writable': True})
            self.assertEqual(record['status'], 'completed')
            self.assertEqual(record['recovery']['from'], 'paused')
            self.assertEqual(record['session']['outcome']['ended_by'], 'harness_stop')
            self.assertEqual(record['session']['decision']['layout_id'], 4)
            last = [part['text'] for part in fx.model.payloads[5]['input'][-1]['content']]
            self.assertTrue(any('The harness stopped the physical episode' in text for text in last))
            self.assertFalse(any('Official result' in text for text in last))  # the attempt never ended
            self.assertFalse(any('Current state:' in text for text in last))
            checked = outputs_for(fx.model.payloads[6], check['call_id'])
            self.assertIn('\nFalse\n1\n', checked)
            self.assertIn('Added effective evidence to lift.small-step (pour_balls_into_vase layout 1, ep1:frame_000005)',
                          checked)
            for path in knowledge_dir.rglob('*'):
                if path.is_file():
                    path.chmod(0o644)
        finally:
            fx.close()


class ReplayPlanTest(unittest.TestCase):
    def rows(self, *specs):
        rows = []
        for index, (method, status, start, end) in enumerate(specs, 1):
            rows.append({'request': {'id': f'c{index:07d}', 'method': method, 'params': {}},
                         'result': {'command_id': f'c{index:07d}', 'status': status,
                                    'start_observation_id': f'frame_{start:06d}',
                                    'end_observation_id': f'frame_{end:06d}'}})
        return rows

    def plan(self, rows, replay_to):
        from mibot_rua.replay import load_plan
        with tempfile.TemporaryDirectory() as temp:
            folder = Path(temp) / 'recording'
            folder.mkdir()
            (folder / 'commands.jsonl').write_text(''.join(json.dumps(row) + '\n' for row in rows))
            plan, digest, cut = load_plan(temp, replay_to)
        return [row['request']['id'] for row in plan], cut

    def test_faults_without_motion_are_skipped_and_partial_ones_end_the_plan(self):
        rows = self.rows(('move', 'reached', 0, 5), ('mark_pose', 'fault', 5, 5), ('observe', 'measured', 5, 5),
                         ('move', 'rejected', 5, 5), ('trajectory', 'reached', 5, 20), ('gripper', 'reached', 20, 35))
        ids, cut = self.plan(rows, 'c0000006')
        self.assertEqual(ids, ['c0000001', 'c0000005', 'c0000006'])
        self.assertIsNone(cut)
        rows = self.rows(('move', 'reached', 0, 5), ('move', 'cancelled', 5, 9), ('gripper', 'reached', 9, 24))
        ids, cut = self.plan(rows, 'c0000003')
        self.assertEqual(ids, ['c0000001'])
        self.assertIn('ended as cancelled part-way', cut)
        rows = self.rows(('move', 'reached', 0, 5), ('move', 'fault', 5, 5), ('gripper', 'reached', 5, 20))
        rows[1]['result']['end_observation_id'] = None  # the adapter could not capture after the fault
        ids, cut = self.plan(rows, 'c0000003')
        self.assertEqual(ids, ['c0000001'])
        self.assertIn('ended as fault part-way', cut)
        with self.assertRaises(ValueError):
            self.plan(rows, 'c0000009')


class ReplayWithTrajectoriesTest(unittest.TestCase):
    def test_bookmarks_trajectories_and_faults_in_the_source(self):
        source = python('robot.mark_pose("above")\n'
                        'try:\n    robot.call("mark_pose", name="initial")\nexcept Exception as exc:\n'
                        '    print(type(exc).__name__)\n'
                        't = robot.execute_trajectory([{"left": {"delta_m": [0, 0, 0.01]}, "duration_s": 0.4},\n'
                        '                              {"right": {"delta_m": [0, 0, 0.01]}, "duration_s": 0.4}])')

        def decide(payload):
            command = re.findall(r'#\d+ ([0-9a-f]{8}) trajectory', outputs_for(payload, source['call_id']))[-1]
            return response(call('plan_next_episode', decision='reset_same', layout_id=None, replay_to=command,
                                 handoff='replay the trajectory'))
        finish = call('finish', summary='s', self_assessment='unclear')
        end = call('plan_next_episode', decision='end', layout_id=None, replay_to=None, handoff='done')
        fx = EpisodeFixture([response(source), response(finish), decide, response(call('finish', summary='s',
                                                                                         self_assessment='unclear')),
                             response(end), response(end)], split='development')
        try:
            fx.run()
            second = Episode(dict(fx.spec, run_id='ep2', parent_run='ep1',
                                  replay_to=json.loads((fx.run_dir / 'handoff.json').read_text())['replay_to']),
                             fx.config).run()
            replay = second['replay']
            self.assertEqual((replay['planned'], replay['replayed'], replay['stopped']), (2, 2, False), replay)
            self.assertEqual([c['method'] for c in replay['commands']], ['mark_pose', 'trajectory'])
            self.assertIn('position_m', replay['differences'][-1])
        finally:
            fx.close()


class ReplayInitialCheckTest(unittest.TestCase):
    def test_a_different_initial_scene_prevents_any_replay(self):
        from mibot_rua.replay import replay
        from mibot_rua.tests.fake_robot import FakeRobot, png
        with tempfile.TemporaryDirectory() as temp:
            source, current = Path(temp) / 'source', Path(temp) / 'current'
            robots = []
            for folder in (source, current):
                robot = FakeRobot(folder)
                robot.start()
                robots.append(robot)
            saved = {name: os.environ.get(name) for name in ('NO_PROXY', 'no_proxy')}
            for name, value in saved.items():  # loopback must bypass a developer's HTTP proxy
                os.environ[name] = ','.join(filter(None, [value, '127.0.0.1']))
            try:
                from mibot_rua.runtime.sdk import Robot
                sdk = Robot(str(source / 'connection.json'))
                command = sdk.arm('left').move_by(dz_m=0.01)['command_id']
                # An object moved at reset: the current head image differs from the source's.
                (current / 'recording' / 'observations' / 'frame_000000' / 'cam_head.png').write_bytes(
                    png(16, 12, (250, 20, 20)))
                report = replay(Robot(str(current / 'connection.json')), source, current, command, 'source')
                self.assertTrue(report['stopped'])
                self.assertEqual(report['replayed'], 0)
                self.assertIn('initial scene differs', report['reason'])
                self.assertEqual([r['method'] for r in robots[1].requests if r['method'] == 'move'], [])
            finally:
                for robot in robots:
                    robot.stop()
                for name, value in saved.items():
                    if value is None:
                        os.environ.pop(name, None)
                    else:
                        os.environ[name] = value


class ReplayTargetTest(unittest.TestCase):
    """plan_next_episode may name a replayed command by the ID it had in the earlier episode."""

    def setUp(self):
        from mibot_rua.episode import decision_hook, replayed_command_ids
        self.decision_hook, self.replayed_command_ids = decision_hook, replayed_command_ids
        self.temp = tempfile.TemporaryDirectory()
        campaign = Path(self.temp.name)

        def run(name, source, pairs, own):
            folder = campaign / name
            (folder / 'recording').mkdir(parents=True)
            replay = {'source': source, 'commands': [{'source': a, 'replayed': b, 'method': 'move'} for a, b in pairs]}
            (folder / 'run.json').write_text(json.dumps({'run_id': name, 'replay': replay if source else None}))
            (folder / 'recording' / 'commands.jsonl').write_text(''.join(
                json.dumps({'request': {'id': cid, 'method': method}, 'result': {'command_id': cid}}) + '\n'
                for cid, method in own))
            return folder

        # ep1 issued c1 and c2; ep2 replayed them (as r1, r2) and issued n1; ep3 replayed ep2 up to n1.
        run('ep1', None, [], [('c1', 'move'), ('c2', 'gripper')])
        run('ep2', 'ep1', [('c1', 'r1'), ('c2', 'r2')], [('r1', 'move'), ('r2', 'gripper'), ('n1', 'move')])
        self.ep3 = run('ep3', 'ep2', [('r1', 's1'), ('r2', 's2'), ('n1', 's3')],
                       [('s1', 'move'), ('s2', 'gripper'), ('s3', 'move'), ('o1', 'move'), ('q1', 'observe')])
        self.spec = {'run_id': 'ep3', 'task': 'pour_balls_into_vase', 'seed': 0, 'layout_id': 1}

    def tearDown(self):
        self.temp.cleanup()

    def decide(self, replay_to):
        args = {'decision': 'reset_same', 'layout_id': None, 'replay_to': replay_to, 'handoff': 'h'}
        text = self.decision_hook(self.ep3, self.spec, 26)(args)
        return args, text, json.loads((self.ep3 / 'handoff.json').read_text())

    def test_the_chain_maps_earlier_ids_to_this_episodes_copies(self):
        self.assertEqual(self.replayed_command_ids(self.ep3),
                         {'r1': 's1', 'r2': 's2', 'n1': 's3', 'c1': 's1', 'c2': 's2'})
        self.assertEqual(self.replayed_command_ids(self.ep3.parent / 'ep1'), {})

    def test_an_earlier_id_is_stored_as_this_episodes_copy(self):
        for named, stored in (('n1', 's3'), ('c1', 's1'), ('r2', 's2')):
            args, text, handoff = self.decide(named)
            self.assertEqual(args['replay_to'], stored)  # what the manager hands to the next replay
            self.assertEqual((handoff['replay_to'], handoff['replay_to_named']), (stored, named))
            self.assertIn(f"replay up to {stored} (this episode's replayed copy of {named})", text)

    def test_own_ids_are_unchanged_and_unknown_or_read_only_ones_are_refused(self):
        args, text, handoff = self.decide('o1')
        self.assertEqual(args['replay_to'], 'o1')
        self.assertNotIn('replay_to_named', handoff)
        self.assertNotIn('replayed copy', text)
        with self.assertRaisesRegex(ValueError, 'is not a command of this episode'):
            self.decide('zz')
        with self.assertRaisesRegex(ValueError, 'must name a motion command'):
            self.decide('q1')

    def test_a_command_the_replay_did_not_reach_is_named_as_such(self):
        # ep2 also issued n2 after n1, but ep3 replayed only up to n1.
        with (self.ep3.parent / 'ep2' / 'recording' / 'commands.jsonl').open('a') as f:
            f.write(json.dumps({'request': {'id': 'n2', 'method': 'move'}, 'result': {'command_id': 'n2'}}) + '\n')
        with self.assertRaisesRegex(ValueError, 'n2 is a command of ep2 that was not replayed into this episode'):
            self.decide('n2')
        self.assertEqual(self.replayed_command_ids(self.ep3).get('n2'), None)

    def test_the_next_replay_plan_reads_the_stored_id(self):
        from mibot_rua.replay import load_plan
        args, _, _ = self.decide('n1')
        plan, _, cut = load_plan(self.ep3, args['replay_to'])
        self.assertEqual([row['request']['id'] for row in plan], ['s1', 's2', 's3'])
        self.assertIsNone(cut)


class OfficialResultTest(unittest.TestCase):
    """What a development actor is told of its episodes' official results."""

    def test_the_consolidation_line(self):
        from mibot_rua.history import attempt_line
        self.assertEqual(attempt_line({'benchmark_success': True, 'score': 1.0}),
                         'Official result of this development episode: success (score 100).')
        self.assertEqual(attempt_line({'benchmark_success': False, 'score': 1 / 3}),
                         'Official result of this development episode: not a success; score 33.3 of 100.')
        # The step the attempt ended at, against the evaluation budget.
        success = {'benchmark_success': True, 'score': 1.0, 'physical_steps': 766}
        self.assertEqual(attempt_line(success, 800),
                         'Official result of this development episode: success (score 100) at step 766; an '
                         'evaluation episode allows 800 steps (34 left).')
        self.assertEqual(attempt_line({'benchmark_success': False, 'score': 0.5, 'physical_steps': 790}, 800),
                         'Official result of this development episode: not a success; score 50 of 100; it '
                         'ended at step 790; an evaluation '
                         'episode allows 800 steps.')
        self.assertEqual(attempt_line({**success, 'physical_steps': 1216}, 700),
                         'Official result of this development episode: success (score 100) at step 1216; an '
                         'evaluation episode allows 700 steps, so an evaluation would have stopped 516 steps '
                         'earlier.')
        self.assertEqual(attempt_line({'benchmark_success': False, 'score': 0.0, 'physical_steps': 900}, 700, 120),
                         'Official result of this development episode: not a success; score 0 of 100; it '
                         'ended at step 900 (the step count '
                         'includes the 120 replayed steps); an evaluation episode allows 700 steps, so an '
                         'evaluation would have stopped 200 steps earlier.')
        self.assertEqual(attempt_line(success, 800, 120),
                         'Official result of this development episode: success (score 100) at step 766 (the step '
                         'count includes the 120 replayed steps); an evaluation episode allows 800 steps (34 left).')
        self.assertEqual(attempt_line(success), 'Official result of this development episode: success (score 100) '
                                                'at step 766.')
        for attempt in (None, {}, {'error': 'PhysXFatalError'}, {'benchmark_success': False, 'score': 0.0,
                                                                  'unstable': True}):
            self.assertIsNone(attempt_line(attempt))

    def test_the_history_column_prefers_robodojos_own_result(self):
        from mibot_rua.history import official_text
        attempt = {'benchmark_success': False, 'score': 0.4}
        self.assertEqual(official_text({'external_result': {'benchmark_success': False, 'official_score': 0.6},
                                        'attempt_result': attempt}), 'official result: not a success (score 60 of 100)')
        self.assertEqual(official_text({'external_result': {'benchmark_success': None}, 'attempt_result': attempt}),
                         'official result: not a success (score 40 of 100)')
        self.assertEqual(official_text({'external_result': {'benchmark_success': True, 'official_score': 1.0}}),
                         'official result: success (score 100)')
        self.assertEqual(official_text({'attempt_result': {**attempt, 'unstable': True}}), 'no official result')
        self.assertEqual(official_text({}), 'no official result')
        # With the episode's steps against the evaluation budget.
        self.assertEqual(official_text({'external_result': {'benchmark_success': True, 'official_score': 1.0,
                                                            'physical_steps': 766, 'benchmark_step_limit': 800}}),
                         'official result: success (score 100), 766/800 steps')
        self.assertEqual(official_text({'attempt_result': {**attempt, 'physical_steps': 790}}, budget=800),
                         'official result: not a success (score 40 of 100), 790/800 steps')
        self.assertEqual(official_text({'external_result': {'benchmark_success': None, 'physical_steps': 12}}),
                         'no official result, 12 steps')

    def test_replayed_steps_count_from_the_replay_record(self):
        from mibot_rua.history import replayed_steps
        self.assertEqual(replayed_steps({'replayed': 3, 'frame': 'frame_000120'}), 120)
        self.assertEqual(replayed_steps({'replayed': 0, 'frame': 'frame_000000'}), 0)
        self.assertEqual(replayed_steps(None), 0)

    def test_robodojos_result_is_read_from_its_official_folder(self):
        from mibot_rua.episode import official_score
        with tempfile.TemporaryDirectory() as temp:
            repo, run = Path(temp) / 'repo', Path(temp) / 'run'
            official = repo / 'eval_result' / 'x'
            official.mkdir(parents=True)
            run.mkdir()
            (official / '_result.json').write_text(json.dumps({'details': {'0': {'layout_id': 3, 'success': False,
                                                                                  'score': 0.25}}}))
            self.assertIsNone(official_score(run, repo))  # no result.json yet
            (run / 'result.json').write_text(json.dumps({'official_result_dir': 'eval_result/x'}))
            self.assertEqual(official_score(run, repo), 0.25)
            (run / 'result.json').write_text(json.dumps({'official_result_dir': str(official)}))
            self.assertEqual(official_score(run, Path(temp) / 'elsewhere'), 0.25)
            (official / '_result.json').write_text(json.dumps({'details': {}}))
            self.assertIsNone(official_score(run, repo))  # an unstable episode has no entry

    def test_only_a_development_simulator_scores_the_attempt_early(self):
        from mibot_rua.episode import simulator_environment
        with tempfile.TemporaryDirectory() as temp:
            base = {'PATH': '/bin', 'ROBOT_ATTEMPT_RESULT': '1'}
            spec = {'repo': temp, 'layout_id': 3}
            development = simulator_environment(dict(spec, split='development'), Path(temp), None, base)
            evaluation = simulator_environment(dict(spec, split='evaluation'), Path(temp), None, base)
        self.assertEqual(development['ROBOT_ATTEMPT_RESULT'], '1')
        self.assertNotIn('ROBOT_ATTEMPT_RESULT', evaluation)


def write_campaign_run(campaign, run_id, layout, minute, task='pour_balls_into_vase', reads=0, replay=None,
                       external=None, summary=None, session=True, digest=None):
    """A finished development run record (and its session checkpoint) in a campaign folder, for episode-list tests."""
    folder = Path(campaign) / run_id
    (folder / 'session').mkdir(parents=True)
    if session:
        (folder / 'session' / 'session.json').write_text('{}')
    stats = {} if reads is None else {'history_reads_in_episode': reads}
    record = {'schema': 'mibot_rua_run/1', 'run_id': run_id, 'task': task, 'seed': 0, 'split': 'development',
              'layout_id': layout, 'wall_started': f'2026-01-01T10:{minute:02d}:00+00:00', 'replay': replay,
              'layout': {'layout_sha256': digest},
              'external_result': external,
              'session': {'stats': stats, 'outcome': {'summary': summary, 'ended_by': 'finish'}}}
    (folder / 'run.json').write_text(json.dumps(record))
    return record


class EpisodeListTest(unittest.TestCase):
    """Every development episode in the opening, with whether it was a fresh attempt."""

    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.campaign = Path(self.temp.name)

    def tearDown(self):
        self.temp.cleanup()

    def test_each_episode_is_fresh_or_says_why_not(self):
        from mibot_rua import history
        ok = {'benchmark_success': True, 'official_score': 1.0, 'physical_steps': 766, 'benchmark_step_limit': 800}
        half = {'benchmark_success': False, 'official_score': 0.5, 'physical_steps': 790, 'benchmark_step_limit': 800}
        long_summary = ('The cup slipped out of the right gripper during the lift at c1a2b3c4 because the grasp was '
                        'too high on the rim; balls spilled on the table and the pour never started. ' * 2)
        records = [write_campaign_run(self.campaign, 'r1', 0, 1, external=ok),
                   write_campaign_run(self.campaign, 'r2', 0, 2, external=half, summary='Pour spilled.'),
                   write_campaign_run(self.campaign, 'r3', 0, 3, replay={'replayed': 3, 'frame': 'frame_000120'},
                                      external=ok),
                   write_campaign_run(self.campaign, 'r4', 1, 4, reads=2, external=half, summary='Dropped it.'),
                   write_campaign_run(self.campaign, 'r5', 2, 5, reads=None, external=ok),
                   write_campaign_run(self.campaign, 'r6', 3, 6, external=half, summary=long_summary)]
        write_campaign_run(self.campaign, 'other', 3, 0, task='deposit_coin')  # another task's layouts do not count
        write_campaign_run(self.campaign, 'nosession', 4, 0, session=False)  # never ran an actor: plays nothing
        self.assertEqual(history.episode_kinds(self.campaign),
                         {'other': 'fresh', 'r1': 'fresh', 'r2': 'retry', 'r3': 'replay', 'r4': 'history',
                          'r5': 'unrecorded', 'r6': 'fresh'})
        lines = history.episode_list(self.campaign, records)
        self.assertEqual(lines[0], '- r1: layout 0, fresh; official result: success (score 100), 766/800 steps')
        self.assertEqual(lines[1], '- r2: layout 0, not fresh (layout played before); official result: not a success '
                                   '(score 50 of 100), 790/800 steps; your summary: "Pour spilled."')
        self.assertEqual(lines[2], '- r3: layout 0, not fresh (replayed 120 steps); official result: success '
                                   '(score 100), 766/800 steps')
        self.assertTrue(lines[3].startswith('- r4: layout 1, not fresh (history/ opened);'))
        self.assertTrue(lines[4].startswith('- r5: layout 2, new layout without replay (history/ use not recorded);'))
        self.assertIn('; your summary: "The cup slipped out of the right gripper during the lift at c1a2b3c4', lines[5])
        self.assertTrue(lines[5].endswith('…"'))
        self.assertLess(len(lines[5]), 330)
        # No developer diagnostics reach the list.
        self.assertNotIn('stage', '\n'.join(lines))
        # Without a summary, the start of the handoff stands in.
        (self.campaign / 'r6' / 'handoff.json').write_text(json.dumps({'decision': 'end', 'handoff': 'Try layout 5.'}))
        records[5]['session']['outcome']['summary'] = None
        self.assertTrue(history.episode_list(self.campaign, records)[5].endswith('; your handoff: "Try layout 5."'))
        # The opening shows the handoff of the last episode and every episode of the chain.
        (self.campaign / 'r6' / 'handoff.json').write_text(json.dumps({'decision': 'switch_layout', 'handoff': 'h6'}))
        opening = history.opening_section(self.campaign, records)
        self.assertIn('Handoff from your previous episode (r6, layout 3):\nh6\n\n' + history.EPISODE_HEADER, opening)
        self.assertEqual(sum(line.startswith('- r') for line in opening.splitlines()), 6)
        self.assertNotIn('Recent episodes', opening)

    def test_the_watch_covers_history_and_handoffs_but_not_the_experience_archive(self):
        knowledge = self.campaign / 'knowledge'
        (knowledge / 'experience').mkdir(parents=True)
        spec = {'run_id': 'ep2', 'campaign': 'c', 'runs_root': str(self.campaign.parent), 'task': 'pour_balls_into_vase',
                'seed': 0, 'layout_id': 1, 'split': 'development', 'knowledge_dir': str(knowledge)}
        episode = Episode(spec, dict(DEFAULTS))
        episode.history_roots = [str(self.campaign / 'ep1' / 'recording' / 'commands.jsonl'),
                                 str((knowledge / 'experience' / 'ep1.jsonl').resolve())]
        roots = [str(path) for path in episode._history_watch_roots()]
        self.assertEqual(roots, [str(episode.workspace / 'history'), episode.history_roots[0],
                                 str(knowledge.resolve() / 'handoffs')])

    def test_a_new_index_with_a_played_layout_file_is_not_fresh(self):
        from mibot_rua import history
        write_campaign_run(self.campaign, 'c1', 27, 1, task='cover_blocks', digest='aaa')
        write_campaign_run(self.campaign, 'c2', 41, 2, task='cover_blocks', digest='aaa')  # same content, new index
        write_campaign_run(self.campaign, 'c3', 49, 3, task='cover_blocks', digest='bbb')
        # Tic-tac-toe's files hold one board; the opponent's moves follow the index, so a new index is a new episode.
        write_campaign_run(self.campaign, 't1', 1, 4, task='play_tic_tac_toe', digest='ccc')
        write_campaign_run(self.campaign, 't2', 2, 5, task='play_tic_tac_toe', digest='ccc')
        self.assertEqual(history.episode_kinds(self.campaign),
                         {'c1': 'fresh', 'c2': 'retry', 'c3': 'fresh', 't1': 'fresh', 't2': 'fresh'})

    def test_a_run_record_without_session_statistics_reads_its_checkpoint(self):
        from mibot_rua import history
        write_campaign_run(self.campaign, 'r1', 0, 1, reads=None)
        (self.campaign / 'r1' / 'session' / 'session.json').write_text(json.dumps(
            {'stats': {'history_reads_in_episode': 2}}))
        write_campaign_run(self.campaign, 'r2', 1, 2, reads=None)
        (self.campaign / 'r2' / 'session' / 'session.json').write_text(json.dumps({'stats': {}}))  # older checkpoint
        self.assertEqual(history.episode_kinds(self.campaign), {'r1': 'history', 'r2': 'unrecorded'})

    def test_a_long_chain_counts_its_oldest_episodes_in_one_line(self):
        from mibot_rua import history
        ok = {'benchmark_success': True, 'official_score': 1.0, 'physical_steps': 500, 'benchmark_step_limit': 800}
        records = [write_campaign_run(self.campaign, f'r{n:02d}', n % 7, n, external=ok if n % 3 == 0 else None)
                   for n in range(1, 41)]
        lines = history.episode_list(self.campaign, records)
        self.assertEqual(len(lines), history.EPISODE_ROWS + 1)
        self.assertEqual(lines[0], '- 10 earlier episodes (r01 to r10) on layouts 0, 1, 2, 3, 4, 5, 6: 7 fresh, '
                                   '3 official successes (2 of them fresh); history() lists them one by one.')
        self.assertTrue(lines[1].startswith('- r11: layout 4, not fresh (layout played before); no official result'))
        self.assertTrue(lines[-1].startswith('- r40: '))


class PromptTextTest(unittest.TestCase):
    """Model-facing texts of the development guide, the robot guide and the task priors."""

    def test_development_guide_robot_guide_and_make_kong_prior(self):
        from mibot_rua.runtime import context
        development = context.read_prompt('development.md')
        self.assertIn('A useful handoff usually says what you tested and what happened, what is still unresolved, and '
                      'what you want to try next; write it in whatever form serves your next episode.', development)
        self.assertIn('- Watch for collisions while you explore. When an arm, a held object or the fingers bump, push '
                      'or knock something, note what caused it, and write what avoids it into the relevant skill.',
                      development)
        self.assertIn('only the frozen knowledge, which is the task brief, the video analysis, the experience archive, '
                      'the skills and tools with at least one piece of evidence (a skill or tool with no evidence, or a '
                      'retired one, is left out).', development)  # tools as well as skills
        self.assertIn('relying only on that knowledge;', development)
        robot = (context.GUIDES / 'ROBOT.md').read_text()
        self.assertIn('- A move carries the TCP along a straight line (move_to_mark: the joints straight to the '
                      'start pose); the whole arm, the wrist and the open fingers sweep the space in between. Nothing '
                      'checks that sweep against the other arm or against objects', robot)
        self.assertIn('In a development episode the step part reads `step n (eval budget N; return≈k)`', robot)
        # Unused SDK pieces left out of the guide; the SDK still accepts them.
        for unused in ('robot.cancel', 'robot.compare', 'robot.history', 'robot.inspect', 'mark_pose', '.adjust(',
                       'base |', 'timeout_s=8', 'bookmark'):
            self.assertNotIn(unused, robot)
        self.assertIn('A single motion or waypoint lasts at most 20 s. A trajectory, or its dry run, is checked before it '
                      'starts: if any waypoint lasts longer than 20 s or its `duration_s` would move an arm faster than these '
                      'limits, the whole trajectory is rejected without moving.', robot)
        self.assertIn('`exceeds_speed_limit`, which names each waypoint and arm that is too fast', robot)
        self.assertIn('To grasp, arrive first and then close with `set_width`; `gripper_width_m` suits opening or '
                      'pre-opening while the arm moves away or approaches.', robot)
        self.assertIn('robot.hold(duration_s=1.0)', robot)
        self.assertIn('only motion, or `robot.hold`, advances it, so after a release nothing settles or falls until the '
                      'next command.', robot)
        self.assertIn('would need a joint of that arm to exceed the 5 rad/s joint-speed limit, or to switch to another arm '
                      'configuration. Moving slower lowers the joint speed and sometimes passes; otherwise change the '
                      'orientation or the route.', robot)
        prior = context.load_priors()['make_kong']
        self.assertTrue(prior.startswith('This is a game of mahjong: draw, hold and set your tiles as a mahjong player '
                                         'would, following the usual mahjong conventions.'), prior[:200])

    def test_a_release_snapshot_holds_what_the_development_guide_says(self):
        """The frozen knowledge is the task brief, the video analysis, the admitted experiences and the active skills
        and tools with valid evidence; a skill or tool without evidence and a retired one are left out
        (development.md)."""
        from mibot_rua.knowledge.store import Knowledge
        from mibot_rua.tests.test_knowledge import SKILL
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            run = {'run_id': 'r1', 'task': 'pour_balls_into_vase', 'seed': 0, 'layout_id': 1,
                   'recording': str(root / 'r1' / 'recording')}
            frame = root / 'r1' / 'recording' / 'observations' / 'frame_000001'
            frame.mkdir(parents=True)
            for camera in ('cam_head', 'cam_left_wrist', 'cam_right_wrist'):
                (frame / f'{camera}.png').write_bytes(b'png')
            store = Knowledge(root / 'k', run, writable=True)
            store.init_brief('pour_balls_into_vase', 'Pour all the balls from the cup into the vase.')
            store.save_video_analysis('# Analysis', 'video')
            for name in ('lift.with-evidence', 'lift.no-evidence', 'lift.retired'):
                store.write_skill(name, SKILL, 'r')
            store.add_evidence('lift.with-evidence', 'effective', 'frame_000001')
            store.add_evidence('lift.retired', 'effective', 'frame_000001')
            store.retire_skill('lift.retired', 'contradicted')
            code = 'def double(x):\n    return 2 * x\n'
            for name in ('with_evidence', 'no_evidence', 'retired_tool'):
                store.write_tool(name, code, 'double(x) -> 2x.', 'r')
            store.add_evidence('with_evidence', 'effective', 'frame_000001')
            store.add_evidence('retired_tool', 'effective', 'frame_000001')
            store.retire_tool('retired_tool', 'contradicted')
            (root / 'k' / 'experience').mkdir()
            (root / 'k' / 'experience' / 'r1.jsonl').write_text(json.dumps({'id': 'e1', 'run_id': 'r1'}) + '\n')
            manifest = store.snapshot(full=True)
            files = set(manifest['files'])
            self.assertTrue({'task_briefs/pour_balls_into_vase.md', 'video/pour_balls_into_vase/analysis.md',
                             'experience/r1.jsonl', 'skills/lift.with-evidence.md'} <= files, files)
            self.assertFalse({'skills/lift.no-evidence.md', 'skills/lift.retired.md'} & files)
            tools = 'tools/pour_balls_into_vase/'
            self.assertTrue({tools + 'with_evidence.py', tools + 'with_evidence.json'} <= files, files)
            self.assertFalse({tools + 'no_evidence.py', tools + 'retired_tool.py'} & files)
            for path in (root / 'k').rglob('*'):
                if path.is_file():
                    path.chmod(0o644)


class StopRuleTest(unittest.TestCase):
    """A finish that keeps failing (here with PhysXBrokenError) must end the session, not loop."""

    def test_a_broken_simulator_ends_the_physical_episode(self):
        move = python('robot.arm("left").move_by(dz_m=0.02, speed_m_s=0.1)')
        finish = call('finish', summary='Lifted.', self_assessment='partial')
        decide = call('plan_next_episode', decision='switch_layout', layout_id=4, replay_to=None,
                      handoff='The simulator broke after the lift; try layout 4.')
        fx = EpisodeFixture([response(move), response(finish), response(decide)], split='development',
                            robot_options={'physx_broken_after_steps': 6})
        try:
            fx.spec['knowledge_dir'] = str(fx.root / 'knowledge')
            record = fx.run()
            self.assertEqual(record['status'], 'completed')
            outcome = record['session']['outcome']
            self.assertEqual(outcome['ended_by'], 'simulator_failure')
            self.assertEqual(outcome['reason'], 'PhysXBrokenError: PhysX broken envs detected: [0]')
            self.assertEqual(record['simulator_failure'], outcome['reason'])
            self.assertIn('PhysXBrokenError', outputs_for(fx.model.payloads[2], finish['call_id']))
            note = user_texts(fx.model.payloads[2])[-1]
            self.assertTrue(note.startswith('The simulator failed (PhysXBrokenError: PhysX broken envs detected: [0]), '
                                            'so the physical episode has ended: the robot can no longer move or be '
                                            'observed, but python_exec still works'), note)
            self.assertIn('Before choosing the next episode:', note)
            self.assertEqual(record['session']['decision']['layout_id'], 4)
            self.assertEqual(len(fx.model.payloads), 3)
        finally:
            fx.close()

    def test_the_same_failure_again_and_again_stops_the_session(self):
        from mibot_rua.tests.scripted_model import message
        finish = [call('finish', summary='Done.', self_assessment='partial') for _ in range(6)]
        steps = []
        for item in finish:
            steps += [response(item), response(message('finish failed; I will try again.'))]
        decide = call('plan_next_episode', decision='switch_layout', layout_id=4, replay_to=None, handoff='h')
        # Without the stop, the scripted model would keep calling finish; after the third identical failure the
        # session stops and the episode consolidates without the robot, where the next reply decides.
        steps = steps[:5] + [response(decide)] + steps[5:]
        fx = EpisodeFixture(steps, split='development', robot_options={'finish_error': 'the service is wedged'})
        try:
            fx.spec['knowledge_dir'] = str(fx.root / 'knowledge')
            record = fx.run()
            self.assertEqual(record['status'], 'completed')
            self.assertEqual(record['recovery']['from'], 'needs_attention')
            self.assertEqual(record['recovery']['error']['reason'], 'repeated_failure')
            self.assertIn('finish failed the same way 3 times in a row', record['recovery']['error']['message'])
            self.assertEqual(record['session']['decision']['layout_id'], 4)
            self.assertEqual(len(fx.model.payloads), 6)  # three finish calls, two text replies, the decision
            note = ' '.join(user_texts(fx.model.payloads[5]))
            self.assertIn('The harness stopped the physical episode (finish failed the same way 3 times', note)
        finally:
            fx.close()

    def test_text_naming_a_physx_failure_does_not_end_the_episode(self):
        # Only the simulator's own state counts (its exit, its developer-only service log), never text the model can
        # write: a printed error name, a skill or an experience quoting it.
        fake = python('print("PhysXBrokenError: PhysX broken envs detected: [0]")\n'
                      'raise RuntimeError("PhysXFatalError: copied from my notes")')
        move = python('robot.arm("left").move_by(dz_m=0.02)')
        finish = call('finish', summary='s', self_assessment='fail')
        fx = EpisodeFixture([response(fake), response(move), response(finish)], robot_options={'step_limit': 600})
        try:
            record = fx.run()
            self.assertEqual(record['session']['outcome']['ended_by'], 'finish')
            self.assertEqual(record['status'], 'completed')
            self.assertNotIn('simulator_failure', record)
        finally:
            fx.close()

    def test_the_models_own_call_failing_again_and_again_ends_its_attempt(self):
        stuck = [python('assert robot.observe()["control_step"] > 5, "not yet"') for _ in range(3)]
        # Evaluation: the attempt ends as it stands and is scored (not run again).
        fx = EpisodeFixture([response(call) for call in stuck], robot_options={'step_limit': 600})
        try:
            record = fx.run()
            self.assertEqual(record['session']['outcome']['ended_by'], 'repeated_failure')
            self.assertEqual(record['status'], 'completed')
            self.assertIn('benchmark_success', record['external_result'])
            self.assertEqual(len(fx.model.payloads), 3)
        finally:
            fx.close()
        # Development: the physical episode ends and the consolidation follows in the same session.
        stuck = [python('assert robot.observe()["control_step"] > 5, "not yet"') for _ in range(3)]
        decide = call('plan_next_episode', decision='switch_layout', layout_id=4, replay_to=None, handoff='h')
        fx = EpisodeFixture([response(call) for call in stuck] + [response(decide)], split='development')
        try:
            fx.spec['knowledge_dir'] = str(fx.root / 'knowledge')
            record = fx.run()
            self.assertEqual(record['status'], 'completed')
            self.assertNotIn('recovery', record)
            note = user_texts(fx.model.payloads[3])[-1]
            self.assertTrue(note.startswith('python_exec failed the same way 3 times in a row, so the harness ended the '
                                            'physical episode'), note)
            self.assertEqual(record['session']['decision']['layout_id'], 4)
        finally:
            fx.close()

    def test_only_the_exception_line_of_a_physx_failure_counts(self):
        from mibot_rua.episode import PHYSX_FAILURE

        def reason(log):
            match = PHYSX_FAILURE.search(log)
            return match.group(1) if match else None
        self.assertEqual(reason('Traceback ...\nsrc.eval_client.physx_warning_monitor.PhysXBrokenError: PhysX broken '
                                'envs detected: [0]\n'), 'PhysXBrokenError: PhysX broken envs detected: [0]')
        self.assertEqual(reason('Traceback ...\nsrc.eval_client.main.PhysXFatalError\n'), 'PhysXFatalError')
        self.assertIsNone(reason("ValueError: unknown bookmark 'PhysXBrokenError: x'\n"))

    def test_a_lowered_compaction_threshold_also_applies_to_development(self):
        fx = EpisodeFixture([response(call('finish', summary='s', self_assessment='unclear')),
                             response(call('plan_next_episode', decision='switch_layout', layout_id=2, replay_to=None,
                                           handoff='h'))], split='development')
        try:
            fx.config['compact_threshold'] = 150000
            fx.run()
            self.assertEqual(fx.model.payloads[0]['context_management'][0]['compact_threshold'], 150000)
        finally:
            fx.close()

    def test_a_broken_simulator_in_an_evaluation_is_run_again(self):
        move = python('robot.arm("left").move_by(dz_m=0.02, speed_m_s=0.1)')
        finish = call('finish', summary='s', self_assessment='fail')
        fx = EpisodeFixture([response(move), response(finish)], robot_options={'step_limit': 600,
                                                                               'physx_broken_after_steps': 6})
        try:
            record = fx.run()
            self.assertEqual(record['session']['outcome']['ended_by'], 'simulator_failure')
            self.assertEqual(record['status'], 'interrupted')  # RoboDojo abandons such an episode: not scored
            self.assertEqual(len(fx.model.payloads), 2)
        finally:
            fx.close()


if __name__ == '__main__':
    unittest.main()
