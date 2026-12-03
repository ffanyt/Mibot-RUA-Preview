import json
import os
from pathlib import Path
import re
import sys
import tempfile
import unittest

from mibot_rua.knowledge.store import Knowledge
from mibot_rua.manager import Campaign
from mibot_rua.runtime.client import DEFAULTS
from mibot_rua.tests.evaluation_records import record_official_evaluation
from mibot_rua.tests.fake_gateway import FakeGateway
from mibot_rua.tests.scripted_model import call, end_and_confirm, outputs_for, python, response, user_texts
from mibot_rua.tests.test_knowledge import SKILL

TASK = 'pour_balls_into_vase'
_SIGINT = {}


def setUpModule():
    # Some tests interrupt themselves with SIGINT; a shell that starts the tests in the
    # background ignores SIGINT, so install Python's normal handler for this module.
    import signal
    _SIGINT['handler'] = signal.signal(signal.SIGINT, signal.default_int_handler)


def tearDownModule():
    import signal
    signal.signal(signal.SIGINT, _SIGINT['handler'])


class Router:
    """Route requests to per-session scripts by the session's instructions."""

    def __init__(self, scripts):
        self.scripts = {kind: list(steps) for kind, steps in scripts.items()}
        self.payloads = {kind: [] for kind in scripts}

    @staticmethod
    def kind(payload):
        text = payload['instructions']
        if 'release review' in text:
            return 'release'
        if 'You maintain the skill library' in text:
            return 'curation'
        if 'Development episode\n' in text:
            return 'dev'
        if 'Evaluation episode\n' in text:
            return 'eval'
        if 'official demonstration video' in text:
            return 'video'
        return 'dev'

    def __call__(self, payload):
        kind = self.kind(payload)
        self.payloads[kind].append(payload)
        steps = self.scripts[kind]
        if not steps:
            return 500, {'error': {'message': f'{kind} script exhausted'}}, None
        step = steps.pop(0)
        step = step(payload) if callable(step) else step
        return (step[0], step[1], None) if isinstance(step, tuple) else (200, step, None)


class CampaignTest(unittest.TestCase):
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

    def test_development_curation_release_and_evaluation(self):
        dev = [
            response(python('r = robot.arm("left").move_by(dz_m=0.02)')),
            response(call('finish', summary='Lifted.', self_assessment='partial')),
            response(python(f'print(write_skill("grasp.cup-side", {SKILL!r}, "held on layout 1"))\n'
                            'print(add_evidence("grasp.cup-side", "effective", r["end_observation_id"]))\n'
                            'log_experience("Side grasp held.", "success", skills_used=["grasp.cup-side"])')),
            response(call('plan_next_episode', decision='switch_layout', layout_id=2, replay_to=None,
                          handoff='Try the side grasp on layout 2.')),
            response(python('skill("grasp.cup-side")\nhistory()')),
            response(call('finish', summary='Checked.', self_assessment='unclear')),
            *end_and_confirm('Done.'),
        ]
        curation = [
            response(python('print(search_experience())\n'
                            'print(update_brief("Best-known approach", "Side grasp at mid-height '
                            '(effective: layouts 1).", "episode 1"))')),
            response(call('end_session', summary='Updated the brief.')),
        ]
        release = [response(call('end_session', summary='Nothing to retire.'))]
        evaluation = [
            response(python('print(skills())\nprint(search_experience())\n'
                            'write_skill("x.y", "text", "r")')),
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
            self.assertEqual([e['layout_id'] for e in state['episodes']], [1, 2])
            self.assertEqual(state['episodes'][1]['parent_run'], state['episodes'][0]['run_id'])
            self.assertEqual(len(state['curations']), 1)
            second = router.payloads['dev'][4]['instructions']
            self.assertIn('- grasp.cup-side [manipulation] The cup stands upright', second)
            self.assertIn('judged effective on layouts 1 (evidence: fresh 1 effective)', second)
            self.assertIn('Side grasp at mid-height (effective: layouts 1).', second)
            self.assertIn('Try the side grasp on layout 2.', second)
            opened = outputs_for(router.payloads['dev'][5], router.payloads['dev'][5]['input'][-2]['call_id'])
            self.assertIn('Skill grasp.cup-side', opened)
            self.assertIn('# Development history', opened)
            curation_opening = user_texts(router.payloads['curation'][0])[0]
            self.assertIn('Current skill index:', curation_opening)
            self.assertIn(state['episodes'][0]['run_id'], curation_opening)
            self.assertEqual(Knowledge(campaign.knowledge_dir).problems(), [])
            # The first end got the readiness review; the second confirmed it, and both records say so.
            review = outputs_for(router.payloads['dev'][7], router.payloads['dev'][7]['input'][-2]['call_id'])
            self.assertIn('End is not recorded yet', review)
            self.assertIn(f"- {state['episodes'][0]['run_id']}: layout 1, fresh;", review)
            # The second episode called history() during its physical episode: not a fresh attempt.
            self.assertIn(f"- {state['episodes'][1]['run_id']}: layout 2, not fresh (history/ opened);", review)
            self.assertEqual(state['episodes'][1]['end_review']['outcome'], 'end confirmed')
            self.assertIsNone(state['episodes'][0]['end_review'])
            logged = [json.loads(line) for line in (campaign.dir / 'manager.jsonl').read_text().splitlines()]
            self.assertEqual([(row['run_id'], row['outcome']) for row in logged if row['event'] == 'end_review'],
                             [(state['episodes'][1]['run_id'], 'end confirmed')])

            manifest = campaign.release()
            record_official_evaluation(campaign.runs_root, campaign.task, manifest['id'])  # seeds 1/2 open
            self.assertTrue(manifest['full'])
            self.assertIn(f"experience/{state['episodes'][0]['run_id']}.jsonl", manifest['files'])
            os.environ['FAKE_ROBOT_OPTIONS'] = json.dumps({'step_limit': 600})
            results = campaign.evaluate(manifest['id'], episodes=[(1, 27)])
            self.assertEqual(results[0]['status'], 'completed')
            self.assertEqual(results[0]['external_result']['benchmark_success'], False)
            eval_output = outputs_for(router.payloads['eval'][1], router.payloads['eval'][1]['input'][-2]['call_id'])
            self.assertIn('grasp.cup-side', eval_output)
            self.assertIn('[success] Side grasp held.', eval_output)
            self.assertIn("NameError: name 'write_skill' is not defined", eval_output)
            self.assertIn('Evaluation episode', router.payloads['eval'][0]['instructions'])
            self.assertIn('grasp.cup-side', router.payloads['eval'][0]['instructions'])
            evaluation_file = self.root / 'runs' / f"feas_pour_balls_into_vase_c1_{manifest['id'][:8]}" / 'evaluation.json'
            self.assertTrue(evaluation_file.is_file())
            from mibot_rua.report import build, markdown
            report = build(campaign.dir)
            self.assertEqual([row['layout'] for row in report['episodes']], [1, 2])
            self.assertEqual(report['episodes'][0]['decision'], 'switch_layout')
            self.assertGreater(report['episodes'][0]['model_calls'], 0)
            self.assertEqual(report['knowledge'][TASK]['active_skills'], 1)
            self.assertIn('| run_id | layout |', markdown(report['episodes']))
            evaluation_report = build(evaluation_file.parent)
            self.assertEqual(evaluation_report['evaluation']['episodes'], 1)
            # The evaluation actor could not see any external result.
            for payload in router.payloads['eval'] + router.payloads['dev'] + router.payloads['curation']:
                self.assertNotIn('benchmark_success', json.dumps(payload))



class StopTest(unittest.TestCase):
    def test_stop_signals_the_recorded_manager_and_waits_for_the_lock(self):
        import subprocess
        from mibot_rua.manager import stop
        with tempfile.TemporaryDirectory() as temp:
            code = ('import sys, time\nfrom mibot_rua.manager import Campaign\nfrom mibot_rua.run import stop_on_sigterm\n'
                    'stop_on_sigterm()\n'
                    f'handle = Campaign({temp!r}, "c9", "deposit_coin", {{}}).locked()\nhandle.__enter__()\n'
                    'print("locked", flush=True)\n'
                    'try:\n    time.sleep(60)\nexcept KeyboardInterrupt:\n    print("interrupted", flush=True)\n')
            proc = subprocess.Popen([sys.executable, '-c', code], stdout=subprocess.PIPE, text=True)
            try:
                self.assertEqual(proc.stdout.readline().strip(), 'locked')
                result = stop(temp, 'c9', wait_s=20)
                self.assertTrue(result['stopped'], result)
                self.assertEqual(proc.stdout.readline().strip(), 'interrupted')
                self.assertFalse(stop(temp, 'c9')['stopped'])
            finally:
                proc.kill()
                proc.wait()
                proc.stdout.close()


class CampaignFixture:
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.root = Path(self.temp.name)
        self.saved = os.environ.get('FAKE_ROBOT_OPTIONS')
        os.environ['FAKE_ROBOT_OPTIONS'] = '{}'

    def tearDown(self):
        if self.saved is None:
            os.environ.pop('FAKE_ROBOT_OPTIONS', None)
        else:
            os.environ['FAKE_ROBOT_OPTIONS'] = self.saved
        for path in self.root.rglob('*'):
            if path.is_file() and not path.is_symlink():
                path.chmod(0o644)
        self.temp.cleanup()

    def campaign(self, gateway, name='c2', task=TASK):
        config = dict(DEFAULTS, base_url=gateway.base_url, api_key='sk-restart-test-0000', api_retries=0)
        defaults = {'simulator': [sys.executable, '-m', 'mibot_rua.tests.fake_sim'], 'startup_timeout_s': 30,
                    'lock_file': str(self.root / 'sim.lock'), 'model_api_waits_s': ()}
        return Campaign(self.root / 'runs', name, task, config, episode_defaults=defaults)


class RestartTest(CampaignFixture, unittest.TestCase):
    def test_a_failed_episode_consolidates_on_restart_and_the_chain_continues(self):
        bad = (400, {'error': {'type': 'invalid_request_error', 'message': 'bad request'}})
        router = Router({'dev': [
            bad, bad,  # the episode and its immediate recovery both fail
            response(call('plan_next_episode', decision='switch_layout', layout_id=6, replay_to=None,
                          handoff='The first episode failed at once; try layout 6.')),  # recovery after restart
            response(call('finish', summary='s', self_assessment='unclear')),
            *end_and_confirm('done')]})
        with FakeGateway(router) as gateway:
            campaign = self.campaign(gateway)
            state = campaign.develop(start_layout=5)
            self.assertEqual(state['status'], 'needs_attention')
            self.assertEqual(state['episodes'][0]['error']['reason'], 'model_request')
            self.assertEqual(state['next'], {'layout_id': 5, 'parent_run': state['episodes'][0]['run_id'],
                                             'replay_to': None})
            state = campaign.develop(start_layout=0)  # start_layout is ignored after the first episode
            self.assertEqual(state['status'], 'ended')
            first, second = state['episodes']
            self.assertTrue(first['recovered'])
            self.assertEqual(first['decision']['layout_id'], 6)
            self.assertEqual((second['layout_id'], second['parent_run']), (6, first['run_id']))
            recovery = router.payloads['dev'][2]
            self.assertTrue(any('The harness stopped the physical episode' in part['text']
                                for part in recovery['input'][-1]['content'] if part['type'] == 'input_text'))
            self.assertIn('try layout 6', router.payloads['dev'][3]['instructions'])

    def test_an_interrupted_episode_is_recorded_and_consolidated_after_restart(self):
        import signal

        def interrupt(payload):
            os.kill(os.getpid(), signal.SIGINT)  # like SIGTERM from `mibot_rua.run stop`
            return response(python('print("never delivered")'))
        router = Router({'dev': [
            response(python('robot.arm("left").move_by(dz_m=0.01)')), interrupt,
            response(call('plan_next_episode', decision='reset_same', layout_id=None, replay_to=None,
                          handoff='Interrupted; start again.')),
            response(call('finish', summary='s', self_assessment='unclear')),
            *end_and_confirm('done')]})
        with FakeGateway(router) as gateway:
            campaign = self.campaign(gateway, 'c3')
            with self.assertRaises(KeyboardInterrupt):
                campaign.develop(start_layout=2)
            state = campaign.load()
            self.assertEqual(state['status'], 'interrupted')
            self.assertEqual(state['episodes'][0]['status'], 'interrupted')
            state = campaign.develop()  # the lock was released by the interrupted run
            self.assertEqual(state['status'], 'ended')
            self.assertEqual([e['layout_id'] for e in state['episodes']], [2, 2])
            self.assertEqual(len({e['run_id'] for e in state['episodes']}), 2)
            self.assertEqual(state['episodes'][0]['decision']['decision'], 'reset_same')
            first = json.loads((campaign.dir / state['episodes'][0]['run_id'] / 'run.json').read_text())
            self.assertEqual(len(first['recovery']['source']['sha256']), 64)  # which code consolidated it

    def test_run_numbers_skip_existing_directories_and_names_are_checked(self):
        with FakeGateway(Router({'dev': []})) as gateway:
            campaign = self.campaign(gateway, 'c4')
            (campaign.dir / 'pour_balls_into_vase_c4_007_l3').mkdir(parents=True)
            self.assertEqual(campaign._next_number(), 8)
            with self.assertRaises(ValueError):
                self.campaign(gateway, 'a' * 49)
            with self.assertRaises(ValueError):
                self.campaign(gateway, 'bad name')
            with campaign.locked():
                with campaign.locked():  # re-entrant in one process
                    pass
                with self.assertRaises(RuntimeError):
                    with self.campaign(gateway, 'c4').locked():
                        pass

    def test_curation_on_a_fresh_campaign_initializes_the_brief(self):
        router = Router({'curation': [response(call('end_session', summary='nothing yet'))]})
        with FakeGateway(router) as gateway:
            campaign = self.campaign(gateway, 'c5')
            session_id, result = campaign.curate()
            self.assertEqual(result['status'], 'completed')
            self.assertIn('Pour all the balls from the cup into the vase.',
                          Knowledge(campaign.knowledge_dir).brief(TASK))

    def test_orphaned_simulators_are_stopped(self):
        import subprocess
        with FakeGateway(Router({'dev': []})) as gateway:
            campaign = self.campaign(gateway, 'c6')
            run_dir = campaign.dir / 'pour_balls_into_vase_c6_001_l0'
            run_dir.mkdir(parents=True)
            orphan = subprocess.Popen([sys.executable, '-c', 'import time; time.sleep(120)', 'simulator',
                                       'pour_balls_into_vase_c6_001_l0'], start_new_session=True)
            try:
                (run_dir / 'run.json').write_text(json.dumps({'run_id': 'pour_balls_into_vase_c6_001_l0', 'simulator_pid': orphan.pid}))
                campaign.reap_orphans()
                self.assertIsNotNone(orphan.wait(timeout=20))
            finally:
                if orphan.poll() is None:
                    orphan.kill()
                    orphan.wait()


class EvaluationRerunTest(unittest.TestCase):
    def test_rerun_keeps_completed_episodes_and_retries_the_rest(self):
        temp = tempfile.TemporaryDirectory()
        root = Path(temp.name)
        saved = os.environ.get('FAKE_ROBOT_OPTIONS')
        os.environ['FAKE_ROBOT_OPTIONS'] = json.dumps({'step_limit': 600})
        bad = (400, {'error': {'type': 'invalid_request_error', 'message': 'bad request'}})
        finish = response(call('finish', summary='s', self_assessment='fail'))
        router = Router({'release': [response(call('end_session', summary='ok'))],
                         'eval': [finish, bad, finish]})
        try:
            with FakeGateway(router) as gateway:
                config = dict(DEFAULTS, base_url=gateway.base_url, api_key='sk-eval-test-00000', api_retries=0)
                defaults = {'simulator': [sys.executable, '-m', 'mibot_rua.tests.fake_sim'], 'startup_timeout_s': 30,
                            'lock_file': str(root / 'sim.lock'), 'model_api_waits_s': ()}
                campaign = Campaign(root / 'runs', 'c7', TASK, config, episode_defaults=defaults)
                manifest = campaign.release()
                record_official_evaluation(campaign.runs_root, campaign.task, manifest['id'])  # seeds 1/2 open
                results = campaign.evaluate(manifest['id'], episodes=[(1, 27), (2, 41)])
                self.assertEqual([r['status'] for r in results], ['completed', 'needs_attention'])
                results = campaign.evaluate(manifest['id'], episodes=[(1, 27), (2, 41)])
                self.assertEqual([(r['layout_id'], r['attempt'], r['status']) for r in results],
                                 [(27, 1, 'completed'), (41, 1, 'needs_attention'), (41, 2, 'completed')])
                self.assertTrue(results[-1]['run_id'].endswith('_e2_a2'))  # numbered, no seed or layout
                self.assertEqual(len(router.payloads['eval']), 3)
        finally:
            if saved is None:
                os.environ.pop('FAKE_ROBOT_OPTIONS', None)
            else:
                os.environ['FAKE_ROBOT_OPTIONS'] = saved
            for path in root.rglob('*'):
                if path.is_file() and not path.is_symlink():
                    path.chmod(0o644)
            temp.cleanup()

    def test_episode_numbers_stay_with_their_episode_when_the_list_changes(self):
        from mibot_rua.manager import episode_numbers
        self.assertEqual(episode_numbers('holdout_x', [], [(1, 26), (1, 27), (2, 26)]),
                         {(1, 26): 1, (1, 27): 2, (2, 26): 3})
        earlier = [{'run_id': 'holdout_x_e1', 'seed': 1, 'layout_id': 26},
                   {'run_id': 'holdout_x_e3_a2', 'seed': 1, 'layout_id': 28},  # not in the current list
                   {'run_id': 'holdout_x_s2_l54', 'seed': 2, 'layout_id': 54}]  # another run-ID format
        self.assertEqual(episode_numbers('holdout_x', earlier, [(1, 26), (1, 27), (2, 26), (2, 27)]),
                         {(1, 26): 1, (1, 28): 3, (1, 27): 2, (2, 26): 4, (2, 27): 5})


class CurationCountTest(CampaignFixture, unittest.TestCase):
    def test_an_episode_that_fails_before_its_directory_keeps_its_run_number(self):
        import fcntl
        router = Router({'dev': [response(call('finish', summary='s', self_assessment='unclear')),
                                 *end_and_confirm('done')]})
        with FakeGateway(router) as gateway:
            campaign = self.campaign(gateway, name='c31')
            with open(campaign.defaults['lock_file'], 'a') as held:  # another simulator run holds the lock
                fcntl.flock(held, fcntl.LOCK_EX | fcntl.LOCK_NB)
                state = campaign.develop(start_layout=2, max_episodes=1)
                fcntl.flock(held, fcntl.LOCK_UN)
            self.assertEqual([(e['run_id'], e['status']) for e in state['episodes']], [('pour_balls_into_vase_c31_001_l2', 'failed')])
            self.assertFalse((campaign.dir / 'pour_balls_into_vase_c31_001_l2').exists())
            state = campaign.develop(max_episodes=1)
            self.assertEqual([e['run_id'] for e in state['episodes']], ['pour_balls_into_vase_c31_001_l2', 'pour_balls_into_vase_c31_002_l2'])
            self.assertEqual(campaign._sessions(state['episodes']), 1)

    def test_a_simulator_that_fails_to_start_does_not_count_toward_curation(self):
        def episode(layout):
            return [response(call('finish', summary='s', self_assessment='unclear')),
                    response(call('plan_next_episode', decision='switch_layout', layout_id=layout, replay_to=None,
                                  handoff=f'Go to layout {layout}.'))]
        router = Router({'dev': episode(3) + episode(4) + episode(5),
                         'curation': [response(call('end_session', summary='curated'))]})
        with FakeGateway(router) as gateway:
            campaign = self.campaign(gateway, name='c30')
            fake = campaign.defaults['simulator']
            campaign.develop(start_layout=2, max_episodes=1, curate_every=3)
            campaign.defaults['simulator'] = [sys.executable, '-c', 'raise SystemExit(3)']
            state = campaign.develop(max_episodes=1, curate_every=3)
            self.assertEqual(state['episodes'][-1]['status'], 'failed')
            campaign.defaults['simulator'] = fake
            state = campaign.develop(max_episodes=1, curate_every=3)
            self.assertEqual((len(state['episodes']), state['curations']), (3, []))  # two sessions so far
            state = campaign.develop(max_episodes=1, curate_every=3)
            self.assertEqual([(c['after_episodes'], c['after_sessions']) for c in state['curations']], [(4, 3)])
            self.assertEqual(len(router.payloads['curation']), 1)


class PauseRequestTest(CampaignFixture, unittest.TestCase):
    def test_a_pause_request_lets_the_episode_finish_then_pauses(self):
        from mibot_rua.manager import PAUSE_FILE, request_pause
        runs = self.root / 'runs'

        def finish_and_request_pause(payload):
            self.assertTrue(request_pause(runs, 'c40')['pause_requested'])
            return response(call('finish', summary='s', self_assessment='unclear'))
        router = Router({'dev': [finish_and_request_pause,
                                 response(call('plan_next_episode', decision='switch_layout', layout_id=4,
                                               replay_to=None, handoff='Try layout 4.')),
                                 response(call('finish', summary='s', self_assessment='unclear')),
                                 *end_and_confirm('done')]})
        with FakeGateway(router) as gateway:
            campaign = self.campaign(gateway, name='c40')
            state = campaign.develop(start_layout=3)
            self.assertEqual((state['status'], len(state['episodes'])), ('paused', 1))
            self.assertIn('operator', state['stopped_because'])
            self.assertFalse((campaign.dir / PAUSE_FILE).exists())
            state = campaign.develop()  # continues with the model's plan
            self.assertEqual((state['status'], [e['layout_id'] for e in state['episodes']]), ('ended', [3, 4]))
        self.assertEqual(request_pause(runs, 'c40')['pause_requested'], False)  # no manager is running

    def test_evaluate_keeps_a_running_managers_pause_request(self):
        from mibot_rua.manager import PAUSE_FILE
        from mibot_rua.run import evaluate
        with FakeGateway(Router({})) as gateway:
            campaign = self.campaign(gateway, name='c42')
            other = self.campaign(gateway, name='c42')
            with other.locked():  # a manager is running this campaign and has been asked to pause
                (campaign.dir / PAUSE_FILE).write_text('now\n')
                with self.assertRaises(RuntimeError):
                    evaluate(campaign, 'no-such-snapshot', None, None)
                self.assertTrue((campaign.dir / PAUSE_FILE).exists())
            with self.assertRaises(Exception):  # no manager: the left-over request is cleared, then evaluate runs
                evaluate(campaign, 'no-such-snapshot', None, None)
            self.assertFalse((campaign.dir / PAUSE_FILE).exists())

    def test_an_evaluation_pauses_between_episodes_and_continues(self):
        from mibot_rua.manager import request_pause
        os.environ['FAKE_ROBOT_OPTIONS'] = json.dumps({'step_limit': 600})
        runs = self.root / 'runs'

        def finish_and_request_pause(payload):
            request_pause(runs, 'c41')
            return response(call('finish', summary='s', self_assessment='fail'))
        router = Router({'release': [response(call('end_session', summary='ok'))],
                         'eval': [finish_and_request_pause, response(call('finish', summary='s',
                                                                              self_assessment='fail'))]})
        with FakeGateway(router) as gateway:
            campaign = self.campaign(gateway, name='c41')
            manifest = campaign.release()
            record_official_evaluation(campaign.runs_root, campaign.task, manifest['id'])  # seeds 1/2 open
            results = campaign.evaluate(manifest['id'], episodes=[(1, 27), (1, 28)])
            self.assertEqual([(r['layout_id'], r['status']) for r in results], [(27, 'completed')])
            results = campaign.evaluate(manifest['id'], episodes=[(1, 27), (1, 28)])
            self.assertEqual([(r['layout_id'], r['status']) for r in results], [(27, 'completed'),
                                                                                (28, 'completed')])


class PriorUpdateTest(CampaignFixture, unittest.TestCase):
    def test_a_changed_prior_reaches_an_existing_brief(self):
        from mibot_rua.runtime import context as context_module
        with FakeGateway(Router({})) as gateway:
            campaign = self.campaign(gateway, name='c50')
            campaign.ensure_brief()
            store = Knowledge(campaign.knowledge_dir, {'task': TASK, 'run_id': 'r1'}, writable=True)
            store.update_brief('Best-known approach', '[L0] Tip slowly.', 'from an episode')
            original = context_module.load_priors
            # the brief's developer section takes the task prior that load_priors() returns
            context_module.load_priors = lambda: {TASK: 'The vase is fixed. The cup is light.'}
            try:
                campaign.ensure_brief()
                campaign.ensure_brief()  # unchanged the second time
            finally:
                context_module.load_priors = original
            brief = store.brief(TASK)
            self.assertIn('The cup is light.', brief)
            self.assertIn('[L0] Tip slowly.', brief)
            ops = [entry['op'] for entry in store.changelog()]
            self.assertEqual(ops.count('init_brief'), 2)  # created, then updated once
            self.assertEqual(campaign.store().problems(), [])


class RestartAndEvaluationTest(CampaignFixture, unittest.TestCase):
    """The restart and evaluation paths."""

    def test_an_interrupt_while_the_simulator_stops_keeps_the_decision(self):
        import mibot_rua.episode as episode_module
        original = episode_module.stop_simulator
        calls = {'n': 0}

        def stop_then_interrupt(sim, run_dir, wait_s=45):
            code = original(sim, run_dir, wait_s)
            calls['n'] += 1
            if calls['n'] == 1:
                raise KeyboardInterrupt('second Ctrl-C during cleanup')
            return code
        router = Router({'dev': [
            response(call('finish', summary='s', self_assessment='unclear')),
            response(call('plan_next_episode', decision='switch_layout', layout_id=3, replay_to=None,
                          handoff='go to 3')),
            response(call('finish', summary='s', self_assessment='unclear')),
            *end_and_confirm('done')]})
        episode_module.stop_simulator = stop_then_interrupt
        try:
            with FakeGateway(router) as gateway:
                campaign = self.campaign(gateway, 'c8')
                with self.assertRaises(KeyboardInterrupt):
                    campaign.develop(start_layout=1)
                record = json.loads((campaign.dir / campaign.load()['episodes'][0]['run_id'] / 'run.json').read_text())
                self.assertTrue(record['wall_finished'])
                self.assertEqual(record['status'], 'completed')
                self.assertEqual(record['session']['decision']['layout_id'], 3)
                state = campaign.load()
                self.assertEqual(state['next']['layout_id'], 3)
                state = campaign.develop()
                self.assertEqual(state['status'], 'ended')
                self.assertEqual([e['layout_id'] for e in state['episodes']], [1, 3])
        finally:
            episode_module.stop_simulator = original

    def test_a_run_without_a_session_does_not_replace_the_next_episode(self):
        router = Router({'dev': [
            response(python('robot.arm("left").move_by(dz_m=0.01)')),
            lambda payload: response(call('plan_next_episode', decision='reset_same', layout_id=None,
                                          replay_to=None, handoff='again')),
        ]})
        # The first episode needs finish before plan_next_episode.
        router.scripts['dev'].insert(1, response(call('finish', summary='s', self_assessment='unclear')))
        with FakeGateway(router) as gateway:
            campaign = self.campaign(gateway, 'c9')
            state = campaign.develop(start_layout=2, max_episodes=1)
            first = state['episodes'][0]['run_id']
            self.assertEqual(state['next']['parent_run'], first)
            os.environ['FAKE_ROBOT_OPTIONS'] = json.dumps({'no_such_option': 1})  # the simulator dies at startup
            state = campaign.develop(max_episodes=1)
            self.assertEqual(state['episodes'][-1]['status'], 'failed')
            self.assertEqual(state['next']['parent_run'], first)  # unchanged: the failed run had no session

    def test_a_modified_parent_stops_the_campaign_with_a_reason(self):
        with FakeGateway(Router({'dev': []})) as gateway:
            campaign = self.campaign(gateway, 'c10')
            run_dir = campaign.dir / 'pour_balls_into_vase_c10_001_l0'
            (run_dir / 'session').mkdir(parents=True)
            (run_dir / 'session' / 'session.json').write_text('{}')
            record = {'schema': 'mibot_rua_run/1', 'run_id': run_dir.name, 'task': TASK, 'seed': 0, 'layout_id': 0,
                      'split': 'development', 'status': 'completed', 'wall_finished': 'x',
                      'source_integrity': 'modified',
                      'session': {'decision': {'decision': 'reset_same', 'layout_id': None, 'replay_to': None}}}
            (run_dir / 'run.json').write_text(json.dumps(record))
            state = campaign.load()
            self.assertEqual(campaign._follow(state, record), 'stop')
            self.assertIn('source integrity not verified', state['stopped_because'])

    def test_quota_during_restart_consolidation_stops_before_a_new_episode(self):
        import signal

        def interrupt(payload):
            os.kill(os.getpid(), signal.SIGINT)
            return response(python('print(1)'))
        quota = (403, {'error': {'code': 'pre_consume_token_quota_failed', 'message': 'quota'}})
        router = Router({'dev': [response(python('robot.arm("left").move_by(dz_m=0.01)')), interrupt, quota]})
        with FakeGateway(router) as gateway:
            campaign = self.campaign(gateway, 'c11')
            with self.assertRaises(KeyboardInterrupt):
                campaign.develop(start_layout=0)
            state = campaign.develop()
            self.assertEqual(state['status'], 'needs_attention')
            self.assertIn('consolidation_failed', state['stopped_because'])
            self.assertEqual(len(state['episodes']), 1)
            self.assertEqual(len(router.payloads['dev']), 3)

    def test_evidence_checks_that_raise_do_not_block_snapshots(self):
        with FakeGateway(Router({'dev': []})) as gateway:
            campaign = self.campaign(gateway, 'c12')
            run_dir = campaign.dir / 'pour_balls_into_vase_c12_001_l0'
            (run_dir / 'recording').mkdir(parents=True)
            (run_dir / 'recording' / 'commands.jsonl').write_text('{"request": {"id": "abc')
            (run_dir / 'run.json').write_text(json.dumps({
                'schema': 'mibot_rua_run/1', 'run_id': run_dir.name, 'task': TASK, 'seed': 0, 'layout_id': 0,
                'split': 'development', 'wall_finished': 'x', 'source_integrity': 'verified'}))
            entry = {'run': run_dir.name, 'task': TASK, 'layout': 0, 'ref': 'abcdef12', 'kind': 'command',
                     'sha256': 'x'}
            self.assertEqual(campaign._safe_check(entry), 'command missing')  # the torn line hides only itself
            (run_dir / 'recording' / 'commands.jsonl').unlink()
            (run_dir / 'recording' / 'commands.jsonl').mkdir()  # an unreadable log: the check fails, not the snapshot
            self.assertTrue(campaign._safe_check(entry).startswith('check failed: IsADirectoryError'))

    def test_a_torn_line_does_not_hide_the_other_commands(self):
        import hashlib
        with FakeGateway(Router({'dev': []})) as gateway:
            campaign = self.campaign(gateway, 'c13')
            run_dir = campaign.dir / 'pour_balls_into_vase_c13_001_l0'
            (run_dir / 'recording').mkdir(parents=True)
            good = json.dumps({'request': {'id': 'abcdef12', 'method': 'move'},
                               'result': {'command_id': 'abcdef12', 'status': 'reached'}})
            (run_dir / 'recording' / 'commands.jsonl').write_text(good + '\n{"request": {"id": "0123')
            (run_dir / 'run.json').write_text(json.dumps({
                'schema': 'mibot_rua_run/1', 'run_id': run_dir.name, 'task': TASK, 'seed': 0, 'layout_id': 0,
                'split': 'development', 'wall_finished': 'x', 'source_integrity': 'verified'}))
            entry = {'run': run_dir.name, 'task': TASK, 'layout': 0, 'ref': 'abcdef12', 'kind': 'command',
                     'sha256': hashlib.sha256(good.encode()).hexdigest()}
            self.assertIsNone(campaign._safe_check(entry))


class EvaluationAttemptTest(unittest.TestCase):
    def test_interrupted_attempts_are_recorded_and_names_are_checked(self):
        import signal
        temp = tempfile.TemporaryDirectory()
        root = Path(temp.name)
        saved = os.environ.get('FAKE_ROBOT_OPTIONS')
        os.environ['FAKE_ROBOT_OPTIONS'] = json.dumps({'step_limit': 600})

        def interrupt(payload):
            os.kill(os.getpid(), signal.SIGINT)
            return response(python('print(1)'))
        router = Router({'release': [response(call('end_session', summary='ok'))],
                         'eval': [interrupt, response(call('finish', summary='s', self_assessment='fail'))]})
        try:
            with FakeGateway(router) as gateway:
                config = dict(DEFAULTS, base_url=gateway.base_url, api_key='sk-eval-test-00000', api_retries=0)
                defaults = {'simulator': [sys.executable, '-m', 'mibot_rua.tests.fake_sim'], 'startup_timeout_s': 30,
                            'lock_file': str(root / 'sim.lock'), 'model_api_waits_s': ()}
                campaign = Campaign(root / 'runs', 'c13', TASK, config, episode_defaults=defaults)
                manifest = campaign.release()
                record_official_evaluation(campaign.runs_root, campaign.task, manifest['id'])  # seeds 1/2 open
                with self.assertRaises(KeyboardInterrupt):
                    campaign.evaluate(manifest['id'], episodes=[(1, 27)])
                results = campaign.evaluate(manifest['id'], episodes=[(1, 27)])
                self.assertEqual([(r['attempt'], r['status']) for r in results], [(1, 'interrupted'), (2, 'completed')])
                other = Campaign(root / 'runs', 'c13', 'deposit_coin', config, episode_defaults=defaults)
                with self.assertRaises(ValueError):
                    other.evaluate(manifest['id'], episodes=[(1, 27)],
                                   evaluation_name=f"feas_pour_balls_into_vase_c13_{manifest['id'][:8]}")
        finally:
            if saved is None:
                os.environ.pop('FAKE_ROBOT_OPTIONS', None)
            else:
                os.environ['FAKE_ROBOT_OPTIONS'] = saved
            for path in root.rglob('*'):
                if path.is_file() and not path.is_symlink():
                    path.chmod(0o644)
            temp.cleanup()


class RestartAndCleanupTest(CampaignFixture, unittest.TestCase):
    """The restart and cleanup paths."""

    def patch(self, module, name, replacement):
        original = getattr(module, name)
        setattr(module, name, replacement)
        self.addCleanup(setattr, module, name, original)
        return original

    def test_an_interrupt_while_waiting_for_the_simulator_invalidates_an_evaluation_attempt(self):
        import mibot_rua.episode as episode_module
        calls = {'n': 0}
        original = episode_module.stop_simulator

        def interrupted_wait(sim, run_dir, wait_s=45):
            calls['n'] += 1
            if calls['n'] == 1:
                raise KeyboardInterrupt('SIGTERM while waiting for the simulator')
            return original(sim, run_dir, wait_s)
        self.patch(episode_module, 'stop_simulator', interrupted_wait)
        os.environ['FAKE_ROBOT_OPTIONS'] = json.dumps({'step_limit': 600})
        finish = response(call('finish', summary='s', self_assessment='fail'))
        router = Router({'release': [response(call('end_session', summary='ok'))], 'eval': [finish, finish]})
        with FakeGateway(router) as gateway:
            campaign = self.campaign(gateway, 'd1')
            manifest = campaign.release()
            record_official_evaluation(campaign.runs_root, campaign.task, manifest['id'])  # seeds 1/2 open
            with self.assertRaises(KeyboardInterrupt):
                campaign.evaluate(manifest['id'], episodes=[(1, 27)])
            first = json.loads(next((campaign.runs_root).glob('feas_*/*_e1/run.json')).read_text())
            self.assertEqual(first['status'], 'interrupted')
            self.assertTrue(first['interrupted_during_cleanup'])
            self.assertIsNotNone(first['simulator_exit_code'])  # the simulator was stopped, not left running
            results = campaign.evaluate(manifest['id'], episodes=[(1, 27)])
            self.assertEqual([(r['attempt'], r['status']) for r in results], [(1, 'interrupted'), (2, 'completed')])
            self.assertIsNotNone(results[-1]['external_result']['benchmark_success'])

    def test_an_interrupt_after_the_end_decision_keeps_the_task_ended(self):
        import mibot_rua.episode as episode_module
        original = episode_module.stop_simulator

        def stop_then_interrupt(sim, run_dir, wait_s=45):
            original(sim, run_dir, wait_s)
            raise KeyboardInterrupt('late')
        self.patch(episode_module, 'stop_simulator', stop_then_interrupt)
        router = Router({'dev': [response(call('finish', summary='s', self_assessment='unclear')),
                                 *end_and_confirm('done')]})
        with FakeGateway(router) as gateway:
            campaign = self.campaign(gateway, 'd2')
            with self.assertRaises(KeyboardInterrupt):
                campaign.develop(start_layout=0)
            self.assertEqual(campaign.load()['status'], 'ended')
            with self.assertRaisesRegex(ValueError, 'has ended'):
                campaign.develop()

    def test_a_consolidation_decision_survives_an_interrupt_right_after_it(self):
        from mibot_rua.runtime.loop import Session
        from mibot_rua.tests.scripted_model import message
        original = Session.run

        def run_then_interrupt(self_session, resume=False, physical_ended=None):
            result = original(self_session, resume=resume, physical_ended=physical_ended)
            if physical_ended:  # the consolidation without the robot finished; its worker is closing
                raise KeyboardInterrupt('SIGTERM while the recovery worker closes')
            return result
        self.patch(Session, 'run', run_then_interrupt)
        steps = [response(message('thinking')) for _ in range(4)]  # pause, automatic resume, pause again
        steps.append(response(call('plan_next_episode', decision='switch_layout', layout_id=6, replay_to=None,
                                   handoff='go to 6')))
        router = Router({'dev': steps})
        with FakeGateway(router) as gateway:
            campaign = self.campaign(gateway, 'd3')
            with self.assertRaises(KeyboardInterrupt):
                campaign.develop(start_layout=5)
            state = campaign.load()
            self.assertEqual(state['episodes'][0]['decision']['layout_id'], 6)
            self.assertEqual(state['next']['layout_id'], 6)
            record = json.loads((campaign.dir / state['episodes'][0]['run_id'] / 'run.json').read_text())
            self.assertEqual(record['status'], 'completed')
            self.assertTrue(record['recovery']['restored_from_session_summary'])

    def test_a_first_evaluation_failure_is_recorded_with_its_real_error(self):
        import fcntl
        os.environ['FAKE_ROBOT_OPTIONS'] = json.dumps({'step_limit': 600})
        router = Router({'release': [response(call('end_session', summary='ok'))]})
        with FakeGateway(router) as gateway:
            campaign = self.campaign(gateway, 'd4')
            manifest = campaign.release()
            record_official_evaluation(campaign.runs_root, campaign.task, manifest['id'])  # seeds 1/2 open
            with open(self.root / 'sim.lock', 'a') as held:
                fcntl.flock(held, fcntl.LOCK_EX | fcntl.LOCK_NB)  # another simulator run holds the host
                results = campaign.evaluate(manifest['id'], episodes=[(1, 27)])
            self.assertEqual(results[0]['status'], 'failed')
            self.assertIn('another simulator run holds', results[0]['error']['message'])


class ExperienceAdmissionTest(CampaignFixture, unittest.TestCase):
    def test_rows_are_admitted_only_from_verified_runs_with_recorded_refs(self):
        with FakeGateway(Router({'dev': []})) as gateway:
            campaign = self.campaign(gateway, 'e1')
            good, open_run = campaign.dir / 'pour_balls_into_vase_e1_001_l0', campaign.dir / 'pour_balls_into_vase_e1_002_l0'
            for folder, finished in ((good, True), (open_run, False)):
                (folder / 'recording' / 'observations' / 'frame_000005').mkdir(parents=True)
                (folder / 'recording' / 'commands.jsonl').write_text(
                    json.dumps({'request': {'id': 'c1a2b3c4', 'method': 'move'}, 'result': {}}) + '\n')
                record = {'schema': 'mibot_rua_run/1', 'run_id': folder.name, 'task': TASK, 'seed': 0, 'layout_id': 0,
                          'split': 'development', 'source_integrity': 'verified'}
                if finished:
                    record['wall_finished'] = 'x'
                (folder / 'run.json').write_text(json.dumps(record))
            row = {'run_id': good.name, 'task': TASK, 'seed': 0, 'layout_id': 0, 'frames': ['frame_000005'],
                   'command_ids': ['c1a2b3c4']}
            self.assertIsNone(campaign.check_experience(row))
            self.assertEqual(campaign.check_experience({**row, 'frames': ['frame_000009']}),
                             'frame_000009 is not recorded')
            self.assertEqual(campaign.check_experience({**row, 'command_ids': ['deadbeef']}),
                             'deadbeef is not recorded')
            self.assertEqual(campaign.check_experience({**row, 'layout_id': 3}),
                             'task, layout or seed does not match the run')
            self.assertEqual(campaign.check_experience({**row, 'run_id': open_run.name}), 'has not finished')
            self.assertEqual(campaign.check_experience({**row, 'frames': [f'{open_run.name}:frame_000005']}),
                             f'{open_run.name}:frame_000005: has not finished')


class OfficialHoldoutTest(CampaignFixture, unittest.TestCase):
    """The official holdout runs exactly the registered episodes."""

    def setUp(self):
        super().setUp()
        import mibot_rua.episode as episode_module
        original = episode_module.provenance
        # Official episodes must run from an unmodified frozen copy; the tests run from the checkout.
        episode_module.provenance = lambda repo=None: {**original(repo), 'frozen_source_matches': True,
                                                       'robodojo_same_as_frozen': True}
        self.addCleanup(setattr, episode_module, 'provenance', original)

    def test_official_evaluation_runs_the_preregistered_episodes_only(self):
        from mibot_rua.holdout import registered_holdout
        entries = registered_holdout(TASK)
        self.assertEqual(len(entries), 9)  # the task's registered episodes
        os.environ['FAKE_ROBOT_OPTIONS'] = json.dumps({'step_limit': 600})
        finish = response(call('finish', summary='s', self_assessment='fail'))
        router = Router({'release': [response(call('end_session', summary='ok'))], 'eval': [finish] * 9})
        with FakeGateway(router) as gateway:
            campaign = self.campaign(gateway, name='c20')
            manifest = campaign.release()
            with self.assertRaises(ValueError):  # only the official run may use the holdout_ label
                campaign.evaluate(manifest['id'], episodes=[(1, 27)], evaluation_name='holdout_pour_x')
            results = campaign.evaluate(manifest['id'])
            self.assertEqual(sorted((r['seed'], r['layout_id']) for r in results),
                             sorted((e['seed'], e['layout_id']) for e in entries))
            self.assertTrue(all(r['status'] == 'completed' for r in results))
            name = f"holdout_pour_balls_into_vase_c20_{manifest['id'][:8]}"
            report = json.loads((self.root / 'runs' / name / 'evaluation.json').read_text())
            self.assertTrue(report['official'])
            record = json.loads((self.root / 'runs' / name / results[0]['run_id'] / 'run.json').read_text())
            self.assertTrue(record['official'])
            self.assertIn('robodojo', record['git'])  # the checkout whose task code decides success
            self.assertTrue(record['command'])
            # A feasibility run of the same snapshot is labelled apart and cannot reuse the report.
            with self.assertRaises(ValueError):
                campaign.evaluate(manifest['id'], episodes=[(1, 27)], evaluation_name=name)

    def test_the_models_end_decision_leads_to_the_release_and_official_holdout(self):
        from mibot_rua.holdout import registered_holdout
        os.environ['FAKE_ROBOT_OPTIONS'] = json.dumps({'step_limit': 600})
        dev = [response(call('finish', summary='s', self_assessment='success')),
               *end_and_confirm('Ready: the knowledge covers the whole task.')]
        router = Router({'dev': dev, 'release': [response(call('end_session', summary='released'))],
                         'eval': [response(call('finish', summary='s', self_assessment='fail'))] * 9})
        with FakeGateway(router) as gateway:
            campaign = self.campaign(gateway, name='c27')
            state = campaign.develop(start_layout=3)  # without evaluate_on_end the task only ends
            self.assertEqual(state['status'], 'ended')
            self.assertEqual(router.payloads['release'], [])
            state = campaign.develop(evaluate_on_end=True)  # continues from the end decision
            self.assertEqual(state['status'], 'evaluated')
            self.assertEqual((state['evaluation']['completed'], state['evaluation']['registered'],
                              state['evaluation']['official']), (9, 9, True))
            self.assertEqual(len(router.payloads['release']), 1)
            self.assertEqual(len(router.payloads['eval']), 9)
            self.assertIn('you will not see those results', router.payloads['dev'][0]['instructions'])
            with self.assertRaises(ValueError):
                campaign.develop(evaluate_on_end=True)

    def test_a_release_snapshot_also_evaluates_the_random_variant(self):
        from mibot_rua.holdout import registered_holdout
        os.environ['FAKE_ROBOT_OPTIONS'] = json.dumps({'step_limit': 600})
        finish = response(call('finish', summary='s', self_assessment='fail'))
        router = Router({'release': [response(call('end_session', summary='ok'))], 'eval': [finish] * 6})
        with FakeGateway(router) as gateway:
            campaign = self.campaign(gateway, name='g1', task='push_T')
            manifest = campaign.release()
            with self.assertRaises(ValueError):  # a snapshot evaluates its own task and that task's random variant
                campaign.evaluate(manifest['id'], task='stack_bowls_random')
            results = campaign.evaluate(manifest['id'], task='push_T_random')
            self.assertEqual(len(results), 6)  # push_T_random's registered episodes
            self.assertTrue(all(r['status'] == 'completed' for r in results))
            name = f"holdout_push_T_random_g1_{manifest['id'][:8]}"
            report = json.loads((self.root / 'runs' / name / 'evaluation.json').read_text())
            self.assertEqual((report['task'], report['knowledge_task'], report['official']),
                             ('push_T_random', 'push_T', True))
            record = json.loads((self.root / 'runs' / name / results[0]['run_id'] / 'run.json').read_text())
            self.assertIn('task push_T_random, evaluation', router.payloads['eval'][0]['instructions'])
        with self.assertRaises(ValueError):  # the random variant has no campaign of its own
            Campaign(self.root / 'runs', 'g2', 'push_T_random', dict(DEFAULTS))

    def test_the_end_decision_evaluates_the_standard_and_the_random_variant(self):
        from mibot_rua.holdout import registered_holdout
        os.environ['FAKE_ROBOT_OPTIONS'] = json.dumps({'step_limit': 600})
        dev = [response(call('finish', summary='s', self_assessment='success')),
               *end_and_confirm('Ready: the knowledge covers the whole task.')]
        router = Router({'dev': dev, 'release': [response(call('end_session', summary='released'))],
                         'eval': [response(call('finish', summary='s', self_assessment='fail'))] * 12})
        with FakeGateway(router) as gateway:
            campaign = self.campaign(gateway, name='g3', task='push_T')
            state = campaign.develop(start_layout=40, evaluate_on_end=True)  # any seed-0 layout
            self.assertEqual(state['status'], 'evaluated')
            self.assertEqual((state['evaluation']['task'], state['evaluation']['completed'],
                              state['evaluation']['registered']), ('push_T', 6, 6))
            self.assertEqual((state['evaluation_random']['task'], state['evaluation_random']['completed']),
                             ('push_T_random', 6))
            self.assertEqual(len(router.payloads['eval']), 12)

    def write_evaluation(self, name, task, snapshot, pairs):
        """An official evaluation record (and its episode folders) as an interrupted run left it."""
        folder = self.root / 'runs' / name
        results = [{'run_id': f'{name}_e{n}', 'seed': seed, 'layout_id': layout, 'attempt': 1, 'status': 'completed',
                    'external_result': {'benchmark_success': False}, 'self_assessment': 'fail', 'error': None}
                   for n, (seed, layout) in enumerate(pairs, 1)]
        for result in results:
            (folder / result['run_id']).mkdir(parents=True)
        (folder / 'evaluation.json').write_text(json.dumps({'campaign': 'g5', 'task': task, 'knowledge_task': 'push_T',
                                                            'snapshot': snapshot, 'official': True,
                                                            'results': results}))

    def test_an_evaluation_with_an_unregistered_result_runs_only_the_registered_rest(self):
        # Seed 1's three results include one episode that is not registered (layout 28); the evaluation continues with
        # the registered episodes without a result, in their registered order (seed 2 layouts 26 and 27, seed 1
        # layout 0, seed 2 layout 12), numbered after the earlier ones (e3 is seed 1 layout 28), each as its first
        # attempt.
        from mibot_rua.holdout import registered_holdout
        os.environ['FAKE_ROBOT_OPTIONS'] = json.dumps({'step_limit': 600})
        finish = response(call('finish', summary='s', self_assessment='fail'))
        router = Router({'release': [response(call('end_session', summary='ok'))], 'eval': [finish] * 4})
        with FakeGateway(router) as gateway:
            campaign = self.campaign(gateway, name='g5', task='push_T')
            manifest = campaign.release()
            name = f"holdout_push_T_g5_{manifest['id'][:8]}"
            self.write_evaluation(name, 'push_T', manifest['id'], [(1, 26), (1, 27), (1, 28)])
            results = campaign.evaluate(manifest['id'])
            self.assertEqual(len(router.payloads['eval']), 4)
            self.assertEqual([(r['seed'], r['layout_id'], r['run_id'][len(name) + 1:], r['attempt'], r['status'])
                              for r in results[3:]],
                             [(2, 26, 'e4', 1, 'completed'), (2, 27, 'e5', 1, 'completed'),
                              (1, 0, 'e6', 1, 'completed'), (2, 12, 'e7', 1, 'completed')])

    def test_official_episodes_need_a_holdout_pair_and_snapshot(self):
        from mibot_rua.episode import Episode, validate
        from mibot_rua.holdout import registered_holdout
        pairs = [(e['seed'], e['layout_id']) for e in registered_holdout(TASK)]
        self.assertIn((1, 26), pairs)
        self.assertNotIn((1, 30), pairs)
        base = {'run_id': 'r1', 'task': TASK, 'split': 'evaluation', 'official': True, 'env_cfg': 'arx_x5'}
        with self.assertRaises(ValueError):  # not a holdout episode of the task
            validate({**base, 'seed': 1, 'layout_id': 30})
        with self.assertRaises(ValueError):
            validate({**base, 'seed': 1, 'layout_id': 26, 'env_cfg': 'other'})
        validate({**base, 'seed': 1, 'layout_id': 26})
        with self.assertRaises(ValueError):  # seeds 1/2 never run outside the official evaluation before it
            validate({**base, 'official': False, 'seed': 1, 'layout_id': 26})
        with self.assertRaises(ValueError):
            validate({**base, 'official': False, 'seed': 1, 'layout_id': 27})
        spec = {**base, 'seed': 1, 'layout_id': 26, 'campaign': 'c',
                'runs_root': str(self.root / 'runs')}
        with self.assertRaises(ValueError):
            Episode(spec, dict(DEFAULTS), knowledge=None)
        with self.assertRaises(ValueError):
            Episode({**spec, 'split': 'development', 'seed': 0, 'layout_id': 1}, dict(DEFAULTS),
                    knowledge={'snapshot_id': 'x'})

    def test_seeds_1_and_2_open_only_after_the_snapshots_official_evaluation(self):
        from mibot_rua.episode import validate
        from mibot_rua.holdout import registered_holdout
        runs = self.root / 'runs'
        rerun = {'run_id': 'r1', 'task': TASK, 'split': 'evaluation', 'official': False, 'seed': 1,
                 'layout_id': 26, 'runs_root': str(runs), 'snapshot': 'snapA'}
        complete = [{'seed': e['seed'], 'layout_id': e['layout_id'], 'status': 'completed'}
                    for e in registered_holdout(TASK)]

        def report(name, **fields):
            folder = runs / name
            folder.mkdir(parents=True, exist_ok=True)
            value = {'task': TASK, 'official': True, 'snapshot': 'snapA', 'results': complete, **fields}
            (folder / 'evaluation.json').write_text(json.dumps(value))

        with self.assertRaises(ValueError):  # no official evaluation yet
            validate(rerun)
        report('holdout_x_a', results=complete[:-1] + [{**complete[-1], 'status': 'failed'}])
        report('holdout_x_g', results=complete[1:])  # one registered episode without a result: not complete either
        report('holdout_x_b', task='deposit_coin')
        report('holdout_x_c', official=False)
        report('holdout_x_d', snapshot='snapB')
        report('feas_x_e')
        with self.assertRaises(ValueError):  # incomplete, another task, not official, another snapshot, not a holdout
            validate(rerun)
        report('holdout_x_f')
        validate(rerun)
        validate({**rerun, 'seed': 2, 'layout_id': 3})  # any seed-1/2 episode with this snapshot
        with self.assertRaises(ValueError):  # a later snapshot is protected again
            validate({**rerun, 'snapshot': 'snapC'})
        with self.assertRaises(ValueError):  # without a runs root nothing can be checked
            validate({**rerun, 'runs_root': None})

    def test_official_episodes_refuse_a_modified_frozen_copy(self):
        import mibot_rua.episode as episode_module
        episode_module.provenance = lambda repo=None: {'frozen_source_matches': False}
        os.environ['FAKE_ROBOT_OPTIONS'] = json.dumps({'step_limit': 600})
        router = Router({'release': [response(call('end_session', summary='ok'))], 'eval': []})
        with FakeGateway(router) as gateway:
            campaign = self.campaign(gateway, name='c23')
            manifest = campaign.release()
            results = campaign.evaluate(manifest['id'])
            self.assertTrue(all(r['status'] == 'failed' for r in results))
            self.assertIn('unmodified frozen copy', results[0]['error']['message'])
            self.assertEqual(router.payloads['eval'], [])

    def test_evaluation_needs_a_release_of_this_task(self):
        router = Router({'release': [response(call('end_session', summary='ok'))]})
        with FakeGateway(router) as gateway:
            campaign = self.campaign(gateway, name='c24')
            manifest = campaign.release()
            other = Campaign(self.root / 'runs', 'c24', 'deposit_coin', campaign.config,
                             episode_defaults=campaign.defaults)
            with self.assertRaises(ValueError):
                other.evaluate(manifest['id'])
            with self.assertRaises(ValueError):
                other.release_snapshot(manifest['id'])
            self.assertEqual(campaign.release_snapshot(manifest['id'])['id'], manifest['id'])

    def test_a_report_without_the_official_flag_is_not_continued_as_official(self):
        router = Router({'release': [response(call('end_session', summary='ok'))]})
        with FakeGateway(router) as gateway:
            campaign = self.campaign(gateway, name='c25')
            manifest = campaign.release()
            folder = self.root / 'runs' / f"holdout_pour_balls_into_vase_c25_{manifest['id'][:8]}"
            folder.mkdir(parents=True)
            (folder / 'evaluation.json').write_text(json.dumps({'task': TASK, 'snapshot': manifest['id'],
                                                                'results': []}))
            with self.assertRaises(ValueError):
                campaign.evaluate(manifest['id'])

    def test_standalone_evaluation_needs_a_release_snapshot(self):
        from mibot_rua.knowledge.store import KnowledgeError
        with FakeGateway(Router({})) as gateway:
            campaign = self.campaign(gateway, name='c22')
            campaign.ensure_brief()
            manifest = campaign.snapshot()
            with self.assertRaises(KnowledgeError):
                campaign.release_snapshot(manifest['id'])

    def test_curation_searches_only_admitted_experiences(self):
        from mibot_rua.knowledge.store import ExperienceLog
        search = python('print("found", len(search_experience(limit=100)))')
        router = Router({'curation': [response(search), response(call('end_session', summary='ok'))]})
        with FakeGateway(router) as gateway:
            campaign = self.campaign(gateway, name='c26')
            campaign.ensure_brief()
            campaign.snapshot()
            # Written after the last snapshot by a run that cannot be admitted (it has no record).
            log = ExperienceLog(campaign.knowledge_dir / 'experience' / 'ghost.jsonl',
                                {'run_id': 'ghost', 'task': TASK, 'seed': 0, 'layout_id': 1})
            log.append('A claim from a run that never finished.', 'success')
            log.close()
            campaign.curate()
            self.assertIn('found 0', outputs_for(router.payloads['curation'][1], search['call_id']))
            admission = json.loads((campaign.knowledge_dir / 'experience_admission.json').read_text())
            self.assertEqual([row['run'] for row in admission['excluded_experiences']], ['ghost'])

    def test_holdout_file_registers_every_task(self):
        from collections import Counter
        from mibot_rua.holdout import registered_holdout
        from mibot_rua.tasks import TASKS
        data = json.loads((Path(__file__).resolve().parents[1] / 'holdout.json').read_text())
        self.assertEqual(set(data), {'note', 'episodes'})
        self.assertEqual(set(data['episodes']), set(TASKS))
        self.assertEqual(sum(len(pairs) for pairs in data['episodes'].values()), 411)
        sizes = Counter()
        for task in TASKS:
            entries = registered_holdout(task)
            pairs = [(e['seed'], e['layout_id']) for e in entries]
            self.assertEqual(len(set(pairs)), len(pairs), task)
            self.assertEqual({seed for seed, _ in pairs}, {1, 2}, task)
            sizes[len(entries)] += 1
        self.assertEqual(sizes, Counter({9: 29, 6: 25}))


if __name__ == '__main__':
    unittest.main()
