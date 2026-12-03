"""The multi-task pipeline (mibot_rua/pipeline.py) with an injected runner: no model call, simulator or export runs.

The fake runner records every command and writes what the real command would leave behind (campaign.json with the
campaign's status and release snapshot, the general campaign's snapshot), so the scheduling, resume, stop and the
order of the general and package steps are checked; the commands themselves are parsed by the real command lines.
"""
import contextlib
import io
import json
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest

from mibot_rua.pipeline import STOP_FILE, Runner, explored_tasks, main, make_slots, select_tasks

TASKS = ('stack_bowls', 'push_T', 'deposit_coin')
HARNESS = Path(__file__).resolve().parents[2]


def option(argv, name):
    return argv[argv.index(name) + 1] if name in argv else None


def module_step(argv):
    """(module, command) of a `python -m module command ...` line, else (None, None)."""
    if '-m' not in argv:
        return None, None
    index = argv.index('-m')
    return argv[index + 1], (argv[index + 2] if len(argv) > index + 2 else None)


def write_campaign(runs_root, campaign, task, status, release, episodes=0):
    folder = Path(runs_root) / campaign
    folder.mkdir(parents=True, exist_ok=True)
    snapshots = []
    if release:
        snapshot = folder / 'knowledge' / 'snapshots' / ('a' * 16)
        snapshot.mkdir(parents=True, exist_ok=True)
        (snapshot / 'manifest.json').write_text('{}')
        snapshots = [{'id': 'a' * 16, 'label': 'release'}]
    state = {'task': task, 'status': status, 'episodes': [{'run_id': f'e{i}'} for i in range(episodes)],
             'snapshots': snapshots}
    (folder / 'campaign.json').write_text(json.dumps({'tasks': {task: state}}))


class FakeProcess:
    def __init__(self, runner, key, code, polls, on_poll=None):
        self.runner, self.key, self.code, self.polls, self.on_poll, self.pid = runner, key, code, polls, on_poll, 4242

    def poll(self):
        if self.on_poll is not None:
            self.on_poll()
        if self.polls > 0:
            self.polls -= 1
            return None
        self.runner.live.pop(self.key, None)
        return self.code

    def wait(self):
        self.polls, self.on_poll = 0, None
        return self.poll()


class FakeRunner:
    """Records commands; a campaign or general step leaves the files the real one would."""

    def __init__(self, runs_root, outcomes=None, polls=1, failing=()):
        self.runs_root, self.outcomes, self.polls, self.failing = Path(runs_root), outcomes or {}, polls, failing
        self.calls, self.live, self.on_poll = [], {}, {}

    def start(self, argv, cwd, log=None, env=None):
        argv = [str(part) for part in argv]
        call = {'argv': argv, 'cwd': str(cwd), 'log': str(log) if log else None, 'env': dict(env or {}),
                'concurrent': [list(other) for other in self.live.values()]}
        self.calls.append(call)
        module, command = module_step(argv)
        code, task = 0, option(argv, '--task')
        if module == 'mibot_rua.run' and command == 'develop':
            code, status = self.outcomes.get(task, (0, 'evaluated'))
            write_campaign(self.runs_root, option(argv, '--campaign'), task, status,
                           release=status in ('released', 'evaluated'))
        elif module == 'mibot_rua.run' and command == 'video':
            folder = self.runs_root / option(argv, '--campaign')
            folder.mkdir(parents=True, exist_ok=True)
            with (folder / 'manager.jsonl').open('a') as stream:
                stream.write(json.dumps({'event': 'video_analysis', 'status': 'completed'}) + '\n')
        elif module == 'mibot_rua.freeze':
            frozen = Path(cwd).parent / f"Mibot-RUA-frozen-{option(argv, '--name')}"
            frozen.mkdir()
            (frozen / 'FROZEN.json').write_text('{}')
        elif module == 'mibot_rua.general_campaign':
            folder = Path(option(argv, '--runs-root')) / option(argv, '--name')
            if command in self.failing:
                code = 1
            elif command == 'sources':
                folder.mkdir(parents=True, exist_ok=True)
                (folder / 'campaign.json').write_text('{}')
            elif command == 'snapshot':
                snapshot = folder / 'knowledge' / 'snapshots' / ('b' * 16)
                snapshot.mkdir(parents=True)
                (snapshot / 'manifest.json').write_text('{}')
                (folder / 'manager.jsonl').write_text(json.dumps({'event': 'snapshot', 'snapshot': 'b' * 16,
                                                                  'problems': []}) + '\n')
        key = len(self.calls)
        self.live[key] = argv
        return FakeProcess(self, key, code, self.polls, self.on_poll.get(task))

    def run(self, argv, cwd, log=None, env=None):
        return self.start(argv, cwd, log, env).wait()

    def commands(self, module=None):
        return [(module_step(call['argv'])[1], call) for call in self.calls
                if module is None or module_step(call['argv'])[0] == module]


class PipelineTest(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.root = Path(self.temp.name).resolve()
        self.harness = self.root / 'Mibot-RUA'
        (self.harness / 'submission').mkdir(parents=True)
        (self.harness / 'submission' / 'export.py').write_text('')
        self.repo = self.root / 'RoboDojo'
        self.repo.mkdir()
        self.frozen = self.root / 'Mibot-RUA-frozen-P'
        self.runs = self.frozen / 'runs'
        self.folder = self.runs / 'P.pipeline'

    def tearDown(self):
        self.temp.cleanup()

    def make_frozen(self):
        self.frozen.mkdir()
        (self.frozen / 'FROZEN.json').write_text('{}')

    def main(self, *argv, runner):
        out = io.StringIO()
        with contextlib.redirect_stdout(out):
            code = main([str(part) for part in argv], runner=runner, harness=self.harness)
        text = out.getvalue()
        try:
            return code, json.loads(text)
        except ValueError:  # `all` prints one document per phase
            return code, text

    def explore(self, runner, *extra, tasks=TASKS, gpus='0,1'):
        return self.main('explore', '--name', 'P', '--key-alias', 'A', '--repo', self.repo, '--tasks', ','.join(tasks),
                         '--gpus', gpus, '--poll-s', '0', *extra, runner=runner)

    def state(self):
        return json.loads((self.folder / 'state.json').read_text())

    def assert_valid_run_command(self, argv):
        from mibot_rua.run import parser
        module, _ = module_step(argv)
        self.assertEqual(module, 'mibot_rua.run')
        parser().parse_args(argv[argv.index('-m') + 2:])  # the real command line accepts it

    # ------------------------------------------------------------ tasks, slots

    def test_the_tasks_are_the_explored_tasks(self):
        from mibot_rua.knowledge.general import UNSEEN_TASKS
        from mibot_rua.tasks import STANDARD_VARIANT, TASKS as ALL
        tasks = explored_tasks()
        self.assertEqual(len(tasks), 34)
        self.assertFalse(set(tasks) & (set(UNSEEN_TASKS) | set(STANDARD_VARIANT)))
        self.assertEqual(set(tasks) | set(UNSEEN_TASKS) | set(STANDARD_VARIANT), set(ALL))
        self.assertEqual(select_tasks('all'), tasks)
        self.assertEqual(select_tasks('push_T,stack_bowls,push_T'), ['push_T', 'stack_bowls'])
        for spec in ('push_T_random', 'align_blocks', 'no_such_task'):
            with self.assertRaises(SystemExit):
                select_tasks(spec)
        runner = FakeRunner(self.runs)
        with self.assertRaisesRegex(SystemExit, 'longer than 48'):
            self.main('explore', '--name', 'p' * 20, '--key-alias', 'A', '--tasks', 'match_and_pick_from_conveyor',
                      '--dry-run', runner=runner)

    def test_slots_spread_over_devices_with_their_own_port_and_lock(self):
        slots = make_slots('0,1', 2, 20000, self.folder)
        self.assertEqual([slot['device_id'] for slot in slots], ['0', '1', '0', '1'])
        self.assertEqual([slot['service_port'] for slot in slots], [20000, 20001, 20002, 20003])
        self.assertEqual(len({slot['lock_file'] for slot in slots}), 4)
        with self.assertRaises(SystemExit):
            make_slots('', 1, 20000, self.folder)
        with self.assertRaises(SystemExit):
            make_slots('0', 0, 20000, self.folder)

    def test_each_running_task_has_its_own_device_port_and_lock_file(self):
        self.make_frozen()
        runner = FakeRunner(self.runs, polls=2)
        code, result = self.explore(runner)
        self.assertEqual(code, 0)
        self.assertEqual(result['tasks'], dict.fromkeys(TASKS, 'done'))
        develop = [call for command, call in runner.commands('mibot_rua.run') if command == 'develop']
        self.assertEqual([option(call['argv'], '--task') for call in develop], list(TASKS))
        settings = [(option(call['argv'], '--device-id'), option(call['argv'], '--service-port'),
                     option(call['argv'], '--lock-file')) for call in develop]
        lock = str(self.folder / 'locks' / 'slot{}.lock')
        # two slots (devices 0 and 1); the third task takes the slot that frees first
        self.assertEqual(settings, [('0', '19999', lock.format(0)), ('1', '20000', lock.format(1)),
                                    ('0', '19999', lock.format(0))])
        self.assertTrue((self.folder / 'locks').is_dir())
        self.assertEqual(len(develop[1]['concurrent']), 1)  # the first two run at once
        for call in develop:
            argv = call['argv']
            for other in call['concurrent']:
                for name in ('--device-id', '--service-port', '--lock-file'):
                    self.assertNotEqual(option(other, name), option(argv, name))
            self.assertEqual(call['cwd'], str(self.frozen))  # campaigns run from the frozen copy
            self.assertEqual(option(argv, '--campaign'), 'P-' + option(argv, '--task'))
            self.assertEqual(option(argv, '--runs-root'), str(self.runs))
            self.assertEqual(option(argv, '--repo'), str(self.repo))
            self.assertEqual(option(argv, '--key-alias'), 'A')
            self.assertEqual(call['log'], str(self.folder / 'logs' / f"{option(argv, '--task')}.log"))
            self.assert_valid_run_command(argv)
        state = self.state()
        self.assertEqual({task: entry['status'] for task, entry in state['tasks'].items()},
                         dict.fromkeys(TASKS, 'done'))
        self.assertEqual(state['tasks']['push_T']['service_port'], 20000)

    def test_per_gpu_runs_several_simulators_on_one_device(self):
        self.make_frozen()
        runner = FakeRunner(self.runs, polls=2)
        code, _ = self.explore(runner, '--per-gpu', '3', '--max-episodes', '4', '--no-evaluate', gpus='2')
        self.assertEqual(code, 0)
        develop = [call for command, call in runner.commands('mibot_rua.run') if command == 'develop']
        self.assertEqual(len(develop[2]['concurrent']), 2)
        self.assertEqual({option(call['argv'], '--device-id') for call in develop}, {'2'})
        self.assertEqual(len({option(call['argv'], '--service-port') for call in develop}), 3)
        for call in develop:
            self.assertEqual(option(call['argv'], '--max-episodes'), '4')
            self.assertIn('--no-evaluate-on-end', call['argv'])

    # ----------------------------------------------------- resume, failure, stop

    def test_resume_skips_finished_tasks_and_retries_the_others(self):
        self.make_frozen()
        write_campaign(self.runs, 'P-stack_bowls', 'stack_bowls', 'evaluated', release=True)
        write_campaign(self.runs, 'P-push_T', 'push_T', 'needs_attention', release=False, episodes=3)
        write_campaign(self.runs, 'P-deposit_coin', 'deposit_coin', 'paused', release=False, episodes=2)
        self.folder.mkdir(parents=True)
        (self.folder / 'state.json').write_text(json.dumps({
            'schema': 'mibot_rua_pipeline/1', 'name': 'P', 'tasks': {
                'push_T': {'campaign': 'P-push_T', 'status': 'failed', 'attempts': 1, 'returncode': 1}}}))
        runner = FakeRunner(self.runs)
        code, result = self.explore(runner)
        self.assertEqual(code, 0)
        started = [option(call['argv'], '--task') for _, call in runner.commands('mibot_rua.run')]
        self.assertEqual(started, ['push_T', 'deposit_coin'])
        state = self.state()
        self.assertEqual(state['tasks']['push_T']['attempts'], 2)
        self.assertEqual(state['tasks']['stack_bowls']['status'], 'done')
        # nothing left: a third run starts nothing
        again = FakeRunner(self.runs)
        self.assertEqual(self.explore(again)[0], 0)
        self.assertEqual(again.calls, [])

    def test_a_failed_task_is_recorded_and_the_others_go_on(self):
        self.make_frozen()
        runner = FakeRunner(self.runs, outcomes={'push_T': (1, 'needs_attention'),
                                                 'deposit_coin': (0, 'needs_attention')})
        code, result = self.explore(runner, gpus='0')
        self.assertEqual(code, 1)
        self.assertEqual(result['tasks'], {'stack_bowls': 'done', 'push_T': 'failed', 'deposit_coin': 'failed'})
        state = self.state()['tasks']
        self.assertEqual((state['push_T']['returncode'], state['push_T']['campaign_status']), (1, 'needs_attention'))
        self.assertEqual(state['deposit_coin']['returncode'], 0)  # rc 0, but the campaign needs attention
        retry = FakeRunner(self.runs)
        self.assertEqual(self.explore(retry, gpus='0')[0], 0)
        self.assertEqual([option(call['argv'], '--task') for call in retry.calls], ['push_T', 'deposit_coin'])

    def test_stop_pauses_the_running_campaigns_and_starts_nothing_new(self):
        self.make_frozen()
        runner = FakeRunner(self.runs, outcomes={'stack_bowls': (0, 'paused')}, polls=3)
        stopped = []

        def stop_once():
            if not stopped:
                stopped.append(self.main('stop', '--name', 'P', runner=runner))
        runner.on_poll['stack_bowls'] = stop_once
        code, result = self.explore(runner, gpus='0')
        self.assertEqual(code, 1)
        self.assertEqual(result['tasks'], {'stack_bowls': 'paused', 'push_T': 'pending', 'deposit_coin': 'pending'})
        self.assertEqual(stopped[0][1]['running'], ['stack_bowls'])
        self.assertTrue((self.folder / STOP_FILE).is_file())
        stop = [call['argv'] for command, call in runner.commands('mibot_rua.run') if command == 'stop']
        self.assertEqual(len(stop), 1)
        self.assertEqual(stop[0][stop[0].index('-m') + 2:], ['stop', '--campaign', 'P-stack_bowls', '--runs-root',
                                                             str(self.runs), '--after-episode'])
        self.assert_valid_run_command(stop[0])
        self.assertEqual([option(call['argv'], '--task') for command, call in runner.commands('mibot_rua.run')
                          if command == 'develop'], ['stack_bowls'])
        # running explore again clears the stop request and continues every unfinished task
        resumed = FakeRunner(self.runs)
        self.assertEqual(self.explore(resumed, gpus='0')[0], 0)
        self.assertFalse((self.folder / STOP_FILE).exists())
        self.assertEqual([option(call['argv'], '--task') for call in resumed.calls], list(TASKS))

    def test_the_video_analysis_runs_first_when_the_task_has_a_video(self):
        self.make_frozen()
        videos = self.root / 'videos'
        videos.mkdir()
        (videos / 'stack_bowls.mp4').write_bytes(b'')
        runner = FakeRunner(self.runs)
        self.assertEqual(self.explore(runner, '--video-dir', videos, gpus='0')[0], 0)
        steps = [(command, option(call['argv'], '--task')) for command, call in runner.commands('mibot_rua.run')]
        self.assertEqual(steps, [('video', 'stack_bowls'), ('develop', 'stack_bowls'), ('develop', 'push_T'),
                                 ('develop', 'deposit_coin')])
        video = runner.calls[0]['argv']
        self.assertEqual(option(video, '--video'), str((videos / 'stack_bowls.mp4').resolve()))
        self.assertEqual(option(video, '--service-port'), option(runner.calls[1]['argv'], '--service-port'))
        self.assert_valid_run_command(video)
        # a completed analysis is not repeated
        write_campaign(self.runs, 'P-stack_bowls', 'stack_bowls', 'paused', release=False)
        again = FakeRunner(self.runs)
        self.explore(again, '--video-dir', videos, tasks=('stack_bowls',), gpus='0')
        self.assertEqual([command for command, _ in again.commands()], ['develop'])

    # ------------------------------------------------------- general, package

    def test_general_waits_for_a_release_snapshot_of_every_task(self):
        self.make_frozen()
        write_campaign(self.runs, 'P-stack_bowls', 'stack_bowls', 'evaluated', release=True)
        write_campaign(self.runs, 'P-push_T', 'push_T', 'developing', release=False)
        runner = FakeRunner(self.runs)
        for extra in ((), ('--dry-run',)):
            code, result = self.main('general', '--name', 'P', '--key-alias', 'A', '--tasks', 'stack_bowls,push_T',
                                     *extra, runner=runner)
            self.assertEqual(code, 1)
            self.assertEqual(result['without_release_snapshot'], ['push_T'])
        self.assertEqual(runner.calls, [])
        self.assertFalse((self.runs / 'P-general').exists())

    def test_general_chains_export_install_and_the_five_steps(self):
        from mibot_rua.general_campaign import parser as general_parser
        self.make_frozen()
        for task in ('stack_bowls', 'push_T'):
            write_campaign(self.runs, f'P-{task}', task, 'evaluated', release=True)
        args = ('general', '--name', 'P', '--key-alias', 'A', '--tasks', 'stack_bowls,push_T')
        failing = FakeRunner(self.runs, failing=('curate',))
        self.assertEqual(self.main(*args, runner=failing)[0], 1)
        work = self.folder / 'general'
        policy = work / 'policy'
        labels = [(module_step(call['argv'])[1] or 'download', call) for call in failing.calls]
        self.assertEqual([label for label, _ in labels],
                         ['knowledge', 'policy', 'download', 'sources', 'extract', 'curate'])
        export_knowledge, export_policy, download = (call for _, call in labels[:3])
        self.assertEqual(module_step(export_knowledge['argv'])[0], 'submission.export')
        self.assertEqual(export_knowledge['cwd'], str(self.harness))
        snapshots = self.runs / 'P-{}' / 'knowledge' / 'snapshots' / ('a' * 16)
        self.assertEqual(export_knowledge['argv'][-2:], [f"stack_bowls={str(snapshots).format('stack_bowls')}",
                                                         f"push_T={str(snapshots).format('push_T')}"])
        self.assertEqual(option(export_knowledge['argv'], '--ckpt'), 'P')
        self.assertIn('--allow-dirty', export_policy['argv'])
        self.assertEqual(option(export_policy['argv'], '--out'), str(policy))
        self.assertEqual(download['argv'], ['bash', str(policy / 'download_checkpoint.sh'), 'P', '1', sys.executable])
        self.assertEqual(download['cwd'], str(policy))
        self.assertEqual(download['env'], {'MIBOT_RUA_ARTIFACTS_DIR': str(work / 'dataset')})
        for _, call in labels[3:]:
            argv = call['argv']
            self.assertEqual(option(argv, '--name'), 'P-general')
            self.assertEqual(option(argv, '--runs-root'), str(self.runs))
            general_parser().parse_args(argv[argv.index('-m') + 2:])
        sources = labels[3][1]['argv']
        self.assertEqual(option(sources, '--knowledge-root'), str(policy / 'checkpoints' / 'mibot-rua-knowledge-P'))
        self.assertEqual(option(sources, '--release'), str(policy / 'release.json'))
        self.assertEqual(option(labels[4][1]['argv'], '--key-alias'), 'A')
        self.assertEqual(self.state()['general']['status'], 'failed')
        # the rerun continues after the source view, and a finished general campaign is not run again
        resumed = FakeRunner(self.runs)
        self.assertEqual(self.main(*args, runner=resumed)[0], 0)
        self.assertEqual([module_step(call['argv'])[1] for call in resumed.calls],
                         ['extract', 'curate', 'review', 'snapshot'])
        self.assertEqual(self.state()['general']['status'], 'done')
        done = FakeRunner(self.runs)
        self.assertEqual(self.main(*args, runner=done)[0], 0)
        self.assertEqual(done.calls, [])

    def test_package_exports_task_and_general_snapshots_and_writes_the_policy(self):
        self.make_frozen()
        out = self.root / 'XPolicyLab' / 'policy' / 'Mibot_RUA'
        for task in ('stack_bowls', 'push_T'):
            write_campaign(self.runs, f'P-{task}', task, 'evaluated', release=True)
        args = ('package', '--name', 'P', '--tasks', 'stack_bowls,push_T', '--out', out, '--tag', 'knowledge-eval')
        runner = FakeRunner(self.runs)
        code, result = self.main(*args, runner=runner)
        self.assertEqual(code, 1)  # no general snapshot yet
        self.assertIsNone(result['general_snapshot'])
        FakeRunner(self.runs).run([sys.executable, '-m', 'mibot_rua.general_campaign', 'snapshot', '--name',
                                   'P-general', '--runs-root', str(self.runs)], cwd=self.harness)
        code, result = self.main(*args, runner=runner)
        self.assertEqual(code, 0)
        knowledge, policy = (call['argv'] for call in runner.calls)
        general = self.runs / 'P-general' / 'knowledge' / 'snapshots' / ('b' * 16)
        self.assertEqual(knowledge[-1], f'general={general}')
        self.assertEqual(option(knowledge, '--pins'), option(policy, '--knowledge'))
        self.assertEqual((option(policy, '--out'), option(policy, '--tag')), (str(out), 'knowledge-eval'))
        self.assertEqual(self.state()['package']['status'], 'done')

    def test_all_freezes_explores_then_builds_general_knowledge_and_packages(self):
        runner = FakeRunner(self.runs)
        code, _ = self.main('all', '--name', 'P', '--key-alias', 'A', '--repo', self.repo, '--tasks',
                            'stack_bowls,push_T', '--gpus', '0', '--poll-s', '0', '--out', self.root / 'out',
                            runner=runner)
        self.assertEqual(code, 0)
        steps = [module_step(call['argv']) for call in runner.calls]
        self.assertEqual(steps[0], ('mibot_rua.freeze', '--name'))
        self.assertEqual(runner.calls[0]['argv'][-2:], ['--robodojo', str(self.repo)])
        self.assertEqual(runner.calls[0]['cwd'], str(self.harness))
        self.assertEqual([command for _, command in steps[1:3]], ['develop', 'develop'])
        self.assertEqual([command for _, command in steps[-7:]],
                         ['sources', 'extract', 'curate', 'review', 'snapshot', 'knowledge', 'policy'])

    # ------------------------------------------------------- dry run, guards

    def test_dry_runs_print_the_plan_and_run_nothing(self):
        runner = FakeRunner(self.runs)
        code, plan = self.main('explore', '--name', 'P', '--key-alias', 'A', '--repo', self.repo, '--gpus', '0,1',
                               '--per-gpu', '2', '--dry-run', runner=runner)
        self.assertEqual(code, 0)
        self.assertEqual(len(plan['tasks']), 34)
        self.assertEqual([slot['service_port'] for slot in plan['slots']], [19999, 20000, 20001, 20002])
        self.assertIn('mibot_rua.freeze', plan['freeze'])
        for task, entry in plan['tasks'].items():
            self.assertEqual(entry['campaign'], f'P-{task}')
            self.assert_valid_run_command(entry['commands'][-1])
        _, default_plan = self.main('explore', '--name', 'P', '--key-alias', 'A', '--tasks', 'stack_bowls',
                                    '--dry-run', runner=runner)
        self.assertEqual(option(default_plan['tasks']['stack_bowls']['commands'][-1], '--repo'), str(self.root))
        for argv in (('general', '--name', 'P', '--key-alias', 'A', '--dry-run'),
                     ('package', '--name', 'P', '--out', self.root / 'out', '--dry-run'),
                     ('all', '--name', 'P', '--key-alias', 'A', '--out', self.root / 'out', '--dry-run'),
                     ('stop', '--name', 'P', '--dry-run'), ('status', '--name', 'P', '--dry-run')):
            self.main(*argv, runner=runner)
        self.assertEqual(runner.calls, [])
        self.assertFalse(self.frozen.exists())  # not frozen, nothing written

    def test_the_pipeline_runs_from_the_checkout_and_a_real_frozen_copy(self):
        runner = FakeRunner(self.runs)
        elsewhere = self.root / 'not-frozen'
        elsewhere.mkdir()
        with self.assertRaisesRegex(SystemExit, 'not a frozen copy'):
            self.explore(runner, '--frozen', elsewhere)
        (self.harness / 'FROZEN.json').write_text('{}')
        with self.assertRaisesRegex(SystemExit, 'not the repository checkout'):
            self.explore(runner)
        self.assertEqual(runner.calls, [])

    def test_status_reads_the_campaigns(self):
        self.make_frozen()
        write_campaign(self.runs, 'P-push_T', 'push_T', 'evaluated', release=True, episodes=4)
        code, status = self.main('status', '--name', 'P', runner=FakeRunner(self.runs))
        self.assertEqual(code, 0)
        self.assertEqual(status['tasks']['push_T'], {'pipeline': None, 'campaign_status': 'evaluated', 'episodes': 4,
                                                     'release_snapshot': 'a' * 16, 'log': None})


class RunnerTest(unittest.TestCase):
    def test_a_real_subprocess_writes_its_log(self):
        with tempfile.TemporaryDirectory() as temp:
            log = Path(temp) / 'logs' / 'task.log'
            process = Runner().start([sys.executable, '-c', 'import sys; print("hello"); sys.exit(3)'], cwd=temp,
                                     log=log)
            self.assertEqual(process.wait(), 3)
            self.assertEqual(Runner().run([sys.executable, '-c', 'print("again")'], cwd=temp, log=log), 0)
            text = log.read_text()
            self.assertIn('print("hello")', text)
            self.assertIn('hello\n', text)
            self.assertIn('again\n', text)


class CommandLineTest(unittest.TestCase):
    def test_the_pipeline_and_the_dispatcher_are_development_only(self):
        from submission import export
        for name in ('mibot_rua/pipeline.py', 'mibot_rua/__main__.py'):
            self.assertNotIn(name, export.RUNTIME_FILES)

    def test_python_m_mibot_rua_dispatches_to_the_module_command_lines(self):
        import importlib.util
        import mibot_rua.__main__ as cli
        for module in ('mibot_rua.run', *cli.MODULES.values()):
            self.assertIsNotNone(importlib.util.find_spec(module), module)
        with contextlib.redirect_stdout(io.StringIO()), contextlib.redirect_stderr(io.StringIO()):
            self.assertEqual(cli.main([]), 2)
            self.assertEqual(cli.main(['no-such-command']), 2)
        with tempfile.TemporaryDirectory() as temp:
            out = io.StringIO()
            with contextlib.redirect_stdout(out):
                self.assertEqual(cli.main(['pipeline', 'status', '--name', 'P', '--runs-root', temp]), 0)
            self.assertEqual(json.loads(out.getvalue())['tasks'], {})
            real = subprocess.run([sys.executable, '-m', 'mibot_rua', 'pipeline', 'status', '--name', 'P',
                                   '--runs-root', temp], cwd=HARNESS, capture_output=True, text=True)
            self.assertEqual(real.returncode, 0, real.stderr)
            self.assertEqual(json.loads(real.stdout)['name'], 'P')


if __name__ == '__main__':
    unittest.main()
