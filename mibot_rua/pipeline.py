"""Every task in one command: explore each task, build the general knowledge, package the agent.

  python -m mibot_rua.pipeline explore --name P --key-alias A --repo R [--gpus 0,1] [--per-gpu 1] [--tasks all|T1,T2]
                                       [--max-episodes N] [--no-evaluate] [--video-dir DIR]
  python -m mibot_rua.pipeline general --name P --key-alias A [--tasks all|T1,T2]
  python -m mibot_rua.pipeline package --name P --out XPolicyLab/policy/Mibot_RUA [--tag TAG]
  python -m mibot_rua.pipeline all     --name P --key-alias A --repo R --out DIR [the options of explore and package]
  python -m mibot_rua.pipeline status  --name P
  python -m mibot_rua.pipeline stop    --name P

A convenience wrapper. Every step is one of the commands in the README, run as a subprocess with its output in a
log file, so any step can also be run, inspected or repeated by hand. `python -m mibot_rua pipeline ...` is the
same command.

`explore` runs one development campaign per task, named <name>-<task>. The tasks are the explored tasks by default:
every standard task except RoboDojo's eight Open tasks; a `_random` variant is evaluated with its standard task's
campaign. Episodes of a task run one after another; tasks run in parallel, one per slot: --per-gpu slots on each
device of --gpus, each with its own device, robot service port and simulator lock file. A task with a
demonstration video <video-dir>/<task>.mp4 first runs the video analysis. A task is finished when its campaign has
run the release review, the release snapshot and the holdout evaluation (with --no-evaluate: when the model has
ended development, with no release).

`general` starts only when every selected task has a release snapshot. It packages the task snapshots
(submission.export knowledge), writes a policy folder that pins them (submission.export policy; that folder's
runtime is never run, so it may come from uncommitted files), installs them there as an evaluation does
(download_checkpoint.sh with MIBOT_RUA_ARTIFACTS_DIR), and runs the five steps of the general campaign
<name>-general. `package` exports the task snapshots and the general snapshot as knowledge archives and writes
the XPolicyLab policy folder from committed files.

Source copies. The pipeline runs from the repository checkout. Campaigns run from a frozen copy: `explore` makes
../Mibot-RUA-frozen-<name>/ with `python -m mibot_rua.freeze` on its first run, or uses --frozen PATH. Runs go to
<frozen copy>/runs unless --runs-root is given. `general` and `package` read the campaigns there and run from the
checkout.

Resume and stop. The pipeline's own records are in <runs-root>/<name>.pipeline/: state.json and one log per task
(logs/). Running a command again skips finished tasks and steps and retries the others; a campaign continues where
it stopped. `stop` asks every running campaign to pause after its current episode (stop --after-episode) and the
pipeline to start no new task or step.

Every command accepts --dry-run, which prints the plan and runs nothing. Without it, `explore` and `general` make
paid model calls, and `explore` runs GPU simulators.
"""
from __future__ import annotations

import argparse
from collections import Counter
import contextlib
from datetime import datetime, timezone
import fcntl
import json
import os
from pathlib import Path
import re
import shlex
import subprocess
import sys
import time

from mibot_rua.runtime.client import HARNESS_ROOT

SCHEMA = 'mibot_rua_pipeline/1'
STOP_FILE = 'STOP'
BASE_PORT = 19999  # the default robot service port of an episode (mibot_rua/episode.py); slot i uses BASE_PORT + i
CAMPAIGN_NAME = re.compile(r'[A-Za-z0-9][A-Za-z0-9_-]{0,47}')  # as mibot_rua.manager
EXPLORE = 'mibot_rua.run'
GENERAL = 'mibot_rua.general_campaign'


def now():
    return datetime.now(timezone.utc).isoformat(timespec='seconds')


def read_json(path, default=None):
    try:
        return json.loads(Path(path).read_text())
    except (OSError, ValueError):
        return default


def explored_tasks():
    """The tasks a campaign explores: every standard task except the Open tasks, which read general knowledge."""
    from mibot_rua.knowledge.general import UNSEEN_TASKS
    from mibot_rua.tasks import STANDARD_VARIANT, TASKS
    return [task for task in TASKS if task not in STANDARD_VARIANT and task not in UNSEEN_TASKS]


def select_tasks(spec):
    explored = explored_tasks()
    if spec in (None, '', 'all'):
        return explored
    tasks = list(dict.fromkeys(task.strip() for task in spec.split(',') if task.strip()))
    other = [task for task in tasks if task not in explored]
    if other:
        raise SystemExit('not explored tasks: ' + ', '.join(other) + ' (the Open tasks read the general knowledge; a '
                         "`_random` variant is evaluated with its standard task's campaign)")
    return tasks


def make_slots(gpus, per_gpu, base_port, folder):
    """One slot per simulator that may run at once: --per-gpu on each device, spread over the devices first."""
    devices = [device.strip() for device in str(gpus).split(',') if device.strip()]
    if not devices or per_gpu < 1:
        raise SystemExit('--gpus names at least one device and --per-gpu is at least 1')
    slots = []
    for _ in range(per_gpu):
        for device in devices:
            index = len(slots)
            slots.append({'slot': index, 'device_id': device, 'service_port': base_port + index,
                          'lock_file': str(Path(folder) / 'locks' / f'slot{index}.lock')})
    return slots


class Runner:
    """Starts the pipeline's subprocesses, each with its output appended to a log file (tests pass a fake)."""

    def start(self, argv, cwd, log=None, env=None):
        environ = {**os.environ, 'PYTHONUNBUFFERED': '1', **(env or {})}
        if log is None:
            return subprocess.Popen(argv, cwd=cwd, env=environ, stdin=subprocess.DEVNULL)
        log = Path(log)
        log.parent.mkdir(parents=True, exist_ok=True)
        with log.open('a') as stream:
            stream.write(f'\n[{now()}] {shlex.join(str(part) for part in argv)}  (in {cwd})\n')
            stream.flush()
            return subprocess.Popen(argv, cwd=cwd, env=environ, stdin=subprocess.DEVNULL, stdout=stream,
                                    stderr=subprocess.STDOUT)

    def run(self, argv, cwd, log=None, env=None):
        return self.start(argv, cwd, log, env).wait()


class Pipeline:
    def __init__(self, name, runs_root=None, frozen=None, python=None, runner=None, harness=HARNESS_ROOT):
        if not CAMPAIGN_NAME.fullmatch(str(name)):
            raise SystemExit('pipeline names use letters, digits, "_" and "-"')
        self.name, self.harness = name, Path(harness).resolve()
        self.frozen_given = frozen is not None
        default = self.harness.parent / f'Mibot-RUA-frozen-{name}'
        self.frozen = Path(frozen).expanduser().resolve() if frozen else default
        self.runs_root = Path(runs_root).expanduser().resolve() if runs_root else self.frozen / 'runs'
        self.dir = self.runs_root / f'{name}.pipeline'  # "." keeps it apart from every campaign name
        self.state_path = self.dir / 'state.json'
        self.python = python or sys.executable
        self.runner = runner or Runner()

    # ---------------------------------------------------------- bookkeeping

    def load(self):
        return read_json(self.state_path) or {'schema': SCHEMA, 'name': self.name, 'created': now(),
                                              'runs_root': str(self.runs_root), 'tasks': {}}

    def save(self, state):
        self.dir.mkdir(parents=True, exist_ok=True)
        staging = self.state_path.with_suffix('.tmp')
        staging.write_text(json.dumps(state, indent=1, sort_keys=True) + '\n')
        os.replace(staging, self.state_path)

    @contextlib.contextmanager
    def locked(self):
        self.dir.mkdir(parents=True, exist_ok=True)
        with (self.dir / 'pipeline.lock').open('a') as handle:
            try:
                fcntl.flock(handle, fcntl.LOCK_EX | fcntl.LOCK_NB)
            except BlockingIOError:
                raise SystemExit(f'another pipeline command is running {self.name}') from None
            yield

    def stop_requested(self):
        return (self.dir / STOP_FILE).exists()

    def from_checkout(self):
        if (self.harness / 'FROZEN.json').exists() or not (self.harness / 'submission' / 'export.py').is_file():
            raise SystemExit(f'{self.harness} is not the repository checkout; run the pipeline from there')

    def log(self, name):
        return self.dir / 'logs' / f'{name}.log'

    # ------------------------------------------------------------ campaigns

    def campaign_name(self, task):
        name = f'{self.name}-{task}'
        if not CAMPAIGN_NAME.fullmatch(name):
            raise SystemExit(f'campaign name {name} is longer than 48 characters; choose a shorter --name')
        return name

    def campaign_state(self, task):
        doc = read_json(self.runs_root / self.campaign_name(task) / 'campaign.json') or {}
        return (doc.get('tasks') or {}).get(task)

    def release_snapshot(self, task):
        """The folder of the task's latest release snapshot, or None."""
        state = self.campaign_state(task) or {}
        ids = [row['id'] for row in state.get('snapshots') or () if row.get('label') == 'release' and row.get('id')]
        folder = self.runs_root / self.campaign_name(task) / 'knowledge' / 'snapshots' / ids[-1] if ids else None
        return folder if folder is not None and (folder / 'manifest.json').is_file() else None

    def video_done(self, task):
        folder = self.runs_root / self.campaign_name(task)
        if (self.campaign_state(task) or {}).get('episodes'):
            return True  # the video analysis comes before the first episode
        try:
            rows = [json.loads(line) for line in (folder / 'manager.jsonl').read_text().splitlines() if line.strip()]
        except (OSError, ValueError):
            return False
        return any(row.get('event') == 'video_imported' or
                   (row.get('event') == 'video_analysis' and row.get('status') == 'completed') for row in rows)

    @staticmethod
    def finished_statuses(no_evaluate):
        return ('ended', 'released', 'evaluated') if no_evaluate else ('evaluated',)

    @property
    def general_campaign(self):
        return f'{self.name}-general'

    def general_snapshot(self):
        """The folder of the general campaign's latest snapshot, or None."""
        folder = self.runs_root / self.general_campaign
        try:
            rows = [json.loads(line) for line in (folder / 'manager.jsonl').read_text().splitlines() if line.strip()]
        except (OSError, ValueError):
            return None
        ids = [row['snapshot'] for row in rows if row.get('event') == 'snapshot' and row.get('snapshot')
               and not row.get('problems')]
        snapshot = folder / 'knowledge' / 'snapshots' / ids[-1] if ids else None
        return snapshot if snapshot is not None and (snapshot / 'manifest.json').is_file() else None

    # -------------------------------------------------------------- explore

    def ensure_frozen(self, repo, dry_run=False):
        """The frozen copy the campaigns run from; made with `python -m mibot_rua.freeze` if there is none."""
        if (self.frozen / 'FROZEN.json').is_file():
            return None
        if self.frozen_given or self.frozen.exists():
            raise SystemExit(f'{self.frozen} is not a frozen copy (no FROZEN.json)')
        argv = [self.python, '-m', 'mibot_rua.freeze', '--name', self.name] + (['--robodojo', repo] if repo else [])
        if not dry_run and self.runner.run(argv, cwd=self.harness) != 0:
            raise SystemExit('freezing the source failed')
        return argv

    def task_commands(self, task, slot, args):
        repo = args.repo or str(self.harness.parent)
        common = ['--task', task, '--campaign', self.campaign_name(task), '--key-alias', args.key_alias,
                  '--runs-root', str(self.runs_root), '--device-id', slot['device_id'],
                  '--service-port', str(slot['service_port']), '--lock-file', slot['lock_file'],
                  '--repo', repo]
        commands = []
        video = Path(args.video_dir) / f'{task}.mp4' if args.video_dir else None
        if video is not None and video.is_file() and not self.video_done(task):
            commands.append([self.python, '-m', EXPLORE, 'video', *common, '--video', str(video)])
        develop = [self.python, '-m', EXPLORE, 'develop', *common]
        if args.max_episodes is not None:
            develop += ['--max-episodes', str(args.max_episodes)]
        if args.no_evaluate:
            develop.append('--no-evaluate-on-end')
        return commands + [develop]

    def explore_plan(self, args):
        tasks = select_tasks(args.tasks)
        slots = make_slots(args.gpus, args.per_gpu, args.base_port, self.dir)
        finished = self.finished_statuses(args.no_evaluate)
        todo = [task for task in tasks if (self.campaign_state(task) or {}).get('status') not in finished]
        return {'command': 'explore', 'name': self.name, 'frozen_copy': str(self.frozen),
                'freeze': self.ensure_frozen(args.repo, dry_run=True), 'runs_root': str(self.runs_root),
                'slots': slots, 'finished': [task for task in tasks if task not in todo],
                # commands as the first free slots would get them; later tasks take the slot that frees first
                'tasks': {task: {'campaign': self.campaign_name(task),
                                 'commands': self.task_commands(task, slots[index % len(slots)], args)}
                          for index, task in enumerate(todo)}}

    def explore(self, args):
        plan = self.explore_plan(args)
        if args.dry_run:
            print(json.dumps(plan, indent=2))
            return 0
        self.ensure_frozen(args.repo)
        tasks = select_tasks(args.tasks)
        slots = plan['slots']
        with self.locked():
            state = self.load()
            state['explore'] = {'started': now(), 'tasks': tasks, 'slots': slots, 'max_episodes': args.max_episodes,
                                'evaluate': not args.no_evaluate, 'video_dir': args.video_dir}
            pending = []
            for task in tasks:
                entry = state['tasks'].setdefault(task, {'campaign': self.campaign_name(task), 'attempts': 0})
                status = (self.campaign_state(task) or {}).get('status')
                if status in self.finished_statuses(args.no_evaluate):
                    entry.update(status='done', campaign_status=status)
                else:
                    entry['status'] = 'pending'
                    pending.append(task)
            self.save(state)
            (self.dir / 'locks').mkdir(exist_ok=True)
            free, running = list(slots), {}
            try:
                while pending or running:
                    stopping = self.stop_requested()
                    while free and pending and not stopping:
                        job = {'task': pending.pop(0), 'slot': free.pop(0)}
                        job['commands'] = self.task_commands(job['task'], job['slot'], args)
                        self._start(job, state, first=True)
                        running[job['slot']['slot']] = job
                    for index, job in list(running.items()):
                        code = job['process'].poll()
                        if code is None:
                            continue
                        if code == 0 and job['commands']:
                            self._start(job, state)  # the development campaign after the video analysis
                            continue
                        self._finish(job, code, state, args.no_evaluate)
                        del running[index]
                        free = sorted([*free, job['slot']], key=lambda slot: slot['slot'])
                    if running:
                        time.sleep(args.poll_s)
                    elif stopping:
                        break
            except KeyboardInterrupt:
                for job in running.values():
                    state['tasks'][job['task']].update(status='interrupted', finished=now())
                self.save(state)
                raise
            state['explore']['finished'] = now()
            state['explore']['stopped'] = bool(pending)
            self.save(state)
        statuses = {task: state['tasks'][task]['status'] for task in tasks}
        print(json.dumps({'explore': dict(Counter(statuses.values())), 'tasks': statuses,
                          'state': str(self.state_path)}, indent=2))
        return 0 if all(status == 'done' for status in statuses.values()) else 1

    def _start(self, job, state, first=False):
        argv = job['commands'].pop(0)
        entry, slot = state['tasks'][job['task']], job['slot']
        log = self.log(job['task'])
        job['process'] = self.runner.start(argv, cwd=self.frozen, log=log)
        if first:
            entry['attempts'] = entry.get('attempts', 0) + 1
            entry['started'] = now()
        entry.update(status='running', step=argv[3], slot=slot['slot'], device_id=slot['device_id'],
                     service_port=slot['service_port'], lock_file=slot['lock_file'],
                     pid=getattr(job['process'], 'pid', None), log=str(log), returncode=None)
        entry.pop('finished', None)
        self.save(state)

    def _finish(self, job, code, state, no_evaluate):
        task = job['task']
        status = (self.campaign_state(task) or {}).get('status')
        entry = state['tasks'][task]
        entry.update(returncode=code, campaign_status=status, finished=now(), pid=None)
        if code == 0 and status in self.finished_statuses(no_evaluate):
            entry['status'] = 'done'
        elif code == 0 and status == 'paused':  # --max-episodes reached, or paused by `stop`
            entry['status'] = 'paused'
        else:
            entry['status'] = 'failed'
        self.save(state)

    # -------------------------------------------------------------- general

    def released(self, tasks):
        snapshots = {task: self.release_snapshot(task) for task in tasks}
        return snapshots, [task for task, folder in snapshots.items() if folder is None]

    def general_plan(self, args):
        tasks = select_tasks(args.tasks)
        snapshots, missing = self.released(tasks)
        plan = {'command': 'general', 'campaign': self.general_campaign, 'runs_root': str(self.runs_root),
                'tasks': len(tasks)}
        done = self.general_snapshot()
        if done is not None:
            return {**plan, 'done': str(done), 'steps': []}
        if missing:
            return {**plan, 'refused': 'general starts only when every selected task has a release snapshot',
                    'without_release_snapshot': missing, 'steps': []}
        work = self.dir / 'general'
        dataset, policy, pins = work / 'dataset', work / 'policy', work / 'pins.json'
        knowledge_root = policy / 'checkpoints' / f'mibot-rua-knowledge-{self.name}'
        campaign = ['--name', self.general_campaign, '--runs-root', str(self.runs_root)]
        model = ['--key-alias', args.key_alias]
        steps = []
        if not (self.runs_root / self.general_campaign / 'campaign.json').is_file():  # no source view yet
            steps += [
                ('export knowledge', [self.python, '-m', 'submission.export', 'knowledge', '--ckpt', self.name,
                                      '--out', str(dataset), '--pins', str(pins),
                                      *(f'{task}={snapshots[task]}' for task in tasks)], self.harness, None),
                ('export policy', [self.python, '-m', 'submission.export', 'policy', '--out', str(policy),
                                   '--knowledge', str(pins), '--allow-dirty'], self.harness, None),
                ('install knowledge', ['bash', str(policy / 'download_checkpoint.sh'), self.name, '1', self.python],
                 policy, {'MIBOT_RUA_ARTIFACTS_DIR': str(dataset)}),
                ('sources', [self.python, '-m', GENERAL, 'sources', *campaign, '--release',
                             str(policy / 'release.json'), '--knowledge-root', str(knowledge_root)],
                 self.harness, None)]
        steps += [(step, [self.python, '-m', GENERAL, step, *campaign, *model], self.harness, None)
                  for step in ('extract', 'curate', 'review')]
        steps.append(('snapshot', [self.python, '-m', GENERAL, 'snapshot', *campaign], self.harness, None))
        return {**plan, 'steps': steps}

    def general(self, args):
        plan = self.general_plan(args)
        if args.dry_run or plan.get('refused') or plan.get('done'):
            print(json.dumps({**plan, 'steps': [show(step) for step in plan['steps']]}, indent=2))
            return 1 if plan.get('refused') else 0
        return self._steps('general', plan['steps'], lambda: {'snapshot': str(self.general_snapshot())})

    # -------------------------------------------------------------- package

    def package_plan(self, args):
        tasks = select_tasks(args.tasks)
        snapshots, missing = self.released(tasks)
        general = self.general_snapshot()
        plan = {'command': 'package', 'out': str(Path(args.out).expanduser().resolve()), 'tasks': len(tasks)}
        if missing or general is None:
            return {**plan, 'refused': 'package needs a release snapshot of every selected task and the general '
                    'snapshot', 'without_release_snapshot': missing, 'general_snapshot': None, 'steps': []}
        work = self.dir / 'package'
        dataset, pins = work / 'dataset', work / 'pins.json'
        ckpt = args.ckpt or self.name
        policy = [self.python, '-m', 'submission.export', 'policy', '--out', plan['out'], '--knowledge', str(pins)]
        steps = [('export knowledge', [self.python, '-m', 'submission.export', 'knowledge', '--ckpt', ckpt,
                                       '--out', str(dataset), '--pins', str(pins),
                                       *(f'{task}={snapshots[task]}' for task in tasks), f'general={general}'],
                  self.harness, None),
                 ('export policy', policy + (['--tag', args.tag] if args.tag else []), self.harness,
                  None)]
        return {**plan, 'dataset': str(dataset), 'steps': steps}

    def package(self, args):
        plan = self.package_plan(args)
        if args.dry_run or plan.get('refused'):
            print(json.dumps({**plan, 'steps': [show(step) for step in plan['steps']]}, indent=2))
            return 1 if plan.get('refused') else 0
        return self._steps('package', plan['steps'], lambda: {
            'dataset': plan['dataset'], 'policy': plan['out'],
            'next': 'upload the .tar.gz archives to a GitHub release and pass its tag to '
                    '`python -m submission.export policy --tag`, or install from the local folder with '
                    'MIBOT_RUA_ARTIFACTS_DIR (README, Package the agent)'})

    # --------------------------------------------------------------- shared

    def _steps(self, phase, steps, result):
        """Run the steps of `general` or `package` one after another; stop at the first failure or a stop request."""
        with self.locked():
            state = self.load()
            record = state[phase] = {'status': 'running', 'started': now(), 'log': str(self.log(phase))}
            self.save(state)
            for label, argv, cwd, env in steps:
                if self.stop_requested():
                    record.update(status='stopped', step=label, finished=now())
                    break
                record['step'] = label
                self.save(state)
                code = self.runner.run(argv, cwd=cwd, log=self.log(phase), env=env)
                if code != 0:
                    record.update(status='failed', returncode=code, finished=now())
                    break
            else:
                record.update(status='done', finished=now(), **result())
            self.save(state)
        print(json.dumps({phase: record}, indent=2))
        return 0 if record['status'] == 'done' else 1

    def status(self):
        state = self.load()
        tasks = list(state['tasks']) + [task for task in explored_tasks() if task not in state['tasks'] and
                                        CAMPAIGN_NAME.fullmatch(f'{self.name}-{task}') and
                                        (self.runs_root / f'{self.name}-{task}').is_dir()]
        rows = {}
        for task in tasks:
            campaign = self.campaign_state(task) or {}
            entry = state['tasks'].get(task) or {}
            snapshot = self.release_snapshot(task)
            rows[task] = {'pipeline': entry.get('status'), 'campaign_status': campaign.get('status'),
                          'episodes': len(campaign.get('episodes') or ()),
                          'release_snapshot': snapshot.name if snapshot else None, 'log': entry.get('log')}
        general = self.general_snapshot()
        return {'name': self.name, 'runs_root': str(self.runs_root), 'stop_requested': self.stop_requested(),
                'tasks': rows, 'campaign_status': dict(Counter(row['campaign_status'] for row in rows.values())),
                'general_snapshot': general.name if general else None, 'general': state.get('general'),
                'package': state.get('package')}

    def stop(self, dry_run=False):
        state = self.load()
        running = sorted(task for task, entry in state['tasks'].items() if entry.get('status') == 'running')
        commands = [[self.python, '-m', EXPLORE, 'stop', '--campaign', self.campaign_name(task),
                     '--runs-root', str(self.runs_root), '--after-episode'] for task in running]
        if not self.dir.is_dir():
            return {'stop_file': None, 'written': False, 'running': [], 'note': f'no pipeline records in {self.dir}'}
        if not dry_run:
            (self.dir / STOP_FILE).write_text(now() + '\n')
            cwd = self.frozen if self.frozen.is_dir() else self.harness
            for argv in commands:
                self.runner.run(argv, cwd=cwd, log=self.log('stop'))
        return {'stop_file': str(self.dir / STOP_FILE), 'written': not dry_run, 'running': running,
                'commands': [shlex.join(argv) for argv in commands],
                'note': 'running campaigns pause after their current episode; no new task or step starts'}


def show(step):
    label, argv, cwd, env = step
    return {'step': label, 'command': shlex.join(str(part) for part in argv), 'cwd': str(cwd), **(
        {'env': env} if env else {})}


def parser():
    p = argparse.ArgumentParser(prog='python -m mibot_rua.pipeline', description=__doc__.split('\n\n')[0])
    sub = p.add_subparsers(dest='command', required=True)

    def command(name, help_text, *groups):
        c = sub.add_parser(name, help=help_text)
        c.add_argument('--name', required=True, help='pipeline name; campaigns are named <name>-<task>')
        c.add_argument('--frozen', help='the frozen copy campaigns run from (default: ../Mibot-RUA-frozen-<name>)')
        c.add_argument('--runs-root', help='default: <frozen copy>/runs')
        c.add_argument('--python', default=sys.executable, help='the Python of the subprocesses (default: this one)')
        c.add_argument('--dry-run', action='store_true', help='print the plan; run nothing')
        if 'tasks' in groups:
            c.add_argument('--tasks', default='all', help='all (the explored tasks) or a comma-separated list')
        if 'model' in groups:
            c.add_argument('--key-alias', required=True, help='credential alias under ~/.config/robodojo/credentials')
        if 'explore' in groups:
            c.add_argument('--repo', type=lambda path: str(Path(path).expanduser().resolve()),
                           help='the RoboDojo checkout the simulator runs')
            c.add_argument('--gpus', default='0', help='comma-separated device ids')
            c.add_argument('--per-gpu', type=int, default=1, help='simulators per device (about 8-9 GB each)')
            c.add_argument('--base-port', type=int, default=BASE_PORT, help='robot service port of slot 0')
            c.add_argument('--max-episodes', type=int, help='cap on the episodes of each task in this run')
            c.add_argument('--no-evaluate', action='store_true',
                           help='develop with --no-evaluate-on-end (no release review, release or holdout)')
            c.add_argument('--video-dir', type=lambda path: str(Path(path).expanduser().resolve()),
                           help='analyse <video-dir>/<task>.mp4 before the first episode, when it exists')
            c.add_argument('--poll-s', type=float, default=30, help='seconds between checks of the running tasks')
        if 'package' in groups:
            c.add_argument('--out', required=True, help='the XPolicyLab policy folder to write')
            c.add_argument('--ckpt', help='knowledge release name (default: the pipeline name)')
            c.add_argument('--tag', help='GitHub release tag that holds the uploaded archives')
        return c

    command('explore', 'one development campaign per task, in parallel slots', 'tasks', 'model', 'explore')
    command('general', 'general knowledge from the release snapshots', 'tasks', 'model')
    command('package', 'knowledge archives and the XPolicyLab policy folder', 'tasks', 'package')
    command('all', 'explore, then general, then package', 'tasks', 'model', 'explore', 'package')
    command('status', 'state of the tasks, the general knowledge and the package')
    command('stop', 'pause running campaigns after their current episode; start nothing new')
    return p


def main(argv=None, runner=None, harness=HARNESS_ROOT):
    args = parser().parse_args(argv)
    pipeline = Pipeline(args.name, args.runs_root, args.frozen, args.python, runner, harness)
    if args.command == 'status':
        print(json.dumps(pipeline.status(), indent=2))
        return 0
    if args.command == 'stop':
        print(json.dumps(pipeline.stop(args.dry_run), indent=2))
        return 0
    pipeline.from_checkout()
    if args.dry_run and args.command == 'all':
        plans = {'explore': pipeline.explore_plan(args), 'general': pipeline.general_plan(args),
                 'package': pipeline.package_plan(args)}
        for name in ('general', 'package'):
            plans[name]['steps'] = [show(step) for step in plans[name]['steps']]
        print(json.dumps(plans, indent=2))
        return 0
    if not args.dry_run:
        (pipeline.dir / STOP_FILE).unlink(missing_ok=True)  # a new command clears an earlier stop request
    if args.command in ('explore', 'all'):
        code = pipeline.explore(args)
        if code or args.command == 'explore':
            return code
    if args.command in ('general', 'all'):
        code = pipeline.general(args)
        if code or args.command == 'general':
            return code
    return pipeline.package(args)


if __name__ == '__main__':
    sys.exit(main())
