"""Development campaigns and evaluation runs.

A development campaign is one continuous investigation of a task: each
episode's plan_next_episode decision chooses the next episode (reset the layout
with optional replay, switch layout, or end); every few episodes a curation
session tidies the knowledge. A release curation and a full snapshot end the
campaign. Evaluation runs load a frozen snapshot, read-only, on the
preregistered holdout episodes. A campaign may hold several tasks, one after
another, that share one knowledge directory (so general skills carry over).

campaign.json and manager.jsonl record every episode, decision and snapshot for
the developer; external results are recorded but never passed to a model.
"""
from __future__ import annotations

import contextlib
from datetime import datetime, timezone
import fcntl
import json
import os
from pathlib import Path
import re
import signal
import subprocess
import sys
import time

from mibot_rua import history
from mibot_rua.episode import DEFAULTS as EPISODE_DEFAULTS, RUN_ID, Episode, write_json
from mibot_rua.knowledge.sessions import Curation, VideoAnalysis
from mibot_rua.knowledge.store import (INDEX_BUDGET, Knowledge, KnowledgeError, jsonl_lines, read_experiences, sha256_bytes,
                               sha256_file, verify_snapshot)
from mibot_rua.holdout import registered_holdout
from mibot_rua.runtime import context, landlock
from mibot_rua.tasks import (OFFICIAL_TASK_INSTRUCTIONS, RANDOM_VARIANT, STANDARD_VARIANT, TASKS, official_details,
                             video_url)

CAMPAIGN_NAME = re.compile(r'[A-Za-z0-9][A-Za-z0-9_-]{0,47}')  # short enough for every derived run ID


PAUSE_FILE = 'pause_requested'


def now():
    return datetime.now(timezone.utc).isoformat(timespec='seconds')


def read_json(path, default=None):
    try:
        return json.loads(Path(path).read_text())
    except (OSError, ValueError):
        return default


class Campaign:
    def __init__(self, runs_root, name, task, config, episode_defaults=None, client=None):
        if not CAMPAIGN_NAME.fullmatch(str(name)):
            raise ValueError('campaign names use letters, digits, "_" and "-", at most 48 characters')
        if task not in TASKS:
            raise ValueError('unknown task ' + str(task))
        if task in STANDARD_VARIANT:
            raise ValueError(f'{task} has no campaign of its own: develop {STANDARD_VARIANT[task]}, whose release '
                             f'snapshots also evaluate {task}')
        self.runs_root, self.name, self.task = Path(runs_root), name, task
        self.dir = self.runs_root / name
        self.knowledge_dir = self.dir / 'knowledge'
        self.config, self.client = config, client
        self.defaults = dict(episode_defaults or {})
        self.state_path = self.dir / 'campaign.json'
        self._lock, self._lock_depth = None, 0

    # ---------------------------------------------------------- bookkeeping

    def _log(self, record):
        self.dir.mkdir(parents=True, exist_ok=True)
        with (self.dir / 'manager.jsonl').open('a') as stream:
            stream.write(json.dumps({'time': now(), **record}, ensure_ascii=False, default=str) + '\n')

    def load(self):
        """This task's state (campaign.json keeps one entry per task)."""
        self._doc = read_json(self.state_path) or {'schema': 'mibot_rua_campaign/2', 'name': self.name,
                                                   'created': now(), 'tasks': {}}
        return self._doc['tasks'].setdefault(self.task, {
            'task': self.task, 'episodes': [], 'next': None, 'curations': [], 'snapshots': [], 'status': 'new'})

    def save(self, state):
        self._doc['tasks'][self.task] = state
        write_json(self.state_path, self._doc)

    @contextlib.contextmanager
    def locked(self):
        """Hold the campaign lock (re-entrant in this process) and record the PID for `mibot_rua.run stop`."""
        if self._lock_depth == 0:
            self.dir.mkdir(parents=True, exist_ok=True)
            handle = (self.dir / 'manager.lock').open('a')
            try:
                fcntl.flock(handle, fcntl.LOCK_EX | fcntl.LOCK_NB)
            except BlockingIOError:
                handle.close()
                raise RuntimeError(f'another manager is running campaign {self.name}') from None
            self._lock = handle
            write_json(self.dir / 'manager.pid.json', {'pid': os.getpid(), 'campaign': self.name, 'started': now(),
                                                       'argv': sys.argv})
        self._lock_depth += 1
        try:
            yield
        finally:
            self._lock_depth -= 1
            if self._lock_depth == 0:
                self._lock.close()
                self._lock = None

    # ------------------------------------------------------------ knowledge

    def store(self, **kwargs):
        return Knowledge(self.knowledge_dir, {'task': self.task, 'session': 'manager'}, **kwargs)

    def official_details(self):
        """The task's RoboDojo detailed instruction, from the checkout the episodes run; None without one."""
        return official_details(self.defaults.get('repo') or EPISODE_DEFAULTS['repo'], self.task)

    def initialize(self, instruction=None):
        """Write the developer sections of the task brief (instruction with RoboDojo's detailed instruction, and
        authorized prior)."""
        instruction = instruction or OFFICIAL_TASK_INSTRUCTIONS[self.task]
        details = self.official_details()
        if details:
            instruction += '\n' + context.details_block(details)
        return self.store(writable=True).init_brief(self.task, instruction,
                                                    context.load_priors().get(self.task))

    def ensure_brief(self):
        """Create the task brief, or bring its developer sections up to date with the task priors
        (mibot_rua/prompts/priors.json; logged in the changelog; the model-written sections are kept)."""
        self.initialize()

    def check_evidence(self, entry):
        """Snapshot check: the cited run is a verified development run and the hash still matches."""
        record = history.read_record(self.dir / entry.get('run', ''))
        reason = history.ineligible(record, entry.get('task'))
        if reason:
            return reason
        if record['layout_id'] != entry.get('layout'):
            return 'layout does not match the run'
        recording = self.dir / entry['run'] / 'recording'
        if entry.get('kind') == 'frame':
            files = [recording / 'observations' / entry['ref'] / f'{camera}.png'
                     for camera in ('cam_head', 'cam_left_wrist', 'cam_right_wrist')]
            if not all(path.is_file() for path in files):
                return 'frame missing'
            digest = sha256_bytes(''.join(sha256_file(path) for path in files).encode())
        else:
            matches = []
            for line in jsonl_lines((recording / 'commands.jsonl').read_text()):
                try:
                    row = json.loads(line)
                    ids = ((row.get('request') or {}).get('id'), (row.get('result') or {}).get('command_id'))
                except (ValueError, AttributeError):
                    continue  # a torn line (e.g. the simulator was killed mid-write) hides only itself
                if entry['ref'] in ids:
                    matches.append(line)
            if not matches:
                return 'command missing'
            digest = sha256_bytes(matches[0].encode())
        return None if digest == entry.get('sha256') else 'hash mismatch'

    def check_experience(self, row):
        """Experience admission: a finished, verified seed-0 development run of this campaign whose
        task and layout match the row, and every cited frame or command recorded where it says.
        Run facts are cached for one snapshot (self._facts is reset by snapshot())."""
        _cache = self.__dict__.setdefault('_facts', {})

        def run_facts(run_id):
            key = str(run_id)
            if key not in _cache:
                record = history.read_record(self.dir / str(run_id))
                recording = self.dir / str(run_id) / 'recording'
                commands = set()
                if (recording / 'commands.jsonl').is_file():
                    for line in jsonl_lines((recording / 'commands.jsonl').read_text()):
                        try:
                            commands.add(json.loads(line)['request'].get('id'))
                        except (ValueError, KeyError):
                            continue
                reason = history.ineligible(record, record.get('task') if record else None) if record else \
                    'run not found'
                _cache[key] = (record, reason, recording, commands)
            return _cache[key]
        record, reason, recording, commands = run_facts(row.get('run_id'))
        if reason:
            return reason
        if (row.get('task'), row.get('layout_id'), row.get('seed')) != (record['task'], record['layout_id'], 0):
            return 'task, layout or seed does not match the run'
        for ref in list(row.get('frames') or []) + list(row.get('command_ids') or []):
            run_id, _, value = ref.rpartition(':')
            facts = run_facts(run_id) if run_id else (record, None, recording, commands)
            if facts[1]:
                return f'{ref}: {facts[1]}'
            if value.startswith('frame_'):
                if not (facts[2] / 'observations' / value).is_dir():
                    return f'{ref} is not recorded'
            elif value not in facts[3]:
                return f'{ref} is not recorded'
        return None

    def _safe_experience_check(self, row):
        try:
            return self.check_experience(row)
        except Exception as exc:
            return f'check failed: {type(exc).__name__}: {exc}'[:300]

    def _safe_check(self, entry):
        try:
            return self.check_evidence(entry)
        except Exception as exc:  # e.g. a torn last line in a command log: the entry is not counted
            return f'check failed: {type(exc).__name__}: {exc}'[:300]

    def snapshot(self, full=False, label=None):
        self._facts = {}
        manifest = self.store().snapshot(run_checker=self._safe_check, full=full, label=label,
                                         experience_checker=self._safe_experience_check,
                                         run_kinds=history.episode_kinds(self.dir))
        self._log({'event': 'snapshot', 'id': manifest['id'], 'full': full, 'label': label,
                   'invalid_evidence': len(manifest.get('invalid_evidence') or []),
                   'excluded_experiences': len(manifest.get('excluded_experiences') or []),
                   'excluded_skills': len(manifest.get('excluded_skills') or []),
                   'excluded_tools': len(manifest.get('excluded_tools') or [])})
        return manifest

    def release_snapshot(self, snapshot_id):
        """The manifest of a release snapshot of this task (made by release()), after checking its files."""
        if not any(entry['id'] == snapshot_id and entry.get('label') == 'release'
                   for entry in self.load()['snapshots']):
            raise KnowledgeError(f'{snapshot_id} is not a release snapshot of {self.task} in this campaign')
        manifest = verify_snapshot(self.knowledge_dir / 'snapshots' / snapshot_id)
        if not manifest.get('full') or 'excluded_skills' not in manifest or 'excluded_experiences' not in manifest:
            raise KnowledgeError('evaluation needs a full release snapshot with admission applied')
        return manifest

    def knowledge_for(self, manifest, writable):
        folder = self.knowledge_dir / 'snapshots' / manifest['id']
        verify_snapshot(folder)
        # The actor reads the video analysis from the snapshot, so the snapshot ID pins it.
        return {'root': str(self.knowledge_dir if writable else folder), 'writable': writable,
                'snapshot_id': manifest['id'], 'task': self.task, 'text': Knowledge(folder).prompt_text(self.task)}

    # ------------------------------------------------------ knowledge sessions

    def video(self, video_path):
        with self.locked():
            self.ensure_brief()
            session = VideoAnalysis(self.dir, self.task, self.config, video_path,
                                    OFFICIAL_TASK_INSTRUCTIONS[self.task], video_url=video_url(self.task),
                                    details=self.official_details(), client=self.client)
            result = session.run()
            self._log({'event': 'video_analysis', 'session': session.session_id, 'status': result['status']})
            return result

    def import_video(self, source_campaign):
        """Reuse the completed video analysis of another campaign of this task (no model call): only into
        a campaign with no episodes or skills yet; the knowledge changelog names the source session."""
        with self.locked():
            state = self.load()
            if state['episodes'] or any((self.knowledge_dir / 'skills').glob('*.md')):
                raise ValueError('a video analysis can be imported only into a new campaign')
            source = self.runs_root / source_campaign
            doc = read_json(source / 'campaign.json') or {}
            if self.task not in (doc.get('tasks') or {}) or source.resolve() == self.dir.resolve():
                raise ValueError(f'{source_campaign} is not another campaign of {self.task}')
            sessions = [row['session'] for row in read_experiences(source / 'manager.jsonl')
                        if row.get('event') == 'video_analysis' and row.get('status') == 'completed']
            if not sessions:
                raise ValueError(f'{source_campaign} has no completed video analysis')
            self.ensure_brief()
            label = f'campaign {source_campaign}, session {sessions[-1]}'
            result = self.store(writable=True).import_video(source / 'knowledge', self.task, label)
            self._log({'event': 'video_imported', 'source_campaign': source_campaign, 'session': sessions[-1],
                       **result})
            return {'status': 'completed', 'source': label, **result}

    def admit(self):
        """Check evidence and admit experiences now, so a session searches only admitted rows."""
        self._facts = {}
        issues, _, excluded = self.store().admit(self._safe_check, self._safe_experience_check,
                                                 history.episode_kinds(self.dir))
        return issues, excluded

    def curate(self, release=False):
        with self.locked():
            self.ensure_brief()
            self.admit()
            session = Curation(self.dir, self.task, self.config, release=release, client=self.client)
            result = session.run()
            self._log({'event': 'release' if release else 'curation', 'session': session.session_id,
                       'status': result['status'], 'ended_by': (result.get('end') or {}).get('ended_by'),
                       'changes': result['stats']['knowledge_changes']})
            return session.session_id, result

    # ---------------------------------------------------------- development

    def _spec(self, run_id, layout_id, parent_run=None, replay_to=None):
        return {**self.defaults, 'run_id': run_id, 'campaign': self.name, 'runs_root': str(self.runs_root),
                'task': self.task, 'seed': 0, 'layout_id': layout_id, 'split': 'development',
                'knowledge_dir': str(self.knowledge_dir), 'parent_run': parent_run, 'replay_to': replay_to}

    def _next_number(self, state=None):
        """One more than the highest episode number used by this task, from the run directories and the
        recorded episodes (an episode that failed before its directory was created keeps its number)."""
        pattern = re.compile(rf'{re.escape(self.task)}_{re.escape(self.name)}_(\d{{3,}})_l\d+')
        names = [path.name for path in self.dir.iterdir()] if self.dir.is_dir() else []
        names += [str(entry.get('run_id')) for entry in (state or {}).get('episodes') or []]
        numbers = [int(match.group(1)) for name in names if (match := pattern.fullmatch(name))]
        return max(numbers, default=0) + 1

    def reap_orphans(self, folder=None):
        """Stop simulators left by runs whose runner died (they never wrote wall_finished).

        The simulator leads its own process group. A group is stopped when its leader's command
        line names the run, or when the leader is gone and only its former members remain (a
        process group ID is not reused while members are alive).
        """
        try:
            # -ww: never cut command lines to a terminal width (ps does so in some environments, e.g. under
            # pytest), which would hide the run ID and leave the orphan running.
            listing = subprocess.run(['ps', '-ww', '-eo', 'pid=,pgid=,command='], capture_output=True, text=True,
                                     timeout=10).stdout
        except (OSError, subprocess.SubprocessError):
            return
        processes = []
        for line in listing.splitlines():
            parts = line.split(None, 2)
            if len(parts) >= 2 and parts[0].isdigit() and parts[1].isdigit():
                processes.append((int(parts[0]), int(parts[1]), parts[2] if len(parts) > 2 else ''))
        for path in sorted(Path(folder or self.dir).glob('*/run.json')):
            record = read_json(path) or {}
            pid = record.get('simulator_pid')
            if not pid or record.get('wall_finished') or not record.get('run_id'):
                continue
            members = [process for process in processes if process[1] == pid]
            leader = [process for process in members if process[0] == pid]
            if not members or (leader and record['run_id'] not in leader[0][2]):
                continue
            self._log({'event': 'orphan_simulator', 'run_id': record['run_id'], 'pid': pid,
                       'processes': len(members)})
            for sig, pause in ((signal.SIGTERM, 10), (signal.SIGKILL, 1)):
                try:
                    os.killpg(pid, sig)
                except (ProcessLookupError, PermissionError):
                    break
                time.sleep(pause)

    def develop(self, start_layout=0, max_episodes=None, curate_every=5, consolidate_stopped=True,
                evaluate_on_end=False):
        """Run development episodes until the model ends the task, max_episodes is reached, or one fails.

        With evaluate_on_end, the model's end decision is followed by the release review and the
        official holdout evaluation (the model decides when development is done). Re-running
        continues an unfinished release or evaluation.
        """
        with self.locked():
            (self.dir / PAUSE_FILE).unlink(missing_ok=True)  # a request left over from an earlier manager
            state = self.load()
            if state['status'] in ('ended', 'released') and evaluate_on_end:
                return self._evaluate_released(state)
            if state['status'] in ('ended', 'released', 'evaluated'):
                raise ValueError(f"task {self.task} of campaign {self.name} has {state['status']}")
            try:
                state = self._develop(state, start_layout, max_episodes, curate_every, consolidate_stopped)
            except KeyboardInterrupt:
                if state['status'] != 'ended':  # an interrupt after the model ended the task changes nothing
                    state['status'] = 'interrupted'
                self.save(state)
                raise
            except Exception as exc:
                state['status'] = 'needs_attention'
                state['stopped_because'] = {'type': type(exc).__name__, 'message': str(exc)[:2000]}
                self.save(state)
                raise
            # Outside the handlers above: a failure here leaves the task ended or released, and a re-run
            # continues the release or evaluation.
            if evaluate_on_end and state['status'] == 'ended':
                return self._evaluate_released(state)
            return state

    def _develop(self, state, start_layout, max_episodes, curate_every, consolidate_stopped):
        self.ensure_brief()
        state['status'] = 'developing'
        state.pop('stopped_because', None)
        if state['next'] is None and not state['episodes']:
            state['next'] = {'layout_id': start_layout, 'parent_run': None, 'replay_to': None}
        self.save(state)
        if self._resume_stopped(state, consolidate_stopped) in ('end', 'stop'):
            return state
        count = 0
        while True:
            if max_episodes is not None and count >= max_episodes:
                state['status'] = 'paused'
                break
            if self.take_pause_request():
                state['status'], state['stopped_because'] = 'paused', 'paused by the operator after an episode'
                break
            if state['next'] is None:
                state['status'], state['stopped_because'] = 'needs_attention', 'no next episode is recorded'
                break
            try:
                record = self._episode(state)
            except KnowledgeError as exc:
                state['status'], state['stopped_because'] = 'needs_attention', str(exc)[:2000]
                break
            count += 1
            if self._follow(state, record) != 'continue':
                break
            sessions, since = self._since_curation(state)
            index = '\n'.join(self.store().index_lines(self.task))
            if since >= curate_every or len(index) > INDEX_BUDGET:
                session_id, result = self.curate()
                state['curations'].append({'session': session_id, 'status': result['status'],
                                           'ended_by': (result.get('end') or {}).get('ended_by'),
                                           'after_episodes': len(state['episodes']), 'after_sessions': sessions})
                self.save(state)
        self.save(state)
        return state

    def _sessions(self, episodes):
        """How many of these development episodes ran an actor session."""
        return sum(1 for entry in episodes if (self.dir / entry['run_id'] / 'session' / 'session.json').is_file())

    def _since_curation(self, state):
        """(episodes with an actor session, how many of them came after the last curation).

        A simulator that failed to start does not count.
        """
        sessions = self._sessions(state['episodes'])
        last = state['curations'][-1] if state['curations'] else None
        if last is None:
            return sessions, sessions
        return sessions, sessions - last['after_sessions']

    def take_pause_request(self):
        """True once after `mibot_rua.run stop --after-episode` asked this campaign to pause between episodes."""
        flag = self.dir / PAUSE_FILE
        if not flag.exists():
            return False
        flag.unlink(missing_ok=True)
        self._log({'event': 'pause_requested'})
        return True

    def _evaluate_released(self, state):
        """After the model ended development: the release review, then the official holdout."""
        if state['status'] == 'ended':
            self._log({'event': 'development_ended', 'episodes': len(state['episodes'])})
            self.release()
            state = self.load()
        snapshot = next(entry['id'] for entry in reversed(state['snapshots']) if entry.get('label') == 'release')
        # The same snapshot also evaluates the task's `_random` variant.
        complete = True
        for task, key in ((self.task, 'evaluation'), (RANDOM_VARIANT.get(self.task), 'evaluation_random')):
            if task is None:
                continue
            results = self.evaluate(snapshot, task=task)
            state = self.load()
            # Complete when every registered episode (mibot_rua/holdout.py) has a completed result;
            # results of episodes that are not registered do not count.
            registered = {(entry['seed'], entry['layout_id']) for entry in registered_holdout(task)}
            done = len(registered & {(result['seed'], result['layout_id']) for result in results
                                     if result['status'] == 'completed'})
            state[key] = {'task': task, 'snapshot': snapshot, 'official': True, 'completed': done,
                          'registered': len(registered), 'attempts': len(results), 'finished': now()}
            self.save(state)
            complete = complete and done == len(registered)
            if not complete:
                break
        if complete:
            state['status'] = 'evaluated'
            self.save(state)
        return state

    def parent_problem(self, run_id):
        """Why run_id cannot be the parent of the next episode, or None: it needs an actor session and a
        valid history chain (finished, source-verified development runs of this task)."""
        if not (self.dir / run_id / 'session' / 'session.json').is_file():
            return 'the episode has no actor session'
        try:
            history.chain(self.dir, run_id, self.task)
        except ValueError as exc:
            return str(exc)
        return None

    def _follow(self, state, record):
        """Set the next episode from a finished one; returns 'continue', 'stop' or 'end'."""
        decision = (record.get('session') or {}).get('decision')
        if record.get('status') != 'completed' or not decision:
            state['status'] = 'needs_attention'
            state['stopped_because'] = record.get('error') or f"episode {record['run_id']} ended without a decision"
            if not self.parent_problem(record['run_id']):
                # After a restart the stopped episode consolidates first, then is the parent of the next one.
                state['next'] = {'layout_id': record['layout_id'], 'parent_run': record['run_id'], 'replay_to': None}
            self.save(state)
            return 'stop'
        if decision['decision'] == 'end':
            state['status'], state['next'] = 'ended', None
            self.save(state)
            return 'end'
        problem = self.parent_problem(record['run_id'])
        if problem:
            state['status'] = 'needs_attention'
            state['stopped_because'] = f"cannot continue the chain from {record['run_id']}: {problem}"
            self.save(state)
            return 'stop'
        state['next'] = {'layout_id': decision['layout_id'] if decision['decision'] == 'switch_layout'
                         else record['layout_id'], 'parent_run': record['run_id'],
                         'replay_to': decision.get('replay_to')}
        self.save(state)
        return 'continue'

    def _resume_stopped(self, state, consolidate=True):
        """On restart, let the last episode consolidate if it stopped before its decision."""
        last = state['episodes'][-1] if state['episodes'] else None
        if not consolidate or not last or last.get('decision'):
            return 'continue'
        run_dir = self.dir / last['run_id']
        record = history.read_record(run_dir)
        if history.ineligible(record, self.task) or not (run_dir / 'session' / 'session.json').is_file():
            return 'continue'
        self._log({'event': 'consolidate_stopped', 'run_id': last['run_id']})
        episode = Episode(self._spec(last['run_id'], last['layout_id'], parent_run=record.get('parent_run')),
                          self.config, client=self.client,
                          knowledge={'root': str(self.knowledge_dir), 'writable': True})
        try:
            record = episode.consolidate_after_stop()
        except Exception as exc:  # the next episode still starts from this one
            self._log({'event': 'consolidate_stopped_failed', 'run_id': last['run_id'], 'error': str(exc)[:500]})
            return 'continue'
        decision = (record.get('session') or {}).get('decision')
        last.update(status=record['status'], decision=decision, recovered=True,
                    outcome=(record.get('session') or {}).get('outcome'), end_review=review_record(record))
        if last['end_review']:
            self._log({'event': 'end_review', 'run_id': last['run_id'], **last['end_review']})
        self.save(state)
        if (record.get('recovery') or {}).get('status') == 'failed':
            state['status'] = 'needs_attention'
            state['stopped_because'] = {'consolidation_failed': last['run_id'],
                                        'error': record['recovery'].get('error')}
            self.save(state)
            return 'stop'
        if not decision:
            return 'continue'
        outcome = self._follow(state, record)
        if outcome == 'continue':
            state['status'] = 'developing'
            self.save(state)
        return outcome

    def _episode(self, state):
        following = state['next']
        self.reap_orphans()
        manifest = self.snapshot()
        run_id = f"{self.task}_{self.name}_{self._next_number(state):03d}_l{following['layout_id']}"
        if not RUN_ID.fullmatch(run_id):
            raise ValueError(f'run ID {run_id} is not valid; use a shorter campaign name')
        spec = self._spec(run_id, following['layout_id'], following['parent_run'], following['replay_to'])
        self._log({'event': 'episode_start', 'run_id': run_id, 'layout_id': following['layout_id'],
                   'parent_run': following['parent_run'], 'replay_to': following['replay_to'],
                   'snapshot': manifest['id']})
        interrupted = None
        episode = Episode(spec, self.config, client=self.client, knowledge=self.knowledge_for(manifest, writable=True))
        try:
            record = episode.run()
        except Exception as exc:
            record = episode.record or {'run_id': run_id, 'layout_id': following['layout_id'], 'status': 'failed'}
            record.setdefault('error', {'type': type(exc).__name__, 'message': str(exc)[:2000]})
            if record.get('status') not in ('failed', 'interrupted'):
                record['status'] = 'failed'
        except BaseException as exc:  # an operator stop: record the episode, then stop the campaign
            interrupted = exc
            record = episode.record or {'run_id': run_id, 'status': 'interrupted'}
            record.setdefault('layout_id', following['layout_id'])
        summary = {'run_id': run_id, 'layout_id': record['layout_id'], 'status': record['status'],
                   'snapshot': manifest['id'], 'parent_run': following['parent_run'],
                   'replay': {k: (record.get('replay') or {}).get(k) for k in ('replayed', 'planned', 'stopped')},
                   'decision': (record.get('session') or {}).get('decision'),
                   'outcome': (record.get('session') or {}).get('outcome'),
                   'end_review': review_record(record),
                   'external_result': record.get('external_result'), 'error': record.get('error')}
        state['episodes'].append(summary)
        if interrupted is not None:
            if summary['decision'] and record.get('status') == 'completed':
                self._follow(state, record)  # decided before the interrupt: follow the decision
            elif not self.parent_problem(run_id):
                state['next'] = {'layout_id': record['layout_id'], 'parent_run': run_id, 'replay_to': None}
            if state['status'] != 'ended':
                state['status'] = 'interrupted'
        self.save(state)
        if summary['end_review']:
            self._log({'event': 'end_review', 'run_id': run_id, **summary['end_review']})
        self._log({'event': 'episode_end', **summary})
        if interrupted is not None:
            raise interrupted
        return record

    # -------------------------------------------------------- release, eval

    def release(self):
        with self.locked():
            state = self.load()
            session_id, result = self.curate(release=True)
            manifest = self.snapshot(full=True, label='release')
            state['snapshots'].append({'id': manifest['id'], 'label': 'release', 'session': session_id,
                                       'curation_status': result['status'],
                                       'curation_ended_by': (result.get('end') or {}).get('ended_by'),
                                       'invalid_evidence': len(manifest.get('invalid_evidence') or [])})
            state['status'] = 'released'
            self.save(state)
            return manifest

    def evaluate(self, snapshot_id, episodes=None, evaluation_name=None, task=None):
        """Evaluation episodes with a frozen release snapshot; results go to evaluation.json for the developer.

        Without `episodes` this is the official holdout: exactly the registered episodes of the task
        (mibot_rua/holdout.py). Other (seed, layout) pairs run as clearly labelled
        feasibility episodes. Re-running continues an evaluation: completed episodes are kept, the
        others get a new attempt. `task` may name this task's `_random` variant, which is evaluated with
        this task's snapshot and its own instruction, prior and holdout.
        """
        task = task or self.task
        if task not in (self.task, RANDOM_VARIANT.get(self.task)):
            raise ValueError(f'a {self.task} snapshot evaluates {self.task} or its random variant, not {task}')
        with self.locked():
            folder = self.knowledge_dir / 'snapshots' / snapshot_id
            self.release_snapshot(snapshot_id)
            official = episodes is None
            if official:
                entries = registered_holdout(task)
                episodes = [(entry['seed'], entry['layout_id']) for entry in entries]
            kind = 'holdout' if official else 'feas'
            name = evaluation_name or f'{kind}_{task}_{self.name}_{snapshot_id[:8]}'
            if not RUN_ID.fullmatch(name):
                raise ValueError('invalid evaluation name')
            if name.startswith('holdout_') != official:
                raise ValueError('only the official holdout evaluation is named holdout_...')
            folder_out = self.runs_root / name
            path = folder_out / 'evaluation.json'
            previous = read_json(path) or {}
            if previous and ((previous.get('task'), previous.get('snapshot'), previous.get('official', False)) !=
                             (task, snapshot_id, official)):
                raise ValueError(f"{path} belongs to another task, snapshot or kind of evaluation")
            results = previous.get('results') or []
            knowledge = {'root': str(folder), 'writable': False, 'snapshot_id': snapshot_id, 'task': self.task,
                         'text': Knowledge(folder).prompt_text(self.task)}
            folder_out.mkdir(parents=True, exist_ok=True)
            self.reap_orphans(folder_out)
            numbers = episode_numbers(name, results, episodes)
            for seed, layout in episodes:
                index = numbers[(seed, layout)]
                done = [r for r in results if (r['seed'], r['layout_id']) == (seed, layout)]
                if any(r['status'] == 'completed' for r in done):
                    continue
                if self.take_pause_request():
                    self._log({'event': 'evaluation_paused', 'name': name, 'results': len(results)})
                    break
                # The model must not learn the seed and layout of an evaluation episode (RoboDojo seeds its random
                # draws with the layout index), so run IDs and paths only number the episodes; evaluation.json
                # maps them. The evaluation name already holds the task.
                base = f'{name}_e{index}'
                used = [p.name for p in folder_out.glob(base + '*')] if folder_out.is_dir() else []
                attempt = 1 + max([1 if u == base else int(m.group(1)) for u in used
                                   for m in [re.fullmatch(re.escape(base) + r'(?:_a(\d+))?', u)] if m], default=0)
                run_id = base if attempt == 1 else f'{base}_a{attempt}'
                if not RUN_ID.fullmatch(run_id):
                    raise ValueError(f'run ID {run_id} is not valid; use a shorter name')
                spec = {**self.defaults, 'run_id': run_id, 'campaign': name, 'runs_root': str(self.runs_root),
                        'task': task, 'seed': seed, 'layout_id': layout, 'split': 'evaluation', 'snapshot': snapshot_id,
                        'official': official}
                episode = Episode(spec, self.config, client=self.client, knowledge=knowledge)
                interrupted = None
                try:
                    record = episode.run()
                except Exception as exc:
                    record = episode.record or {'run_id': run_id, 'status': 'failed'}
                    record.setdefault('error', {'type': type(exc).__name__, 'message': str(exc)[:2000]})
                except BaseException as exc:
                    interrupted, record = exc, episode.record or {'run_id': run_id, 'status': 'interrupted'}
                results.append({'run_id': run_id, 'seed': seed, 'layout_id': layout, 'attempt': attempt,
                                'status': record.get('status'), 'external_result': record.get('external_result'),
                                'self_assessment': ((record.get('session') or {}).get('outcome') or {}).get(
                                    'self_assessment'), 'error': record.get('error')})
                write_json(path, {'campaign': self.name, 'task': task, 'knowledge_task': self.task,
                                  'snapshot': snapshot_id,
                                  'official': official, 'results': results,
                                  'isolation': landlock.isolation_summary()})
                if interrupted is not None:
                    raise interrupted
                if (record.get('error') or {}).get('reason') == 'quota':
                    break
            return results


def review_record(record):
    """The readiness review of an episode's session for campaign.json and manager.jsonl: when it was shown and what
    the model then decided ('end confirmed', reset_same, switch_layout, or None); the full text stays in run.json."""
    review = (record.get('session') or {}).get('end_review')
    if not review:
        return None
    return {'shown_at_call': review.get('shown_at_call'), 'time': review.get('time'), 'outcome': review.get('outcome')}


def episode_numbers(name, results, episodes):
    """{(seed, layout): n} for the run IDs `<name>_e<n>` of an evaluation's episodes. An episode keeps the number its
    earlier attempts used; a new one takes its position in `episodes` unless an earlier result of another episode
    has that number (an evaluation continued after its episode list changed), else the next free number. A folder left without a result (a
    hard kill) does not take its number from the episode at that position, whose next run counts it as an attempt."""
    numbers, pattern = {}, re.compile(re.escape(name) + r'_e(\d+)(?:_a\d+)?')
    for result in results:
        match = pattern.fullmatch(str(result.get('run_id') or ''))
        if match:
            numbers.setdefault((result.get('seed'), result.get('layout_id')), int(match.group(1)))
    used = set(numbers.values())
    for position, (seed, layout) in enumerate(episodes, 1):
        if (seed, layout) in numbers:
            continue
        number = position if position not in used else max(used) + 1
        numbers[(seed, layout)] = number
        used.add(number)
    return numbers


def lock_held(folder):
    """Whether a manager holds the campaign lock in `folder`."""
    with (Path(folder) / 'manager.lock').open('a') as handle:
        try:
            fcntl.flock(handle, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            return True
        fcntl.flock(handle, fcntl.LOCK_UN)
        return False


def request_pause(runs_root, name):
    """Ask the running manager to pause before its next episode (development or evaluation)."""
    folder = Path(runs_root) / name
    if not folder.is_dir() or not lock_held(folder):
        return {'campaign': name, 'pause_requested': False, 'reason': 'no manager holds the campaign lock'}
    (folder / PAUSE_FILE).write_text(now() + '\n')
    return {'campaign': name, 'pause_requested': True,
            'note': 'the manager pauses before starting its next episode; the running one finishes normally'}


def stop(runs_root, name, wait_s=300):
    """Stop the manager of one campaign by its recorded PID, after checking the lock is held.

    SIGTERM becomes KeyboardInterrupt in the manager, which saves checkpoints and stops the simulator.
    """
    folder = Path(runs_root) / name
    info = json.loads((folder / 'manager.pid.json').read_text())

    def held():
        return lock_held(folder)

    if not held():
        return {'campaign': name, 'stopped': False, 'reason': 'no manager holds the campaign lock'}
    if info.get('campaign') != name:
        raise ValueError('manager.pid.json names another campaign')
    os.kill(info['pid'], signal.SIGTERM)
    deadline = time.monotonic() + wait_s
    while time.monotonic() < deadline:
        if not held():
            return {'campaign': name, 'stopped': True, 'pid': info['pid']}
        time.sleep(1)
    return {'campaign': name, 'stopped': False, 'pid': info['pid'],
            'reason': f'still cleaning up after {wait_s}s (stopping the simulator and saving can take minutes); '
                      'do not kill -9 it'}
