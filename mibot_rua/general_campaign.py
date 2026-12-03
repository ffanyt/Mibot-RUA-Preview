"""Cross-task curation: general knowledge for the tasks a release evaluates without practice. Development only.

  python -m mibot_rua.general_campaign sources  --name G --release RELEASE.json --knowledge-root DIR
  python -m mibot_rua.general_campaign extract  --name G --key-alias A [--tasks a,b] [--parallel 6] [--max-calls 80]
  python -m mibot_rua.general_campaign curate   --name G --key-alias A [--groups manipulation,perception,recovery,strategy]
                                         [--max-calls 200]
  python -m mibot_rua.general_campaign review   --name G --key-alias A [--max-calls 150]
  python -m mibot_rua.general_campaign snapshot --name G
  python -m mibot_rua.general_campaign status   --name G

`sources` builds the read-only source view from the release snapshots that release.json pins (DIR holds one
snapshot folder per task, as download_checkpoint.sh installs them); the tasks evaluated unseen are never sources.
`extract` runs one extraction session per source task (in parallel) and collects its checked candidates;
`curate` runs one general curation session per skill-type group, one after another; `review` runs the review of
the whole library; `snapshot` freezes it as a full release snapshot, counting only evidence still found in the
sources, and refuses it if it holds anything but general skills. The campaign lives in <runs-root>/<name>/.

Model commands accept --dry-run (settings and plan only, no network call); without it, they make paid model
calls.
"""
from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor, as_completed
import contextlib
from datetime import datetime, timezone
import fcntl
import json
from pathlib import Path
import sys

from mibot_rua.runtime.client import HARNESS_ROOT

SKILL_GROUPS = ('manipulation', 'perception', 'recovery', 'strategy')
# A session that reaches its call cap keeps what it wrote (candidates proposed, skills written) and counts as done:
# repeating it would cost as much again; the review of the whole library follows.
DONE = ('completed', 'call_limit')


def run_session(session):
    """session.run() as a result dict; a call-cap stop is a result, any other stop is an error."""
    from mibot_rua.runtime.loop import NeedsAttention
    try:
        return session.run()
    except NeedsAttention as exc:
        if exc.reason != 'call_limit':
            raise
        return {'status': 'call_limit', 'end': {'ended_by': 'call_limit'}}


def now():
    return datetime.now(timezone.utc).isoformat(timespec='seconds')


class GeneralCampaign:
    def __init__(self, runs_root, name, config=None):
        self.dir = Path(runs_root) / name
        self.name, self.config = name, config
        self.sources_dir = self.dir / 'sources'
        self.knowledge_dir = self.dir / 'knowledge'
        self.candidates_dir = self.dir / 'candidates'
        self.log_path = self.dir / 'manager.jsonl'

    # ------------------------------------------------------------ bookkeeping

    @contextlib.contextmanager
    def locked(self):
        self.dir.mkdir(parents=True, exist_ok=True)
        with (self.dir / 'campaign.lock').open('a') as lock:
            try:
                fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
            except BlockingIOError:
                raise RuntimeError(f'another manager is running {self.name}') from None
            yield

    def log(self, record):
        with self.log_path.open('a', encoding='utf-8') as stream:
            stream.write(json.dumps({'time': now(), **record}, ensure_ascii=False, default=str) + '\n')

    def events(self, kind=None):
        from mibot_rua.knowledge.store import read_experiences
        return [row for row in read_experiences(self.log_path) if kind is None or row.get('event') == kind]

    def library(self, tasks=None):
        from mibot_rua.knowledge.general import SourceLibrary
        if not (self.sources_dir / 'sources.json').is_file():
            raise ValueError(f'{self.name} has no source view yet: run `sources` first')
        return SourceLibrary(self.sources_dir, tasks)

    # ------------------------------------------------------------ steps

    def build_sources(self, release_path, knowledge_root):
        """The source view from the snapshots release.json pins (unseen tasks left out)."""
        from mibot_rua.knowledge.general import UNSEEN_TASKS, build_sources
        from mibot_rua.knowledge.store import sha256_file
        release_path, knowledge_root = Path(release_path), Path(knowledge_root)
        pins = (json.loads(release_path.read_text()).get('knowledge') or {}).get('tasks') or {}
        tasks = sorted(task for task in pins if task not in UNSEEN_TASKS)
        with self.locked():
            record = build_sources({task: knowledge_root / task for task in tasks}, self.sources_dir, pins)
            self.knowledge_dir.mkdir(parents=True, exist_ok=True)
            self.candidates_dir.mkdir(parents=True, exist_ok=True)
            campaign = {'schema': 'mibot_rua_general_campaign/1', 'name': self.name, 'created': now(),
                        'release': str(release_path.resolve()), 'release_sha256': sha256_file(release_path),
                        'knowledge_root': str(knowledge_root.resolve()), 'sources': tasks,
                        'left_out': sorted(set(pins) & set(UNSEEN_TASKS))}
            (self.dir / 'campaign.json').write_text(json.dumps(campaign, indent=1))
            self.log({'event': 'sources', 'tasks': tasks, 'left_out': campaign['left_out']})
        return {'sources': len(record['tasks']), 'left_out': campaign['left_out'], 'view': str(self.sources_dir)}

    def extracted(self):
        """{task: last completed extraction event}."""
        return {row['task']: row for row in self.events('extraction') if row.get('status') in DONE}

    def extract(self, tasks=None, parallel=6, max_calls=80, client=None):
        from mibot_rua.knowledge.sessions import SourceExtraction
        library = self.library()
        tasks = list(tasks or library.tasks)
        unknown = sorted(set(tasks) - set(library.tasks))
        if unknown:
            raise ValueError('not sources of this campaign: ' + ', '.join(unknown))
        with self.locked():
            done = self.extracted()
            todo = [task for task in tasks if task not in done]

            def one(task):
                session = SourceExtraction(self.dir, task, self.config, self.sources_dir, max_model_calls=max_calls,
                                           client=client)
                try:
                    result = run_session(session)
                except Exception as exc:  # one source failing does not stop the others
                    return task, session, {'status': 'failed', 'error': f'{type(exc).__name__}: {exc}'[:500]}
                return task, session, result

            summary, recorded = {}, set()
            pool = ThreadPoolExecutor(max_workers=max(1, int(parallel)))
            futures = [pool.submit(one, task) for task in todo]
            try:
                for future in as_completed(futures):  # each session is recorded as soon as it ends
                    task, session, result = future.result()
                    summary[task] = self._record_extraction(task, session, result)
                    recorded.add(future)
            except BaseException:
                # Sessions not started yet never start; running ones finish (at their call cap at most) and are
                # recorded below, so their work is kept.
                for future in futures:
                    future.cancel()
                raise
            finally:
                pool.shutdown(wait=True, cancel_futures=True)
                for future in futures:
                    if future not in recorded and future.done() and not future.cancelled():
                        task, session, result = future.result()
                        summary[task] = self._record_extraction(task, session, result)
        return {'ran': summary, 'already_done': sorted(set(tasks) & set(done))}

    def _record_extraction(self, task, session, result):
        from mibot_rua.knowledge.general import collect_candidates
        rows, refused = [], []
        if result.get('status') in DONE:
            try:
                rows, refused = collect_candidates(self.library([task]), task, session.workspace)
                path = self.candidates_dir / f'{task}.jsonl'
                path.write_text(''.join(json.dumps(row, ensure_ascii=False) + '\n' for row in rows),
                                encoding='utf-8')
            except Exception as exc:
                result = {'status': 'failed', 'error': f'collecting candidates: {type(exc).__name__}: {exc}'[:500]}
        self.log({'event': 'extraction', 'task': task, 'session': session.session_id,
                  'status': result.get('status'), 'ended_by': (result.get('end') or {}).get('ended_by'),
                  'error': result.get('error'), 'candidates': len(rows), 'refused': refused})
        return {'status': result.get('status'), 'candidates': len(rows), 'refused': len(refused)}

    def collected(self, allow_missing=False):
        """candidates/all.jsonl: every source task's candidates with ids. It is rewritten until the first curation
        session starts, then kept, so every curation session sees the same candidates."""
        path = self.candidates_dir / 'all.jsonl'
        if path.is_file() and any(row.get('status') in DONE for kind in ('curation', 'review')
                                  for row in self.events(kind)):
            return path  # a curation session has worked with these candidates
        library = self.library()
        missing = [task for task in library.tasks if not (self.candidates_dir / f'{task}.jsonl').is_file()]
        if missing and not allow_missing:
            raise ValueError('no extraction yet for ' + ', '.join(missing) + ' (or pass --allow-missing)')
        rows = []
        for task in library.tasks:
            source = self.candidates_dir / f'{task}.jsonl'
            if source.is_file():
                for number, line in enumerate(line for line in source.read_text().split('\n') if line.strip()):
                    rows.append({'id': f'{task}#{number + 1}', **json.loads(line)})
        staging = path.with_name('.all.jsonl.tmp')
        staging.write_text(''.join(json.dumps(row, ensure_ascii=False) + '\n' for row in rows), encoding='utf-8')
        staging.chmod(0o444)
        staging.replace(path)
        self.log({'event': 'candidates', 'count': len(rows), 'missing': missing})
        return path

    def curate(self, groups=SKILL_GROUPS, release=False, max_calls=200, allow_missing=False, client=None):
        from mibot_rua.knowledge.sessions import GeneralCuration
        unknown = sorted(set(groups or ()) - set(SKILL_GROUPS))
        if unknown:
            raise ValueError('groups are skill types: ' + ', '.join(SKILL_GROUPS))
        with self.locked():
            candidates = self.collected(allow_missing)
            results = {}
            done = {row['group'] for row in self.events('curation') if row.get('status') in DONE}
            for types in ([None] if release else [(group,) for group in groups]):
                if not release and types[0] in done:
                    results[types[0]] = 'already done'
                    continue
                self.log({'event': 'curation_start' if not release else 'review_start',
                          'group': 'review' if release else types[0]})
                session = GeneralCuration(self.dir, self.config, self.sources_dir, candidates, types=types,
                                          release=release, max_model_calls=max_calls, client=client)
                label = 'review' if release else types[0]
                try:
                    result = run_session(session)  # any stop other than the call cap raises: nothing later runs
                except BaseException as exc:
                    self.log({'event': 'review' if release else 'curation', 'group': label,
                              'session': session.session_id, 'status': 'failed',
                              'error': f'{type(exc).__name__}: {exc}'[:500]})
                    raise
                self.log({'event': 'review' if release else 'curation', 'group': label,
                          'session': session.session_id, 'status': result.get('status'),
                          'ended_by': (result.get('end') or {}).get('ended_by'),
                          'changes': (result.get('stats') or {}).get('knowledge_changes')})
                results[label] = result.get('status')
        return results

    def snapshot(self, accept=None):
        """The general knowledge frozen as a full release snapshot. Refused if any session saw or wrote an unseen
        task's name or instruction (unless `accept` gives the reason a reviewer accepts these hits, which is logged),
        if a session the campaign recorded is missing, if a general tool's evidence is for other code, or if the
        snapshot holds more than general skills and tools."""
        from mibot_rua.knowledge.general import GeneralKnowledge, audit_general, audit_sessions, source_checker
        from mibot_rua.knowledge.store import GENERAL_TOOLS
        library = self.library()
        with self.locked():
            sessions = sorted({row['session'] for row in self.events() if row.get('session')})
            missing = [name for name in sessions if not (self.knowledge_dir / 'sessions' / name).is_dir()]
            if missing:
                self.log({'event': 'snapshot_refused', 'missing_sessions': missing})
                raise ValueError('recorded sessions are missing, so they cannot be audited: ' + ', '.join(missing))
            hits = audit_sessions(self.knowledge_dir / 'sessions', self.candidates_dir, self.dir / 'extraction_root')
            found = {'hits': len(hits)}
            if hits:  # every hit, for the reviewer (outside every folder a session can read)
                audits = self.dir / 'audits'
                audits.mkdir(exist_ok=True)
                audit_file = audits / f"snapshot_{now().replace(':', '')}.json"
                audit_file.write_text(json.dumps({'unseen_text': hits}, indent=1, ensure_ascii=False) + '\n')
                found['audit_file'] = str(audit_file)
            if hits and not accept:
                self.log({'event': 'snapshot_refused', **found})
                raise ValueError('sessions saw or wrote text of tasks evaluated unseen; not frozen. Review every hit in '
                                 f"{found['audit_file']}; snapshot --accept REASON freezes anyway and logs it. "
                                 'First hits:\n' + '\n'.join(f'{path}: {marker}' for path, marker in hits[:20]))
            if hits:
                self.log({'event': 'audit_accepted', 'reason': accept, **found})
            store = GeneralKnowledge(self.knowledge_dir)
            for meta in store.tools_for(GENERAL_TOOLS, include_retired=True):
                other = [entry for entry in meta['evidence']
                         if (entry.get('source') or {}).get('code_sha256') != meta['sha256']]
                if other:
                    raise ValueError(f"general tool {meta['name']}: {len(other)} evidence entries are for other code")
            store = GeneralKnowledge(self.knowledge_dir, {'run_id': 'general_snapshot', 'session': 'snapshot'},
                                     library)
            manifest = store.snapshot(run_checker=source_checker(library), full=True, label='general',
                                      run_kinds=library.run_kinds())
            folder = self.knowledge_dir / 'snapshots' / manifest['id']
            problems = audit_general(folder)
            frozen = GeneralKnowledge(folder)
            index = '\n'.join(frozen.index_lines(None))
            record = {'event': 'snapshot', 'snapshot': manifest['id'], 'skills': len(frozen.skill_names()),
                      'tools': [meta['name'] for meta in frozen.tools_for(GENERAL_TOOLS)],
                      'session_audit': 'accepted' if hits else 'passed', **found,
                      'excluded_skills': manifest['excluded_skills'], 'invalid_evidence': len(manifest['invalid_evidence']),
                      'index_chars': len(index), 'tool_index_chars': len('\n'.join(frozen.tool_lines(GENERAL_TOOLS))),
                      'problems': problems}
            self.log(record)
        if problems:
            raise ValueError(f"snapshot {manifest['id']} holds more than general skills:\n" + '\n'.join(problems))
        return {**record, 'folder': str(folder)}

    def status(self):
        rows = self.events()
        library_tasks = self.library().tasks if (self.sources_dir / 'sources.json').is_file() else []
        done = self.extracted()
        return {'sources': len(library_tasks), 'extracted': len(done),
                'not_extracted': sorted(set(library_tasks) - set(done)),
                'candidates': sum(row.get('candidates', 0) for row in done.values()),
                'curation': [{k: row.get(k) for k in ('group', 'status', 'session')}
                             for row in rows if row.get('event') in ('curation', 'review')],
                'snapshots': [{k: row.get(k) for k in ('snapshot', 'skills', 'index_chars', 'tool_index_chars',
                                                       'session_audit', 'audit_file', 'problems')}
                              for row in rows if row.get('event') == 'snapshot']}


def parser():
    p = argparse.ArgumentParser(prog='python -m mibot_rua.general_campaign', description=__doc__.split('\n\n')[0])
    sub = p.add_subparsers(dest='command', required=True)

    def command(name, help_text, model=False):
        c = sub.add_parser(name, help=help_text)
        c.add_argument('--name', required=True)
        c.add_argument('--runs-root', default=str(HARNESS_ROOT / 'runs'))
        if model:
            c.add_argument('--key-alias', help='credential alias under ~/.config/robodojo/credentials')
            c.add_argument('--credentials-dir')
            c.add_argument('--config', help='public settings JSON; defaults to the alias file')
            c.add_argument('--model')
            c.add_argument('--reasoning-effort', choices=['low', 'medium', 'high', 'xhigh', 'max'])
            c.add_argument('--dry-run', action='store_true')
            c.add_argument('--max-calls', type=int)
        return c

    sources = command('sources', 'build the read-only source view from release snapshots')
    sources.add_argument('--release', required=True, help='release.json whose knowledge pins name the sources')
    sources.add_argument('--knowledge-root', required=True, help='folder holding one snapshot folder per task')
    extract = command('extract', 'one extraction session per source task', model=True)
    extract.add_argument('--tasks', help='comma-separated source tasks (default: all not yet extracted)')
    extract.add_argument('--parallel', type=int, default=6)
    curate = command('curate', 'general curation sessions, one per skill-type group', model=True)
    curate.add_argument('--groups', default=','.join(SKILL_GROUPS))
    curate.add_argument('--allow-missing', action='store_true', help='curate although some sources were not extracted')
    command('review', 'review the whole general library', model=True)
    snapshot = command('snapshot', 'freeze the general knowledge as a release snapshot')
    snapshot.add_argument('--accept', help='freeze although the audit found text of unseen tasks in the sessions: '
                          'the reason, after reviewing every hit in the audit file the result names')
    command('status', 'what has been done')
    return p


DEFAULT_CALLS = {'extract': 80, 'curate': 200, 'review': 150}


def main(argv=None):
    args = parser().parse_args(argv)
    campaign = GeneralCampaign(args.runs_root, args.name)
    if args.command == 'sources':
        result = campaign.build_sources(args.release, args.knowledge_root)
    elif args.command == 'snapshot':
        result = campaign.snapshot(args.accept)
    elif args.command == 'status':
        result = campaign.status()
    else:
        from mibot_rua.run import model_config
        from mibot_rua.runtime.client import bypass_proxy, config_hash, endpoint, public_config
        config, config_path = model_config(args, require_key=not args.dry_run)
        calls = args.max_calls if args.max_calls is not None else DEFAULT_CALLS[args.command]
        plan = {'command': args.command, 'name': args.name, 'endpoint': endpoint(config), 'model': config['model'],
                'reasoning_effort': config['reasoning_effort'], 'config_path': str(config_path),
                'config_hash': config_hash(config), 'public_config': public_config(config), 'max_calls': calls,
                'network_called': False}
        if args.command == 'extract':
            done = campaign.extracted()
            tasks = args.tasks.split(',') if args.tasks else campaign.library().tasks
            plan.update(tasks=[task for task in tasks if task not in done], parallel=args.parallel)
        elif args.command == 'curate':
            plan.update(groups=args.groups.split(','))
        if args.dry_run:
            print(json.dumps(plan, indent=2))
            return 0
        bypass_proxy(config)
        campaign.config = config
        if args.command == 'extract':
            result = campaign.extract(plan['tasks'], args.parallel, calls)
        elif args.command == 'curate':
            result = campaign.curate(plan['groups'], max_calls=calls, allow_missing=args.allow_missing)
        else:
            result = campaign.curate(release=True, max_calls=calls, allow_missing=True)
        if args.command in ('curate', 'review') and any(status not in DONE + ('already done',)
                                                        for status in result.values()):
            print(json.dumps(result, indent=2, default=str))
            return 1
    print(json.dumps(result, indent=2, default=str))
    return 0


if __name__ == '__main__':
    sys.exit(main())
