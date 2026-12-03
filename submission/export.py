"""Build the Mibot-RUA XPolicyLab policy folder and knowledge archives from this repository.

  python -m submission.export knowledge --ckpt NAME --out DIR TASK=SNAPSHOT_DIR [...] [general=SNAPSHOT_DIR]
                                                     one archive per task's release snapshot:
                                                     DIR/knowledge/NAME/<task>.tar.gz, and the general
                                                     knowledge as general.tar.gz
  python -m submission.export policy --out XPolicyLab/policy/Mibot_RUA [--knowledge PINS.json] [--tag TAG]
                                                     the XPolicyLab adapter (submission/Mibot_RUA/), the evaluation
                                                     runtime of this checkout's commit in its runtime/ folder (with
                                                     runtime/EXPORT.json, every file's sha256), and release.json,
                                                     which records the knowledge archives and the GitHub release tag
                                                     they are downloaded from

Upload the `.tar.gz` files written under `DIR/knowledge/NAME/` as assets of a GitHub release on RELEASE['repo']
(uploading is a separate step). Knowledge archives are deterministic: the same files give the same bytes (sorted
members, fixed times and owners, gzip mtime 0). The runtime holds the complete modules an evaluation episode
imports, and no development-only module (curation, video analysis, replay, pipeline or holdout code); development
branches inside the shared modules do not run in an evaluation. It is exported from committed files only
(--allow-dirty records the working tree as <commit>+dirty, for tests).
"""
from __future__ import annotations

import argparse
import gzip
import hashlib
import io
import json
from pathlib import Path
import re
import shutil
import subprocess
import sys
import tarfile

HARNESS_ROOT = Path(__file__).resolve().parents[1]
TEMPLATE = Path(__file__).resolve().parent / 'Mibot_RUA'
RELEASE = {'repo': 'ffanyt/Mibot-RUA-Preview', 'tag': None}
RELEASE_TAG = re.compile(r'[A-Za-z0-9][A-Za-z0-9._-]{0,127}')
RUNTIME_FILES = (
    'requirements.txt',
    'mibot_rua/__init__.py', 'mibot_rua/episode.py', 'mibot_rua/submission.py', 'mibot_rua/simwatch.py', 'mibot_rua/freeze.py', 'mibot_rua/tasks.py',
    'mibot_rua/runtime/__init__.py', 'mibot_rua/runtime/client.py', 'mibot_rua/runtime/context.py', 'mibot_rua/runtime/guard.py',
    'mibot_rua/runtime/landlock.py', 'mibot_rua/runtime/loop.py', 'mibot_rua/runtime/sdk.py', 'mibot_rua/runtime/steps.py',
    'mibot_rua/runtime/tools.py', 'mibot_rua/runtime/view.py', 'mibot_rua/runtime/worker.py',
    'mibot_rua/knowledge/__init__.py', 'mibot_rua/knowledge/store.py', 'mibot_rua/knowledge/task_tools.py',
    'mibot_rua/prompts/actor.md', 'mibot_rua/prompts/evaluation.md', 'mibot_rua/prompts/rules.md', 'mibot_rua/prompts/compaction.md',
    'mibot_rua/prompts/priors.json', 'mibot_rua/guides/ROBOT.md',
    'robot_service/robodojo_adapter.py', 'robot_service/robot_sdk.py', 'robot_service/rpc_server.py',
    'robot_service/evidence.py', 'robot_service/geometry.py', 'robot_service/motion_timing.py',
    'robot_service/motion_evidence.py', 'robot_service/observation_capture.py', 'robot_service/episode_budget.py',
)
# Never in a runtime export (checked, in case the list above grows carelessly).
EXCLUDED = ('manager.py', 'holdout', 'replay.py', 'probe.py', 'history.py', 'sessions.py', 'pipeline.py',
            '__main__.py', 'tests/', 'development.md', 'consolidation.md', 'curation.md', 'release.md',
            'video.md', 'end_review.md', 'knowledge/general.py', 'general_campaign', 'general_extraction',
            'general_curation', 'general_review')
POLICY_FILES = ('README.md', '__init__.py', 'deploy.yml', 'deploy.py', 'model.py', 'eval.sh',
                'setup_eval_policy_server.sh', 'setup_eval_env_client.sh', 'install.sh', 'download_checkpoint.sh',
                'artifacts.py')
EXECUTABLE = ('.sh',)


def sha256_bytes(data):
    return hashlib.sha256(data).hexdigest()


def deterministic_targz(entries):
    """bytes of a tar.gz holding `entries` ({relative path: bytes}), identical for identical input."""
    raw = io.BytesIO()
    with tarfile.open(fileobj=raw, mode='w', format=tarfile.PAX_FORMAT) as bundle:
        directories = sorted({str(parent) for name in entries for parent in Path(name).parents if str(parent) != '.'})
        for name in directories:
            info = tarfile.TarInfo(name)
            info.type, info.mode, info.mtime = tarfile.DIRTYPE, 0o755, 0
            bundle.addfile(info)
        for name in sorted(entries):
            info = tarfile.TarInfo(name)
            info.size, info.mode, info.mtime = len(entries[name]), 0o644, 0
            bundle.addfile(info, io.BytesIO(entries[name]))
    packed = io.BytesIO()
    with gzip.GzipFile(fileobj=packed, mode='wb', mtime=0, compresslevel=9) as stream:
        stream.write(raw.getvalue())
    return packed.getvalue()


def git(*args, root=HARNESS_ROOT):
    result = subprocess.run(['git', *args], cwd=root, capture_output=True, text=True)
    return result.stdout.strip() if result.returncode == 0 else None


def runtime_entries(root=HARNESS_ROOT, allow_dirty=False, commit=None):
    """({path: bytes}, commit) of the runtime files: from the commit (git show) in a clean checkout; from the
    working tree with allow_dirty (commit recorded as <commit>+dirty) or outside Git (`commit` names it)."""
    for name in RUNTIME_FILES:
        if any(part in name for part in EXCLUDED):
            raise ValueError(f'{name} may not be in a runtime export')
    head = git('rev-parse', 'HEAD', root=root)
    if head is not None:
        dirty = git('status', '--porcelain', '--', *RUNTIME_FILES, root=root)
        if dirty and not allow_dirty:
            raise ValueError('runtime files differ from the commit; commit them first:\n' + dirty)
        if not dirty:
            entries = {}
            for name in RUNTIME_FILES:
                blob = subprocess.run(['git', 'show', f'HEAD:{name}'], cwd=root, capture_output=True, check=True)
                entries[name] = blob.stdout
            return entries, head
        commit = head + '+dirty'
    elif not commit:
        raise ValueError('outside a Git checkout, name the source with --commit')
    return {name: (Path(root) / name).read_bytes() for name in RUNTIME_FILES}, commit


def write_runtime(folder, root=HARNESS_ROOT, allow_dirty=False, commit=None):
    """The runtime files and runtime/EXPORT.json into `folder` (replaced as a whole); returns its record."""
    entries, commit = runtime_entries(root, allow_dirty, commit)
    export = {'schema': 'mibot_rua_runtime/1', 'source': 'Mibot-RUA', 'commit': commit,
              'files': {name: sha256_bytes(data) for name, data in sorted(entries.items())}}
    folder = Path(folder)
    if folder.exists():
        shutil.rmtree(folder)
    for name, data in entries.items():
        (folder / name).parent.mkdir(parents=True, exist_ok=True)
        (folder / name).write_bytes(data)
    (folder / 'EXPORT.json').write_text(json.dumps(export, indent=1, sort_keys=True) + '\n')
    return {'commit': commit, 'files': len(export['files']),
            'source_bytes': sum(len(data) for data in entries.values()),
            'source_lines': sum(data.count(b'\n') for data in entries.values())}


def pack_snapshot(snapshot_dir, task, ckpt, out_dir):
    """One task's release snapshot (knowledge/snapshots/<id>/, verified first) as a release archive; returns its
    pin ({archive, snapshot_id}). Hard links between snapshots become plain files. The developer section
    "Authorized priors" of every task brief in it must be that task's prior in mibot_rua/prompts/priors.json."""
    sys.path.insert(0, str(HARNESS_ROOT))
    from mibot_rua.knowledge.store import parse_brief, verify_snapshot
    from mibot_rua.runtime.context import load_priors
    snapshot_dir = Path(snapshot_dir)
    manifest = verify_snapshot(snapshot_dir)
    if not manifest.get('full') or 'excluded_skills' not in manifest or 'excluded_experiences' not in manifest:
        raise ValueError(f'{snapshot_dir} is not a full release snapshot with admission applied')
    priors = load_priors()
    for brief in sorted((snapshot_dir / 'task_briefs').glob('*.md')):
        stated = parse_brief(brief.read_text(encoding='utf-8')).get('Authorized priors', '')
        if stated != (priors.get(brief.stem) or '').strip():
            raise ValueError(f'{snapshot_dir}: the brief of {brief.stem} states a prior other than its task prior '
                             '(mibot_rua/prompts/priors.json)')
    entries = {str(path.relative_to(snapshot_dir)): path.read_bytes()
               for path in sorted(snapshot_dir.rglob('*')) if path.is_file()}
    unlisted = sorted(set(entries) - set(manifest['files']) - {'manifest.json'})
    if unlisted:
        raise ValueError(f'{snapshot_dir} holds files outside its manifest: ' + ', '.join(unlisted[:5]))
    data = deterministic_targz(entries)
    relative = f'knowledge/{ckpt}/{task}.tar.gz'
    path = Path(out_dir) / relative
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(data)
    return {'archive': relative, 'snapshot_id': manifest['id']}


def check_knowledge(knowledge, complete=False):
    """Knowledge pins: a task evaluated unseen has no snapshot of its own, and the general snapshot is read by
    exactly the unseen tasks. complete (a release): with general knowledge, the pinned tasks and its readers make up
    every standard task."""
    sys.path.insert(0, str(HARNESS_ROOT))
    from mibot_rua.knowledge.general import UNSEEN_TASKS
    from mibot_rua.tasks import STANDARD_VARIANT, TASKS
    tasks, general = set((knowledge or {}).get('tasks') or {}), (knowledge or {}).get('general')
    own_unseen = sorted(tasks & set(UNSEEN_TASKS))
    if own_unseen:
        raise ValueError('tasks evaluated unseen get no snapshot of their own: ' + ', '.join(own_unseen))
    if general is not None:
        readers = set(general.get('tasks') or ())
        if readers != set(UNSEEN_TASKS) or own_unseen:
            raise ValueError('the general snapshot is read by exactly the tasks evaluated unseen')
        missing = sorted(set(TASKS) - set(STANDARD_VARIANT) - tasks - readers)
        if missing and complete:
            raise ValueError('no knowledge for ' + ', '.join(missing))


def check_general(folder):
    """A general snapshot holds general skills and general tools only."""
    sys.path.insert(0, str(HARNESS_ROOT))
    from mibot_rua.knowledge.general import audit_general
    problems = audit_general(folder)
    if problems:
        raise ValueError(f'{folder} is not general knowledge only:\n' + '\n'.join(problems))


def write_policy(out, knowledge=None, tag=None, root=HARNESS_ROOT, allow_dirty=False, commit=None):
    """The adapter files, the runtime (runtime/) and release.json into `out` (an XPolicyLab policy directory).
    `tag` is the GitHub release tag of RELEASE['repo'] that holds the knowledge archives (e.g. 'knowledge-eval').
    The knowledge pins of an existing release.json are kept when not given, and its tag only while the knowledge
    pins are unchanged (other archives need the release tag that holds them). Other files already in `out` are left
    as they are; runtime/ is replaced as a whole."""
    out = Path(out)
    if tag is not None and (not isinstance(tag, str) or '..' in tag or not RELEASE_TAG.fullmatch(tag)):
        raise ValueError(f'--tag must be a valid GitHub release tag of {RELEASE["repo"]}, not {tag!r}')
    out.mkdir(parents=True, exist_ok=True)
    try:
        previous = json.loads((out / 'release.json').read_text())
    except (OSError, ValueError):
        previous = {}
    for name in POLICY_FILES:
        shutil.copyfile(TEMPLATE / name, out / name)
        (out / name).chmod(0o755 if name.endswith(EXECUTABLE) else 0o644)
    runtime = write_runtime(out / 'runtime', root, allow_dirty, commit)
    if knowledge is None:
        knowledge = previous.get('knowledge')
    knowledge = knowledge or {'ckpt_name': None, 'tasks': {}}
    check_knowledge(knowledge, complete=True)
    if tag is None and previous.get('knowledge') == knowledge:
        tag = (previous.get('release') or {}).get('tag')
    release = {'schema': 'mibot_rua_release/2', 'release': {**RELEASE, 'tag': tag},
               'runtime': {'commit': runtime['commit'], 'files': runtime['files']}, 'knowledge': knowledge}
    (out / 'release.json').write_text(json.dumps(release, indent=2, sort_keys=True) + '\n')
    return release


def main(argv=None):
    parser = argparse.ArgumentParser(prog='python -m submission.export', description=__doc__.split('\n\n')[0])
    sub = parser.add_subparsers(dest='command', required=True)
    knowledge = sub.add_parser('knowledge')
    knowledge.add_argument('--ckpt', required=True)
    knowledge.add_argument('--out', required=True)
    knowledge.add_argument('--pins', help='write {ckpt_name, tasks} here (for policy --knowledge)')
    knowledge.add_argument('snapshots', nargs='+', help='TASK=SNAPSHOT_DIR, and general=SNAPSHOT_DIR')
    policy = sub.add_parser('policy')
    policy.add_argument('--out', required=True)
    policy.add_argument('--knowledge', help='knowledge pins written by `knowledge --pins`')
    policy.add_argument('--tag', help='the GitHub release tag that holds the uploaded knowledge archives')
    policy.add_argument('--allow-dirty', action='store_true')
    policy.add_argument('--commit', help='the source commit, outside a Git checkout')
    args = parser.parse_args(argv)
    if args.command == 'knowledge':
        items = dict(item.partition('=')[::2] for item in args.snapshots)
        general = items.pop('general', None)
        sys.path.insert(0, str(HARNESS_ROOT))
        from mibot_rua.knowledge.general import UNSEEN_TASKS
        planned = {'tasks': dict.fromkeys(items),
                   'general': {'tasks': sorted(UNSEEN_TASKS)} if general is not None else None}
        check_knowledge({key: value for key, value in planned.items() if value is not None})
        if general is not None:
            check_general(general)
        tasks = {task: pack_snapshot(folder, task, args.ckpt, args.out) for task, folder in items.items()}
        result = {'ckpt_name': args.ckpt, 'tasks': tasks}
        if general is not None:
            result['general'] = {**pack_snapshot(general, 'general', args.ckpt, args.out),
                                 'tasks': sorted(UNSEEN_TASKS)}
        if args.pins:
            Path(args.pins).write_text(json.dumps(result, indent=2, sort_keys=True) + '\n')
    else:
        knowledge = json.loads(Path(args.knowledge).read_text()) if args.knowledge else None
        result = write_policy(args.out, knowledge, args.tag, allow_dirty=args.allow_dirty, commit=args.commit)
    print(json.dumps(result, indent=2))
    return 0


if __name__ == '__main__':
    sys.exit(main())
