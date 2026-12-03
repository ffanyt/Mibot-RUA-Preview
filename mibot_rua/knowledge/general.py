"""General knowledge: skills curated across practised tasks, for tasks that were never practised.
Development only: never part of a runtime export.

The sources are frozen release snapshots of practised tasks. `build_sources` copies, by code and without
rewording, what the model wrote about each of them into a read-only source view: skills, tools, experiences
and the learned sections of the task brief. The developer-written sections (instruction, authorized priors), the
demo-video analysis and the generated index are left out, and a task that is to stay unseen (the official
Open dimension) is refused as a source.

Sessions read the view through `SourceLibrary`. An extraction session reads one source task and proposes
candidates; a general curation session writes general skills (tasks: []) into a new knowledge directory
(`GeneralKnowledge`). A general skill has no recordings of its own: its evidence is inherited, entry by entry,
from the valid evidence of the source skills or tools it was curated from, and a snapshot counts an
inherited entry only while it is still found in that source (`source_checker`).
"""
from __future__ import annotations

from datetime import datetime, timezone
import gzip
import json
from pathlib import Path
import re
import shutil
import uuid

from mibot_rua.knowledge.store import (GENERAL_TOOLS, SKILL_NAME, SKILL_TYPES, WHEN_LIMIT, Knowledge, KnowledgeError,
                                Results, _text, _write_readonly, check_body, load_skill, normalize_newlines,
                                parse_brief, parse_frontmatter, parse_tasks, read_experiences, render_skill,
                                render_tool, sha256_file, verify_snapshot)
from mibot_rua.knowledge.task_tools import is_tool_name
from mibot_rua.tasks import OFFICIAL_DIMENSIONS, OFFICIAL_TASK_INSTRUCTIONS, STANDARD_VARIANT, TASKS

# Tasks a release evaluates without having practised them: they never serve as a source.
UNSEEN_TASKS = tuple(OFFICIAL_DIMENSIONS['Open'])
# The knowledge folder of a release that holds the general snapshot (not a task name).
GENERAL = 'general'
# Brief sections the model wrote while practising; 'Task instruction' and 'Authorized priors' are the
# developer's, and 'From the demo video' comes from the task's demo.
VIEW_BRIEF_SECTIONS = ('Best-known approach', 'Key concepts and pitfalls', 'Open questions')
EVIDENCE_FIELDS = ('run', 'task', 'layout', 'ref', 'kind', 'sha256', 'verdict')
SOURCE_SCHEMA = 'mibot_rua_general_sources/2'  # a view with another schema is refused
CANDIDATES_FILE = 'candidates.jsonl'


def now():
    return datetime.now(timezone.utc).isoformat(timespec='seconds')


def evidence_key(entry):
    """An evidence entry without where it was inherited from, as comparable text."""
    return json.dumps({key: entry.get(key) for key in EVIDENCE_FIELDS}, sort_keys=True)


def unseen_names_in(text):
    """The unseen tasks named in `text`."""
    return [task for task in UNSEEN_TASKS if task in text]


def unseen_markers():
    """Lower-case text that only an unseen task's name or official instruction would contain: the task names (with
    '_' or '-' between the words; with spaces too for names of three or more words, which ordinary prose would not
    produce), and each fixed stretch of 40 characters or more of their instructions that no practised task's
    instruction shares. Shorter stretches are ordinary phrases that skills of practised tasks may well contain."""
    practised = ' '.join(text.lower() for task, text in OFFICIAL_TASK_INSTRUCTIONS.items()
                         if task not in UNSEEN_TASKS)
    markers = set()
    for task in UNSEEN_TASKS:
        words = task.lower().split('_')
        markers.update({'_'.join(words), '-'.join(words)} | ({' '.join(words)} if len(words) >= 3 else set()))
        text = re.sub(r'\(.*?\)', ' ', OFFICIAL_TASK_INSTRUCTIONS[task])
        for piece in re.split(r'<[^>]*>|[.,;]', text):
            piece = ' '.join(piece.split()).lower()
            if len(piece) >= 40 and piece not in practised:
                markers.add(piece)
    return sorted(markers)


def text_of(path):
    """A file's text (gzip decompressed), or '' when it is not text."""
    try:
        data = Path(path).read_bytes()
        if path.suffix == '.gz':
            data = gzip.decompress(data)
        return data.decode('utf-8')
    except (OSError, UnicodeDecodeError, EOFError, gzip.BadGzipFile):
        return ''


# ------------------------------------------------------------------ source view

def build_sources(snapshots, view_root, pins=None):
    """Copy the release snapshots {task: folder} into a source view at `view_root` (which must not exist).

    Each snapshot is verified first (and against pins[task] = {snapshot_id} when given). The
    view keeps per task: skills/, tools/<task>/, experience/, run_kinds.json, the learned brief sections, and
    the snapshot's evidence and experience admission lists; every file is read-only. Returns the record also
    written to <view_root>/sources.json."""
    view_root = Path(view_root)
    if view_root.exists():
        raise ValueError(f'{view_root} exists; a source view is built once, into a new folder')
    tasks = sorted(snapshots)
    unseen = [task for task in tasks if task in UNSEEN_TASKS]
    if unseen:
        raise ValueError('a task that is evaluated unseen cannot be a source: ' + ', '.join(unseen))
    unknown = [task for task in tasks if task not in TASKS or task in STANDARD_VARIANT]
    if unknown:
        raise ValueError('sources are practised standard tasks; unknown: ' + ', '.join(unknown))
    if not tasks:
        raise ValueError('no source snapshots')
    staging = view_root.with_name(f'.{view_root.name}.staging.{uuid.uuid4().hex[:8]}')
    try:
        record = _build(snapshots, tasks, staging, pins)
        for path in staging.rglob('*'):
            if path.is_file():
                path.chmod(0o444)
        staging.rename(view_root)
    finally:
        if staging.exists():  # a refused build leaves no partial view
            shutil.rmtree(staging)
    for path in sorted(view_root.rglob('*'), reverse=True):
        if path.is_dir():
            path.chmod(0o555)
    view_root.chmod(0o555)
    return record


def _build(snapshots, tasks, staging, pins):
    # Sessions read this record: it names neither the unseen tasks nor where the snapshots are installed.
    record = {'schema': SOURCE_SCHEMA, 'created': now(), 'tasks': {},
              'brief_sections': list(VIEW_BRIEF_SECTIONS)}
    for task in tasks:
        folder = Path(snapshots[task])
        manifest = verify_snapshot(folder)
        if not manifest.get('full'):
            raise ValueError(f'{folder} is not a full release snapshot')
        manifest_sha = sha256_file(folder / 'manifest.json')
        pin = (pins or {}).get(task)
        if pin and pin.get('snapshot_id') and pin.get('snapshot_id') != manifest['id']:
            raise ValueError(f'the snapshot of {task} at {folder} is not the pinned one')
        target = staging / task
        copied = {}

        def copy(relative, data=None):
            destination = target / relative
            destination.parent.mkdir(parents=True, exist_ok=True)
            if data is None:
                shutil.copyfile(folder / relative, destination)
            else:
                destination.write_text(data, encoding='utf-8')
            copied[relative] = sha256_file(destination)

        for relative in sorted(manifest['files']):
            parts = Path(relative).parts
            if parts[0] in ('skills', 'experience') and len(parts) == 2:
                copy(relative)
            elif parts[0] == 'tools' and len(parts) == 3 and parts[1] == task:
                copy(relative)
            elif relative == 'run_kinds.json':
                copy(relative)
        brief = folder / 'task_briefs' / f'{task}.md'
        sections = parse_brief(brief.read_text(encoding='utf-8')) if brief.is_file() else {}
        learned = [f'## {name}\n{sections[name]}' for name in VIEW_BRIEF_SECTIONS if sections.get(name)]
        copy(f'task_briefs/{task}.md', f'# {task}\n\n' + '\n\n'.join(learned) + '\n' if learned
             else f'# {task}\n\n(nothing learned)\n')
        copy('evidence_issues.json', json.dumps({'invalid_evidence': manifest.get('invalid_evidence') or []},
                                                indent=1))
        copy('experience_admission.json',
             json.dumps({'excluded_experiences': manifest.get('excluded_experiences') or []}, indent=1))
        named = sorted({name for relative in copied
                        for name in unseen_names_in((target / relative).read_text(encoding='utf-8'))})
        if named:
            raise ValueError(f'the {task} source names tasks that are evaluated unseen ({", ".join(named)}); '
                             'it cannot be used as it is')
        source = {'schema': SOURCE_SCHEMA, 'task': task, 'snapshot_id': manifest['id'],
                  'manifest_sha256': manifest_sha, 'files': copied}
        (target / 'source.json').write_text(json.dumps(source, indent=1, sort_keys=True))
        record['tasks'][task] = {key: value for key, value in source.items() if key != 'files'}
        record['tasks'][task]['files'] = len(copied)
    (staging / 'sources.json').write_text(json.dumps(record, indent=1, sort_keys=True))
    return record


class SourceLibrary:
    """Read access to a source view (all its tasks, or only `tasks`)."""

    def __init__(self, view_root, tasks=None):
        self.root = Path(view_root)
        available = sorted(path.name for path in self.root.iterdir() if (path / 'source.json').is_file()) \
            if tasks is None else sorted(tasks)
        self.meta = {}
        for task in available:
            path = self.root / task / 'source.json'
            if not path.is_file():
                raise KnowledgeError(f'no source view of {task}')
            self.meta[task] = json.loads(path.read_text())
            if self.meta[task].get('schema') != SOURCE_SCHEMA:
                raise KnowledgeError(f'the source view of {task} was built by older code; build a new view')
        self.tasks = available
        self._stores = {}

    def store(self, task):
        if task not in self.meta:
            raise KnowledgeError(f'{task!r} is not a source here; sources() lists them')
        if task not in self._stores:
            self._stores[task] = Knowledge(self.root / task, {'task': task})
        return self._stores[task]

    def snapshot_id(self, task):
        self.store(task)  # refuses a task that is not a source here
        return self.meta[task]['snapshot_id']

    def overview(self):
        """One line per source task: snapshot, skills, tools and experiences."""
        lines = []
        for task in self.tasks:
            store = self.store(task)
            skills = store.skills_for(task)
            tools = store.tools_for(task)
            experiences = sum(len(read_experiences(path)) for path in store.experience_files())
            lines.append(f'- {task}: snapshot {self.meta[task]["snapshot_id"]}, {len(skills)} skills, '
                         f'{len(tools)} tools, {experiences} experiences')
        return '\n'.join(lines)

    def index(self, task):
        store = self.store(task)
        lines = [f'Skills of {task}:'] + (store.index_lines(task) or ['(none)'])
        lines += ['', f'Tools of {task}:'] + (store.tool_lines(task) or ['(none)'])
        return '\n'.join(lines)

    def skill(self, task, name):
        return self.store(task).show_skill(name)

    def brief(self, task):
        return (self.store(task).root / 'task_briefs' / f'{task}.md').read_text(encoding='utf-8')

    def tool(self, task, name):
        store = self.store(task)
        meta, code = store.read_tool(name, task)
        return store.show_tool(name, task) + '\n\nCode:\n' + code

    def search(self, query=None, task=None, result=None, limit=20):
        tasks = [task] if task is not None else self.tasks
        rows = []
        for name in tasks:
            rows += list(self.store(name).search_experience(query, task=name, result=result, limit=0))
        rows.sort(key=lambda row: (row.get('time') or '', row.get('id') or ''))
        return Results(rows[-int(limit):] if limit else rows)

    def names(self, task):
        """Skill and tool names of a source task."""
        store = self.store(task)
        return set(store.skill_names()) | set(store.tool_names(task))

    def valid_entries(self, task, name):
        """The valid evidence entries of a source skill or tool."""
        store = self.store(task)
        if name in store.skill_names():
            meta, _ = store.read_skill(name)
        elif name in store.tool_names(task):
            meta, _ = store.read_tool(name, task)
        else:
            raise KnowledgeError(f'{task} has no skill or tool named {name!r}; source_index({task!r}) lists them')
        return store.valid_evidence(meta['evidence'])

    def valid_keys(self):
        """{(task, evidence key)} of every valid evidence entry of every source skill and tool."""
        keys = set()
        for task in self.tasks:
            for name in sorted(self.names(task)):
                keys.update((task, evidence_key(entry)) for entry in self.valid_entries(task, name))
        return keys

    def run_kinds(self):
        kinds = {}
        for task in self.tasks:
            kinds.update(self.store(task).run_kinds)
        return kinds


def source_checker(library):
    """A snapshot run_checker for general knowledge: an entry counts only if it was inherited from a source of
    this library, from the same snapshot, and is still a valid entry there."""
    keys = library.valid_keys()

    def check(entry):
        source = entry.get('source') or {}
        task = source.get('task')
        if task not in library.meta:
            return 'not inherited from a source'
        if source.get('snapshot') != library.snapshot_id(task):
            return 'inherited from another snapshot of the source'
        if entry.get('task') != task or (task, evidence_key(entry)) not in keys:
            return 'not among the valid evidence of the source'
        return None
    return check


# ------------------------------------------------------------------ general knowledge

class GeneralKnowledge(Knowledge):
    """A knowledge directory of general skills and general tools (tools/general/) only, with evidence inherited from
    a source library. Its session's task is the general tool folder, so tools are written there."""

    def __init__(self, root, run=None, library=None, writable=False, allow_write=None):
        super().__init__(root, {**(run or {}), 'task': GENERAL_TOOLS}, writable=writable, allow_write=allow_write)
        self.library = library

    def write_skill(self, name, text, reason):
        fields, _, _ = parse_frontmatter(normalize_newlines(text) if isinstance(text, str) else '')
        if 'tasks' in fields and parse_tasks(fields['tasks']):
            raise KnowledgeError('this library holds only general skills: write tasks: [] (a task skill belongs '
                                 'to that task\'s own knowledge)')
        return super().write_skill(name, text, reason)

    def write_tool(self, name, code, doc, reason):
        """A general tool; a revision that changes the code drops the evidence inherited for other code."""
        message = super().write_tool(name, code, doc, reason)
        meta_path = self.tool_paths(name, GENERAL_TOOLS)[1]
        meta, _ = self.read_tool(name, GENERAL_TOOLS)
        kept = [entry for entry in meta['evidence'] if (entry.get('source') or {}).get('code_sha256') == meta['sha256']]
        if len(kept) != len(meta['evidence']):
            before, dropped = sha256_file(meta_path), len(meta['evidence']) - len(kept)
            meta['evidence'] = kept
            with self._window():
                _write_readonly(meta_path, render_tool(meta))
                self._log('drop_evidence', meta_path, before, sha256_file(meta_path),
                          f'{dropped} inherited entries were for other code', {'tool': name})
            message += f' {dropped} inherited evidence entries were for other code and were removed.'
        return message

    def build_generated(self, rows=None):
        """INDEX.md with one section of general skills and general tools (it names no task), and stats.json."""
        lines = ['# Skill index (generated)', '', f'## {GENERAL}'] + self.index_lines(None)
        tools = self.tool_lines(GENERAL_TOOLS)
        lines += (['', '### Tools'] + tools if tools else []) + ['']
        with self._window():
            _write_readonly(self.root / 'INDEX.md', '\n'.join(lines).strip() + '\n')
            _write_readonly(self.root / 'stats.json', json.dumps(self.stats(rows), indent=1, ensure_ascii=False))

    def inherit_evidence(self, name, task, source, verdict=None):
        """Copy the valid evidence of the source skill or tool `source` of `task` to the general skill or general
        tool `name`."""
        self._require_writable()
        if self.library is None:
            raise KnowledgeError('no source library in this session')
        if verdict is not None and verdict not in ('effective', 'failed'):
            raise KnowledgeError('verdict must be effective, failed or None (both)')
        tool = is_tool_name(name)
        if tool:
            if not self.tool_paths(name, GENERAL_TOOLS)[1].is_file():
                raise KnowledgeError(f'no general tool named {name}')
            meta, body = self.read_tool(name, GENERAL_TOOLS)[0], None
        else:
            meta, body = self.read_skill(name)
        source_store = self.library.store(task)
        source_code = None
        if source in source_store.tool_names(task):
            source_code = source_store.read_tool(source, task)[0]['sha256']
        if tool and source_code is None:
            raise KnowledgeError(f'a general tool inherits evidence only from a source tool; {task} {source} is not one')
        if tool and source_code != meta['sha256']:
            raise KnowledgeError(f'the code of {name} differs from {task} {source}: evidence holds for the code it was '
                                 'gathered with. To inherit it, write that source code unchanged with write_tool (the '
                                 'doc may differ); otherwise leave this evidence out.')
        entries = [entry for entry in self.library.valid_entries(task, source)
                   if verdict is None or entry.get('verdict') == verdict]
        if not entries:
            raise KnowledgeError(f'{task} {source} has no valid ' + (f'{verdict} ' if verdict else '')
                                 + 'evidence to inherit')
        present = {evidence_key(entry) for entry in meta['evidence']}
        origin = {'task': task, 'name': source, 'snapshot': self.library.snapshot_id(task)}
        if source_code is not None:
            origin['code_sha256'] = source_code
        # The source's own notes stay behind (they may quote its official results): the entry and where it is from.
        added = [{**{key: value for key, value in entry.items() if key != 'note'}, 'source': origin}
                 for entry in entries if evidence_key(entry) not in present]
        if not added:
            return f'{name} already holds this evidence of {task} {source}.'
        path = self.tool_paths(name, GENERAL_TOOLS)[1] if tool else self.skill_path(name)
        before = sha256_file(path)
        meta['evidence'] += added
        with self._window():
            _write_readonly(path, render_tool(meta) if tool else render_skill(meta, body))
            self._log('inherit_evidence', path, before, sha256_file(path), f'{len(added)} entries of {task} {source}',
                      {'tool' if tool else 'skill': name, 'source': origin})
        counts = {verdict: sum(entry['verdict'] == verdict for entry in added) for verdict in ('effective', 'failed')}
        return (f'Added {len(added)} evidence entries to {name} from {task} {source} '
                f'({counts["effective"]} effective, {counts["failed"]} failed).')

    def add_evidence(self, *args, **kwargs):
        raise KnowledgeError('a general skill takes its evidence from its sources: inherit_evidence(name, task, '
                             'source)')

    def _refused(self, *args, **kwargs):
        raise KnowledgeError('general knowledge holds general skills and general tools only (no task briefs or '
                             'videos)')

    update_brief = init_brief = save_video_analysis = save_video_frame = import_video = _refused


# ------------------------------------------------------------------ candidates

def check_candidate(row, library, task):
    """A candidate row as proposed in an extraction session, checked; returns the normalized row."""
    if not isinstance(row, dict):
        raise KnowledgeError('a candidate is a JSON object')
    name = row.get('name')
    if not isinstance(name, str) or not SKILL_NAME.fullmatch(name) or len(name) > 80:
        raise KnowledgeError(f'invalid candidate name {name!r}: action.object-or-situation, e.g. '
                             'check.grasp-before-lift')
    text = normalize_newlines(row.get('text'))
    if not isinstance(text, str):
        raise KnowledgeError('text is a skill document')
    fields, evidence, body = parse_frontmatter(text)
    if evidence or set(fields) - {'name', 'when', 'type', 'tasks'}:
        raise KnowledgeError('the frontmatter holds only when, type and tasks: []')
    if fields.get('type') not in SKILL_TYPES:
        raise KnowledgeError('type must be one of ' + ', '.join(SKILL_TYPES))
    if 'tasks' not in fields or parse_tasks(fields['tasks']):
        raise KnowledgeError('a candidate is general: tasks: []')
    when = _text('when', fields.get('when'), WHEN_LIMIT)
    body = check_body(body)
    sources = row.get('sources')
    if not isinstance(sources, list) or not sources or len(sources) > 20:
        raise KnowledgeError('sources lists 1-20 skill or tool names of the source task')
    unknown = sorted(set(sources) - library.names(task))
    if unknown:
        raise KnowledgeError(f'{task} has no skill or tool named ' + ', '.join(unknown))
    why = _text('why', row.get('why'), 1000)
    named = unseen_names_in(text + why)
    if named:
        raise KnowledgeError('a candidate may not name these tasks: ' + ', '.join(named))
    return {'task': task, 'name': name, 'type': fields['type'], 'when': when, 'body': body,
            'sources': sorted(set(sources)), 'why': why}


def render_candidate(row):
    return (f"---\nwhen: {row['when']}\ntype: {row['type']}\ntasks: []\n---\n{row['body']}")


class Candidates:
    """The collected candidates of all extraction sessions (read-only in a curation session)."""

    def __init__(self, path, types=None):
        self.rows = [json.loads(line) for line in Path(path).read_text(encoding='utf-8').split('\n') if line.strip()]
        self.types = tuple(types) if types else None

    def visible(self):
        return [row for row in self.rows if self.types is None or row['type'] in self.types]

    def listing(self, query=None, type=None, task=None):
        words = [word.lower() for word in str(query or '').split()]
        lines = []
        for row in self.visible():
            if type is not None and row['type'] != type or task is not None and row['task'] != task:
                continue
            haystack = ' '.join((row['name'], row['when'], row['body'], row['why'])).lower()
            if all(word in haystack for word in words):
                lines.append(f"- {row['id']} [{row['type']}] {row['task']}: {row['name']} — {row['when']}")
        return lines

    def show(self, candidate_id):
        for row in self.visible():
            if row['id'] == candidate_id:
                return (f"Candidate {row['id']} from {row['task']} (sources: {', '.join(row['sources'])})\n"
                        f"Why general: {row['why']}\n\n" + render_candidate(row))
        raise KnowledgeError(f'no candidate {candidate_id!r} here; candidates() lists them')


# ------------------------------------------------------------------ worker helpers

def attach(worker, settings):
    """Give a worker of a general session its knowledge and helpers (called from Worker._setup_knowledge)."""
    library = SourceLibrary(settings['sources'], settings.get('source_tasks'))
    old = worker.knowledge
    worker.knowledge = GeneralKnowledge(old.root, old.run, library, writable=old.writable,
                                        allow_write=old.allow_write)
    worker.knowledge_task = None  # tool(name) then reads the general tools
    refused = ['add_evidence', 'update_brief', 'search_experience']
    if not worker.knowledge.writable:
        refused += ['tool', 'write_tool', 'retire_tool']  # an extraction session has no tools of its own
    for name in refused:
        worker.namespace.pop(name, None)
    helpers = Helpers(worker, library, settings)
    worker.namespace.update(sources=helpers.sources, source_index=helpers.source_index,
                            source_skill=helpers.source_skill, source_brief=helpers.source_brief,
                            source_tool=helpers.source_tool, search_sources=helpers.search_sources)
    if settings.get('mode') == 'extract':
        worker.namespace['propose'] = helpers.propose
    if settings.get('candidates'):
        helpers.candidate_set = Candidates(settings['candidates'], settings.get('candidate_types'))
        worker.namespace.update(candidates=helpers.candidates, candidate=helpers.candidate)
    if worker.knowledge.writable:
        worker.namespace['inherit_evidence'] = helpers.inherit_evidence
    return helpers


class Helpers:
    """Helpers of general sessions. Readers return text (print it to read it)."""

    def __init__(self, worker, library, settings):
        self.worker, self.library, self.settings = worker, library, settings
        self.candidate_set = None

    def sources(self):
        """The source tasks: snapshot, skills, tools and experiences of each."""
        return self.library.overview()

    def source_index(self, task):
        """The skill and tool index of a source task."""
        return self.library.index(task)

    def source_skill(self, task, name):
        """A source skill: header, evidence digest and body."""
        return self.library.skill(task, name)

    def source_brief(self, task):
        """The learned sections of a source task's brief (best-known approach, key concepts, open questions)."""
        return self.library.brief(task)

    def source_tool(self, task, name):
        """A source tool: header, evidence digest, doc and code (to read, not to import)."""
        return self.library.tool(task, name)

    def search_sources(self, query=None, task=None, result=None, limit=20):
        """Experiences of the source tasks matching all query words (task=None searches every source)."""
        return self.library.search(query, task, result, limit)

    def propose(self, name, text, sources, why):
        """Propose a general skill candidate from this source task: name, a skill document with tasks: [], the
        source skill or tool names it rests on, and why it should hold on a task never practised. Proposing the
        same name again replaces the earlier candidate."""
        if len(self.library.tasks) != 1:
            raise KnowledgeError('candidates are proposed in a session of one source task')
        task = self.library.tasks[0]
        row = check_candidate({'name': name, 'text': text, 'sources': list(sources or []), 'why': why},
                              self.library, task)
        path = Path(self.worker.workspace) / CANDIDATES_FILE
        with path.open('a', encoding='utf-8') as stream:
            stream.write(json.dumps({**row, 'time': now()}, ensure_ascii=False) + '\n')
        return f'Proposed {name} ({row["type"]}; sources {", ".join(row["sources"])}).'

    def candidates(self, query=None, type=None, task=None):
        """The candidates of this session, one line each, filtered by words, type or source task."""
        lines = self.candidate_set.listing(query, type, task)
        return '\n'.join(lines) or '(no matching candidates)'

    def candidate(self, candidate_id):
        """One candidate in full."""
        return self.candidate_set.show(candidate_id)

    def inherit_evidence(self, name, task, source, verdict=None):
        """Copy the valid evidence of a source skill or tool (task, source name) to the general skill or general
        tool name (a tool: only from a source tool with the same code); verdict 'effective' or 'failed' copies only
        those entries."""
        return self.worker._knowledge_write('inherit_evidence', name, task, source, verdict)


# ------------------------------------------------------------------ collection and audit

def collect_candidates(library, task, workspace):
    """The checked candidates of one extraction session (the last proposal of each name), and the rows refused."""
    path = Path(workspace) / CANDIDATES_FILE
    rows, refused = {}, []
    if path.is_file():
        for line in path.read_text(encoding='utf-8').split('\n'):
            if not line.strip():
                continue
            try:
                raw = json.loads(line)
                row = check_candidate({'name': raw.get('name'), 'text': render_candidate(raw) if 'body' in raw
                                       else raw.get('text'), 'sources': raw.get('sources'), 'why': raw.get('why')},
                                      library, task)
            except Exception as exc:  # whatever the model wrote into its workspace, one bad line stays one line
                refused.append({'task': task, 'line': line[:200], 'reason': f'{type(exc).__name__}: {exc}'[:300]})
                continue
            rows[row['name']] = row
    return list(rows.values()), refused


def audit_general(folder):
    """Problems that keep a general snapshot out of a release: a task skill, a task's tool, a named unseen task, a
    task brief, a video analysis or an experience file."""
    folder = Path(folder)
    problems = []
    for path in sorted(folder.rglob('*')):
        if not path.is_file():
            continue
        relative = path.relative_to(folder).as_posix()
        if relative.startswith('tools/') and not relative.startswith(f'tools/{GENERAL_TOOLS}/'):
            problems.append(f'{relative}: general knowledge holds no task tools')
            continue
        if relative.startswith(('task_briefs/', 'video/', 'experience/')):
            problems.append(f'{relative}: general knowledge holds no {relative.split("/")[0]}')
            continue
        named = unseen_names_in(text_of(path))
        if named:
            problems.append(f'{relative} names ' + ', '.join(named))
        if relative.startswith('skills/') and relative.endswith('.md'):
            meta, _ = load_skill(path)
            if meta['tasks']:
                problems.append(f'{relative} is a task skill ({", ".join(meta["tasks"])})')
    return problems


def audit_sessions(*folders):
    """Where the unseen tasks' names or official instructions appear in what general sessions saw or wrote (their
    requests, responses, tool outputs, events and workspaces, and the candidates): [(file, marker)]. A session can
    reach such text only by digging it out of the harness's own memory; a hit keeps the knowledge from being frozen."""
    markers = unseen_markers()
    hits = []
    for folder in folders:
        for path in sorted(Path(folder).rglob('*')) if Path(folder).is_dir() else []:
            if path.is_file():
                text = ' '.join(text_of(path).lower().replace('\\n', ' ').split())
                hits += [(str(path), marker) for marker in markers if marker in text]
    return hits
