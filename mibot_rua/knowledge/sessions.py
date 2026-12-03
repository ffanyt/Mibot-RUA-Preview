"""Knowledge sessions without a robot: periodic curation, release curation, video analysis, and the
cross-task sessions that build general knowledge.

Each session is a coding agent on the shared loop with a Python worker that
has the knowledge helpers but no robot. Sessions live under
knowledge/sessions/<session_id>/ with their own workspace.
"""
from __future__ import annotations

from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import shutil

from mibot_rua.knowledge.store import Knowledge, read_experiences
from mibot_rua.runtime import context
from mibot_rua.runtime.loop import Session, prompt_cache_key, user_message
from mibot_rua.runtime.worker import WORKER_SOURCE, WorkerProcess, child_environment


def stamp():
    return datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%S')


def overview(store, task):
    """Opening material for a curation session: index, brief, statistics, recent changes."""
    counts = {}
    for path in store.experience_files():
        for row in read_experiences(path):
            if row.get('task') == task:
                key = (row.get('run_id'), row.get('layout_id'))
                counts[key] = counts.get(key, 0) + 1
    lines = ['Current skill index:'] + (store.index_lines(task) or ['(no skills yet)'])
    retired = [meta['name'] for meta in store.skills_for(task, include_retired=True) if meta['status'] == 'retired']
    if retired:
        lines.append('Retired: ' + ', '.join(retired))
    lines += ['', 'Current tools (code in ' + str(store.root / 'tools' / task) + '):'] + (
        store.tool_lines(task) or ['(no tools yet)'])
    retired = [meta['name'] for meta in store.tools_for(task, include_retired=True) if meta['status'] == 'retired']
    if retired:
        lines.append('Retired tools: ' + ', '.join(retired))
    lines += ['', 'Task brief:', store.brief(task) or '(not initialized)', '',
              'Experiences per development run (run, layout: count):']
    lines += [f'- {run}, layout {layout}: {count}' for (run, layout), count in sorted(counts.items(), key=str)]
    stats = store.stats()['skills']
    if stats:
        lines += ['', 'Usage statistics (retrieval hints only): ' + json.dumps(stats, ensure_ascii=False)[:4000]]
    changes = store.changelog()[-15:]
    if changes:
        lines += ['', 'Recent changes:'] + [f"- {c['time']} {c['op']} {c['file']}: {c.get('reason', '')[:160]}"
                                             for c in changes]
    return '\n'.join(lines)


def development_runs(campaign_dir, task):
    """Recordings of finished development runs of this task in the campaign."""
    from mibot_rua.history import ineligible, official_text, read_record
    runs = {}
    for folder in sorted(Path(campaign_dir).iterdir()):
        record = read_record(folder) if folder.is_dir() else None
        if record and not ineligible(record, task) and (folder / 'recording').is_dir():
            runs[record['run_id']] = {'recording': folder / 'recording', 'layout': record['layout_id'],
                                      'official': official_text(record)}
    return runs


class KnowledgeSession:
    """Shared setup for curation and video sessions."""

    kind = None
    profile = None
    max_model_calls = 0  # no cap unless a session sets one

    def __init__(self, campaign_dir, task, config, client=None, session_id=None):
        self.campaign_dir, self.task, self.config, self.client = Path(campaign_dir), task, config, client
        self.knowledge_dir = self.campaign_dir / 'knowledge'
        self.session_id = session_id or f'{self.kind}_{task}_{stamp()}'
        self.dir = self.knowledge_dir / 'sessions' / self.session_id
        self.workspace = self.dir / 'workspace'

    def settings(self):
        return {}

    def read_roots(self):
        return [self.workspace, self.dir / 'tool_images', *WORKER_SOURCE, self.knowledge_dir]  # not all of mibot_rua/

    def factory(self, extra):
        settings = {'MIBOT_RUA_WORKSPACE': str(self.workspace), 'MIBOT_RUA_OUTPUT': str(self.dir),
                    'MIBOT_RUA_EPISODE': {'run_id': self.session_id, 'task': self.task}, **extra}
        settings['MIBOT_RUA_GUARD'] = {'read': [str(path) for path in self.read_roots()],
                                'write': [str(self.workspace), str(self.dir / 'tool_images')],
                                'executables': self.executables, 'log': str(self.dir / 'guard.jsonl')}
        env = child_environment(self.workspace, settings)
        return lambda: WorkerProcess(env, cwd=self.workspace, stderr_path=self.dir / 'worker.stderr')

    executables = ()

    def run(self, resume=False):
        self.workspace.mkdir(parents=True, exist_ok=True)
        session = Session(self.config, self.dir / 'session', profile=self.profile, instructions=self.instructions(),
                          worker_factory=self.factory(self.settings()), workspace=self.workspace,
                          opening=lambda worker: [user_message([self.opening_text()])], client=self.client,
                          robot=False, cache_key=prompt_cache_key(self.campaign_dir.name, self.session_id),
                          max_model_calls=self.max_model_calls)
        return session.run(resume=resume)


class Curation(KnowledgeSession):
    """Periodic curation or, with release=True, the release review before evaluation."""

    kind = 'curation'
    profile = 'curation'

    def __init__(self, campaign_dir, task, config, release=False, **kwargs):
        self.release = release
        if release:
            self.kind = 'release'
        super().__init__(campaign_dir, task, config, **kwargs)
        self.runs = development_runs(self.campaign_dir, task)

    def read_roots(self):
        return super().read_roots() + [info['recording'] for info in self.runs.values()]

    def settings(self):
        return {'MIBOT_RUA_KNOWLEDGE': {'root': str(self.knowledge_dir), 'writable': True, 'session': self.kind,
                                 'recordings': {run: str(info['recording']) for run, info in self.runs.items()},
                                 'layouts': {run: info['layout'] for run, info in self.runs.items()}}}

    def instructions(self):
        text = context.read_prompt('curation.md').format(task=self.task, knowledge=self.knowledge_dir)
        if self.release:
            text += '\n\n' + context.read_prompt('release.md').format(task=self.task)
        return text

    def opening_text(self):
        store = Knowledge(self.knowledge_dir)
        runs = ', '.join(f"{run} (layout {info['layout']}, {info['official']}) at {info['recording']}"
                         for run, info in self.runs.items())
        return ('Begin. ' + ('This is the release review.\n\n' if self.release else '\n\n') +
                overview(store, self.task) + '\n\nDevelopment run recordings: ' + (runs or 'none'))


class SourceExtraction(KnowledgeSession):
    """Read one practised task's knowledge and propose general skill candidates. The session reads only that
    task's source view; nothing is written to the general knowledge."""

    kind = 'extraction'
    profile = 'curation'

    def __init__(self, campaign_dir, task, config, sources_dir, max_model_calls=0, **kwargs):
        from mibot_rua.knowledge.general import UNSEEN_TASKS
        if task in UNSEEN_TASKS:
            raise ValueError(f'{task} is evaluated unseen and is never a source')
        super().__init__(campaign_dir, task, config, **kwargs)
        self.sources_dir, self.max_model_calls = Path(sources_dir), max_model_calls

    @property
    def empty_root(self):
        """An empty knowledge folder: the session reads neither the general knowledge nor other sessions' files."""
        return self.campaign_dir / 'extraction_root'

    def read_roots(self):
        return [self.workspace, self.dir / 'tool_images', *WORKER_SOURCE, self.empty_root,
                self.sources_dir / self.task]

    def settings(self):
        return {'MIBOT_RUA_KNOWLEDGE': {'root': str(self.empty_root), 'writable': False, 'session': self.kind,
                                 'sources': str(self.sources_dir), 'source_tasks': [self.task],
                                 'mode': 'extract'}}

    def run(self, resume=False):
        self.empty_root.mkdir(parents=True, exist_ok=True)
        return super().run(resume=resume)

    def instructions(self):
        return context.read_prompt('general_extraction.md').format(task=self.task)

    def opening_text(self):
        from mibot_rua.knowledge.general import SourceLibrary
        library = SourceLibrary(self.sources_dir, [self.task])
        return ('Begin.\n\n' + library.overview() + '\n\n' + library.index(self.task) +
                '\n\nLearned task brief:\n' + library.brief(self.task))


class GeneralCuration(KnowledgeSession):
    """Write general skills from the collected candidates and the sources; with release=True, the review
    of the whole general library before it is frozen. `types` limits the candidates shown to those skill types."""

    kind = 'general'
    profile = 'curation'

    def __init__(self, campaign_dir, config, sources_dir, candidates, types=None, release=False,
                 max_model_calls=0, **kwargs):
        self.release, self.types = release, tuple(types) if types else None
        if release:
            self.kind = 'general_review'
        label = 'review' if release else '-'.join(self.types or ('all',))
        kwargs.setdefault('session_id', f'{self.kind}_{label}_{stamp()}')
        super().__init__(campaign_dir, None, config, **kwargs)
        self.sources_dir, self.candidates, self.max_model_calls = Path(sources_dir), Path(candidates), max_model_calls

    def read_roots(self):
        return super().read_roots() + [self.sources_dir, self.candidates.parent]

    def settings(self):
        return {'MIBOT_RUA_KNOWLEDGE': {'root': str(self.knowledge_dir), 'writable': True, 'session': self.kind,
                                 'sources': str(self.sources_dir), 'candidates': str(self.candidates),
                                 'candidate_types': list(self.types) if self.types else None}}

    def instructions(self):
        types = ', '.join(self.types) if self.types else 'all types'
        text = context.read_prompt('general_curation.md').format(types=types, knowledge=self.knowledge_dir)
        if self.release:
            text += '\n\n' + context.read_prompt('general_review.md')
        return text

    def opening_text(self):
        from mibot_rua.knowledge.general import Candidates, SourceLibrary
        library = SourceLibrary(self.sources_dir)
        store = Knowledge(self.knowledge_dir)
        candidates = Candidates(self.candidates, self.types)
        listing = candidates.listing()
        from mibot_rua.knowledge.store import GENERAL_TOOLS
        tools = '\n'.join(store.tool_lines(GENERAL_TOOLS)) or '(none yet)'
        return ('Begin. ' + ('This is the review of the whole general library.\n\n' if self.release else '\n\n') +
                'General skills so far:\n' + ('\n'.join(store.index_lines(None)) or '(none yet)') +
                '\n\nGeneral tools so far (code in ' + str(self.knowledge_dir / 'tools' / GENERAL_TOOLS) + '):\n' + tools +
                f'\n\nCandidates ({len(listing)}):\n' + ('\n'.join(listing) or '(none)') +
                '\n\nSources:\n' + library.overview())


class VideoAnalysis(KnowledgeSession):
    """Analyze the official demo video as a coding agent."""

    kind = 'video'
    profile = 'video'
    executables = ('ffmpeg', 'ffprobe')

    def __init__(self, campaign_dir, task, config, video_path, instruction, video_url=None, details=None, **kwargs):
        super().__init__(campaign_dir, task, config, **kwargs)
        self.video_path, self.instruction, self.video_url = Path(video_path), instruction, video_url
        self.details = details

    def settings(self):
        return {'MIBOT_RUA_KNOWLEDGE': {'root': str(self.knowledge_dir), 'writable': True, 'session': 'video',
                                 'video': True},
                'MIBOT_RUA_VIDEO': str(self.workspace / 'video.mp4')}

    def instructions(self):
        details = '\n' + context.details_block(self.details) if self.details else ''
        return context.read_prompt('video.md').format(task=self.task, instruction=self.instruction, details=details)

    def opening_text(self):
        return 'Begin. video.mp4 is in your workspace.'

    def run(self, resume=False):
        self.workspace.mkdir(parents=True, exist_ok=True)
        target = self.workspace / 'video.mp4'
        if not target.exists():
            shutil.copy2(self.video_path, target)
            target.chmod(0o444)
        folder = self.knowledge_dir / 'video' / self.task
        folder.mkdir(parents=True, exist_ok=True)
        meta = {'task': self.task, 'video_url': self.video_url,
                'sha256': hashlib.sha256(target.read_bytes()).hexdigest(), 'session': self.session_id,
                'duration_s': video_duration(target)}
        (folder / 'meta.json').write_text(json.dumps(meta, indent=1))
        result = super().run(resume=resume)
        frames = folder / 'frames'
        times = {row['name']: row.get('t') for row in read_experiences(folder / 'frames.jsonl')}
        meta['frames'] = [{'name': path.name, 't': times.get(path.name),
                           'sha256': hashlib.sha256(path.read_bytes()).hexdigest()}
                          for path in sorted(frames.glob('*.png'))] if frames.is_dir() else []
        (folder / 'meta.json').write_text(json.dumps(meta, indent=1))
        return result


def video_duration(path):
    """Duration in seconds from ffprobe, or None when ffprobe is unavailable."""
    import subprocess
    try:
        done = subprocess.run(['ffprobe', '-v', 'error', '-show_entries', 'format=duration', '-of', 'json',
                               str(path)], capture_output=True, text=True, timeout=60, check=True)
        return float(json.loads(done.stdout)['format']['duration'])
    except (OSError, subprocess.SubprocessError, ValueError, KeyError):
        return None
