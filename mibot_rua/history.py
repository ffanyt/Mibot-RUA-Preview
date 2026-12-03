"""Parent-chain history for development episodes.

A development episode sees its earlier episodes of the same chain under
workspace/history/<run_id>/, read-only, through links to a whitelist of files:

  commands.jsonl     robot requests and reports
  observations/      recorded RGB frames
  tool_trace.jsonl   tool calls and outputs
  messages.jsonl     the model's public messages
  workspace/         files the model wrote (including .context_archives/)
  experience.jsonl   experiences of that run
  handoff.json       the handoff written at its end

history/INDEX.md has one line per run, with its official result (success or the
score). Run records, external results, simulator logs, checkpoints and raw
responses are never linked.
"""
from __future__ import annotations

import json
import os
from pathlib import Path

LINKS = {'commands.jsonl': 'recording/commands.jsonl', 'observations': 'recording/observations',
         'tool_trace.jsonl': 'tool_trace.jsonl', 'messages.jsonl': 'session/messages.jsonl',
         'workspace': 'workspace', 'handoff.json': 'handoff.json'}
MAX_CHAIN = 200


def read_record(run_dir):
    path = Path(run_dir) / 'run.json'
    return json.loads(path.read_text()) if path.is_file() else None


def ineligible(record, task):
    """Why a run cannot join a development history, or None when it can."""
    if not record or record.get('schema') != 'mibot_rua_run/1':
        return 'not a recorded run'
    if record.get('split') != 'development' or record.get('seed') != 0 or record.get('task') != task:
        return 'not a seed-0 development run of this task'
    if not record.get('wall_finished'):
        return 'has not finished'
    if record.get('source_integrity') != 'verified':
        return 'source integrity not verified'
    if (record.get('git') or {}).get('frozen_source_matches') is False:
        return 'ran from a modified frozen source copy'
    return None


def chain(campaign_dir, parent_run, task):
    """Records of the parent chain, oldest first; raises ValueError on a broken chain."""
    campaign_dir = Path(campaign_dir)
    runs, seen, current = [], set(), parent_run
    while current:
        if current in seen or len(runs) >= MAX_CHAIN:
            raise ValueError('the development chain loops or is too long')
        seen.add(current)
        record = read_record(campaign_dir / current)
        reason = ineligible(record, task)
        if reason:
            raise ValueError(f'run {current} cannot join the history: {reason}')
        runs.append(record)
        current = record.get('parent_run')
    return list(reversed(runs))


def decision_of(campaign_dir, run_id):
    path = Path(campaign_dir) / run_id / 'handoff.json'
    return json.loads(path.read_text()) if path.is_file() else None


def points(score):
    """A score in [0, 1] as points of 100: 0.4 -> '40', 0.3333 -> '33.3'."""
    return f'{round(score * 100, 1):g}'


def frame_number(observation_id):
    try:
        return int(str(observation_id).rsplit('_', 1)[1])
    except (IndexError, ValueError):
        return None


def replayed_steps(replay):
    """Physical steps the harness replayed before the actor started (frames are numbered by step), or 0."""
    if not replay or not replay.get('replayed'):
        return 0
    return frame_number(replay.get('frame')) or 0


def attempt_line(attempt, budget=None, replayed=0):
    """The official result told to a development actor when its consolidation starts, or None.

    It also gives the step at which the attempt ended and compares it with the evaluation
    budget (`budget`, the task's official step limit); `replayed` steps of a replay are part of the count.
    """
    if not attempt or attempt.get('unstable') or attempt.get('score') is None:
        return None
    steps, success = attempt.get('physical_steps'), bool(attempt.get('benchmark_success'))
    if success:
        text = 'Official result of this development episode: success (score 100)'
    else:
        text = (f"Official result of this development episode: not a success; score {points(attempt['score'])} "
                'of 100')
    if not isinstance(steps, int):
        return text + '.'
    text += (' at step ' if success else '; it ended at step ') + str(steps)
    if replayed:
        text += f' (the step count includes the {replayed} replayed steps)'
    if not budget:
        return text + '.'
    text += f'; an evaluation episode allows {budget} steps'
    if steps > budget:
        return text + f', so an evaluation would have stopped {steps - budget} steps earlier.'
    return text + (f' ({budget - steps} left).' if success else '.')


def steps_text(record, budget=None):
    """`766/800 steps` (steps of the episode / evaluation budget), `766 steps`, or '' when unknown."""
    external, attempt = record.get('external_result') or {}, record.get('attempt_result') or {}
    steps = external.get('physical_steps')
    steps = attempt.get('physical_steps') if not isinstance(steps, int) else steps
    budget = budget or external.get('benchmark_step_limit')
    if not isinstance(steps, int):
        return ''
    return f'{steps}/{budget} steps' if budget else f'{steps} steps'


def official_text(record, budget=None):
    """A finished development run's official result as history() lists it, with its steps against the
    evaluation budget, e.g. `official result: success (score 100), 766/800 steps`.

    RoboDojo's own _result.json decides; the score the simulator recorded when the attempt ended
    stands in when the evaluator wrote none (for example, the simulator was killed at the stop).
    """
    external, attempt = record.get('external_result') or {}, record.get('attempt_result') or {}
    score, success = external.get('official_score'), external.get('benchmark_success')
    if score is None and not attempt.get('unstable') and attempt.get('score') is not None:
        score, success = attempt['score'], attempt.get('benchmark_success')
    steps = steps_text(record, budget)
    if score is None:
        return 'no official result' + (f', {steps}' if steps else '')
    return ('official result: ' + ('success (score 100)' if success else f'not a success (score {points(score)} of 100)')
            + (f', {steps}' if steps else ''))


def index_line(campaign_dir, record):
    decision = decision_of(campaign_dir, record['run_id'])
    parts = [f"- {record['run_id']}: layout {record['layout_id']}, started {record.get('wall_started')}, "
             f"{official_text(record)}"]
    if record.get('replay'):
        replayed = replayed_steps(record['replay'])
        parts.append(f"(replayed {record['replay'].get('replayed', 0)} commands of {record['replay'].get('source')}"
                     + (f', {replayed} steps)' if replayed else ')'))
    if decision:
        target = {'reset_same': 'reset the same layout' + (f" and replay to {decision['replay_to']}"
                                                            if decision.get('replay_to') else ''),
                  'switch_layout': f"switch to layout {decision.get('next_layout_id')}", 'end': 'end'}
        first = (decision.get('handoff') or '').strip().splitlines()[0][:200] if decision.get('handoff') else ''
        parts.append(f"; decided to {target.get(decision['decision'], decision['decision'])}. Handoff: {first}")
    else:
        parts.append('; stopped without a decision')
    return ' '.join(parts)


def build(workspace, campaign_dir, knowledge_dir, records):
    """Link the history into the workspace; return (read_roots, recordings, index_text)."""
    workspace, campaign_dir = Path(workspace), Path(campaign_dir)
    folder = workspace / 'history'
    folder.mkdir(parents=True, exist_ok=True)
    read_roots, recordings, lines = [], {}, ['# Development history (earlier episodes of this chain, oldest '
                                             'first)', '']
    for record in records:
        run_id = record['run_id']
        run_dir = campaign_dir / run_id
        target = folder / run_id
        target.mkdir(exist_ok=True)
        sources = dict(LINKS)
        if knowledge_dir is not None:
            sources['experience.jsonl'] = str(Path(knowledge_dir) / 'experience' / f'{run_id}.jsonl')
        for name, relative in sources.items():
            source = Path(relative) if os.path.isabs(relative) else run_dir / relative
            if not source.exists():
                continue
            link = target / name
            if not link.exists() and not link.is_symlink():
                link.symlink_to(source.resolve())
            read_roots.append(str(source.resolve()))
        recordings[run_id] = str(target)
        lines.append(index_line(campaign_dir, record))
    lines += ['', 'Each folder links: commands.jsonl, observations/<frame>/<camera>.png, tool_trace.jsonl, '
                  'messages.jsonl, workspace/ (with .context_archives/), experience.jsonl, handoff.json.']
    text = '\n'.join(lines) + '\n'
    (folder / 'INDEX.md').write_text(text)
    return read_roots, recordings, text


# ------------------------------------------------------------- episode list

# How an episode relates to an evaluation, which plays a layout never seen, with no replay and no history/:
#   fresh       a layout not played before in this campaign, no replay, history/ not opened during the episode
#   history     a new layout without replay, but history/ was opened during the physical episode
#   retry       a layout played before in this campaign, without replay
#   replay      replayed commands of an earlier episode before the actor started
#   unrecorded  a new layout without replay, whose record has no history/ statistics
# "history/ opened" counts Python-level file opens in the worker (worker.HistoryWatch) under history/, the files it
# links and knowledge/handoffs/; native readers such as cv2.imread are not seen. A layout counts as played when an
# earlier episode of the task played the same index or the same layout file (cover_blocks has six contents in all),
# except for tasks whose episodes differ by index alone (RoboDojo seeds their random opponent with the layout index).
KIND_TEXT = {'fresh': 'fresh', 'history': 'not fresh (history/ opened)', 'retry': 'not fresh (layout played before)',
             'replay': 'not fresh (replayed {steps} steps)',
             'unrecorded': 'new layout without replay (history/ use not recorded)'}
SEEDED_BY_INDEX = ('play_tic_tac_toe', 'make_kong')
EPISODE_ROWS = 30     # episodes listed one per line; older ones are counted in one line
EXCERPT_CHARS = 160   # of the model's own finish summary, for an episode that did not succeed
EPISODE_HEADER = ('Your development episodes so far, oldest first (fresh: a layout not played before, no replay, and '
                  'no file under history/ opened, history() included; history() has more detail and the files are '
                  'under history/):')


def history_reads(record):
    """Reads of history/ during the physical episode (session stats), or None when they were not recorded."""
    stats = (record.get('session') or {}).get('stats') or {}
    return stats.get('history_reads_in_episode')


def layout_key(record):
    """(index, layout file hash) of an episode, the hash left out where the index alone sets the episode."""
    digest = (record.get('layout') or {}).get('layout_sha256')
    return record.get('layout_id'), None if record.get('task') in SEEDED_BY_INDEX else digest


def played(record, earlier):
    """Whether an earlier episode (keys from layout_key) played this episode's layout: same index or same file."""
    index, digest = layout_key(record)
    return any(index == other[0] or (digest is not None and digest == other[1]) for other in earlier)


def episode_kind(record, played_before):
    """fresh, history, retry, replay or unrecorded (see KIND_TEXT); played_before: layout_key() of earlier episodes."""
    if (record.get('replay') or {}).get('replayed'):
        return 'replay'
    if played(record, played_before):
        return 'retry'
    reads = history_reads(record)
    if reads is None:
        return 'unrecorded'
    return 'history' if reads else 'fresh'


def campaign_episodes(campaign_dir):
    """Development runs of a campaign that ran an actor session (any task), oldest first. A run whose record lacks the
    session's statistics (it stopped before its record was completed) takes them from the session checkpoint."""
    rows = []
    for path in Path(campaign_dir).glob('*/run.json'):
        try:
            record = json.loads(path.read_text())
        except (OSError, ValueError):
            continue
        checkpoint = path.parent / 'session' / 'session.json'
        if not (isinstance(record, dict) and record.get('schema') == 'mibot_rua_run/1' and record.get('split') == 'development'
                and record.get('run_id') and checkpoint.is_file()):
            continue
        if not (record.get('session') or {}).get('stats'):
            try:
                stats = json.loads(checkpoint.read_text()).get('stats')
            except (OSError, ValueError, AttributeError):
                stats = None
            if stats:
                record = {**record, 'session': {**(record.get('session') or {}), 'stats': stats}}
        rows.append(record)
    return sorted(rows, key=lambda record: (str(record.get('wall_started') or ''), str(record['run_id'])))


def episode_kinds(campaign_dir):
    """{run_id: kind} of a campaign's development episodes (a layout counts as played once an earlier episode of the
    same task ran an actor session on it)."""
    kinds, keys = {}, {}
    for record in campaign_episodes(campaign_dir):
        earlier = keys.setdefault(record.get('task'), [])
        kinds[record['run_id']] = episode_kind(record, earlier)
        earlier.append(layout_key(record))
    return kinds


def layouts_played(campaign_dir, task, exclude=None):
    """layout_key() of the task's development episodes in the campaign, except the run `exclude` (the one running now,
    which is always the latest: a campaign runs one manager at a time)."""
    return [layout_key(record) for record in campaign_episodes(campaign_dir)
            if record.get('task') == task and record['run_id'] != exclude]


def excerpt(text, limit=EXCERPT_CHARS):
    text = ' '.join(str(text or '').split())
    if len(text) <= limit:
        return text
    cut = text[:limit - 1]
    return (cut.rsplit(' ', 1)[0] if ' ' in cut[limit // 2:] else cut) + '…'


def episode_row(campaign_dir, record, kind, budget=None):
    """One line of the episode list: run, layout, fresh or not, official result with steps, and for an episode
    that did not succeed the start of the model's own finish summary (or of its handoff)."""
    kind_text = KIND_TEXT.get(kind, 'not fresh').format(steps=replayed_steps(record.get('replay')))
    line = f"- {record['run_id']}: layout {record.get('layout_id')}, {kind_text}; {official_text(record, budget)}"
    if official_text(record).startswith('official result: success'):
        return line
    summary = ((record.get('session') or {}).get('outcome') or {}).get('summary')
    if summary and summary.strip():
        return line + f'; your summary: "{excerpt(summary)}"'
    handoff = (decision_of(campaign_dir, record['run_id']) or {}).get('handoff') if campaign_dir else None
    if handoff and handoff.strip():
        return line + f'; your handoff: "{excerpt(handoff)}"'
    return line


def episode_rows(campaign_dir, records, current=None):
    """[(record, kind)] of the chain's episodes, oldest first, plus `current` (a record-like dict of the episode that
    is ending, with its 'kind')."""
    kinds = episode_kinds(campaign_dir)
    rows = [(record, kinds.get(record['run_id'], 'unrecorded')) for record in records]
    if current is not None:
        rows.append((current, current.get('kind', 'unrecorded')))
    return rows


def episode_steps(record):
    """The physical steps an episode's official result counts (the attempt result stands in), or None."""
    external, attempt = record.get('external_result') or {}, record.get('attempt_result') or {}
    steps = external.get('physical_steps')
    return steps if isinstance(steps, int) else attempt.get('physical_steps') if isinstance(attempt.get('physical_steps'), int) else None


def readiness_text(rows, budget=None):
    """One line judging the end rule of the development instructions from the episode rows (episode_rows): whether
    the last three fresh attempts were on different layouts and all succeeded within the evaluation budget (a guide,
    not enforced). The harness counts so the actor need not; the decision stays the actor's. An
    episode whose record has no history/ statistics (unrecorded) counts as fresh. A success that used more than 90%
    of the budget gets a note: too close to the limit, cut the steps before ending."""
    fresh = [record for record, kind in rows if kind in ('fresh', 'unrecorded')]
    last = fresh[-3:]
    head = ('Readiness by the rule in your instructions (end only after your last three fresh attempts, each on a '
            'different layout, all succeeded within the official step budget): ')

    tight = []
    for record in last:
        limit = budget or (record.get('external_result') or {}).get('benchmark_step_limit')
        steps = episode_steps(record)
        if (official_text(record).startswith('official result: success') and isinstance(steps, int) and limit
                and .9 * limit < steps <= limit):
            tight.append((record.get('layout_id'), limit - steps))
    note = ''
    if tight:
        note = (f" Note: layout{'s' if len(tight) > 1 else ''} {', '.join(str(l) for l, _ in tight)} left only "
                f"{', '.join(str(s) for _, s in tight)} steps; that is too close to the limit, so cut the steps before ending.")

    def item(record):
        succeeded = official_text(record).startswith('official result: success')
        steps = steps_text(record, budget)
        return f"layout {record.get('layout_id')} {'succeeded' if succeeded else 'did not succeed'}" + (f' ({steps})' if steps else '')
    listing = '; '.join(item(record) for record in last)
    if len(last) < 3:
        count = f"{len(last)} fresh attempt{'s' if len(last) != 1 else ''} so far"
        return head + f'not met: {count}' + (f': {listing}' if last else '') + '.' + note + '\n' + unsolved_layouts_text(rows)
    problems = []
    for record in last:
        limit = budget or (record.get('external_result') or {}).get('benchmark_step_limit')
        steps = episode_steps(record)
        if not official_text(record).startswith('official result: success'):
            problems.append(f"layout {record.get('layout_id')} did not succeed")
        elif isinstance(steps, int) and limit and steps > limit:
            problems.append(f"layout {record.get('layout_id')} succeeded only at step {steps}, beyond the budget of {limit}")
    if len({record.get('layout_id') for record in last}) < 3:
        problems.append('two of them are on the same layout')
    verdict = (head + 'not met: ' + '; '.join(problems) + f'. Your last three fresh attempts: {listing}.' if problems
               else head + f'met: {listing}.')
    return verdict + note + '\n' + unsolved_layouts_text(rows)


def unsolved_layouts_text(rows):
    """`Layouts you attempted but never succeeded on: 1, 3.` over every episode (fresh or not), or the all-clear:
    a failed layout left behind is a gap the actor should close before ending."""
    succeeded, attempted = set(), []
    for record, _ in rows:
        layout = record.get('layout_id')
        if layout not in attempted:
            attempted.append(layout)
        if official_text(record).startswith('official result: success'):
            succeeded.add(layout)
    unsolved = [layout for layout in attempted if layout not in succeeded]
    if not attempted:
        return 'No layout attempted yet.'
    if not unsolved:
        return 'Every layout you attempted has at least one success.'
    return 'Layouts you attempted but never succeeded on: ' + ', '.join(str(layout) for layout in unsolved) + '.'


def episode_list(campaign_dir, records, current=None, budget=None):
    """The episode list (oldest first): one line per episode of the chain, plus `current` (a record-like dict of
    the episode that is ending, with its 'kind'); beyond EPISODE_ROWS, the oldest are counted in one line."""
    rows = episode_rows(campaign_dir, records, current)
    lines = []
    if len(rows) > EPISODE_ROWS:
        older, rows = rows[:-EPISODE_ROWS], rows[-EPISODE_ROWS:]
        successes = [(r, k) for r, k in older if official_text(r).startswith('official result: success')]
        layouts = sorted({r.get('layout_id') for r, _ in older}, key=str)
        lines.append(f"- {len(older)} earlier episodes ({older[0][0]['run_id']} to {older[-1][0]['run_id']}) on "
                     f"layouts {', '.join(map(str, layouts))}: {sum(k == 'fresh' for _, k in older)} fresh, "
                     f"{len(successes)} official successes ({sum(k == 'fresh' for _, k in successes)} of them "
                     'fresh); history() lists them one by one.')
    lines += [episode_row(campaign_dir, record, kind, budget) for record, kind in rows]
    return lines


def opening_section(campaign_dir, records):
    """Handoff and the list of earlier episodes for a development actor's fixed opening; the list holds every
    episode of the chain."""
    if not records:
        return 'This is the first development episode of this chain; history/ is empty.'
    parent = records[-1]
    decision = decision_of(campaign_dir, parent['run_id']) or {}
    lines = [f"Handoff from your previous episode ({parent['run_id']}, layout {parent['layout_id']}):",
             (decision.get('handoff') or '(no handoff was written)').strip()]
    lines += ['', EPISODE_HEADER] + episode_list(campaign_dir, records)
    return '\n'.join(lines)
