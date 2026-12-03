"""Developer report for a campaign or evaluation. Never shown to a model.

  python -m mibot_rua.report --campaign C [--runs-root runs] [--json]

One row per episode: outcome (self-assessment and external result), physical
steps, model calls, tokens and cache hit rate, compactions, tool use, coding
behaviour, experiences and knowledge changes, guard blocks and wall time; then
a knowledge summary for development campaigns.
"""
from __future__ import annotations

import argparse
from datetime import datetime
import json
from pathlib import Path
import sys

from mibot_rua.runtime.client import HARNESS_ROOT
from mibot_rua.holdout import registered_holdout


def read(path, default=None):
    path = Path(path)
    try:
        return json.loads(path.read_text())
    except (OSError, ValueError):
        return default


def seconds(record):
    try:
        start = datetime.fromisoformat(record['wall_started'])
        end = datetime.fromisoformat(record['wall_finished'])
        return round((end - start).total_seconds())
    except (KeyError, TypeError, ValueError):
        return None


def tool_output_chars(run_dir):
    """Average characters the model received per tool call."""
    path = Path(run_dir) / 'tool_trace.jsonl'
    if not path.is_file():
        return None
    from mibot_rua.knowledge.store import jsonl_lines
    sizes = [len(json.loads(line).get('text', '')) for line in jsonl_lines(path.read_text())]
    return round(sum(sizes) / len(sizes)) if sizes else None


def episode_row(run_dir):
    record = read(Path(run_dir) / 'run.json')
    if not record:
        return None
    session = record.get('session') or {}
    stats, usage = session.get('stats') or {}, session.get('usage') or {}
    calls = session.get('model_calls') or 0
    tools = stats.get('tools') or {}
    external = record.get('external_result') or {}
    outcome = session.get('outcome') or {}
    replay = record.get('replay') or {}
    input_tokens = usage.get('input_tokens') or 0
    cached = usage.get('cached_tokens') or 0
    return {
        'run_id': record['run_id'], 'split': record.get('split'), 'seed': record.get('seed'),
        'layout': record.get('layout_id'), 'status': record.get('status'),
        'ended_by': outcome.get('ended_by'), 'self_assessment': outcome.get('self_assessment'),
        'external_success': external.get('benchmark_success'), 'steps': external.get('physical_steps'),
        'step_limit': record.get('step_limit'),
        'replayed': f"{replay.get('replayed')}/{replay.get('planned')}" if replay else None,
        'decision': (session.get('decision') or {}).get('decision'),
        'model_calls': calls, 'input_tokens': input_tokens,
        'cache_hit': round(cached / input_tokens, 3) if input_tokens else None,
        'uncached_per_call': round((input_tokens - cached) / calls) if calls else None,
        'output_tokens': usage.get('output_tokens'), 'reasoning_tokens': usage.get('reasoning_tokens'),
        'compactions': (stats.get('compactions_server') or 0) + (stats.get('compactions_local') or 0),
        'python_exec': tools.get('python_exec', 0), 'observe': tools.get('observe', 0),
        'inspect': tools.get('inspect', 0), 'update_plan': tools.get('update_plan', 0),
        'action_calls': stats.get('action_calls'), 'actions': stats.get('actions'),
        'functions_defined': stats.get('functions_defined'), 'image_code_calls': stats.get('image_code_calls'),
        'experiences': stats.get('experiences'), 'skills_opened': stats.get('skills_opened'),
        'knowledge_changes': stats.get('knowledge_changes'), 'tool_errors': stats.get('tool_errors'),
        'worker_restarts': stats.get('worker_restarts'), 'guard_blocks': record.get('guard_blocks'),
        'chars_per_tool_output': tool_output_chars(run_dir), 'wall_s': seconds(record),
        'source_integrity': record.get('source_integrity'), 'recovery': (record.get('recovery') or {}).get('status'),
        'error': (record.get('error') or {}).get('message', '')[:120] or None}


def knowledge_summary(knowledge_dir, task):
    from mibot_rua.knowledge.store import Knowledge
    store = Knowledge(knowledge_dir)
    rows = store.skills_for(task, include_retired=True)
    tools = store.tools_for(task, include_retired=True)
    index = '\n'.join(store.index_lines(task))
    return {'active_skills': sum(r['status'] == 'active' for r in rows),
            'retired_skills': sum(r['status'] == 'retired' for r in rows),
            'active_tools': sum(r.get('status') == 'active' for r in tools),
            'retired_tools': sum(r.get('status') == 'retired' for r in tools),
            'index_chars': len(index), 'changes': len(store.changelog()),
            'snapshots': len(list((Path(knowledge_dir) / 'snapshots').glob('*/manifest.json'))),
            'problems': store.problems()}


COLUMNS = ('run_id', 'layout', 'status', 'ended_by', 'self_assessment', 'external_success', 'steps', 'replayed',
           'decision', 'model_calls', 'cache_hit', 'uncached_per_call', 'compactions', 'python_exec',
           'action_calls', 'functions_defined', 'experiences', 'knowledge_changes', 'guard_blocks', 'wall_s')


def markdown(rows, columns=COLUMNS):
    lines = ['| ' + ' | '.join(columns) + ' |', '|' + '---|' * len(columns)]
    for row in rows:
        lines.append('| ' + ' | '.join('' if row.get(c) is None else str(row.get(c)) for c in columns) + ' |')
    return '\n'.join(lines)


def build(campaign_dir):
    campaign_dir = Path(campaign_dir)
    rows = [row for row in (episode_row(path) for path in sorted(campaign_dir.iterdir()) if path.is_dir())
            if row]
    rows.sort(key=lambda row: row['run_id'])
    tasks = (read(campaign_dir / 'campaign.json', {}) or {}).get('tasks') or {}
    report = {'campaign': campaign_dir.name,
              'status': {task: state.get('status') for task, state in tasks.items()}, 'episodes': rows,
              'curations': {task: state.get('curations') for task, state in tasks.items()},
              'snapshots': {task: state.get('snapshots') for task, state in tasks.items()}}
    evaluation = read(campaign_dir / 'evaluation.json')
    if evaluation:
        results, extra = evaluation.get('results') or [], []
        if evaluation.get('official'):
            # Only the registered episodes count; results for other (seed, layout) pairs are listed apart.
            try:
                registered = {(e['seed'], e['layout_id']) for e in registered_holdout(evaluation.get('task'))}
            except (OSError, ValueError, KeyError):
                registered = None
            if registered is not None:
                extra = [r for r in results if (r.get('seed'), r.get('layout_id')) not in registered]
                results = [r for r in results if (r.get('seed'), r.get('layout_id')) in registered]
        report['evaluation'] = {'snapshot': evaluation.get('snapshot'), 'episodes': len(results),
                                'successes': sum(bool((r.get('external_result') or {}).get('benchmark_success'))
                                                 for r in results),
                                'unregistered': len(extra)}
    if (campaign_dir / 'knowledge').is_dir() and tasks:
        report['knowledge'] = {task: knowledge_summary(campaign_dir / 'knowledge', task) for task in tasks}
    return report


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.split('\n\n')[0])
    parser.add_argument('--campaign', required=True)
    parser.add_argument('--runs-root', default=str(HARNESS_ROOT / 'runs'))
    parser.add_argument('--json', action='store_true')
    args = parser.parse_args(argv)
    report = build(Path(args.runs_root) / args.campaign)
    if args.json:
        print(json.dumps(report, indent=2, default=str))
        return 0
    print(f"# {report['campaign']} ({report['status']})\n")
    print(markdown(report['episodes']))
    for key in ('evaluation', 'knowledge'):
        if report.get(key):
            print(f'\n{key}: ' + json.dumps(report[key], default=str))
    return 0


if __name__ == '__main__':
    sys.exit(main())
