"""Test helper: the record of a completed official evaluation.

Seeds 1 and 2 are the evaluation environment: other seed-1/2 episodes run only with a knowledge snapshot whose
official evaluation of the task has completed. Tests that exercise such runs write that record first.
"""
import json
from pathlib import Path

from mibot_rua.holdout import registered_holdout


def record_official_evaluation(runs_root, task, snapshot):
    folder = Path(runs_root) / f'holdout_{task}_recorded_{snapshot[:8]}'
    folder.mkdir(parents=True, exist_ok=True)
    results = [{'seed': e['seed'], 'layout_id': e['layout_id'], 'status': 'completed'}
               for e in registered_holdout(task)]  # every registered episode
    (folder / 'evaluation.json').write_text(json.dumps({'official': True, 'task': task, 'snapshot': snapshot,
                                                        'results': results}))
    return folder
