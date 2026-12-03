"""The holdout episodes: the layouts of seeds 1 and 2 each task is evaluated on.

Developer code only. The model's worker never imports this module (its sandbox cannot read it, and no module the
worker loads imports it), so model code cannot read the holdout episodes from memory; mibot_rua/tasks.py, which the
worker does load, keeps only public task facts.
"""
from __future__ import annotations

import json
from pathlib import Path


def registered_holdout(task):
    """The holdout episodes of a task, in the order of mibot_rua/holdout.json: distinct (seed, layout) pairs on
    seeds 1 and 2, as {task, seed, layout_id}. An official evaluation runs all of them; its task counts as evaluated
    once all have completed."""
    data = json.loads((Path(__file__).resolve().parent / 'holdout.json').read_text())
    episodes = data.get('episodes') if isinstance(data, dict) else None
    pairs = episodes.get(task) if isinstance(episodes, dict) else None
    if (not isinstance(pairs, list) or not pairs
            or any(not isinstance(pair, list) or len(pair) != 2 for pair in pairs)
            or any(type(seed) is not int or seed not in (1, 2) for seed, _ in pairs)
            or any(type(layout) is not int or layout < 0 for _, layout in pairs)
            or len({tuple(pair) for pair in pairs}) != len(pairs)):
        raise ValueError(f'holdout.json does not hold valid holdout episodes of {task}')
    return [{'task': task, 'seed': seed, 'layout_id': layout} for seed, layout in pairs]
