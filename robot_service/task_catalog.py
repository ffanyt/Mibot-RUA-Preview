"""Discover task/data inputs without importing Isaac Sim or task logic."""
import hashlib
import json
import re
from pathlib import Path


def task_name(value):
    if not isinstance(value, str) or not re.fullmatch(r'[A-Za-z][A-Za-z0-9_]*', value):
        raise ValueError('Invalid task identifier')
    return value


def discover(repo):
    root = Path(repo) / 'task/RoboDojo'
    if not (root / 'tasks').is_dir(): raise FileNotFoundError('RoboDojo task directory is missing')
    return sorted(p.stem for p in (root / 'tasks').glob('*.py')
                  if not p.stem.startswith('_') and (root / 'config' / (p.stem + '.yml')).is_file())


def layouts(repo, task, seed=0, embodiment='arx_x5'):
    task_name(task)
    task_name(embodiment)
    if type(seed) is not int or seed < 0: raise ValueError('seed must be a nonnegative integer')
    root = Path(repo) / 'Assets/Eval_Layout/RoboDojo' / embodiment / str(seed)
    pattern = re.compile(re.escape(task) + r'_\d+\.json')
    return sorted((p for p in root.glob('*.json') if pattern.fullmatch(p.name)),
                  key=lambda p: int(p.stem.rsplit('_', 1)[1]))


def resolve(repo, task, seed=0, layout_id=0):
    task_name(task)
    if task not in discover(repo): raise ValueError('Task implementation/config not found: ' + task)
    if type(layout_id) is not int or layout_id < 0: raise ValueError('layout_id must be nonnegative')
    files = layouts(repo, task, seed)
    if layout_id >= len(files):
        raise FileNotFoundError(f'{task}: {len(files)} installed layouts for seed {seed}; '
                                f'layout_id {layout_id} is unavailable. Install the official task assets/layouts.')
    path = files[layout_id].resolve()
    data = path.read_bytes()
    json.loads(data)  # Reject unresolved Git-LFS pointers and damaged JSON before GPU startup.
    return {'task': task, 'seed': seed, 'layout_id': layout_id, 'layout_path': str(path),
            'layout_sha256': hashlib.sha256(data).hexdigest(), 'installed_layouts': len(files),
            'embodiment': 'arx_x5', 'status': 'layout_present',
            'note': 'Task code and layout exist; referenced assets and physical compatibility still require a smoke test.'}


def select_layout(manager, layout_id, expected_sha256):
    """Narrow the native evaluator queue; preserve native layout IDs and content."""
    if layout_id not in manager.seed_info or layout_id not in manager.seed_list:
        raise ValueError('Selected native layout ID unavailable or already excluded')
    path = Path(manager.seed_info[layout_id]['scene_layout'])
    if hashlib.sha256(path.read_bytes()).hexdigest() != expected_sha256:
        raise ValueError('Selected layout changed after run preparation')
    manager.seed_list = [layout_id]
    manager.st_idx, manager.ed_idx, manager.idx = 0, 1, 0
    manager._current_batch_seeds = None
