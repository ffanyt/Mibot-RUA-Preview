import hashlib
import json
import sys
from pathlib import Path
from types import SimpleNamespace
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from task_catalog import discover, layouts, resolve, select_layout


@pytest.fixture
def repo(tmp_path):
    root = tmp_path / 'repo'
    code = root / 'task/RoboDojo'
    (code / 'tasks').mkdir(parents=True)
    (code / 'config').mkdir()
    for task in ['previously_unseen_task', 'previously_unseen_task_random', 'missing_assets']:
        (code / 'tasks' / (task + '.py')).write_text('raise RuntimeError("must not import task code")')
        (code / 'config' / (task + '.yml')).write_text('fixture: true')
    folder = root / 'Assets/Eval_Layout/RoboDojo/arx_x5/0'
    folder.mkdir(parents=True)
    for suffix in [2, 10]:
        (folder / f'previously_unseen_task_{suffix}.json').write_text(json.dumps({'fixture': suffix}))
    (folder / 'previously_unseen_task_random_0.json').write_text('{}')
    return root


def test_new_tasks_require_no_harness_edits_and_resources_are_reported_separately(repo):
    assert 'previously_unseen_task' in discover(repo)
    assert len(layouts(repo, 'previously_unseen_task')) == 2
    assert layouts(repo, 'missing_assets') == []
    selection = resolve(repo, 'previously_unseen_task', layout_id=1)
    assert selection['layout_path'].endswith('_10.json')
    assert selection['layout_sha256'] == hashlib.sha256(layouts(repo, 'previously_unseen_task')[1].read_bytes()).hexdigest()
    with pytest.raises(FileNotFoundError): resolve(repo, 'missing_assets')
    with pytest.raises(ValueError): resolve(repo, '../escape')
    with pytest.raises(ValueError): resolve(repo, 'not_in_upstream')
    with pytest.raises(FileNotFoundError): resolve(repo, 'previously_unseen_task', layout_id=2)


def test_native_selection_keeps_layout_identity_and_rejects_changed_or_excluded_data(repo):
    files = layouts(repo, 'previously_unseen_task')
    manager = SimpleNamespace(seed_info={i: {'scene_layout': str(p)} for i,p in enumerate(files)},
                              seed_list=[0,1], st_idx=0, ed_idx=2, idx=0)
    expected = hashlib.sha256(files[1].read_bytes()).hexdigest()
    select_layout(manager, 1, expected)
    assert manager.seed_list == [1] and manager.ed_idx == 1 and manager.idx == 0
    assert manager.seed_info[1]['scene_layout'] == str(files[1])
    with pytest.raises(ValueError): select_layout(manager, 0, expected)
    files[1].write_text('{"modified":true}')
    with pytest.raises(ValueError): select_layout(manager, 1, expected)

