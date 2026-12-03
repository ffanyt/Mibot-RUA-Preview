import json
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from render_video import render


def test_render_builds_three_camera_command_without_shell(tmp_path):
    repo = tmp_path / 'repo'; run = tmp_path / 'run'; official = repo / 'eval' / 'episode'
    official.mkdir(parents=True);run.mkdir()
    for camera in ('cam_head', 'cam_left_wrist', 'cam_right_wrist'):
        (official / f'episode_0000000_{camera}_fail.mp4').write_bytes(b'fixture')
    (run / 'result.json').write_text(json.dumps({'official_result_dir': 'eval/episode',
        'benchmark_success': False, 'physical_steps': 300, 'step_limit': 300}))
    (run / 'run.json').write_text(json.dumps({'task': 'deposit_coin', 'model': 'gpt-6-astra',
        'reasoning_effort': 'xhigh'}))
    calls=[]
    def runner(command, **kwargs):
        calls.append((command,kwargs));(run/'review.mp4').write_bytes(b'rendered')
    assert render(run, repo, '/opt/ffmpeg', runner) == run/'review.mp4'
    command,kwargs=calls[0]
    assert command[0]=='/opt/ffmpeg'
    assert sum(str(x).endswith('.mp4') for x in command)==4
    assert 'RoboDojo deposit_coin' in command[command.index('-filter_complex')+1]
    assert kwargs['check'] is True


def test_render_skips_unfinished_run(tmp_path):
    assert render(tmp_path/'missing', tmp_path, runner=lambda *_a,**_k: None) is None
