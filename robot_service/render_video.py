"""Create a compact three-camera review video from one completed run."""
import argparse
import json
from pathlib import Path
import subprocess


FONT = Path('/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf')


def _camera_video(result_dir, camera):
    matches = sorted(result_dir.glob(f'episode_*_{camera}_*.mp4'))
    if len(matches) != 1:
        raise ValueError(f'Expected one {camera} video in {result_dir}, found {len(matches)}')
    return matches[0]


def render(run_dir, repo, ffmpeg='ffmpeg', runner=subprocess.run):
    run_dir = Path(run_dir).resolve()
    repo = Path(repo).resolve()
    result_path = run_dir / 'result.json'
    if not result_path.is_file():
        return None
    result = json.loads(result_path.read_text())
    official = Path(result['official_result_dir'])
    result_dir = official if official.is_absolute() else repo / official
    inputs = [_camera_video(result_dir, name) for name in
              ('cam_head', 'cam_left_wrist', 'cam_right_wrist')]
    outcome = 'SUCCESS' if result.get('benchmark_success') else 'FAIL'
    steps = result.get('physical_steps', '?')
    limit = result.get('step_limit') or result.get('benchmark_step_limit') or '?'
    run_meta = json.loads((run_dir / 'run.json').read_text()) if (run_dir / 'run.json').is_file() else {}
    model = run_meta.get('model') or 'unknown model'
    effort = run_meta.get('reasoning_effort')
    model_label = model + (f' {effort}' if effort else '')
    title = f"RoboDojo {run_meta.get('task', 'task')} | {model_label} | {outcome} | steps {steps}/{limit}"
    font = f":fontfile={FONT}" if FONT.is_file() else ''
    graph = (
        "[0:v]scale=852:640,drawtext=text='HEAD':x=12:y=12:fontsize=24:"
        f"fontcolor=white:box=1:boxcolor=black@0.65{font},pad=1280:720:0:80:black[base];"
        "[1:v]scale=428:320,drawtext=text='LEFT WRIST':x=12:y=12:fontsize=20:"
        f"fontcolor=white:box=1:boxcolor=black@0.65{font}[left];"
        "[2:v]scale=428:320,drawtext=text='RIGHT WRIST':x=12:y=12:fontsize=20:"
        f"fontcolor=white:box=1:boxcolor=black@0.65{font}[right];"
        "[base][left]overlay=852:80[tmp];[tmp][right]overlay=852:400,"
        f"drawtext=text='{title}':x=24:y=25:fontsize=26:fontcolor=white{font}[out]"
    )
    output = run_dir / 'review.mp4'
    command = [str(ffmpeg), '-y']
    for path in inputs:
        command.extend(['-i', str(path)])
    command.extend(['-filter_complex', graph, '-map', '[out]', '-an', '-c:v', 'libx264',
                    '-preset', 'medium', '-crf', '20', '-pix_fmt', 'yuv420p',
                    '-movflags', '+faststart', '-shortest', str(output)])
    runner(command, check=True, stdout=subprocess.DEVNULL, stderr=subprocess.PIPE)
    return output


def main():
    parser = argparse.ArgumentParser(description='Render a three-camera RoboDojo review video')
    parser.add_argument('run_dir')
    parser.add_argument('--repo', required=True)
    parser.add_argument('--ffmpeg', default='ffmpeg')
    args = parser.parse_args()
    output = render(args.run_dir, args.repo, args.ffmpeg)
    if output is None:
        raise SystemExit('Run has no result.json yet')
    print(output)


if __name__ == '__main__':
    main()
