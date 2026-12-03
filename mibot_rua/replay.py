"""Command replay for same-layout resets.

The motion commands of a finished development episode are submitted again, in
order, up to a chosen command. After each one the robot state and the RGB are
compared with the source episode at the same point; any difference beyond the
tolerances stops the replay and hands the scene to the model as it is.
"""
from __future__ import annotations

import hashlib
import json
import math
from pathlib import Path

REPLAY_METHODS = ('move', 'gripper', 'move_to_mark', 'trajectory', 'mark_pose', 'hold')
CAMERAS = ('cam_head', 'cam_left_wrist', 'cam_right_wrist')
TOLERANCE = {'position_m': 0.005, 'orientation_rad': 0.05, 'gripper_m': 0.003}
# Image checks at 160x120, calibrated on a real replay of the smoke test (mibot_rua/smoke.py): render noise changed
# no pixel by more than 0.016 (max channel difference, 0..1), while closing a gripper changed
# 15% of the wrist image by more than 0.1. A replay stops when the share of pixels changed by
# more than PIXEL_CHANGE exceeds CHANGED_SHARE (a displaced cup or a few balls), or when the
# mean difference exceeds MEAN_THRESHOLD (global changes).
IMAGE_SIZE = (160, 120)
PIXEL_CHANGE = 0.1
CHANGED_SHARE = {'cam_head': 0.002, 'cam_left_wrist': 0.004, 'cam_right_wrist': 0.004}
MEAN_THRESHOLD = {'cam_head': 0.04, 'cam_left_wrist': 0.08, 'cam_right_wrist': 0.08}


def frame_number(observation_id):
    try:
        return int(str(observation_id).rsplit('_', 1)[1])
    except (IndexError, ValueError):
        return None


def load_plan(source_dir, replay_to):
    """Motion commands of the source run up to and including replay_to.

    Commands that were refused or faulted without moving (status rejected or fault,
    no physical steps) are skipped. A faulted or cancelled command that did move
    cannot be reproduced, so the plan ends just before it and `cut` says why.
    Returns (plan, sha256 of the command log, cut).
    """
    path = Path(source_dir) / 'recording' / 'commands.jsonl'
    from mibot_rua.knowledge.store import jsonl_lines
    rows = [json.loads(line) for line in jsonl_lines(path.read_text())]
    plan, cut = [], None
    for row in rows:
        request, result = row['request'], row.get('result') or {}
        target = replay_to in (request.get('id'), result.get('command_id'))
        if request.get('method') in REPLAY_METHODS and cut is None:
            status = result.get('status')
            start, end = frame_number(result.get('start_observation_id')), frame_number(result.get('end_observation_id'))
            moved = start is None or end is None or end > start  # an unknown end may have moved
            if status in ('fault', 'cancelled') and moved:
                cut = (f"source command {request.get('id')} ({request['method']}) ended as {status} part-way through "
                       'its motion')
            elif status not in ('fault', 'rejected', 'cancelled'):
                plan.append(row)
        if target:
            if request.get('method') not in REPLAY_METHODS:
                raise ValueError(f'{replay_to} is not a motion command')
            return plan, hashlib.sha256(path.read_bytes()).hexdigest(), cut
    raise ValueError(f'command {replay_to} is not in the source run')


def final_state(result):
    """Measured state after a command; for a trajectory, after its last waypoint."""
    if result.get('measured_final_state') is not None:
        return result['measured_final_state']
    reports = result.get('waypoint_reports') or []
    return reports[-1].get('measured_final_state') if reports else None


def quaternion_angle(a, b):
    dot = abs(sum(float(x) * float(y) for x, y in zip(a, b)))
    return 2 * math.acos(min(1.0, dot))


def state_difference(expected, actual):
    """Largest TCP position, orientation and gripper differences over both arms."""
    worst = {'position_m': 0.0, 'orientation_rad': 0.0, 'gripper_m': 0.0}
    for arm, target in (expected or {}).items():
        state = (actual or {}).get(arm)
        if not state:
            continue
        a, b = target.get('tcp') or {}, state.get('tcp') or {}
        if a.get('position_m') and b.get('position_m'):
            worst['position_m'] = max(worst['position_m'], math.dist(a['position_m'], b['position_m']))
        if a.get('quaternion_xyzw') and b.get('quaternion_xyzw'):
            worst['orientation_rad'] = max(worst['orientation_rad'],
                                           quaternion_angle(a['quaternion_xyzw'], b['quaternion_xyzw']))
        if target.get('gripper_width_m') is not None and state.get('gripper_width_m') is not None:
            worst['gripper_m'] = max(worst['gripper_m'], abs(target['gripper_width_m'] - state['gripper_width_m']))
    return worst


def image_difference(path_a, path_b, size=IMAGE_SIZE):
    """(mean difference, share of pixels changed by more than PIXEL_CHANGE) of two images, both in 0..1.

    Per pixel, the largest of the three channel differences is used, after downscaling to size.
    """
    from PIL import Image, ImageChops
    with Image.open(path_a) as a, Image.open(path_b) as b:
        a = a.convert('RGB').resize(size, Image.BILINEAR)
        b = b.convert('RGB').resize(size, Image.BILINEAR)
    red, green, blue = ImageChops.difference(a, b).split()
    largest = ImageChops.lighter(ImageChops.lighter(red, green), blue)
    histogram = largest.histogram()
    pixels = size[0] * size[1]
    mean = sum(level * count for level, count in enumerate(histogram)) / (255.0 * pixels)
    changed = sum(histogram[int(PIXEL_CHANGE * 255) + 1:]) / pixels
    return mean, changed


def compare(source_dir, run_dir, expected, actual):
    """Reasons the replayed command diverged from the source, with the measured differences."""
    reasons, measured = [], {}
    if actual.get('status') != expected.get('status'):
        reasons.append(f"status {actual.get('status')} instead of {expected.get('status')}")
    expected_state, actual_state = final_state(expected), final_state(actual)
    if expected_state is not None:
        difference = state_difference(expected_state, actual_state)
        measured.update({key: round(value, 5) for key, value in difference.items()})
        for key, limit in TOLERANCE.items():
            if difference[key] > limit:
                reasons.append(f'{key} differs by {difference[key]:.4f} (limit {limit})')
    source_frame, frame = expected.get('end_observation_id'), actual.get('end_observation_id')
    for camera in CAMERAS:
        a = Path(source_dir) / 'recording' / 'observations' / str(source_frame) / f'{camera}.png'
        b = Path(run_dir) / 'recording' / 'observations' / str(frame) / f'{camera}.png'
        if not (source_frame and frame and a.is_file() and b.is_file()):
            reasons.append(f'cannot compare {camera}: a frame is missing')
            continue
        mean, changed = image_difference(a, b)
        measured[camera] = {'mean': round(mean, 4), 'changed': round(changed, 4)}
        if changed > CHANGED_SHARE[camera] or mean > MEAN_THRESHOLD[camera]:
            reasons.append(f'{camera} image differs: {changed:.1%} of pixels changed visibly '
                           f'(limit {CHANGED_SHARE[camera]:.1%}), mean difference {mean:.3f}')
    return reasons, measured


def initial_state(folder, frame):
    path = Path(folder) / 'recording' / 'observations' / frame / 'observation.json'
    return json.loads(path.read_text()).get('robot_state') if path.is_file() else None


def replay(robot, source_dir, run_dir, replay_to, source_run):
    """Replay up to replay_to; returns a report (it never raises for a divergence).

    Nothing is submitted unless the fresh scene first matches the source episode's initial scene
    (robot state and the three cameras), so an object displaced at reset is not run into.
    """
    plan, digest, cut = load_plan(source_dir, replay_to)
    report = {'source': source_run, 'replay_to': replay_to, 'source_commands_sha256': digest,
              'planned': len(plan), 'replayed': 0, 'stopped': False, 'reason': None, 'commands': [],
              'differences': [], 'source_frame': None, 'frame': None}
    start = 'frame_000000'
    reasons, measured = compare(source_dir, run_dir,
                                {'status': None, 'measured_final_state': initial_state(source_dir, start),
                                 'end_observation_id': start},
                                {'status': None, 'measured_final_state': initial_state(run_dir, start),
                                 'end_observation_id': start})
    report['initial'] = measured
    if reasons:
        report.update(stopped=True, reason='the initial scene differs from the source episode, so nothing was '
                                           'replayed: ' + '; '.join(reasons), source_frame=start, frame=start)
        return report
    for row in plan:
        request, expected = row['request'], row['result']
        try:
            actual = robot.call(request['method'], **(request.get('params') or {}))
        except Exception as exc:  # the service refused or faulted; the scene is handed over as it is
            report.update(stopped=True, reason=f"{request['method']} failed: {type(exc).__name__}: {exc}"[:500])
            break
        report['replayed'] += 1
        report['commands'].append({'source': request.get('id'), 'replayed': actual.get('command_id'),
                                   'method': request['method']})
        if request['method'] == 'mark_pose':
            continue
        reasons, measured = compare(source_dir, run_dir, expected, actual)
        report['differences'].append({'command': request.get('id'), **measured})
        report['source_frame'] = expected.get('end_observation_id')
        report['frame'] = actual.get('end_observation_id')
        if reasons:
            report.update(stopped=True, reason=f"after {request.get('id')} ({request['method']}): " +
                          '; '.join(reasons))
            break
    if cut and not report['stopped']:
        report.update(stopped=True, reason=cut + '; it and the commands after it were not replayed')
    return report


def note(report):
    """The replay summary the model reads in its first message."""
    done = f"replayed {report['replayed']} of {report['planned']} motion commands from {report['source']}"
    if report['stopped']:
        text = (f"Before this episode began, the harness {done} and stopped early: {report['reason']}. The scene "
                'may differ from the source episode; check it carefully.')
    else:
        text = (f"Before this episode began, the harness {done}, up to {report['replay_to']}, and each step "
                'matched the source episode within tolerance.')
    if report.get('source_frame'):
        text += (f" The source episode's images at the same point ({report['source']}:{report['source_frame']}) "
                 'follow the current images for comparison.')
    return text
