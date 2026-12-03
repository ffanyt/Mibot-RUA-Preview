"""A small kinematic stand-in for the simulator's robot service, for offline tests.

It speaks the real service protocol (rpc_server.CommandServer), writes
recording/observations/<frame>/<camera>.png and recording/commands.jsonl like
the adapter, and supports a few scripted behaviours: an IK failure below a
height, a held object that stops the gripper, slow motions, an episode that
ends after a number of steps, and a scene colour that changes when knocked.
"""
from __future__ import annotations

import base64
import copy
import json
import math
import os
from pathlib import Path
import queue
import struct
import sys
import threading
import time
import traceback
import zlib

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / 'robot_service'))
from rpc_server import CommandServer  # noqa: E402
from evidence import Evidence  # noqa: E402
from motion_timing import (gripper_timing, mark_timing, move_timing, speed_limits,  # noqa: E402
                           waypoint_timing)

CAMERAS = ('cam_head', 'cam_left_wrist', 'cam_right_wrist')


class PhysXBrokenError(Exception):
    """Like RoboDojo's src/eval_client PhysXBrokenError: the physics of the episode has broken."""
HZ = 25.0
QUAT = [0.0, 0.0, 0.7071068, 0.7071068]


def png(width, height, rgb):
    rows = b''.join(b'\x00' + bytes(rgb) * width for _ in range(height))

    def chunk(kind, data):
        body = kind + data
        return struct.pack('>I', len(data)) + body + struct.pack('>I', zlib.crc32(body) & 0xffffffff)
    return (b'\x89PNG\r\n\x1a\n' + chunk(b'IHDR', struct.pack('>IIBBBBB', width, height, 8, 2, 0, 0, 0)) +
            chunk(b'IDAT', zlib.compress(rows)) + chunk(b'IEND', b''))


def waypoint_rejection(waypoints):
    """The adapter's check of every waypoint before a trajectory starts (translation only: fake waypoints use delta_m)."""
    limit, excess, too_long = speed_limits()['speed_m_s'], [], []
    for index, waypoint in enumerate(waypoints, 1):
        duration = float(waypoint['duration_s'])
        if not duration >= 0.04:
            raise ValueError('Waypoint duration_s must be at least .04 seconds')
        if duration > 20:
            too_long.append((index, duration))
        for arm in ('left', 'right'):
            distance = math.dist([0, 0, 0], (waypoint.get(arm) or {}).get('delta_m') or [0, 0, 0])
            if distance / duration > limit + 1e-8:
                excess.append({'waypoint': index, 'arm': arm, 'duration_s': duration, 'distance_m': round(distance, 4),
                               'angle_rad': 0.0, 'speed_m_s': round(distance / duration, 4), 'speed_rad_s': 0.0,
                               'over': ['speed_m_s'],
                               'required_duration_s': math.ceil(distance / limit * 100 - 1e-9) / 100})
    if not (excess or too_long):
        return None
    rejected = {'status': 'rejected', 'termination_reason': 'duration_exceeds_timeout' if too_long else 'exceeds_speed_limit'}
    if too_long:
        rejected.update(waypoint=too_long[0][0], required_duration_s=too_long[0][1])
    if excess:
        rejected.update(speed_excess=excess, limits={key: speed_limits()[key] for key in ('speed_m_s', 'speed_rad_s')})
    return rejected


class FakeRobot:
    def __init__(self, run_dir, task='Pour all the balls from the cup into the vase.', step_limit=None,
                 sleep_per_step=0.0, end_after_steps=None, ik_floor_m=0.5, held_object_width_m=None,
                 knock_below_m=None, record_transitions=True, stall_after_steps=None, stall_s=0.0,
                 attempt_score=0.0, physx_broken_after_steps=None, finish_error=None):
        self.run_dir = Path(run_dir)
        self.recording = self.run_dir / 'recording'
        (self.recording / 'observations').mkdir(parents=True, exist_ok=True)
        self.task, self.step_limit, self.sleep_per_step = task, step_limit, sleep_per_step
        self.end_after_steps, self.ik_floor_m = end_after_steps, ik_floor_m
        self.held_object_width_m, self.knock_below_m = held_object_width_m, knock_below_m
        self.stall_after_steps, self.stall_s = stall_after_steps, stall_s  # one pause without a step
        # Like the simulator of a development episode: score the attempt once it ends (ending is success).
        self.attempt_path = (self.run_dir / 'attempt_result.json' if os.environ.get('ROBOT_ATTEMPT_RESULT') == '1'
                             else None)
        self.attempt_score = attempt_score
        # From this step on every command and observation fails with PhysXBrokenError, as in a broken simulation.
        self.physx_broken_after_steps = physx_broken_after_steps
        self.finish_error = finish_error  # a message: finish always fails with it (a persistent service fault)
        self.state = {arm: {'tcp': {'position_m': [x, -0.207, 0.92], 'quaternion_xyzw': list(QUAT)},
                            'gripper_width_m': 0.0888}
                      for arm, x in (('left', -0.3), ('right', 0.3))}
        self.marks = {'initial': copy.deepcopy(self.state)}
        self.step, self.finished, self.ended, self.knocked = 0, False, False, False
        self.server = CommandServer('fake-token')
        self.commands = (self.recording / 'commands.jsonl').open('a')
        # Like the adapter: one line per control step (the worker watches it grow while a command runs).
        self.transitions = (self.recording / 'transitions.jsonl').open('a', buffering=1) if record_transitions \
            else None
        self.stop_event = threading.Event()
        self.thread = threading.Thread(target=self._serve, daemon=True)
        self.requests = []

    # -- lifecycle

    def start(self):
        url = self.server.start()
        self.thread.start()
        self._capture()
        path = self.run_dir / 'connection.json'
        temp = self.run_dir / 'connection.tmp'
        temp.write_text(json.dumps({'url': url, 'token': 'fake-token', 'episode_id': self.run_dir.name}))
        temp.replace(path)
        return path

    def stop(self):
        self.stop_event.set()
        self.thread.join(timeout=5)
        self.server.close()
        self.commands.close()
        if self.transitions is not None:
            self.transitions.close()

    def _serve(self):
        while not self.stop_event.is_set():
            try:
                record = self.server.next(0.05)
            except queue.Empty:
                continue
            self.requests.append(record['request'])
            try:
                result = self._execute(record)
                self.server.complete(record, result)
                if self.attempt_path and not self.attempt_path.exists() and (self.ended or self.finished):
                    self.attempt_path.write_text(json.dumps({
                        'benchmark_success': self.ended, 'score': 1.0 if self.ended else self.attempt_score,
                        'unstable': False, 'physical_steps': self.step}))
            except Exception as error:
                if record['request']['method'] not in ('describe', 'observe', 'replay', 'inspect', 'history'):
                    # Like the adapter: a failed command is kept in the command log as a fault.
                    frame = self._capture()['observation_id']
                    fault = {'command_id': record['id'], 'status': 'fault', 'termination_reason': str(error),
                             'start_observation_id': frame, 'end_observation_id': frame}
                    self.commands.write(json.dumps({'request': record['request'], 'result': fault}) + '\n')
                    self.commands.flush()
                # Like the simulator: the service reports the full traceback of a fault, then logs it.
                error = traceback.format_exc()
                self.server.complete(record, {'status': 'fault', 'error': error}, 'fault')
                with (self.run_dir / 'service_errors.log').open('a') as stream:
                    stream.write(error)

    # -- observations

    def _frame_id(self):
        return f'frame_{self.step:06d}'

    def _colour(self, camera):
        base = {'cam_head': (120, 90, 60), 'cam_left_wrist': (60, 120, 90), 'cam_right_wrist': (90, 60, 120)}[camera]
        if self.knocked:
            return (250, 20, 20)
        shade = min(255, base[0] + self.step % 50)
        return (shade, base[1], base[2])

    def _capture(self):
        oid = self._frame_id()
        folder = self.recording / 'observations' / oid
        if not folder.exists():
            folder.mkdir(parents=True)
            for camera in CAMERAS:
                (folder / f'{camera}.png').write_bytes(png(16, 12, self._colour(camera)))
            remaining = None if self.step_limit is None else max(0, self.step_limit - self.step)
            meta = {'observation_id': oid, 'control_step': self.step, 'task': self.task,
                    'robot_state': copy.deepcopy(self.state), 'step_limit': self.step_limit,
                    'physical_steps_remaining': remaining, 'episode_ended': self.ended or self.finished,
                    'return_to_initial_steps_estimate': {'sequential_total': 20},
                    'cameras': [{'name': c, 'shape': [12, 16, 3]} for c in CAMERAS]}
            (folder / 'observation.json').write_text(json.dumps(meta))
        return json.loads((folder / 'observation.json').read_text())

    def _observation(self, oid=None):
        meta = self._capture() if oid is None else json.loads(
            (self.recording / 'observations' / oid / 'observation.json').read_text())
        folder = self.recording / 'observations' / meta['observation_id']
        return {**meta, 'images': [{'camera': c, 'png_base64': base64.b64encode(
            (folder / f'{c}.png').read_bytes()).decode()} for c in CAMERAS]}

    # -- commands

    def _advance(self, steps, record):
        for _ in range(steps):
            if record['cancel'].is_set():
                return 'cancelled'
            if self.end_after_steps is not None and self.step >= self.end_after_steps:
                self.ended = True
                return 'benchmark_terminal'
            if self.stall_after_steps is not None and self.step == self.stall_after_steps:
                self.stall_after_steps = None
                time.sleep(self.stall_s)
            self._check_physics()
            self.step += 1
            if self.transitions is not None:
                self.transitions.write(json.dumps({'command_id': record['id'], 'step': self.step}) + '\n')
            if self.sleep_per_step:
                time.sleep(self.sleep_per_step)
        return None

    def _report(self, status, reason, record, start, targets=None, fraction=1.0):
        errors = {arm: {'position_m': 0.0001, 'orientation_rad': 0.0003} for arm in self.state}
        return {'status': status, 'termination_reason': reason, 'target_tcp': targets or {},
                'measured_final_state': copy.deepcopy(self.state), 'tcp_error': errors,
                'path_fraction': fraction}

    def _move(self, params, record):
        arm = params['arm']
        position = list(self.state[arm]['tcp']['position_m'])
        if params.get('delta_m') is not None:
            target = [p + d for p, d in zip(position, params['delta_m'])]
        elif params.get('position_m') is not None:
            target = list(params['position_m'])
        else:
            target = position
        distance = math.dist(position, target)
        angle = math.radians(abs(float(params.get('angle_deg', 0) or 0)))
        duration, timing = move_timing(distance, angle, float(params.get('speed_m_s', 0.2)),
                                       float(params.get('speed_rad_s', 0.5)), speed_limits())
        widths = self._motion_widths({arm: params})
        if duration > 20. or (params.get('timeout_s') is not None and duration > float(params['timeout_s'])):
            return {'status': 'rejected', 'termination_reason': 'duration_exceeds_timeout', 'timing': timing}
        before = self.step
        report = self._move_steps(arm, position, target, duration, record)
        return {**self._apply_widths(report, widths, self.step > before), 'timing': timing}

    @staticmethod
    def _motion_widths(entries):
        """Like the adapter: the gripper_width_m given with an arm motion, checked before anything moves."""
        widths = {}
        for arm, entry in entries.items():
            if isinstance(entry, dict) and entry.get('gripper_width_m') is not None:
                width = float(entry['gripper_width_m'])
                if not -0.019 <= width <= 0.088807:
                    raise ValueError('gripper_width_m outside [-0.0190, .088807]')
                widths[arm] = width
        return widths

    def _apply_widths(self, report, widths, applied):
        """The gripper part of a motion with gripper_width_m: the fingers reach the width (or stop on a held
        object) by the motion's end; a motion that took no step (applied False) leaves them unchanged."""
        if not widths:
            return report
        report['gripper'] = {}
        for arm, width in widths.items():
            if applied:
                held = self.held_object_width_m
                self.state[arm]['gripper_width_m'] = held if held is not None and width < held else max(width, 0.0)
            report['gripper'][arm] = {'target_width_m': width, 'applied': applied,
                                      'width_m': self.state[arm]['gripper_width_m']}
        report['measured_final_state'] = copy.deepcopy(self.state)
        return report

    def _move_steps(self, arm, position, target, duration, record):
        steps = max(1, int(math.ceil(duration * HZ)))
        if target[2] < self.ik_floor_m:
            halfway = [p + (t - p) * 0.5 for p, t in zip(position, target)]
            stop = self._advance(steps // 2, record)
            self.state[arm]['tcp']['position_m'] = halfway
            return self._report('partial', stop or f'ik_failed:{arm}', record, None, fraction=0.5)
        stop = self._advance(steps, record)
        self.state[arm]['tcp']['position_m'] = target
        if self.knock_below_m is not None and target[2] < self.knock_below_m:
            self.knocked = True
        if stop:
            return self._report('partial' if stop == 'benchmark_terminal' else 'cancelled', stop, record, None)
        return self._report('reached', 'trajectory_completed', record, None, {arm: {'position_m': target}})

    def _gripper(self, params, record):
        return {**self._gripper_steps(params, record), 'timing': gripper_timing(float(params.get('duration_s', 0.4)))}

    def _gripper_steps(self, params, record):
        arm, width = params['arm'], float(params['width_m'])
        stop = self._advance(max(1, int(math.ceil(float(params.get('duration_s', 0.4)) * HZ))), record)
        if self.held_object_width_m is not None and width < self.held_object_width_m:
            self.state[arm]['gripper_width_m'] = self.held_object_width_m
            report = self._report('partial', 'gripper_width_not_reached_contact_or_tracking_unknown', record, None)
        else:  # a squeeze below 0 closes the empty gripper, as on the robot
            self.state[arm]['gripper_width_m'] = max(width, 0.0)
            report = self._report('reached', 'trajectory_completed', record, None)
        if stop:
            report.update(status='partial', termination_reason=stop)
        report['gripper_width_error_m'] = abs(self.state[arm]['gripper_width_m'] - max(width, 0.0))
        return report

    def _check_physics(self):
        if self.physx_broken_after_steps is not None and self.step >= self.physx_broken_after_steps:
            raise PhysXBrokenError('PhysX broken envs detected: [0]')

    def _execute(self, record):
        request = record['request']
        method, params = request['method'], request.get('params', {})
        if method not in ('describe', 'history', 'inspect', 'replay', 'plan'):
            self._check_physics()
        if method == 'finish' and self.finish_error:
            raise RuntimeError(self.finish_error)
        if method == 'describe':
            return {'task': self.task, 'control_hz': HZ, 'step_limit': self.step_limit,
                    'benchmark_step_limit': 600, 'gripper_width_range_m': [0, 0.088807],
                    'initial_robot_state': self.marks['initial'],
                    'arms': {arm: {'joint_names': [], 'base_pose_wxyz': []} for arm in self.state}}
        if method == 'observe':
            return self._observation()
        if method == 'replay':
            return self._observation(params['observation_id'])
        if method == 'inspect':
            views = []
            for selection in params['selections']:
                oid = selection.get('observation_id')
                if oid is None:
                    entry = next(json.loads(line) for line in (self.recording / 'commands.jsonl').read_text().splitlines()
                                 if json.loads(line)['request']['id'] == selection['command_id'])
                    oid = entry['result']['start_observation_id' if selection['phase'] == 'before'
                                          else 'end_observation_id']
                camera = selection.get('camera', 'cam_head')
                data = (self.recording / 'observations' / oid / f'{camera}.png').read_bytes()
                if selection.get('region'):
                    data = png(4, 4, (1, 2, 3))
                views.append({'observation_id': oid, 'region': selection.get('region'),
                              'images': [{'camera': camera, 'png_base64': base64.b64encode(data).decode()}]})
            return {'views': views}
        if method == 'history':  # the simulator's own evidence query over the same recording
            self.commands.flush()
            return Evidence(self.recording).history(**params)
        if method == 'plan':  # a dry run: nothing moves, nothing is logged; below ik_floor_m it would stop halfway
            if self.ended or self.finished:
                return {'status': 'rejected', 'termination_reason': 'episode_already_ended'}
            if params.get('motion') != 'move':
                for waypoint in params.get('waypoints') or []:
                    self._motion_widths({arm: waypoint.get(arm) for arm in ('left', 'right') if arm in waypoint})
                rejected = waypoint_rejection(params.get('waypoints') or [])
                if rejected:
                    return {**rejected, 'moved': False}
                return {'status': 'feasible', 'planned_steps': 10, 'moved': False}
            arm = params['arm']
            position = list(self.state[arm]['tcp']['position_m'])
            target = (list(params['position_m']) if params.get('position_m') is not None else
                      [p + d for p, d in zip(position, params.get('delta_m') or [0, 0, 0])])
            duration, timing = move_timing(math.dist(position, target), 0.0, float(params.get('speed_m_s', 0.2)),
                                           float(params.get('speed_rad_s', 0.5)), speed_limits())
            steps = max(1, int(math.ceil(duration * HZ)))
            echo = {'gripper': {a: {'target_width_m': w} for a, w in self._motion_widths({arm: params}).items()}}
            echo = echo if echo['gripper'] else {}
            if target[2] < self.ik_floor_m:
                return {'status': 'would_stop', 'termination_reason': f'ik_failed:{arm}', 'path_fraction': 0.5,
                        'planned_steps': steps // 2, 'timing': timing, 'moved': False, **echo}
            return {'status': 'feasible', 'termination_reason': None, 'path_fraction': 1.0, 'planned_steps': steps,
                    'timing': timing, 'moved': False, **echo}
        start = self._capture()['observation_id']
        if method == 'finish':
            self.finished = True
            result = {'status': 'attempt_finished'}
        elif self.ended or self.finished:
            result = {'status': 'rejected', 'termination_reason': 'episode_already_ended'}
        elif method == 'move':
            result = self._move(params, record)
        elif method == 'gripper':
            result = self._gripper(params, record)
        elif method == 'hold':
            duration = float(params.get('duration_s', 1.0))
            if not 0.04 <= duration <= 8:
                raise ValueError('Hold duration outside .04..8 seconds')
            stop = self._advance(max(1, int(math.ceil(duration * HZ))), record)
            result = {**self._report('partial' if stop else 'reached', stop or 'trajectory_completed', record, None),
                      'timing': gripper_timing(duration)}
        elif method == 'move_to_mark':
            limits, joint_speed = speed_limits(), params.get('speed_rad_s')
            if joint_speed is not None and not 0 < float(joint_speed) <= limits['mark_joint_speed_rad_s']:
                raise ValueError(f"move_to_mark speed_rad_s must be in (0, {limits['mark_joint_speed_rad_s']:g}] rad/s")
            if params['arm'] not in ('left', 'right', 'both'):
                raise ValueError("move_to_mark arm must be 'left', 'right' or 'both'")
            self._advance(10, record)
            for arm in (('left', 'right') if params['arm'] == 'both' else (params['arm'],)):
                self.state[arm] = copy.deepcopy(self.marks[params['name']][arm])
            result = {**self._report('reached', 'trajectory_completed', record, None),
                      'timing': mark_timing(0.0, limits, None if joint_speed is None else float(joint_speed))[1]}
        elif method == 'mark_pose':
            if params['name'] == 'initial':
                raise ValueError('initial bookmark is reserved')
            self.marks[params['name']] = copy.deepcopy(self.state)
            result = {'bookmark': params['name'], 'state': copy.deepcopy(self.state)}
        elif method == 'trajectory':
            reports = []
            widths = [self._motion_widths({arm: waypoint.get(arm) for arm in ('left', 'right') if arm in waypoint})
                      for waypoint in params['waypoints']]
            rejected = waypoint_rejection(params['waypoints'])
            for waypoint, waypoint_widths in zip([] if rejected else params['waypoints'], widths):
                before = self.step
                stop = self._advance(max(1, int(math.ceil(float(waypoint['duration_s']) * HZ))), record)
                for arm in ('left', 'right'):
                    delta = (waypoint.get(arm) or {}).get('delta_m')
                    if delta:
                        position = self.state[arm]['tcp']['position_m']
                        self.state[arm]['tcp']['position_m'] = [p + d for p, d in zip(position, delta)]
                report = self._report('partial' if stop else 'reached', stop or 'trajectory_completed', record, None)
                report = self._apply_widths(report, waypoint_widths, self.step > before)
                report['timing'] = waypoint_timing(
                    {arm: (math.dist([0, 0, 0], (waypoint.get(arm) or {}).get('delta_m') or [0, 0, 0]), 0.0)
                     for arm in ('left', 'right') if arm in waypoint}, float(waypoint['duration_s']), speed_limits())
                reports.append(report)
                if stop:
                    break
            result = rejected or {'status': reports[-1]['status'], 'waypoint_reports': reports,
                                  'timing': [r['timing'] for r in reports]}
        else:
            raise ValueError('unsupported method ' + method)
        result.update(command_id=record['id'], start_observation_id=start,
                      end_observation_id=self._capture()['observation_id'])
        self.commands.write(json.dumps({'request': request, 'result': result}) + '\n')
        self.commands.flush()
        return result
