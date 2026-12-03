import json
import sys
import math
import threading
from pathlib import Path
import numpy as np
import pytest
from scipy.spatial.transform import Rotation

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from geometry import tcp_from_link, link_from_tcp, make_target, errors, return_steps_estimate
from rpc_server import CommandServer
from robot_sdk import Robot, Gripper, Arm
from episode_budget import configure_budget, budget_observation


@pytest.mark.parametrize('mode,limit,compatible', [
    ('exploration', None, False), ('benchmark', 300, True)])
def test_budget_boundary_and_json_contract(mode, limit, compatible):
    from types import SimpleNamespace
    env = SimpleNamespace(step_lim=300)
    policy = configure_budget(env, mode)
    # These are RoboDojo's action-stop and episode-stop comparisons. Verify
    # the official boundary and a much later step without touching the step counter.
    assert env.step_lim == (float('inf') if limit is None else limit)
    observation = budget_observation(policy, 301)
    assert observation['physical_steps_remaining'] == (None if limit is None else max(0, limit - 301))
    assert observation['benchmark_step_limit'] == 300
    assert observation['benchmark_compatible'] is compatible
    assert observation['step_limit'] == limit
    assert observation['step_limit_multiplier'] == (None if limit is None else limit / 300)
    json.dumps(observation, allow_nan=False)


def test_bounded_exploration_has_a_real_step_limit():
    from types import SimpleNamespace
    env = SimpleNamespace(step_lim=300)
    policy = configure_budget(env, 'exploration', 600)
    assert env.step_lim == policy['step_limit'] == 600
    assert policy['benchmark_compatible'] is False
    assert budget_observation(policy, 599)['physical_steps_remaining'] == 1
    with pytest.raises(ValueError):
        configure_budget(env, 'benchmark', 600)
    with pytest.raises(ValueError):
        configure_budget(env, 'feasibility')


def test_tcp_rotation_keeps_contact_center():
    offset = [.145, 0, -.00144]
    link = [.2, -.1, 1., 1, 0, 0, 0]
    start = tcp_from_link(link, offset)
    target = make_target(start, {'rotation_axis': 'z', 'angle_deg': 90, 'frame': 'world'}, [0, 0, 0, 1])
    new_link = link_from_tcp(target, offset)
    end = tcp_from_link(new_link, offset)
    assert np.allclose(end['position_m'], start['position_m'])
    assert np.linalg.norm(new_link[:3] - link[:3]) > .1
    assert errors(end, target)[1] < 1e-10


def test_tcp_local_delta_uses_start_orientation():
    start = {'position_m': [0, 0, 0], 'quaternion_xyzw': Rotation.from_euler('z', 90, degrees=True).as_quat()}
    target = make_target(start, {'delta_m': [.01, 0, 0], 'frame': 'tcp'}, [0, 0, 0, 1])
    assert np.allclose(target['position_m'], [0, .01, 0], atol=1e-10)


@pytest.mark.parametrize('value', [[0, 0, float('nan')], [0, 0], [0, 0, float('inf')]])
def test_invalid_motion_is_rejected(value):
    with pytest.raises(ValueError):
        make_target({'position_m': [0, 0, 0], 'quaternion_xyzw': [0, 0, 0, 1]}, {'delta_m': value}, [0, 0, 0, 1])


def test_idempotency_and_cancel_before_execution():
    server = CommandServer('test')
    payload = {'id': 'one', 'method': 'move', 'params': {'delta_m': [0, 0, .01]}}
    server.dispatch('/submit', payload)
    server.dispatch('/submit', payload)
    assert server.jobs.qsize() == 1
    with pytest.raises(ValueError): server.dispatch('/submit', {**payload, 'method': 'finish'})
    server.dispatch('/cancel', {'id': 'one'})
    record = server.next()
    assert record['cancel'].is_set()
    server.http.server_close()


def test_sdk_numpy_motion_is_sent_and_local_serialization_failure_is_not_uncertain(monkeypatch):
    robot = Robot({'url': 'http://fixture.invalid', 'token': 'fixture'})
    submitted = []
    monkeypatch.setattr(robot, '_http', lambda path, body:
                        submitted.append((path, body)) or {'id': body['id'], 'status': 'queued'})
    quaternion = Rotation.from_euler('y', 90, degrees=True).as_quat()
    robot.submit('move', arm='left', position_m=np.array([-.3, -.1, .9]),
                 quaternion_xyzw=quaternion, speed_m_s=np.float64(.1))
    assert submitted[0][0] == '/submit'
    assert submitted[0][1]['params']['position_m'] == [-.3, -.1, .9]
    assert submitted[0][1]['params']['quaternion_xyzw'] == quaternion.tolist()
    assert submitted[0][1]['params']['speed_m_s'] == .1

    fresh = Robot({'url': 'http://fixture.invalid', 'token': 'fixture'})
    monkeypatch.setattr(fresh, '_http', lambda *a: pytest.fail('No HTTP request should be sent'))
    with pytest.raises(ValueError, match='no request was submitted'):
        fresh.submit('move', arm='left', position_m=object())
    assert fresh.active_command is None and fresh.active_request is None
    with pytest.raises(ValueError, match='no request was submitted'):
        fresh.submit('move', arm='left', position_m=[0, 0, float('nan')])
    assert fresh.active_command is None


def test_gripper_uses_backend_capability_not_x5_width():
    class OtherRobot:
        def describe(self): return {'arms': {'left': {'gripper_width_range_m': [.002, .12]}}}
        def call(self, method, **params): return params
    gripper = Gripper(OtherRobot(), 'left')
    assert gripper.open()['width_m'] == .12
    assert gripper.close()['width_m'] == .002


def test_adjust_converts_actor_selected_units_and_rejects_large_coupled_motion():
    class FakeRobot:
        def __init__(self): self.calls = []
        def call(self, method, **params):
            self.calls.append((method, params))
            return method, params
    fake = FakeRobot()
    arm = Arm(fake, 'right')
    method, params = arm.adjust(delta_mm=[1.5, -2, 0], rotation_axis='z', angle_deg=1.25,
                                frame='tcp', speed_mm_s=12, speed_deg_s=15, timeout_s=5)
    assert method == 'move'
    assert params['arm'] == 'right' and params['frame'] == 'tcp'
    assert params['delta_m'] == pytest.approx([.0015, -.002, 0])
    assert params['angle_deg'] == pytest.approx(1.25)
    assert params['speed_m_s'] == pytest.approx(.012)
    assert params['speed_rad_s'] == pytest.approx(np.deg2rad(15))
    assert params['timeout_s'] == 5
    with pytest.raises(ValueError, match='translate or rotate'):
        arm.adjust()
    with pytest.raises(ValueError, match='requires rotation_axis'):
        arm.adjust(angle_deg=1)
    before = len(fake.calls)
    with pytest.raises(ValueError, match='no request was submitted'):
        arm.adjust(delta_mm=[0, 0, -30], rotation_axis='x', angle_deg=-40, frame='world')
    assert len(fake.calls) == before
    arm.adjust(delta_mm=[0, 0, -10], rotation_axis='x', angle_deg=-10, frame='world')
    assert len(fake.calls) == before + 1
    arm.move_by(dz_m=-.03)
    arm.rotate_by('x', -40, frame='world')
    assert len(fake.calls) == before + 3


def test_visual_state_exposes_only_master_gripper_measurement():
    from types import SimpleNamespace
    from robodojo_adapter import RoboDojoAdapter

    class RobotManager:
        def get_real_endpose(self, robot): return {0: np.array([0., 0., 0., 1., 0., 0., 0.])}
        def get_end_effector_real_val(self, robot): return {0: np.array([.012, .018])}
        def get_joint(self, robot): return {0: np.zeros(6)}

    adapter = RoboDojoAdapter.__new__(RoboDojoAdapter)
    adapter.rm = RobotManager()
    adapter.arms = {'left': SimpleNamespace()}
    adapter.offset = [0., 0., 0.]
    adapter.width_zero = .000807
    adapter.grips = {'left': 0.}

    state = adapter.state()['left']
    assert 'finger_positions_m' not in state
    assert state['gripper_position_measured_m'] == pytest.approx(.012)
    assert state['gripper_width_m'] == pytest.approx(.024807)
    assert 'single measured master joint' in state['gripper_width_source']


def test_tracking_error_names_the_joint_that_stays_behind_its_command():
    """A joint held short of its command (here joint3 at -0.034 rad) keeps the tool from following the path:
    the stop reports that joint with its commanded and measured values, only for the arm off its path."""
    from types import SimpleNamespace
    from robodojo_adapter import RoboDojoAdapter, largest_joint_lag

    names = [f'joint{i}' for i in range(1, 7)]
    arms = {'left': SimpleNamespace(arm_joints_name=names), 'right': SimpleNamespace(arm_joints_name=names)}
    quat = [0., 0., .7071068, .7071068]
    tcp = {'left': [-.3, -.207, .92], 'right': [.3, -.207, .92]}
    joints = {a: np.zeros(6) for a in arms}
    calls = {'right': 0}

    def solve_ik(target_pose, env_idx, robot):
        if robot is arms['left']:
            return {'status': 'Success', 'joint_value': [0.] * 6}
        calls['right'] += 1
        return {'status': 'Success', 'joint_value': [.01 * calls['right'], 0., -.02 * calls['right'], 0., 0., 0.]}

    def state():
        return {a: {'tcp': {'position_m': list(tcp[a]), 'quaternion_xyzw': quat},
                    'joint_positions_rad': joints[a].tolist()} for a in arms}

    hold = {'joint3': True}

    def step(qs, command_id):
        for a, q in qs.items():
            joints[a] = np.array(q, dtype=float)  # a copy: the command itself must stay as sent
        if hold['joint3']:  # held near -0.034 rad, creeping 1 mrad a step; the tool stays where it was
            joints['right'][2] = max(joints['right'][2], -.030 - .001 * calls['right'])

    adapter = RoboDojoAdapter.__new__(RoboDojoAdapter)
    adapter.hz, adapter.offset, adapter.arms = 25., [0., 0., 0.], arms
    adapter.env = SimpleNamespace(end_flag=[False])
    adapter.rm = SimpleNamespace(solve_ik=solve_ik)
    adapter.state, adapter._step = state, step
    targets = {'left': {'position_m': tcp['left'], 'quaternion_xyzw': quat},
               'right': {'position_m': [.3, -.207, .80], 'quaternion_xyzw': quat}}
    result = adapter._trajectory(targets, 1., {'cancel': threading.Event(), 'id': 'c1'})

    assert result['termination_reason'] == 'tracking_error'
    assert result['path_fraction'] == pytest.approx(.2)  # after the 5th of 25 steps the tool is 2.4 cm off the path
    # The reading after the stopping step (-0.035), not the one before it (-0.034).
    assert result['tracking_lag'] == {'right': {'joint': 'joint3', 'commanded_rad': -.1, 'measured_rad': -.035}}
    json.dumps(result)

    # Every joint follows its command but the tool still leaves the path: no joint is named.
    hold['joint3'], calls['right'] = False, 0
    joints['right'] = np.zeros(6)
    result = adapter._trajectory(targets, 1., {'cancel': threading.Event(), 'id': 'c2'})
    assert result['termination_reason'] == 'tracking_error' and 'tracking_lag' not in result

    targets['right'] = targets['left'] = {'position_m': tcp['left'], 'quaternion_xyzw': quat}
    tcp['right'] = tcp['left']
    assert 'tracking_lag' not in adapter._trajectory(targets, .2, {'cancel': threading.Event(), 'id': 'c3'})
    assert largest_joint_lag(names, [.1, .5, 0], [.1, .2, .05]) == {
        'joint': 'joint2', 'commanded_rad': .5, 'measured_rad': .2}
    assert largest_joint_lag(names, [.1, .5, 0], [.1, .495, .004]) is None


class _PlanFixture:
    """An adapter with a scripted IK solver: the right arm's joints move 0.01 rad per call (joint 3 the other way),
    the left arm's stay put; fail_at / jump_at pick a right-arm call (1-based) that fails or jumps."""

    def __init__(self, fail_at=None, jump_at=None):
        from types import SimpleNamespace
        from robodojo_adapter import RoboDojoAdapter
        from motion_timing import speed_limits
        self.names = [f'joint{i}' for i in range(1, 7)]
        self.quat = [0., 0., .7071068, .7071068]
        self.tcp = {'left': [-.3, -.207, .92], 'right': [.3, -.207, .92]}
        self.joints = {a: [0.] * 6 for a in self.tcp}
        self.seeds, self.calls = [], 0
        fixture = self

        class Planner:
            def solve_ik_to_joint(self, seed, pose, real_robot_pose):
                if pose[0] < 0:  # the left arm holds still
                    return {'status': 'Success', 'joint_value': list(seed)}
                fixture.calls += 1
                fixture.seeds.append(list(seed))
                if fixture.calls == fail_at:
                    return {'status': 'Fail'}
                step = .5 if fixture.calls == jump_at else .01
                return {'status': 'Success', 'joint_value': [seed[0] + step, 0., seed[2] - step, 0., 0., 0.]}

        origin = [0., 0., 0., 1., 0., 0., 0.]
        adapter = RoboDojoAdapter.__new__(RoboDojoAdapter)
        adapter.arms = {a: SimpleNamespace(robot_name='x5', arm_joints_name=self.names, entity_origin_pose=origin)
                        for a in self.tcp}
        adapter.hz, adapter.offset, adapter.limits = 25., [0., 0., 0.], speed_limits()
        adapter.env, adapter.finish_requested = SimpleNamespace(end_flag=[False]), False
        adapter.rm = SimpleNamespace(ik_solver={'x5': Planner()})
        adapter.state = lambda: {a: {'tcp': {'position_m': list(self.tcp[a]), 'quaternion_xyzw': self.quat},
                                     'joint_positions_rad': list(self.joints[a])} for a in self.tcp}

        def no_motion(*args, **kwargs):
            raise AssertionError('a dry run must not step, capture or log')
        adapter._step = adapter.capture = no_motion
        adapter.commands = SimpleNamespace(write=no_motion)
        self.adapter = adapter

    def plan(self, **params):
        record = {'id': 'p1', 'request': {'method': 'plan', 'params': params}, 'cancel': threading.Event()}
        return self.adapter.execute(record)


def test_a_dry_run_reports_the_steps_a_move_would_take_without_moving():
    fx = _PlanFixture()
    result = fx.plan(motion='move', arm='right', position_m=[.3, -.207, .82], speed_m_s=.1)
    assert (result['status'], result['termination_reason'], result['path_fraction']) == ('feasible', None, 1.)
    steps = int(np.ceil((.92 - .82) / .1 * 25))  # 10 cm at 0.1 m/s, rounded up as an executed move rounds it (26)
    assert result['planned_steps'] == steps == len(fx.seeds) and result['timing']['set_by'] == 'translation'
    assert result['moved'] is False and 'cannot predict contact' in result['checks']
    # Each step is seeded with the joints planned for the step before, as an executed motion seeds with the
    # joints it has just reached.
    assert fx.seeds[0] == [0.] * 6 and all(s[0] == pytest.approx(.01 * i) for i, s in enumerate(fx.seeds))
    joint_range = result['planned_joint_range_rad']['right']
    assert joint_range['joints'][2] == 'joint3'
    assert joint_range['max'][0] == pytest.approx(.01 * steps) and joint_range['min'][2] == pytest.approx(-.01 * steps)
    assert result['planned_joint_range_rad']['left']['max'] == [0.] * 6
    json.dumps(result)


def test_a_dry_run_names_where_the_path_would_stop():
    result = _PlanFixture(fail_at=6).plan(motion='move', arm='right', position_m=[.3, -.207, .82], speed_m_s=.1)
    assert (result['status'], result['termination_reason']) == ('would_stop', 'ik_failed:right')
    assert result['planned_steps'] == 5 and result['path_fraction'] == pytest.approx(5 / np.ceil((.92 - .82) / .1 * 25))
    result = _PlanFixture(jump_at=3).plan(motion='move', arm='right', position_m=[.3, -.207, .82], speed_m_s=.1)
    assert result['termination_reason'] == 'joint_jump_or_speed_limit:right' and result['planned_steps'] == 2
    result = _PlanFixture().plan(motion='move', arm='right', position_m=[.3, -.207, .82], speed_m_s=.1, timeout_s=.5)
    assert (result['status'], result['termination_reason'], result['moved']) == (
        'rejected', 'duration_exceeds_timeout', False)
    with pytest.raises(ValueError, match='Speed exceeds'):
        _PlanFixture().plan(motion='move', arm='right', delta_m=[0, 0, -.1], speed_m_s=5.)
    with pytest.raises(ValueError, match="motion='move'"):
        _PlanFixture().plan(motion='gripper', arm='right', width_m=0.)


def test_a_motion_timeout_is_optional_and_only_sent_when_given():
    """timeout_s is optional and not documented; without it only the 20 s duration limit applies, and a
    recorded request that carries one is still judged by it."""
    from robodojo_adapter import RoboDojoAdapter
    class FakeRobot:
        def __init__(self): self.calls = []
        def call(self, method, **params):
            self.calls.append((method, params))
            return params
    fake = FakeRobot()
    arm = Arm(fake, 'left')
    for params in (arm.move_by(dz_m=.1), arm.move_to([0, 0, 1]), arm.rotate_by('z', 10), arm.move_to_mark(),
                   arm.adjust(delta_mm=[1, 0, 0]), arm.move_by(dz_m=.1, dry_run=True)):
        assert 'timeout_s' not in params
    assert arm.move_by(dz_m=.1, timeout_s=12)['timeout_s'] == 12
    assert arm.move_to_mark(timeout_s=9)['timeout_s'] == 9
    rejection = RoboDojoAdapter._duration_rejection
    assert rejection({}, 15., {}) is None
    assert rejection({}, 20.5, {})['status'] == 'rejected'
    assert rejection({'timeout_s': None}, 15., {}) is None
    assert rejection({'timeout_s': 8.}, 9., {})['termination_reason'] == 'duration_exceeds_timeout'
    assert rejection({'timeout_s': 8.}, 7.9, {}) is None


def test_a_trajectory_dry_run_starts_each_waypoint_where_the_last_was_planned_to_end():
    fx = _PlanFixture()
    waypoints = [{'right': {'delta_m': [0, 0, -.02]}, 'duration_s': .2}] * 2
    result = fx.plan(motion='trajectory', waypoints=waypoints)
    assert result['status'] == 'feasible' and result['planned_steps'] == 10
    assert [r['planned_steps'] for r in result['waypoint_reports']] == [5, 5]
    assert fx.seeds[5][0] == pytest.approx(.05)  # the second waypoint continues from the first one's joints
    assert result['waypoint_reports'][1]['target_tcp']['right']['position_m'][2] == pytest.approx(.88)
    result = _PlanFixture(fail_at=8).plan(motion='trajectory', waypoints=waypoints)
    assert result['status'] == 'would_stop' and len(result['waypoint_reports']) == 2
    assert result['waypoint_reports'][1]['termination_reason'] == 'ik_failed:right'
    assert result['planned_steps'] == 7


def test_a_dry_run_checks_the_idle_arm_and_stops_on_cancel_or_after_the_episode():
    fx = _PlanFixture()
    planner = fx.adapter.rm.ik_solver['x5']
    solve = planner.solve_ik_to_joint
    planner.solve_ik_to_joint = lambda seed, pose, real_robot_pose: (
        {'status': 'Fail'} if pose[0] < 0 else solve(seed, pose, real_robot_pose))
    result = fx.plan(motion='move', arm='right', delta_m=[0, 0, -.05], speed_m_s=.1)
    assert (result['termination_reason'], result['planned_steps']) == ('ik_failed:left', 0)
    fx = _PlanFixture()
    record = {'id': 'p2', 'request': {'method': 'plan', 'params': {'motion': 'move', 'arm': 'right',
              'delta_m': [0, 0, -.05], 'speed_m_s': .1}}, 'cancel': threading.Event()}
    record['cancel'].set()
    result = fx.adapter.execute(record)
    assert (result['status'], result['termination_reason'], result['planned_steps']) == ('cancelled', 'cancel_requested', 0)
    fx = _PlanFixture()
    fx.adapter.env.end_flag[0] = True
    result = fx.plan(motion='move', arm='right', delta_m=[0, 0, -.05])
    assert result == {'status': 'rejected', 'termination_reason': 'episode_already_ended'} and fx.calls == 0


def test_executed_trajectories_still_validate_each_waypoint_from_the_measured_pose():
    fx = _PlanFixture()
    seen = []
    fx.adapter._trajectory = lambda target, duration, record, joint_targets=None, **_: (
        seen.append((target['right']['position_m'][2], duration)) or {'status': 'reached'})
    waypoints = [{'right': {'delta_m': [0, 0, -.02]}, 'duration_s': .2}] * 2
    result = fx.adapter._execute('trajectory', {'waypoints': waypoints}, {'id': 't1', 'cancel': threading.Event()})
    assert result['status'] == 'reached' and len(result['timing']) == 2
    # The fake arm never moves, so each executed waypoint starts again from the measured 0.92 m.
    assert [z for z, _ in seen] == [pytest.approx(.90), pytest.approx(.90)]
    # A waypoint whose speed is re-checked from the measured pose and found too fast stops the trajectory there.
    seen.clear()
    limit = fx.adapter.limits['speed_m_s']
    waypoints = [{'right': {'position_m': [.3, -.207, .9]}, 'duration_s': .2},
                 {'right': {'position_m': [.3, -.207, .9 - .2 * limit + .005]}, 'duration_s': .2}]
    result = fx.adapter._execute('trajectory', {'waypoints': waypoints}, {'id': 't2', 'cancel': threading.Event()})
    # Planned from waypoint 1's target the second is within the limit; from the measured 0.92 m it is 1.5 cm too far.
    assert result['status'] == 'partial' and len(seen) == 1 and len(result['timing']) == 1
    first, second = result['waypoint_reports']
    assert (second['status'], second['termination_reason']) == ('rejected', 'exceeds_speed_limit')
    assert [(e['waypoint'], e['arm']) for e in second['speed_excess']] == [(2, 'right')]
    assert second['measured_final_state']['right']['tcp']['position_m'][2] == pytest.approx(.92)


def test_a_trajectory_too_fast_or_too_long_is_rejected_before_any_waypoint_runs():
    fx = _PlanFixture()
    seen = []
    fx.adapter._trajectory = lambda target, duration, record, joint_targets=None, **_: (
        seen.append(duration) or {'status': 'reached'})
    limit = fx.adapter.limits['speed_m_s']
    fast = [{'right': {'delta_m': [0, 0, -.02]}, 'duration_s': .2},
            {'left': {'delta_m': [0, 0, .01]}, 'right': {'delta_m': [0, .2 * limit + .03, 0]}, 'duration_s': .2}]
    run = lambda waypoints, i: fx.adapter._execute('trajectory', {'waypoints': waypoints},
                                                   {'id': f't{i}', 'cancel': threading.Event()})
    result = run(fast, 1)
    assert seen == [] and (result['status'], result['termination_reason']) == ('rejected', 'exceeds_speed_limit')
    excess, = result['speed_excess']
    needed = (.2 * limit + .03) / limit
    assert (excess['waypoint'], excess['arm'], excess['duration_s']) == (2, 'right', .2)
    assert excess['distance_m'] == pytest.approx(.2 * limit + .03, abs=1e-4)
    assert needed - 1e-6 <= excess['required_duration_s'] < needed + .01  # and it passes, below
    assert excess['over'] == ['speed_m_s'] and excess['speed_m_s'] == pytest.approx(needed * limit / .2, abs=1e-4)
    assert result['limits'] == {'speed_m_s': limit, 'speed_rad_s': fx.adapter.limits['speed_rad_s']}
    # The dry run gives the same answer, and the suggested duration passes.
    planned = fx.plan(motion='trajectory', waypoints=fast)
    assert {k: planned[k] for k in result} == result and planned['moved'] is False
    fast[1]['duration_s'] = excess['required_duration_s']
    assert run(fast, 2)['status'] == 'reached' and len(seen) == 2
    seen.clear()
    long = [{'right': {'delta_m': [0, 0, -.02]}, 'duration_s': .2}, {'right': {'delta_m': [0, 0, -.02]}, 'duration_s': 21}]
    result = run(long, 3)
    assert seen == [] and (result['status'], result['termination_reason'], result['waypoint']) == (
        'rejected', 'duration_exceeds_timeout', 2)
    assert fx.plan(motion='trajectory', waypoints=long)['termination_reason'] == 'duration_exceeds_timeout'
    # Both problems are named at once, so one resubmission can fix them.
    result = run([fast[0], dict(fast[1], duration_s=.2), long[1]], 5)
    assert (result['termination_reason'], result['waypoint']) == ('duration_exceeds_timeout', 3)
    assert [(e['waypoint'], e['arm']) for e in result['speed_excess']] == [(2, 'right')]
    # A rotation is judged by its angle.
    angular = fx.adapter.limits['speed_rad_s']
    turn = [{'right': {'rotation_axis': 'z', 'angle_deg': 90, 'frame': 'tcp'}, 'duration_s': .5}]
    excess, = run(turn, 6)['speed_excess']
    assert excess['over'] == ['speed_rad_s'] and excess['angle_rad'] == pytest.approx(np.pi / 2, abs=1e-4)
    assert excess['required_duration_s'] == math.ceil(np.pi / 2 / angular * 100 - 1e-9) / 100
    turn[0]['duration_s'] = excess['required_duration_s']
    assert run(turn, 7)['status'] == 'reached'
    # A later absolute target's suggested duration also covers the 3 mm the waypoint before may stop short of its
    # target, so it still passes when checked again from the measured pose.
    seen.clear()
    reach = .2 * limit + .01
    absolute = [{'right': {'delta_m': [0, 0, -.02]}, 'duration_s': .2},
                {'right': {'position_m': [.3, -.207, .9 - reach]}, 'duration_s': .2}]
    excess, = run(absolute, 8)['speed_excess']
    assert excess['required_duration_s'] == math.ceil((reach + .003) / limit * 100 - 1e-9) / 100
    # The bound grows by 3 mm per waypoint until an absolute target resets it: here an absolute, a relative and an
    # absolute target again, so the last may start 6 mm from where it was planned to.
    chained = [{'right': {'position_m': [.3, -.207, .9]}, 'duration_s': .2},
               {'right': {'delta_m': [0, 0, .02]}, 'duration_s': .2},
               {'right': {'position_m': [.3, -.207, .92 - reach]}, 'duration_s': .2}]
    excess, = run(chained, 9)['speed_excess']
    assert excess['waypoint'] == 3
    assert excess['required_duration_s'] == math.ceil((reach + .006) / limit * 100 - 1e-9) / 100
    # A rotation target after a relative turn: its angle bound is 0.12 rad.
    q = [0., 0., .7071068, .7071068]
    turns = [{'right': {'rotation_axis': 'z', 'angle_deg': 5, 'frame': 'tcp'}, 'duration_s': .5},
             {'right': {'rotation_axis': 'z', 'angle_deg': 5, 'frame': 'tcp'}, 'duration_s': .5},
             {'right': {'quaternion_xyzw': q}, 'duration_s': .04}]
    excess, = run(turns, 10)['speed_excess']
    assert excess['waypoint'] == 3 and excess['over'] == ['speed_rad_s']
    needed = (np.radians(10) + .12) / angular  # the plan turns 10° away from q, plus the bound
    assert excess['angle_rad'] == pytest.approx(np.radians(10), abs=1e-4)
    assert needed - 1e-6 <= excess['required_duration_s'] < needed + .01
    with pytest.raises(ValueError, match='at least .04'):
        run([{'right': {'delta_m': [0, 0, -.001]}, 'duration_s': .01}], 4)
    assert seen == []


def test_hold_keeps_both_arms_still_while_time_passes():
    """robot.hold(duration_s) advances the simulation with both arms holding their joints, so the model can
    watch whether a released object stays put before the hand moves away."""
    from motion_evidence import HeldPoseMonitor
    fx = _WidthFixture()
    result = fx.run('hold', duration_s=1.)
    assert (result['status'], result['termination_reason']) == ('reached', 'trajectory_completed')
    assert len(fx.sent) == 25 and result['timing'] == {'set_by': 'requested_duration', 'planned_s': 1.0}
    assert fx.joints_sent == [{'left': [0.] * 6, 'right': [0.] * 6}] * 25  # every step commands the measured joints
    assert fx.adapter.grips == {'left': 1., 'right': 1.}  # the grippers are not touched
    fx2 = _WidthFixture(); fx2.run('hold')
    assert len(fx2.sent) == 25  # the default is 1 s
    with pytest.raises(ValueError, match='Hold duration'):
        _WidthFixture().run('hold', duration_s=9.)
    with pytest.raises(ValueError, match='Hold duration'):
        _WidthFixture().run('hold', duration_s=.01)
    # the SDK sends the duration; the held-pose monitor watches both arms during a hold, as during a gripper command
    class FakeRobot:
        def call(self, method, **params): return (method, params)
    assert Robot.hold(FakeRobot(), .5) == ('hold', {'duration_s': .5})
    observation = {'observation_id': 'frame_000001', 'robot_state': {a: {'tcp': {'position_m': [0, 0, 1], 'quaternion_xyzw': [0, 0, 0, 1]}}
                                                                     for a in ('left', 'right')}}
    assert set(HeldPoseMonitor('hold', {'duration_s': 1.}, observation, 25.).reference) == {'left', 'right'}


def test_a_waypoint_refused_part_way_leaves_its_gripper_width_unapplied():
    fx = _WidthFixture()
    fx.adapter._trajectory = lambda target, duration, record, joint_targets=None, **_: {'status': 'reached'}
    limit = fx.adapter.limits['speed_m_s']
    waypoints = [{'right': {'position_m': [.3, -.207, .9]}, 'duration_s': .2},
                 {'right': {'position_m': [.3, -.207, .9 - .2 * limit + .005], 'gripper_width_m': .03},
                  'duration_s': .2}]
    result = fx.run('trajectory', waypoints=waypoints)
    assert result['status'] == 'partial'
    assert result['waypoint_reports'][1]['gripper'] == {'right': {'target_width_m': .03, 'applied': False}}
    assert fx.adapter.grips == {'left': 1., 'right': 1.}


def test_executed_and_dry_run_moves_share_targets_and_timing():
    fx = _PlanFixture()
    seen = {}

    def trajectory(targets, duration, record, joint_targets=None, **_):
        seen.update(targets=targets, duration=duration)
        return {'status': 'reached'}
    fx.adapter._trajectory = trajectory
    params = {'arm': 'right', 'delta_m': [0., .03, -.04], 'frame': 'world', 'speed_m_s': .2}
    executed = fx.adapter._execute('move', dict(params), {'id': 'm1', 'cancel': threading.Event()})
    planned = fx.plan(motion='move', **params)
    assert executed['timing'] == planned['timing']
    assert planned['planned_steps'] == int(np.ceil(seen['duration'] * 25))
    assert planned['target_tcp']['right']['position_m'] == pytest.approx(seen['targets']['right']['position_m'])


def test_sdk_dry_run_asks_the_service_for_a_plan():
    class Caller:
        def __init__(self): self.sent = []
        def call(self, operation, **params):
            self.sent.append((operation, params))
            return {}
    caller = Caller()
    arm = Arm(caller, 'left')
    arm.move_to([.1, .2, .9], dry_run=True)
    arm.move_by(dz_m=.01, dry_run=True)
    arm.rotate_by('z', 10, dry_run=True)
    arm.move_by(dz_m=.01)
    assert [(op, p.get('motion')) for op, p in caller.sent] == [('plan', 'move')] * 3 + [('move', None)]
    assert caller.sent[0][1]['position_m'] == [.1, .2, .9] and 'dry_run' not in caller.sent[0][1]
    robot = Robot.__new__(Robot)
    robot.call = caller.call
    robot.execute_trajectory([{'duration_s': .2}], dry_run=True)
    assert caller.sent[-1] == ('plan', {'motion': 'trajectory', 'waypoints': [{'duration_s': .2}]})


def test_return_budget_matches_joint_bookmark_duration():
    initial = {a: {'joint_positions_rad': [0., 0.]} for a in ['left', 'right']}
    state = {'left': {'joint_positions_rad': [0., 1.5]}, 'right': {'joint_positions_rad': [0., 0.]}}
    estimate = return_steps_estimate(state, initial, 25)
    assert estimate['per_arm'] == {'left': 25, 'right': 10}
    assert estimate['sequential_total'] == 35
    assert estimate['together'] == 25


def test_the_motion_profile_defaults_to_constant_speed_and_parses_the_smooth_one():
    from motion_timing import motion_profile, SMOOTH_DEFAULTS
    assert motion_profile(None) is None and motion_profile('') is None and motion_profile('constant') is None
    assert motion_profile('{"name": "constant"}') is None
    assert motion_profile('smooth') == {'name': 'smooth', **SMOOTH_DEFAULTS}
    assert motion_profile('{"name": "smooth", "accel_m_s2": 4}') == {
        'name': 'smooth', 'accel_m_s2': 4.0, 'accel_rad_s2': SMOOTH_DEFAULTS['accel_rad_s2']}
    for bad in ('fast', '{"name": "smooth", "jerk": 1}', '{"name": "smooth", "accel_m_s2": 0}',
                '{"name": "smooth", "accel_m_s2": true}', '[1]'):
        with pytest.raises(ValueError):
            motion_profile(bad)


def test_the_smooth_progress_ramps_up_and_down_without_exceeding_the_cruise_speed():
    from motion_timing import progress
    assert [progress(f) for f in (0, .3, 1)] == [0, .3, 1]  # constant speed: the original fraction
    r, n = .2, 50
    s = [progress(i / n, r) for i in range(n + 1)]
    assert s[0] == 0 and s[-1] == pytest.approx(1)
    steps = np.diff(s)
    assert np.all(steps > 0)
    assert np.max(steps) == pytest.approx(1 / n / (1 - r))  # the cruise speed (same as constant speed over d / T)
    assert steps[0] < .05 * np.max(steps)  # starts gently instead of at full speed
    assert all(progress(i / n, r) + progress(1 - i / n, r) == pytest.approx(1) for i in range(n + 1))  # symmetric
    accel = np.diff(steps)
    assert np.max(np.abs(accel)) == pytest.approx(1.5 * (1 / (1 - r)) / (r * n) / n, rel=.1)  # smoothstep peak
    assert progress(.5, .9) == pytest.approx(.5)  # a ramp longer than half the motion is capped (no cruise)


def test_the_smooth_profile_adds_its_ramps_to_a_move_and_keeps_the_cruise_speed():
    from motion_timing import move_timing, waypoint_timing, speed_limits
    limits = speed_limits({})
    plain, timing = move_timing(.3, 0., .3, .5, limits)
    assert plain == pytest.approx(1.) and 'ramp_s' not in timing  # default: unchanged
    profile = {'name': 'smooth', 'accel_m_s2': 2.5, 'accel_rad_s2': 12.}
    smooth, timing = move_timing(.3, 0., .3, .5, limits, profile)
    assert timing['ramp_s'] == pytest.approx(1.5 * .3 / 2.5) and smooth == pytest.approx(1. + .18)
    assert timing['planned_s'] == pytest.approx(1.18) and timing['set_by'] == 'translation'
    # A rotation-bound move ramps by its angular speed; a short move by its speed over the minimum duration.
    _, timing = move_timing(.01, 1., .3, 2., limits, profile)
    assert timing['ramp_s'] == pytest.approx(1.5 * 2. / 12.)
    _, timing = move_timing(.02, 0., .3, .5, limits, profile)
    assert timing['set_by'] == 'minimum_duration' and timing['ramp_s'] == pytest.approx(1.5 * .1 / 2.5)
    # A negligible ramp (the rounding-error rotation of a pure translation) adds nothing, not even a step.
    duration, timing = move_timing(1e-9, 1e-9, .3, .5, limits, profile)
    assert (duration, timing['ramp_s'], timing['planned_s']) == (.2, 0., .2)
    assert 'ramp_s' not in waypoint_timing({'left': (.1, 0.)}, .5, limits)
    timing = waypoint_timing({'left': (.1, 0.)}, .5, limits, .06)
    assert timing['planned_s'] == pytest.approx(.56) and timing['ramp_s'] == pytest.approx(.06)


def test_a_smooth_move_follows_the_ramped_path_in_execution_and_in_its_dry_run():
    from motion_timing import progress
    profile = {'name': 'smooth', 'accel_m_s2': 2.5, 'accel_rad_s2': 12.}
    fx = _PlanFixture()
    fx.adapter.profile = profile
    seen = {}

    def trajectory(targets, duration, record, joint_targets=None, ramp_s=0., **_):
        seen.update(duration=duration, ramp_s=ramp_s)
        return {'status': 'reached'}
    poses = []
    planner = fx.adapter.rm.ik_solver['x5']
    solve = planner.solve_ik_to_joint
    planner.solve_ik_to_joint = lambda seed, pose, real_robot_pose: (
        poses.append(pose[2]) if pose[0] > 0 else None) or solve(seed, pose, real_robot_pose)
    params = {'arm': 'right', 'delta_m': [0., 0., -.1], 'frame': 'world', 'speed_m_s': .2}
    planned = fx.plan(motion='move', **params)
    fx.adapter._trajectory = trajectory
    executed = fx.adapter._execute('move', dict(params), {'id': 'm1', 'cancel': threading.Event()})
    ramp = 1.5 * .2 / 2.5
    assert executed['timing'] == planned['timing'] and planned['timing']['ramp_s'] == pytest.approx(ramp)
    assert seen['ramp_s'] == pytest.approx(ramp) and seen['duration'] == pytest.approx(.5 + ramp)
    steps = int(np.ceil((.5 + ramp) * 25))
    assert planned['planned_steps'] == steps == len(poses)
    # The dry run checks the same ramped path the executed move commands, step by step.
    expected = [.92 - .1 * progress((i + 1) / steps, ramp / (.5 + ramp)) for i in range(steps)]
    assert poses == pytest.approx(expected)
    assert poses[0] > .92 - .1 / steps * .2  # a gentle first step, not a full-speed one

    # Without a profile nothing changes: same targets, no ramp.
    fx = _PlanFixture()
    fx.adapter._trajectory = trajectory
    fx.adapter._execute('move', dict(params), {'id': 'm2', 'cancel': threading.Event()})
    assert seen['ramp_s'] == 0. and seen['duration'] == pytest.approx(.5)


def test_smooth_trajectory_waypoints_add_their_ramps_to_the_requested_duration():
    fx = _PlanFixture()
    fx.adapter.profile = {'name': 'smooth', 'accel_m_s2': 2.5, 'accel_rad_s2': 12.}
    seen = []
    fx.adapter._trajectory = lambda target, duration, record, joint_targets=None, ramp_s=0., **_: (
        seen.append((duration, ramp_s)) or {'status': 'reached'})
    waypoints = [{'right': {'delta_m': [0, 0, -.02]}, 'duration_s': .2}] * 2
    result = fx.adapter._execute('trajectory', {'waypoints': waypoints}, {'id': 't1', 'cancel': threading.Event()})
    ramp = round(1.5 * (.02 / .2) / 2.5, 3)
    assert seen == [(pytest.approx(.2 + ramp), pytest.approx(ramp))] * 2
    assert [t['ramp_s'] for t in result['timing']] == [pytest.approx(ramp)] * 2
    planned = fx.plan(motion='trajectory', waypoints=waypoints)
    assert planned['planned_steps'] == 2 * int(np.ceil((.2 + ramp) * 25))
    assert planned['timing'] == result['timing']


def test_the_executed_path_uses_the_ramp():
    from types import SimpleNamespace
    from robodojo_adapter import RoboDojoAdapter
    from motion_timing import progress
    quat = [0., 0., .7071068, .7071068]
    names = [f'joint{i}' for i in range(1, 7)]
    arms = {'left': SimpleNamespace(arm_joints_name=names)}
    tcp, commanded = {'left': [-.3, -.207, .92]}, []

    def solve_ik(target_pose, env_idx, robot):
        commanded.append(target_pose[2])
        return {'status': 'Success', 'joint_value': [0.] * 6}

    def state():
        return {'left': {'tcp': {'position_m': list(tcp['left']), 'quaternion_xyzw': quat},
                         'joint_positions_rad': [0.] * 6}}

    def step(qs, command_id):
        tcp['left'][2] = commanded[-1]  # the arm follows its command exactly

    adapter = RoboDojoAdapter.__new__(RoboDojoAdapter)
    adapter.hz, adapter.offset, adapter.arms = 25., [0., 0., 0.], arms
    adapter.env = SimpleNamespace(end_flag=[False])
    adapter.rm = SimpleNamespace(solve_ik=solve_ik)
    adapter.state, adapter._step = state, step
    target = {'left': {'position_m': [-.3, -.207, .82], 'quaternion_xyzw': quat}}
    result = adapter._trajectory(target, 1.2, {'cancel': threading.Event(), 'id': 'c1'}, ramp_s=.2)
    assert result['status'] == 'reached' and len(commanded) == 30
    assert commanded == pytest.approx([.92 - .1 * progress((i + 1) / 30, .2 / 1.2) for i in range(30)])


class _WidthFixture:
    """An adapter whose arms follow their commands exactly; `fail_ik_at` (1-based call) makes IK fail there.
    Each executed step records the finger commands it sent."""

    def __init__(self, fail_ik_at=None):
        from types import SimpleNamespace
        from robodojo_adapter import RoboDojoAdapter
        from motion_timing import speed_limits
        quat = [0., 0., .7071068, .7071068]
        names = [f'joint{i}' for i in range(1, 7)]
        origin = [0., 0., 0., 1., 0., 0., 0.]
        self.tcp = {'left': [-.3, -.207, .92], 'right': [.3, -.207, .92]}
        self.sent, self.calls, self.pending, self.joints_sent = [], 0, {}, []
        fixture = self

        def solve_ik(target_pose, env_idx, robot):
            fixture.calls += 1
            if fixture.calls == fail_ik_at:
                return {'status': 'Fail'}
            arm = next(a for a, r in adapter.arms.items() if r is robot)
            fixture.pending[arm] = list(target_pose[:3])
            return {'status': 'Success', 'joint_value': [0.] * 6}

        adapter = RoboDojoAdapter.__new__(RoboDojoAdapter)
        adapter.arms = {a: SimpleNamespace(robot_name='x5', arm_joints_name=names, entity_origin_pose=origin,
                                           gripper_scale=[-.0099, .044]) for a in self.tcp}
        adapter.hz, adapter.offset, adapter.limits = 25., [0., 0., 0.], speed_limits()
        adapter.width_zero, adapter.squeeze, adapter.grips = .000807, True, {'left': 1., 'right': 1.}
        adapter.env, adapter.finish_requested = SimpleNamespace(end_flag=[False]), False
        adapter.rm = SimpleNamespace(solve_ik=solve_ik, ik_solver={'x5': SimpleNamespace(
            solve_ik_to_joint=lambda seed, pose, real_robot_pose: {'status': 'Success', 'joint_value': list(seed)})})
        adapter.state = lambda: {a: {'tcp': {'position_m': list(self.tcp[a]), 'quaternion_xyzw': quat},
                                     'joint_positions_rad': [0.] * 6,
                                     'gripper_width_m': 2 * (-.0099 + .0539 * adapter.grips[a]) + .000807}
                                 for a in self.tcp}

        def step(qs, command_id):
            fixture.sent.append(dict(adapter.grips))
            fixture.joints_sent.append({a: [float(v) for v in q] for a, q in qs.items()})
            fixture.tcp.update(fixture.pending)  # each arm reaches its commanded pose
        adapter._step = step
        self.adapter = adapter

    def run(self, method, **params):
        return self.adapter._execute(method, params, {'id': 'w1', 'cancel': threading.Event()})


def test_a_move_starts_its_gripper_toward_the_width_with_its_first_step():
    fx = _WidthFixture()
    command = fx.adapter._width_command('left', .03)
    result = fx.run('move', arm='left', delta_m=[0, 0, .05], speed_m_s=.1, gripper_width_m=.03)
    assert result['status'] == 'reached' and len(fx.sent) == 13  # 5 cm at 0.1 m/s, the arm does not wait
    assert all(s['left'] == pytest.approx(command) for s in fx.sent)  # from the first step on, kept afterwards
    assert all(s['right'] == 1. for s in fx.sent) and fx.adapter.grips['left'] == pytest.approx(command)
    assert result['gripper'] == {'left': {'target_width_m': .03, 'applied': True,
                                          'width_m': pytest.approx(.03)}}
    json.dumps(result)
    # A move without a width leaves the grippers alone and reports no gripper part.
    fx = _WidthFixture()
    result = fx.run('move', arm='left', delta_m=[0, 0, .05], speed_m_s=.1)
    assert 'gripper' not in result and all(s == {'left': 1., 'right': 1.} for s in fx.sent)


def test_a_width_is_not_set_by_a_motion_that_never_moves_or_is_refused():
    fx = _WidthFixture(fail_ik_at=1)  # the first step's IK fails: nothing moved
    result = fx.run('move', arm='left', delta_m=[0, 0, .05], gripper_width_m=.03)
    assert result['termination_reason'] == 'ik_failed:left' and fx.sent == []
    assert fx.adapter.grips == {'left': 1., 'right': 1.}
    assert result['gripper']['left']['applied'] is False
    fx = _WidthFixture()
    result = fx.run('move', arm='left', delta_m=[0, 0, .5], speed_m_s=.1, timeout_s=1., gripper_width_m=.03)
    assert result['status'] == 'rejected' and fx.adapter.grips == {'left': 1., 'right': 1.}
    for bad in (.2, -.05, 'wide', float('nan')):
        with pytest.raises(ValueError, match='gripper_width_m'):
            fx.run('move', arm='left', delta_m=[0, 0, .05], gripper_width_m=bad)
    assert fx.sent == [] and fx.adapter.grips == {'left': 1., 'right': 1.}
    for bad in (True, False, '0.03', [0.03]):  # numbers only: False would otherwise close the gripper
        with pytest.raises(ValueError, match='gripper_width_m must be a number'):
            fx.run('move', arm='left', delta_m=[0, 0, .05], gripper_width_m=bad)
    assert fx.sent == [] and fx.adapter.grips == {'left': 1., 'right': 1.}
    fx.adapter.squeeze = False
    with pytest.raises(ValueError, match=r'gripper_width_m outside \[0.0000'):
        fx.run('move', arm='left', delta_m=[0, 0, .05], gripper_width_m=-.01)
    result = fx.run('move', arm='left', delta_m=[0, 0, .5], speed_m_s=.1, timeout_s=1., gripper_width_m=.03)
    assert result['gripper'] == {'left': {'target_width_m': .03, 'applied': False}}


def test_a_waypoint_entry_that_only_sets_a_width_keeps_watching_that_arm():
    from motion_evidence import HeldPoseMonitor
    quat = [0., 0., .7071068, .7071068]
    observation = {'observation_id': 'frame_000001', 'robot_state': {
        a: {'tcp': {'position_m': [x, -.2, .9], 'quaternion_xyzw': quat}} for a, x in (('left', -.3), ('right', .3))}}
    held = lambda waypoints: set(HeldPoseMonitor('trajectory', {'waypoints': waypoints}, observation).reference)
    assert held([{'left': {'gripper_width_m': 0.}, 'right': {'delta_m': [0, 0, .02]}, 'duration_s': .4}]) == {'left'}
    assert held([{'left': {'gripper_width_m': 0.}, 'duration_s': .4},
                 {'left': {'delta_m': [0, 0, .02]}, 'duration_s': .4}]) == {'right'}
    assert held([{'left': {'quaternion_xyzw': None, 'gripper_width_m': .02}, 'duration_s': .4}]) == {'left', 'right'}
    assert held([{'left': {'rotation_axis': 'z', 'angle_deg': 5}, 'right': 'odd', 'duration_s': .4}]) == set()
    assert held([{'left': {}, 'duration_s': .4}]) == {'right'}  # an entry without a width counts as moving, as before


def test_trajectory_waypoints_set_widths_per_arm_and_check_them_all_first():
    fx = _WidthFixture()
    waypoints = [{'left': {'delta_m': [0, 0, .02], 'gripper_width_m': .05}, 'duration_s': .2},
                 {'left': {'delta_m': [0, 0, .02]}, 'right': {'gripper_width_m': -.01}, 'duration_s': .2}]
    result = fx.run('trajectory', waypoints=waypoints)
    left, right = fx.adapter._width_command('left', .05), fx.adapter._width_command('right', -.01)
    assert result['status'] == 'reached' and len(fx.sent) == 10
    assert [s['left'] for s in fx.sent] == [pytest.approx(left)] * 10
    assert [s['right'] for s in fx.sent] == [1.] * 5 + [pytest.approx(right)] * 5  # from the second waypoint
    first, second = result['waypoint_reports']
    assert set(first['gripper']) == {'left'} and set(second['gripper']) == {'right'}
    assert second['gripper']['right']['applied'] is True
    fx = _WidthFixture()
    waypoints[1]['right']['gripper_width_m'] = .5
    with pytest.raises(ValueError, match='gripper_width_m'):
        fx.run('trajectory', waypoints=waypoints)
    assert fx.sent == [] and fx.adapter.grips == {'left': 1., 'right': 1.}  # waypoint 1 did not run either


def test_a_dry_run_checks_and_echoes_the_width_without_setting_it():
    fx = _WidthFixture()
    plan = fx.run('plan', motion='move', arm='right', delta_m=[0, 0, -.05], gripper_width_m=.04)
    assert plan['status'] == 'feasible' and plan['gripper'] == {'right': {'target_width_m': .04}}
    plan = fx.run('plan', motion='trajectory', waypoints=[
        {'right': {'delta_m': [0, 0, -.02], 'gripper_width_m': .04}, 'duration_s': .2}])
    assert plan['waypoint_reports'][0]['gripper'] == {'right': {'target_width_m': .04}}
    assert fx.sent == [] and fx.adapter.grips == {'left': 1., 'right': 1.}
    with pytest.raises(ValueError, match='gripper_width_m'):
        fx.run('plan', motion='move', arm='right', delta_m=[0, 0, -.05], gripper_width_m=.1)


def test_the_sdk_sends_a_motion_width_only_when_given():
    class Caller:
        def __init__(self): self.sent = []
        def call(self, operation, **params):
            self.sent.append((operation, params))
            return {}
    caller = Caller()
    arm = Arm(caller, 'left')
    arm.move_by(dz_m=.05, gripper_width_m=.03)
    arm.move_to([.1, .2, .9], gripper_width_m=0., dry_run=True)
    arm.rotate_by('z', 10, gripper_width_m=.07)
    arm.move_by(dz_m=.05)
    assert [(op, p.get('gripper_width_m')) for op, p in caller.sent] == [
        ('move', .03), ('plan', 0.), ('move', .07), ('move', None)]
    assert 'gripper_width_m' not in caller.sent[-1][1]  # a request without a width is unchanged


def test_history_shows_whether_a_motion_width_took_effect(tmp_path):
    from evidence import Evidence
    gripper = {'left': {'target_width_m': .03, 'applied': True, 'width_m': .0301}}
    rows = [{'request': {'id': 'm1', 'method': 'move', 'params': {'arm': 'left', 'gripper_width_m': .03}},
             'result': {'status': 'reached', 'gripper': gripper}},
            {'request': {'id': 'm2', 'method': 'move', 'params': {'arm': 'left'}}, 'result': {'status': 'reached'}}]
    (tmp_path / 'commands.jsonl').write_text(''.join(json.dumps(r) + '\n' for r in rows))
    actions = Evidence(tmp_path).history()['actions']
    assert actions[0]['gripper'] == gripper and 'gripper' not in actions[1]
