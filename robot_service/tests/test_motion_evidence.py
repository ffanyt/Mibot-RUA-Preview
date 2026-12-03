from pathlib import Path
import sys
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from motion_evidence import HeldPoseMonitor


def obs(frame=0, left=0., right=0.):
    return {'observation_id': f'frame_{frame:06d}', 'robot_state': {
        arm: {'tcp': {'position_m': [value, 0., 0.], 'quaternion_xyzw': [0., 0., 0., 1.]}}
        for arm, value in [('left', left), ('right', right)]}}


def test_returned_endpoint_does_not_erase_transient_peak():
    m = HeldPoseMonitor('move_to_mark', {'arm': 'left'}, obs(), 25)
    m.update(obs(1, left=.2, right=.016)); m.update(obs(2, left=.3))
    r = m.report()
    assert set(r['by_arm']) == {'right'} and r['attention']
    assert r['by_arm']['right']['position_m'] == .016
    assert r['by_arm']['right']['position_peak_observation_id'] == 'frame_000001'


def test_command_scopes_and_readonly():
    assert set(HeldPoseMonitor('gripper', {'arm': 'left'}, obs()).report()['by_arm']) == {'left', 'right'}
    assert set(HeldPoseMonitor('trajectory', {'waypoints': [{'left': {}}]}, obs()).report()['by_arm']) == {'right'}
    assert HeldPoseMonitor('trajectory', {'waypoints': [{'left': {}, 'right': {}}]}, obs()).report() is None
    assert HeldPoseMonitor('observe', {}, obs()).report() is None
    assert HeldPoseMonitor('move_to_mark', {'arm': 'both'}, obs()).report() is None  # no arm is held


def test_missing_and_nonfinite_measurements_do_not_abort():
    m = HeldPoseMonitor('move', {'arm': 'left'}, obs())
    missing = obs(1); del missing['robot_state']['right']
    m.update(missing); m.update(obs(2, right=float('nan')))
    assert m.report()['status'] == 'incomplete' and m.report()['gap_count'] == 2


def test_invalid_trajectory_input_is_left_to_executor_validation():
    assert HeldPoseMonitor('trajectory', {'waypoints': None}, obs()).report() is None
    HeldPoseMonitor('move', None, obs())  # Executor still reports the invalid params.


def test_missing_initial_tcp_is_recorded_without_observer_exception():
    initial = obs(); del initial['robot_state']['right']['tcp']
    report = HeldPoseMonitor('move', {'arm': 'left'}, initial).report()
    assert report['status'] == 'incomplete' and report['attention'] and report['gap_count'] == 1
