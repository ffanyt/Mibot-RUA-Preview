"""Speed limits, motion timing and the step report (where an episode's physical steps went)."""
import importlib.util
import json
import math
from pathlib import Path
import re
import sys
from types import SimpleNamespace
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / 'robot_service'))
import motion_timing  # noqa: E402

from mibot_rua.runtime import steps  # noqa: E402
from mibot_rua.runtime.worker import Session  # noqa: E402

LIMITS = {'speed_m_s': 0.4, 'speed_rad_s': 2.0, 'mark_joint_speed_rad_s': 3.0}


class SpeedLimitTest(unittest.TestCase):
    def test_defaults_are_the_original_adapter_limits(self):
        self.assertEqual(motion_timing.speed_limits({}), {'speed_m_s': 0.2, 'speed_rad_s': 1.0,
                                                          'mark_joint_speed_rad_s': 1.5})

    def test_a_harness_may_override_some_or_all_limits(self):
        self.assertEqual(motion_timing.speed_limits({'ROBOT_SPEED_LIMITS': json.dumps(LIMITS)}), LIMITS)
        partial = motion_timing.speed_limits({'ROBOT_SPEED_LIMITS': '{"speed_rad_s": 2}'})
        self.assertEqual(partial, {'speed_m_s': 0.2, 'speed_rad_s': 2.0, 'mark_joint_speed_rad_s': 1.5})

    def test_unknown_keys_and_unsafe_values_are_refused(self):
        for text in ('{"speed": 1}', '[0.4]', '{"speed_m_s": 0}', '{"speed_m_s": -1}', '{"speed_m_s": 50}',
                     '{"speed_m_s": true}', '{"speed_m_s": "0.4"}',
                     '{"mark_joint_speed_rad_s": 6}'):  # above the adapter's 5 rad/s per-step joint limit
            with self.assertRaises(ValueError, msg=text):
                motion_timing.speed_limits({'ROBOT_SPEED_LIMITS': text})

    def test_the_harness_episodes_run_with_the_raised_limits(self):
        from mibot_rua.episode import SPEED_LIMITS, simulator_environment
        env = simulator_environment({'repo': '/tmp/robodojo', 'split': 'development', 'layout_id': 3},
                                    Path('/tmp/run'), None, base={'ROBOT_SPEED_LIMITS': '{"speed_m_s": 9}'})
        self.assertEqual(json.loads(env['ROBOT_SPEED_LIMITS']), SPEED_LIMITS)
        self.assertEqual(motion_timing.speed_limits(env), SPEED_LIMITS)

    def test_the_motion_profile_of_harness_episodes_is_set_by_code_and_constant_by_default(self):
        from mibot_rua import episode
        spec = {'repo': '/tmp/robodojo', 'split': 'development', 'layout_id': 3}
        env = episode.simulator_environment(spec, Path('/tmp/run'), None, base={'ROBOT_MOTION_PROFILE': 'smooth'})
        self.assertIsNone(episode.MOTION_PROFILE)
        self.assertNotIn('ROBOT_MOTION_PROFILE', env)  # a stray shell setting does not reach the simulator
        self.assertIsNone(motion_timing.motion_profile(env.get('ROBOT_MOTION_PROFILE')))
        original = episode.MOTION_PROFILE
        try:
            episode.MOTION_PROFILE = {'name': 'smooth', 'accel_m_s2': 3.0}
            env = episode.simulator_environment(spec, Path('/tmp/run'), None, base={})
            self.assertEqual(motion_timing.motion_profile(env['ROBOT_MOTION_PROFILE'])['accel_m_s2'], 3.0)
        finally:
            episode.MOTION_PROFILE = original


class MotionTimingTest(unittest.TestCase):
    def test_a_move_takes_its_slowest_term_and_says_which(self):
        duration, timing = motion_timing.move_timing(0.10, math.radians(90), 0.2, 0.5, LIMITS)
        self.assertAlmostEqual(duration, math.radians(90) / 0.5)
        self.assertEqual(timing['set_by'], 'rotation')
        self.assertEqual((timing['requested_rad_s'], timing['limit_rad_s']), (0.5, 2.0))
        self.assertEqual(motion_timing.move_timing(0.10, 0.01, 0.2, 1.0, LIMITS)[1]['set_by'], 'translation')
        self.assertEqual(motion_timing.move_timing(0.001, 0.0, 0.2, 1.0, LIMITS), (0.2, {
            'set_by': 'minimum_duration', 'planned_s': 0.2, 'distance_m': 0.001, 'angle_rad': 0.0,
            'requested_m_s': 0.2, 'requested_rad_s': 1.0, 'limit_m_s': 0.4, 'limit_rad_s': 2.0}))

    def test_move_speeds_are_checked_exactly(self):
        self.assertTrue(motion_timing.within(0.2, 0.2))
        self.assertFalse(motion_timing.within(0.2 + 1e-9, 0.2))
        self.assertFalse(motion_timing.within(0.0, 0.2))

    @unittest.skipUnless(importlib.util.find_spec('scipy'), 'the geometry module needs scipy')
    def test_the_return_estimate_uses_the_joint_space_speed(self):
        from geometry import return_steps_estimate
        initial = {arm: {'joint_positions_rad': [0.0, 0.0]} for arm in ('left', 'right')}
        state = {'left': {'joint_positions_rad': [0.0, 3.0]}, 'right': {'joint_positions_rad': [0.0, 0.0]}}
        self.assertEqual(return_steps_estimate(state, initial, 25)['per_arm'], {'left': 50, 'right': 10})
        fast = return_steps_estimate(state, initial, 25, joint_speed=3.0)
        self.assertEqual(fast['per_arm'], {'left': 25, 'right': 10})
        self.assertEqual((fast['sequential_total'], fast['together']), (35, 25))
        self.assertIn('3 rad/s', fast['basis'])

    def test_a_waypoint_reports_its_fastest_arm(self):
        timing = motion_timing.waypoint_timing({'left': (0.3, 1.0), 'right': (0.1, 1.8)}, 1.0, LIMITS)
        self.assertEqual((timing['translation_m_s'], timing['rotation_rad_s']), (0.3, 1.8))
        self.assertEqual(timing['set_by'], 'requested_duration')
        self.assertEqual(motion_timing.waypoint_timing({}, 0.5, LIMITS)['translation_m_s'], 0.0)

    def test_a_mark_move_is_set_by_the_joint_speed_or_the_minimum(self):
        self.assertEqual(motion_timing.mark_timing(3.0, LIMITS)[0], 1.0)
        self.assertEqual(motion_timing.mark_timing(3.0, LIMITS)[1]['set_by'], 'joint_speed')
        self.assertEqual(motion_timing.mark_timing(0.3, LIMITS)[1]['set_by'], 'minimum_duration')

    def test_a_mark_move_may_request_a_slower_joint_speed(self):
        duration, timing = motion_timing.mark_timing(3.0, LIMITS, 1.0)
        self.assertEqual((duration, timing['set_by'], timing['requested_joint_rad_s']),
                         (3.0, 'requested_joint_speed', 1.0))
        self.assertNotIn('requested_joint_rad_s', motion_timing.mark_timing(3.0, LIMITS)[1])
        self.assertEqual(steps.describe_timing('move_to_mark', timing),
                         'largest joint change 3.00 rad at the requested joint speed 1 rad/s (limit 3)')
        text, data = steps.step_report([action(1, 'move_to_mark', 0, 75, timing)])
        self.assertIn('move_to_mark: requested joint speed', data['by_setting'])

    @unittest.skipUnless(importlib.util.find_spec('scipy') and importlib.util.find_spec('PIL'),
                         'the adapter module needs scipy and Pillow')
    def test_the_adapter_checks_and_uses_a_requested_mark_speed(self):
        from robodojo_adapter import RoboDojoAdapter
        adapter = RoboDojoAdapter.__new__(RoboDojoAdapter)
        state = {arm: {'tcp': {'position_m': [0, 0, 1], 'quaternion_xyzw': [0, 0, 0, 1]},
                       'joint_positions_rad': [0.0] * 6} for arm in ('left', 'right')}
        mark = {arm: {'tcp': {'position_m': [0, 0, 1], 'quaternion_xyzw': [0, 0, 0, 1]},
                      'joint_positions_rad': [0.0, 1.5, 0, 0, 0, 0]} for arm in ('left', 'right')}
        runs = []
        adapter.env = SimpleNamespace(end_flag=[False])
        adapter.finish_requested, adapter.limits, adapter.marks = False, LIMITS, {'initial': mark}
        adapter.state = lambda: state
        adapter._trajectory = lambda targets, duration, record, joint_targets=None, **_: (
            runs.append(duration) or {'status': 'reached'})
        result = adapter._execute('move_to_mark', {'arm': 'left', 'name': 'initial', 'speed_rad_s': 0.5}, {})
        self.assertEqual((runs[-1], result['timing']['set_by']), (3.0, 'requested_joint_speed'))
        adapter._execute('move_to_mark', {'arm': 'left', 'name': 'initial'}, {})
        self.assertEqual(runs[-1], 0.5)  # 1.5 rad at the 3 rad/s limit
        with self.assertRaises(ValueError):
            adapter._execute('move_to_mark', {'arm': 'left', 'name': 'initial', 'speed_rad_s': 4.0}, {})


def action(sequence, method, start, end, timing=None, status='reached'):
    row = {'sequence': sequence, 'command_id': f'{sequence:08x}', 'method': method, 'status': status,
           'start_observation_id': f'frame_{start:06d}', 'end_observation_id': f'frame_{end:06d}'}
    if timing is not None:
        row['timing'] = timing
    return row


class StepReportTest(unittest.TestCase):
    def actions(self):
        rotation = motion_timing.move_timing(0.05, math.radians(90), 0.2, 1.0, LIMITS)[1]
        translation = motion_timing.move_timing(0.025, 0.0, 0.07, 1.0, LIMITS)[1]
        waypoint = motion_timing.waypoint_timing({'left': (0.25, 1.6)}, 1.8, LIMITS)
        return [action(1, 'trajectory', 0, 45, [waypoint]), action(2, 'move', 45, 54, translation),
                action(3, 'gripper', 54, 64, motion_timing.gripper_timing(0.4)),
                action(4, 'move', 64, 104, rotation), action(5, 'observe', 104, 104),
                action(6, 'move', 104, 109)]

    def test_steps_are_grouped_by_method_and_by_what_set_the_duration(self):
        text, data = steps.step_report(self.actions(), top=2)
        self.assertEqual((data['total_steps'], data['commands']), (109, 5))
        self.assertEqual(data['by_method']['move'], {'steps': 54, 'commands': 3})
        self.assertEqual(data['by_setting']['move: rotation at the requested speed'], {'steps': 40, 'commands': 1})
        self.assertEqual(data['by_setting']['move: timing not recorded'], {'steps': 5, 'commands': 1})
        self.assertEqual([row['sequence'] for row in data['costliest']], [1, 4])
        self.assertTrue(text.startswith('Physical steps so far: 109 in 5 motion commands'))
        self.assertIn('seq 1 00000001 trajectory 45 steps, reached: ran 1 of 1 waypoint(s), 1.80 s requested; '
                      'fastest 0.14 m/s (limit 0.4) and 0.89 rad/s (limit 2)', text)
        self.assertIn('move 40 steps, reached: rotation 90 deg at the default 1 rad/s (limit 2)', text)
        self.assertNotIn('observe', text)

    def test_a_speed_the_command_set_is_told_from_a_default(self):
        timing = motion_timing.move_timing(0.05, math.radians(90), 0.2, 1.0, LIMITS)[1]
        self.assertIn('at the requested 1 rad/s', steps.describe_timing('move', timing, {'speed_rad_s': 1.0}))
        self.assertIn('at the default 1 rad/s', steps.describe_timing('move', timing, {'speed_m_s': 0.2}))
        waypoint = motion_timing.waypoint_timing({'left': (0.1, 0.0)}, 1.0, LIMITS)
        self.assertIn('ran 1 of 3 waypoint(s)', steps.describe_timing('trajectory', [waypoint],
                                                                     {'waypoints': [{}, {}, {}]}))
        self.assertEqual(steps.step_report([action(1, 'trajectory', 0, 5, [])], top=1)[1]['by_setting'],
                         {'trajectory: timing not recorded': {'steps': 5, 'commands': 1}})

    def test_speed_ramps_of_a_smoothed_profile_are_named(self):
        profile = {'name': 'smooth', 'accel_m_s2': 2.5, 'accel_rad_s2': 12.0}
        timing = motion_timing.move_timing(0.3, 0.0, 0.3, 1.0, LIMITS, profile)[1]
        self.assertEqual(steps.describe_timing('move', timing, {'speed_m_s': 0.3}),
                         'translation 30.0 cm at the requested 0.3 m/s (limit 0.4) + 0.18 s of speed ramps')
        timing = motion_timing.move_timing(0.01, 0.0, 0.3, 1.0, LIMITS, profile)[1]
        self.assertEqual(steps.describe_timing('move', timing), 'minimum duration 0.2 s + 0.03 s of speed ramps')
        waypoint = motion_timing.waypoint_timing({'left': (0.1, 0.0)}, 1.0, LIMITS, 0.06)
        self.assertIn('1.00 s requested + 0.06 s of speed ramps;', steps.describe_timing('trajectory', [waypoint]))
        self.assertNotIn('ramps', steps.describe_timing('move', motion_timing.move_timing(0.3, 0.0, 0.3, 1.0,
                                                                                         LIMITS)[1]))

    def test_the_session_helper_reads_every_history_page(self):
        pages = [self.actions()[i:i + 2] for i in (0, 2, 4)]
        calls = []

        def history(limit, before_sequence=None):
            calls.append(before_sequence)
            index = {None: 2, 5: 1, 3: 0}[before_sequence]
            page = pages[index]
            return {'actions': page, 'next_before_sequence': page[0]['sequence'] if index else None}
        session = SimpleNamespace(robot=SimpleNamespace(history=history), displayed=[])
        data = Session.step_report(session)
        self.assertEqual(calls, [None, 5, 3])
        self.assertEqual(data['total_steps'], 109)
        self.assertEqual(len(session.displayed), 1)


class GripperSqueezeTest(unittest.TestCase):
    def test_squeeze_extends_the_width_floor_to_the_robot_command_range(self):
        self.assertEqual(motion_timing.gripper_width_floor(-0.01, 0.000807, False), 0.0)
        self.assertAlmostEqual(motion_timing.gripper_width_floor(-0.01, 0.000807, True), -0.019193)

    def test_harness_episodes_enable_the_squeeze(self):
        from mibot_rua.episode import simulator_environment
        env = simulator_environment({'repo': '/tmp/robodojo', 'split': 'development', 'layout_id': 3},
                                    Path('/tmp/run'), None, base={})
        self.assertEqual(env['ROBOT_GRIPPER_SQUEEZE'], '1')

    def test_a_squeeze_reads_as_contact_only_when_something_is_held(self):
        from mibot_rua.tests.test_worker import WorkerFixture
        for held, expected in ((None, 'reached'), (0.0048, 'partial')):
            fx = WorkerFixture(held_object_width_m=held)
            try:
                reply = fx.run('r = robot.arm("left").gripper.set_width(width_m=-0.019, duration_s=0.4)\n'
                               'print(r["status"], round(r["gripper_width_error_m"], 4))')
                self.assertFalse(reply['is_error'], reply['text'])
                self.assertIn(expected, reply['text'].splitlines()[-1])
            finally:
                fx.close()


class TaskRegistryTest(unittest.TestCase):
    def test_every_task_has_its_holdout_episodes(self):
        from mibot_rua.holdout import registered_holdout
        from mibot_rua.tasks import (GENERALIZATION_TASKS, LONG_HORIZON_TASKS, OFFICIAL_DEMOS, OPEN_MEMORY_TASKS,
                              PRECISION_TASKS, TASKS)
        priors = json.loads((Path(__file__).resolve().parents[1] / 'prompts' / 'priors.json').read_text())
        self.assertIn('make_toast', PRECISION_TASKS)
        self.assertEqual(TASKS, PRECISION_TASKS + LONG_HORIZON_TASKS + GENERALIZATION_TASKS + OPEN_MEMORY_TASKS)
        for task in TASKS:
            self.assertIn(task, OFFICIAL_DEMOS)
            episodes = registered_holdout(task)
            self.assertTrue(episodes, task)
            self.assertEqual({e['seed'] for e in episodes}, {1, 2}, task)
            self.assertEqual(len({(e['seed'], e['layout_id']) for e in episodes}), len(episodes), task)
        self.assertEqual(set(priors) - set(TASKS), set())

    def test_no_prior_gives_world_coordinates(self):
        """No prior gives positions in the world frame: a region or height is described relative to the scene,
        e.g. "centred on the frame", "above the table"."""
        priors = json.loads((Path(__file__).resolve().parents[1] / 'prompts' / 'priors.json').read_text())
        for task, text in priors.items():
            self.assertNotRegex(text, r'\b[xyz]\s*[=<>]\s*[-+]?\d', task)
            self.assertNotIn('world frame', text, task)


class WorkerStepReportTest(unittest.TestCase):
    def test_an_actor_session_reports_its_steps(self):
        from mibot_rua.tests.test_worker import WorkerFixture
        fx = WorkerFixture()
        try:
            reply = fx.run('left = robot.arm("left")\nleft.move_by(dz_m=0.02, speed_m_s=0.1)\n'
                           'left.rotate_by(axis="z", angle_deg=30, speed_rad_s=0.5)\n'
                           'left.gripper.set_width(width_m=0.03, duration_s=0.4)\n'
                           'report = step_report()\nprint(report["total_steps"], report["commands"])')
            self.assertFalse(reply['is_error'], reply['text'])
            self.assertIn('Physical steps so far:', reply['text'])
            self.assertIn('move: rotation at the requested speed', reply['text'])
            self.assertIn('gripper: requested duration', reply['text'])
            self.assertRegex(reply['text'], r'\n(\d+) 3\n?')
            total = int(re.search(r'\n(\d+) 3', reply['text']).group(1))
            self.assertEqual(total, fx.robot.step)
            reply = fx.run('robot.arm("left").move_to([-0.3, -0.2, 0.9], speed_rad_s=2.0)')
            self.assertFalse(reply['is_error'], reply['text'])
            rows = [json.loads(line) for line in (fx.run_dir / 'recording' / 'commands.jsonl').read_text().splitlines()]
            self.assertEqual(rows[-1]['request']['params']['speed_rad_s'], 2.0)
        finally:
            fx.close()


if __name__ == '__main__':
    unittest.main()
