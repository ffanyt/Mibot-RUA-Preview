import unittest

from mibot_rua.runtime import view

STATE = {'left': {'tcp': {'position_m': [-0.3, -0.207, 0.92], 'quaternion_xyzw': [0, 0, 0.7071068, 0.7071068]},
                  'gripper_width_m': 0.0888},
         'right': {'tcp': {'position_m': [0.3, -0.207, 0.92], 'quaternion_xyzw': [0, 0, 0.7071068, 0.7071068]},
                   'gripper_width_m': 0.068}}


class ViewTest(unittest.TestCase):
    def test_state_line_uses_mm_degrees_and_budget(self):
        line = view.state_line(STATE, step=142, step_limit=600, return_estimate=49, frame_id='frame_000142')
        self.assertEqual(line, 'L (-300.0,-207.0,920.0)mm rpy(0.0,0.0,90.0)° grip 88.8 | '
                               'R (300.0,-207.0,920.0)mm rpy(0.0,0.0,90.0)° grip 68.0 | '
                               'step 142/600 (return≈49) | frame_000142')
        self.assertNotIn('return', view.state_line(STATE, step=5, return_estimate=49))

    def test_the_return_estimate_is_for_both_arms_at_once(self):
        meta = {'robot_state': STATE, 'control_step': 142, 'step_limit': 600, 'observation_id': 'frame_000142',
                'return_to_initial_steps_estimate': {'per_arm': {'left': 30, 'right': 12}, 'sequential_total': 42,
                                                     'together': 30}}
        self.assertIn('step 142/600 (return≈30)', view.observation_text(meta))
        del meta['return_to_initial_steps_estimate']['together']  # a recording made before both-arm returns
        self.assertIn('step 142/600 (return≈42)', view.observation_text(meta))

    def test_a_development_state_line_shows_the_evaluation_budget_for_reference(self):
        meta = {'robot_state': STATE, 'control_step': 412, 'step_limit': None, 'observation_id': 'frame_000412',
                'return_to_initial_steps_estimate': {'together': 10, 'sequential_total': 18}}
        line = view.observation_text(meta, eval_budget=800)
        self.assertTrue(line.endswith('| step 412 (eval budget 800; return≈10) | frame_000412'), line)
        del meta['return_to_initial_steps_estimate']
        self.assertIn('| step 412 (eval budget 800) |', view.observation_text(meta, eval_budget=800))
        self.assertIn('| step 412 |', view.observation_text(meta))  # no budget known: as before
        # An evaluation shows its own limit; the reference budget is never shown there.
        meta.update(step_limit=600, return_to_initial_steps_estimate={'together': 10})
        self.assertIn('| step 412/600 (return≈10) |', view.observation_text(meta, eval_budget=800))

    def test_move_report_is_one_line_with_steps(self):
        result = {'status': 'reached', 'termination_reason': 'trajectory_completed',
                  'tcp_error': {'left': {'position_m': 0.0001}}, 'measured_final_state': STATE,
                  'start_observation_id': 'frame_000127', 'end_observation_id': 'frame_000142',
                  'command_id': 'c1a2b3c4'}
        line = view.action_line(23, 'move', {'arm': 'left', 'delta_m': [0, 0.015, 0], 'frame': 'world',
                                             'speed_m_s': 0.025}, result)
        self.assertEqual(line, '#23 c1a2b3c4 move L Δ(+0.0,+15.0,+0.0)mm world 25mm/s → reached err 0.1mm '
                               '15steps 0.6s')

    def test_wall_time_is_shown_when_measured(self):
        result = {'status': 'reached', 'termination_reason': 'trajectory_completed', 'command_id': 'c1a2b3c4',
                  'start_observation_id': 'frame_000000', 'end_observation_id': 'frame_000025', 'wall_s': 8.6}
        line = view.action_line(1, 'gripper', {'arm': 'left', 'width_m': 0.04}, result)
        self.assertTrue(line.endswith('25steps 1.0s (9s wall)'), line)

    def test_partial_reports_reason_progress_and_stop_position(self):
        result = {'status': 'partial', 'termination_reason': 'ik_failed:left', 'path_fraction': 0.37,
                  'measured_final_state': STATE, 'start_observation_id': 'frame_000010',
                  'end_observation_id': 'frame_000020'}
        line = view.action_line(2, 'move', {'arm': 'left', 'position_m': [0.3, -0.08, 0.96]}, result)
        self.assertIn('→ partial ik_failed:left at 37%', line)
        self.assertIn('stopped L(-300.0,-207.0,920.0)mm', line)

    def test_a_missed_final_tolerance_shows_the_remaining_error(self):
        result = {'status': 'partial', 'termination_reason': 'final_tolerance_not_met', 'path_fraction': 1.0,
                  'measured_final_state': STATE, 'start_observation_id': 'frame_000010',
                  'end_observation_id': 'frame_000020',
                  'tcp_error': {'left': {'position_m': 0.0034, 'orientation_rad': 0.0157},
                                'right': {'position_m': 0.0, 'orientation_rad': 0.0}}}
        line = view.action_line(4, 'move_to_mark', {'arm': 'left', 'name': 'initial'}, result)
        self.assertIn('→ partial final_tolerance_not_met err 3.4mm 0.9°', line)
        line = view.action_line(5, 'move', {'arm': 'left', 'delta_m': [0, 0, 0.01]}, result)
        self.assertIn('stopped L(-300.0,-207.0,920.0)mm err 3.4mm 0.9°', line)
        other = dict(result, termination_reason='tracking_error', path_fraction=0.5)
        self.assertNotIn(' err ', view.action_line(6, 'move_to_mark', {'arm': 'left', 'name': 'initial'}, other))

    def test_a_tracking_error_names_the_joint_furthest_behind_its_command(self):
        lag = {'right': {'joint': 'joint3', 'commanded_rad': -0.0843, 'measured_rad': -0.0341}}
        result = {'status': 'partial', 'termination_reason': 'tracking_error', 'path_fraction': 0.2667,
                  'tracking_lag': lag, 'measured_final_state': STATE, 'start_observation_id': 'frame_000000',
                  'end_observation_id': 'frame_000004'}
        line = view.action_line(1, 'move', {'arm': 'left', 'position_m': [0.19, -0.24, 0.83]}, result)
        self.assertIn('→ partial tracking_error at 27% (R joint3 at -0.034 rad, commanded -0.084 rad), stopped L', line)
        both = dict(result, tracking_lag={**lag, 'left': {'joint': 'joint5', 'commanded_rad': 0.4, 'measured_rad': 0.1}})
        self.assertIn('(L joint5 at +0.100 rad, commanded +0.400 rad; R joint3 at -0.034 rad, commanded -0.084 rad)',
                      view.action_line(2, 'move', {'arm': 'left', 'delta_m': [0, 0, -0.05]}, both))
        # Only a tracking_error carries the joint; other stops read as before.
        other = dict(result, termination_reason='ik_failed:left')
        self.assertNotIn('joint3', view.action_line(3, 'move', {'arm': 'left', 'delta_m': [0, 0, -0.05]}, other))
        self.assertIn('tracking_error at 50%,', view.action_line(4, 'move', {'arm': 'left', 'delta_m': [0, 0, -0.05]},
                                                              dict(result, tracking_lag=None, path_fraction=0.5)))

    def test_a_trajectory_stopped_by_tracking_error_names_the_waypoint_and_joint(self):
        reached = {'status': 'reached', 'termination_reason': 'trajectory_completed'}
        stopped = {'status': 'partial', 'termination_reason': 'tracking_error',
                   'tracking_lag': {'left': {'joint': 'joint3', 'commanded_rad': -0.08, 'measured_rad': -0.035}}}
        result = {'status': 'partial', 'waypoint_reports': [reached, stopped]}
        line = view.action_line(1, 'trajectory', {'waypoints': [{}, {}, {}]}, result)
        self.assertIn('(1/2 waypoints reached; waypoint 2 stopped by tracking_error: '
                      'L joint3 at -0.035 rad, commanded -0.080 rad)', line)
        result = {'status': 'partial', 'waypoint_reports': [reached, dict(stopped, path_fraction=0.27)]}
        self.assertIn('waypoint 2 stopped by tracking_error at 27%: L joint3 at -0.035 rad',
                      view.action_line(1, 'trajectory', {'waypoints': [{}, {}]}, result))
        # Every other stop names its waypoint, reason and place too, as a single move's line does.
        jump = {'status': 'partial', 'termination_reason': 'joint_jump_or_speed_limit:left', 'path_fraction': 0.0}
        line = view.action_line(2, 'trajectory', {'waypoints': [{}]}, {'status': 'partial', 'waypoint_reports': [jump]})
        self.assertIn('(0/1 waypoints reached; waypoint 1 stopped by joint_jump_or_speed_limit:left at 0%)', line)
        result = {'status': 'partial', 'waypoint_reports': [reached, dict(stopped, termination_reason='ik_failed:left',
                                                                          path_fraction=0.85)]}
        self.assertIn('(1/2 waypoints reached; waypoint 2 stopped by ik_failed:left at 85%)',
                      view.action_line(3, 'trajectory', {'waypoints': [{}, {}]}, result))
        settled = {'status': 'partial', 'termination_reason': 'final_tolerance_not_met', 'path_fraction': 1.0,
                   'tcp_error': {'left': {'position_m': 0.0041, 'orientation_rad': 0.01},
                                 'right': {'position_m': 0.0002, 'orientation_rad': 0.0}}}
        self.assertIn('(0/1 waypoints reached; waypoint 1 stopped by final_tolerance_not_met: L err 4.1mm 0.6°)',
                      view.action_line(4, 'trajectory', {'waypoints': [{}]},
                                       {'status': 'partial', 'waypoint_reports': [settled]}))
        refused = {'status': 'rejected', 'termination_reason': 'exceeds_speed_limit',
                   'limits': {'speed_m_s': 0.4, 'speed_rad_s': 2.0},
                   'speed_excess': [{'waypoint': 2, 'arm': 'right', 'duration_s': 1.0, 'distance_m': 0.1,
                                     'angle_rad': 2.62, 'required_duration_s': 1.31}]}
        self.assertIn('(1/2 waypoints reached; waypoint 2 stopped by exceeds_speed_limit: R 2.62 rad/s > 2 rad/s, '
                      'needs duration_s ≥1.31)', view.action_line(5, 'trajectory', {'waypoints': [{}, {}]},
                                                                  {'status': 'partial',
                                                                   'waypoint_reports': [reached, refused]}))

    def test_a_trajectory_refused_before_it_starts_says_which_waypoint_and_how_long_it_needs(self):
        refused = {'status': 'rejected', 'termination_reason': 'exceeds_speed_limit',
                   'limits': {'speed_m_s': 0.4, 'speed_rad_s': 2.0},
                   'speed_excess': [{'waypoint': 1, 'arm': 'right', 'duration_s': 1.0, 'distance_m': 0.5,
                                     'angle_rad': 2.6, 'required_duration_s': 1.3},
                                    {'waypoint': 3, 'arm': 'left', 'duration_s': 0.5, 'distance_m': 0.3,
                                     'angle_rad': 0.0, 'required_duration_s': 0.75}]}
        detail = ('(waypoint 1 R 0.50 m/s > 0.4 m/s and 2.60 rad/s > 2 rad/s, needs duration_s ≥1.3; '
                  'waypoint 3 L 0.60 m/s > 0.4 m/s, needs duration_s ≥0.75)')
        self.assertIn('→ rejected exceeds_speed_limit ' + detail,
                      view.action_line(1, 'trajectory', {'waypoints': [{}, {}, {}]}, refused))
        self.assertEqual(view.plan_line({'motion': 'trajectory', 'waypoints': [{}, {}, {}]}, dict(refused, moved=False)),
                         'dry run trajectory 3 waypoints → rejected exceeds_speed_limit ' + detail + ' (nothing moved)')
        long = {'status': 'rejected', 'termination_reason': 'duration_exceeds_timeout', 'waypoint': 2,
                'required_duration_s': 25.0}
        self.assertIn('→ rejected duration_exceeds_timeout (waypoint 2 lasts 25 s > 20 s)',
                      view.action_line(2, 'trajectory', {'waypoints': [{}, {}]}, long))
        both = dict(long, speed_excess=refused['speed_excess'][:1], limits=refused['limits'])
        self.assertIn('(waypoint 2 lasts 25 s > 20 s; waypoint 1 R 0.50 m/s > 0.4 m/s and 2.60 rad/s > 2 rad/s, '
                      'needs duration_s ≥1.3)', view.action_line(3, 'trajectory', {'waypoints': [{}, {}]}, both))
        # The adapter's own speeds and verdict are shown, with more digits when two would hide the excess.
        barely = dict(refused, speed_excess=[{'waypoint': 1, 'arm': 'left', 'duration_s': 0.25, 'distance_m': 0.1,
                                              'angle_rad': 0.0, 'speed_m_s': 0.40001, 'speed_rad_s': 0.0,
                                              'over': ['speed_m_s'], 'required_duration_s': 0.26}])
        self.assertIn('(waypoint 1 L 0.40001 m/s > 0.4 m/s, needs duration_s ≥0.26)',
                      view.action_line(4, 'trajectory', {'waypoints': [{}]}, barely))

    def test_a_hold_is_listed_with_its_duration_and_steps(self):
        result = {'status': 'reached', 'termination_reason': 'trajectory_completed', 'command_id': 'abcd1234',
                  'start_observation_id': 'frame_000010', 'end_observation_id': 'frame_000035'}
        self.assertEqual(view.action_line(3, 'hold', {'duration_s': 1.0}, result), '#3 abcd1234 hold 1s → reached 25steps 1.0s')
        self.assertIn('hold ?s', view.action_line(4, 'hold', {'duration_s': 'long'}, result))
        pushed = dict(result, status='partial', termination_reason='final_tolerance_not_met',
                      tcp_error={'left': {'position_m': 0.0041, 'orientation_rad': 0.01}, 'right': {'position_m': 0.0002, 'orientation_rad': 0.0}})
        self.assertIn('hold 1s → partial final_tolerance_not_met L err 4.1mm 0.6°', view.action_line(5, 'hold', {'duration_s': 1.0}, pushed))
        from mibot_rua.replay import REPLAY_METHODS
        from mibot_rua.episode import PHYSICAL_METHODS
        self.assertTrue('hold' in view.MOTION_METHODS and 'hold' in REPLAY_METHODS and 'hold' in PHYSICAL_METHODS)

    def test_a_dry_run_is_one_line_that_says_nothing_moved(self):
        params = {'motion': 'move', 'arm': 'left', 'position_m': [-0.07, 0.015, 0.84], 'frame': 'world',
                  'speed_m_s': 0.35}
        self.assertEqual(view.plan_line(params, {'status': 'feasible', 'planned_steps': 29, 'path_fraction': 1.0}),
                         'dry run move L to (-70.0,15.0,840.0)mm world 350mm/s → feasible 29steps 1.2s (nothing moved)')
        stop = {'status': 'would_stop', 'termination_reason': 'joint_jump_or_speed_limit:left', 'path_fraction': 0.04,
                'planned_steps': 1}
        self.assertEqual(view.plan_line(params, stop), 'dry run move L to (-70.0,15.0,840.0)mm world 350mm/s → '
                         'would_stop joint_jump_or_speed_limit:left at 4% after 1steps (nothing moved)')
        self.assertTrue(view.plan_line(params, {'status': 'rejected', 'termination_reason': 'duration_exceeds_timeout'})
                        .endswith('→ rejected duration_exceeds_timeout (nothing moved)'))
        trajectory = {'status': 'would_stop', 'planned_steps': 12, 'waypoint_reports': [
            {'status': 'feasible'}, {'status': 'would_stop', 'termination_reason': 'ik_failed:right', 'path_fraction': 0.5}]}
        self.assertEqual(view.plan_line({'motion': 'trajectory', 'waypoints': [{}, {}, {}]}, trajectory),
                         'dry run trajectory 3 waypoints → would_stop (1/3 waypoints feasible; waypoint 2 would stop: '
                         'ik_failed:right at 50%) after 12steps (nothing moved)')

    def test_gripper_contact_and_uncommanded_motion(self):
        result = {'status': 'partial', 'termination_reason': 'gripper_width_not_reached_contact_or_tracking_unknown',
                  'measured_final_state': STATE, 'start_observation_id': 'frame_000001',
                  'end_observation_id': 'frame_000016',
                  'uncommanded_tcp_motion': {'attention': True, 'by_arm': {'left': {
                      'position_m': 0.0072, 'rotation_rad': 0.01, 'position_peak_observation_id': 'frame_000009'}}}}
        line = view.action_line(3, 'gripper', {'arm': 'right', 'width_m': 0.02}, result)
        self.assertTrue(line.startswith('#3 gripper R → 20.0mm → partial gripper_width_not_reached'))
        self.assertIn('width 68.0mm', line)
        self.assertIn('! uncommanded motion of a held arm: L 7.2mm 0.6° at frame_000009', line)

    def test_a_gripper_width_given_with_a_motion_shows_its_target_and_end_width(self):
        result = {'status': 'reached', 'termination_reason': 'trajectory_completed', 'command_id': 'c1a2b3c4',
                  'tcp_error': {'left': {'position_m': 0.0004}},
                  'measured_final_state': {**STATE, 'left': {**STATE['left'], 'gripper_width_m': 0.0582}},
                  'gripper': {'left': {'target_width_m': 0.06, 'applied': True, 'width_m': 0.0582}},
                  'start_observation_id': 'frame_000010', 'end_observation_id': 'frame_000022'}
        line = view.action_line(3, 'move', {'arm': 'left', 'delta_m': [0, 0, 0.08], 'speed_m_s': 0.2,
                                            'gripper_width_m': 0.06}, result)
        self.assertEqual(line, '#3 c1a2b3c4 move L Δ(+0.0,+0.0,+80.0)mm world 200mm/s grip→60.0mm → reached '
                               'err 0.4mm, grip 58.2mm 12steps 0.5s')
        result['gripper']['left']['applied'] = False
        self.assertIn(', grip unchanged', view.action_line(3, 'move', {'arm': 'left', 'gripper_width_m': 0.06}, result))
        reports = [{'status': 'reached', 'gripper': {'right': {'target_width_m': 0.03, 'applied': True,
                                                              'width_m': 0.0304}}},
                   {'status': 'reached', 'gripper': {'left': {'target_width_m': 0.0, 'applied': True,
                                                             'width_m': 0.0123}}}]
        waypoints = [{'right': {'delta_m': [0, 0, 0.05], 'gripper_width_m': 0.03}, 'duration_s': 0.5},
                     {'left': {'gripper_width_m': 0.0}, 'duration_s': 0.5}]
        line = view.action_line(4, 'trajectory', {'waypoints': waypoints},
                                {'status': 'reached', 'waypoint_reports': reports, 'command_id': 'abcd1234',
                                 'start_observation_id': 'frame_000010', 'end_observation_id': 'frame_000035'})
        self.assertEqual(line, '#4 abcd1234 trajectory 2 waypoints L grip→0.0mm R grip→30.0mm → reached '
                               '(2/2 waypoints reached; L grip 12.3mm; R grip 30.4mm) 25steps 1.0s')
        # The width at the end of the whole trajectory, and a later waypoint that never started does not undo an
        # earlier one that set the width.
        reports = [{'status': 'reached', 'gripper': {'left': {'target_width_m': 0.03, 'applied': True,
                                                             'width_m': 0.0451}}},
                   {'status': 'partial', 'termination_reason': 'ik_failed:left',
                    'gripper': {'left': {'target_width_m': 0.06, 'applied': False, 'width_m': 0.0302}},
                    'measured_final_state': {'left': {'gripper_width_m': 0.0302}}}]
        line = view.action_line(5, 'trajectory', {'waypoints': [{'left': {'gripper_width_m': 0.03}, 'duration_s': 0.5},
                                                                {'left': {'gripper_width_m': 0.06}, 'duration_s': 0.5}]},
                                {'status': 'partial', 'waypoint_reports': reports})
        self.assertIn('(1/2 waypoints reached; waypoint 2 stopped by ik_failed:left; L grip 30.2mm)', line)
        self.assertIn('grip→?', view.action_line(6, 'move', {'arm': 'left', 'gripper_width_m': 'wide'},
                                                  {'status': 'rejected', 'termination_reason': 'episode_already_ended'}))
        plan = view.plan_line({'motion': 'move', 'arm': 'right', 'delta_m': [0, 0, -0.05], 'gripper_width_m': 0.04},
                              {'status': 'feasible', 'planned_steps': 13, 'gripper': {'right': {'target_width_m': 0.04}}})
        self.assertEqual(plan, 'dry run move R Δ(+0.0,+0.0,-50.0)mm world grip→40.0mm → feasible 13steps 0.5s '
                               '(nothing moved)')

    def test_terminal_reports_are_detected(self):
        self.assertTrue(view.ended_by({'termination_reason': 'benchmark_terminal'}))
        self.assertTrue(view.ended_by({'waypoint_reports': [{'termination_reason': 'episode_already_ended'}]}))
        self.assertFalse(view.ended_by({'termination_reason': 'ik_failed:left'}))

    def test_truncate_keeps_head_and_tail(self):
        text = 'a' * 50000 + 'TAIL'
        cut = view.truncate(text, limit=1000, saved_path='/tmp/x.txt')
        self.assertLessEqual(len(cut), 1100)
        self.assertTrue(cut.endswith('TAIL'))
        self.assertIn('full output saved at /tmp/x.txt', cut)
        self.assertEqual(view.truncate('short'), 'short')


if __name__ == '__main__':
    unittest.main()
