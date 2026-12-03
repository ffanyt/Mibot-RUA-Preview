"""A stand-in for RoboDojo's EvalEnv (src/eval_client/eval_env.py) in offline submission tests.

It has the attributes and methods the official evaluator gives deploy.py's TASK_ENV (end_flag, success,
take_action_cnt, step_lim, is_episode_end, get_obs, render, take_action, env_seeds, additional_info, ...) and a
kinematic robot manager the real RoboDojoAdapter can drive: each arm's six joints are its link pose (position and
rotation vector), so inverse kinematics is exact. take_action counts steps and ends the episode exactly as
eval_env.py does (success at the goal, failure at step_lim or after a failed end check). Self-contained (numpy and
scipy only), so a test can load it by path in a fresh interpreter. Not a physics model.
"""
from __future__ import annotations

import copy
from types import SimpleNamespace

import numpy as np
from scipy.spatial.transform import Rotation

CAMERAS = ('cam_head', 'cam_left_wrist', 'cam_right_wrist')
LINK_QUAT_WXYZ = [0.9659258, 0.0, 0.2588190, 0.0]  # 30 degrees about y: far from a half turn, so rotation vectors are smooth
GRIPPER_SCALE = [-0.0099, 0.044]


class PhysXBrokenError(Exception):
    """Named like RoboDojo's src/eval_client/physx_warning_monitor.PhysXBrokenError."""


def joints_from_pose(pose_wxyz):
    pose = np.asarray(pose_wxyz, dtype=float)
    rotation = Rotation.from_quat(np.roll(pose[3:7], -1))
    return np.r_[pose[:3], rotation.as_rotvec()]


def pose_from_joints(q):
    q = np.asarray(q, dtype=float)
    return np.r_[q[:3], np.roll(Rotation.from_rotvec(q[3:6]).as_quat(), 1)]


class FakeRobot(SimpleNamespace):
    pass


class FakeRobotManager:
    def __init__(self, env):
        self.env = env
        self.robot_list, self.robot_key, self.q, self.fingers = [], [], {}, {}
        for index, (arm, x) in enumerate((('left', -0.3), ('right', 0.3))):
            robot = FakeRobot(arm_name=f'{arm}_arm', gripper_name=f'{arm}_gripper', type='target', robot_name='x5',
                              gripper_bias=0.12, gripper_scale=list(GRIPPER_SCALE),
                              arm_joints_name=[f'{arm}_joint{i}' for i in range(1, 7)],
                              entity_origin_pose=[x, -0.5, 0.75, 1.0, 0.0, 0.0, 0.0],
                              arm_joint_indices=list(range(6)), gripper_joint_indices=[6, 7])
            self.robot_list.append(robot)
            self.robot_key.append(SimpleNamespace(data=SimpleNamespace(joint_pos_target=np.zeros((1, 8)))))
            self.q[arm] = joints_from_pose([x, -0.33, 0.92] + LINK_QUAT_WXYZ)
            self.fingers[arm] = GRIPPER_SCALE[1]
        self.ik_solver = {'x5': SimpleNamespace(solve_ik_to_joint=self._solve_from)}

    @staticmethod
    def arm(robot):
        return robot.arm_name.split('_')[0]

    def get_real_endpose(self, robot):
        return np.asarray([pose_from_joints(self.q[self.arm(robot)])])

    def get_end_effector_real_val(self, robot):
        finger = self.fingers[self.arm(robot)]
        return np.asarray([[finger, finger]])

    def get_joint(self, robot, env_idx_list=None):
        return np.asarray([self.q[self.arm(robot)]])

    def solve_ik(self, target_pose, env_idx=0, robot=None):
        return {'status': 'Success', 'joint_value': joints_from_pose(target_pose).tolist()}

    def _solve_from(self, seed, pose, real_robot_pose=None):
        return {'status': 'Success', 'joint_value': joints_from_pose(pose).tolist()}

    def control_robot(self, *args, **kwargs):
        """One physics substep: the targets of the last action are reached at once."""
        for robot, entity in zip(self.robot_list, self.robot_key):
            arm = self.arm(robot)
            entity.data.joint_pos_target[0, :6] = self.q[arm]
            entity.data.joint_pos_target[0, 6:] = self.fingers[arm]


class FakeTaskEnv:
    """`goal(env) -> bool` decides success (default: never). `physx_after_steps` makes every step and observation
    from then on fail with PhysXBrokenError, as RoboDojo's monitor does. With `physx_monitor_enabled`,
    `_check_physx_broken_envs` (EvalEnv's own check) raises PhysXBrokenError once `monitor_broken` is set, for an
    episode that has not ended."""
    physx_monitor_enabled = False
    monitor_broken = False

    def __init__(self, task_name='stack_bowls', step_lim=200, goal=None, layout_id=3, eval_seed=1,
                 additional_info='ckpt_name=test,action_type=joint', instruction='Stack the bowls.',
                 physx_after_steps=None, num_envs=1, detailed_instruction=None):
        self.task_name, self.config_name = task_name, 'arx_x5'
        self._step_lim, self.step_lim_writes = step_lim, []
        self.goal = goal or (lambda env: False)
        self.instruction, self.physx_after_steps = instruction, physx_after_steps
        self.detailed_instruction = detailed_instruction  # RoboDojo from 2026-11-16 on; None: an older checkout
        self.num_envs, self.eval_seed, self.additional_info = num_envs, eval_seed, additional_info
        self.env_seeds = [layout_id]
        self.robot_manager = FakeRobotManager(self)
        self.obs_manager = SimpleNamespace(collect_freq=25, collect_interval=10)
        self.sim = SimpleNamespace(sim=SimpleNamespace(current_time_step_index=0, current_time=0.0))
        self.save_dir = 'eval_result/RoboDojo/fake'
        self.success_nums = self.fail_nums = 0
        self.frames, self.actions, self.end_checks = 0, [], []
        self.reset()

    @property
    def step_lim(self):
        return self._step_lim

    @step_lim.setter
    def step_lim(self, value):  # the submission path must never write it
        self.step_lim_writes.append(value)
        self._step_lim = value

    def reset(self):
        """As EvalEnv.reset between episodes: success preset to True, nothing ended, no steps taken."""
        self.success, self.end_flag, self.take_action_cnt = [True], [False], [0]
        self.end_checks = []

    def finish_episode(self):
        """As EvalEnv.run_eval after eval_one_episode: count the episode."""
        if self.success[0]:
            self.success_nums += 1
        else:
            self.fail_nums += 1

    def _check_physx_broken_envs(self):
        if self.physx_monitor_enabled and self.monitor_broken and not self.end_flag[0]:
            raise PhysXBrokenError('PhysX broken envs detected: [0]')

    def _check_physics(self):
        if self.physx_after_steps is not None and self.take_action_cnt[0] >= self.physx_after_steps:
            raise PhysXBrokenError('PhysX broken envs detected: [0]')

    def render(self):
        return None

    def get_obs(self):
        self._check_physics()
        self.frames += 1
        shade = 40 + self.take_action_cnt[0] % 200
        vision = {name: {'color': np.full((12, 16, 3), shade + i, dtype=np.uint8), 'shape': (12, 16)}
                  for i, name in enumerate(CAMERAS)}
        state = {}
        for robot in self.robot_manager.robot_list:
            arm = FakeRobotManager.arm(robot)
            state[f'{arm}_arm_joint_state'] = np.asarray(self.robot_manager.q[arm], dtype=np.float32)
            state[f'{arm}_ee_joint_state'] = np.asarray([self.robot_manager.fingers[arm]], dtype=np.float32)
            state[f'{arm}_ee_pose'] = pose_from_joints(self.robot_manager.q[arm]).astype(np.float32)
        extra = {'extra_info': {'detailed_instruction': self.detailed_instruction}} if self.detailed_instruction else {}
        return {'vision': vision, 'state': state, 'instruction': self.instruction,
                'additional_info': {'frequency': 25}, 'data_format_version': 'v1.0', 'env_idx': 0, **extra}

    def take_action(self, action):
        self._check_physics()
        keys = {f'{arm}_{kind}' for arm in ('left', 'right') for kind in ('arm_joint_state', 'ee_joint_state')}
        if set(action) != keys:
            raise ValueError(f'unexpected action keys {sorted(action)}')
        if self.take_action_cnt[0] == self.step_lim or self.end_flag[0]:
            return
        self.take_action_cnt[0] += 1
        self.actions.append(copy.deepcopy({key: np.asarray(value, dtype=float).tolist()
                                           for key, value in action.items()}))
        manager = self.robot_manager
        for arm in ('left', 'right'):
            manager.q[arm] = np.asarray(action[f'{arm}_arm_joint_state'], dtype=float)
            command = float(np.clip(np.asarray(action[f'{arm}_ee_joint_state'], dtype=float)[0], 0, 1))
            manager.fingers[arm] = command * (GRIPPER_SCALE[1] - GRIPPER_SCALE[0]) + GRIPPER_SCALE[0]
        for _ in range(self.obs_manager.collect_interval):
            manager.control_robot()
            self.sim.sim.current_time_step_index += 1
            self.sim.sim.current_time += 0.004
        self.is_episode_end()

    def is_episode_end(self):
        """eval_env.py's end check, for one environment."""
        final_check = self.take_action_cnt[0] >= self.step_lim or (not self.success[0] and not self.end_flag[0])
        self.end_checks.append({'step': self.take_action_cnt[0], 'final_check': final_check,
                                'success_before': self.success[0]})
        if not self.end_flag[0]:
            if self.goal(self):
                self.end_flag[0], self.success[0] = True, True
            elif self.take_action_cnt[0] >= self.step_lim or not self.success[0]:
                self.end_flag[0], self.success[0] = True, False
        return all(self.end_flag)

    def left_height(self):
        return float(pose_from_joints(self.robot_manager.q['left'])[2])


class DebugTaskEnv:
    """XPolicyLab's debug client (utils/debug_env_client.py TestEnv): no robot manager, 20 steps, zeros."""

    def __init__(self, steps=20):
        self.episode_step, self.episode_step_limit, self.actions = 0, steps, []

    def get_obs(self):
        vision = {name: {'color': np.zeros((480, 640, 3), dtype=np.uint8)} for name in CAMERAS}
        state = {}
        for arm in ('left', 'right'):
            state[f'{arm}_arm_joint_state'] = np.zeros(6, dtype=np.float32)
            state[f'{arm}_ee_joint_state'] = np.zeros(1, dtype=np.float32)
        return {'vision': vision, 'state': state, 'instruction': 'language instruction'}

    def take_action(self, action):
        assert {key: len(value) for key, value in action.items()} == {
            'left_arm_joint_state': 6, 'left_ee_joint_state': 1, 'right_arm_joint_state': 6,
            'right_ee_joint_state': 1}, action
        self.actions.append(action)
        self.episode_step += 1

    def is_episode_end(self):
        return self.episode_step >= self.episode_step_limit
