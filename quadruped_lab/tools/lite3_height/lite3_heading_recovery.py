# Copyright (c) 2026-2027 zh
"""用陀螺仪积分构造相对航向观测。"""
from contextlib import ExitStack, contextmanager
from dataclasses import replace
import math
from unittest.mock import patch
import torch
from lite3_flat_heading import FORWARD_SPEED_MPS, local_flat_forward
BASE_WIDTH = 47
EXTRA_WIDTH = 2
GOAL_DEG = 12.
HEADING_REWARD = .60
YAW_DAMPING_FULL_DEG = 3.
YAW_DAMPING_OFF_DEG = 6.


def straight(command):
    return (command[:, 0] >= FORWARD_SPEED_MPS) & (command[:, 1:].abs().amax(-1) < 1e-3)


def heading_enabled(command, flat_mode, playback, *, keep_heading_at_stop=False):
    moving = straight(command) & (flat_mode | playback)
    if keep_heading_at_stop:
        return moving | (playback & (command.abs().amax(-1) < 1e-3))
    return moving


def update_heading_error(error, rate, next_rate, dt, active):
    delta = error - .5 * dt * (rate + next_rate)
    return torch.where(active, delta.sin().atan2(delta.cos()), 0.)


def relax_zero_yaw_reward(original, heading_error, active):
    """平地自主纠偏时放宽零偏航角速度追踪，靠近目标时恢复阻尼。"""
    error_deg = heading_error.detach().abs().rad2deg()
    relaxation = ((error_deg - YAW_DAMPING_FULL_DEG) /
                  (YAW_DAMPING_OFF_DEG - YAW_DAMPING_FULL_DEG)).clamp(0., 1.)
    return original + active * relaxation * (1. - original)


@contextmanager
def heading_task(*, train=False, goal_deg=0., relax_yaw=False, keep_heading_at_stop=False):
    from agents.supermimic.interfaces import TaskState
    from src.tasks.locomotion.go2_supermimic.mdp import reference_task, terrain_rewards
    from src.tasks.locomotion.go2_supermimic.mdp.state_spec import COMMAND_MODE, COMMAND_OVERRIDE, HEADING_TARGET
    from src.tasks.locomotion.go2_supermimic.rl import runner as task_runner
    from src.tasks.locomotion.go2_supermimic.rl.transition_adapter import Go2TransitionAdapter

    Task = reference_task.Go2ReferenceTaskModel
    init, observe, advance = Task.__init__, Task.observe, Task.advance
    privileged = Task.privileged
    reset_rows = Go2TransitionAdapter._reset_rows
    reward_terms = reference_task.reference_reward_terms
    metadata = task_runner.deployment_metadata
    flat_mode = terrain_rewards.FLAT_FORWARD_MODE

    def initialize(task, *args, **kwargs):
        init(task, *args, **kwargs)
        if task.spec.observation_dim != BASE_WIDTH:
            raise ValueError("Heading pilot expects the 47-channel Lite3 actor")
        task.observation_term_dims += (EXTRA_WIDTH,)
        task.memory_dim += 1
        task.spec = replace(task.spec, observation_dim=BASE_WIDTH + EXTRA_WIDTH, memory_dim=task.memory_dim,
                            semantic_id=task.spec.semantic_id + ":imu_relative_heading_v1")

    def enabled(state):
        mode = state.memory[:, COMMAND_MODE] == flat_mode
        playback = state.memory[:, COMMAND_OVERRIDE].bool()
        return heading_enabled(state.command, mode, playback, keep_heading_at_stop=keep_heading_at_stop)

    def reset_heading(adapter, ids):
        reset_rows(adapter, ids)
        state = adapter._state
        active = enabled(state.index(ids))
        if adapter.play:
            targets = state.memory.new_full((len(ids),), math.radians(goal_deg))
        else:
            targets = torch.randint(-1, 2, ids.shape, device=state.memory.device) * math.radians(GOAL_DEG)
        state.memory[ids, -1] = torch.where(active, targets, 0.)

    def observe_heading(task, state, *, noisy=False):
        frame = observe(task, state, noisy=noisy)
        error = torch.where(enabled(state), state.memory[:, -1], 0.)
        return torch.cat((frame, error.sin()[:, None], (error.cos() - 1.)[:, None]), -1)

    def advance_heading(task, state, action, next_physical, *, contact_times=None):
        result = advance(task, state, action, next_physical, contact_times=contact_times)
        before = task.tracking_velocity(state)[:, 2]
        after = task.tracking_velocity(result)[:, 2]
        error = update_heading_error(state.memory[:, -1], before, after, task.dt, enabled(state) & enabled(result))
        return TaskState(result.physical, torch.cat((result.memory, error[:, None]), -1),
                         result.command, result.context)

    def privileged_heading(task, state):
        heading = torch.where(enabled(state), task.yaw(state) + state.memory[:, -1],
                              state.memory[:, HEADING_TARGET])
        memory = torch.cat((state.memory[:, :HEADING_TARGET], heading[:, None],
                            state.memory[:, HEADING_TARGET + 1:]), -1)
        return privileged(task, TaskState(state.physical, memory, state.command, state.context))

    def reward_heading(task, state, action, result, failure):
        terms = reward_terms(task, state, action, result, failure)
        flat = terrain_rewards.flat_ground_weight(task, result.physical)
        active = enabled(state) & enabled(result) & local_flat_forward(state.command, flat, FORWARD_SPEED_MPS)
        angular = terms["track_angular_velocity"]
        if relax_yaw:
            angular = relax_zero_yaw_reward(angular, state.memory[:, -1], active)
        sq = (.5 * result.memory[:, -1]).sin().square()
        cost = active * HEADING_REWARD * sq / (math.sin(math.radians(3.)) ** 2 + sq)
        terms["track_angular_velocity"] = angular - cost / task.cfg.reward.scales.track_angular_velocity
        return terms

    def heading_metadata(*args, **kwargs):
        values = metadata(*args, **kwargs)
        values["observation_layout"].extend([
            {"name": "relative_heading_error_sin", "width": 1},
            {"name": "relative_heading_error_cos_minus_one", "width": 1},
        ])
        values["heading_reference"] = "episode target; integrate IMU vertical gyro at control dt"
        return values

    with ExitStack() as hooks:
        hooks.enter_context(patch.object(Task, "__init__", initialize))
        hooks.enter_context(patch.object(Task, "observe", observe_heading))
        hooks.enter_context(patch.object(Task, "advance", advance_heading))
        hooks.enter_context(patch.object(Task, "privileged", privileged_heading))
        hooks.enter_context(patch.object(Go2TransitionAdapter, "_reset_rows", reset_heading))
        if train:
            hooks.enter_context(patch.object(reference_task, "reference_reward_terms", reward_heading))
            hooks.enter_context(patch.object(task_runner, "deployment_metadata", heading_metadata))
        yield
