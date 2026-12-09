# Copyright (c) 2026-2027 zh
"""约束机体角速度和竖直起伏。"""
import math
from unittest.mock import patch
import lite3_flat_heading as flat_heading
import lite3_pitch_pilot as pilot
from lite3_flat_stability import foot_support
from lite3_long_straight import drift_cost
from lite3_straight_recovery import posture_guard
from lite3_support_handoff import bounded, complete_cycles, fit
SEED_FRACTION = .40


def trunk_cost(angular, gravity, height, loads, contact, cycle):
    roll_rate = angular[..., 0]
    pitch_rate = (angular[..., 2] * gravity[..., 1] - angular[..., 1] * gravity[..., 2])
    pitch_rate = pitch_rate / gravity[..., 1:].norm(dim=-1).clamp_min(.05)
    roll = complete_cycles(roll_rate, cycle)
    pitch = complete_cycles(pitch_rate, cycle)
    height = complete_cycles(height, cycle)
    rate = .16 * bounded(roll, math.radians(12.)).mean((1, 2))
    rate = rate + .22 * bounded(pitch, math.radians(18.)).mean((1, 2))
    heave = .06 * bounded(height - height.mean(-1, keepdim=True), .008).mean((1, 2))

    new_contact = contact.detach().diff(dim=1).clamp_min(0.)
    rising_load = loads.diff(dim=1).clamp_min(0.)
    force_cost = (new_contact * bounded(rising_load, 35.)).sum(1) / new_contact.sum(1).clamp_min(1.)
    landing = .10 * (.5 * force_cost.mean(1) + .5 * force_cost.amax(1))
    return rate + heave + landing


def fit_arm(arm, anchors, heights, args, *, extra_cost=None, gait_speeds=pilot.SPEEDS, gait_cycles=None,
            control_dt=.02):
    from src.tasks.locomotion.go2_supermimic.mdp import terrain_rewards
    from src.tasks.locomotion.go2_supermimic.mdp.reference_state import ANGULAR_BODY, GRAVITY, HEIGHT, POSE, VELOCITY_HEADING
    from src.tasks.locomotion.go2_supermimic.mdp.state_spec import ELAPSED_TIME

    old_sampler = flat_heading.stratified_sampler

    def choose_steady_flat(runner, uniform, _is_flat):
        def mask(state):
            vx = state.command[:, 0]
            speeds = vx.new_tensor(gait_speeds)
            flat = terrain_rewards.flat_ground_weight(runner.task, state.physical)
            straight = flat_heading.local_flat_forward(state.command, flat, min(gait_speeds))
            return (straight & (state.memory[:, terrain_rewards.COMMAND_MODE] == terrain_rewards.FLAT_FORWARD_MODE)
                    & (state.memory[:, ELAPSED_TIME] >= pilot.MIN_ELAPSED_S)
                    & ((vx[:, None]-speeds).abs().amin(-1) < 1e-4))
        return old_sampler(runner, uniform, mask)

    def loss(history, start, physical, cycle):
        gravity = physical[..., GRAVITY]
        heading_offset = history[:, -1, -2].atan2(1. + history[:, -1, -1])
        cost = (drift_cost(physical[..., POSE], start[..., POSE], physical[..., VELOCITY_HEADING][..., :2],
                           heading_offset, cycle, control_dt)
                + posture_guard(gravity, cycle, history[:, -1, 42]))
        if arm == "trunk":
            loads, contact = foot_support(physical)
            cost = cost + trunk_cost(physical[..., ANGULAR_BODY], gravity,
                                     physical[..., HEIGHT].squeeze(-1), loads, contact, cycle)
        if extra_cost is not None:
            cost = cost + extra_cost(history, physical, cycle)
        return cost

    with patch.object(flat_heading, "FLAT_SEED_FRACTION", SEED_FRACTION), \
            patch.object(flat_heading, "stratified_sampler", choose_steady_flat):
        fit("height_refine", anchors, args, reference_heights=heights, extra_cost=loss,
            gait_speeds=gait_speeds, gait_cycles=gait_cycles)
