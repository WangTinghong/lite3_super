# Copyright (c) 2026-2027 zh
"""组合横滚、支撑交接与做功代价。"""
import math
from lite3_flat_stability import foot_support
from lite3_support_handoff import bounded, complete_cycles
from lite3_trunk_stability import fit_arm
from lite3_whole_body_stability import stride_cost


def roll_and_work(gravity, angular, loads, lateral, contact, power, forward, command, work_ref, cycle):
    roll = complete_cycles((-gravity[..., 1]).atan2(-gravity[..., 2]), cycle)
    mean = roll.mean(-1, keepdim=True)
    speed_fraction = ((command - .70) / .30).clamp(0., 1.)
    bias = bounded((mean.abs() - math.radians(.08)).clamp_min(0.), math.radians(.23)).mean((1, 2))
    wobble = bounded(roll - mean, math.radians(.26)).mean((1, 2))

    onset = contact.detach().diff(dim=1).clamp_min(0.).amax(-1)
    support = loads[:, 1:].sum(-1)
    moment = (lateral[:, 1:] * loads[:, 1:]).sum(-1) / (.15 * support.clamp_min(35.))
    excite = (moment * angular[:, 1:, 0]).clamp_min(0.)
    handoff = (onset * bounded(excite, .09)).sum(1) / onset.sum(1).clamp_min(1.)

    work = complete_cycles(power, cycle).mean(-1)
    distance_rate = complete_cycles(forward, cycle).mean(-1).clamp_min(.35)
    target = work_ref[0] + (work_ref[1] - work_ref[0]) * speed_fraction
    work_excess = (work / distance_rate - target[:, None]).clamp_min(0.)
    return ((.12 + .09*speed_fraction)*bias + (.14 + .13*speed_fraction)*wobble
            + .09*handoff + .19*bounded(work_excess, 6.).mean(-1))


def train(anchors, refs, args, *, extra_cost=None, gait_speeds=None, gait_cycles=None, control_dt=.02,
          support_transfer_cost=None, cycle_posture_cost=None):
    import lite3_pitch_pilot as pilot
    from src.assets.robots.lite3.constants import FOOT_COLLISION_RADIUS_M
    from src.tasks.locomotion.go2_supermimic.mdp.reference_state import (
        ANGULAR_BODY, FEET, GRAVITY, HEIGHT, JOINT_TORQUE, JOINT_VELOCITY, body_planar_velocity,
    )

    def objective(history, physical, cycle):
        height = physical[..., HEIGHT].squeeze(-1)
        feet = physical[..., FEET].unflatten(-1, (4, 3))
        front_clearance = feet[..., :2, 2] + height[..., None] - FOOT_COLLISION_RADIUS_M
        forward = body_planar_velocity(physical.flatten(0, 1))[:, 0].view_as(height)
        command = history[:, -1, 42]
        loads, contact = foot_support(physical)
        power = (physical[..., JOINT_TORQUE] * physical[..., JOINT_VELOCITY]).clamp_min(0.).sum(-1)
        cost = (stride_cost(physical[..., GRAVITY], height, forward, front_clearance, command, cycle)
                + roll_and_work(physical[..., GRAVITY], physical[..., ANGULAR_BODY], loads,
                                feet[..., 1], contact, power, forward, command, refs["work"], cycle))
        if extra_cost is not None:
            cost = cost + extra_cost(physical[..., GRAVITY])
        if support_transfer_cost is not None:
            cost = cost + support_transfer_cost(feet, loads, contact, physical[..., GRAVITY],
                                               physical[..., ANGULAR_BODY], height, control_dt)
        if cycle_posture_cost is not None:
            cost = cost + cycle_posture_cost(physical[..., GRAVITY], cycle)
        return cost

    fit_arm("trunk", anchors, refs["height"], args, extra_cost=objective,
            gait_speeds=pilot.SPEEDS if gait_speeds is None else gait_speeds,
            gait_cycles=gait_cycles, control_dt=control_dt)
