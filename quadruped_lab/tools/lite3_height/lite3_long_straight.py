# Copyright (c) 2026-2027 zh
"""计算轨迹偏移代价。"""
import math
import torch
from lite3_support_handoff import bounded, complete_cycles


def drift_cost(pose, start, velocity, reference_delta, cycle, dt):
    angle = pose[..., 2] - (start[:, 2] + reference_delta)[:, None]
    error = angle.sin().atan2(angle.cos())
    delta = torch.cat((start[:, None, 2], pose[..., 2]), dim=1).diff(dim=1)
    turn_rate = delta.sin().atan2(delta.cos()) / dt
    sideways = angle.sin() * velocity[..., 0] + angle.cos() * velocity[..., 1]
    bias_vy = complete_cycles(sideways, cycle).mean(-1)
    bias_turn = complete_cycles(turn_rate, cycle).mean(-1)
    bias_heading = complete_cycles(error, cycle).mean(-1)
    return (.24 * bounded(bias_vy, .018).mean(-1)
            + .14 * bounded(bias_turn, math.radians(.7)).mean(-1)
            + .13 * bounded(bias_heading, math.radians(.8)).mean(-1))
