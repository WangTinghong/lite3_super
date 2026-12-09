# Copyright (c) 2026-2027 zh
"""计算整步周期内的姿态、速度和抬脚代价。"""
import math
import torch
from lite3_support_handoff import bounded, complete_cycles


def stride_cost(gravity, height, forward, front_clearance, command, cycle):
    roll = complete_cycles((-gravity[..., 1]).atan2(-gravity[..., 2]), cycle)
    pitch = complete_cycles(gravity[..., 0].atan2(gravity[..., 1:].norm(dim=-1)), cycle)
    z = complete_cycles(height, cycle)
    error = torch.stack((roll.abs() / math.radians(.40), pitch.abs() / math.radians(.75),
                         (z - z.mean(-1, keepdim=True)).abs() / .005), dim=-1).amax(-1)
    peaks = bounded(error, 1.).topk(max(1, cycle//4), dim=-1).values
    orientation = .32 * peaks.mean((1, 2))
    vx = complete_cycles(forward, cycle).mean(-1)
    speed = .15 * bounded(vx - command[:, None], .05).mean(-1)
    clearance = complete_cycles(front_clearance, cycle).amax(-2)
    lift = .12 * bounded((.043 - clearance).clamp_min(0.), .012).amax(-1).mean(-1)
    return orientation + speed + lift
