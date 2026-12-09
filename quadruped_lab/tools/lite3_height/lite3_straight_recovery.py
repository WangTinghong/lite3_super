# Copyright (c) 2026-2027 zh
"""对直行姿态偏差施加约束。"""
import math
from lite3_support_handoff import bounded, complete_cycles


def posture_guard(gravity, cycle, speed):
    roll = complete_cycles((-gravity[..., 1]).atan2(-gravity[..., 2]), cycle)
    pitch = complete_cycles(gravity[..., 0].atan2(gravity[..., 1:].norm(dim=-1)), cycle)
    roll_mean = roll.mean(-1, keepdim=True)
    speed_fraction = ((speed - .70) / .30).clamp(0., 1.)
    roll_noise = bounded(roll - roll_mean, math.radians(.38))
    pitch_noise = bounded(pitch - pitch.mean(-1, keepdim=True), math.radians(.8))
    return ((.07 + .05 * speed_fraction) * bounded(roll_mean, math.radians(.25)).mean((1, 2))
            + .08 * roll_noise.mean((1, 2))
            + .08 * pitch_noise.mean((1, 2)))
