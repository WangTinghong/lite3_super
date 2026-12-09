# Copyright (c) 2026-2027 zh
"""计算前足触地前的下降速度代价。"""
import torch
PERIOD_S = .54
LANDING_BAND_M = .065
DOWN_TARGET_MPS = .55
DOWN_SCALE_MPS = .50
LANDING_MAX_COST = .18
SWING_START_FRACTION = .55


def landing_loss(clearance, contact, leg_phase, dt, stance_fraction):
    """以 20 ms 模型步长测量前足落地前的下降速度。"""
    front = clearance[..., :2]
    down = (front[:, :-1] - front[:, 1:]) / dt
    excess = (down - DOWN_TARGET_MPS).clamp_min(0.).square()
    cost = excess / (DOWN_SCALE_MPS**2 + excess)
    with torch.no_grad():
        swing = (leg_phase[:, :-1, :2] - stance_fraction) / (1. - stance_fraction)
        descent = ((swing - SWING_START_FRACTION) / .25).clamp(0., 1.)
        near_ground = (1. - front[:, :-1] / LANDING_BAND_M).clamp(0., 1.)
        airborne = (contact[:, :-1, :2] < .5) & (front[:, :-1] > .003)
        weight = descent * near_ground * airborne
    per_foot = (weight * cost).sum(1) / weight.sum(1).clamp_min(1.)
    rate = LANDING_MAX_COST * .5 * (per_foot.mean(-1) + per_foot.amax(-1))
    return rate, (weight * cost > 0.).sum(1)
