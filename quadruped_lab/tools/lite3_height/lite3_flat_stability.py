# Copyright (c) 2026-2027 zh
"""估计支撑力及左右腿冲量差。"""
SPEEDS = (.60, .75, .85, 1.)
SEEDS = (61, 62)


def cycle_imbalance(loads, cycle):
    """每个周期分别比较两前足、两后足的竖直冲量，采样间隔在比值中约掉。"""
    cycles = loads.shape[-2] // cycle
    if not cycles:
        raise ValueError("Need at least one complete stride")
    impulse = loads[..., -cycles * cycle:, :].unflatten(-2, (cycles, cycle)).sum(-2)
    left, right = impulse[..., ::2], impulse[..., 1::2]
    return (left - right) / (left + right).clamp_min(1.)


def foot_support(physical):
    from src.tasks.locomotion.go2_supermimic.mdp.reference_state import CONTACT_FOUND, FOOT_CONTACT_FORCE

    contact = physical[..., CONTACT_FOUND].clamp(0., 1.)
    fz = physical[..., FOOT_CONTACT_FORCE].unflatten(-1, (4, 3))[..., 2]
    return contact * fz.abs(), contact
