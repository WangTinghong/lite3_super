# Copyright (c) 2026-2027 zh
"""统一六档速度的评估条件。"""
from lite3_heading_recovery import heading_task
import lite3_touchdown_quality as touchdown
SPEEDS = (.30, .45, .60, .75, .85, 1.)
NUM_ENVS = 8


def measure(exp, path):
    with heading_task(keep_heading_at_stop=True):
        return touchdown.evaluate(exp, path, speeds=SPEEDS, num_envs=NUM_ENVS, motion_quality=True)
