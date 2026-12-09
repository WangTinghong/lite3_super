# Copyright (c) 2026-2027 zh
"""计算周期平均高度及支撑交接代价。"""
import json
import math
from pathlib import Path
import torch
import lite3_pitch_pilot as pilot
from lite3_cadence_landing import PERIOD_S, landing_loss
from lite3_flat_stability import foot_support
TRUNK_TARGET_M = .283
HEIGHT_INCREMENT_M = .005
REFINED_HEIGHT_WEIGHT = .26
ROLL_RATE_WEIGHT = .08
ROLL_BIAS_WEIGHT = .18
HEIGHT_WEIGHT = .10
HEIGHT_DEADBAND_M = .001
HANDOFF_HALF_PHASE = .12


def bounded(value, scale):
    square = value.square()
    return square / (square + scale**2)


def complete_cycles(value, cycle):
    count = value.shape[1] // cycle
    if count < 1:
        raise ValueError("At least one complete trot cycle is required")
    return value[:, -count*cycle:].unflatten(1, (count, cycle))


def handoff_cost(load, lateral, gravity, angular, phase, dt, cycle):
    roll = (-gravity[..., 1]).atan2((-gravity[..., 2]).clamp_min(1e-4))
    bias = complete_cycles(roll, cycle).mean(-1)
    bias_cost = ROLL_BIAS_WEIGHT * bounded(bias, math.radians(.55)).mean(-1)

    with torch.no_grad():
        to_landing = torch.minimum(phase, 1. - phase).amin(-1)
        weight = (1. - to_landing / HANDOFF_HALF_PHASE).clamp(0., 1.)
    net_support = load.sum(-1).clamp_min(35.)
    front_share = load[..., :2].sum(-1) / net_support
    change = front_share.diff(dim=1) * (.02 / dt)
    roll_moment = (lateral * load).sum(-1) / (.15 * net_support)
    roll_injection = (roll_moment * angular[..., 0]).clamp_min(0.)
    pitch_rate = (angular[..., 2] * gravity[..., 1] - angular[..., 1] * gravity[..., 2])
    pitch_rate = pitch_rate / gravity[..., 1:].norm(dim=-1).clamp_min(.05)
    slots = weight[:, 1:]
    cost = (.40 * bounded(change, .18)
            + .40 * bounded(roll_injection[:, 1:], .09)
            + .20 * bounded((pitch_rate[:, 1:].abs() - .20).clamp_min(0.), .35))
    transfer_cost = ROLL_RATE_WEIGHT * (cost * slots).sum(1) / slots.sum(1).clamp_min(1.)
    return bias_cost + transfer_cost, (slots > .05).sum(1)


def posture_cost(height, cycle, *, target=TRUNK_TARGET_M, weight=HEIGHT_WEIGHT):
    mean_height = complete_cycles(height, cycle).mean(-1)
    error = ((mean_height - target).abs() - HEIGHT_DEADBAND_M).clamp_min(0.)
    return weight * bounded(error, .010).mean(-1)


def target_at_speed(speed, reference):
    low, high = reference
    fraction = ((speed - .70) / .30).clamp(0., 1.)
    return low + (high - low) * fraction + HEIGHT_INCREMENT_M


def fit(arm, anchors, args, *, reference_heights=None, extra_cost=None, gait_speeds=pilot.SPEEDS, gait_cycles=None):
    from src.assets.robots.lite3.constants import FOOT_COLLISION_RADIUS_M
    from src.tasks.locomotion.go2_supermimic.mdp.reference_state import ANGULAR_BODY, CONTACT_FOUND, FEET, GRAVITY, HEIGHT

    records = None

    def factory(_actor, task):
        nonlocal records
        gait = task.cfg.reward.gait
        if abs(gait.period - PERIOD_S) > 1e-6:
            raise ValueError("Support handoff requires the fixed 0.54 s gait")
        records = torch.zeros(6, dtype=torch.long, device=task.default_joint_pos.device)

        def loss(history, physical, cycle, *, eligible, phases, start=None):
            feet = physical[..., FEET].unflatten(-1, (4, 3))
            height = physical[..., HEIGHT].squeeze(-1)
            clearance = feet[..., 2] + height[..., None] - FOOT_COLLISION_RADIUS_M
            rate, landing_samples = landing_loss(clearance, physical[..., CONTACT_FOUND], phases, task.dt,
                                                 gait.stance_fraction)
            transfer, transfer_samples = handoff_cost(foot_support(physical)[0], feet[..., 1], physical[..., GRAVITY],
                                                       physical[..., ANGULAR_BODY], phases, task.dt, cycle)
            if reference_heights is None:
                upright = posture_cost(height, cycle)
            else:
                target = target_at_speed(history[:, -1, 42], reference_heights)
                upright = posture_cost(height, cycle, target=target[:, None], weight=REFINED_HEIGHT_WEIGHT)
            with torch.no_grad():
                records.add_(torch.stack((eligible.sum(),
                    (eligible * landing_samples[:, 0]).sum(), (eligible * landing_samples[:, 1]).sum(),
                    ((transfer_samples > 0) & eligible).sum(), (transfer_samples * eligible).sum(),
                    ((upright > 0.) & eligible).sum())))
            if arm != "control":
                rate = rate + transfer
            if arm in ("handoff_height", "height_refine"):
                rate = rate + upright
            if extra_cost is not None:
                rate = rate + extra_cost(history, start.physical, physical, cycle)
            return rate

        return loss

    pilot.fit_head_only(args, anchors, pitch=False, speed_window=True, apply_roll=False, speed_penalty=False,
                        gait_factory=factory, gait_uses_phase=True, gait_all_speeds=True,
                        gait_uses_start=extra_cost is not None, weight_gait_by_survival=True,
                        gait_speeds=gait_speeds, gait_cycles=gait_cycles)
    keys = ("eligible_windows", "fl_landing_samples", "fr_landing_samples",
            "handoff_windows", "handoff_samples", "height_outside_band_windows")
    audit = dict(zip(keys, records.tolist(), strict=True))
    if not (audit["fl_landing_samples"] and audit["fr_landing_samples"] and audit["handoff_samples"]):
        raise RuntimeError("Missing landing or handoff samples in the actor rollout")
    if arm in ("handoff_height", "height_refine") and not audit["height_outside_band_windows"]:
        raise RuntimeError("No eligible windows received the height penalty")
    output = Path(args[args.index("--log-root") + 1]).parent / "handoff_coverage.json"
    output.write_text(json.dumps(audit, indent=2))
    print(f"Handoff coverage ({arm}): {audit}", flush=True)
