# Copyright (c) 2026-2027 zh
"""冻结编码器并更新动作网络。"""
import json
import math
from contextlib import nullcontext
from pathlib import Path
from unittest.mock import patch
import torch
from lite3_flat_heading import WINDOW_FLAT_PROBES, fit, local_flat_forward, window_flat_weight
from lite3_flat_stability import SPEEDS, cycle_imbalance, foot_support
from lite3_heading_recovery import heading_task
PITCH_MIN_SPEED = .85
PITCH_RATE_SCALE = .35
PITCH_MAX_COST = .04
ANCHOR_WEIGHT = 1.
ANCHOR_BATCH_PER_GROUP = 32
SPEED_MAX_COST = .08
SPEED_SCALE_MPS = .10
MIN_ELAPSED_S = 1.2
BALANCE_MAX_COST = .04
BALANCE_SCALE = .10
ROLL_BIAS_SCALE_DEG = 1.
ROLL_BIAS_MAX_COST = .04


def pitch_rate_cost(command, gyro, gravity, flat_weight, dedicated):
    cosine = gravity[:, 1:].norm(dim=-1).clamp_min(.05)
    rate = (gyro[:, 2] * gravity[:, 1] - gyro[:, 1] * gravity[:, 2]) / cosine
    rate_sq = rate.square()
    active = dedicated & local_flat_forward(command, flat_weight, PITCH_MIN_SPEED)
    return active * flat_weight * PITCH_MAX_COST * rate_sq / (PITCH_RATE_SCALE ** 2 + rate_sq)


def fit_pilot(args, *, pitch, apply_roll=True):
    from src.tasks.locomotion.go2_supermimic.mdp import reference_task, terrain_rewards
    from src.tasks.locomotion.go2_supermimic.mdp.reference_state import ANGULAR_BODY, GRAVITY

    with heading_task(train=True, relax_yaw=True, keep_heading_at_stop=True):
        original = reference_task.reference_reward_terms

        def terms(task, state, action, next_state, failure):
            values = original(task, state, action, next_state, failure)
            physical = next_state.physical
            flat = terrain_rewards.flat_ground_weight(task, physical)
            dedicated = state.memory[:, terrain_rewards.COMMAND_MODE] == terrain_rewards.FLAT_FORWARD_MODE
            cost = pitch_rate_cost(state.command, physical[:, ANGULAR_BODY], physical[:, GRAVITY], flat, dedicated)
            values["body_ang_vel"] = values["body_ang_vel"] - cost / task.cfg.reward.scales.body_ang_vel
            return values

        with (patch.object(reference_task, "reference_reward_terms", terms) if pitch else nullcontext()):
            fit(args, apply_heading=False, stratified=True, apply_roll=apply_roll)


def anchor_loss(actor, groups):
    histories, targets = [], []
    for h, a in groups.values():
        indices = torch.randint(len(h), (ANCHOR_BATCH_PER_GROUP,), device=h.device)
        histories.append(h[indices])
        targets.append(a[indices])
    return torch.nn.functional.mse_loss(actor(torch.cat(histories)), torch.cat(targets))


def speed_window_loss(mean_vx, target, eligible, survival, discounted_s):
    error_sq = (mean_vx - target).square()
    rate = SPEED_MAX_COST * error_sq / (SPEED_SCALE_MPS ** 2 + error_sq)
    return eligible * survival.detach() * discounted_s * rate


def balance_cost(physical, cycle):
    loads, _ = foot_support(physical)
    error = cycle_imbalance(loads, cycle).square()
    return BALANCE_MAX_COST * (error / (BALANCE_SCALE ** 2 + error)).mean((-2, -1))


def roll_bias_cost(gravity, cycle):
    """先对完整步态周期内的有符号横滚角求均值，再逐周期惩罚侧倾。"""
    cycles = gravity.shape[1] // cycle
    if not cycles:
        raise ValueError("Need at least one complete stride")
    g = gravity[:, -cycles * cycle:]
    roll = torch.atan2(-g[..., 1], (-g[..., 2]).clamp_min(1e-4))
    bias_sq = roll.unflatten(1, (cycles, cycle)).mean(-1).square()
    return ROLL_BIAS_MAX_COST * (bias_sq / (math.radians(ROLL_BIAS_SCALE_DEG) ** 2 + bias_sq)).mean(1)


def with_speed_window(imagination, counts, *, balance=False, roll_bias=False, gait_loss=None,
                      speed_penalty=True, weight_gait_by_survival=False, gait_uses_phase=False,
                      gait_all_speeds=False, gait_uses_start=False, gait_speeds=SPEEDS, gait_cycles=None):
    """记录稳态平地的预测窗口并扩展 actor 目标。"""
    from src.tasks.locomotion.go2_supermimic.mdp import terrain_rewards
    from src.tasks.locomotion.go2_supermimic.mdp.reference_state import GRAVITY, POSE, body_planar_velocity
    from src.tasks.locomotion.go2_supermimic.mdp.state_spec import ELAPSED_TIME

    task, cfg = imagination.task, imagination.config
    probes = task.default_joint_pos.new_tensor(WINDOW_FLAT_PROBES)
    discounted_s = task.dt * sum(cfg.gamma ** k for k in range(cfg.horizon))
    rollout, step = imagination.rollout, imagination.step
    mode, dedicated = terrain_rewards.COMMAND_MODE, terrain_rewards.FLAT_FORWARD_MODE
    track_gait_windows = roll_bias or gait_loss is not None
    extra_speeds = tuple(speed for speed in gait_speeds if speed not in (.85, 1.))
    speeds_by_cycle = {}
    if gait_cycles:
        if not (gait_loss and gait_all_speeds) or balance or roll_bias or set(gait_cycles) != set(gait_speeds):
            raise ValueError("Per-speed gait cycles require a gait objective for every selected speed")
        for speed, ticks in gait_cycles.items():
            if not 1 <= ticks <= cfg.horizon:
                raise ValueError("The imagination rollout must contain each complete gait cycle")
            speeds_by_cycle.setdefault(ticks, []).append(speed)
    if balance or track_gait_windows:
        from src.tasks.locomotion.go2_supermimic.mdp.state_spec import FOOT_NAMES
        gait = task.cfg.reward.gait
        cycle = round(gait.period / task.dt)
        if (tuple(FOOT_NAMES) != ("FL", "FR", "HL", "HR") or (gait.speed_period_points and not gait_cycles)
                or gait.train_fixed_bound or gait.bound_switch_speeds or not 1 <= cycle <= cfg.horizon
                or abs(cycle * task.dt - gait.period) > 1e-5):
            raise ValueError("Expected fixed Lite3 trot with a full stride inside the rollout")

    def constrained(seed):
        start = seed.state
        states = []

        def record(state, history):
            result = step(state, history)
            states.append(result[0])
            return result

        with patch.object(imagination, "step", record):
            data = rollout(seed)
        target = start.command[:, 0]
        with torch.no_grad():
            # 回合计时不能代表指令持续时间，同时检查近期历史和整个预测窗口。
            history_ok = (seed.history[:, :, 42:45] - start.command[:, None]).abs().amax((1, 2)) < 1e-3
            path = [start, *states]
            commands = torch.stack([s.command for s in path], dim=1)
            stable = (commands - start.command[:, None]).abs().amax((1, 2)) < 1e-3
            modes = torch.stack([s.memory[:, mode] for s in path], dim=1)
            xy = torch.stack([s.physical[:, POSE][:, :2] for s in path], dim=1)
            flat = window_flat_weight(task, xy.flatten(0, 1), probes).view_as(modes).amin(1)
            straight = local_flat_forward(start.command, flat, min(gait_speeds) if track_gait_windows else PITCH_MIN_SPEED)
            eligible = (straight & history_ok & stable & (modes == dedicated).all(1)
                        & (start.memory[:, ELAPSED_TIME] >= MIN_ELAPSED_S))
            at_085 = eligible & ((target - .85).abs() < 1e-4)
            at_100 = eligible & ((target - 1.).abs() < 1e-4)
            active = at_085 | at_100
            masks = {.85: at_085, 1.: at_100}
            # 设备计数器随 CUDA 图重放，统计实际送进想象目标的窗口。
            draws = [torch.ones_like(active).sum(), at_085.sum(), at_100.sum()]
            if track_gait_windows:
                gait_active = active
                for speed in extra_speeds:
                    at_speed = eligible & ((target - speed).abs() < 1e-4)
                    masks[speed] = at_speed
                    gait_active = gait_active | at_speed
                    draws.append(at_speed.sum())
            counts.add_(torch.stack(draws))
        physical = torch.stack([s.physical for s in states], dim=1)
        if speed_penalty:
            vx = body_planar_velocity(physical.flatten(0, 1))[:, 0]
            mean_vx = vx.reshape(len(target), cfg.horizon).mean(1)
            data.objective = data.objective - speed_window_loss(mean_vx, target, active, data.survival, discounted_s)
        if balance:
            cost = balance_cost(physical, cycle)
            data.objective = data.objective - active * discounted_s * data.survival.detach() * cost
        if roll_bias:
            cost = roll_bias_cost(physical[..., GRAVITY], cycle)
            data.objective = data.objective - gait_active * discounted_s * data.survival.detach() * cost
        if gait_loss is not None:
            eligible_gait = gait_active if gait_all_speeds or not gait_uses_phase else active
            gait_inputs = {}
            if gait_uses_phase:
                with torch.no_grad():
                    gait_inputs["phases"] = torch.stack([task.leg_phase(state) for state in states], dim=1)
            if gait_uses_start:
                gait_inputs["start"] = start
            if speeds_by_cycle:
                cost = torch.zeros_like(target)
                for ticks, speeds in speeds_by_cycle.items():
                    group = torch.stack([masks[speed] for speed in speeds]).any(0)
                    cost = cost + group * gait_loss(seed.history, physical, ticks, eligible=group, **gait_inputs)
            else:
                cost = gait_loss(seed.history, physical, cycle, eligible=eligible_gait, **gait_inputs)
            if weight_gait_by_survival:
                cost = cost * data.survival.detach()
            data.objective = data.objective - eligible_gait * discounted_s * cost
        return data

    return constrained


def fit_head_only(args, anchor_file, *, pitch, speed_window=False, balance=False, roll_bias=False,
                  gait_factory=None, apply_roll=True, speed_penalty=True, weight_gait_by_survival=False,
                  gait_uses_phase=False, gait_all_speeds=False, gait_uses_start=False, gait_speeds=SPEEDS,
                  gait_cycles=None):
    from agents.supermimic.policy import HistoryActor
    from agents.supermimic.runner import SuperMimicRunner

    original_load = SuperMimicRunner.load
    counts = None

    def load_and_freeze(runner, *load_args, **kwargs):
        nonlocal counts
        result = original_load(runner, *load_args, **kwargs)
        actor = runner.actor
        actor.requires_grad_(False)
        actor.actor.requires_grad_(True)
        groups = torch.load(anchor_file, map_location=runner.device, weights_only=True)
        imagination = runner.learner.imagination
        if speed_window:
            extra = gait_factory(actor, imagination.task) if gait_factory is not None else None
            n = 1 + len(gait_speeds) if roll_bias or extra is not None else 3
            counts = torch.zeros(n, device=runner.device, dtype=torch.long)
            original_rollout = with_speed_window(imagination, counts, balance=balance, roll_bias=roll_bias,
                                                 gait_loss=extra, speed_penalty=speed_penalty,
                                                 weight_gait_by_survival=weight_gait_by_survival,
                                                 gait_uses_phase=gait_uses_phase, gait_all_speeds=gait_all_speeds,
                                                 gait_uses_start=gait_uses_start, gait_speeds=gait_speeds,
                                                 gait_cycles=gait_cycles)
        else:
            original_rollout = imagination.rollout

        def anchored_rollout(seed):
            data = original_rollout(seed)
            data.objective = data.objective - ANCHOR_WEIGHT * anchor_loss(actor, groups)
            return data

        imagination.rollout = anchored_rollout
        return result

    with patch.object(HistoryActor, "apply_statistics", lambda self, stats: None), \
            patch.object(SuperMimicRunner, "load", load_and_freeze):
        fit_pilot(args, pitch=pitch, apply_roll=apply_roll)
    if speed_window:
        total, at_085, at_100, *low = counts.tolist()
        audit = dict(total_windows=total, active_085=at_085, active_100=at_100)
        if low:
            key = "roll_bias_windows" if roll_bias else "gait_windows"
            speeds = [speed for speed in gait_speeds if speed not in (.85, 1.)] + [.85, 1.]
            audit[key] = dict(zip(map(str, speeds), [*low, at_085, at_100], strict=True))
        out = Path(args[args.index("--log-root") + 1]).parent
        (out/"speed_coverage.json").write_text(json.dumps(audit, indent=2))
        print(f"Speed window coverage: {audit}", flush=True)
        if not at_085 or not at_100:
            raise RuntimeError("Missing 0.85 or 1.0 m/s steady flat windows during training")
        if low and not all(low):
            raise RuntimeError("Missing a requested steady flat speed during training")


def check_freeze(original, trained):
    if original.keys() != trained.keys():
        raise ValueError("Actor checkpoint layout changed")
    changed = [key for key in original if not torch.equal(original[key], trained[key])]
    unexpected = [key for key in changed if not key.startswith("actor.")]
    if not changed or unexpected:
        raise RuntimeError(f"Action head freeze check failed: changed={changed}, unexpected={unexpected}")
    return changed
