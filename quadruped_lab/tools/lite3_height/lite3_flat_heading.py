# Copyright (c) 2026-2027 zh
"""分层抽取直行样本并记录更新覆盖率。"""
from contextlib import ExitStack, contextmanager
from dataclasses import fields
from functools import wraps
import math
from pathlib import Path
import runpy
import sys
from unittest.mock import patch
import torch
HEADING_MAX = .12
HEADING_SCALE_DEG = 5.
HEADING_SCALE_SQ = math.radians(HEADING_SCALE_DEG) ** 2
FORWARD_SPEED_MPS = .55
FLAT_SEED_FRACTION = .15
ROLL_MAX_COST = .04
ROLL_RATE_SCALE = .20
YAW_WINDOW_MAX_COST = .03
YAW_WINDOW_RATE_SCALE_DEG_S = 1.0
WINDOW_FLAT_PROBES = ((0., 0.), (.4, 0.), (-.4, 0.), (0., .4), (0., -.4))


def local_flat_forward(command, flat_weight, minimum_speed=0.):
    vx = command[:, 0]
    moving = (vx > 0) & (vx >= minimum_speed)
    return moving & (command[:, 1:].abs().amax(-1) < 1e-3) & (flat_weight >= .90)


def roll_rate_cost(command, flat_weight, body_roll_rate):
    active = local_flat_forward(command, flat_weight, FORWARD_SPEED_MPS)
    rate_sq = body_roll_rate.square()
    return active * flat_weight * ROLL_MAX_COST * rate_sq / (ROLL_RATE_SCALE ** 2 + rate_sq)


def yaw_window_cost(yaw_start, yaw_end, duration, discounted_duration, eligible, survival):
    delta = yaw_end - yaw_start
    mean_yaw_rate = delta.sin().atan2(delta.cos()) / duration
    scaled_sq = (mean_yaw_rate / math.radians(YAW_WINDOW_RATE_SCALE_DEG_S)).square()
    return eligible * survival.detach() * discounted_duration * YAW_WINDOW_MAX_COST * scaled_sq / (1. + scaled_sq)


def window_flat_weight(task, xy, probes):
    # 与任务的五点平地权重同式，探针在 runner 初始化时已放到设备上。
    heights = task.surface_height(xy.detach()[:, None] + probes)
    return (1. - (heights.amax(-1) - heights.amin(-1)) / .03).clamp(0., 1.)


def window_yaw_objective(original, flat_ground_weight):
    @wraps(original)
    def rollout(imagination, seed):
        step = imagination.step
        endpoint = seed.state

        def capture_endpoint(state, history):
            nonlocal endpoint
            result = step(state, history)
            endpoint = result[0]
            return result

        with patch.object(imagination, "step", capture_endpoint):
            data = original(imagination, seed)
        task, cfg = imagination.task, imagination.config
        with torch.no_grad():
            start_flat = flat_ground_weight(task, seed.state.physical)
            end_flat = flat_ground_weight(task, endpoint.physical)
            eligible = (
                local_flat_forward(seed.state.command, start_flat, FORWARD_SPEED_MPS)
                & local_flat_forward(endpoint.command, end_flat, FORWARD_SPEED_MPS)
                & ((endpoint.command - seed.state.command).abs().amax(-1) < 1e-3)
            )
        seconds = cfg.horizon * task.dt
        discounted_seconds = task.dt * sum(cfg.gamma ** k for k in range(cfg.horizon))
        cost = yaw_window_cost(task.yaw(seed.state), task.yaw(endpoint), seconds,
                               discounted_seconds, eligible, data.survival)
        data.objective = data.objective - cost
        return data
    return rollout


@torch.no_grad()
def stratify_seed_batch(seed, is_flat, sample_candidates):
    flat = is_flat(seed.state)
    target = math.ceil(len(flat) * FLAT_SEED_FRACTION)
    missing = target - int(flat.sum())
    if missing <= 0:
        return seed
    pool = sample_candidates(len(flat) * 8)
    eligible = is_flat(pool.state).nonzero().flatten()[:missing]
    replace = (~flat).nonzero().flatten()[:len(eligible)]
    chosen = pool.index(eligible)
    # 状态与观测历史一起替换，原批次可能来自 CUDA 图的持久缓冲区。
    state = seed.state.map(torch.clone)
    for field in fields(state):
        getattr(state, field.name)[replace] = getattr(chosen.state, field.name)
    history = seed.history.clone()
    history[replace] = chosen.history
    return type(seed)(state, history)


def stratified_sampler(runner, uniform, is_flat):
    """额外候选使用独立随机流，保留原采样器及其他模块的随机数序列。"""
    device = runner.device
    if device.type == "cuda" and device.index is None:
        device = torch.device("cuda", torch.cuda.current_device())
    cuda = device.type == "cuda"
    devices = [device.index] if cuda else []
    generator = torch.Generator(device=device).manual_seed(torch.initial_seed() + 37)

    def sample_candidates(size):
        with torch.random.fork_rng(devices=devices):
            if cuda:
                torch.cuda.set_rng_state(generator.get_state(), device)
                batch = runner.replay.sample_seeds(size)
                generator.set_state(torch.cuda.get_rng_state(device))
            else:
                torch.set_rng_state(generator.get_state())
                batch = runner.replay.sample_seeds(size)
                generator.set_state(torch.get_rng_state())
        return batch

    def sample():
        return stratify_seed_batch(uniform(), is_flat, sample_candidates)

    return sample


def heading_cost(command, error, flat, dedicated):
    vx, vy, wz = command.unbind(-1)
    gate = ((vx-.40)/.15).clamp(0., 1.) * flat * dedicated * (vy.abs()<1e-3) * (wz.abs()<1e-3)
    # 航向误差跨 ±π 连续，小角度下等价于弧度误差平方。
    chord_sq = 4 * (.5 * error).sin().square()
    return gate * HEADING_MAX * chord_sq / (HEADING_SCALE_SQ + chord_sq)


@contextmanager
def audit_actor_seeds(learner_types, inspect_batch):
    """在 CUDA 图之外观察送入 actor 的批次和成功的优化器步。"""
    rows = []

    def observe(improve):
        @wraps(improve)
        def measured(learner, seed, *, freeze_actor=False, **kwargs):
            with torch.no_grad():
                counts = inspect_batch(learner.task, seed.state)
                before = learner.actor_updates.clone()
                lr = counts.new_tensor(0., dtype=torch.float64)
                lr.copy_(torch.as_tensor(learner.actor_optimizer.param_groups[0]["lr"], device=counts.device))
            metrics = improve(learner, seed, freeze_actor=freeze_actor, **kwargs)
            with torch.no_grad():
                successful = learner.actor_updates > before
                rows.append(torch.cat((counts.to(torch.float64), torch.stack((
                    lr.new_tensor(freeze_actor), successful.to(lr.dtype), lr)))))
            return metrics
        return measured

    originals = [(cls, cls.improve) for cls in learner_types if "improve" in vars(cls)]
    with ExitStack() as hooks:
        for cls, improve in originals:
            hooks.enter_context(patch.object(cls, "improve", observe(improve)))
        yield rows


def summarize_actor_seeds(rows):
    if not rows:
        records = torch.empty((0, 11))
    else:
        records = torch.stack(rows).cpu()
    updated, frozen = records[:, -2].bool(), records[:, -3].bool()
    used = records[updated & ~frozen & (records[:, -1] > 0)]
    total, flat_any, dedicated_any, local, dedicated, established, angle, cost = used[:, :-3].sum(0).tolist()
    return dict(
        attempted_batches=len(records), frozen_batches=int(frozen.sum()), optimizer_steps=len(used),
        skipped_unfrozen_batches=int((~frozen & ~updated).sum()), used_seed_draws=int(total),
        any_forward_flat_seed_draws=int(flat_any),
        any_forward_dedicated_flat_seed_draws=int(dedicated_any),
        any_forward_flat_fraction=flat_any/total if total else None,
        any_forward_dedicated_flat_fraction=dedicated_any/total if total else None,
        forward_speed_threshold_mps=FORWARD_SPEED_MPS,
        locally_flat_seed_draws=int(local), dedicated_flat_seed_draws=int(dedicated),
        established_seed_draws=int(established),
        locally_flat_fraction=local/total if total else None,
        dedicated_flat_fraction=dedicated/total if total else None,
        established_fraction=established/total if total else None,
        mean_established_abs_heading_deg=angle/established if established else None,
        mean_established_penalty_at_seed=cost/established if established else None,
        applied_lr_range=[float(used[:, -1].min()), float(used[:, -1].max())] if len(used) else None,
    )


def fit(args, *, apply_heading=True, stratified=False, apply_roll=False, apply_window_yaw=False):
    import experiment as exp
    from agents.supermimic.cuda_graph import CudaGraphLearner
    from agents.supermimic.imagine import Imagination
    from agents.supermimic.interfaces import TaskState
    from agents.supermimic.learner import Learner
    from agents.supermimic.runner import SuperMimicRunner
    from src.tasks.locomotion.go2_supermimic.mdp import reference_task, terrain_rewards
    from src.tasks.locomotion.go2_supermimic.mdp.reference_state import ANGULAR_BODY, POSE
    from src.tasks.locomotion.go2_supermimic.mdp.state_spec import ELAPSED_TIME, HEADING_TARGET
    from src.tasks.locomotion.go2_supermimic.rl.transition_adapter import Go2TransitionAdapter

    Task = reference_task.Go2ReferenceTaskModel
    mode, flat_mode = terrain_rewards.COMMAND_MODE, terrain_rewards.FLAT_FORWARD_MODE
    initial, advance, step = Go2TransitionAdapter._reset_rows, Task.advance, Go2TransitionAdapter.step
    configure_sampling = SuperMimicRunner._configure_sampling
    original_terms = reference_task.reference_reward_terms
    coverage = None
    window_probes = None

    def reset_rows(adapter, ids):
        result = initial(adapter, ids)
        if not adapter.play:
            state = adapter._state
            rows = ids[state.memory[ids, mode] == flat_mode]
            yaw = adapter.task.yaw(state)
            state.memory[rows, HEADING_TARGET] = yaw[rows]
        return result

    def advance_with_reference(task, state, action, next_physical, *, contact_times=None):
        result = advance(task, state, action, next_physical, contact_times=contact_times)
        stay = state.memory[:, mode] == flat_mode
        next_flat = result.memory[:, mode] == flat_mode
        reference = torch.where(stay, state.memory[:, HEADING_TARGET], task.yaw(result).detach())
        heading = torch.where(next_flat, reference, result.memory[:, HEADING_TARGET])
        memory = torch.cat((result.memory[:, :HEADING_TARGET], heading[:, None],
                            result.memory[:, HEADING_TARGET+1:]), dim=-1)
        return TaskState(result.physical, memory, result.command, result.context)

    def terms(task, state, action, next_state, failure):
        values = original_terms(task, state, action, next_state, failure)
        error = task.yaw(next_state) - state.memory[:, HEADING_TARGET]
        dedicated = state.memory[:, mode] == flat_mode
        flat = terrain_rewards.flat_ground_weight(task, next_state.physical)
        cost = heading_cost(state.command, error, flat, dedicated)
        # 现有奖励接口按以下权重结算，避免给检查点增加配置字段。
        values["track_angular_velocity"] = (
            values["track_angular_velocity"] - cost / task.cfg.reward.scales.track_angular_velocity)
        return values

    def roll_terms(task, state, action, next_state, failure):
        values = original_terms(task, state, action, next_state, failure)
        roll = next_state.physical[:, ANGULAR_BODY][:, 0]
        flat = terrain_rewards.flat_ground_weight(task, next_state.physical)
        weight = task.cfg.reward.scales.body_ang_vel
        values["body_ang_vel"] = values["body_ang_vel"] - roll_rate_cost(state.command, flat, roll) / weight
        return values

    def counted_step(adapter, actions):
        nonlocal coverage
        result = step(adapter, actions)
        if not adapter.play:
            state = result.final_state
            dedicated = (state.memory[:, mode] == flat_mode) & (state.command[:, 0] >= FORWARD_SPEED_MPS)
            straight = dedicated & (state.command[:, 1:].abs().amax(-1) < 1e-3)
            established = straight & (state.memory[:, ELAPSED_TIME] >= 1.2)
            sample = torch.stack((dedicated.sum(), straight.sum(), established.sum()))
            coverage = sample if coverage is None else coverage + sample
        return result

    def inspect_batch(task, state):
        flat = terrain_rewards.flat_ground_weight(task, state.physical)
        flat_forward = local_flat_forward(state.command, flat)
        dedicated_forward = flat_forward & (state.memory[:, mode] == flat_mode)
        local = flat_forward & (state.command[:, 0] >= FORWARD_SPEED_MPS)
        dedicated = local & (state.memory[:, mode] == flat_mode)
        established = dedicated & (state.memory[:, ELAPSED_TIME] >= 1.2)
        error = task.yaw(state) - state.memory[:, HEADING_TARGET]
        angle = torch.where(established, error.sin().atan2(error.cos()).abs().rad2deg(), 0.).sum()
        cost = heading_cost(state.command, error, flat, established).sum()
        return torch.stack((local.new_full((), local.numel(), dtype=torch.long), flat_forward.sum(),
                            dedicated_forward.sum(), local.sum(), dedicated.sum(), established.sum(), angle, cost))

    def window_flat_gate(task, physical):
        return window_flat_weight(task, physical[:, POSE][:, :2], window_probes)

    def configure_actor_sampling(runner):
        nonlocal window_probes
        configure_sampling(runner)
        if apply_window_yaw:
            window_probes = runner.task.default_joint_pos.new_tensor(WINDOW_FLAT_PROBES)
        if not stratified:
            return
        uniform = runner._seed_sampling
        if uniform is None:
            def uniform():
                return runner.replay.sample_seeds(runner.config.imag_batch)

        def is_flat(state):
            flat = terrain_rewards.flat_ground_weight(runner.task, state.physical)
            return local_flat_forward(state.command, flat, minimum_speed=FORWARD_SPEED_MPS)

        runner._seed_sampling = stratified_sampler(runner, uniform, is_flat)

    sys.argv = [exp.__file__, "fit", *args]
    with ExitStack() as hooks:
        hooks.enter_context(patch.object(Go2TransitionAdapter, "step", counted_step))
        batches = hooks.enter_context(audit_actor_seeds((Learner, CudaGraphLearner), inspect_batch))
        if stratified or apply_window_yaw:
            hooks.enter_context(patch.object(SuperMimicRunner, "_configure_sampling", configure_actor_sampling))
        if apply_heading:
            hooks.enter_context(patch.object(Go2TransitionAdapter, "_reset_rows", reset_rows))
            hooks.enter_context(patch.object(Task, "advance", advance_with_reference))
            hooks.enter_context(patch.object(reference_task, "reference_reward_terms", terms))
        if apply_roll:
            hooks.enter_context(patch.object(reference_task, "reference_reward_terms", roll_terms))
        if apply_window_yaw:
            objective = window_yaw_objective(Imagination.rollout, window_flat_gate)
            hooks.enter_context(patch.object(Imagination, "rollout", objective))
        runpy.run_path(exp.__file__, run_name="__main__")
    if coverage is None:
        raise RuntimeError("Training did not collect any policy steps")
    dedicated, straight, established = coverage.tolist()
    out = Path(args[args.index("--log-root")+1]).parent
    audit = summarize_actor_seeds(batches)
    if not apply_heading:
        # 普通续训的目标角槽位可能有不同语义。
        audit.pop("mean_established_abs_heading_deg", None)
        audit.pop("mean_established_penalty_at_seed", None)
    if stratified:
        audit["target_flat_fraction"] = FLAT_SEED_FRACTION
        audit["met_flat_fraction"] = (audit["locally_flat_fraction"] or 0.) >= FLAT_SEED_FRACTION
    exp.json_out(out/"heading_coverage.json", dict(dedicated_steps=dedicated, zero_turn_steps=straight,
                                                  zero_turn_steps_after_1p2s=established, actor=audit))
    print(f"Actor update audit: {audit}", flush=True)
    if apply_heading and (not established or straight != dedicated):
        raise RuntimeError(f"Unexpected nonzero turn commands or inadequate coverage; see {out/'heading_coverage.json'}")
