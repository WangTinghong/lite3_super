#!/usr/bin/env python3
# Copyright (c) 2026-2027 zh
"""Lite3 局部高程图视觉 SuperMimic 训练入口。

设计要点：
1. 非对称感知：World Model / Critic 保持干净 77 点真值地形扫描；
   MOE Actor 并行接收 4 cm 分辨率局部高程图 [B, 31, 16] (x in [-0.36, 0.84], y in [-0.30, 0.30])
   与视觉有效性标志 vision_valid [B, 1]。
2. 零初始化残差热启动：从盲走 C54 model_1000.pt (49 维或 47 维) 起步时第 0 步动作完全等价，
   且 vision_valid=0 永久严格退化回本体盲走主干。
3. 台阶步态时钟松绑 + 分区参考锚点 + 防后立面卡脚塑形，避免盲走阶段 18 cm / 25 cm 步幅冲突。
"""

from __future__ import annotations

import argparse
from contextlib import ExitStack, contextmanager
from copy import deepcopy
from dataclasses import replace
import json
import math
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
from unittest.mock import patch

import torch


REPO_ROOT = Path(__file__).resolve().parents[1]
QUADRUPED_LAB = REPO_ROOT / "quadruped_lab"
SCRIPTS_DIR = REPO_ROOT / "scripts"
for path in (str(QUADRUPED_LAB), str(SCRIPTS_DIR)):
    if path not in sys.path:
        sys.path.insert(0, path)


DEFAULT_ELEVATION_SETTINGS = {
    "elevation_enabled": True,
    "elevation_x_bounds": [-0.36, 0.84],
    "elevation_y_bounds": [-0.30, 0.30],
    "elevation_resolution_m": 0.04,
    "elevation_latent_dim": 32,
    "elevation_height_clip_m": 1.2,
    "elevation_sensor_grad": True,
    "elevation_refresh_range": [3, 5],
    "elevation_edge_shift_m": 0.02,
    "elevation_edge_blur_prob": 0.5,
    "elevation_z_bias_m": 0.015,
    "elevation_noise_std_m": 0.008,
    "elevation_hole_prob": 0.08,
    "elevation_dropout_prob": 0.08,
    "elevation_odom_xy_drift_m": 0.015,
    "elevation_aux_loss_coef": 2.0,
    "elevation_vision_lr_scale": 3.0,
    "elevation_aux_scan_dim": 77,
}

VISION_TERRAIN_REWARD_OVERRIDES = {
    "front_riser_clearance_shortfall": -1.5,
    "next_tread_front_foot_shortfall": -1.2,
    "next_tread_body_shortfall": -0.9,
    "swing_clearance_shortfall": -2.0,
    "leg_collision": -2.5,
    "stumble": -0.5,
}


def smooth_step(value: torch.Tensor) -> torch.Tensor:
    clamped = value.clamp(0.0, 1.0)
    return clamped.square() * (3.0 - 2.0 * clamped)


def soften_stair_gait_terms(terms: dict[str, torch.Tensor], active_stair: torch.Tensor,
                            stair_gait_scale: float) -> dict[str, torch.Tensor]:
    """在台阶攀爬区按比例松绑固定周期步态时钟，平地区保持原始 1.0 权重。"""
    if not 0.0 <= stair_gait_scale <= 1.0:
        raise ValueError("stair_gait_scale must lie within [0, 1]")
    if stair_gait_scale == 1.0:
        return terms
    active = active_stair.to(dtype=next(iter(terms.values())).dtype).clamp(0.0, 1.0)
    factor = 1.0 - (1.0 - stair_gait_scale) * active
    updated = dict(terms)
    for key in ("foot_gait", "feet_air_time"):
        if key in updated:
            updated[key] = updated[key] * factor
    return updated


def back_riser_jam_penalty(foot_x: torch.Tensor, foot_z: torch.Tensor, contact: torch.Tensor,
                           edges: torch.Tensor, treads: torch.Tensor,
                           *, margin_m: float = 0.028) -> torch.Tensor:
    """惩罚踩在当前踏面后部且足端紧贴下一级立面（后墙卡脚）的情况。

    foot_x, foot_z, contact: [B, 4]
    edges: [B, S] 或 [S] 各阶前棱 x（递增），相邻踏面宽度为 edges[k+1] - edges[k]
    treads: [B, S] 或 [S] 各阶踏面高度 z
    """
    if edges.dim() == 1:
        edges = edges.unsqueeze(0)
        treads = treads.unsqueeze(0)
    if edges.shape[-1] < 2:
        return foot_x.new_zeros(foot_x.shape[0])
    next_edges = edges[:, None, 1:]    # [B, 1, S-1]
    cur_treads = treads[:, None, :-1]  # [B, 1, S-1]
    cur_edges = edges[:, None, :-1]    # [B, 1, S-1]
    dist_to_back_wall = next_edges - foot_x.unsqueeze(-1)
    on_cur_tread_x = smooth_step((foot_x.unsqueeze(-1) - cur_edges - 0.02) / 0.03)
    near_back_wall = smooth_step((margin_m - dist_to_back_wall) / margin_m) * smooth_step((dist_to_back_wall + 0.025) / 0.025)
    near_tread_z = smooth_step((0.06 - (foot_z.unsqueeze(-1) - cur_treads).abs()) / 0.04)
    per_leg = (on_cur_tread_x * near_back_wall * near_tread_z).amax(dim=-1) * (0.35 + 0.65 * contact.clamp(0.0, 1.0))
    return 0.5 * (per_leg.mean(dim=-1) + per_leg.amax(dim=-1))


def build_elevation_vision_settings(base_settings: dict, args: argparse.Namespace) -> dict:
    """将局部高程图视觉配置与命令行覆盖合入任务配置字典。"""
    settings = deepcopy(base_settings)
    algo = settings.setdefault("algo", {})
    for key, value in DEFAULT_ELEVATION_SETTINGS.items():
        algo[key] = deepcopy(value)
    algo["elevation_sensor_grad"] = not bool(args.disable_sensor_grad)
    algo["elevation_dropout_prob"] = float(args.dropout_prob)
    algo["elevation_refresh_range"] = [int(args.refresh_min), int(args.refresh_max)]
    algo["elevation_edge_shift_m"] = float(args.edge_shift_m)
    algo["elevation_z_bias_m"] = float(args.z_bias_m)
    algo["elevation_noise_std_m"] = float(args.noise_std_m)
    algo["elevation_hole_prob"] = float(args.hole_prob)
    algo["elevation_aux_loss_coef"] = float(args.aux_loss_coef)
    algo["elevation_vision_lr_scale"] = float(args.vision_lr_scale)
    if args.training_map_source in ("blind", "oracle"):
        # 同构消融仅改变地图是否可用，移除地图随机化和地形重建监督。
        algo.update(
            elevation_refresh_range=[1, 1],
            elevation_edge_shift_m=0.0,
            elevation_edge_blur_prob=0.0,
            elevation_z_bias_m=0.0,
            elevation_noise_std_m=0.0,
            elevation_hole_prob=0.0,
            elevation_odom_xy_drift_m=0.0,
            elevation_dropout_prob=float(args.training_map_source == "blind"),
            elevation_aux_loss_coef=0.0,
        )
    if args.warmup_iterations is not None:
        algo["warmup_iterations"] = int(args.warmup_iterations)
    if args.actor_lr_scale is not None:
        algo["actor_lr_scale"] = float(args.actor_lr_scale)
    if args.actor_ramp_iterations is not None:
        algo["actor_ramp_iterations"] = int(args.actor_ramp_iterations)
    if args.vision_reward_preset == "strong":
        reward = settings.setdefault("reward", {})
        scales = reward.setdefault("scales", {})
        for key, value in VISION_TERRAIN_REWARD_OVERRIDES.items():
            scales[key] = value
        reward["front_riser_clearance_margin"] = 0.025
        reward["front_riser_prelift_s"] = 0.06
        if "terrain" in settings:
            settings["terrain"]["max_init_level"] = max(int(settings["terrain"].get("max_init_level", 0)), 5)
        if "commands" in settings:
            settings["commands"]["rel_flat_forward_envs"] = min(float(settings["commands"].get("rel_flat_forward_envs", 0.2)), 0.20)
    return settings


@contextmanager
def heading_task_49(*, train: bool = True, relax_yaw: bool = False):
    """独立内置的 C54 49 维 imu_relative_heading_v1 任务封装，不依赖未跟踪脚本。"""
    from agents.supermimic.interfaces import TaskState
    from src.tasks.locomotion.go2_supermimic.mdp import reference_task, terrain_rewards
    from src.tasks.locomotion.go2_supermimic.mdp.state_spec import COMMAND_MODE, COMMAND_OVERRIDE, HEADING_TARGET
    from src.tasks.locomotion.go2_supermimic.rl import runner as task_runner
    from src.tasks.locomotion.go2_supermimic.rl.transition_adapter import Go2TransitionAdapter

    base_width, extra_width = 47, 2
    forward_speed_mps, goal_deg, heading_reward = 0.55, 12.0, 0.60
    yaw_damp_full_deg, yaw_damp_off_deg = 3.0, 6.0

    Task = reference_task.Go2ReferenceTaskModel
    init, observe, advance = Task.__init__, Task.observe, Task.advance
    privileged = Task.privileged
    reset_rows = Go2TransitionAdapter._reset_rows
    reward_terms = reference_task.reference_reward_terms
    metadata = task_runner.deployment_metadata
    flat_mode = terrain_rewards.FLAT_FORWARD_MODE

    def enabled(state):
        straight = (state.command[:, 0] >= forward_speed_mps) & (state.command[:, 1:].abs().amax(-1) < 1e-3)
        mode = state.memory[:, COMMAND_MODE] == flat_mode
        playback = state.memory[:, COMMAND_OVERRIDE].bool()
        return straight & (mode | playback)

    def initialize(task, *args, **kwargs):
        init(task, *args, **kwargs)
        if task.spec.observation_dim != base_width:
            raise ValueError("C54 heading wrapper expects the 47-channel Lite3 base actor")
        task.observation_term_dims += (extra_width,)
        task.memory_dim += 1
        task.spec = replace(
            task.spec,
            observation_dim=base_width + extra_width,
            memory_dim=task.memory_dim,
            semantic_id=task.spec.semantic_id + ":imu_relative_heading_v1",
        )

    def reset_heading(adapter, ids):
        reset_rows(adapter, ids)
        state = adapter._state
        active = enabled(state.index(ids))
        targets = torch.randint(-1, 2, ids.shape, device=state.memory.device) * math.radians(goal_deg)
        state.memory[ids, -1] = torch.where(active, targets, 0.0)

    def observe_heading(task, state, *, noisy=False):
        frame = observe(task, state, noisy=noisy)
        error = torch.where(enabled(state), state.memory[:, -1], 0.0)
        return torch.cat((frame, error.sin()[:, None], (error.cos() - 1.0)[:, None]), -1)

    def advance_heading(task, state, action, next_physical, *, contact_times=None):
        result = advance(task, state, action, next_physical, contact_times=contact_times)
        before = task.tracking_velocity(state)[:, 2]
        after = task.tracking_velocity(result)[:, 2]
        delta = state.memory[:, -1] - 0.5 * task.dt * (before + after)
        error = torch.where(enabled(state) & enabled(result), delta.sin().atan2(delta.cos()), 0.0)
        return TaskState(result.physical, torch.cat((result.memory, error[:, None]), -1),
                         result.command, result.context)

    def privileged_heading(task, state):
        heading = torch.where(enabled(state), task.yaw(state) + state.memory[:, -1],
                              state.memory[:, HEADING_TARGET])
        memory = torch.cat((state.memory[:, :HEADING_TARGET], heading[:, None],
                            state.memory[:, HEADING_TARGET + 1:]), -1)
        return privileged(task, TaskState(state.physical, memory, state.command, state.context))

    def reward_heading(task, state, action, result, failure):
        terms = reward_terms(task, state, action, result, failure)
        flat = terrain_rewards.flat_ground_weight(task, result.physical)
        flat_fwd = ((state.command[:, 0] >= forward_speed_mps)
                    & (state.command[:, 1:].abs().amax(-1) < 1e-3) & (flat >= 0.90))
        active = enabled(state) & enabled(result) & flat_fwd
        angular = terms["track_angular_velocity"]
        if relax_yaw:
            err_deg = state.memory[:, -1].detach().abs().rad2deg()
            relax = ((err_deg - yaw_damp_full_deg) / (yaw_damp_off_deg - yaw_damp_full_deg)).clamp(0.0, 1.0)
            angular = angular + active * relax * (1.0 - angular)
        sq = (0.5 * result.memory[:, -1]).sin().square()
        cost = active * heading_reward * sq / (math.sin(math.radians(3.0)) ** 2 + sq)
        terms["track_angular_velocity"] = angular - cost / task.cfg.reward.scales.track_angular_velocity
        return terms

    def heading_metadata(*args, **kwargs):
        values = metadata(*args, **kwargs)
        values["observation_layout"].extend([
            {"name": "relative_heading_error_sin", "width": 1},
            {"name": "relative_heading_error_cos_minus_one", "width": 1},
        ])
        values["heading_reference"] = "episode target; integrate IMU vertical gyro at control dt"
        return values

    with ExitStack() as hooks:
        hooks.enter_context(patch.object(Task, "__init__", initialize))
        hooks.enter_context(patch.object(Task, "observe", observe_heading))
        hooks.enter_context(patch.object(Task, "advance", advance_heading))
        hooks.enter_context(patch.object(Task, "privileged", privileged_heading))
        hooks.enter_context(patch.object(Go2TransitionAdapter, "_reset_rows", reset_heading))
        if train:
            hooks.enter_context(patch.object(reference_task, "reference_reward_terms", reward_heading))
            hooks.enter_context(patch.object(task_runner, "deployment_metadata", heading_metadata))
        yield


@contextmanager
def stair_vision_training_hooks(*, stair_gait_scale: float = 0.38,
                                enable_heading_49: bool = False,
                                relax_yaw: bool = False):
    """在训练期挂载可选的 49 维航向封装及台阶区域步态时钟松绑。"""
    with ExitStack() as stack:
        if enable_heading_49:
            stack.enter_context(heading_task_49(train=True, relax_yaw=relax_yaw))
        if stair_gait_scale < 1.0:
            from src.tasks.locomotion.go2_supermimic.mdp import reference_task, terrain_rewards

            original_terms = reference_task.reference_reward_terms

            def vision_reward_terms(task, state, action, result, failure):
                terms = original_terms(task, state, action, result, failure)
                # 通过地形粗糙度/台阶梯度权重估计当前是否处于台阶区域。
                flat_weight = terrain_rewards.flat_ground_weight(task, result.physical)
                active_stair = (1.0 - flat_weight).clamp(0.0, 1.0)
                return soften_stair_gait_terms(terms, active_stair, stair_gait_scale)

            stack.enter_context(patch.object(reference_task, "reference_reward_terms", vision_reward_terms))
        yield


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Lite3 局部高程图视觉 SuperMimic 训练入口")
    parser.add_argument("--task", default="Lite3-SuperMimic-Rough")
    parser.add_argument("--resume", type=Path, default=None, help="盲走 C54/A_fix 或已有视觉检查点 (.pt)")
    parser.add_argument("--task-config", type=Path, default=None, help="基础 task_config.json（缺省时取 resume 同目录）")
    parser.add_argument("--continue-run", action="store_true", help="续跑已有视觉检查点（保留迭代计数）")
    parser.add_argument("--reset-critic", action="store_true", help="热启动时重置 Critic")
    parser.add_argument("--enable-heading-49", action="store_true",
                        help="兼容 C54 49 维 imu_relative_heading_v1 检查点")
    parser.add_argument("--relax-yaw", action="store_true", help="配合 49 维航向启用平地纠偏偏航松绑")
    parser.add_argument("--iterations", type=int, default=2500, help="目标训练轮次（默认 2500）")
    parser.add_argument("--save-interval", type=int, default=500, help="检查点与 ONNX 保存间隔")
    parser.add_argument("--log-interval", type=int, default=10)
    parser.add_argument("--num-envs", type=int, default=None)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--experiment-name", default="lite3_elevation_vision")
    parser.add_argument("--run-name", default="elev31x16_aux_strong")
    parser.add_argument("--log-root", type=Path, default=QUADRUPED_LAB / "logs" / "supermimic")
    parser.add_argument("--disable-sensor-grad", action="store_true", help="关闭想象展开中的高程图位姿可微反传")
    parser.add_argument("--training-map-source", choices=("blind", "oracle", "perturbed"), default="perturbed",
                        help="同构空图对照、仿真真值高程图或带传感退化的仿真高程图")
    parser.add_argument("--dropout-prob", type=float, default=DEFAULT_ELEVATION_SETTINGS["elevation_dropout_prob"])
    parser.add_argument("--refresh-min", type=int, default=DEFAULT_ELEVATION_SETTINGS["elevation_refresh_range"][0])
    parser.add_argument("--refresh-max", type=int, default=DEFAULT_ELEVATION_SETTINGS["elevation_refresh_range"][1])
    parser.add_argument("--edge-shift-m", type=float, default=DEFAULT_ELEVATION_SETTINGS["elevation_edge_shift_m"])
    parser.add_argument("--z-bias-m", type=float, default=DEFAULT_ELEVATION_SETTINGS["elevation_z_bias_m"])
    parser.add_argument("--noise-std-m", type=float, default=DEFAULT_ELEVATION_SETTINGS["elevation_noise_std_m"])
    parser.add_argument("--hole-prob", type=float, default=DEFAULT_ELEVATION_SETTINGS["elevation_hole_prob"])
    parser.add_argument("--aux-loss-coef", type=float, default=DEFAULT_ELEVATION_SETTINGS["elevation_aux_loss_coef"],
                        help="TerrainEncoder 77 点地形扫描重建辅助损失权重")
    parser.add_argument("--vision-lr-scale", type=float, default=DEFAULT_ELEVATION_SETTINGS["elevation_vision_lr_scale"],
                        help="视觉分支独立学习率倍数（默认 3.0）")
    parser.add_argument("--warmup-iterations", type=int, default=100, help="世界模型预热轮次（热启动默认 100）")
    parser.add_argument("--stair-gait-scale", type=float, default=0.38,
                        help="台阶区域 foot_gait / feet_air_time 缩放因子 (默认 0.38)")
    parser.add_argument("--actor-lr-scale", type=float, default=2.5, help="Actor 学习率倍率（默认 2.5）")
    parser.add_argument("--actor-ramp-iterations", type=int, default=100, help="Actor 学习率爬坡轮次（默认 100）")
    parser.add_argument("--vision-reward-preset", choices=("strong", "keep"), default="strong",
                        help="strong 强化碰棱/提前抬腿/全难度初始化以驱动策略使用视觉；keep 保留基础配置")
    parser.add_argument("--dry-run-config", action="store_true", help="仅打印合并后的高程视觉配置并退出")
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    source = args.task_config
    if source is None and args.resume is not None:
        source = args.resume.expanduser().resolve().parent / "task_config.json"
    base_settings: dict = {}
    if source is not None:
        payload = json.loads(Path(source).expanduser().resolve().read_text(encoding="utf-8"))
        base_settings = payload.get("config", payload)
    merged = build_elevation_vision_settings(base_settings, args)
    if args.dry_run_config:
        print(json.dumps(merged, indent=2, ensure_ascii=False))
        return 0

    from src.tasks.locomotion.go2_supermimic.config.train_cfg import SuperMimicTrainConfig
    from src.tasks.locomotion.go2_supermimic.rl.training import launch_training

    print(f"[INFO] Training map source: {args.training_map_source}", flush=True)
    with TemporaryDirectory(prefix="lite3_elev_cfg_") as tmp_dir:
        cfg_path = Path(tmp_dir) / "elevation_task_config.json"
        cfg_path.write_text(json.dumps({"config": merged}, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
        train_args = SuperMimicTrainConfig(
            resume=str(args.resume.expanduser().resolve()) if args.resume is not None else None,
            task_config=str(cfg_path),
            continue_run=bool(args.continue_run),
            reset_critic=bool(args.reset_critic),
            max_iterations=int(args.iterations),
            save_interval=int(args.save_interval),
            log_interval=int(args.log_interval),
            num_envs=args.num_envs,
            seed=args.seed,
            device=args.device,
            experiment_name=args.experiment_name,
            run_name=args.run_name,
            log_root=str(args.log_root),
        )
        with stair_vision_training_hooks(
            stair_gait_scale=args.stair_gait_scale,
            enable_heading_49=args.enable_heading_49,
            relax_yaw=args.relax_yaw,
        ):
            log_dir = launch_training(args.task, train_args)
    print(f"[INFO] Elevation vision training finished: {log_dir}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
