# Copyright (c) 2026-2027 zh
"""
内容：
    从真实Go2环境提取reset前转移，统一任务记忆、奖励、课程与部分reset时序。
"""

from __future__ import annotations

import torch
from mjlab.envs import ManagerBasedRlEnv
from mjlab.envs.mdp import reset_root_state_uniform

from agents.supermimic.interfaces import EnvStep, TaskState

from ..config.env_cfgs import (
    resolve_go2_supermimic_cfg, unitree_go2_flat_env_cfg, unitree_go2_rough_env_cfg,
)
from ..mdp.commands import heading_command
from ..mdp.curriculums import CommandCurriculum, TerrainCurriculum
from ..mdp.gait_rewards import GAIT_MODES
from ..mdp.state_spec import (
    ACTION_DIM, COMMAND_TIMER, CONTEXT_ENCODER_BIAS, CONTEXT_FRICTION, CONTEXT_FLAT_FAMILY,
    CONTEXT_ORIGIN, CONTEXT_RANGES, CONTEXT_ZERO_PROBABILITY, JOINT_NAMES,
    COMMAND_MODE, COMMAND_OVERRIDE, ELAPSED_TIME, FIXED_STRAIGHT_MODE, FLAT_FORWARD_MODE,
    HEADING_TARGET, PURE_SIDE_MODE,
    HIGH_STAIR_HEADING_MODE, STANDING,
)
from ..mdp.reference_task import Go2ReferenceTaskModel
from ..mdp.reference_state import ANGULAR_BODY, CONTEXT_COM
from ..mdp.terrains import PlaneSurface, TerrainMap, TerrainSurface


class Go2TransitionAdapter:
    """连接原生仿真与CollectionEnv，任务规则由本目录的MDP实现。

    单步顺序为物理推进、复制终态、计算任务奖励／失败、更新真实课程、重置结束行。
    final_state保留重置前状态，next_state提供下一次决策输入。
    """

    # ---------- 初始化 ----------

    def __init__(self, cfg=None, *, device="cpu", play=False, render_mode=None,
                 video_height=None, video_width=None, no_terminations=False):
        self.cfg = resolve_go2_supermimic_cfg(cfg, play=play)
        self.play = play
        self.no_terminations = no_terminations
        self.map = TerrainMap(self.cfg.terrain)
        factory = unitree_go2_flat_env_cfg if self.cfg.terrain.mode == "flat" else unitree_go2_rough_env_cfg
        env_cfg = factory(play=play, go2_cfg=self.cfg, terrain_map=self.map)
        commands = self.cfg.commands
        self._high_stair_starts = None
        if no_terminations:
            env_cfg.terminations = {}
        if video_height is not None:
            env_cfg.viewer.height = video_height
        if video_width is not None:
            env_cfg.viewer.width = video_width
        self.raw_env = ManagerBasedRlEnv(cfg=env_cfg, device=device, render_mode=render_mode)
        try:
            self.device = next(iter(self.raw_env.scene.entities.values())).data.joint_pos.device
            self.num_envs = self.raw_env.num_envs
            self.robot = self.raw_env.scene["robot"]
            if tuple(self.robot.joint_names) != JOINT_NAMES:
                raise ValueError("Go2 asset joint order differs from the task specification")
            action = self.raw_env.action_manager.get_term("joint_pos")
            if tuple(action.target_names) != JOINT_NAMES:
                raise ValueError("Go2 action order differs from the task specification")
            terrain = self.raw_env.scene.terrain
            self.map.bind(terrain.terrain_origins)
            self.surface = (PlaneSurface(device=self.device) if self.cfg.terrain.mode == "flat" else
                            TerrainSurface.from_model(self.raw_env.sim.mj_model, self.device, terrain_map=self.map))
            self.task = Go2ReferenceTaskModel(self.cfg, self.robot.data.default_joint_pos[0].clone(),
                                  self.robot.data.soft_joint_pos_limits[0].clone(), self.surface, device=self.device)
            self.task.bind_env(self.raw_env)
            self.command_curriculum = CommandCurriculum(self.cfg.commands, self.map.family_names, self.device)
            self.terrain_curriculum = TerrainCurriculum(
                self.map, self.num_envs, self.cfg.terrain.max_init_level, enabled=self.cfg.terrain.curriculum,
                episode_length_s=self.cfg.env.episode_length_s, device=self.device)
            if not self.map.plane:
                self.terrain_curriculum.family_ids.copy_(terrain.terrain_types)
            if not play and self.cfg.terrain.high_stair_fraction:
                self.terrain_curriculum.focus_high_stairs(self.cfg.terrain.high_stair_fraction)
                levels = self.terrain_curriculum.high_stair_levels
                l4, l5 = int((levels == 4).sum()), int((levels == 5).sum())
                print(f"[INFO] High stair training allocation: L4={l4}, L5={l5}, regular={self.num_envs - l4 - l5}",
                      flush=True)
            self._high_stair_speeds = None
            if not play and commands.high_stair_straight_fraction:
                self._high_stair_starts = torch.zeros(self.num_envs, dtype=torch.bool, device=self.device)
                self._high_stair_speeds = torch.tensor(
                    commands.high_stair_straight_speeds, device=self.device, dtype=torch.float32)
                self.raw_env.event_manager.get_term_cfg("reset_root").func = self._reset_stair_approach_root
                print(f"[INFO] High stair straight commands: fraction={commands.high_stair_straight_fraction:g}, "
                      f"speeds={commands.high_stair_straight_speeds} m/s, "
                      f"duration={commands.high_stair_straight_seconds:g} s", flush=True)
            self.context_version = torch.zeros(self.num_envs, dtype=torch.long, device=self.device)
            self._state = None
            self._play_commands = None
            self._play_gait = GAIT_MODES["bound" if self.cfg.reward.gait.train_fixed_bound else "auto"]
            self.last_metrics = {}
            self._episode_reward_sums = {name: torch.zeros(self.num_envs, device=self.device)
                                         for name in self.cfg.to_dict()["reward"]["scales"]}
        except BaseException:
            self.raw_env.close()
            raise

    @property
    def step_dt(self):
        return self.raw_env.step_dt

    def get_state(self):
        """提供当前决策态的独立副本，避免评估修改采集状态。"""
        if self._state is None:
            raise RuntimeError("Reset the Go2 adapter before reading its state")
        return self._state.detached_clone()

    @torch.no_grad()
    def set_play_commands(self, commands=None):
        """播放时固定各环境的速度命令，None恢复原命令采样；不改变训练配置。"""
        if not self.play:
            raise RuntimeError("Command overrides are available only during playback")
        if commands is None:
            self._play_commands = None
            if self._state is not None:
                self._state.memory[:, COMMAND_OVERRIDE] = 0
            return
        values = torch.as_tensor(commands, dtype=torch.float32, device=self.device)
        if values.shape == (3,):
            values = values.unsqueeze(0).expand(self.num_envs, -1)
        if values.shape != (self.num_envs, 3) or not torch.isfinite(values).all():
            raise ValueError("Playback commands must be finite [3] or [num_envs,3]")
        self._play_commands = values.clone()
        if self._state is not None:
            self._state.command.copy_(self._play_commands)
            self._state.memory[:, COMMAND_OVERRIDE] = 1

    # ---------- 回合重置 ----------

    @torch.no_grad()
    def set_play_gait(self, mode="auto"):
        """在评估时选择自动、固定 trot 或固定 bound。"""
        if not self.play or self.task.gait_switch_start is None or mode not in GAIT_MODES:
            raise ValueError("Gait override requires a dual-gait playback and auto, trot or bound")
        self._play_gait = GAIT_MODES[mode]
        if self._state is not None:
            self._state.memory[:, self.task.gait_switch_start + 2] = self._play_gait

    def _reset_stair_approach_root(self, env, env_ids, pose_range, velocity_range=None):
        focused = self._high_stair_starts[env_ids]
        ordinary_ids = env_ids[~focused]
        stair_ids = env_ids[focused]
        if ordinary_ids.numel():
            reset_root_state_uniform(env, ordinary_ids, pose_range, velocity_range)
        if stair_ids.numel():
            # 上行楼梯沿世界 +X。变化起跑距离和航向，覆盖不同到阶相位。
            approach = dict(pose_range, x=(0.35, 0.75), y=(-0.20, 0.20), yaw=(-0.14, 0.14))
            reset_root_state_uniform(env, stair_ids, approach, velocity_range)

    def _set_origins(self, ids):
        if self.cfg.terrain.mode == "flat":
            return
        terrain = self.raw_env.scene.terrain
        self.terrain_curriculum.sample(ids)
        terrain.env_origins[ids] = self.terrain_curriculum.origins(ids)
        # 同步原生可视化元数据，课程计算仍只有当前adapter这一处。
        terrain.terrain_levels[ids] = self.terrain_curriculum.levels[ids] + self.map.row_offset
        terrain.terrain_types[ids] = self.terrain_curriculum.family_ids[ids] + self.map.rings

    def _context(self, ids):
        context = torch.zeros((ids.numel(), self.task.spec.context_dim), dtype=torch.float32, device=self.device)
        foot = self.raw_env.sim.mj_model.geom("robot/FL_FOOT_collision").id
        friction = self.raw_env.sim.model.geom_friction
        context[:, CONTEXT_FRICTION] = (friction[ids, foot, 0] if friction.ndim == 3 else friction[foot, 0])
        base = self.raw_env.sim.mj_model.body("robot/base").id
        ipos = self.raw_env.sim.model.body_ipos
        nominal = torch.as_tensor(self.raw_env.sim.mj_model.body_ipos[base].copy(), device=self.device)
        context[:, CONTEXT_COM] = (ipos[ids, base] if ipos.ndim == 3 else ipos[base]) - nominal
        context[:, CONTEXT_ENCODER_BIAS] = self.robot.data.encoder_bias[ids]
        context[:, CONTEXT_ORIGIN] = self.raw_env.scene.env_origins[ids]
        bounds, probability = self.command_curriculum.parameters(self.terrain_curriculum.family_ids[ids])
        context[:, CONTEXT_RANGES] = bounds
        context[:, CONTEXT_ZERO_PROBABILITY] = probability.squeeze(-1)
        if self.cfg.commands.rel_pure_side_envs or self.cfg.commands.rel_flat_forward_envs:
            flat_family = self.map.family_names.index("flat")
            context[:, CONTEXT_FLAT_FAMILY] = self.terrain_curriculum.family_ids[ids] == flat_family
        return context

    def _set_high_stair_commands(self, ids, state):
        chosen = self._high_stair_starts[ids]
        cfg = self.cfg.commands
        speed_indices = torch.randint(self._high_stair_speeds.numel(), ids.shape, device=self.device)
        speed = self._high_stair_speeds[speed_indices]
        zeros = torch.zeros_like(speed)
        command = torch.stack((speed, zeros, zeros), dim=-1)
        state.command.copy_(torch.where(chosen[:, None], command, state.command))
        memory = state.memory
        memory[:, COMMAND_TIMER] = torch.where(
            chosen, cfg.high_stair_straight_seconds, memory[:, COMMAND_TIMER])
        memory[:, STANDING] = torch.where(chosen, 0., memory[:, STANDING])
        yaw = self.task.yaw(state)
        target_yaw = 0. if cfg.high_stair_heading_feedback else yaw
        mode = HIGH_STAIR_HEADING_MODE if cfg.high_stair_heading_feedback else FIXED_STRAIGHT_MODE
        memory[:, HEADING_TARGET] = torch.where(chosen, target_yaw, memory[:, HEADING_TARGET])
        memory[:, COMMAND_MODE] = torch.where(chosen, mode, memory[:, COMMAND_MODE])
        if cfg.high_stair_heading_feedback:
            state.command.copy_(heading_command(cfg, state.command, yaw, memory[:, HEADING_TARGET],
                                               memory[:, STANDING], memory[:, COMMAND_MODE]))

    def _reset_rows(self, ids):
        self._set_origins(ids)
        if self._high_stair_starts is not None:
            chances = torch.rand(ids.shape, device=self.device)
            pinned = self.terrain_curriculum.high_stair_levels[ids] >= 4
            self._high_stair_starts[ids] = pinned & (chances < self.cfg.commands.high_stair_straight_fraction)
        self.raw_env.reset(env_ids=ids)
        physical = self.task.read_physical(self.raw_env)
        context = self._context(ids)
        reset_state = self.task.initialize_state(physical[ids].clone(), context)
        if self._play_commands is not None:
            reset_state.command.copy_(self._play_commands[ids])
            reset_state.memory[:, COMMAND_OVERRIDE] = 1
        elif self._high_stair_speeds is not None:
            self._set_high_stair_commands(ids, reset_state)
        if self.task.gait_switch_start is not None:
            if self.play:
                gait_mode = self._play_gait
            elif self.cfg.reward.gait.train_fixed_bound:
                gait_mode = GAIT_MODES["bound"]
            else:
                sample = torch.rand(ids.shape, device=self.device)
                # 同速回合覆盖两种步态，也采集自动升速和降速过渡。
                gait_mode = torch.where(sample < 0.20, GAIT_MODES["trot"],
                                        torch.where(sample < 0.50, GAIT_MODES["bound"], GAIT_MODES["auto"]))
            self.task.reset_gait(reset_state, gait_mode)
        if self._state is None:
            self._state = reset_state.detached_clone()
        else:
            for name in ("physical", "memory", "command", "context"):
                getattr(self._state, name)[ids] = getattr(reset_state, name)
        self.terrain_curriculum.reset(ids, self.robot.data.root_link_pos_w[ids, :2])
        self.context_version[ids] += 1
        for values in self._episode_reward_sums.values():
            values[ids] = 0

    @torch.no_grad()
    def reset(self, env_ids=None):
        """外部reset不计晋级，保留已加载的课程阶段与逻辑等级。"""
        ids = torch.arange(self.num_envs, device=self.device) if env_ids is None else env_ids
        if self._state is None and env_ids is not None:
            raise RuntimeError("Initialize all environments before a partial reset")
        if ids.numel() == 0:
            return self._state.detached_clone()
        self._reset_rows(ids)
        self.last_metrics = {}
        return self._state.detached_clone()

    # ---------- 真实转移 ----------

    @torch.no_grad()
    def step(self, actions):
        if self._state is None:
            raise RuntimeError("Reset the Go2 adapter before stepping")
        if actions.shape != (self.num_envs, ACTION_DIM) or actions.dtype != torch.float32 or actions.device != self.device:
            raise ValueError("Go2 actions must be float32 [N,12] on the environment device")
        if not torch.isfinite(actions).all():
            raise FloatingPointError("Go2 actions contain non-finite values")
        before = self._state.detached_clone()
        versions = self.context_version.clone()
        _, _, _, raw_truncated, _ = self.raw_env.step(actions)
        physical = self.task.read_physical(self.raw_env).clone()
        if not torch.isfinite(physical).all():
            raise FloatingPointError("Go2 physical state contains non-finite values")
        sensor = self.raw_env.scene["feet_ground_contact"].data
        final = self.task.advance(before, actions, physical,
                                  contact_times=(sensor.current_air_time.clone(), sensor.current_contact_time.clone())).detached_clone()
        if self._play_commands is not None:
            final.command.copy_(self._play_commands)
        terminated = (torch.zeros(self.num_envs, dtype=torch.bool, device=self.device) if self.no_terminations
                      else self.task.hard_termination(final))
        truncated = raw_truncated.clone()
        terms = self.task.reward_terms(before, actions, final, terminated.float())
        reward = (self.step_dt * sum(getattr(self.cfg.reward.scales, name) * value
                                     for name, value in terms.items())).detach().clone()
        for name, value in terms.items():
            self._episode_reward_sums[name].add_(self.step_dt * getattr(self.cfg.reward.scales, name) * value)
        velocity = self.task.tracking_velocity(final)
        linear_error = velocity[:, :2] - before.command[:, :2]
        angular_error = velocity[:, 2] - before.command[:, 2]
        if not self.play:
            self.command_curriculum.control_steps += 1
            self.terrain_curriculum.control_steps = self.raw_env.common_step_counter
        high_stair_fraction = None
        if self._high_stair_starts is not None:
            within_start = before.memory[:, ELAPSED_TIME] < self.cfg.commands.high_stair_straight_seconds
            high_stair_fraction = (self._high_stair_starts & within_start).float().mean()
        self._state = final.detached_clone()
        done_ids = (terminated | truncated).nonzero().flatten()
        # 对齐HIM：先用已执行的旧命令结算课程，再累计本步，结束行随后清零。
        self.terrain_curriculum.update(self.raw_env, done_ids, before.command)
        self.terrain_curriculum.advance(before.command, self.robot.data.heading_w, self.step_dt)
        episode_metrics = {}
        if done_ids.numel():
            # 对齐MjLab：提前结束也除以最大回合时长，包含结束步的贡献。
            episode_metrics = {f"episode_reward/{name}": self._episode_reward_sums[name][done_ids].mean()
                               / self.cfg.env.episode_length_s for name in terms}
            self._reset_rows(done_ids)
        self.last_metrics = {f"reward/{name}": value.mean() for name, value in terms.items()}
        self.last_metrics.update(episode_metrics)
        self.last_metrics.update(terrain_level=self.terrain_curriculum.levels.float().mean(),
                                 command_stage_iteration=float(self.command_curriculum.iteration),
                                 tracking_linear_mse=linear_error.square().sum(-1).mean(),
                                 tracking_angular_mse=angular_error.square().mean(),
                                 action_rms=actions.square().mean().sqrt(),
                                 base_height=self.task.physical_features(final)[:, 0].mean(),
                                 # 参考 train.py:406 的诊断量：机体系偏航角速度超过 3 rad/s 的比例，用于发现打转。
                                 fast_yaw=(final.physical[:, ANGULAR_BODY][:, 2].abs() > 3.0).float().mean())
        if self.cfg.commands.rel_fixed_straight_envs:
            self.last_metrics["fixed_straight_fraction"] = (
                (before.memory[:, COMMAND_MODE] == FIXED_STRAIGHT_MODE).float().mean())
        if self.cfg.commands.rel_pure_side_envs:
            self.last_metrics["pure_side_fraction"] = (
                (before.memory[:, COMMAND_MODE] == PURE_SIDE_MODE).float().mean())
        if self.cfg.commands.rel_flat_forward_envs:
            self.last_metrics["flat_forward_fraction"] = (
                (before.memory[:, COMMAND_MODE] == FLAT_FORWARD_MODE).float().mean())
        if high_stair_fraction is not None:
            self.last_metrics["high_stair_straight_env_fraction"] = high_stair_fraction
        return EnvStep(final, self._state.detached_clone(), reward, terminated, truncated, versions)

    # ---------- 课程持久化与资源释放 ----------

    def curriculum_state_dict(self):
        return {"command": self.command_curriculum.state_dict(), "terrain": self.terrain_curriculum.state_dict()}

    def load_curriculum_state_dict(self, state):
        self.command_curriculum.load_state_dict(state["command"])
        self.terrain_curriculum.load_state_dict(state["terrain"])
        self.raw_env.common_step_counter = self.command_curriculum.control_steps

    def resume_progress(self, iteration):
        """参考continue_run仅恢复公共进度，不伪装成恢复各环境物理状态。"""
        self.raw_env.common_step_counter = iteration
        self.command_curriculum.control_steps = iteration
        self.terrain_curriculum.control_steps = iteration

    def close(self):
        self.raw_env.close()


def make_go2_supermimic_env(cfg=None, *, device="cpu", play=False, render_mode=None,
                           video_height=None, video_width=None, no_terminations=False):
    """创建可直接交给SuperMimicRunner的真实Go2采集环境。"""
    return Go2TransitionAdapter(cfg, device=device, play=play, render_mode=render_mode,
                                video_height=video_height, video_width=video_width, no_terminations=no_terminations)
