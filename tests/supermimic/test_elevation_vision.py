"""Unit tests for the Lite3 elevation-map vision SuperMimic framework."""

from __future__ import annotations

import math
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
import unittest

import torch


REPO_ROOT = Path(__file__).resolve().parents[2]
QUADRUPED_LAB = REPO_ROOT / "quadruped_lab"
SCRIPTS_DIR = REPO_ROOT / "scripts"
for path in (str(QUADRUPED_LAB), str(SCRIPTS_DIR)):
    if path not in sys.path:
        sys.path.insert(0, path)

from agents.supermimic.buffer import Seed
from agents.supermimic.config import ExecutionConfig, SuperMimicConfig
from agents.supermimic.elevation import (
    ElevationConfig,
    ElevationStream,
    degrade_elevation_map,
    sample_elevation_grid,
)
from agents.supermimic.export import _prepare_policy
from agents.supermimic.imagine import Imagination
from agents.supermimic.interfaces import AlgorithmSpec, EnvStep, TaskState
from agents.supermimic.optim import MuonAdam
from agents.supermimic.policy import ElevationMoeActor, MoeActor, make_actor
from agents.supermimic.runner import SuperMimicRunner
import lite3_play_elevation_keyboard as play_kb
import lite3_train_elevation_vision as train_vision


def _smooth_stair_surface(xy: torch.Tensor, *, tread_width: float = 0.25, step_height: float = 0.15) -> torch.Tensor:
    """Smooth differentiable staircase rising along +x (with gentle lateral slope for ∂/∂y tests)."""
    x = xy[..., 0]
    y = xy[..., 1]
    rise1 = step_height * torch.sigmoid((x - 0.20) / 0.025)
    rise2 = step_height * torch.sigmoid((x - (0.20 + tread_width)) / 0.025)
    rise3 = step_height * torch.sigmoid((x - (0.20 + 2.0 * tread_width)) / 0.025)
    return rise1 + rise2 + rise3 + 0.02 * torch.sin(2.0 * y)


class _DummyTask:
    """Minimal differentiable task adhering to the SuperMimic Task protocol (CPU, zero MuJoCo dependency)."""

    def __init__(self, *, observation_dim: int = 49, model_id: str = "supermimic_moe_elevation_v1",
                 tread_width: float = 0.25):
        self.dt = 0.02
        self.device = torch.device("cpu")
        self.tread_width = tread_width
        self.observation_term_dims = (3, 3, 12, 12, 12, 3, 2) + ((2,) if observation_dim == 49 else ())
        self.state_dim = 16
        self.delta_dim = 12
        self.action_dim = 12
        self.privileged_dim = 20
        self.context_dim = 4
        self.memory_dim = 12
        self.command_dim = 3
        self.model_input_dim = self.state_dim + self.action_dim + self.command_dim
        self.spec = AlgorithmSpec(
            state_dim=self.state_dim,
            delta_dim=self.delta_dim,
            action_dim=self.action_dim,
            observation_dim=observation_dim,
            privileged_dim=self.privileged_dim,
            context_dim=self.context_dim,
            memory_dim=self.memory_dim,
            command_dim=self.command_dim,
            semantic_id="lite3_reference_velocity_v7_residual_fk_v1:test_elev",
            history_length=5,
            model_id=model_id,
        )

    def world_position(self, state: TaskState) -> torch.Tensor:
        xy = state.physical[:, 1:3]
        z = state.physical[:, 0:1] + self.surface_height(xy).unsqueeze(-1)
        return torch.cat((xy, z), dim=-1)

    def base_height(self, state: TaskState) -> torch.Tensor:
        return state.physical[:, 0]

    def yaw(self, state: TaskState) -> torch.Tensor:
        return state.physical[:, 3]

    def surface_height(self, xy: torch.Tensor) -> torch.Tensor:
        return _smooth_stair_surface(xy, tread_width=self.tread_width)

    def terrain_scan(self, state: TaskState) -> torch.Tensor:
        xs = torch.linspace(-0.42, 0.78, 11, device=state.physical.device)
        ys = torch.linspace(-0.36, 0.36, 7, device=state.physical.device)
        grid = torch.stack(torch.meshgrid(xs, ys, indexing="ij"), dim=-1).reshape(-1, 2)
        pos = self.world_position(state)
        points = pos[:, None, :2] + grid[None, :, :]
        relief = (self.surface_height(pos[:, :2])[:, None] - self.surface_height(points)).clamp(-1.2, 1.2)
        return self.base_height(state)[:, None] + relief

    def body_linear_velocity(self, state: TaskState) -> torch.Tensor:
        return state.physical[:, 4:7]

    def model_input(self, state: TaskState, action: torch.Tensor) -> torch.Tensor:
        return torch.cat((state.physical, action, state.command), dim=-1)

    def supervised_model_input(self, state: TaskState, action: torch.Tensor, recorded: TaskState) -> torch.Tensor:
        return self.model_input(state, action)

    def integrate(self, state: TaskState, action: torch.Tensor, delta: torch.Tensor) -> torch.Tensor:
        next_phys = state.physical.clone()
        # Couple physical pose (z, x, y, yaw) and velocity smoothly to action and delta for gradient flow.
        next_phys = torch.cat((
            (state.physical[:, 0:1] + 0.01 * delta[:, 0:1] + 0.005 * action[:, 0:1]).clamp(0.15, 0.60),
            state.physical[:, 1:2] + self.dt * (0.75 + 0.05 * action[:, 1:2] + 0.02 * delta[:, 1:2]),
            state.physical[:, 2:3] + self.dt * (0.05 * action[:, 2:3] + 0.02 * delta[:, 2:3]),
            state.physical[:, 3:4] + self.dt * (0.08 * action[:, 3:4] + 0.02 * delta[:, 3:4]),
            state.physical[:, 4:16] + 0.05 * delta,
        ), dim=-1)
        return next_phys

    def model_target(self, state: TaskState, next_state: TaskState) -> torch.Tensor:
        return (next_state.physical[:, 4:16] - state.physical[:, 4:16]) / 0.05

    def advance(self, state: TaskState, action: torch.Tensor, next_physical: torch.Tensor) -> TaskState:
        return TaskState(next_physical, action, state.command, state.context)

    def privileged(self, state: TaskState) -> torch.Tensor:
        return torch.cat((state.physical, state.context), dim=-1)

    def observe(self, state: TaskState, *, noisy: bool = False) -> torch.Tensor:
        base = torch.cat((state.physical, state.memory, state.command), dim=-1)
        pad = self.spec.observation_dim - base.shape[-1]
        frame = torch.cat((base, torch.zeros(base.shape[0], pad, device=base.device, dtype=base.dtype)), dim=-1)
        if noisy:
            frame = frame + 0.001 * torch.randn_like(frame)
        return frame

    def soft_termination(self, state: TaskState) -> torch.Tensor:
        return torch.zeros(state.physical.shape[0], device=state.physical.device, dtype=state.physical.dtype)

    def reward(self, state: TaskState, action: torch.Tensor, next_state: TaskState, failure: torch.Tensor) -> torch.Tensor:
        # Reward depends on forward progress and action smoothness so gradients flow through both pose & action.
        progress = next_state.physical[:, 1] - state.physical[:, 1]
        return 2.0 * progress - 0.02 * action.square().mean(dim=-1) - failure

    def model_error(self, current: TaskState, predicted: TaskState, target: TaskState,
                    recorded_current: TaskState) -> torch.Tensor:
        return predicted.physical[:, 4:16] - target.physical[:, 4:16]

    def replay_priority(self, windows) -> torch.Tensor:
        return torch.ones(windows.valid.shape[0], device=windows.valid.device)

    def archive_worthy(self, windows) -> torch.Tensor:
        return torch.zeros(windows.valid.shape[0], dtype=torch.bool, device=windows.valid.device)


class _DummyEnv:
    def __init__(self, task: _DummyTask, num_envs: int = 8):
        self.task = task
        self.num_envs = num_envs
        self.device = task.device
        self._state = None
        self._step_count = torch.zeros(num_envs, dtype=torch.long)

    def _fresh_state(self) -> TaskState:
        phys = torch.zeros(self.num_envs, self.task.state_dim)
        phys[:, 0] = 0.30
        phys[:, 1] = torch.linspace(-0.20, 0.30, self.num_envs)
        phys[:, 4] = 0.75
        mem = torch.zeros(self.num_envs, self.task.memory_dim)
        cmd = torch.zeros(self.num_envs, self.task.command_dim)
        cmd[:, 0] = 0.75
        ctx = torch.zeros(self.num_envs, self.task.context_dim)
        return TaskState(phys, mem, cmd, ctx)

    def reset(self) -> TaskState:
        self._step_count.zero_()
        self._state = self._fresh_state()
        return self._state.detached_clone()

    def step(self, action: torch.Tensor) -> EnvStep:
        next_phys = self.task.integrate(self._state, action, torch.zeros(self.num_envs, self.task.delta_dim))
        final_state = self.task.advance(self._state, action, next_phys)
        self._step_count += 1
        truncated = self._step_count >= 10
        terminated = torch.zeros(self.num_envs, dtype=torch.bool)
        reward = self.task.reward(self._state, action, final_state, terminated.float())
        fresh = self._fresh_state()
        done = terminated | truncated
        next_state = TaskState(
            torch.where(done[:, None], fresh.physical, final_state.physical),
            torch.where(done[:, None], fresh.memory, final_state.memory),
            torch.where(done[:, None], fresh.command, final_state.command),
            torch.where(done[:, None], fresh.context, final_state.context),
        )
        self._step_count.masked_fill_(done, 0)
        self._state = next_state.detached_clone()
        return EnvStep(
            final_state=final_state.detached_clone(),
            next_state=next_state.detached_clone(),
            reward=reward.detach(),
            terminated=terminated,
            truncated=truncated,
            context_version=torch.zeros(self.num_envs, dtype=torch.long),
        )


def _small_config(*, elevation_enabled: bool = True, actor_optimizer: str | None = None,
                  horizon: int = 32) -> SuperMimicConfig:
    if actor_optimizer is None:
        actor_optimizer = "muon_adam" if hasattr(torch.optim, "Muon") else "adam"
    return SuperMimicConfig(
        replay_capacity=32,
        collect_steps=2.0,
        warmup_iterations=0,
        wm_hidden=(32, 32),
        wm_window=4,
        wm_batch=8,
        wm_updates=1,
        imag_batch=8,
        horizon=horizon,
        actor_hidden=(32, 16),
        critic_hidden=(32, 16),
        moe_expert_num=4,
        moe_hidden=(32, 16),
        moe_latent_dim=16,
        actor_optimizer=actor_optimizer,
        wm_optimizer="adam",
        critic_epochs=1,
        critic_minibatches=2,
        compile_imagination=False,
        elevation_enabled=elevation_enabled,
        elevation_latent_dim=16,
    )


class TestElevationSamplingAndDegradation(unittest.TestCase):
    def test_grid_dimensions_and_differentiable_sensor_grad(self):
        cfg = ElevationConfig(enabled=True)
        self.assertEqual(cfg.grid_shape, (31, 16))
        self.assertEqual(cfg.num_points, 496)
        grid = cfg.make_local_grid()
        self.assertEqual(tuple(grid.shape), (31, 16, 2))
        self.assertAlmostEqual(float(grid[0, 0, 0]), -0.36, places=6)
        self.assertAlmostEqual(float(grid[-1, -1, 0]), 0.84, places=6)
        self.assertAlmostEqual(float(grid[0, 0, 1]), -0.30, places=6)
        self.assertAlmostEqual(float(grid[-1, -1, 1]), 0.30, places=6)

        pos = torch.tensor([[0.10, 0.0, 0.30], [0.25, 0.05, 0.45]], requires_grad=True)
        yaw = torch.tensor([0.15, -0.20], requires_grad=True)
        height = torch.tensor([0.30, 0.30], requires_grad=True)

        elev = sample_elevation_grid(pos, yaw, height, _smooth_stair_surface, grid, sensor_grad=True)
        self.assertEqual(tuple(elev.shape), (2, 31, 16))
        # Step ahead rises (+0.15 m), so base_z - surface_z at the front edge is smaller than behind CoM.
        self.assertLess(float(elev[0, -1, 8].detach()), float(elev[0, 0, 8].detach()))

        elev.sum().backward()
        self.assertTrue(torch.isfinite(pos.grad).all())
        self.assertGreater(float(pos.grad[:, :2].abs().max()), 1e-4)
        self.assertGreater(float(yaw.grad.abs().max()), 1e-4)
        self.assertGreater(float(height.grad.abs().max()), 1e-4)

        # sensor_grad=False blocks XY/yaw pose gradients while keeping base_height differentiable.
        pos_ng = pos.detach().clone().requires_grad_(True)
        yaw_ng = yaw.detach().clone().requires_grad_(True)
        height_ng = height.detach().clone().requires_grad_(True)
        elev_ng = sample_elevation_grid(pos_ng, yaw_ng, height_ng, _smooth_stair_surface, grid, sensor_grad=False)
        elev_ng.sum().backward()
        self.assertIsNone(pos_ng.grad)
        self.assertIsNone(yaw_ng.grad)
        self.assertGreater(float(height_ng.grad.abs().max()), 1e-4)

    def test_degradation_and_async_latching_height_consistency(self):
        torch.manual_seed(7)
        task = _DummyTask(observation_dim=49)
        # Fixed 4-step refresh, zero noise/bias/dropout to verify exact height-delta carry without double counting.
        cfg = ElevationConfig(
            enabled=True, refresh_range=(4, 4), edge_shift_m=0.0, edge_blur_prob=0.0,
            z_bias_m=0.0, noise_std_m=0.0, hole_prob=0.0, dropout_prob=0.0, odom_xy_drift_m=0.0,
        )
        stream = ElevationStream(task, cfg)
        env = _DummyEnv(task, num_envs=4)
        s0 = env.reset()
        est = stream.init_state(s0, noisy=True, randomize_phase=False, sensor_grad=False)
        m0 = est.latched_map.clone()

        # Step 1: raise base_height by +0.02 without triggering refresh -> latched map increases by +0.02.
        s1 = s0.detached_clone()
        s1.physical[:, 0] += 0.02
        est1 = stream.advance(s1, est, noisy=True, sensor_grad=False)
        self.assertTrue(torch.allclose(est1.latched_map - m0, torch.full_like(m0, 0.02), atol=1e-6))

        # Step 2: raise base_height by another +0.03 (total +0.05) -> must NOT double-count previous +0.02!
        s2 = s1.detached_clone()
        s2.physical[:, 0] += 0.03
        est2 = stream.advance(s2, est1, noisy=True, sensor_grad=False)
        self.assertTrue(torch.allclose(est2.latched_map - m0, torch.full_like(m0, 0.05), atol=1e-6))

        # Full visual dropout must zero out the entire elevation map.
        cfg_drop = ElevationConfig(enabled=True, dropout_prob=1.0)
        drop_state = ElevationStream(task, cfg_drop).init_state(s0, noisy=True)
        self.assertEqual(float(drop_state.vision_valid.abs().max()), 0.0)
        self.assertEqual(float(drop_state.latched_map.abs().max()), 0.0)

        # Stair Sim2Real degradation stays finite and preserves gradients.
        noisy_cfg = ElevationConfig(enabled=True)
        raw = torch.randn(2, 31, 16, requires_grad=True)
        out = degrade_elevation_map(
            raw, noisy_cfg,
            z_bias=torch.full((2, 1, 1), 0.01),
            edge_mode=torch.tensor([[[0.25]], [[-0.25]]]),
            blur_weight=torch.full((2, 1, 1), 0.35),
        )
        self.assertTrue(torch.isfinite(out).all())
        out.sum().backward()
        self.assertTrue(torch.isfinite(raw.grad).all())
        self.assertGreater(float(raw.grad.abs().max()), 1e-4)


class TestElevationMoeActorAndWarmStart(unittest.TestCase):
    def test_zero_init_blind_equivalence_and_permanent_fallback_49d(self):
        torch.manual_seed(11)
        blind_task = _DummyTask(observation_dim=49, model_id="supermimic_moe_velocity_v1")
        vision_task = _DummyTask(observation_dim=49, model_id="supermimic_moe_elevation_v1")
        cfg_blind = _small_config(elevation_enabled=False)
        cfg_vision = _small_config(elevation_enabled=True)

        blind_actor = make_actor(blind_task.spec, cfg_blind, blind_task.observation_term_dims)
        vision_actor = make_actor(vision_task.spec, cfg_vision, vision_task.observation_term_dims)
        self.assertIsInstance(blind_actor, MoeActor)
        self.assertIsInstance(vision_actor, ElevationMoeActor)
        self.assertTrue(vision_actor.can_warm_start_from_blind(blind_actor.state_dict()))

        vision_actor.load_blind_state_dict(blind_actor.state_dict())
        history = torch.randn(5, 5, 49)
        elev = torch.randn(5, 31, 16)
        valid = torch.ones(5, 1)

        # Step 0 warm-start equivalence (even with non-zero elevation & vision_valid=1!).
        with torch.no_grad():
            a_blind = blind_actor(history)
            a_vision = vision_actor(history, elev, valid)
            l_blind, v_blind = blind_actor.encode(history)
            l_vision, v_vision = vision_actor.encode(history, elev, valid)
        self.assertEqual(float((a_blind - a_vision).abs().max()), 0.0)
        self.assertEqual(float((l_blind - l_vision).abs().max()), 0.0)
        self.assertEqual(float((v_blind - v_vision).abs().max()), 0.0)

        # After training moves vision projections away from zero, vision_valid=1 changes action,
        # while vision_valid=0 MUST permanently match the blind proprioceptive backbone bit-for-bit!
        with torch.no_grad():
            vision_actor.gate_vision_proj.weight.fill_(0.05)
            vision_actor.expert_vision_proj.weight.fill_(-0.04)
            vision_actor.actor_vision_proj.weight.fill_(0.03)
            a_vision_trained = vision_actor(history, elev, valid)
            a_fallback = vision_actor(history, elev, torch.zeros(5, 1))
            a_omitted = vision_actor(history)
        self.assertGreater(float((a_vision_trained - a_blind).abs().max()), 1e-4)
        self.assertEqual(float((a_fallback - a_blind).abs().max()), 0.0)
        self.assertEqual(float((a_omitted - a_blind).abs().max()), 0.0)

    def test_optimizer_two_step_gradient_flow_from_zero_init(self):
        torch.manual_seed(23)
        task = _DummyTask(observation_dim=49, model_id="supermimic_moe_elevation_v1")
        optimizers_to_test = ["adam"] + (["muon_adam"] if hasattr(torch.optim, "Muon") else [])
        for opt_kind in optimizers_to_test:
            cfg = _small_config(elevation_enabled=True, actor_optimizer=opt_kind)
            actor = make_actor(task.spec, cfg, task.observation_term_dims)
            if opt_kind == "muon_adam":
                optimizer = MuonAdam(actor, [actor], lr=1e-3, fused=False, capturable=False, io=True)
            else:
                optimizer = torch.optim.Adam(actor.policy_parameters(), lr=1e-3)

            history = torch.randn(6, 5, 49)
            elev = torch.randn(6, 31, 16)
            valid = torch.ones(6, 1)

            # Step 0: residual projection weights get non-zero finite gradients immediately and move away from 0.
            optimizer.zero_grad(set_to_none=True)
            loss0 = actor(history, elev, valid).square().mean()
            loss0.backward()
            self.assertGreater(float(actor.actor_vision_proj.weight.grad.abs().max()), 0.0)
            self.assertGreater(float(actor.gate_vision_proj.weight.grad.abs().max()), 0.0)
            self.assertGreater(float(actor.expert_vision_proj.weight.grad.abs().max()), 0.0)
            optimizer.step()
            self.assertTrue(all(torch.isfinite(p).all() for p in actor.parameters()))
            self.assertGreater(float(actor.actor_vision_proj.weight.detach().abs().max()), 0.0)

            # Step 1: gradients now flow back into TerrainEncoder Conv2d and head Linear weights.
            optimizer.zero_grad(set_to_none=True)
            loss1 = actor(history, elev, valid).square().mean()
            loss1.backward()
            conv_grad = actor.terrain_encoder.conv[0].weight.grad
            self.assertIsNotNone(conv_grad)
            self.assertTrue(torch.isfinite(conv_grad).all())
            self.assertGreater(float(conv_grad.abs().max()), 0.0)
            optimizer.step()
            self.assertTrue(all(torch.isfinite(p).all() for p in actor.parameters()))

    def test_torchscript_compilation_parity(self):
        torch.manual_seed(31)
        task = _DummyTask(observation_dim=49, model_id="supermimic_moe_elevation_v1")
        cfg = _small_config(elevation_enabled=True)
        actor = make_actor(task.spec, cfg, task.observation_term_dims).eval()
        with torch.no_grad():
            actor.actor_vision_proj.weight.normal_(0.0, 0.05)
            actor.gate_vision_proj.weight.normal_(0.0, 0.05)
        scripted = torch.jit.script(actor)
        flat_history = torch.randn(3, 5 * 49)
        elev = torch.randn(3, 31, 16)
        valid = torch.tensor([[1.0], [0.0], [1.0]])
        with torch.no_grad():
            expected = actor(flat_history, elev, valid)
            actual = scripted(flat_history, elev, valid)
        self.assertTrue(torch.allclose(expected, actual, atol=1e-6))


class TestImaginationAndRunnerIntegration(unittest.TestCase):
    def test_32_step_imagination_bptt_gradient_flow(self):
        torch.manual_seed(41)
        task = _DummyTask(observation_dim=49, model_id="supermimic_moe_elevation_v1")
        cfg = _small_config(elevation_enabled=True, horizon=32)
        env = _DummyEnv(task, num_envs=4)
        runner = SuperMimicRunner(
            env, cfg, execution=ExecutionConfig(wm_compile=False, fused_adam=False, cuda_graph=False),
        )
        with torch.no_grad():
            runner.actor.actor_vision_proj.weight.normal_(0.0, 0.02)
            runner.actor.gate_vision_proj.weight.normal_(0.0, 0.02)
            runner.actor.expert_vision_proj.weight.normal_(0.0, 0.02)
        state = env.reset()
        frame = task.observe(state, noisy=False)
        seed = Seed(state, frame[:, None].repeat(1, 5, 1))
        imagination = Imagination(task, runner.actor, runner.model, runner.critic, cfg)
        data = imagination.rollout(seed)
        self.assertEqual(tuple(data.rewards.shape), (4, 32))
        self.assertEqual(tuple(data.seed_elevation.shape), (4, 31, 16))
        self.assertEqual(tuple(data.seed_vision_valid.shape), (4, 1))
        (-data.objective.mean()).backward()
        conv_grad = runner.actor.terrain_encoder.conv[0].weight.grad
        self.assertIsNotNone(conv_grad)
        self.assertTrue(torch.isfinite(conv_grad).all())
        self.assertGreater(float(conv_grad.abs().max()), 0.0)

    def test_blind_to_vision_warm_start_and_full_learn_loop(self):
        torch.manual_seed(53)
        execution = ExecutionConfig(wm_compile=False, fused_adam=False, cuda_graph=False)
        with TemporaryDirectory() as tmp:
            blind_ckpt = Path(tmp) / "c54_blind_1000.pt"
            vision_ckpt = Path(tmp) / "vision_model.pt"

            # 1. Create and save a blind C54-like 49-dim checkpoint.
            blind_task = _DummyTask(observation_dim=49, model_id="supermimic_moe_velocity_v1")
            blind_cfg = _small_config(elevation_enabled=False, horizon=4)
            blind_runner = SuperMimicRunner(_DummyEnv(blind_task, num_envs=6), blind_cfg, execution=execution)
            blind_runner.learn(1)
            blind_runner.save(blind_ckpt)
            blind_actor_weights = {k: v.clone() for k, v in blind_runner.actor.state_dict().items()}

            # 2. Warm-start an ElevationMoeActor runner from the blind checkpoint.
            vision_task = _DummyTask(observation_dim=49, model_id="supermimic_moe_elevation_v1")
            vision_cfg = _small_config(elevation_enabled=True, horizon=4)
            vision_runner = SuperMimicRunner(_DummyEnv(vision_task, num_envs=6), vision_cfg, execution=execution)
            vision_runner.load(blind_ckpt, continue_run=False)

            # Verify zero-init equivalence right after warm-start load.
            for key, tensor in blind_actor_weights.items():
                self.assertTrue(torch.equal(vision_runner.actor.state_dict()[key], tensor))
            self.assertEqual(float(vision_runner.actor.actor_vision_proj.weight.detach().abs().max()), 0.0)

            # 3. Run 2 full vision iterations (collect -> WM fit -> imagined rollout -> actor/critic update -> save).
            metrics = vision_runner.learn(2)
            self.assertEqual(vision_runner.iteration, 2)
            self.assertGreater(len(metrics), 0)
            self.assertIn("terrain_aux_loss", metrics[-1])
            self.assertTrue(math.isfinite(float(metrics[-1]["terrain_aux_loss"])))
            # Vision param group should run at elevated lr_scale.
            lrs = [float(g["lr"]) for g in vision_runner.learner.actor_optimizer.param_groups]
            self.assertGreater(max(lrs), min(lrs))
            self.assertGreater(float(vision_runner.actor.actor_vision_proj.weight.detach().abs().max()), 0.0)
            vision_runner.save(vision_ckpt)

            # 4. Resume vision checkpoint with continue_run=True.
            resumed = SuperMimicRunner(_DummyEnv(vision_task, num_envs=6), vision_cfg, execution=execution)
            resumed.load(vision_ckpt, continue_run=True)
            self.assertEqual(resumed.iteration, 2)


class TestExportAndTrainingHelpers(unittest.TestCase):
    def test_matched_map_sources_differ_only_in_availability(self):
        configs = []
        for source in ("blind", "oracle"):
            args = train_vision.parse_args(["--training-map-source", source, "--vision-reward-preset", "keep"])
            settings = train_vision.build_elevation_vision_settings({"reward": {"scales": {"stumble": -0.2}}}, args)
            self.assertEqual(settings["reward"]["scales"]["stumble"], -0.2)
            configs.append(settings["algo"])
        blind, oracle = configs
        self.assertEqual(blind.pop("elevation_dropout_prob"), 1.0)
        self.assertEqual(oracle.pop("elevation_dropout_prob"), 0.0)
        self.assertEqual(blind, oracle)
        self.assertEqual(oracle["elevation_aux_loss_coef"], 0.0)
        self.assertEqual(oracle["elevation_refresh_range"], [1, 1])

    def test_prepare_policy_metadata_for_elevation_actor(self):
        task = _DummyTask(observation_dim=49, model_id="supermimic_moe_elevation_v1")
        cfg = _small_config(elevation_enabled=True)
        actor = make_actor(task.spec, cfg, task.observation_term_dims)
        module, info = _prepare_policy(actor, iteration=250, metadata={"spec_hash": task.spec.hash})
        self.assertTrue(module.uses_elevation)
        self.assertEqual(info["format"], "supermimic_moe_elevation_policy_v1")
        self.assertEqual(info["input_names"], ["obs_history", "elevation_map", "vision_valid"])
        self.assertEqual(info["input_shapes"]["obs_history"], [None, 245])
        self.assertEqual(info["input_shapes"]["elevation_map"], [None, 31, 16])
        self.assertEqual(info["input_shapes"]["vision_valid"], [None, 1])
        self.assertEqual(info["elevation"]["grid_shape"], [31, 16])
        self.assertEqual(info["elevation"]["resolution_m"], 0.04)

    def test_training_script_helpers(self):
        args = train_vision.parse_args(["--dropout-prob", "0.15", "--stair-gait-scale", "0.35"])
        merged = train_vision.build_elevation_vision_settings({"algo": {"horizon": 32}}, args)
        self.assertTrue(merged["algo"]["elevation_enabled"])
        self.assertEqual(merged["algo"]["elevation_x_bounds"], [-0.36, 0.84])
        self.assertEqual(merged["algo"]["elevation_y_bounds"], [-0.30, 0.30])
        self.assertAlmostEqual(merged["algo"]["elevation_dropout_prob"], 0.15)

        terms = {
            "foot_gait": torch.tensor([1.0, 1.0]),
            "feet_air_time": torch.tensor([2.0, 2.0]),
            "track_linear_velocity": torch.tensor([3.0, 3.0]),
        }
        softened = train_vision.soften_stair_gait_terms(terms, torch.tensor([0.0, 1.0]), 0.38)
        self.assertAlmostEqual(float(softened["foot_gait"][0]), 1.0, places=6)
        self.assertAlmostEqual(float(softened["foot_gait"][1]), 0.38, places=6)
        self.assertAlmostEqual(float(softened["feet_air_time"][1]), 0.76, places=6)
        self.assertAlmostEqual(float(softened["track_linear_velocity"][1]), 3.0, places=6)

        # Back-riser jam penalty fires near next riser (x=0.355 vs next_edge=0.36) and stays 0 in tread center (x=0.27).
        edges = torch.tensor([0.18, 0.36, 0.54])
        treads = torch.tensor([0.15, 0.30, 0.45])
        foot_x = torch.tensor([[0.27, 0.27, 0.27, 0.27], [0.355, 0.27, 0.27, 0.27]])
        foot_z = torch.full((2, 4), 0.15)
        contact = torch.ones(2, 4)
        jam = train_vision.back_riser_jam_penalty(foot_x, foot_z, contact, edges, treads)
        self.assertAlmostEqual(float(jam[0]), 0.0, places=5)
        self.assertGreater(float(jam[1]), 0.3)

    def test_keyboard_control_state_and_damping_action(self):
        refreshes = []
        kb = play_kb.KeyboardControlState(None, 0.75, lambda: refreshes.append(1), vision_enabled=True)
        self.assertEqual(kb.command, (0.0, 0.0, 0.0))

        # W/S/A/D/Q/E direction control
        kb.handle_key_press("w")
        kb.handle_key_press("a")
        kb.handle_key_press("q")
        self.assertEqual(kb.command, (0.75, play_kb.LATERAL_SPEED, play_kb.TURN_RATE))
        kb.handle_key_release("w")
        kb.handle_key_press("s")
        kb.handle_key_release("a")
        kb.handle_key_press("d")
        kb.handle_key_release("q")
        kb.handle_key_press("e")
        self.assertEqual(kb.command, (-0.75, -play_kb.LATERAL_SPEED, -play_kb.TURN_RATE))

        # R toggles damping mode: clears motion & zeroes command; pressing R again exits damping
        kb.handle_key_press("r")
        self.assertTrue(kb.damping)
        self.assertEqual(kb.command, (0.0, 0.0, 0.0))
        kb.handle_key_release("r")
        kb.handle_key_press("w")
        self.assertEqual(kb.command, (0.0, 0.0, 0.0))  # ignored while damped
        kb.handle_key_release("w")
        kb.handle_key_press("r")
        self.assertFalse(kb.damping)

        # Space queues TOGGLE_PAUSE
        kb.handle_key_press("space")
        self.assertIn("TOGGLE_PAUSE", kb.actions)

        # Damping action matches current joint offset so q_target == q_joint -> pure -Kd*dq
        joint_offset = torch.tensor([[0.10, -0.25, 0.50] * 4])
        scales = torch.full((12,), 0.25)
        act = play_kb.damping_action_for_state(joint_offset, scales)
        self.assertTrue(torch.allclose(act * scales, joint_offset, atol=1e-6))

        # CPU bilinear elevation sampler and PPM heatmap rendering
        import numpy as np
        h_grid = np.zeros((100, 100), dtype=np.float32)
        h_grid[:, 55:] = 0.15
        local_xy = ElevationConfig(enabled=True).make_local_grid().numpy().astype(np.float32)
        elev_map, rel_terr = play_kb.sample_elevation_cpu(
            np.array([0.0, 0.0, 0.30], dtype=np.float32), 0.0, h_grid, (-1.0, -1.0), 0.02, local_xy,
        )
        self.assertEqual(elev_map.shape, (31, 16))
        self.assertEqual(rel_terr.shape, (31, 16))
        self.assertGreater(float(rel_terr[-1, 8]), 0.10)
        ppm_on = play_kb.render_elevation_ppm(rel_terr, vision_enabled=True, scale=7)
        ppm_off = play_kb.render_elevation_ppm(rel_terr, vision_enabled=False, scale=7)
        self.assertTrue(ppm_on.startswith(b"P6 112 217 255\n"))
        self.assertEqual(len(ppm_on), len(ppm_off))


if __name__ == "__main__":
    unittest.main()
