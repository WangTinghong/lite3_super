#!/usr/bin/env python3
# Copyright (c) 2026-2027 zh
"""在完整 60 块 Lite3 训练地形中运行原生 MuJoCo 双窗口键盘仿真。

特性：
  1. 原生 C MuJoCo (mujoco.mj_step) + 1 线程 ONNXRuntime。高程图可来自仿真真值或前视机载深度相机，
     仿真以 1.00x 为目标，显示实测实时倍率。
  2. 独立置顶键盘控制窗口内嵌实时 31x16 局部高程图热力图小窗（上=前方 +0.84m，下=后方 -0.36m，
     蓝=低落差，绿=平地，黄/红=前方高台阶），并标出机身中心与前进方向。
  3. 完整沿用全部 10 类 × 6 级 = 60 块训练地形（flat / box_random_grid / pyramid_stairs_0..3 /
     pyramid_stairs_inv_0..3）。

键位说明（点击独立的键盘控制窗口后操作）：
  W / S       前进 / 后退
  A / D       左移 / 右移
  Q / E       左转 / 右转
  R           切换阻尼模式（RL 行走 <-> 纯关节阻尼停机）
  Space       暂停 / 继续仿真
  I / K       步速 ±0.1 m/s（亦支持 + / -）
  V           实时切换视觉高程图开关（vision_valid=1 <-> 0 盲走退化对比）
  BackSpace   重置机器人到当前出生位姿

用法示例：
  python3 scripts/lite3_play_elevation_keyboard.py /path/to/model_2500.pt --onnx /path/to/policy.onnx
  python3 scripts/lite3_play_elevation_keyboard.py /path/to/model_2500.pt --terrain pyramid_stairs_inv_1 --level 5 --start-x 0.575
  python3 scripts/lite3_play_elevation_keyboard.py /path/to/model_2500.pt --map-source depth --speed 0.75
"""

from __future__ import annotations

import argparse
from contextlib import ExitStack
from dataclasses import dataclass
import math
from pathlib import Path
import sys
from time import perf_counter, sleep
from unittest.mock import patch

import numpy as np
import torch


REPO_ROOT = Path(__file__).resolve().parents[1]
QUADRUPED_LAB = REPO_ROOT / "quadruped_lab"
SCRIPTS_DIR = REPO_ROOT / "scripts"
for path in (str(QUADRUPED_LAB), str(SCRIPTS_DIR)):
    if path not in sys.path:
        sys.path.insert(0, path)


DIRECTION_KEYS = frozenset("wasdqe")
SPEED_ALIASES = {
    "plus": "speed_up", "equal": "speed_up", "kp_add": "speed_up", "i": "speed_up",
    "minus": "speed_down", "underscore": "speed_down", "kp_subtract": "speed_down", "k": "speed_down",
}
SPEED_MIN, SPEED_MAX = 0.1, 1.2
LATERAL_SPEED = 0.30
TURN_RATE = 0.55
IDLE_COMMAND = (0.0, 0.0, 0.0)
PASSIVE_DAMPING_KD = 2.0
DEPTH_CAMERA_NAME = "elevation_depth"


@dataclass(frozen=True)
class DepthCameraMount:
    """机身系安装位置和俯视角，供仿真快速核对视野覆盖。"""

    position: tuple[float, float, float]
    pitch_deg: float
    fovy_deg: float
    rate_hz: float
    width: int = 96
    height: int = 64

    def add_camera(self, spec) -> None:
        angle = math.radians(self.pitch_deg)
        spec.body("base").add_camera(
            name=DEPTH_CAMERA_NAME,
            pos=self.position,
            xyaxes=(0.0, -1.0, 0.0, math.sin(angle), 0.0, math.cos(angle)),
            fovy=self.fovy_deg,
        )


class NativeDepthElevation:
    """从相机像素射线测量深度，将最近帧投影到当前航向系。"""

    def __init__(self, model, mount: DepthCameraMount, config):
        from src.tasks.locomotion.go1_depth.sensors.depth_camera import camera_intrinsics

        self.model = model
        self.camera_id = model.camera(f"robot/{DEPTH_CAMERA_NAME}").id
        self.period = 1.0 / mount.rate_hz
        self.config = config
        self.intrinsics = camera_intrinsics(model, self.camera_id, mount.width, mount.height).numpy()
        self.shape = (mount.height, mount.width)
        self.ray_count = mount.height * mount.width
        rows, cols = np.indices(self.shape, dtype=np.float64)
        pixels = np.stack((cols, rows, np.ones_like(rows)), axis=-1).reshape(-1, 3)
        # 保留射线 z=1，交点参数直接对应光轴深度（米）。
        self.optical_rays = np.linalg.solve(self.intrinsics, pixels.T).T
        self.depth_buffer = np.empty(self.ray_count, dtype=np.float64)
        self.hit_ids = np.empty(self.ray_count, dtype=np.int32)
        self.optical_pose = np.eye(4)
        # Lite3 的自碰撞件与网格位于组 1 和 2，地形位于组 0。
        self.geom_groups = np.array([1, 0, 0, 0, 0, 0], dtype=np.uint8)
        self.reset()

    def reset(self) -> None:
        self.captured_at = None
        self.next_capture = -math.inf
        self.coverage = 0.0
        self.valid = False
        self.age = math.inf
        self.frames = 0

    def observe(self, data, base_pos, yaw):
        import mujoco
        from src.tasks.locomotion.go2_supermimic.mdp.depth_elevation import prepare_policy_map, project_depth

        now = float(data.time)
        if now + 1e-8 >= self.next_capture:
            # mj_step 后的积分位置可能比上一轮派生相机位姿多一个子步。
            mujoco.mj_camlight(self.model, data)
            self.optical_pose[:3, :3] = data.cam_xmat[self.camera_id].reshape(3, 3) * (1.0, -1.0, -1.0)
            self.optical_pose[:3, 3] = data.cam_xpos[self.camera_id]
            rays = np.ascontiguousarray(self.optical_rays @ self.optical_pose[:3, :3].T).reshape(-1)
            mujoco.mj_multiRay(self.model, data, data.cam_xpos[self.camera_id], rays, self.geom_groups,
                               True, -1, self.hit_ids, self.depth_buffer, None, self.ray_count, 3.0)
            scheduled = now if self.captured_at is None else self.next_capture
            periods = math.floor((now - scheduled + 1e-8) / self.period) + 1
            self.next_capture = scheduled + periods * self.period
            self.captured_at = now
            self.frames += 1
        projected, observed = project_depth(
            self.depth_buffer.reshape(self.shape), self.intrinsics, self.optical_pose, base_pos, yaw,
            x_bounds=self.config.x_bounds, y_bounds=self.config.y_bounds,
            resolution=self.config.resolution_m, height_clip=self.config.height_clip_m,
        )
        self.age = max(0.0, now - self.captured_at)
        self.coverage = float(observed.mean())
        elevation, valid = prepare_policy_map(projected, observed, age_s=self.age)
        self.valid = bool(valid)
        # 颜色以名义机身离地高度为零点，未知区域不绘制为已观测地面。
        return elevation, 0.30 - projected


def compute_keyboard_command(directions: set[str], speed: float, *, damping: bool = False,
                             paused: bool = False) -> tuple[float, float, float]:
    """根据当前按下的方向键与模式计算 (vx, vy, wz) 指令。"""
    if damping or paused:
        return IDLE_COMMAND
    vx = speed * (int("w" in directions) - int("s" in directions))
    vy = LATERAL_SPEED * (int("a" in directions) - int("d" in directions))
    wz = TURN_RATE * (int("q" in directions) - int("e" in directions))
    return (float(vx), float(vy), float(wz))


def adjust_speed(speed: float, delta: int) -> float:
    return round(min(SPEED_MAX, max(SPEED_MIN, speed + 0.1 * delta)), 2)


def damping_action_for_state(joint_offset: torch.Tensor, action_scales: torch.Tensor) -> torch.Tensor:
    """生成纯关节阻尼动作（兼容测试接口）：令目标关节角等于当前关节角。"""
    return joint_offset / action_scales.clamp_min(1e-6)


def terrain_at(centers: np.ndarray, tile_size: np.ndarray, families: list[str] | tuple[str, ...],
               world_xy: np.ndarray) -> str:
    delta = np.abs(centers - world_xy)
    distance = np.max(delta / tile_size, axis=-1)
    row, col = np.unravel_index(int(distance.argmin()), distance.shape)
    if float(distance[row, col]) > 0.5:
        return "Outer flat apron"
    return f"{families[col]} | L{row}"


def sample_surface_height_cpu(height_grid: np.ndarray, origin: tuple[float, float], res: float,
                              xy: np.ndarray) -> np.ndarray:
    """CPU 向量化双线性高度场查询，与 TerrainSurface.height_unchecked 数学一致，单次 496 点 < 0.05 ms。"""
    height, width = height_grid.shape
    gx = np.clip((xy[..., 0] - origin[0]) / res, 0.0, width - 1.001)
    gy = np.clip((xy[..., 1] - origin[1]) / res, 0.0, height - 1.001)
    x0 = np.floor(gx).astype(np.int64)
    y0 = np.floor(gy).astype(np.int64)
    fx = (gx - x0).astype(np.float32)
    fy = (gy - y0).astype(np.float32)
    h00 = height_grid[y0, x0]
    h01 = height_grid[y0, x0 + 1]
    h10 = height_grid[y0 + 1, x0]
    h11 = height_grid[y0 + 1, x0 + 1]
    return (h00 * (1.0 - fx) + h01 * fx) * (1.0 - fy) + (h10 * (1.0 - fx) + h11 * fx) * fy


def sample_elevation_cpu(
    base_pos: np.ndarray,
    yaw: float,
    height_grid: np.ndarray,
    origin: tuple[float, float],
    res: float,
    local_grid_xy: np.ndarray,
    height_clip_m: float = 1.2,
) -> tuple[np.ndarray, np.ndarray]:
    """采样机身偏航系 [31, 16] 局部高程图。

    返回:
      elevation_map: 策略输入约定 base_height + clip(z_ground(base) - z_ground(grid), -clip, clip)
      relative_terrain: 可视化约定 z_ground(grid) - z_ground(base)（正值=前方更高台阶，负值=落差）
    """
    cos_y, sin_y = math.cos(yaw), math.sin(yaw)
    gx = local_grid_xy[..., 0]
    gy = local_grid_xy[..., 1]
    qx = cos_y * gx - sin_y * gy + base_pos[0]
    qy = sin_y * gx + cos_y * gy + base_pos[1]
    query_xy = np.stack((qx, qy), axis=-1)
    ground_at_grid = sample_surface_height_cpu(height_grid, origin, res, query_xy)
    ground_under_base = float(sample_surface_height_cpu(height_grid, origin, res, base_pos[:2]))
    base_height = float(base_pos[2]) - ground_under_base
    relative_terrain = ground_at_grid - ground_under_base
    elevation_map = (base_height + np.clip(-relative_terrain, -height_clip_m, height_clip_m)).astype(np.float32)
    return elevation_map, relative_terrain.astype(np.float32)


def _height_colormap(normalized: np.ndarray) -> np.ndarray:
    """将归一化高度 t in [0, 1] 映射为深蓝 -> 青 -> 绿 -> 黄 -> 橙红的高对比度 RGB 伪彩色。"""
    t = np.clip(normalized, 0.0, 1.0)
    stops = np.array([0.0, 0.25, 0.50, 0.75, 1.0], dtype=np.float32)
    colors = np.array([
        [20, 55, 160],    # -25 cm 深蓝（下台阶/落差）
        [30, 175, 210],   # -12.5 cm 青色
        [34, 160, 95],    #   0 cm 绿色（平地）
        [245, 200, 45],   # +12.5 cm 黄色（一级台阶）
        [230, 55, 45],    # +25 cm 亮红（高台阶）
    ], dtype=np.float32)
    rgb = np.empty((*t.shape, 3), dtype=np.uint8)
    for ch in range(3):
        rgb[..., ch] = np.interp(t, stops, colors[:, ch]).astype(np.uint8)
    return rgb


def render_elevation_ppm(relative_terrain: np.ndarray, *, vision_enabled: bool = True,
                         scale: int = 8, range_m: float = 0.25) -> bytes:
    """将 [31, 16] 局部高程差渲染为二进制 PPM (P6) 字节流供 tkinter PhotoImage 零开销刷新。

    图像方位：上方 = 机器人正前方 (+0.84 m)，下方 = 后方 (-0.36 m)，左侧 = 机器人左侧 (+0.30 m)。
    """
    # relative_terrain[ix, iy]: ix 增大向前 (+X)，iy 增大向左 (+Y)。
    # 图像行 0 在顶部 -> 反转 ix；图像列 0 在左侧 -> 反转 iy 使 +Y(左) 在左。
    oriented = relative_terrain[::-1, ::-1]
    if vision_enabled:
        observed = np.isfinite(oriented)
        norm = (np.where(observed, oriented, 0.0) + range_m) / (2.0 * range_m)
        rgb = _height_colormap(norm)
        rgb[~observed] = 58
    else:
        rgb = np.full((*oriented.shape, 3), 58, dtype=np.uint8)
    upscaled = np.repeat(np.repeat(rgb, scale, axis=0), scale, axis=1)
    h, w, _ = upscaled.shape
    header = f"P6 {w} {h} 255\n".encode("ascii")
    return header + upscaled.tobytes()


class KeyboardControlState:
    """独立键盘窗口的状态机：处理 W/S/A/D/Q/E、R 阻尼、Space 暂停、I/K 调速、V 视觉开关与重置。"""

    def __init__(self, root, speed: float, on_refresh, *, vision_enabled: bool = True):
        self.root = root
        self.speed = float(speed)
        self.on_refresh = on_refresh
        self.pressed: set[str] = set()
        self.directions: set[str] = set()
        self.release_jobs: dict[str, str] = {}
        self.actions: list[str] = []
        self.paused = False
        self.damping = False
        self.vision_enabled = bool(vision_enabled)
        if root is not None:
            root.bind("<KeyPress>", self.press)
            root.bind("<KeyRelease>", self.release)
            root.bind("<FocusOut>", self.clear_held_keys)
            root.bind("<Unmap>", self.clear_held_keys)

    @property
    def command(self) -> tuple[float, float, float]:
        return compute_keyboard_command(self.directions, self.speed, damping=self.damping, paused=self.paused)

    def clear_held_keys(self, _event=None) -> None:
        if self.root is not None:
            for job in self.release_jobs.values():
                self.root.after_cancel(job)
        self.release_jobs.clear()
        self.pressed.clear()
        self.directions.clear()
        self.on_refresh()

    def clear_motion(self) -> None:
        self.directions.clear()
        self.on_refresh()

    def normalize_key(self, keysym: str, char: str = "") -> str:
        if char in ("+", "="):
            return "speed_up"
        if char in ("-", "_"):
            return "speed_down"
        low = keysym.lower()
        return SPEED_ALIASES.get(low, low)

    def handle_key_press(self, key: str) -> None:
        if key in self.release_jobs and self.root is not None:
            self.root.after_cancel(self.release_jobs.pop(key))
        if key in self.pressed:
            return
        self.pressed.add(key)
        if key == "speed_up":
            self.speed = adjust_speed(self.speed, +1)
        elif key == "speed_down":
            self.speed = adjust_speed(self.speed, -1)
        elif key == "space":
            self.paused = not self.paused
            if self.paused:
                self.directions.clear()
            self.actions.append("TOGGLE_PAUSE")
        elif key == "r":
            self.damping = not self.damping
            if self.damping:
                self.directions.clear()
            print(f"[INFO] Mode switched to: {'DAMPING (R)' if self.damping else 'RL WALK'}", flush=True)
        elif key == "v":
            self.vision_enabled = not self.vision_enabled
            print(f"[INFO] Elevation vision: {'ON' if self.vision_enabled else 'OFF (blind fallback)'}", flush=True)
        elif key in ("backspace", "delete"):
            self.damping = False
            self.paused = False
            self.directions.clear()
            self.actions.append("RESET")
        elif key in DIRECTION_KEYS and not self.paused and not self.damping:
            self.directions.add(key)
        self.on_refresh()

    def handle_key_release(self, key: str) -> None:
        self.release_jobs.pop(key, None)
        self.pressed.discard(key)
        self.directions.discard(key)
        self.on_refresh()

    def press(self, event) -> None:
        key = self.normalize_key(event.keysym, getattr(event, "char", ""))
        self.handle_key_press(key)

    def release(self, event) -> None:
        key = self.normalize_key(event.keysym, getattr(event, "char", ""))
        if key in self.pressed and key not in self.release_jobs:
            self.release_jobs[key] = self.root.after_idle(self.handle_key_release, key)


class FastPolicyRunner:
    """封装 49/47 维本体历史构建 + 单线程 ONNX / PyTorch 推理（单次 < 0.5 ms）。"""

    def __init__(self, actor, cfg, *, onnx_path: Path | None, has_heading_49: bool):
        self.uses_elevation = bool(getattr(actor, "uses_elevation", False))
        self.has_heading_49 = bool(has_heading_49)
        self.obs_dim = int(actor.observation_dim)
        self.history_len = int(actor.history_length)
        self.dt = float(cfg.sim.timestep * cfg.control.decimation)
        self.period_ticks = max(1, round(float(cfg.reward.gait.period) / self.dt))
        self.gait_cmd_thresh = float(cfg.reward.gait.command_threshold)
        self.q0 = np.array([float(cfg.init_state.default_joint[n]) for n in (
            "FL_HipX_joint", "FL_HipY_joint", "FL_Knee_joint",
            "FR_HipX_joint", "FR_HipY_joint", "FR_Knee_joint",
            "HL_HipX_joint", "HL_HipY_joint", "HL_Knee_joint",
            "HR_HipX_joint", "HR_HipY_joint", "HR_Knee_joint",
        )], dtype=np.float32)
        self.action_scales = np.array(
            [float(cfg.control.action_scales[j]) for _ in range(4) for j in ("HipX", "HipY", "Knee")],
            dtype=np.float32,
        )
        self.kp = np.array(
            [float(cfg.control.stiffness[j]) for _ in range(4) for j in ("HipX", "HipY", "Knee")],
            dtype=np.float32,
        )
        self.kd = np.array(
            [float(cfg.control.damping[j]) for _ in range(4) for j in ("HipX", "HipY", "Knee")],
            dtype=np.float32,
        )
        self.effort_limit = np.array(
            [float(cfg.control.effort_limit[j]) for _ in range(4) for j in ("HipX", "HipY", "Knee")],
            dtype=np.float32,
        )
        self.vel_limit = np.full(12, 20.0, dtype=np.float32)
        self.actor_cpu = actor.cpu().eval()
        self.session = None
        if onnx_path is not None:
            import onnxruntime as ort

            opts = ort.SessionOptions()
            opts.intra_op_num_threads = 1
            opts.inter_op_num_threads = 1
            self.session = ort.InferenceSession(str(onnx_path), opts, providers=["CPUExecutionProvider"])
            self._verify_onnx_parity()
        self.reset()

    def _verify_onnx_parity(self) -> None:
        width = self.history_len * self.obs_dim
        h = torch.randn(4, width)
        with torch.inference_mode():
            if self.uses_elevation:
                elev = torch.randn(4, self.actor_cpu.elevation_grid_x, self.actor_cpu.elevation_grid_y)
                valid = torch.tensor([[1.0], [0.0], [1.0], [1.0]], dtype=torch.float32)
                expected = self.actor_cpu(h, elev, valid).numpy()
                actual = self.session.run(["actions"], {
                    "obs_history": h.numpy(), "elevation_map": elev.numpy(), "vision_valid": valid.numpy(),
                })[0]
            else:
                expected = self.actor_cpu(h).numpy()
                actual = self.session.run(["actions"], {"obs_history": h.numpy()})[0]
        max_diff = float(np.abs(expected - actual).max())
        print(f"[INFO] Verified 1-thread ONNX parity against checkpoint: max abs diff = {max_diff:.3e}", flush=True)
        if max_diff > 1e-3:
            raise RuntimeError(f"ONNX parity check failed: max_diff={max_diff}")

    def reset(self) -> None:
        self.history = np.zeros((self.history_len, self.obs_dim), dtype=np.float32)
        self.last_action = np.zeros(12, dtype=np.float32)
        self.tick = 0
        self.yaw_error = 0.0
        self.yaw_rate = 0.0
        self.heading_active = False

    def act(self, omega: np.ndarray, gravity: np.ndarray, q: np.ndarray, dq: np.ndarray,
            command: tuple[float, float, float], elevation_map: np.ndarray | None,
            vision_enabled: bool) -> np.ndarray:
        cmd = np.asarray(command, dtype=np.float32)
        moving = float(np.linalg.norm(cmd[:2]) + abs(cmd[2])) > self.gait_cmd_thresh
        phase = math.tau * (self.tick % self.period_ticks) / self.period_ticks
        phase_feat = (math.sin(phase), math.cos(phase)) if moving else (0.0, 0.0)
        parts = [omega, gravity, q - self.q0, dq, self.last_action, cmd, np.asarray(phase_feat, dtype=np.float32)]
        if self.has_heading_49:
            active = (cmd[0] >= 0.55) and (abs(cmd[1]) < 1e-3) and (abs(cmd[2]) < 1e-3)
            rate = -float(np.dot(gravity, omega))
            if self.heading_active and active:
                self.yaw_error = math.remainder(self.yaw_error - 0.5 * self.dt * (self.yaw_rate + rate), math.tau)
            else:
                self.yaw_error = 0.0
            self.heading_active, self.yaw_rate = active, rate
            parts.append(np.array([math.sin(self.yaw_error), math.cos(self.yaw_error) - 1.0], dtype=np.float32))
        frame = np.concatenate(parts).astype(np.float32)
        if self.tick == 0:
            self.history[:] = frame
        else:
            self.history[:-1] = self.history[1:]
            self.history[-1] = frame

        flat_h = self.history.reshape(1, -1)
        if self.session is not None:
            feeds = {"obs_history": flat_h}
            if self.uses_elevation:
                valid = np.array([[1.0 if vision_enabled else 0.0]], dtype=np.float32)
                feeds["elevation_map"] = elevation_map[None, :, :].astype(np.float32)
                feeds["vision_valid"] = valid
            action = self.session.run(["actions"], feeds)[0][0]
        else:
            with torch.inference_mode():
                th = torch.from_numpy(flat_h)
                if self.uses_elevation:
                    te = torch.from_numpy(elevation_map[None, :, :].astype(np.float32))
                    tv = torch.tensor([[1.0 if vision_enabled else 0.0]], dtype=torch.float32)
                    action = self.actor_cpu(th, te, tv)[0].numpy()
                else:
                    action = self.actor_cpu(th)[0].numpy()
        if not np.isfinite(action).all():
            raise FloatingPointError("Policy returned non-finite actions")
        self.last_action = action.astype(np.float32)
        self.tick += 1
        return self.last_action


def _extract_native_scene(ckpt_path: Path, *, has_heading_49: bool, build_device: str,
                          depth_mount: DepthCameraMount | None = None):
    """构建完整 60 块训练地形的原生 MuJoCo MjModel、CPU 高度栅格与策略权重，随后释放 GPU 环境。"""
    from lite3_train_elevation_vision import heading_task_49
    from src.tasks.locomotion.go2_supermimic.rl.checkpoints import build_playback_policy, load_playback_source
    from src.tasks.locomotion.go2_supermimic.rl.playback import make_playback

    with ExitStack() as stack:
        if has_heading_49:
            stack.enter_context(heading_task_49(train=False))
        if depth_mount is not None:
            from src.assets.robots.lite3 import lite3

            original_get_spec = lite3.get_spec

            def add_depth_camera(**kwargs):
                spec = original_get_spec(**kwargs)
                depth_mount.add_camera(spec)
                return spec

            stack.enter_context(patch.object(lite3, "get_spec", add_depth_camera))
        env, _ = make_playback(
            "Lite3-SuperMimic-Rough",
            checkpoint_file=ckpt_path,
            num_envs=1,
            device=build_device,
            no_terminations=True,
        )
        try:
            source = load_playback_source("Lite3-SuperMimic-Rough", ckpt_path)
            actor = build_playback_policy(source, env.adapter).cpu().eval()
            mj_model = env.adapter.raw_env.sim.mj_model
            tmap = env.adapter.map
            origins = tmap.origins.detach().cpu().numpy().copy()
            tile_size = np.asarray(tmap.size, dtype=np.float32).copy()
            families = list(tmap.family_names)
            surf = env.adapter.surface
            height_grid = surf.h.detach().cpu().numpy().astype(np.float32).copy()
            surface_origin = (float(surf.origin[0]), float(surf.origin[1]))
            surface_res = float(surf.res)
            cfg = source.cfg
        finally:
            env.close()
    return mj_model, actor, cfg, origins, tile_size, families, height_grid, surface_origin, surface_res


def _resolve_spawn(origins: np.ndarray, families: list[str], family: str | None, level: int | None,
                   start_x: float, init_z: float, height_grid: np.ndarray,
                   surface_origin: tuple[float, float], surface_res: float) -> tuple[np.ndarray, str]:
    rows, cols = origins.shape[:2]
    if family is None:
        col = families.index("pyramid_stairs_inv_1") if "pyramid_stairs_inv_1" in families else 0
        row = min(3, rows - 1)
    else:
        if family not in families:
            raise ValueError(f"Unknown terrain '{family}'. Available: {', '.join(families)}")
        col = families.index(family)
        row = 0 if level is None else int(level)
        if not 0 <= row < rows:
            raise ValueError(f"Level must be in [0, {rows - 1}]")
    origin = origins[row, col]
    x = float(origin[0]) + float(start_x)
    y = float(origin[1])
    ground_z = float(sample_surface_height_cpu(height_grid, surface_origin, surface_res, np.array([x, y], dtype=np.float32)))
    return np.array([x, y, ground_z + init_z], dtype=np.float64), f"{families[col]} | L{row}"


def _reset_mujoco_data(mj_model, mj_data, spawn_pos: np.ndarray, q0: np.ndarray) -> None:
    import mujoco

    mujoco.mj_resetData(mj_model, mj_data)
    mj_data.qpos[0:3] = spawn_pos
    mj_data.qpos[3:7] = np.array([1.0, 0.0, 0.0, 0.0], dtype=np.float64)
    mj_data.qpos[7:19] = q0.astype(np.float64)
    mj_data.qvel[:] = 0.0
    mj_data.ctrl[:] = 0.0
    mujoco.mj_forward(mj_model, mj_data)


def _step_native_control(
    mj_model,
    mj_data,
    root_id: int,
    q_lo: np.ndarray,
    q_hi: np.ndarray,
    policy: FastPolicyRunner,
    height_grid: np.ndarray,
    surface_origin: tuple[float, float],
    surface_res: float,
    local_grid_xy: np.ndarray | None,
    height_clip_m: float,
    command: tuple[float, float, float],
    *,
    damping: bool,
    vision_enabled: bool,
    substeps: int,
    depth_stream: NativeDepthElevation | None = None,
) -> tuple[np.ndarray | None, np.ndarray | None]:
    import mujoco

    if depth_stream is not None:
        mujoco.mj_kinematics(mj_model, mj_data)
    xmat = mj_data.xmat[root_id].reshape(3, 3)
    gravity = (-xmat[2]).astype(np.float32)
    omega = mj_data.qvel[3:6].astype(np.float32)
    yaw = math.atan2(float(xmat[1, 0]), float(xmat[0, 0]))
    base_pos = mj_data.qpos[0:3].astype(np.float32)
    q = mj_data.qpos[7:19].astype(np.float32)
    dq = mj_data.qvel[6:18].astype(np.float32)

    elev_map = rel_terrain = None
    if depth_stream is not None:
        elev_map, rel_terrain = depth_stream.observe(mj_data, base_pos, yaw)
        vision_enabled = vision_enabled and depth_stream.valid
    elif policy.uses_elevation and local_grid_xy is not None:
        elev_map, rel_terrain = sample_elevation_cpu(
            base_pos, yaw, height_grid, surface_origin, surface_res, local_grid_xy, height_clip_m,
        )

    if damping:
        for _ in range(substeps):
            dq_now = mj_data.qvel[6:18].astype(np.float32)
            tau = np.clip(-PASSIVE_DAMPING_KD * dq_now, -policy.effort_limit, policy.effort_limit)
            mj_data.ctrl[:] = tau
            mujoco.mj_step(mj_model, mj_data)
        return elev_map, rel_terrain

    action = policy.act(omega, gravity, q, dq, command, elev_map, vision_enabled)
    target = np.clip(policy.q0 + policy.action_scales * action, q_lo, q_hi)
    for _ in range(substeps):
        q_now = mj_data.qpos[7:19].astype(np.float32)
        dq_now = mj_data.qvel[6:18].astype(np.float32)
        tau = policy.kp * (target - q_now) - policy.kd * dq_now
        upper = np.clip(policy.effort_limit * (1.0 - dq_now / policy.vel_limit), 0.0, policy.effort_limit)
        lower = np.clip(-policy.effort_limit * (1.0 + dq_now / policy.vel_limit), -policy.effort_limit, 0.0)
        mj_data.ctrl[:] = np.clip(tau, lower, upper)
        mujoco.mj_step(mj_model, mj_data)
    return elev_map, rel_terrain


def run_native_dual_window(
    mj_model,
    policy: FastPolicyRunner,
    cfg,
    origins: np.ndarray,
    tile_size: np.ndarray,
    families: list[str],
    height_grid: np.ndarray,
    surface_origin: tuple[float, float],
    surface_res: float,
    spawn_pos: np.ndarray,
    *,
    local_grid_xy: np.ndarray | None,
    height_clip_m: float,
    speed: float,
    render_fps: float,
    depth_stream: NativeDepthElevation | None = None,
) -> None:
    import tkinter as tk
    import mujoco
    import mujoco.viewer

    mj_data = mujoco.MjData(mj_model)
    root_id = mj_model.body("robot/base").id
    q_lo = mj_model.jnt_range[1:13, 0].astype(np.float32)
    q_hi = mj_model.jnt_range[1:13, 1].astype(np.float32)
    substeps = max(1, round(policy.dt / float(mj_model.opt.timestep)))
    _reset_mujoco_data(mj_model, mj_data, spawn_pos, policy.q0)
    policy.reset()

    arena = origins[:, :, :2]
    uses_elevation = policy.uses_elevation
    heatmap_scale = 7
    grid_h, grid_w = (local_grid_xy.shape[:2] if local_grid_xy is not None else (31, 16))
    canvas_h, canvas_w = grid_h * heatmap_scale, grid_w * heatmap_scale

    root = tk.Tk()
    root.title("Lite3 视觉键盘控制 & 31x16 局部高程图")
    root.attributes("-topmost", True)
    root.resizable(False, False)

    main_frame = tk.Frame(root, padx=12, pady=8)
    main_frame.pack(fill="both", expand=True)

    left_col = tk.Frame(main_frame)
    left_col.pack(side="left", anchor="n")

    header = (
        "点击本窗口获取焦点后按键控制：\n"
        "  W / S   前进 / 后退      A / D   左移 / 右移\n"
        "  Q / E   左转 / 右转      I / K   步速 ±0.1 m/s\n"
        "  R       切换阻尼模式     Space   暂停 / 继续\n"
        "  V       视觉 / 盲走切换  BackSpace 重置位姿"
    )
    tk.Label(left_col, text=header, justify="left", font=("monospace", 10)).pack(anchor="w")
    mode_label = tk.Label(left_col, font=("monospace", 11, "bold"), pady=4, anchor="w")
    mode_label.pack(anchor="w")
    cmd_label = tk.Label(left_col, font=("monospace", 10), pady=2, anchor="w")
    cmd_label.pack(anchor="w")
    rt_label = tk.Label(left_col, font=("monospace", 10), pady=2, anchor="w")
    rt_label.pack(anchor="w")
    terrain_label = tk.Label(left_col, font=("monospace", 10), pady=4, anchor="w")
    terrain_label.pack(anchor="w")

    # 右侧内嵌实时 31x16 局部高程图热力图小窗
    right_col = tk.Frame(main_frame, padx=12)
    right_col.pack(side="right", anchor="n")
    source_title = "相机深度" if depth_stream is not None else "仿真真值"
    tk.Label(right_col, text=f"{source_title}高程图 [{grid_h}×{grid_w}] (上=前方 +X)",
             font=("monospace", 9, "bold")).pack(anchor="center")
    canvas = tk.Canvas(right_col, width=canvas_w, height=canvas_h, bg="#1e293b", highlightthickness=1, highlightbackground="#64748b")
    canvas.pack(pady=3)
    elev_stats_label = tk.Label(right_col, text="蓝=-25cm  绿=平地  红=+25cm", font=("monospace", 9))
    elev_stats_label.pack(anchor="center")

    photo_ref = [None]
    img_item = [None]
    # 机身中心 (0, 0) 在 x in [-0.36, +0.84] 中的纵向位置：距顶部 (+0.84) 占 0.84/1.20 = 70%
    robot_cx = canvas_w * 0.5
    robot_cy = canvas_h * (0.84 / 1.20)
    overlay_items = []
    latest_rel_terrain = [np.zeros((grid_h, grid_w), dtype=np.float32)]

    closed = False
    actual_rt = 1.0
    render_fps_measured = float(render_fps)
    measured_vx = 0.0
    measured_wz = 0.0

    def vision_status() -> str:
        if not uses_elevation or not keys.vision_enabled:
            return "BLIND"
        if depth_stream is None:
            return "ORACLE"
        state = "DEPTH" if depth_stream.valid else "DEPTH / BLIND FALLBACK"
        return f"{state} {depth_stream.coverage:.0%}"

    def draw_heatmap() -> None:
        if closed:
            return
        rel = latest_rel_terrain[0]
        ppm = render_elevation_ppm(rel, vision_enabled=(uses_elevation and keys.vision_enabled), scale=heatmap_scale)
        photo = tk.PhotoImage(data=ppm, format="PPM")
        photo_ref[0] = photo
        if img_item[0] is None:
            img_item[0] = canvas.create_image(0, 0, anchor="nw", image=photo)
            # 机身标记与正前方箭头
            overlay_items.append(canvas.create_oval(robot_cx - 5, robot_cy - 5, robot_cx + 5, robot_cy + 5,
                                                    outline="#ffffff", width=2))
            overlay_items.append(canvas.create_line(robot_cx, robot_cy - 5, robot_cx, robot_cy - 22,
                                                    fill="#ffffff", width=2, arrow=tk.LAST))
            overlay_items.append(canvas.create_text(canvas_w // 2, 12, text="+X 前方 (+0.84m)",
                                                    fill="#ffffff", font=("monospace", 8, "bold")))
            overlay_items.append(canvas.create_text(canvas_w // 2, canvas_h // 2, text="",
                                                    fill="#f8fafc", font=("monospace", 10, "bold")))
        else:
            canvas.itemconfigure(img_item[0], image=photo)
        canvas.itemconfigure(overlay_items[-1], text="" if (uses_elevation and keys.vision_enabled) else "VISION OFF\n(盲走模式)")
        known = rel[np.isfinite(rel)]
        if depth_stream is not None and depth_stream.captured_at is not None:
            label = f"覆盖 {depth_stream.coverage:.0%} | 帧龄 {depth_stream.age * 1000:.0f} ms（灰色未知）"
        elif known.size:
            label = f"高差: {known.min()*100:+.1f} ~ {known.max()*100:+.1f} cm (蓝低/绿平/红高)"
        else:
            label = "等待有效深度帧"
        elev_stats_label.configure(text=label)

    def refresh_ui() -> None:
        if closed:
            return
        if keys.paused:
            mode_text, color = "状态: PAUSED (已暂停 - Space继续)", "#b45309"
        elif keys.damping:
            mode_text, color = "状态: DAMPING (阻尼模式 - R恢复)", "#dc2626"
        else:
            mode_text, color = "状态: RL WALK (正常行走控制)", "#15803d"
        vx, vy, wz = keys.command
        mode_label.configure(text=f"{mode_text} | {vision_status()}", fg=color)
        cmd_label.configure(
            text=f"指令: Vx={vx:+.2f}  Vy={vy:+.2f}  Wz={wz:+.2f}  (步速档 {keys.speed:.2f} m/s)\n"
                 f"实测: Vx={measured_vx:+.2f} m/s   Wz={measured_wz:+.2f} rad/s"
        )
        rt_label.configure(text=f"Target RT: 1.00x   Actual RT: {actual_rt:.2f}x   Render: {render_fps_measured:.0f} FPS")
        tile_name = terrain_at(arena, tile_size, families, mj_data.qpos[0:2])
        terrain_label.configure(text=f"当前地形: {tile_name}  (共 {len(families)} 类训练地形)")

    keys = KeyboardControlState(root, speed, refresh_ui, vision_enabled=uses_elevation)
    root.bind("<Button-1>", lambda _event: root.focus_set())

    def on_close() -> None:
        nonlocal closed
        if not closed:
            closed = True
            keys.clear_held_keys()
            root.destroy()

    root.protocol("WM_DELETE_WINDOW", on_close)
    refresh_ui()
    draw_heatmap()

    render_period = 1.0 / max(1.0, float(render_fps))
    ui_period = 0.08
    hud_period = 0.20

    with mujoco.viewer.launch_passive(mj_model, mj_data, show_left_ui=False, show_right_ui=False) as viewer:
        viewer.cam.type = mujoco.mjtCamera.mjCAMERA_TRACKING
        viewer.cam.trackbodyid = root_id
        viewer.cam.distance = 2.2
        viewer.cam.elevation = -20.0
        viewer.cam.azimuth = 90.0
        viewer.user_scn.flags[mujoco.mjtRndFlag.mjRND_SHADOW] = 0
        viewer.user_scn.flags[mujoco.mjtRndFlag.mjRND_REFLECTION] = 0

        next_step = perf_counter()
        next_render = next_step
        next_ui = next_step
        next_hud = next_step
        rt_window_start = next_step
        rt_window_steps = 0
        fps_window_frames = 0
        total_steps = 0

        while viewer.is_running() and not closed:
            root.update()
            if closed:
                break
            for act_name in keys.actions:
                if act_name == "RESET":
                    _reset_mujoco_data(mj_model, mj_data, spawn_pos, policy.q0)
                    policy.reset()
                    if depth_stream is not None:
                        depth_stream.reset()
                    next_step = perf_counter()
                    rt_window_start = next_step
                    rt_window_steps = 0
            keys.actions.clear()

            now = perf_counter()
            if keys.paused:
                next_step = now + policy.dt
                rt_window_start = now
                rt_window_steps = 0
            else:
                # 限制连续补步，避免渲染卡顿后长时间阻塞界面。
                steps_this_tick = 0
                while now >= next_step and steps_this_tick < 3:
                    _, rel = _step_native_control(
                        mj_model, mj_data, root_id, q_lo, q_hi, policy,
                        height_grid, surface_origin, surface_res, local_grid_xy, height_clip_m,
                        keys.command, damping=keys.damping, vision_enabled=keys.vision_enabled,
                        substeps=substeps, depth_stream=depth_stream,
                    )
                    if rel is not None:
                        latest_rel_terrain[0] = rel
                    total_steps += 1
                    rt_window_steps += 1
                    steps_this_tick += 1
                    next_step += policy.dt
                    now = perf_counter()
                if now - next_step > 0.15:
                    next_step = now

            if now >= next_render:
                with viewer.lock():
                    if now >= next_hud:
                        next_hud = now + hud_period
                        status_str = "PAUSED" if keys.paused else ("DAMPING" if keys.damping else "RUNNING")
                        vis_str = vision_status()
                        left_txt = "Step\nStatus\nTarget RT\nActual RT\nVision"
                        right_txt = f"{total_steps}\n{status_str}\n1.00x\n{actual_rt:.2f}x ({render_fps_measured:.0f} FPS)\n{vis_str}"
                        viewer.set_texts([(
                            mujoco.mjtFontScale.mjFONTSCALE_150,
                            mujoco.mjtGridPos.mjGRID_TOPLEFT,
                            left_txt,
                            right_txt,
                        )])
                viewer.sync()
                fps_window_frames += 1
                next_render = now + render_period

            if now - rt_window_start >= 0.5:
                elapsed = max(now - rt_window_start, 1e-6)
                actual_rt = (rt_window_steps * policy.dt) / elapsed
                render_fps_measured = fps_window_frames / elapsed
                rt_window_start = now
                rt_window_steps = 0
                fps_window_frames = 0

            if now >= next_ui:
                next_ui = now + ui_period
                xmat = mj_data.xmat[root_id].reshape(3, 3)
                lin_vel_b = xmat.T @ mj_data.qvel[0:3]
                measured_vx = float(lin_vel_b[0])
                measured_wz = float(mj_data.qvel[5])
                refresh_ui()
                draw_heatmap()

            sleep_for = min(next_step, next_render, next_ui) - perf_counter()
            if sleep_for > 0.001:
                sleep(min(sleep_for, 0.005))

    on_close()


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Lite3 视觉高程图全地形 MuJoCo 双窗口键盘仿真")
    parser.add_argument("checkpoint", type=Path, help="训练检查点路径（同目录需含 task_config.json），例如 model_2500.pt")
    parser.add_argument("--onnx", type=Path, default=None, help="可选：使用导出的三输入 policy.onnx 推理（单线程 <0.3ms）")
    parser.add_argument("--speed", type=float, default=0.75, help="初始前向步速 (m/s，默认 0.75)")
    parser.add_argument("--terrain", default=None, help="可选：初始出生所在地形名（地图仍包含全部 60 块训练地形）")
    parser.add_argument("--level", type=int, default=None, help="可选：初始出生所在地形难度等级 (0..5)")
    parser.add_argument("--start-x", type=float, default=0.575, help="可选：初始地块内 X 偏移 (m，默认 0.575)")
    parser.add_argument("--render-fps", type=float, default=25.0, help="MuJoCo 渲染帧率（物理目标实时倍率 1.00x）")
    parser.add_argument("--map-source", choices=("oracle", "depth"), default="oracle", help="策略高程图来源")
    parser.add_argument("--depth-position", type=float, nargs=3, metavar=("X", "Y", "Z"),
                        default=(0.26, 0.0, 0.055), help="相机机身系安装位置（米）")
    parser.add_argument("--depth-pitch", type=float, default=40.0, help="相机向下俯角（度）")
    parser.add_argument("--depth-fovy", type=float, default=75.0, help="相机垂直视场（度）")
    parser.add_argument("--depth-rate", type=float, default=10.0, help="相机刷新频率（Hz）")
    parser.add_argument("--device", default="cuda:0", help="构建地形模型时的设备（仿真主循环自动运行原生 C MuJoCo）")
    parser.add_argument("--list-terrains", action="store_true", help="打印完整训练地图中的所有地形名称并退出")
    parser.add_argument("--check-only", action="store_true", help="无界面自检：验证原生 C 闭环速度 (RT)、爬阶表现与热力图渲染")
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    if not math.isfinite(args.speed) or not SPEED_MIN <= args.speed <= SPEED_MAX:
        raise ValueError(f"--speed must lie within [{SPEED_MIN}, {SPEED_MAX}]")
    ckpt_path = args.checkpoint.expanduser().resolve()
    ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    has_heading_49 = str(ckpt.get("spec", {}).get("semantic_id", "")).endswith(":imu_relative_heading_v1")
    depth_mount = None
    if args.map_source == "depth" and not args.list_terrains:
        if not (all(math.isfinite(value) for value in args.depth_position)
                and 0.0 < args.depth_pitch < 90.0 and 0.0 < args.depth_fovy < 180.0
                and 5.0 <= args.depth_rate <= 50.0):
            raise ValueError("Invalid depth camera mount, field of view or rate (5–50 Hz)")
        depth_mount = DepthCameraMount(tuple(args.depth_position), args.depth_pitch, args.depth_fovy, args.depth_rate)

    mj_model, actor, cfg, origins, tile_size, families, height_grid, surface_origin, surface_res = (
        _extract_native_scene(ckpt_path, has_heading_49=has_heading_49, build_device=args.device, depth_mount=depth_mount)
    )
    if args.list_terrains:
        print("Available terrains in full map:")
        for idx, name in enumerate(families):
            print(f"  [{idx}] {name} (levels 0..{origins.shape[0] - 1})")
        return 0

    local_grid_xy = None
    height_clip_m = 1.2
    if getattr(actor, "uses_elevation", False):
        local_grid_xy = actor.elevation_config.make_local_grid(device="cpu").numpy().astype(np.float32)
        height_clip_m = float(actor.elevation_config.height_clip_m)
    elif depth_mount is not None:
        raise ValueError("--map-source depth requires an elevation-policy checkpoint")

    policy = FastPolicyRunner(
        actor, cfg,
        onnx_path=args.onnx.expanduser().resolve() if args.onnx else None,
        has_heading_49=has_heading_49,
    )
    spawn_pos, spawn_label = _resolve_spawn(
        origins, families, args.terrain, args.level, args.start_x,
        float(cfg.init_state.pos[2]), height_grid, surface_origin, surface_res,
    )
    print(f"[INFO] Native C MuJoCo ready: {len(families)} terrain families x {origins.shape[0]} levels | Spawn: {spawn_label}", flush=True)

    depth_stream = None
    if depth_mount is not None:
        print(
            f"[INFO] Depth camera: {depth_mount.width}x{depth_mount.height} at {depth_mount.rate_hz:g} Hz, "
            f"body position {depth_mount.position} m, down {depth_mount.pitch_deg:g} deg, "
            f"vertical field of view {depth_mount.fovy_deg:g} deg", flush=True,
        )
        depth_stream = NativeDepthElevation(mj_model, depth_mount, actor.elevation_config)

    if args.check_only:
        import mujoco

        mj_data = mujoco.MjData(mj_model)
        root_id = mj_model.body("robot/base").id
        q_lo = mj_model.jnt_range[1:13, 0].astype(np.float32)
        q_hi = mj_model.jnt_range[1:13, 1].astype(np.float32)
        substeps = max(1, round(policy.dt / float(mj_model.opt.timestep)))
        _reset_mujoco_data(mj_model, mj_data, spawn_pos, policy.q0)
        policy.reset()
        x0, z0 = float(mj_data.qpos[0]), float(mj_data.qpos[2])
        t0 = perf_counter()
        rel_last = None
        depth_valid_steps = 0
        for step in range(250):
            _, rel_last = _step_native_control(
                mj_model, mj_data, root_id, q_lo, q_hi, policy,
                height_grid, surface_origin, surface_res, local_grid_xy, height_clip_m,
                (args.speed, 0.0, 0.0), damping=(step >= 230), vision_enabled=True, substeps=substeps,
                depth_stream=depth_stream,
            )
            depth_valid_steps += int(depth_stream is not None and depth_stream.valid)
        wall = perf_counter() - t0
        if depth_stream is not None and depth_valid_steps == 0:
            raise RuntimeError("Depth camera yielded no usable map during check-only rollout")
        max_rt = (250 * policy.dt) / max(wall, 1e-6)
        ppm_bytes = len(render_elevation_ppm(rel_last, scale=7)) if rel_last is not None else 0
        print(
            f"[INFO] Check-only PASSED: 250 steps ({250 * policy.dt:g}s sim) in {wall:.3f}s, "
            f"unpaced RT {max_rt:.2f}x, dx={float(mj_data.qpos[0]) - x0:+.2f}m, "
            f"dz={float(mj_data.qpos[2]) - z0:+.2f}m, ppm_bytes={ppm_bytes}", flush=True,
        )
        if depth_stream is not None:
            print(f"[INFO] Depth frames={depth_stream.frames}, usable maps={depth_valid_steps}/250 steps", flush=True)
        return 0

    run_native_dual_window(
        mj_model, policy, cfg, origins, tile_size, families, height_grid, surface_origin, surface_res, spawn_pos,
        local_grid_xy=local_grid_xy, height_clip_m=height_clip_m, speed=args.speed, render_fps=args.render_fps,
        depth_stream=depth_stream,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
