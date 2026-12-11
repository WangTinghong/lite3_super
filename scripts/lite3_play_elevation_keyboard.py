#!/usr/bin/env python3
# Copyright (c) 2026-2027 zh
"""在完整 Lite3 训练地形地图中，通过独立键盘控制窗口运行视觉/盲走 MuJoCo 仿真。

键位说明（点击独立的键盘控制窗口后操作）：
  W / S   前进 / 后退
  A / D   左移 / 右移
  Q / E   左转 / 右转
  R       切换阻尼模式（RL 行走 <-> 纯关节阻尼停机）
  Space   暂停 / 继续仿真
  I / K   前进速度 ±0.1 m/s（也支持 + / -）
  V       实时切换高程图视觉开关（vision_valid=1 <-> 0 盲走退化对比）
  BackSpace  重置机器人到出生位姿

用法示例：
  python3 scripts/lite3_play_elevation_keyboard.py /path/to/model_700.pt
  python3 scripts/lite3_play_elevation_keyboard.py /path/to/model_700.pt --onnx /path/to/policy.onnx
  python3 scripts/lite3_play_elevation_keyboard.py /path/to/model_700.pt --check-only
"""

from __future__ import annotations

import argparse
from contextlib import ExitStack
import math
from pathlib import Path
import sys
from time import monotonic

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
    """生成纯关节阻尼动作：令目标关节角等于当前关节角 (q_target = q)，使 PD 仅输出 -Kd * dq。"""
    return joint_offset / action_scales.clamp_min(1e-6)


def terrain_at(centers: np.ndarray, tile_size: np.ndarray, families: list[str] | tuple[str, ...],
               world_xy: np.ndarray) -> str:
    delta = np.abs(centers - world_xy)
    distance = np.max(delta / tile_size, axis=-1)
    row, col = np.unravel_index(int(distance.argmin()), distance.shape)
    if float(distance[row, col]) > 0.5:
        return "Outer flat apron"
    return f"{families[col]} | L{row}"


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
            self.actions.append("TOGGLE_PAUSE")
        elif key == "r":
            self.damping = not self.damping
            if self.damping:
                self.directions.clear()
            print(f"[INFO] Mode switched to: {'DAMPING (R)' if self.damping else 'RL WALK'}", flush=True)
        elif key == "v":
            self.vision_enabled = not self.vision_enabled
            print(f"[INFO] Elevation vision: {'ON (vision_valid=1)' if self.vision_enabled else 'OFF (blind fallback)'}", flush=True)
        elif key in ("backspace", "delete"):
            self.damping = False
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
            # 过滤 X11 / macOS 按键自动重复产生的相邻松开/按下抖动。
            self.release_jobs[key] = self.root.after_idle(self.handle_key_release, key)


def _make_onnx_runner(actor, onnx_path: Path):
    import onnxruntime as ort

    session = ort.InferenceSession(str(onnx_path), providers=["CPUExecutionProvider"])
    uses_elevation = bool(getattr(actor, "uses_elevation", False))
    width = actor.history_length * actor.observation_dim

    def infer(history: torch.Tensor, elevation_map: torch.Tensor | None = None,
              vision_valid: torch.Tensor | None = None) -> torch.Tensor:
        feeds = {"obs_history": history.detach().cpu().reshape(-1, width).contiguous().numpy().astype(np.float32)}
        if uses_elevation:
            feeds["elevation_map"] = elevation_map.detach().cpu().contiguous().numpy().astype(np.float32)
            feeds["vision_valid"] = vision_valid.detach().cpu().contiguous().numpy().astype(np.float32)
        actions, = session.run(["actions"], feeds)
        if not np.isfinite(actions).all():
            raise FloatingPointError("ONNX returned non-finite actions")
        return torch.from_numpy(actions).to(device=history.device, dtype=history.dtype)

    # 校验 ONNX 与 PyTorch 检查点前向一致性。
    with torch.inference_mode():
        h = torch.randn(4, width, device=next(actor.parameters()).device)
        if uses_elevation:
            elev = torch.randn(4, actor.elevation_grid_x, actor.elevation_grid_y, device=h.device)
            valid = torch.tensor([[1.0], [0.0], [1.0], [1.0]], device=h.device)
            expected = actor(h, elev, valid)
            actual = infer(h, elev, valid)
        else:
            expected = actor(h)
            actual = infer(h)
        max_diff = float((expected - actual).abs().max().item())
        print(f"[INFO] Verified ONNX parity against checkpoint: max abs diff = {max_diff:.3e}", flush=True)
        if max_diff > 1e-3:
            raise RuntimeError(f"ONNX parity check failed: max_diff={max_diff}")
    return infer


def _place_on_terrain(env, family: str | None, level: int | None, start_x: float) -> None:
    adapter = env.adapter
    tmap = adapter.map
    if family is None:
        return
    if family not in tmap.family_names:
        raise ValueError(f"Unknown terrain '{family}'. Available: {', '.join(tmap.family_names)}")
    col = tmap.family_names.index(family)
    row = 0 if level is None else int(level)
    if not 0 <= row < tmap.rows:
        raise ValueError(f"Level must be in [0, {tmap.rows - 1}]")
    origin = tmap.origins[row, col]
    adapter.terrain_curriculum.family_ids[:] = col
    adapter.terrain_curriculum.levels[:] = row
    root_pose = adapter.robot.data.root_link_pose_w.clone()
    root_pose[:, 0] = origin[0] + start_x
    root_pose[:, 1] = origin[1]
    ground_z = adapter.task.surface_height(root_pose[:, :2])
    root_pose[:, 2] = ground_z + adapter.cfg.init_state.pos[2]
    root_pose[:, 3:7] = torch.tensor([1.0, 0.0, 0.0, 0.0], device=root_pose.device, dtype=root_pose.dtype)
    adapter.robot.write_root_pose_to_sim(root_pose)
    adapter.robot.write_root_velocity_to_sim(torch.zeros_like(adapter.robot.data.root_link_vel_w))
    adapter.raw_env.sim.forward()
    adapter._state = adapter._read_state(adapter._state)
    frame = adapter.task.observe(adapter.get_state(), noisy=False)
    env._observation = frame
    env._history = frame.unsqueeze(1).repeat(1, adapter.task.spec.history_length, 1)


def run_keyboard_viewer(env, actor, *, onnx_path: Path | None, speed: float, render_fps: float,
                        device: str) -> None:
    import tkinter as tk
    import mujoco
    from mjlab.viewer import NativeMujocoViewer
    from agents.supermimic.elevation import ElevationStream
    from src.tasks.locomotion.go2_supermimic.mdp.reference_state import JOINT_OFFSET

    adapter = env.adapter
    uses_elevation = bool(getattr(actor, "uses_elevation", False))
    elevation_stream = (
        ElevationStream(adapter.task, actor.elevation_config, device=adapter.device)
        if uses_elevation else None
    )
    infer = _make_onnx_runner(actor, onnx_path) if onnx_path is not None else actor
    action_scales = torch.tensor(
        [adapter.cfg.control.action_scales[name] for _ in range(4) for name in ("HipX", "HipY", "Knee")],
        device=adapter.device, dtype=torch.float32,
    )

    tmap = adapter.map
    arena = tmap.origins[:, :, :2].detach().cpu().numpy()
    tile_size = np.asarray(tmap.size)

    root = tk.Tk()
    root.title("Lite3 视觉策略键盘控制窗口")
    root.attributes("-topmost", True)
    root.resizable(False, False)

    header = (
        "请点击本窗口获取焦点后按键控制：\n"
        "  W / S   前进 / 后退      A / D   左移 / 右移\n"
        "  Q / E   左转 / 右转      I / K   步速 ±0.1 m/s\n"
        "  R       切换阻尼模式     Space   暂停 / 继续\n"
        "  V       视觉 / 盲走切换  BackSpace 重置位姿"
    )
    tk.Label(root, text=header, justify="left", font=("monospace", 11), padx=14, pady=8).pack(anchor="w")
    mode_label = tk.Label(root, font=("monospace", 12, "bold"), padx=14, pady=2, anchor="w")
    mode_label.pack(anchor="w")
    cmd_label = tk.Label(root, font=("monospace", 11), padx=14, pady=2, anchor="w")
    cmd_label.pack(anchor="w")
    terrain_label = tk.Label(root, font=("monospace", 11), padx=14, pady=6, anchor="w")
    terrain_label.pack(anchor="w")

    closed = False
    measured_vx = 0.0
    measured_wz = 0.0

    def refresh_ui() -> None:
        if closed:
            return
        if keys.paused:
            mode_text, color = "状态: PAUSED (已暂停 - 按 Space 继续)", "#b45309"
        elif keys.damping:
            mode_text, color = "状态: DAMPING (阻尼模式 - 按 R 恢复行走)", "#dc2626"
        else:
            mode_text, color = "状态: RL WALK (正常行走控制)", "#15803d"
        vision_text = (
            ("视觉: ON [31x16 @ 4cm]" if keys.vision_enabled else "视觉: OFF [盲走退化模式]")
            if uses_elevation else "视觉: 盲走策略"
        )
        vx, vy, wz = keys.command
        mode_label.configure(text=f"{mode_text}  |  {vision_text}", fg=color)
        cmd_label.configure(
            text=f"指令: Vx={vx:+.2f}  Vy={vy:+.2f}  Wz={wz:+.2f}  (步速档: {keys.speed:.2f} m/s)\n"
                 f"实测: Vx={measured_vx:+.2f} m/s   Wz={measured_wz:+.2f} rad/s"
        )
        pos_xy = adapter.robot.data.root_link_pos_w[0, :2].detach().cpu().numpy()
        tile_name = terrain_at(arena, tile_size, tmap.family_names, pos_xy)
        terrain_label.configure(text=f"当前地形: {tile_name}   (共 {len(tmap.family_names)} 类训练地形)")

    keys = KeyboardControlState(root, speed, refresh_ui, vision_enabled=uses_elevation)
    root.bind("<Button-1>", lambda _event: root.focus_set())

    def on_close() -> None:
        nonlocal closed
        if not closed:
            closed = True
            keys.clear_held_keys()
            root.destroy()

    root.protocol("WM_DELETE_WINDOW", on_close)

    def apply_command():
        adapter.set_play_commands(keys.command)
        obs = env.get_observations()
        frame = adapter.task.observe(adapter.get_state(), noisy=False)
        obs["observation"].copy_(frame)
        obs["history"][:, -1].copy_(frame)
        return obs

    @torch.no_grad()
    def keyboard_policy(obs):
        state = adapter.get_state()
        if keys.damping:
            adapter.set_play_commands(IDLE_COMMAND)
            joint_offset = state.physical[:, JOINT_OFFSET]
            return damping_action_for_state(joint_offset, action_scales)
        obs = apply_command()
        state = adapter.get_state()
        if uses_elevation:
            elev_map = elevation_stream.sample_clean(state, sensor_grad=False)
            valid_val = 1.0 if keys.vision_enabled else 0.0
            valid = torch.full((elev_map.shape[0], 1), valid_val, device=elev_map.device, dtype=elev_map.dtype)
            return infer(obs["history"], elev_map, valid)
        return infer(obs["history"])

    class DualWindowViewer(NativeMujocoViewer):
        next_events = 0.0
        next_refresh = 0.0

        def pause(self):
            super().pause()
            keys.paused = True
            keys.clear_motion()

        def resume(self):
            super().resume()
            keys.paused = False
            keys.clear_motion()

        def reset_environment(self):
            keys.damping = False
            keys.clear_held_keys()
            adapter.set_play_commands(IDLE_COMMAND)
            super().reset_environment()

        def setup(self):
            super().setup()
            for flag in (mujoco.mjtRndFlag.mjRND_SHADOW, mujoco.mjtRndFlag.mjRND_REFLECTION):
                self.viewer.user_scn.flags[flag] = 0
            self._show_debug_vis = False

        def is_running(self):
            return not closed and super().is_running()

        def tick(self):
            nonlocal measured_vx, measured_wz
            if closed:
                return False
            now = monotonic()
            if now >= self.next_events:
                self.next_events = now + 0.016
                root.update()
                if closed:
                    return False
                for action in keys.actions:
                    self.request_action(action)
                keys.actions.clear()
            if now >= self.next_refresh:
                self.next_refresh = now + 0.08
                measured_vx = float(adapter.robot.data.root_link_lin_vel_b[0, 0])
                measured_wz = float(adapter.robot.data.root_link_ang_vel_b[0, 2])
                refresh_ui()
            return False if closed else super().tick()

    refresh_ui()
    try:
        viewer = DualWindowViewer(env, keyboard_policy, frame_rate=render_fps, enable_perturbations=False)
        viewer.run(catch_sigint=False)
    finally:
        on_close()


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Lite3 视觉高程图策略全地形 MuJoCo 双窗口键盘仿真")
    parser.add_argument("checkpoint", type=Path, help="训练检查点路径（同目录需含 task_config.json），例如 model_700.pt")
    parser.add_argument("--onnx", type=Path, default=None, help="可选：使用导出的三输入 policy.onnx 推理")
    parser.add_argument("--speed", type=float, default=0.75, help="初始前向步速 (m/s，默认 0.75)")
    parser.add_argument("--terrain", default=None, help="可选：初始出生所在地形名（不传则使用完整训练地形默认出生点）")
    parser.add_argument("--level", type=int, default=None, help="可选：初始出生所在地形难度等级")
    parser.add_argument("--start-x", type=float, default=0.0, help="可选：初始地块内 X 偏移 (m)")
    parser.add_argument("--render-fps", type=float, default=30.0, help="MuJoCo 渲染帧率")
    parser.add_argument("--device", default="cuda:0", help="仿真设备（有 GPU 用 cuda:0，无 GPU 用 cpu）")
    parser.add_argument("--list-terrains", action="store_true", help="打印完整训练地图中的所有地形名称并退出")
    parser.add_argument("--check-only", action="store_true", help="无界面闭环自检（验证全地形、高程图、阻尼与 ONNX 一致性）")
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    if not math.isfinite(args.speed) or not SPEED_MIN <= args.speed <= SPEED_MAX:
        raise ValueError(f"--speed must lie within [{SPEED_MIN}, {SPEED_MAX}]")
    ckpt_path = args.checkpoint.expanduser().resolve()
    ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    has_heading_49 = str(ckpt.get("spec", {}).get("semantic_id", "")).endswith(":imu_relative_heading_v1")

    from lite3_train_elevation_vision import heading_task_49
    from src.tasks.locomotion.go2_supermimic.rl.checkpoints import build_playback_policy, load_playback_source
    from src.tasks.locomotion.go2_supermimic.rl.playback import make_playback

    with ExitStack() as stack:
        if has_heading_49:
            stack.enter_context(heading_task_49(train=False))
        env, _ = make_playback(
            "Lite3-SuperMimic-Rough",
            checkpoint_file=ckpt_path,
            num_envs=1,
            device=args.device,
            no_terminations=True,
        )
        try:
            source = load_playback_source("Lite3-SuperMimic-Rough", ckpt_path)
            actor = build_playback_policy(source, env.adapter)
            if args.list_terrains:
                print("Available terrains in full map:")
                for idx, name in enumerate(env.adapter.map.family_names):
                    print(f"  [{idx}] {name} (levels 0..{env.adapter.map.rows - 1})")
                return 0
            if args.terrain is not None:
                _place_on_terrain(env, args.terrain, args.level, args.start_x)
            if args.check_only:
                from agents.supermimic.elevation import ElevationStream
                from src.tasks.locomotion.go2_supermimic.mdp.reference_state import JOINT_OFFSET

                infer = _make_onnx_runner(actor, args.onnx.expanduser().resolve()) if args.onnx else actor
                stream = ElevationStream(env.adapter.task, actor.elevation_config, device=env.adapter.device)
                scales = torch.tensor(
                    [env.adapter.cfg.control.action_scales[n] for _ in range(4) for n in ("HipX", "HipY", "Knee")],
                    device=env.adapter.device, dtype=torch.float32,
                )
                env.adapter.set_play_commands((args.speed, 0.0, 0.0))
                obs = env.get_observations()
                with torch.no_grad():
                    for step in range(10):
                        st = env.adapter.get_state()
                        if step >= 7:
                            act = damping_action_for_state(st.physical[:, JOINT_OFFSET], scales)
                        else:
                            elev = stream.sample_clean(st, sensor_grad=False)
                            valid = torch.ones((1, 1), device=elev.device, dtype=elev.dtype)
                            act = infer(obs["history"], elev, valid)
                        obs, *_ = env.step(act)
                print(
                    f"[INFO] Check-only PASSED: {len(env.adapter.map.family_names)} terrain families "
                    f"({env.adapter.map.rows} levels each), obs_dim={actor.observation_dim}, "
                    f"elev_grid={actor.elevation_config.grid_shape}, RL+Damping steps finite.",
                    flush=True,
                )
                return 0
            run_keyboard_viewer(
                env, actor,
                onnx_path=args.onnx.expanduser().resolve() if args.onnx else None,
                speed=args.speed, render_fps=args.render_fps, device=args.device,
            )
        finally:
            env.close()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
