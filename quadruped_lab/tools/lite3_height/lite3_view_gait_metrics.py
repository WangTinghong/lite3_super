# Copyright (c) 2026-2027 zh
"""键盘控制与实时步态测量。
用法：PYTHONPATH=. .venv/bin/python tools/lite3_height/lite3_view_gait_metrics.py --keyboard
"""
import argparse
import json
import math
from pathlib import Path
import time
from unittest.mock import patch
import numpy as np
import torch
from lite3_heading_recovery import heading_task
from lite3_touchdown_quality import MIN_SWING_S, SubstepRecorder
from lite3_walk_onnx import KeyboardInput


class LiveGaitMetrics:
    def __init__(self, adapter, recorder):
        self.adapter = adapter
        self.recorder = recorder
        self.data = adapter.robot.data
        self.front_sites = recorder.feet[:2]
        self.front_channels = recorder.force_order[:2]
        self.reset()

    def reset(self):
        z = self.data.heading_w[0]
        self.forward = torch.stack((z.cos(), z.sin()))
        self.was_contact = np.zeros(2, dtype=bool)
        self.air_frames = np.zeros(2, dtype=int)
        self.touchdown_x = np.zeros(2)
        self.touchdown_frame = np.full(2, -1, dtype=int)
        self.step = np.full(2, math.nan)
        self.stride = np.full(2, math.nan)
        self.min_air_frames = math.ceil(MIN_SWING_S / self.recorder.dt)
        self.samples = []
        self.frame = 0

    def update(self):
        found = self.recorder.read_contact().found[0, self.front_channels]
        positions = self.data.site_pos_w[0, self.front_sites, :2]
        self.samples.append(torch.cat((found, positions @ self.forward)))

    def _process_sample(self, sample):
        found = sample[:2] > 0
        x = sample[2:]
        landed = found & ~self.was_contact & (self.air_frames >= self.min_air_frames)
        other_frame = self.touchdown_frame[::-1]
        has_stride = (self.touchdown_frame >= 0) & landed
        has_step = (other_frame >= 0) & (other_frame > self.touchdown_frame) & landed
        self.stride[has_stride] = (x - self.touchdown_x)[has_stride]
        self.step[has_step] = (x - self.touchdown_x[::-1])[has_step]
        self.touchdown_x[landed] = x[landed]
        self.touchdown_frame[landed] = self.frame
        self.air_frames = np.where(found, 0, self.air_frames + 1)
        self.was_contact = found
        self.frame += 1

    def values_cm(self):
        if self.samples:
            for sample in torch.stack(self.samples).cpu().numpy():
                self._process_sample(sample)
            self.samples.clear()
        com = self.data.data.subtree_com[:, self.data.indexing.root_body_id, :]
        ground = self.adapter.task.surface_height(com[:, :2])
        height = float((com[:, 2] - ground)[0])
        return (100. * np.concatenate(([height], self.step, self.stride))).tolist()

    def attitude_deg(self):
        gx, gy, gz = self.data.projected_gravity_b[0].unbind()
        roll = (-gy).atan2(-gz)
        pitch = gx.atan2(torch.stack((gy, gz)).norm())
        return torch.stack((roll, pitch)).rad2deg().tolist()


def update_viewer_command(env, command):
    adapter = env.adapter
    adapter.set_play_commands(command)
    frame = adapter.task.observe(adapter.get_state(), noisy=False)
    obs = env.get_observations()
    obs["observation"].copy_(frame)
    obs["history"][:, -1].copy_(frame)
    return obs


def show_viewer(env, policy, metrics, label, *, render_fps, benchmark_steps, keyboard, speed):
    import tkinter as tk
    import mujoco
    from mjlab.viewer import NativeMujocoViewer

    root = tk.Tk()
    root.title("Lite3 live gait metrics")
    root.attributes("-topmost", True)
    tk.Label(root, text=label, padx=12, pady=5).pack(anchor="w")
    keys = KeyboardInput(root, speed, lambda: None) if keyboard else None
    command = (0., 0., 0.) if keys else (speed, 0., 0.)
    if keys:
        tk.Label(root, text="Click here, then hold W/S, A/D or Q/E. Release to stop.\n"
                             "I/K speed ±0.1 m/s   Space pause   R reset",
                 justify="left", padx=12, pady=4).pack(anchor="w")
        root.bind("<Button-1>", lambda _event: root.focus_set())
    readout = tk.Label(root, justify="left", font=("monospace", 12), padx=12, pady=8, width=42)
    readout.pack(anchor="w")
    closed = False

    def close():
        nonlocal closed
        if not closed:
            closed = True
            if keys:
                keys.stop()
            root.destroy()

    root.protocol("WM_DELETE_WINDOW", close)

    def fmt(value):
        return f"{value:.1f} cm" if math.isfinite(value) else "--"

    class Viewer(NativeMujocoViewer):
        next_overlay = 0.
        next_refresh = 0.
        next_events = 0.
        benchmark_start = None

        def keyboard_policy(self, obs):
            nonlocal command
            requested = keys.command
            if requested != command:
                command = requested
                obs = update_viewer_command(env, command)
            return policy(obs)

        def pause(self):
            super().pause()
            if keys:
                keys.paused = True
                keys.clear_motion()

        def resume(self):
            super().resume()
            if keys:
                keys.paused = False
                keys.clear_motion()

        def reset_environment(self):
            nonlocal command
            if keys:
                keys.stop()
                command = keys.command
                update_viewer_command(env, command)
            super().reset_environment()

        def setup(self):
            super().setup()
            for flag in (mujoco.mjtRndFlag.mjRND_SHADOW, mujoco.mjtRndFlag.mjRND_REFLECTION):
                self.viewer.user_scn.flags[flag] = 0
            self._show_debug_vis = False

        def is_running(self):
            return not closed and super().is_running()

        def _set_status_overlay(self, viewer):
            now = time.monotonic()
            if now >= self.next_overlay:
                self.next_overlay = now + .25
                super()._set_status_overlay(viewer)

        def tick(self):
            if closed:
                return False
            now = time.monotonic()
            if now >= self.next_events:
                self.next_events = now + .016
                root.update()
                if closed:
                    return False
                if keys:
                    for action in keys.actions:
                        self.request_action(action)
                    keys.actions.clear()
            if self.benchmark_start is None and self._step_count >= 60:
                self.benchmark_start = (now, self._step_count)
            if now >= self.next_refresh:
                self.next_refresh = now + .08
                height, step_l, step_r, stride_l, stride_r = metrics.values_cm()
                roll, pitch = metrics.attitude_deg()
                actual_vx = float(env.adapter.robot.data.root_link_lin_vel_b[0, 0])
                actual_rt = self.get_status().actual_realtime
                target_speed = keys.speed if keys else speed
                readout.configure(text=f"CoM above ground  {height:.2f} cm\n"
                                       f"Step    FL {fmt(step_l)}   FR {fmt(step_r)}\n"
                                       f"Stride  FL {fmt(stride_l)}   FR {fmt(stride_r)}\n"
                                       f"Roll {roll:+.2f} deg   Pitch {pitch:+.2f} deg\n"
                                       f"Vx cmd {command[0]:+.2f}   actual {actual_vx:+.2f} m/s\n"
                                       f"W speed {target_speed:.2f} m/s   Actual RT {actual_rt:.2f}x")
            return False if closed else super().tick()

    try:
        viewer = Viewer(env, policy, frame_rate=render_fps, enable_perturbations=False)
        if keys:
            viewer.policy = viewer.keyboard_policy
        viewer.run(num_steps=benchmark_steps, catch_sigint=False)
        if benchmark_steps:
            if viewer.benchmark_start is None or viewer._step_count < benchmark_steps or viewer._last_error:
                raise RuntimeError("The timed GUI playback did not complete")
            start, step = viewer.benchmark_start
            elapsed = time.monotonic() - start
            count = viewer._step_count - step
            factor = count * env.unwrapped.step_dt / elapsed
            print(f"GUI benchmark: {render_fps:g} FPS target, "
                  f"{count / elapsed:.1f} control steps/s, {factor:.3f}x Actual RT", flush=True)
    finally:
        close()


def replay(exp, checkpoint, *, label, speed, seed, check_only, render_fps, benchmark_steps, keyboard):
    with heading_task(keep_heading_at_stop=True), torch.no_grad():
        env, policy = exp.evaluation_env(checkpoint, trained_map=True, num_envs=1, contacts=False)
        try:
            adapter = env.adapter
            recorder = SubstepRecorder(adapter)
            metrics = LiveGaitMetrics(adapter, recorder)
            original_reset, original_step = env.reset, env.step
            zero_reward = {"track_linear_velocity": torch.zeros(1, device=adapter.device)}

            def unused_rewards(*_args, **_kwargs):
                return zero_reward

            def skip_reward_plot(*_args, **_kwargs):
                return None

            def reset(*args, **kwargs):
                obs = original_reset(*args, **kwargs)
                metrics.reset()
                return obs

            def update_scene(dt):
                recorder.update(dt)
                metrics.update()

            def step(actions):
                result = original_step(actions)
                if (result[2] | result[3]).any():
                    metrics.reset()
                return result

            with patch.object(adapter.cfg.env, "seed", seed), patch.object(env, "reset", reset), \
                    patch.object(env, "step", step), patch.object(recorder.scene, "update", update_scene), \
                    patch.object(adapter.task, "reward_terms", unused_rewards), \
                    patch.object(env.reward_manager, "update", skip_reward_plot):
                initial_vx = 0. if keyboard and not check_only else speed
                obs = exp.eval_stairs.reset_on(env, "flat", 0., level=0, vx=initial_vx, steering="off")
                header = f"{label} | {adapter.task.cfg.reward.gait.period:.2f} s | Vx={speed:g} m/s"
                print(header, flush=True)
                if check_only:
                    warmup = round(.8 / adapter.step_dt)
                    steps = round(4. / adapter.step_dt)
                    for i in range(steps):
                        if i == warmup:
                            metrics.values_cm()
                            start = time.monotonic()
                        obs, _, _, _, _ = env.step(policy(obs))
                        if i % 4 == 0:
                            metrics.values_cm()
                    values = metrics.values_cm()
                    angles = metrics.attitude_deg()
                    elapsed = time.monotonic() - start
                    if (not all(math.isfinite(x) and 0. < x < 100. for x in values)
                            or not all(math.isfinite(x) for x in angles)):
                        raise RuntimeError(f"Missing or invalid gait measurements: {values}")
                    print("Measured [CoM, FL step, FR step, FL stride, FR stride] cm:", values, flush=True)
                    print("Measured [Roll, Pitch] deg:", angles, flush=True)
                    print(f"Physics benchmark: {(steps-warmup) * adapter.step_dt / elapsed:.3f}x", flush=True)
                else:
                    show_viewer(env, policy, metrics, header, render_fps=render_fps, benchmark_steps=benchmark_steps,
                                keyboard=keyboard, speed=speed)
        finally:
            env.close()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("report", type=Path, nargs="?", default=Path(__file__).with_name("playback.json"))
    parser.add_argument("--mode", default="C_600", help="compare or the name of one checkpoint in the report")
    parser.add_argument("--vx", type=float, choices=(.7, 1.), default=1.)
    parser.add_argument("--seed", type=int, default=61)
    parser.add_argument("--check-only", action="store_true")
    parser.add_argument("--keyboard", action="store_true")
    parser.add_argument("--render-fps", type=float, default=20., help="Render refresh target; control steps stay at 50 Hz")
    parser.add_argument("--benchmark-steps", type=int, help=argparse.SUPPRESS)
    args = parser.parse_args()
    if not 8. <= args.render_fps <= 60.:
        parser.error("--render-fps must be between 8 and 60")
    if args.benchmark_steps is not None and args.benchmark_steps <= 60:
        parser.error("--benchmark-steps must exceed the 60-step warmup")
    checkpoints = json.loads(args.report.read_text())["checkpoints"]
    comparison = ("A_600", "C_600")
    arms = comparison if args.mode == "compare" else (args.mode,)
    if any(arm not in checkpoints for arm in arms):
        parser.error(f"Available checkpoints: {', '.join(checkpoints)}")

    import experiment as exp

    for arm in arms:
        replay(exp, (args.report.resolve().parent / checkpoints[arm]).resolve(strict=True), label=arm, speed=args.vx, seed=args.seed,
               check_only=args.check_only, render_fps=args.render_fps, benchmark_steps=args.benchmark_steps,
               keyboard=args.keyboard)


if __name__ == "__main__":
    main()
