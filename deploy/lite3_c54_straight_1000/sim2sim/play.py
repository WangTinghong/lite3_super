"""用训练方 Lite3 MJCF 在 MuJoCo 中运行 ONNX 策略。"""
import argparse
from contextlib import nullcontext
import json
import math
from pathlib import Path
from time import monotonic, sleep

import mujoco
import numpy as np
import onnxruntime as ort

PACKAGE = Path(__file__).resolve().parents[1]


class Policy:
    def __init__(self, model_path, meta):
        opts = ort.SessionOptions()
        opts.intra_op_num_threads = 1
        self.session = ort.InferenceSession(str(model_path), opts, providers=["CPUExecutionProvider"])
        self.q0 = np.asarray(meta["default_joint_positions"], dtype=np.float32)
        self.dt = meta["control_dt_seconds"]
        self.period_ticks = meta["gait_phase"]["ticks"]
        self.heading_threshold = meta["heading_reference"]["forward_minimum_mps"]
        self.history = np.empty((5, 49), np.float32)
        self.action = np.zeros(12, np.float32)
        self.tick = 0
        self.yaw_error = self.yaw_rate = 0.
        self.heading_active = False

    def step(self, gravity, omega, q, dq, command):
        active = np.max(np.abs(command)) < .001 or (
            command[0] >= self.heading_threshold and np.max(np.abs(command[1:])) < .001)
        rate = -float(gravity @ omega)
        if self.heading_active and active:
            self.yaw_error = math.remainder(self.yaw_error - .5*self.dt*(self.yaw_rate+rate), math.tau)
        else:
            self.yaw_error = 0.
        self.heading_active, self.yaw_rate = active, rate
        phase = math.tau*(self.tick % self.period_ticks)/self.period_ticks
        moving = np.linalg.norm(command[:2]) + abs(command[2]) > .1
        frame = np.r_[omega, gravity, q-self.q0, dq, self.action, command,
                      [math.sin(phase), math.cos(phase)] if moving else [0., 0.],
                      math.sin(self.yaw_error), math.cos(self.yaw_error)-1].astype(np.float32)
        if self.tick:
            self.history[:-1] = self.history[1:]
            self.history[-1] = frame
        else:
            self.history[:] = frame
        self.action = self.session.run(["actions"], {"obs_history": self.history.reshape(1, 245)})[0][0]
        if self.action.shape != (12,) or not np.isfinite(self.action).all():
            raise RuntimeError("Invalid policy output")
        self.tick += 1
        return self.action


def model_for(meta, cfg, step_height):
    spec = mujoco.MjSpec.from_file(str(Path(__file__).with_name("assets") / "lite3.xml"))
    spec.option.timestep = cfg["sim"]["timestep"]
    spec.worldbody.add_geom(name="floor", type=mujoco.mjtGeom.mjGEOM_PLANE, size=[30, 30, .1],
                            contype=1, conaffinity=1, friction=[1., .005, .0005], material="checker_mat")
    if step_height:
        for index in range(6):
            height = (index+1)*step_height
            spec.worldbody.add_geom(name=f"tread_{index}", type=mujoco.mjtGeom.mjGEOM_BOX,
                                    pos=[1.+.25*index, 0, height/2], size=[.125, 1.25, height/2],
                                    contype=1, conaffinity=1, friction=[1., .005, .0005])
        height = 6*step_height
        spec.worldbody.add_geom(name="landing", type=mujoco.mjtGeom.mjGEOM_BOX,
                                pos=[3.875, 0, height/2], size=[1.5, 1.25, height/2],
                                contype=1, conaffinity=1, friction=[1., .005, .0005])
    for geom in spec.geoms:
        if geom.name.endswith("_collision"):
            geom.contype, geom.conaffinity = 1, 1
            geom.solref = [.01, 1.]
            geom.condim = 6 if geom.name.endswith("_FOOT_collision") else 1
            if geom.condim == 6:
                geom.priority = 1
                geom.friction = [1., .005, .0005]
            if geom.name.endswith("_SHANK_collision"):
                geom.size[0] = cfg["experiment"]["lite3_shank_collision_radius_m"]
    for joint in spec.joints:
        if joint.name in meta["joint_names"]:
            joint.armature = .01
    return spec.compile()


def simulate(args):
    meta = json.loads((PACKAGE / "policy_1000.json").read_text())
    cfg = json.loads((PACKAGE / "task_config.json").read_text())["config"]
    policy = Policy(args.model, meta)
    model = model_for(meta, cfg, args.step_cm*.01)
    data = mujoco.MjData(model)
    joints = [model.joint(name) for name in meta["joint_names"]]
    qp = np.array([int(j.qposadr[0]) for j in joints])
    qv = np.array([int(j.dofadr[0]) for j in joints])
    lo, hi = np.stack([j.range for j in joints]).T
    root = model.body("base").id
    scale = np.asarray(meta["action_scales"])
    kp, kd = np.asarray(meta["stiffness"]), np.asarray(meta["damping"])
    substeps = round(policy.dt/model.opt.timestep)
    if len(set(qv)) != 12 or not math.isclose(substeps*model.opt.timestep, policy.dt):
        raise ValueError("Joint mapping or control step mismatch")
    data.qpos[qp] = policy.q0
    data.qpos[2] = cfg["init_state"]["pos"][2]
    mujoco.mj_forward(model, data)

    # 仿真窗口用按键切换指令。默认站立，W 开始或暂停前进，X 立即清零。
    speed, walking = args.speed, args.headless
    def keypress(code):
        nonlocal speed, walking
        if not 0 <= code <= 127:
            return
        key = chr(code).lower()
        if key == "w": walking = not walking
        if key == "x": walking = False
        if key in ("i", "k"):
            speed = round(min(1., max(.1, speed + (.1 if key == "i" else -.1))), 2)
        if key in "wxik":
            print(f"Forward command {speed if walking else 0.:.2f} m/s", flush=True)

    if args.headless:
        viewer_context = nullcontext()
    else:
        from mujoco import viewer
        viewer_context = viewer.launch_passive(model, data, key_callback=keypress)
    logs = []
    tilt_failure = False
    with viewer_context as viewer_handle:
        deadline = monotonic()
        while (viewer_handle is None or viewer_handle.is_running()) and (
                not args.headless or data.time < args.seconds - 1e-8):
            t = data.time
            direction = data.xmat[root].reshape(3,3)
            gravity = -direction[2].copy()
            omega = data.sensor("imu_ang_vel").data.copy()
            cmd = np.array([speed if walking and (not args.headless or 1. <= t < args.seconds-1.) else 0., 0., 0.])
            target = np.clip(policy.q0 + scale*policy.step(gravity, omega, data.qpos[qp], data.qvel[qv], cmd), lo, hi)
            for _ in range(substeps):
                dq = data.qvel[qv]
                # 训练方近似的电机力矩-转速限制。
                torque = kp*(target-data.qpos[qp])-kd*dq
                upper = np.clip(30*(1-dq/20), 0., 30.)
                lower = np.clip(-30*(1+dq/20), -30., 0.)
                data.qfrc_applied[qv] = np.clip(torque, lower, upper)
                mujoco.mj_step(model, data)
            if not np.isfinite(data.qpos).all() or gravity[2] > -.65:
                tilt_failure = True
                break
            if args.headless and 2. <= t < args.seconds-1.:
                r = math.degrees(math.atan2(-gravity[1], -gravity[2]))
                p = math.degrees(math.atan2(gravity[0], np.linalg.norm(gravity[1:])))
                yaw = math.degrees(math.atan2(direction[1,0], direction[0,0]))
                vx = float(direction[:,0] @ data.qvel[:3])
                logs.append([*data.qpos[:3], vx, r, p, yaw])
            if viewer_handle is not None:
                viewer_handle.sync()
                deadline += policy.dt
                sleep(max(0., deadline-monotonic()))

    if not args.headless:
        return {}
    result = dict(speed_cmd_mps=args.speed, scene_step_cm=args.step_cm, completed=not tilt_failure,
                  elapsed_s=float(data.time), forward_displacement_m=float(data.qpos[0]))
    if args.step_cm:
        result["reached_landing"] = bool(data.qpos[0] >= 2.375 and data.qpos[2] > 6*args.step_cm*.01+.15)
    if logs:
        a = np.asarray(logs)
        result.update(mean_vx_mps=float(a[:,3].mean()), cross_track_peak_m=float(np.abs(a[:,1]-a[0,1]).max()),
                      roll_ac_rms_deg=float(a[:,4].std()), pitch_ac_rms_deg=float(a[:,5].std()),
                      yaw_peak_deg=float(np.abs((a[:,6]-a[0,6]+180)%360-180).max()),
                      final_stop_speed_mps=float(np.linalg.norm(data.qvel[:2])))
    print(json.dumps(result, ensure_ascii=False))
    return result


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--model", type=Path, default=PACKAGE/"lite3_c54_straight_1000.onnx")
    p.add_argument("--speed", type=float, default=.6)
    p.add_argument("--step-cm", type=float, default=0., choices=(0., 15., 18., 21., 24.))
    p.add_argument("--headless", action="store_true")
    p.add_argument("--seconds", type=float, default=8.)
    args = p.parse_args()
    if not .1 <= args.speed <= 1. or not 4. <= args.seconds <= 60.:
        p.error("speed must be in [.1, 1.0] and seconds in [4, 60]")
    if simulate(args).get("completed") is False:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
