# Copyright (c) 2026-2027 zh
"""按物理子步记录接触、姿态和质心。"""
import math
from statistics import median
from unittest.mock import patch
import torch
from lite3_flat_stability import SEEDS
FEET = ("FL", "FR", "HL", "HR")
SPEEDS = (.70, 1.)
NUM_ENVS = 16
LANDING_WINDOW_S = .04
LOADING_WINDOW_S = .10
MIN_SWING_S = .04
LOAD_GATE_N = 10.
EVENT_METRICS = ("precontact_down_mps", "contact_down_mps", "peak_fz_n", "impulse_fz_ns",
                 "first_substep_fz_n", "peak_after_first_substep_fz_n",
                 "peak_fz_100ms_n", "impulse_fz_100ms_ns",
                 "swing_clearance_mm", "swing_s", "swing_peak_lift_mps", "swing_peak_drop_mps",
                 "apex_since_liftoff_s", "apex_to_touchdown_s", "touchdown_x_mm", "touchdown_y_mm",
                 "knee_angle_change_deg", "knee_target_error_deg", "peak_knee_actuator_nm")


def pitch_rate_rad_s(gravity, angular_body):
    cosine = gravity[..., 1:].norm(dim=-1).clamp_min(1e-6)
    return (angular_body[..., 2] * gravity[..., 1] - angular_body[..., 1] * gravity[..., 2]) / cosine


class SubstepRecorder:
    def __init__(self, adapter, *, motion_quality=False):
        self.adapter = adapter
        self.scene = adapter.raw_env.scene
        self.dt = float(adapter.raw_env.physics_dt)
        self.data = adapter.robot.data
        self.feet = adapter.task.foot_ids
        self.sensor = self.scene["feet_ground_contact"]
        expected = [f"{leg}_FOOT_collision" for leg in FEET]
        names = [name.rsplit("/", 1)[-1] for name in self.sensor.primary_names]
        if set(names) != set(expected) or len(names) != 4:
            raise ValueError(f"Unexpected feet_ground_contact geometry: {names}")
        self.force_order = [names.index(name) for name in expected]
        self.knees = [adapter.robot.joint_names.index(f"{leg}_Knee_joint") for leg in FEET]
        self.enabled = False
        self.frames = []
        self.motion_quality = motion_quality
        self.motion_frames = []
        self.update = self.scene.update
        self.after_substep = None

    def reset(self):
        self.frames.clear()
        self.motion_frames.clear()
        self.knee_before = self.data.joint_pos[:, self.knees].clone()
        if self.motion_quality:
            self.joint_velocity_before = self.data.joint_vel.clone()

    def read_contact(self):
        return self.sensor._extract_sensor_data()

    def record_update(self, dt):
        self.update(dt)
        if not math.isclose(float(dt), self.dt, abs_tol=1e-8):
            raise RuntimeError("Expected a scene update for each physics substep")
        if self.enabled:
            sensors = self.read_contact()
            data = self.data
            gz = data.projected_gravity_b
            pitch = gz[:, 0].atan2(gz[:, 1:].norm(dim=-1)).rad2deg()
            positions = data.site_pos_w[:, self.feet]
            displacement = positions[..., :2] - data.root_link_pos_w[:, None, :2]
            yaw = data.heading_w[:, None]
            dx, dy = displacement.unbind(-1)
            feet = torch.stack((
                sensors.found[:, self.force_order],
                sensors.force[:, self.force_order, 2],
                data.site_lin_vel_w[:, self.feet, 2],
                positions[..., 2],
                self.knee_before,
                data.joint_pos_target[:, self.knees],
                data.qfrc_actuator[:, self.knees],
                dx * yaw.cos() + dy * yaw.sin(),
                dy * yaw.cos() - dx * yaw.sin(),
            ), dim=-1)
            com_z = data.data.subtree_com[:, data.indexing.root_body_id, 2]
            roll = (-gz[:, 1]).atan2(-gz[:, 2]).rad2deg()
            body = torch.stack((com_z, pitch, data.root_link_lin_vel_b[:, 0], roll, data.heading_w,
                                data.root_link_pos_w[:, 1],
                                pitch_rate_rad_s(gz, data.root_link_ang_vel_b).rad2deg()), dim=-1)
            self.frames.append((feet, body))
            if self.motion_quality:
                positive = (data.qfrc_actuator * self.joint_velocity_before).clamp_min(0.).sum(-1)
                root = data.root_link_pos_w
                ground = self.adapter.task.surface_height(root[:, :2])
                self.motion_frames.append(torch.stack((root[:, 0], positive, com_z - ground,
                                                       root[:, 2] - ground), dim=-1))
        self.knee_before = self.data.joint_pos[:, self.knees].clone()
        if self.motion_quality:
            self.joint_velocity_before = self.data.joint_vel.clone()
        if self.after_substep is not None:
            self.after_substep(self.enabled)


def per_foot_metrics(samples, dt):
    contact, fz, vz, z, knee, target, torque = samples[:, :7].unbind(-1)
    contact = contact > 0
    window = max(1, round(LANDING_WINDOW_S / dt))
    long_window = max(window, round(LOADING_WINDOW_S / dt))
    prior = max(1, round(MIN_SWING_S / dt))
    rises = ((contact[1:] & ~contact[:-1]).nonzero().flatten()+1).tolist()
    events = []
    for idx in rises:
        if idx < prior or idx + window > len(contact) or contact[idx-prior:idx].any():
            continue
        loading = slice(idx, idx + window)
        force = fz[loading].abs() * contact[loading]
        continued = slice(idx, idx + long_window)
        long_force = (fz[continued].abs() * contact[continued]) if idx + long_window <= len(contact) else None
        if force.max() < LOAD_GATE_N:
            continue
        last = contact[:idx].nonzero().flatten()
        swing_start = int(last[-1]) + 1 if len(last) else None
        swing = slice(swing_start, idx) if swing_start is not None else None
        apex_index = swing_start + int(z[swing].argmax()) if swing is not None else None
        row = dict(
            time_s=idx * dt,
            precontact_down_mps=float(-vz[idx-1]),
            contact_down_mps=float(-vz[idx]),
            peak_fz_n=float(force.max()),
            impulse_fz_ns=float(force.sum() * dt),
            first_substep_fz_n=float(force[0]),
            peak_after_first_substep_fz_n=float(force[1:].max()) if len(force) > 1 else None,
            peak_fz_100ms_n=float(long_force.max()) if long_force is not None else None,
            impulse_fz_100ms_ns=float(long_force.sum() * dt) if long_force is not None else None,
            swing_clearance_mm=float((z[swing].amax() - z[idx])*1000) if swing else None,
            swing_s=(idx-swing_start) * dt if swing else None,
            swing_peak_lift_mps=float(vz[swing].clamp_min(0.).max()) if swing else None,
            swing_peak_drop_mps=float((-vz[swing]).clamp_min(0.).max()) if swing else None,
            apex_since_liftoff_s=(apex_index - swing_start) * dt if apex_index is not None else None,
            apex_to_touchdown_s=(idx - apex_index) * dt if apex_index is not None else None,
            touchdown_x_mm=float(samples[idx, 7] * 1000) if samples.shape[1] > 7 else None,
            touchdown_y_mm=float(samples[idx, 8] * 1000) if samples.shape[1] > 8 else None,
            knee_angle_change_deg=float((knee[loading] - knee[idx]).abs().max().rad2deg()),
            knee_target_error_deg=float((target[loading] - knee[loading]).abs().max().rad2deg()),
            peak_knee_actuator_nm=float(torque[loading].abs().max()),
        )
        events.append(row)
    intervals = [y["time_s"] - x["time_s"] for x,y in zip(events, events[1:])]
    result = dict(touchdowns=len(events), stride_period_s=median(intervals) if intervals else None)
    for key in EVENT_METRICS:
        values = [e[key] for e in events if e[key] is not None]
        result[key] = median(values) if values else None
        if key in ("precontact_down_mps", "peak_fz_n"):
            result[key+"_p95"] = float(torch.tensor(values).quantile(.95)) if values else None
    return result


def summarize_trial(foot_trace, body, dt):
    z, pitch, vx, roll, yaw, lateral, pitch_rate = body.unbind(-1)
    delta = yaw.diff()
    drift = delta.sin().atan2(delta.cos()).sum().abs().rad2deg() / ((len(yaw)-1)*dt)
    relative_yaw = yaw - yaw[0]
    loaded = (foot_trace[..., 0] > 0) & (foot_trace[..., 1].abs() > LOAD_GATE_N)
    return dict(
        com_z_p90_range_mm=float((z.quantile(.95) - z.quantile(.05)) * 1000),
        pitch_rms_deg=float(pitch.std(unbiased=False)),
        tilt_peak_p95_deg=float(torch.hypot(roll, pitch).quantile(.95)),
        pitch_rate_rms_deg_s=float(pitch_rate.square().mean().sqrt()),
        vx_mean_mps=float(vx.mean()),
        roll_abs_mean_deg=float(roll.mean().abs()),
        roll_ac_rms_deg=float(roll.std(unbiased=False)),
        yaw_abs_drift_deg_s=float(drift),
        yaw_peak_excursion_deg=float(relative_yaw.sin().atan2(relative_yaw.cos()).abs().amax().rad2deg()),
        cross_track_peak_m=float((lateral-lateral[0]).abs().amax()),
        three_or_more_loaded_fraction=float((loaded.sum(-1) >= 3).float().mean()),
        feet={leg:per_foot_metrics(foot_trace[:, i], dt) for i, leg in enumerate(FEET)},
    )


def motion_metrics(foot_trace, body, motion, dt):
    x, positive, com_height, root_height = motion.unbind(-1)
    foot_contact = foot_trace[:, 0, 0] > 0
    airborne_steps = max(1, round(MIN_SWING_S / dt))
    events = (foot_contact[1:] & ~foot_contact[:-1]).nonzero().flatten() + 1
    starts = [k for k in events.tolist()
              if k >= airborne_steps and not foot_contact[k-airborne_steps:k].any()]
    pitch = body[:, 1]
    swings = [float(pitch[a:b].amax() - pitch[a:b].amin()) for a, b in zip(starts, starts[1:])]
    load_steps = round(LOADING_WINDOW_S / dt)
    pitch_rates = [float(body[k:k+load_steps, 6].square().mean().sqrt())
                   for k in starts if k+load_steps <= len(body)]
    travel = float(x[-1] - x[0])
    front = foot_trace[..., :2, 0] > 0
    events = (front[1:] & ~front[:-1]).nonzero()
    impact_frames = [i+1 for i, j in events.tolist() if i+1 >= airborne_steps
                     and not front[i+1-airborne_steps:i+1, j].any()]
    load = foot_trace[..., 1].abs() * (foot_trace[..., 0] > 0)
    total = load.sum(-1)
    ratio = load[:, :2].sum(-1) / total.clamp_min(10.)
    step = ratio.diff().abs()
    window = max(1, round(.04 / dt))
    handoffs = [float(step[k-window:k+window].mean() / dt) for k in impact_frames if k+window <= len(step)]
    return dict(stride_pitch_range_deg=median(swings) if swings else None,
                touchdown_pitch_rate_rms_deg_s=median(pitch_rates) if pitch_rates else None,
                handoff_front_load_share_rate_s=median(handoffs) if handoffs else None,
                mean_com_height_m=float(com_height.mean()), mean_root_height_m=float(root_height.mean()),
                positive_joint_work_j_per_m=float(positive.sum() * dt / travel) if travel > .10 else None)


def medians(rows):
    if not rows:
        return {}
    result = {}
    for key in rows[0]:
        values = [r[key] for r in rows if r[key] is not None]
        result[key] = median(values) if values else None
    return result


@torch.no_grad()
def evaluate(exp, path, *, make_intervention=None, num_envs=NUM_ENVS, seeds=SEEDS, speeds=SPEEDS, capture=None,
             motion_quality=False):
    env, policy = exp.evaluation_env(path, trained_map=True, num_envs=num_envs, contacts=False)
    try:
        adapter = env.adapter
        recorder = SubstepRecorder(adapter, motion_quality=motion_quality)
        dt = float(adapter.step_dt)
        substeps = round(dt / recorder.dt)
        if substeps < 2 or not math.isclose(substeps*recorder.dt, dt, abs_tol=1e-8):
            raise ValueError(f"Unexpected physics/control timesteps: {recorder.dt}, {dt}")
        result = {}
        steps, warmup = round(7./dt), round(2./dt)
        for speed in speeds:
            rows = {}
            command_max = torch.zeros(2, device=adapter.device)
            for seed in seeds:
                recorder.enabled = False
                with patch.object(adapter.cfg.env, "seed", seed):
                    obs = exp.eval_stairs.reset_on(env, "flat", 0., level=0, vx=speed, steering="off")
                recorder.reset()
                intervention = make_intervention(adapter, recorder) if make_intervention else None
                done = torch.zeros(num_envs, dtype=torch.bool, device=adapter.device)
                histories, targets, corrected = [], [], []
                recorder.after_substep = getattr(intervention, "after_substep", None)
                try:
                    with patch.object(recorder.scene, "update", recorder.record_update):
                        for k in range(steps):
                            recorder.enabled = k >= warmup
                            command_max = torch.maximum(command_max, obs["history"][..., 43:45].abs().amax((0, 1)))
                            original = action = policy(obs)
                            if intervention and k*dt >= 1.:
                                action = intervention(action, record=recorder.enabled)
                            if capture is not None and k >= warmup:
                                histories.append(obs["history"].clone())
                                targets.append(action.clone())
                                corrected.append((action - original).abs().amax(-1) > 1e-3)
                            obs, _, term, trunc, _ = env.step(action)
                            done |= (term | trunc).reshape(-1)
                finally:
                    recorder.after_substep = None
                    if hasattr(intervention, "restore"):
                        intervention.restore()
                expected = (steps-warmup) * substeps
                if len(recorder.frames) != expected:
                    raise RuntimeError(f"Substep recorder captured {len(recorder.frames)} samples, expected {expected}")
                foot_trace, body = (torch.stack(samples).cpu() for samples in zip(*recorder.frames))
                motion = torch.stack(recorder.motion_frames).cpu() if motion_quality else None
                alive = (~done).cpu()
                if capture is not None:
                    capture[str(speed), seed] = tuple(torch.stack(items).cpu() for items in (histories, targets, corrected))
                if not torch.isfinite(foot_trace[:, alive]).all() or not torch.isfinite(body[:, alive]).all():
                    raise RuntimeError("Non-finite measurements in completed trials")
                if motion is not None and not torch.isfinite(motion[:, alive]).all():
                    raise RuntimeError("Non-finite work measurements in completed trials")
                diagnostics = {name:values.cpu() for name, values in intervention.foot_diagnostics().items()} \
                    if intervention else {}
                for i in alive.nonzero().flatten().tolist():
                    summary = summarize_trial(foot_trace[:, i], body[:, i], recorder.dt)
                    if motion is not None:
                        summary.update(motion_metrics(foot_trace[:, i], body[:, i], motion[:, i], recorder.dt))
                    for name, values in diagnostics.items():
                        for j, leg in enumerate(FEET[:values.shape[1]]):
                            item = values[i, j]
                            summary["feet"][leg][name] = item.item() if item.isfinite() else None
                    rows[f"{seed}/{i}"] = summary
            if command_max.max().item() > 1e-6:
                raise RuntimeError("Expected zero lateral and yaw commands")
            summaries = {leg:medians([r["feet"][leg] for r in rows.values()]) for leg in FEET}
            for leg, measures in summaries.items():
                if rows and not measures["touchdowns"]:
                    raise RuntimeError(f"Missing physical contact events for {leg} at {speed:g} m/s")
            result[str(speed)] = dict(
                attempts=len(seeds)*num_envs, completed=len(rows), by_trial=rows,
                body=medians([{k:v for k,v in r.items() if k != "feet"} for r in rows.values()]),
                feet=summaries,
            )
        control = adapter.cfg.control
        return dict(physics_dt_s=recorder.dt, control_dt_s=dt,
                    stiffness=dict(control.stiffness), damping=dict(control.damping),
                    gait_period_s=float(adapter.task.cfg.reward.gait.period), flat=result)
    finally:
        env.close()
