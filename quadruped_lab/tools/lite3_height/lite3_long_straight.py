# Copyright (c) 2026-2027 zh
"""计算轨迹偏移代价并测量 15 秒平地直行。"""
import math
from statistics import median
from unittest.mock import patch

import torch
from lite3_heading_recovery import heading_task
from lite3_support_handoff import bounded, complete_cycles
from lite3_view_gait_metrics import update_viewer_command


def drift_cost(pose, start, velocity, reference_delta, cycle, dt):
    angle = pose[..., 2] - (start[:, 2] + reference_delta)[:, None]
    error = angle.sin().atan2(angle.cos())
    delta = torch.cat((start[:, None, 2], pose[..., 2]), dim=1).diff(dim=1)
    turn_rate = delta.sin().atan2(delta.cos()) / dt
    sideways = angle.sin() * velocity[..., 0] + angle.cos() * velocity[..., 1]
    bias_vy = complete_cycles(sideways, cycle).mean(-1)
    bias_turn = complete_cycles(turn_rate, cycle).mean(-1)
    bias_heading = complete_cycles(error, cycle).mean(-1)
    return (.24 * bounded(bias_vy, .018).mean(-1)
            + .14 * bounded(bias_turn, math.radians(.7)).mean(-1)
            + .13 * bounded(bias_heading, math.radians(.8)).mean(-1))


@torch.no_grad()
def long_walk(exp, path, *, speeds, num_envs, seeds):
    seconds = 15.
    scores = {}
    with heading_task(keep_heading_at_stop=True):
        env, actor = exp.evaluation_env(path, trained_map=True, num_envs=num_envs, contacts=False)
        try:
            a = env.adapter
            data = a.robot.data
            dt = float(a.step_dt)
            for speed in speeds:
                rows = {}
                for seed in seeds:
                    with patch.object(a.cfg.env, "seed", seed):
                        obs = exp.eval_stairs.reset_on(env, "flat", 0., level=0, vx=0., steering="off")
                    for _ in range(round(.6/dt)):
                        obs, *_ = env.step(actor(obs))
                    start = data.root_link_pos_w[:, :2].clone()
                    height = a.task.surface_height(start)
                    yaw0 = data.heading_w.clone()
                    direction = torch.stack((yaw0.cos(), yaw0.sin()), -1)
                    normal = torch.stack((-yaw0.sin(), yaw0.cos()), -1)
                    obs = update_viewer_command(env, (speed, 0., 0.))
                    command = obs["history"].new_tensor((speed, 0., 0.))
                    cmd_error = torch.zeros_like(yaw0)
                    floor_range = torch.zeros_like(yaw0)
                    done = torch.zeros_like(yaw0, dtype=torch.bool)
                    trace = []
                    for k in range(round(seconds/dt)):
                        obs, _, term, trunc, _ = env.step(actor(obs))
                        done |= (term | trunc).reshape(-1)
                        cmd_error = torch.maximum(cmd_error, (obs["history"][:, -1, 42:45] - command).abs().amax(-1))
                        pos = data.root_link_pos_w[:, :2]
                        if k % 5 == 0:
                            floor_range = torch.maximum(floor_range, (a.task.surface_height(pos) - height).abs())
                        heading = data.heading_w - yaw0
                        displacement = pos - start
                        trace.append(torch.stack(((displacement*direction).sum(-1),
                                                  (displacement*normal).sum(-1),
                                                  heading.sin().atan2(heading.cos()).rad2deg()), -1))
                    samples = torch.stack(trace).cpu()
                    valid = (~done & (floor_range < .02) & (cmd_error < 1e-5)).cpu()
                    for i in valid.nonzero().flatten().tolist():
                        x, y, yaw = samples[:, i].unbind(-1)
                        late = yaw[round(2./dt):]
                        delta = late.diff().deg2rad()
                        drift = delta.sin().atan2(delta.cos()).sum().rad2deg().abs() / (dt*len(delta))
                        rows[f"{seed}/{i}"] = dict(
                            forward_m=float(x[-1]), endpoint_m=float(y[-1].abs()),
                            peak_m=float(y.abs().amax()), yaw_drift_deg_s=float(drift),
                            yaw_peak_deg=float(yaw.abs().amax()),
                        )
                body = {key: median(row[key] for row in rows.values()) for key in next(iter(rows.values()), {})}
                scores[str(speed)] = dict(attempts=num_envs*len(seeds), completed=len(rows), by_trial=rows, **body)
        finally:
            env.close()
    return scores
