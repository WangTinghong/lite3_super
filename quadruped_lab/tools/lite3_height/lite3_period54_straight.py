# Copyright (c) 2026-2027 zh
"""用固定 0.54 秒步态续训 C 组，并比较平地直行漂移。

用法：
    PYTHONPATH=. .venv/bin/python tools/lite3_height/lite3_period54_straight.py BASE_REPORT OUTPUT_DIR
"""
import argparse
import json
from pathlib import Path
import subprocess
import sys
from statistics import mean, median
from unittest.mock import patch

import torch

import lite3_long_straight as straight
import lite3_pitch_pilot as pilot
import lite3_support_handoff as support
import lite3_touchdown_quality as touchdown
import lite3_trunk_stability as trunk
from lite3_height_abc import target
from lite3_heading_recovery import heading_task
from lite3_orientation_ab import SPEEDS
from lite3_roll_work_refine import train

PERIOD = .54
ITERATIONS = 5000
CHECKPOINTS = (1000, 2500, 5000)


@torch.no_grad()
def relabel(source, originals, output):
    from agents.supermimic.config import SuperMimicConfig
    from agents.supermimic.interfaces import AlgorithmSpec
    from agents.supermimic.policy import make_actor

    ckpt = torch.load(source, map_location="cpu", weights_only=False)
    actor = make_actor(AlgorithmSpec(**ckpt["spec"]), SuperMimicConfig(**ckpt["config"]),
                       (3, 3, 12, 12, 12, 3, 2, 2)).eval()
    actor.load_state_dict(ckpt["actor"])
    groups = torch.load(originals, map_location="cpu", weights_only=True)
    if set(groups) != {"flat_stop", "stair_stop", "stair_walk"}:
        raise ValueError("Expected stop and stair anchors")
    labels = {}
    for name, (history, old_action) in groups.items():
        actions = torch.cat([actor(part) for part in history.split(512)])
        if actions.shape != old_action.shape or not actions.isfinite().all():
            raise ValueError(f"Invalid action targets for {name}")
        labels[name] = history, actions
    torch.save(labels, output)


def fit(anchors, refs, argv):
    original = trunk.drift_cost

    def drift(pose, start, velocity, reference_delta, cycle, dt):
        return 1.5 * original(pose, start, velocity, reference_delta, cycle, dt)

    with patch.object(trunk, "drift_cost", drift), \
            patch.object(support, "target_at_speed", target):
        train(anchors, refs, argv, gait_speeds=SPEEDS)


def compare(reference, trial):
    checks = {}
    pairs = ("cross_track_peak_m", "yaw_peak_excursion_deg", "yaw_abs_drift_deg_s")
    for speed, old in reference["flat"].items():
        new = trial["flat"][speed]
        ok = new["completed"] == old["completed"] == old["attempts"]
        if not ok:
            checks[speed] = {"completed": False}
            continue
        a, b = old["body"], new["body"]
        group = dict(completed=True)
        for m in pairs:
            group[m] = dict(before=a[m], after=b[m],
                            paired_median_delta=median(new["by_trial"][k][m]-v[m] for k,v in old["by_trial"].items()))
        group["kept_tracking"] = abs(b["vx_mean_mps"]-float(speed)) <= abs(a["vx_mean_mps"]-float(speed))+.025
        group["kept_roll"] = b["roll_ac_rms_deg"] <= a["roll_ac_rms_deg"]+.05
        group["kept_pitch"] = b["pitch_rms_deg"] <= a["pitch_rms_deg"]+.06
        group["kept_heave"] = b["com_z_p90_range_mm"] <= a["com_z_p90_range_mm"]+1.
        group["height_delta_mm"] = 1000*(b["mean_com_height_m"]-a["mean_com_height_m"])
        legs = [f["stride_period_s"] for f in new["feet"].values()]
        group["period_verified"] = all(p is not None and abs(p-PERIOD) <= .0201 for p in legs)
        checks[speed] = group

    eligible = all(g["completed"] for g in checks.values())
    gains = ({m: mean(g[m]["after"]-g[m]["before"] for g in checks.values()) for m in pairs}
             if eligible else None)
    passed = (eligible and all(all(g[k] for k in ("kept_tracking","kept_roll","kept_pitch","kept_heave","period_verified"))
                               and abs(g["height_delta_mm"]) <= 3. for g in checks.values())
              and gains["cross_track_peak_m"] < 0 and gains["yaw_peak_excursion_deg"] < 0)
    return dict(speeds=checks, gains=gains, passed=passed)


def run(before, out):
    import experiment as exp

    torch.set_num_threads(2)
    baseline = json.loads(before.read_text())
    source = (before.parent / baseline["checkpoints"]["C_600"]).resolve(strict=True)
    anchor_source = (before.parent / baseline["anchors"]).resolve(strict=True)
    anchors = out / "anchors.pt"
    relabel(source, anchor_source, anchors)
    cfg = json.loads(source.with_name("task_config.json").read_text())["config"]
    gait = cfg["reward"]["gait"]
    if gait["period"] != .54 or gait["speed_period_points"] or gait["bound_switch_speeds"]:
        raise ValueError("Expected C_600 with fixed .54 s")
    dt = cfg["sim"]["timestep"] * cfg["control"]["decimation"]
    if abs(round(PERIOD/dt)*dt-PERIOD) > 1e-7 or round(PERIOD/dt) > cfg["algo"]["horizon"]:
        raise ValueError("Imagined rollout must fit one 0.54 s stride")
    warm = cfg["algo"]["warmup_iterations"]
    body = baseline["scores"]["C_600"]["flat"]
    refs = dict(height=baseline["targets_m"]["C"],
                work=[body[v]["body"]["positive_joint_work_j_per_m"] for v in ("0.75","1.0")])
    cfg_path = out / "train_config.json"
    exp.json_out(cfg_path, cfg)
    output = out / "period54_straight_report.json"
    report = dict(source=str(source), training_period_s=PERIOD, drift_multiplier=1.5, refs=refs,
                  training_iterations=ITERATIONS, warmup_iterations=warm, status="training",
                  checkpoints={}, budgets={}, scores={}, comparisons={}, selected_checkpoint=None)

    def save():
        tmp = output.with_suffix(".tmp")
        exp.json_out(tmp, report)
        tmp.replace(output)

    save()
    print("Training warm start:", source, flush=True)
    subprocess.run([sys.executable, "-Bu", str(Path(__file__).resolve()), "fit", str(anchors), json.dumps(refs),
                    exp.TASK, "--device", exp.DEVICE, "--resume", str(source), "--task-config", str(cfg_path),
                    "--continue-run", "False", "--reset-critic", "False", "--seed", "0",
                    "--max-iterations", str(ITERATIONS), "--save-interval", "500",
                    "--log-root", str(out/"runs"), "--run-name", "lite3_period54_straight"], check=True)
    audit = json.loads((out/"heading_coverage.json").read_text())["actor"]
    if audit["optimizer_steps"] != ITERATIONS-warm:
        raise RuntimeError(f"Unexpected actor update count: {audit}")
    report["actor_audit"] = audit
    report["speed_coverage"] = json.loads((out/"speed_coverage.json").read_text())
    initial = torch.load(source, map_location="cpu", weights_only=False)["actor"]
    for n in CHECKPOINTS:
        model, = (out/"runs").glob(f"*/*/model_{n}.pt")
        snap = json.loads(model.with_name("task_config.json").read_text())["config"]
        if any(snap[k] != cfg[k] for k in ("control", "reward", "commands")):
            raise RuntimeError("Training settings do not match the designated configuration")
        data = torch.load(model, map_location="cpu", weights_only=False)
        report["checkpoints"][str(n)] = str(model)
        report["budgets"][str(n)] = dict(actor_updates=n-warm, sim_steps=data["real_steps"],
                                        changed_actor_tensors=pilot.check_freeze(initial, data["actor"]))
    report["status"] = "evaluating"
    save()

    for name, model_path in {"C_original": str(source), **report["checkpoints"]}.items():
        print("Evaluating six speeds:", name, flush=True)
        with heading_task(keep_heading_at_stop=True):
            report["scores"][name] = touchdown.evaluate(exp, Path(model_path), speeds=SPEEDS,
                                                        num_envs=4, seeds=(61, 62), motion_quality=True)
        if name != "C_original":
            report["comparisons"][name] = compare(report["scores"]["C_original"], report["scores"][name])
        save()
    ranked = [n for n in report["comparisons"] if report["comparisons"][n]["gains"] is not None]
    best = min(ranked, key=lambda n:(not report["comparisons"][n]["passed"],
                                    report["comparisons"][n]["gains"]["cross_track_peak_m"])) if ranked else str(ITERATIONS)
    report["checkpoint_for_review"] = report["checkpoints"][best]
    if report["comparisons"][best]["passed"]:
        report["selected_checkpoint"] = report["checkpoint_for_review"]
    report["checkpoints"]["candidate"] = report["checkpoint_for_review"]
    save()

    for name, path in (("C_original",source), ("candidate",Path(report["checkpoint_for_review"]))):
        print("Evaluating 15-second straight paths:", name, flush=True)
        report.setdefault("long_straight", {})[name] = straight.long_walk(
            exp, path, speeds=(.30, .45, .75, 1.), num_envs=4, seeds=(61, 62))
        save()
    report["status"] = "complete"
    save()
    print("Report:", output, flush=True)


if __name__ == "__main__":
    if sys.argv[1:2] == ["fit"]:
        fit(sys.argv[2], json.loads(sys.argv[3]), sys.argv[4:])
    else:
        parser = argparse.ArgumentParser(description="Continue C_600 at 0.54 s for 5000 iterations")
        parser.add_argument("base_report", type=Path)
        parser.add_argument("output_dir", type=Path)
        args = parser.parse_args()
        args.output_dir.mkdir(parents=True, exist_ok=True)
        if any(args.output_dir.iterdir()):
            parser.error("The output directory must be empty")
        run(args.base_report.resolve(strict=True), args.output_dir.resolve(strict=True))
