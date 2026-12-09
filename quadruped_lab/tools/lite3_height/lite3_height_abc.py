# Copyright (c) 2026-2027 zh
"""按六档机身高度执行三组等预算续训。
用法：PYTHONPATH=. .venv/bin/python tools/lite3_height/lite3_height_abc.py BASE_REPORT ANCHORS OUT_DIR
"""
import json
from pathlib import Path
import subprocess
import sys
from unittest.mock import patch
import torch
import lite3_pitch_pilot as pilot
import lite3_support_handoff as support
import lite3_touchdown_quality as touchdown
from lite3_orientation_ab import SPEEDS, measure
from lite3_roll_work_refine import train
OFFSETS = {"A": 0., "B": .015, "C": .030}
UPDATES = (200, 400, 600)


def target(speed, heights):
    result = torch.full_like(speed, heights[0])
    for i, (left, right) in enumerate(zip(SPEEDS, SPEEDS[1:])):
        result = result + (heights[i+1]-heights[i])*((speed-left)/(right-left)).clamp(0., 1.)
    return result


def fit(anchors, refs, argv):
    values = torch.tensor(refs["height"], dtype=torch.float32)
    torch.testing.assert_close(target(torch.tensor(SPEEDS), refs["height"]), values)
    with patch.object(support, "target_at_speed", target):
        train(anchors, refs, argv, gait_speeds=SPEEDS)


def evaluate(exp, path):
    original = touchdown.motion_metrics

    def metrics(trace, body, motion, dt):
        res = original(trace, body, motion, dt)
        loaded = (trace[..., 0] > 0) & (trace[..., 1].abs() > touchdown.LOAD_GATE_N)
        for i, leg in enumerate(touchdown.FEET):
            knee = trace[:, i, 4][loaded[:, i]]
            res[f"stance_knee_abs_{leg}_deg"] = float(knee.abs().rad2deg().mean()) if knee.numel() else None
        return res

    with patch.object(touchdown, "motion_metrics", metrics):
        return measure(exp, path)


def run(report_file, anchors, out):
    import experiment as exp
    base = json.loads(report_file.read_text())
    source = Path(base["checkpoints"]["control"]).resolve(strict=True)
    if json.loads(anchors.with_suffix(".json").read_text())["source"] != str(source):
        raise ValueError("Mismatched anchor source")
    cfg = source.with_name("task_config.json")
    config = json.loads(cfg.read_text())["config"]
    warm = config["algo"]["warmup_iterations"]
    if warm != 200 or config["reward"]["gait"]["period"] != support.PERIOD_S:
        raise ValueError("Expected 200 warmup iterations and fixed 0.54 s trot")
    bodies = [base["scores"]["control"]["flat"][str(s)]["body"] for s in SPEEDS]
    work = [bodies[i]["positive_joint_work_j_per_m"] for i in (3, 5)]
    original = torch.load(source, map_location="cpu", weights_only=False)["actor"]
    report = dict(source=str(source), anchors=str(anchors), speeds=SPEEDS, offsets_m=OFFSETS,
                  warmup=warm, seed=0, targets_m={}, budgets={}, checkpoints={}, scores={},
                  selected_checkpoint=None, status="training")
    output = out/"height_abc_report.json"

    def save():
        tmp = output.with_suffix(".tmp")
        tmp.write_text(json.dumps(report, indent=2, allow_nan=False))
        tmp.replace(output)

    for arm, offset in OFFSETS.items():
        folder = out/arm
        folder.mkdir()
        heights = [b["mean_root_height_m"] + offset for b in bodies]
        report["targets_m"][arm] = heights
        save()
        print("TRAIN", arm, heights, flush=True)
        subprocess.run([sys.executable, "-Bu", str(Path(__file__).resolve()), "fit", str(anchors),
                        json.dumps(dict(height=heights, work=work)), exp.TASK, "--device", exp.DEVICE,
                        "--resume", str(source), "--task-config", str(cfg), "--continue-run", "False",
                        "--reset-critic", "False", "--seed", "0", "--max-iterations", str(warm+max(UPDATES)),
                        "--save-interval", "200", "--log-root", str(folder/"runs"),
                        "--run-name", "lite3_height_"+arm], check=True)
        actor = json.loads((folder/"heading_coverage.json").read_text())["actor"]
        if actor["optimizer_steps"] != max(UPDATES):
            raise RuntimeError(str(actor))
        report["budgets"][arm] = dict(actor=actor, coverage=json.loads((folder/"speed_coverage.json").read_text()),
                                      steps={})
        for n in UPDATES:
            checkpoint, = (folder/"runs").glob(f"*/*/model_{warm+n}.pt")
            snap = json.loads(checkpoint.with_name("task_config.json").read_text())["config"]
            if any(snap[k] != config[k] for k in ("reward", "control", "commands")):
                raise RuntimeError("Base config changed")
            data = torch.load(checkpoint, map_location="cpu", weights_only=False)
            pilot.check_freeze(original, data["actor"])
            report["budgets"][arm]["steps"][str(n)] = int(data["real_steps"])
            report["checkpoints"][f"{arm}_{n}"] = str(checkpoint)
        save()
    if any(r["steps"] != report["budgets"]["A"]["steps"] for r in report["budgets"].values()):
        raise RuntimeError("Unequal interaction budgets")
    report["status"] = "evaluating"
    save()
    for name in ["source"] + [f"{a}_{n}" for n in reversed(UPDATES) for a in OFFSETS]:
        print("EVAL", name, flush=True)
        path = source if name == "source" else Path(report["checkpoints"][name])
        score = evaluate(exp, path)
        report["scores"][name] = score
        save()
        for speed, row in score["flat"].items():
            print("RESULT", name, speed, row["completed"], row["body"], flush=True)
    report["status"] = "complete"
    save()
    print("Report", output, flush=True)


if __name__ == "__main__":
    if sys.argv[1] == "fit":
        fit(sys.argv[2], json.loads(sys.argv[3]), sys.argv[4:])
    else:
        run(*(Path(p).resolve(strict=True) for p in sys.argv[1:]))
