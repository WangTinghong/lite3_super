#!/usr/bin/env python3
# Copyright (c) 2026-2027 zh
"""用相同出生扰动比较 Lite3 的盲走、真值高程和遮蔽高程策略。"""

from __future__ import annotations

import argparse
from copy import deepcopy
from dataclasses import asdict
import json
from pathlib import Path
import sys
from unittest.mock import patch

LAB = Path(__file__).resolve().parents[1] / "quadruped_lab"
TASK = "Lite3-SuperMimic-Rough"
SPEED = 0.75
COURSES = {"nominal": 0.25, "narrow": 0.18}


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--diagnostics-dir", type=Path, required=True,
                        help="Directory containing lite3_eval_stair_sequence_ab.py and its diagnostic dependencies")
    parser.add_argument("--experiment-dir", type=Path, default=LAB / "tools" / "lite3_height",
                        help="Directory containing experiment.py and eval_stairs.py")
    parser.add_argument("--policy", nargs=3, metavar=("LABEL", "MODE", "CHECKPOINT"), required=True, action="append",
                        help="Repeat in comparison order. MODE: blind, masked, oracle. First policy supplies the scene configuration.")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--seed", type=int, action="append", help="Replay seeds. Default: 121 and 122")
    parser.add_argument("--num-envs", type=int, default=8)
    return parser.parse_args()


def validate_policy_contract(source, scene_source, device, observation_term_dims):
    import torch

    from agents.supermimic.config import SuperMimicConfig
    from agents.supermimic.interfaces import AlgorithmSpec
    from agents.supermimic.policy import make_actor
    from src.tasks.locomotion.go2_supermimic.rl.runner import algorithm_config

    spec = AlgorithmSpec(**source.checkpoint["spec"])
    scene_spec = AlgorithmSpec(**scene_source.checkpoint["spec"])
    layout = ("state_dim", "delta_dim", "action_dim", "observation_dim", "privileged_dim", "context_dim",
              "memory_dim", "command_dim", "history_length")
    if spec.hash != source.snapshot["spec_hash"] or spec.model_id != source.checkpoint["format"]:
        raise ValueError(f"Invalid policy specification: {source.path}")
    if any(getattr(spec, field) != getattr(scene_spec, field) for field in layout):
        raise ValueError(f"Policy dimensions differ from the reference scene: {source.path}")
    heading = spec.semantic_id.endswith(":imu_relative_heading_v1")
    if heading != scene_spec.semantic_id.endswith(":imu_relative_heading_v1"):
        raise ValueError(f"Policy heading layout differs from the reference scene: {source.path}")
    cfg, reference = source.cfg.to_dict(), scene_source.cfg.to_dict()
    for section in ("control", "init_state", "sim"):
        if cfg[section] != reference[section]:
            raise ValueError(f"Policy {section} settings differ from the reference scene: {source.path}")
    if cfg["reward"]["tracking_linear_frame"] != reference["reward"]["tracking_linear_frame"]:
        raise ValueError(f"Policy command frame differs from the reference scene: {source.path}")
    config = algorithm_config(source.cfg)
    if asdict(SuperMimicConfig(**source.checkpoint["config"])) != asdict(config):
        raise ValueError(f"Checkpoint and snapshot algorithm settings differ: {source.path}")
    actor = make_actor(spec, config, observation_term_dims).to(device)
    weights = source.checkpoint["actor"]
    if any(not isinstance(value, torch.Tensor) or not torch.isfinite(value).all() for value in weights.values()):
        raise ValueError(f"Invalid policy weights: {source.path}")
    actor.load_state_dict(weights, strict=True)
    return actor.eval().requires_grad_(False)


def policy_for_scene(env, actor, mode):
    import torch

    from agents.supermimic.elevation import ElevationStream

    if bool(getattr(actor, "uses_elevation", False)) != (mode != "blind"):
        raise ValueError(f"Policy architecture is incompatible with the selected mode: {mode}")
    if mode != "oracle":
        return lambda obs: actor(obs["history"])
    adapter = env.adapter
    stream = ElevationStream(adapter.task, actor.elevation_config, device=adapter.device)
    valid = torch.ones((adapter.num_envs, 1), device=adapter.device)

    def policy(obs):
        elevation = stream.sample_clean(adapter.get_state(), sensor_grad=False)
        return actor(obs["history"], elevation, valid)

    return policy


def evaluate(args):
    from contextlib import nullcontext

    import torch

    import experiment as exp
    from lite3_diag_second_step import summarize_trace_diagnostics
    from lite3_eval_stair_robustness import rollout
    from lite3_eval_stair_sequence_ab import score_cases, sequence_trial
    from lite3_heading_recovery import heading_task
    from lite3_stair_robustness import ASCENT, LEGS, compiled_profiles, terrain_generator
    from src.tasks.locomotion.go2_supermimic.mdp import terrains
    from src.tasks.locomotion.go2_supermimic.rl.checkpoints import load_playback_source
    from src.tasks.locomotion.go2_supermimic.rl.playback import SuperMimicPlayEnv
    from src.tasks.locomotion.go2_supermimic.rl.transition_adapter import Go2TransitionAdapter

    sources = {label: load_playback_source(TASK, path) for label, _, path in args.policy}
    reference = next(iter(sources.values()))
    has_heading = reference.checkpoint["spec"]["semantic_id"].endswith(":imu_relative_heading_v1")
    names = tuple(f"{leg}_{part}_collision" for leg in LEGS for part in ("FOOT", "SHANK"))
    seeds = args.seed or [121, 122]
    report = dict(cases={}, height_cm=15, command_vx_mps=SPEED, seeds=seeds, envs_per_seed=args.num_envs,
                  duration_s=7., policies={
        label: dict(checkpoint=str(sources[label].path), mode=mode,
                    real_steps=sources[label].checkpoint["real_steps"],
                    actor_updates=int(sources[label].checkpoint["learner"]["actor_updates"]))
        for label, mode, _ in args.policy
    })

    for case, tread_width in COURSES.items():
        cfg = deepcopy(reference.cfg)
        cfg.env.num_envs = args.num_envs
        cfg.terrain.seed = cfg.env.seed
        torch.manual_seed(cfg.env.seed)

        def evaluation_terrain(config):
            return terrain_generator(exp, config, evaluation=True, variant=case)

        wrapper = heading_task(keep_heading_at_stop=True) if has_heading else nullcontext()
        with (
            wrapper,
            patch.object(terrains, "reference_generator", evaluation_terrain),
            patch.object(exp.eval_stairs, "FRONT_GEOMS", names),
            patch.object(exp.eval_stairs.env_cfgs, "make_go2_supermimic_env_cfg", exp.eval_stairs.stair_contacts),
        ):
            env = SuperMimicPlayEnv(Go2TransitionAdapter(cfg, device=args.device, play=True))
            try:
                profile = next(p for p in compiled_profiles(env.adapter) if p.family == f"{ASCENT}0" and p.level == 5)
                if abs(profile.width - tread_width) > .003 or abs(profile.rise - .15) > .003:
                    raise ValueError(f"Unexpected evaluated geometry: {profile.metadata()}")
                scores = {}
                for label, mode, _ in args.policy:
                    actor = validate_policy_contract(sources[label], reference, env.adapter.device,
                                                     env.adapter.task.observation_term_dims)
                    policy = policy_for_scene(env, actor, mode)
                    rows = [sequence_trial(dict(seed=seed, **row)) for seed in seeds
                            for row in rollout(exp, env, policy, profile, SPEED, case, seed, 7.,
                                               capture_second_step=True, capture_third_step=True)]
                    stats = score_cases(rows)
                    trial_outcomes = [{k: row[k] for k in ("seed", "env", "top", "early_end", "top_s")} for row in rows]
                    scores[label] = dict(scores=stats, trials=trial_outcomes)
                    # 窗口报告保留逐腿诊断，不重复保存原始物理子步数组。
                    for step in (2, 3):
                        scores[label][f"step_{step}"] = summarize_trace_diagnostics({case: rows}, step=step)[case]
                    print(f"{label} | {profile.width * 100:.1f} cm | top {stats['top']}/{len(rows)} | "
                          f"safe {stats['middle_23']:.3f} | side contact {stats['contact_23_ms']:.1f} ms", flush=True)
            finally:
                env.close()
        report["cases"][case] = dict(profile=profile.metadata(), policies=scores)
    return report


def main():
    args = parse_args()
    labels = [label for label, _, _ in args.policy]
    if (args.num_envs < 1 or len(set(labels)) != len(labels)
            or any(mode not in {"blind", "masked", "oracle"} for _, mode, _ in args.policy)
            or (args.seed is not None and len(set(args.seed)) != len(args.seed))):
        raise SystemExit("Expected positive environment count, unique seeds and policy labels, and known policy modes")
    for directory in (args.experiment_dir, args.diagnostics_dir, LAB):
        sys.path.insert(0, str(directory.resolve(strict=True)))
    report = evaluate(args)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    pending = args.output.with_name(args.output.name + ".tmp")
    pending.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    pending.replace(args.output)
    print(f"Report: {args.output}", flush=True)


if __name__ == "__main__":
    main()
