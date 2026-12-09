# Copyright (c) 2026-2027 zh
"""构建训练和回放地形。"""
from copy import deepcopy
from dataclasses import replace
import json
import runpy
import sys
from unittest.mock import patch
import torch
import eval_stairs
from src.tasks.locomotion.go2_supermimic.mdp import terrains
from src.tasks.locomotion.go2_supermimic.rl.playback import SuperMimicPlayEnv, make_playback
from src.tasks.locomotion.go2_supermimic.rl.transition_adapter import Go2TransitionAdapter
TASK = "Lite3-SuperMimic-Rough"
HEIGHTS = (.15, .18, .21, .24)
DEVICE = "cuda:0"
REFERENCE_GENERATOR = terrains.reference_generator


def terrain_generator(cfg, *, evaluation=False):
    generator = REFERENCE_GENERATOR(cfg)
    for index, height in enumerate(HEIGHTS):
        name = f"pyramid_stairs_inv_{index}"
        tile = generator.sub_terrains[name]
        if evaluation:
            tile = replace(tile, step_height_range=(height, height), step_width=.25, border_width=1.5)
        else:
            tile = replace(tile, step_height_range=(tile.step_height_range[0], height))
        generator.sub_terrains[name] = tile
    return generator


def json_out(path, payload):
    path.write_text(json.dumps(payload, indent=2, allow_nan=False) + "\n", encoding="utf-8")


def evaluation_env(checkpoint, *, trained_map, num_envs, contacts):
    generator = terrain_generator if trained_map else REFERENCE_GENERATOR
    with patch.object(terrains, "reference_generator", generator):
        native, policy = make_playback(TASK, checkpoint_file=checkpoint, num_envs=num_envs, device=DEVICE)
    try:
        cfg = deepcopy(native.adapter.cfg)
    finally:
        native.close()

    cfg.terrain.seed = cfg.env.seed
    torch.manual_seed(cfg.env.seed)
    env_cfg = eval_stairs.stair_contacts if contacts else eval_stairs.env_cfgs.make_go2_supermimic_env_cfg
    with patch.object(terrains, "reference_generator", lambda c: terrain_generator(c, evaluation=True)), \
         patch.object(eval_stairs.env_cfgs, "make_go2_supermimic_env_cfg", env_cfg):
        env = SuperMimicPlayEnv(Go2TransitionAdapter(cfg, device=DEVICE, play=True))
    return env, policy


if __name__ == "__main__":
    sys.argv = ["scripts/train.py", *sys.argv[2:]]
    with patch.object(terrains, "reference_generator", terrain_generator):
        runpy.run_path("scripts/train.py", run_name="__main__")
