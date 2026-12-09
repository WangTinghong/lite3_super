# Copyright (c) 2026-2027 zh
"""按地形和速度重置评估环境。"""
from functools import partial
import torch
from mjlab.sensor import ContactMatch, ContactSensorCfg
from src.tasks.locomotion.go2_supermimic.config import env_cfgs
from src.tasks.locomotion.go2_supermimic.mdp.reference_state import POSE
from src.tasks.locomotion.go2_supermimic.rl.transition_adapter import Go2TransitionAdapter
FRONT_GEOMS = ("FL_FOOT_collision", "FR_FOOT_collision", "FL_SHANK_collision", "FR_SHANK_collision")
TORSO_COLLISION = "TORSO_collision"
SLOTS = 4
_make_env_cfg = env_cfgs.make_go2_supermimic_env_cfg


def stair_contacts(cfg, **kwargs):
    """额外的接触法向传感器仅供评估。"""
    env_cfg = _make_env_cfg(cfg, **kwargs)
    env_cfg.scene.sensors += (ContactSensorCfg(
        name="front_riser_contacts",
        primary=ContactMatch(mode="geom", pattern=FRONT_GEOMS, entity="robot"),
        secondary=ContactMatch(mode="body", pattern="terrain"),
        fields=("found", "force", "normal", "pos"), reduce="maxforce", num_slots=SLOTS,
    ), ContactSensorCfg(
        name="stair_torso_contacts",
        primary=ContactMatch(mode="geom", pattern=TORSO_COLLISION, entity="robot"),
        secondary=ContactMatch(mode="body", pattern="terrain"),
        fields=("found", "force", "pos", "normal"), reduce="maxforce", num_slots=SLOTS,
    ),)
    return env_cfg


def stair_commands(state, *, center_y, vx, steering):
    """沿楼梯世界 +X 轴保持航向，按需限制相对踏面中心的横向漂移。"""
    pose = state.physical[:, POSE]
    yaw = pose[:, 2]
    heading_error = yaw.sin().atan2(yaw.cos())
    yaw_rate = (-1.5 * heading_error).clamp(-.30, .30)
    lateral = torch.zeros_like(yaw_rate)
    if steering == "centerline":
        offset = pose[:, 1] - center_y
        # 将轴向横移修正投影到机身侧向，留出 2 cm 的落足波动范围。
        correction = -.65 * offset.sign() * (offset.abs() - .02).clamp_min(0.)
        lateral = (correction * yaw.cos()).clamp(-.08, .08)
    return torch.stack((torch.full_like(yaw_rate, vx), lateral, yaw_rate), dim=-1)


def reset_on(env, family, x, level=0, *, vx=0.30, steering="off"):
    adapter = env.adapter
    column = adapter.map.family_names.index(family)

    def fixed_origins(ids):
        adapter.terrain_curriculum.family_ids[ids] = column
        adapter.terrain_curriculum.levels[ids] = level
        Go2TransitionAdapter._set_origins(adapter, ids)

    adapter._set_origins = fixed_origins
    pose = adapter.raw_env.event_manager.get_term_cfg("reset_root").params["pose_range"]
    pose.update(x=(x, x), y=(0., 0.), yaw=(0., 0.))
    env.set_command_provider(None)
    adapter.set_play_commands((vx, 0., 0.))
    torch.manual_seed(adapter.cfg.env.seed)
    obs = env.reset()
    if steering != "off":
        center_y = adapter.raw_env.scene.env_origins[:, 1].clone()
        env.set_command_provider(partial(stair_commands, center_y=center_y, vx=vx, steering=steering))
        obs = env.get_observations()
    return obs
