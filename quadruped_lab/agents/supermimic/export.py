# Copyright (c) 2026-2027 zh
"""内容：导出含混合专家编码器、双路归一化及动作网络的独立策略。"""

from __future__ import annotations

from copy import deepcopy
import json
import os
from pathlib import Path
import shutil
from tempfile import TemporaryDirectory

import torch

from .policy import Mlp


def _prepare_policy(actor, iteration, metadata):
    """冻结部署副本并生成两种导出入口共用的元数据。"""
    if isinstance(iteration, bool) or not isinstance(iteration, int) or iteration < 0:
        raise ValueError("Export iteration must be a nonnegative integer")
    if any(not torch.isfinite(value).all() for value in actor.state_dict().values()):
        raise ValueError("Cannot export non-finite policy tensors")
    runtime_precision = "bf16" if any(layer.use_bf16 for layer in actor.modules() if isinstance(layer, Mlp)) else "fp32"
    source_precision = (metadata or {}).get("source_network_precision", runtime_precision)
    if source_precision not in ("fp32", "bf16"):
        raise ValueError("Source network precision must be fp32 or bf16")
    module = deepcopy(actor).cpu().eval().requires_grad_(False)
    # 部署副本统一使用 FP32，训练策略的精度开关保持原值。
    for layer in module.modules():
        if isinstance(layer, Mlp):
            layer.use_bf16 = False
    for normalizer in module.policy_normalizers():
        if (normalizer.var < 0).any() or normalizer.count <= 0:
            raise ValueError("Invalid policy normalization statistics")
    uses_elevation = bool(getattr(module, "uses_elevation", False))
    encoder = {"type": "moe", "experts": module.encoder.moe.experts.expert_num,
               "latent_dim": module.latent_dim, "velocity_dim": module.velocity_dim,
               "output_dim": module.latent_dim + module.velocity_dim,
               "gate_input": "normalized_history_plus_terrain_residual" if uses_elevation else "normalized_history",
               "latent_normalization": "l2_after_mixture",
               "velocity": {"frame": "body", "components": ["vx", "vy", "vz"], "units": "m/s",
                            "time": "current", "normalization": "none"}}
    information = {
        **(metadata or {}),
        "format": "supermimic_moe_elevation_policy_v1" if uses_elevation else "supermimic_moe_velocity_policy_v1",
        "iteration": iteration,
        "input_name": "obs_history", "output_name": "actions", "dtype": "float32",
        "source_network_precision": source_precision, "export_network_precision": "fp32",
        "input_shape": [None, module.history_length * module.observation_dim],
        "output_shape": [None, module.action_dim], "observation_dim": module.observation_dim,
        "history_length": module.history_length, "history_order": module.history_order,
        "history_reset": "repeat_initial_frame",
        "normalization": {"statistics_in_graph": True, "split": "history_and_current_frame",
                          "formula": "clamp((x-mean)/(sqrt(var)+1e-6),-10,10)"},
        "action_semantics": "unscaled_joint_position_offsets", "action_transform": "identity",
        "actor_input_order": module.input_order,
        "actor_input_dim": module.latent_dim + module.velocity_dim + module.observation_dim,
        "encoder": encoder,
    }
    if uses_elevation:
        elev_cfg = module.elevation_config
        information["input_names"] = ["obs_history", "elevation_map", "vision_valid"]
        information["input_shapes"] = {
            "obs_history": [None, module.history_length * module.observation_dim],
            "elevation_map": [None, elev_cfg.grid_x, elev_cfg.grid_y],
            "vision_valid": [None, 1],
        }
        information["elevation"] = {
            "frame": "body_yaw",
            "x_bounds_m": list(elev_cfg.x_bounds),
            "y_bounds_m": list(elev_cfg.y_bounds),
            "resolution_m": elev_cfg.resolution_m,
            "grid_shape": list(elev_cfg.grid_shape),
            "num_points": elev_cfg.num_points,
            "latent_dim": elev_cfg.latent_dim,
            "height_clip_m": elev_cfg.height_clip_m,
            "height_convention": "base_z_minus_surface_z_meters",
            "fusion": "zero_init_residual_router_experts_actor",
            "blind_fallback_contract": "vision_valid=0 strictly recovers proprioceptive MoE backbone",
        }
    return module, information


def _write_onnx(module, path, information):
    """把完整策略与元数据写入尚未发布的ONNX文件。"""
    import onnx

    if bool(getattr(module, "uses_elevation", False)):
        elev_cfg = module.elevation_config
        sample_inputs = (
            torch.zeros(1, module.history_length * module.observation_dim),
            torch.zeros(1, elev_cfg.grid_x, elev_cfg.grid_y),
            torch.ones(1, 1),
        )
        input_names = ["obs_history", "elevation_map", "vision_valid"]
        dynamic_axes = {
            "obs_history": {0: "batch"},
            "elevation_map": {0: "batch"},
            "vision_valid": {0: "batch"},
            "actions": {0: "batch"},
        }
    else:
        sample_inputs = (torch.zeros(1, module.history_length * module.observation_dim),)
        input_names = ["obs_history"]
        dynamic_axes = {"obs_history": {0: "batch"}, "actions": {0: "batch"}}
    torch.onnx.export(module, sample_inputs,
                      str(path), export_params=True, opset_version=18, dynamo=False,
                      input_names=input_names, output_names=["actions"], external_data=False,
                      dynamic_axes=dynamic_axes)
    model = onnx.load(path)
    for name, value in information.items():
        field = model.metadata_props.add()
        field.key, field.value = name, json.dumps(value, ensure_ascii=False, allow_nan=False)
    onnx.checker.check_model(model)
    onnx.save(model, path)


def export_policy_onnx(actor, path, *, iteration: int, metadata=None):
    """检查点保存时更新含必要编码器与归一化的当前ONNX。"""
    module, information = _prepare_policy(actor, iteration, metadata)
    destination = Path(path)
    destination.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(prefix=".policy_export_", dir=destination.parent) as temporary:
        pending = Path(temporary) / "policy.onnx"
        _write_onnx(module, pending, information)
        os.replace(pending, destination)
    return destination


def export_policy(actor, directory, *, iteration: int, metadata=None):
    """显式部署导出保留PT／ONNX／JSON及轮次副本，各产物原子替换。"""
    module, information = _prepare_policy(actor, iteration, metadata)

    destination = Path(directory)
    destination.mkdir(parents=True, exist_ok=True)
    paths = {"pt": destination / f"policy_{iteration}.pt", "onnx": destination / f"policy_{iteration}.onnx",
             "metadata": destination / f"policy_{iteration}.json"}
    with TemporaryDirectory(prefix=".policy_export_", dir=destination) as temporary:
        temporary = Path(temporary)
        torch.jit.script(module).save(str(temporary / "policy.pt"))
        _write_onnx(module, temporary / "policy.onnx", information)
        (temporary / "policy.json").write_text(json.dumps(information, ensure_ascii=False, allow_nan=False, indent=2) + "\n", encoding="utf-8")
        for kind, path in paths.items():
            filename = "policy.json" if kind == "metadata" else f"policy.{kind}"
            shutil.copyfile(temporary / filename, temporary / path.name)
            os.replace(temporary / path.name, path)
            os.replace(temporary / filename, destination / filename)
    return paths

