#!/usr/bin/env python3
# Copyright (c) 2026-2027 zh
"""导出 Lite3 高程图视觉策略为多输入 ONNX / TorchScript / JSON，并核验视觉与盲走退化一致性。"""

from __future__ import annotations

import argparse
from pathlib import Path
import sys

import torch


REPO_ROOT = Path(__file__).resolve().parents[1]
QUADRUPED_LAB = REPO_ROOT / "quadruped_lab"
if str(QUADRUPED_LAB) not in sys.path:
    sys.path.insert(0, str(QUADRUPED_LAB))


def verify_blind_fallback(actor: torch.nn.Module) -> float:
    """确认 vision_valid=0 时输出与缺省高程图调用逐元素严格一致。"""
    actor.eval()
    history = torch.randn(4, actor.history_length * actor.observation_dim)
    elev = torch.randn(4, actor.elevation_grid_x, actor.elevation_grid_y)
    invalid = torch.zeros(4, 1)
    with torch.no_grad():
        blind = actor(history)
        dropped = actor(history, elev, invalid)
    return float((blind - dropped).abs().max().item())


def verify_onnx_parity(actor: torch.nn.Module, onnx_path: Path) -> float | None:
    """若本机安装 onnxruntime，核验 ONNX 推理与 PyTorch 前向的最大绝对误差。"""
    try:
        import onnxruntime as ort
    except ModuleNotFoundError:
        return None
    session = ort.InferenceSession(str(onnx_path), providers=["CPUExecutionProvider"])
    history = torch.randn(3, actor.history_length * actor.observation_dim)
    elev = torch.randn(3, actor.elevation_grid_x, actor.elevation_grid_y)
    valid = torch.tensor([[1.0], [0.0], [1.0]], dtype=torch.float32)
    with torch.no_grad():
        expected = actor(history, elev, valid).numpy()
    outputs = session.run(
        ["actions"],
        {
            "obs_history": history.numpy(),
            "elevation_map": elev.numpy(),
            "vision_valid": valid.numpy(),
        },
    )[0]
    return float(abs(expected - outputs).max())


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="导出 Lite3 局部高程图视觉 SuperMimic 策略")
    parser.add_argument("checkpoint", type=Path, help="model_*.pt 检查点路径")
    parser.add_argument("output_dir", type=Path, help="导出目录（生成 policy.onnx / policy.pt / policy.json）")
    parser.add_argument("--iteration", type=int, default=None)
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    from src.tasks.locomotion.go2_supermimic.rl.deployment import checkpoint_actor, export_checkpoint

    args = parse_args(argv)
    paths = export_checkpoint(args.checkpoint, args.output_dir, iteration=args.iteration)
    checkpoint = torch.load(args.checkpoint.expanduser().resolve(), map_location="cpu", weights_only=False)
    actor, _ = checkpoint_actor(checkpoint)
    if getattr(actor, "uses_elevation", False):
        fallback_err = verify_blind_fallback(actor)
        print(f"[INFO] Blind fallback max abs diff (vision_valid=0): {fallback_err:.3e}")
        if fallback_err > 1e-6:
            raise RuntimeError(f"Blind fallback parity check failed: {fallback_err}")
        onnx_err = verify_onnx_parity(actor, paths["onnx"])
        if onnx_err is not None:
            print(f"[INFO] ONNXRuntime parity max abs diff: {onnx_err:.3e}")
            if onnx_err > 1e-4:
                raise RuntimeError(f"ONNX parity check failed: {onnx_err}")
    print(f"[INFO] Exported policy artifacts: {paths}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
