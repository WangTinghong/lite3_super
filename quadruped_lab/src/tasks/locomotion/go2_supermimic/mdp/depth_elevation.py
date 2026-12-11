# Copyright (c) 2026-2027 zh
"""将轴向深度投影到 Lite3 策略的局部高程网格。"""

from __future__ import annotations

import math

import numpy as np
from numpy.typing import ArrayLike, NDArray


def _grid_size(bounds: tuple[float, float], resolution: float) -> int:
    start, end = bounds
    span = end - start
    if not math.isfinite(span) or span <= 0.0:
        raise ValueError("Grid bounds must be finite and increasing")
    steps = round(span / resolution)
    if steps < 1 or not math.isclose(span, steps * resolution, rel_tol=0.0, abs_tol=1e-5):
        raise ValueError("Grid span must be an integer multiple of the resolution")
    return steps + 1


def _camera_intrinsics(intrinsics: ArrayLike) -> tuple[float, float, float, float, float]:
    matrix = np.asarray(intrinsics, dtype=np.float64)
    if matrix.shape == (4,):
        fx, fy, cx, cy = matrix
        skew = 0.0
    elif matrix.shape == (3, 3) and np.allclose(matrix[2], (0.0, 0.0, 1.0)) and matrix[1, 0] == 0.0:
        fx, fy, cx, cy, skew = matrix[0, 0], matrix[1, 1], matrix[0, 2], matrix[1, 2], matrix[0, 1]
    else:
        raise ValueError("Intrinsics must be an OpenCV matrix or the tuple (fx, fy, cx, cy)")
    if not np.isfinite(matrix).all() or fx <= 0.0 or fy <= 0.0:
        raise ValueError("Intrinsics must be finite with positive focal lengths")
    return fx, fy, cx, cy, skew


def project_depth(
    depth: ArrayLike,
    intrinsics: ArrayLike,
    world_from_optical: ArrayLike,
    base_position: ArrayLike,
    base_yaw: float,
    *,
    x_bounds: tuple[float, float] = (-0.36, 0.84),
    y_bounds: tuple[float, float] = (-0.30, 0.30),
    resolution: float = 0.04,
    height_clip: float = 1.2,
    max_depth: float = 3.0,
) -> tuple[NDArray[np.float32], NDArray[np.bool_]]:
    """将已去畸变的轴向深度（m）按最近网格中心汇聚，同格保留最高观测面。

    相机为 OpenCV 光学坐标（右、下、前），像素中心为零起始整数。
    外参对应深度采集时刻，机身位置和航向对应当前推理时刻。输出第一维沿
    重力对齐的机身前向，第二维沿左向。每格值为机身 z 减去表面 z，限幅后
    以米计，未观测格为 NaN。调用者负责排除机身自身的深度像素。
    """
    if not math.isfinite(resolution) or resolution <= 0.0:
        raise ValueError("Grid resolution must be finite and positive")
    if not math.isfinite(height_clip) or height_clip <= 0.0:
        raise ValueError("Height clip must be finite and positive")
    if not math.isfinite(max_depth) or max_depth <= 0.05:
        raise ValueError("Maximum depth must be finite and greater than 0.05 m")
    shape = (_grid_size(x_bounds, resolution), _grid_size(y_bounds, resolution))
    depth = np.asarray(depth, dtype=np.float64)
    base = np.asarray(base_position, dtype=np.float64)
    transform = np.asarray(world_from_optical, dtype=np.float64)
    if depth.ndim != 2 or depth.size == 0:
        raise ValueError("Depth must be a nonempty H×W image")
    if base.shape != (3,) or not np.isfinite(base).all() or not math.isfinite(base_yaw):
        raise ValueError("Base position and yaw must be finite")
    if (transform.shape != (4, 4) or not np.isfinite(transform).all()
            or not np.allclose(transform[3], (0.0, 0.0, 0.0, 1.0))):
        raise ValueError("world_from_optical must be a finite homogeneous 4×4 transform")
    rotation = transform[:3, :3]
    if not np.allclose(rotation.T @ rotation, np.eye(3), atol=1e-5) or np.linalg.det(rotation) <= 0.0:
        raise ValueError("world_from_optical must include a proper rotation")
    fx, fy, cx, cy, skew = _camera_intrinsics(intrinsics)

    rows, cols = np.nonzero((depth > 0.05) & (depth <= max_depth))
    forward = depth[rows, cols]
    down_ray = (rows - cy) / fy
    right_ray = (cols - cx - skew * down_ray) / fx
    points = np.column_stack((right_ray * forward, down_ray * forward, forward))
    relative = points @ rotation.T + (transform[:3, 3] - base)
    cos_yaw, sin_yaw = math.cos(base_yaw), math.sin(base_yaw)
    local_x = cos_yaw * relative[:, 0] + sin_yaw * relative[:, 1]
    local_y = -sin_yaw * relative[:, 0] + cos_yaw * relative[:, 1]
    index_x = (local_x - x_bounds[0]) / resolution + 0.5
    index_y = (local_y - y_bounds[0]) / resolution + 0.5
    inside = (index_x >= 0.0) & (index_x < shape[0]) & (index_y >= 0.0) & (index_y < shape[1])
    rows = index_x[inside].astype(np.intp)
    cols = index_y[inside].astype(np.intp)

    highest = np.full(shape, -np.inf, dtype=np.float64)
    np.maximum.at(highest, (rows, cols), relative[inside, 2])
    observed = np.isfinite(highest)
    elevation = np.full(shape, np.nan, dtype=np.float32)
    elevation[observed] = np.clip(-highest[observed], -height_clip, height_clip)
    return elevation, observed


def prepare_policy_map(
    elevation: ArrayLike,
    observed: ArrayLike,
    *,
    age_s: float,
    max_age_s: float = 0.20,
    min_coverage: float = 0.10,
    fill_height: float = 0.30,
) -> tuple[NDArray[np.float32], float]:
    """将可用格交给现有策略，未观测格填名义高度并以整图有效标志控制残差。"""
    elevation = np.asarray(elevation, dtype=np.float32)
    observed = np.asarray(observed, dtype=np.bool_)
    if elevation.ndim != 2 or not elevation.size or observed.shape != elevation.shape:
        raise ValueError("Elevation and observed mask must have the same nonempty H×W shape")
    if not math.isfinite(max_age_s) or max_age_s < 0.0 or not 0.0 <= min_coverage <= 1.0:
        raise ValueError("Maximum age and minimum coverage are outside their valid ranges")
    if not math.isfinite(fill_height) or abs(fill_height) > np.finfo(np.float32).max:
        raise ValueError("Fill height must be finite and representable as float32")
    result = np.full(elevation.shape, fill_height, dtype=np.float32)
    known = observed & np.isfinite(elevation)
    if not 0.0 <= age_s <= max_age_s or not known.any() or known.mean() < min_coverage:
        return result, 0.0
    result[known] = elevation[known]
    return result, 1.0
