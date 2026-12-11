# Copyright (c) 2026-2027 zh
"""内容：提供可微局部高程图采样、台阶 Sim2Real 退化及异步帧保持流，供采集与 32 步想象复用。"""

from __future__ import annotations

from dataclasses import dataclass
import math

import torch
import torch.nn.functional as F
from torch import Tensor


@dataclass(frozen=True)
class ElevationConfig:
    """机身偏航系局部高程图网格、可微开关及台阶 Sim2Real 退化参数。"""

    enabled: bool = False
    x_bounds: tuple[float, float] = (-0.36, 0.84)
    y_bounds: tuple[float, float] = (-0.30, 0.30)
    resolution_m: float = 0.04
    latent_dim: int = 32
    height_clip_m: float = 1.2
    sensor_grad: bool = True
    refresh_range: tuple[int, int] = (3, 5)
    edge_shift_m: float = 0.02
    edge_blur_prob: float = 0.5
    z_bias_m: float = 0.015
    noise_std_m: float = 0.008
    hole_prob: float = 0.08
    dropout_prob: float = 0.12
    odom_xy_drift_m: float = 0.015

    def __post_init__(self):
        if not isinstance(self.enabled, bool):
            raise ValueError("ElevationConfig.enabled must be a boolean")
        if not isinstance(self.sensor_grad, bool):
            raise ValueError("ElevationConfig.sensor_grad must be a boolean")
        if (isinstance(self.resolution_m, bool) or not isinstance(self.resolution_m, (int, float))
                or not math.isfinite(self.resolution_m) or self.resolution_m <= 0.0):
            raise ValueError("ElevationConfig.resolution_m must be finite and positive")
        for name in ("x_bounds", "y_bounds"):
            bounds = tuple(getattr(self, name))
            if (len(bounds) != 2 or any(isinstance(v, bool) or not isinstance(v, (int, float)) or not math.isfinite(v)
                                        for v in bounds) or bounds[0] >= bounds[1]):
                raise ValueError(f"ElevationConfig.{name} must be an ordered finite pair")
            span = bounds[1] - bounds[0]
            steps = round(span / self.resolution_m)
            if steps < 1 or abs(steps * self.resolution_m - span) > 1e-5:
                raise ValueError(f"ElevationConfig.{name} span must be an integer multiple of resolution_m")
            object.__setattr__(self, name, (float(bounds[0]), float(bounds[1])))
        if isinstance(self.latent_dim, bool) or not isinstance(self.latent_dim, int) or self.latent_dim < 1:
            raise ValueError("ElevationConfig.latent_dim must be a positive integer")
        if (isinstance(self.height_clip_m, bool) or not isinstance(self.height_clip_m, (int, float))
                or not math.isfinite(self.height_clip_m) or self.height_clip_m <= 0.0):
            raise ValueError("ElevationConfig.height_clip_m must be finite and positive")
        refresh = tuple(self.refresh_range)
        if (len(refresh) != 2 or any(isinstance(v, bool) or not isinstance(v, int) for v in refresh)
                or refresh[0] < 1 or refresh[0] > refresh[1]):
            raise ValueError("ElevationConfig.refresh_range must be an ordered pair of integers >= 1")
        object.__setattr__(self, "refresh_range", (int(refresh[0]), int(refresh[1])))
        for name in ("edge_shift_m", "z_bias_m", "noise_std_m", "odom_xy_drift_m"):
            value = getattr(self, name)
            if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value) or value < 0.0:
                raise ValueError(f"ElevationConfig.{name} must be finite and nonnegative")
        for name in ("edge_blur_prob", "hole_prob", "dropout_prob"):
            value = getattr(self, name)
            if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value) or not 0.0 <= value <= 1.0:
                raise ValueError(f"ElevationConfig.{name} must be finite and within [0, 1]")

    @property
    def grid_x(self) -> int:
        return round((self.x_bounds[1] - self.x_bounds[0]) / self.resolution_m) + 1

    @property
    def grid_y(self) -> int:
        return round((self.y_bounds[1] - self.y_bounds[0]) / self.resolution_m) + 1

    @property
    def grid_shape(self) -> tuple[int, int]:
        return (self.grid_x, self.grid_y)

    @property
    def num_points(self) -> int:
        return self.grid_x * self.grid_y

    def make_local_grid(self, device: torch.device | str = "cpu", dtype: torch.dtype = torch.float32) -> Tensor:
        """生成机身偏航系 [H, W, 2] 局部查询网格，第一维沿前向 x，第二维沿左侧 y。"""
        xs = torch.linspace(self.x_bounds[0], self.x_bounds[1], self.grid_x, device=device, dtype=dtype)
        ys = torch.linspace(self.y_bounds[0], self.y_bounds[1], self.grid_y, device=device, dtype=dtype)
        gx, gy = torch.meshgrid(xs, ys, indexing="ij")
        return torch.stack((gx, gy), dim=-1)


@dataclass
class ElevationStreamState:
    """高程图异步流状态；全部为固定形状张量，可直接参与 torch.compile 与 CUDA Graph。"""

    latched_map: Tensor          # [B, H, W]
    latched_base_height: Tensor  # [B]
    vision_valid: Tensor         # [B, 1]
    steps_since_refresh: Tensor  # [B]
    refresh_period: Tensor       # [B]
    z_bias: Tensor               # [B, 1, 1]
    xy_bias: Tensor              # [B, 2]
    edge_mode: Tensor            # [B, 1, 1]
    blur_weight: Tensor          # [B, 1, 1]


def sample_elevation_grid(
    position: Tensor,
    yaw: Tensor,
    base_height: Tensor,
    surface_height_fn,
    local_grid_xy: Tensor,
    *,
    height_clip_m: float = 1.2,
    xy_offset: Tensor | None = None,
    sensor_grad: bool = True,
) -> Tensor:
    """按机身偏航与位置在连续地形表面上采样局部高程图，保持与 terrain_scan 相同的高度约定。

    返回形状 [B, H, W]，元素值为 base_height + clamp(z_ground(base_xy) - z_ground(grid_xy), -clip, clip)，
    即机身到下方地面的相对高度（单位：米）；台阶升高时数值变小，跌落时数值变大。
    """
    pos_xy = position[:, :2]
    yaw_angle = yaw
    height = base_height
    if not sensor_grad:
        pos_xy = pos_xy.detach()
        yaw_angle = yaw_angle.detach()
    origin_xy = pos_xy if xy_offset is None else (pos_xy + xy_offset)
    gx = local_grid_xy[..., 0]
    gy = local_grid_xy[..., 1]
    cos_y = yaw_angle.cos()[:, None, None]
    sin_y = yaw_angle.sin()[:, None, None]
    qx = cos_y * gx - sin_y * gy + origin_xy[:, 0, None, None]
    qy = sin_y * gx + cos_y * gy + origin_xy[:, 1, None, None]
    batch, grid_h, grid_w = qx.shape
    query_xy = torch.stack((qx, qy), dim=-1).reshape(batch, grid_h * grid_w, 2)
    ground_at_grid = surface_height_fn(query_xy).reshape(batch, grid_h, grid_w)
    ground_under_base = surface_height_fn(pos_xy)[:, None, None]
    relief = (ground_under_base - ground_at_grid).clamp(-height_clip_m, height_clip_m)
    return height[:, None, None] + relief


def degrade_elevation_map(
    raw_map: Tensor,
    config: ElevationConfig,
    *,
    z_bias: Tensor,
    edge_mode: Tensor,
    blur_weight: Tensor,
) -> Tensor:
    """对高程图施加台阶 Sim2Real 退化：棱边形态学圆化/模糊、z 偏置、空间相关噪声及随机空洞插补。"""
    x = raw_map.unsqueeze(1)  # [B, 1, H, W]
    dilated = F.max_pool2d(x, kernel_size=3, stride=1, padding=1)
    eroded = -F.max_pool2d(-x, kernel_size=3, stride=1, padding=1)
    smoothed = F.avg_pool2d(x, kernel_size=3, stride=1, padding=1)
    mode = edge_mode.unsqueeze(1)
    morph = torch.where(mode >= 0.0, x + mode * (dilated - x), x + (-mode) * (eroded - x))
    rounded = morph + blur_weight.unsqueeze(1) * (smoothed - morph)
    if config.noise_std_m > 0.0:
        white = torch.randn_like(rounded)
        # 空间相关低频噪声与独立像素噪声混合，方差按 RMS 近似归一到 noise_std_m。
        correlated = F.avg_pool2d(white, kernel_size=3, stride=1, padding=1)
        noise = (1.5 * correlated + 0.5 * white) * (config.noise_std_m / 0.70710678)
        rounded = rounded + noise
    degraded = rounded + z_bias.unsqueeze(1)
    if config.hole_prob > 0.0:
        holes = torch.rand_like(degraded) < config.hole_prob
        neighbor_fill = F.avg_pool2d(degraded, kernel_size=3, stride=1, padding=1)
        degraded = torch.where(holes, neighbor_fill, degraded)
    return degraded.squeeze(1)


class ElevationStream:
    """管理采集与想象展开中的高程图采样、异步帧保持、Sim2Real 退化与视觉丢帧掩码。"""

    def __init__(self, task, config: ElevationConfig, device: torch.device | str | None = None):
        self.task = task
        self.config = config
        self.device = torch.device(device if device is not None else getattr(task, "device", "cpu"))
        self.local_grid_xy = config.make_local_grid(device=self.device)

    def _grid_for(self, reference: Tensor) -> Tensor:
        if self.local_grid_xy.device != reference.device or self.local_grid_xy.dtype != reference.dtype:
            self.local_grid_xy = self.local_grid_xy.to(device=reference.device, dtype=reference.dtype)
        return self.local_grid_xy

    def sample_clean(self, state, *, xy_offset: Tensor | None = None, sensor_grad: bool | None = None) -> Tensor:
        """从任务连续地形采样未加噪的局部高程图。"""
        use_grad = self.config.sensor_grad if sensor_grad is None else sensor_grad
        position = self.task.world_position(state)
        yaw = self.task.yaw(state)
        base_height = self.task.base_height(state)
        grid = self._grid_for(position)
        return sample_elevation_grid(
            position, yaw, base_height, self.task.surface_height, grid,
            height_clip_m=self.config.height_clip_m, xy_offset=xy_offset, sensor_grad=use_grad,
        )

    def _sample_episode_params(self, batch: int, device: torch.device, dtype: torch.dtype, *,
                               noisy: bool, randomize_phase: bool):
        cfg = self.config
        low, high = cfg.refresh_range
        if noisy and high > low:
            refresh_period = torch.randint(low, high + 1, (batch,), device=device, dtype=torch.int64)
        else:
            refresh_period = torch.full((batch,), low if noisy else 1, device=device, dtype=torch.int64)
        if noisy and randomize_phase:
            phase_frac = torch.rand((batch,), device=device, dtype=dtype)
            steps_since_refresh = (phase_frac * refresh_period.to(dtype)).floor().to(torch.int64)
            steps_since_refresh = torch.minimum(steps_since_refresh, refresh_period - 1)
        else:
            steps_since_refresh = torch.zeros((batch,), device=device, dtype=torch.int64)
        if noisy and cfg.z_bias_m > 0.0:
            z_bias = (2.0 * torch.rand((batch, 1, 1), device=device, dtype=dtype) - 1.0) * cfg.z_bias_m
        else:
            z_bias = torch.zeros((batch, 1, 1), device=device, dtype=dtype)
        if noisy and cfg.edge_shift_m > 0.0:
            xy_bias = (2.0 * torch.rand((batch, 2), device=device, dtype=dtype) - 1.0) * cfg.edge_shift_m
        else:
            xy_bias = torch.zeros((batch, 2), device=device, dtype=dtype)
        if noisy and cfg.edge_blur_prob > 0.0:
            active_blur = (torch.rand((batch, 1, 1), device=device, dtype=dtype) < cfg.edge_blur_prob).to(dtype)
            edge_mode = (2.0 * torch.rand((batch, 1, 1), device=device, dtype=dtype) - 1.0) * 0.35 * active_blur
            blur_weight = (0.15 + 0.35 * torch.rand((batch, 1, 1), device=device, dtype=dtype)) * active_blur
        else:
            edge_mode = torch.zeros((batch, 1, 1), device=device, dtype=dtype)
            blur_weight = torch.zeros((batch, 1, 1), device=device, dtype=dtype)
        if noisy and cfg.dropout_prob == 1.0:
            vision_valid = torch.zeros((batch, 1), device=device, dtype=dtype)
        elif noisy and cfg.dropout_prob > 0.0:
            vision_valid = (torch.rand((batch, 1), device=device, dtype=dtype) >= cfg.dropout_prob).to(dtype)
        else:
            vision_valid = torch.ones((batch, 1), device=device, dtype=dtype)
        return vision_valid, steps_since_refresh, refresh_period, z_bias, xy_bias, edge_mode, blur_weight

    def init_state(self, state, *, noisy: bool = True, randomize_phase: bool = False,
                   sensor_grad: bool | None = None) -> ElevationStreamState:
        """为一批环境或想象种子初始化高程图异步流状态。"""
        base_height = self.task.base_height(state)
        batch, device, dtype = base_height.shape[0], base_height.device, base_height.dtype
        vision_valid, steps_since_refresh, refresh_period, z_bias, xy_bias, edge_mode, blur_weight = (
            self._sample_episode_params(batch, device, dtype, noisy=noisy, randomize_phase=randomize_phase)
        )
        xy_offset = xy_bias
        if noisy and self.config.odom_xy_drift_m > 0.0:
            xy_offset = xy_offset + (2.0 * torch.rand((batch, 2), device=device, dtype=dtype) - 1.0) * self.config.odom_xy_drift_m
        raw = self.sample_clean(state, xy_offset=xy_offset, sensor_grad=sensor_grad)
        mapped = degrade_elevation_map(raw, self.config, z_bias=z_bias, edge_mode=edge_mode, blur_weight=blur_weight) if noisy else raw
        latched = mapped * vision_valid[:, :, None]
        return ElevationStreamState(
            latched_map=latched,
            latched_base_height=base_height,
            vision_valid=vision_valid,
            steps_since_refresh=steps_since_refresh,
            refresh_period=refresh_period,
            z_bias=z_bias,
            xy_bias=xy_bias,
            edge_mode=edge_mode,
            blur_weight=blur_weight,
        )

    def advance(self, state, previous: ElevationStreamState, *, noisy: bool = True,
                sensor_grad: bool | None = None) -> ElevationStreamState:
        """推进异步高程图一步：到刷新周期时重新采样退化图，其余步保持上一帧并随当前机身高度更新。"""
        base_height = self.task.base_height(state)
        batch, device, dtype = base_height.shape[0], base_height.device, base_height.dtype
        xy_offset = previous.xy_bias
        if noisy and self.config.odom_xy_drift_m > 0.0:
            xy_offset = xy_offset + (2.0 * torch.rand((batch, 2), device=device, dtype=dtype) - 1.0) * self.config.odom_xy_drift_m
        raw = self.sample_clean(state, xy_offset=xy_offset, sensor_grad=sensor_grad)
        fresh = (degrade_elevation_map(raw, self.config, z_bias=previous.z_bias,
                                       edge_mode=previous.edge_mode, blur_weight=previous.blur_weight)
                 if noisy else raw)
        next_steps = previous.steps_since_refresh + 1
        refresh = next_steps >= previous.refresh_period
        carried = previous.latched_map + (base_height - previous.latched_base_height)[:, None, None]
        updated_map = torch.where(refresh[:, None, None], fresh, carried) * previous.vision_valid[:, :, None]
        updated_height = base_height
        updated_steps = torch.where(refresh, torch.zeros_like(next_steps), next_steps)
        return ElevationStreamState(
            latched_map=updated_map,
            latched_base_height=updated_height,
            vision_valid=previous.vision_valid,
            steps_since_refresh=updated_steps,
            refresh_period=previous.refresh_period,
            z_bias=previous.z_bias,
            xy_bias=previous.xy_bias,
            edge_mode=previous.edge_mode,
            blur_weight=previous.blur_weight,
        )

    @torch.no_grad()
    def step_collection(self, state, previous: ElevationStreamState, done: Tensor, *,
                        noisy: bool = True) -> ElevationStreamState:
        """采集热路径：先推进全体环境，再仅对结束回合的条目重采新回合高程退化参数与首帧。"""
        advanced = self.advance(state, previous, noisy=noisy, sensor_grad=False)
        if not done.any():
            return advanced
        fresh = self.init_state(state, noisy=noisy, randomize_phase=False, sensor_grad=False)
        done_1d = done.bool()
        done_2d = done_1d[:, None]
        done_3d = done_1d[:, None, None]
        return ElevationStreamState(
            latched_map=torch.where(done_3d, fresh.latched_map, advanced.latched_map),
            latched_base_height=torch.where(done_1d, fresh.latched_base_height, advanced.latched_base_height),
            vision_valid=torch.where(done_2d, fresh.vision_valid, advanced.vision_valid),
            steps_since_refresh=torch.where(done_1d, fresh.steps_since_refresh, advanced.steps_since_refresh),
            refresh_period=torch.where(done_1d, fresh.refresh_period, advanced.refresh_period),
            z_bias=torch.where(done_3d, fresh.z_bias, advanced.z_bias),
            xy_bias=torch.where(done_2d, fresh.xy_bias, advanced.xy_bias),
            edge_mode=torch.where(done_3d, fresh.edge_mode, advanced.edge_mode),
            blur_weight=torch.where(done_3d, fresh.blur_weight, advanced.blur_weight),
        )
