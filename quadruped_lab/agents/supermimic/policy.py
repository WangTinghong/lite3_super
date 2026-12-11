# Copyright (c) 2026-2027 zh
"""内容：提供含当前机身线速度估计的混合专家历史策略及价值网络。"""

from __future__ import annotations

from typing import Optional

import torch
import torch.nn.functional as F
from torch import Tensor, nn

from .elevation import ElevationConfig
from .world_model import RunningNorm


# ---------- 基础网络与混合专家 ----------

class Mlp(nn.Module):
    """使用ELU隐藏层和线性输出层的前馈网络。"""

    def __init__(self, dims, last_activation=False):
        super().__init__()
        layers, width = [], dims[0]
        for hidden_width in dims[1:-1]:
            layers.extend((nn.Linear(width, hidden_width), nn.ELU()))
            width = hidden_width
        layers.append(nn.Linear(width, dims[-1]))
        if last_activation:
            layers.append(nn.ELU())
        self.network = nn.Sequential(*layers)
        self.use_bf16 = False

    def _apply_network(self, values: Tensor, first_hidden_residual: Optional[Tensor] = None) -> Tensor:
        if first_hidden_residual is None:
            return self.network(values)
        hidden = values
        for index, layer in enumerate(self.network):
            hidden = layer(hidden)
            if index == 0:
                hidden = hidden + first_hidden_residual
        return hidden

    def forward(self, values: Tensor, first_hidden_residual: Optional[Tensor] = None) -> Tensor:
        if self.use_bf16:
            # 恢复 FP32 后再进入专家卷积、门控融合、归一化或任务计算。
            with torch.autocast("cuda", dtype=torch.bfloat16, cache_enabled=False):
                outputs = self._apply_network(values, first_hidden_residual)
            return outputs.float()
        return self._apply_network(values, first_hidden_residual)


class L2Norm(nn.Module):
    """只把混合后的潜特征投影到单位球面。"""

    def forward(self, values: Tensor) -> Tensor:
        return F.normalize(values, p=2.0, dim=-1)


class Experts(nn.Module):
    """共享骨干后按专家分组的 1x1 卷积，各专家输出参数互相独立。"""

    def __init__(self, expert_num, input_dim, backbone_hidden_dims, expert_hidden_dim, output_dim):
        super().__init__()
        self.expert_num = expert_num
        self.output_dim = output_dim
        self.backbone = Mlp([input_dim, *backbone_hidden_dims, expert_num * expert_hidden_dim], last_activation=True)
        self.experts = nn.Conv1d(expert_num * expert_hidden_dim, expert_num * output_dim,
                                 kernel_size=1, groups=expert_num)

    def forward(self, values: Tensor, first_hidden_residual: Optional[Tensor] = None) -> Tensor:
        shared = self.backbone(values, first_hidden_residual).unsqueeze(-1)
        outputs = self.experts(shared).squeeze(-1)
        return outputs.reshape(-1, self.expert_num, self.output_dim)


class MoE(nn.Module):
    """门控网络对全部专家的潜特征与速度输出使用同一组权重融合。"""

    def __init__(self, expert_num, input_dim, hidden_dims, output_dim):
        super().__init__()
        self.experts = Experts(expert_num, input_dim, hidden_dims[:-1], hidden_dims[-1], output_dim)
        self.gating_network = nn.Sequential(
            Mlp([input_dim, *hidden_dims[:-1], expert_num]), nn.Softmax(dim=-1))

    def forward(self, values: Tensor, gate_residual: Optional[Tensor] = None,
                expert_residual: Optional[Tensor] = None) -> tuple[Tensor, Tensor]:
        if gate_residual is None:
            weights = self.gating_network(values)
        else:
            logits = self.gating_network[0](values, gate_residual)
            weights = self.gating_network[1](logits)
        experts = self.experts(values, expert_residual)
        return torch.sum(weights.unsqueeze(-1) * experts, dim=1), weights


class StudentMoEEncoder(nn.Module):
    """历史融合后拆分潜特征与当前机身线速度，只归一化潜特征。"""

    def __init__(self, expert_num, input_dim, hidden_dims, latent_dim):
        super().__init__()
        self.latent_dim = latent_dim
        self.moe = MoE(expert_num, input_dim, hidden_dims, latent_dim + 3)
        self.normalization = L2Norm()

    def forward(self, history: Tensor, gate_residual: Optional[Tensor] = None,
                expert_residual: Optional[Tensor] = None) -> tuple[Tensor, Tensor, Tensor]:
        encoded, weights = self.moe(history, gate_residual, expert_residual)
        return self.normalization(encoded[:, :self.latent_dim]), encoded[:, self.latent_dim:], weights


class HistoryActor(nn.Module):
    """复用本体历史布局、双路归一化及策略参数接口，编码器由具体策略装配。"""

    def __init__(self, spec, observation_term_dims, latent_dim):
        super().__init__()
        if (not observation_term_dims or any(not isinstance(width, int) or isinstance(width, bool) or width < 1
                                            for width in observation_term_dims)
                or sum(observation_term_dims) != spec.observation_dim):
            raise ValueError("Observation term widths must be positive integers summing to observation_dim")
        self.observation_dim = spec.observation_dim
        self.history_length = spec.history_length
        self.action_dim = spec.action_dim
        self.latent_dim = latent_dim
        self.velocity_dim = 3
        self.history_order = "frame_major_oldest_first"
        self.input_order = "latent_body_velocity_current_frame"
        self.normalizer = RunningNorm(self.observation_dim * self.history_length)
        self.frame_normalizer = RunningNorm(self.observation_dim)

    def policy_normalizers(self):
        """导出与播放校验需要检查的归一化模块。"""
        return (self.normalizer, self.frame_normalizer)

    def policy_parameters(self):
        """想象目标与真实速度监督共同更新完整历史策略。"""
        return self.parameters()

    def framed(self, history: Tensor) -> Tensor:
        """接受[B,T,D]或展平的[B,T*D]；导出图传入展平历史，训练传入分帧历史。"""
        return history if history.dim() == 3 else history.reshape(-1, self.history_length, self.observation_dim)

    def flatten_history(self, history: Tensor) -> Tensor:
        """外部历史按帧排列（旧到新）；展平后即估计器的逐帧输入布局。"""
        return self.framed(history).reshape(-1, self.observation_dim * self.history_length)

    @torch.no_grad()
    def prepare_statistics(self, history: Tensor):
        """两套独立统计均以环境为样本轴，保留历史帧各位置的特征。"""
        history = self.framed(history)
        return (self.normalizer.prepare_update(self.flatten_history(history)),
                self.frame_normalizer.prepare_update(history[:, -1]))

    @torch.no_grad()
    def apply_statistics(self, statistics):
        """只提交本控制步已经统一校验的历史与当前帧统计。"""
        self.normalizer.apply_update(statistics[0])
        self.frame_normalizer.apply_update(statistics[1])

    @torch.no_grad()
    def update_statistics(self, history: Tensor):
        """独立入口即时校验；采集热路径通过准备／提交合并检查。"""
        statistics = self.prepare_statistics(history)
        if not torch.stack([item.finite for item in statistics]).all():
            raise FloatingPointError("Normalization data contains non-finite values")
        self.apply_statistics(statistics)


class MoeActor(HistoryActor):
    """盲本体 MoE 同时估计潜特征与当前机身线速度，保留原有策略梯度。"""

    uses_elevation: bool = False

    def __init__(self, spec, config, observation_term_dims):
        super().__init__(spec, observation_term_dims, config.moe_latent_dim)
        self.encoder = StudentMoEEncoder(
            config.moe_expert_num, self.observation_dim * self.history_length, tuple(config.moe_hidden),
            self.latent_dim)
        self.actor = Mlp([self.latent_dim + self.velocity_dim + self.observation_dim, *config.actor_hidden, self.action_dim])

    @torch.jit.export
    def encode(self, history: Tensor) -> tuple[Tensor, Tensor]:
        """从包含当前帧的历史估计潜特征与同一时刻的机身xyz线速度。"""
        flattened = history.reshape(-1, self.observation_dim * self.history_length)
        latent, velocity, _ = self.encoder(self.normalizer(flattened))
        return latent, velocity

    def forward(self, history: Tensor) -> Tensor:
        """部署仍只接收本体历史，真实速度不进入策略输入。"""
        flattened = history.reshape(-1, self.observation_dim * self.history_length)
        latent, velocity = self.encode(flattened)
        current = self.frame_normalizer(flattened[:, -self.observation_dim:])
        return self.actor(torch.cat((latent, velocity, current), -1))


class TerrainEncoder(nn.Module):
    """轻量 2D 卷积地形编码器（始终保持 FP32），视觉失效时严格输出零潜特征。"""

    def __init__(self, grid_shape: tuple[int, int], latent_dim: int = 32, height_clip_m: float = 1.2):
        super().__init__()
        self.grid_x, self.grid_y = int(grid_shape[0]), int(grid_shape[1])
        self.latent_dim = int(latent_dim)
        self.height_clip_m = float(height_clip_m)
        self.conv = nn.Sequential(
            nn.Conv2d(1, 16, kernel_size=3, stride=2, padding=1),
            nn.ELU(),
            nn.Conv2d(16, 32, kernel_size=3, stride=2, padding=1),
            nn.ELU(),
            nn.Conv2d(32, 32, kernel_size=3, stride=2, padding=1),
            nn.ELU(),
        )
        with torch.no_grad():
            probe = torch.zeros(1, 1, self.grid_x, self.grid_y)
            flat_dim = int(self.conv(probe).flatten(1).shape[-1])
        self.head = nn.Sequential(
            nn.Linear(flat_dim, self.latent_dim),
            nn.LayerNorm(self.latent_dim),
            nn.ELU(),
        )

    def forward(self, elevation_map: Tensor, vision_valid: Tensor) -> Tensor:
        batch = elevation_map.shape[0]
        scaled = (elevation_map.reshape(batch, 1, self.grid_x, self.grid_y) / self.height_clip_m).clamp(-2.0, 2.0)
        valid = vision_valid.reshape(batch, 1).to(dtype=scaled.dtype).clamp(0.0, 1.0)
        masked = scaled * valid.reshape(batch, 1, 1, 1)
        features = self.head(self.conv(masked).flatten(1))
        return features * valid


class ElevationMoeActor(MoeActor):
    """零初始化残差融合的视觉高程图 MoE Actor：支持从盲走 C54 无损热启动及无视觉严格退化。"""

    uses_elevation: bool = True
    VISION_SUBMODULE_PREFIXES = (
        "terrain_encoder.", "gate_vision_proj.", "expert_vision_proj.", "actor_vision_proj.", "terrain_aux_head.",
    )

    def __init__(self, spec, config, observation_term_dims):
        super().__init__(spec, config, observation_term_dims)
        elevation_cfg = config.elevation_config()
        self.elevation_config = ElevationConfig(
            enabled=True,
            x_bounds=elevation_cfg.x_bounds,
            y_bounds=elevation_cfg.y_bounds,
            resolution_m=elevation_cfg.resolution_m,
            latent_dim=elevation_cfg.latent_dim,
            height_clip_m=elevation_cfg.height_clip_m,
            sensor_grad=elevation_cfg.sensor_grad,
            refresh_range=elevation_cfg.refresh_range,
            edge_shift_m=elevation_cfg.edge_shift_m,
            edge_blur_prob=elevation_cfg.edge_blur_prob,
            z_bias_m=elevation_cfg.z_bias_m,
            noise_std_m=elevation_cfg.noise_std_m,
            hole_prob=elevation_cfg.hole_prob,
            dropout_prob=elevation_cfg.dropout_prob,
            odom_xy_drift_m=elevation_cfg.odom_xy_drift_m,
        )
        self.elevation_grid_x = self.elevation_config.grid_x
        self.elevation_grid_y = self.elevation_config.grid_y
        self.elevation_latent_dim = self.elevation_config.latent_dim
        self.terrain_encoder = TerrainEncoder(
            grid_shape=self.elevation_config.grid_shape,
            latent_dim=self.elevation_latent_dim,
            height_clip_m=self.elevation_config.height_clip_m,
        )
        vision_feature_dim = self.elevation_latent_dim + 1
        moe_first_hidden = int(config.moe_hidden[0])
        actor_first_hidden = int(config.actor_hidden[0])
        # 无偏置零初始化投影：第 0 步与盲走完全等价，且 vision_valid=0 时永久严格退化回盲走通路。
        self.gate_vision_proj = nn.Linear(vision_feature_dim, moe_first_hidden, bias=False)
        self.expert_vision_proj = nn.Linear(vision_feature_dim, moe_first_hidden, bias=False)
        self.actor_vision_proj = nn.Linear(vision_feature_dim, actor_first_hidden, bias=False)
        # 仅训练期使用的地形重建辅助头：从第 1 步起向 TerrainEncoder 提供无衰减几何梯度，不参与 ONNX 前向推理。
        self.terrain_aux_head = nn.Linear(self.elevation_latent_dim, int(config.elevation_aux_scan_dim))
        self.zero_init_vision_projections()

    def vision_parameters(self):
        """返回视觉编码器、三条残差投影及辅助头的全部参数，供独立高学习率组优化。"""
        for module in (self.terrain_encoder, self.gate_vision_proj, self.expert_vision_proj,
                       self.actor_vision_proj, self.terrain_aux_head):
            yield from module.parameters()

    def predict_terrain_scan(self, elevation_map: Tensor, vision_valid: Tensor) -> Tensor:
        """训练辅助任务：由带噪局部高程图重建机器人周围 77 点干净真值地形扫描。"""
        valid = vision_valid.reshape(-1, 1).to(dtype=elevation_map.dtype).clamp(0.0, 1.0)
        terrain_latent = self.terrain_encoder(elevation_map, valid)
        return self.terrain_aux_head(terrain_latent)

    @torch.no_grad()
    def zero_init_vision_projections(self) -> None:
        for projection in (self.gate_vision_proj, self.expert_vision_proj, self.actor_vision_proj):
            nn.init.zeros_(projection.weight)

    def can_warm_start_from_blind(self, blind_state: dict[str, Tensor]) -> bool:
        """检查盲走 MoeActor 权重是否与本体主干逐键逐形状完全匹配。"""
        current = self.state_dict()
        blind_keys = set(blind_state)
        expected_blind_keys = {key for key in current if not key.startswith(self.VISION_SUBMODULE_PREFIXES)}
        if blind_keys != expected_blind_keys:
            return False
        return all(current[key].shape == blind_state[key].shape for key in expected_blind_keys)

    @torch.no_grad()
    def load_blind_state_dict(self, blind_state: dict[str, Tensor]) -> None:
        """加载盲走检查点至本体主干，同时将三条视觉残差投影重置为零以保证起步无损。"""
        if not self.can_warm_start_from_blind(blind_state):
            raise ValueError("Blind actor checkpoint is incompatible with ElevationMoeActor proprioceptive backbone")
        missing, unexpected = self.load_state_dict(blind_state, strict=False)
        if unexpected or any(not key.startswith(self.VISION_SUBMODULE_PREFIXES) for key in missing):
            raise ValueError(f"Unexpected blind warm-start key mismatch: missing={missing}, unexpected={unexpected}")
        self.zero_init_vision_projections()

    def _vision_residuals(self, elevation_map: Optional[Tensor],
                          vision_valid: Optional[Tensor]) -> tuple[Optional[Tensor], Optional[Tensor], Optional[Tensor]]:
        if elevation_map is None or vision_valid is None:
            return None, None, None
        valid = vision_valid.reshape(-1, 1).to(dtype=elevation_map.dtype).clamp(0.0, 1.0)
        terrain_latent = self.terrain_encoder(elevation_map, valid)
        vision_features = torch.cat((terrain_latent, valid), dim=-1)
        return (self.gate_vision_proj(vision_features),
                self.expert_vision_proj(vision_features),
                self.actor_vision_proj(vision_features))

    @torch.jit.export
    def encode(self, history: Tensor, elevation_map: Optional[Tensor] = None,
               vision_valid: Optional[Tensor] = None) -> tuple[Tensor, Tensor]:
        """同时结合本体历史与可选局部高程图估计潜特征与机身线速度。"""
        flattened = history.reshape(-1, self.observation_dim * self.history_length)
        gate_res, expert_res, _ = self._vision_residuals(elevation_map, vision_valid)
        latent, velocity, _ = self.encoder(self.normalizer(flattened), gate_res, expert_res)
        return latent, velocity

    def forward(self, history: Tensor, elevation_map: Optional[Tensor] = None,
                vision_valid: Optional[Tensor] = None) -> Tensor:
        """部署接收 (obs_history, elevation_map, vision_valid)；后两者缺省或 valid=0 时严格退化为盲走。"""
        flattened = history.reshape(-1, self.observation_dim * self.history_length)
        gate_res, expert_res, actor_res = self._vision_residuals(elevation_map, vision_valid)
        latent, velocity, _ = self.encoder(self.normalizer(flattened), gate_res, expert_res)
        current = self.frame_normalizer(flattened[:, -self.observation_dim:])
        return self.actor(torch.cat((latent, velocity, current), -1), actor_res)


# ---------- 装配与价值网络 ----------

def make_actor(spec, config, observation_term_dims=None):
    """按明确模型标识装配混合专家历史策略或视觉高程图混合专家策略。"""
    if spec.model_id == "supermimic_moe_velocity_v1":
        return MoeActor(spec, config, observation_term_dims)
    if spec.model_id == "supermimic_moe_elevation_v1":
        return ElevationMoeActor(spec, config, observation_term_dims)
    raise ValueError(f"Unsupported policy model identifier: {spec.model_id}")


class Critic(nn.Module):
    def __init__(self, width: int, hidden):
        super().__init__()
        self.normalizer = RunningNorm(width)
        self.net = Mlp([width, *hidden, 1])

    def forward(self, features: Tensor) -> Tensor:
        return self.net(self.normalizer(features)).squeeze(-1)
