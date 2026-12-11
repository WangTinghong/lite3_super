# Lite3 Elevation-Map Vision SuperMimic Framework

本分支 (`feat/lite3-elevation-vision`) 在原 Lite3 SuperMimic 盲走框架上新增了**解耦非对称局部高程图视觉分支**，用于解决无视觉条件下的多踏面宽度（18 cm vs 25 cm）步幅冲突、棱边前送不足与后立面卡脚问题，同时保留从既有盲走 C54 检查点（`model_1000.pt`）的无损热启动与部署端无视觉安全退化。

## 1. 算法架构改动

1. **非对称地形感知解耦**
   - **World Model & Critic & Analytic Reward**：继续使用干净无噪的 77 点真值地形扫描（`11×7`，12 cm 间距），确保想象动力学转移和价值监督目标不受真实相机噪声污染。
   - **MOE Actor (`supermimic_moe_elevation_v1`)**：在 50 Hz 5 帧本体历史（`5×47=235` 或 C54 航向 `5×49=245`）之外，并行接入机身偏航系局部高程图：
     - 网格范围：`x ∈ [-0.36 m, +0.84 m]`（31 点，覆盖后足工作空间至前方 3–4 阶踏面）× `y ∈ [-0.30 m, +0.30 m]`（16 点）
     - 空间分辨率：`4 cm`（`[B, 31, 16]`，共 496 点）
     - 高度约定：与 `terrain_scan` 一致，`base_height + clamp(z_ground(base_xy) - z_ground(grid_xy), -1.2, 1.2)`（单位：米）
     - 视觉有效标志：`vision_valid ∈ [0, 1]`（`[B, 1]`）

2. **轻量 FP32 `TerrainEncoder` + 零初始化残差融合 (`ElevationMoeActor`)**
   - `TerrainEncoder` 采用三层 `stride=2` 2D 卷积 + `Linear(flat, 32)` + `LayerNorm` + `ELU`（即使 `actor_bf16=True` 也固定以 FP32 运行），输出受 `vision_valid` 严格置零的 32 维地形潜特征 `e_terr`。
   - 拼接 `[e_terr, vision_valid]`（33 维）后，经三条**无偏置零初始化线性投影**（`gate_vision_proj`、`expert_vision_proj`、`actor_vision_proj`）分别以残差方式注入：
     1. MoE Router（门控网络首隐藏层），使路由根据前方台阶/平地形态切换专家；
     2. MoE Experts 共享骨干首隐藏层；
     3. 下游 Action MLP 首隐藏层。
   - **双保证**：
     - 从盲走 C54 `model_1000.pt` 热启动的第 0 步，动作、潜特征与速度估计与原盲走策略**逐元素完全等价**；
     - 训练完成后部署阶段若深度相机丢帧或失效（`vision_valid = 0`），三条无偏置投影输出严格为 `0`，**永久无损退化回本体盲走主干**。

3. **32 步可微想象展开与台阶 Sim2Real 退化 (`elevation.py`, `imagine.py`, `runner.py`)**
   - **零 Replay 显存膨胀**：`Replay` 缓冲区不存原始高程图；采集与 32 步想象展开均直接由当前状态位姿 `(x, y, yaw, base_height)` 在 GPU `TerrainGeometry` 上实时采样。
   - **可微位姿重采样 (`sensor_grad=True`)**：32 步想象展开中每一步按想象预测的新位姿重采局部高程图并保留 `∂elevation / ∂(x, y, yaw, base_height)` 梯度；全张量固定形状设计兼容 `torch.compile` 与 `CudaGraphLearner`。
   - **台阶 Sim2Real 退化**：
     - 异步低频帧保持：每 `3–5` 个控制步（60–100 ms，对应 10–17 Hz 建图）刷新一次高程图，中间步保持旧帧并同步机身高度变化；
     - 立面棱边形态学圆化与 3×3 模糊（模拟相机在立面内角遮挡）；
     - 回合级 z 偏置（`±1.5 cm`）、XY 外参/棱边偏移（`±2.0 cm`）、帧级里程计 XY 漂移（`±1.5 cm`）、空间相关噪声（`±0.8 cm`）、随机空洞（`8%` 邻域均值填补）；
     - `12%` 视觉随机丢帧（`vision_valid = 0`），训练期持续维护盲走保底能力。

## 2. 核心文件清单

- `quadruped_lab/agents/supermimic/elevation.py`：`ElevationConfig`、`sample_elevation_grid`、`degrade_elevation_map`、`ElevationStream`
- `quadruped_lab/agents/supermimic/policy.py`：`TerrainEncoder`、`ElevationMoeActor` 及盲走热启动加载接口
- `quadruped_lab/agents/supermimic/imagine.py` / `learner.py` / `cuda_graph.py` / `runner.py`：32 步可微高程图展开、零 Replay 膨胀采集流与 C54 盲走检查点自动热启动
- `quadruped_lab/agents/supermimic/config.py` / `interfaces.py` / `export.py`：向后兼容配置、模型标识与三输入 ONNX/TorchScript 导出
- `scripts/lite3_train_elevation_vision.py`：视觉训练入口（支持 47/49 维 C54 热启动、台阶步态时钟松绑与 `--dry-run-config`）
- `scripts/lite3_export_elevation_onnx.py`：三输入 ONNX 导出与退化一致性校验脚本
- `tests/supermimic/test_elevation_vision.py`：覆盖采样可微性、Sim2Real 退化、零初始化等价性、`MuonAdam` 两步梯度流、32 步想象 BPTT、盲走热启动与导出的单元测试

## 3. 快速使用示例

```bash
# 1. 本地核验配置（不启动仿真器）
python3 scripts/lite3_train_elevation_vision.py --dry-run-config

# 2. GPUFree 上从 C54 49 维盲走检查点热启动视觉训练（同预算示例）
python3 scripts/lite3_train_elevation_vision.py \
  --resume /path/to/c54/model_1000.pt \
  --enable-heading-49 \
  --iterations 500 \
  --save-interval 100 \
  --stair-gait-scale 0.38 \
  --dropout-prob 0.12 \
  --device cuda:0

# 3. 导出三输入 ONNX（obs_history, elevation_map, vision_valid -> actions）
python3 scripts/lite3_export_elevation_onnx.py \
  /path/to/vision_run/model_500.pt \
  /path/to/export_dir
```
