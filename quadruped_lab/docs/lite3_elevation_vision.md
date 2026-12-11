# Lite3 Elevation-Map Vision SuperMimic Framework

本分支在 Lite3 SuperMimic 中让策略读取局部高程图，用于检验可观测的踏面进深和棱边位置能否改善连续上台阶。可从 C54 或兼容的 A_fix 盲走检查点热启动，并使用真实值或模拟深度输入回放。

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
     - 深度相机丢帧或失效时（`vision_valid = 0`），视觉残差归零，推理使用当前检查点的本体主干。主干参数会随训练更新。

3. **32 步可微想象展开与台阶 Sim2Real 退化 (`elevation.py`, `imagine.py`, `runner.py`)**
   - **零 Replay 显存膨胀**：`Replay` 缓冲区不存原始高程图；采集与 32 步想象展开均直接由当前状态位姿 `(x, y, yaw, base_height)` 在 GPU `TerrainGeometry` 上实时采样。
   - **可微位姿重采样 (`sensor_grad=True`)**：32 步想象展开中每一步按想象预测的新位姿重采局部高程图并保留 `∂elevation / ∂(x, y, yaw, base_height)` 梯度；全张量固定形状设计兼容 `torch.compile` 与 `CudaGraphLearner`。
   - **台阶 Sim2Real 退化**：
     - 异步低频帧保持：每 `3–5` 个控制步（60–100 ms，对应 10–17 Hz 建图）刷新一次高程图，中间步保持旧帧并同步机身高度变化；
     - 立面棱边形态学圆化与 3×3 模糊（模拟相机在立面内角遮挡）；
     - 回合级 z 偏置（`±1.5 cm`）、XY 外参/棱边偏移（`±2.0 cm`）、帧级里程计 XY 漂移（`±1.5 cm`）、空间相关噪声（`±0.8 cm`）、随机空洞（`8%` 邻域均值填补）；
     - 默认 `8%` 回合遮蔽视觉（`vision_valid = 0`），让训练覆盖相机失效时的本体回退。

## 2. 核心文件清单

- `quadruped_lab/agents/supermimic/elevation.py`：`ElevationConfig`、`sample_elevation_grid`、`degrade_elevation_map`、`ElevationStream`
- `quadruped_lab/agents/supermimic/policy.py`：`TerrainEncoder`、`ElevationMoeActor` 及盲走热启动加载接口
- `quadruped_lab/agents/supermimic/imagine.py` / `learner.py` / `cuda_graph.py` / `runner.py`：32 步可微高程图展开、零 Replay 膨胀采集流与 C54 盲走检查点自动热启动
- `quadruped_lab/agents/supermimic/config.py` / `interfaces.py` / `export.py`：向后兼容配置、模型标识与三输入 ONNX/TorchScript 导出
- `scripts/lite3_train_elevation_vision.py`：视觉训练入口（支持 47/49 维 C54 热启动、同构空图对照与 `--dry-run-config`）
- `scripts/lite3_play_elevation_keyboard.py`：原生 MuJoCo 双窗口回放，可切换真值高程和模拟深度
- `src/tasks/locomotion/go2_supermimic/mdp/depth_elevation.py`：将米制轴向深度和采集时外参投影到当前机身航向对齐的高程图
- `scripts/lite3_eval_elevation_stairs.py`：复用楼梯诊断包，对 15 cm 阶高、18/25 cm 踏面做配对评估
- `scripts/lite3_export_elevation_onnx.py`：三输入 ONNX 导出与退化一致性校验脚本
- `tests/supermimic/test_elevation_vision.py`：覆盖采样可微性、Sim2Real 退化、零初始化等价性、`MuonAdam` 两步梯度流、32 步想象 BPTT、盲走热启动与导出的单元测试

## 3. 快速使用示例

```bash
# 1. 本地核验配置（不启动仿真器）
python3 scripts/lite3_train_elevation_vision.py --dry-run-config

# 2. 同一盲走权重续训，空图和真值高程只改变地图可用性
for mode in blind oracle perturbed; do
  python3 -u scripts/lite3_train_elevation_vision.py \
    --resume /path/to/A_fix/model_450.pt --enable-heading-49 \
    --training-map-source "$mode" --vision-reward-preset keep --stair-gait-scale 1.0 \
    --actor-lr-scale 1.0 --actor-ramp-iterations 1000 --aux-loss-coef 0 \
    --warmup-iterations 200 --iterations 450 --save-interval 450 \
    --seed 0 --run-name "$mode" --device cuda:0
done

# 3. 导出三输入 ONNX（obs_history, elevation_map, vision_valid -> actions）
python3 scripts/lite3_export_elevation_onnx.py \
  /path/to/vision_run/model_450.pt \
  /path/to/export_dir

# 4. 模拟深度双窗口回放；加 --check-only 可无界面自检
python3 scripts/lite3_play_elevation_keyboard.py /path/to/vision_run/model_450.pt \
  --map-source depth --speed 0.75 --terrain pyramid_stairs_inv_0 --level 5

# 5. 用原楼梯诊断包运行配对回放
python3 scripts/lite3_eval_elevation_stairs.py --diagnostics-dir /path/to/diagnostics/scripts \
  --experiment-dir /path/to/lite3-stair-stability \
  --policy source blind /path/to/A_fix/model_450.pt \
  --policy blind masked /path/to/blind/model_450.pt \
  --policy oracle oracle /path/to/oracle/model_450.pt \
  --policy oracle_masked masked /path/to/oracle/model_450.pt --output stairs.json
```

训练使用仿真地形，`perturbed` 在此基础上模拟延迟、偏差、棱边误差和掉图。回放的 `--map-source depth` 用机身前置模拟相机的射线生成 10 Hz 深度，将最近一帧按当前机身位置和航向重新投影。未知格在热力图中用灰色显示，策略暂用 0.30 m 名义距离填充。覆盖率低于 10% 或图龄超过 200 ms 时遮蔽整个视觉输入。相机默认在机身坐标 `(0.26, 0, 0.055) m`，向下 40°，这些参数可通过命令行覆盖。
