# Lite3 0.54 秒直行续训与第 1000 轮模型

从原 C 组 `model_800.pt` 以固定 0.54 秒 trot 热启动，再训练 5000 轮。前 200 轮为预热，第 1000 轮模型对应 800 次策略更新。训练里用于平地直行的侧向速度、偏航速度和航向偏差代价提高至 1.5 倍，即权重由 0.24、0.14、0.13 调为 0.36、0.21、0.195。沿用六档机身高度、PD 和姿态约束，并将停车和楼梯保护样本的参考动作更新为原 C 组输出。

## 平地结果

全程关闭外部航向修正。六档速度各测两种种子、四个初始环境，下表为各档试次中位数的等权平均。实际评估了三个续训检查点。

| 模型 | 平均横向偏移峰值 | 平均航向偏差峰值 |
| --- | ---: | ---: |
| 原 C 组 `model_800.pt` | 6.36 cm | 2.39° |
| 第 1000 轮 | **3.83 cm** | **1.08°** |
| 第 2500 轮 | 8.78 cm | 3.17° |
| 第 5000 轮 | 4.95 cm | 1.79° |

15 秒直行中，第 1000 轮把 0.30 m/s 的终点横向偏移从 67.4 降至 28.2 cm，把 0.45 m/s 的终点横向偏移从 85.3 降至 35.4 cm。1.0 m/s 下的航向偏差由 1.04° 降至 0.82°，终点横向偏移由 10.0 增至 14.3 cm。逐档数据和姿态检查见 [结果摘要](period54_results.json)。

## 回放与部署

在 `quadruped_lab` 下运行以下命令。按住 W 前进，松开停止，I/K 每次调整 0.1 m/s。用 `--check-only` 替换 `--keyboard` 可做无界面回放。将 `--mode candidate` 改成 `--mode C_original` 可回放原 C 组。

```bash
PYTHONPATH="$PWD" .venv/bin/python -Bu tools/lite3_height/lite3_view_gait_metrics.py \
  tools/lite3_height/playback_c54.json --mode candidate --vx 1.0 --keyboard --render-fps 20
```

仓库附有从第 1000 轮提取的 MJLab 回放权重，以及同一模型的 ONNX、独立 MuJoCo 仿真与官方 Lite3 MotionSDK 适配。回放权重包含策略和归一化统计。完整训练检查点另存于原训练环境。 [部署包与验证说明](../../../deploy/lite3_c54_straight_1000/README.md)

## 重跑续训和评估

在 `quadruped_lab` 下执行。把 `base_report` 指向原 C 组高度对照报告。报告中的 `checkpoints.C_600` 需要指向完整的原 C 组 `model_800.pt`，权重旁有相应 `task_config.json`。`anchors` 需要指向原保护样本文件。这两项路径支持相对于报告目录的路径。

```bash
base_report=/path/to/height_abc_report.json
run_dir=$(mktemp -d "$PWD/lite3_period54_straight.XXXXXXXX")
PYTHONPATH="$PWD" .venv/bin/python -Bu tools/lite3_height/lite3_period54_straight.py \
  "$base_report" "$run_dir"
```

脚本每 500 轮保存权重，对第 1000、2500、5000 轮运行六档配对回放，再用 15 秒直行复核所选模型。完整续训使用 CUDA。仿真报告会写入 `period54_straight_report.json`。
