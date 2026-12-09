# Lite3 C54 Straight 1000 部署包

模型来自 `lite3_period54_straight.l6tIXgPA` 的 `model_1000.pt`。它以原 C 组 `model_800.pt` 为续训起点，固定 0.54 秒步态周期，加强平地直行航向和横向漂移约束。本包共用同一份 ONNX，提供独立 MuJoCo 仿真和 DeepRobotics MotionSDK 部署。

| 文件 | 用途 |
|---|---|
| `lite3_c54_straight_1000.onnx` | 策略本体 |
| `policy_1000.json`、`task_config.json` | ONNX 接口信息、原始检查点校验值及训练配置 |
| `sim2sim/play.py` | 独立 MuJoCo ONNX 闭环，支持平地和台阶 |
| `install.sh`、`build_linux.sh`、`lite3_c54_straight_1000.patch` | 官方源码适配、Linux 编译与离线自检 |
| `onnx_verification.json`、`sim2sim_verification.json`、`sdk_verification.json` | 随包实测结果 |

## Sim2Sim 快速运行

Ubuntu 上解压，到包目录执行。Mac 上图形窗口用虚拟环境中的 `mjpython` 替换最后一行的 `python`。

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r sim2sim/requirements.txt
python sim2sim/play.py --speed 0.6
```

在 MuJoCo 窗口按 **W** 切换前进，**X** 将速度指令清零，**I / K** 每次调整 0.1 m/s。启动时处于零速站立。

```bash
python sim2sim/play.py --speed 0.75 --step-cm 18
python sim2sim/play.py --headless --speed 1.0 --seconds 15
```

`--step-cm` 支持 0、15、18、21、24。台阶场景有六级等高台阶，踏面深度 25 cm，形成连续上楼和顶层平台。独立仿真使用训练方的机器人 MJCF、名义 PD 和力矩限制，物理步长 5 ms，控制步长 20 ms。其地形、接触和动作延迟与 GPUFree 的 MJLab 批量地形评估不同。

## 安装到官方 Lite3 SDK

本包锁定官方源码提交 `c2432945161d38fec8633a997ce5f9f0dc8c5ec2`，适用于同一版本的接口代码及 SDK 库。安装器验证提交并把策略放到 `policy/ppo/lite3_c54_straight_1000.onnx`。只初始化官方 MuJoCo 所需的模型子模块。 [官方部署手册](https://github.com/DeepRoboticsLab/Lite3_rl_deploy/blob/c2432945161d38fec8633a997ce5f9f0dc8c5ec2/README.md)

```bash
sha256sum -c SHA256SUMS
deploy_repo="$HOME/Lite3_rl_deploy_c54"
git clone https://github.com/DeepRoboticsLab/Lite3_rl_deploy.git "$deploy_repo"
git -C "$deploy_repo" switch --detach c2432945161d38fec8633a997ce5f9f0dc8c5ec2
git -C "$deploy_repo" submodule update --init -- third_party/deep_robotics_model
bash ./install.sh "$deploy_repo"
```

补丁使用官方状态机和 MotionSDK，移除了 Linux 仿真构建对可选崩溃回溯库 `backward.hpp` 与 `libdw` 的依赖。

### 官方软件栈的 Sim2Sim 入口

在 Ubuntu x86 执行构建，脚本会自动执行 `--check-policy`。

```bash
bash ./build_linux.sh "$deploy_repo" sim
python3 -m pip install 'numpy<2' mujoco colorama
```

在两个终端分别执行。

```bash
cd "$HOME/Lite3_rl_deploy_c54/interface/robot/simulation"
python3 mujoco_simulation.py
```

```bash
cd "$HOME/Lite3_rl_deploy_c54/build-c54-sim"
./rl_deploy
```

在控制终端使用官方键位 **Z** 站立，**C** 进入 RL，**W/A/S/D** 平移，**Q/E** 转向，**R** 切换关节阻尼。接入 Xbox 手柄时按官方手册操作。此入口使用官方仿真器的场景和 UDP 状态接口。

### Lite3 ARM 运动主机的 Sim2Real 入口

把包传到运动主机，按上面的固定版本流程安装，或把已安装的完整官方源码目录传到运动主机。在主机上按官方手册配置 MotionSDK 网络和 Retroid 手柄。准备 CMake、编译器和官方仓库带的 ARM ONNX Runtime 及 MotionSDK 库。

```bash
bash ./build_linux.sh "$HOME/Lite3_rl_deploy_c54" arm
cd "$HOME/Lite3_rl_deploy_c54/build-c54-arm"
./rl_deploy --check-policy
```

看到 `Policy validation passed. No robot interface opened.` 后，再在平地防跌落工位启动 `./rl_deploy`。先用 **Y** 站立，摇杆回中后按 **A** 进入 RL。在进入 RL 后先验证零速与**同时按下两根摇杆切到阻尼**，然后短程低速试走。首次 RL 接管有 0.8 秒零速过渡。上机前确认机器人版本的关节方向和 IMU 单位与官方 MotionSDK 匹配。

### 部署接口

- 输入 `obs_history` 为 FP32 `[batch, 245]`，5 帧按旧到新排列。每帧 49 维包含机身角速度、重力投影、关节位置偏差、关节速度、前一帧原始动作、速度指令、步态相位和相对航向。归一化封装在 ONNX 内。
- 关节顺序为 FL、FR、HL、HR，每腿 HipX、HipY、Knee。输出 `actions` 为 `[batch, 12]`。关节位置目标 `q0 + 0.25 × actions` 按关节限位裁剪，每腿 `q0 = [0, -1.0, 1.8] rad`，`Kp=20`，`Kd=0.7`。
- 策略 50 Hz，每个步态周期 27 个控制步。航向误差来自陀螺仪积分，前向纯直行指令达到 0.55 m/s 时启用，站立时也保持该观测。主动侧移或转向时重置参考。策略直接输出关节动作，控制器不改写航向速度指令。
- 官方仿真前进指令幅值上限 1.0 m/s，ARM 真机默认 0.8 m/s。手柄死区 4%。首次站立接管、阻尼退出与通信中断表现需在目标机器确认。

## 验证范围

- 353 组 FP32 PyTorch / ONNX Runtime 输入最大动作绝对误差 `3.34e-6`。
- 独立 MuJoCo 单次平地回放在 0.30～1.0 m/s 的六档都完成了 8 秒起走和停步。1.0 m/s 指令下的稳态均速为 0.976 m/s。
- 0.75 m/s 单次台阶试跑中，机身到达 15、18、21 cm 场景的顶层平台，24 cm 停在前段。测试只记录通行和姿态，碰撞持续时间未计入。
- 官方 Linux x86 仿真和 SDK 两个构建分支均通过离线策略自检。每个分支还与 Python 参考对照了 180 帧历史输入序列。
- 独立 MuJoCo 闭环和官方 C++ 离线自检分别通过。官方 UDP 图形联调、ARM 编译和实机行走待目标环境验证。

重新导出需要将原 `.pt` 与对应 `task_config.json` 放在一起，并把带 `agents/supermimic` 的训练源码目录加入 `PYTHONPATH`。`export_onnx.py` 的参数依次是检查点路径和输出目录。

仓库版本另附 `model_1000_playback.pt`，可在 MJLab 直接回放。训练方式、检查点比较及回放命令见 [0.54 秒直行续训说明](../../quadruped_lab/tools/lite3_height/README-c54.md)。
