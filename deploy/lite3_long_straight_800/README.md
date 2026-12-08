# Lite3 Long Straight 800 真机部署包

本包由 `lite3_long_straight.cgfs0i68` 的 `model_800.pt` 导出，适配 DeepRobotics 官方 `Lite3_rl_deploy`。`policy_800.json` 记录输入、关节顺序和原始检查点 SHA-256。随包的 `task_config.json` 是训练快照，C++ 运行参数已在补丁中明确设置。

## 安装到官方源码

在 Ubuntu 解压后的部署包目录运行。可以在机器人运动主机上执行，也可以先在 Ubuntu 电脑上安装，再把完整源码目录传到运动主机。

```bash
sha256sum -c SHA256SUMS
repo="$HOME/Lite3_rl_deploy_long_straight"
git clone https://github.com/DeepRoboticsLab/Lite3_rl_deploy.git "$repo" &&
git -C "$repo" switch --detach c2432945161d38fec8633a997ce5f9f0dc8c5ec2 &&
git -C "$repo" submodule update --init --recursive &&
bash ./install.sh "$repo"
```

补丁从单独的文件 `policy/ppo/lite3_long_straight_800.onnx` 加载模型，保留官方提供的 `policy/ppo/policy.onnx`。如需由电脑上传仓库中的部署目录，从仓库根目录运行，并更换 SSH 用户名和运动主机地址。

```bash
scp -r deploy/lite3_long_straight_800 USER@ROBOT_HOST:~/
```

## Ubuntu x86 上的 MuJoCo 联调

按官方手册安装 `libdw-dev`、`backward.hpp` 和 MuJoCo Python 依赖。下面从官方源码目录执行。回放时使用官方模拟器与 `rl_deploy` 两个进程。 [DeepRobotics 固定版本部署手册](https://github.com/DeepRoboticsLab/Lite3_rl_deploy/blob/c2432945161d38fec8633a997ce5f9f0dc8c5ec2/README.md)

```bash
cd "$HOME/Lite3_rl_deploy_long_straight"
cmake -S . -B build-straight-sim -DBUILD_PLATFORM=x86 -DBUILD_SIM=ON -DSEND_REMOTE=OFF
cmake --build build-straight-sim -j2
(cd build-straight-sim && ./rl_deploy --check-policy)
```

分别从官方源码目录在两个终端启动。

```bash
(cd interface/robot/simulation && python3 mujoco_simulation.py)
```

```bash
(cd build-straight-sim && ./rl_deploy)
```

无 Xbox 手柄时，在 `rl_deploy` 终端用 `z` 站立、`c` 进入 RL、`w` 前进、`r` 切到阻尼。

## Lite3 ARM 运动主机

在已配置 MotionSDK 网络和 Retroid 手柄的运动主机上编译。模型路径相对于构建目录解析，自检和运行时都从该目录执行。

```bash
cd "$HOME/Lite3_rl_deploy_long_straight"
cmake -S . -B build-straight-arm -DBUILD_PLATFORM=arm -DBUILD_SIM=OFF -DSEND_REMOTE=OFF
cmake --build build-straight-arm -j2
(cd build-straight-arm && ./rl_deploy --check-policy)
```

出现 `Policy validation passed. No robot interface opened.` 表示程序在初始化机器人接口前完成 CPU 推理并退出。首次上机在平地防跌落工位，先验证零速、手柄阻尼退出和短程低速直行，再验证航向保持与落足。

```bash
(cd build-straight-arm && ./rl_deploy)
```

Retroid 手柄按 **Y** 站立，摇杆回中后按 **A** 进入 RL，**同时按下两根摇杆**切换到关节阻尼。首次接管有 0.8 秒零速过渡。

## 模型接口与控制

- `obs_history` 为 FP32 `[batch, 245]`，包含从旧到新排列的 5 帧。每帧 49 维，依次为机身角速度、机身重力投影、关节角偏差、关节速度、上一帧原始动作、速度指令、步态相位两列和相对航向两列。
- 最后两列为 `sin(e)`、`cos(e)-1`。`e` 为目标航向减当前航向，由 IMU 角速度在重力反方向上的投影积分得到。直行速度达到 0.55 m/s 时和零速站立时使用该观测。主动侧移或转向时重置航向参考。策略直接输出关节动作，C++ 不改写偏航速度指令来纠偏。
- 控制周期 20 ms，步态周期 0.54 s。关节序为 `FL、FR、HL、HR`，每腿为 `HipX、HipY、Knee`。位置目标为 `q0 + 0.25 × actions`，每腿 `q0 = [0, -1.0, 1.8] rad`，`Kp=20`，`Kd=0.7`。运动主机陀螺仪读数按官方 MotionSDK 单位将 deg/s 转为 rad/s。
- 仿真正向指令上限 1.0 m/s，真机包默认 0.8 m/s。侧移和偏航指令幅值各限于 0.8 m/s 和 0.8 rad/s。摇杆中心有 4% 死区。SDK 实际控制时序和完全失联时的行为需在目标工位实测。

## 验证范围

- ONNX Runtime CPU 1.22.0 与 FP32 PyTorch 比较了 353 组输入，最大动作绝对误差为 `2.44e-6`。包含零速、速度切换、相位和航向扰动。
- 在官方固定提交上验证了补丁安装与重复安装。C++ 推理入口的仿真和硬件编译分支各验证 180 帧历史序列，关节目标与 Python 参考最大差为 `5.96e-7 rad`，并检验了非有限陀螺仪输入的拒绝行为。
- 在 GPUFree 的 Linux x86 上编译了完整官方程序，并通过 `./rl_deploy --check-policy`。自检过程未初始化机器人接口。补丁按架构选择对应的 MotionSDK 库。
- 该策略在训练方平地仿真中已改善 15 秒直行横偏和躯干侧倾，但右后足落地后 100 ms 的力峰值偏高。官方 MuJoCo 闭环行走、ARM 实机和硬件安全机制仍需在目标环境验证。
