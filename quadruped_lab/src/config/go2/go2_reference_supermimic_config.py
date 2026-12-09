# Copyright (c) 2026-2027 zh
"""内容：声明指定Go2参考模型、混合专家策略、HIM命令及二十一项速度奖励。"""

from dataclasses import dataclass
import math

from agents.supermimic.config import SuperMimicConfig
from src.config.base.base_config import BaseConfig
from src.assets.robots.lite3.constants import JOINT_NAMES, LEGACY_SHANK_COLLISION_RADIUS_M


class Go2ReferenceCfg(BaseConfig):
    """新训练默认；原论文没有本配置所需的 Go2 动作库先验。"""

    algorithm = "moe_history"

    @dataclass
    class algo(SuperMimicConfig):
        """本机器人的实际训练配方；驱动策略参数在runner.driver中维护。"""

        # ---------- 采集与回放 ----------
        replay_capacity: int = 1000
        collect_steps: float = 2.5  # 每轮平均真实控制步，2／3步交替。
        wm_prioritized_frac: float = 0.25
        wm_archive_frac: float = 0.25
        archive_size: int = 100000
        archive_keep_prob: float = 0.02

        # ---------- 世界模型与想象 ----------
        wm_hidden: tuple[int, ...] = (1024, 1024, 1024)
        wm_window: int = 8
        wm_batch: int = 2048
        wm_updates: int = 5
        imag_batch: int = 2048
        horizon: int = 32
        gamma: float = 0.99
        lam: float = 0.95

        # ---------- 策略与价值网络 ----------
        actor_hidden: tuple[int, ...] = (512, 256, 128)
        critic_hidden: tuple[int, ...] = (512, 256, 128)
        moe_expert_num: int = 8
        moe_hidden: tuple[int, ...] = (512, 256, 128)
        moe_latent_dim: int = 32  # 另附3维当前机身线速度，不参与潜特征L2归一化。
        velocity_loss_coef: float = 1.0  # 真实同一时刻机身线速度的MSE监督权重。

        # ---------- 优化与排期 ----------
        learning_rate: float = 4e-4
        actor_lr_scale: float = 4.0
        actor_optimizer: str = "muon_adam"
        wm_optimizer: str = "muon_adam"
        muon_weight_decay: float = 0.1
        warmup_iterations: int = 0
        wm_rewarmup_iterations: int = 1500
        critic_warmup_iterations: int = 500
        actor_ramp_iterations: int = 1000
        lr_decay_iterations: int = 30000
        lr_final_frac: float = 0.03
        critic_epochs: int = 5
        critic_minibatches: int = 4
        grad_clip: float = 1.0
        grad_clip_element: float = 0.1

        # ---------- 探索噪声 ----------
        action_noise: float = 0.3  # 采用本项目消融配方；标准差为动作缩放前单位，论文表A.5默认0.1。
        collect_det_frac: float = 0.25  # 各地形按比例分配无额外动作探索噪声的环境。

        # ---------- 编译与回滚 ----------
        compile_imagination: bool = True  # 编译想象单步、完整lambda-return与critic损失。
        compile_backend: str = "inductor"
        collapse_falls: float = 3.0
        collapse_interval: int = 50

    class env:
        """固定任务协议的维度、环境规模及回合预算。"""

        num_envs = 4096
        num_actions = 12
        scene_extent = 2.0
        seed = 0
        episode_length_s = 20.0
        num_obs_history = 5
        history_size = num_obs_history
        num_observations = 47
        num_obs = num_observations * num_obs_history
        num_privileged_obs = 262
        num_critic_obs = 262

    class experiment:
        """声明观测、世界模型输入与想象端接触来源。"""

        contact_source = "model"  # 想象端默认使用受监督接触概率；height可显式选择足高近似对照。
        wm_terrain_scan = True  # 关闭时只屏蔽世界模型扫描中的地形起伏。
        actor_phase = True  # 原45维末尾追加sin／cos，相位与步态奖励共用时钟。
        actor_foot_phase = False  # 可选追加四足各自的 sin／cos 参考时钟。
        lite3_shank_collision_radius_m = LEGACY_SHANK_COLLISION_RADIUS_M
        lite3_shank_foot_end_trim_m = 0.0  # 沿小腿碰撞胶囊轴缩回足侧端点的距离。

    class sim:
        """平地和粗糙地形共用的仿真预算；物理步长以秒计。"""

        nconmax = None
        njmax = 300
        broadphase = "nxn"
        solver = "cg"
        timestep = 0.005
        iterations = 10
        ls_iterations = 20
        ccd_iterations = 50  # 凸碰撞迭代上限；EPA临时显存随该值线性增长。

    class reset:
        """回合重置的位姿与速度扰动；不改变真实课程分配的出生地块。"""

        base_offset = {
            "pose_range": {"x": (-0.5, 0.5), "y": (-0.5, 0.5), "z": (0.01, 0.05),
                           "yaw": (-3.14, 3.14)},
            "velocity_range": {},
        }
        joint_offset = {"position_range": (0.0, 0.0), "velocity_range": (0.0, 0.0)}

    class viewer:
        """Go2跟随相机；距离以米计，角度以度计。"""

        distance = 1.5
        elevation = -10.0
        azimuth = 90.0

    class noise:
        """只扰动新生成的盲本体帧，历史帧不重复加噪。"""

        add_noise = True
        noise_level = 1.0

        class noise_scales:
            """对称均匀噪声的半幅，单位与对应观测相同。"""

            base_ang_vel = 0.2  # rad/s。
            projected_gravity = 0.05
            joint_pos = 0.01  # rad。
            joint_vel = 1.5  # rad/s。

    class runner:
        """本机器人的训练目标、保存节奏与执行预算；命令行可显式覆盖。"""

        max_iterations = 20000
        save_interval = 10000
        log_interval = 1
        metric_interval = 10  # 设备端汇总展示指标，每10轮回读并写TensorBoard。
        imag_microbatch = 4096
        critic_microbatch = 32768
        wm_compile = True  # 编译完整八步监督及损失。
        fused_adam = True
        cuda_graph = True  # CUDA默认捕获模型、actor和critic更新；CPU使用原执行方式。
        detailed_timing = False  # 可显式开启图外采样／更新细分，原有阶段计时继续保留。
        timing_interval = 1  # 正整数；图准备及首次阶段强制采样，其余按此轮数间隔记录。
        replay_history_storage = "frames"  # 默认压缩带噪历史；full保留完整存储作显式对照。
        wm_bf16 = True  # 世界模型MLP默认使用CUDA BF16，监督与想象一致。
        actor_bf16 = True  # 策略MLP默认使用CUDA BF16，MoE卷积仍为FP32。
        critic_bf16 = True  # 价值MLP默认使用CUDA BF16，输出与返回递推仍为FP32。
        enable_control_updates = True
        standing_zero_noise = True  # 站立命令采集关闭额外动作噪声，保留固定无噪声组。

        class bound_explore:
            """可选的真实采集偏置，验证与导出仍使用策略原始动作。"""

            fraction = 0.0
            blend = 0.0
            fade_iterations = (500, 2200)

        class driver:
            """外部策略在真实采集中代替当前策略行动，只贡献数据而不参与更新。"""

            policy = ""
            expert_policy = ""
            # 与参考 driver_frac=0.25 一致；未设置 policy 时该占比不生效。
            frac = 0.25
            expert_frac = 0.0
            fade_iterations = (1_000_000_000, 1_000_000_000)

    class control:
        """内置位置执行器对齐 legged_wbc_mjlab Go2；动作比例按关节类型显式设置。"""

        stiffness = dict.fromkeys(("HipX", "HipY", "Knee"), 20.0)
        damping = dict.fromkeys(("HipX", "HipY", "Knee"), 0.7)
        effort_limit = dict.fromkeys(("HipX", "HipY", "Knee"), 30.0)
        # 保留旧快照字段；内置位置执行器不使用直流电机的速度限制。
        velocity_limit = dict.fromkeys(("HipX", "HipY", "Knee"), 30.0)
        armature = {"HipX": 0.01, "HipY": 0.01, "Knee": 0.01}
        action_scales = {"HipX": 0.25, "HipY": 0.25, "Knee": 0.25}
        decimation = 4
        soft_joint_pos_limit_factor = 0.9
        delay_min_lag = 0
        delay_max_lag = 4
        delay_hold_prob = 0.5
        delay_update_period = 10

    class collision:
        foot_condim = 3
        body_condim = 1
        foot_priority = 1
        foot_friction = (1.0, 5e-3, 5e-4)
        solref = (0.01, 1.0)
        enable_self_collision = True

    class init_state:
        pos = [0.0, 0.0, 0.32]
        default_joint = {name: {"HipX": 0.0, "HipY": -1.0, "Knee": 1.8}[name.split("_")[1]]
                         for name in JOINT_NAMES}

    class terrain:
        """Ri-5036 HIM地形；难度采用Go2 HIM行走表现课程。"""

        mode = "flat"
        seed = None
        patch_size_m = (8.0, 8.0)
        core_rows = 6
        num_cols = 20  # 沿用参考配置；MjLab课程模式按十种子地形实际生成十列。
        outer_flat_width_m = 20.0
        max_init_level = 0
        curriculum = True
        high_stair_fraction = 0.0  # 各上行楼梯地形中专门采集L4、L5的环境比例。
        curriculum_iterations = 12000  # 保留旧配置字段；行走表现课程不使用该值。
        field_resolution_m = 0.02
        field_half_m = 6.5
        field_cache_dir = "logs/heightfields"
        scan_size_m = (1.2, 0.72)
        scan_resolution_m = 0.12

    class domain_randomization:
        """按指定Go2参考的MjLab基类随机化，不加入外力push。"""

        enabled = True
        friction_range = (0.3, 1.5)
        spin_friction_range = (1e-4, 2e-2)
        roll_friction_range = (1e-5, 5e-3)
        encoder_bias_range = (-0.015, 0.015)
        com_range = {"x": (-0.025, 0.025), "y": (-0.025, 0.025), "z": (-0.03, 0.03)}

    class commands:
        """HIM采样及heading反馈；新奖励评价body平移与world yaw。"""

        reference_steps_per_iteration = 1
        initial_ranges = ((-1.0, 1.0), (-1.0, 1.0), (-2.0, 2.0))
        stages = []
        zero_probability_start = 0.1
        zero_probability_end = 0.1
        zero_probability_iterations = 1
        resampling_time = (4.0, 12.0)
        heading_command = True
        heading_range = (-3.14, 3.14)
        heading_control_stiffness = 0.5
        rel_heading_envs = 1.0
        rel_standing_envs = 0.1
        rel_forward_envs = 0.05
        rel_flat_forward_envs = 0.0  # 平地子地形中专门采集纯前进的行走窗口比例。
        flat_forward_speeds = (0.30, 0.45, 0.60, 0.75, 0.85, 1.00)
        rel_pure_side_envs = 0.0  # 平地子地形非站立窗口内的纯侧移比例。
        pure_side_speeds = (0.15, 0.25, 0.30)  # 左右等概率的侧移速度幅值，米每秒。
        rel_fixed_straight_envs = 0.0  # 行走指令窗口中固定低速直行的比例。
        fixed_straight_speed = 0.30  # 固定直行的机身前向速度，米每秒。
        high_stair_straight_fraction = 0.0  # 固定 L4/L5 训练环境中采集正面入阶的回合比例。
        high_stair_straight_speeds = (0.50, 0.75, 1.00)  # 按回合等概率采样，米每秒。
        high_stair_straight_seconds = 5.0  # 入阶直行指令时长，之后恢复常规采样。
        high_stair_heading_feedback = False  # 专项回合沿楼梯 +X 轴保持航向。

    class reward:
        """机体系平移及指定HIM奖励；各项先返回奖励率。"""

        tracking_linear_frame = "body"
        body_ang_vel_frame = "body"  # 默认按HIM约束机身系xy角速度；heading可显式用于对照。
        tracking_linear_variance = 0.25
        tracking_angular_variance = 0.25
        flat_forward_velocity_error_scale = 0.10  # 平地前向速度误差归一化尺度，米每秒。
        front_riser_clearance_margin = 0.008  # 跨上升立面时相对新踏面的足底余量，米。
        front_riser_prelift_s = 0.0  # 前足接近立面时提前评分的支撑末段时长，秒。
        next_tread_body_corner_probes = False  # 在前壳和碰撞盒的左右角分别查询踏面。
        pose_tracking_gate = True  # 移动时以实际速度跟踪门控姿态奖励；站立保留原评分。
        fall_angle = math.radians(70)
        fall_softness_deg = 5.0
        stand_still_command_threshold = 0.1  # 命令平移模长加偏航绝对值不超过阈值时启用。
        foot_slip_command_threshold = 0.1  # 命令平移模长加偏航绝对值超过阈值时启用。
        stumble_ratio = 5.0  # 水平接触力超过竖直接触力绝对值的该倍数时判为绊脚。
        leg_collision_force_threshold = 1.0  # 任一腿部几何体对地接触力模严格超过该值时惩罚，N。
        hip_pos_command_threshold = 0.1  # 侧移及转向命令绝对值均不超过阈值时约束髋角。
        soft_landing_command_threshold = 0.1  # 命令平移模长加偏航绝对值超过阈值时约束落地力。

        class gait:
            """相位按来源足名配置；软接触只用于想象近似。"""

            period = 0.6
            speed_period_points = ()  # 可选 (前向速度绝对值, 周期秒数)，按速度线性插值。
            bound_switch_speeds = ()  # 可选 (回到 trot 的速度, 进入 bound 的速度)。
            bound_blend_s = 0.36
            train_fixed_bound = False  # 固定 bound 专项训练使用全部采集环境。
            bound_expected_mismatch = False  # 对软接触按伯努利失配概率评分。
            offsets = {"FR": 0.0, "FL": 0.5, "HR": 0.5, "HL": 0.0}
            stance_fraction = 0.56
            command_threshold = 0.1
            contact_height = 0.035  # 指定参考train.py稀有窗口采用的足端中心触地阈值，米。
            contact_softness = 0.005  # 想象接触过渡宽度，米；属于本次软化适配。
            swing_clearance_target = 0.035  # 摆动中点的小腿末端最低净空，米。

        class posture:
            walking_threshold = 0.1
            running_threshold = 1.5
            std_standing = {"HipX": 0.05, "HipY": 0.1, "Knee": 0.15}
            std_walking = {"HipX": 0.15, "HipY": 0.35, "Knee": 0.5}
            std_running = {"HipX": 0.15, "HipY": 0.35, "Knee": 0.5}

        class scales:
            track_linear_velocity = 2.0
            track_angular_velocity = 2.0
            flat_forward_velocity_error = 0.0
            front_riser_clearance_shortfall = 0.0
            first_riser_swing_shortfall = 0.0
            first_riser_body_shortfall = 0.0
            next_tread_front_foot_shortfall = 0.0
            next_tread_body_shortfall = 0.0
            high_stair_axis_alignment = 0.0
            is_terminated = -100.0  # 失败终止奖励率；想象端使用软失败概率，正常超时不罚。
            action_rate_l2 = -0.1
            joint_pos_limits = -10.0
            body_ang_vel = -0.05
            foot_gait = 0.5
            feet_air_time = 0.2
            swing_clearance_shortfall = 0.0
            front_swing_clearance = 0.0
            front_reach_shortfall = 0.0
            diagonal_contact_mismatch = 0.0
            bound_contact_mismatch = 0.0
            bound_swing_force = 0.0
            bound_stance_speed = 0.0
            pose = 0.5
            lin_vel_z = -2.0
            body_orientation_l2 = -0.2
            body_roll_bias = 0.0  # 持续侧倾的低通损失，平地定向对照启用。
            smoothness = -0.01
            stand_still = -2.0
            stand_still_joint_vel_l2 = -0.1  # 仅在站立命令下约束关节速度，权重是待训练验证的初值。
            foot_slip = -0.1
            joint_acc_l2 = -3.0e-7
            stumble = -0.1
            joint_torques_l2 = -2.0e-5
            leg_collision = -1.0
            angular_momentum = -0.025
            hip_pos = -1.0
            soft_landing = -3.0e-3
