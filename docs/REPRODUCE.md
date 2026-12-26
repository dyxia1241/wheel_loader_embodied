# 新平台一键配环境与全链路复现指南

> 面向换机后的开发者或新的 Agent：只看本仓库即可完整重建仿真环境，免重训复现 **阶段 2D（5/5 零违规 + 6 铲视频）**、**阶段 3A（45 场压测 39/45）**、**阶段 3B-v1 / 3B-v3（45 场压测均 40/45）** 与 **阶段 3C（ROS 2 Humble + 无头 Gazebo 纯 CPU 实时视觉闭环）**，也可从零重训全部模型。

---

## 0. 目录约定与系统前置

所有一键脚本默认在**同一个父目录**（例如 `~/manip_research`）下平铺三个目录，**无任何写死绝对路径**：

```text
<WORKSPACE>/
├── wheel_loader_ros2_gazebo/   # 本仓库（git clone）
├── IsaacLab/                   # 由 setup_environment.sh 自动克隆并创建 env_isaaclab/
└── env_act/                    # 由 setup_act_environment.sh 自动创建（纯视觉训练与推理）
```

**前置要求**：
- **系统**：Ubuntu 22.04 / 24.04 x86_64
- **GPU**：NVIDIA RTX 显卡（推荐 ≥12 GB 显存；默认脚本使用 CUDA 12.8 / 13.0 驱动）
- **包管理器**：[`uv`](https://docs.astral.sh/uv/getting-started/installation/)（`curl -LsSf https://astral.sh/uv/install.sh | sh`）
- **ROS 2 Humble（可选）**：仅在需要修改 `.xacro` 模型或运行 Gazebo 时需要；**纯 Isaac Lab 复现无需安装 ROS 2**（仓库已跟踪展开后的薄楔斗 URDF 与网格）。

---

## 1. 一键建环境与生成场景资产

```bash
mkdir -p ~/manip_research && cd ~/manip_research
git clone https://github.com/dyxia1241/wheel_loader_embodied.git wheel_loader_ros2_gazebo
cd wheel_loader_ros2_gazebo

# 1) 安装固定版本 Isaac Lab (commit 75e9c8ce) + Isaac Sim 6.1.0 + PyTorch 2.12 + rsl-rl-lib 5.5.1
./isaaclab/scripts/setup_environment.sh

# 2) 安装隔离的纯视觉策略环境 env_act (LeRobot 0.4.3 + PyTorch 2.7.1)
#    若新机器驱动不支持 CUDA 12.8，可改为 ACT_TORCH_BACKEND=cu124 或 cpu（仅推理）
./isaaclab/scripts/setup_act_environment.sh

# 3) 生成薄楔形斗 + 倒角颗粒的 USD 资产（纯 CPU，几秒完成）
./isaaclab/scripts/build_two_scoop_assets.sh
```

快速离线自检（纯 CPU，不启动 Isaac Sim；注意在 `isaaclab/` 子目录下执行，避免仓库同名目录遮蔽 `isaaclab` 包）：

```bash
cd isaaclab
../../env_act/bin/python tests/test_two_scoop_act.py
../../IsaacLab/env_isaaclab/bin/python tests/test_stage3_stress_suite.py
../../IsaacLab/env_isaaclab/bin/python tests/test_two_scoop_local_rl.py
../../IsaacLab/env_isaaclab/bin/python tests/test_two_scoop_modeling_and_planner.py
cd ..
```

---

## 2. 恢复核心权重与示范包（免重训直接复现 2D / 3A / 3B-v1 / 3B-v3 / 3C）

核心权重与示范包均托管在个人私有 Hugging Face 模型库 `dyxia1241/wheel-loader-embodied-stage2d`（共三份独立可移植压缩包，零软链、含 SHA-256 校验）：

1. **阶段 2D 权重包**（干净 5/5 与 3A 基线）：`wheel_loader_stage2d_5of5_bundle.tar.gz`（**244 MB**，SHA-256: `240a8d43974fe0f8cf73e38c887b11983835ce8dbfff66134b9cb1659dbf57a1`）
2. **阶段 3B-v1 权重包**（45 场压测最佳 40/45，均产率 58.07 + 52 铲三工况示范）：`wheel_loader_stage3b_v1_40of45_bundle.tar.gz`（**239 MB**，SHA-256: `55b6116a4a3d1a393ef047d50c2696cbe91bc8c254a5bd826654571184110e53`）
3. **阶段 3B-v3 轻量权重包**（单峰示范+仅视觉/里程增强消融，45 场压测 40/45，延迟/里程/视觉 30/30 零违规）：`wheel_loader_stage3b_v3_aug_only_40of45_bundle.tar.gz`（**67 MB**，SHA-256: `77132dc2b6170b8f1e7562eb5aa65deba740fcfacf5a869ef8a6fd651b4ecffc`）
4. **V7 W3 纯视觉 ACT 蒸馏全套包**（纯视觉 ACT 24/24 = 100% & 2,000 颗零样本 12/12 = 100% + 遮盲 ACT + 单步 BC 权重 + 144 集全墙面安全示教）：`wheel_loader_v7_w3_pure_vision_act_bundle.tar.gz`（**314 MB**，SHA-256: `56b35419139b431fb67de29f90d25b85badbf1b953af021503559533fe6bc694`）

在新机器仓库根目录执行：

```bash
cd ~/manip_research/wheel_loader_ros2_gazebo
../env_act/bin/hf auth login

# 1) 阶段 2D（5/5 基线 + 3A 压测基线）
../env_act/bin/hf download dyxia1241/wheel-loader-embodied-stage2d \
  wheel_loader_stage2d_5of5_bundle.tar.gz \
  wheel_loader_stage2d_5of5_bundle.tar.gz.sha256 \
  --local-dir .
sha256sum -c wheel_loader_stage2d_5of5_bundle.tar.gz.sha256
tar -xzf wheel_loader_stage2d_5of5_bundle.tar.gz

# 2) 阶段 3B-v1（40/45 压测最佳 + 多物理老师与 52 条多物理示范）
../env_act/bin/hf download dyxia1241/wheel-loader-embodied-stage2d \
  wheel_loader_stage3b_v1_40of45_bundle.tar.gz \
  wheel_loader_stage3b_v1_40of45_bundle.tar.gz.sha256 \
  --local-dir .
sha256sum -c wheel_loader_stage3b_v1_40of45_bundle.tar.gz.sha256
tar -xzf wheel_loader_stage3b_v1_40of45_bundle.tar.gz

# 3) 阶段 3B-v3（仅视觉/里程增强消融，40/45，延迟/里程/视觉 30/30 满分）
../env_act/bin/hf download dyxia1241/wheel-loader-embodied-stage2d \
  wheel_loader_stage3b_v3_aug_only_40of45_bundle.tar.gz \
  wheel_loader_stage3b_v3_aug_only_40of45_bundle.tar.gz.sha256 \
  --local-dir .
sha256sum -c wheel_loader_stage3b_v3_aug_only_40of45_bundle.tar.gz.sha256
tar -xzf wheel_loader_stage3b_v3_aug_only_40of45_bundle.tar.gz
```

解压后会自动就位到：
- `runs/two_scoop_act_rl_v17_4cyc_n10_clamp_rgb/`（阶段 2D 5/5 零违规纯机载视觉策略 `best.pt` + `training_report.json`）
- `runs/two_scoop_local_rl_v17/`（阶段 2D 特权 RL 老师 `model_120.pt` + `actor_inference.pt`）
- `runs/two_scoop_rl_v17_demos_4cyc/`（阶段 2D 13 组 × 4 铲共 52 条一次过示范数据）
- `runs/two_scoop_act_stage3b_dr_rgb/`（阶段 3B-v1 40/45 抗扰纯机载视觉策略 `best.pt` + `training_report.json`）
- `runs/two_scoop_local_rl_v18b_physdr/`（阶段 3B-v1 物理域随机化 RL 老师 `model_50.pt` + `actor_inference.pt`）
- `runs/two_scoop_rl_v18b_demos_stage3b_merged/`（阶段 3B-v1 52 条三工况自包含示范，已解引用为真实 `.npz`）
- `runs/two_scoop_act_v17_aug_only_rgb/`（阶段 3B-v3 仅视觉/里程增强消融策略 `best.pt` + `training_report.json`）

> 跨机路径兼容：`serve_two_scoop_act.py` 会自动把旧机器路径回退到 `training_report.json` 同目录的 `best.pt`，同时严格校验 SHA-256 哈希。

---

## 3. 复现核心实测（严格串行，避免双 GPU 进程争抢显存）

### A. 复现冻结 5 组未见场景闭环评测（目标：5/5、0 违规、均 56.2 块）

采用**纯 CPU 推理服务 + Isaac Lab RTX 仿真**双进程通过 `/tmp/*.sock` 通信，确保策略推理零显存占用且与仿真进程隔离：

```bash
cd ~/manip_research/wheel_loader_ros2_gazebo
SOCK=/tmp/wheel_loader_two_scoop_act_repro.sock
rm -f "$SOCK"

# 1) 后台拉起纯 CPU 视觉策略服务
../env_act/bin/python isaaclab/scripts/serve_two_scoop_act.py \
  --training-report runs/two_scoop_act_rl_v17_4cyc_n10_clamp_rgb/training_report.json \
  --socket "$SOCK" \
  --report /tmp/repro_5seed_server.json \
  --threads 4 &
SERVER_PID=$!

# 等待服务端就绪后跑 5 组冻结未见场景（默认 seeds 42 43 44 45 46，每局 2 铲）
sleep 3
../IsaacLab/env_isaaclab/bin/python isaaclab/scripts/eval_two_scoop_act.py \
  --socket "$SOCK" \
  --output /tmp/repro_5seed_eval.json

wait "$SERVER_PID"
```

### B. 复现连续 6 铲带车顶画中画展示视频（场景 43，118/160 块）

```bash
cd ~/manip_research/wheel_loader_ros2_gazebo
SOCK=/tmp/wheel_loader_two_scoop_act_6cyc.sock
rm -f "$SOCK"

../env_act/bin/python isaaclab/scripts/serve_two_scoop_act.py \
  --training-report runs/two_scoop_act_rl_v17_4cyc_n10_clamp_rgb/training_report.json \
  --socket "$SOCK" \
  --report /tmp/repro_6cyc_server.json \
  --threads 4 &
SERVER_PID=$!

sleep 3
../IsaacLab/env_isaaclab/bin/python isaaclab/scripts/record_continuous_scoop_video.py \
  --seed 43 --cycles 6 --episode-length-s 480 --capture-every 5 \
  --act-socket "$SOCK" \
  --output /tmp/repro_6scoop_seed43.mp4 \
  --summary-json /tmp/repro_6scoop_seed43.json

wait "$SERVER_PID"
```

### C. 复现阶段 3A 四维泛化压测（9 组扰动 × 5 冻结场景 = 45 场，目标：39/45、3 违规）

串行调度脚本会自动按批启停纯 CPU 推理服务与 Isaac Sim（零 GPU 进程重叠），支持 `--resume` 断点续跑与 `--profiles` 单项冒烟（注意在 `isaaclab/` 子目录下用 `env_isaaclab` 启动调度脚本，避免同名目录遮蔽 `isaaclab` 包）：

```bash
cd ~/manip_research/wheel_loader_ros2_gazebo/isaaclab
../../IsaacLab/env_isaaclab/bin/python scripts/run_stage3a_stress_suite.py \
  --training-report ../runs/two_scoop_act_rl_v17_4cyc_n10_clamp_rgb/training_report.json \
  --output-dir /tmp/repro_stage3a_stress_runs \
  --summary-output /tmp/repro_stage3a_stress_summary.json \
  --resume
cd ..
```

### D. 复现阶段 3B-v1 与 3B-v3 双标尺评测（压测目标均为 40/45）

```bash
cd ~/manip_research/wheel_loader_ros2_gazebo

# 1) 标尺 1：干净 5 组冻结基准（将 TRAINING_REPORT 换为 two_scoop_act_v17_aug_only_rgb 即测 3B-v3）
TRAINING_REPORT=runs/two_scoop_act_stage3b_dr_rgb/training_report.json
SOCK=/tmp/wheel_loader_two_scoop_act_s3b_clean.sock
rm -f "$SOCK"
../env_act/bin/python isaaclab/scripts/serve_two_scoop_act.py \
  --training-report "$TRAINING_REPORT" \
  --socket "$SOCK" \
  --report /tmp/repro_stage3b_clean_server.json \
  --threads 4 &
SERVER_PID=$!
sleep 3
../IsaacLab/env_isaaclab/bin/python isaaclab/scripts/eval_two_scoop_act.py \
  --socket "$SOCK" \
  --output /tmp/repro_stage3b_clean_5seed_eval.json
wait "$SERVER_PID"

# 2) 标尺 2：45 场四维压测（3B-v1 目标：40/45 均 58.07；3B-v3 目标：40/45 均 49.51，感知/控制 30/30）
cd isaaclab
../../IsaacLab/env_isaaclab/bin/python scripts/run_stage3a_stress_suite.py \
  --training-report "../$TRAINING_REPORT" \
  --baseline-eval /tmp/repro_stage3b_clean_5seed_eval.json \
  --output-dir /tmp/repro_stage3b_stress_runs \
  --summary-output /tmp/repro_stage3b_stress_summary.json \
  --resume
cd ..
```

---

## 4. 从零重训阶段 2D 全链路（无需预训练包也可复现）

按严格串行顺序执行（单次只跑一个 GPU 任务）：

```bash
cd ~/manip_research/wheel_loader_ros2_gazebo

# 1) 训练特权状态 RL 局部铲掘老师（48 路并行，约 10–15 分钟）
../IsaacLab/env_isaaclab/bin/python isaaclab/scripts/train_two_scoop_local_rl.py \
  --num-envs 48 --max-iterations 120 --steps-per-env 64 \
  --lr 1e-4 --entropy-coef 0.004 --init-noise-std 0.16 \
  --output-dir runs/two_scoop_local_rl_repro

# 2) 用 RL 老师在隔离训练场景上采集 4 铲示范数据（避开冻结测试集 42..46）
../IsaacLab/env_isaaclab/bin/python isaaclab/scripts/collect_two_scoop_local_demos.py \
  --seeds 200 201 202 203 204 205 206 207 208 209 210 211 212 213 214 215 216 217 \
  --cycles 4 --target-verified-seeds 13 \
  --teacher-rl-run-dir runs/two_scoop_local_rl_repro \
  --output-dir runs/two_scoop_rl_demos_4cyc_repro

# 3) 在 env_act 中蒸馏纯机载视觉策略（单卡约 6 分钟）
../env_act/bin/python isaaclab/scripts/train_two_scoop_act.py \
  --dataset-dir runs/two_scoop_rl_demos_4cyc_repro \
  --mode rgb_and_robot_state \
  --steps 10000 --batch-size 16 --n-action-steps 10 \
  --action-clamp-train-bounds \
  --output-dir runs/two_scoop_act_rgb_repro

#    同条件屏蔽相机对照组（仅换 --mode masked_rgb_and_robot_state）
../env_act/bin/python isaaclab/scripts/train_two_scoop_act.py \
  --dataset-dir runs/two_scoop_rl_demos_4cyc_repro \
  --mode masked_rgb_and_robot_state \
  --steps 10000 --batch-size 16 --n-action-steps 10 \
  --action-clamp-train-bounds \
  --output-dir runs/two_scoop_act_masked_repro
```

---

## 5. 从零重训阶段 3B 抗扰策略与轻量对照（严格串行）

```bash
cd ~/manip_research/wheel_loader_ros2_gazebo

# 1) 物理域随机化 RL 老师：先热启 150 轮物理 DR，再叠加首铲料面保护微调 100 轮（取 model_50.pt）
../IsaacLab/env_isaaclab/bin/python isaaclab/scripts/train_two_scoop_local_rl.py \
  --num-envs 48 --max-iterations 150 --steps-per-env 64 --seed 108 \
  --lr 1e-4 --entropy-coef 0.004 --init-noise-std 0.18 \
  --warm-start runs/two_scoop_local_rl_v17/model_120.pt \
  --physics-dr \
  --output-dir runs/two_scoop_local_rl_v18_physdr_repro

../IsaacLab/env_isaaclab/bin/python isaaclab/scripts/train_two_scoop_local_rl.py \
  --num-envs 48 --max-iterations 100 --steps-per-env 64 --seed 44 \
  --lr 2e-4 --entropy-coef 0.004 --init-noise-std 0.25 \
  --warm-start runs/two_scoop_local_rl_v18_physdr_repro/model_150.pt \
  --physics-dr --preserve-pile-face \
  --output-dir runs/two_scoop_local_rl_v18b_physdr_repro

# 2) 单一老师采集三工况隔离示范（避开测试集 42..46，物理参数落在训练 DR 内且异于压测极值）
../IsaacLab/env_isaaclab/bin/python isaaclab/scripts/collect_two_scoop_local_demos.py \
  --seeds 300 301 302 303 304 305 306 307 --cycles 4 --target-verified-seeds 6 \
  --teacher-rl-run-dir runs/two_scoop_local_rl_v18b_physdr_repro \
  --teacher-rl-checkpoint runs/two_scoop_local_rl_v18b_physdr_repro/model_50.pt \
  --output-dir runs/two_scoop_rl_v18b_demos_nom_repro

../IsaacLab/env_isaaclab/bin/python isaaclab/scripts/collect_two_scoop_local_demos.py \
  --seeds 320 321 322 323 324 325 326 327 328 329 --cycles 2 --target-verified-seeds 7 \
  --granule-mass-kg 4.9 --granule-static-friction 0.66 --granule-dynamic-friction 0.52 \
  --teacher-rl-run-dir runs/two_scoop_local_rl_v18b_physdr_repro \
  --teacher-rl-checkpoint runs/two_scoop_local_rl_v18b_physdr_repro/model_50.pt \
  --output-dir runs/two_scoop_rl_v18b_demos_heavy_repro

../IsaacLab/env_isaaclab/bin/python isaaclab/scripts/collect_two_scoop_local_demos.py \
  --seeds 340 341 342 343 344 345 346 347 348 349 --cycles 2 --target-verified-seeds 7 \
  --granule-mass-kg 2.5 --granule-static-friction 0.25 --granule-dynamic-friction 0.19 \
  --teacher-rl-run-dir runs/two_scoop_local_rl_v18b_physdr_repro \
  --teacher-rl-checkpoint runs/two_scoop_local_rl_v18b_physdr_repro/model_50.pt \
  --output-dir runs/two_scoop_rl_v18b_demos_light_repro

# 3) 合并 52 条三工况示范（使用 isaaclab/two_scoop_act.py 内置 merge_demo_datasets）
../env_act/bin/python -c "
from pathlib import Path
import sys
sys.path.insert(0, 'isaaclab')
from two_scoop_act import merge_demo_datasets
merge_demo_datasets(
    [
        Path('runs/two_scoop_rl_v18b_demos_nom_repro'),
        Path('runs/two_scoop_rl_v18b_demos_heavy_repro'),
        Path('runs/two_scoop_rl_v18b_demos_light_repro'),
    ],
    Path('runs/two_scoop_rl_v18b_demos_stage3b_merged_repro'),
)
"

# 4) 开启训练期视觉与局部里程增强蒸馏 3B-v1 纯视觉策略（单卡约 7 分钟）
../env_act/bin/python isaaclab/scripts/train_two_scoop_act.py \
  --dataset-dir runs/two_scoop_rl_v18b_demos_stage3b_merged_repro \
  --mode rgb_and_robot_state \
  --steps 12000 --batch-size 16 --n-action-steps 10 \
  --action-clamp-train-bounds --aug-vision --aug-odom \
  --output-dir runs/two_scoop_act_stage3b_dr_rgb_repro

# 阶段 3B-v3 轻量对照（无需重训 RL、无需重新采数，直接对 2D 原 52 铲单峰示范加增强，约 7.6 分钟）：
../env_act/bin/python isaaclab/scripts/train_two_scoop_act.py \
  --dataset-dir runs/two_scoop_rl_v17_demos_4cyc \
  --mode rgb_and_robot_state \
  --steps 12000 --batch-size 16 --n-action-steps 10 \
  --action-clamp-train-bounds --aug-vision --aug-odom \
  --output-dir runs/two_scoop_act_v17_aug_only_rgb
```

---

## 6. 复现阶段 3C：ROS 2 Humble + 无头 Ignition Gazebo 纯 CPU 视觉闭环

需要 Ubuntu 22.04 + ROS 2 Humble + Ignition Gazebo Fortress（`ros-humble-ros-gz`、`ros-humble-gz-ros2-control`）以及上面准备好的 `env_act`（纯 CPU 推理无需 Isaac Lab / GPU）。

```bash
cd ~/manip_research/wheel_loader_ros2_gazebo
source /opt/ros/humble/setup.bash

# 1) 编译 ROS 2 功能包（含 vision_scoop_policy_core 与标准 ROS 2 节点）
colcon build --packages-select wheel_loader_description
source install/setup.bash

# 2) 运行纯 Python / 状态对齐 / 安全限幅 / Socket IPC 离线单测（目标：5 passed）
PYTEST_DISABLE_PLUGIN_AUTOLOAD=1 /usr/bin/python3 -m pytest -q \
  isaaclab/tests/test_ros2_vision_scoop_policy.py

# 3) 一键无头 Ignition Gazebo + 纯 CPU 4 线程 ACT 服务 + ROS 2 节点端到端闭环实测
#    默认启动带 Sensors(ogre2) 渲染插件的 construction_site.sdf，等待 4 个控制器激活后
#    30 Hz 闭环运行 6 秒并验证物理响应、安全限幅与失能安全停车（目标：passed=true，约 35 秒）
ros2 run wheel_loader_description verify_gazebo_vision_closed_loop.py \
  --training-report runs/two_scoop_act_stage3b_dr_rgb/training_report.json \
  --act-python ~/manip_research/env_act/bin/python \
  --server-script isaaclab/scripts/serve_two_scoop_act.py \
  --report /tmp/repro_stage3c_ros2_gazebo_verify.json \
  --threads 4 \
  --run-wall-s 6.0

# 4) 手动拉起独立 ROS 2 视觉策略节点（可对接 Gazebo 或实车对应话题）：
# ros2 launch wheel_loader_description wheel_loader_vision_policy.launch.py \
#   include_gazebo_headless:=true launch_policy_server:=true \
#   act_python:=~/manip_research/env_act/bin/python \
#   training_report:=runs/two_scoop_act_stage3b_dr_rgb/training_report.json
# ros2 service call /vision_scoop_policy/set_enabled std_srvs/srv/SetBool "{data: true}"
```

---

## 7. 复现 V7 宽场细颗粒（W1 碎石资产 + W2 4-DoF 特权 RL 老师）

V7 全套代码与两份轻量级 RL 老师推理权重（各 `1.18 MB`，零额外外部下载）已直接随本仓库追踪在 `isaaclab/weights/v7_w2/` 中，换机后可直接零重训复现 W2 全量评测并继续推进 W3（纯视觉 ACT 蒸馏）：

```bash
cd ~/manip_research/wheel_loader_ros2_gazebo/isaaclab

# 1) 离线单测（纯 CPU，目标：W1 5/5 + W2 5/5 全部通过）
../../IsaacLab/env_isaaclab/bin/python tests/test_wide_yard_v7_offline.py
../../IsaacLab/env_isaaclab/bin/python tests/test_wide_yard_v7_rl_offline.py

# 2) 校验随仓追踪的轻量 RL 老师权重完整性
(cd weights/v7_w2 && sha256sum -c SHA256SUMS.txt)

# 3) 免重训复现 W2 事前锁定 6 工况评测（基线 50% vs V7 RL 老师 100% 满载起升）
../../IsaacLab/env_isaaclab/bin/python scripts/eval_wide_yard_v7_rl.py \
  --policy straight_baseline --particles 1600 --episodes-per-mode 2 \
  --output-json /tmp/repro_v7_w2_baseline.json

../../IsaacLab/env_isaaclab/bin/python scripts/eval_wide_yard_v7_rl.py \
  --policy weights/v7_w2/v7_w2_teacher_1600_v3_p2_100pct_actor.pt \
  --particles 1600 --episodes-per-mode 4 \
  --output-json /tmp/repro_v7_w2_rl_24ep.json

#    零微调 2,000 颗碎石泛化测试（目标：12/12 = 100%，平均举起 ~625 kg）
../../IsaacLab/env_isaaclab/bin/python scripts/eval_wide_yard_v7_rl.py \
  --policy weights/v7_w2/v7_w2_teacher_1600_v3_p2_100pct_actor.pt \
  --particles 2000 --episodes-per-mode 2 \
  --output-json /tmp/repro_v7_w2_rl_2000rocks.json

# 4) 如需从零重训 V7 4-DoF 特权 RL 老师（RTX 3090，24 envs x 1,600 rocks）：
../../IsaacLab/env_isaaclab/bin/python scripts/train_wide_yard_v7_rl.py \
  --num-envs 24 --particles 1600 --max-iterations 230 --steps-per-env 64 \
  --output-dir runs/v7_w2_teacher_1600_repro
```

---

## 8. 复现 V7 W3 零特权纯视觉 ACT（24/24 = 100% + 2,000 颗零样本 12/12 = 100%）

### A. 恢复预训练权重与 144 集示教包（免重训直接复现全部闭环结果）

```bash
cd ~/manip_research/wheel_loader_ros2_gazebo
../env_act/bin/hf download dyxia1241/wheel-loader-embodied-stage2d \
  wheel_loader_v7_w3_pure_vision_act_bundle.tar.gz \
  wheel_loader_v7_w3_pure_vision_act_bundle.tar.gz.sha256 \
  --local-dir .
sha256sum -c wheel_loader_v7_w3_pure_vision_act_bundle.tar.gz.sha256
tar -xzf wheel_loader_v7_w3_pure_vision_act_bundle.tar.gz

# 1) 离线单测（纯 CPU，目标：4/4 全部通过）
cd isaaclab
../../env_act/bin/python tests/test_wide_yard_v7_act_offline.py -v

# 2) 免重训复现 24 集预锁定未见料堆闭环（目标：24/24 = 100%，均 554 kg，零擦墙 95.8%）
SOCK=/tmp/repro_v7_w3_pv.sock
rm -f "$SOCK"
../../env_act/bin/python scripts/serve_wide_yard_v7_act.py \
  --training-report logs/v7_w3_train/pure_vision_act/training_report.json \
  --socket "$SOCK" --report /tmp/repro_v7_w3_pv_server.json --threads 4 &
SPID=$!
sleep 3
../../IsaacLab/env_isaaclab/bin/python scripts/eval_wide_yard_v7_act.py \
  --socket "$SOCK" --particles 1600 --episodes-per-mode 4 \
  --reset-flush-frames 16 --output-json /tmp/repro_v7_w3_pv_24ep.json
wait "$SPID"

# 3) 免重训复现 2,000 颗（3.08 t）零样本压测（目标：12/12 = 100%，零擦墙 100%，均 663.6 kg）
SOCK=/tmp/repro_v7_w3_zs2000.sock
rm -f "$SOCK"
../../env_act/bin/python scripts/serve_wide_yard_v7_act.py \
  --training-report logs/v7_w3_train/pure_vision_act/training_report.json \
  --socket "$SOCK" --report /tmp/repro_v7_w3_zs2000_server.json --threads 4 &
SPID=$!
sleep 3
../../IsaacLab/env_isaaclab/bin/python scripts/eval_wide_yard_v7_act.py \
  --socket "$SOCK" --particles 2000 --episodes-per-mode 2 \
  --reset-flush-frames 16 --output-json /tmp/repro_v7_w3_zs2000.json
wait "$SPID"
```

### B. 从零重采 144 集示教并重训三组对照（纯视觉 ACT / 遮盲 ACT / 单步视觉 BC）

```bash
cd ~/manip_research/wheel_loader_ros2_gazebo/isaaclab

# 1) 采集 8 组隔离料堆种子（2001..2008）× 6 工况 100% 零擦墙示教（严格串行）
../../IsaacLab/env_isaaclab/bin/python scripts/collect_wide_yard_v7_demos.py \
  --default-teacher weights/v7_w2/v7_w2_teacher_1600_v3_p2_100pct_actor.pt \
  --twin-peak-teacher weights/v7_w2/v7_w2_teacher_1600_v3_wall_safe_actor.pt \
  --pile-seeds 2001 2002 2003 2004 2005 2006 2007 2008 \
  --episodes-per-mode-seed 3 --reset-flush-frames 16 \
  --output-dir logs/v7_w3_demos_1600_repro

# 2) 在 env_act 中串行训练三组对照（各约 4.5–5 分钟，RTX 3090）
../../env_act/bin/python scripts/train_wide_yard_v7_act.py \
  --dataset-dir logs/v7_w3_demos_1600_repro --arm-label pure_vision_act \
  --mode rgb_and_robot_state --chunk-size 15 --n-action-steps 5 --use-vae \
  --steps 6000 --batch-size 24 --aug-vision --aug-odom \
  --output-dir logs/v7_w3_train_repro/pure_vision_act

../../env_act/bin/python scripts/train_wide_yard_v7_act.py \
  --dataset-dir logs/v7_w3_demos_1600_repro --arm-label blind_act \
  --mode masked_rgb_and_robot_state --chunk-size 15 --n-action-steps 5 --use-vae \
  --steps 6000 --batch-size 24 --aug-vision --aug-odom \
  --output-dir logs/v7_w3_train_repro/blind_act

../../env_act/bin/python scripts/train_wide_yard_v7_act.py \
  --dataset-dir logs/v7_w3_demos_1600_repro --arm-label single_step_bc \
  --mode rgb_and_robot_state --chunk-size 1 --n-action-steps 1 --no-vae \
  --steps 6000 --batch-size 24 --aug-vision --aug-odom \
  --output-dir logs/v7_w3_train_repro/single_step_bc
```

---

## 9. 复现 V7 W4 连续 3 铲短 V 形转运闭环、平滑液压与五维抗扰/消融

### A. 恢复 W4 预训练权重与 103 集多铲平滑示教包（免重训直接复现）

```bash
cd ~/manip_research/wheel_loader_ros2_gazebo
../env_act/bin/hf download dyxia1241/wheel-loader-embodied-stage2d \
  wheel_loader_v7_w4_multiscoop_robust_bundle.tar.gz \
  wheel_loader_v7_w4_multiscoop_robust_bundle.tar.gz.sha256 \
  --local-dir .
sha256sum -c wheel_loader_v7_w4_multiscoop_robust_bundle.tar.gz.sha256
tar -xzf wheel_loader_v7_w4_multiscoop_robust_bundle.tar.gz

# 1) 全部 V7 W1-W4.1 离线单测（纯 CPU，目标：5+5+4+7+4 = 25/25 全部通过，含矿岩实心铲斗与零抖动 V 形闭环）
cd isaaclab
../../IsaacLab/env_isaaclab/bin/python tests/test_wide_yard_v7_offline.py
../../IsaacLab/env_isaaclab/bin/python tests/test_wide_yard_v7_rl_offline.py
../../env_act/bin/python tests/test_wide_yard_v7_act_offline.py
../../IsaacLab/env_isaaclab/bin/python tests/test_wide_yard_v7_multiscoop_offline.py
../../IsaacLab/env_isaaclab/bin/python tests/test_wide_yard_v7_stress_offline.py

# 2) 免重训复现 W4.1 矿岩实心铲斗 + 沉稳零抖动 6 工况 × 3 铲闭环
#    目标：18/18 完赛，均 1,531.8 kg (63.4%)，单铲均撒落 2.74 kg (-96.3%)，100% 零擦墙
#    （加 --legacy-bucket 可切换回原版 W4 铲斗复现 1,168.5 kg 基线）
SOCK=/tmp/wheel_loader_v7_act_repro_ms.sock
rm -f "$SOCK"
../../env_act/bin/python scripts/serve_wide_yard_v7_act.py \
  --training-report logs/v7_w4_train/v7_w4_multiscoop_act/training_report.json \
  --socket "$SOCK" --report /tmp/repro_v7_w4_ms_server.json --threads 4 &
SPID=$!
sleep 3
../../IsaacLab/env_isaaclab/bin/python scripts/eval_wide_yard_v7_multiscoop.py \
  --socket "$SOCK" --particles 1600 --cycles 3 --smooth-hydraulics --quarry-bucket \
  --output-json /tmp/repro_v7_w4_ms_1600.json
wait "$SPID"

# 3) 免重训复现 W4.1 2,000 颗（3.02 t）零样本 3 铲清运 + 1.0x 实速录屏（--render-stride 1）
#    目标：9/9 完赛，均 2,065.2 kg (68.4%)，高陡 84.8% / 居中 76.2%，单铲均撒落 9.36 kg (-94.0%)
SOCK=/tmp/wheel_loader_v7_act_repro_ms2k.sock
rm -f "$SOCK"
../../env_act/bin/python scripts/serve_wide_yard_v7_act.py \
  --training-report logs/v7_w4_train/v7_w4_multiscoop_act/training_report.json \
  --socket "$SOCK" --report /tmp/repro_v7_w4_ms2k_server.json --threads 4 &
SPID=$!
sleep 3
../../IsaacLab/env_isaaclab/bin/python scripts/eval_wide_yard_v7_multiscoop.py \
  --socket "$SOCK" --particles 2000 --cycles 3 --smooth-hydraulics --quarry-bucket \
  --modes center_mound tall_steep twin_peak_residual \
  --render-dir /tmp/repro_v7_w4_1x_media --render-fps 10 --render-stride 1 \
  --output-json /tmp/repro_v7_w4_ms_2000.json
wait "$SPID"

# 4) 免重训复现 13 组 V7 五维抗扰与液压平滑压测套件（串行调度，支持 --resume）
../../IsaacLab/env_isaaclab/bin/python scripts/run_wide_yard_v7_stress_suite.py \
  --training-report logs/v7_w4_train/v7_w4_multiscoop_act/training_report.json \
  --output-dir /tmp/repro_v7_w4_stress \
  --summary-output /tmp/repro_v7_w4_stress_summary.json \
  --episodes-per-mode 2 --threads 4 --resume
```

### B. 从零重采 6 种子多铲平滑示范并重训 W4 纯视觉 ACT

```bash
cd ~/manip_research/wheel_loader_ros2_gazebo/isaaclab

# 1) 在 6 组隔离种子（2011..2016）采集多铲平滑物理 DR 示教（约 65 分钟）
../../IsaacLab/env_isaaclab/bin/python scripts/collect_wide_yard_v7_multiscoop_demos.py \
  --teacher-mode heightmap_expert \
  --output-dir logs/v7_w4_demos_multiscoop_repro \
  --particles 1600 --cycles 3 \
  --pile-bank-seeds 2011 2012 2013 2014 2015 2016 \
  --physics-dr --pile-xy-jitter \
  --min-cycle1-mass-kg 230 --min-residual-mass-kg 180 --min-wall-clearance-m -0.01

# 2) 在 env_act 中以宽光度 + 里程增强训练 W4 纯视觉多铲 ACT（约 5.5 分钟）
../../env_act/bin/python scripts/train_wide_yard_v7_act.py \
  --dataset-dir logs/v7_w4_demos_multiscoop_repro \
  --mode rgb_and_robot_state --arm-label v7_w4_multiscoop_act \
  --chunk-size 15 --n-action-steps 5 --use-vae \
  --steps 7000 --batch-size 24 --aug-vision-wide --aug-odom \
  --output-dir logs/v7_w4_train_repro/v7_w4_multiscoop_act
```

---

## 10. 复现 V7 W4.2 矿岩实心铲斗 4 铲深度清仓（免重训及从零重训）

### A. 恢复 W4.2 预训练权重与 214 集 4 铲示教包（免重训直接复现）

```bash
cd ~/manip_research/wheel_loader_ros2_gazebo
../env_act/bin/hf download dyxia1241/wheel-loader-embodied-stage2d \
  wheel_loader_v7_w4_2_quarry_4cyc_bundle.tar.gz \
  wheel_loader_v7_w4_2_quarry_4cyc_bundle.tar.gz.sha256 \
  --repo-type dataset --local-dir .
sha256sum -c wheel_loader_v7_w4_2_quarry_4cyc_bundle.tar.gz.sha256
tar -xzf wheel_loader_v7_w4_2_quarry_4cyc_bundle.tar.gz

cd isaaclab

# 1) 复现 2,000 颗（3.02 t）× 3 展示工况 × 4 铲清仓 + 1.0x 实速录屏
#    目标：12/12 完赛，均 2,399.8 kg (79.5%)，居中/高陡双 87.8%，双峰 62.9%，均撒落 0.54 kg (11/12 零撒落)
SOCK=/tmp/wheel_loader_v7_act_repro_w42_2k.sock
rm -f "$SOCK"
../../env_act/bin/python scripts/serve_wide_yard_v7_act.py \
  --training-report logs/v7_w4_train/v7_w4_quarry_4cyc_act/training_report.json \
  --socket "$SOCK" --report /tmp/repro_w42_2k_srv.json --threads 4 &
SPID=$!
sleep 3
../../IsaacLab/env_isaaclab/bin/python scripts/eval_wide_yard_v7_multiscoop.py \
  --socket "$SOCK" --particles 2000 --cycles 4 --episode-budget-s 380 \
  --modes center_mound tall_steep twin_peak_residual \
  --smooth-hydraulics --quarry-bucket \
  --render-dir /tmp/repro_w42_1x_media --render-fps 10 --render-stride 1 \
  --output-json /tmp/repro_w42_2000_4cyc.json
wait "$SPID"

# 2) 复现 1,600 颗（2.42 t）× 6 工况 × 4 铲清仓
#    目标：24/24 完赛，均 1,759.2 kg (72.8%)，居中 89.2% / 高陡 88.0% / 双峰 58.0%，24/24 全程 0.00 kg 撒落
SOCK=/tmp/wheel_loader_v7_act_repro_w42_16.sock
rm -f "$SOCK"
../../env_act/bin/python scripts/serve_wide_yard_v7_act.py \
  --training-report logs/v7_w4_train/v7_w4_quarry_4cyc_act/training_report.json \
  --socket "$SOCK" --report /tmp/repro_w42_16_srv.json --threads 4 &
SPID=$!
sleep 3
../../IsaacLab/env_isaaclab/bin/python scripts/eval_wide_yard_v7_multiscoop.py \
  --socket "$SOCK" --particles 1600 --cycles 4 --episode-budget-s 380 \
  --smooth-hydraulics --quarry-bucket \
  --output-json /tmp/repro_w42_1600_4cyc.json
wait "$SPID"
```

### B. 从零重采 10 种子 4 铲矿岩示教并重训 W4.2 纯视觉 ACT

```bash
cd ~/manip_research/wheel_loader_ros2_gazebo/isaaclab

# 1) 快速物理采数（--quarry-bucket --fast-cycle-reset）：1,600 颗 6 种子 + 2,000 颗 4 种子（共约 40 分钟）
../../IsaacLab/env_isaaclab/bin/python scripts/collect_wide_yard_v7_multiscoop_demos.py \
  --teacher-mode heightmap_expert --output-dir logs/v7_w4_demos_quarry_4cyc_1600_repro \
  --particles 1600 --cycles 4 --pile-bank-seeds 2021 2022 2023 2024 2025 2026 \
  --quarry-bucket --fast-cycle-reset --physics-dr --pile-xy-jitter \
  --min-cycle1-mass-kg 240 --min-residual-mass-kg 110 --min-wall-clearance-m -0.01

../../IsaacLab/env_isaaclab/bin/python scripts/collect_wide_yard_v7_multiscoop_demos.py \
  --teacher-mode heightmap_expert --output-dir logs/v7_w4_demos_quarry_4cyc_2000_repro \
  --particles 2000 --cycles 4 --pile-bank-seeds 2031 2032 2033 2034 \
  --quarry-bucket --fast-cycle-reset --physics-dr --pile-xy-jitter \
  --min-cycle1-mass-kg 260 --min-residual-mass-kg 120 --min-wall-clearance-m -0.01

# 2) 合并后在 env_act 训练 10,000 步（约 8 分钟，目标 test_mae ~ 0.029）
../../env_act/bin/python scripts/train_wide_yard_v7_act.py \
  --dataset-dir logs/v7_w4_demos_quarry_4cyc \
  --mode rgb_and_robot_state --arm-label v7_w4_quarry_4cyc_act \
  --chunk-size 15 --n-action-steps 5 --use-vae \
  --steps 10000 --batch-size 24 --val-every 500 --val-pile-seeds 1 --test-pile-seeds 1 \
  --aug-vision-wide --aug-odom \
  --output-dir logs/v7_w4_train_repro/v7_w4_quarry_4cyc_act
```
