# 新平台一键配环境与全链路复现指南

> 面向换机后的开发者或新的 Agent：只看本仓库即可完整重建仿真环境、恢复 5/5 零违规纯机载视觉里程碑，并继续推进第三阶段泛化实验。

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
../../IsaacLab/env_isaaclab/bin/python tests/test_two_scoop_local_rl.py
../../IsaacLab/env_isaaclab/bin/python tests/test_two_scoop_modeling_and_planner.py
cd ..
```

---

## 2. 恢复阶段 2D 最佳权重包（免重训直接复现 5/5 与 6 铲视频）

核心权重与 52 条 4 铲示范数据已托管在个人私有 Hugging Face 模型库 `dyxia1241/wheel-loader-embodied-stage2d`（`wheel_loader_stage2d_5of5_bundle.tar.gz`，**244 MB**，SHA-256: `240a8d43974fe0f8cf73e38c887b11983835ce8dbfff66134b9cb1659dbf57a1`）。在新机器仓库根目录执行：

```bash
cd ~/manip_research/wheel_loader_ros2_gazebo
../env_act/bin/hf auth login
../env_act/bin/hf download dyxia1241/wheel-loader-embodied-stage2d \
  wheel_loader_stage2d_5of5_bundle.tar.gz \
  wheel_loader_stage2d_5of5_bundle.tar.gz.sha256 \
  --local-dir .
sha256sum -c wheel_loader_stage2d_5of5_bundle.tar.gz.sha256
tar -xzf wheel_loader_stage2d_5of5_bundle.tar.gz
```

解压后会自动就位到：
- `runs/two_scoop_act_rl_v17_4cyc_n10_clamp_rgb/`（5/5 零违规纯机载视觉策略 `best.pt` + `training_report.json`）
- `runs/two_scoop_local_rl_v17/`（特权 RL 老师 `model_120.pt` + `actor_inference.pt`）
- `runs/two_scoop_rl_v17_demos_4cyc/`（13 组 × 4 铲共 52 条一次过示范数据）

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

---

## 4. 从零重训全链路（无需预训练包也可复现）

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

#    同条件屏蔽相机对照组（仅换 --mode masked_camera_robot_state）
../env_act/bin/python isaaclab/scripts/train_two_scoop_act.py \
  --dataset-dir runs/two_scoop_rl_demos_4cyc_repro \
  --mode masked_camera_robot_state \
  --steps 10000 --batch-size 16 --n-action-steps 10 \
  --action-clamp-train-bounds \
  --output-dir runs/two_scoop_act_masked_repro
```
