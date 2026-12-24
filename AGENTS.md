# Agent 接手与工作约定

## 1. 先读这两份文件
- **唯一技术文档**（方案、进展与全部实测表）：`docs/主线计划与进展.md`（不要新建平行技术规划或笔记文档，所有变更原地更新）。
- **环境与复现指南**（配环境、拉私有 HF 权重、跑单测/评测/重训）：`docs/REPRODUCE.md`。
- **研究总库索引**：`../dayu-research/embodiments/wheel-loader/{STATUS.md,evidence.md}`。

## 2. 硬性红线
1. **V6 保底基线完全冻结**：禁止修改任何 V6 两铲转运脚本、场景、规划器与权重；V7 新功能一律写在独立 `wide_yard_v7_*` 文件中。
2. **评测标准事前锁定**：通过门槛在开跑前确定，绝不根据结果事后改尺子；如实汇报全部指标（含擦墙/违规）。
3. **未经明确授权不启动新任务**：用户问进展时只汇报，不擅自开始训练或长评测。
4. **沟通方式**：用简洁直白的中文回复，突出与主线的关系，避免堆砌术语。

## 3. 环境分工与避坑
- **双 Python 环境分离**：
  - 仿真与 RL 训练：`../IsaacLab/env_isaaclab/bin/python`
  - 纯视觉 ACT 训练与推理：`../env_act/bin/python`
- **GPU 严格串行**：单卡一次只跑一个 GPU 进程；闭环评测时视觉策略用独立纯 CPU 服务通过 `/tmp/*.sock` 推理。
- **避免同名目录遮蔽**：跑 `isaaclab/` 下的测试或脚本前先 `cd isaaclab`。
- **V7 视觉关键点**：
  - 采数与评测务必保留 `--reset-flush-frames 16`（消除 RTX/DLSS 回合切换残影）。
  - 禁止在训练/采数中使用保留测试种子 `9000..19999`（W2/W3 预锁定 held-out 为 `seed=10000`）。
  - 视觉增强仅用光度扰动，不做水平平移或 Y 轴翻转（避免破坏宽场横向转向几何或导致双峰平均化）。
- **本地隔离资产**：`../archives/colleague_cad/` 为同事 CAD 归档，严禁提交到公开仓库。

## 4. 里程碑同步规范
每完成一个可验证阶段（单测与实测通过后），同步三端确保清空本机后可独立复现：
1. **主代码仓**：推送 `dyxia1241/wheel_loader_embodied`（`main` 分支）。
2. **研究总库**：更新 `STATUS.md` / `evidence.md`，推送 `dyxia1241/dayu-research`（`embodiment/wheel-loader` 分支）。
3. **大体积权重/示教包**：打包上传私有 Hugging Face 模型库 `dyxia1241/wheel-loader-embodied-stage2d`（附 `.sha256`）。
