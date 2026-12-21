# SO-101 SmolVLA

**在 $110 的 SO-101 机械臂上,SmolVLA 的完整实践:servo-realistic MuJoCo 仿真闭环(数据采集 → 模型训练 → 模型推理 → 效果评估,经 DAGGER 改进到 96.7%)→ 真机全链路复现(标定 → 遥操作 → 数据采集 → 训练 → 真机推理)→ 改进思路(在线 RL 探索与前沿对照)。**

<div align="center">

![DAGGER 策略成功集,第三视角](docs/assets/demo_success_thirdperson.gif)

*DAGGER 微调后的 SmolVLA 执行"Pick up the cube and place it in the bowl.":抓取、转移、落入碗中,全程约 7 s。*

</div>

<a id="toc"></a>

## 目录

- [MuJoCo 仿真](#sim)
  - [简介](#sim-intro)
  - [方法](#sim-method)
  - [结果](#sim-results)
  - [实验观察](#sim-obs)
  - [快速开始](#sim-quick)
- [真机复现(SmolVLA 全链路)](#real)
  - [1. 软件环境](#real-1)
  - [2. 舵机标定](#real-2)
  - [3. 遥操作](#real-3)
  - [4. 数据采集](#real-4)
  - [5. 数据格式(LeRobotDataset v3.0)](#real-5)
  - [6. 数据可视化](#real-6)
  - [7. Hugging Face 上传 / 下载](#real-7)
  - [8. 训练监控](#real-8)
  - [9. SmolVLA 训练与真机推理](#real-9)
- [改进思路](#improve)
  - [在线 RL 的探索与负结果](#improve-rl)
  - [前沿对照的借鉴点](#improve-frontier)
  - [若重试 RL 的优先顺序(未验证)](#improve-next)
- [项目结构](#structure)
- [参考](#refs)
- [许可](#license)

<a id="sim"></a>

## MuJoCo 仿真

<a id="sim-intro"></a>

### 🏡 简介

本项目在 **servo-realistic 的 MuJoCo 仿真**中完成 SmolVLA 的完整闭环:

- **仿真真实度**:Feetech STS3215 舵机模型 —— 命令 10 ms 延迟、4096 tick 位置量化、±1 tick 死区、
  0.5° 齿轮间隙、堵转饱和、反电动势;控制 50 Hz、物理 2 ms。策略在仿真中的行为与真机同分布。
- **模型**:[lerobot/smolvla_base](https://huggingface.co/lerobot/smolvla_base)
  (SmolVLM2-500M 骨干 + π0 式流匹配 action expert),450M 参数,冻结视觉编码器、
  训练 VLM 文本骨干与流匹配动作专家(动作专家 ~106M),单张 RTX 3090 24GB 可训。
- **结果**:SFT 65% → **DAGGER 96.7%**,与脚本专家 98% 持平;在线 RL 尝试已归档(未超基线)。

<a id="sim-method"></a>

### 🧠 方法

<p align="center">
  <img src="docs/assets/method_pipeline.png" alt="方法管线:数据采集 → 训练(SFT/DAGGER) → 推理 → 评估" width="96%">
</p>

**DAGGER(核心提分手段)**:模型自己 rollout,专家(确定性脚本策略)对模型的**每一个实测状态**
用 IK 重解到下一名义路径点,把"走偏后如何恢复"的标签喂回训练——对标 ACT-2 的恢复循环,
把"从未抓起"的分布偏移失败模式从 86% 打到 0。

模型架构与流匹配细节见 [source/model/smolvla/README.md](source/model/smolvla/README.md)。

<a id="sim-results"></a>

### 🏆 结果

| 方法 | 成功率 | 95% CI | lifted 率 |
|---|---|---|---|
| 脚本策略(上游参照) | 98% (59/60) | 91–100% | 100% |
| Zero-shot(base) | 0% (0/30) | 0–11% | 0% |
| SFT 微调(155 演示*,20k 步) | 65% (39/60) | 52–76% | 70% |
| **SFT + DAGGER** | **96.7% (58/60)** | **89–99%** | **100%** |

完整实验记录(训练曲线、失败分析、学习曲线):[docs/experiments.md](docs/experiments.md);
详细中文报告:[docs/report.md](docs/report.md)。

> \* 历史训练使用 155 集(60,605 帧);当前磁盘的确定性重生成数据集为 150 集(150/155 通过成功率过滤),
> 差异不影响 96.7% 交付(推理仅用其 feature 元信息)。DAGGER 中间数据集(重标注 300 集、合并 455 集)
> 可由 dagger.py + lerobot-edit-dataset 确定性再生成,仓库只保留最终检查点。

<a id="sim-obs"></a>

### 📊 实验观察

**任务过程四帧**(开始 → 抓取 → 转移 → 入碗):

<p align="center">
  <img src="docs/assets/preview_start.png" width="22%">
  <img src="docs/assets/preview_grasp.png" width="22%">
  <img src="docs/assets/preview_place.png" width="22%">
  <img src="docs/assets/preview_done.png" width="22%">
</p>

**成功集双机位**(左:第三视角,右:俯视视角):

<p align="center">
  <img src="docs/assets/demo_success_thirdperson.gif" width="45%">
  <img src="docs/assets/demo_success_overhead.gif" width="45%">
</p>

**学习曲线**(SFT → DAGGER,60 集成功率):

<p align="center">
  <img src="docs/assets/learning_curve.png" width="62%">
</p>

**各阶段行为对比**(脚本专家 → 零样本 → SFT → DAGGER):

| 脚本专家(98%) | 零样本 base(0%) | SFT(65%) | DAGGER(96.7%) |
|---|---|---|---|
| ![专家策略](docs/assets/scripted_expert_demo.gif) | ![零样本失败](docs/assets/demo_zeroshot_fail.gif) | ![SFT 失败案例](docs/assets/demo_sft_fail.gif) | ![DAGGER 成功](docs/assets/demo_success_thirdperson_2.gif) |

<a id="sim-quick"></a>

### ⚡ 快速开始

```bash
# 环境:conda env so101_sim 已包含 lerobot 0.7.1 + mujoco 4.1 + torch 2.11(cu128)
source /home/root123/software/miniforge3/etc/profile.d/conda.sh && conda activate so101_sim
cd source

# 0. 数据(推理与训练均需,确定性可再生成;首次运行先执行第 2 步采集)
#    第 1 步推理依赖 data/so101-pickplace-sim 提供 feature 元信息

# 1. 推理演示(最终 DAGGER 策略,60 集评估 + 5 条录像)
python -m smolvla_so101.rollout \
  --checkpoint ../checkpoint/dagger-96pct-final \
  --episodes 60 --record-videos 5 --tag demo

# 2. 数据采集(脚本策略演示 → LeRobot v3,~8 分钟)
python -m smolvla_so101.record --episodes 160 --workers 8 --seed 0

# 3. 训练 SFT
lerobot-train --config_path smolvla_so101/configs/smolvla_train.yaml

# 4. DAGGER 采集 + 合并 + 重训
python -m smolvla_so101.dagger --episodes 300 --workers 2 --seed 0
lerobot-edit-dataset --new_repo_id so101-pickplace-sim-dagger \
  --new_root ../data/so101-pickplace-sim-dagger \
  --operation.type merge \
  --operation.repo_ids "['so101-pickplace-sim', 'so101-pickplace-dagger']" \
  --operation.roots "['../data/so101-pickplace-sim', '../data/so101-pickplace-dagger']"
lerobot-train --config_path smolvla_so101/configs/smolvla_dagger_train.yaml
```

<a id="real"></a>

## 真机复现(SmolVLA 全链路)

同一套 SmolVLA 管线,也在真机上完整跑通了全链路:SO-101 leader + follower 双臂(Feetech STS3215 舵机)、
腕部 + 顶部双路 USB 相机(640×480 @ 30fps)、40 集遥操作数据(`niuwengang123/lerobot_dataset_put_toy`),
任务为 **"Put the toy on the plate"**(把玩具放到盘子上)。

<a id="real-1"></a>

### 1. 软件环境

```bash
conda create -y -n lerobot python=3.12
conda activate lerobot
git clone https://github.com/huggingface/lerobot.git
cd lerobot
pip install -e ".[feetech]"
```

环境自检:

```bash
python -c "
import torch, lerobot
print('CUDA available:', torch.cuda.is_available())
print('CUDA version:', torch.version.cuda)
print('Lerobot version:', lerobot.__version__)
"
```

<a id="real-2"></a>

### 2. 舵机标定

```bash
ls /dev/ttyACM*

lerobot-calibrate \
    --teleop.type=so101_leader \
    --teleop.port=/dev/ttyACM0 \
    --teleop.id=g_leader_arm

lerobot-calibrate \
    --robot.type=so101_follower \
    --robot.port=/dev/ttyACM1 \
    --robot.id=g_follower_arm
```

<a id="real-3"></a>

### 3. 遥操作

```bash
lerobot-teleoperate \
  --robot.type=so101_follower \
  --robot.port=/dev/ttyACM1 \
  --robot.id=g_follower_arm \
  --teleop.type=so101_leader \
  --teleop.port=/dev/ttyACM0 \
  --teleop.id=g_leader_arm
```

<a id="real-4"></a>

### 4. 数据采集

采集质量参考:[what makes a good dataset](https://huggingface.co/blog/lerobot-datasets#what-makes-a-good-dataset)(复位位姿一致、背景干净、成功轨迹覆盖完整)。

```bash
lerobot-record \
  --robot.type=so101_follower \
  --robot.port=/dev/ttyACM1 \
  --robot.id=g_follower_arm \
  --robot.cameras='{"wrist":{"type":"opencv","index_or_path":"/dev/video4","width":640,"height":480,"fps":30,"fourcc":"MJPG"},"top":{"type":"opencv","index_or_path":"/dev/video0","width":640,"height":480,"fps":30,"fourcc":"MJPG"}}' \
  --teleop.type=so101_leader \
  --teleop.port=/dev/ttyACM0 \
  --teleop.id=g_leader_arm \
  --dataset.repo_id=niuwengang123/lerobot_dataset_put_toy \
  --dataset.root=$DATA_ROOT/lerobot_dataset_put_toy \
  --dataset.num_episodes=40 \
  --dataset.single_task="Put the toy on the plate" \
  --dataset.push_to_hub=false \
  --dataset.episode_time_s=60 \
  --dataset.reset_time_s=10 \
  --display_data=true
```

<img src="media/record_config.jpg" alt="录制配置" width="420">

采集演示:

![数据采集演示](media/data_collection.gif)

(动图;完整视频:[data_collection.mp4](media/data_collection.mp4))

<a id="real-5"></a>

### 5. 数据格式(LeRobotDataset v3.0)

- **`data/`** — 数值:每帧一行 parquet(action、observation.state、时间戳、各种 index)
- **`videos/`** — 图像:每个相机一个子目录,帧编进 mp4(av1/yuv420p/30fps)
- **`meta/`** — 描述:`info.json`(身份信息)、`stats.json`(统计)、`tasks.parquet`(任务)、`episodes/`(每集元数据)

<a id="real-6"></a>

### 6. 数据可视化

- https://huggingface.co/spaces/lerobot/visualize_dataset
- http://io-ai.tech/lerobot

<a id="real-7"></a>

### 7. Hugging Face 上传 / 下载

```bash
pip install huggingface_hub
hf auth login        # 交互式登录,勿硬编码 token
hf upload niuwengang123/lerobot_dataset_put_toy ./data/ --repo-type=dataset
hf download --repo-type dataset niuwengang123/lerobot_dataset_put_toy --local-dir ./data
```

<a id="real-8"></a>

### 8. 训练监控

```bash
pip install wandb && wandb login   # 交互式登录,勿硬编码 API key
pip install nvitop                 # 盯显存 / 利用率
```

<a id="real-9"></a>

### 9. SmolVLA 训练与真机推理

**训练(全量):**

```bash
lerobot-train \
  --dataset.repo_id=niuwengang123/lerobot_dataset_put_toy \
  --dataset.root=$DATA_ROOT/lerobot_dataset_put_toy \
  --dataset.revision=main \
  --dataset.streaming=false \
  --policy.type=smolvla \
  --output_dir=$OUTPUT_DIR/lerobot/output \
  --job_name=toy_smolvla \
  --policy.device=cuda \
  --wandb.enable=true \
  --wandb.project=toy_project_smolvla \
  --policy.push_to_hub=false \
  --steps=40000 \
  --batch_size=8
```

**训练(从 `lerobot/smolvla_base` 微调):**

```bash
lerobot-train \
  --policy.path=lerobot/smolvla_base \
  --dataset.repo_id=niuwengang123/lerobot_dataset_put_toy \
  --dataset.root=$DATA_ROOT/lerobot_dataset_put_toy \
  --dataset.revision=main \
  --dataset.streaming=false \
  --output_dir=$OUTPUT_DIR/lerobot/output \
  --job_name=toy_smolvla \
  --policy.device=cuda \
  --policy.empty_cameras=1 \
  --rename_map='{"observation.images.top": "observation.images.camera1", "observation.images.wrist": "observation.images.camera2"}' \
  --wandb.enable=true \
  --wandb.project=toy_project_smolvla \
  --policy.push_to_hub=false \
  --steps=40000 \
  --batch_size=8
```

> `--rename_map` 把数据集的相机键名映射到 checkpoint 期望的 `camera1/camera2`;
> `--policy.empty_cameras=1` 补齐相机槽位。微调和推理时都要带上。

<img src="media/smolvla_train_curve.png" alt="SmolVLA 训练曲线" width="500">

**真机推理:**

```bash
lerobot-rollout \
  --strategy.type=base \
  --robot.type=so101_follower \
  --robot.port=/dev/ttyACM1 \
  --robot.cameras='{"wrist":{"type":"opencv","index_or_path":"/dev/video4","width":640,"height":480,"fps":30,"fourcc":"MJPG"},"top":{"type":"opencv","index_or_path":"/dev/video0","width":640,"height":480,"fps":30,"fourcc":"MJPG"}}' \
  --robot.id=g_follower_arm \
  --rename_map='{"observation.images.top":"observation.images.camera1","observation.images.wrist":"observation.images.camera2"}' \
  --display_data=false \
  --task="Put the toy on the plate" \
  --duration=10000 \
  --policy.path=$OUTPUT_DIR/model/smolvla_040000/040000/pretrained_model
```

真机演示(SmolVLA):

![SmolVLA 真机演示](media/smolvla_infer.gif)

(动图;完整视频:[smolvla_infer.mp4](media/smolvla_infer.mp4))

> 真机与仿真共用同一套 SmolVLA 管线与 LeRobot 数据格式。算法层面的改进思路——
> 在线 RL 的探索、前沿做法的对照——见下一章。

<a id="improve"></a>

## 改进思路

DAGGER(恢复循环)是第一步改进:SFT 65% → 96.7%(见仿真章)。在此基础上继续探索了在线 RL,
并对前沿做法做了对照调研——把"还能怎么改"想清楚。

<a id="improve-rl"></a>

### 在线 RL 的探索与负结果

在"单卡 3090 + 流匹配 SmolVLA + 二值成功奖励"的设置下,端到端在线 RL(GRPO 两轮、pi_RL 式
PPO 多轮)均未超过 SFT/DAGGER 基线(GRPO 从 65% 坍缩至 0%;PPO 从 96.7% 单调下滑)。
三层原因:① 早期实现错误(六个,已全部实测定位并修复);② 探索噪声把中弱策略的成功率打崩
(65%→6%),稀疏二值奖励养不饱 critic;③ 近最优策略上"微扰"的期望净收益为负——前沿做法
(ACT-2 恢复循环、π1 离线优势条件化)本身也绕开了在线 RL 微调这条路。
完整实验、六个 bug 诊断与三仓库代码对照:[docs/rl-experiments.md](docs/rl-experiments.md)。

<a id="improve-frontier"></a>

### 前沿对照的借鉴点

- **SimpleVLA-RL**:GRPO/PPO 作用于离散 action-token(OpenVLA),categorical log-prob 不能直接
  套到连续 flow-matching chunk;可借鉴件 = 二值奖励、组采样、已执行步掩码、非对称 clip。
- **RLinf / smolvla_flow_rl**:连续 flow policy 经随机化积分构造 transition likelihood,
  核心不变量是 rollout 与更新在同一数值面(ratio≈1)。注意 smolvla_flow_rl 不发布结果,
  只是工程基底。
- **π1 / ACT-2**:以离线数据(恢复循环、优势条件化)取代在线微调,与本项目的 DAGGER 路线一致。

<a id="improve-next"></a>

### 若重试 RL 的优先顺序(未验证)

失败分层 DAGGER 扩充 > 冻结 VLA 的受限 residual SAC > 受控 stochastic-flow
advantage-weighted / ART 更新 > 端到端 PPO。

<a id="structure"></a>

## 📁 项目结构

```
so101_vla/
├── README.md                  # 本文件
├── media/                     # 真机复现章节素材(采集演示/训练曲线/真机推理)
├── source/                    # 代码
│   ├── model/smolvla/         #   SmolVLA 模型代码(从 lerobot 0.7.1 抽取的可读副本)
│   └── smolvla_so101/         #   管线包:env / record / dagger / rollout + 训练配置
├── checkpoint/                # 权重(实体目录,sft-65pct 与 dagger-96pct-final)
├── mujoco/                    # MuJoCo 环境(servo-realistic 孪生代码 + 场景 XML/网格)
├── docs/                      # 参考文档 + 实验结果 + README 图片素材
│   ├── setup.md              #   环境搭建与已知坑
│   ├── report.md              #   详细中文报告
│   ├── experiments.md         #   实验汇总
│   ├── rl-experiments.md      #   RL 尝试归档(非主线)
│   └── assets/                #   demo gif、学习曲线、关键帧
├── data/                      # LeRobot 数据集(可再生成:record.py / dagger.py)
└── plan.md                    # 原始任务计划
```

> 说明:训练产物(outputs/)与评估输出(results/)不随仓库保留;实验结果数字与关键图已归档在
> docs/ 与 README。数据集由 source/smolvla_so101/record.py、dagger.py 确定性再生成。

<a id="refs"></a>

## 🔗 参考

- 任务与仿真:[Aron0709/so101-sim2real](https://github.com/Aron0709/so101-sim2real)、
  [mujoco_menagerie/robotstudio_so101](https://github.com/google-deepmind/mujoco_menagerie/tree/main/robotstudio_so101)
- 模型:[huggingface/lerobot](https://github.com/huggingface/lerobot)(SmolVLA 官方实现)、
  [lerobot/smolvla_base](https://huggingface.co/lerobot/smolvla_base)
- 前沿对照(调研归档):π1([docs/pi1.pdf](docs/pi1.pdf))、ACT-2、SimpleVLA-RL、RLinf、smolvla_flow_rl

<a id="license"></a>

## 📄 许可

- 本仓库代码:MIT(见 [LICENSE](LICENSE))。
- source/model/smolvla/:来自 lerobot(Apache-2.0,见其中 LEROBOT_LICENSE.txt)。
- mujoco/so101_sim2real/:来自 so101-sim2real(MIT,见其中 LICENSE.orig.txt);
  MuJoCo 模型来自 Menagerie(Apache-2.0)。
