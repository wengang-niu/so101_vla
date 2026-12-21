# SO-101 SmolVLA

**在 servo-realistic 仿真数字孪生中,用 SmolVLA 实现 $110 SO-101 机械臂的 pick-and-place:数据采集 → 模型训练 → 模型推理 → 效果评估。**

<div align="center">

![DAGGER 策略成功集,第三视角](docs/assets/demo_success_thirdperson.gif)

*DAGGER 微调后的 SmolVLA 执行"Pick up the cube and place it in the bowl.":抓取、转移、落入碗中,全程约 7 s。*

</div>

## 🏡 简介

本项目在 **servo-realistic 的 MuJoCo 数字孪生**中完成 SmolVLA 的完整闭环:

- **仿真真实度**:Feetech STS3215 舵机模型 —— 命令 10 ms 延迟、4096 tick 位置量化、±1 tick 死区、
  0.5° 齿轮间隙、堵转饱和、反电动势;控制 50 Hz、物理 2 ms。策略在仿真中的行为与真机同分布。
- **模型**:[lerobot/smolvla_base](https://huggingface.co/lerobot/smolvla_base)
  (SmolVLM2-500M 骨干 + π0 式流匹配 action expert),450M 参数,冻结视觉编码器、
  训练 VLM 文本骨干与流匹配动作专家(动作专家 ~106M),单张 RTX 3090 24GB 可训。
- **结果**:SFT 65% → **DAGGER 96.7%**,与脚本专家 98% 持平;在线 RL 尝试已归档(未超基线)。

## 🧠 方法

```mermaid
flowchart LR
    subgraph 数据
        A[脚本专家策略<br/>IK + min-jerk] -->|155 集成功演示*| B[LeRobot v3 数据集]
    end
    subgraph 训练
        B --> C[SFT 微调<br/>lerobot-train 20k 步]
        C --> D[65% 策略]
        D -->|on-policy rollout| E[DAGGER<br/>专家 IK 状态条件化重标注]
        E -->|300 集成败全保留| F[合并重训 15k 步]
    end
    subgraph 推理
        F --> G[96.7% 策略<br/>50 步流匹配块推理]
    end
    subgraph 评估
        G --> H[60 集固定种子评估<br/>Wilson 区间 + 录像]
    end
```

**DAGGER(核心提分手段)**:模型自己 rollout,专家(确定性脚本策略)对模型的**每一个实测状态**
用 IK 重解到下一名义路径点,把"走偏后如何恢复"的标签喂回训练——对标 ACT-2 的恢复循环,
把"从未抓起"的分布偏移失败模式从 86% 打到 0。

模型架构与流匹配细节见 [source/model/smolvla/README.md](source/model/smolvla/README.md)。

## 🏆 结果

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

## 📊 实验观察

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

## ⚡ 快速开始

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

## 📁 项目结构

```
so101_vla/
├── README.md                  # 本文件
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

## 🔗 参考

- 任务与仿真:[Aron0709/so101-sim2real](https://github.com/Aron0709/so101-sim2real)、
  [mujoco_menagerie/robotstudio_so101](https://github.com/google-deepmind/mujoco_menagerie/tree/main/robotstudio_so101)
- 模型:[huggingface/lerobot](https://github.com/huggingface/lerobot)(SmolVLA 官方实现)、
  [lerobot/smolvla_base](https://huggingface.co/lerobot/smolvla_base)
- 前沿对照(调研归档):π1([docs/pi1.pdf](docs/pi1.pdf))、ACT-2、SimpleVLA-RL、RLinf、smolvla_flow_rl

## 📄 许可

- 本仓库代码:MIT(见 [LICENSE](LICENSE))。
- source/model/smolvla/:来自 lerobot(Apache-2.0,见其中 LEROBOT_LICENSE.txt)。
- mujoco/so101_sim2real/:来自 so101-sim2real(MIT,见其中 LICENSE.orig.txt);
  MuJoCo 模型来自 Menagerie(Apache-2.0)。
