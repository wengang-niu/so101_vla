# SO-101 SmolVLA

**在 $110 的 SO-101 机械臂上,SmolVLA 的完整实践:servo-realistic MuJoCo 仿真闭环(数据采集 → 模型训练 → 模型推理 → 效果评估,经 DAGGER 改进到 96.7%)→ 双任务扩展(一个模型同时完成入碗与堆叠,73.3% 堆叠)→ 真机全链路复现(标定 → 遥操作 → 数据采集 → 训练 → 真机推理)→ 改进思路。**

<div align="center">

![DAGGER 策略成功集,第三视角](docs/assets/demo_success_thirdperson.gif)

*DAGGER 微调后的 SmolVLA 执行"Pick up the cube and place it in the bowl.":抓取、转移、落入碗中,全程约 7 s。*

</div>

<div align="center">

**颜色泛化:红/绿/蓝/黄四色方块,同一模型完成堆叠(上)与入碗(下),每条演示标注其执行的指令**

| <img src="docs/assets/demo_stack_red.gif" width="95%"> | <img src="docs/assets/demo_stack_green.gif" width="95%"> | <img src="docs/assets/demo_stack_blue.gif" width="95%"> | <img src="docs/assets/demo_stack_yellow.gif" width="95%"> |
|---|---|---|---|
| Pick up the **red** cube and stack it on top of the **blue** cube. | Pick up the **green** cube and stack it on top of the **blue** cube. | Pick up the **blue** cube and stack it on top of the **green** cube. | Pick up the **yellow** cube and stack it on top of the **green** cube. |

| <img src="docs/assets/demo_bowl_red.gif" width="95%"> | <img src="docs/assets/demo_bowl_green.gif" width="95%"> | <img src="docs/assets/demo_bowl_blue.gif" width="95%"> | <img src="docs/assets/demo_bowl_yellow.gif" width="95%"> |
|---|---|---|---|
| Pick up the **red** cube and place it in the bowl. | Pick up the **green** cube and place it in the bowl. | Pick up the **blue** cube and place it in the bowl. | Pick up the **yellow** cube and place it in the bowl. |

*四色堆叠与入碗成功集,第三视角。*

</div>

<a id="toc"></a>

## 目录

- [MuJoCo 仿真](#sim)
  - [简介](#sim-intro)
  - [方法](#sim-method)
  - [结果](#sim-results)
  - [实验观察](#sim-obs)
  - [堆叠任务(双任务扩展)](#sim-stack)
  - [快速开始](#sim-quick)
- [真机复现(SmolVLA 全链路)](#real)
  - [1. 环境与标定](#real-1)
  - [2. 数据采集与格式](#real-2)
  - [3. 训练与真机推理](#real-3)
- [改进思路](#improve)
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
- **双任务扩展**:同一场景加固定底座方块,一个模型按指令同时完成"入碗"与"堆叠"(详见[堆叠任务](#sim-stack))。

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
| 双任务续训(堆叠任务见[下文](#sim-stack)) | 堆叠 73.3% / 入碗 83.3% | — | 49/60 / 51/60 |
| 颜色条件指令+冻结视觉(随机布局) | 堆叠 38.3% / 入碗 71.7% | — | — |
| 颜色条件指令+视觉 LoRA | 堆叠 78.3% / 入碗 83.3% | — | 55/60 / 52/60 |
| **+DAGGER 轮(最终)** | **堆叠 90.0% / 入碗 98.3%** | **80–95% / 91–99.7%** | **60/60 / 60/60** |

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

<a id="sim-stack"></a>

### 🧱 堆叠任务(双任务扩展)

在同一场景中加一块**固定的底座方块**(颜色与抓取方块一致),模型按指令区分两个任务——
一个模型、一套权重,同时完成"入碗"与"堆叠":

- **任务 0**:`Pick up the cube and place it in the bowl.`(入碗,原任务)
- **任务 1**:`Pick up the cube and stack it on top of the other cube.`(堆叠,新增)

**结果**(从 DAGGER 96.7% 检查点续训 20k 步,数据集 155 集入碗 + 300 集堆叠,各评估 60 集):

| 任务 | 成功率 | 95% CI | lifted 率 | 成功集距目标中位距离 |
|---|---|---|---|---|
| 堆叠(新增) | **73.3% (44/60)** | 61–83% | 49/60 | 6.4 mm |
| 入碗(回归) | 83.3% (50/60) | 72–91% | 51/60 | 29.5 mm |

堆叠从零到 73.3% 只用了一轮 SFT 续训;入碗较单任务 96.7% 遗忘 ~13 点(双任务微调常见,
后续可走 DAGGER 轮恢复,本轮按计划到此为止)。

**堆叠成功集**(第三视角;左:ep 20000,右:ep 20003):

<p align="center">
  <img src="docs/assets/demo_stack_success_thirdperson.gif" width="45%">
  <img src="docs/assets/demo_stack_success_thirdperson_2.gif" width="45%">
</p>

**实现要点**:

- 场景 [scene_pick_place.xml](mujoco/so101_sim2real/assets/so101/scene_pick_place.xml) 增加固定底座方块 `cube_base`(0.10, 0.10);
- 专家策略 [pick_place.py](mujoco/so101_sim2real/pick_place.py) 复用抓取原语,新增 `run_stack`:抓取后**实测方块位姿校正放置目标**(被夹方块相对工具点滞后 ~1 cm,两段 touch-up 后落点偏差 1–2 mm),贴底座顶面留 ~4 mm 间隙松手;
- 成功判定 [evaluation.py](mujoco/so101_sim2real/evaluation.py) 顺序无关(任一方块叠上另一块)+ 速度近零 + **夹爪已松开**(防"夹着悬空"假成功);
- 采集/评估脚本支持 `--task stack`;检查点 `checkpoint/2task-final`。

**颜色泛化**(从 2task-final 续训,红/绿/蓝/黄四色,顶块与底座方块每集随机取色,指令与成功判定不变):

| 任务 | 无颜色基线 | 颜色泛化(60 集) | 95% CI |
|---|---|---|---|
| 堆叠 | 73.3% | **63.3% (38/60)** | 51–74% |
| 入碗 | 83.3% | **78.3% (47/60)** | 66–87% |

按顶块颜色分解(堆叠/入碗):绿 71%/90%、红 69%/92%、黄 67%/56%、蓝 47%/65%——
蓝色最弱(蓝块与蓝碗同色)。两个反例结论:(1) 白色方块与浅色桌面无对比,堆叠仅 19%
(已弃用白→绿);(2) 把碗零样本换成灰色后双任务同步 -13 点(模型过拟合蓝碗外观),
故碗色保持蓝色。检查点 `checkpoint/2task-color-final`(中间结果,已随清理移除,可再生成),数据集 `data/so101-pickplace-2task-color`(910 集)。

**颜色条件指令 + 视觉编码器 LoRA(最终交付)**:指令随颜色动态生成("pick the {红} cube and stack
it on top of the {蓝} cube",堆叠 12 组合、入碗 4 色,两方块强制异色),成功判定按颜色严格匹配
(顶块必须叠在底座上);对齐 SmolVLA 论文口径后,冻结视觉编码器仍卡在"随机底座精确定位"
(堆叠 38.3%);**给 SigLIP 视觉编码器加 LoRA(r=16,attention+MLP)+ 动作专家全训**后,瓶颈被打破:

| 任务 | 颜色指令+冻结视觉 | **+视觉 LoRA** | 无颜色基线 |
|---|---|---|---|
| 堆叠 | 38.3% (23/60) | **78.3% (47/60)** | 73.3% |
| 入碗 | 71.7% (43/60) | **83.3% (50/60)** | 83.3% |

随机布局 + 四色这个更难的任务在 LoRA 视觉适配后**反超固定布局基线**;按颜色分解(堆叠):
蓝 78%、黄 86%、绿 85%、红 67%——蓝色天花板同步打破。检查点 `checkpoint/2task-colorinstr-lora-final`(中间结果,已随清理移除,可再生成),数据集 `data/so101-pickplace-2task-colorinstr`(660 集)。训练起点
`lerobot/smolvla_base`,40k 步,batch 16(视觉反向传播激活受限)。

**DAGGER 轮(最终交付)**:LoRA 模型 on-policy 采 500 集(堆叠 300 + 入碗 200)专家 IK 重标注
("放偏"失败集正是其目标),与原 660 集合并(1160 集),续训 10k 步(batch 64,无 peft):

| 任务 | +视觉 LoRA | **+DAGGER 10k** | 论文真机 |
|---|---|---|---|
| 堆叠 | 78.3% | **90.0% (54/60)** | 90% |
| 入碗 | 83.3% | **98.3% (59/60)** | 75% |

两任务 lifted 均 60/60(100%),"放偏最后一厘米"被根治;堆叠追平论文真机水平,入碗创项目新高
(超过单任务 DAGGER 96.7%)。检查点 `checkpoint/2task-colorinstr-dagger-final`,
数据集 `data/so101-pickplace-2task-colorinstr-dagger`(1160 集)。

**后续探索**(负结果与候选路线,详见 [docs/experiments.md](docs/experiments.md)):ACT 式推理
(精度↑成功率持平、慢 9 倍,弃)、专家闭环控制(全程闭环均劣于开环,弃)、候选清单(多噪声采样、
失败上采样、HG-DAgger 门控、分辨率提升、SL·A 式空间对齐、π1 式辅助头等)。

**四色堆叠成功集**(第三视角,每条标注执行的指令):

| <img src="docs/assets/demo_stack_red.gif" width="95%"> | <img src="docs/assets/demo_stack_green.gif" width="95%"> | <img src="docs/assets/demo_stack_blue.gif" width="95%"> | <img src="docs/assets/demo_stack_yellow.gif" width="95%"> |
|---|---|---|---|
| red on blue | green on blue | blue on green | yellow on green |

**四色入碗成功集**(第三视角,每条标注执行的指令,见页首 hero 区汇总):

| <img src="docs/assets/demo_bowl_red.gif" width="95%"> | <img src="docs/assets/demo_bowl_green.gif" width="95%"> | <img src="docs/assets/demo_bowl_blue.gif" width="95%"> | <img src="docs/assets/demo_bowl_yellow.gif" width="95%"> |
|---|---|---|---|
| red cube | green cube | blue cube | yellow cube |

<a id="sim-quick"></a>

### ⚡ 快速开始

```bash
# 环境:conda env so101_sim 已包含 lerobot 0.7.1 + mujoco 4.1 + torch 2.11(cu128)
source /home/root123/software/miniforge3/etc/profile.d/conda.sh && conda activate so101_sim
cd source
# 注意:data/ 已存在同名数据集时,采集/合并命令会报 FileExistsError,先删除或换 --name 再跑

# 0. 数据(推理与训练均需,确定性可再生成;首次运行先执行第 2 步采集)
#    第 1 步推理依赖数据集提供 feature 元信息;仓库自带 16 集小样例 data/sample-so101-pickplace,
#    仅作演示;正式评估请用完整数据集(磁盘保留,不进仓库)。

# 1. 推理演示(最终双任务策略:堆叠 90.0% / 入碗 98.3%,60 集评估 + 5 条录像)
python -m smolvla_so101.rollout \
  --checkpoint ../checkpoint/2task-colorinstr-dagger-final \
  --dataset ../data/so101-pickplace-2task-colorinstr-dagger \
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

# 5. 双任务(入碗 + 堆叠):采集 → 合并 → 从 DAGGER 检查点续训 → 评估
python -m smolvla_so101.record --episodes 160 --workers 8 --seed 0 --name so101-pickplace-v2
python -m smolvla_so101.record --episodes 300 --workers 8 --seed 0 --name so101-pickplace-stack --task stack
lerobot-edit-dataset --new_repo_id so101-pickplace-2task \
  --new_root ../data/so101-pickplace-2task \
  --operation.type merge \
  --operation.repo_ids "['so101-pickplace-v2', 'so101-pickplace-stack']" \
  --operation.roots "['../data/so101-pickplace-v2', '../data/so101-pickplace-stack']"
CUDA_VISIBLE_DEVICES=1 lerobot-train --config_path smolvla_so101/configs/smolvla_2task_train.yaml
# 评估(堆叠 / 入碗各 60 集)
python -m smolvla_so101.rollout --checkpoint ../checkpoint/2task-final \
  --dataset ../data/so101-pickplace-2task --episodes 60 --record-videos 5 --task stack --tag demo
python -m smolvla_so101.rollout --checkpoint ../checkpoint/2task-final \
  --dataset ../data/so101-pickplace-2task --episodes 60 --record-videos 5 --task pickplace --tag demo
```

<a id="real"></a>

## 真机复现(SmolVLA 全链路)

同一套 SmolVLA 管线,也在真机上完整跑通了全链路:SO-101 leader + follower 双臂(Feetech STS3215 舵机)、
腕部 + 顶部双路 USB 相机(640×480 @ 30fps)、40 集遥操作数据(`niuwengang123/lerobot_dataset_put_toy`),
任务为 **"Put the toy on the plate"**(把玩具放到盘子上)。

<a id="real-1"></a>

### 1. 环境与标定

**软件环境**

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

**舵机标定**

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

**遥操作**

```bash
lerobot-teleoperate \
  --robot.type=so101_follower \
  --robot.port=/dev/ttyACM1 \
  --robot.id=g_follower_arm \
  --teleop.type=so101_leader \
  --teleop.port=/dev/ttyACM0 \
  --teleop.id=g_leader_arm
```

<a id="real-2"></a>

### 2. 数据采集与格式

**数据采集**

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

**数据格式(LeRobotDataset v3.0)**

- **`data/`** — 数值:每帧一行 parquet(action、observation.state、时间戳、各种 index)
- **`videos/`** — 图像:每个相机一个子目录,帧编进 mp4(av1/yuv420p/30fps)
- **`meta/`** — 描述:`info.json`(身份信息)、`stats.json`(统计)、`tasks.parquet`(任务)、`episodes/`(每集元数据)

**数据可视化**

- https://huggingface.co/spaces/lerobot/visualize_dataset
- http://io-ai.tech/lerobot

**Hugging Face 上传 / 下载**

```bash
pip install huggingface_hub
hf auth login        # 交互式登录,勿硬编码 token
hf upload niuwengang123/lerobot_dataset_put_toy ./data/ --repo-type=dataset
hf download --repo-type dataset niuwengang123/lerobot_dataset_put_toy --local-dir ./data
```

<a id="real-3"></a>

### 3. 训练与真机推理

**训练监控**

```bash
pip install wandb && wandb login   # 交互式登录,勿硬编码 API key
pip install nvitop                 # 盯显存 / 利用率
```

**SmolVLA 训练与真机推理**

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

> 真机与仿真共用同一套 SmolVLA 管线与 LeRobot 数据格式。算法层面还有哪些方向可以改进——
> 见下一章。

<a id="improve"></a>

## 改进思路

几个可能有改进的方向:

1. **失败分层 DAGGER 扩充**:按失败模式分层采集与重标注,继续扩大恢复标签的覆盖。
2. **受控在线 RL**:冻结 VLA 加受限 residual SAC,或受控 stochastic-flow
   advantage-weighted / ART 更新。
3. **域随机化 sim2real**:把 mujoco/so101_sim2real 的 randomization 组件接进采集管线,
   缩小 sim2real 差距,支撑仿真策略迁移到真机。
4. **多任务扩展(已部分实施)**:canonical 指令双任务(入碗 + 堆叠)已交付——堆叠 73.3% / 入碗 83.3%,
   见[堆叠任务](#sim-stack);后续方向:颜色泛化、三任务扩展、组合泛化(拾取 → 堆叠 → 入碗)、
   以及用 DAGGER 轮修复入碗遗忘。

<a id="structure"></a>

## 📁 项目结构

```
so101_vla/
├── README.md                  # 本文件
├── media/                     # 真机复现章节素材(采集演示/训练曲线/真机推理)
├── source/                    # 代码
│   ├── model/smolvla/         #   SmolVLA 模型代码(从 lerobot 0.7.1 抽取的可读副本)
│   └── smolvla_so101/         #   管线包:env / record / dagger / rollout + 训练配置
├── checkpoint/                # 权重(实体目录:2task-colorinstr-dagger-final,最终交付)
├── mujoco/                    # MuJoCo 环境(servo-realistic 孪生代码 + 场景 XML/网格)
├── docs/                      # 参考文档 + 实验结果 + README 图片素材
│   ├── setup.md              #   环境搭建与已知坑
│   ├── report.md              #   详细中文报告
│   ├── experiments.md         #   实验汇总
│   ├── rl-experiments.md      #   RL 尝试归档(非主线)
│   └── assets/                #   demo gif、学习曲线、关键帧
├── data/                      # LeRobot 数据集(可再生成:record.py / dagger.py)
│   └── sample-so101-pickplace/#   随仓库分发的 16 集小样例(每任务每色 2 集,供演示/快速推理)
└── plan.md                    # 原始任务计划
```

> 说明:训练产物(outputs/)与评估输出(results/)不随仓库保留;实验结果数字与关键图已归档在
> docs/ 与 README。数据集由 source/smolvla_so101/record.py、dagger.py 确定性再生成,
> 仓库数据目录保留合并后的最终数据集(so101-pickplace-sim、so101-pickplace-2task)。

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
