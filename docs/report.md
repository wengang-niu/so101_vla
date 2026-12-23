# SO-101 方块→碗 Pick-and-Place:SmolVLA 实施报告

> 任务:在 servo-realistic 仿真数字孪生中,用 SmolVLA 实现 SO-101 机械臂 pick-and-place 的数据采集、训练、推理与效果评估。
> 环境:lerobot 0.7.1 · mujoco 4.1 · PyTorch 2.11 (cu128) · RTX 3090 24GB · Python 3.12(conda env: so101_sim)
> 仿真来源:[mujoco_menagerie/robotstudio_so101](https://github.com/google-deepmind/mujoco_menagerie/tree/main/robotstudio_so101) 模型 + [Aron0709/so101-sim2real](https://github.com/Aron0709/so101-sim2real) 伺服级数字孪生(MIT,抽取所需模块 vendored 进本项目)

## 1. 任务与环境

- **任务**:语言指令 "Pick up the cube and place it in the bowl." 控制 6 关节(5 DOF + gripper)SO-101 将 25 mm 方块拾起放入碗中。
- **仿真真实度**:Feetech STS3215 伺服模型 —— 命令 10 ms 延迟、4096 tick 位置量化、±1 tick 死区、0.5° 齿轮间隙、2.94 N·m 堵转饱和、反电动势(空载 4.9 rad/s);控制频率 50 Hz,物理步长 2 ms。
- **观测**:`observation.state`(6 维,弧度,编码器量化视角)+ `observation.images.overhead`(640×480 俯视)+ `observation.images.wrist`(320×240 腕部)。
- **动作**:6 维绝对关节目标(弧度)。
- **成功判定**:方块静止于碗内(距碗心 < 45.75 mm 且 z < 35 mm),与上游仓库口径一致。

## 2. 数据采集

- 演示来源:上游仓库的 scripted pick-and-place 策略(IK + min-jerk,开环,无 sag 补偿——闭环校正段会引入 ±0.06 rad 无教学意义的抖动)。
- 每 episode:随机方块位姿(x∈[0.17,0.27] m,y∈[0.04,0.16] m,yaw∈[-π,π]),固定 HOME 起点,约 550 帧 @ 50 Hz(≈11 s 仿真时间)。
- 仅保留成功 episode(判定同 §1);失败/不稳定直接丢弃。
- 帧对齐遵循 LeRobot 约定:framek = (obsk, actionk),actionk 在 obsk 状态下发出。已修复一版实现中"动作与执行后观测配对"造成的标签滞后问题(代码审查发现)。
- 存储:LeRobot v3 数据集(parquet 帧数据 + H.264 MP4 视频,pyav 编码),8 进程并行采集,lerobot-edit-dataset merge 合并。

**采集结果**

| 指标 | 值 |
|---|---|
| 请求 episode 数 | 160 |
| 保留(成功)episode 数 | 155*(97%)|
| 总帧数 / fps | 60,605 / 50 |
| 平均 episode 长度 | ~391 帧(≈7.8 s)|
| 数据集大小 | ~270 MB |
| 墙钟耗时 | 7.6 min(8 进程并行)|

失败剔除:5 集(开环脚本策略在个别方块位姿下抓空/掉落,与上游仓库报告的开环 98% 一致)。

## 3. 模型训练

- 起点:`lerobot/smolvla_base`(SmolVLM2-500M-Video-Instruct 骨干,pi0 式流匹配 action expert,chunk_size=50)。
- 冻结视觉编码器,仅训练 action expert(约 106M 可训练参数),bf16。
- 相机映射:`overhead→camera1`、`wrist→camera2`(与 base 的三相机结构兼容,camera3 缺省不报错)。
- 超参:steps=20,000 · batch_size=32(有效 batch 32)· lr=1e-4 cosine(warmup 1000,lerobot 0.7 自动按步数缩放 warmup→666、decay→20000)· bf16 · eval_split=0.1(每 1000 步验证)· 检查点每 2500 步保存。
- 训练速度:1.6-1.9 step/s,约 0.53 s/步,显存 7.4 GB / 24 GB;20k steps 总耗时 3h25m。
- 训练曲线(每 2k 步末值):

| step | loss | lr |
|---|---|---|
| 2K | 0.063 | 9.9e-5 |
| 4K | 0.038 | 9.3e-5 |
| 6K | 0.027 | 8.3e-5 |
| 8K | 0.021 | 7.0e-5 |
| 10K | 0.015 | 5.6e-5 |
| 12K | 0.012 | 3.5e-5 |
| 15K | 0.009 | 1.9e-5 |
| 20K(终) | **0.007** | 2.5e-6 |

- 验证 loss:step 20000 时 eval_loss=0.0211(训练 0.007,无过拟合)。

## 4. 推理与效果评估

- 推理:50 步(1 s)动作块流匹配采样(10 denoise steps),逐块执行;成功保持 1 s 提前终止;上限 1200 步(24 s)。
- 评估:N episode 固定种子,与训练集不同种子段;录像前 5 条;含 NaN 防护与逐条异常隔离。
- 基线对照:上游仓库脚本策略标称成功率 **98%**(60 ep,同仿真)。

### 结果

| 模型 | 成功率 | 95% CI | 落碗中位距离 | lifted 率 |
|---|---|---|---|---|
| 脚本策略(上游仓库,参照) | 98% (59/60) | 91–100% | — | 100% |
| Zero-shot(base, 未微调) | **0% (0/30)** | 0–11% | 218 mm | 0% |
| SmolVLA 微调后(20k steps) | **65% (39/60)** | 52–76% | 34.5 mm(p90 213 mm) | 70% (42/60) |
| **+ DAGGER(状态条件化 IK 重标注)** | **96.7% (58/60)** | 89–99% | 30.9 mm(p90 38 mm) | **100%** |

DAGGER 后与脚本专家(98%)基本持平;65% 时的头号失败模式"从未抓起"(18/21)完全消失,lifted 率 100%——分布偏移被恢复循环根治,对标 ACT-2 配方。

成功集特征:333–355 步完成(≈7 s,与脚本策略时长一致),落碗距离 11–39 mm —— 成功时行为接近专家水平;失败集多为跑满 1200 步上限(未找到/未抓起方块)。

Zero-shot 说明:base 模型按原配置直接推理(其状态归一化统计来自原训练集、三相机结构以两路运行),该行仅作"未学习即失败"的证据。

### 学习曲线(成功率 vs 训练步数)

![learning curve](assets/learning_curve.png)

| 检查点 | 成功率 |
|---|---|
| 2.5k | 33.3% (4/12) |
| 5k | 33.3% (4/12) |
| 7.5k | 26.7% (4/15) |
| 10k | 66.7% (8/12) |
| 12.5k | 83.3% (10/12) |
| 15k | 50.0% (6/12) |
| 17.5k | 75.0% (9/12) |
| 20k(终) | 65.0% (39/60) |

12 集/点的评估噪声较大(每点 95% CI 半宽约 ±15–25%),整体趋势:2.5k–10k 快速上升,10k 后进入 50–83% 的震荡平台,20k 最终样本(60 集)65% 是平台期内的可靠估计。**继续加训练步数的边际收益有限**,瓶颈不在优化。

### 失败模式分析(20k 检查点,60 集)

- 成功/失败的方块位置分布无差异(均值 0.222/0.094 vs 0.214/0.088)——**不是空间泛化问题**。
- 21 个失败中:18 个"从未抓起"(86%)、3 个"抓起后掉落"(14%)。
- 解释:失败集里模型自身的轨迹逐渐偏离演示分布(模仿学习的分布偏移问题),从俯视单目图估计精确下抓位置本身困难;演示数据来自确定性脚本策略,多样性窄,模型一旦走偏缺少回到演示流形的样本。

### 推理速度

- 策略加载:约 15 s(450M 参数,含 VLM 权重)。
- 单次 50 步(1 s)动作块推理:约 0.5–1 s(10 步去噪流匹配)。
- 成功 episode:约 3–5 s 墙钟(7 个块);跑满 24 s 上限的失败集约 10–15 s。
- 60 集评估总耗时:558 s(≈9.3 s/集,含 5 条录像编码)。

### 录像

- 成功集第三视角 gif:docs/assets/demo_success_thirdperson.gif(README 页首即此演示)
- 关键帧:docs/assets/preview_start / grasp / place / done.png
- (完整 mp4 录像属运行产物,推理命令 `--record-videos N` 可再生成)

## 5. 双任务扩展(堆叠)

在 DAGGER 96.7% 的单任务基础上做指令跟随扩展:同一场景、同一模型,按指令区分两个任务。

**任务与场景**:场景新增一块固定在 (0.10, 0.10) 的底座方块 `cube_base`(与被抓方块同色),两任务共用
全部物体,仅指令文本不同——任务 0 "Pick up the cube and place it in the bowl.",任务 1
"Pick up the cube and stack it on top of the other cube."。

**专家策略**:`ScriptedPickPlace.run_stack` 复用抓取原语,放置前**实测方块位姿校正目标**(被夹方块
相对工具点有 ~1 cm 滞后,两段 touch-up 后落点偏差 1–2 mm),贴底座顶面留 ~4 mm 下落间隙松手。
**成功判定**顺序无关(任一方块叠上另一块):中心距 <2 cm、上层高度 0.03–0.045 m、速度近零、
**夹爪已松开**(防"夹着悬空"假成功)。

**数据与训练**:专家演示采集 155/160(入碗)+ 300/300(堆叠)全成功保留,合并 455 集/182,405 帧;
从 dagger-96pct-final 续训 20k 步(bs 32,GPU 单卡)。

**结果**(各 60 集):

| 任务 | 成功率 | 95% CI | lifted | 成功集距目标中位距离 |
|---|---|---|---|---|
| 堆叠(新增) | **73.3% (44/60)** | 61–83% | 49/60 | 6.4 mm |
| 入碗(回归) | 83.3% (50/60) | 72–91% | 51/60 | 29.5 mm |

堆叠从零到 73.3% 只用一轮 SFT 续训,成功轨迹 ~7 s 与脚本专家同量级;入碗较单任务 96.7%
遗忘 ~13 点(双任务微调 + 数据比 2:1 偏新任务)。按计划本轮到此为止,后续恢复路径与单任务
同款:DAGGER 轮(堆叠 on-policy + 专家重标注)预期可把堆叠推到 90%+ 并带动入碗回升。

## 6. 结论与改进方向

### DAGGER(对标 ACT-2 恢复循环)

- 状态条件化 IK 重标注:专家(脚本策略)预计算逐 tick 轨迹,模型 on-policy rollout 的每个观测由专家从**当前实测状态** IK 重解到下一名义路径点(失败回退名义命令);成功/失败集全保留。
- 规模:300 集 × ~377 帧 ≈ 11.3 万帧,与原始 155 集合并(455 集/173,630 帧),从 020000 重训 15k 步。
- **结果:58/60 = 96.7%(95% CI 89–99%)**,lifted 100%,落碗 p90 38mm —— 与脚本专家 98% 持平,"从未抓起"失败模式消失。

**最终结论**:SmolVLA 微调 65%(零样本 0%,脚本专家 98%);**DAGGER 96.7%(58/60,95% CI 89–99%),与专家持平,为最终交付**。双任务续训(同一模型入碗+堆叠)达堆叠 73.3% / 入碗 83.3%,为第二轮交付。

**改进方向(按预期收益排序)**:

1. **双任务 DAGGER 轮**(最高把握):对堆叠采 on-policy 重标注,预期 90%+ 并修复入碗遗忘。
2. **迭代 DAGGER 第二轮**:从 96.7% 策略再采 on-policy 重标注,补"剩余 2/60 失败"的分布,预期 98%+。
3. **演示多样性**:随机化 HOME 起点/approach 高度;对动作加噪声并重新用 IK 重规划(DART 风格);或真人遥操作演示。
4. **推理侧集成**:temporal ensembling(每 25 步重预测并平均)、RTC(lerobot 0.7 支持 rtc_config)。
5. **sim2real**:本仿真已含伺服延迟/量化/间隙,实机部署路径为 LeRobot SO-101 真机配置;实机需重新采集遥操作数据微调(社区案例:199 eps/40k 步 → 实机 84%)。

> 在线强化学习(GRPO / pi_RL 式流匹配 PPO)的实验已完整归档至 docs/rl-experiments.md,
> 不纳入本报告主线。

## 附录:文件清单

- smolvla_so101/env.py — Gymnasium 风格仿真环境(SimRobot 封装 + 双相机渲染,支持 task 0/1)
- smolvla_so101/record.py — 演示数据采集(多进程分片 + merge,`--task pickplace|stack`)
- smolvla_so101/dagger.py — DAGGER 状态条件化 IK 重标注采集(支持 `--task`/`--dataset`)
- smolvla_so101/configs/smolvla_train.yaml — SFT 训练配置
- smolvla_so101/configs/smolvla_dagger_train.yaml — DAGGER 重训配置
- smolvla_so101/configs/smolvla_2task_train.yaml — 双任务续训配置(从 dagger-96pct-final 起训)
- smolvla_so101/rollout.py — 检查点推理评估(`--task pickplace|stack`)
- mujoco/so101_sim2real/ — 从 so101-sim2real 抽取的仿真模块(原始 LICENSE 在内;scene_pick_place.xml 含底座方块)
- docs/rl-experiments.md — 在线 RL 实验档案(不属主线交付)

> \* 历史训练 155 集(60,605 帧);磁盘确定性重生成数据集为 150 集/58,650 帧(150/155 通过成功率过滤),差异不影响 96.7% 交付。
