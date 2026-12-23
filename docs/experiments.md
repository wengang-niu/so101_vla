# 实验结果汇总

所有数字来自本仓库固定口径的仿真评估(60 集、固定种子段、与训练集不重叠),Wilson 95% 区间。
脚本专家基线来自上游 [so101-sim2real](https://github.com/Aron0709/so101-sim2real) README。

## 主结果

| 方法 | 成功率 | 95% CI | 落碗中位距离 | lifted 率 |
|---|---|---|---|---|
| 脚本策略(上游参照) | 98% (59/60) | 91–100% | — | 100% |
| Zero-shot(lerobot/smolvla_base) | 0% (0/30) | 0–11% | 218 mm | 0% |
| SFT 微调(155 演示*,20k 步) | 65% (39/60) | 52–76% | 34.5 mm(p90 213 mm) | 70% |
| **SFT + DAGGER(300 集重标注,15k 步)** | **96.7% (58/60)** | **89–99%** | **30.9 mm(p90 38 mm)** | **100%** |

**双任务续训**(从 dagger-96pct-final,455 集 = 155 入碗 + 300 堆叠,20k 步,各 60 集评估):

| 任务 | 成功率 | 95% CI | 成功集距目标中位距离 | lifted 率 |
|---|---|---|---|---|
| 堆叠(新增) | 73.3% (44/60) | 61–83% | 6.4 mm | 49/60 |
| 入碗(回归) | 83.3% (50/60) | 72–91% | 29.5 mm | 51/60 |

5k 步快评堆叠即达 4/5;终态失败分布:堆叠 16 个失败中 11 个"从未抓起"、5 个"抓起后放置失败",
与单任务 SFT 65% 时的失败模式同源(分布偏移),DAGGER 轮是既定恢复配方(本轮按计划未执行)。

![学习曲线](assets/learning_curve.png)

## SFT 训练曲线(每 2k 步末值 loss)

| step | 2K | 4K | 6K | 8K | 10K | 12K | 15K | 20K |
|---|---|---|---|---|---|---|---|---|
| loss | 0.063 | 0.038 | 0.027 | 0.021 | 0.015 | 0.012 | 0.009 | 0.007 |

## 失败模式分析(SFT 65% 检查点,60 集)

- 成功/失败的方块位置分布无差异——不是空间泛化问题。
- 21 个失败:18 个"从未抓起"(86%)、3 个"抓起后掉落"——模仿学习的分布偏移。
- DAGGER 后该失败模式消失(lifted 100%),与 ACT-2 的"恢复循环"配方一致。

## 数据与计算

| 项 | 值 |
|---|---|
| SFT 数据集 | 155 集* / 60,605 帧 @ 50 Hz(开环脚本演示,仅保留成功) |
| DAGGER 数据集 | 300 集 / 113,025 帧(状态条件化 IK 重标注,成败全保留) |
| 双任务数据集 | 455 集 / 182,405 帧(入碗 155 + 堆叠 300,脚本演示全成功保留) |
| SFT 训练 | 20k 步 × batch 32,3h25m,显存 7.4GB / 24GB |
| DAGGER 重训 | 15k 步 × batch 32,3h10m |
| 双任务续训 | 20k 步 × batch 32,4h19m,从 dagger-96pct-final 起训(GPU 1) |
| 硬件 | RTX 3090 24GB · lerobot 0.7.1 · mujoco 4.1 |

## 演示

| 文件 | 内容 |
|---|---|
| [demo_success_thirdperson.gif](assets/demo_success_thirdperson.gif) | DAGGER 策略成功集(第三视角 showcase 相机) |
| [demo_stack_success_thirdperson.gif](assets/demo_stack_success_thirdperson.gif) | 双任务模型堆叠成功集(第三视角,ep 20000) |
| [demo_stack_success_thirdperson_2.gif](assets/demo_stack_success_thirdperson_2.gif) | 双任务模型堆叠成功集(第三视角,ep 20003) |
| [scripted_expert_demo.gif](assets/scripted_expert_demo.gif) | 脚本专家演示(上游仓库) |
| [preview_start/grasp/place/done.png](assets/preview_start.png) | 成功集关键帧:起点 → 抓取 → 转移 → 完成 |

## RL 尝试(已归档,非主线)

在线强化学习(GRPO 两轮、pi_RL 式流匹配 PPO)在单卡 + 稀疏二值奖励设置下均未超过基线,
完整记录见 [rl-experiments.md](rl-experiments.md)。

> \* 历史训练 155 集(60,605 帧);磁盘确定性重生成数据集为 150 集/58,650 帧(150/155 通过成功率过滤),差异不影响 96.7% 交付。
