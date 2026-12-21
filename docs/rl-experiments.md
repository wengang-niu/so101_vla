# RL 实验档案(已从主报告移除)

> 本文件归档在线强化学习实验的完整记录:方法、代码、诊断与负结果。主报告(report.md)仅保留
> 数据采集 → SFT → DAGGER 主线。此文件不作为交付承诺,只作实验留痕与面试素材。

## 结论摘要(诚实版)

在"单卡 3090 + 流匹配 SmolVLA + 二值成功奖励 + servo-realistic 仿真"的设置下,端到端在线 RL
(GRPO 两轮、pi_RL 式 PPO 多轮配置)均未超过 SFT/DAGGER 基线:

| 实验 | 起点 | 结果 |
|---|---|---|
| GRPO v1 | 65% SFT | 坍缩至 0% |
| GRPO v2(+BC 锚/软化优势) | 65% SFT | 35–50% 震荡,未超基线 |
| pi_RL 式 PPO(修复全部 6 个实现 bug 后) | 96.7% DAGGER | 100→85→45→5 单调下滑 |
| pi_RL 式 PPO | 65% SFT | 75→0 坍缩 |

**三层原因**:① 早期为实现错误(全部已实测定位并修复);② 探索噪声(似然的代价)把中弱策略
成功率打崩(65%→6%),稀疏二值奖励养不饱 critic;③ 近最优策略上"微扰"的期望净收益为负,
且前沿做法(ACT-2 恢复循环、π1 离线优势条件化)本身也绕开了在线 RL 微调这条路。

**对方法的修正认识**(调研 RLinf/SimpleVLA-RL/smolvla_flow_rl + DPPO/FQL/IDQL/SERL 后):
- SimpleVLA-RL 的 GRPO/PPO 作用于**离散 action-token**(OpenVLA),其 categorical log-prob 不能
  直接套到连续 flow-matching chunk;其可借鉴件 = 二值奖励、组采样、已执行步掩码、非对称 clip。
- 连续 flow policy 可经**随机化积分**构造 transition likelihood(pi_RL 路线),但必须保证 rollout
  与更新在同一数值面(ratio≈1 不变量),这正是 smolvla_flow_rl / RLinf 的设计核心。
- smolvla_flow_rl **不发布结果**,只交付工程基底;不能把它当作"方法已验证有效"的证据。
- 若未来重试 RL,优先顺序建议(未验证):失败分层 DAGGER 扩充 > 冻结 VLA 的受限 residual
  SAC > 受控的 stochastic-flow advantage-weighted/ART 更新 > 端到端 PPO。

## 记录留存

- RL 实现代码、训练检查点与训练日志均已随仓库清理删除;**本文件是 RL 实验的唯一留痕**
  (方法、配置、结果轨迹与六个 bug 诊断)。

## 六个实测定位的实现 bug(pi_RL PPO 移植期间)

1. ValueHead 的 gelu 初始化增益映射(torch calculate_gain 不认 gelu → relu 表项)
2. train 模式重算引入似然偏差(实测 eval 模式 diff=0.000000 逐位一致 → 重算全程 eval 模式)
3. 前向存在批次组成依赖(batch=1 vs 2 的 chain 差 0.02,实测)→ 采样/重算统一 batch-1
4. 观测陈旧(segment 段末新观测未回传,策略永远看初始画面 → 奖励恒零)
5. 优势张量行列错位(env-major 展平 vs 决策池 decision-major 索引)
6. 无 critic 预热时,未收敛价值函数的噪声优势(±1.8)摧毁 96.7% 策略(eval 崩到 0%)→
   warmup-updates=20 后 100% 守住

## 三仓库代码对照要点

- **SimpleVLA-RL**(verl):GRPO 组相对优势 + 二值 eval_success + finish_step 掩码 + 非对称 clip;
  离散 token 的 log-prob;8×A800。
- **RLinf**:具身 RL 框架;openpi 路径的 flow SDE/CPS/noise 采样器与 Gaussian logprob;
  ART(组 reward covariance 引导)与 PPO losses;含 so101 配置(不代表已验证结果)。
- **smolvla_flow_rl**:单卡流匹配 SmolVLA 的 PPO 工程基底;单随机步似然 + 已执行面求和 +
  Dual-clip + PopArt critic + GAE + 截断补偿 + 四种训练面(expert_full_vlm_lora 推荐,
  但该 regime 拒绝 KL 锚——LoRA 开关无法恢复预训练策略)。
