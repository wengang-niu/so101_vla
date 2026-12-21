# SmolVLA 模型代码(可读副本)

本目录是从 **lerobot 0.7.1** 的 `lerobot/policies/smolvla/` 抽取的**阅读用副本**
(Apache-2.0,许可见 LEROBOT_LICENSE.txt)。文件内容与原版一致,仅为方便阅读理解。

> **运行路径不变**:训练/推理仍走 so101_sim 环境中安装的 lerobot(其公开 API),
> 因此效果与全部实验结果保持一致。本目录的 import 仍指向 lerobot 的共享基建
> (configs 注册表 / PreTrainedPolicy / processor 管线 / vla_utils 等),不作为独立可运行模块。

## 架构总览

```
图像×2 + 状态 + 语言指令
        │
        ▼
┌─────────────────────────────────────────┐
│ SmolVLM2-500M-Video-Instruct(冻结)      │ ← 视觉编码器 + 语言骨干
│   embed_prefix: 图像 patch + 语言 token   │
│   + 状态(经 state_proj 投影)嵌入          │
└──────────────┬──────────────────────────┘
               │ KV cache
               ▼
┌─────────────────────────────────────────┐
│ lm_expert(可训练 ~106M)                  │ ← 动作专家(16 层,交叉注意力)
│   embed_suffix: 带噪动作 x_t + 时间嵌入    │
│   denoise_step: 预测速度场 v_t            │
└──────────────┬──────────────────────────┘
               │ action_out_proj
               ▼
      流匹配去噪(num_steps=10)→ 动作块 (50 步 × 6 维)
```

## 文件导读

| 文件 | 行数 | 内容 |
|---|---|---|
| configuration_smolvla.py | 163 | `SmolVLAConfig` 全部超参与默认值:chunk_size=50、n_action_steps=50、resize (512,512)、num_steps=10、freeze_vision_encoder / train_expert_only / train_state_proj 冻结开关、optimizer/scheduler 预设 |
| smolvlm_with_expert.py | 574 | `SmolVLMWithExpertModel`:加载 SmolVLM2 骨干 + 动作专家(lm_expert);`split_hub_reference` 处理 hub 路径 |
| modeling_smolvla.py | 863 | **核心**。`SmolVLAPolicy`(训练/推理入口,select_action 队列)+ `VLAFlowMatching`(流匹配损失与采样) |
| processor_smolvla.py | 82 | 前后处理器编排:rename → batch → newline task → tokenizer → device → normalize;反归一化 |

### modeling_smolvla.py 关键函数

| 函数/类 | 大约行号 | 作用 |
|---|---|---|
| `SmolVLAPolicy.__init__` | 144 | 组装 `VLAFlowMatching`,按 config 冻结各面(set_requires_grad) |
| `select_action` | 256 | 单步推理:队列空时生成 50 步块,逐步弹出 |
| `forward` | 293 | 训练:构造 (x_t, u_t) 流匹配目标,MSE 损失;支持 reduction="none" 逐样本损失 |
| `prepare_images` | 385 | 图像 → [0,1] → resize+pad 到 512×512 → [-1,1](SigLIP 口径) |
| `prepare_state / prepare_action` | 462/468 | 状态/动作 pad 到 max_dim=32 |
| `VLAFlowMatching.sample_actions` | 776 | 采样:embed_prefix → 建 KV cache → euler 积分去噪 → 裁剪到 6 维 |
| `VLAFlowMatching.forward` | 741 | 流匹配损失体:make_flow_matching_inputs + 速度场回归 |

### 关键设计点(面试可讲)

1. **流匹配动作头**:动作块由"从噪声到动作"的速度场积分生成;`FlowConvention.NOISE_AT_ONE`,
   损失 = MSE(v_θ(x_t,t), u_t),其中 x_t = t·action + (1−t)·noise、u_t = action − noise。
2. **冻结策略**:freeze_vision_encoder=True、train_expert_only=True → 只训动作专家与投影层
   (~106M / 450M 总参数),显存仅 ~7.4GB,3090 可微调。
3. **状态作为 token**:状态经 `state_proj` 投影后以单个 token 追加在语言 token 之后。
4. **推理与训练同一采样器**:euler_integrate 常数步长网格,保证推理与训练分布一致。
