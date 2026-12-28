# checkpoint/ — 权重文件

## 本地检查点(实体目录,只保留各条线的最佳结果)

| 目录 | 成功率(60 集) | 说明 |
|---|---|---|
| `dagger-96pct-final` | **96.7%(单任务最终交付)** | 单任务入碗:SFT 020000 + DAGGER 300 集重标注后重训 15k 步 |
| `2task-colorinstr-dagger-final` | **堆叠 90.0% / 入碗 98.3%(双任务最终交付)** | 颜色条件指令 + 视觉编码器 LoRA + DAGGER 轮(1160 集续训 10k 步) |

> 中间检查点已清理(可经训练配置确定性再生成),血缘链:
> `lerobot/smolvla_base` → SFT(65%) → DAGGER(96.7%) → 双任务(73.3%/83.3%) →
> 颜色噪声(63.3%/78.3%) → 颜色指令+视觉 LoRA(78.3%/83.3%) → **DAGGER 轮(90.0%/98.3%)**。

每个目录都是完整的 lerobot 检查点(见下方结构),推理时传给 rollout 的
`--checkpoint` 参数即可(rollout 会自动解析 `pretrained_model` 子目录)。

## 预训练权重(HuggingFace,训练起始点)

| 仓库 | 说明 | 大小 |
|---|---|---|
| `lerobot/smolvla_base` | SmolVLA 官方预训练策略(流匹配动作专家 + SmolVLM2 骨干权重) | ~865 MiB |
| `HuggingFaceTB/SmolVLM2-500M-Video-Instruct` | VLM 骨干 | ~1.9 GiB |

本机已缓存于 `~/.cache/huggingface/hub/`;训练配置(`source/smolvla_so101/configs/`)通过
`policy.path` 引用 `lerobot/smolvla_base`,首次运行自动下载。

## 检查点结构(lerobot 0.7.1 布局)

```
<dir>/
├── config.json                 # SmolVLAConfig(含冻结开关与全部超参)
├── model.safetensors           # 全部权重(含冻结骨干)
├── policy_preprocessor.json / policy_postprocessor.json
├── policy_*_processor.safetensors   # 归一化统计(与训练数据一致,推理必需)
├── tokenizer/
└── train_config.json           # 训练配置快照(数据、超参、rename_map)
```
