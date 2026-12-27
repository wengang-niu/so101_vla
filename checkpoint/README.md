# checkpoint/ — 权重文件

## 本地检查点(实体目录)

| 目录 | 成功率(60 集) | 说明 |
|---|---|---|
| `dagger-96pct-final` | **96.7%(最终交付)** | SFT 020000 + DAGGER 300 集重标注后重训 15k 步 |
| `sft-65pct` | 65% | lerobot/smolvla_base 在 155 集演示上微调 20k 步 |
| `2task-final` | 堆叠 73.3% / 入碗 83.3% | 双任务续训:从 dagger-96pct-final 起训 20k 步,数据集 455 集(入碗 155 + 堆叠 300) |
| `2task-color-final` | 堆叠 63.3% / 入碗 78.3% | 颜色泛化:从 2task-final 起训 20k 步,910 集(455 旧 + 455 四色随机,红/绿/蓝/黄) |
| `2task-colorinstr-lora-final` | **堆叠 78.3% / 入碗 83.3%** | 颜色条件指令 + 视觉编码器 LoRA:从 smolvla_base 起训 40k 步(batch 16),660 集;训练产物为 PEFT 适配器,归档前已合并为全量权重(自包含) |
| `2task-colorinstr-dagger-final` | **堆叠 90.0% / 入碗 98.3%(最终交付)** | DAGGER 轮:LoRA 模型 on-policy 采 500 集专家重标注,1160 集续训 10k 步(batch 64);两任务 lifted 100% |

> 历史训练用 155 集(60,605 帧);磁盘的确定性重生成数据集为 150 集/58,650 帧。
> DAGGER 中间数据(300 集重标注 + 455 集合并)不在仓库,可经
> `source/smolvla_so101/dagger.py` + `lerobot-edit-dataset` 确定性再生成,最终检查点不受影响。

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
