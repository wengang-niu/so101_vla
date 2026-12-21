# 环境搭建

本项目在 conda 环境 `so101_sim` 中开发与验证(单张 RTX 3090 24GB)。

## 依赖

| 组件 | 版本 | 说明 |
|---|---|---|
| Python | 3.12 | conda 环境 `so101_sim` |
| PyTorch | 2.11.0+cu128 | CUDA 12.8 |
| lerobot | 0.7.1 | SmolVLA 训练/推理框架(模型代码见 source/model/smolvla/) |
| mujoco | 4.1.0 | 仿真(离线渲染可用) |
| numpy / scipy | — | 动力学与 IK |
| num2words | >=0.5.14,<0.6.0 | SmolVLM processor 依赖 |
| pyav | — | 视频编解码(本机 torchcodec 不可用,自动回退 pyav) |

## 从零搭建

```bash
conda create -n so101_sim python=3.12 -y
conda activate so101_sim
pip install torch --index-url https://download.pytorch.org/whl/cu128
pip install "lerobot[smolvla]==0.7.1" mujoco numpy scipy "num2words<0.6.0"
```

## 预下载权重(可选,训练首次运行时也会自动下载)

```bash
python - <<'EOF'
from huggingface_hub import snapshot_download
snapshot_download("lerobot/smolvla_base")
snapshot_download("HuggingFaceTB/SmolVLM2-500M-Video-Instruct")
EOF
```

## 验证安装

```bash
cd source
python -c "
import smolvla_so101
from smolvla_so101.env import So101PickPlaceEnv
env = So101PickPlaceEnv(seed=0); env.reset(); env.close()
print('环境 OK')
"
```

## 已知环境坑

1. **torchcodec 解码不可用**:启动时警告并自动回退 pyav,无需处理。
2. **train 配置必须含 `policy.repo_id` + `policy.push_to_hub: false`**:
   lerobot/smolvla_base 的 hub 配置带 push_to_hub=true,缺失会直接 ValueError。
3. **多进程采集**:lerobot 视频编码器会在 worker 内再 fork,采集脚本必须用
   `multiprocessing.Process` 而非 `Pool`(daemonic 进程禁止再 fork)——本项目 record.py 已如此实现。
4. **前向批次组成依赖**:SmolVLA 前向对 batch 大小有微小差异(实测 batch=1 vs 2 的
   denoise chain 差 0.02),如需逐位可复现请固定 batch=1(rollout 已按此实现)。
