"""SO-101 SmolVLA 实施包。

数据采集 / 训练 / 推理 的入口模块。mujoco/ 目录下是从 so101-sim2real 仓库(MIT)
抽取的仿真数字孪生代码(servo-realistic MuJoCo 模型),详见 mujoco/so101_sim2real/LICENSE.orig.txt。
"""

from __future__ import annotations

import sys
from pathlib import Path

_MUJOCO = Path(__file__).resolve().parents[2] / "mujoco"
if str(_MUJOCO) not in sys.path:
    sys.path.insert(0, str(_MUJOCO))

__all__ = ["__version__"]

__version__ = "0.1.0"
