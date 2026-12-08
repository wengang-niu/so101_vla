#!/usr/bin/env python3
"""用 mujoco 4 的 Studio 查看器（代码方式）打开 SO101 模型做可视化查勘。

使用 mujoco 4 新增的 Studio 查看器 API（不是 mujoco 3 时代的
`mujoco.viewer.launch_passive`）。原生窗口里可鼠标旋转/缩放、右侧面板拖动关节。

渲染后端默认 `opengl_software`：本机 NVIDIA 570 驱动下硬件 `opengl` 会报
Filament "Target not found" 崩溃，软件渲染稳定。

用法:
    python tutorial/view_so101.py                    # 软件 OpenGL 原生窗口
    python tutorial/view_so101.py --gfx opengl       # 硬件 GL
    python tutorial/view_so101.py --gfx vulkan       # Vulkan
"""
from __future__ import annotations

import argparse
from pathlib import Path

from mujoco.studio import app as studio_app
from mujoco.studio import launch_passive
from mujoco.studio import viewer_protocol as vp

HERE = Path(__file__).resolve().parent
SCENE = HERE / "so101_mujoco" / "scene.xml"


def main() -> None:
    parser = argparse.ArgumentParser(description="SO101 MuJoCo 可视化查勘（mujoco 4 Studio）")
    parser.add_argument(
        "--gfx",
        default="opengl_software",
        choices=vp.GFX_MODES,
        help="渲染后端（默认 opengl_software）",
    )
    parser.add_argument("--width", type=int, default=1200)
    parser.add_argument("--height", type=int, default=800)
    args = parser.parse_args()

    config = vp.ViewerConfig(gfx=args.gfx, width=args.width, height=args.height)

    launch_passive.run(
        config,
        model_path=str(SCENE),
        plugins=[studio_app.App(), *studio_app.SIM_PLUGINS],
    )


if __name__ == "__main__":
    main()
