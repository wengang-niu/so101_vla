#!/usr/bin/env python3
"""加载并离屏渲染官方 SO101 MuJoCo 模型，输出 PNG 预览。

用法:
    MUJOCO_GL=egl python tutorial/visualize_so101.py     # EGL 硬件/离屏渲染
    MUJOCO_GL=osmesa python tutorial/visualize_so101.py  # 软件渲染（无 GPU 时）
"""
from __future__ import annotations

from pathlib import Path

import mujoco
import numpy as np
from matplotlib import image as mpimg

HERE = Path(__file__).resolve().parent
SCENE = HERE / "so101_mujoco" / "scene.xml"
OUT = HERE / "so101_preview.png"
W, H = 1280, 960


def summarize(model: mujoco.MjModel) -> None:
    print(f"scene: {SCENE}")
    print(f"  nbody={model.nbody}  ngeom={model.ngeom}  njnt={model.njnt}  nmesh={model.nmesh}")
    print("  joints:")
    for i in range(model.njnt):
        name = mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_JOINT, i)
        rng = model.jnt_range[i]
        print(f"    {i:>2d}  {name:<15s} range=({rng[0]: .3f}, {rng[1]: .3f})")
    print("  actuators:")
    for i in range(model.nu):
        name = mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_ACTUATOR, i) or f"actuator_{i}"
        print(f"    {i:>2d}  {name}")


def make_camera(azimuth: float, elevation: float) -> mujoco.MjvCamera:
    cam = mujoco.MjvCamera()
    cam.type = mujoco.mjtCamera.mjCAMERA_FREE
    cam.lookat[:] = [0.0, 0.0, 0.25]
    cam.distance = 0.9
    cam.azimuth = azimuth
    cam.elevation = elevation
    return cam


def render_view(
    model: mujoco.MjModel, data: mujoco.MjData,
    cam: mujoco.MjvCamera, renderer: mujoco.Renderer,
) -> np.ndarray:
    renderer.update_scene(data, camera=cam)
    return renderer.render()


def main() -> None:
    model = mujoco.MjModel.from_xml_path(str(SCENE))
    data = mujoco.MjData(model)
    summarize(model)

    # 前向一次，让默认姿态(各关节零点)就位
    mujoco.mj_forward(model, data)

    # 放大离屏 framebuffer，否则默认只有 640 宽
    model.vis.global_.offwidth = W
    model.vis.global_.offheight = H

    renderer = mujoco.Renderer(model, height=H, width=W)

    # 两个视角拼接，更直观
    img0 = render_view(model, data, make_camera(160, -20), renderer)
    img1 = render_view(model, data, make_camera(90, -15), renderer)
    img = np.concatenate([img0, img1], axis=1)

    mpimg.imsave(OUT, img)
    print(f"saved -> {OUT}  ({img.shape[1]}x{img.shape[0]})")


if __name__ == "__main__":
    main()
