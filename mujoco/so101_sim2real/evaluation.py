"""Robustness evaluation of the scripted pick-and-place under domain randomisation."""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass, replace

import numpy as np

from .kinematics import Kinematics
from .pick_place import EpisodeResult, PickPlaceConfig, ScriptedPickPlace
from .randomization import DRRanges, DRSample, ModelRandomizer, nominal_sample, sample
from .sim import SimRobot, SimulationUnstableError

HOME = np.array([0.0, -1.0, 1.0, 0.8, 0.0, 0.0])
CUBE_HALF = 0.0125
BOWL_INNER_RADIUS = 0.052
CUBE_REGION = ((0.17, 0.27), (0.04, 0.16))
"""x/y range (m) the cube is spawned in."""
BOWL_POS = np.array([0.20, -0.12, 0.0])
BASE_CUBE_POS = np.array([0.10, 0.10, CUBE_HALF])
"""堆叠任务底座方块的世界坐标(固定)。"""


@dataclass
class EpisodeSpec:
    seed: int
    randomize: bool
    perception_noise: float = 0.0
    """Std-dev [m] of the cube-position estimate given to the policy."""
    closed_loop: bool = True


def check_success(robot: SimRobot, bowl_pos: np.ndarray) -> tuple[bool, float, np.ndarray]:
    cube = robot.body_pos("cube")
    d = float(np.linalg.norm(cube[:2] - bowl_pos[:2]))
    # Resting inside the bowl: within the inner wall radius and below the rim.
    return (d < BOWL_INNER_RADIUS - 0.5 * CUBE_HALF and cube[2] < 0.035), d, cube


def _cube_speed(robot: SimRobot) -> float:
    """free joint 线/角速度范数(cube 的 6 维 qvel)。"""
    return float(np.linalg.norm(robot.data.joint("cube").qvel))


def _base_speed(robot: SimRobot) -> float:
    """底座方块 free joint 的 6 维 qvel 范数。"""
    return float(np.linalg.norm(robot.data.joint("cube_base").qvel))


def check_stack_success(robot: SimRobot) -> tuple[bool, float, np.ndarray]:
    """顺序特定 + 颜色严格的堆叠判定:顶块 cube(=指令中的 cube_color)必须叠在
    底座 cube_base(=指令中的 base_color)正上方。反序(底座叠顶块)或错色即失败。
    条件:中心距 <2cm、顶块高度 0.03–0.045 m、底座贴桌、两块速度近零、夹爪已松开。
    返回 (ok, 两方块中心 xy 距离, 顶块位置)。"""
    top = robot.body_pos("cube")
    base = robot.body_pos("cube_base")
    speed = _cube_speed(robot)
    base_speed = _base_speed(robot)
    # 夹爪已松开(编码器 > 0.4 rad):排除"夹着方块悬在底座上方"的假成功
    gripper_open = bool(robot.read_joint_positions()[5] > 0.4)
    d = float(np.linalg.norm(top[:2] - base[:2]))
    ok = (
        d < 0.020
        and 0.030 < top[2] < 0.045
        and base[2] < 0.020
        and speed < 0.05
        and base_speed < 0.05
        and gripper_open
    )
    return ok, d, top


def run_episode(
    robot: SimRobot,
    kin: Kinematics,
    randomizer: ModelRandomizer,
    spec: EpisodeSpec,
    ranges: DRRanges = DRRanges(),
    on_tick: Callable[[], None] | None = None,
) -> tuple[EpisodeResult, DRSample]:
    rng = np.random.default_rng(spec.seed)
    # Cube pose is drawn first so nominal and randomised runs share it per seed.
    cube_xy = np.array([rng.uniform(*CUBE_REGION[0]), rng.uniform(*CUBE_REGION[1])])
    cube_yaw = float(rng.uniform(-np.pi, np.pi))
    noise = rng.normal(0.0, 1.0, 2)
    dr = sample(np.random.default_rng(spec.seed + 10_000), ranges) if spec.randomize else nominal_sample()
    randomizer.apply(dr)
    robot.set_servo_params(dr.servos)
    robot.set_fixed_body_pos("bowl", BOWL_POS)
    robot.reset(HOME)
    robot.set_body_pose("cube", [cube_xy[0], cube_xy[1], CUBE_HALF], cube_yaw)
    robot.wait(0.3)

    cube_est = robot.body_pos("cube")
    cube_est[:2] += spec.perception_noise * noise
    cfg = replace(PickPlaceConfig(), closed_loop=spec.closed_loop)
    policy = ScriptedPickPlace(robot, kin, cfg, on_tick=on_tick)
    lifted = False

    def tick() -> None:
        nonlocal lifted
        lifted |= bool(robot.body_pos("cube")[2] > 0.04)
        if on_tick is not None:
            on_tick()

    policy.on_tick = tick
    unstable = False
    try:
        policy.run(cube_est, cube_yaw, BOWL_POS)
    except SimulationUnstableError:
        # Counted as a failure and reported separately - never silently reset.
        unstable = True
    ok, dist, cube = check_success(robot, BOWL_POS)
    ok = ok and not unstable
    res = EpisodeResult(
        success=bool(ok),
        cube_final=cube,
        dist_to_bowl=dist,
        lifted=bool(lifted),
        ik_ok=bool(policy.ik_ok),
        info={
            "cube_x": float(cube_xy[0]),
            "cube_y": float(cube_xy[1]),
            "cube_yaw": cube_yaw,
            "sim_unstable": float(unstable),
        },
    )
    return res, dr


def make_env() -> tuple[SimRobot, Kinematics, ModelRandomizer]:
    robot = SimRobot()
    return robot, Kinematics(robot.model), ModelRandomizer(robot.model)

