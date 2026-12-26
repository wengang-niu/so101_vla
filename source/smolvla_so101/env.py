"""SO-101 双任务(方块→碗 / 方块→方块堆叠)Gymnasium 风格环境(servo-realistic 仿真)。

任务由 task_index 区分(0=入碗,1=堆叠),场景共用(碗 + 随机方块 + 随机底座方块,位置与朝向均随机),
指令文本见 TASK_TEXTS。观测: observation.state(6 维弧度,量化编码器视角)+ 两路 RGB 图像
(overhead / wrist)。动作: action(6 维弧度,绝对关节目标,gripper 为第 6 维)。
控制频率 50 Hz,物理步长 0.002 s,伺服模型含 10 ms 延迟、4096 tick 量化、
死区、齿轮间隙与力矩饱和(与真机 Feetech STS3215 一致)。
"""

from __future__ import annotations

import mujoco
from pathlib import Path
import numpy as np

from so101_sim2real.evaluation import check_stack_success, check_success
from so101_sim2real.kinematics import Kinematics
from so101_sim2real.robot import JOINT_NAMES
from so101_sim2real.sim import SimRobot

CONTROL_HZ = 50.0
CONTROL_DT = 1.0 / CONTROL_HZ
N_JOINTS = 6

# 初始关节角(evaluation 中的 HOME 位姿)
HOME_Q = np.array([0.0, -1.0, 1.0, 0.8, 0.0, 0.0], dtype=np.float64)

# 方块随机化区域(与上游仓库 evaluation 一致)
CUBE_X_RANGE = (0.17, 0.27)
CUBE_Y_RANGE = (0.04, 0.16)
CUBE_HALF = 0.0125

# 底座方块随机化区域(堆叠放置目标;与被抓方块区 0.17–0.27 不重叠)
BASE_X_RANGE = (0.07, 0.14)
BASE_Y_RANGE = (0.06, 0.14)

# 碗随机化区域(入碗目标)
BOWL_X_RANGE = (0.18, 0.22)
BOWL_Y_RANGE = (-0.14, -0.10)

TASK_TEXT = "Pick up the cube and place it in the bowl."
TASK_TEXT_STACK = "Pick up the cube and stack it on top of the other cube."
TASK_TEXTS = (TASK_TEXT, TASK_TEXT_STACK)

# 颜色泛化调色板(红/绿/蓝/黄):每集重置时顶块与底座方块各随机取色
# (纯视觉变化,不影响物理与成功判定;绿替代早先的白色——白块与浅色桌面对比度过低)
COLOR_PALETTE = {
    "red": (0.85, 0.15, 0.15, 1.0),
    "green": (0.15, 0.75, 0.25, 1.0),
    "blue": (0.15, 0.35, 0.80, 1.0),
    "yellow": (0.90, 0.80, 0.10, 1.0),
}


class So101PickPlaceEnv:
    """50 Hz 控制的仿真环境,观测与动作均对齐 LeRobot SO-101 约定(6 维弧度)。"""

    def __init__(
        self,
        seed: int = 0,
        overhead_size: tuple[int, int] = (640, 480),
        wrist_size: tuple[int, int] = (320, 240),
        home_q: np.ndarray = HOME_Q,
        task_index: int = 0,
    ) -> None:
        assert task_index in (0, 1), f"task_index must be 0 (bowl) or 1 (stack), got {task_index}"
        self.task_index = task_index
        self.rng = np.random.default_rng(seed)
        self.robot = SimRobot()
        self.kin = Kinematics(self.robot.model)
        self.home_q = np.asarray(home_q, dtype=np.float64).copy()
        self.renderers = {
            "overhead": mujoco.Renderer(self.robot.model, height=overhead_size[1], width=overhead_size[0]),
            "wrist": mujoco.Renderer(self.robot.model, height=wrist_size[1], width=wrist_size[0]),
            "showcase": mujoco.Renderer(self.robot.model, height=480, width=640),
        }
        self.camera_ids = {
            "overhead": self.robot.model.camera("overhead").id,
            "wrist": self.robot.model.camera("wrist_cam").id,
            "showcase": self.robot.model.camera("showcase").id,
        }
        self.cube_pos = np.zeros(3)
        self.cube_yaw = 0.0
        self.base_pos = np.array([0.10, 0.10, CUBE_HALF])
        self.base_yaw = 0.0
        self.bowl_pos = np.array([0.20, -0.12, 0.0])
        self.cube_color = "red"
        self.base_color = "red"
        self.instruction = TASK_TEXTS[self.task_index]  # reset 时按颜色动态生成
        self._cube_gid = self.robot.model.geom("cube").id
        self._base_gid = self.robot.model.geom("cube_base").id
        self._last_command = None

    # ------------------------------------------------------------------ reset
    def reset(
        self,
        cube_pos: np.ndarray | None = None,
        cube_yaw: float | None = None,
        base_pos: np.ndarray | None = None,
        base_yaw: float | None = None,
        bowl_pos: np.ndarray | None = None,
        q: np.ndarray | None = None,
        render: bool = True,
    ) -> dict:
        """重置环境:手臂回 HOME、被抓方块/底座方块/碗各自随机(或指定)位置与朝向,静置 0.3 s。

        底座方块与碗每集随机位置(朝向),打破固定布局过拟合;render=False 时跳过相机渲染
        (RL 训练 rollout 的物理 tick 用,省 50 倍渲染开销)。
        """
        # 目标位姿先随机(确定性,由 env 内部 rng 驱动,可被显式参数覆盖)
        if bowl_pos is None:
            bowl_pos = np.array([float(self.rng.uniform(*BOWL_X_RANGE)),
                                 float(self.rng.uniform(*BOWL_Y_RANGE)), 0.0])
        if base_pos is None:
            base_pos = np.array([float(self.rng.uniform(*BASE_X_RANGE)),
                                 float(self.rng.uniform(*BASE_Y_RANGE)), CUBE_HALF])
        if base_yaw is None:
            base_yaw = float(self.rng.uniform(-np.pi, np.pi))
        self.bowl_pos = np.asarray(bowl_pos, dtype=np.float64).copy()
        self.base_pos = np.asarray(base_pos, dtype=np.float64).copy()
        self.base_yaw = float(base_yaw)

        self.robot.set_fixed_body_pos("bowl", self.bowl_pos)
        self.robot.reset(self.home_q if q is None else np.asarray(q, dtype=np.float64))
        self.robot.set_body_pose("cube_base", self.base_pos, self.base_yaw)
        # 颜色泛化 + 颜色条件指令:顶块与底座方块各随机取色(两者异色,保证指令唯一指代),
        # 指令随颜色动态生成(论文口径:"pick the red cube ... on top of the blue cube")。
        self.cube_color = str(self.rng.choice(list(COLOR_PALETTE)))
        others = [c for c in COLOR_PALETTE if c != self.cube_color]
        self.base_color = str(self.rng.choice(others))
        self.robot.model.geom_rgba[self._cube_gid] = COLOR_PALETTE[self.cube_color]
        self.robot.model.geom_rgba[self._base_gid] = COLOR_PALETTE[self.base_color]
        if self.task_index == 0:
            self.instruction = f"Pick up the {self.cube_color} cube and place it in the bowl."
        else:
            self.instruction = f"Pick up the {self.cube_color} cube and stack it on top of the {self.base_color} cube."
        if cube_pos is None:
            cube_pos = np.array(
                [
                    float(self.rng.uniform(*CUBE_X_RANGE)),
                    float(self.rng.uniform(*CUBE_Y_RANGE)),
                    CUBE_HALF,
                ]
            )
        if cube_yaw is None:
            cube_yaw = float(self.rng.uniform(-np.pi, np.pi))
        self.cube_pos = np.asarray(cube_pos, dtype=np.float64).copy()
        self.cube_yaw = float(cube_yaw)
        self.robot.set_body_pose("cube", self.cube_pos, self.cube_yaw)
        self.robot.wait(0.3)
        self._last_command = self.home_q.copy()
        if render:
            return self.observe()
        return {}  # 调用方自行渲染/不渲染

    # ---------------------------------------------------------------- observe
    def observe(self) -> dict:
        """返回 LeRobot 风格观测字典(numpy 数组)。"""
        return {
            "observation.state": self.robot.read_joint_positions().astype(np.float32),
            "observation.images.overhead": self.render("overhead"),
            "observation.images.wrist": self.render("wrist"),
        }

    def render(self, camera: str) -> np.ndarray:
        renderer = self.renderers[camera]
        renderer.update_scene(self.robot.data, camera=self.camera_ids[camera])
        return renderer.render()  # (H, W, 3) uint8

    # ------------------------------------------------------------------- step
    def step(self, action: np.ndarray, render: bool = True) -> dict:
        a = np.asarray(action, dtype=np.float64)
        self.robot.write_joint_targets(a)
        self.robot.wait(CONTROL_DT)
        self._last_command = a.copy()
        if render:
            return self.observe()
        return {}

    def current_command(self) -> np.ndarray:
        """最近一次写入的关节目标(采集数据时作为 action 标签)。"""
        assert self._last_command is not None, "call reset() first"
        return self._last_command.astype(np.float32)

    # ---------------------------------------------------------------- metrics
    def success(self) -> tuple[bool, float, np.ndarray]:
        """按任务判定成功:0 = 方块落入碗内;1 = 任一方块静止叠在另一方块上。"""
        if self.task_index == 0:
            ok, dist, cube = check_success(self.robot, self.bowl_pos)
        else:
            ok, dist, cube = check_stack_success(self.robot)
        return bool(ok), float(dist), cube

    @property
    def task_text(self) -> str:
        return self.instruction

    @property
    def time(self) -> float:
        return self.robot.time

    @property
    def joint_names(self) -> tuple[str, ...]:
        return JOINT_NAMES

    def close(self) -> None:
        for r in self.renderers.values():
            r.close()

