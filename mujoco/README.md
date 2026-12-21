# mujoco/ — SO-101 仿真环境

本目录是从 [Aron0709/so101-sim2real](https://github.com/Aron0709/so101-sim2real)(MIT)抽取的
**servo-realistic 数字孪生**代码与场景资产,由 `source/smolvla_so101/__init__.py` 自动加入
sys.path,供环境封装 `source/smolvla_so101/env.py` 使用。

## 内容

| 路径 | 说明 |
|---|---|
| so101_sim2real/sim.py | `SimRobot`:MuJoCo 模型加载(物理步长 2 ms、位置执行器改写为力矩电机)+ 重置/读写/步进接口 |
| so101_sim2real/servo.py | `ServoBank`:Feetech STS3215 伺服模型 —— 命令 10 ms 延迟、4096 tick 量化、±1 tick 死区、0.5° 齿轮间隙、2.94 N·m 堵转饱和、反电动势 |
| so101_sim2real/robot.py | 关节名/限位(`shoulder_pan`…`gripper`,6 维弧度)与抽象接口 |
| so101_sim2real/kinematics.py | 前向运动学(由 MuJoCo 计算)+ 阻尼最小二乘 IK(解前 4 关节,wrist_roll/gripper 直写) |
| so101_sim2real/pick_place.py | 脚本专家策略(IK + min-jerk,50 Hz,开环),数据采集与 DAGGER 重标注的演示来源 |
| so101_sim2real/evaluation.py | 成功判定(方块静止于碗内:距碗心 < 45.75 mm 且 z < 35 mm)与随机化区域 |
| so101_sim2real/assets/so101/ | 场景 XML(`scene_pick_place.xml`、`so101.xml`)与全部 STL 网格;三台相机:`overhead`(俯视 640×480)、`wrist_cam`(腕部)、`showcase`(第三视角) |

## 为什么用这个仿真

与理想位置执行器的 MuJoCo 模型不同,该孪生把 $15 舵机的真实缺陷(延迟、量化、死区、
间隙、饱和)做进动力学,使仿真中的策略与真机行为同分布——这是本项目 sim2real 叙事的核心。

## 使用

```python
import sys; sys.path.insert(0, "source")
import smolvla_so101  # 自动把本目录加入 sys.path
from smolvla_so101.env import So101PickPlaceEnv
env = So101PickPlaceEnv(seed=0)
obs = env.reset()               # 随机方块位姿 + HOME 起点
obs = env.step(action6d)        # 50 Hz 控制;render=False 可跳过渲染
ok, dist, cube = env.success()
```
