"""数据采集:脚本策略(scripted pick-and-place)在 servo-realistic 仿真中生成演示,写入 LeRobot v3 数据集。

流程:多个 worker 进程并行采集(各自独立 SimRobot + 渲染器),每个 worker 写一个分片
数据集,全部完成后用 lerobot-edit-dataset merge 合并为最终数据集。只保留成功 episode。

帧对齐约定(LeRobot 惯例):frame_k = (obs_k, action_k),action_k 是在 obs_k 状态下发出、
在 [k, k+1) 控制周期执行的关节目标。实现上 on_tick 在 wait 之后触发,因此用一拍观测
缓冲把"指令发出前一拍"的观测与当前指令配对。

用法:
    python -m smolvla_so101.record --episodes 160 --workers 8 --seed 0
    python -m smolvla_so101.record --episodes 300 --workers 8 --seed 0 \\
        --name so101-pickplace-stack --task stack   # 堆叠任务演示(任务 1)
"""

from __future__ import annotations

import argparse
import multiprocessing as mp
import subprocess
import sys
import time
from pathlib import Path

import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parents[2]  # 包位于 source/smolvla_so101,仓库根在上级两级
DATA_DIR = PROJECT_ROOT / "data"

FEATURES = {
    "observation.state": {"dtype": "float32", "shape": (6,), "names": None},
    "observation.images.overhead": {"dtype": "video", "shape": (3, 480, 640), "names": ["channel", "height", "width"]},
    "observation.images.wrist": {"dtype": "video", "shape": (3, 240, 320), "names": ["channel", "height", "width"]},
    "action": {"dtype": "float32", "shape": (6,), "names": None},
}


def _worker_entry(worker_idx: int, episode_indices: list[int], name: str, seed: int, task_index: int, result_queue) -> None:
    """Process 入口:执行采集并把统计放入队列(非 daemonic,允许 lerobot 编码器再 fork)。"""
    try:
        stats = collect_shard(worker_idx, episode_indices, name, seed, task_index)
        result_queue.put(stats)
    except Exception:
        import traceback

        traceback.print_exc()
        result_queue.put(None)
        raise


def collect_shard(worker_idx: int, episode_indices: list[int], name: str, seed: int, task_index: int) -> dict:
    """单个 worker:采集指定编号的 episodes,写入分片数据集。"""
    from lerobot.configs.video import RGBEncoderConfig
    from lerobot.datasets.lerobot_dataset import LeRobotDataset

    from .env import CONTROL_HZ, So101PickPlaceEnv, TASK_TEXTS
    from so101_sim2real.evaluation import BASE_CUBE_POS, BOWL_POS
    from so101_sim2real.pick_place import PickPlaceConfig, ScriptedPickPlace
    from so101_sim2real.sim import SimulationUnstableError

    task_text = TASK_TEXTS[task_index]

    shard_name = f"{name}-w{worker_idx}"
    shard_root = DATA_DIR / shard_name
    if shard_root.exists():
        raise FileExistsError(f"shard already exists: {shard_root}")

    env = So101PickPlaceEnv(seed=seed + worker_idx * 100_003, task_index=task_index)
    robot = env.robot
    # 开环演示(closed_loop=False):脚本策略自身的 sag 补偿段会在目标附近引入 ±0.06 rad
    # 的校正抖动,对模仿学习是无意义噪声;开环成功率与闭环持平(上游 README:98% vs 98%)。
    policy_cfg = PickPlaceConfig(closed_loop=False)
    target_pos = BOWL_POS if task_index == 0 else BASE_CUBE_POS

    ds = LeRobotDataset.create(
        repo_id=shard_name,
        fps=int(CONTROL_HZ),
        features=FEATURES,
        root=shard_root,
        robot_type="so101",
        use_videos=True,
        rgb_encoder=RGBEncoderConfig(vcodec="h264", preset="veryfast", crf=30),
    )

    stats = {"requested": len(episode_indices), "kept": 0, "failed": 0, "unstable": 0, "crashed": 0}
    frames: list[tuple[dict, np.ndarray]] = []

    for ep_idx in episode_indices:
        rng = np.random.default_rng(seed + ep_idx * 1_000_003)
        cube_pos = np.array([rng.uniform(0.17, 0.27), rng.uniform(0.04, 0.16), 0.0125])
        cube_yaw = float(rng.uniform(-np.pi, np.pi))

        obs0 = env.reset(cube_pos=cube_pos, cube_yaw=cube_yaw)
        # 策略在 reset 之后构造,其 q_cmd 信念与当前位姿同步(旧实现跨 episode 复用导致
        # 每个 episode 开头从陈旧位姿摆动回 HOME,污染演示前 20 帧)。
        policy = ScriptedPickPlace(robot, env.kin, policy_cfg)
        frames.clear()
        frames.append((obs0, env.home_q.copy().astype(np.float32)))

        prev_obs: list[dict] = [obs0]

        def on_tick() -> None:
            # wait 之后才触发:把上一拍观测与刚执行的指令配对,维持 (obs_t, action_t) 约定
            frames.append((prev_obs[0], policy.q_cmd.copy()))
            prev_obs[0] = env.observe()

        policy.on_tick = on_tick

        try:
            if task_index == 0:
                policy.run(cube_pos, cube_yaw, target_pos)
            else:
                policy.run_stack(cube_pos, cube_yaw, target_pos)
            ok, _, _ = env.success()
        except SimulationUnstableError:
            stats["unstable"] += 1
            continue
        except Exception as e:  # 其余异常是 bug,直接抛出让 worker 崩溃(不静默吞掉)
            print(f"  [w{worker_idx}] ep {ep_idx} unexpected error: {type(e).__name__}: {e}", flush=True)
            raise

        if not ok:
            stats["failed"] += 1
            continue

        for obs, action in frames:
            ds.add_frame(
                {
                    "observation.state": np.asarray(obs["observation.state"], dtype=np.float32),
                    "observation.images.overhead": np.asarray(obs["observation.images.overhead"], dtype=np.uint8),
                    "observation.images.wrist": np.asarray(obs["observation.images.wrist"], dtype=np.uint8),
                    "action": np.asarray(action, dtype=np.float32),
                    "task": task_text,
                }
            )
        ds.save_episode()
        stats["kept"] += 1
        print(f"[w{worker_idx}] ep {ep_idx} kept ({len(frames)} frames)", flush=True)

    ds.finalize()
    env.close()
    return stats


def main() -> None:
    parser = argparse.ArgumentParser(description="SO-101 仿真演示数据采集(LeRobot v3)")
    parser.add_argument("--episodes", type=int, default=160, help="要采集的 episode 总数")
    parser.add_argument("--workers", type=int, default=8, help="并行 worker 数")
    parser.add_argument("--seed", type=int, default=0, help="随机种子(episode i 用 seed+i*1e6+3)")
    parser.add_argument("--name", type=str, default="so101-pickplace-sim", help="数据集名称")
    parser.add_argument("--task", type=str, default="pickplace", choices=["pickplace", "stack"],
                        help="任务类型:pickplace=入碗(0),stack=堆叠(1)")
    parser.add_argument("--no-merge", action="store_true", help="只采分片,不合并")
    args = parser.parse_args()

    if args.episodes < 1 or args.workers < 1:
        print("错误:--episodes 与 --workers 必须 ≥1。", file=sys.stderr)
        sys.exit(1)
    task_index = 0 if args.task == "pickplace" else 1

    DATA_DIR.mkdir(parents=True, exist_ok=True)
    final_root = DATA_DIR / args.name
    if final_root.exists():
        print(f"错误:目标数据集已存在 {final_root},先删除或改名(--name)。", file=sys.stderr)
        sys.exit(1)

    indices = np.array_split(np.arange(args.episodes), args.workers)
    t0 = time.time()
    ctx = mp.get_context("spawn")
    result_queue: mp.Queue = ctx.Queue()
    procs: list[tuple[int, mp.Process]] = []
    for w, idx in enumerate(indices):
        if len(idx) == 0:
            continue
        p = ctx.Process(target=_worker_entry, args=(w, list(idx), args.name, args.seed, task_index, result_queue))
        p.start()
        procs.append((w, p))
    for _, p in procs:
        p.join()
    if any(p.exitcode != 0 for _, p in procs):
        print("错误:存在 worker 异常退出,详见上方日志。", file=sys.stderr)
        sys.exit(1)
    results = [result_queue.get() for _ in procs]
    elapsed = time.time() - t0

    total = {"requested": 0, "kept": 0, "failed": 0, "unstable": 0, "crashed": 0}
    for r in results:
        if r is None:
            total["crashed"] += 1
            continue
        for k, v in r.items():
            total[k] += v
    print(f"采集完成: {elapsed/60:.1f} min | {total['kept']}/{total['requested']} 成功保留 "
          f"(失败 {total['failed']},不稳定 {total['unstable']},异常 {total['crashed']})")

    if args.no_merge:
        print(f"分片位于 {DATA_DIR}/{args.name}-w* (未合并)")
        return

    shard_names = [f"{args.name}-w{w}" for w, _ in procs]
    shard_roots = [str(DATA_DIR / s) for s in shard_names]
    cmd = [
        "lerobot-edit-dataset",
        "--new_repo_id", args.name,
        "--new_root", str(final_root),
        "--operation.type", "merge",
        "--operation.repo_ids", str(shard_names),
        "--operation.roots", str(shard_roots),
    ]
    print("合并分片:", " ".join(cmd))
    subprocess.run(cmd, check=True)
    print(f"最终数据集: {final_root}")


if __name__ == "__main__":
    main()
