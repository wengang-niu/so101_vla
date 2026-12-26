"""DAGGER 数据采集:模型 on-policy rollout + 专家状态条件化 IK 重标注(对标 ACT-2 恢复循环)。

- 专家(脚本策略)在独立无渲染 SimRobot 上预计算逐 tick 轨迹:q_e[t] 与工具点笛卡尔位姿 p_e[t]。
- 模型由 020000 策略驱动 rollout(渲染 env),每 tick 得观测 obs_t。
- 重标注:对每个 obs_t,专家从**当前实测关节状态** IK 重解到专家下一名义路径点:
  a_e'[t] = ik_multi_start(p_e[t+1], q0=q_m[t], wrist_roll/gripper=专家 t+1 处);失败回退 q_e[t+1]。
- 记录 (obs_t, a_e'[t]),成功与失败集都保留(失败集正是分布偏移样本,这是 DAGGER 的关键)。

用法:
    python -m smolvla_so101.dagger --episodes 300 --workers 2 --seed 0
    python -m smolvla_so101.dagger --episodes 300 --workers 2 --seed 0 \\
        --name so101-pickplace-stack-dagger --task stack \\
        --checkpoint ../checkpoint/2task-final --dataset ../data/so101-pickplace-2task
"""

from __future__ import annotations

import argparse
import multiprocessing as mp
import subprocess
import sys
import time
from pathlib import Path

import numpy as np
import torch

PROJECT_ROOT = Path(__file__).resolve().parents[2]  # 包位于 source/smolvla_so101,仓库根在上级两级
DATA_DIR = PROJECT_ROOT / "data"

MAX_FRAMES_PER_EP = 500  # 专家长度 ~391 + 裕量
SUCCESS_HOLD_STEPS = 50

FEATURES = {
    "observation.state": {"dtype": "float32", "shape": (6,), "names": None},
    "observation.images.overhead": {"dtype": "video", "shape": (3, 480, 640), "names": ["channel", "height", "width"]},
    "observation.images.wrist": {"dtype": "video", "shape": (3, 240, 320), "names": ["channel", "height", "width"]},
    "action": {"dtype": "float32", "shape": (6,), "names": None},
}

RENAME_MAP = {
    "observation.images.overhead": "observation.images.camera1",
    "observation.images.wrist": "observation.images.camera2",
}


def _worker_entry(worker_idx, episode_indices, name, seed, checkpoint, dataset_root, task_index, result_queue):
    try:
        stats = collect_shard(worker_idx, episode_indices, name, seed, checkpoint, dataset_root, task_index)
        result_queue.put(stats)
    except Exception:
        import traceback

        traceback.print_exc()
        result_queue.put(None)
        raise


def collect_shard(worker_idx, episode_indices, name, seed, checkpoint, dataset_root, task_index) -> dict:
    from lerobot.configs.video import RGBEncoderConfig
    from lerobot.datasets.lerobot_dataset import LeRobotDataset

    from .env import CONTROL_HZ, HOME_Q, So101PickPlaceEnv
    from .rollout import extract_action, load_policy, to_policy_batch
    from so101_sim2real.kinematics import Kinematics
    from so101_sim2real.pick_place import DOWN, PickPlaceConfig, ScriptedPickPlace
    from so101_sim2real.sim import SimRobot

    shard_name = f"{name}-w{worker_idx}"
    shard_root = DATA_DIR / shard_name
    if shard_root.exists():
        raise FileExistsError(f"shard already exists: {shard_root}")

    policy, preprocessor, postprocessor = load_policy(checkpoint, Path(dataset_root), RENAME_MAP)
    policy.eval()

    env = So101PickPlaceEnv(seed=seed + worker_idx * 100_003, task_index=task_index)
    # 专家侧:无渲染 SimRobot + 独立 Kinematics
    expert_robot = SimRobot()
    ekin = Kinematics(expert_robot.model)

    ds = LeRobotDataset.create(
        repo_id=shard_name,
        fps=int(CONTROL_HZ),
        features=FEATURES,
        root=shard_root,
        robot_type="so101",
        use_videos=True,
        rgb_encoder=RGBEncoderConfig(vcodec="h264", preset="veryfast", crf=30),
    )

    stats = {"requested": len(episode_indices), "kept": 0, "crashed": 0}

    def precompute_expert(cube_pos, cube_yaw, base_pos, base_yaw, bowl_pos):
        expert_robot.set_fixed_body_pos("bowl", bowl_pos)
        expert_robot.reset(HOME_Q)
        expert_robot.set_body_pose("cube_base", base_pos, base_yaw)
        expert_robot.set_body_pose("cube", cube_pos, cube_yaw)
        expert_robot.wait(0.3)
        epolicy = ScriptedPickPlace(expert_robot, ekin, PickPlaceConfig(closed_loop=False))
        qs: list[np.ndarray] = []
        ps: list[np.ndarray] = []

        def on_tick():
            q = epolicy.q_cmd.copy()
            qs.append(q)
            ps.append(ekin.fk(q)[0].copy())

        epolicy.on_tick = on_tick
        if task_index == 0:
            epolicy.run(cube_pos, cube_yaw, bowl_pos)
        else:
            epolicy.run_stack(cube_pos, cube_yaw, base_pos)
        return np.asarray(qs), np.asarray(ps)

    for ep_idx in episode_indices:
        rng = np.random.default_rng(seed + ep_idx * 1_000_003)
        cube_pos = np.array([rng.uniform(0.17, 0.27), rng.uniform(0.04, 0.16), 0.0125])
        cube_yaw = float(rng.uniform(-np.pi, np.pi))
        base_pos = np.array([rng.uniform(0.07, 0.14), rng.uniform(0.06, 0.14), 0.0125])
        base_yaw = float(rng.uniform(-np.pi, np.pi))
        bowl_pos = np.array([rng.uniform(0.18, 0.22), rng.uniform(-0.14, -0.10), 0.0])

        qs, ps = precompute_expert(cube_pos, cube_yaw, base_pos, base_yaw, bowl_pos)
        T = len(qs)

        obs = env.reset(cube_pos=cube_pos, cube_yaw=cube_yaw,
                        base_pos=base_pos, base_yaw=base_yaw, bowl_pos=bowl_pos)
        policy.reset()
        frames: list[tuple[dict, np.ndarray]] = []
        success_run = 0
        done = False

        for t in range(MAX_FRAMES_PER_EP):
            j = min(t + 1, T - 1)
            q_m = np.asarray(obs["observation.state"], dtype=np.float64)
            res = env.kin.ik_multi_start(
                ps[j], DOWN, q0=q_m, wrist_roll=float(qs[j][4]), gripper=float(qs[j][5])
            )
            label = res.q if res.success else qs[j]
            frames.append((obs, np.asarray(label, dtype=np.float32)))

            with torch.no_grad():
                batch = preprocessor({**to_policy_batch(obs), "task": env.instruction})
                action = postprocessor(policy.select_action(batch))
            obs = env.step(extract_action(action))
            ok, _, _ = env.success()
            success_run = success_run + 1 if ok else 0
            if success_run >= SUCCESS_HOLD_STEPS:
                done = True
                break
        # 最后补一帧:终态观测 + 专家末命令(与采集惯例一致)
        frames.append((obs, np.asarray(qs[-1], dtype=np.float32)))

        for f_obs, f_act in frames:
            ds.add_frame(
                {
                    "observation.state": np.asarray(f_obs["observation.state"], dtype=np.float32),
                    "observation.images.overhead": np.asarray(f_obs["observation.images.overhead"], dtype=np.uint8),
                    "observation.images.wrist": np.asarray(f_obs["observation.images.wrist"], dtype=np.uint8),
                    "action": f_act,
                    "task": env.instruction,
                }
            )
        ds.save_episode()
        stats["kept"] += 1
        print(f"[w{worker_idx}] ep {ep_idx} kept ({len(frames)} frames, success_hold={done})", flush=True)

    ds.finalize()
    env.close()
    return stats


def main() -> None:
    parser = argparse.ArgumentParser(description="DAGGER 数据采集(状态条件化 IK 重标注)")
    parser.add_argument("--episodes", type=int, default=300)
    parser.add_argument("--workers", type=int, default=2)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--name", type=str, default="so101-pickplace-dagger")
    parser.add_argument("--checkpoint", type=str, default="../checkpoint/sft-65pct")
    parser.add_argument("--dataset", type=str, default=str(DATA_DIR / "so101-pickplace-sim"),
                        help="数据集目录(提供特征与归一化元信息)")
    parser.add_argument("--task", type=str, default="pickplace", choices=["pickplace", "stack"])
    parser.add_argument("--no-merge", action="store_true")
    args = parser.parse_args()

    if args.episodes < 1 or args.workers < 1:
        print("错误:--episodes 与 --workers 必须 ≥1。", file=sys.stderr)
        sys.exit(1)
    task_index = 0 if args.task == "pickplace" else 1

    DATA_DIR.mkdir(parents=True, exist_ok=True)
    final_root = DATA_DIR / args.name
    if final_root.exists():
        print(f"错误:目标数据集已存在 {final_root}", file=sys.stderr)
        sys.exit(1)

    indices = np.array_split(np.arange(args.episodes), args.workers)
    t0 = time.time()
    ctx = mp.get_context("spawn")
    result_queue: mp.Queue = ctx.Queue()
    procs: list[tuple[int, mp.Process]] = []
    for w, idx in enumerate(indices):
        if len(idx) == 0:
            continue
        p = ctx.Process(
            target=_worker_entry,
            args=(w, list(idx), args.name, args.seed, args.checkpoint, args.dataset, task_index, result_queue),
        )
        p.start()
        procs.append((w, p))
    for _, p in procs:
        p.join()
    if any(p.exitcode != 0 for _, p in procs):
        print("错误:存在 worker 异常退出,详见上方日志。", file=sys.stderr)
        sys.exit(1)
    results = [result_queue.get() for _ in procs]
    elapsed = time.time() - t0

    total = {"requested": 0, "kept": 0, "crashed": 0}
    for r in results:
        if r is None:
            total["crashed"] += 1
            continue
        for k, v in r.items():
            total[k] += v
    print(f"DAGGER 采集完成: {elapsed/60:.1f} min | {total['kept']}/{total['requested']} episodes "
          f"(异常 {total['crashed']})")

    if args.no_merge:
        return

    # 1) 合并分片
    shard_names = [f"{args.name}-w{w}" for w, _ in procs]
    shard_roots = [str(DATA_DIR / s) for s in shard_names]
    subprocess.run(
        [
            "lerobot-edit-dataset",
            "--new_repo_id", args.name,
            "--new_root", str(final_root),
            "--operation.type", "merge",
            "--operation.repo_ids", str(shard_names),
            "--operation.roots", str(shard_roots),
        ],
        check=True,
    )
    print(f"DAGGER 数据集: {final_root}")


if __name__ == "__main__":
    main()
