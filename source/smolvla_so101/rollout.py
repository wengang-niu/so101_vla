"""模型推理:加载训练好的 SmolVLA 检查点,在仿真环境中 rollout 并统计成功率。

用法:
    # 微调后的检查点(仓库 checkpoint/ 目录下的实体检查点,最终交付)
    python -m smolvla_so101.rollout --checkpoint ../checkpoint/2task-colorinstr-dagger-final \\
        --dataset ../data/so101-pickplace-2task-colorinstr-dagger \\
        --episodes 60 --seed 20000 [--record-videos 5]

    # 双任务模型(堆叠 / 入碗,--task stack|pickplace,结果分别写入 rollout-{task}-*.json)
    python -m smolvla_so101.rollout --checkpoint ../checkpoint/2task-final \\
        --dataset ../data/so101-pickplace-2task --episodes 60 --record-videos 5 --task stack --tag demo

    # 未微调的 base 模型(零样本基线;注意 base 的状态归一化统计来自其原训练集,仅作参考)
    python -m smolvla_so101.rollout --checkpoint lerobot/smolvla_base --episodes 30 --tag zeroshot
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch

PROJECT_ROOT = Path(__file__).resolve().parents[2]  # 包位于 source/smolvla_so101,仓库根在上级两级
DATA_DIR = PROJECT_ROOT / "data"
RESULTS_DIR = PROJECT_ROOT / "results"
DEFAULT_DATASET = DATA_DIR / "so101-pickplace-sim"

MAX_EPISODE_STEPS = 1200  # 24 s @ 50 Hz,脚本策略约 11 s
SUCCESS_HOLD_STEPS = 50  # 连续成功 1 s 提前结束
LIFTED_Z = {0: 0.04, 1: 0.03}  # lifted 判定高度:堆叠顶层方块中心 0.0375 m,阈值取 0.03
ACT_ENSEMBLE_M = 0.01  # ACT 式推理的指数加权常数(越新块权重越高)


def resolve_checkpoint(checkpoint: str) -> Path:
    """lerobot 0.7 检查点布局:<output_dir>/checkpoints/<step>/pretrained_model/。

    若传入的是 step 目录(如 checkpoints/last,软链指向 step 目录),自动补上 pretrained_model。
    """
    p = Path(checkpoint)
    if (p / "pretrained_model" / "config.json").exists():
        return p / "pretrained_model"
    return p


def load_policy(checkpoint: str, dataset_root: Path, rename_map: dict):
    """按 lerobot 0.7 eval 模式加载策略 + 前后处理器。"""
    from lerobot.configs.policies import PreTrainedConfig
    from lerobot.datasets.lerobot_dataset import LeRobotDataset
    from lerobot.policies import make_policy, make_pre_post_processors

    checkpoint = resolve_checkpoint(checkpoint)
    ds = LeRobotDataset(repo_id=dataset_root.name, root=dataset_root)
    policy_cfg = PreTrainedConfig.from_pretrained(checkpoint)
    policy = make_policy(cfg=policy_cfg, ds_meta=ds.meta, rename_map=rename_map)
    policy.eval()

    preprocessor, postprocessor = make_pre_post_processors(
        policy_cfg=policy_cfg,
        pretrained_path=checkpoint,
        preprocessor_overrides={
            "device_processor": {"device": str(policy.config.device)},
            "rename_observations_processor": {"rename_map": rename_map},
        },
    )
    return policy, preprocessor, postprocessor


def to_policy_batch(obs: dict) -> dict:
    """环境 obs(numpy)→ policy 预处理器期望的 tensor 格式。

    state: (6,) float32(AddBatchDimension 步骤会加 batch 维)
    图像: (C,H,W) float32 [0,1](同样由预处理器加 batch 维)
    """
    batch = {}
    for k, v in obs.items():
        if k == "observation.state":
            batch[k] = torch.from_numpy(np.asarray(v, dtype=np.float32))
        elif k.startswith("observation.images"):
            img = np.asarray(v, dtype=np.uint8)
            t = torch.from_numpy(img).permute(2, 0, 1).contiguous().float() / 255.0
            batch[k] = t
        else:
            batch[k] = v
    return batch


def run_episode(env, policy, preprocessor, postprocessor, seed: int, record: bool, inference: str = "chunk"):
    """单条 rollout。inference="chunk":预测 50 步块逐块执行(现状);
    inference="act":ACT 式推理——每步重规划(RTC M=1)+ 指数加权 temporal ensembling。
    成功保持 1 s 提前结束。返回 (frames, info)。"""
    env.rng = np.random.default_rng(seed)
    obs = env.reset()
    # 清空 action chunk 队列,避免上个 episode 的残留动作泄漏到本 episode
    policy.reset()
    for p in (preprocessor, postprocessor):
        if hasattr(p, "reset"):
            p.reset()

    frames: list[dict] = []
    showcase_frames: list[np.ndarray] = []
    if record:
        frames.append({k: v for k, v in obs.items()})
        showcase_frames.append(env.render("showcase"))

    success_at = -1
    success_run = 0
    lifted = False
    info: dict = {"seed": seed, "steps": 0, "success": False, "success_step": -1,
                  "cube_pos": env.cube_pos.tolist(), "cube_yaw": float(env.cube_yaw),
                  "cube_color": env.cube_color, "base_color": env.base_color,
                  "error": None}

    act_chunks: list[tuple[int, torch.Tensor]] = []  # ACT 式推理:(预测步 t_i, 块 (50,6))

    for step in range(MAX_EPISODE_STEPS):
        with torch.no_grad():
            batch = preprocessor({**to_policy_batch(obs), "task": env.task_text})
            if inference == "act":
                # ACT 式:每步重新预测整块,与近 1 s 内各块的预测做指数加权平均
                chunk = policy.predict_action_chunk(batch)
                chunk = chunk.detach().cpu().float()
                if chunk.dim() == 3:
                    chunk = chunk[0]
                act_chunks.append((step, chunk))
                act_chunks = [(t, c) for t, c in act_chunks if step - t < chunk.shape[0]]
                weights = torch.exp(-ACT_ENSEMBLE_M * torch.tensor([step - t for t, _ in act_chunks]))
                weights = weights / weights.sum()
                action = sum(w * c[step - t] for w, (t, c) in zip(weights, act_chunks))
            else:
                action = policy.select_action(batch)
            action = postprocessor(action)
        action_np = extract_action(action)
        if not np.isfinite(action_np).all():  # NaN 防护:保持当前位置,不把垃圾写进伺服
            info["nan_actions"] = info.get("nan_actions", 0) + 1
            action_np = obs["observation.state"].astype(np.float32)
        obs = env.step(action_np)
        if record:
            frames.append({k: v for k, v in obs.items()})
            showcase_frames.append(env.render("showcase"))

        lifted = lifted or float(env.robot.body_pos("cube")[2]) > LIFTED_Z[env.task_index]
        ok, dist, cube = env.success()
        if ok:
            success_run += 1
            if success_run >= SUCCESS_HOLD_STEPS and success_at < 0:
                success_at = step + 1
                break
        else:
            success_run = 0

    ok, dist, cube = env.success()
    info["steps"] = step + 1
    info["success"] = bool(ok)
    info["success_step"] = success_at
    info["dist_to_target"] = float(dist)
    info["cube_final"] = [float(x) for x in cube]
    info["lifted"] = bool(lifted)
    return frames, showcase_frames, info


def extract_action(action) -> np.ndarray:
    """把 policy 输出统一成 (6,) float32 numpy。"""
    if hasattr(action, "action"):  # PolicyAction dataclass
        action = action.action
    if isinstance(action, dict):
        action = action["action"]
    if isinstance(action, torch.Tensor):
        action = action.detach().cpu().numpy()
    arr = np.asarray(action, dtype=np.float32)
    arr = arr.reshape(-1)
    if arr.shape[0] != 6:
        raise ValueError(f"unexpected action dim {arr.shape}")
    return arr


def save_video(frames: list[dict], path: Path, fps: int = 50) -> None:
    import imageio.v2 as imageio

    writer = imageio.get_writer(path, fps=fps, codec="libx264", quality=8)
    for f in frames:
        writer.append_data(np.asarray(f["observation.images.overhead"]))
    writer.close()


def save_video_showcase(frames: list[np.ndarray], path: Path, fps: int = 50) -> None:
    """第三视角(showcase 相机)视频,同时输出 gif 便于快速预览。"""
    import imageio.v2 as imageio

    writer = imageio.get_writer(path, fps=fps, codec="libx264", quality=8)
    for f in frames:
        writer.append_data(np.asarray(f))
    writer.close()
    gif_path = path.with_suffix(".gif")
    imageio.mimsave(gif_path, [np.asarray(f) for f in frames], fps=15)


def main() -> None:
    parser = argparse.ArgumentParser(description="SmolVLA 推理评估(SO-101 仿真)")
    parser.add_argument("--checkpoint", type=str, required=True, help="检查点目录(step 或 pretrained_model)或 hub 路径")
    parser.add_argument("--dataset", type=str, default=str(DEFAULT_DATASET), help="数据集目录(提供特征与归一化元信息)")
    parser.add_argument("--episodes", type=int, default=60)
    parser.add_argument("--seed", type=int, default=20_000)
    parser.add_argument("--record-videos", type=int, default=5, help="录制前 N 条 rollout 视频")
    parser.add_argument("--inference", type=str, default="chunk", choices=["chunk", "act"],
                        help="推理方式:chunk=整块执行(现状);act=ACT 式(每步重规划+指数加权 temporal ensembling)")
    parser.add_argument("--task", type=str, default="pickplace", choices=["pickplace", "stack"],
                        help="评估任务:pickplace=入碗(0),stack=堆叠(1)")
    parser.add_argument("--tag", type=str, default=None, help="结果文件名后缀")
    args = parser.parse_args()

    task_index = 0 if args.task == "pickplace" else 1
    task_tag = "pickplace" if task_index == 0 else "stack"

    dataset_root = Path(args.dataset)
    if not dataset_root.exists():
        print(f"错误:数据集目录不存在 {dataset_root}", file=sys.stderr)
        sys.exit(1)

    rename_map = {
        "observation.images.overhead": "observation.images.camera1",
        "observation.images.wrist": "observation.images.camera2",
    }

    print(f"加载策略: {args.checkpoint}")
    t0 = time.time()
    policy, preprocessor, postprocessor = load_policy(args.checkpoint, dataset_root, rename_map)
    print(f"策略加载完成 ({time.time()-t0:.0f}s),参数: {sum(p.numel() for p in policy.parameters())/1e6:.1f}M")

    from .env import So101PickPlaceEnv

    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    video_dir = RESULTS_DIR / "videos"
    video_dir.mkdir(exist_ok=True)

    tag = f"-{args.tag}" if args.tag else ""
    if args.inference == "act":
        tag = f"{tag}-act"
    out = RESULTS_DIR / f"rollout-{task_tag}{tag}.json"
    # 已有结果文件则从中恢复已完成的部分(训练中多次评估时便于追加)
    results: list[dict] = []
    if out.exists():
        results = json.loads(out.read_text()).get("episodes", [])

    env = So101PickPlaceEnv(seed=args.seed, task_index=task_index)
    t_start = time.time()
    for i in range(args.episodes):
        if i < len(results):
            continue
        record = i < args.record_videos
        try:
            frames, showcase_frames, info = run_episode(
                env, policy, preprocessor, postprocessor, seed=args.seed + i, record=record,
                inference=args.inference,
            )
        except Exception as e:  # 单条失败不影响整轮评估
            import traceback

            traceback.print_exc()
            info = {"seed": args.seed + i, "success": False, "steps": 0, "error": f"{type(e).__name__}: {e}"}
            frames, showcase_frames = [], []
        if record and frames:
            try:
                save_video(frames, video_dir / f"rollout-{task_tag}{tag}-{i:03d}.mp4")
                save_video_showcase(showcase_frames, video_dir / f"rollout-{task_tag}{tag}-{i:03d}_showcase.mp4")
            except Exception as e:
                print(f"  视频保存失败 ep {i}: {e}", flush=True)
        results.append(info)
        # 每集落盘,避免整轮结果丢失
        dists = [r.get("dist_to_target", float("nan")) for r in results]
        n_success = sum(1 for r in results if r.get("success"))
        summary = {
            "checkpoint": args.checkpoint,
            "task": task_tag,
            "n_episodes": len(results),
            "success": n_success,
            "success_rate": n_success / max(1, len(results)),
            "dist_to_target_median_mm": float(np.nanmedian(dists) * 1000),
            "dist_to_target_p90_mm": float(np.nanpercentile(dists, 90) * 1000),
            "mean_steps": float(np.mean([r.get("steps", 0) for r in results])),
            "elapsed_s": float(time.time() - t_start),
            "episodes": results,
        }
        out.write_text(json.dumps(summary, indent=2, ensure_ascii=False))
        print(
            f"[{i+1}/{args.episodes}] success={info.get('success')} steps={info.get('steps')} "
            f"dist={info.get('dist_to_target', float('nan'))*1000:.0f}mm ({time.time()-t_start:.0f}s)",
            flush=True,
        )
    env.close()

    n_success = sum(1 for r in results if r.get("success"))  # resume 跳过全部集数时也能正确统计
    rate = n_success / max(1, len(results))
    print(f"\n成功率 {n_success}/{len(results)} = {rate:.1%}  结果: {out}")
    # Wilson 95% 区间(与上游仓库口径一致)
    z = 1.96
    n = max(1, len(results))
    p = rate
    denom = 1 + z**2 / n
    centre = (p + z**2 / (2 * n)) / denom
    margin = z * np.sqrt(p * (1 - p) / n + z**2 / (4 * n**2)) / denom
    print(f"95% CI: {max(0, centre-margin):.1%} – {min(1, centre+margin):.1%}")


if __name__ == "__main__":
    main()
