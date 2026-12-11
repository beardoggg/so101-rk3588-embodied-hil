"""Batch collector for 3 tasks x 50 episodes = 150 episodes in LeRobot v2.1 format.

Outputs a standard LeRobot v2.1 dataset ready for `lerobot/smolvla_base` fine-tuning:
  datasets/so101_multi_object_150/
    ├── meta/
    │   ├── info.json
    │   ├── tasks.jsonl
    │   ├── episodes.jsonl
    │   ├── episodes_stats.jsonl
    │   └── stats.json
    ├── data/chunk-000/episode_000000.parquet ... episode_000149.parquet
    └── videos/chunk-000/
        ├── observation.images.top_cam/episode_000000.mp4 ...
        └── observation.images.wrist_cam/episode_000000.mp4 ...
"""

from __future__ import annotations

import argparse
import json
import pathlib
import shutil
import subprocess
import sys
import time
from typing import Any

import mujoco
import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq

ROOT = pathlib.Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))

import planner_so101 as pl
import scene_builder as sb

CHUNK_SIZE = 1000
VIDEO_KEYS = ("observation.images.top_cam", "observation.images.wrist_cam")


def _start_ffmpeg_writer(
    out_mp4: pathlib.Path, width: int, height: int, fps: int
) -> subprocess.Popen:
  ffmpeg = shutil.which("ffmpeg")
  if not ffmpeg:
    raise RuntimeError("ffmpeg not found on PATH")
  out_mp4.parent.mkdir(parents=True, exist_ok=True)
  cmd = [
      ffmpeg,
      "-y",
      "-f",
      "rawvideo",
      "-vcodec",
      "rawvideo",
      "-pix_fmt",
      "rgb24",
      "-s",
      f"{width}x{height}",
      "-r",
      str(fps),
      "-i",
      "-",
      "-an",
      "-vcodec",
      "libx264",
      "-preset",
      "fast",
      "-g",
      "2",
      "-pix_fmt",
      "yuv420p",
      "-crf",
      "20",
      str(out_mp4),
  ]
  return subprocess.Popen(
      cmd, stdin=subprocess.PIPE, stdout=subprocess.DEVNULL, stderr=subprocess.PIPE
  )


def encode_episode_videos(
    top_frames: list[np.ndarray],
    wrist_frames: list[np.ndarray],
    top_mp4: pathlib.Path,
    wrist_mp4: pathlib.Path,
    fps: int,
) -> None:
  """Encodes top_cam and wrist_cam H.264 MP4s concurrently via ffmpeg."""
  h, w, _ = top_frames[0].shape
  p_top = _start_ffmpeg_writer(top_mp4, w, h, fps)
  p_wrist = _start_ffmpeg_writer(wrist_mp4, w, h, fps)
  assert p_top.stdin is not None and p_wrist.stdin is not None

  for tf, wf in zip(top_frames, wrist_frames):
    p_top.stdin.write(tf.tobytes())
    p_wrist.stdin.write(wf.tobytes())

  p_top.stdin.close()
  p_wrist.stdin.close()
  _, err_t = p_top.communicate()
  _, err_w = p_wrist.communicate()
  if p_top.returncode != 0:
    raise RuntimeError(f"top_cam ffmpeg failed: {err_t.decode(errors='ignore')}")
  if p_wrist.returncode != 0:
    raise RuntimeError(f"wrist_cam ffmpeg failed: {err_w.decode(errors='ignore')}")


def _vec_stats(arr: np.ndarray) -> dict[str, Any]:
  """Computes LeRobot stats dict for a 2D [N, D] or 1D [N] numeric array."""
  a = np.asarray(arr, dtype=np.float64)
  if a.ndim == 1:
    a = a[:, None]
  return {
      "min": a.min(axis=0).tolist(),
      "max": a.max(axis=0).tolist(),
      "mean": a.mean(axis=0).tolist(),
      "std": a.std(axis=0).tolist(),
      "count": [int(a.shape[0])],
  }


def _image_stats(frames: list[np.ndarray]) -> dict[str, Any]:
  """Computes LeRobot [3, 1, 1] RGB stats in [0, 1] (sampling up to 32 frames)."""
  n = len(frames)
  step = max(1, n // 32)
  sub = np.stack(frames[::step], axis=0).astype(np.float32) / 255.0  # [K, H, W, 3]
  mins = sub.min(axis=(0, 1, 2)).reshape(3, 1, 1).tolist()
  maxs = sub.max(axis=(0, 1, 2)).reshape(3, 1, 1).tolist()
  means = sub.mean(axis=(0, 1, 2)).reshape(3, 1, 1).tolist()
  stds = sub.std(axis=(0, 1, 2)).reshape(3, 1, 1).tolist()
  return {
      "min": mins,
      "max": maxs,
      "mean": means,
      "std": stds,
      "count": [int(sub.shape[0])],
  }


def _aggregate_stats(ep_stats_list: list[dict[str, Any]]) -> dict[str, Any]:
  """Aggregates per-episode stats into exact global dataset stats."""
  keys = list(ep_stats_list[0].keys())
  out: dict[str, Any] = {}
  for k in keys:
    counts = np.array([s[k]["count"][0] for s in ep_stats_list], dtype=np.float64)
    total_n = float(counts.sum())
    mins = np.min([np.asarray(s[k]["min"], dtype=np.float64) for s in ep_stats_list], axis=0)
    maxs = np.max([np.asarray(s[k]["max"], dtype=np.float64) for s in ep_stats_list], axis=0)
    means_arr = [np.asarray(s[k]["mean"], dtype=np.float64) for s in ep_stats_list]
    stds_arr = [np.asarray(s[k]["std"], dtype=np.float64) for s in ep_stats_list]

    mean = sum(c * m for c, m in zip(counts, means_arr)) / total_n
    var = (
        sum(c * (sd**2 + (m - mean) ** 2) for c, m, sd in zip(counts, means_arr, stds_arr))
        / total_n
    )
    out[k] = {
        "min": mins.tolist(),
        "max": maxs.tolist(),
        "mean": mean.tolist(),
        "std": np.sqrt(np.maximum(var, 0.0)).tolist(),
        "count": [int(total_n)],
    }
  return out


def write_episode_parquet(
    out_parquet: pathlib.Path,
    obs_states: np.ndarray,
    actions: np.ndarray,
    episode_index: int,
    start_global_index: int,
    task_index: int,
    fps: int,
) -> dict[str, Any]:
  """Writes one LeRobot v2.1 episode Parquet file and returns its non-image stats."""
  n = len(obs_states)
  out_parquet.parent.mkdir(parents=True, exist_ok=True)

  timestamps = (np.arange(n, dtype=np.float32) / float(fps)).astype(np.float32)
  frame_indices = np.arange(n, dtype=np.int64)
  episode_indices = np.full(n, episode_index, dtype=np.int64)
  global_indices = np.arange(start_global_index, start_global_index + n, dtype=np.int64)
  task_indices = np.full(n, task_index, dtype=np.int64)

  schema = pa.schema([
      pa.field("observation.state", pa.list_(pa.float32(), 6)),
      pa.field("action", pa.list_(pa.float32(), 6)),
      pa.field("timestamp", pa.float32()),
      pa.field("frame_index", pa.int64()),
      pa.field("episode_index", pa.int64()),
      pa.field("index", pa.int64()),
      pa.field("task_index", pa.int64()),
  ])

  table = pa.table(
      {
          "observation.state": pa.FixedSizeListArray.from_arrays(
              pa.array(obs_states.astype(np.float32).reshape(-1), type=pa.float32()), 6
          ),
          "action": pa.FixedSizeListArray.from_arrays(
              pa.array(actions.astype(np.float32).reshape(-1), type=pa.float32()), 6
          ),
          "timestamp": pa.array(timestamps, type=pa.float32()),
          "frame_index": pa.array(frame_indices, type=pa.int64()),
          "episode_index": pa.array(episode_indices, type=pa.int64()),
          "index": pa.array(global_indices, type=pa.int64()),
          "task_index": pa.array(task_indices, type=pa.int64()),
      },
      schema=schema,
  )
  pq.write_table(table, out_parquet)

  return {
      "observation.state": _vec_stats(obs_states),
      "action": _vec_stats(actions),
      "timestamp": _vec_stats(timestamps),
      "frame_index": _vec_stats(frame_indices),
      "episode_index": _vec_stats(episode_indices),
      "index": _vec_stats(global_indices),
      "task_index": _vec_stats(task_indices),
  }


def build_info_json(total_episodes: int, total_frames: int) -> dict[str, Any]:
  """Constructs LeRobot v2.1 meta/info.json."""
  video_info = {
      "video.fps": float(sb.CONTROL_HZ),
      "video.height": sb.CAMERA_HEIGHT,
      "video.width": sb.CAMERA_WIDTH,
      "video.channels": 3,
      "video.codec": "h264",
      "video.pix_fmt": "yuv420p",
      "video.is_depth_map": False,
      "has_audio": False,
  }
  total_chunks = (total_episodes + CHUNK_SIZE - 1) // CHUNK_SIZE
  return {
      "codebase_version": "v2.1",
      "robot_type": "so101_follower",
      "total_episodes": total_episodes,
      "total_frames": total_frames,
      "total_tasks": len(sb.TASKS),
      "total_videos": total_episodes * len(VIDEO_KEYS),
      "total_chunks": total_chunks,
      "chunks_size": CHUNK_SIZE,
      "fps": sb.CONTROL_HZ,
      "splits": {"train": f"0:{total_episodes}"},
      "data_path": "data/chunk-{episode_chunk:03d}/episode_{episode_index:06d}.parquet",
      "video_path": "videos/chunk-{episode_chunk:03d}/{video_key}/episode_{episode_index:06d}.mp4",
      "features": {
          "observation.images.top_cam": {
              "dtype": "video",
              "shape": [sb.CAMERA_HEIGHT, sb.CAMERA_WIDTH, 3],
              "names": ["height", "width", "channels"],
              "info": video_info,
          },
          "observation.images.wrist_cam": {
              "dtype": "video",
              "shape": [sb.CAMERA_HEIGHT, sb.CAMERA_WIDTH, 3],
              "names": ["height", "width", "channels"],
              "info": video_info,
          },
          "observation.state": {
              "dtype": "float32",
              "shape": [len(sb.ALL_JOINT_NAMES)],
              "names": list(sb.ALL_JOINT_NAMES),
          },
          "action": {
              "dtype": "float32",
              "shape": [len(sb.ALL_JOINT_NAMES)],
              "names": list(sb.ALL_JOINT_NAMES),
          },
          "timestamp": {"dtype": "float32", "shape": [1], "names": None},
          "frame_index": {"dtype": "int64", "shape": [1], "names": None},
          "episode_index": {"dtype": "int64", "shape": [1], "names": None},
          "index": {"dtype": "int64", "shape": [1], "names": None},
          "task_index": {"dtype": "int64", "shape": [1], "names": None},
      },
  }


def main() -> None:
  parser = argparse.ArgumentParser()
  parser.add_argument(
      "--out_dir",
      type=str,
      default=str(ROOT / "datasets" / "so101_multi_object_150"),
  )
  parser.add_argument("--episodes_per_task", type=int, default=50)
  parser.add_argument("--base_seed", type=int, default=10000)
  parser.add_argument("--init_jitter_rad", type=float, default=0.015)
  parser.add_argument(
      "--paired_layouts",
      action="store_true",
      help="Collect all 3 tasks on the exact same cube layout seed (blocks image->task shortcut)",
  )
  args = parser.parse_args()

  out_dir = pathlib.Path(args.out_dir)
  if out_dir.exists():
    shutil.rmtree(out_dir)
  meta_dir = out_dir / "meta"
  meta_dir.mkdir(parents=True, exist_ok=True)

  spec = sb.build_scene_spec(seed=0)
  model = spec.compile()
  data = mujoco.MjData(model)
  renderer = mujoco.Renderer(model, height=sb.CAMERA_HEIGHT, width=sb.CAMERA_WIDTH)

  # Interleave tasks round-robin for balanced episode ordering
  schedule = []
  for k in range(args.episodes_per_task):
    for tid in range(len(sb.TASKS)):
      schedule.append(tid)

  total_target = len(schedule)
  total_frames = 0
  seed_cursor = args.base_seed
  attempts = 0
  discarded = 0
  episodes_meta: list[dict[str, Any]] = []
  episodes_stats_rows: list[dict[str, Any]] = []
  raw_stats_list: list[dict[str, Any]] = []
  collection_log: list[dict[str, Any]] = []

  t_start = time.perf_counter()
  j_qadr = [int(model.joint(n).qposadr[0]) for n in sb.ALL_JOINT_NAMES]
  act_ids = [int(model.actuator(n).id) for n in sb.ALL_JOINT_NAMES]

  def _apply_start_jitter(cur_seed: int) -> None:
    if args.init_jitter_rad > 0.0:
      rng = np.random.default_rng(cur_seed)
      jitter = rng.uniform(-args.init_jitter_rad, args.init_jitter_rad, size=4)
      for k in range(4):
        q_val = float(sb.HOME_QPOS[k] + jitter[k])
        data.qpos[j_qadr[k]] = q_val
        data.ctrl[act_ids[k]] = q_val
      data.qvel[:] = 0.0
      mujoco.mj_forward(model, data)
      for _ in range(25):
        mujoco.mj_step(model, data)

  def _persist_episode(ep_idx: int, task_idx: int, cur_seed: int, res: dict[str, Any]) -> None:
    nonlocal total_frames
    task_text = sb.TASKS[task_idx]
    n_frames = len(res["obs_states"])
    assert len(res["top_frames"]) == n_frames
    assert len(res["wrist_frames"]) == n_frames

    chunk_idx = ep_idx // CHUNK_SIZE
    pq_path = out_dir / f"data/chunk-{chunk_idx:03d}/episode_{ep_idx:06d}.parquet"
    top_mp4 = (
        out_dir
        / f"videos/chunk-{chunk_idx:03d}/observation.images.top_cam/episode_{ep_idx:06d}.mp4"
    )
    wrist_mp4 = (
        out_dir
        / f"videos/chunk-{chunk_idx:03d}/observation.images.wrist_cam/episode_{ep_idx:06d}.mp4"
    )

    ep_stats = write_episode_parquet(
        pq_path,
        res["obs_states"],
        res["actions"],
        episode_index=ep_idx,
        start_global_index=total_frames,
        task_index=task_idx,
        fps=sb.CONTROL_HZ,
    )
    ep_stats["observation.images.top_cam"] = _image_stats(res["top_frames"])
    ep_stats["observation.images.wrist_cam"] = _image_stats(res["wrist_frames"])

    encode_episode_videos(
        res["top_frames"], res["wrist_frames"], top_mp4, wrist_mp4, fps=sb.CONTROL_HZ
    )

    episodes_meta.append(
        {"episode_index": ep_idx, "tasks": [task_text], "length": n_frames}
    )
    episodes_stats_rows.append({"episode_index": ep_idx, "stats": ep_stats})
    raw_stats_list.append(ep_stats)
    collection_log.append({
        "episode_index": ep_idx,
        "task_index": task_idx,
        "seed": cur_seed,
        "length": n_frames,
        "final_cube_pos": res["final_cube_pos"],
        "max_other_cube_disp_mm": res["max_other_cube_disp_mm"],
    })
    total_frames += n_frames

  if args.paired_layouts:
    ep_counter = 0
    for layout_idx in range(args.episodes_per_task):
      while True:
        cur_seed = seed_cursor
        seed_cursor += 1
        triplet: list[tuple[int, dict[str, Any]]] = []
        layout_ok = True
        for task_idx in range(len(sb.TASKS)):
          attempts += 1
          task_text = sb.TASKS[task_idx]
          sb.reset_scene(model, data, seed=cur_seed, settle_steps=50)
          _apply_start_jitter(cur_seed)
          try:
            q_traj, _ = pl.plan_pick_and_place_trajectory(model, data, task_text)
            res = pl.execute_and_verify_rollout(
                model,
                data,
                task_text,
                q_traj,
                renderer=renderer,
                record_frames=True,
                record_settle_frames=False,
            )
          except Exception as exc:
            discarded += 1
            print(f"  [retry-layout] layout={layout_idx} task={task_idx} seed={cur_seed} exc={exc}", flush=True)
            layout_ok = False
            break
          if not res["success"]:
            discarded += 1
            print(
                f"  [discard-layout] layout={layout_idx} task={task_idx} seed={cur_seed} "
                f"goal={res['task_goal_met']} other_disp={res['max_other_cube_disp_mm']}mm",
                flush=True,
            )
            layout_ok = False
            break
          triplet.append((task_idx, res))

        if not layout_ok:
          continue

        for task_idx, res in triplet:
          _persist_episode(ep_counter, task_idx, cur_seed, res)
          ep_counter += 1
        break

      if (layout_idx + 1) % 5 == 0 or (layout_idx + 1) == args.episodes_per_task:
        elapsed = time.perf_counter() - t_start
        rate = ep_counter / elapsed
        eta = (total_target - ep_counter) / max(rate, 1e-6)
        print(
            f"[paired {layout_idx + 1:3d}/{args.episodes_per_task} | ep {ep_counter:3d}/{total_target}] "
            f"total_frames={total_frames} discarded={discarded} elapsed={elapsed:.1f}s eta={eta:.1f}s",
            flush=True,
        )
  else:
    for ep_idx, task_idx in enumerate(schedule):
      task_text = sb.TASKS[task_idx]
      while True:
        attempts += 1
        cur_seed = seed_cursor
        seed_cursor += 1

        sb.reset_scene(model, data, seed=cur_seed, settle_steps=50)
        _apply_start_jitter(cur_seed)

        try:
          q_traj, pinfo = pl.plan_pick_and_place_trajectory(model, data, task_text)
          res = pl.execute_and_verify_rollout(
              model,
              data,
              task_text,
              q_traj,
              renderer=renderer,
              record_frames=True,
              record_settle_frames=False,
          )
        except Exception as exc:
          discarded += 1
          print(f"  [retry] ep={ep_idx} task={task_idx} seed={cur_seed} exc={exc}", flush=True)
          continue

        if not res["success"]:
          discarded += 1
          print(
              f"  [discard] ep={ep_idx} task={task_idx} seed={cur_seed} "
              f"goal={res['task_goal_met']} pos={res['final_cube_pos']} "
              f"other_disp={res['max_other_cube_disp_mm']}mm",
              flush=True,
          )
          continue

        _persist_episode(ep_idx, task_idx, cur_seed, res)
        break

      if (ep_idx + 1) % 10 == 0 or (ep_idx + 1) == total_target:
        elapsed = time.perf_counter() - t_start
        rate = (ep_idx + 1) / elapsed
        eta = (total_target - ep_idx - 1) / max(rate, 1e-6)
        print(
            f"[{ep_idx + 1:3d}/{total_target}] total_frames={total_frames} "
            f"discarded={discarded} elapsed={elapsed:.1f}s eta={eta:.1f}s",
            flush=True,
        )

  renderer.close()

  # Write LeRobot v2.1 metadata files
  with open(meta_dir / "tasks.jsonl", "w", encoding="utf-8") as f:
    for tid, t_str in enumerate(sb.TASKS):
      f.write(json.dumps({"task_index": tid, "task": t_str}) + "\n")

  with open(meta_dir / "episodes.jsonl", "w", encoding="utf-8") as f:
    for row in episodes_meta:
      f.write(json.dumps(row) + "\n")

  with open(meta_dir / "episodes_stats.jsonl", "w", encoding="utf-8") as f:
    for row in episodes_stats_rows:
      f.write(json.dumps(row) + "\n")

  global_stats = _aggregate_stats(raw_stats_list)
  (meta_dir / "stats.json").write_text(
      json.dumps(global_stats, indent=2), encoding="utf-8"
  )

  info = build_info_json(total_episodes=total_target, total_frames=total_frames)
  (meta_dir / "info.json").write_text(json.dumps(info, indent=2), encoding="utf-8")

  elapsed_total = time.perf_counter() - t_start
  summary = {
      "dataset_dir": str(out_dir),
      "total_episodes": total_target,
      "episodes_per_task": args.episodes_per_task,
      "total_frames": total_frames,
      "mean_episode_len": round(total_frames / total_target, 2),
      "attempts": attempts,
      "discarded": discarded,
      "success_rate_pct": round(100.0 * total_target / max(attempts, 1), 2),
      "elapsed_s": round(elapsed_total, 2),
  }
  (ROOT / "audit_out" / "collection_summary.json").write_text(
      json.dumps({"summary": summary, "episodes": collection_log}, indent=2),
      encoding="utf-8",
  )
  print("\n=== COLLECTION COMPLETE ===")
  print(json.dumps(summary, indent=2))


if __name__ == "__main__":
  main()
