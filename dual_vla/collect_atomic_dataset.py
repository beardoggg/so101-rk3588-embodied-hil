"""Atomic-skill (`pick` / `place`) LeRobot dataset collector with multi-process parallelism.

Strictly isolated under `dual_vla/` on locked `so101_dual_vla_textured.xml`.
Features:
- Multi-process worker pool (`--workers`, default 6 on Windows) with isolated per-process
  MuJoCo model/data/offscreen OpenGL renderer and deterministic non-overlapping seed blocks.
- Deadlock-free `ffmpeg` H.264 encoding (`-v error`, `stdout=DEVNULL`, `stderr=DEVNULL`).
- Outputs standard LeRobot v2.1 layout + companion lossless `masks/chunk-xxx/episode_xxxxxx.npz`
  (`np.packbits` + zlib, 256x256 binary target mask), ready for `convert_atomic_v30.py`.
"""

from __future__ import annotations

import argparse
import concurrent.futures as cf
import json
import os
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

DUAL_DIR = pathlib.Path(__file__).resolve().parent
ROOT_DIR = DUAL_DIR.parent
for p in (str(ROOT_DIR), str(DUAL_DIR)):
  if p not in sys.path:
    sys.path.insert(0, str(p))

import collect_lerobot_dataset as cld  # noqa: E402 (read-only stats helpers)
import planner_atomic as pa_mod  # noqa: E402
import scene_builder as sb  # noqa: E402
import scene_textured as st  # noqa: E402

CHUNK_SIZE = 1000
VIDEO_KEYS = ("observation.images.top_cam", "observation.images.wrist_cam")
STATE_NAMES = (*sb.ALL_JOINT_NAMES, "is_pick", "is_place")

ATOMIC_TASKS = (
    "pick the red cube",
    "pick the green cube",
    "pick the yellow cube",
    "place into the blue bowl",
    "place into the white plate",
    "place on top of the cardboard box",
    "place onto the wooden tabletop",
)
TARGET_TO_TASK_IDX = {
    ("pick", "red_cube"): 0,
    ("pick", "green_cube"): 1,
    ("pick", "yellow_cube"): 2,
    ("place", "blue_bowl"): 3,
    ("place", "white_plate"): 4,
    ("place", "cardboard_box"): 5,
    ("place", "table_spot"): 6,
}

# Per-worker globals (initialized once per spawned process)
_W_MODEL: mujoco.MjModel | None = None
_W_DATA: mujoco.MjData | None = None
_W_RENDERER: mujoco.Renderer | None = None
_W_FFMPEG: str | None = None


def _encode_mp4_safe(frames: list[np.ndarray], out_mp4: pathlib.Path, fps: int, ffmpeg_bin: str) -> int:
  """Deadlock-free H.264 MP4 encoder (`-v error`, `stderr=DEVNULL`). Returns file size in bytes."""
  h, w, _ = frames[0].shape
  out_mp4.parent.mkdir(parents=True, exist_ok=True)
  cmd = [
      ffmpeg_bin, "-y", "-v", "error",
      "-f", "rawvideo", "-vcodec", "rawvideo", "-pix_fmt", "rgb24",
      "-s", f"{w}x{h}", "-r", str(fps), "-i", "-",
      "-an", "-vcodec", "libx264", "-preset", "fast",
      "-g", "2", "-pix_fmt", "yuv420p", "-crf", "20",
      str(out_mp4),
  ]
  proc = subprocess.Popen(
      cmd,
      stdin=subprocess.PIPE,
      stdout=subprocess.DEVNULL,
      stderr=subprocess.DEVNULL,
  )
  assert proc.stdin is not None
  for fr in frames:
    proc.stdin.write(fr.tobytes())
  proc.stdin.close()
  ret = proc.wait()
  if ret != 0:
    raise RuntimeError(f"ffmpeg failed (rc={ret}) writing {out_mp4}")
  return int(out_mp4.stat().st_size)


def _worker_init() -> None:
  global _W_MODEL, _W_DATA, _W_RENDERER, _W_FFMPEG
  # Stagger WGL OpenGL context creation across spawned Windows workers to avoid driver race
  time.sleep((os.getpid() % 11) * 0.18)
  _W_MODEL = st.load_textured_model()
  _W_DATA = mujoco.MjData(_W_MODEL)
  _W_RENDERER = mujoco.Renderer(_W_MODEL, height=sb.CAMERA_HEIGHT, width=sb.CAMERA_WIDTH)
  _W_FFMPEG = shutil.which("ffmpeg")
  if not _W_FFMPEG:
    raise RuntimeError("ffmpeg not found on PATH")


def save_lossless_masks_npz(
    out_npz: pathlib.Path,
    masks_bool_list: list[np.ndarray],
    meta: dict[str, Any],
    ee_z_hist: np.ndarray,
) -> int:
  """Saves binary masks losslessly via `np.packbits` + zlib compression. Returns file size in bytes."""
  out_npz.parent.mkdir(parents=True, exist_ok=True)
  arr = np.stack(masks_bool_list, axis=0).astype(np.uint8)
  t, h, w = arr.shape
  packed = np.packbits(arr.reshape(t, h * w), axis=1)
  np.savez_compressed(
      out_npz,
      packed=packed,
      shape=np.array([t, h, w], dtype=np.int32),
      ee_z_hist=ee_z_hist.astype(np.float32),
      skill_op=np.array(meta["skill_op"]),
      target_body=np.array(meta["target_body"]),
      held_cube=np.array(meta["held_cube"]),
  )
  return int(out_npz.stat().st_size)


def _worker_collect_episode(task_arg: tuple[int, dict[str, Any], str, int, int]) -> dict[str, Any]:
  """Runs in worker process: collects one verified episode, writes MP4s + mask NPZ, returns lightweight data."""
  ep_idx, job, out_dir_str, seed_slot_start, mask_size = task_arg
  out_dir = pathlib.Path(out_dir_str)
  assert _W_MODEL is not None and _W_DATA is not None and _W_RENDERER is not None and _W_FFMPEG is not None

  op = job["skill_op"]
  attempts = 0
  ik_plan_failures = 0
  goal_failures = 0
  collision_failures = 0

  for retry_k in range(100):
    attempts += 1
    cur_seed = seed_slot_start + retry_k
    try:
      if op == "pick" and job.get("source_container"):
        q_traj, pmeta = pa_mod.setup_and_plan_pick_from_container(
            _W_MODEL, _W_DATA,
            cube_name=job["cube"],
            source_container=job["source_container"],
            seed=cur_seed,
            start_mode=job["start_mode"],
            num_nonempty=job["num_nonempty"],
        )
      elif op == "pick":
        q_traj, pmeta = pa_mod.setup_and_plan_pick(
            _W_MODEL, _W_DATA,
            cube_name=job["cube"],
            seed=cur_seed,
            start_from_home=job["start_from_home"],
            num_nonempty=job["num_nonempty"],
        )
      elif job.get("target_container") == "table_spot":
        q_traj, pmeta = pa_mod.setup_and_plan_place_on_table(
            _W_MODEL, _W_DATA,
            held_cube=job["held_cube"],
            seed=cur_seed,
            num_nonempty=job["num_nonempty"],
            mask_size=mask_size,
        )
      else:
        q_traj, pmeta = pa_mod.setup_and_plan_place(
            _W_MODEL, _W_DATA,
            held_cube=job["held_cube"],
            target_container=job["target_container"],
            seed=cur_seed,
            num_nonempty=job["num_nonempty"],
        )
    except Exception:
      ik_plan_failures += 1
      continue

    res = pa_mod.execute_and_verify_atomic(
        _W_MODEL, _W_DATA, q_traj, pmeta,
        renderer=_W_RENDERER,
        record_frames=True,
        mask_size=mask_size,
    )
    if not res["success"]:
      if not res["collision_free"]:
        collision_failures += 1
      if not res["goal_met"]:
        goal_failures += 1
      continue

    task_idx = TARGET_TO_TASK_IDX[(op, pmeta["target_body"])]
    task_text = ATOMIC_TASKS[task_idx]
    n_frames = len(res["obs_states_8d"])

    chunk_idx = ep_idx // CHUNK_SIZE
    top_mp4 = out_dir / f"videos/chunk-{chunk_idx:03d}/observation.images.top_cam/episode_{ep_idx:06d}.mp4"
    wrist_mp4 = out_dir / f"videos/chunk-{chunk_idx:03d}/observation.images.wrist_cam/episode_{ep_idx:06d}.mp4"
    mask_rel = f"masks/chunk-{chunk_idx:03d}/episode_{ep_idx:06d}.npz"
    mask_npz = out_dir / mask_rel

    top_bytes = _encode_mp4_safe(res["top_frames"], top_mp4, sb.CONTROL_HZ, _W_FFMPEG)
    wrist_bytes = _encode_mp4_safe(res["wrist_frames"], wrist_mp4, sb.CONTROL_HZ, _W_FFMPEG)
    mask_bytes = save_lossless_masks_npz(mask_npz, res["target_masks"], pmeta, res["ee_z_hist"])

    top_img_stats = cld._image_stats(res["top_frames"])
    wrist_img_stats = cld._image_stats(res["wrist_frames"])

    manifest_row = {
        "episode_index": ep_idx,
        "task_index": task_idx,
        "task": task_text,
        "skill_op": op,
        "target_body": pmeta["target_body"],
        "target_label": pmeta["target_label"],
        "held_cube": pmeta["held_cube"],
        "start_mode": pmeta["start_mode"],
        "num_nonempty": pmeta["num_nonempty"],
        "nonempty_containers": pmeta["nonempty_containers"],
        "seed": cur_seed,
        "length": n_frames,
        "mask_relpath": mask_rel,
        "mask_nonzero_min_px": int(min(int(m.sum()) for m in res["target_masks"])),
        "mask_nonzero_mean_px": round(float(np.mean([int(m.sum()) for m in res["target_masks"]])), 1),
        "max_other_cube_disp_mm": res["max_other_cube_disp_mm"],
        "final_ee_z_m": res["final_ee_z_m"],
        "final_q_grip_rad": res["final_q_grip_rad"],
    }

    return {
        "ep_idx": ep_idx,
        "task_idx": task_idx,
        "task_text": task_text,
        "obs_states_8d": res["obs_states_8d"],
        "actions_6d": res["actions_6d"],
        "top_img_stats": top_img_stats,
        "wrist_img_stats": wrist_img_stats,
        "top_bytes": top_bytes,
        "wrist_bytes": wrist_bytes,
        "mask_bytes": mask_bytes,
        "manifest_row": manifest_row,
        "attempts": attempts,
        "ik_plan_failures": ik_plan_failures,
        "goal_failures": goal_failures,
        "collision_failures": collision_failures,
    }

  raise RuntimeError(f"Exhausted 100 retries for ep={ep_idx} job={job}")


def write_episode_parquet_8d(
    out_parquet: pathlib.Path,
    obs_states_8d: np.ndarray,
    actions_6d: np.ndarray,
    episode_index: int,
    start_global_index: int,
    task_index: int,
    fps: int,
) -> dict[str, Any]:
  n = len(obs_states_8d)
  out_parquet.parent.mkdir(parents=True, exist_ok=True)

  timestamps = (np.arange(n, dtype=np.float32) / float(fps)).astype(np.float32)
  frame_indices = np.arange(n, dtype=np.int64)
  episode_indices = np.full(n, episode_index, dtype=np.int64)
  global_indices = np.arange(start_global_index, start_global_index + n, dtype=np.int64)
  task_indices = np.full(n, task_index, dtype=np.int64)

  schema = pa.schema([
      pa.field("observation.state", pa.list_(pa.float32(), 8)),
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
              pa.array(obs_states_8d.astype(np.float32).reshape(-1), type=pa.float32()), 8
          ),
          "action": pa.FixedSizeListArray.from_arrays(
              pa.array(actions_6d.astype(np.float32).reshape(-1), type=pa.float32()), 6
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
      "observation.state": cld._vec_stats(obs_states_8d),
      "action": cld._vec_stats(actions_6d),
      "timestamp": cld._vec_stats(timestamps),
      "frame_index": cld._vec_stats(frame_indices),
      "episode_index": cld._vec_stats(episode_indices),
      "index": cld._vec_stats(global_indices),
      "task_index": cld._vec_stats(task_indices),
  }


def build_info_json_8d(total_episodes: int, total_frames: int) -> dict[str, Any]:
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
      "total_tasks": len(ATOMIC_TASKS),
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
              "shape": [len(STATE_NAMES)],
              "names": list(STATE_NAMES),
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


def build_balanced_schedule(num_pick: int, num_place: int) -> list[dict[str, Any]]:
  pick_jobs = []
  for i in range(num_pick):
    cube = sb.CUBE_NAMES[i % len(sb.CUBE_NAMES)]
    pick_jobs.append({
        "skill_op": "pick",
        "cube": cube,
        "start_from_home": (i % 2 == 0),
        "num_nonempty": (i % 3),
    })

  all_pairs = [(k, c) for k in sb.CUBE_NAMES for c in st.CONTAINER_NAMES]
  place_jobs = []
  for i in range(num_place):
    held_cube, target_cont = all_pairs[i % len(all_pairs)]
    place_jobs.append({
        "skill_op": "place",
        "held_cube": held_cube,
        "target_container": target_cont,
        "num_nonempty": (i % 3),
    })

  schedule = []
  m = max(len(pick_jobs), len(place_jobs))
  for i in range(m):
    if i < len(pick_jobs):
      schedule.append(pick_jobs[i])
    if i < len(place_jobs):
      schedule.append(place_jobs[i])
  return schedule


def build_aug_phase2_schedule(num_pick: int, num_place: int) -> list[dict[str, Any]]:
  """Balanced Phase 2 schedule: `pick` out of bowl/plate/box + `place` onto wooden tabletop."""
  pick_pairs = [(k, c) for k in sb.CUBE_NAMES for c in st.CONTAINER_NAMES]
  # Weight start poses: 40% directly hovering above source container (post-place!), 30% safe_hover, 30% home
  start_cycle = ("above_source", "safe_hover", "home", "above_source", "safe_hover", "above_source", "home", "safe_hover", "above_source", "home")
  pick_jobs = []
  for i in range(num_pick):
    cube, src_cont = pick_pairs[i % len(pick_pairs)]
    pick_jobs.append({
        "skill_op": "pick",
        "cube": cube,
        "source_container": src_cont,
        "start_mode": start_cycle[i % len(start_cycle)],
        "num_nonempty": (i % 2),
    })

  place_jobs = []
  for i in range(num_place):
    held_cube = sb.CUBE_NAMES[i % len(sb.CUBE_NAMES)]
    place_jobs.append({
        "skill_op": "place",
        "held_cube": held_cube,
        "target_container": "table_spot",
        "num_nonempty": (i % 3),
    })

  schedule = []
  m = max(len(pick_jobs), len(place_jobs))
  for i in range(m):
    if i < len(pick_jobs):
      schedule.append(pick_jobs[i])
    if i < len(place_jobs):
      schedule.append(place_jobs[i])
  return schedule


def main() -> None:
  parser = argparse.ArgumentParser(description="Multi-process DualVLA-Edge atomic dataset collector")
  parser.add_argument("--out_dir", type=str, default=str(DUAL_DIR / "datasets" / "dual_vla_2600_v21"))
  parser.add_argument("--schedule_mode", type=str, choices=["base", "aug_phase2"], default="base")
  parser.add_argument("--num_pick", type=int, default=1300)
  parser.add_argument("--num_place", type=int, default=1300)
  parser.add_argument("--base_seed", type=int, default=50000)
  parser.add_argument("--mask_size", type=int, default=256)
  parser.add_argument("--workers", type=int, default=6)
  parser.add_argument(
      "--summary_json",
      type=str,
      default=str(DUAL_DIR / "audit_out" / "m1_full_2600" / "collection_summary.json"),
  )
  args = parser.parse_args()

  out_dir = pathlib.Path(args.out_dir)
  if out_dir.exists():
    shutil.rmtree(out_dir)
  meta_dir = out_dir / "meta"
  meta_dir.mkdir(parents=True, exist_ok=True)

  if args.schedule_mode == "aug_phase2":
    schedule = build_aug_phase2_schedule(args.num_pick, args.num_place)
  else:
    schedule = build_balanced_schedule(args.num_pick, args.num_place)
  total_target = len(schedule)
  n_workers = max(1, min(args.workers, total_target, os.cpu_count() or 4))

  # Pre-create chunk directories to avoid any race on Windows mkdir
  total_chunks = (total_target + CHUNK_SIZE - 1) // CHUNK_SIZE
  for c in range(total_chunks):
    (out_dir / f"data/chunk-{c:03d}").mkdir(parents=True, exist_ok=True)
    (out_dir / f"masks/chunk-{c:03d}").mkdir(parents=True, exist_ok=True)
    for vk in VIDEO_KEYS:
      (out_dir / f"videos/chunk-{c:03d}/{vk}").mkdir(parents=True, exist_ok=True)

  print(
      f"[collect] Starting {total_target} episodes ({args.num_pick} pick + {args.num_place} place) "
      f"with {n_workers} parallel workers -> {out_dir}",
      flush=True,
  )

  # Deterministic non-overlapping seed slot of width 100 per episode
  task_args = [
      (ep_idx, job, str(out_dir), args.base_seed + ep_idx * 100, args.mask_size)
      for ep_idx, job in enumerate(schedule)
  ]

  t0 = time.perf_counter()
  results_by_ep: dict[int, dict[str, Any]] = {}
  completed = 0
  log_every = 10 if total_target <= 100 else 50

  if n_workers == 1:
    _worker_init()
    for ta in task_args:
      r = _worker_collect_episode(ta)
      results_by_ep[r["ep_idx"]] = r
      completed += 1
      if completed % log_every == 0 or completed == total_target:
        el = time.perf_counter() - t0
        rate = completed / max(el, 1e-6)
        eta = (total_target - completed) / max(rate, 1e-6)
        print(
            f"[{completed:4d}/{total_target}] rate={rate:.2f} ep/s | elapsed={el/60:.1f}m | eta={eta/60:.1f}m",
            flush=True,
        )
  else:
    # Run in resilient batches of 100 episodes; if a Windows WGL worker ever exits unexpectedly,
    # automatically respawn a fresh pool for remaining episodes without losing completed work.
    pending = list(task_args)
    batch_size = 100
    while pending:
      batch = pending[:batch_size]
      retry_batch: list[tuple[int, dict[str, Any], str, int, int]] = []
      try:
        with cf.ProcessPoolExecutor(max_workers=n_workers, initializer=_worker_init) as ex:
          fut_map = {ex.submit(_worker_collect_episode, ta): ta for ta in batch}
          for fut in cf.as_completed(fut_map):
            ta = fut_map[fut]
            try:
              r = fut.result()
              results_by_ep[r["ep_idx"]] = r
              completed += 1
              if completed == 4 or completed % log_every == 0 or completed == total_target:
                el = time.perf_counter() - t0
                rate = completed / max(el, 1e-6)
                eta = (total_target - completed) / max(rate, 1e-6)
                print(
                    f"[{completed:4d}/{total_target}] rate={rate:.2f} ep/s | elapsed={el/60:.1f}m | eta={eta/60:.1f}m",
                    flush=True,
                )
            except Exception as exc:
              print(f"  [worker-retry] ep={ta[0]} err={type(exc).__name__}: {exc}", flush=True)
              retry_batch.append(ta)
      except Exception as pool_exc:
        print(f"  [pool-respawn] {type(pool_exc).__name__}: {pool_exc}", flush=True)
        for ta in batch:
          if ta[0] not in results_by_ep and ta not in retry_batch:
            retry_batch.append(ta)
      pending = retry_batch + pending[batch_size:]

  # Finalize ordered parquet files with exact contiguous global `index` + aggregate stats
  total_frames = 0
  attempts = 0
  ik_plan_failures = 0
  goal_failures = 0
  collision_failures = 0
  size_bytes = {"parquet": 0, "top_mp4": 0, "wrist_mp4": 0, "mask_npz": 0}
  episodes_meta: list[dict[str, Any]] = []
  episodes_stats_rows: list[dict[str, Any]] = []
  raw_stats_list: list[dict[str, Any]] = []
  mask_manifest_rows: list[dict[str, Any]] = []

  for ep_idx in range(total_target):
    r = results_by_ep[ep_idx]
    chunk_idx = ep_idx // CHUNK_SIZE
    pq_path = out_dir / f"data/chunk-{chunk_idx:03d}/episode_{ep_idx:06d}.parquet"
    ep_stats = write_episode_parquet_8d(
        pq_path,
        r["obs_states_8d"],
        r["actions_6d"],
        episode_index=ep_idx,
        start_global_index=total_frames,
        task_index=r["task_idx"],
        fps=sb.CONTROL_HZ,
    )
    ep_stats["observation.images.top_cam"] = r["top_img_stats"]
    ep_stats["observation.images.wrist_cam"] = r["wrist_img_stats"]

    n_frames = len(r["obs_states_8d"])
    total_frames += n_frames
    attempts += r["attempts"]
    ik_plan_failures += r["ik_plan_failures"]
    goal_failures += r["goal_failures"]
    collision_failures += r["collision_failures"]

    size_bytes["parquet"] += int(pq_path.stat().st_size)
    size_bytes["top_mp4"] += int(r["top_bytes"])
    size_bytes["wrist_mp4"] += int(r["wrist_bytes"])
    size_bytes["mask_npz"] += int(r["mask_bytes"])

    episodes_meta.append({"episode_index": ep_idx, "tasks": [r["task_text"]], "length": n_frames})
    episodes_stats_rows.append({"episode_index": ep_idx, "stats": ep_stats})
    raw_stats_list.append(ep_stats)
    mask_manifest_rows.append(r["manifest_row"])

  # Write LeRobot v2.1 metadata
  with open(meta_dir / "tasks.jsonl", "w", encoding="utf-8") as f:
    for tid, t_str in enumerate(ATOMIC_TASKS):
      f.write(json.dumps({"task_index": tid, "task": t_str}) + "\n")
  with open(meta_dir / "episodes.jsonl", "w", encoding="utf-8") as f:
    for row in episodes_meta:
      f.write(json.dumps(row) + "\n")
  with open(meta_dir / "episodes_stats.jsonl", "w", encoding="utf-8") as f:
    for row in episodes_stats_rows:
      f.write(json.dumps(row) + "\n")

  global_stats = cld._aggregate_stats(raw_stats_list)
  (meta_dir / "stats.json").write_text(json.dumps(global_stats, indent=2), encoding="utf-8")
  (meta_dir / "info.json").write_text(
      json.dumps(build_info_json_8d(total_target, total_frames), indent=2), encoding="utf-8"
  )

  mask_manifest = {
      "scene_xml": "dual_vla/assets/so101_dual_vla_textured.xml",
      "mask_size": args.mask_size,
      "chunks_size": CHUNK_SIZE,
      "packing": "np.packbits(axis=1) + zlib npz",
      "total_episodes": total_target,
      "total_frames": total_frames,
      "episodes": mask_manifest_rows,
  }
  (out_dir / "masks" / "manifest.json").write_text(
      json.dumps(mask_manifest, indent=2, ensure_ascii=False), encoding="utf-8"
  )

  elapsed = time.perf_counter() - t0
  total_bytes = sum(size_bytes.values())
  pick_lens = [r["length"] for r in mask_manifest_rows if r["skill_op"] == "pick"]
  place_lens = [r["length"] for r in mask_manifest_rows if r["skill_op"] == "place"]
  rollouts_executed = attempts - ik_plan_failures

  summary = {
      "dataset_dir_v21": str(out_dir),
      "workers": n_workers,
      "total_episodes": total_target,
      "num_pick": args.num_pick,
      "num_place": args.num_place,
      "total_frames": total_frames,
      "mean_episode_len": round(total_frames / max(total_target, 1), 2),
      "pick_mean_len": round(float(np.mean(pick_lens)), 2) if pick_lens else 0.0,
      "place_mean_len": round(float(np.mean(place_lens)), 2) if place_lens else 0.0,
      "attempts": attempts,
      "ik_or_plan_failures": ik_plan_failures,
      "ik_and_plan_success_rate_pct": round(100.0 * rollouts_executed / max(attempts, 1), 2),
      "physics_goal_failures": goal_failures,
      "collision_failures": collision_failures,
      "collision_rate_pct": round(100.0 * collision_failures / max(rollouts_executed, 1), 2),
      "overall_attempt_success_rate_pct": round(100.0 * total_target / max(attempts, 1), 2),
      "storage_kb_per_episode": {
          "parquet_kb": round(size_bytes["parquet"] / 1024.0 / total_target, 2),
          "top_mp4_kb": round(size_bytes["top_mp4"] / 1024.0 / total_target, 2),
          "wrist_mp4_kb": round(size_bytes["wrist_mp4"] / 1024.0 / total_target, 2),
          "mask_npz_kb": round(size_bytes["mask_npz"] / 1024.0 / total_target, 2),
          "total_kb": round(total_bytes / 1024.0 / total_target, 2),
      },
      "total_size_gb": round(total_bytes / (1024**3), 3),
      "elapsed_min": round(elapsed / 60.0, 2),
      "throughput_ep_per_s": round(total_target / max(elapsed, 1e-6), 2),
  }
  s_path = pathlib.Path(args.summary_json)
  s_path.parent.mkdir(parents=True, exist_ok=True)
  s_path.write_text(json.dumps({"summary": summary}, indent=2, ensure_ascii=False), encoding="utf-8")
  print("\n=== FULL ATOMIC COLLECTION COMPLETE ===", flush=True)
  print(json.dumps(summary, indent=2, ensure_ascii=False), flush=True)


if __name__ == "__main__":
  main()
