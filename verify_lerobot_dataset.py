"""Integrity & visual spot-check verifier for the collected LeRobot v2.1 dataset."""

from __future__ import annotations

import argparse
import json
import pathlib
import shutil
import subprocess
import sys

import numpy as np
import pyarrow.parquet as pq
from PIL import Image, ImageDraw

ROOT = pathlib.Path(__file__).resolve().parent


def _probe_video(mp4_path: pathlib.Path) -> tuple[int, int, int, str]:
  """Returns (width, height, nb_frames, pix_fmt) using ffprobe."""
  ffprobe = shutil.which("ffprobe")
  assert ffprobe, "ffprobe not found"
  cmd = [
      ffprobe,
      "-v",
      "error",
      "-select_streams",
      "v:0",
      "-count_packets",
      "-show_entries",
      "stream=width,height,nb_read_packets,pix_fmt",
      "-of",
      "json",
      str(mp4_path),
  ]
  out = subprocess.check_output(cmd, text=True)
  s = json.loads(out)["streams"][0]
  return int(s["width"]), int(s["height"]), int(s["nb_read_packets"]), str(s["pix_fmt"])


def _extract_frame(mp4_path: pathlib.Path, frame_idx: int) -> Image.Image:
  ffmpeg = shutil.which("ffmpeg")
  assert ffmpeg, "ffmpeg not found"
  cmd = [
      ffmpeg,
      "-v",
      "error",
      "-i",
      str(mp4_path),
      "-vf",
      f"select=eq(n\\,{frame_idx})",
      "-vframes",
      "1",
      "-f",
      "rawvideo",
      "-pix_fmt",
      "rgb24",
      "-",
  ]
  raw = subprocess.check_output(cmd)
  arr = np.frombuffer(raw, dtype=np.uint8).reshape(512, 512, 3)
  return Image.fromarray(arr)


def main() -> None:
  parser = argparse.ArgumentParser()
  parser.add_argument(
      "--dataset_dir",
      type=str,
      default=str(ROOT / "datasets" / "so101_multi_object_150"),
  )
  parser.add_argument("--expected_episodes", type=int, default=150)
  args = parser.parse_args()

  ds_dir = pathlib.Path(args.dataset_dir)
  n_exp = int(args.expected_episodes)
  assert n_exp % 3 == 0, "expected_episodes must be divisible by 3"
  per_task = n_exp // 3
  meta = ds_dir / "meta"

  info = json.loads((meta / "info.json").read_text(encoding="utf-8"))
  tasks = [json.loads(line) for line in (meta / "tasks.jsonl").read_text(encoding="utf-8").splitlines()]
  episodes = [json.loads(line) for line in (meta / "episodes.jsonl").read_text(encoding="utf-8").splitlines()]
  ep_stats = [json.loads(line) for line in (meta / "episodes_stats.jsonl").read_text(encoding="utf-8").splitlines()]
  stats = json.loads((meta / "stats.json").read_text(encoding="utf-8"))

  assert info["codebase_version"] == "v2.1"
  assert info["fps"] == 20
  assert info["total_episodes"] == n_exp
  assert len(tasks) == 3
  assert len(episodes) == n_exp
  assert len(ep_stats) == n_exp

  expected_cols = {
      "observation.state",
      "action",
      "timestamp",
      "frame_index",
      "episode_index",
      "index",
      "task_index",
  }

  task_counts = {0: 0, 1: 0, 2: 0}
  total_rows = 0
  checked_videos = 0

  for ep in episodes:
    idx = ep["episode_index"]
    length = ep["length"]
    pq_path = ds_dir / f"data/chunk-000/episode_{idx:06d}.parquet"
    top_mp4 = ds_dir / f"videos/chunk-000/observation.images.top_cam/episode_{idx:06d}.mp4"
    wrist_mp4 = ds_dir / f"videos/chunk-000/observation.images.wrist_cam/episode_{idx:06d}.mp4"
    assert pq_path.exists(), f"Missing {pq_path}"
    assert top_mp4.exists(), f"Missing {top_mp4}"
    assert wrist_mp4.exists(), f"Missing {wrist_mp4}"

    tbl = pq.read_table(pq_path)
    assert set(tbl.column_names) == expected_cols
    assert tbl.num_rows == length

    st = np.vstack(tbl["observation.state"].to_pylist()).astype(np.float32)
    ac = np.vstack(tbl["action"].to_pylist()).astype(np.float32)
    assert st.shape == (length, 6) and np.all(np.isfinite(st))
    assert ac.shape == (length, 6) and np.all(np.isfinite(ac))
    tids = set(tbl["task_index"].to_pylist())
    assert len(tids) == 1
    tid = next(iter(tids))
    task_counts[tid] += 1

    # Verify exact video stream metadata & frame count on every 20th episode + first/last 3
    stride = 5 if n_exp <= 150 else 20
    if idx < 3 or idx >= n_exp - 3 or idx % stride == 0:
      for vp in (top_mp4, wrist_mp4):
        w, h, nf, pfmt = _probe_video(vp)
        assert (w, h, nf, pfmt) == (512, 512, length, "yuv420p"), (
            f"Video mismatch {vp}: {(w, h, nf, pfmt)} vs expected {(512, 512, length, 'yuv420p')}"
        )
        checked_videos += 1

    total_rows += length

  assert total_rows == info["total_frames"]
  assert task_counts == {0: per_task, 1: per_task, 2: per_task}

  # Create a visual spot-check sheet of 6 random episodes (2 per task: start, mid, end)
  spot_eps = [12, 13, 14, n_exp - 15, n_exp - 14, n_exp - 13]
  thumb = 200
  sheet = Image.new("RGB", (thumb * 6, thumb * len(spot_eps)), (20, 20, 24))
  draw = ImageDraw.Draw(sheet)
  for r_i, ep_idx in enumerate(spot_eps):
    length = episodes[ep_idx]["length"]
    tid = ep_idx % 3
    top_mp4 = ds_dir / f"videos/chunk-000/observation.images.top_cam/episode_{ep_idx:06d}.mp4"
    wrist_mp4 = ds_dir / f"videos/chunk-000/observation.images.wrist_cam/episode_{ep_idx:06d}.mp4"
    f_idxs = [0, length // 2, length - 1]
    for c_i, fi in enumerate(f_idxs):
      t_im = _extract_frame(top_mp4, fi).resize((thumb, thumb), Image.BILINEAR)
      w_im = _extract_frame(wrist_mp4, fi).resize((thumb, thumb), Image.BILINEAR)
      sheet.paste(t_im, (c_i * 2 * thumb, r_i * thumb))
      sheet.paste(w_im, ((c_i * 2 + 1) * thumb, r_i * thumb))
    draw.text(
        (6, r_i * thumb + 4),
        f"ep={ep_idx:03d} T{tid+1} len={length}",
        fill=(255, 255, 0),
    )

  spot_png = ROOT / "audit_out" / f"dataset_{n_exp}_spotcheck.png"
  sheet.save(spot_png)

  # Total disk size
  total_bytes = sum(p.stat().st_size for p in ds_dir.rglob("*") if p.is_file())
  report = {
      "passed": True,
      "dataset_dir": str(ds_dir),
      "total_episodes": n_exp,
      "task_counts": task_counts,
      "total_frames": total_rows,
      "checked_video_streams": checked_videos,
      "total_size_mb": round(total_bytes / (1024 * 1024), 2),
      "state_min": [round(x, 3) for x in stats["observation.state"]["min"]],
      "state_max": [round(x, 3) for x in stats["observation.state"]["max"]],
      "spotcheck_png": str(spot_png),
  }
  print(json.dumps(report, indent=2))


if __name__ == "__main__":
  main()
