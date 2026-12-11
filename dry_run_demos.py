"""Run 1 collision-free dry-run trajectory per instruction and export 20 FPS MP4 videos + keyframe sheets."""

from __future__ import annotations

import json
import pathlib
import shutil
import subprocess
import sys

import mujoco
import numpy as np
from PIL import Image, ImageDraw

ROOT = pathlib.Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))

import planner_so101 as pl
import scene_builder as sb


def write_side_by_side_mp4(
    top_frames: list[np.ndarray],
    wrist_frames: list[np.ndarray],
    out_mp4: pathlib.Path,
    fps: int = 20,
) -> None:
  """Pipes side-by-side 1024x512 RGB frames into ffmpeg (H.264, yuv420p)."""
  ffmpeg = shutil.which("ffmpeg")
  if not ffmpeg:
    raise RuntimeError("ffmpeg not found on PATH")
  h, w, _ = top_frames[0].shape
  out_w, out_h = w * 2, h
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
      f"{out_w}x{out_h}",
      "-r",
      str(fps),
      "-i",
      "-",
      "-an",
      "-vcodec",
      "libx264",
      "-pix_fmt",
      "yuv420p",
      "-crf",
      "20",
      str(out_mp4),
  ]
  proc = subprocess.Popen(
      cmd, stdin=subprocess.PIPE, stdout=subprocess.DEVNULL, stderr=subprocess.PIPE
  )
  assert proc.stdin is not None
  for tf, wf in zip(top_frames, wrist_frames):
    combined = np.concatenate([tf, wf], axis=1)
    proc.stdin.write(combined.tobytes())
  proc.stdin.close()
  _, err = proc.communicate()
  if proc.returncode != 0:
    raise RuntimeError(f"ffmpeg failed: {err.decode(errors='ignore')}")


def save_keyframe_sheet(
    top_frames: list[np.ndarray],
    wrist_frames: list[np.ndarray],
    out_png: pathlib.Path,
    title: str,
) -> None:
  """Saves a 2x6 contact sheet (top row: top_cam, bottom row: wrist_cam)."""
  n = len(top_frames)
  idxs = [int(round(i * (n - 1) / 5)) for i in range(6)]
  thumb = 256
  sheet = Image.new("RGB", (thumb * 6, thumb * 2 + 28), (24, 24, 28))
  draw = ImageDraw.Draw(sheet)
  draw.text((8, 6), title, fill=(240, 240, 240))
  for col, idx in enumerate(idxs):
    t_img = Image.fromarray(top_frames[idx]).resize((thumb, thumb), Image.BILINEAR)
    w_img = Image.fromarray(wrist_frames[idx]).resize((thumb, thumb), Image.BILINEAR)
    sheet.paste(t_img, (col * thumb, 28))
    sheet.paste(w_img, (col * thumb, 28 + thumb))
    draw.text((col * thumb + 6, 32), f"step {idx}", fill=(255, 255, 0))
  sheet.save(out_png)


def main() -> None:
  out_dir = ROOT / "audit_out" / "dry_run_videos"
  out_dir.mkdir(parents=True, exist_ok=True)

  spec = sb.build_scene_spec(seed=0)
  model = spec.compile()
  data = mujoco.MjData(model)
  renderer = mujoco.Renderer(model, height=sb.CAMERA_HEIGHT, width=sb.CAMERA_WIDTH)

  seeds = [101, 202, 303]
  results = []

  for idx, (task_text, seed) in enumerate(zip(sb.TASKS, seeds), start=1):
    sb.reset_scene(model, data, seed=seed, settle_steps=80)
    q_traj, pinfo = pl.plan_pick_and_place_trajectory(model, data, task_text)
    r = pl.execute_and_verify_rollout(
        model, data, task_text, q_traj, renderer=renderer, record_frames=True
    )
    mp4_path = out_dir / f"task{idx}_{pinfo['cube']}_to_{pinfo['target']}.mp4"
    png_path = out_dir / f"task{idx}_{pinfo['cube']}_to_{pinfo['target']}_keyframes.png"
    write_side_by_side_mp4(r["top_frames"], r["wrist_frames"], mp4_path, fps=sb.CONTROL_HZ)
    save_keyframe_sheet(
        r["top_frames"],
        r["wrist_frames"],
        png_path,
        title=f"Task {idx}: {task_text}  |  success={r['success']}  |  steps={pinfo['num_steps_20hz']}",
    )
    entry = {
        "task_id": idx,
        "task": task_text,
        "seed": seed,
        **pinfo,
        "success": r["success"],
        "task_goal_met": r["task_goal_met"],
        "final_cube_pos": r["final_cube_pos"],
        "final_cube_vel_m_s": r["final_cube_vel_m_s"],
        "max_other_cube_disp_mm": r["max_other_cube_disp_mm"],
        "video_mp4": str(mp4_path),
        "keyframes_png": str(png_path),
    }
    results.append(entry)
    print(json.dumps(entry, indent=2, ensure_ascii=False))

  renderer.close()
  summary_path = out_dir / "dry_run_summary.json"
  summary_path.write_text(json.dumps(results, indent=2, ensure_ascii=False), encoding="utf-8")

  # Also run a fast 30-episode headless stress test (10 seeds x 3 tasks) to measure planner success rate!
  stress_stats = {}
  for task_text in sb.TASKS:
    ok_cnt = 0
    fail_reasons = []
    for s in range(1000, 1010):
      sb.reset_scene(model, data, seed=s, settle_steps=50)
      try:
        qt, _ = pl.plan_pick_and_place_trajectory(model, data, task_text)
        rr = pl.execute_and_verify_rollout(model, data, task_text, qt, record_frames=False)
        if rr["success"]:
          ok_cnt += 1
        else:
          fail_reasons.append(f"seed={s}:goal={rr['task_goal_met']},pos={rr['final_cube_pos']},other={rr['max_other_cube_disp_mm']}mm")
      except Exception as exc:
        fail_reasons.append(f"seed={s}:exc={exc}")
    stress_stats[task_text] = {"pass": ok_cnt, "total": 10, "fails": fail_reasons}

  print("\n=== 30-Episode Headless Planner Stress Test (10 per task) ===")
  print(json.dumps(stress_stats, indent=2, ensure_ascii=False))


if __name__ == "__main__":
  main()
