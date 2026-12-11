"""Render 20-episode visual audit video & keyframe montage directly from persisted dataset files.

Reads back saved `top_cam` MP4, `wrist_cam` MP4, Parquet (`observation.state` 8D), and
lossless `masks/chunk-xxx/episode_xxxxxx.npz` to simultaneously verify disk round-trip integrity.

Video layout (1024 x 560 @ 20 Hz):
- Top 48 px HUD bar: Ep#, SKILL (PICK/PLACE), Target, Held Cube, Start Mode, NonEmpty, Step, z_ee, q_grip
- Left 512x512: `top_cam` with semi-transparent target Mask overlay + crisp bright contour + centroid cross
- Right 512x512: `wrist_cam`
"""

from __future__ import annotations

import argparse
import json
import pathlib
import shutil
import subprocess

import numpy as np
import pyarrow.parquet as pq
from PIL import Image, ImageDraw, ImageFont

DUAL_DIR = pathlib.Path(__file__).resolve().parent


def _decode_mp4_rgb(mp4_path: pathlib.Path, width: int = 512, height: int = 512) -> list[np.ndarray]:
  ffmpeg = shutil.which("ffmpeg")
  if not ffmpeg:
    raise RuntimeError("ffmpeg not found on PATH")
  cmd = [
      ffmpeg, "-v", "error", "-i", str(mp4_path),
      "-f", "rawvideo", "-pix_fmt", "rgb24", "-",
  ]
  proc = subprocess.run(cmd, capture_output=True, check=True)
  raw = np.frombuffer(proc.stdout, dtype=np.uint8)
  frame_bytes = width * height * 3
  n = len(raw) // frame_bytes
  return [raw[i * frame_bytes : (i + 1) * frame_bytes].reshape(height, width, 3).copy() for i in range(n)]


def _overlay_mask_on_rgb(rgb: np.ndarray, mask_256: np.ndarray, skill_op: str) -> np.ndarray:
  """Overlays upsampled nearest-neighbor mask tint + 2px contour + centroid crosshair onto 512x512 RGB."""
  h, w = rgb.shape[:2]
  m_up = np.asarray(
      Image.fromarray(mask_256.astype(np.uint8) * 255, mode="L").resize(
          (w, h), resample=Image.Resampling.NEAREST
      )
  ) > 127

  out = rgb.copy()
  if not m_up.any():
    return out

  # Bright emerald green for PICK, electric cyan for PLACE
  tint = np.array([40, 235, 110], dtype=np.float32) if skill_op == "pick" else np.array([30, 210, 255], dtype=np.float32)
  out[m_up] = (0.62 * out[m_up].astype(np.float32) + 0.38 * tint).astype(np.uint8)

  # Morphological boundary via 2px erosion (pure numpy, zero cv2 dependency)
  p = np.pad(m_up, 2, mode="constant", constant_values=False)
  eroded = (
      p[2:-2, 2:-2]
      & p[0:-4, 2:-2] & p[4:, 2:-2]
      & p[2:-2, 0:-4] & p[2:-2, 4:]
      & p[1:-3, 1:-3] & p[3:-1, 3:-1]
  )
  contour = m_up & (~eroded)
  out[contour] = np.array([255, 255, 255], dtype=np.uint8)

  # Centroid crosshair
  ys, xs = np.where(m_up)
  cy, cx = int(round(float(ys.mean()))), int(round(float(xs.mean())))
  y0, y1 = max(0, cy - 7), min(h, cy + 8)
  x0, x1 = max(0, cx - 7), min(w, cx + 8)
  out[max(0, cy - 1) : min(h, cy + 2), x0:x1] = [255, 45, 45]
  out[y0:y1, max(0, cx - 1) : min(w, cx + 2)] = [255, 45, 45]
  return out


def main() -> None:
  parser = argparse.ArgumentParser()
  parser.add_argument(
      "--dataset_dir",
      type=str,
      default=str(DUAL_DIR / "datasets" / "dual_vla_audit_20ep_v21"),
  )
  parser.add_argument(
      "--out_mp4",
      type=str,
      default=str(DUAL_DIR / "audit_out" / "m1_audit_20ep" / "audit_20ep.mp4"),
  )
  parser.add_argument(
      "--out_keyframes",
      type=str,
      default=str(DUAL_DIR / "audit_out" / "m1_audit_20ep" / "audit_20ep_keyframes.png"),
  )
  args = parser.parse_args()

  ds_dir = pathlib.Path(args.dataset_dir)
  manifest = json.loads((ds_dir / "masks" / "manifest.json").read_text(encoding="utf-8"))
  episodes = manifest["episodes"]
  chunks_size = int(manifest.get("chunks_size", 1000))

  out_mp4 = pathlib.Path(args.out_mp4)
  out_mp4.parent.mkdir(parents=True, exist_ok=True)

  ffmpeg = shutil.which("ffmpeg")
  if not ffmpeg:
    raise RuntimeError("ffmpeg not found")

  vid_w, vid_h = 1024, 560
  enc = subprocess.Popen(
      [
          ffmpeg, "-y", "-v", "error",
          "-f", "rawvideo", "-vcodec", "rawvideo", "-pix_fmt", "rgb24",
          "-s", f"{vid_w}x{vid_h}", "-r", "20", "-i", "-",
          "-an", "-vcodec", "libx264", "-preset", "fast", "-pix_fmt", "yuv420p", "-crf", "20",
          str(out_mp4),
      ],
      stdin=subprocess.PIPE,
      stdout=subprocess.DEVNULL,
      stderr=subprocess.DEVNULL,
  )
  assert enc.stdin is not None

  try:
    font = ImageFont.truetype("C:/Windows/Fonts/consola.ttf", 16)
    font_sm = ImageFont.truetype("C:/Windows/Fonts/consola.ttf", 13)
  except Exception:
    font = ImageFont.load_default()
    font_sm = font

  keyframe_tiles: list[np.ndarray] = []
  total_vid_frames = 0

  for ep in episodes:
    ep_idx = int(ep["episode_index"])
    chunk_idx = ep_idx // chunks_size
    top_mp4 = ds_dir / f"videos/chunk-{chunk_idx:03d}/observation.images.top_cam/episode_{ep_idx:06d}.mp4"
    wrist_mp4 = ds_dir / f"videos/chunk-{chunk_idx:03d}/observation.images.wrist_cam/episode_{ep_idx:06d}.mp4"
    pq_path = ds_dir / f"data/chunk-{chunk_idx:03d}/episode_{ep_idx:06d}.parquet"
    mask_npz = ds_dir / ep["mask_relpath"]

    top_frames = _decode_mp4_rgb(top_mp4)
    wrist_frames = _decode_mp4_rgb(wrist_mp4)
    tbl = pq.read_table(pq_path)
    states = np.asarray(tbl["observation.state"].to_pylist(), dtype=np.float32)  # [T, 8]
    npz = np.load(mask_npz)
    t_len, mh, mw = [int(v) for v in npz["shape"]]
    packed = npz["packed"]
    ee_z_hist = npz["ee_z_hist"]

    n = min(len(top_frames), len(wrist_frames), len(states), t_len)
    op = ep["skill_op"]
    op_upper = op.upper()
    tgt_lbl = ep["target_label"]
    held = ep["held_cube"].replace("_cube", "")
    st_mode = ep["start_mode"]
    ne_cnt = ep["num_nonempty"]

    mid_idx = n // 2
    for t in range(n):
      mask_2d = np.unpackbits(packed[t]).reshape(mh, mw).astype(bool)
      top_ov = _overlay_mask_on_rgb(top_frames[t], mask_2d, op)
      wrist_im = wrist_frames[t]

      canvas = Image.new("RGB", (vid_w, vid_h), (18, 22, 28))
      canvas.paste(Image.fromarray(top_ov), (0, 48))
      canvas.paste(Image.fromarray(wrist_im), (512, 48))
      draw = ImageDraw.Draw(canvas)

      q_grip = float(states[t, 5])
      is_pick, is_place = int(round(float(states[t, 6]))), int(round(float(states[t, 7])))
      z_mm = float(ee_z_hist[t]) * 1000.0
      badge_col = (35, 165, 85) if op == "pick" else (25, 145, 210)
      draw.rectangle([8, 8, 92, 40], fill=badge_col)
      draw.text((16, 15), f"{op_upper:5s}", fill=(255, 255, 255), font=font)

      line1 = (
          f"EP {ep_idx:02d}/19 | skill_id=[{is_pick},{is_place}] | target={tgt_lbl:13s} | "
          f"cube={held:6s} | start={st_mode:15s} | non_empty={ne_cnt}"
      )
      line2 = (
          f"step={t:03d}/{n:03d} | z_ee={z_mm:5.1f} mm | q_grip={q_grip:.3f} rad | "
          f"mask_px={int(mask_2d.sum()):4d} | max_other_disp={ep['max_other_cube_disp_mm']:.1f} mm"
      )
      draw.text((104, 6), line1, fill=(240, 244, 248), font=font_sm)
      draw.text((104, 26), line2, fill=(180, 215, 245), font=font_sm)
      draw.line([(512, 48), (512, vid_h)], fill=(60, 70, 85), width=2)

      frame_np = np.asarray(canvas, dtype=np.uint8)
      enc.stdin.write(frame_np.tobytes())
      total_vid_frames += 1

      if t == mid_idx:
        # Save compact tile for 4x5 visual inspection sheet
        tile = Image.fromarray(top_ov).resize((256, 256), Image.Resampling.BILINEAR)
        td = ImageDraw.Draw(tile)
        td.rectangle([0, 0, 256, 20], fill=(18, 22, 28))
        td.text((4, 3), f"#{ep_idx:02d} {op_upper} {tgt_lbl[:12]} ne={ne_cnt}", fill=(255, 255, 255), font=font_sm)
        keyframe_tiles.append(np.asarray(tile, dtype=np.uint8))

  enc.stdin.close()
  ret = enc.wait()
  if ret != 0:
    raise RuntimeError(f"Audit ffmpeg failed with returncode={ret}")

  # Assemble 4 rows x 5 cols keyframe sheet (1280 x 1024)
  if len(keyframe_tiles) >= 20:
    rows = [np.concatenate(keyframe_tiles[r * 5 : (r + 1) * 5], axis=1) for r in range(4)]
    sheet = np.concatenate(rows, axis=0)
    kf_path = pathlib.Path(args.out_keyframes)
    kf_path.parent.mkdir(parents=True, exist_ok=True)
    Image.fromarray(sheet).save(kf_path)

  print(
      f"[audit-video] Rendered {out_mp4} ({total_vid_frames} frames @ 20Hz = "
      f"{total_vid_frames/20.0:.1f}s, {out_mp4.stat().st_size/1048576.0:.2f} MB)"
  )


if __name__ == "__main__":
  main()
