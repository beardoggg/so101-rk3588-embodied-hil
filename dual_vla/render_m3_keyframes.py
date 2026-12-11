"""Extracts an 8-panel keyframe montage from an audit MP4 for instant visual review."""

from __future__ import annotations

import argparse
import pathlib
import subprocess
import tempfile

import numpy as np
from PIL import Image


def main() -> None:
  ap = argparse.ArgumentParser()
  ap.add_argument("--mp4", type=pathlib.Path, required=True)
  ap.add_argument("--out_png", type=pathlib.Path, required=True)
  ap.add_argument("--n_frames", type=int, default=8)
  args = ap.parse_args()

  # Probe duration via ffprobe
  dur_str = subprocess.check_output(
      [
          "ffprobe", "-v", "error", "-show_entries", "format=duration",
          "-of", "default=noprint_wrappers=1:nokey=1", str(args.mp4),
      ],
      text=True,
  ).strip()
  dur = max(float(dur_str), 1.0)
  ts_list = np.linspace(0.06 * dur, 0.94 * dur, args.n_frames)

  panels: list[Image.Image] = []
  with tempfile.TemporaryDirectory() as td:
    for i, ts in enumerate(ts_list):
      p = pathlib.Path(td) / f"f_{i:02d}.png"
      subprocess.run(
          [
              "ffmpeg", "-y", "-v", "error",
              "-ss", f"{ts:.2f}", "-i", str(args.mp4),
              "-frames:v", "1", str(p),
          ],
          check=True,
          stdout=subprocess.DEVNULL,
          stderr=subprocess.DEVNULL,
      )
      im = Image.open(p).convert("RGB").resize((512, 282), resample=Image.Resampling.BILINEAR)
      panels.append(im)

  cols = 2
  rows = (len(panels) + cols - 1) // cols
  grid = Image.new("RGB", (cols * 512, rows * 282), (16, 18, 22))
  for idx, im in enumerate(panels):
    r, c = divmod(idx, cols)
    grid.paste(im, (c * 512, r * 282))
  args.out_png.parent.mkdir(parents=True, exist_ok=True)
  grid.save(args.out_png)
  print(f"[OK] Saved {len(panels)}-panel keyframe sheet: {args.out_png} (video dur={dur:.1f}s)")


if __name__ == "__main__":
  main()
