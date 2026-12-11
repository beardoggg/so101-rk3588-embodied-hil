"""Convert DualVLA-Edge atomic v2.1 dataset -> standard LeRobot v3.0 + verify PyAV & lossless Masks.

Run inside WSL `conda:lerobot_export` (`lerobot==0.4.4`):
  ~/anaconda3/envs/lerobot_export/bin/python \
    /mnt/c/Users/kenny/Desktop/work/gemini_202612/so101_vla_hil/dual_vla/convert_atomic_v30.py \
    --src_v21 <path_v21> --dst_v30 <path_v30>
"""

from __future__ import annotations

import argparse
import json
import pathlib
import shutil
import numpy as np

from lerobot.datasets.lerobot_dataset import LeRobotDataset
from lerobot.datasets.v30 import convert_dataset_v21_to_v30 as conv


def main() -> None:
  parser = argparse.ArgumentParser()
  parser.add_argument("--src_v21", type=str, required=True)
  parser.add_argument("--dst_v30", type=str, required=True)
  parser.add_argument("--repo_id", type=str, default="local/dual_vla_atomic")
  args = parser.parse_args()

  src = pathlib.Path(args.src_v21)
  dst = pathlib.Path(args.dst_v30)
  if dst.exists():
    shutil.rmtree(dst)
  dst.mkdir(parents=True, exist_ok=True)

  # Convert cleanly from v2.1 (src) -> v3.0 (dst) using official LeRobot 0.4.4 converter
  d_mb = conv.DEFAULT_DATA_FILE_SIZE_IN_MB
  v_mb = conv.DEFAULT_VIDEO_FILE_SIZE_IN_MB
  conv.convert_info(src, dst, data_file_size_in_mb=d_mb, video_file_size_in_mb=v_mb)
  conv.convert_tasks(src, dst)
  ep_meta = conv.convert_data(src, dst, data_file_size_in_mb=d_mb)
  ep_vid_meta = conv.convert_videos(src, dst, video_file_size_in_mb=v_mb)
  conv.convert_episodes_metadata(src, dst, ep_meta, ep_vid_meta)

  # Copy companion lossless masks/ directory into v3.0 dataset root
  shutil.copytree(src / "masks", dst / "masks")

  # Verify strict LeRobot v3.0 PyAV loading + 8D state + 6D action + exact Mask alignment
  ds = LeRobotDataset(repo_id=args.repo_id, root=str(dst), video_backend="pyav")
  manifest = json.loads((dst / "masks" / "manifest.json").read_text(encoding="utf-8"))
  assert ds.num_episodes == manifest["total_episodes"]
  assert ds.num_frames == manifest["total_frames"]

  # Spot-check 10 frames across episodes
  check_indices = np.linspace(0, len(ds) - 1, min(10, len(ds)), dtype=int)
  for idx in check_indices:
    item = ds[int(idx)]
    top = item["observation.images.top_cam"]
    wrist = item["observation.images.wrist_cam"]
    state = item["observation.state"]
    action = item["action"]
    ep_i = int(item["episode_index"].item())
    fr_i = int(item["frame_index"].item())
    assert tuple(top.shape) == (3, 512, 512), f"Bad top shape {top.shape}"
    assert tuple(wrist.shape) == (3, 512, 512), f"Bad wrist shape {wrist.shape}"
    assert tuple(state.shape) == (8,), f"Bad state shape {state.shape}"
    assert tuple(action.shape) == (6,), f"Bad action shape {action.shape}"
    # Check skill one-hot validity
    s_oh = state[6:8].numpy()
    assert abs(float(s_oh.sum()) - 1.0) < 1e-5, f"Invalid skill onehot: {s_oh}"

    # Verify lossless mask unpacking & frame alignment
    ep_meta = manifest["episodes"][ep_i]
    npz = np.load(dst / ep_meta["mask_relpath"])
    t_len, mh, mw = [int(v) for v in npz["shape"]]
    assert t_len == ep_meta["length"] and 0 <= fr_i < t_len
    mask_2d = np.unpackbits(npz["packed"][fr_i]).reshape(mh, mw).astype(bool)
    assert mask_2d.shape == (manifest["mask_size"], manifest["mask_size"])

  report = {
      "ok": True,
      "dst_v30": str(dst),
      "codebase_version": ds.meta.info.get("codebase_version"),
      "num_episodes": int(ds.num_episodes),
      "num_frames": int(ds.num_frames),
      "fps": int(ds.fps),
      "state_shape": [8],
      "action_shape": [6],
      "mask_size": int(manifest["mask_size"]),
      "spot_checked_frames": len(check_indices),
  }
  print("=== LEROBOT V3.0 + MASK VERIFY PASS ===")
  print(json.dumps(report, indent=2))


if __name__ == "__main__":
  main()
