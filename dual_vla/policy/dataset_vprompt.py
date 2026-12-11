"""LeRobot v3.0 + Lossless Companion Mask Dataset with Online Mask Perturbation & MASK_HOLD_TTL.

Reads standard LeRobot v3.0 datasets produced by `convert_atomic_v30.py`:
- Videos (`observation.images.top_cam`, `observation.images.wrist_cam`): decoded via pure `av` (PyAV)
  with LRU container handle cache (fast in multi-worker DataLoader and immune to torchvision VideoReader removal).
- Tabular parquet (`observation.state` 8D, `action` 6D, `episode_index`, `frame_index`, `timestamp`).
- Lossless masks (`masks/manifest.json` + `masks/chunk-xxx/episode_xxxxxx.npz`): unpacked losslessly
  to `bool[256, 256]`, then augmented online before concatenating as channel 4 of `top_cam`:
  1. `MASK_HOLD_TTL` occlusion simulation (100% aligned with deployment):
     - When GT mask pixels < `min_valid_px` (60 px, full/severe jaw occlusion), with `p=0.70`
       replaces with the most recent valid mask within `ttl_frames=20` (1.0 s), and with `p=0.30`
       zeros out the mask.
     - On normal frames, with `p=0.06` simulates brief detector dropout (4% hold last valid, 2% zero).
  2. Geometric mask perturbations (bridging MuJoCo GT mask -> YOLOE SAVPE predicted mask):
     - Random morphological dilate/erode (1..4 px, p=0.55)
     - Random XY shift jitter (+/- 4..8 px, p=0.50)
     - Random partial cutout simulating gripper edge occlusion (p=0.30)
     - Random enclosing ellipse/convex hull degradation (p=0.20)
  3. Subtle RGB photometric jitter on channels 0..2 only (never touching channel 4 mask!).
"""

from __future__ import annotations

import json
import pathlib
from typing import Any

import av
import cv2
import numpy as np
import pyarrow.parquet as pq
import torch
from torch.utils.data import Dataset

IMAGENET_MEAN = np.array([0.485, 0.456, 0.406], dtype=np.float32).reshape(3, 1, 1)
IMAGENET_STD = np.array([0.229, 0.224, 0.225], dtype=np.float32).reshape(3, 1, 1)


def load_norm_stats(dataset_dir: pathlib.Path) -> dict[str, Any]:
  """Extracts 6D qpos & 6D action MEAN_STD stats from LeRobot v3.0 `meta/stats.json`."""
  stats = json.loads((dataset_dir / "meta" / "stats.json").read_text(encoding="utf-8"))
  s_mean = np.asarray(stats["observation.state"]["mean"], dtype=np.float32)[:6]
  s_std = np.maximum(np.asarray(stats["observation.state"]["std"], dtype=np.float32)[:6], 1e-4)
  a_mean = np.asarray(stats["action"]["mean"], dtype=np.float32)[:6]
  a_std = np.maximum(np.asarray(stats["action"]["std"], dtype=np.float32)[:6], 1e-4)
  return {
      "state_mean_6d": s_mean.tolist(),
      "state_std_6d": s_std.tolist(),
      "action_mean_6d": a_mean.tolist(),
      "action_std_6d": a_std.tolist(),
  }


def normalize_state_8d(state_8d: np.ndarray, norm_stats: dict[str, Any]) -> np.ndarray:
  """Normalizes first 6 joint dims with MEAN_STD while preserving 2D skill one-hot {0, 1}."""
  out = np.asarray(state_8d, dtype=np.float32).copy()
  s_mean = np.asarray(norm_stats["state_mean_6d"], dtype=np.float32)
  s_std = np.asarray(norm_stats["state_std_6d"], dtype=np.float32)
  out[..., :6] = (out[..., :6] - s_mean) / s_std
  return out


def normalize_action_6d(action_6d: np.ndarray, norm_stats: dict[str, Any]) -> np.ndarray:
  a_mean = np.asarray(norm_stats["action_mean_6d"], dtype=np.float32)
  a_std = np.asarray(norm_stats["action_std_6d"], dtype=np.float32)
  return (np.asarray(action_6d, dtype=np.float32) - a_mean) / a_std


def unnormalize_action_6d(action_norm: np.ndarray, norm_stats: dict[str, Any]) -> np.ndarray:
  a_mean = np.asarray(norm_stats["action_mean_6d"], dtype=np.float32)
  a_std = np.asarray(norm_stats["action_std_6d"], dtype=np.float32)
  return np.asarray(action_norm, dtype=np.float32) * a_std + a_mean


def preprocess_top_and_wrist(
    top_rgb: np.ndarray,
    wrist_rgb: np.ndarray,
    mask_bool: np.ndarray,
    img_size: int = 256,
) -> tuple[np.ndarray, np.ndarray]:
  """Deterministic inference/eval preprocessing matching RK3588 C++ RGA + CPU nearest mask pipeline.

  - RGB channels: resized with bilinear interpolation (RGA RGB888 equivalent) & ImageNet normalized.
  - Channel 4 Mask: resized strictly with NEAREST interpolation and kept in {0.0, 1.0}.
  """
  if top_rgb.shape[0] != img_size or top_rgb.shape[1] != img_size:
    top_rgb = cv2.resize(top_rgb, (img_size, img_size), interpolation=cv2.INTER_LINEAR)
  if wrist_rgb.shape[0] != img_size or wrist_rgb.shape[1] != img_size:
    wrist_rgb = cv2.resize(wrist_rgb, (img_size, img_size), interpolation=cv2.INTER_LINEAR)

  m_u8 = mask_bool.astype(np.uint8)
  if m_u8.shape[0] != img_size or m_u8.shape[1] != img_size:
    m_u8 = cv2.resize(m_u8, (img_size, img_size), interpolation=cv2.INTER_NEAREST)
  m_f32 = (m_u8 > 0).astype(np.float32)[None, :, :]  # [1, H, W] in {0.0, 1.0}

  top_f32 = (top_rgb.transpose(2, 0, 1).astype(np.float32) / 255.0 - IMAGENET_MEAN) / IMAGENET_STD
  wrist_f32 = (wrist_rgb.transpose(2, 0, 1).astype(np.float32) / 255.0 - IMAGENET_MEAN) / IMAGENET_STD
  top_4ch = np.concatenate([top_f32, m_f32], axis=0)  # [4, H, W]
  return top_4ch, wrist_f32


class _PyAVVideoReader:
  """Per-worker cached PyAV frame reader for LeRobot v3.0 concatenated MP4 files."""

  def __init__(self, max_open: int = 8) -> None:
    self._cache: dict[str, tuple[av.container.InputContainer, Any, float]] = {}
    self._order: list[str] = []
    self._max_open = max_open

  def _get(self, path_str: str):
    if path_str in self._cache:
      return self._cache[path_str]
    if len(self._order) >= self._max_open:
      old = self._order.pop(0)
      c_old, _, _ = self._cache.pop(old)
      try:
        c_old.close()
      except Exception:
        pass
    container = av.open(path_str)
    stream = container.streams.video[0]
    stream.thread_type = "NONE"
    stream.thread_count = 1
    tb = float(stream.time_base)
    self._cache[path_str] = (container, stream, tb)
    self._order.append(path_str)
    return container, stream, tb

  def read_frame_at(self, mp4_path: pathlib.Path, timestamp_s: float) -> np.ndarray:
    """Decodes the closest RGB24 uint8 frame at `timestamp_s` using PyAV keyframe seek."""
    container, stream, tb = self._get(str(mp4_path))
    target_pts = max(0, int(round(timestamp_s / tb)))
    container.seek(target_pts, stream=stream, backward=True, any_frame=False)
    best_frame = None
    best_diff = 1e9
    for frame in container.decode(stream):
      if frame.pts is None:
        continue
      ft = float(frame.pts) * tb
      diff = abs(ft - timestamp_s)
      if diff < best_diff:
        best_diff = diff
        best_frame = frame
      if ft >= timestamp_s - 1e-4:
        break
    if best_frame is None:
      container.seek(0, stream=stream)
      best_frame = next(container.decode(stream))
    return best_frame.to_ndarray(format="rgb24")


class DualVlaVPromptDataset(Dataset):
  """LeRobot v3.0 dataset with dynamic 4-channel Mask concatenation, augmentation & MASK_HOLD_TTL."""

  def __init__(
      self,
      dataset_dir: str | pathlib.Path,
      *,
      chunk_size: int = 40,
      img_size: int = 256,
      augment: bool = True,
      min_valid_mask_px: int = 60,
      mask_hold_ttl_frames: int = 20,
      contact_loss_weight: float = 1.0,
      override_norm_stats: dict[str, Any] | None = None,
  ) -> None:
    super().__init__()
    self.root = pathlib.Path(dataset_dir)
    self.chunk_size = int(chunk_size)
    self.img_size = int(img_size)
    self.augment = bool(augment)
    self.min_valid_mask_px = int(min_valid_mask_px)
    self.mask_hold_ttl_frames = int(mask_hold_ttl_frames)
    self.contact_loss_weight = float(contact_loss_weight)

    self.info = json.loads((self.root / "meta" / "info.json").read_text(encoding="utf-8"))
    self.fps = float(self.info["fps"])
    self.norm_stats = override_norm_stats if override_norm_stats is not None else load_norm_stats(self.root)
    self.mask_manifest = json.loads((self.root / "masks" / "manifest.json").read_text(encoding="utf-8"))

    # 1. Load all tabular parquet rows into contiguous float32 RAM arrays (2600 ep ~ 200k frames -> ~12 MB!)
    data_files = sorted((self.root / "data").glob("chunk-*/file-*.parquet"))
    if not data_files:
      data_files = sorted((self.root / "data").glob("chunk-*/episode_*.parquet"))
    if not data_files:
      raise FileNotFoundError(f"No parquet files found under {self.root / 'data'}")

    states_list, actions_list, ep_list, fr_list, ts_list = [], [], [], [], []
    for pf in data_files:
      t = pq.read_table(pf, columns=["observation.state", "action", "episode_index", "frame_index", "timestamp"])
      states_list.append(np.asarray(t["observation.state"].to_pylist(), dtype=np.float32))
      actions_list.append(np.asarray(t["action"].to_pylist(), dtype=np.float32))
      ep_list.append(t["episode_index"].to_numpy().astype(np.int64))
      fr_list.append(t["frame_index"].to_numpy().astype(np.int64))
      ts_list.append(t["timestamp"].to_numpy().astype(np.float32))

    self.states_8d = np.concatenate(states_list, axis=0)
    self.actions_6d = np.concatenate(actions_list, axis=0)
    self.episode_indices = np.concatenate(ep_list, axis=0)
    self.frame_indices = np.concatenate(fr_list, axis=0)
    self.timestamps = np.concatenate(ts_list, axis=0)
    self.num_frames = len(self.states_8d)

    # Build O(1) episode [start, end) global index spans
    self.ep_spans: dict[int, tuple[int, int]] = {}
    ep_starts = np.where(self.frame_indices == 0)[0]
    for i, s_idx in enumerate(ep_starts):
      ep_id = int(self.episode_indices[s_idx])
      e_idx = int(ep_starts[i + 1]) if (i + 1 < len(ep_starts)) else self.num_frames
      self.ep_spans[ep_id] = (int(s_idx), int(e_idx))

    # 2. Load v3.0 episode video offsets (supports both v3.0 concatenated MP4s and v2.1 per-episode MP4s)
    self.video_meta: dict[int, dict[str, tuple[pathlib.Path, float]]] = {}
    ep_pq_files = sorted((self.root / "meta" / "episodes").glob("chunk-*/file-*.parquet"))
    if ep_pq_files:
      for epf in ep_pq_files:
        et = pq.read_table(epf)
        rows = et.to_pylist()
        for r in rows:
          ep_id = int(r["episode_index"])
          vmap = {}
          for cam in ("observation.images.top_cam", "observation.images.wrist_cam"):
            ci = int(r[f"videos/{cam}/chunk_index"])
            fi = int(r[f"videos/{cam}/file_index"])
            t_from = float(r[f"videos/{cam}/from_timestamp"])
            mp4 = self.root / f"videos/{cam}/chunk-{ci:03d}/file-{fi:03d}.mp4"
            vmap[cam] = (mp4, t_from)
          self.video_meta[ep_id] = vmap
    else:
      # Fallback for v2.1 layout
      chunks_size = int(self.info.get("chunks_size", 1000))
      for ep_id in self.ep_spans:
        ci = ep_id // chunks_size
        self.video_meta[ep_id] = {
            cam: (self.root / f"videos/chunk-{ci:03d}/{cam}/episode_{ep_id:06d}.mp4", 0.0)
            for cam in ("observation.images.top_cam", "observation.images.wrist_cam")
        }

    # 3. Map episode_index -> mask_relpath
    self.mask_paths: dict[int, pathlib.Path] = {
        int(row["episode_index"]): self.root / row["mask_relpath"]
        for row in self.mask_manifest["episodes"]
    }

    # Lazy per-worker caches (created after DataLoader fork/spawn)
    self._vreader: _PyAVVideoReader | None = None
    self._mask_cache: dict[int, tuple[np.ndarray, tuple[int, int, int], np.ndarray, np.ndarray]] = {}
    self._mask_cache_order: list[int] = []

  def __len__(self) -> int:
    return self.num_frames

  def _load_episode_masks(self, ep_id: int) -> tuple[np.ndarray, tuple[int, int, int], np.ndarray, np.ndarray]:
    """Caches packed episode masks, `last_valid_idx`, and `ee_z_hist` for contact-zone loss weighting."""
    if ep_id in self._mask_cache:
      return self._mask_cache[ep_id]
    if len(self._mask_cache_order) >= 64:
      old = self._mask_cache_order.pop(0)
      self._mask_cache.pop(old, None)

    npz = np.load(self.mask_paths[ep_id])
    packed = npz["packed"]
    shape = tuple(int(v) for v in npz["shape"])  # (T, H, W)
    ee_z_hist = npz["ee_z_hist"].astype(np.float32) if "ee_z_hist" in npz.files else np.full(shape[0], 0.10, dtype=np.float32)
    # Fast pixel count per frame via popcount lookup table on packed bytes
    popcnt = np.unpackbits(packed, axis=1).sum(axis=1)
    t_len = shape[0]
    last_valid = np.full(t_len, -1, dtype=np.int32)
    cur_valid = -1
    for t in range(t_len):
      if int(popcnt[t]) >= self.min_valid_mask_px:
        cur_valid = t
      elif cur_valid >= 0 and (t - cur_valid) <= self.mask_hold_ttl_frames:
        last_valid[t] = cur_valid
      else:
        last_valid[t] = -1
      if int(popcnt[t]) >= self.min_valid_mask_px:
        last_valid[t] = t

    entry = (packed, shape, last_valid, ee_z_hist)
    self._mask_cache[ep_id] = entry
    self._mask_cache_order.append(ep_id)
    return entry

  def _get_unpacked_mask(self, packed: np.ndarray, shape: tuple[int, int, int], fr_idx: int) -> np.ndarray:
    _, mh, mw = shape
    return np.unpackbits(packed[fr_idx]).reshape(mh, mw).astype(np.uint8)

  def _augment_mask(
      self,
      packed: np.ndarray,
      shape: tuple[int, int, int],
      last_valid: np.ndarray,
      fr_idx: int,
      rng: np.random.Generator,
  ) -> np.ndarray:
    """Applies MASK_HOLD_TTL occlusion simulation + geometric perturbations (bridges GT -> YOLOE SAVPE)."""
    _, mh, mw = shape
    m = self._get_unpacked_mask(packed, shape, fr_idx)
    px = int(m.sum())

    if not self.augment:
      return m > 0

    # 1. MASK_HOLD_TTL occlusion / brief-dropout simulation (100% aligned with real-time deployment)
    if px < self.min_valid_mask_px:
      # Severe/complete jaw occlusion: 70% hold last valid mask (within TTL), 30% empty mask
      lv = int(last_valid[fr_idx])
      if lv >= 0 and lv != fr_idx and rng.random() < 0.70:
        m = self._get_unpacked_mask(packed, shape, lv)
      else:
        return np.zeros((mh, mw), dtype=bool)
    else:
      # On normal visible frames, occasionally simulate short YOLOE dropout
      r_drop = rng.random()
      if r_drop < 0.02:
        return np.zeros((mh, mw), dtype=bool)
      elif r_drop < 0.06 and fr_idx > 0:
        prev_t = max(0, fr_idx - int(rng.integers(1, min(11, fr_idx + 1))))
        if int(last_valid[prev_t]) >= 0:
          m = self._get_unpacked_mask(packed, shape, int(last_valid[prev_t]))

    if int(m.sum()) == 0:
      return m > 0

    # 2. Random morphological dilate / erode (1..4 px)
    if rng.random() < 0.55:
      rad = int(rng.integers(1, 5))
      k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * rad + 1, 2 * rad + 1))
      if rng.random() < 0.55:
        m = cv2.dilate(m, k, iterations=1)
      else:
        m_er = cv2.erode(m, k, iterations=1)
        if int(m_er.sum()) >= 12:
          m = m_er

    # 3. Random enclosing ellipse / convex hull contour simplification (p=0.20)
    if rng.random() < 0.20:
      ys, xs = np.where(m > 0)
      if len(xs) >= 8:
        pts = np.stack([xs, ys], axis=1).astype(np.int32)
        if rng.random() < 0.5:
          hull = cv2.convexHull(pts)
          m_new = np.zeros_like(m)
          cv2.fillConvexPoly(m_new, hull, 1)
          m = m_new
        else:
          cx, cy = float(xs.mean()), float(ys.mean())
          rx = max(3, int(round(0.5 * (xs.max() - xs.min()) * rng.uniform(0.92, 1.08))))
          ry = max(3, int(round(0.5 * (ys.max() - ys.min()) * rng.uniform(0.92, 1.08))))
          m_new = np.zeros_like(m)
          cv2.ellipse(m_new, (int(round(cx)), int(round(cy))), (rx, ry), 0.0, 0.0, 360.0, 1, -1)
          m = m_new

    # 4. Random XY translation jitter (+/- 4..8 px, p=0.50)
    if rng.random() < 0.50:
      dx = int(rng.integers(-7, 8))
      dy = int(rng.integers(-7, 8))
      mat = np.float32([[1.0, 0.0, dx], [0.0, 1.0, dy]])
      m = cv2.warpAffine(m, mat, (mw, mh), flags=cv2.INTER_NEAREST, borderValue=0)

    # 5. Random partial cutout simulating gripper-edge occlusion (p=0.30)
    if rng.random() < 0.30:
      ys, xs = np.where(m > 0)
      if len(xs) >= 24:
        x0, x1 = int(xs.min()), int(xs.max())
        y0, y1 = int(ys.min()), int(ys.max())
        bw, bh = max(4, x1 - x0), max(4, y1 - y0)
        cw = max(2, int(bw * rng.uniform(0.20, 0.45)))
        ch = max(2, int(bh * rng.uniform(0.20, 0.45)))
        cx0 = int(rng.integers(x0, max(x0 + 1, x1 - cw + 1)))
        cy0 = int(rng.integers(y0, max(y0 + 1, y1 - ch + 1)))
        m_cut = m.copy()
        m_cut[cy0 : cy0 + ch, cx0 : cx0 + cw] = 0
        if int(m_cut.sum()) >= 16:
          m = m_cut

    return m > 0

  def _augment_rgb(self, rgb: np.ndarray, rng: np.random.Generator) -> np.ndarray:
    """Mild photometric jitter on 3-ch RGB only (leaves Mask channel completely clean)."""
    if not self.augment:
      return rgb
    out = rgb.astype(np.float32)
    if rng.random() < 0.60:
      alpha = float(rng.uniform(0.88, 1.12))  # contrast
      beta = float(rng.uniform(-12.0, 12.0))  # brightness
      out = out * alpha + beta
    if rng.random() < 0.35:
      # Slight per-channel color balance jitter
      gains = rng.uniform(0.95, 1.05, size=(1, 1, 3)).astype(np.float32)
      out = out * gains
    return np.clip(out, 0.0, 255.0).astype(np.uint8)

  def __getitem__(self, idx: int) -> dict[str, torch.Tensor]:
    if self._vreader is None:
      cv2.setNumThreads(0)
      self._vreader = _PyAVVideoReader(max_open=8)

    ep_id = int(self.episode_indices[idx])
    fr_idx = int(self.frame_indices[idx])
    ep_start, ep_end = self.ep_spans[ep_id]
    local_ts = float(fr_idx) / self.fps

    # Decode dual RGB frames via PyAV
    top_mp4, top_off = self.video_meta[ep_id]["observation.images.top_cam"]
    wrist_mp4, wrist_off = self.video_meta[ep_id]["observation.images.wrist_cam"]
    top_rgb = self._vreader.read_frame_at(top_mp4, top_off + local_ts)
    wrist_rgb = self._vreader.read_frame_at(wrist_mp4, wrist_off + local_ts)

    # Load lossless binary mask + apply online augmentation & MASK_HOLD_TTL simulation
    rng = np.random.default_rng()
    packed, m_shape, last_valid, ee_z_hist = self._load_episode_masks(ep_id)
    mask_bool = self._augment_mask(packed, m_shape, last_valid, fr_idx, rng)

    top_rgb = self._augment_rgb(top_rgb, rng)
    wrist_rgb = self._augment_rgb(wrist_rgb, rng)
    top_4ch, wrist_3ch = preprocess_top_and_wrist(top_rgb, wrist_rgb, mask_bool, img_size=self.img_size)

    # Normalized 8D state (6D joint MEAN_STD + 2D skill one-hot)
    state_norm = normalize_state_8d(self.states_8d[idx], self.norm_stats)

    # Build action chunk [chunk_size, 6] + action_is_pad [chunk_size] + per-step contact weights
    remain = ep_end - idx
    take = min(self.chunk_size, remain)
    act_raw = np.empty((self.chunk_size, 6), dtype=np.float32)
    act_raw[:take] = self.actions_6d[idx : idx + take]
    is_pad = np.zeros(self.chunk_size, dtype=bool)
    if take < self.chunk_size:
      act_raw[take:] = self.actions_6d[ep_end - 1]
      is_pad[take:] = True
    act_norm = normalize_action_6d(act_raw, self.norm_stats)

    step_w = np.where(is_pad, 0.25, 1.0).astype(np.float32)
    if self.contact_loss_weight > 1.0:
      is_pick = float(self.states_8d[idx, 6]) > 0.5
      ep_min_z = float(ee_z_hist.min()) if len(ee_z_hist) > 0 else 0.02
      for k in range(take):
        f_k = min(fr_idx + k, len(ee_z_hist) - 1)
        z_k = float(ee_z_hist[f_k])
        g_k = float(act_raw[k, 5])
        g_prev = float(act_raw[max(0, k - 2), 5])
        grip_moving = abs(g_k - g_prev) > 0.04
        if is_pick:
          # Critical descent/contact/close/dwell zone (covers tabletop z<0.055 AND box-top near ep_min_z!)
          if z_k < 0.055 or z_k <= (ep_min_z + 0.028) or grip_moving or (g_k < 0.55 and z_k <= ep_min_z + 0.045):
            step_w[k] = self.contact_loss_weight
        else:
          # Place touch-down & release zone gets gentle 2x emphasis
          if z_k <= (ep_min_z + 0.018) or grip_moving:
            step_w[k] = min(2.0, self.contact_loss_weight)

    return {
        "top_4ch": torch.from_numpy(top_4ch),          # [4, 256, 256] float32
        "wrist_3ch": torch.from_numpy(wrist_3ch),      # [3, 256, 256] float32
        "state_8d": torch.from_numpy(state_norm),      # [8] float32
        "actions": torch.from_numpy(act_norm),         # [chunk_size, 6] float32
        "action_is_pad": torch.from_numpy(is_pad),     # [chunk_size] bool
        "action_weights": torch.from_numpy(step_w),    # [chunk_size] float32
    }
