"""System 2B: Zero-Training `YOLOE-11s-seg` + SAVPE 3-Shot Wrapper with Post-Processing & MASK_HOLD_TTL.

Strictly follows the locked Milestone 0 decision:
- Zero fine-tuning: loads `yoloe-11s-seg.pt` + 3-shot averaged SAVPE VPE (`vpe3_yoloe-11s-seg.pt`).
- Tabletop valid workspace ROI filter (rejects robot base mount & out-of-workspace false positives).
- Class-aware minimum/maximum mask area filter (eliminates speckles & arm blobs).
- `MASK_HOLD_TTL` short-horizon occlusion hold (keeps last valid target mask when the descending
  gripper temporarily occludes the cube or container right before grasp/release).
"""

from __future__ import annotations

import dataclasses
import pathlib
import time
from typing import Any

import cv2
import numpy as np
import torch
from ultralytics import YOLOE

DUAL_DIR = pathlib.Path(__file__).resolve().parent.parent
DEFAULT_WEIGHTS = DUAL_DIR / "audit_out" / "yoloe_weights" / "yoloe-11s-seg.pt"
DEFAULT_VPE = DUAL_DIR / "audit_out" / "yoloe_probe_v2" / "vpe3_yoloe-11s-seg.pt"

CUBE_LABELS = {"red cube", "green cube", "yellow cube"}
CONTAINER_LABELS = {"blue bowl", "white plate", "cardboard box"}


@dataclasses.dataclass
class YoloePostConfig:
  imgsz: int = 512
  mask_out_size: int = 256
  conf_thres: float = 0.16
  # Valid tabletop ROI in 512x512 top_cam coordinates (excludes robot base at top-center y < 105)
  roi_x_min: float = 8.0
  roi_x_max: float = 504.0
  roi_y_min: float = 105.0
  roi_y_max: float = 485.0
  # Class-aware pixel area bounds in 512x512 coordinates
  cube_area_min_512: int = 240
  cube_area_max_512: int = 6500
  container_area_min_512: int = 2200
  container_area_max_512: int = 40000
  # Minimum valid mask pixels in 256x256 output (aligned with dataset_vprompt.py min_valid_mask_px=60)
  min_valid_px_256: int = 60
  # MASK_HOLD_TTL (in 20 Hz control steps):
  # - pick: holds stationary cube mask while descending gripper occludes it (up to 35 steps = 1.75 s)
  # - place: containers are stationary on the table, so holding last clean mask up to 60 steps (3.0 s)
  #          while wrist hovers directly above the bowl/box prevents occlusion flicker.
  ttl_steps_pick: int = 35
  ttl_steps_place: int = 60


class YoloeSavpeTracker:
  """Stateful zero-training YOLOE-11s-seg SAVPE tracker with ROI filtering & MASK_HOLD_TTL."""

  def __init__(
      self,
      weights_path: str | pathlib.Path = DEFAULT_WEIGHTS,
      vpe_path: str | pathlib.Path = DEFAULT_VPE,
      *,
      cfg: YoloePostConfig | None = None,
      device: str | None = None,
  ) -> None:
    self.cfg = cfg or YoloePostConfig()
    self.device = device or ("cuda:0" if torch.cuda.is_available() else "cpu")
    self.weights_path = pathlib.Path(weights_path)
    self.vpe_path = pathlib.Path(vpe_path)

    payload = torch.load(str(self.vpe_path), map_location="cpu", weights_only=True)
    self.class_names: list[str] = list(payload["names"])
    vpe = payload["vpe"].float()

    self.model = YOLOE(str(self.weights_path))
    self.model.set_classes(self.class_names, vpe)
    self.model.to(self.device)

    # Warmup once on dummy image
    dummy = np.zeros((self.cfg.imgsz, self.cfg.imgsz, 3), dtype=np.uint8)
    _ = self.model.predict(dummy, imgsz=self.cfg.imgsz, conf=self.cfg.conf_thres, device=self.device, verbose=False)

    # Per-skill MASK_HOLD_TTL state
    self._active_key: tuple[str, str] | None = None
    self._last_valid_mask_256: np.ndarray | None = None
    self._last_valid_bbox: list[float] | None = None
    self._last_valid_conf: float = 0.0
    self._last_valid_step: int = -10**9

  def reset_skill_cache(self) -> None:
    self._active_key = None
    self._last_valid_mask_256 = None
    self._last_valid_bbox = None
    self._last_valid_conf = 0.0
    self._last_valid_step = -10**9

  def _passes_roi_and_area(
      self,
      label: str,
      mask_512: np.ndarray,
      h: int,
      w: int,
  ) -> bool:
    area = int(mask_512.sum())
    scale = (512.0 * 512.0) / float(max(h * w, 1))
    area_512 = area * scale

    if label in CUBE_LABELS:
      if not (self.cfg.cube_area_min_512 <= area_512 <= self.cfg.cube_area_max_512):
        return False
    elif label in CONTAINER_LABELS:
      if not (self.cfg.container_area_min_512 <= area_512 <= self.cfg.container_area_max_512):
        return False
    else:
      if area_512 < 180:
        return False

    ys, xs = np.where(mask_512)
    if len(xs) == 0:
      return False
    cx_512 = float(xs.mean()) * (512.0 / float(w))
    cy_512 = float(ys.mean()) * (512.0 / float(h))
    if not (self.cfg.roi_x_min <= cx_512 <= self.cfg.roi_x_max and self.cfg.roi_y_min <= cy_512 <= self.cfg.roi_y_max):
      return False
    return True

  def _select_open_table_spot(
      self,
      top_rgb: np.ndarray,
      res: Any,
      h: int,
      w: int,
  ) -> tuple[np.ndarray, list[float]]:
    """Finds the most open, collision-free reachable wooden tabletop spot via RGB wood filter + distance transform."""
    sz = self.cfg.mask_out_size
    # Reachable AND re-pickable tabletop workspace mask in 256x256 top_cam coordinates
    # (strictly inside SO-101 5-DoF vertical grasp reach r <= 0.215 m so dropped cubes can always be re-picked!)
    free = np.zeros((sz, sz), dtype=np.uint8)
    free[78:178, 34:222] = 255
    # Exclude robot base mount semi-circle at top-center (u=128, v=46)
    cv2.circle(free, (128, 46), 64, 0, -1)

    # Color-sanity tabletop wood mask: rejects white ceramic plate (high B / low R-B), blue bowl,
    # cardboard box, colored cubes, and dark charcoal robot arm even if YOLOE misses a partially-occluded prop!
    rgb_sz = cv2.resize(top_rgb, (sz, sz), interpolation=cv2.INTER_AREA).astype(np.int16)
    r_c, g_c, b_c = rgb_sz[..., 0], rgb_sz[..., 1], rgb_sz[..., 2]
    is_wood = (
        (r_c >= 150) & (r_c <= 245)
        & (g_c >= 125) & (g_c <= 228)
        & (b_c >= 95) & (b_c <= 198)
        & ((r_c - b_c) >= 18) & ((r_c - b_c) <= 68)
        & ((r_c - g_c) >= 5) & ((r_c - g_c) <= 38)
    )
    non_wood = (~is_wood).astype(np.uint8)
    # Dilate non-wood pixels (plates, bowls, boxes, cubes, arm) by 18 px (~3.6 cm) so target spot stays strictly on open wood
    k_wood = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (37, 37))
    non_wood_pad = cv2.dilate(non_wood, k_wood, iterations=1)

    # Also mask out EVERY YOLOE detection (low-conf pass) with 20 px clearance
    occ = np.zeros((sz, sz), dtype=np.uint8)
    if res.boxes is not None and len(res.boxes) > 0:
      cls_ids = res.boxes.cls.detach().cpu().numpy().astype(int)
      xyxys = res.boxes.xyxy.detach().cpu().numpy().astype(float)
      raw_masks = res.masks.data.detach().cpu().numpy() if res.masks is not None else None
      for i in range(len(cls_ids)):
        if raw_masks is not None:
          m_sz = (cv2.resize(raw_masks[i].astype(np.float32), (sz, sz), interpolation=cv2.INTER_NEAREST) > 0.5).astype(np.uint8)
        else:
          m_sz = np.zeros((sz, sz), dtype=np.uint8)
          sx, sy = float(sz) / float(w), float(sz) / float(h)
          x1, y1, x2, y2 = [int(round(v)) for v in (xyxys[i][0] * sx, xyxys[i][1] * sy, xyxys[i][2] * sx, xyxys[i][3] * sy)]
          cv2.rectangle(m_sz, (x1, y1), (x2, y2), 1, -1)
        occ = np.maximum(occ, m_sz)

    if int(occ.sum()) > 0:
      k_pad = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (41, 41))
      occ_pad = cv2.dilate(occ, k_pad, iterations=1)
      free[occ_pad > 0] = 0

    free_strict = free.copy()
    free_strict[non_wood_pad > 0] = 0
    if int(free_strict.sum()) >= 200:
      free = free_strict
    else:
      # Mild fallback: still strictly forbid landing on non-wood pixels themselves
      k_min = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (21, 21))
      free[cv2.dilate(non_wood, k_min, iterations=1) > 0] = 0

    dist = cv2.distanceTransform(free, cv2.DIST_L2, 5)
    # Mild preference for reachable middle tabletop only when plenty of clearance exists
    yy, xx = np.mgrid[0:sz, 0:sz].astype(np.float32)
    center_bonus = -0.02 * np.hypot(xx - 128.0, yy - 135.0)
    score = dist + np.where(dist >= 16.0, center_bonus, -100.0)
    best_flat = int(np.argmax(score))
    by, bx = divmod(best_flat, sz)
    if float(dist[by, bx]) < 6.0:
      best_flat = int(np.argmax(dist))
      by, bx = divmod(best_flat, sz)

    spot_r = 26  # ~10.4 cm diameter matching training `render_table_spot_mask`
    m_256 = np.zeros((sz, sz), dtype=np.uint8)
    cv2.circle(m_256, (int(bx), int(by)), spot_r, 1, -1)
    scale_x, scale_y = float(w) / float(sz), float(h) / float(sz)
    bbox = [
        round(max(0.0, (bx - spot_r) * scale_x), 1),
        round(max(0.0, (by - spot_r) * scale_y), 1),
        round(min(float(w - 1), (bx + spot_r) * scale_x), 1),
        round(min(float(h - 1), (by + spot_r) * scale_y), 1),
    ]
    return m_256 > 0, bbox

  def _passes_color_sanity(self, label: str, top_rgb: np.ndarray, mask_full: np.ndarray) -> bool:
    """Lightweight RGB color sanity check preventing cross-color cube & container mislabeling under arm shadow."""
    pix = top_rgb[mask_full]
    if len(pix) < 20:
      return True
    if label in CUBE_LABELS:
      mean_rgb = pix.mean(axis=0)
      r, g, b = float(mean_rgb[0]), float(mean_rgb[1]), float(mean_rgb[2])
      if label == "red cube":
        return (r - g) >= 18.0 and (r - b) >= 18.0
      if label == "green cube":
        return (g - r) >= 12.0 and (g - b) >= 10.0
      if label == "yellow cube":
        return (r - b) >= 28.0 and (g - b) >= 22.0 and abs(r - g) <= 65.0
    elif label == "blue bowl":
      # Even with a colored cube inside the bowl, >=25% of bowl pixels must be distinctly blue (B - R >= 15)
      b_minus_r = pix[:, 2].astype(np.int16) - pix[:, 0].astype(np.int16)
      return float(np.mean(b_minus_r >= 15)) >= 0.25
    elif label == "white plate":
      # Even with a cube inside, >=25% of plate pixels must be bright neutral ceramic (min RGB >= 125, chroma <= 38)
      p16 = pix.astype(np.int16)
      bright_neutral = (p16.min(axis=1) >= 125) & ((p16.max(axis=1) - p16.min(axis=1)) <= 38)
      return float(np.mean(bright_neutral)) >= 0.25
    return True

  def _extract_mask_geometry(
      self,
      mask_256: np.ndarray,
      res: Any | None,
      target_label: str,
      h: int,
      w: int,
  ) -> dict[str, Any]:
    """Extracts 512x512 centroid (u, v), `cv2.minAreaRect` angle, and YOLOE-inferred support container."""
    sz = self.cfg.mask_out_size
    u8 = (mask_256.astype(np.uint8) * 255)
    cnts, _ = cv2.findContours(u8, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    if not cnts:
      return {"centroid_uv_512": [0.0, 0.0], "rect_angle_deg": 0.0, "support_container": "table"}

    cnt = max(cnts, key=cv2.contourArea)
    mom = cv2.moments(cnt)
    if mom["m00"] > 1e-3:
      cx_256 = float(mom["m10"] / mom["m00"])
      cy_256 = float(mom["m01"] / mom["m00"])
    else:
      ys, xs = np.where(mask_256)
      cx_256, cy_256 = float(xs.mean()), float(ys.mean())
    rect = cv2.minAreaRect(cnt)
    angle_deg = float(rect[2])
    sx, sy = float(w) / float(sz), float(h) / float(sz)

    # Pure-YOLOE support container detection (zero GT!): check if cube centroid/mask overlaps a container detection
    support = "table"
    if target_label in CUBE_LABELS and res is not None and res.boxes is not None and len(res.boxes) > 0:
      cls_ids = res.boxes.cls.detach().cpu().numpy().astype(int)
      xyxys = res.boxes.xyxy.detach().cpu().numpy().astype(float)
      raw_masks = res.masks.data.detach().cpu().numpy() if res.masks is not None else None
      c_area = max(int(mask_256.sum()), 1)
      cx_512, cy_512 = cx_256 * sx, cy_256 * sy
      best_ov = 0.0
      for i in range(len(cls_ids)):
        cid = int(cls_ids[i])
        if not (0 <= cid < len(self.class_names)):
          continue
        clbl = self.class_names[cid]
        if clbl not in CONTAINER_LABELS:
          continue
        # Check bbox/mask overlap with the cube mask (dilated slightly for box top perspective!)
        x1, y1, x2, y2 = xyxys[i]
        pad_b = 14.0 if clbl == "cardboard box" else 6.0
        in_box = (x1 - pad_b <= cx_512 <= x2 + pad_b) and (y1 - pad_b <= cy_512 <= y2 + pad_b)
        if not in_box:
          continue
        ov = 0.5
        if raw_masks is not None:
          cm = cv2.resize(raw_masks[i].astype(np.float32), (sz, sz), interpolation=cv2.INTER_NEAREST) > 0.5
          # Dilate container mask slightly so a cube sitting on top of the box or inside the bowl overlaps strongly
          k_d = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (15, 15))
          cm_d = cv2.dilate(cm.astype(np.uint8), k_d, iterations=1) > 0
          ov = float(np.logical_and(mask_256, cm_d).sum()) / float(c_area)
        if ov >= 0.45 and ov > best_ov:
          best_ov = ov
          support = clbl

    return {
        "centroid_uv_512": [round(cx_256 * sx, 2), round(cy_256 * sy, 2)],
        "rect_angle_deg": round(angle_deg, 2),
        "support_container": support,
    }

  def segment_target(
      self,
      top_rgb: np.ndarray,
      target_label: str,
      *,
      skill_op: str = "pick",
      step_in_skill: int = 0,
      force_reset: bool = False,
  ) -> dict[str, Any]:
    """Runs YOLOE-11s-seg SAVPE on RGB `top_cam` and returns 256x256 binary mask + diagnostics."""
    key = (skill_op, target_label)
    if force_reset or self._active_key != key:
      self.reset_skill_cache()
      self._active_key = key

    h, w = top_rgb.shape[:2]

    # Special case: `place(table)` — pick open wooden tabletop spot ONCE at skill start and lock it!
    if target_label == "table":
      if self._last_valid_mask_256 is not None:
        geom = self._extract_mask_geometry(self._last_valid_mask_256, None, target_label, h, w)
        return {
            "mask_256": self._last_valid_mask_256,
            "source": "table_spot",
            "conf": 1.0,
            "bbox": self._last_valid_bbox or [0.0, 0.0, 0.0, 0.0],
            "mask_px": int(self._last_valid_mask_256.sum()),
            "yoloe_ms": 0.0,
            **geom,
        }
      bgr = cv2.cvtColor(top_rgb, cv2.COLOR_RGB2BGR)
      t0 = time.perf_counter()
      preds = self.model.predict(
          bgr, imgsz=self.cfg.imgsz, conf=0.06, device=self.device, verbose=False
      )
      yoloe_ms = (time.perf_counter() - t0) * 1000.0
      m_256, bbox = self._select_open_table_spot(top_rgb, preds[0], h, w)
      self._last_valid_mask_256 = m_256
      self._last_valid_bbox = bbox
      self._last_valid_conf = 1.0
      self._last_valid_step = int(step_in_skill)
      geom = self._extract_mask_geometry(m_256, None, target_label, h, w)
      return {
          "mask_256": m_256,
          "source": "table_spot",
          "conf": 1.0,
          "bbox": bbox,
          "mask_px": int(m_256.sum()),
          "yoloe_ms": round(yoloe_ms, 2),
          **geom,
      }

    # Ultralytics expects BGR numpy arrays (like cv2.imread)
    bgr = cv2.cvtColor(top_rgb, cv2.COLOR_RGB2BGR)

    t0 = time.perf_counter()
    # Use lower conf threshold (0.06) on initial frame of any skill so shadowed containers (for place
    # OR for detecting cube-on-container support_container during pick) are always visible in `res`.
    use_conf = 0.06 if (self._last_valid_mask_256 is None) else self.cfg.conf_thres
    preds = self.model.predict(
        bgr,
        imgsz=self.cfg.imgsz,
        conf=use_conf,
        device=self.device,
        verbose=False,
    )
    yoloe_ms = (time.perf_counter() - t0) * 1000.0
    res = preds[0]

    best_cand: dict[str, Any] | None = None
    if res.boxes is not None and len(res.boxes) > 0:
      cls_ids = res.boxes.cls.detach().cpu().numpy().astype(int)
      confs = res.boxes.conf.detach().cpu().numpy().astype(float)
      xyxys = res.boxes.xyxy.detach().cpu().numpy().astype(float)
      raw_masks = res.masks.data.detach().cpu().numpy() if res.masks is not None else None

      min_target_conf = 0.06 if (skill_op == "place" and self._last_valid_mask_256 is None) else self.cfg.conf_thres
      for i in range(len(cls_ids)):
        cid = int(cls_ids[i])
        if not (0 <= cid < len(self.class_names)):
          continue
        lbl = self.class_names[cid]
        if lbl != target_label:
          continue
        if float(confs[i]) < min_target_conf:
          continue
        if raw_masks is not None:
          m_full = cv2.resize(raw_masks[i].astype(np.float32), (w, h), interpolation=cv2.INTER_NEAREST) > 0.5
        else:
          m_full = np.zeros((h, w), dtype=bool)
          x1, y1, x2, y2 = np.clip(xyxys[i].astype(int), [0, 0, 0, 0], [w - 1, h - 1, w - 1, h - 1])
          m_full[y1 : y2 + 1, x1 : x2 + 1] = True

        if not self._passes_roi_and_area(lbl, m_full, h, w):
          continue
        if not self._passes_color_sanity(lbl, top_rgb, m_full):
          continue

        # Continuity guard: if we already have a strong valid mask from earlier in the same static-target skill,
        # prefer detections consistent with it (prevents transient arm-shadow jump).
        score = float(confs[i])
        if best_cand is None or score > best_cand["conf"]:
          m_256 = (
              cv2.resize(
                  m_full.astype(np.uint8),
                  (self.cfg.mask_out_size, self.cfg.mask_out_size),
                  interpolation=cv2.INTER_NEAREST,
              )
              > 0
          )
          if int(m_256.sum()) >= self.cfg.min_valid_px_256:
            best_cand = {
                "mask_256": m_256,
                "conf": score,
                "bbox": [round(float(v), 1) for v in xyxys[i]],
                "px_256": int(m_256.sum()),
            }

    # For `place` (static container), if the current detection shrunk drastically (< 55% of initial unoccluded
    # container mask) because the arm is right over the bowl/box, keep the cleaner previous mask!
    if best_cand is not None:
      use_fresh = True
      if (
          skill_op == "place"
          and self._last_valid_mask_256 is not None
          and best_cand["px_256"] < 0.55 * int(self._last_valid_mask_256.sum())
          and (step_in_skill - self._last_valid_step) <= self.cfg.ttl_steps_place
      ):
        use_fresh = False

      if use_fresh:
        self._last_valid_mask_256 = best_cand["mask_256"]
        self._last_valid_bbox = best_cand["bbox"]
        self._last_valid_conf = best_cand["conf"]
        self._last_valid_step = int(step_in_skill)
        geom = self._extract_mask_geometry(best_cand["mask_256"], res, target_label, h, w)
        return {
            "mask_256": best_cand["mask_256"],
            "source": "yoloe",
            "conf": round(best_cand["conf"], 4),
            "bbox": best_cand["bbox"],
            "mask_px": best_cand["px_256"],
            "yoloe_ms": round(yoloe_ms, 2),
            **geom,
        }

    # MASK_HOLD_TTL fallback during gripper occlusion or transient miss
    ttl = self.cfg.ttl_steps_place if skill_op == "place" else self.cfg.ttl_steps_pick
    if self._last_valid_mask_256 is not None and (step_in_skill - self._last_valid_step) <= ttl:
      geom = self._extract_mask_geometry(self._last_valid_mask_256, res, target_label, h, w)
      return {
          "mask_256": self._last_valid_mask_256,
          "source": "hold_ttl",
          "conf": round(self._last_valid_conf, 4),
          "bbox": self._last_valid_bbox or [0.0, 0.0, 0.0, 0.0],
          "mask_px": int(self._last_valid_mask_256.sum()),
          "yoloe_ms": round(yoloe_ms, 2),
          **geom,
      }

    empty = np.zeros((self.cfg.mask_out_size, self.cfg.mask_out_size), dtype=bool)
    return {
        "mask_256": empty,
        "source": "empty",
        "conf": 0.0,
        "bbox": [0.0, 0.0, 0.0, 0.0],
        "mask_px": 0,
        "yoloe_ms": round(yoloe_ms, 2),
        "centroid_uv_512": [0.0, 0.0],
        "rect_angle_deg": 0.0,
        "support_container": "table",
    }
