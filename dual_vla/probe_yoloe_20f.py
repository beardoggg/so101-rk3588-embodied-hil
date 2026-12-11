"""20-frame zero-shot YOLOE-seg probe on DualVLA-Edge textured MuJoCo scene.

Run inside WSL `conda:train` (PyTorch 2.5.1+cu124, Ultralytics 8.4.216, RTX 4070):
  ~/anaconda3/envs/train/bin/python \
    /mnt/c/Users/kenny/Desktop/work/gemini_202612/so101_vla_hil/dual_vla/probe_yoloe_20f.py

Evaluates:
1. Per-class recall (@IoU>=0.50, @IoU>=0.30, any) and mean IoU across 20 frames
   (split by 10 open disordered frames vs 10 close-approach / jaw-occlusion frames).
2. Explicit diagnosis of whether the yellow SO-ARM101 robot arm is falsely detected
   as `yellow cube` (both Top-1 and Any-detection against exact MuJoCo `robot_arm` mask).
3. Comparison between:
   - vocab_50_base: 50-word tabletop open vocabulary (without explicit robot-arm negative class)
   - vocab_50_with_arm_neg: 50-word tabletop vocabulary + explicit robot arm/gripper negative classes
   - vocab_compact_7: compact 7-class vocabulary (6 targets + yellow robotic arm) as ceiling check
4. Saves annotated visual diagnostic grids and JSON metrics report.
"""

from __future__ import annotations

import json
import pathlib
import shutil
import time
from typing import Any

import cv2
import numpy as np
from PIL import Image
import torch
from ultralytics import YOLOE

DUAL_DIR = pathlib.Path(__file__).resolve().parent
PROBE_DIR = DUAL_DIR / "audit_out" / "yoloe_probe_20f"
WEIGHTS_DIR = DUAL_DIR / "audit_out" / "yoloe_weights"

TARGET_BODIES = (
    "red_cube",
    "green_cube",
    "yellow_cube",
    "blue_tray",
    "gray_tray",
    "small_box",
)

# 50-word tabletop open vocabulary (baseline, no explicit robotic arm negative class)
VOCAB_50_BASE = [
    # 6 canonical targets (+ box synonym mapped together)
    "red cube",
    "green cube",
    "yellow cube",
    "blue tray",
    "gray tray",
    "box",
    # Common tabletop synonyms & distractors (44 terms -> 50 total)
    "cardboard box",
    "wooden box",
    "blue cube",
    "orange cube",
    "white cube",
    "black cube",
    "red tray",
    "green tray",
    "white tray",
    "plastic container",
    "basket",
    "bowl",
    "plate",
    "cup",
    "mug",
    "bottle",
    "can",
    "apple",
    "banana",
    "orange",
    "pen",
    "marker",
    "scissors",
    "screwdriver",
    "wrench",
    "tape",
    "book",
    "notebook",
    "phone",
    "mouse",
    "keyboard",
    "cylinder",
    "sphere",
    "ball",
    "block",
    "toy block",
    "sponge",
    "cloth",
    "spoon",
    "fork",
    "knife",
    "lid",
    "jar",
    "pouch",
]

# 50-word vocabulary replacing 3 filler distractors with explicit robot-arm negative classes
VOCAB_50_ARM_NEG = VOCAB_50_BASE[:-3] + [
    "yellow robotic arm",
    "robot arm",
    "robot gripper",
]

# Compact 7-class vocabulary (ceiling diagnostic)
VOCAB_COMPACT = [
    "red cube",
    "green cube",
    "yellow cube",
    "blue tray",
    "gray tray",
    "cardboard box",
    "yellow robotic arm",
]

# Mapping from canonical body_name -> accepted vocabulary labels
BODY_ACCEPTED_LABELS = {
    "red_cube": {"red cube"},
    "green_cube": {"green cube"},
    "yellow_cube": {"yellow cube"},
    "blue_tray": {"blue tray"},
    "gray_tray": {"gray tray"},
    "small_box": {"box", "cardboard box", "wooden box"},
}

COLORS_BGR = {
    "red_cube": (40, 40, 235),
    "green_cube": (40, 200, 50),
    "yellow_cube": (20, 220, 245),
    "blue_tray": (230, 120, 30),
    "gray_tray": (170, 170, 170),
    "small_box": (70, 145, 215),
    "arm_fp": (255, 0, 255),
}


def compute_iou(pred: np.ndarray, gt: np.ndarray) -> float:
  inter = int(np.logical_and(pred, gt).sum())
  union = int(np.logical_or(pred, gt).sum())
  if union == 0:
    return 0.0
  return float(inter) / float(union)


def load_yoloe_model(model_name: str) -> tuple[YOLOE, str]:
  """Loads requested YOLOE-seg checkpoint into WEIGHTS_DIR."""
  WEIGHTS_DIR.mkdir(parents=True, exist_ok=True)
  target_pt = WEIGHTS_DIR / model_name
  model_arg = str(target_pt) if target_pt.exists() else model_name
  print(f"[yoloe] Loading {model_arg} ...", flush=True)
  model = YOLOE(model_arg)
  # Cache downloaded weights into WEIGHTS_DIR if ultralytics saved to CWD
  cwd_pt = pathlib.Path(model_name)
  if cwd_pt.exists() and not target_pt.exists():
    shutil.move(str(cwd_pt), str(target_pt))
  return model, model_name


def evaluate_vocab(
    model: YOLOE,
    model_name: str,
    vocab_name: str,
    vocab: list[str],
    meta_rows: list[dict[str, Any]],
    *,
    conf_thres: float = 0.15,
    imgsz: int = 512,
    save_vis: bool = False,
) -> dict[str, Any]:
  """Runs zero-shot YOLOE-seg on all 20 frames for a given vocabulary and computes full metrics."""
  device = 0 if torch.cuda.is_available() else "cpu"
  model.to("cuda:0" if torch.cuda.is_available() else "cpu")

  t_emb0 = time.perf_counter()
  pe = model.get_text_pe(vocab)
  model.set_classes(vocab, pe)
  emb_ms = (time.perf_counter() - t_emb0) * 1000.0

  per_class_records: dict[str, list[dict[str, Any]]] = {b: [] for b in TARGET_BODIES}
  yellow_arm_fp_frames: list[dict[str, Any]] = []
  infer_times_ms: list[float] = []
  vis_panels: list[np.ndarray] = []

  # Warmup 2 frames
  first_img = str(PROBE_DIR / "frames" / "frame_00.png")
  for _ in range(2):
    _ = model.predict(first_img, imgsz=imgsz, conf=conf_thres, device=device, verbose=False)

  for row in meta_rows:
    idx = int(row["frame_idx"])
    group = row["group"]
    img_path = PROBE_DIR / "frames" / f"frame_{idx:02d}.png"
    npz_path = PROBE_DIR / "gt_masks" / f"frame_{idx:02d}.npz"
    rgb = np.asarray(Image.open(img_path).convert("RGB"))
    h, w = rgb.shape[:2]
    gt_npz = np.load(npz_path)
    gt_masks = {k: gt_npz[k].astype(bool) for k in gt_npz.files}
    arm_mask = gt_masks["robot_arm"]

    t0 = time.perf_counter()
    preds = model.predict(str(img_path), imgsz=imgsz, conf=conf_thres, device=device, verbose=False)
    infer_times_ms.append((time.perf_counter() - t0) * 1000.0)
    res = preds[0]

    # Collect parsed instances
    instances: list[dict[str, Any]] = []
    if res.boxes is not None and len(res.boxes) > 0:
      cls_ids = res.boxes.cls.detach().cpu().numpy().astype(int)
      confs = res.boxes.conf.detach().cpu().numpy().astype(float)
      xyxys = res.boxes.xyxy.detach().cpu().numpy().astype(float)
      raw_masks = res.masks.data.detach().cpu().numpy() if res.masks is not None else None
      for i in range(len(cls_ids)):
        cid = int(cls_ids[i])
        label = vocab[cid] if 0 <= cid < len(vocab) else f"cls_{cid}"
        if raw_masks is not None:
          m_resized = cv2.resize(
              raw_masks[i].astype(np.float32), (w, h), interpolation=cv2.INTER_NEAREST
          ) > 0.5
        else:
          m_resized = np.zeros((h, w), dtype=bool)
          x1, y1, x2, y2 = np.clip(xyxys[i].astype(int), [0, 0, 0, 0], [w - 1, h - 1, w - 1, h - 1])
          m_resized[y1 : y2 + 1, x1 : x2 + 1] = True
        instances.append({
            "label": label,
            "conf": float(confs[i]),
            "xyxy": xyxys[i].tolist(),
            "mask": m_resized,
            "area": int(m_resized.sum()),
        })

    # 1. Check yellow-arm false positives for `yellow cube`
    yc_preds = sorted(
        [inst for inst in instances if inst["label"] == "yellow cube"],
        key=lambda d: d["conf"],
        reverse=True,
    )
    top1_arm_fp = False
    any_arm_fp = False
    fp_details = []
    for rank, inst in enumerate(yc_preds):
      area = max(inst["area"], 1)
      arm_ov = int(np.logical_and(inst["mask"], arm_mask).sum()) / float(area)
      yc_iou = compute_iou(inst["mask"], gt_masks["yellow_cube"])
      is_arm_fp = arm_ov >= 0.30 and yc_iou < 0.20
      if is_arm_fp:
        any_arm_fp = True
        if rank == 0:
          top1_arm_fp = True
        fp_details.append({
            "rank": rank,
            "conf": round(inst["conf"], 3),
            "arm_overlap_ratio": round(arm_ov, 3),
            "gt_yc_iou": round(yc_iou, 3),
        })
    if any_arm_fp:
      yellow_arm_fp_frames.append({
          "frame_idx": idx,
          "group": group,
          "pose_desc": row["pose_desc"],
          "top1_arm_fp": top1_arm_fp,
          "fp_instances": fp_details,
      })

    # 2. Per-class Top-1 (by confidence) & Best-IoU matching against GT
    top1_chosen: dict[str, dict[str, Any] | None] = {}
    for bname in TARGET_BODIES:
      accepted = BODY_ACCEPTED_LABELS[bname]
      cands = sorted(
          [inst for inst in instances if inst["label"] in accepted],
          key=lambda d: d["conf"],
          reverse=True,
      )
      gt_m = gt_masks[bname]
      if not cands:
        top1_chosen[bname] = None
        per_class_records[bname].append({
            "frame_idx": idx,
            "group": group,
            "detected": False,
            "top1_conf": 0.0,
            "top1_iou": 0.0,
            "best_iou": 0.0,
            "top1_label": "",
            "gt_px": int(gt_m.sum()),
        })
      else:
        top1 = cands[0]
        top1_iou = compute_iou(top1["mask"], gt_m)
        best_iou = max(compute_iou(c["mask"], gt_m) for c in cands)
        top1_chosen[bname] = top1
        per_class_records[bname].append({
            "frame_idx": idx,
            "group": group,
            "detected": True,
            "top1_conf": round(top1["conf"], 4),
            "top1_iou": round(top1_iou, 4),
            "best_iou": round(best_iou, 4),
            "top1_label": top1["label"],
            "gt_px": int(gt_m.sum()),
        })

    # 3. Render diagnostic overlay for 8 representative frames (4 open + 4 occluded)
    if save_vis and idx in (0, 2, 5, 9, 10, 13, 15, 18):
      canvas = cv2.cvtColor(rgb.copy(), cv2.COLOR_RGB2BGR)
      overlay = canvas.copy()
      for bname in TARGET_BODIES:
        inst = top1_chosen[bname]
        if inst is None:
          continue
        col = COLORS_BGR[bname]
        overlay[inst["mask"]] = (0.55 * overlay[inst["mask"]] + 0.45 * np.array(col)).astype(np.uint8)
        x1, y1, x2, y2 = [int(v) for v in inst["xyxy"]]
        iou_val = compute_iou(inst["mask"], gt_masks[bname])
        cv2.rectangle(overlay, (x1, y1), (x2, y2), col, 2)
        tag = f"{bname.replace('_cube','C').replace('_tray','T').replace('small_box','BOX')} {inst['conf']:.2f} IoU:{iou_val:.2f}"
        cv2.putText(
            overlay, tag, (x1, max(16, y1 - 4)), cv2.FONT_HERSHEY_SIMPLEX, 0.42, (255, 255, 255), 2
        )
        cv2.putText(
            overlay, tag, (x1, max(16, y1 - 4)), cv2.FONT_HERSHEY_SIMPLEX, 0.42, col, 1
        )
      # Highlight any yellow-arm false positive in bright magenta
      for inst in yc_preds:
        arm_ov = int(np.logical_and(inst["mask"], arm_mask).sum()) / float(max(inst["area"], 1))
        yc_iou = compute_iou(inst["mask"], gt_masks["yellow_cube"])
        if arm_ov >= 0.30 and yc_iou < 0.20:
          x1, y1, x2, y2 = [int(v) for v in inst["xyxy"]]
          cv2.rectangle(overlay, (x1, y1), (x2, y2), COLORS_BGR["arm_fp"], 3)
          cv2.putText(
              overlay, f"ARM_FP! {inst['conf']:.2f}", (x1, min(h - 8, y2 + 14)),
              cv2.FONT_HERSHEY_SIMPLEX, 0.48, COLORS_BGR["arm_fp"], 2,
          )
      hdr = f"#{idx:02d} [{group[:6]}] {row['pose_desc'][:26]}"
      cv2.rectangle(overlay, (0, 0), (w, 22), (20, 20, 20), -1)
      cv2.putText(overlay, hdr, (6, 16), cv2.FONT_HERSHEY_SIMPLEX, 0.48, (240, 240, 240), 1)
      vis_panels.append(overlay)

  if save_vis and vis_panels:
    # Build 2x4 montage (2048 x 1024)
    row1 = np.concatenate(vis_panels[:4], axis=1)
    row2 = np.concatenate(vis_panels[4:8], axis=1)
    grid = np.concatenate([row1, row2], axis=0)
    vis_path = PROBE_DIR / f"vis_{model_name.replace('.pt','')}_{vocab_name}.png"
    cv2.imwrite(str(vis_path), grid)
  else:
    vis_path = None

  # Aggregate per-class summary (overall / open / occluded)
  def _agg(recs: list[dict[str, Any]]) -> dict[str, Any]:
    n = max(len(recs), 1)
    det_cnt = sum(1 for r in recs if r["detected"])
    r50 = sum(1 for r in recs if r["top1_iou"] >= 0.50)
    r30 = sum(1 for r in recs if r["top1_iou"] >= 0.30)
    r50_best = sum(1 for r in recs if r["best_iou"] >= 0.50)
    miou_all = float(np.mean([r["top1_iou"] for r in recs]))
    miou_det = float(np.mean([r["top1_iou"] for r in recs if r["detected"]])) if det_cnt else 0.0
    mconf = float(np.mean([r["top1_conf"] for r in recs if r["detected"]])) if det_cnt else 0.0
    return {
        "n": len(recs),
        "det_any_pct": round(100.0 * det_cnt / n, 1),
        "top1_recall_iou50_pct": round(100.0 * r50 / n, 1),
        "top1_recall_iou30_pct": round(100.0 * r30 / n, 1),
        "best_recall_iou50_pct": round(100.0 * r50_best / n, 1),
        "top1_miou_all": round(miou_all, 3),
        "top1_miou_det": round(miou_det, 3),
        "mean_conf": round(mconf, 3),
    }

  summary_by_class = {}
  for bname in TARGET_BODIES:
    all_r = per_class_records[bname]
    open_r = [r for r in all_r if r["group"] == "open_disordered"]
    occ_r = [r for r in all_r if r["group"] == "occluded_approach"]
    summary_by_class[bname] = {
        "all_20": _agg(all_r),
        "open_10": _agg(open_r),
        "occluded_10": _agg(occ_r),
    }

  return {
      "model_name": model_name,
      "vocab_name": vocab_name,
      "vocab_size": len(vocab),
      "conf_thres": conf_thres,
      "imgsz": imgsz,
      "text_pe_ms": round(emb_ms, 1),
      "gpu_infer_mean_ms": round(float(np.mean(infer_times_ms)), 2),
      "overall_top1_recall_iou50_pct": round(
          float(np.mean([summary_by_class[b]["all_20"]["top1_recall_iou50_pct"] for b in TARGET_BODIES])), 1
      ),
      "overall_top1_miou": round(
          float(np.mean([summary_by_class[b]["all_20"]["top1_miou_all"] for b in TARGET_BODIES])), 3
      ),
      "yellow_arm_fp_top1_count": sum(1 for x in yellow_arm_fp_frames if x["top1_arm_fp"]),
      "yellow_arm_fp_any_count": len(yellow_arm_fp_frames),
      "yellow_arm_fp_frames": yellow_arm_fp_frames,
      "per_class": summary_by_class,
      "vis_grid_path": str(vis_path) if vis_path else "",
  }


def main() -> None:
  meta_rows = json.loads((PROBE_DIR / "probe_meta.json").read_text(encoding="utf-8"))
  all_reports: list[dict[str, Any]] = []

  # Try YOLOE-26s-seg first; also probe YOLOE-11s-seg as fallback/comparison
  candidate_models = ["yoloe-26s-seg.pt", "yoloe-11s-seg.pt"]
  loaded_any = False

  for mname in candidate_models:
    try:
      model, actual_name = load_yoloe_model(mname)
      loaded_any = True
    except Exception as exc:
      print(f"[WARN] Failed to load {mname}: {type(exc).__name__}: {exc}", flush=True)
      all_reports.append({"model_name": mname, "load_error": f"{type(exc).__name__}: {exc}"})
      continue

    for vname, vocab, save_vis in (
        ("vocab_50_base", VOCAB_50_BASE, True),
        ("vocab_50_arm_neg", VOCAB_50_ARM_NEG, True),
        ("vocab_compact_7", VOCAB_COMPACT, False),
    ):
      print(f"\n[eval] {actual_name} | {vname} (N={len(vocab)}) ...", flush=True)
      rep = evaluate_vocab(
          model, actual_name, vname, vocab, meta_rows, conf_thres=0.15, imgsz=512, save_vis=save_vis
      )
      all_reports.append(rep)
      print(
          f"  => overall Top1 Recall@50={rep['overall_top1_recall_iou50_pct']}% "
          f"mIoU={rep['overall_top1_miou']} | "
          f"yellow_arm_FP(top1/any)={rep['yellow_arm_fp_top1_count']}/{rep['yellow_arm_fp_any_count']} | "
          f"gpu_ms={rep['gpu_infer_mean_ms']}"
      )
      for bname in TARGET_BODIES:
        a = rep["per_class"][bname]["all_20"]
        o = rep["per_class"][bname]["occluded_10"]
        print(
            f"     {bname:12s}: all R@50={a['top1_recall_iou50_pct']:5.1f}% mIoU={a['top1_miou_all']:.3f} conf={a['mean_conf']:.2f} | "
            f"occ R@50={o['top1_recall_iou50_pct']:5.1f}% mIoU={o['top1_miou_all']:.3f}"
        )

  if not loaded_any:
    raise RuntimeError("Could not load any YOLOE-seg model (check network/proxy/weights).")

  out_json = PROBE_DIR / "yoloe_probe_report.json"
  out_json.write_text(json.dumps(all_reports, indent=2, ensure_ascii=False), encoding="utf-8")
  print(f"\n[DONE] Saved full YOLOE probe report to {out_json}")


if __name__ == "__main__":
  main()
