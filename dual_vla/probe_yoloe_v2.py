"""20-frame comparison probe on refined realistic scene v2:
(a) YOLOE Text Zero-Shot (natural 50-word open vocab & 6-word compact vocab)
vs
(b) YOLOE Native Visual Prompt (SAVPE 1-shot & 3-shot, ZERO training, frozen weights)

Evaluates both `yoloe-26s-seg.pt` and `yoloe-11s-seg.pt` on 20 unseen frames
(10 open disordered + 10 close-approach / occlusion / non-empty container frames),
with 3 disjoint reference frames (`ref_00..02.png`) used strictly for SAVPE VPE extraction.
"""

from __future__ import annotations

import json
import pathlib
import time
from typing import Any

import cv2
import numpy as np
from PIL import Image
import torch
import torch.nn.functional as F
from ultralytics import YOLOE
from ultralytics.models.yolo.yoloe import YOLOEVPSegPredictor

DUAL_DIR = pathlib.Path(__file__).resolve().parent
PROBE_DIR = DUAL_DIR / "audit_out" / "yoloe_probe_v2"
WEIGHTS_DIR = DUAL_DIR / "audit_out" / "yoloe_weights"

TARGET_BODIES = (
    "red_cube",
    "green_cube",
    "yellow_cube",
    "blue_bowl",
    "white_plate",
    "cardboard_box",
)

CANONICAL_NAMES = [
    "red cube",
    "green cube",
    "yellow cube",
    "blue bowl",
    "white plate",
    "cardboard box",
]

VOCAB_50_NATURAL = [
    "red cube",
    "green cube",
    "yellow cube",
    "blue bowl",
    "white plate",
    "cardboard box",
    # Natural synonyms & everyday tabletop distractors (50 total)
    "bowl",
    "plate",
    "dish",
    "box",
    "shipping box",
    "wooden block",
    "red block",
    "green block",
    "yellow block",
    "blue cube",
    "orange cube",
    "white cube",
    "black cube",
    "blue plate",
    "white bowl",
    "gray bowl",
    "tray",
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
    "ball",
    "sponge",
    "cloth",
    "spoon",
    "fork",
    "knife",
    "lid",
    "jar",
    "robot arm",
]

BODY_ACCEPTED_TEXT = {
    "red_cube": {"red cube", "red block"},
    "green_cube": {"green cube", "green block"},
    "yellow_cube": {"yellow cube", "yellow block"},
    "blue_bowl": {"blue bowl", "bowl"},
    "white_plate": {"white plate", "plate", "dish"},
    "cardboard_box": {"cardboard box", "box", "shipping box"},
}

BODY_ACCEPTED_EXACT = {
    "red_cube": {"red cube"},
    "green_cube": {"green cube"},
    "yellow_cube": {"yellow cube"},
    "blue_bowl": {"blue bowl"},
    "white_plate": {"white plate"},
    "cardboard_box": {"cardboard box"},
}

COLORS_BGR = {
    "red_cube": (40, 40, 235),
    "green_cube": (40, 200, 50),
    "yellow_cube": (20, 220, 245),
    "blue_bowl": (235, 115, 25),
    "white_plate": (230, 230, 230),
    "cardboard_box": (70, 145, 215),
    "arm_fp": (255, 0, 255),
}


def compute_iou(pred: np.ndarray, gt: np.ndarray) -> float:
  inter = int(np.logical_and(pred, gt).sum())
  union = int(np.logical_or(pred, gt).sum())
  return float(inter) / float(union) if union > 0 else 0.0


def extract_savpe_vpe(
    pt_path: pathlib.Path,
    ref_rows: list[dict[str, Any]],
    n_shots: int = 1,
    imgsz: int = 512,
    use_masks: bool = False,
) -> tuple[torch.Tensor, float]:
  """Extracts zero-shot SAVPE Visual Prompt Embeddings from disjoint reference frame(s)."""
  t0 = time.perf_counter()
  vpe_list = []
  device = "cuda:0" if torch.cuda.is_available() else "cpu"
  for r in ref_rows[:n_shots]:
    model_tmp = YOLOE(str(pt_path))
    model_tmp.to(device)
    cls_ids = np.arange(len(TARGET_BODIES), dtype=np.int64)
    if use_masks:
      npz = np.load(PROBE_DIR / "ref_masks" / f"ref_{r['ref_idx']:02d}.npz")
      masks = np.stack([npz[b].astype(np.uint8) for b in TARGET_BODIES], axis=0)
      visual_prompts = {"masks": masks, "cls": cls_ids}
    else:
      bboxes = np.array([r["bboxes"][b] for b in TARGET_BODIES], dtype=np.float32)
      visual_prompts = {"bboxes": bboxes, "cls": cls_ids}

    img_path = PROBE_DIR / "ref_frames" / f"ref_{r['ref_idx']:02d}.png"
    pred = YOLOEVPSegPredictor(overrides={"imgsz": imgsz, "device": device, "verbose": False})
    pred.setup_model(model_tmp.model, verbose=False)
    pred.set_prompts(visual_prompts)
    with torch.no_grad():
      vpe = pred.get_vpe(str(img_path)).detach().clone().float().cpu()
    vpe = F.normalize(vpe, dim=-1)
    vpe_list.append(vpe)

  if len(vpe_list) == 1:
    vpe_out = vpe_list[0]
  else:
    vpe_out = F.normalize(torch.stack(vpe_list, dim=0).mean(dim=0), dim=-1)
  return vpe_out, (time.perf_counter() - t0) * 1000.0


def evaluate_configured_model(
    model: YOLOE,
    model_name: str,
    mode_name: str,
    class_names: list[str],
    accepted_map: dict[str, set[str]],
    meta_rows: list[dict[str, Any]],
    *,
    conf_thres: float = 0.15,
    imgsz: int = 512,
    save_vis: bool = False,
) -> dict[str, Any]:
  device = 0 if torch.cuda.is_available() else "cpu"
  model.to("cuda:0" if torch.cuda.is_available() else "cpu")

  per_class_records: dict[str, list[dict[str, Any]]] = {b: [] for b in TARGET_BODIES}
  arm_fp_frames: list[dict[str, Any]] = []
  infer_times_ms: list[float] = []
  vis_panels: list[np.ndarray] = []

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

    instances: list[dict[str, Any]] = []
    if res.boxes is not None and len(res.boxes) > 0:
      cls_ids = res.boxes.cls.detach().cpu().numpy().astype(int)
      confs = res.boxes.conf.detach().cpu().numpy().astype(float)
      xyxys = res.boxes.xyxy.detach().cpu().numpy().astype(float)
      raw_masks = res.masks.data.detach().cpu().numpy() if res.masks is not None else None
      for i in range(len(cls_ids)):
        cid = int(cls_ids[i])
        label = class_names[cid] if 0 <= cid < len(class_names) else f"cls_{cid}"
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

    # Check if robot arm is falsely predicted as ANY of the 6 target objects (esp. yellow cube)
    any_arm_fp = False
    yc_arm_fp = False
    for inst in instances:
      if inst["label"] == "robot arm":
        continue
      arm_ov = int(np.logical_and(inst["mask"], arm_mask).sum()) / float(max(inst["area"], 1))
      best_prop_iou = max(compute_iou(inst["mask"], gt_masks[b]) for b in TARGET_BODIES)
      if arm_ov >= 0.35 and best_prop_iou < 0.20:
        any_arm_fp = True
        if inst["label"] in accepted_map["yellow_cube"]:
          yc_arm_fp = True
    if any_arm_fp:
      arm_fp_frames.append({"frame_idx": idx, "group": group, "yc_arm_fp": yc_arm_fp})

    top1_chosen: dict[str, dict[str, Any] | None] = {}
    for bname in TARGET_BODIES:
      accepted = accepted_map[bname]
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
        })

    if save_vis and idx in (0, 2, 6, 9, 10, 13, 15, 18):
      canvas = cv2.cvtColor(rgb.copy(), cv2.COLOR_RGB2BGR)
      overlay = canvas.copy()
      for bname in TARGET_BODIES:
        inst = top1_chosen[bname]
        if inst is None:
          continue
        col = COLORS_BGR[bname]
        overlay[inst["mask"]] = (0.58 * overlay[inst["mask"]] + 0.42 * np.array(col)).astype(np.uint8)
        x1, y1, x2, y2 = [int(v) for v in inst["xyxy"]]
        iou_val = compute_iou(inst["mask"], gt_masks[bname])
        cv2.rectangle(overlay, (x1, y1), (x2, y2), col, 2)
        short = {
            "red_cube": "RC", "green_cube": "GC", "yellow_cube": "YC",
            "blue_bowl": "BOWL", "white_plate": "PLATE", "cardboard_box": "BOX",
        }[bname]
        tag = f"{short} {inst['conf']:.2f} ({iou_val:.2f})"
        cv2.putText(overlay, tag, (x1, max(16, y1 - 4)), cv2.FONT_HERSHEY_SIMPLEX, 0.42, (20, 20, 20), 3)
        cv2.putText(overlay, tag, (x1, max(16, y1 - 4)), cv2.FONT_HERSHEY_SIMPLEX, 0.42, col, 1)
      hdr = f"#{idx:02d} [{group[:6]}] {row['pose_desc'][:26]}"
      cv2.rectangle(overlay, (0, 0), (w, 22), (20, 20, 20), -1)
      cv2.putText(overlay, hdr, (6, 16), cv2.FONT_HERSHEY_SIMPLEX, 0.48, (240, 240, 240), 1)
      vis_panels.append(overlay)

  vis_path = ""
  if save_vis and len(vis_panels) == 8:
    row1 = np.concatenate(vis_panels[:4], axis=1)
    row2 = np.concatenate(vis_panels[4:8], axis=1)
    grid = np.concatenate([row1, row2], axis=0)
    vp = PROBE_DIR / f"vis_v2_{model_name.replace('.pt','')}_{mode_name}.png"
    cv2.imwrite(str(vp), grid)
    vis_path = str(vp)

  def _agg(recs: list[dict[str, Any]]) -> dict[str, Any]:
    n = max(len(recs), 1)
    det_cnt = sum(1 for r in recs if r["detected"])
    r50 = sum(1 for r in recs if r["top1_iou"] >= 0.50)
    r50_best = sum(1 for r in recs if r["best_iou"] >= 0.50)
    miou_all = float(np.mean([r["top1_iou"] for r in recs]))
    miou_det = float(np.mean([r["top1_iou"] for r in recs if r["detected"]])) if det_cnt else 0.0
    mconf = float(np.mean([r["top1_conf"] for r in recs if r["detected"]])) if det_cnt else 0.0
    return {
        "n": len(recs),
        "det_any_pct": round(100.0 * det_cnt / n, 1),
        "top1_recall_iou50_pct": round(100.0 * r50 / n, 1),
        "best_recall_iou50_pct": round(100.0 * r50_best / n, 1),
        "top1_miou_all": round(miou_all, 3),
        "top1_miou_det": round(miou_det, 3),
        "mean_conf": round(mconf, 3),
    }

  summary_by_class = {}
  for bname in TARGET_BODIES:
    all_r = per_class_records[bname]
    summary_by_class[bname] = {
        "all_20": _agg(all_r),
        "open_10": _agg([r for r in all_r if r["group"] == "open_disordered"]),
        "occluded_10": _agg([r for r in all_r if r["group"] == "occluded_approach"]),
    }

  return {
      "model_name": model_name,
      "mode_name": mode_name,
      "num_classes": len(class_names),
      "gpu_infer_mean_ms": round(float(np.mean(infer_times_ms)), 2),
      "overall_top1_recall_iou50_pct": round(
          float(np.mean([summary_by_class[b]["all_20"]["top1_recall_iou50_pct"] for b in TARGET_BODIES])), 1
      ),
      "overall_open_recall_iou50_pct": round(
          float(np.mean([summary_by_class[b]["open_10"]["top1_recall_iou50_pct"] for b in TARGET_BODIES])), 1
      ),
      "overall_occ_recall_iou50_pct": round(
          float(np.mean([summary_by_class[b]["occluded_10"]["top1_recall_iou50_pct"] for b in TARGET_BODIES])), 1
      ),
      "overall_top1_miou": round(
          float(np.mean([summary_by_class[b]["all_20"]["top1_miou_all"] for b in TARGET_BODIES])), 3
      ),
      "arm_fp_any_count": len(arm_fp_frames),
      "arm_fp_as_yellow_cube_count": sum(1 for x in arm_fp_frames if x["yc_arm_fp"]),
      "per_class": summary_by_class,
      "vis_grid_path": vis_path,
  }


def main() -> None:
  meta_rows = json.loads((PROBE_DIR / "probe_meta.json").read_text(encoding="utf-8"))
  ref_rows = json.loads((PROBE_DIR / "ref_meta.json").read_text(encoding="utf-8"))
  all_reports: list[dict[str, Any]] = []

  for mname in ("yoloe-26s-seg.pt", "yoloe-11s-seg.pt"):
    pt_path = WEIGHTS_DIR / mname
    if not pt_path.exists():
      raise FileNotFoundError(f"Cached weight missing: {pt_path}")

    # (a1) Text Zero-Shot: 50 natural tabletop words
    print(f"\n=== [{mname}] (a1) Text Zero-Shot (50 words) ===", flush=True)
    m_txt50 = YOLOE(str(pt_path))
    pe50 = m_txt50.get_text_pe(VOCAB_50_NATURAL)
    m_txt50.set_classes(VOCAB_50_NATURAL, pe50)
    r_a1 = evaluate_configured_model(
        m_txt50, mname, "text_50", VOCAB_50_NATURAL, BODY_ACCEPTED_TEXT, meta_rows, save_vis=True
    )
    all_reports.append(r_a1)
    _print_summary(r_a1)

    # (a2) Text Zero-Shot: 6 canonical natural labels
    print(f"\n=== [{mname}] (a2) Text Zero-Shot (6 canonical words) ===", flush=True)
    m_txt6 = YOLOE(str(pt_path))
    pe6 = m_txt6.get_text_pe(CANONICAL_NAMES)
    m_txt6.set_classes(CANONICAL_NAMES, pe6)
    r_a2 = evaluate_configured_model(
        m_txt6, mname, "text_6", CANONICAL_NAMES, BODY_ACCEPTED_EXACT, meta_rows, save_vis=False
    )
    all_reports.append(r_a2)
    _print_summary(r_a2)

    # (b1) Native SAVPE Visual Prompt: 1-shot (disjoint ref_00.png)
    print(f"\n=== [{mname}] (b1) SAVPE Visual Prompt (1-shot, zero training) ===", flush=True)
    vpe1, vpe1_ms = extract_savpe_vpe(pt_path, ref_rows, n_shots=1, imgsz=512)
    m_vp1 = YOLOE(str(pt_path))
    m_vp1.set_classes(CANONICAL_NAMES, vpe1)
    r_b1 = evaluate_configured_model(
        m_vp1, mname, "savpe_1shot", CANONICAL_NAMES, BODY_ACCEPTED_EXACT, meta_rows, save_vis=False
    )
    r_b1["vpe_extract_ms"] = round(vpe1_ms, 1)
    all_reports.append(r_b1)
    _print_summary(r_b1)

    # (b2) Native SAVPE Visual Prompt: 3-shot averaged embedding (disjoint ref_00..02.png)
    print(f"\n=== [{mname}] (b2) SAVPE Visual Prompt (3-shot bbox avg, zero training) ===", flush=True)
    vpe3, vpe3_ms = extract_savpe_vpe(pt_path, ref_rows, n_shots=3, imgsz=512, use_masks=False)
    m_vp3 = YOLOE(str(pt_path))
    m_vp3.set_classes(CANONICAL_NAMES, vpe3)
    # Save VPE tensor for downstream RKNN pre-check!
    torch.save({"vpe": vpe3, "names": CANONICAL_NAMES}, PROBE_DIR / f"vpe3_{mname.replace('.pt','')}.pt")
    r_b2 = evaluate_configured_model(
        m_vp3, mname, "savpe_3shot_bbox", CANONICAL_NAMES, BODY_ACCEPTED_EXACT, meta_rows, save_vis=True
    )
    r_b2["vpe_extract_ms"] = round(vpe3_ms, 1)
    all_reports.append(r_b2)
    _print_summary(r_b2)

  out_json = PROBE_DIR / "yoloe_v2_probe_report.json"
  out_json.write_text(json.dumps(all_reports, indent=2, ensure_ascii=False), encoding="utf-8")
  print(f"\n[DONE] Saved full v2 Text vs SAVPE report to {out_json}")


def _print_summary(rep: dict[str, Any]) -> None:
  print(
      f"  => ALL R@50={rep['overall_top1_recall_iou50_pct']:5.1f}% "
      f"(open={rep['overall_open_recall_iou50_pct']:5.1f}% | occ={rep['overall_occ_recall_iou50_pct']:5.1f}%) "
      f"mIoU={rep['overall_top1_miou']:.3f} | arm_FP={rep['arm_fp_any_count']} (as_yc={rep['arm_fp_as_yellow_cube_count']}) | "
      f"gpu_ms={rep['gpu_infer_mean_ms']}"
  )
  for bname in TARGET_BODIES:
    a = rep["per_class"][bname]["all_20"]
    o = rep["per_class"][bname]["occluded_10"]
    print(
        f"     {bname:14s}: all R@50={a['top1_recall_iou50_pct']:5.1f}% mIoU={a['top1_miou_all']:.3f} conf={a['mean_conf']:.2f} | "
        f"occ R@50={o['top1_recall_iou50_pct']:5.1f}% mIoU={o['top1_miou_all']:.3f}"
    )


if __name__ == "__main__":
  main()
