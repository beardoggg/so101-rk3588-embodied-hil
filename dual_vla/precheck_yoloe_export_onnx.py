"""Export RepRTA/SAVPE-folded YOLOE-26s-seg & YOLOE-11s-seg to static ONNX (512x512) for RKNN pre-check.

Run inside WSL `conda:train`:
  cd /tmp && ~/anaconda3/envs/train/bin/python \
    /mnt/c/Users/kenny/Desktop/work/gemini_202612/so101_vla_hil/dual_vla/precheck_yoloe_export_onnx.py
"""

from __future__ import annotations

import json
import pathlib
import shutil
import traceback

import onnx
import torch
from ultralytics import YOLOE

DUAL_DIR = pathlib.Path(__file__).resolve().parent
PROBE_DIR = DUAL_DIR / "audit_out" / "yoloe_probe_v2"
WEIGHTS_DIR = DUAL_DIR / "audit_out" / "yoloe_weights"
OUT_DIR = DUAL_DIR / "audit_out" / "yoloe_rknn_precheck"


def export_one(mname: str) -> dict:
  pt_path = WEIGHTS_DIR / mname
  stem = mname.replace(".pt", "")
  vpe_pack = torch.load(PROBE_DIR / f"vpe3_{stem}.pt", map_location="cpu", weights_only=False)
  vpe = vpe_pack["vpe"]
  names = vpe_pack["names"]

  OUT_DIR.mkdir(parents=True, exist_ok=True)
  dst_onnx = OUT_DIR / f"{stem}_savpe3_512.onnx"

  try:
    model = YOLOE(str(pt_path))
    model.set_classes(names, vpe)
    # Export static 1x3x512x512 ONNX (opset 12 preferred by RKNN-Toolkit2; simplify=True)
    exported = model.export(
        format="onnx",
        imgsz=512,
        opset=12,
        simplify=True,
        dynamic=False,
        device="cpu",
    )
    exp_path = pathlib.Path(str(exported))
    shutil.copy2(str(exp_path), str(dst_onnx))
    if exp_path.resolve() != dst_onnx.resolve():
      try:
        exp_path.unlink()
      except OSError:
        pass

    # Inspect exported ONNX ops, inputs, outputs
    om = onnx.load(str(dst_onnx))
    op_counts: dict[str, int] = {}
    for n in om.graph.node:
      op_counts[n.op_type] = op_counts.get(n.op_type, 0) + 1
    inputs = [
        {"name": i.name, "shape": [d.dim_value for d in i.type.tensor_type.shape.dim]}
        for i in om.graph.input
    ]
    outputs = [
        {"name": o.name, "shape": [d.dim_value for d in o.type.tensor_type.shape.dim]}
        for o in om.graph.output
    ]
    return {
        "model_name": mname,
        "ok": True,
        "onnx_path": str(dst_onnx),
        "size_mb": round(dst_onnx.stat().st_size / 1048576.0, 2),
        "inputs": inputs,
        "outputs": outputs,
        "unique_ops": sorted(op_counts.keys()),
        "suspicious_ops": [
            op for op in ("TopK", "NonMaxSuppression", "GatherND", "ScatterND", "Einsum", "Loop", "If")
            if op in op_counts
        ],
    }
  except Exception as exc:
    return {
        "model_name": mname,
        "ok": False,
        "error": f"{type(exc).__name__}: {exc}",
        "traceback": traceback.format_exc(limit=4),
    }


def main() -> None:
  results = []
  for mname in ("yoloe-26s-seg.pt", "yoloe-11s-seg.pt"):
    print(f"\n[onnx] Exporting {mname} (SAVPE 3-shot folded, 512x512) ...", flush=True)
    res = export_one(mname)
    results.append(res)
    print(json.dumps(res, indent=2))
  (OUT_DIR / "onnx_export_report.json").write_text(json.dumps(results, indent=2), encoding="utf-8")


if __name__ == "__main__":
  main()
