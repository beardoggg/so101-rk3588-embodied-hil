"""Stage A Step 2: Convert SmolVLA v4 Pure-NPU ONNX -> RK3588 RKNN (`rknn25`, All-FP16 + 0-CPU-Fallback Scan).

Why All-FP16 for SmolVLA v4 on RK3588:
  - Previously verified on this exact board (`rk3588_smolvla_smoke_real.json`):
      * 0 CPU Fallback across all 3 subgraphs
      * 5-step Flow-Matching chunk = ~2,310 ms < 2,500 ms (50-step 20 Hz budget -> 0 underruns!)
      * VmHWM = ~1,177 MB (< 1.5 GB redline, ~2.5 GB headroom in 4 GB RAM, swap=0)
      * Zero INT8 quantization drift on Flow-Matching actions & zero `rknpu` INT8 Transformer stall!

Run inside WSL `conda:rknn25`:
  /home/kenny/anaconda3/envs/rknn25/bin/python -u \
    /mnt/c/Users/kenny/Desktop/work/gemini_202612/so101_vla_hil/smolvla_v4_rknn/convert_v4_rknn25.py
"""

from __future__ import annotations

import io
import json
import pathlib
import re
import time
import traceback
from contextlib import redirect_stderr, redirect_stdout

from rknn.api import RKNN

OUT_ROOT = pathlib.Path(__file__).resolve().parent
ONNX_DIR = OUT_ROOT / "onnx"
RKNN_DIR = OUT_ROOT / "rknn"


def scan_cpu_fallback(log_text: str) -> list[str]:
  warns = []
  for line in log_text.splitlines():
    low = line.lower()
    if any(kw in low for kw in ("fallback", "cpu op", "run on cpu", "not support", "unsupported", "ex_cpu")):
      warns.append(line.strip())
    elif re.search(r"\bCPU\b", line) and any(kw in low for kw in ("op", "layer", "target")):
      warns.append(line.strip())
  return sorted(set(warns))


def convert_fp16(name: str, onnx_path: pathlib.Path, out_rknn: pathlib.Path, is_vision: bool) -> dict:
  t0 = time.perf_counter()
  log_path = RKNN_DIR / f"{name}_fp16_build.log"
  buf = io.StringIO()
  rknn = RKNN(verbose=True)
  try:
    with redirect_stdout(buf), redirect_stderr(buf):
      cfg_kwargs = {
          "target_platform": "rk3588",
          "optimization_level": 3,
          "float_dtype": "float16",
          "disable_rules": ["reduce_reshape_op_around_concat"],
      }
      if is_vision:
        cfg_kwargs["mean_values"] = [[127.5, 127.5, 127.5]]
        cfg_kwargs["std_values"] = [[127.5, 127.5, 127.5]]
      assert rknn.config(**cfg_kwargs) == 0
      assert rknn.load_onnx(model=str(onnx_path)) == 0
      assert rknn.build(do_quantization=False) == 0
      assert rknn.export_rknn(str(out_rknn)) == 0
    log_text = buf.getvalue()
    log_path.write_text(log_text, encoding="utf-8")
    warns = scan_cpu_fallback(log_text)
    return {
        "name": name,
        "ok": True,
        "precision": "fp16",
        "rknn_path": str(out_rknn),
        "size_mb": round(out_rknn.stat().st_size / 1048576.0, 2),
        "zero_cpu_fallback": len(warns) == 0,
        "cpu_fallback_warnings": warns[:10],
        "build_s": round(time.perf_counter() - t0, 2),
    }
  except Exception as exc:
    log_path.write_text(buf.getvalue(), encoding="utf-8")
    return {"name": name, "ok": False, "error": str(exc), "tb": traceback.format_exc(limit=4)}
  finally:
    rknn.release()


def main() -> None:
  import sys
  only = set(sys.argv[1:])
  RKNN_DIR.mkdir(parents=True, exist_ok=True)
  rep_path = RKNN_DIR / "rknn_v4_report.json"
  prev = {}
  if rep_path.exists():
    try:
      for m in json.loads(rep_path.read_text(encoding="utf-8")).get("models", []):
        prev[m["name"]] = m
    except Exception:
      pass
  results = []
  for name, is_vis in (("vision_encoder", True), ("vlm_prefix", False), ("action_expert_step", False)):
    onnx_p = ONNX_DIR / f"{name}.onnx"
    rknn_p = RKNN_DIR / f"{name}_fp16_rk3588.rknn"
    if only and name not in only and name in prev and rknn_p.exists():
      print(f"\n[rknn25] Reusing unchanged {name} -> {rknn_p.name}", flush=True)
      results.append(prev[name])
      continue
    print(f"\n[rknn25] Converting SmolVLA v4 {name} (FP16) -> {rknn_p.name} ...", flush=True)
    rep = convert_fp16(name, onnx_p, rknn_p, is_vision=is_vis)
    results.append(rep)
    print(json.dumps(rep, indent=2), flush=True)

  summary = {
      "target_platform": "rk3588",
      "precision": "all_fp16",
      "total_disk_mb": round(sum(r.get("size_mb", 0.0) for r in results if r.get("ok")), 2),
      "all_zero_cpu_fallback": all(r.get("ok") and r.get("zero_cpu_fallback") for r in results),
      "models": results,
  }
  rep_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")
  print("\n=== SMOLVLA V4 RKNN25 SUMMARY ===")
  print(json.dumps(summary, indent=2), flush=True)


if __name__ == "__main__":
  main()
