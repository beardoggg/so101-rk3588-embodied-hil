"""Pre-check YOLOE-26s-seg & YOLOE-11s-seg INT8 RKNN conversion in WSL `conda:rknn25`.

Verifies build success, output `.rknn` size, and scans full RKNN-Toolkit2 verbose logs
for ANY CPU fallback / unsupported operator warnings on target `rk3588`.
"""

from __future__ import annotations

import io
import json
import pathlib
import re
import sys
import time
import traceback
from contextlib import redirect_stderr, redirect_stdout

from rknn.api import RKNN

DUAL_DIR = pathlib.Path(__file__).resolve().parent
PROBE_DIR = DUAL_DIR / "audit_out" / "yoloe_probe_v2"
OUT_DIR = DUAL_DIR / "audit_out" / "yoloe_rknn_precheck"


def build_calib_list() -> pathlib.Path:
  frames = sorted((PROBE_DIR / "frames").glob("frame_*.png"))
  assert len(frames) >= 10, f"Expected 20 calibration frames in {PROBE_DIR / 'frames'}"
  calib_txt = OUT_DIR / "calib_20f.txt"
  calib_txt.write_text("\n".join(str(p) for p in frames) + "\n", encoding="utf-8")
  return calib_txt


def convert_and_check(stem: str, onnx_path: pathlib.Path, calib_txt: pathlib.Path) -> dict:
  out_rknn = OUT_DIR / f"{stem}_savpe3_512_int8_rk3588.rknn"
  log_path = OUT_DIR / f"{stem}_rknn_build.log"
  t0 = time.perf_counter()

  buf = io.StringIO()
  rknn = RKNN(verbose=True)
  stage = "init"
  try:
    with redirect_stdout(buf), redirect_stderr(buf):
      stage = "config"
      ret = rknn.config(
          mean_values=[[0, 0, 0]],
          std_values=[[255, 255, 255]],
          target_platform="rk3588",
          optimization_level=3,
          quantized_dtype="asymmetric_quantized-8",
          quantized_algorithm="normal",
          disable_rules=[
              "seperate_conv_rs_split",
              "fuse_exmatmul_add_mul_exsoftmax13_exmatmul_to_sdpa",
          ],
      )
      if ret != 0:
        raise RuntimeError(f"rknn.config returned {ret}")

      stage = "load_onnx"
      ret = rknn.load_onnx(model=str(onnx_path))
      if ret != 0:
        raise RuntimeError(f"rknn.load_onnx returned {ret}")

      stage = "build"
      ret = rknn.build(do_quantization=True, dataset=str(calib_txt))
      if ret != 0:
        raise RuntimeError(f"rknn.build returned {ret}")

      stage = "export_rknn"
      ret = rknn.export_rknn(str(out_rknn))
      if ret != 0:
        raise RuntimeError(f"rknn.export_rknn returned {ret}")

      stage = "done"
  except Exception as exc:
    log_text = buf.getvalue()
    log_path.write_text(log_text, encoding="utf-8")
    return {
        "model": stem,
        "ok": False,
        "failed_stage": stage,
        "error": f"{type(exc).__name__}: {exc}",
        "log_path": str(log_path),
        "elapsed_s": round(time.perf_counter() - t0, 2),
        "traceback": traceback.format_exc(limit=3),
    }
  finally:
    rknn.release()

  log_text = buf.getvalue()
  log_path.write_text(log_text, encoding="utf-8")

  # Scan build log for CPU fallback / unsupported op indicators
  fallback_lines = []
  for line in log_text.splitlines():
    low = line.lower()
    if any(kw in low for kw in ("fallback", "cpu op", "run on cpu", "not support", "unsupported", "ex_cpu")):
      fallback_lines.append(line.strip())

  # Also check if RKNN printed a target/op summary table with `CPU` column entries
  cpu_table_lines = [
      ln.strip() for ln in log_text.splitlines()
      if re.search(r"\bCPU\b", ln) and ("op" in ln.lower() or "layer" in ln.lower() or "target" in ln.lower() or "fallback" in ln.lower())
  ]
  all_warn = sorted(set(fallback_lines + cpu_table_lines))

  return {
      "model": stem,
      "ok": True,
      "rknn_path": str(out_rknn),
      "size_mb": round(out_rknn.stat().st_size / 1048576.0, 2),
      "elapsed_s": round(time.perf_counter() - t0, 2),
      "zero_cpu_fallback": len(all_warn) == 0,
      "cpu_fallback_warnings_count": len(all_warn),
      "cpu_fallback_warnings_sample": all_warn[:10],
      "log_path": str(log_path),
  }


def main() -> None:
  OUT_DIR.mkdir(parents=True, exist_ok=True)
  calib_txt = build_calib_list()
  reports = []
  for stem in ("yoloe-26s-seg", "yoloe-11s-seg"):
    onnx_path = OUT_DIR / f"{stem}_savpe3_512.onnx"
    if not onnx_path.exists():
      reports.append({"model": stem, "ok": False, "error": f"missing {onnx_path}"})
      continue
    print(f"\n[rknn25] Converting {onnx_path.name} -> RK3588 INT8 ...", flush=True)
    rep = convert_and_check(stem, onnx_path, calib_txt)
    reports.append(rep)
    print(json.dumps(rep, indent=2), flush=True)

  out_json = OUT_DIR / "yoloe_rknn_precheck.json"
  out_json.write_text(json.dumps(reports, indent=2), encoding="utf-8")
  print(f"\n[DONE] Saved RKNN pre-check report to {out_json}")


if __name__ == "__main__":
  main()
