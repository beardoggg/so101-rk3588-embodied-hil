"""Convert split SmolVLA ONNX subgraphs to RK3588 `.rknn` (FP16 + W8A8/Mixed INT8).

Run inside WSL `rknn25` conda env (`rknn-toolkit2 2.5.0`):
  cd /tmp && ~/anaconda3/envs/rknn25/bin/python \
    /mnt/c/Users/kenny/Desktop/work/gemini_202612/so101_vla_hil/smolvla_rknn/02_convert_rknn.py \
    --onnx_dir <export_dir> --out_dir <rknn_dir> --precision both

Strategy (informed by W6/W7 RK3588 memory & 3-core pinning measurements):
- Target platform: `rk3588`
- Vision Encoder: folds `(rgb - 127.5) / 127.5` directly into RKNN `mean_values`/`std_values`
  so RK3588 C++ feeds raw `uint8` 512x512 RGB from libjpeg-turbo + RGA!
- Mixed precision for `action_expert_step`: uses FP16 baseline + optional W8A8/hybrid
  so Flow-Matching velocity outputs stay numerically stable (no action divergence).
- Logs exact build status, unsupported/CPU-fallback warnings, and `.rknn` file sizes.
"""

from __future__ import annotations

import argparse
import json
import pathlib
import time
import traceback

import numpy as np
from rknn.api import RKNN


def _make_dummy_calib_npy(out_dir: pathlib.Path, manifest: dict) -> dict[str, pathlib.Path]:
  """Creates tiny synthetic multi-input calibration .npy lists for prefix & expert smoke tests.

  Note: For final Week 3 INT8 quantization of the fine-tuned model, replace these with
  real intermediate activations dumped from the 150-episode dataset.
  """
  cal_dir = out_dir / "_calib_smoke"
  cal_dir.mkdir(parents=True, exist_ok=True)
  rng = np.random.default_rng(42)

  n_vis = manifest["n_vis_per_cam"]
  h_vlm = manifest["vlm_hidden_size"]
  l_lang = manifest["lang_len"]
  l_pref = manifest["l_prefix"]
  s_dim = manifest["max_state_dim"]
  a_dim = manifest["max_action_dim"]
  chunk = manifest["chunk_size"]
  h_exp = manifest["expert_hidden_size"]
  d_half = manifest.get("head_dim", 64) // 2
  kv_shape = tuple(manifest["kv_cache_shape"])

  # Load real static caches from task_static_cache.npz if available
  cache_npz = out_dir.parent / "onnx" / "task_static_cache.npz"
  cache = np.load(cache_npz) if cache_npz.exists() else None

  # Prefix calibration list (7 pure-float32 inputs per line)
  pref_lines = []
  for i in range(4):
    tid = i % 3
    p_top = cal_dir / f"p_top_{i}.npy"
    p_wri = cal_dir / f"p_wri_{i}.npy"
    p_lng = cal_dir / f"p_lng_{i}.npy"
    p_st = cal_dir / f"p_st_{i}.npy"
    p_ab = cal_dir / f"p_ab_{i}.npy"
    p_rc = cal_dir / f"p_rc_{i}.npy"
    p_rs = cal_dir / f"p_rs_{i}.npy"
    np.save(p_top, rng.normal(0, 0.5, (1, n_vis, h_vlm)).astype(np.float32))
    np.save(p_wri, rng.normal(0, 0.5, (1, n_vis, h_vlm)).astype(np.float32))
    np.save(p_lng, cache["lang_tokens"][tid:tid+1] if cache is not None else rng.normal(0, 0.5, (1, l_lang, h_vlm)).astype(np.float32))
    np.save(p_st, rng.uniform(-1, 1, (1, s_dim)).astype(np.float32))
    np.save(p_ab, cache["pref_bias"][tid:tid+1] if cache is not None else np.zeros((1, 1, l_pref, l_pref), dtype=np.float32))
    np.save(p_rc, cache["rope_cos_pref"][tid:tid+1] if cache is not None else np.ones((1, l_pref, 1, d_half), dtype=np.float32))
    np.save(p_rs, cache["rope_sin_pref"][tid:tid+1] if cache is not None else np.zeros((1, l_pref, 1, d_half), dtype=np.float32))
    pref_lines.append(f"{p_top} {p_wri} {p_lng} {p_st} {p_ab} {p_rc} {p_rs}")
  pref_list = cal_dir / "prefix_calib.txt"
  pref_list.write_text("\n".join(pref_lines) + "\n", encoding="utf-8")

  # Expert calibration list (8 pure-float32 inputs per line)
  exp_lines = []
  for i in range(4):
    tid = i % 3
    e_xt = cal_dir / f"e_xt_{i}.npy"
    e_te = cal_dir / f"e_te_{i}.npy"
    e_k = cal_dir / f"e_k_{i}.npy"
    e_v = cal_dir / f"e_v_{i}.npy"
    e_sb = cal_dir / f"e_sb_{i}.npy"
    e_cb = cal_dir / f"e_cb_{i}.npy"
    e_rc = cal_dir / f"e_rc_{i}.npy"
    e_rs = cal_dir / f"e_rs_{i}.npy"
    np.save(e_xt, rng.normal(0, 1.0, (1, chunk, a_dim)).astype(np.float32))
    np.save(e_te, cache["time_table"][i:i+1] if cache is not None else rng.normal(0, 0.7, (1, h_exp)).astype(np.float32))
    np.save(e_k, rng.normal(0, 0.5, kv_shape).astype(np.float32))
    np.save(e_v, rng.normal(0, 0.5, kv_shape).astype(np.float32))
    np.save(e_sb, cache["self_bias"][tid:tid+1] if cache is not None else np.zeros((1, 1, chunk, l_pref + chunk), dtype=np.float32))
    np.save(e_cb, cache["cross_bias"][tid:tid+1] if cache is not None else np.zeros((1, 1, chunk, l_pref), dtype=np.float32))
    np.save(e_rc, cache["rope_cos_self"][tid:tid+1] if cache is not None else np.ones((1, chunk, 1, d_half), dtype=np.float32))
    np.save(e_rs, cache["rope_sin_self"][tid:tid+1] if cache is not None else np.zeros((1, chunk, 1, d_half), dtype=np.float32))
    exp_lines.append(f"{e_xt} {e_te} {e_k} {e_v} {e_sb} {e_cb} {e_rc} {e_rs}")
  exp_list = cal_dir / "expert_calib.txt"
  exp_list.write_text("\n".join(exp_lines) + "\n", encoding="utf-8")

  return {"vlm_prefix": pref_list, "action_expert_step": exp_list}


def convert_one(
    name: str,
    onnx_path: pathlib.Path,
    out_rknn: pathlib.Path,
    *,
    do_quant: bool,
    quant_dtype: str = "w8a8",
    calib_txt: pathlib.Path | None = None,
    is_vision: bool = False,
) -> dict:
  """Converts a single ONNX subgraph to RK3588 .rknn and returns diagnostic report."""
  t0 = time.perf_counter()
  rknn = RKNN(verbose=False)
  try:
    cfg_kwargs = {
        "target_platform": "rk3588",
        "optimization_level": 3,
        "float_dtype": "float16",
        # Avoid RKNN 2.5.0 IRGraph.remove_node KeyError when GQA Concat repeats the same Reshape output
        "disable_rules": ["reduce_reshape_op_around_concat"],
    }
    if is_vision:
      # Fold SigLIP normalization (rgb - 127.5) / 127.5 directly into NPU input!
      cfg_kwargs["mean_values"] = [[127.5, 127.5, 127.5]]
      cfg_kwargs["std_values"] = [[127.5, 127.5, 127.5]]
    if do_quant:
      cfg_kwargs["quantized_dtype"] = quant_dtype

    ret = rknn.config(**cfg_kwargs)
    if ret != 0:
      return {"name": name, "ok": False, "stage": "config", "ret": ret}

    ret = rknn.load_onnx(model=str(onnx_path))
    if ret != 0:
      return {"name": name, "ok": False, "stage": "load_onnx", "ret": ret}

    ret = rknn.build(
        do_quantization=do_quant,
        dataset=str(calib_txt) if (do_quant and calib_txt is not None) else None,
    )
    if ret != 0:
      return {"name": name, "ok": False, "stage": "build", "ret": ret}

    out_rknn.parent.mkdir(parents=True, exist_ok=True)
    ret = rknn.export_rknn(str(out_rknn))
    if ret != 0:
      return {"name": name, "ok": False, "stage": "export_rknn", "ret": ret}

    return {
        "name": name,
        "ok": True,
        "precision": quant_dtype if do_quant else "fp16",
        "rknn_path": str(out_rknn),
        "size_mb": round(out_rknn.stat().st_size / (1024 * 1024), 2),
        "build_s": round(time.perf_counter() - t0, 2),
    }
  except Exception as exc:
    return {
        "name": name,
        "ok": False,
        "stage": "exception",
        "error": f"{type(exc).__name__}: {exc}",
        "traceback": traceback.format_exc(limit=4),
    }
  finally:
    rknn.release()


def main() -> None:
  parser = argparse.ArgumentParser()
  parser.add_argument("--onnx_dir", type=str, required=True)
  parser.add_argument("--out_dir", type=str, required=True)
  parser.add_argument("--precision", choices=["fp16", "int8", "both"], default="both")
  parser.add_argument("--only", type=str, default="", help="Optional comma-separated subgraph names to convert")
  args = parser.parse_args()

  onnx_dir = pathlib.Path(args.onnx_dir)
  out_dir = pathlib.Path(args.out_dir)
  out_dir.mkdir(parents=True, exist_ok=True)

  manifest = json.loads((onnx_dir / "export_manifest.json").read_text(encoding="utf-8"))
  calib_vis = onnx_dir / "calib_images" / "calib_list.txt"
  smoke_calibs = _make_dummy_calib_npy(out_dir, manifest)

  subgraphs = [
      ("vision_encoder", onnx_dir / "vision_encoder.onnx", True, calib_vis if calib_vis.exists() else None),
      ("vlm_prefix", onnx_dir / "vlm_prefix.onnx", False, smoke_calibs["vlm_prefix"]),
      ("action_expert_step", onnx_dir / "action_expert_step.onnx", False, smoke_calibs["action_expert_step"]),
  ]
  only_set = {s.strip() for s in args.only.split(",") if s.strip()}

  results = []
  precisions = ["fp16", "int8"] if args.precision == "both" else [args.precision]

  for prec in precisions:
    for name, onnx_path, is_vis, cal_txt in subgraphs:
      do_quant = prec == "int8"
      q_dtype = "w8a8" if not is_vis else "asymmetric_quantized-8"
      out_rknn = out_dir / f"{name}_{prec}_rk3588.rknn"
      if only_set and name not in only_set:
        if out_rknn.exists():
          results.append({
              "name": name,
              "ok": True,
              "precision": q_dtype if do_quant else "fp16",
              "rknn_path": str(out_rknn),
              "size_mb": round(out_rknn.stat().st_size / (1024 * 1024), 2),
              "reused": True,
          })
        continue
      if not onnx_path.exists():
        results.append({"name": name, "precision": prec, "ok": False, "stage": "missing_onnx"})
        continue
      print(f"\n[rknn] Converting {name} ({prec}) -> {out_rknn.name} ...")
      res = convert_one(
          name,
          onnx_path,
          out_rknn,
          do_quant=do_quant,
          quant_dtype=q_dtype,
          calib_txt=cal_txt,
          is_vision=is_vis,
      )
      results.append(res)
      print(json.dumps(res, indent=2))

  def _size(name: str, prec: str) -> float:
    for r in results:
      if r.get("ok") and r.get("name") == name and r.get("precision") == prec:
        return float(r.get("size_mb", 0.0))
    return 0.0

  # Mixed precision: vision_encoder (INT8) + vlm_prefix (W8A8) + action_expert_step (FP16)
  vis_int8_mb = _size("vision_encoder", "asymmetric_quantized-8")
  pref_int8_mb = _size("vlm_prefix", "w8a8")
  exp_fp16_mb = _size("action_expert_step", "fp16")
  mixed_ok = vis_int8_mb > 0 and pref_int8_mb > 0 and exp_fp16_mb > 0

  report = {
      "target_platform": "rk3588",
      "memory_budget_mb": 2500,
      "conversions": results,
      "total_fp16_mb": round(
          sum(r.get("size_mb", 0.0) for r in results if r.get("ok") and r.get("precision") == "fp16"), 2
      ),
      "total_mixed_vis_pref_int8_expert_fp16_mb": (
          round(vis_int8_mb + pref_int8_mb + exp_fp16_mb, 2) if mixed_ok else None
      ),
      "total_mixed_note": "vision_encoder(INT8) + vlm_prefix(W8A8) + action_expert_step(FP16)",
      "total_int8_mb": round(
          sum(r.get("size_mb", 0.0) for r in results if r.get("ok") and r.get("precision") != "fp16"), 2
      ),
  }
  (out_dir / "rknn_conversion_report.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
  print("\n=== RKNN CONVERSION SUMMARY ===")
  print(json.dumps(report, indent=2))


if __name__ == "__main__":
  main()
