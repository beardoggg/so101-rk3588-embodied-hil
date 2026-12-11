"""Stage A Step 1: Export Fine-Tuned SmolVLA v4 (`so101_smolvla_450_paired_20k`) to Pure-NPU 4D ONNX
+ C++ Binary Static Cache (`smolvla_v4_assets.bin`) + End-to-End 5-Step Verification Sample.

Run inside WSL `conda:lerobot_export`:
  cd /tmp && /home/kenny/anaconda3/envs/lerobot_export/bin/python \
    /mnt/c/Users/kenny/Desktop/work/gemini_202612/so101_vla_hil/smolvla_v4_rknn/export_v4_onnx.py
"""

from __future__ import annotations

import json
import math
import pathlib
import struct
import sys
import time
from typing import Any

import numpy as np
import onnx
import onnxruntime as ort
import torch
from safetensors.torch import load_file as load_safetensors
from transformers import AutoTokenizer

OUT_ROOT = pathlib.Path(__file__).resolve().parent
ROOT_DIR = OUT_ROOT.parent
sys.path.insert(0, str(ROOT_DIR))
sys.path.insert(0, str(ROOT_DIR / "smolvla_rknn"))

import importlib.util

_spec = importlib.util.spec_from_file_location("exp01", str(ROOT_DIR / "smolvla_rknn" / "01_export_smolvla_onnx.py"))
exp01 = importlib.util.module_from_spec(_spec)
assert _spec is not None and _spec.loader is not None
_spec.loader.exec_module(exp01)


def _rms_norm_npu_fp16_safe(x: torch.Tensor, norm_mod: torch.nn.Module) -> torch.Tensor:
  """Overflow-proof Pure-NPU FP16 RMSNorm.

  In SmolVLA VLM Prefix (dim=960), visual tokens scaled by sqrt(960) reach |x| ~ 2200,
  so x*x (~4.8e6) and sum(x^2) (~5.1e7) overflow IEEE FP16 max (65504) on RK3588 NPU.
  Pre-scaling by 1/32 + 2-stage mean over [120, 8] keeps intermediate squares <= 4,800
  and every reduction sum <= 15,000 << 65,504 while keeping state_emb variance (~1e-4)
  strictly in normal FP16 range (PyTorch FP16 E2E error: 0.00025 rad / 0.014 deg, cos=1.000000).
  """
  eps = float(getattr(norm_mod, "variance_epsilon", getattr(norm_mod, "eps", 1e-6)))
  d_last = int(x.shape[-1])
  if d_last == 960:
    b, l, _ = x.shape
    xs = x * (1.0 / 32.0)
    sq = (xs * xs).reshape(b, l, 120, 8)
    m1 = sq.mean(dim=-1)
    var = m1.mean(dim=-1, keepdim=True)
    return xs * torch.rsqrt(var + 1e-7) * norm_mod.weight
  var = (x * x).mean(dim=-1, keepdim=True)
  return x * torch.rsqrt(var + eps) * norm_mod.weight


exp01._rms_norm_npu = _rms_norm_npu_fp16_safe

CKPT_DIR = ROOT_DIR / "checkpoints" / "so101_smolvla_450_paired_20k"
ONNX_DIR = OUT_ROOT / "onnx"

TASKS = exp01.TASKS  # exact 3 fixed instructions


def _load_norm_stats(ckpt_dir: pathlib.Path) -> dict[str, np.ndarray]:
  pre = load_safetensors(str(ckpt_dir / "policy_preprocessor_step_5_normalizer_processor.safetensors"))
  post = load_safetensors(str(ckpt_dir / "policy_postprocessor_step_0_unnormalizer_processor.safetensors"))
  return {
      "state_mean": pre["observation.state.mean"].detach().cpu().numpy().astype(np.float32).reshape(6),
      "state_std": pre["observation.state.std"].detach().cpu().numpy().astype(np.float32).reshape(6),
      "action_mean": post["action.mean"].detach().cpu().numpy().astype(np.float32).reshape(6),
      "action_std": post["action.std"].detach().cpu().numpy().astype(np.float32).reshape(6),
  }


def main() -> None:
  t0 = time.perf_counter()
  ONNX_DIR.mkdir(parents=True, exist_ok=True)

  from lerobot.policies.factory import make_pre_post_processors
  from lerobot.policies.smolvla.modeling_smolvla import SmolVLAPolicy

  print(f"[v4-export] Loading {CKPT_DIR} in FP32 CPU...", flush=True)
  policy = SmolVLAPolicy.from_pretrained(str(CKPT_DIR))
  policy.eval().to("cpu", dtype=torch.float32)

  pre_overrides = {
      "device_processor": {"device": "cpu"},
      "rename_observations_processor": {
          "rename_map": {
              "observation.images.top_cam": "observation.images.camera1",
              "observation.images.wrist_cam": "observation.images.camera2",
          }
      },
  }
  preprocessor, postprocessor = make_pre_post_processors(
      policy.config, pretrained_path=str(CKPT_DIR), preprocessor_overrides=pre_overrides
  )

  norm_stats = _load_norm_stats(CKPT_DIR)
  print("[v4-export] Loaded exact MEAN_STD norm stats:", {k: np.round(v, 4).tolist() for k, v in norm_stats.items()}, flush=True)

  flow = policy.model
  vwe = flow.vlm_with_expert
  cfg = policy.config

  chunk_size = int(cfg.chunk_size)       # 50
  max_state_dim = int(cfg.max_state_dim) # 32
  max_action_dim = int(cfg.max_action_dim) # 32
  h_vlm = int(vwe.config.text_config.hidden_size)  # 960
  h_exp = int(vwe.expert_hidden_size)              # 720
  head_dim = int(vwe.config.text_config.head_dim)  # 64
  lang_len = int(cfg.tokenizer_max_length)         # 48
  scale_vlm = math.sqrt(h_vlm)

  tokenizer = AutoTokenizer.from_pretrained(cfg.vlm_model_name)

  vis_mod = exp01.VisionEncoderWrapper(vwe).eval()
  pref_mod = exp01.VlmPrefixNpuWrapper(flow).eval()
  exp_mod = exp01.ActionExpertNpuWrapper(flow, chunk_size=chunk_size).eval()

  # 1. Build static language/RoPE/bias caches for all 3 instructions
  dummy_img = torch.randn(1, 3, 512, 512, dtype=torch.float32)
  with torch.no_grad():
    vis_out = vis_mod(dummy_img)
  n_vis = int(vis_out.shape[1])  # 64

  task_embs, task_pref_bias, task_rc_p, task_rs_p = [], [], [], []
  task_self_bias, task_cross_bias, task_rc_s, task_rs_s = [], [], [], []
  task0_debug = None

  with torch.no_grad():
    for tid, task_str in enumerate(TASKS):
      tok = tokenizer(
          [task_str + "\n"],
          padding="max_length",
          truncation=True,
          max_length=lang_len,
          return_tensors="pt",
      )
      emb = vwe.embed_language_tokens(tok["input_ids"]).to(torch.float32) * scale_vlm
      lmask_bool = tok["attention_mask"].to(torch.bool)
      sc = exp01.build_task_static_caches(lmask_bool, n_vis, chunk_size, head_dim)
      task_embs.append(emb.numpy().astype(np.float32))
      task_pref_bias.append(sc["pref_bias"].numpy().astype(np.float32))
      task_rc_p.append(sc["rope_cos_pref"].numpy().astype(np.float32))
      task_rs_p.append(sc["rope_sin_pref"].numpy().astype(np.float32))
      task_self_bias.append(sc["self_bias"].numpy().astype(np.float32))
      task_cross_bias.append(sc["cross_bias"].numpy().astype(np.float32))
      task_rc_s.append(sc["rope_cos_self"].numpy().astype(np.float32))
      task_rs_s.append(sc["rope_sin_self"].numpy().astype(np.float32))
      if tid == 0:
        task0_debug = (emb, sc)

  time_table_10 = exp01.compute_sinusoidal_time_table(h_exp, num_steps=10, min_period=float(cfg.min_period), max_period=float(cfg.max_period))
  time_table_5 = exp01.compute_sinusoidal_time_table(h_exp, num_steps=5, min_period=float(cfg.min_period), max_period=float(cfg.max_period))
  time_table_3 = exp01.compute_sinusoidal_time_table(h_exp, num_steps=3, min_period=float(cfg.min_period), max_period=float(cfg.max_period))

  lang_tokens_arr = np.concatenate(task_embs, axis=0)          # [3, 48, 960]
  pref_bias_arr = np.concatenate(task_pref_bias, axis=0)       # [3, 1, 177, 177]
  rc_pref_arr = np.concatenate(task_rc_p, axis=0)              # [3, 177, 1, 32]
  rs_pref_arr = np.concatenate(task_rs_p, axis=0)              # [3, 177, 1, 32]
  self_bias_arr = np.concatenate(task_self_bias, axis=0)       # [3, 1, 50, 227]
  cross_bias_arr = np.concatenate(task_cross_bias, axis=0)     # [3, 1, 50, 177]
  rc_self_arr = np.concatenate(task_rc_s, axis=0)              # [3, 50, 1, 32]
  rs_self_arr = np.concatenate(task_rs_s, axis=0)              # [3, 50, 1, 32]

  # 2. Verify FULL END-TO-END 5-step Flow-Matching parity against unmodified LeRobot SmolVLAPolicy!
  rng = np.random.default_rng(12345)
  ref_top_u8 = rng.integers(20, 235, size=(512, 512, 3), dtype=np.uint8)
  ref_wrist_u8 = rng.integers(20, 235, size=(512, 512, 3), dtype=np.uint8)
  ref_qpos = np.array([0.05, -1.15, 0.85, 1.32, -1.55, 0.72], dtype=np.float32)
  ref_noise = torch.from_numpy(rng.normal(0.0, 1.0, size=(1, chunk_size, max_action_dim)).astype(np.float32))

  policy.config.num_steps = 5
  policy.model.config.num_steps = 5
  policy.reset()
  obs_ref = {
      "observation.images.top_cam": torch.from_numpy(ref_top_u8).permute(2, 0, 1).to(torch.float32) / 255.0,
      "observation.images.wrist_cam": torch.from_numpy(ref_wrist_u8).permute(2, 0, 1).to(torch.float32) / 255.0,
      "observation.state": torch.from_numpy(ref_qpos.copy()),
      "task": TASKS[0],
  }
  with torch.no_grad():
    batch_ref = preprocessor(obs_ref)
    chunk_norm_ref = policy.predict_action_chunk(batch_ref, noise=ref_noise.clone())[0]  # [50, 6]
    ref_actions_rad = np.stack([postprocessor(chunk_norm_ref[i:i+1]).numpy().reshape(-1) for i in range(chunk_size)], axis=0).astype(np.float32)

    # Now run our 3 pure-NPU wrappers end-to-end with exact same inputs!
    top_f = (torch.from_numpy(ref_top_u8).permute(2, 0, 1).unsqueeze(0).to(torch.float32) - 127.5) / 127.5
    wrist_f = (torch.from_numpy(ref_wrist_u8).permute(2, 0, 1).unsqueeze(0).to(torch.float32) - 127.5) / 127.5
    top_tok = vis_mod(top_f)
    wrist_tok = vis_mod(wrist_f)
    st32 = np.zeros((1, max_state_dim), dtype=np.float32)
    st32[0, :6] = (ref_qpos - norm_stats["state_mean"]) / (norm_stats["state_std"] + 1e-8)
    emb0, sc0 = task0_debug
    kv_k, kv_v = pref_mod(top_tok, wrist_tok, emb0, torch.from_numpy(st32), sc0["pref_bias"], sc0["rope_cos_pref"], sc0["rope_sin_pref"])
    xt = ref_noise.clone()
    dt = -1.0 / 5.0
    for s_i in range(5):
      vt = exp_mod(xt, torch.from_numpy(time_table_5[s_i:s_i+1]), kv_k, kv_v, sc0["self_bias"], sc0["cross_bias"], sc0["rope_cos_self"], sc0["rope_sin_self"])
      xt = xt + dt * vt
    npu_actions_rad = xt[0, :, :6].numpy() * (norm_stats["action_std"] + 1e-8) + norm_stats["action_mean"]

  e2e_max_err = float(np.max(np.abs(npu_actions_rad - ref_actions_rad)))
  e2e_mean_err = float(np.mean(np.abs(npu_actions_rad - ref_actions_rad)))
  print(f"[v4-verify] End-to-End 5-step Pure-NPU vs LeRobot SmolVLAPolicy: mean_l1={e2e_mean_err:.2e} rad, max_abs={e2e_max_err:.2e} rad", flush=True)
  assert e2e_max_err < 1e-3, f"E2E parity failed: {e2e_max_err}"

  # 3. Export all 3 static pure-NPU ONNX subgraphs
  vis_onnx = ONNX_DIR / "vision_encoder.onnx"
  exp01._export_onnx(vis_mod, (top_f,), vis_onnx, ["pixel_values"], ["img_tokens"], 17)
  print(f"[v4-export] Saved {vis_onnx.name} ({vis_onnx.stat().st_size / 1e6:.1f} MB)", flush=True)

  pref_onnx = ONNX_DIR / "vlm_prefix.onnx"
  exp01._export_onnx(
      pref_mod,
      (top_tok, wrist_tok, emb0, torch.from_numpy(st32), sc0["pref_bias"], sc0["rope_cos_pref"], sc0["rope_sin_pref"]),
      pref_onnx,
      ["top_tokens", "wrist_tokens", "lang_tokens", "state_32", "attn_bias", "rope_cos", "rope_sin"],
      ["kv_keys", "kv_vals"],
      17,
  )
  print(f"[v4-export] Saved {pref_onnx.name} ({pref_onnx.stat().st_size / 1e6:.1f} MB)", flush=True)

  exp_onnx = ONNX_DIR / "action_expert_step.onnx"
  exp01._export_onnx(
      exp_mod,
      (ref_noise, torch.from_numpy(time_table_5[0:1]), kv_k, kv_v, sc0["self_bias"], sc0["cross_bias"], sc0["rope_cos_self"], sc0["rope_sin_self"]),
      exp_onnx,
      ["x_t", "time_emb", "kv_keys", "kv_vals", "self_attn_bias", "cross_attn_bias", "rope_cos_self", "rope_sin_self"],
      ["v_t"],
      17,
  )
  print(f"[v4-export] Saved {exp_onnx.name} ({exp_onnx.stat().st_size / 1e6:.1f} MB)", flush=True)

  # 4. Verify ONNX hygiene & ORT end-to-end 5-step parity!
  forbidden = {"CumSum", "ReduceMin", "ScatterND", "Where", "ConstantOfShape", "Equal", "And", "LessOrEqual", "Sin", "Cos"}
  for p in (vis_onnx, pref_onnx, exp_onnx):
    gm = onnx.load(str(p), load_external_data=False)
    bad = sorted({n.op_type for n in gm.graph.node} & forbidden)
    assert not bad, f"{p.name} has forbidden ops: {bad}"

  s_vis = ort.InferenceSession(str(vis_onnx), providers=["CPUExecutionProvider"])
  s_pref = ort.InferenceSession(str(pref_onnx), providers=["CPUExecutionProvider"])
  s_exp = ort.InferenceSession(str(exp_onnx), providers=["CPUExecutionProvider"])
  ot = s_vis.run(None, {"pixel_values": top_f.numpy()})[0]
  ow = s_vis.run(None, {"pixel_values": wrist_f.numpy()})[0]
  ok_kv, ov_kv = s_pref.run(None, {
      "top_tokens": ot, "wrist_tokens": ow, "lang_tokens": lang_tokens_arr[0:1],
      "state_32": st32, "attn_bias": pref_bias_arr[0:1], "rope_cos": rc_pref_arr[0:1], "rope_sin": rs_pref_arr[0:1],
  })
  oxt = ref_noise.numpy().copy()
  for s_i in range(5):
    ovt = s_exp.run(None, {
        "x_t": oxt, "time_emb": time_table_5[s_i:s_i+1], "kv_keys": ok_kv, "kv_vals": ov_kv,
        "self_attn_bias": self_bias_arr[0:1], "cross_attn_bias": cross_bias_arr[0:1],
        "rope_cos_self": rc_self_arr[0:1], "rope_sin_self": rs_self_arr[0:1],
    })[0]
    oxt = oxt + (-0.2) * ovt
  ort_actions_rad = oxt[0, :, :6] * (norm_stats["action_std"] + 1e-8) + norm_stats["action_mean"]
  ort_e2e_max = float(np.max(np.abs(ort_actions_rad - ref_actions_rad)))
  ort_e2e_l1 = float(np.mean(np.abs(ort_actions_rad - ref_actions_rad)))
  print(f"[v4-verify] End-to-End 5-step ORT vs PyTorch: mean_l1={ort_e2e_l1:.2e} rad, max_abs={ort_e2e_max:.2e} rad", flush=True)
  assert ort_e2e_max < 1e-3, f"ORT E2E mismatch: {ort_e2e_max}"

  # 5. Save flat little-endian C++ binary assets bundle (`smolvla_v4_assets.bin`)
  # Fixed layout: magic 'SV4A' (4B), then contiguous float32 arrays in exact deterministic order!
  assets_bin = ONNX_DIR / "smolvla_v4_assets.bin"
  with open(assets_bin, "wb") as f:
    f.write(b"SV4A")
    for arr in (
        norm_stats["state_mean"],
        norm_stats["state_std"],
        norm_stats["action_mean"],
        norm_stats["action_std"],
        lang_tokens_arr,
        pref_bias_arr,
        rc_pref_arr,
        rs_pref_arr,
        self_bias_arr,
        cross_bias_arr,
        rc_self_arr,
        rs_self_arr,
        time_table_10,
        time_table_5,
        time_table_3,
    ):
      f.write(np.ascontiguousarray(arr, dtype="<f4").tobytes())

  # Save C++ silicon end-to-end verification binary (`smolvla_v4_verify_e2e.bin`)
  verify_bin = ONNX_DIR / "smolvla_v4_verify_e2e.bin"
  with open(verify_bin, "wb") as f:
    f.write(b"SV4V")
    f.write(np.ascontiguousarray(ref_top_u8, dtype=np.uint8).tobytes())
    f.write(np.ascontiguousarray(ref_wrist_u8, dtype=np.uint8).tobytes())
    f.write(np.ascontiguousarray(ref_qpos, dtype="<f4").tobytes())
    f.write(np.ascontiguousarray(ref_noise.numpy()[0], dtype="<f4").tobytes())
    f.write(np.ascontiguousarray(ref_actions_rad, dtype="<f4").tobytes())

  # Save npz too for Python inspection
  np.savez(
      ONNX_DIR / "task_static_cache.npz",
      tasks=np.array(TASKS),
      lang_tokens=lang_tokens_arr,
      pref_bias=pref_bias_arr,
      rope_cos_pref=rc_pref_arr,
      rope_sin_pref=rs_pref_arr,
      self_bias=self_bias_arr,
      cross_bias=cross_bias_arr,
      rope_cos_self=rc_self_arr,
      rope_sin_self=rs_self_arr,
      time_table=time_table_10,
      time_table_5=time_table_5,
      time_table_3=time_table_3,
  )

  manifest = {
      "model_id": str(CKPT_DIR),
      "pure_npu_ops": True,
      "chunk_size": chunk_size,
      "num_steps_default": 5,
      "max_state_dim": max_state_dim,
      "max_action_dim": max_action_dim,
      "n_vis_per_cam": n_vis,
      "lang_len": lang_len,
      "l_prefix": 2 * n_vis + lang_len + 1,
      "vlm_hidden_size": h_vlm,
      "expert_hidden_size": h_exp,
      "head_dim": head_dim,
      "kv_cache_shape": list(kv_k.shape),
      "tasks": list(TASKS),
      "e2e_5step_torch_vs_npu_wrap": {"mean_l1_rad": e2e_mean_err, "max_abs_rad": e2e_max_err},
      "e2e_5step_torch_vs_ort": {"mean_l1_rad": ort_e2e_l1, "max_abs_rad": ort_e2e_max},
      "assets_bin_bytes": assets_bin.stat().st_size,
      "verify_bin_bytes": verify_bin.stat().st_size,
      "elapsed_s": round(time.perf_counter() - t0, 2),
  }
  (ONNX_DIR / "export_manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
  print("\n=== SMOLVLA V4 ONNX EXPORT SUMMARY ===")
  print(json.dumps(manifest, indent=2), flush=True)


if __name__ == "__main__":
  main()
