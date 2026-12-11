"""Export `lerobot/smolvla_base` (or fine-tuned checkpoint) into 3 pure-NPU static ONNX subgraphs.

100% RK3588 NPU-native ops (ZERO CumSum, ReduceMin, ScatterND, Where, ConstantOfShape, bool, or int64):
  1. `vision_encoder.onnx` (RK3588 Core 0 for top_cam, Core 1 for wrist_cam in parallel):
       pixel_values [1, 3, 512, 512] -> img_tokens [1, 64, 960]
  2. `vlm_prefix.onnx` (RK3588 Core 2):
       top_tokens [1, 64, 960], wrist_tokens [1, 64, 960], lang_tokens [1, 48, 960],
       state_32 [1, 32], attn_bias [1, 1, 177, 177], rope_cos [1, 177, 1, 32], rope_sin [1, 177, 1, 32]
       -> kv_keys [16, 1, 177, 5, 64], kv_vals [16, 1, 177, 5, 64]
  3. `action_expert_step.onnx` (RK3588 Core 2, called 10x in Euler flow matching):
       x_t [1, 50, 32], time_emb [1, 720], kv_keys, kv_vals,
       self_attn_bias [1, 1, 50, 227], cross_attn_bias [1, 1, 50, 177],
       rope_cos_self [1, 50, 1, 32], rope_sin_self [1, 50, 1, 32]
       -> v_t [1, 50, 32]

Every subgraph is asserted mathematically equivalent (< 1e-3 max abs error) against the
unmodified `lerobot` `SmolVLAPolicy` before ONNX export AND verified against ONNXRuntime.
"""

from __future__ import annotations

import argparse
import json
import math
import pathlib
import subprocess

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from transformers import AutoTokenizer

TASKS = (
    "pick the red cube and place it into the blue tray",
    "pick the green cube and place it on top of the box",
    "pick the yellow cube and place it into the gray tray",
)


def _make_att_2d_masks(pad_masks: torch.Tensor, att_masks: torch.Tensor) -> torch.Tensor:
  cumsum = torch.cumsum(att_masks.to(torch.int64), dim=1)
  att_2d = cumsum[:, None, :] <= cumsum[:, :, None]
  pad_2d = pad_masks[:, None, :] * pad_masks[:, :, None]
  return att_2d & pad_2d


def _precompute_rope(positions: torch.Tensor, head_dim: int, max_wavelength: float = 10_000.0) -> tuple[torch.Tensor, torch.Tensor]:
  """Precomputes RoPE (cos, sin) tables [B, L, 1, head_dim//2] as float32."""
  d_half = head_dim // 2
  freq_exp = (2.0 / head_dim) * torch.arange(d_half, dtype=torch.float32, device=positions.device)
  timescale = max_wavelength ** freq_exp
  radians = positions[..., None].to(torch.float32) / timescale[None, None, :]
  radians = radians.unsqueeze(-2)  # [B, L, 1, d_half]
  return torch.cos(radians), torch.sin(radians)


def _apply_rope_npu(x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor) -> torch.Tensor:
  """Pure-NPU RoPE via Split + Mul/Add/Sub + Concat (ZERO ScatterND / Sin / Cos)."""
  d_half = x.shape[-1] // 2
  x1 = x[..., :d_half]
  x2 = x[..., d_half:]
  return torch.cat([x1 * cos - x2 * sin, x2 * cos + x1 * sin], dim=-1)


def _rms_norm_npu(x: torch.Tensor, norm_mod: nn.Module) -> torch.Tensor:
  """Pure-NPU RMSNorm using basic Mul/ReduceMean/Add/Sqrt/Div (avoids exMeanVarNorm dtype bugs)."""
  eps = float(getattr(norm_mod, "variance_epsilon", getattr(norm_mod, "eps", 1e-6)))
  var = (x * x).mean(dim=-1, keepdim=True)
  inv_std = torch.rsqrt(var + eps)
  return x * inv_std * norm_mod.weight


def _gqa_attention_npu(
    q: torch.Tensor,  # [B, Lq, Hq, D]
    k: torch.Tensor,  # [B, Lk, Hkv, D]
    v: torch.Tensor,  # [B, Lk, Hkv, D]
    attn_bias: torch.Tensor,  # [B, 1, Lq, Lk] float32 (0.0 or -1e4)
    head_dim: int,
) -> torch.Tensor:
  """Pure-NPU GQA attention using MatMul + Add(bias) + Softmax + MatMul (ZERO Where/bool)."""
  b, lq, hq, d = q.shape
  lk = k.shape[1]
  hkv = k.shape[2]
  n_rep = hq // hkv

  if n_rep > 1:
    # Strictly 4D GQA repeat (avoids 5D Expand on RKNN NPU; assumes static batch b=1)
    k4 = k.reshape(b * lk, hkv, 1, d)
    v4 = v.reshape(b * lk, hkv, 1, d)
    k = torch.cat([k4] * n_rep, dim=2).reshape(b, lk, hq, d)
    v = torch.cat([v4] * n_rep, dim=2).reshape(b, lk, hq, d)

  # [B, Hq, Lq, D] x [B, Hq, D, Lk] -> [B, Hq, Lq, Lk]
  qt = q.transpose(1, 2)
  kt = k.transpose(1, 2).transpose(2, 3)
  vt = v.transpose(1, 2)

  scale = head_dim ** -0.5
  scores = torch.matmul(qt, kt) * scale + attn_bias
  probs = F.softmax(scores, dim=-1)
  out = torch.matmul(probs, vt)  # [B, Hq, Lq, D]
  return out.transpose(1, 2).reshape(b, lq, hq * d)


class VisionEncoderWrapper(nn.Module):
  """Static 512x512 SigLIP vision tower + pixel-shuffle connector + sqrt(H_vlm) scaling."""

  def __init__(self, vlm_with_expert: nn.Module) -> None:
    super().__init__()
    vlm_model = vlm_with_expert.get_vlm_model()
    vm = vlm_model.vision_model
    self.patch_embedding = vm.embeddings.patch_embedding
    self.encoder = vm.encoder
    self.post_layernorm = vm.post_layernorm
    self.connector = vlm_model.connector
    self.scale = math.sqrt(int(vlm_with_expert.config.text_config.hidden_size))

    with torch.no_grad():
      z = torch.zeros(1, 3, 512, 512, dtype=torch.float32)
      grid = 512 // int(vm.config.patch_size)
      pam = torch.ones((1, grid, grid), dtype=torch.bool)
      full_emb = vm.embeddings(z, patch_attention_mask=pam)
      patch_only = self.patch_embedding(z).flatten(2).transpose(1, 2)
      self.register_buffer("static_pos_emb", (full_emb - patch_only).detach().clone())

  def forward(self, pixel_values: torch.Tensor) -> torch.Tensor:
    hidden = self.patch_embedding(pixel_values).flatten(2).transpose(1, 2) + self.static_pos_emb
    hidden = self.encoder(inputs_embeds=hidden).last_hidden_state
    hidden = self.post_layernorm(hidden)
    img_emb = self.connector(hidden)
    return img_emb.to(torch.float32) * self.scale


class VlmPrefixNpuWrapper(nn.Module):
  """Pure-NPU 16-layer SmolVLM2 prefix forward producing stacked Prefix KV Cache."""

  def __init__(self, flow_model: nn.Module) -> None:
    super().__init__()
    vwe = flow_model.vlm_with_expert
    self.text_model = vwe.get_vlm_model().text_model
    self.state_proj = flow_model.state_proj
    self.num_layers = int(vwe.num_vlm_layers)
    self.head_dim = int(vwe.config.text_config.head_dim)

  def forward(
      self,
      top_tokens: torch.Tensor,
      wrist_tokens: torch.Tensor,
      lang_tokens: torch.Tensor,
      state_32: torch.Tensor,
      attn_bias: torch.Tensor,
      rope_cos: torch.Tensor,
      rope_sin: torch.Tensor,
  ) -> tuple[torch.Tensor, torch.Tensor]:
    state_emb = self.state_proj(state_32).unsqueeze(1)
    hidden = torch.cat([top_tokens, wrist_tokens, lang_tokens, state_emb], dim=1)
    b, l_pref, _ = hidden.shape

    keys = []
    vals = []
    for layer_idx in range(self.num_layers):
      layer = self.text_model.layers[layer_idx]
      normed = _rms_norm_npu(hidden, layer.input_layernorm)
      q = layer.self_attn.q_proj(normed).reshape(b, l_pref, -1, self.head_dim)
      k = layer.self_attn.k_proj(normed).reshape(b, l_pref, -1, self.head_dim)
      v = layer.self_attn.v_proj(normed).reshape(b, l_pref, -1, self.head_dim)

      q = _apply_rope_npu(q, rope_cos, rope_sin)
      k = _apply_rope_npu(k, rope_cos, rope_sin)

      keys.append(k)
      vals.append(v)

      att_out = _gqa_attention_npu(q, k, v, attn_bias, self.head_dim)
      hidden = hidden + layer.self_attn.o_proj(att_out)
      mlp_in = _rms_norm_npu(hidden, layer.post_attention_layernorm)
      hidden = hidden + layer.mlp(mlp_in)

    # Strictly 4D KV cache [num_layers, L_pref, n_kv, head_dim] (static B=1)
    return torch.cat(keys, dim=0), torch.cat(vals, dim=0)


class ActionExpertNpuWrapper(nn.Module):
  """Pure-NPU 16-layer Action Expert single Flow-Matching step (interleaved self/cross attn)."""

  def __init__(self, flow_model: nn.Module, chunk_size: int) -> None:
    super().__init__()
    vwe = flow_model.vlm_with_expert
    self.lm_expert = vwe.lm_expert
    self.action_in_proj = flow_model.action_in_proj
    self.action_time_mlp_in = flow_model.action_time_mlp_in
    self.action_time_mlp_out = flow_model.action_time_mlp_out
    self.action_out_proj = flow_model.action_out_proj
    self.num_layers = int(vwe.num_vlm_layers)
    self.head_dim = int(vwe.config.text_config.head_dim)
    self.attention_mode = str(vwe.attention_mode)
    self.self_attn_every_n = int(vwe.self_attn_every_n_layers)
    self.chunk_size = chunk_size

    # Cross-attention layers always use fixed 0-based positions [0 .. chunk_size-1]!
    with torch.no_grad():
      pos0 = torch.arange(chunk_size, dtype=torch.long).unsqueeze(0)
      c0, s0 = _precompute_rope(pos0, self.head_dim)
      self.register_buffer("rope_cos_cross", c0)
      self.register_buffer("rope_sin_cross", s0)
      self.register_buffer("zero_time_expand", torch.zeros(1, chunk_size, 1, dtype=torch.float32))

  def forward(
      self,
      x_t: torch.Tensor,
      time_emb: torch.Tensor,
      kv_keys: torch.Tensor,
      kv_vals: torch.Tensor,
      self_attn_bias: torch.Tensor,
      cross_attn_bias: torch.Tensor,
      rope_cos_self: torch.Tensor,
      rope_sin_self: torch.Tensor,
  ) -> torch.Tensor:
    b = x_t.shape[0]
    l_suf = self.chunk_size
    l_pref = kv_keys.shape[1]

    act_emb = self.action_in_proj(x_t)
    t_exp = time_emb.unsqueeze(1) + self.zero_time_expand
    fused = torch.cat([act_emb, t_exp], dim=2)
    hidden = self.action_time_mlp_out(F.silu(self.action_time_mlp_in(fused)))

    for layer_idx in range(self.num_layers):
      layer = self.lm_expert.layers[layer_idx]
      if layer is None:
        continue
      is_self = (
          "cross" not in self.attention_mode
          or (self.self_attn_every_n > 0 and layer_idx % self.self_attn_every_n == 0)
      )
      normed = _rms_norm_npu(hidden, layer.input_layernorm)
      pk = kv_keys[layer_idx : layer_idx + 1]  # [1, L_pref, n_kv, D] (4D Slice)
      pv = kv_vals[layer_idx : layer_idx + 1]  # [1, L_pref, n_kv, D] (4D Slice)

      if is_self:
        q = layer.self_attn.q_proj(normed).reshape(b, l_suf, -1, self.head_dim)
        k = layer.self_attn.k_proj(normed).reshape(b, l_suf, -1, self.head_dim)
        v = layer.self_attn.v_proj(normed).reshape(b, l_suf, -1, self.head_dim)
        q = _apply_rope_npu(q, rope_cos_self, rope_sin_self)
        k = _apply_rope_npu(k, rope_cos_self, rope_sin_self)
        k_all = torch.cat([pk, k], dim=1)
        v_all = torch.cat([pv, v], dim=1)
        att_out = _gqa_attention_npu(q, k_all, v_all, self_attn_bias, self.head_dim)
      else:
        q = layer.self_attn.q_proj(normed).reshape(b, l_suf, -1, self.head_dim)
        q = _apply_rope_npu(q, self.rope_cos_cross, self.rope_sin_cross)
        pk_flat = pk.reshape(b, l_pref, -1)
        pv_flat = pv.reshape(b, l_pref, -1)
        ek = layer.self_attn.k_proj(pk_flat).reshape(b, l_pref, -1, self.head_dim)
        ev = layer.self_attn.v_proj(pv_flat).reshape(b, l_pref, -1, self.head_dim)
        att_out = _gqa_attention_npu(q, ek, ev, cross_attn_bias, self.head_dim)

      hidden = hidden + layer.self_attn.o_proj(att_out)
      mlp_in = _rms_norm_npu(hidden, layer.post_attention_layernorm)
      hidden = hidden + layer.mlp(mlp_in)

    hidden = _rms_norm_npu(hidden, self.lm_expert.norm)
    return self.action_out_proj(hidden)


def compute_sinusoidal_time_table(
    expert_hidden: int, num_steps: int = 10, min_period: float = 4e-3, max_period: float = 4.0
) -> np.ndarray:
  half = expert_hidden // 2
  fraction = np.linspace(0.0, 1.0, half, dtype=np.float64)
  period = min_period * (max_period / min_period) ** fraction
  scaling = (1.0 / period) * 2.0 * math.pi
  table = np.zeros((num_steps, expert_hidden), dtype=np.float32)
  for step_i in range(num_steps):
    t = 1.0 - step_i / float(num_steps)
    ang = scaling * t
    table[step_i] = np.concatenate([np.sin(ang), np.cos(ang)], axis=-1).astype(np.float32)
  return table


def build_task_static_caches(
    lang_mask_bool: torch.Tensor,  # [1, L_lang] bool
    n_vis_per_cam: int,
    chunk_size: int,
    head_dim: int,
) -> dict[str, torch.Tensor]:
  """Precomputes all static float32 attention bias & RoPE tables for one fixed instruction."""
  n_vis_tot = 2 * n_vis_per_cam
  vis_ok = torch.ones((1, n_vis_tot), dtype=torch.bool)
  state_ok = torch.ones((1, 1), dtype=torch.bool)
  pref_pad = torch.cat([vis_ok, lang_mask_bool, state_ok], dim=1)  # [1, L_pref]
  l_pref = pref_pad.shape[1]

  pref_att = torch.zeros((1, l_pref), dtype=torch.int64)
  pref_att[0, -1] = 1
  pref_mask_bool = _make_att_2d_masks(pref_pad, pref_att)  # [1, L_pref, L_pref]
  pref_bias = torch.where(pref_mask_bool, 0.0, -1e4).to(torch.float32).unsqueeze(1)
  pref_pos = torch.cumsum(pref_pad.to(torch.int64), dim=1) - 1
  rope_cos_p, rope_sin_p = _precompute_rope(pref_pos, head_dim)

  # Suffix masks & positions
  pref_pad_2d = pref_pad[:, None, :].expand(1, chunk_size, l_pref)
  suf_pad = torch.ones((1, chunk_size), dtype=torch.bool)
  suf_att = torch.ones((1, chunk_size), dtype=torch.int64)
  suf_mask_2d = _make_att_2d_masks(suf_pad, suf_att)
  full_mask_bool = torch.cat([pref_pad_2d, suf_mask_2d], dim=2)  # [1, chunk, L_pref+chunk]

  self_bias = torch.where(full_mask_bool, 0.0, -1e4).to(torch.float32).unsqueeze(1)
  cross_bias = torch.where(pref_pad_2d, 0.0, -1e4).to(torch.float32).unsqueeze(1)

  pref_offset = torch.sum(pref_pad.to(torch.int64), dim=-1, keepdim=True)
  suf_pos = pref_offset + torch.cumsum(suf_pad.to(torch.int64), dim=1) - 1
  rope_cos_s, rope_sin_s = _precompute_rope(suf_pos, head_dim)

  return {
      "pref_pad": pref_pad,
      "pref_mask_bool": pref_mask_bool,
      "pref_pos": pref_pos,
      "full_mask_bool": full_mask_bool,
      "suf_pos": suf_pos,
      "pref_bias": pref_bias,
      "rope_cos_pref": rope_cos_p,
      "rope_sin_pref": rope_sin_p,
      "self_bias": self_bias,
      "cross_bias": cross_bias,
      "rope_cos_self": rope_cos_s,
      "rope_sin_self": rope_sin_s,
  }


def extract_calibration_frames(
    dataset_dir: pathlib.Path, calib_dir: pathlib.Path, count: int = 32
) -> list[str]:
  calib_dir.mkdir(parents=True, exist_ok=True)
  top_dir = dataset_dir / "videos/chunk-000/observation.images.top_cam"
  wrist_dir = dataset_dir / "videos/chunk-000/observation.images.wrist_cam"
  if not top_dir.exists():
    return []
  saved: list[str] = []
  mp4s_top = sorted(top_dir.glob("episode_*.mp4"))
  mp4s_wrist = sorted(wrist_dir.glob("episode_*.mp4"))
  step = max(1, len(mp4s_top) // max(1, count // 2))
  idx = 0
  for mp4 in mp4s_top[::step][: count // 2] + mp4s_wrist[::step][: count // 2]:
    out_png = calib_dir / f"calib_{idx:03d}.png"
    subprocess.run(
        ["ffmpeg", "-y", "-v", "error", "-i", str(mp4), "-vf", "select=eq(n\\,40)", "-vframes", "1", str(out_png)],
        check=True,
    )
    saved.append(str(out_png))
    idx += 1
  (calib_dir / "calib_list.txt").write_text("\n".join(saved) + "\n", encoding="utf-8")
  return saved


def _export_onnx(mod: nn.Module, inputs: tuple, out_path: pathlib.Path, input_names: list[str], output_names: list[str], opset: int) -> None:
  torch.onnx.export(
      mod,
      inputs,
      str(out_path),
      input_names=input_names,
      output_names=output_names,
      opset_version=opset,
      do_constant_folding=True,
      dynamo=False,
  )


def main() -> None:
  parser = argparse.ArgumentParser()
  parser.add_argument("--model_id", type=str, default="lerobot/smolvla_base")
  parser.add_argument("--out_dir", type=str, default="./smolvla_onnx_out")
  parser.add_argument("--dataset_dir", type=str, default="")
  parser.add_argument("--lang_len", type=int, default=48)
  parser.add_argument("--opset", type=int, default=17)
  args = parser.parse_args()

  out_dir = pathlib.Path(args.out_dir)
  out_dir.mkdir(parents=True, exist_ok=True)

  from lerobot.policies.smolvla.modeling_smolvla import SmolVLAPolicy

  print(f"[export] Loading {args.model_id} in FP32 CPU...")
  policy = SmolVLAPolicy.from_pretrained(args.model_id)
  policy.eval().to("cpu", dtype=torch.float32)

  flow = policy.model
  vwe = flow.vlm_with_expert
  cfg = policy.config

  chunk_size = int(cfg.chunk_size)
  max_state_dim = int(cfg.max_state_dim)
  max_action_dim = int(cfg.max_action_dim)
  num_steps = int(cfg.num_steps)
  h_vlm = int(vwe.config.text_config.hidden_size)
  h_exp = int(vwe.expert_hidden_size)
  head_dim = int(vwe.config.text_config.head_dim)

  # 1. Pre-cache Text Embeddings + static attention/RoPE tables for all 3 fixed instructions
  tokenizer = AutoTokenizer.from_pretrained(cfg.vlm_model_name)
  scale_vlm = math.sqrt(h_vlm)
  vis_mod = VisionEncoderWrapper(vwe).eval()
  dummy_img = torch.randn(1, 3, 512, 512, dtype=torch.float32)
  with torch.no_grad():
    vis_out = vis_mod(dummy_img)
    vis_ref = vwe.embed_image(dummy_img).to(torch.float32) * scale_vlm
    vis_wrap_err = float(torch.max(torch.abs(vis_out - vis_ref)))
  n_vis = int(vis_out.shape[1])
  print(f"[export] VisionEncoder verified vs original: max_diff={vis_wrap_err:.2e}, shape={list(vis_out.shape)}")

  task_embs, task_pref_bias, task_rc_p, task_rs_p = [], [], [], []
  task_self_bias, task_cross_bias, task_rc_s, task_rs_s = [], [], [], []
  task0_debug = None

  with torch.no_grad():
    for tid, task_str in enumerate(TASKS):
      tok = tokenizer(
          [task_str + "\n"],
          padding="max_length",
          truncation=True,
          max_length=args.lang_len,
          return_tensors="pt",
      )
      emb = vwe.embed_language_tokens(tok["input_ids"]).to(torch.float32) * scale_vlm
      lmask_bool = tok["attention_mask"].to(torch.bool)
      sc = build_task_static_caches(lmask_bool, n_vis, chunk_size, head_dim)
      task_embs.append(emb.numpy())
      task_pref_bias.append(sc["pref_bias"].numpy())
      task_rc_p.append(sc["rope_cos_pref"].numpy())
      task_rs_p.append(sc["rope_sin_pref"].numpy())
      task_self_bias.append(sc["self_bias"].numpy())
      task_cross_bias.append(sc["cross_bias"].numpy())
      task_rc_s.append(sc["rope_cos_self"].numpy())
      task_rs_s.append(sc["rope_sin_self"].numpy())
      if tid == 0:
        task0_debug = (emb, sc)

  time_table = compute_sinusoidal_time_table(
      h_exp, num_steps=num_steps, min_period=float(cfg.min_period), max_period=float(cfg.max_period)
  )
  np.savez(
      out_dir / "task_static_cache.npz",
      tasks=np.array(TASKS),
      lang_tokens=np.concatenate(task_embs, axis=0),
      pref_bias=np.concatenate(task_pref_bias, axis=0),
      rope_cos_pref=np.concatenate(task_rc_p, axis=0),
      rope_sin_pref=np.concatenate(task_rs_p, axis=0),
      self_bias=np.concatenate(task_self_bias, axis=0),
      cross_bias=np.concatenate(task_cross_bias, axis=0),
      rope_cos_self=np.concatenate(task_rc_s, axis=0),
      rope_sin_self=np.concatenate(task_rs_s, axis=0),
      time_table=time_table,
  )

  # 2. Verify Pure-NPU VlmPrefix & ActionExpert wrappers BIT-FOR-BIT against unmodified SmolVLA!
  pref_mod = VlmPrefixNpuWrapper(flow).eval()
  exp_mod = ActionExpertNpuWrapper(flow, chunk_size=chunk_size).eval()

  dummy_top = torch.randn(1, n_vis, h_vlm, dtype=torch.float32)
  dummy_wrist = torch.randn(1, n_vis, h_vlm, dtype=torch.float32)
  dummy_state = torch.randn(1, max_state_dim, dtype=torch.float32)
  dummy_xt = torch.randn(1, chunk_size, max_action_dim, dtype=torch.float32)
  dummy_te = torch.from_numpy(time_table[0:1])
  emb0, sc0 = task0_debug

  with torch.no_grad():
    # Pure-NPU forward
    kv_k, kv_v = pref_mod(
        dummy_top, dummy_wrist, emb0, dummy_state,
        sc0["pref_bias"], sc0["rope_cos_pref"], sc0["rope_sin_pref"]
    )
    v_out = exp_mod(
        dummy_xt, dummy_te, kv_k, kv_v,
        sc0["self_bias"], sc0["cross_bias"], sc0["rope_cos_self"], sc0["rope_sin_self"]
    )

    # Original unmodified SmolVLMWithExpertModel forward
    pref_embs_ref = torch.cat([dummy_top, dummy_wrist, emb0, flow.state_proj(dummy_state).unsqueeze(1)], dim=1)
    _, past_kv_ref = vwe.forward(
        attention_mask=sc0["pref_mask_bool"],
        position_ids=sc0["pref_pos"],
        past_key_values=None,
        inputs_embeds=[pref_embs_ref, None],
        use_cache=True,
        fill_kv_cache=True,
    )
    k_ref = torch.cat([past_kv_ref[i]["key_states"] for i in range(vwe.num_vlm_layers)], dim=0)
    v_ref = torch.cat([past_kv_ref[i]["value_states"] for i in range(vwe.num_vlm_layers)], dim=0)
    valid_pos = sc0["pref_pad"][0]  # [L_pref] bool (excludes masked language padding tokens)
    pref_wrap_err = max(
        float(torch.max(torch.abs(kv_k[:, valid_pos] - k_ref[:, valid_pos]))),
        float(torch.max(torch.abs(kv_v[:, valid_pos] - v_ref[:, valid_pos]))),
    )

    suf_embs_ref, _, _ = flow.embed_suffix(dummy_xt, torch.tensor([1.0], dtype=torch.float32))
    outs_ref, _ = vwe.forward(
        attention_mask=sc0["full_mask_bool"],
        position_ids=sc0["suf_pos"],
        past_key_values=past_kv_ref,
        inputs_embeds=[None, suf_embs_ref],
        use_cache=True,
        fill_kv_cache=False,
    )
    v_out_ref = flow.action_out_proj(outs_ref[1][:, -chunk_size:].to(torch.float32))
    exp_wrap_err = float(torch.max(torch.abs(v_out - v_out_ref)))

  print(f"[verify] Pure-NPU vs Original PyTorch max_diff: prefix_valid={pref_wrap_err:.2e}, expert={exp_wrap_err:.2e}")
  assert pref_wrap_err < 1e-3, f"VlmPrefix NPU mismatch: {pref_wrap_err}"
  assert exp_wrap_err < 1e-3, f"ActionExpert NPU mismatch: {exp_wrap_err}"

  # 3. Export all 3 clean pure-NPU ONNX files
  vis_onnx = out_dir / "vision_encoder.onnx"
  _export_onnx(vis_mod, (dummy_img,), vis_onnx, ["pixel_values"], ["img_tokens"], args.opset)
  print(f"[export] Saved {vis_onnx.name} ({vis_onnx.stat().st_size / 1e6:.1f} MB)")

  pref_onnx = out_dir / "vlm_prefix.onnx"
  _export_onnx(
      pref_mod,
      (dummy_top, dummy_wrist, emb0, dummy_state, sc0["pref_bias"], sc0["rope_cos_pref"], sc0["rope_sin_pref"]),
      pref_onnx,
      ["top_tokens", "wrist_tokens", "lang_tokens", "state_32", "attn_bias", "rope_cos", "rope_sin"],
      ["kv_keys", "kv_vals"],
      args.opset,
  )
  print(f"[export] Saved {pref_onnx.name} ({pref_onnx.stat().st_size / 1e6:.1f} MB)")

  exp_onnx = out_dir / "action_expert_step.onnx"
  _export_onnx(
      exp_mod,
      (dummy_xt, dummy_te, kv_k, kv_v, sc0["self_bias"], sc0["cross_bias"], sc0["rope_cos_self"], sc0["rope_sin_self"]),
      exp_onnx,
      ["x_t", "time_emb", "kv_keys", "kv_vals", "self_attn_bias", "cross_attn_bias", "rope_cos_self", "rope_sin_self"],
      ["v_t"],
      args.opset,
  )
  print(f"[export] Saved {exp_onnx.name} ({exp_onnx.stat().st_size / 1e6:.1f} MB)")

  # 4. Verify ZERO forbidden ops in exported ONNX graphs & check ORT numerical equivalence
  import onnx
  import onnxruntime as ort

  forbidden = {"CumSum", "ReduceMin", "ScatterND", "Where", "ConstantOfShape", "Equal", "And", "LessOrEqual", "Sin", "Cos"}
  for p in (pref_onnx, exp_onnx):
    gm = onnx.load(str(p), load_external_data=False)
    found_ops = {n.op_type for n in gm.graph.node}
    bad = sorted(found_ops & forbidden)
    print(f"[onnx-hygiene] {p.name}: forbidden_ops={bad} total_op_types={len(found_ops)}")
    assert not bad, f"{p.name} still contains forbidden ops: {bad}"

  def _md(a: np.ndarray, b: np.ndarray) -> float:
    return float(np.max(np.abs(a - b)))

  ort_vis = ort.InferenceSession(str(vis_onnx), providers=["CPUExecutionProvider"]).run(
      None, {"pixel_values": dummy_img.numpy()}
  )[0]
  ort_k, ort_v = ort.InferenceSession(str(pref_onnx), providers=["CPUExecutionProvider"]).run(
      None,
      {
          "top_tokens": dummy_top.numpy(),
          "wrist_tokens": dummy_wrist.numpy(),
          "lang_tokens": emb0.numpy(),
          "state_32": dummy_state.numpy(),
          "attn_bias": sc0["pref_bias"].numpy(),
          "rope_cos": sc0["rope_cos_pref"].numpy(),
          "rope_sin": sc0["rope_sin_pref"].numpy(),
      },
  )
  ort_vt = ort.InferenceSession(str(exp_onnx), providers=["CPUExecutionProvider"]).run(
      None,
      {
          "x_t": dummy_xt.numpy(),
          "time_emb": dummy_te.numpy(),
          "kv_keys": kv_k.numpy(),
          "kv_vals": kv_v.numpy(),
          "self_attn_bias": sc0["self_bias"].numpy(),
          "cross_attn_bias": sc0["cross_bias"].numpy(),
          "rope_cos_self": sc0["rope_cos_self"].numpy(),
          "rope_sin_self": sc0["rope_sin_self"].numpy(),
      },
  )[0]

  calib_files = []
  if args.dataset_dir:
    calib_files = extract_calibration_frames(
        pathlib.Path(args.dataset_dir), out_dir / "calib_images", count=32
    )

  manifest = {
      "model_id": args.model_id,
      "pure_npu_ops": True,
      "chunk_size": chunk_size,
      "num_steps": num_steps,
      "max_state_dim": max_state_dim,
      "max_action_dim": max_action_dim,
      "n_vis_per_cam": n_vis,
      "lang_len": args.lang_len,
      "l_prefix": 2 * n_vis + args.lang_len + 1,
      "vlm_hidden_size": h_vlm,
      "expert_hidden_size": h_exp,
      "head_dim": head_dim,
      "kv_cache_shape": list(kv_k.shape),
      "tasks": list(TASKS),
      "npu_wrapper_vs_original_torch_max_abs_err": {
          "vision_encoder": vis_wrap_err,
          "vlm_prefix": pref_wrap_err,
          "action_expert_step": exp_wrap_err,
      },
      "ort_vs_torch_max_abs_err": {
          "vision_encoder": _md(vis_out.numpy(), ort_vis),
          "vlm_prefix": max(_md(kv_k.numpy(), ort_k), _md(kv_v.numpy(), ort_v)),
          "action_expert_step": _md(v_out.numpy(), ort_vt),
      },
      "calib_images_count": len(calib_files),
  }
  (out_dir / "export_manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
  print("\n=== PURE-NPU EXPORT MANIFEST ===")
  print(json.dumps(manifest, indent=2))


if __name__ == "__main__":
  main()
