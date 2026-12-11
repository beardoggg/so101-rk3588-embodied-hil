"""4-Channel Visual-Prompted ACT (~28M params, RK3588 NPU friendly) for DualVLA-Edge.

Architecture aligned with LeRobot / Tony Zhao ACT + RK3588 deployment constraints:
- Dual ResNet-18 backbones (ImageNet pretrained):
  - `top_cam`: 4-channel `[R, G, B, Target_Mask]` at 256x256.
    `conv1` expanded from 3 -> 4 channels with channel-4 kernel ZERO-INITIALIZED
    so ImageNet RGB features are preserved at step 0.
    Lightweight FPN-Lite fuses `layer3 (16x16)` + upsampled `layer4 (8x8)` to keep
    high 16x16 spatial resolution (~2.5 cm/token) using pure Conv/Resize/Add ops.
  - `wrist_cam`: 3-channel `[R, G, B]` at 256x256 -> `layer4 (8x8)` (64 tokens).
- Proprioceptive state: 8D `[6D qpos_norm, is_pick, is_place]` -> 1 state token.
- CVAE Style Encoder (training-only, 2-layer Transformer, latent_dim=32):
  stripped completely at inference / static ONNX export (`z = 0`).
- Policy Transformer: 4-layer Encoder + 4-layer Decoder (`d_model=256, nhead=8, ffn=1024`),
  implemented with explicit RKNN-friendly MatMul/Softmax attention (zero dynamic SDPA ops).
- Outputs `chunk_size=40` x `6D` normalized joint targets in a single NPU forward pass.
"""

from __future__ import annotations

import dataclasses
import math
from typing import Any

import torch
import torch.nn as nn
import torch.nn.functional as F
from torchvision.models import ResNet18_Weights, resnet18


@dataclasses.dataclass
class ActVPromptConfig:
  img_size: int = 256
  state_dim: int = 8          # 6D qpos + 2D [is_pick, is_place]
  action_dim: int = 6
  chunk_size: int = 40        # 2.0 s @ 20 Hz
  d_model: int = 256
  nhead: int = 8
  dim_feedforward: int = 1024
  num_enc_layers: int = 4
  num_dec_layers: int = 4
  num_cvae_layers: int = 2
  latent_dim: int = 32
  dropout: float = 0.1
  kl_weight: float = 10.0
  pretrained_backbone: bool = True

  def to_dict(self) -> dict[str, Any]:
    return dataclasses.asdict(self)

  @classmethod
  def from_dict(cls, d: dict[str, Any]) -> "ActVPromptConfig":
    valid = {f.name for f in dataclasses.fields(cls)}
    return cls(**{k: v for k, v in d.items() if k in valid})


def build_2d_sincos_pos_embed(h: int, w: int, dim: int) -> torch.Tensor:
  """Static [1, H*W, dim] 2D sinusoidal positional embedding (constant buffer in ONNX)."""
  assert dim % 4 == 0
  quarter = dim // 4
  omega = torch.arange(quarter, dtype=torch.float32) / float(quarter)
  omega = 1.0 / (10000.0 ** omega)
  grid_y = torch.arange(h, dtype=torch.float32)
  grid_x = torch.arange(w, dtype=torch.float32)
  yy, xx = torch.meshgrid(grid_y, grid_x, indexing="ij")
  out_y = yy.reshape(-1, 1) * omega.reshape(1, -1)
  out_x = xx.reshape(-1, 1) * omega.reshape(1, -1)
  pe = torch.cat([torch.sin(out_y), torch.cos(out_y), torch.sin(out_x), torch.cos(out_x)], dim=1)
  return pe.unsqueeze(0)  # [1, H*W, dim]


def build_1d_sincos_pos_embed(length: int, dim: int) -> torch.Tensor:
  """Static [1, length, dim] 1D sinusoidal positional embedding."""
  assert dim % 2 == 0
  half = dim // 2
  omega = torch.arange(half, dtype=torch.float32) / float(half)
  omega = 1.0 / (10000.0 ** omega)
  pos = torch.arange(length, dtype=torch.float32).reshape(-1, 1)
  ang = pos * omega.reshape(1, -1)
  return torch.cat([torch.sin(ang), torch.cos(ang)], dim=1).unsqueeze(0)


class RknnFriendlyMHA(nn.Module):
  """Static MatMul+Softmax Multi-Head Attention (exports cleanly to RKNN with 0 CPU fallback)."""

  def __init__(self, d_model: int, nhead: int, dropout: float = 0.1) -> None:
    super().__init__()
    assert d_model % nhead == 0
    self.d_model = d_model
    self.nhead = nhead
    self.head_dim = d_model // nhead
    self.scale = 1.0 / math.sqrt(float(self.head_dim))

    self.q_proj = nn.Linear(d_model, d_model)
    self.k_proj = nn.Linear(d_model, d_model)
    self.v_proj = nn.Linear(d_model, d_model)
    self.out_proj = nn.Linear(d_model, d_model)
    self.attn_drop = nn.Dropout(dropout)

  def forward(self, q: torch.Tensor, k: torch.Tensor, v: torch.Tensor) -> torch.Tensor:
    bsz, lq, _ = q.shape
    lk = k.shape[1]
    qh = self.q_proj(q).reshape(bsz, lq, self.nhead, self.head_dim).transpose(1, 2)
    kh = self.k_proj(k).reshape(bsz, lk, self.nhead, self.head_dim).transpose(1, 2)
    vh = self.v_proj(v).reshape(bsz, lk, self.nhead, self.head_dim).transpose(1, 2)

    attn = torch.matmul(qh, kh.transpose(-2, -1)) * self.scale
    attn = torch.softmax(attn, dim=-1)
    attn = self.attn_drop(attn)
    out = torch.matmul(attn, vh)
    out = out.transpose(1, 2).reshape(bsz, lq, self.d_model)
    return self.out_proj(out)


class EncoderLayer(nn.Module):
  def __init__(self, d_model: int, nhead: int, dim_ff: int, dropout: float = 0.1) -> None:
    super().__init__()
    self.self_attn = RknnFriendlyMHA(d_model, nhead, dropout)
    self.norm1 = nn.LayerNorm(d_model)
    self.norm2 = nn.LayerNorm(d_model)
    self.drop1 = nn.Dropout(dropout)
    self.drop2 = nn.Dropout(dropout)
    self.ffn = nn.Sequential(
        nn.Linear(d_model, dim_ff),
        nn.GELU(),
        nn.Dropout(dropout),
        nn.Linear(dim_ff, d_model),
    )

  def forward(self, x: torch.Tensor, pos: torch.Tensor) -> torch.Tensor:
    x_n = self.norm1(x)
    q = x_n + pos
    x = x + self.drop1(self.self_attn(q, q, x_n))
    x = x + self.drop2(self.ffn(self.norm2(x)))
    return x


class DecoderLayer(nn.Module):
  def __init__(self, d_model: int, nhead: int, dim_ff: int, dropout: float = 0.1) -> None:
    super().__init__()
    self.self_attn = RknnFriendlyMHA(d_model, nhead, dropout)
    self.cross_attn = RknnFriendlyMHA(d_model, nhead, dropout)
    self.norm1 = nn.LayerNorm(d_model)
    self.norm2 = nn.LayerNorm(d_model)
    self.norm3 = nn.LayerNorm(d_model)
    self.drop1 = nn.Dropout(dropout)
    self.drop2 = nn.Dropout(dropout)
    self.drop3 = nn.Dropout(dropout)
    self.ffn = nn.Sequential(
        nn.Linear(d_model, dim_ff),
        nn.GELU(),
        nn.Dropout(dropout),
        nn.Linear(dim_ff, d_model),
    )

  def forward(
      self,
      tgt: torch.Tensor,
      memory: torch.Tensor,
      query_pos: torch.Tensor,
      mem_pos: torch.Tensor,
  ) -> torch.Tensor:
    t1 = self.norm1(tgt)
    q1 = t1 + query_pos
    tgt = tgt + self.drop1(self.self_attn(q1, q1, t1))

    t2 = self.norm2(tgt)
    tgt = tgt + self.drop2(self.cross_attn(t2 + query_pos, memory + mem_pos, memory))

    tgt = tgt + self.drop3(self.ffn(self.norm3(tgt)))
    return tgt


class ResNet18SpatialBackbone(nn.Module):
  """ResNet-18 visual backbone with optional 4-channel zero-init conv1 & 16x16 FPN-Lite head."""

  def __init__(
      self,
      in_channels: int,
      out_dim: int,
      *,
      high_res_fpn: bool = True,
      pretrained: bool = True,
  ) -> None:
    super().__init__()
    weights = ResNet18_Weights.DEFAULT if pretrained else None
    base = resnet18(weights=weights)

    if in_channels != 3:
      old_conv = base.conv1
      new_conv = nn.Conv2d(
          in_channels,
          old_conv.out_channels,
          kernel_size=old_conv.kernel_size,
          stride=old_conv.stride,
          padding=old_conv.padding,
          bias=(old_conv.bias is not None),
      )
      with torch.no_grad():
        new_conv.weight[:, :3].copy_(old_conv.weight)
        # Zero-initialize channel 4 (Target_Mask) to preserve pretrained RGB activations at step 0
        new_conv.weight[:, 3:].zero_()
        if old_conv.bias is not None and new_conv.bias is not None:
          new_conv.bias.copy_(old_conv.bias)
      self.conv1 = new_conv
    else:
      self.conv1 = base.conv1

    self.bn1 = base.bn1
    self.relu = base.relu
    self.maxpool = base.maxpool
    self.layer1 = base.layer1
    self.layer2 = base.layer2
    self.layer3 = base.layer3
    self.layer4 = base.layer4

    self.high_res_fpn = high_res_fpn
    if high_res_fpn:
      # Fuse layer3 (256 ch @ 16x16) + upsampled layer4 (512 ch @ 8x8 -> 16x16)
      self.lat3 = nn.Conv2d(256, out_dim, kernel_size=1)
      self.lat4 = nn.Conv2d(512, out_dim, kernel_size=1)
      self.fpn_out = nn.Sequential(
          nn.Conv2d(out_dim, out_dim, kernel_size=3, padding=1, bias=False),
          nn.BatchNorm2d(out_dim),
          nn.ReLU(inplace=True),
      )
    else:
      self.proj4 = nn.Conv2d(512, out_dim, kernel_size=1)

  def forward(self, x: torch.Tensor) -> torch.Tensor:
    x = self.maxpool(self.relu(self.bn1(self.conv1(x))))
    x = self.layer1(x)
    x = self.layer2(x)
    f3 = self.layer3(x)   # [B, 256, H/16, W/16] = 16x16 for 256x256
    f4 = self.layer4(f3)  # [B, 512, H/32, W/32] = 8x8 for 256x256
    if self.high_res_fpn:
      p4 = F.interpolate(self.lat4(f4), size=f3.shape[-2:], mode="nearest")
      out = self.fpn_out(self.lat3(f3) + p4)  # [B, out_dim, 16, 16]
    else:
      out = self.proj4(f4)                    # [B, out_dim, 8, 8]
    return out


class ActVPromptPolicy(nn.Module):
  """4-channel visual-prompted ACT policy (`top_cam 4ch + wrist_cam 3ch + state 8D -> chunk 40x6`)."""

  def __init__(self, cfg: ActVPromptConfig) -> None:
    super().__init__()
    self.cfg = cfg
    d = cfg.d_model

    # Dual ResNet-18 backbones: high-res 16x16 FPN for top_cam (4ch), 8x8 for wrist_cam (3ch)
    self.top_backbone = ResNet18SpatialBackbone(
        in_channels=4, out_dim=d, high_res_fpn=True, pretrained=cfg.pretrained_backbone
    )
    self.wrist_backbone = ResNet18SpatialBackbone(
        in_channels=3, out_dim=d, high_res_fpn=False, pretrained=cfg.pretrained_backbone
    )

    top_grid = cfg.img_size // 16    # 16 for 256x256 -> 256 tokens
    wrist_grid = cfg.img_size // 32  # 8 for 256x256  -> 64 tokens
    self.n_top_tokens = top_grid * top_grid
    self.n_wrist_tokens = wrist_grid * wrist_grid

    # Static sinusoidal positional embeddings + learnable camera-type embeddings
    self.register_buffer("top_pos_2d", build_2d_sincos_pos_embed(top_grid, top_grid, d))
    self.register_buffer("wrist_pos_2d", build_2d_sincos_pos_embed(wrist_grid, wrist_grid, d))
    self.cam_type_embed = nn.Parameter(torch.zeros(2, 1, d))
    nn.init.normal_(self.cam_type_embed, std=0.02)

    # State & latent input projections
    self.state_proj = nn.Linear(cfg.state_dim, d)
    self.latent_out_proj = nn.Linear(cfg.latent_dim, d)
    self.prefix_pos = nn.Parameter(torch.zeros(1, 2, d))  # [latent_tok, state_tok]
    nn.init.normal_(self.prefix_pos, std=0.02)

    # CVAE Style Encoder (training only; never executed during inference / ONNX export)
    self.cvae_cls_token = nn.Parameter(torch.zeros(1, 1, d))
    nn.init.normal_(self.cvae_cls_token, std=0.02)
    self.cvae_state_proj = nn.Linear(cfg.state_dim, d)
    self.cvae_action_proj = nn.Linear(cfg.action_dim, d)
    self.register_buffer("cvae_pos_1d", build_1d_sincos_pos_embed(2 + cfg.chunk_size, d))
    self.cvae_layers = nn.ModuleList([
        EncoderLayer(d, cfg.nhead, cfg.dim_feedforward, cfg.dropout)
        for _ in range(cfg.num_cvae_layers)
    ])
    self.cvae_norm = nn.LayerNorm(d)
    self.cvae_to_mu_logvar = nn.Linear(d, cfg.latent_dim * 2)

    # Main 4-layer Transformer Encoder + 4-layer Transformer Decoder
    self.encoder_layers = nn.ModuleList([
        EncoderLayer(d, cfg.nhead, cfg.dim_feedforward, cfg.dropout)
        for _ in range(cfg.num_enc_layers)
    ])
    self.encoder_norm = nn.LayerNorm(d)

    self.query_pos = nn.Parameter(torch.zeros(1, cfg.chunk_size, d))
    nn.init.normal_(self.query_pos, std=0.02)
    self.decoder_layers = nn.ModuleList([
        DecoderLayer(d, cfg.nhead, cfg.dim_feedforward, cfg.dropout)
        for _ in range(cfg.num_dec_layers)
    ])
    self.decoder_norm = nn.LayerNorm(d)
    self.action_head = nn.Linear(d, cfg.action_dim)

  def encode_cvae(
      self,
      state_8d: torch.Tensor,
      actions: torch.Tensor,
  ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """CVAE posterior q(z | state, action_chunk) used strictly during training."""
    bsz = state_8d.shape[0]
    cls_tok = self.cvae_cls_token.expand(bsz, -1, -1)
    st_tok = self.cvae_state_proj(state_8d).unsqueeze(1)
    act_tok = self.cvae_action_proj(actions)  # [B, chunk_size, d]
    seq = torch.cat([cls_tok, st_tok, act_tok], dim=1)
    for layer in self.cvae_layers:
      seq = layer(seq, self.cvae_pos_1d)
    h_cls = self.cvae_norm(seq[:, 0])
    stats = self.cvae_to_mu_logvar(h_cls)
    mu, logvar = stats.chunk(2, dim=-1)
    logvar = torch.clamp(logvar, -10.0, 4.0)
    std = torch.exp(0.5 * logvar)
    z = mu + std * torch.randn_like(std)
    return z, mu, logvar

  def decode_actions(
      self,
      top_4ch: torch.Tensor,
      wrist_3ch: torch.Tensor,
      state_8d: torch.Tensor,
      z: torch.Tensor | None = None,
  ) -> torch.Tensor:
    """Core static inference graph: (top[B,4,H,W], wrist[B,3,H,W], state[B,8]) -> actions[B,T,6]."""
    bsz = top_4ch.shape[0]
    if z is None:
      z = torch.zeros((bsz, self.cfg.latent_dim), dtype=state_8d.dtype, device=state_8d.device)

    # Extract 2D spatial feature tokens
    f_top = self.top_backbone(top_4ch)       # [B, d, 16, 16]
    f_wrist = self.wrist_backbone(wrist_3ch) # [B, d, 8, 8]
    tok_top = f_top.flatten(2).transpose(1, 2)       # [B, 256, d]
    tok_wrist = f_wrist.flatten(2).transpose(1, 2)   # [B, 64, d]

    pos_top = self.top_pos_2d + self.cam_type_embed[0:1]
    pos_wrist = self.wrist_pos_2d + self.cam_type_embed[1:2]

    tok_latent = self.latent_out_proj(z).unsqueeze(1)      # [B, 1, d]
    tok_state = self.state_proj(state_8d).unsqueeze(1)     # [B, 1, d]

    # Concatenate encoder sequence: [latent, state, top_256, wrist_64] = 322 tokens
    enc_x = torch.cat([tok_latent, tok_state, tok_top, tok_wrist], dim=1)
    enc_pos = torch.cat([self.prefix_pos, pos_top, pos_wrist], dim=1)

    for layer in self.encoder_layers:
      enc_x = layer(enc_x, enc_pos)
    memory = self.encoder_norm(enc_x)

    # Decode `chunk_size` action queries in parallel
    tgt = torch.zeros(
        (bsz, self.cfg.chunk_size, self.cfg.d_model),
        dtype=memory.dtype,
        device=memory.device,
    )
    for layer in self.decoder_layers:
      tgt = layer(tgt, memory, self.query_pos, enc_pos)
    return self.action_head(self.decoder_norm(tgt))  # [B, chunk_size, 6]

  def forward(
      self,
      top_4ch: torch.Tensor,
      wrist_3ch: torch.Tensor,
      state_8d: torch.Tensor,
      actions: torch.Tensor | None = None,
      action_is_pad: torch.Tensor | None = None,
      action_weights: torch.Tensor | None = None,
  ) -> dict[str, torch.Tensor]:
    if actions is None:
      pred_actions = self.decode_actions(top_4ch, wrist_3ch, state_8d, z=None)
      return {"actions": pred_actions}

    z, mu, logvar = self.encode_cvae(state_8d, actions)
    pred_actions = self.decode_actions(top_4ch, wrist_3ch, state_8d, z=z)

    # Weighted L1 loss (supports 3x key-contact weighting on descent/grasp-close/dwell frames)
    l1_raw = F.l1_loss(pred_actions, actions, reduction="none")  # [B, T, 6]
    if action_weights is not None:
      w = action_weights.unsqueeze(-1)
      l1_loss = (l1_raw * w).sum() / w.sum().clamp_min(1.0) / float(self.cfg.action_dim)
    elif action_is_pad is not None:
      # Valid frames weight=1.0, padded steady-hold tail weight=0.25 so arm holds steady cleanly at skill end
      w = torch.where(action_is_pad.unsqueeze(-1), 0.25, 1.0)
      l1_loss = (l1_raw * w).sum() / w.sum().clamp_min(1.0) / float(self.cfg.action_dim)
    else:
      l1_loss = l1_raw.mean()

    kl_loss = -0.5 * torch.mean(1.0 + logvar - mu.pow(2) - logvar.exp())
    total_loss = l1_loss + self.cfg.kl_weight * kl_loss
    return {
        "loss": total_loss,
        "l1_loss": l1_loss.detach(),
        "kl_loss": kl_loss.detach(),
        "actions": pred_actions,
    }


class ActVPromptInferenceWrapper(nn.Module):
  """Pure static export wrapper (strips CVAE encoder completely) for ONNX / RKNN-Toolkit2."""

  def __init__(self, policy: ActVPromptPolicy) -> None:
    super().__init__()
    self.policy = policy

  def forward(
      self,
      top_4ch: torch.Tensor,
      wrist_3ch: torch.Tensor,
      state_8d: torch.Tensor,
  ) -> torch.Tensor:
    return self.policy.decode_actions(top_4ch, wrist_3ch, state_8d, z=None)


def count_parameters(model: nn.Module) -> dict[str, float]:
  total = sum(p.numel() for p in model.parameters())
  trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
  infer_only = sum(
      p.numel() for n, p in model.named_parameters() if not n.startswith("cvae_")
  )
  return {
      "total_m": round(total / 1e6, 2),
      "trainable_m": round(trainable / 1e6, 2),
      "inference_only_m": round(infer_only / 1e6, 2),
  }
