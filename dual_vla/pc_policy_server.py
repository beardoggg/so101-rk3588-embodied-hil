"""DualVLA-Edge Local GPU Policy Server (WSL RTX 4070) speaking `VLA1`/`VLA2` TCP protocol.

Runs System 2B (`YOLOE-11s-seg` SAVPE 3-shot with ROI/area filter + `MASK_HOLD_TTL`) and
System 1 (`ActVPromptPolicy` 4-channel ACT) over the exact same binary framing (`hil_protocol.py`)
used later by the RK3588 C++ server (`policy_server_dual_vla`).

Supports two evaluation modes controlled per-request or via CLI default:
- `gt`   : uses packed 256x256 GT mask sent in `meta["gt_mask_b64"]` (isolates ACT policy baseline)
- `yoloe`: runs live zero-training `YOLOE-11s-seg` SAVPE 3-shot on JPEG-decoded `top_cam` RGB
"""

from __future__ import annotations

import argparse
import base64
import json
import pathlib
import socket
import sys
import time
import zlib
from typing import Any

import numpy as np
import torch

DUAL_DIR = pathlib.Path(__file__).resolve().parent
ROOT_DIR = DUAL_DIR.parent
for p in (str(ROOT_DIR), str(DUAL_DIR), str(DUAL_DIR / "policy"), str(DUAL_DIR / "system2")):
  if p not in sys.path:
    sys.path.insert(0, p)

import hil_protocol as hp  # noqa: E402
from act_vprompt import ActVPromptConfig, ActVPromptPolicy  # noqa: E402
from dataset_vprompt import (  # noqa: E402
    normalize_state_8d,
    preprocess_top_and_wrist,
    unnormalize_action_6d,
)
from yoloe_wrapper import YoloeSavpeTracker  # noqa: E402

SKILL_ONEHOT = {
    "pick": np.array([1.0, 0.0], dtype=np.float32),
    "place": np.array([0.0, 1.0], dtype=np.float32),
}


def pack_mask_b64(mask_bool: np.ndarray) -> str:
  packed = np.packbits(mask_bool.astype(np.uint8).reshape(-1))
  comp = zlib.compress(packed.tobytes(), level=1)
  return base64.b64encode(comp).decode("ascii")


def unpack_mask_b64(b64_str: str, size: int = 256) -> np.ndarray:
  raw = zlib.decompress(base64.b64decode(b64_str.encode("ascii")))
  arr = np.frombuffer(raw, dtype=np.uint8)
  return np.unpackbits(arr)[: size * size].reshape(size, size).astype(bool)


class DualVlaGpuEngine:
  def __init__(
      self,
      ckpt_dir: pathlib.Path,
      *,
      load_yoloe: bool = True,
      device: str | None = None,
  ) -> None:
    self.device = torch.device(device or ("cuda:0" if torch.cuda.is_available() else "cpu"))
    cfg_dict = json.loads((ckpt_dir / "config.json").read_text(encoding="utf-8"))
    self.cfg = ActVPromptConfig.from_dict(cfg_dict)
    self.cfg.pretrained_backbone = False  # loading trained weights directly
    self.norm_stats = json.loads((ckpt_dir / "norm_stats.json").read_text(encoding="utf-8"))

    self.policy = ActVPromptPolicy(self.cfg).to(self.device)
    sd = torch.load(str(ckpt_dir / "model.pt"), map_location="cpu", weights_only=True)
    self.policy.load_state_dict(sd, strict=True)
    self.policy.eval()

    # Warmup ACT
    with torch.no_grad():
      _ = self.policy.decode_actions(
          torch.zeros((1, 4, self.cfg.img_size, self.cfg.img_size), device=self.device),
          torch.zeros((1, 3, self.cfg.img_size, self.cfg.img_size), device=self.device),
          torch.zeros((1, 8), device=self.device),
      )
    if self.device.type == "cuda":
      torch.cuda.synchronize()

    self.yoloe: YoloeSavpeTracker | None = None
    if load_yoloe:
      self.yoloe = YoloeSavpeTracker(device=str(self.device))

  @torch.no_grad()
  def infer_request(
      self,
      meta: dict[str, Any],
      top_jpg: bytes,
      wrist_jpg: bytes,
  ) -> tuple[dict[str, Any], np.ndarray]:
    t_total0 = time.perf_counter()
    top_rgb = hp.decode_rgb_jpeg(top_jpg)
    wrist_rgb = hp.decode_rgb_jpeg(wrist_jpg)

    skill_op = str(meta.get("skill_op", "pick"))
    target_label = str(meta.get("target_label", "red cube"))
    step_in_skill = int(meta.get("step_in_skill", 0))
    mask_mode = str(meta.get("mask_mode", "yoloe"))
    reset_tracker = bool(meta.get("reset_mask_tracker", False))
    return_mask = bool(meta.get("return_mask", False))

    if mask_mode == "gt":
      gt_b64 = meta.get("gt_mask_b64", "")
      if gt_b64:
        mask_256 = unpack_mask_b64(gt_b64, size=self.cfg.img_size)
      else:
        mask_256 = np.zeros((self.cfg.img_size, self.cfg.img_size), dtype=bool)
      gt_geom = (
          self.yoloe._extract_mask_geometry(mask_256, None, target_label, top_rgb.shape[0], top_rgb.shape[1])
          if self.yoloe is not None
          else {"centroid_uv_512": [0.0, 0.0], "rect_angle_deg": 0.0, "support_container": "table"}
      )
      yoloe_info = {
          "source": "gt",
          "conf": 1.0 if int(mask_256.sum()) > 0 else 0.0,
          "bbox": [0.0, 0.0, 0.0, 0.0],
          "mask_px": int(mask_256.sum()),
          "yoloe_ms": 0.0,
          **gt_geom,
      }
    else:
      if self.yoloe is None:
        raise RuntimeError("YOLOE tracker was not loaded (start server without --no_yoloe)")
      yoloe_info = self.yoloe.segment_target(
          top_rgb,
          target_label,
          skill_op=skill_op,
          step_in_skill=step_in_skill,
          force_reset=reset_tracker,
      )
      mask_256 = yoloe_info["mask_256"]

    skip_act = bool(meta.get("skip_act", False))
    if skip_act:
      act_ms = 0.0
      actions = np.zeros((1, 6), dtype=np.float32)
    else:
      # Build 4-ch top + 3-ch wrist + normalized 8D state (exact match with training & RK3588)
      t_act0 = time.perf_counter()
      top_4ch, wrist_3ch = preprocess_top_and_wrist(top_rgb, wrist_rgb, mask_256, img_size=self.cfg.img_size)
      q_6d = np.asarray(meta["state"], dtype=np.float32)[:6]
      skill_vec = SKILL_ONEHOT.get(skill_op, SKILL_ONEHOT["pick"])
      state_8d = np.concatenate([q_6d, skill_vec], axis=0)
      state_norm = normalize_state_8d(state_8d, self.norm_stats)

      t_top = torch.from_numpy(top_4ch).unsqueeze(0).to(self.device)
      t_wrist = torch.from_numpy(wrist_3ch).unsqueeze(0).to(self.device)
      t_state = torch.from_numpy(state_norm).unsqueeze(0).to(self.device)

      pred_norm = self.policy.decode_actions(t_top, t_wrist, t_state).squeeze(0).cpu().numpy()
      if self.device.type == "cuda":
        torch.cuda.synchronize()
      act_ms = (time.perf_counter() - t_act0) * 1000.0
      actions = unnormalize_action_6d(pred_norm, self.norm_stats).astype(np.float32)

    resp_meta: dict[str, Any] = {
        "step_id": int(meta.get("step_id", 0)),
        "chunk_size": int(actions.shape[0]),
        "action_dim": int(actions.shape[1]),
        "active_op": skill_op,
        "active_target": target_label,
        "mask_source": yoloe_info["source"],
        "yoloe_conf": float(yoloe_info["conf"]),
        "yoloe_bbox": yoloe_info["bbox"],
        "mask_px": int(yoloe_info["mask_px"]),
        "centroid_uv_512": yoloe_info.get("centroid_uv_512", [0.0, 0.0]),
        "rect_angle_deg": float(yoloe_info.get("rect_angle_deg", 0.0)),
        "support_container": str(yoloe_info.get("support_container", "table")),
        "yoloe_ms": float(yoloe_info["yoloe_ms"]),
        "act_ms": round(act_ms, 2),
        "total_ms": round((time.perf_counter() - t_total0) * 1000.0, 2),
    }
    if return_mask:
      resp_meta["pred_mask_b64"] = pack_mask_b64(mask_256)
    return resp_meta, actions


def main() -> None:
  ap = argparse.ArgumentParser(description="DualVLA-Edge Local GPU Policy Server (VLA1/VLA2)")
  ap.add_argument(
      "--ckpt_dir",
      type=pathlib.Path,
      default=DUAL_DIR / "checkpoints" / "act_vprompt_phase2_ft" / "final",
  )
  ap.add_argument("--host", type=str, default="0.0.0.0")
  ap.add_argument("--port", type=int, default=18555)
  ap.add_argument("--no_yoloe", action="store_true")
  args = ap.parse_args()

  print(f"[DualVLA-Server] Loading ACT checkpoint: {args.ckpt_dir} ...", flush=True)
  engine = DualVlaGpuEngine(args.ckpt_dir, load_yoloe=not args.no_yoloe)
  print(
      f"[DualVLA-Server] Ready on {args.host}:{args.port} "
      f"(device={engine.device}, yoloe={engine.yoloe is not None}, chunk={engine.cfg.chunk_size})",
      flush=True,
  )

  srv = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
  srv.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
  srv.bind((args.host, args.port))
  srv.listen(4)

  try:
    while True:
      conn, addr = srv.accept()
      hp.configure_tcp_socket(conn)
      print(f"[DualVLA-Server] Client connected: {addr}", flush=True)
      try:
        while True:
          meta, top_jpg, wrist_jpg = hp.recv_request(conn)
          if meta.get("cmd") == "shutdown":
            hp.send_response(conn, {"chunk_size": 1, "action_dim": 6, "bye": True}, np.zeros((1, 6), dtype=np.float32))
            print("[DualVLA-Server] Shutdown requested. Exiting.", flush=True)
            return
          resp_meta, actions = engine.infer_request(meta, top_jpg, wrist_jpg)
          hp.send_response(conn, resp_meta, actions)
      except ConnectionError:
        print(f"[DualVLA-Server] Client disconnected: {addr}", flush=True)
      finally:
        conn.close()
  finally:
    srv.close()


if __name__ == "__main__":
  main()
