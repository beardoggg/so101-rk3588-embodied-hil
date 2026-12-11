"""Local PyTorch SmolVLA TCP policy server for PC MuJoCo evaluation (lerobot 0.4.4).

Allows Windows MuJoCo (`eval_smolvla_mujoco.py --backend tcp`) to evaluate a fine-tuned
checkpoint using the existing WSL `lerobot_export` conda env (or any CUDA/CPU Python env
with `lerobot==0.4.4`) over localhost TCP with zero extra Windows package installs.

Supports per-request dynamic `num_steps` (e.g. 10, 5, 3) without reloading weights!

Usage (WSL):
  cd /tmp && ~/anaconda3/envs/lerobot_export/bin/python \
    /mnt/c/Users/kenny/Desktop/work/gemini_202612/so101_vla_hil/smolvla_policy_server.py \
    --ckpt /mnt/c/Users/kenny/Desktop/work/gemini_202612/so101_vla_hil/checkpoints/so101_smolvla_20k \
    --port 5556
"""

from __future__ import annotations

import argparse
import io
import pathlib
import socket
import sys
import time
from typing import Any

import numpy as np
from PIL import Image
import torch

ROOT = pathlib.Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))

import hil_protocol as proto


class SmolVlaRunner:
  """Wraps a fine-tuned lerobot 0.4.4 SmolVLAPolicy + saved pre/post processors."""

  def __init__(self, ckpt_path: str, device: str = "auto", use_amp: bool = True) -> None:
    from lerobot.policies.factory import make_pre_post_processors
    from lerobot.policies.smolvla.modeling_smolvla import SmolVLAPolicy

    if device == "auto":
      self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    else:
      self.device = torch.device(device)
    self.use_amp = bool(use_amp and self.device.type == "cuda")

    print(f"[smolvla] Loading checkpoint '{ckpt_path}' on {self.device} (amp={self.use_amp})...")
    t0 = time.perf_counter()
    self.policy = SmolVLAPolicy.from_pretrained(ckpt_path)
    self.policy.to(self.device).eval()

    # Load exact saved preprocessor (rename_map + tokenizer + 6D MEAN_STD stats) & postprocessor
    pre_overrides: dict[str, Any] = {"device_processor": {"device": str(self.device)}}
    img_keys = set(self.policy.config.image_features.keys())
    if "observation.images.camera1" in img_keys and "observation.images.top_cam" not in img_keys:
      pre_overrides["rename_observations_processor"] = {
          "rename_map": {
              "observation.images.top_cam": "observation.images.camera1",
              "observation.images.wrist_cam": "observation.images.camera2",
          }
      }
    try:
      self.preprocessor, self.postprocessor = make_pre_post_processors(
          self.policy.config,
          pretrained_path=ckpt_path,
          preprocessor_overrides=pre_overrides,
      )
      self.has_saved_processors = True
    except Exception as exc:
      print(
          f"[smolvla][WARN] Saved processors not found in '{ckpt_path}' ({exc}); "
          f"falling back to default processors (expected only for raw smolvla_base smoke tests)."
      )
      self.preprocessor, self.postprocessor = make_pre_post_processors(self.policy.config)
      self.has_saved_processors = False

    self.chunk_size = int(self.policy.config.chunk_size)
    self.default_num_steps = int(self.policy.config.num_steps)
    print(
        f"[smolvla] Ready in {time.perf_counter() - t0:.2f}s "
        f"(chunk_size={self.chunk_size}, default_num_steps={self.default_num_steps}, "
        f"saved_processors={self.has_saved_processors})"
    )

  @torch.no_grad()
  def predict_chunk(
      self,
      top_rgb: np.ndarray,
      wrist_rgb: np.ndarray,
      qpos: np.ndarray,
      task_text: str,
      *,
      num_steps: int | None = None,
      noise_seed: int | None = None,
  ) -> tuple[np.ndarray, float]:
    """Predicts an unnormalized `[chunk_size, 6]` float32 action chunk."""
    steps = int(num_steps) if num_steps is not None else self.default_num_steps
    self.policy.config.num_steps = steps
    self.policy.model.config.num_steps = steps
    self.policy.reset()

    # Build raw observation dict matching Phase 1 dataset keys (HWC uint8 -> CHW float32 [0, 1])
    obs: dict[str, Any] = {
        "observation.images.top_cam": (
            torch.from_numpy(np.ascontiguousarray(top_rgb)).permute(2, 0, 1).to(torch.float32) / 255.0
        ),
        "observation.images.wrist_cam": (
            torch.from_numpy(np.ascontiguousarray(wrist_rgb)).permute(2, 0, 1).to(torch.float32) / 255.0
        ),
        "observation.state": torch.from_numpy(np.asarray(qpos, dtype=np.float32)),
        "task": task_text,
    }
    if not self.has_saved_processors:
      # Fallback for raw smolvla_base smoke test without saved rename_map
      obs["observation.images.camera1"] = obs.pop("observation.images.top_cam")
      obs["observation.images.camera2"] = obs.pop("observation.images.wrist_cam")

    noise = None
    if noise_seed is not None:
      g = torch.Generator(device="cpu").manual_seed(int(noise_seed))
      noise = torch.randn(
          (1, self.chunk_size, int(self.policy.config.max_action_dim)),
          generator=g,
          dtype=torch.float32,
      ).to(self.device)

    t0 = time.perf_counter()
    batch = self.preprocessor(obs)
    if self.use_amp:
      with torch.amp.autocast(device_type="cuda", dtype=torch.bfloat16):
        chunk = self.policy.predict_action_chunk(batch, noise=noise)
    else:
      chunk = self.policy.predict_action_chunk(batch, noise=noise)

    # Unnormalize each step in the chunk via saved postprocessor -> [chunk_size, 6]
    # chunk shape: [1, chunk_size, action_dim]
    chunk_2d = chunk[0]  # [chunk_size, 6]
    unnorm_list = []
    for i in range(chunk_2d.shape[0]):
      step_act = self.postprocessor(chunk_2d[i : i + 1])
      if isinstance(step_act, torch.Tensor):
        unnorm_list.append(step_act.detach().cpu().numpy().reshape(-1))
      else:
        unnorm_list.append(np.asarray(step_act, dtype=np.float32).reshape(-1))
    actions = np.stack(unnorm_list, axis=0).astype(np.float32)
    infer_ms = (time.perf_counter() - t0) * 1000.0
    return actions, infer_ms


def _decode_jpg(jpg_bytes: bytes) -> np.ndarray:
  with Image.open(io.BytesIO(jpg_bytes)) as im:
    return np.array(im.convert("RGB"), dtype=np.uint8, copy=True)


def serve(args: argparse.Namespace) -> None:
  runner = SmolVlaRunner(args.ckpt, device=args.device, use_amp=not args.no_amp)

  srv = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
  srv.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
  srv.bind((args.host, args.port))
  srv.listen(4)
  print(f"[server] Listening on {args.host}:{args.port} (waiting for eval_smolvla_mujoco.py)...")
  sys.stdout.flush()

  try:
    while True:
      conn, addr = srv.accept()
      proto.configure_tcp_socket(conn)
      print(f"[server] Client connected: {addr}")
      sys.stdout.flush()
      try:
        while True:
          try:
            meta, top_jpg, wrist_jpg = proto.recv_request(conn)
          except ConnectionError:
            break
          t_dec0 = time.perf_counter()
          top_rgb = _decode_jpg(top_jpg)
          wrist_rgb = _decode_jpg(wrist_jpg)
          dec_ms = (time.perf_counter() - t_dec0) * 1000.0

          actions, infer_ms = runner.predict_chunk(
              top_rgb=top_rgb,
              wrist_rgb=wrist_rgb,
              qpos=np.asarray(meta["qpos"], dtype=np.float32),
              task_text=str(meta["task"]),
              num_steps=meta.get("num_steps"),
              noise_seed=meta.get("noise_seed"),
          )
          resp_meta = {
              "obs_step_id": int(meta.get("obs_step_id", 0)),
              "episode_id": int(meta.get("episode_id", 0)),
              "num_steps": int(meta.get("num_steps", runner.default_num_steps)),
              "decode_rga_ms": round(dec_ms, 3),
              "infer_ms": round(infer_ms, 3),
              "device": str(runner.device),
              "chunk_size": int(actions.shape[0]),
          }
          proto.send_response(conn, resp_meta, actions)
      finally:
        conn.close()
        print(f"[server] Client disconnected: {addr}")
        sys.stdout.flush()
  except KeyboardInterrupt:
    print("\n[server] Shutting down.")
  finally:
    srv.close()


def main() -> None:
  parser = argparse.ArgumentParser(description="Local SmolVLA PyTorch TCP Policy Server")
  parser.add_argument("--ckpt", type=str, required=True, help="Local checkpoint pretrained_model dir or HF repo id")
  parser.add_argument("--host", type=str, default="0.0.0.0")
  parser.add_argument("--port", type=int, default=5556)
  parser.add_argument("--device", type=str, default="auto", choices=["auto", "cuda", "cpu"])
  parser.add_argument("--no_amp", action="store_true")
  serve(parser.parse_args())


if __name__ == "__main__":
  main()
