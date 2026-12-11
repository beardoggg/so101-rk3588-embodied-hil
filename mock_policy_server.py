"""Local Python Mock TCP Policy Server for PC loopback validation of `hil_client.py`.

Supports two modes:
- `--mode echo`: decodes both 512x512 JPEGs and returns a smooth damped hold chunk
  around current `qpos` (mirrors RK3588 C++ mock server).
- `--mode planner`: decodes both 512x512 JPEGs and slices real collision-free
  `[chunk_size, 6]` future trajectories from `planner_so101` (validates full
  closed-loop pick-and-place + `obs_step_id` stale-step discard + cosine overlap
  blending under simulated RK3588 latency `--sim_infer_ms`).
"""

from __future__ import annotations

import argparse
import pathlib
import socket
import sys
import time

import mujoco
import numpy as np

ROOT = pathlib.Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))

import hil_protocol as proto
import planner_so101 as pl
import scene_builder as sb


class MockPolicyHandler:
  """Handles binary TCP `VLA1` requests and returns `VLA2` action chunks."""

  def __init__(self, mode: str = "planner", sim_infer_ms: float = 0.0) -> None:
    self.mode = mode
    self.sim_infer_ms = float(sim_infer_ms)
    self._plan_cache: dict[tuple[int, int, str], np.ndarray] = {}
    self._model: mujoco.MjModel | None = None
    self._data: mujoco.MjData | None = None
    if mode == "planner":
      self._model = sb.build_scene_spec(seed=0).compile()
      self._data = mujoco.MjData(self._model)

  def _get_oracle_traj(self, ep_id: int, seed: int, task_text: str) -> np.ndarray:
    key = (ep_id, seed, task_text)
    if key not in self._plan_cache:
      assert self._model is not None and self._data is not None
      sb.reset_scene(self._model, self._data, seed=seed, settle_steps=60)
      q_traj, _ = pl.plan_pick_and_place_trajectory(self._model, self._data, task_text)
      self._plan_cache[key] = q_traj.astype(np.float32)
    return self._plan_cache[key]

  def infer(
      self,
      meta: dict,
      top_jpg: bytes,
      wrist_jpg: bytes,
  ) -> tuple[dict, np.ndarray]:
    t0 = time.perf_counter()
    # Decode both 512x512 RGB JPEGs to verify integrity
    top_rgb = proto.decode_rgb_jpeg(top_jpg)
    wrist_rgb = proto.decode_rgb_jpeg(wrist_jpg)
    assert top_rgb.shape == (sb.CAMERA_HEIGHT, sb.CAMERA_WIDTH, 3)
    assert wrist_rgb.shape == (sb.CAMERA_HEIGHT, sb.CAMERA_WIDTH, 3)
    t_dec = time.perf_counter()

    chunk_size = int(meta.get("chunk_size", 50))
    obs_step_id = int(meta.get("obs_step_id", 0))
    qpos = np.asarray(meta["qpos"], dtype=np.float32)

    if self.mode == "planner":
      ep_id = int(meta.get("episode_id", 0))
      seed = int(meta.get("seed", 0))
      task_text = str(meta["task"])
      traj = self._get_oracle_traj(ep_id, seed, task_text)
      # Slice `[obs_step_id : obs_step_id + chunk_size]`, padding with final pose
      end = obs_step_id + chunk_size
      if obs_step_id >= len(traj):
        chunk = np.repeat(traj[-1:], chunk_size, axis=0)
      elif end <= len(traj):
        chunk = traj[obs_step_id:end].copy()
      else:
        tail = np.repeat(traj[-1:], end - len(traj), axis=0)
        chunk = np.concatenate([traj[obs_step_id:], tail], axis=0)
    else:
      # Smooth gentle mock oscillation around current qpos
      t_arr = np.arange(chunk_size, dtype=np.float32) / float(sb.CONTROL_HZ)
      chunk = np.repeat(qpos[None, :], chunk_size, axis=0)
      chunk[:, 0] += 0.05 * np.sin(2.0 * np.pi * 0.25 * t_arr)

    if self.sim_infer_ms > 0.0:
      time.sleep(self.sim_infer_ms / 1000.0)

    t_end = time.perf_counter()
    resp_meta = {
        "obs_step_id": obs_step_id,
        "chunk_size": chunk_size,
        "action_dim": 6,
        "decode_rga_ms": round((t_dec - t0) * 1000.0, 3),
        "infer_ms": round((t_end - t_dec) * 1000.0, 3),
        "server_total_ms": round((t_end - t0) * 1000.0, 3),
        "mode": f"py_mock_{self.mode}",
    }
    return resp_meta, chunk.astype(np.float32)


def serve(host: str, port: int, mode: str, sim_infer_ms: float) -> None:
  handler = MockPolicyHandler(mode=mode, sim_infer_ms=sim_infer_ms)
  srv = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
  srv.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
  srv.bind((host, port))
  srv.listen(4)
  print(
      f"[mock_policy_server] Listening on {host}:{port} "
      f"mode={mode} sim_infer_ms={sim_infer_ms}",
      flush=True,
  )
  try:
    while True:
      conn, addr = srv.accept()
      proto.configure_tcp_socket(conn)
      print(f"[mock_policy_server] Client connected: {addr}", flush=True)
      try:
        while True:
          meta, top_jpg, wrist_jpg = proto.recv_request(conn)
          resp_meta, actions = handler.infer(meta, top_jpg, wrist_jpg)
          proto.send_response(conn, resp_meta, actions)
      except ConnectionError:
        print(f"[mock_policy_server] Client disconnected: {addr}", flush=True)
      finally:
        conn.close()
  finally:
    srv.close()


def main() -> None:
  parser = argparse.ArgumentParser()
  parser.add_argument("--host", type=str, default="127.0.0.1")
  parser.add_argument("--port", type=int, default=5555)
  parser.add_argument("--mode", choices=["planner", "echo"], default="planner")
  parser.add_argument("--sim_infer_ms", type=float, default=0.0)
  args = parser.parse_args()
  serve(args.host, args.port, args.mode, args.sim_infer_ms)


if __name__ == "__main__":
  main()
