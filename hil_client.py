"""PC-side 20 Hz async Hardware-in-the-Loop (HIL) client for SO-ARM101 MuJoCo <-> RK3588.

Architecture:
- Main thread strictly steps MuJoCo at 20 Hz (25 substeps x dt=0.002s), consuming
  actions from `AsyncActionQueue`.
- Background worker thread owns a persistent TCP (`TCP_NODELAY`) connection to
  RK3588 `policy_server` (`<host>:5555`).
- Whenever queue remaining <= `queue_threshold` (default 40% of chunk_size) and no
  request is in-flight, the main thread renders dual 512x512 RGB frames (`top_cam`
  + `wrist_cam`), JPEG-encodes them, and dispatches them asynchronously.
- On response, stale actions (`elapsed = current_step - obs_step_id`) are discarded
  and the overlapping horizon is smoothly blended via a cosine ramp.
"""

from __future__ import annotations

import argparse
import dataclasses
import json
import pathlib
import queue
import socket
import sys
import threading
import time
from typing import Any

import mujoco
import numpy as np

ROOT = pathlib.Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))

import hil_protocol as proto
import scene_builder as sb


@dataclasses.dataclass
class InferenceRequest:
  obs_step_id: int
  episode_id: int
  seed: int
  task_id: int
  task_text: str
  qpos: list[float]
  top_jpg: bytes
  wrist_jpg: bytes
  chunk_size: int
  send_wall_s: float


@dataclasses.dataclass
class InferenceResult:
  obs_step_id: int
  episode_id: int
  actions: np.ndarray  # [chunk_size, 6] float32
  resp_meta: dict[str, Any]
  rtt_ms: float
  payload_kb: float


class AsyncActionQueue:
  """Thread-safe action chunk buffer with `obs_step_id` alignment and cosine overlap blending."""

  def __init__(self, chunk_size: int = 50, trigger_ratio: float = 0.40) -> None:
    self.chunk_size = int(chunk_size)
    self.trigger_threshold = max(1, int(round(chunk_size * trigger_ratio)))
    self._lock = threading.Lock()
    self._buffer: list[np.ndarray] = []
    self._last_action: np.ndarray = sb.HOME_QPOS.astype(np.float32).copy()
    self.stale_steps_dropped_history: list[int] = []
    self.overlap_lengths: list[int] = []
    self.underrun_steps: int = 0

  def reset(self, init_qpos: np.ndarray) -> None:
    with self._lock:
      self._buffer.clear()
      self._last_action = np.asarray(init_qpos, dtype=np.float32).copy()
      self.stale_steps_dropped_history.clear()
      self.overlap_lengths.clear()
      self.underrun_steps = 0

  def remaining(self) -> int:
    with self._lock:
      return len(self._buffer)

  def needs_refill(self) -> bool:
    with self._lock:
      return len(self._buffer) <= self.trigger_threshold

  def merge_chunk(
      self,
      new_chunk: np.ndarray,
      obs_step_id: int,
      current_step_id: int,
  ) -> tuple[int, int]:
    """Discards stale steps (`current_step_id - obs_step_id`) and cosine-blends overlap.

    Returns:
      (stale_dropped, overlap_len)
    """
    elapsed = max(0, int(current_step_id - obs_step_id))
    with self._lock:
      if elapsed >= len(new_chunk):
        # Entire chunk expired before arrival; keep last valid step as fallback
        self.stale_steps_dropped_history.append(len(new_chunk))
        self.overlap_lengths.append(0)
        return len(new_chunk), 0

      aligned = [new_chunk[i].astype(np.float32) for i in range(elapsed, len(new_chunk))]
      old_len = len(self._buffer)
      overlap = min(old_len, len(aligned))

      merged: list[np.ndarray] = []
      for k in range(overlap):
        # Smooth cosine transition from old queue -> newly predicted chunk
        w = 0.5 * (1.0 - np.cos(np.pi * (k + 1) / (overlap + 1)))
        blended = (1.0 - w) * self._buffer[k] + w * aligned[k]
        merged.append(blended.astype(np.float32))

      if len(aligned) > overlap:
        merged.extend(aligned[overlap:])
      elif old_len > overlap:
        merged.extend(self._buffer[overlap:])

      self._buffer = merged
      self.stale_steps_dropped_history.append(elapsed)
      self.overlap_lengths.append(overlap)
      return elapsed, overlap

  def pop_action(self) -> tuple[np.ndarray, bool]:
    """Pops the next action for the current 20 Hz tick. Returns (action, was_underrun)."""
    with self._lock:
      if self._buffer:
        act = self._buffer.pop(0)
        self._last_action = act
        return act, False
      self.underrun_steps += 1
      return self._last_action.copy(), True


class TcpPolicyWorker:
  """Persistent TCP background worker thread with automatic reconnect."""

  def __init__(self, host: str, port: int, timeout_s: float = 5.0) -> None:
    self.host = host
    self.port = int(port)
    self.timeout_s = float(timeout_s)
    self._req_q: queue.Queue[InferenceRequest | None] = queue.Queue(maxsize=1)
    self._res_q: queue.Queue[InferenceResult] = queue.Queue()
    self._in_flight = threading.Event()
    self._stop_evt = threading.Event()
    self._sock: socket.socket | None = None
    self._thread = threading.Thread(target=self._run, name="hil_tcp_worker", daemon=True)
    self.errors: list[str] = []

  def start(self) -> None:
    self._connect()
    self._thread.start()

  def close(self) -> None:
    self._stop_evt.set()
    try:
      self._req_q.put_nowait(None)
    except queue.Full:
      pass
    self._thread.join(timeout=2.0)
    self._close_sock()

  def _connect(self) -> None:
    self._close_sock()
    s = socket.create_connection((self.host, self.port), timeout=self.timeout_s)
    proto.configure_tcp_socket(s)
    s.settimeout(self.timeout_s)
    self._sock = s

  def _close_sock(self) -> None:
    if self._sock is not None:
      try:
        self._sock.close()
      except OSError:
        pass
      self._sock = None

  def is_busy(self) -> bool:
    return self._in_flight.is_set()

  def submit(self, req: InferenceRequest) -> bool:
    if self._in_flight.is_set():
      return False
    self._in_flight.set()
    self._req_q.put(req)
    return True

  def poll_result(self) -> InferenceResult | None:
    try:
      return self._res_q.get_nowait()
    except queue.Empty:
      return None

  def wait_result(self, timeout_s: float = 10.0) -> InferenceResult:
    return self._res_q.get(timeout=timeout_s)

  def _run(self) -> None:
    while not self._stop_evt.is_set():
      req = self._req_q.get()
      if req is None:
        break
      try:
        if self._sock is None:
          self._connect()
        assert self._sock is not None
        meta = {
            "obs_step_id": req.obs_step_id,
            "episode_id": req.episode_id,
            "seed": req.seed,
            "task_id": req.task_id,
            "task": req.task_text,
            "qpos": req.qpos,
            "chunk_size": req.chunk_size,
            "client_send_us": int(req.send_wall_s * 1e6),
        }
        t0 = time.perf_counter()
        proto.send_request(self._sock, meta, req.top_jpg, req.wrist_jpg)
        resp_meta, actions = proto.recv_response(self._sock)
        rtt_ms = (time.perf_counter() - t0) * 1000.0
        payload_kb = (len(req.top_jpg) + len(req.wrist_jpg)) / 1024.0
        self._res_q.put(
            InferenceResult(
                obs_step_id=req.obs_step_id,
                episode_id=req.episode_id,
                actions=actions,
                resp_meta=resp_meta,
                rtt_ms=rtt_ms,
                payload_kb=payload_kb,
            )
        )
      except Exception as exc:
        self.errors.append(f"step={req.obs_step_id}: {exc}")
        self._close_sock()
      finally:
        self._in_flight.clear()


class HilClient:
  """20 Hz MuJoCo HIL runner communicating with RK3588 `policy_server`."""

  def __init__(
      self,
      host: str,
      port: int = 5555,
      *,
      chunk_size: int = 50,
      queue_threshold: float = 0.40,
      jpeg_quality: int = 85,
      sync_mode: bool = False,
      realtime_pacing: bool = True,
  ) -> None:
    self.host = host
    self.port = port
    self.chunk_size = chunk_size
    self.queue_threshold = queue_threshold
    self.jpeg_quality = jpeg_quality
    self.sync_mode = sync_mode
    self.realtime_pacing = realtime_pacing

    self.spec = sb.build_scene_spec(seed=0)
    self.model = self.spec.compile()
    self.data = mujoco.MjData(self.model)
    self.renderer = mujoco.Renderer(
        self.model, height=sb.CAMERA_HEIGHT, width=sb.CAMERA_WIDTH
    )
    self.opt_vis = mujoco.MjvOption()
    self.opt_vis.geomgroup[:] = [1, 1, 1, 0, 0, 0]

    self.j_qadr = [int(self.model.joint(n).qposadr[0]) for n in sb.ALL_JOINT_NAMES]
    self.act_ids = [int(self.model.actuator(n).id) for n in sb.ALL_JOINT_NAMES]

    self.action_queue = AsyncActionQueue(
        chunk_size=chunk_size, trigger_ratio=queue_threshold
    )
    self.worker = TcpPolicyWorker(host, port)
    self.worker.start()

  def close(self) -> None:
    self.worker.close()
    self.renderer.close()

  def _read_qpos(self) -> np.ndarray:
    return np.array([float(self.data.qpos[a]) for a in self.j_qadr], dtype=np.float32)

  def _capture_jpegs(self) -> tuple[bytes, bytes, float]:
    t0 = time.perf_counter()
    self.renderer.update_scene(self.data, camera="top_cam", scene_option=self.opt_vis)
    top_rgb = self.renderer.render()
    self.renderer.update_scene(self.data, camera="wrist_cam", scene_option=self.opt_vis)
    wrist_rgb = self.renderer.render()
    top_jpg = proto.encode_rgb_jpeg(top_rgb, quality=self.jpeg_quality)
    wrist_jpg = proto.encode_rgb_jpeg(wrist_rgb, quality=self.jpeg_quality)
    enc_ms = (time.perf_counter() - t0) * 1000.0
    return top_jpg, wrist_jpg, enc_ms

  def run_episode(
      self,
      episode_id: int,
      task_id: int,
      seed: int,
      max_steps: int = 180,
      extra_meta: dict[str, Any] | None = None,
  ) -> dict[str, Any]:
    """Runs one 20 Hz HIL episode and returns latency, Hz, and task success telemetry."""
    task_text = sb.TASKS[task_id]
    sb.reset_scene(self.model, self.data, seed=seed, settle_steps=60)
    self.action_queue.reset(self._read_qpos())

    # Drain any stale results from previous episode
    while self.worker.poll_result() is not None:
      pass

    rtts_ms: list[float] = []
    decode_rga_ms: list[float] = []
    infer_ms: list[float] = []
    enc_ms_list: list[float] = []
    payload_kbs: list[float] = []
    step_dts: list[float] = []
    rss_mbs: list[float] = []
    success_at_step: int | None = None

    # Warm-start: synchronous initial request at step 0 so queue is populated immediately
    top_jpg, wrist_jpg, enc_ms = self._capture_jpegs()
    enc_ms_list.append(enc_ms)
    init_req = InferenceRequest(
        obs_step_id=0,
        episode_id=episode_id,
        seed=seed,
        task_id=task_id,
        task_text=task_text,
        qpos=self._read_qpos().tolist(),
        top_jpg=top_jpg,
        wrist_jpg=wrist_jpg,
        chunk_size=self.chunk_size,
        send_wall_s=time.perf_counter(),
    )
    self.worker.submit(init_req)
    first_res = self.worker.wait_result(timeout_s=10.0)
    self.action_queue.merge_chunk(first_res.actions, obs_step_id=0, current_step_id=0)
    rtts_ms.append(first_res.rtt_ms)
    decode_rga_ms.append(float(first_res.resp_meta.get("decode_rga_ms", 0.0)))
    infer_ms.append(float(first_res.resp_meta.get("infer_ms", 0.0)))
    payload_kbs.append(first_res.payload_kb)
    if "rss_mb" in first_res.resp_meta:
      rss_mbs.append(float(first_res.resp_meta["rss_mb"]))

    t_ep_start = time.perf_counter()
    next_tick = t_ep_start

    for step in range(max_steps):
      t_step0 = time.perf_counter()

      # 1. Harvest any completed async response and align by obs_step_id
      res = self.worker.poll_result()
      if res is not None and res.episode_id == episode_id:
        self.action_queue.merge_chunk(
            res.actions, obs_step_id=res.obs_step_id, current_step_id=step
        )
        rtts_ms.append(res.rtt_ms)
        decode_rga_ms.append(float(res.resp_meta.get("decode_rga_ms", 0.0)))
        infer_ms.append(float(res.resp_meta.get("infer_ms", 0.0)))
        payload_kbs.append(res.payload_kb)
        if "rss_mb" in res.resp_meta:
          rss_mbs.append(float(res.resp_meta["rss_mb"]))

      # 2. Trigger next inference when queue dips below threshold (async) or hits 0 (sync)
      if self.sync_mode:
        if self.action_queue.remaining() == 0:
          t_jpg, w_jpg, enc_ms = self._capture_jpegs()
          enc_ms_list.append(enc_ms)
          req = InferenceRequest(
              obs_step_id=step,
              episode_id=episode_id,
              seed=seed,
              task_id=task_id,
              task_text=task_text,
              qpos=self._read_qpos().tolist(),
              top_jpg=t_jpg,
              wrist_jpg=w_jpg,
              chunk_size=self.chunk_size,
              send_wall_s=time.perf_counter(),
          )
          self.worker.submit(req)
          sync_res = self.worker.wait_result(timeout_s=10.0)
          self.action_queue.merge_chunk(
              sync_res.actions, obs_step_id=step, current_step_id=step
          )
          rtts_ms.append(sync_res.rtt_ms)
          decode_rga_ms.append(float(sync_res.resp_meta.get("decode_rga_ms", 0.0)))
          infer_ms.append(float(sync_res.resp_meta.get("infer_ms", 0.0)))
          payload_kbs.append(sync_res.payload_kb)
      else:
        if self.action_queue.needs_refill() and not self.worker.is_busy():
          t_jpg, w_jpg, enc_ms = self._capture_jpegs()
          enc_ms_list.append(enc_ms)
          req = InferenceRequest(
              obs_step_id=step,
              episode_id=episode_id,
              seed=seed,
              task_id=task_id,
              task_text=task_text,
              qpos=self._read_qpos().tolist(),
              top_jpg=t_jpg,
              wrist_jpg=w_jpg,
              chunk_size=self.chunk_size,
              send_wall_s=time.perf_counter(),
          )
          self.worker.submit(req)

      # 3. Pop next action and advance MuJoCo by 1 control step (0.05 s)
      action, _ = self.action_queue.pop_action()
      for k, aid in enumerate(self.act_ids):
        self.data.ctrl[aid] = float(action[k])
      for _ in range(sb.PHYSICS_SUBSTEPS):
        mujoco.mj_step(self.model, self.data)

      # 4. Pace to real-time 20 Hz
      if self.realtime_pacing:
        next_tick += sb.CONTROL_DT_S
        sleep_s = next_tick - time.perf_counter()
        if sleep_s > 0.0:
          time.sleep(sleep_s)
        else:
          # Sync-mode stall happened; re-anchor clock so we don't burst-catchup
          next_tick = time.perf_counter()

      step_dts.append(time.perf_counter() - t_step0)

      if sb.check_task_success(self.model, self.data, task_text):
        success_at_step = step + 1
        # Wait briefly if a request is in flight so next episode starts cleanly
        break

    # Let any in-flight TCP call settle before returning
    t_wait0 = time.perf_counter()
    while self.worker.is_busy() and (time.perf_counter() - t_wait0) < 3.0:
      time.sleep(0.005)
    while self.worker.poll_result() is not None:
      pass

    elapsed_wall = time.perf_counter() - t_ep_start
    steps_run = len(step_dts)
    actual_hz = steps_run / max(elapsed_wall, 1e-6)
    success = sb.check_task_success(self.model, self.data, task_text)

    def _pct(vals: list[float], p: float) -> float:
      return round(float(np.percentile(vals, p)), 2) if vals else 0.0

    return {
        "episode_id": episode_id,
        "task_id": task_id,
        "task": task_text,
        "seed": seed,
        "mode": "sync" if self.sync_mode else "async",
        "success": bool(success),
        "success_at_step": success_at_step,
        "steps_run": steps_run,
        "wall_s": round(elapsed_wall, 2),
        "actual_control_hz": round(actual_hz, 2),
        "num_requests": len(rtts_ms),
        "rtt_p50_ms": _pct(rtts_ms, 50),
        "rtt_p95_ms": _pct(rtts_ms, 95),
        "rtt_mean_ms": round(float(np.mean(rtts_ms)), 2) if rtts_ms else 0.0,
        "server_decode_rga_p50_ms": _pct(decode_rga_ms, 50),
        "server_infer_p50_ms": _pct(infer_ms, 50),
        "pc_render_jpg_p50_ms": _pct(enc_ms_list, 50),
        "payload_mean_kb": round(float(np.mean(payload_kbs)), 1) if payload_kbs else 0.0,
        "server_rss_mb": round(max(rss_mbs), 2) if rss_mbs else 0.0,
        "queue_underrun_steps": self.action_queue.underrun_steps,
        "mean_stale_steps_dropped": (
            round(float(np.mean(self.action_queue.stale_steps_dropped_history)), 2)
            if self.action_queue.stale_steps_dropped_history
            else 0.0
        ),
        "mean_overlap_steps": (
            round(float(np.mean(self.action_queue.overlap_lengths)), 2)
            if self.action_queue.overlap_lengths
            else 0.0
        ),
        "errors": list(self.worker.errors),
    }


def run_interactive(client: HilClient, max_steps: int) -> None:
  """Terminal menu to switch between the 3 language instructions interactively."""
  ep = 0
  seed = 5000
  print("\n=== SO-ARM101 Async HIL Interactive Terminal ===")
  print(f"Connected to {client.host}:{client.port} | mode={'SYNC' if client.sync_mode else 'ASYNC'}")
  while True:
    print("\nSelect instruction to execute:")
    for i, t in enumerate(sb.TASKS, start=1):
      print(f"  [{i}] {t}")
    print("  [q] Quit")
    choice = input("Enter choice (1/2/3/q): ").strip().lower()
    if choice == "q":
      break
    if choice not in ("1", "2", "3"):
      continue
    tid = int(choice) - 1
    res = client.run_episode(episode_id=ep, task_id=tid, seed=seed, max_steps=max_steps)
    print(json.dumps(res, indent=2, ensure_ascii=False))
    ep += 1
    seed += 1


def main() -> None:
  parser = argparse.ArgumentParser(description="SO-ARM101 20 Hz Async HIL Client")
  parser.add_argument("--host", type=str, default="192.168.66.2", help="RK3588 IP (default direct link 192.168.66.2)")
  parser.add_argument("--port", type=int, default=5555)
  parser.add_argument("--chunk_size", type=int, default=50)
  parser.add_argument("--queue_threshold", type=float, default=0.40)
  parser.add_argument("--jpeg_quality", type=int, default=85)
  parser.add_argument("--sync", action="store_true", help="Run synchronous blocking baseline instead of async")
  parser.add_argument("--no_realtime", action="store_true", help="Disable 20 Hz wall-clock pacing (max-speed test)")
  parser.add_argument("--interactive", action="store_true", help="Interactive terminal to switch instructions")
  parser.add_argument("--episodes_per_task", type=int, default=2)
  parser.add_argument("--max_steps", type=int, default=180)
  parser.add_argument("--base_seed", type=int, default=5000)
  parser.add_argument("--out_json", type=str, default="")
  args = parser.parse_args()

  client = HilClient(
      host=args.host,
      port=args.port,
      chunk_size=args.chunk_size,
      queue_threshold=args.queue_threshold,
      jpeg_quality=args.jpeg_quality,
      sync_mode=args.sync,
      realtime_pacing=not args.no_realtime,
  )
  try:
    if args.interactive:
      run_interactive(client, max_steps=args.max_steps)
      return

    results = []
    ep_id = 0
    for tid in range(len(sb.TASKS)):
      for k in range(args.episodes_per_task):
        seed = args.base_seed + tid * 100 + k
        res = client.run_episode(
            episode_id=ep_id, task_id=tid, seed=seed, max_steps=args.max_steps
        )
        results.append(res)
        print(
            f"[ep={ep_id:02d} T{tid+1} {res['mode']:5s}] "
            f"success={str(res['success']):5s} hz={res['actual_control_hz']:5.2f} "
            f"rtt_p50={res['rtt_p50_ms']:6.2f}ms rga_p50={res['server_decode_rga_p50_ms']:5.2f}ms "
            f"infer_p50={res['server_infer_p50_ms']:6.2f}ms "
            f"underrun={res['queue_underrun_steps']} stale_drop={res['mean_stale_steps_dropped']}"
        )
        ep_id += 1

    summary = {
        "host": args.host,
        "port": args.port,
        "mode": "sync" if args.sync else "async",
        "episodes": len(results),
        "success_rate_pct": round(100.0 * sum(r["success"] for r in results) / max(len(results), 1), 1),
        "mean_control_hz": round(float(np.mean([r["actual_control_hz"] for r in results])), 2),
        "mean_rtt_p50_ms": round(float(np.mean([r["rtt_p50_ms"] for r in results])), 2),
        "mean_decode_rga_p50_ms": round(float(np.mean([r["server_decode_rga_p50_ms"] for r in results])), 2),
        "total_underrun_steps": int(sum(r["queue_underrun_steps"] for r in results)),
        "per_episode": results,
    }
    if args.out_json:
      p = pathlib.Path(args.out_json)
      p.parent.mkdir(parents=True, exist_ok=True)
      p.write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")
    print("\n=== HIL SUMMARY ===")
    print(json.dumps({k: v for k, v in summary.items() if k != "per_episode"}, indent=2))
  finally:
    client.close()


if __name__ == "__main__":
  main()
