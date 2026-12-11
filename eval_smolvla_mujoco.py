"""PC MuJoCo 3-instruction evaluation & Flow-Matching `num_steps` ablation (10 vs 5 vs 3).

Evaluates a fine-tuned SmolVLA checkpoint on our exact SO-ARM101 multi-object scene:
  - 3 language instructions:
      0: "pick the red cube and place it into the blue tray"
      1: "pick the green cube and place it on top of the box"
      2: "pick the yellow cube and place it into the gray tray"
  - Paired Common Random Numbers (CRN): identical scene seeds across all `num_steps`
    settings (`10, 5, 3`) AND same-layout 3-instruction switching test (same cube layout,
    change ONLY the text prompt to verify accurate target-cube & placement switching!).
  - Supports TWO backends:
      1) `--backend tcp` (default on Windows PC: connects to `smolvla_policy_server.py`
         running in WSL `lerobot_export`, zero extra Windows packages needed!)
      2) `--backend local` (in-process PyTorch `SmolVLAPolicy` if `torch` + `lerobot`
         are installed in the same Python environment)

Examples:
  # Option A (Recommended on Windows: run server in WSL, eval in Windows .venv):
  #   WSL:     ~/anaconda3/envs/lerobot_export/bin/python smolvla_policy_server.py --ckpt ./checkpoints/so101_smolvla_20k --port 5556
  #   Windows: .venv\\Scripts\\python.exe eval_smolvla_mujoco.py --backend tcp --host 127.0.0.1 --port 5556 --episodes_per_task 20 --num_steps_list 10,5,3 --save_videos

  # Option B (Single process if torch + lerobot + mujoco are in the same env):
  #   python eval_smolvla_mujoco.py --backend local --ckpt ./checkpoints/so101_smolvla_20k --episodes_per_task 20 --num_steps_list 10,5,3
"""

from __future__ import annotations

import argparse
import json
import pathlib
import socket
import subprocess
import sys
import time
from typing import Any

import mujoco
import numpy as np

ROOT = pathlib.Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))

import hil_protocol as proto
import scene_builder as sb


class PolicyClientBase:
  def predict_chunk(
      self,
      top_rgb: np.ndarray,
      wrist_rgb: np.ndarray,
      qpos: np.ndarray,
      task_text: str,
      *,
      num_steps: int,
      noise_seed: int | None,
      obs_step_id: int,
      episode_id: int,
  ) -> tuple[np.ndarray, float]:
    raise NotImplementedError

  def close(self) -> None:
    pass


class TcpSmolVlaClient(PolicyClientBase):
  def __init__(self, host: str, port: int, jpeg_quality: int = 92, timeout_s: float = 120.0, connect_wait_s: float = 45.0) -> None:
    self.host = host
    self.port = int(port)
    self.jpeg_quality = int(jpeg_quality)
    deadline = time.perf_counter() + connect_wait_s
    last_err: Exception | None = None
    while True:
      try:
        self.sock = socket.create_connection((self.host, self.port), timeout=timeout_s)
        break
      except OSError as exc:
        last_err = exc
        if time.perf_counter() >= deadline:
          raise ConnectionError(f"Could not connect to {self.host}:{self.port}: {last_err}") from exc
        time.sleep(1.0)
    proto.configure_tcp_socket(self.sock)
    self.sock.settimeout(timeout_s)

  def predict_chunk(
      self,
      top_rgb: np.ndarray,
      wrist_rgb: np.ndarray,
      qpos: np.ndarray,
      task_text: str,
      *,
      num_steps: int,
      noise_seed: int | None,
      obs_step_id: int,
      episode_id: int,
  ) -> tuple[np.ndarray, float]:
    top_jpg = proto.encode_rgb_jpeg(top_rgb, quality=self.jpeg_quality)
    wrist_jpg = proto.encode_rgb_jpeg(wrist_rgb, quality=self.jpeg_quality)
    meta = {
        "obs_step_id": int(obs_step_id),
        "episode_id": int(episode_id),
        "task": task_text,
        "qpos": [float(x) for x in qpos],
        "num_steps": int(num_steps),
        "noise_seed": noise_seed,
    }
    t0 = time.perf_counter()
    proto.send_request(self.sock, meta, top_jpg, wrist_jpg)
    resp_meta, actions = proto.recv_response(self.sock)
    wall_ms = (time.perf_counter() - t0) * 1000.0
    infer_ms = float(resp_meta.get("infer_ms", wall_ms))
    return actions, infer_ms

  def close(self) -> None:
    try:
      self.sock.close()
    except OSError:
      pass


class LocalSmolVlaClient(PolicyClientBase):
  def __init__(self, ckpt_path: str, device: str = "auto", use_amp: bool = True) -> None:
    from smolvla_policy_server import SmolVlaRunner

    self.runner = SmolVlaRunner(ckpt_path=ckpt_path, device=device, use_amp=use_amp)

  def predict_chunk(
      self,
      top_rgb: np.ndarray,
      wrist_rgb: np.ndarray,
      qpos: np.ndarray,
      task_text: str,
      *,
      num_steps: int,
      noise_seed: int | None,
      obs_step_id: int,
      episode_id: int,
  ) -> tuple[np.ndarray, float]:
    return self.runner.predict_chunk(
        top_rgb=top_rgb,
        wrist_rgb=wrist_rgb,
        qpos=qpos,
        task_text=task_text,
        num_steps=num_steps,
        noise_seed=noise_seed,
    )


def _write_side_by_side_mp4(frames: list[np.ndarray], out_mp4: pathlib.Path, fps: int = 20) -> bool:
  """Encodes RGB frames `[H, W, 3]` uint8 into H.264 MP4 using ffmpeg if available."""
  if not frames:
    return False
  out_mp4.parent.mkdir(parents=True, exist_ok=True)
  h, w, _ = frames[0].shape
  cmd = [
      "ffmpeg",
      "-y",
      "-v",
      "error",
      "-f",
      "rawvideo",
      "-pix_fmt",
      "rgb24",
      "-s",
      f"{w}x{h}",
      "-r",
      str(fps),
      "-i",
      "-",
      "-c:v",
      "libx264",
      "-pix_fmt",
      "yuv420p",
      "-crf",
      "20",
      str(out_mp4),
  ]
  try:
    proc = subprocess.Popen(cmd, stdin=subprocess.PIPE)
    assert proc.stdin is not None
    for fr in frames:
      proc.stdin.write(fr.tobytes())
    proc.stdin.close()
    return proc.wait() == 0
  except FileNotFoundError:
    return False


class MuJoCoSmolVlaEvaluator:
  def __init__(self, client: PolicyClientBase) -> None:
    self.client = client
    self.spec = sb.build_scene_spec(seed=0)
    self.model = self.spec.compile()
    self.data = mujoco.MjData(self.model)
    self.renderer = mujoco.Renderer(self.model, height=sb.CAMERA_HEIGHT, width=sb.CAMERA_WIDTH)
    self.opt_vis = mujoco.MjvOption()
    self.opt_vis.geomgroup[:] = [1, 1, 1, 0, 0, 0]
    self.j_qadr = [int(self.model.joint(n).qposadr[0]) for n in sb.ALL_JOINT_NAMES]
    self.act_ids = [int(self.model.actuator(n).id) for n in sb.ALL_JOINT_NAMES]

  def close(self) -> None:
    self.renderer.close()
    self.client.close()

  def _read_qpos(self) -> np.ndarray:
    return np.array([float(self.data.qpos[a]) for a in self.j_qadr], dtype=np.float32)

  def _render_pair(self) -> tuple[np.ndarray, np.ndarray]:
    self.renderer.update_scene(self.data, camera="top_cam", scene_option=self.opt_vis)
    top_rgb = self.renderer.render().copy()
    self.renderer.update_scene(self.data, camera="wrist_cam", scene_option=self.opt_vis)
    wrist_rgb = self.renderer.render().copy()
    return top_rgb, wrist_rgb

  def run_episode(
      self,
      *,
      episode_id: int,
      task_id: int,
      seed: int,
      num_steps: int,
      max_steps: int = 200,
      replan_steps: int = 25,
      settle_confirm_steps: int = 6,
      record_video: pathlib.Path | None = None,
  ) -> dict[str, Any]:
    task_text = sb.TASKS[task_id]
    sb.reset_scene(self.model, self.data, seed=seed, settle_steps=60)

    action_buf: list[np.ndarray] = []
    infer_ms_list: list[float] = []
    frames: list[np.ndarray] = []
    success_streak = 0
    success_at_step: int | None = None
    chunk_idx = 0

    for step in range(max_steps):
      if not action_buf:
        top_rgb, wrist_rgb = self._render_pair()
        qpos = self._read_qpos()
        # Paired CRN noise seed: depends on (seed, task_id, chunk_idx), independent of num_steps!
        noise_seed = int(seed * 1009 + task_id * 131 + chunk_idx)
        chunk, infer_ms = self.client.predict_chunk(
            top_rgb=top_rgb,
            wrist_rgb=wrist_rgb,
            qpos=qpos,
            task_text=task_text,
            num_steps=num_steps,
            noise_seed=noise_seed,
            obs_step_id=step,
            episode_id=episode_id,
        )
        infer_ms_list.append(infer_ms)
        take = min(int(replan_steps), int(chunk.shape[0]))
        action_buf = [chunk[i].astype(np.float64) for i in range(take)]
        chunk_idx += 1

      act = action_buf.pop(0)
      for i, aid in enumerate(self.act_ids):
        self.data.ctrl[aid] = float(act[i])
      for _ in range(sb.PHYSICS_SUBSTEPS):
        mujoco.mj_step(self.model, self.data)

      if record_video is not None:
        top_rgb, wrist_rgb = self._render_pair()
        frames.append(np.concatenate([top_rgb, wrist_rgb], axis=1))

      if sb.check_task_success(self.model, self.data, task_text):
        success_streak += 1
        if success_streak >= settle_confirm_steps:
          success_at_step = step + 1
          break
      else:
        success_streak = 0

    # Also inspect whether a WRONG cube ended up moved or placed (diagnostics for prompt switching)
    wrong_task_hits = [
        tid for tid, txt in enumerate(sb.TASKS)
        if tid != task_id and sb.check_task_success(self.model, self.data, txt)
    ]

    video_ok = False
    if record_video is not None and frames:
      video_ok = _write_side_by_side_mp4(frames, record_video, fps=sb.CONTROL_HZ)

    return {
        "episode_id": episode_id,
        "task_id": task_id,
        "task": task_text,
        "seed": seed,
        "num_steps": num_steps,
        "success": success_at_step is not None,
        "success_at_step": success_at_step,
        "steps_run": step + 1,
        "num_chunks": len(infer_ms_list),
        "mean_infer_ms": round(float(np.mean(infer_ms_list)), 2) if infer_ms_list else 0.0,
        "wrong_task_hits": wrong_task_hits,
        "video": str(record_video) if video_ok else None,
    }


def _print_summary_table(results_by_steps: dict[int, dict[str, Any]]) -> None:
  print("\n=== PC MUJOCO SMOLVLA 3-TASK & FLOW-MATCHING `num_steps` COMPARISON ===")
  header = (
      "| num_steps | Red->Blue | Green->Box | Yellow->Gray | **Overall SR** | "
      "Same-Layout Switch (3/3) | Mean Steps (ok) | Mean Chunk Infer |"
  )
  sep = "| --- | --- | --- | --- | --- | --- | --- | --- |"
  print(header)
  print(sep)
  for ns, s in results_by_steps.items():
    t0 = s["per_task"]["0"]["success_rate_pct"]
    t1 = s["per_task"]["1"]["success_rate_pct"]
    t2 = s["per_task"]["2"]["success_rate_pct"]
    ov = s["overall_success_rate_pct"]
    sw = f"{s['switch_all3_ok']}/{s['switch_layouts_tested']}"
    ms = f"{s['mean_steps_on_success']:.1f}" if s["mean_steps_on_success"] is not None else "-"
    inf = f"{s['mean_chunk_infer_ms']:.1f} ms"
    print(f"| `{ns}` | {t0:.1f}% | {t1:.1f}% | {t2:.1f}% | **{ov:.1f}%** | {sw} | {ms} | {inf} |")


def main() -> None:
  parser = argparse.ArgumentParser(description="PC MuJoCo 3-task SmolVLA Evaluator (num_steps=10/5/3)")
  parser.add_argument("--backend", choices=["tcp", "local"], default="tcp")
  parser.add_argument("--ckpt", type=str, default="", help="Required for --backend local")
  parser.add_argument("--device", type=str, default="auto", choices=["auto", "cuda", "cpu"])
  parser.add_argument("--host", type=str, default="127.0.0.1", help="Policy server host for --backend tcp")
  parser.add_argument("--port", type=int, default=5556, help="Policy server port for --backend tcp")
  parser.add_argument("--episodes_per_task", type=int, default=10, help="Paired episodes per task (10 or 20)")
  parser.add_argument("--seed_base", type=int, default=9000, help="Held-out eval seed base (disjoint from train seeds)")
  parser.add_argument("--num_steps_list", type=str, default="10,5,3", help="Comma-separated Flow Matching step counts")
  parser.add_argument("--max_steps", type=int, default=200, help="Max 20 Hz steps per episode (10.0 s)")
  parser.add_argument("--replan_steps", type=int, default=25, help="Action steps executed before replanning (<=50)")
  parser.add_argument("--save_videos", action="store_true", help="Record side-by-side MP4 for first episode of each task")
  parser.add_argument("--out_json", type=str, default="audit_out/pc_smolvla_eval.json")
  args = parser.parse_args()

  num_steps_list = [int(x.strip()) for x in args.num_steps_list.split(",") if x.strip()]
  if args.backend == "local":
    if not args.ckpt:
      raise ValueError("--ckpt is required when using --backend local")
    client: PolicyClientBase = LocalSmolVlaClient(args.ckpt, device=args.device)
  else:
    client = TcpSmolVlaClient(args.host, args.port)

  evaluator = MuJoCoSmolVlaEvaluator(client)
  vid_dir = ROOT / "audit_out" / "eval_videos"
  results_by_steps: dict[int, dict[str, Any]] = {}

  try:
    # Use IDENTICAL layout seeds across all 3 tasks (seed_base + k) so EVERY seed k tests
    # genuine language-conditioned switching (same 3 cubes on table, only text prompt changes)!
    eval_seeds = [args.seed_base + k for k in range(args.episodes_per_task)]

    for ns in num_steps_list:
      print(f"\n================ Evaluating Flow Matching num_steps={ns} ================")
      episodes: list[dict[str, Any]] = []
      ep_counter = 0

      for k, seed in enumerate(eval_seeds):
        for task_id in range(len(sb.TASKS)):
          vid_path = (
              vid_dir / f"ns{ns}_seed{seed}_task{task_id}.mp4"
              if (args.save_videos and k == 0)
              else None
          )
          res = evaluator.run_episode(
              episode_id=ep_counter,
              task_id=task_id,
              seed=seed,
              num_steps=ns,
              max_steps=args.max_steps,
              replan_steps=args.replan_steps,
              record_video=vid_path,
          )
          episodes.append(res)
          ep_counter += 1
          status = f"OK@{res['success_at_step']}" if res["success"] else "FAIL"
          print(
              f"  [ns={ns:2d} seed={seed} task={task_id}] {status:8s} "
              f"steps={res['steps_run']:3d} infer={res['mean_infer_ms']:6.1f}ms "
              f"wrong={res['wrong_task_hits']}"
          )

      per_task: dict[str, Any] = {}
      for tid in range(len(sb.TASKS)):
        sub = [e for e in episodes if e["task_id"] == tid]
        ok_cnt = sum(1 for e in sub if e["success"])
        per_task[str(tid)] = {
            "task": sb.TASKS[tid],
            "ok": ok_cnt,
            "total": len(sub),
            "success_rate_pct": round(100.0 * ok_cnt / max(1, len(sub)), 2),
        }

      # Count layouts where ALL 3 instructions succeeded on the exact same cube layout!
      switch_all3 = 0
      for seed in eval_seeds:
        sub_s = [e for e in episodes if e["seed"] == seed]
        if len(sub_s) == len(sb.TASKS) and all(e["success"] for e in sub_s):
          switch_all3 += 1

      ok_steps = [e["success_at_step"] for e in episodes if e["success_at_step"] is not None]
      overall_sr = round(100.0 * sum(1 for e in episodes if e["success"]) / max(1, len(episodes)), 2)
      results_by_steps[ns] = {
          "num_steps": ns,
          "replan_steps": args.replan_steps,
          "overall_success_rate_pct": overall_sr,
          "switch_all3_ok": switch_all3,
          "switch_layouts_tested": len(eval_seeds),
          "mean_steps_on_success": round(float(np.mean(ok_steps)), 2) if ok_steps else None,
          "mean_chunk_infer_ms": round(float(np.mean([e["mean_infer_ms"] for e in episodes])), 2),
          "per_task": per_task,
          "episodes": episodes,
      }
  finally:
    evaluator.close()

  _print_summary_table(results_by_steps)
  out_path = ROOT / args.out_json
  out_path.parent.mkdir(parents=True, exist_ok=True)
  payload = {
      "backend": args.backend,
      "ckpt": args.ckpt,
      "episodes_per_task": args.episodes_per_task,
      "seed_base": args.seed_base,
      "replan_steps": args.replan_steps,
      "num_steps_list": num_steps_list,
      "results": {str(k): v for k, v in results_by_steps.items()},
  }
  out_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
  print(f"\n[eval] Saved full evaluation report -> {out_path}")


if __name__ == "__main__":
  main()
