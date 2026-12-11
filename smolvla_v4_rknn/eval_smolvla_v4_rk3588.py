"""Stage A Real RK3588 20 Hz HIL Closed-Loop Evaluation for E2E-VLA · SmolVLA v4.

Evaluates `so101_smolvla_450_paired_20k` running live on RK3588 3-Core NPU (`192.168.66.2:5561`)
on the exact same 10 unseen paired layouts x 3 instructions = 30 episodes (`seeds 9000..9009`,
`num_steps=5`, `replan_steps=50`) as the PC baseline (`83.3%`), while recording full board telemetry:
vision_ms, prefix_ms, expert_ms, decode_ms, rtt_ms, peak VmRSS/VmHWM, and 20 Hz underrun count.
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

V4_DIR = pathlib.Path(__file__).resolve().parent
ROOT_DIR = V4_DIR.parent
sys.path.insert(0, str(ROOT_DIR))

import hil_protocol as proto  # noqa: E402
import scene_builder as sb  # noqa: E402


def write_mp4(frames: list[np.ndarray], out_mp4: pathlib.Path, fps: int = 20) -> bool:
  if not frames:
    return False
  out_mp4.parent.mkdir(parents=True, exist_ok=True)
  h, w, _ = frames[0].shape
  cmd = [
      "ffmpeg", "-y", "-v", "error",
      "-f", "rawvideo", "-pix_fmt", "rgb24", "-s", f"{w}x{h}", "-r", str(fps), "-i", "-",
      "-c:v", "libx264", "-pix_fmt", "yuv420p", "-crf", "20", str(out_mp4),
  ]
  proc = subprocess.Popen(cmd, stdin=subprocess.PIPE, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
  assert proc.stdin is not None
  for fr in frames:
    proc.stdin.write(fr.tobytes())
  proc.stdin.close()
  return proc.wait() == 0


def main() -> None:
  ap = argparse.ArgumentParser()
  ap.add_argument("--host", type=str, default="192.168.66.2")
  ap.add_argument("--port", type=int, default=5561)
  ap.add_argument("--episodes_per_task", type=int, default=10)
  ap.add_argument("--seed_base", type=int, default=9000)
  ap.add_argument("--num_steps", type=int, default=5)
  ap.add_argument("--replan_steps", type=int, default=50)
  ap.add_argument("--max_steps", type=int, default=200)
  ap.add_argument("--out_json", type=pathlib.Path, default=V4_DIR / "rk3588_smolvla_v4_hil_eval.json")
  ap.add_argument("--save_video_dir", type=pathlib.Path, default=V4_DIR / "eval_videos")
  args = ap.parse_args()

  sock = socket.create_connection((args.host, args.port), timeout=60.0)
  proto.configure_tcp_socket(sock)
  sock.settimeout(60.0)

  spec = sb.build_scene_spec(seed=0)
  model = spec.compile()
  data = mujoco.MjData(model)
  renderer = mujoco.Renderer(model, height=sb.CAMERA_HEIGHT, width=sb.CAMERA_WIDTH)
  opt_vis = mujoco.MjvOption()
  opt_vis.geomgroup[:] = [1, 1, 1, 0, 0, 0]
  j_qadr = [int(model.joint(n).qposadr[0]) for n in sb.ALL_JOINT_NAMES]
  act_ids = [int(model.actuator(n).id) for n in sb.ALL_JOINT_NAMES]

  chunk_budget_ms = float(args.replan_steps) * 50.0  # 50 steps @ 20 Hz = 2500.0 ms
  episodes: list[dict[str, Any]] = []
  all_rtt, all_srv, all_vis, all_pref, all_exp, all_dec = [], [], [], [], [], []
  peak_rss, peak_hwm = 0.0, 0.0
  underrun_cnt = 0
  t_start = time.perf_counter()

  print(f"=== [RK3588 Real HIL] SmolVLA v4 (FP16 3-Core) | host={args.host}:{args.port} | ns={args.num_steps} | replan={args.replan_steps} ===", flush=True)

  try:
    ep_id = 0
    for layout_i in range(args.episodes_per_task):
      seed = args.seed_base + layout_i
      layout_hits = []
      for tid in range(len(sb.TASKS)):
        task_text = sb.TASKS[tid]
        sb.reset_scene(model, data, seed=seed, settle_steps=60)
        action_buf: list[np.ndarray] = []
        ep_rtts: list[float] = []
        frames: list[np.ndarray] = []
        rec = (layout_i == 0 and args.save_video_dir is not None)
        success_streak = 0
        success_at: int | None = None
        chunk_idx = 0

        for step in range(args.max_steps):
          if not action_buf:
            renderer.update_scene(data, camera="top_cam", scene_option=opt_vis)
            top_rgb = renderer.render().copy()
            renderer.update_scene(data, camera="wrist_cam", scene_option=opt_vis)
            wrist_rgb = renderer.render().copy()
            qpos = np.array([float(data.qpos[a]) for a in j_qadr], dtype=np.float32)
            noise_seed = int(seed * 1009 + tid * 131 + chunk_idx)
            meta = {
                "obs_step_id": int(step),
                "episode_id": int(ep_id),
                "task_id": int(tid),
                "task": task_text,
                "qpos": [float(x) for x in qpos],
                "num_steps": int(args.num_steps),
                "noise_seed": noise_seed,
            }
            t0 = time.perf_counter()
            proto.send_request(sock, meta, proto.encode_rgb_jpeg(top_rgb, 92), proto.encode_rgb_jpeg(wrist_rgb, 92))
            resp, chunk = proto.recv_response(sock)
            rtt_ms = (time.perf_counter() - t0) * 1000.0
            ep_rtts.append(rtt_ms)
            all_rtt.append(rtt_ms)
            all_srv.append(float(resp.get("server_total_ms", rtt_ms)))
            all_vis.append(float(resp.get("vision_ms", 0.0)))
            all_pref.append(float(resp.get("prefix_ms", 0.0)))
            all_exp.append(float(resp.get("expert_ms", 0.0)))
            all_dec.append(float(resp.get("decode_ms", 0.0)))
            peak_rss = max(peak_rss, float(resp.get("rss_mb", 0.0)))
            peak_hwm = max(peak_hwm, float(resp.get("vmhwm_mb", 0.0)))
            if rtt_ms > chunk_budget_ms:
              underrun_cnt += 1
            take = min(int(args.replan_steps), int(chunk.shape[0]))
            action_buf = [chunk[i].astype(np.float64) for i in range(take)]
            chunk_idx += 1

          act = action_buf.pop(0)
          for k, aid in enumerate(act_ids):
            data.ctrl[aid] = float(act[k])
          for _ in range(sb.PHYSICS_SUBSTEPS):
            mujoco.mj_step(model, data)

          if rec:
            renderer.update_scene(data, camera="top_cam", scene_option=opt_vis)
            t_fr = renderer.render().copy()
            renderer.update_scene(data, camera="wrist_cam", scene_option=opt_vis)
            w_fr = renderer.render().copy()
            frames.append(np.concatenate([t_fr, w_fr], axis=1))

          if sb.check_task_success(model, data, task_text):
            success_streak += 1
            if success_streak >= 6:
              success_at = step + 1
              break
          else:
            success_streak = 0

        ok = success_at is not None
        layout_hits.append(ok)
        vid_path = ""
        if rec and frames:
          vp = args.save_video_dir / f"rk3588_ns{args.num_steps}_seed{seed}_task{tid}.mp4"
          if write_mp4(frames, vp):
            vid_path = str(vp)

        episodes.append({
            "episode_id": ep_id,
            "seed": seed,
            "task_id": tid,
            "task": task_text,
            "success": ok,
            "success_at_step": success_at,
            "num_chunks": chunk_idx,
            "mean_rtt_ms": round(float(np.mean(ep_rtts)), 2) if ep_rtts else 0.0,
            "video": vid_path,
        })
        print(
            f"  [seed={seed} T{tid}] {'OK  ' if ok else 'FAIL'} step={str(success_at or 200):>3s} | "
            f"chunks={chunk_idx} | rtt={np.mean(ep_rtts):.1f}ms | HWM={peak_hwm:.1f}MB",
            flush=True,
        )
        ep_id += 1
      print(f"  => Layout seed={seed} paired 3-task score: {sum(layout_hits)}/3", flush=True)
  finally:
    renderer.close()
    sock.close()

  ok_tot = sum(1 for e in episodes if e["success"])
  by_task = {}
  for tid in range(len(sb.TASKS)):
    sub = [e for e in episodes if e["task_id"] == tid]
    by_task[str(tid)] = {
        "task": sb.TASKS[tid],
        "ok": sum(1 for e in sub if e["success"]),
        "total": len(sub),
        "success_rate_pct": round(100.0 * sum(1 for e in sub if e["success"]) / max(len(sub), 1), 1),
    }
  switch_all3 = sum(
      1 for li in range(args.episodes_per_task)
      if all(e["success"] for e in episodes if e["seed"] == args.seed_base + li)
  )

  report = {
      "board": f"RK3588 ({args.host}:{args.port})",
      "checkpoint": "checkpoints/so101_smolvla_450_paired_20k",
      "precision": "all_fp16_3core_pinned",
      "num_steps": args.num_steps,
      "replan_steps": args.replan_steps,
      "chunk_budget_ms_at_20hz": chunk_budget_ms,
      "episodes_total": len(episodes),
      "success_count": ok_tot,
      "overall_success_rate_pct": round(100.0 * ok_tot / max(len(episodes), 1), 1),
      "switch_all3_ok": switch_all3,
      "switch_layouts_tested": args.episodes_per_task,
      "per_task": by_task,
      "timing": {
          "chunks_total": len(all_rtt),
          "decode_mean_ms": round(float(np.mean(all_dec)), 2),
          "vision_2cam_mean_ms": round(float(np.mean(all_vis)), 2),
          "prefix_mean_ms": round(float(np.mean(all_pref)), 2),
          "expert_mean_ms": round(float(np.mean(all_exp)), 2),
          "server_total_mean_ms": round(float(np.mean(all_srv)), 2),
          "rtt_mean_ms": round(float(np.mean(all_rtt)), 2),
          "rtt_p95_ms": round(float(np.percentile(all_rtt, 95)), 2),
          "rtt_max_ms": round(float(np.max(all_rtt)), 2),
          "underrun_20hz_count": int(underrun_cnt),
      },
      "memory": {
          "peak_rss_mb": round(peak_rss, 2),
          "peak_vmhwm_mb": round(peak_hwm, 2),
      },
      "elapsed_s": round(time.perf_counter() - t_start, 1),
      "episodes": episodes,
  }
  args.out_json.parent.mkdir(parents=True, exist_ok=True)
  args.out_json.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
  print("\n========================================================================", flush=True)
  print(f"[STAGE A SMOLVLA V4 RK3588 HIL DONE in {report['elapsed_s']}s]", flush=True)
  print(f"  Overall SR (30 eps) : {ok_tot}/{len(episodes)} ({report['overall_success_rate_pct']}%) | Paired 3/3 layouts={switch_all3}/{args.episodes_per_task}", flush=True)
  pt_str = {k: f"{v['ok']}/{v['total']} ({v['success_rate_pct']}%)" for k, v in by_task.items()}
  print(f"  Per-Task SR         : {pt_str}", flush=True)
  print(f"  Latency (num_steps={args.num_steps}): vis={report['timing']['vision_2cam_mean_ms']}ms | pref={report['timing']['prefix_mean_ms']}ms | exp={report['timing']['expert_mean_ms']}ms | RTT={report['timing']['rtt_mean_ms']}ms (max={report['timing']['rtt_max_ms']}ms)", flush=True)
  print(f"  20 Hz Underruns     : {underrun_cnt}/{len(all_rtt)} (budget={chunk_budget_ms}ms)", flush=True)
  print(f"  Peak Board Memory   : VmRSS={peak_rss:.2f} MB | VmHWM={peak_hwm:.2f} MB", flush=True)
  print(f"  Report              : {args.out_json}", flush=True)
  print("========================================================================", flush=True)


if __name__ == "__main__":
  main()
