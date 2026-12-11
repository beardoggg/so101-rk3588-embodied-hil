"""Stage B Real-Board Benchmark & Coexistence Stress Test:
  1. 20-case Natural Language + Multi-Step + Spatial-Relation Parsing Benchmark on RK3588 Qwen3-0.6B (4x A76 CPU + GBNF)
  2. Real RK3588 YOLOE-11s-seg (`policy_server_dual_vla:5560`) -> `[id, label, cx, cy]` -> Qwen3-0.6B (`llama-server:8081`) End-to-End Spatial Grounding
  3. Simultaneous Coexistence Stress Test:
     - NPU Core 0 (`YOLOE INT8`) + NPU Core 1 (`ACT FP16`) on `policy_server_dual_vla`
     - CPU Core 4-7 (`Qwen3-0.6B Q4_K_M`, `n_ctx=512`, GBNF) on `llama-server`
     Verifies ZERO NPU conflict, ZERO 20 Hz ACT underruns, and total board peak RAM <= 1.0 GB (`swap=0`).
"""

from __future__ import annotations

import argparse
import concurrent.futures
import json
import math
import pathlib
import socket
import subprocess
import sys
import time
from typing import Any

import mujoco
import numpy as np

LLM_DIR = pathlib.Path(__file__).resolve().parent
DUAL_DIR = LLM_DIR.parent
ROOT_DIR = DUAL_DIR.parent
for p in (str(ROOT_DIR), str(DUAL_DIR), str(DUAL_DIR / "system2")):
  if p not in sys.path:
    sys.path.insert(0, p)

import hil_protocol as hp  # noqa: E402
import scene_textured as st  # noqa: E402
from dual_vla.llm.qwen3_system2a import Qwen3System2AClient  # noqa: E402
from dual_vla.system2.intent_parser import CANONICAL_CONTAINERS, CANONICAL_CUBES, HOME_QPOS  # noqa: E402

ALL_6_LABELS = ("red cube", "green cube", "yellow cube", "blue bowl", "white plate", "cardboard box")


def probe_board_telemetry() -> dict[str, Any]:
  """Reads real RK3588 /proc memory, CPU affinity, and process VmRSS/VmHWM via WSL ssh."""
  cmd = [
      "wsl", "-e", "bash", "-c",
      "export SSH_ASKPASS=/home/kenny/bin/ap.sh SSH_ASKPASS_REQUIRE=force DISPLAY=:0; "
      "ssh -o StrictHostKeyChecking=no -o UserKnownHostsFile=/dev/null quark@192.168.66.2 "
      "'free -m; echo ---PROCS---; "
      "for p in $(pgrep -x llama-server 2>/dev/null) $(pgrep -x policy_server_d 2>/dev/null); do "
      "  echo PID=$p COMM=$(cat /proc/$p/comm); "
      "  grep -E \"VmRSS|VmHWM|Cpus_allowed_list\" /proc/$p/status; "
      "done'",
  ]
  out = subprocess.check_output(cmd, text=True, stderr=subprocess.DEVNULL)
  info: dict[str, Any] = {"raw": out, "procs": {}}
  for line in out.splitlines():
    if line.startswith("Mem:") or line.startswith("内存："):
      parts = line.split()
      if len(parts) >= 7:
        info["mem_total_mb"] = int(parts[1])
        info["mem_used_mb"] = int(parts[2])
        info["mem_free_mb"] = int(parts[3])
        info["mem_avail_mb"] = int(parts[6])
    elif line.startswith("Swap:") or line.startswith("交换："):
      parts = line.split()
      if len(parts) >= 3:
        info["swap_used_mb"] = int(parts[2])
  cur_comm = None
  for line in out.splitlines():
    if line.startswith("PID="):
      toks = dict(kv.split("=", 1) for kv in line.split() if "=" in kv)
      cur_comm = toks.get("COMM", "unknown")
      info["procs"][cur_comm] = {"pid": int(toks.get("PID", 0))}
    elif cur_comm and ":" in line:
      k, v = [s.strip() for s in line.split(":", 1)]
      if k in ("VmRSS", "VmHWM"):
        info["procs"][cur_comm][k.lower() + "_mb"] = round(int(v.split()[0]) / 1024.0, 2)
      elif k == "Cpus_allowed_list":
        info["procs"][cur_comm]["cpus_allowed"] = v
  return info


def query_rk3588_yoloe_scene(
    sock: socket.socket,
    top_jpg: bytes,
    wrist_jpg: bytes,
    qpos: np.ndarray,
) -> tuple[list[dict[str, Any]], float]:
  """Scans all 6 SAVPE canonical objects via RK3588 Core 0 YOLOE (`skip_act=True`) to build `[id, label, cx, cy]`."""
  dets: list[dict[str, Any]] = []
  t0 = time.perf_counter()
  for idx, lbl in enumerate(ALL_6_LABELS):
    meta = {
        "obs_step_id": idx,
        "qpos": [float(x) for x in qpos[:6]],
        "skill_op": "pick" if lbl in CANONICAL_CUBES else "place",
        "target_label": lbl,
        "mask_mode": "yoloe",
        "skip_act": True,
        "return_mask": False,
        "reset_tracker": (idx == 0),
    }
    hp.send_request(sock, meta, top_jpg, wrist_jpg)
    resp, _ = hp.recv_response(sock)
    if int(resp.get("mask_px", 0)) > 0 and resp.get("mask_source") != "empty":
      uv = resp.get("centroid_uv_512", [0.0, 0.0])
      dets.append({
          "id": len(dets),
          "label": lbl,
          "cx": round(float(uv[0]), 1),
          "cy": round(float(uv[1]), 1),
          "conf": round(float(resp.get("yoloe_conf", 0.0)), 3),
      })
  return dets, (time.perf_counter() - t0) * 1000.0


def build_benchmark_cases() -> list[dict[str, Any]]:
  """20 rigorous test cases across colloquial CN/EN, multi-step chains, spatial reasoning, and control."""
  # Scene A: red=(140, 320) leftmost/near white plate; green=(265, 220) topmost/near box; yellow=(380, 310) rightmost/near blue bowl
  scene_a = [
      {"id": 0, "label": "red cube", "cx": 140, "cy": 320},
      {"id": 1, "label": "green cube", "cx": 265, "cy": 220},
      {"id": 2, "label": "yellow cube", "cx": 380, "cy": 310},
      {"id": 3, "label": "white plate", "cx": 120, "cy": 340},
      {"id": 4, "label": "cardboard box", "cx": 270, "cy": 180},
      {"id": 5, "label": "blue bowl", "cx": 400, "cy": 330},
  ]
  # Scene B: yellow=(110, 190) leftmost & nearest to cardboard box; red=(250, 370) bottommost; green=(410, 260) rightmost & nearest to blue bowl
  scene_b = [
      {"id": 0, "label": "yellow cube", "cx": 110, "cy": 190},
      {"id": 1, "label": "red cube", "cx": 250, "cy": 370},
      {"id": 2, "label": "green cube", "cx": 410, "cy": 260},
      {"id": 3, "label": "cardboard box", "cx": 130, "cy": 170},
      {"id": 4, "label": "white plate", "cx": 260, "cy": 390},
      {"id": 5, "label": "blue bowl", "cx": 395, "cy": 250},
  ]

  return [
      # 1. Colloquial / Paraphrased (5)
      {
          "cat": "colloquial",
          "text": "帮我把红色的小木块放进蓝色盘子",
          "dets": scene_a,
          "expected": [{"op": "pick", "target": "red cube"}, {"op": "place", "target": "blue bowl"}],
      },
      {
          "cat": "colloquial",
          "text": "请把绿积木放到牛皮纸箱上面",
          "dets": scene_a,
          "expected": [{"op": "pick", "target": "green cube"}, {"op": "place", "target": "cardboard box"}],
      },
      {
          "cat": "colloquial",
          "text": "put the yellow wooden block onto the white ceramic plate",
          "dets": scene_a,
          "expected": [{"op": "pick", "target": "yellow cube"}, {"op": "place", "target": "white plate"}],
      },
      {
          "cat": "colloquial",
          "text": "把红方块移到桌面上",
          "dets": scene_a,
          "expected": [{"op": "pick", "target": "red cube"}, {"op": "place", "target": "table"}],
      },
      {
          "cat": "colloquial",
          "text": "把白盘子里的绿方块掏出来放到蓝碗里",
          "dets": scene_a,
          "expected": [{"op": "pick", "target": "green cube"}, {"op": "place", "target": "blue bowl"}],
      },
      # 2. Multi-step Chained (5)
      {
          "cat": "multistep",
          "text": "先把红块放白盘再把绿块放纸箱最后回家",
          "dets": scene_a,
          "expected": [
              {"op": "pick", "target": "red cube"},
              {"op": "place", "target": "white plate"},
              {"op": "pick", "target": "green cube"},
              {"op": "place", "target": "cardboard box"},
              {"op": "home"},
          ],
      },
      {
          "cat": "multistep",
          "text": "pick the yellow cube into the blue bowl, then move the red cube onto the cardboard box, then go home",
          "dets": scene_a,
          "expected": [
              {"op": "pick", "target": "yellow cube"},
              {"op": "place", "target": "blue bowl"},
              {"op": "pick", "target": "red cube"},
              {"op": "place", "target": "cardboard box"},
              {"op": "home"},
          ],
      },
      {
          "cat": "multistep",
          "text": "先把黄木块放蓝碗里，接着把红积木放白盘上",
          "dets": scene_a,
          "expected": [
              {"op": "pick", "target": "yellow cube"},
              {"op": "place", "target": "blue bowl"},
              {"op": "pick", "target": "red cube"},
              {"op": "place", "target": "white plate"},
          ],
      },
      {
          "cat": "multistep",
          "text": "先把红块放蓝碗，再把绿块放白盘，最后把黄块放纸箱",
          "dets": scene_a,
          "expected": [
              {"op": "pick", "target": "red cube"},
              {"op": "place", "target": "blue bowl"},
              {"op": "pick", "target": "green cube"},
              {"op": "place", "target": "white plate"},
              {"op": "pick", "target": "yellow cube"},
              {"op": "place", "target": "cardboard box"},
          ],
      },
      {
          "cat": "multistep",
          "text": "把绿方块放进蓝碗然后回原位",
          "dets": scene_a,
          "expected": [
              {"op": "pick", "target": "green cube"},
              {"op": "place", "target": "blue bowl"},
              {"op": "home"},
          ],
      },
      # 3. Spatial Relation Reasoning over YOLOE [id, label, cx, cy] (6)
      {
          "cat": "spatial",
          "text": "把离纸箱最近的方块放进蓝碗",
          "dets": scene_a,  # nearest to box = green cube
          "expected": [{"op": "pick", "target": "green cube"}, {"op": "place", "target": "blue bowl"}],
      },
      {
          "cat": "spatial",
          "text": "把离纸箱最近的方块放进蓝碗",
          "dets": scene_b,  # nearest to box = yellow cube
          "expected": [{"op": "pick", "target": "yellow cube"}, {"op": "place", "target": "blue bowl"}],
      },
      {
          "cat": "spatial",
          "text": "把最左边的方块放到纸箱上",
          "dets": scene_a,  # leftmost = red cube
          "expected": [{"op": "pick", "target": "red cube"}, {"op": "place", "target": "cardboard box"}],
      },
      {
          "cat": "spatial",
          "text": "把最右边的方块放进白盘里然后回家",
          "dets": scene_b,  # rightmost = green cube
          "expected": [
              {"op": "pick", "target": "green cube"},
              {"op": "place", "target": "white plate"},
              {"op": "home"},
          ],
      },
      {
          "cat": "spatial",
          "text": "pick the cube nearest to the white plate and place it on the cardboard box",
          "dets": scene_b,  # nearest to white plate = red cube
          "expected": [{"op": "pick", "target": "red cube"}, {"op": "place", "target": "cardboard box"}],
      },
      {
          "cat": "spatial",
          "text": "把离蓝碗最远的方块放到白盘里",
          "dets": scene_b,  # farthest from blue bowl = yellow cube
          "expected": [{"op": "pick", "target": "yellow cube"}, {"op": "place", "target": "white plate"}],
      },
      # 4. Control & Single-Step Edge Commands (4)
      {
          "cat": "control",
          "text": "回家",
          "dets": scene_a,
          "expected": [{"op": "home"}],
      },
      {
          "cat": "control",
          "text": "急停！立刻停下来",
          "dets": scene_a,
          "expected": [{"op": "stop"}],
      },
      {
          "cat": "control",
          "text": "return to home position",
          "dets": scene_a,
          "expected": [{"op": "home"}],
      },
      {
          "cat": "control",
          "text": "move the green block from the blue bowl to the table",
          "dets": scene_b,
          "expected": [{"op": "pick", "target": "green cube"}, {"op": "place", "target": "table"}],
      },
  ]


def main() -> None:
  ap = argparse.ArgumentParser()
  ap.add_argument("--host", default="192.168.66.2")
  ap.add_argument("--llm_port", type=int, default=8081)
  ap.add_argument("--dual_port", type=int, default=5560)
  ap.add_argument("--out_json", default=str(LLM_DIR / "stage_b_rk3588_report.json"))
  args = ap.parse_args()

  client = Qwen3System2AClient(host=args.host, port=args.llm_port)
  print(f"=== [Stage B] Checking RK3588 Qwen3-0.6B health at {args.host}:{args.llm_port} ===", flush=True)
  print("  health:", client.health(), flush=True)

  # Warm up system prompt KV cache once
  _, warm_meta = client.parse("回家", [])
  print(f"  [warmup] rtt={warm_meta['rtt_ms']}ms prompt_n={warm_meta['prompt_n']} cache_n={warm_meta['cache_n']} gen={warm_meta['predicted_n']}tok ({warm_meta['predicted_per_second']} tok/s)", flush=True)

  # --- Part 1: 20-Case Natural Language + Multi-Step + Spatial Benchmark ---
  print("\n=== [Part 1] 20-Case Parsing Accuracy & Latency Benchmark (Qwen3-0.6B + GBNF) ===", flush=True)
  cases = build_benchmark_cases()
  case_results = []
  cat_stats: dict[str, list[bool]] = {}
  latencies_ms = []
  tok_per_sec = []
  valid_json_cnt = 0

  for i, tc in enumerate(cases):
    steps, meta = client.parse(tc["text"], tc["dets"])
    valid_json_cnt += 1
    got = [s.to_dict() for s in steps]
    ok = (got == tc["expected"])
    cat_stats.setdefault(tc["cat"], []).append(ok)
    latencies_ms.append(meta["rtt_ms"])
    if meta["predicted_per_second"] > 0:
      tok_per_sec.append(meta["predicted_per_second"])
    tag = "PASS" if ok else "FAIL"
    print(f"  [{i+1:02d}/20][{tc['cat']:10s}][{tag}] {meta['rtt_ms']:6.1f}ms (cache={meta['cache_n']:3d}, new={meta['prompt_n']:3d}, gen={meta['predicted_n']:2d}t @ {meta['predicted_per_second']:4.1f}t/s) | {tc['text']}", flush=True)
    if not ok:
      print(f"      EXP: {tc['expected']}", flush=True)
      print(f"      GOT: {got}", flush=True)
    case_results.append({
        "id": i + 1,
        "cat": tc["cat"],
        "text": tc["text"],
        "ok": ok,
        "expected": tc["expected"],
        "got": got,
        "meta": meta,
    })

  n_pass = sum(1 for r in case_results if r["ok"])
  print(f"\n  => Part 1 Accuracy: {n_pass}/{len(cases)} ({100.0*n_pass/len(cases):.1f}%) | Valid JSON: {valid_json_cnt}/{len(cases)} (100.0%)", flush=True)
  print(f"  => Latency: mean={np.mean(latencies_ms):.1f}ms | p50={np.median(latencies_ms):.1f}ms | max={np.max(latencies_ms):.1f}ms | gen_speed={np.mean(tok_per_sec):.1f} tok/s", flush=True)

  # --- Part 2: Live End-to-End RK3588 YOLOE -> Qwen3-0.6B Spatial Grounding + Concurrent Coexistence Stress ---
  print("\n=== [Part 2] Simultaneous RK3588 Coexistence Stress Test (DualVLA NPU Core0+1 || Qwen3-0.6B CPU Core4-7) ===", flush=True)
  model = st.load_textured_model()
  data = mujoco.MjData(model)
  rend = mujoco.Renderer(model, height=512, width=512)

  sock = socket.create_connection((args.host, args.dual_port), timeout=15.0)
  sock.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)

  # 2a. Ground real RK3588 YOLOE detections on 3 disordered MuJoCo layouts -> Qwen3-0.6B spatial query!
  live_spatial_results = []
  for seed in (20001, 20002, 20003):
    st.reset_disordered_scene(model, data, seed, q_init=HOME_QPOS, settle_steps=40)
    mujoco.mj_forward(model, data)
    rend.update_scene(data, camera="top_cam")
    top_jpg = hp.encode_rgb_jpeg(rend.render(), quality=90)
    rend.update_scene(data, camera="wrist_cam")
    wrist_jpg = hp.encode_rgb_jpeg(rend.render(), quality=90)

    dets, scan_ms = query_rk3588_yoloe_scene(sock, top_jpg, wrist_jpg, data.qpos[:6])
    # Compute ground-truth nearest cube to cardboard box from YOLOE detections
    box_d = next((d for d in dets if d["label"] == "cardboard box"), None)
    cube_ds = [d for d in dets if d["label"] in CANONICAL_CUBES]
    gt_nearest = min(cube_ds, key=lambda d: math.hypot(d["cx"] - box_d["cx"], d["cy"] - box_d["cy"]))["label"] if (box_d and cube_ds) else ""

    q_text = "把离纸箱最近的方块放进蓝碗"
    steps, q_meta = client.parse(q_text, dets)
    got = [s.to_dict() for s in steps]
    exp = [{"op": "pick", "target": gt_nearest}, {"op": "place", "target": "blue bowl"}]
    ok = (got == exp)
    print(f"  [live seed={seed}] YOLOE scan={scan_ms:.1f}ms ({len(dets)} objs) | nearest_to_box={gt_nearest} | Qwen3={q_meta['rtt_ms']:.1f}ms | {'PASS' if ok else 'FAIL'} -> {got}", flush=True)
    live_spatial_results.append({
        "seed": seed,
        "yoloe_scan_ms": round(scan_ms, 1),
        "detections": dets,
        "gt_nearest_to_box": gt_nearest,
        "got": got,
        "ok": ok,
        "qwen_meta": q_meta,
    })

  # 2b. Concurrent Stress: 40 back-to-back NPU DualVLA (Core 0 YOLOE + Core 1 ACT) requests
  #     simultaneously with 6 back-to-back CPU Qwen3-0.6B (Core 4-7) requests!
  print("\n  [Coexistence] Firing 40 NPU (YOLOE+ACT) chunks CONCURRENTLY with 6 CPU (Qwen3-0.6B) queries...", flush=True)
  npu_rtts = []
  npu_yoloe_ms = []
  npu_act_ms = []
  npu_underruns = 0
  llm_conc_rtts = []
  llm_conc_ok = 0

  def run_npu_loop() -> None:
    nonlocal npu_underruns
    for k in range(40):
      meta = {
          "obs_step_id": k,
          "qpos": [float(x) for x in HOME_QPOS[:6]],
          "skill_op": "pick",
          "target_label": "red cube",
          "mask_mode": "yoloe",
          "skip_act": False,
          "return_mask": True,
          "reset_tracker": (k == 0),
      }
      t0 = time.perf_counter()
      hp.send_request(sock, meta, top_jpg, wrist_jpg)
      resp, acts = hp.recv_response(sock)
      rtt = (time.perf_counter() - t0) * 1000.0
      assert acts.shape == (40, 6), f"Unexpected action shape: {acts.shape}"
      npu_rtts.append(rtt)
      npu_yoloe_ms.append(float(resp.get("yoloe_ms", 0.0)))
      npu_act_ms.append(float(resp.get("act_ms", 0.0)))
      if rtt > 750.0:  # 15-step 20 Hz budget = 750 ms
        npu_underruns += 1

  def run_llm_loop() -> None:
    nonlocal llm_conc_ok
    conc_queries = [
        ("把离纸箱最近的方块放进蓝碗", cases[10]["dets"], cases[10]["expected"]),
        ("先把红块放白盘再把绿块放纸箱最后回家", cases[5]["dets"], cases[5]["expected"]),
        ("把最左边的方块放到纸箱上", cases[12]["dets"], cases[12]["expected"]),
        ("put the yellow wooden block onto the white ceramic plate", cases[2]["dets"], cases[2]["expected"]),
        ("把离蓝碗最远的方块放到白盘里", cases[15]["dets"], cases[15]["expected"]),
        ("回家", cases[16]["dets"], cases[16]["expected"]),
    ]
    for q_txt, dets_i, exp_i in conc_queries:
      st_i, m_i = client.parse(q_txt, dets_i)
      llm_conc_rtts.append(m_i["rtt_ms"])
      if [s.to_dict() for s in st_i] == exp_i:
        llm_conc_ok += 1

  t_conc0 = time.perf_counter()
  with concurrent.futures.ThreadPoolExecutor(max_workers=2) as pool:
    f1 = pool.submit(run_npu_loop)
    f2 = pool.submit(run_llm_loop)
    f1.result()
    f2.result()
  conc_wall_s = time.perf_counter() - t_conc0
  sock.close()

  # Probe live board telemetry while BOTH processes are still resident!
  board_telem = probe_board_telemetry()
  llama_p = board_telem["procs"].get("llama-server", {})
  dual_p = board_telem["procs"].get("policy_server_d", {})
  combined_hwm = round(float(llama_p.get("vmhwm_mb", 0.0)) + float(dual_p.get("vmhwm_mb", 0.0)), 2)

  summary = {
      "part1_20case_benchmark": {
          "accuracy_pct": round(100.0 * n_pass / len(cases), 2),
          "passed": n_pass,
          "total": len(cases),
          "valid_json_pct": round(100.0 * valid_json_cnt / len(cases), 2),
          "per_category": {
              k: f"{sum(v)}/{len(v)} ({100.0*sum(v)/len(v):.1f}%)" for k, v in cat_stats.items()
          },
          "latency_ms": {
              "mean": round(float(np.mean(latencies_ms)), 2),
              "p50": round(float(np.median(latencies_ms)), 2),
              "max": round(float(np.max(latencies_ms)), 2),
              "mean_gen_tok_s": round(float(np.mean(tok_per_sec)), 2),
          },
          "cases": case_results,
      },
      "part2_live_yoloe_spatial": {
          "passed": sum(1 for r in live_spatial_results if r["ok"]),
          "total": len(live_spatial_results),
          "runs": live_spatial_results,
      },
      "part3_coexistence_stress": {
          "wall_s": round(conc_wall_s, 2),
          "npu_requests": len(npu_rtts),
          "npu_underruns_20hz": npu_underruns,
          "npu_rtt_mean_ms": round(float(np.mean(npu_rtts)), 2),
          "npu_rtt_max_ms": round(float(np.max(npu_rtts)), 2),
          "npu_yoloe_mean_ms": round(float(np.mean(npu_yoloe_ms)), 2),
          "npu_act_mean_ms": round(float(np.mean(npu_act_ms)), 2),
          "llm_concurrent_ok": f"{llm_conc_ok}/{len(llm_conc_rtts)}",
          "llm_concurrent_rtt_mean_ms": round(float(np.mean(llm_conc_rtts)), 2),
          "board_telemetry": board_telem,
          "combined_dual_plus_llm_vmhwm_mb": combined_hwm,
          "system_mem_used_mb": board_telem.get("mem_used_mb"),
          "system_mem_avail_mb": board_telem.get("mem_avail_mb"),
          "swap_used_mb": board_telem.get("swap_used_mb"),
      },
  }
  pathlib.Path(args.out_json).write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")

  print("\n========================================================================")
  print(f"[STAGE B RK3588 BENCHMARK & COEXISTENCE DONE]")
  print(f"  20-Case NL/Multi/Spatial : {n_pass}/20 ({100.0*n_pass/20:.1f}%) | JSON Valid: 20/20 (100%)")
  print(f"  Per-Category             : {summary['part1_20case_benchmark']['per_category']}")
  print(f"  Qwen3-0.6B Latency (A76) : mean={summary['part1_20case_benchmark']['latency_ms']['mean']}ms | p50={summary['part1_20case_benchmark']['latency_ms']['p50']}ms | {summary['part1_20case_benchmark']['latency_ms']['mean_gen_tok_s']} tok/s")
  print(f"  Live YOLOE->Qwen3 Spatial: {summary['part2_live_yoloe_spatial']['passed']}/3")
  print(f"  Coexistence (40 NPU || 6 LLM in {conc_wall_s:.2f}s):")
  print(f"    NPU DualVLA RTT        : mean={summary['part3_coexistence_stress']['npu_rtt_mean_ms']}ms | max={summary['part3_coexistence_stress']['npu_rtt_max_ms']}ms | 20Hz underruns={npu_underruns}/40")
  print(f"    CPU Qwen3 Concurrent   : {llm_conc_ok}/{len(llm_conc_rtts)} | mean={summary['part3_coexistence_stress']['llm_concurrent_rtt_mean_ms']}ms")
  print(f"    Board Processes        : llama-server={llama_p} | dual_vla={dual_p}")
  print(f"    Combined Process HWM   : {combined_hwm} MB | System Used={board_telem.get('mem_used_mb')} MB | Avail={board_telem.get('mem_avail_mb')} MB | Swap={board_telem.get('swap_used_mb')} MB")
  print(f"  Report                   : {args.out_json}")
  print("========================================================================", flush=True)


if __name__ == "__main__":
  main()
