"""End-to-end local loopback verification for `hil_client.py` + `mock_policy_server.py`.

Tests:
1. Async 20 Hz closed-loop pick-and-place across all 3 tasks under 350 ms simulated RK3588 latency.
2. Sync baseline comparison under the exact same 350 ms latency.
3. Pure zero-delay transport + JPEG encode/decode round-trip latency benchmark.
"""

from __future__ import annotations

import json
import pathlib
import subprocess
import sys
import time

ROOT = pathlib.Path(__file__).resolve().parent
PYTHON = sys.executable


def _run_pair(mode: str, sim_infer_ms: float, sync: bool, port: int, ep_per_task: int, max_steps: int) -> dict:
  srv = subprocess.Popen(
      [
          PYTHON,
          str(ROOT / "mock_policy_server.py"),
          "--host",
          "127.0.0.1",
          "--port",
          str(port),
          "--mode",
          mode,
          "--sim_infer_ms",
          str(sim_infer_ms),
      ],
      stdout=subprocess.PIPE,
      stderr=subprocess.STDOUT,
      text=True,
  )
  # Wait briefly for socket bind
  time.sleep(1.5)
  out_json = ROOT / "audit_out" / f"hil_test_{mode}_{'sync' if sync else 'async'}_{int(sim_infer_ms)}ms.json"
  try:
    cmd = [
        PYTHON,
        str(ROOT / "hil_client.py"),
        "--host",
        "127.0.0.1",
        "--port",
        str(port),
        "--episodes_per_task",
        str(ep_per_task),
        "--max_steps",
        str(max_steps),
        "--out_json",
        str(out_json),
    ]
    if sync:
      cmd.append("--sync")
    proc = subprocess.run(cmd, capture_output=True, text=True, check=True)
    print(proc.stdout)
    return json.loads(out_json.read_text(encoding="utf-8"))
  finally:
    srv.terminate()
    try:
      srv.wait(timeout=3.0)
    except subprocess.TimeoutExpired:
      srv.kill()


def main() -> None:
  print("=== Test 1: ASYNC 20 Hz HIL (3 tasks, 350 ms simulated RK3588 NPU latency) ===")
  res_async = _run_pair("planner", sim_infer_ms=350.0, sync=False, port=5561, ep_per_task=1, max_steps=180)

  print("\n=== Test 2: SYNC baseline (3 tasks, 350 ms simulated RK3588 NPU latency) ===")
  res_sync = _run_pair("planner", sim_infer_ms=350.0, sync=True, port=5562, ep_per_task=1, max_steps=180)

  print("\n=== Test 3: Echo pure transport + dual 512x512 JPEG round-trip (0 ms infer) ===")
  res_echo = _run_pair("echo", sim_infer_ms=0.0, sync=False, port=5563, ep_per_task=1, max_steps=80)

  summary = {
      "async_350ms": {k: v for k, v in res_async.items() if k != "per_episode"},
      "sync_350ms": {k: v for k, v in res_sync.items() if k != "per_episode"},
      "echo_0ms": {k: v for k, v in res_echo.items() if k != "per_episode"},
  }
  (ROOT / "audit_out" / "hil_loopback_report.json").write_text(
      json.dumps(summary, indent=2), encoding="utf-8"
  )
  print("\n=== FINAL HIL LOOPBACK REPORT ===")
  print(json.dumps(summary, indent=2))

  assert res_async["success_rate_pct"] == 100.0, "Async HIL did not achieve 100% task success!"
  assert res_async["total_underrun_steps"] == 0, "Async HIL experienced queue underrun!"
  assert res_async["mean_control_hz"] >= 19.0, f"Async Hz too low: {res_async['mean_control_hz']}"
  assert res_async["mean_control_hz"] > res_sync["mean_control_hz"], "Async should sustain higher Hz than Sync!"
  print("\nALL ASYNC & SYNC HIL LOOPBACK CHECKS PASSED!")


if __name__ == "__main__":
  main()
