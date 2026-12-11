"""RK3588 Board Lifecycle Manager (Anti-OOM Mutual Exclusion) & Live Hardware Telemetry.

Uses the verified WSL SSH wrapper (`SSH_ASKPASS=/home/kenny/bin/ap.sh`, `quark@192.168.66.2`)
so zero extra SSH Python dependencies (e.g. paramiko) are required on Windows.

Anti-OOM Mutual Exclusion Policy (4 GB RK3588, swap=0):
  - `smolvla` mode  : stops `policy_server_dual_vla` + `llama-server` FIRST, then starts `policy_server_smolvla_v4` (:5561)
  - `dual_act` / `dual_ik` + `rule` : stops `policy_server_smolvla_v4` + `llama-server` FIRST, then ensures `policy_server_dual_vla` (:5560)
  - `dual_act` / `dual_ik` + `qwen3`: stops `policy_server_smolvla_v4` FIRST, ensures `policy_server_dual_vla` (:5560) + `llama-server` (:8081, A76 cores 4-7)
"""

from __future__ import annotations

import socket
import subprocess
import sys
import threading
import time
from typing import Any, Callable


BOARD_USER_HOST = "quark@192.168.66.2"
BOARD_IP = "192.168.66.2"
DUAL_VLA_PORT = 5560
SMOLVLA_PORT = 5561
QWEN_PORT = 8081


def _run_wsl_ssh(remote_cmd: str, timeout_s: float = 25.0, user_host: str = BOARD_USER_HOST) -> tuple[int, str, str]:
  """Executes a shell command on RK3588 via WSL ssh using existing askpass credentials."""
  # Escape single quotes for outer bash -c
  escaped = remote_cmd.replace("'", "'\"'\"'")
  bash_cmd = (
      "export SSH_ASKPASS=/home/kenny/bin/ap.sh SSH_ASKPASS_REQUIRE=force DISPLAY=:0; "
      "ssh -o StrictHostKeyChecking=no -o UserKnownHostsFile=/dev/null "
      f"-o ConnectTimeout=5 {user_host} '{escaped}'"
  )
  kwargs: dict[str, Any] = {
      "capture_output": True,
      "timeout": timeout_s,
  }
  if sys.platform == "win32":
    kwargs["creationflags"] = subprocess.CREATE_NO_WINDOW
  try:
    proc = subprocess.run(["wsl", "-e", "bash", "-c", bash_cmd], **kwargs)
    out = proc.stdout.decode("utf-8", errors="replace")
    err = proc.stderr.decode("utf-8", errors="replace")
    return proc.returncode, out, err
  except subprocess.TimeoutExpired:
    return -1, "", f"SSH timeout after {timeout_s}s"
  except Exception as exc:
    return -2, "", str(exc)


def port_open(host: str, port: int, timeout_s: float = 0.4) -> bool:
  try:
    with socket.create_connection((host, port), timeout=timeout_s):
      return True
  except OSError:
    return False


# Single-shot read-only telemetry shell script (uses only quark-readable nodes verified in probe)
_TELEMETRY_REMOTE_CMD = r"""
echo "===STAT==="
head -n 9 /proc/stat 2>/dev/null
echo "===MEM==="
grep -E '^(MemTotal|MemFree|MemAvailable|SwapTotal|SwapFree):' /proc/meminfo 2>/dev/null
echo "===THERMAL==="
for z in /sys/class/thermal/thermal_zone*; do
  [ -r "$z/type" ] && [ -r "$z/temp" ] && echo "$(cat "$z/type")=$(cat "$z/temp")"
done
echo "===FREQ==="
echo "npu_load=$(cat /sys/class/devfreq/fdab0000.npu/load 2>/dev/null || echo '0@0Hz')"
echo "npu_freq=$(cat /sys/class/devfreq/fdab0000.npu/cur_freq 2>/dev/null || echo 0)"
echo "cpu0_freq=$(cat /sys/devices/system/cpu/cpu0/cpufreq/scaling_cur_freq 2>/dev/null || echo 0)"
echo "cpu4_freq=$(cat /sys/devices/system/cpu/cpu4/cpufreq/scaling_cur_freq 2>/dev/null || echo 0)"
echo "===PROCS==="
for p in $(pgrep -x policy_server_d 2>/dev/null) $(pgrep -x policy_server_s 2>/dev/null) $(pgrep -x llama-server 2>/dev/null); do
  comm=$(cat /proc/$p/comm 2>/dev/null)
  rss=$(awk '/^VmRSS:/{print $2}' /proc/$p/status 2>/dev/null)
  hwm=$(awk '/^VmHWM:/{print $2}' /proc/$p/status 2>/dev/null)
  cpus=$(awk '/^Cpus_allowed_list:/{print $2}' /proc/$p/status 2>/dev/null)
  echo "PROC:$p:$comm:${rss:-0}:${hwm:-0}:${cpus:-?}"
done
echo "===PORTS==="
awk '$4 == "0A" { split($2, a, ":"); print a[2] }' /proc/net/tcp /proc/net/tcp6 2>/dev/null | sort -u
""".strip()


class RK3588BoardManager:
  """Manages RK3588 process mutual exclusion and 1 Hz hardware telemetry polling."""

  def __init__(
      self,
      host: str = BOARD_IP,
      act_core: int = 2,
      poll_interval_s: float = 1.5,
      log_cb: Callable[[str], None] | None = None,
  ) -> None:
    self.host = host
    self.user_host = f"quark@{host}"
    self.act_core = int(act_core)
    self.poll_interval_s = float(poll_interval_s)
    self._log_cb = log_cb

    self._ctl_lock = threading.Lock()
    self._tel_lock = threading.Lock()
    self._stop_event = threading.Event()
    self._poll_thread: threading.Thread | None = None

    self._prev_cpu: dict[str, tuple[int, int]] = {}
    self._latest_telemetry: dict[str, Any] = {
        "online": False,
        "host": self.host,
        "timestamp": 0.0,
        "cpu_total_pct": 0.0,
        "cpu_a55_pct": 0.0,
        "cpu_a76_pct": 0.0,
        "cpu_per_core_pct": [0.0] * 8,
        "cpu_a55_mhz": 0,
        "cpu_a76_mhz": 0,
        "npu_load_pct": 0.0,
        "npu_freq_mhz": 0,
        "mem_total_mb": 3900.0,
        "mem_used_mb": 0.0,
        "mem_avail_mb": 0.0,
        "swap_used_mb": 0.0,
        "temps_c": {
            "soc": 0.0,
            "bigcore0": 0.0,
            "bigcore1": 0.0,
            "littlecore": 0.0,
            "center": 0.0,
            "gpu": 0.0,
            "npu": 0.0,
        },
        "power_w": None,
        "power_note": "N/A (无板载功率计)",
        "procs": {},
        "ports": {
            "dual_vla_5560": False,
            "smolvla_5561": False,
            "qwen3_8081": False,
        },
        "switching": False,
        "switch_msg": "",
        "error": "",
    }

  def _log(self, msg: str) -> None:
    if self._log_cb:
      self._log_cb(msg)
    else:
      print(msg, flush=True)

  def start_telemetry(self) -> None:
    if self._poll_thread is not None and self._poll_thread.is_alive():
      return
    self._stop_event.clear()
    self._poll_thread = threading.Thread(target=self._poll_loop, daemon=True, name="rk3588-telemetry")
    self._poll_thread.start()

  def stop_telemetry(self) -> None:
    self._stop_event.set()
    if self._poll_thread is not None:
      self._poll_thread.join(timeout=2.0)

  def get_telemetry(self) -> dict[str, Any]:
    with self._tel_lock:
      return dict(self._latest_telemetry)

  def _set_switching(self, flag: bool, msg: str = "") -> None:
    with self._tel_lock:
      self._latest_telemetry["switching"] = flag
      self._latest_telemetry["switch_msg"] = msg

  def _poll_loop(self) -> None:
    while not self._stop_event.is_set():
      t0 = time.perf_counter()
      with self._tel_lock:
        is_switching = bool(self._latest_telemetry.get("switching", False))
      if not is_switching:
        self.poll_once()
      elapsed = time.perf_counter() - t0
      wait_s = max(0.2, self.poll_interval_s - elapsed)
      self._stop_event.wait(wait_s)

  def poll_once(self) -> dict[str, Any]:
    rc, out, err = _run_wsl_ssh(_TELEMETRY_REMOTE_CMD, timeout_s=6.0, user_host=self.user_host)
    now = time.time()

    if rc != 0 or "===STAT===" not in out:
      with self._tel_lock:
        self._latest_telemetry["online"] = False
        self._latest_telemetry["timestamp"] = now
        self._latest_telemetry["ports"] = {
            "dual_vla_5560": False,
            "smolvla_5561": False,
            "qwen3_8081": False,
        }
        self._latest_telemetry["error"] = (err or "Board unreachable").strip()[:160]
        return dict(self._latest_telemetry)

    section = ""
    cpu_pcts: dict[str, float] = {}
    mem_kb: dict[str, int] = {}
    temps_c: dict[str, float] = {}
    npu_load_pct = 0.0
    npu_freq_mhz = 0
    cpu0_mhz = 0
    cpu4_mhz = 0
    procs: dict[str, dict[str, Any]] = {}
    listen_hex_ports: set[str] = set()

    for raw_line in out.splitlines():
      line = raw_line.strip()
      if not line:
        continue
      if line.startswith("===") and line.endswith("==="):
        section = line.strip("=")
        continue

      if section == "STAT" and line.startswith("cpu"):
        parts = line.split()
        if len(parts) >= 5:
          key = parts[0]
          vals = [int(x) for x in parts[1:9]]
          idle = vals[3] + (vals[4] if len(vals) > 4 else 0)
          total = sum(vals)
          prev = self._prev_cpu.get(key)
          self._prev_cpu[key] = (total, idle)
          if prev is not None and total > prev[0]:
            dt = total - prev[0]
            di = idle - prev[1]
            cpu_pcts[key] = round(max(0.0, min(100.0, 100.0 * (dt - di) / dt)), 1)
          else:
            cpu_pcts[key] = 0.0

      elif section == "MEM" and ":" in line:
        k, rest = line.split(":", 1)
        toks = rest.strip().split()
        if toks and toks[0].isdigit():
          mem_kb[k.strip()] = int(toks[0])

      elif section == "THERMAL" and "=" in line:
        tname, tval = line.split("=", 1)
        try:
          deg = round(float(tval) / 1000.0, 1)
          short = tname.replace("-thermal", "").strip()
          temps_c[short] = deg
        except ValueError:
          pass

      elif section == "FREQ" and "=" in line:
        k, v = line.split("=", 1)
        if k == "npu_load":
          # Format: "100@1000000000Hz" or "0@300000000Hz"
          try:
            npu_load_pct = float(v.split("@")[0])
          except ValueError:
            npu_load_pct = 0.0
        elif k == "npu_freq":
          try:
            npu_freq_mhz = int(round(int(v) / 1e6))
          except ValueError:
            npu_freq_mhz = 0
        elif k == "cpu0_freq":
          try:
            cpu0_mhz = int(round(int(v) / 1e3))
          except ValueError:
            cpu0_mhz = 0
        elif k == "cpu4_freq":
          try:
            cpu4_mhz = int(round(int(v) / 1e3))
          except ValueError:
            cpu4_mhz = 0

      elif section == "PROCS" and line.startswith("PROC:"):
        parts = line.split(":")
        if len(parts) >= 6:
          pid_s, comm, rss_s, hwm_s, cpus_s = parts[1:6]
          try:
            procs[comm] = {
                "pid": int(pid_s),
                "rss_mb": round(int(rss_s) / 1024.0, 2),
                "hwm_mb": round(int(hwm_s) / 1024.0, 2),
                "cpus": cpus_s,
            }
          except ValueError:
            pass

      elif section == "PORTS":
        listen_hex_ports.add(line.upper())

    p5560 = f"{DUAL_VLA_PORT:04X}" in listen_hex_ports
    p5561 = f"{SMOLVLA_PORT:04X}" in listen_hex_ports
    p8081 = f"{QWEN_PORT:04X}" in listen_hex_ports

    mem_total = round(mem_kb.get("MemTotal", 3993464) / 1024.0, 1)
    mem_avail = round(mem_kb.get("MemAvailable", 0) / 1024.0, 1)
    mem_used = round(max(0.0, mem_total - mem_avail), 1)
    swap_total = mem_kb.get("SwapTotal", 0)
    swap_free = mem_kb.get("SwapFree", 0)
    swap_used = round(max(0, swap_total - swap_free) / 1024.0, 1)

    per_core = [cpu_pcts.get(f"cpu{i}", 0.0) for i in range(8)]
    a55_pct = round(sum(per_core[:4]) / 4.0, 1)
    a76_pct = round(sum(per_core[4:8]) / 4.0, 1)

    with self._tel_lock:
      self._latest_telemetry.update({
          "online": True,
          "timestamp": now,
          "cpu_total_pct": cpu_pcts.get("cpu", round((a55_pct + a76_pct) / 2.0, 1)),
          "cpu_a55_pct": a55_pct,
          "cpu_a76_pct": a76_pct,
          "cpu_per_core_pct": per_core,
          "cpu_a55_mhz": cpu0_mhz,
          "cpu_a76_mhz": cpu4_mhz,
          "npu_load_pct": npu_load_pct,
          "npu_freq_mhz": npu_freq_mhz,
          "mem_total_mb": mem_total,
          "mem_used_mb": mem_used,
          "mem_avail_mb": mem_avail,
          "swap_used_mb": swap_used,
          "temps_c": temps_c if temps_c else self._latest_telemetry["temps_c"],
          "procs": procs,
          "ports": {
              "dual_vla_5560": p5560,
              "smolvla_5561": p5561,
              "qwen3_8081": p8081,
          },
          "error": "",
      })
      return dict(self._latest_telemetry)

  def stop_all_services(self) -> tuple[bool, str]:
    """Cleanly stops all 3 RK3588 inference services to free RAM."""
    with self._ctl_lock:
      self._set_switching(True, "正在停止板端全部服务...")
      try:
        cmd = (
            "pkill -x policy_server_d || true; "
            "pkill -x policy_server_s || true; "
            "pkill -x llama-server || true; "
            "sleep 1; "
            "free -m"
        )
        rc, out, err = _run_wsl_ssh(cmd, timeout_s=15.0, user_host=self.user_host)
        self.poll_once()
        if rc == 0:
          self._log("[BOARD] 已停止板端全部推理服务（SmolVLA / DualVLA / Qwen3），内存已释放。")
          return True, "已停止板端全部服务"
        msg = f"停止板端服务失败: {err.strip()}"
        self._log(f"[BOARD ERR] {msg}")
        return False, msg
      finally:
        self._set_switching(False, "")

  def ensure_services_for_mode(self, mode: str, brain: str = "rule") -> tuple[bool, str]:
    """Strictly enforces 4 GB anti-OOM mutual exclusion and starts required RK3588 servers.

    Args:
      mode: "smolvla" | "dual_act" | "dual_ik"
      brain: "rule" | "qwen3" (ignored when mode == "smolvla")
    """
    with self._ctl_lock:
      if mode == "smolvla":
        # Fast path: already running & dual services stopped
        if port_open(self.host, SMOLVLA_PORT, 0.3) and not port_open(self.host, DUAL_VLA_PORT, 0.2) and not port_open(self.host, QWEN_PORT, 0.2):
          self._log("[BOARD] SmolVLA v4 (:5561) 已就绪（防 OOM 互斥状态正常）。")
          return True, "SmolVLA v4 已就绪"

        self._set_switching(True, "防 OOM 互斥切换：停止 DualSys/Qwen3 → 拉起 SmolVLA v4 (:5561)...")
        self._log("[BOARD] 正在执行防 OOM 互斥切换：先释放 DualVLA + Qwen3，再拉起 SmolVLA v4 (3-Core FP16)...")
        try:
          remote = (
              "pkill -x policy_server_d || true; "
              "pkill -x llama-server || true; "
              "pkill -x policy_server_s || true; "
              "sleep 1; "
              "cd ~/learn202609/vla/smolvla_v4; mkdir -p logs; "
              "nohup env LD_LIBRARY_PATH=~/learn202609/vla/lib ./policy_server_smolvla_v4 "
              "--port 5561 --num_steps 5 "
              "--vision models/vision_encoder_fp16_rk3588.rknn "
              "--prefix models/vlm_prefix_fp16_rk3588.rknn "
              "--expert models/action_expert_step_fp16_rk3588.rknn "
              "--assets models/smolvla_v4_assets.bin "
              "</dev/null >logs/server_5561.log 2>&1 & "
              "echo $! > logs/server_5561.pid; "
              "for i in $(seq 1 25); do "
              "  grep -q 'Listening on 0.0.0.0:5561' logs/server_5561.log 2>/dev/null && break; "
              "  sleep 1; "
              "done; "
              "tail -n 6 logs/server_5561.log"
          )
          rc, out, err = _run_wsl_ssh(remote, timeout_s=35.0, user_host=self.user_host)
          ok = (rc == 0) and port_open(self.host, SMOLVLA_PORT, 1.0)
          self.poll_once()
          if ok:
            self._log("[BOARD] E2E-VLA · SmolVLA v4 (:5561) 已拉起就绪！")
            return True, "SmolVLA v4 (:5561) 已就绪"
          msg = f"SmolVLA v4 启动失败: {(err or out).strip()[:200]}"
          self._log(f"[BOARD ERR] {msg}")
          return False, msg
        finally:
          self._set_switching(False, "")

      # DualSys mode (`dual_act` or `dual_ik`)
      need_qwen = (brain == "qwen3")
      dual_up = port_open(self.host, DUAL_VLA_PORT, 0.3)
      smol_up = port_open(self.host, SMOLVLA_PORT, 0.2)
      qwen_up = port_open(self.host, QWEN_PORT, 0.3)

      if dual_up and not smol_up and (qwen_up == need_qwen):
        self._log(f"[BOARD] DualSys (:5560) + Brain={brain.upper()} 板端服务已就绪。")
        return True, "DualSys 服务已就绪"

      self._set_switching(
          True,
          f"防 OOM 互斥切换：停止 SmolVLA → 拉起 DualVLA (:5560){' + Qwen3 (:8081)' if need_qwen else ''}...",
      )
      self._log(
          f"[BOARD] 正在切换板端至 DualSys (:5560, act_core={self.act_core})"
          f"{' + Qwen3-0.6B (A76 :8081)' if need_qwen else ' (Rule 零额外内存)'}..."
      )
      try:
        parts = ["pkill -x policy_server_s || true"]
        if not need_qwen:
          parts.append("pkill -x llama-server || true")
        if not dual_up:
          parts.append(
              "pkill -x policy_server_d || true; sleep 1; "
              "cd ~/learn202609/vla/dual_vla; mkdir -p logs; "
              f"nohup env LD_LIBRARY_PATH=~/learn202609/vla/lib ./policy_server_dual_vla "
              f"--port 5560 --act_core {self.act_core} "
              "--yoloe models/yoloe_11s_savpe3_512_int8_rk3588.rknn "
              "--act models/act_vprompt_phase2_fp16_rk3588.rknn "
              "--norm_stats models/act_norm_stats.json "
              "</dev/null >logs/server_5560.log 2>&1 & "
              "for i in $(seq 1 20); do "
              "  grep -q 'Listening on 0.0.0.0:5560' logs/server_5560.log 2>/dev/null && break; "
              "  sleep 0.5; "
              "done"
          )
        if need_qwen and not qwen_up:
          parts.append(
              "pkill -x llama-server || true; sleep 1; "
              "cd ~/learn202609/vla/dual_vla/llm; mkdir -p logs; "
              "nohup taskset -c 4-7 ./llama-server "
              "-m Qwen3-0.6B-Q4_K_M.gguf "
              "--host 0.0.0.0 --port 8081 "
              "-t 4 -tb 4 -c 512 -b 128 -ub 128 "
              "-ctk q8_0 -ctv q8_0 -np 1 --no-warmup --load-mode none --no-repack "
              "--reasoning-budget 0 "
              "</dev/null >logs/llama_8081.log 2>&1 & "
              "echo $! > logs/llama_8081.pid; "
              "for i in $(seq 1 25); do "
              "  curl -sf http://127.0.0.1:8081/health >/dev/null 2>&1 && break; "
              "  sleep 1; "
              "done"
          )
        remote = "; ".join(parts)
        rc, out, err = _run_wsl_ssh(remote, timeout_s=40.0, user_host=self.user_host)
        ok_dual = port_open(self.host, DUAL_VLA_PORT, 1.0)
        ok_qwen = (not need_qwen) or port_open(self.host, QWEN_PORT, 1.0)
        self.poll_once()
        if rc == 0 and ok_dual and ok_qwen:
          self._log(
              f"[BOARD] DualSys 板端就绪！policy_server_dual_vla(:5560)=ON"
              f" | Qwen3(:8081)={'ON (4×A76)' if need_qwen else 'OFF'}"
          )
          return True, "DualSys 板端服务已就绪"
        msg = f"DualSys 板端拉起异常 (5560={ok_dual}, 8081={ok_qwen}): {(err or out).strip()[:180]}"
        self._log(f"[BOARD ERR] {msg}")
        return False, msg
      finally:
        self._set_switching(False, "")
