"""Interactive PC MuJoCo 3D simulator + floating Control Panel for live SmolVLA testing.

Opens a native interactive 3D MuJoCo window alongside a lightweight Tkinter control panel
(type ANY English instruction + press Enter, or click 1-click task/reset/seed buttons)
while executing real-time 20 Hz closed-loop chunks from our fine-tuned SmolVLA checkpoint!

Usage (Windows PowerShell — single command, auto-starts WSL policy server if needed):
  .venv\\Scripts\\python.exe interactive_smolvla_sim.py
  # Optional pure terminal REPL mode:
  .venv\\Scripts\\python.exe interactive_smolvla_sim.py --cli
"""

from __future__ import annotations

import argparse
import pathlib
import queue
import socket
import subprocess
import sys
import threading
import time
from typing import Any

import mujoco
import mujoco.viewer
import numpy as np

ROOT = pathlib.Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))

from eval_smolvla_mujoco import TcpSmolVlaClient  # noqa: E402
import scene_builder as sb  # noqa: E402

DEFAULT_WSL_PYTHON = "/home/kenny/anaconda3/envs/lerobot_export/bin/python"
DEFAULT_CKPT_REL = "checkpoints/so101_smolvla_450_paired_20k"


def _win_to_wsl_path(p: pathlib.Path) -> str:
  resolved = p.resolve()
  drive = resolved.drive.rstrip(":").lower()
  rest = resolved.as_posix().split(":", 1)[-1].lstrip("/")
  return f"/mnt/{drive}/{rest}"


def _port_open(host: str, port: int, timeout_s: float = 0.4) -> bool:
  try:
    with socket.create_connection((host, port), timeout=timeout_s):
      return True
  except OSError:
    return False


def _maybe_start_wsl_server(
    host: str, port: int, ckpt_path: pathlib.Path
) -> subprocess.Popen | None:
  if _port_open(host, port):
    print(f"[server] Reusing existing SmolVLA policy server at {host}:{port}", flush=True)
    return None

  wsl_server = _win_to_wsl_path(ROOT / "smolvla_policy_server.py")
  wsl_ckpt = _win_to_wsl_path(ckpt_path)
  print(f"[server] Starting WSL SmolVLA policy server ({ckpt_path.name}) on port {port} ...", flush=True)
  print("[server] First load takes ~15-25 s (loading 450M weights in WSL)...", flush=True)
  cmd = [
      "wsl",
      "-e",
      DEFAULT_WSL_PYTHON,
      "-u",
      wsl_server,
      "--ckpt",
      wsl_ckpt,
      "--host",
      host,
      "--port",
      str(port),
  ]
  # CRITICAL on Windows: pass stdin=DEVNULL + CREATE_NO_WINDOW so wsl.exe never steals console keyboard!
  kwargs: dict[str, Any] = {
      "stdin": subprocess.DEVNULL,
      "stdout": subprocess.DEVNULL,
      "stderr": subprocess.DEVNULL,
  }
  if sys.platform == "win32":
    kwargs["creationflags"] = subprocess.CREATE_NO_WINDOW
  return subprocess.Popen(cmd, **kwargs)


def _run_tk_panel(
    cmd_queue: queue.Queue[tuple[str, Any]],
    log_queue: queue.Queue[str],
    state: dict[str, Any],
    viewer: mujoco.viewer.Handle,
    stop_event: threading.Event,
) -> None:
  import tkinter as tk
  from tkinter import ttk

  root = tk.Tk()
  root.title("SO-ARM101 SmolVLA 指令控制台")
  root.geometry("540x430+920+120")
  root.attributes("-topmost", True)
  root.configure(bg="#1e1e1e")

  style = ttk.Style(root)
  try:
    style.theme_use("clam")
  except Exception:
    pass
  style.configure("TFrame", background="#1e1e1e")
  style.configure("TLabel", background="#1e1e1e", foreground="#f0f0f0", font=("Microsoft YaHei UI", 10))
  style.configure("Header.TLabel", background="#1e1e1e", foreground="#4fc3f7", font=("Microsoft YaHei UI", 11, "bold"))
  style.configure("TButton", font=("Microsoft YaHei UI", 9, "bold"), padding=5)
  style.configure("TRadiobutton", background="#1e1e1e", foreground="#f0f0f0", font=("Microsoft YaHei UI", 9))

  main_f = ttk.Frame(root, padding=10)
  main_f.pack(fill=tk.BOTH, expand=True)

  ttk.Label(main_f, text="输入英文指令（回车立即执行）", style="Header.TLabel").pack(anchor=tk.W)

  entry_row = ttk.Frame(main_f)
  entry_row.pack(fill=tk.X, pady=(4, 8))
  prompt_var = tk.StringVar(value=sb.TASKS[0])
  prompt_entry = tk.Entry(
      entry_row,
      textvariable=prompt_var,
      font=("Consolas", 10),
      bg="#2b2b2b",
      fg="#ffffff",
      insertbackground="#ffffff",
      relief=tk.FLAT,
  )
  prompt_entry.pack(side=tk.LEFT, fill=tk.X, expand=True, ipady=5, padx=(0, 6))

  def _send_prompt(_event: Any = None) -> None:
    txt = prompt_var.get().strip()
    if txt:
      cmd_queue.put(("task", txt))

  prompt_entry.bind("<Return>", _send_prompt)
  ttk.Button(entry_row, text="▶ 执行", command=_send_prompt, width=8).pack(side=tk.RIGHT)

  # 3 canonical one-click task buttons
  ttk.Label(main_f, text="一键标准指令（点击即刻执行）:").pack(anchor=tk.W)
  btn_row1 = ttk.Frame(main_f)
  btn_row1.pack(fill=tk.X, pady=(4, 8))

  def _run_canonical(idx: int) -> None:
    prompt_var.set(sb.TASKS[idx])
    cmd_queue.put(("task", sb.TASKS[idx]))

  ttk.Button(btn_row1, text="1. 红块 → 蓝盘", command=lambda: _run_canonical(0)).pack(side=tk.LEFT, expand=True, fill=tk.X, padx=2)
  ttk.Button(btn_row1, text="2. 绿块 → 盒顶", command=lambda: _run_canonical(1)).pack(side=tk.LEFT, expand=True, fill=tk.X, padx=2)
  ttk.Button(btn_row1, text="3. 黄块 → 灰盘", command=lambda: _run_canonical(2)).pack(side=tk.LEFT, expand=True, fill=tk.X, padx=2)

  # Scene & Seed controls
  scene_row = ttk.Frame(main_f)
  scene_row.pack(fill=tk.X, pady=(2, 8))
  seed_var = tk.StringVar(value=str(state["seed"]))

  def _do_reset() -> None:
    cmd_queue.put(("reset", None))

  def _do_next() -> None:
    new_s = int(state["seed"]) + 1
    seed_var.set(str(new_s))
    cmd_queue.put(("seed", new_s))

  def _do_jump(_event: Any = None) -> None:
    raw = seed_var.get().strip()
    if raw.lstrip("-").isdigit():
      cmd_queue.put(("seed", int(raw)))

  ttk.Button(scene_row, text="复位同布局", command=_do_reset).pack(side=tk.LEFT, padx=2)
  ttk.Button(scene_row, text="换新布局", command=_do_next).pack(side=tk.LEFT, padx=2)
  ttk.Button(scene_row, text="机械臂回 Home", command=lambda: cmd_queue.put(("home", None))).pack(side=tk.LEFT, padx=2)
  ttk.Button(scene_row, text="■ 停止", command=lambda: cmd_queue.put(("stop", None))).pack(side=tk.LEFT, padx=2)

  cfg_row = ttk.Frame(main_f)
  cfg_row.pack(fill=tk.X, pady=(0, 8))
  ttk.Label(cfg_row, text="Seed:").pack(side=tk.LEFT)
  seed_entry = tk.Entry(cfg_row, textvariable=seed_var, width=7, font=("Consolas", 10), bg="#2b2b2b", fg="#ffffff", insertbackground="#ffffff", relief=tk.FLAT)
  seed_entry.pack(side=tk.LEFT, padx=(4, 4), ipady=2)
  seed_entry.bind("<Return>", _do_jump)
  ttk.Button(cfg_row, text="跳转", command=_do_jump, width=5).pack(side=tk.LEFT, padx=(0, 12))

  ttk.Label(cfg_row, text="去噪步数 ns:").pack(side=tk.LEFT)
  ns_var = tk.IntVar(value=int(state["num_steps"]))

  def _set_ns() -> None:
    cmd_queue.put(("ns", int(ns_var.get())))

  for v in (3, 5, 10):
    ttk.Radiobutton(cfg_row, text=str(v), variable=ns_var, value=v, command=_set_ns).pack(side=tk.LEFT, padx=3)

  # Live log box
  ttk.Label(main_f, text="实时状态（提示: 3D窗口按 [ / ] 可切换 top_cam / wrist_cam）:").pack(anchor=tk.W)
  log_box = tk.Text(
      main_f,
      height=9,
      font=("Consolas", 9),
      bg="#121212",
      fg="#d4d4d4",
      relief=tk.FLAT,
      state=tk.DISABLED,
      wrap=tk.WORD,
  )
  log_box.pack(fill=tk.BOTH, expand=True, pady=(4, 0))

  def _append_log(msg: str) -> None:
    log_box.configure(state=tk.NORMAL)
    log_box.insert(tk.END, msg + "\n")
    log_box.see(tk.END)
    log_box.configure(state=tk.DISABLED)

  _append_log(f"[READY] 已连接 SmolVLA 20k | 初始未见布局 seed={state['seed']} | ns={state['num_steps']}")
  _append_log("        推荐全通未见布局种子: 9001, 9004, 9005, 9007, 9009")

  def _poll() -> None:
    while True:
      try:
        msg = log_queue.get_nowait()
      except queue.Empty:
        break
      _append_log(msg)
    if not viewer.is_running() or stop_event.is_set():
      root.destroy()
      return
    root.after(80, _poll)

  def _on_close() -> None:
    stop_event.set()
    root.destroy()

  root.protocol("WM_DELETE_WINDOW", _on_close)
  root.after(80, _poll)
  prompt_entry.focus_set()
  root.mainloop()


def _run_cli_loop(
    cmd_queue: queue.Queue[tuple[str, Any]],
    state: dict[str, Any],
    viewer: mujoco.viewer.Handle,
) -> None:
  print(
      "\n================ SO-ARM101 SmolVLA 终端控制 ================\n"
      f"  当前 Seed: {state['seed']} | ns={state['num_steps']}\n"
      f"  1 -> {sb.TASKS[0]}\n"
      f"  2 -> {sb.TASKS[1]}\n"
      f"  3 -> {sb.TASKS[2]}\n"
      "  <任意英文> | r(复位) | n(新布局) | seed <N> | home | ns <3|5|10> | stop | q\n"
      "=============================================================\n",
      flush=True,
  )
  while viewer.is_running():
    try:
      raw = input("指令> ").strip()
    except (EOFError, KeyboardInterrupt):
      break
    if not raw:
      continue
    low = raw.lower()
    if low in ("q", "quit", "exit"):
      break
    elif low in ("r", "reset"):
      cmd_queue.put(("reset", None))
    elif low in ("n", "next"):
      cmd_queue.put(("seed", state["seed"] + 1))
    elif low == "home":
      cmd_queue.put(("home", None))
    elif low in ("s", "stop"):
      cmd_queue.put(("stop", None))
    elif low.startswith("seed "):
      parts = raw.split()
      if len(parts) == 2 and parts[1].lstrip("-").isdigit():
        cmd_queue.put(("seed", int(parts[1])))
    elif low.startswith("ns "):
      parts = raw.split()
      if len(parts) == 2 and parts[1].isdigit() and int(parts[1]) >= 1:
        cmd_queue.put(("ns", int(parts[1])))
    elif raw in ("1", "2", "3"):
      cmd_queue.put(("task", sb.TASKS[int(raw) - 1]))
    else:
      cmd_queue.put(("task", raw))


def main() -> None:
  parser = argparse.ArgumentParser(description="Interactive 3D MuJoCo SmolVLA playground")
  parser.add_argument("--host", type=str, default="127.0.0.1")
  parser.add_argument("--port", type=int, default=5556)
  parser.add_argument("--ckpt", type=str, default=str(ROOT / DEFAULT_CKPT_REL))
  parser.add_argument("--seed", type=int, default=9001, help="Initial unseen layout seed")
  parser.add_argument("--num_steps", type=int, default=5, help="Flow-Matching denoising steps (3/5/10)")
  parser.add_argument("--replan_steps", type=int, default=50, help="Actions executed per chunk")
  parser.add_argument("--max_steps", type=int, default=200, help="Max 20 Hz steps per instruction")
  parser.add_argument("--cli", action="store_true", help="Use terminal REPL instead of Tkinter GUI panel")
  parser.add_argument("--no_auto_server", action="store_true", help="Do not auto-launch WSL policy server")
  args = parser.parse_args()

  ckpt_path = pathlib.Path(args.ckpt)
  if not ckpt_path.is_absolute():
    ckpt_path = ROOT / ckpt_path
  if not args.no_auto_server and not (ckpt_path / "model.safetensors").exists():
    raise FileNotFoundError(f"Checkpoint not found at {ckpt_path}")

  server_proc: subprocess.Popen | None = None
  if not args.no_auto_server:
    server_proc = _maybe_start_wsl_server(args.host, args.port, ckpt_path)

  client = TcpSmolVlaClient(args.host, args.port, connect_wait_s=90.0)
  print(f"[client] Connected to SmolVLA policy server at {args.host}:{args.port}!", flush=True)

  spec = sb.build_scene_spec(seed=args.seed)
  model = spec.compile()
  data = mujoco.MjData(model)
  sb.reset_scene(model, data, seed=args.seed, settle_steps=60)

  j_qadr = [int(model.joint(n).qposadr[0]) for n in sb.ALL_JOINT_NAMES]
  act_ids = [int(model.actuator(n).id) for n in sb.ALL_JOINT_NAMES]
  opt_vis = mujoco.MjvOption()
  opt_vis.geomgroup[:] = [1, 1, 1, 0, 0, 0]

  cmd_queue: queue.Queue[tuple[str, Any]] = queue.Queue()
  log_queue: queue.Queue[str] = queue.Queue()
  stop_event = threading.Event()

  def _log(msg: str) -> None:
    print(msg, flush=True)
    log_queue.put(msg)

  state: dict[str, Any] = {
      "seed": int(args.seed),
      "num_steps": int(args.num_steps),
      "replan_steps": int(args.replan_steps),
      "active_task": None,
      "step_in_ep": 0,
      "episode_id": 0,
      "chunk_idx": 0,
      "action_buf": [],
      "success_streak": 0,
  }

  def _reset_arm_home_only() -> None:
    home_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_KEY, "home")
    if home_id >= 0:
      home_q = model.key_qpos[home_id]
      for i, qadr in enumerate(j_qadr):
        data.qpos[qadr] = float(home_q[qadr])
        data.ctrl[act_ids[i]] = float(home_q[qadr])
    data.qvel[:] = 0.0
    mujoco.mj_forward(model, data)

  def _sim_loop(viewer: mujoco.viewer.Handle) -> None:
    renderer = mujoco.Renderer(model, height=sb.CAMERA_HEIGHT, width=sb.CAMERA_WIDTH)
    try:
      while not stop_event.is_set() and viewer.is_running():
        t_tick = time.perf_counter()

        while True:
          try:
            kind, val = cmd_queue.get_nowait()
          except queue.Empty:
            break

          if kind == "task":
            state["active_task"] = str(val)
            state["step_in_ep"] = 0
            state["chunk_idx"] = 0
            state["action_buf"] = []
            state["success_streak"] = 0
            state["episode_id"] += 1
            _log(f"[RUN] \"{state['active_task']}\" (seed={state['seed']}, ns={state['num_steps']})")
          elif kind == "reset":
            state["active_task"] = None
            state["action_buf"] = []
            with viewer.lock():
              sb.reset_scene(model, data, seed=state["seed"], settle_steps=60)
            _log(f"[RESET] 已复位至当前布局 seed={state['seed']}")
          elif kind == "seed":
            state["seed"] = int(val)
            state["active_task"] = None
            state["action_buf"] = []
            with viewer.lock():
              sb.reset_scene(model, data, seed=state["seed"], settle_steps=60)
            _log(f"[SEED] 已切换至新布局 seed={state['seed']}")
          elif kind == "home":
            state["active_task"] = None
            state["action_buf"] = []
            with viewer.lock():
              _reset_arm_home_only()
            _log("[HOME] 机械臂已回 Home 位（方块保持原位）")
          elif kind == "ns":
            state["num_steps"] = int(val)
            _log(f"[CONFIG] Flow-Matching 去噪步数切换为 ns={state['num_steps']}")
          elif kind == "stop":
            state["active_task"] = None
            state["action_buf"] = []
            _log("[STOP] 已中止当前动作执行。")

        task_text = state["active_task"]
        if task_text is not None:
          if not state["action_buf"]:
            with viewer.lock():
              renderer.update_scene(data, camera="top_cam", scene_option=opt_vis)
              top_rgb = renderer.render().copy()
              renderer.update_scene(data, camera="wrist_cam", scene_option=opt_vis)
              wrist_rgb = renderer.render().copy()
              qpos = np.array([float(data.qpos[a]) for a in j_qadr], dtype=np.float32)

            noise_seed = int(state["seed"] * 1009 + state["episode_id"] * 131 + state["chunk_idx"])
            chunk, infer_ms = client.predict_chunk(
                top_rgb=top_rgb,
                wrist_rgb=wrist_rgb,
                qpos=qpos,
                task_text=task_text,
                num_steps=state["num_steps"],
                noise_seed=noise_seed,
                obs_step_id=state["step_in_ep"],
                episode_id=state["episode_id"],
            )
            take = min(int(state["replan_steps"]), int(chunk.shape[0]))
            state["action_buf"] = [chunk[i].astype(np.float64) for i in range(take)]
            state["chunk_idx"] += 1
            _log(f"  [chunk #{state['chunk_idx']}] step={state['step_in_ep']:3d} infer={infer_ms:.0f} ms (执行 {take} 步)")

          act = state["action_buf"].pop(0)
          with viewer.lock():
            for i, aid in enumerate(act_ids):
              data.ctrl[aid] = float(act[i])
            for _ in range(sb.PHYSICS_SUBSTEPS):
              mujoco.mj_step(model, data)
            goal_ok = bool(task_text in sb.TASK_SPEC and sb.check_task_success(model, data, task_text))
          state["step_in_ep"] += 1

          if goal_ok:
            state["success_streak"] += 1
            if state["success_streak"] >= 6:
              _log(f"[SUCCESS] 目标达成！用时 {state['step_in_ep']} 步 ({state['step_in_ep'] * sb.CONTROL_DT_S:.1f}s)")
              state["active_task"] = None
              state["action_buf"] = []
          else:
            state["success_streak"] = 0

          if state["active_task"] is not None and state["step_in_ep"] >= int(args.max_steps):
            _log(f"[END] 已达最大步数 ({args.max_steps} 步) 自动悬停。")
            state["active_task"] = None
            state["action_buf"] = []
        else:
          with viewer.lock():
            for _ in range(sb.PHYSICS_SUBSTEPS):
              mujoco.mj_step(model, data)

        viewer.sync()
        dt = time.perf_counter() - t_tick
        sleep_s = sb.CONTROL_DT_S - dt
        if sleep_s > 0.0:
          time.sleep(sleep_s)
    finally:
      renderer.close()

  try:
    with mujoco.viewer.launch_passive(model, data) as viewer:
      viewer.cam.type = mujoco.mjtCamera.mjCAMERA_FREE
      viewer.cam.lookat[:] = [0.165, 0.0, 0.03]
      viewer.cam.distance = 0.62
      viewer.cam.azimuth = 180.0
      viewer.cam.elevation = -38.0
      viewer.sync()

      worker = threading.Thread(target=_sim_loop, args=(viewer,), daemon=True)
      worker.start()

      if args.cli:
        _run_cli_loop(cmd_queue, state, viewer)
      else:
        _run_tk_panel(cmd_queue, log_queue, state, viewer, stop_event)

      stop_event.set()
      worker.join(timeout=3.0)
  finally:
    client.close()
    if server_proc is not None:
      print("[server] Shutting down auto-started WSL policy server...", flush=True)
      server_proc.terminate()
      try:
        server_proc.wait(timeout=5.0)
      except subprocess.TimeoutExpired:
        server_proc.kill()
    print("已安全退出交互式仿真。", flush=True)


if __name__ == "__main__":
  main()
