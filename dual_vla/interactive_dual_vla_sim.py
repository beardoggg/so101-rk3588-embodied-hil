"""Interactive 3D MuJoCo Simulator + Floating Chinese/English Control Panel for DualVLA-Edge.

Strictly isolated under `dual_vla/`. Launches:
1. Native interactive 3D MuJoCo window (`so101_dual_vla_textured.xml`, 20 Hz closed-loop).
2. Auto-started WSL RTX 4070 policy server (`pc_policy_server.py`, `YOLOE-11s-seg` SAVPE 3-shot + 4-ch ACT).
3. Floating Tkinter control panel supporting arbitrary Chinese & English single/multi-step
   instructions, deterministic `go home` / `stop`, disordered seed switching, live YOLOE Mask preview,
   and real-time System 2A/2B/1 telemetry.

Usage (Windows PowerShell):
  .venv\\Scripts\\python.exe dual_vla\\interactive_dual_vla_sim.py
"""

from __future__ import annotations

import argparse
import base64
import pathlib
import queue
import socket
import subprocess
import sys
import threading
import time
import zlib
from typing import Any

import mujoco
import mujoco.viewer
import numpy as np
from PIL import Image, ImageDraw

DUAL_DIR = pathlib.Path(__file__).resolve().parent
ROOT_DIR = DUAL_DIR.parent
for p in (str(ROOT_DIR), str(DUAL_DIR), str(DUAL_DIR / "system2")):
  if p not in sys.path:
    sys.path.insert(0, p)

import hil_protocol as hp  # noqa: E402
import planner_atomic as pa  # noqa: E402
import scene_builder as sb  # noqa: E402
import scene_textured as st  # noqa: E402
from intent_parser import (  # noqa: E402
    LABEL_TO_BODY,
    SkillStateMachine,
    SkillTransitionConfig,
    plan_pick_retry_retract,
    plan_place_occlusion_lift,
)

DEFAULT_WSL_PYTHON = "/home/kenny/anaconda3/envs/train/bin/python"
DEFAULT_CKPT_DIR = DUAL_DIR / "checkpoints" / "act_vprompt_phase2_ft" / "final"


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


def _maybe_start_wsl_server(host: str, port: int, ckpt_dir: pathlib.Path) -> subprocess.Popen | None:
  if _port_open(host, port):
    print(f"[server] Reusing existing DualVLA GPU server at {host}:{port}", flush=True)
    return None

  wsl_server = _win_to_wsl_path(DUAL_DIR / "pc_policy_server.py")
  wsl_ckpt = _win_to_wsl_path(ckpt_dir)
  print(f"[server] Starting WSL DualVLA GPU server (YOLOE-11s-seg SAVPE + 4-ch ACT) on :{port} ...", flush=True)
  cmd = [
      "wsl",
      "-e",
      DEFAULT_WSL_PYTHON,
      "-u",
      wsl_server,
      "--ckpt_dir",
      wsl_ckpt,
      "--host",
      "0.0.0.0",
      "--port",
      str(port),
  ]
  kwargs: dict[str, Any] = {
      "stdin": subprocess.DEVNULL,
      "stdout": subprocess.DEVNULL,
      "stderr": subprocess.DEVNULL,
  }
  if sys.platform == "win32":
    kwargs["creationflags"] = subprocess.CREATE_NO_WINDOW
  return subprocess.Popen(cmd, **kwargs)


def _connect_tcp(host: str, port: int, wait_s: float = 60.0) -> socket.socket:
  deadline = time.perf_counter() + wait_s
  last_err: Exception | None = None
  while time.perf_counter() < deadline:
    try:
      s = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
      hp.configure_tcp_socket(s)
      s.connect((host, port))
      return s
    except OSError as exc:
      last_err = exc
      time.sleep(0.4)
  raise ConnectionError(f"Failed to connect to DualVLA server {host}:{port}: {last_err}")


def _pack_mask_b64(mask_bool: np.ndarray) -> str:
  packed = np.packbits(mask_bool.astype(np.uint8).reshape(-1))
  return base64.b64encode(zlib.compress(packed.tobytes(), level=1)).decode("ascii")


def _unpack_mask_b64(b64_str: str, size: int = 256) -> np.ndarray:
  raw = zlib.decompress(base64.b64decode(b64_str.encode("ascii")))
  arr = np.frombuffer(raw, dtype=np.uint8)
  return np.unpackbits(arr)[: size * size].reshape(size, size).astype(bool)


def _resize_mask_nearest(mask_bool: np.ndarray, size: int) -> np.ndarray:
  if mask_bool.shape[0] == size and mask_bool.shape[1] == size:
    return mask_bool
  im = Image.fromarray((mask_bool.astype(np.uint8) * 255), mode="L").resize(
      (size, size), resample=Image.Resampling.NEAREST
  )
  return np.asarray(im) > 127


def _make_preview_ppm(
    top_rgb: np.ndarray,
    mask_256: np.ndarray | None,
    bbox: list[float] | None = None,
    size: int = 200,
) -> bytes:
  """Encodes RGB top_cam + live YOLOE mask tint/contour into raw binary PPM for Tkinter PhotoImage."""
  im = top_rgb.copy()
  if mask_256 is not None and int(mask_256.sum()) > 0:
    m512 = _resize_mask_nearest(mask_256, 512)
    tint = np.array([30, 235, 255], dtype=np.float32)
    im[m512] = np.clip(0.58 * im[m512].astype(np.float32) + 0.42 * tint, 0, 255).astype(np.uint8)
    edge = m512 & ~(
        np.roll(m512, 2, axis=0)
        & np.roll(m512, -2, axis=0)
        & np.roll(m512, 2, axis=1)
        & np.roll(m512, -2, axis=1)
    )
    im[edge] = np.array([255, 245, 40], dtype=np.uint8)

  pil_im = Image.fromarray(im)
  if bbox is not None and len(bbox) == 4 and (bbox[2] - bbox[0]) > 2:
    draw = ImageDraw.Draw(pil_im)
    draw.rectangle([bbox[0], bbox[1], bbox[2], bbox[3]], outline=(255, 245, 40), width=3)
  pil_small = pil_im.resize((size, size), resample=Image.Resampling.BILINEAR)
  raw = pil_small.tobytes()
  header = f"P6 {size} {size} 255\n".encode("ascii")
  return header + raw


def _run_tk_panel(
    cmd_queue: queue.Queue[tuple[str, Any]],
    log_queue: queue.Queue[str],
    preview_queue: queue.Queue[tuple[bytes, str]],
    state: dict[str, Any],
    viewer: mujoco.viewer.Handle,
    stop_event: threading.Event,
) -> None:
  import tkinter as tk
  from tkinter import ttk

  root = tk.Tk()
  root.title("SO-ARM101 DualVLA-Edge 中英文指令控制台")
  root.geometry("680x560+880+80")
  root.attributes("-topmost", True)
  root.configure(bg="#1a1c20")

  style = ttk.Style(root)
  try:
    style.theme_use("clam")
  except Exception:
    pass
  style.configure("TFrame", background="#1a1c20")
  style.configure("TLabel", background="#1a1c20", foreground="#edf2f7", font=("Microsoft YaHei UI", 9))
  style.configure("Header.TLabel", background="#1a1c20", foreground="#38bdf8", font=("Microsoft YaHei UI", 11, "bold"))
  style.configure("Status.TLabel", background="#252932", foreground="#a7f3d0", font=("Consolas", 9))
  style.configure("TButton", font=("Microsoft YaHei UI", 9, "bold"), padding=4)
  style.configure("TRadiobutton", background="#1a1c20", foreground="#edf2f7", font=("Microsoft YaHei UI", 9))

  main_f = ttk.Frame(root, padding=10)
  main_f.pack(fill=tk.BOTH, expand=True)

  ttk.Label(main_f, text="输入任意中文 / 英文指令（支持单步、多步串联、回Home、急停，回车执行）", style="Header.TLabel").pack(anchor=tk.W)

  entry_row = ttk.Frame(main_f)
  entry_row.pack(fill=tk.X, pady=(5, 8))
  prompt_var = tk.StringVar(value="把红方块放到白盘子里")
  prompt_entry = tk.Entry(
      entry_row,
      textvariable=prompt_var,
      font=("Microsoft YaHei UI", 10),
      bg="#282c34",
      fg="#ffffff",
      insertbackground="#ffffff",
      relief=tk.FLAT,
  )
  prompt_entry.pack(side=tk.LEFT, fill=tk.X, expand=True, ipady=6, padx=(0, 6))

  def _send_prompt(_event: Any = None) -> None:
    txt = prompt_var.get().strip()
    if txt:
      cmd_queue.put(("cmd", txt))

  prompt_entry.bind("<Return>", _send_prompt)
  ttk.Button(entry_row, text="▶ 执行", command=_send_prompt, width=8).pack(side=tk.RIGHT)

  # Quick-test buttons row 1: arbitrary free combinations
  ttk.Label(main_f, text="一键自由组合示例（任意物体 × 任意容器，全无序桌面）:").pack(anchor=tk.W)
  btn_row1 = ttk.Frame(main_f)
  btn_row1.pack(fill=tk.X, pady=(3, 5))

  def _run_preset(text: str) -> None:
    prompt_var.set(text)
    cmd_queue.put(("cmd", text))

  presets1 = [
      ("红块→蓝碗", "把红方块放到蓝色盘子里"),
      ("绿块→白盘", "把绿方块放到白盘子里"),
      ("黄块→纸箱", "把黄方块放到纸箱上"),
      ("红块→桌面", "把红方块放到桌子上"),
  ]
  for lbl, txt in presets1:
    ttk.Button(btn_row1, text=lbl, command=lambda t=txt: _run_preset(t)).pack(side=tk.LEFT, expand=True, fill=tk.X, padx=2)

  # Quick-test buttons row 2: chaining, container re-transfer, deterministic go home, emergency stop
  btn_row2 = ttk.Frame(main_f)
  btn_row2.pack(fill=tk.X, pady=(0, 8))
  chain_txt = "把红方块放到蓝碗里，然后把绿方块放到白盘子里，再把黄方块放到纸箱上"
  retransfer_txt = "把红方块放到白盘子里，然后把白盘子里的红方块放到纸箱上"
  ttk.Button(btn_row2, text="★ 不回Home连续抓3块", command=lambda: _run_preset(chain_txt)).pack(side=tk.LEFT, expand=True, fill=tk.X, padx=2)
  ttk.Button(btn_row2, text="↻ 白盘→纸箱二次转移", command=lambda: _run_preset(retransfer_txt)).pack(side=tk.LEFT, expand=True, fill=tk.X, padx=2)
  ttk.Button(btn_row2, text="⌂ 确定性回 Home", command=lambda: _run_preset("go home")).pack(side=tk.LEFT, padx=2)
  ttk.Button(btn_row2, text="■ 急停 Stop", command=lambda: _run_preset("stop")).pack(side=tk.LEFT, padx=2)

  # Scene / Seed / Mask mode controls
  ctrl_row = ttk.Frame(main_f)
  ctrl_row.pack(fill=tk.X, pady=(0, 8))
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

  ttk.Button(ctrl_row, text="复位同布局", command=_do_reset).pack(side=tk.LEFT, padx=2)
  ttk.Button(ctrl_row, text="换随机无序布局", command=_do_next).pack(side=tk.LEFT, padx=2)
  ttk.Label(ctrl_row, text="Seed:").pack(side=tk.LEFT, padx=(8, 2))
  seed_entry = tk.Entry(ctrl_row, textvariable=seed_var, width=7, font=("Consolas", 10), bg="#282c34", fg="#ffffff", insertbackground="#ffffff", relief=tk.FLAT)
  seed_entry.pack(side=tk.LEFT, padx=(0, 4), ipady=2)
  seed_entry.bind("<Return>", _do_jump)
  ttk.Button(ctrl_row, text="跳转", command=_do_jump, width=5).pack(side=tk.LEFT, padx=(0, 10))

  mask_var = tk.StringVar(value=str(state["mask_mode"]))

  def _set_mask_mode() -> None:
    cmd_queue.put(("mask_mode", mask_var.get()))

  ttk.Radiobutton(ctrl_row, text="YOLOE-SAVPE", variable=mask_var, value="yoloe", command=_set_mask_mode).pack(side=tk.LEFT, padx=2)
  ttk.Radiobutton(ctrl_row, text="GT对比", variable=mask_var, value="gt", command=_set_mask_mode).pack(side=tk.LEFT, padx=2)

  # Controller selector row: System 1 ACT vs Geo-IK geometric unprojection (shared S2A + S2B)
  backend_row = ttk.Frame(main_f)
  backend_row.pack(fill=tk.X, pady=(0, 6))
  ttk.Label(backend_row, text="控制后端 (--controller):").pack(side=tk.LEFT, padx=(2, 6))
  ctrl_var = tk.StringVar(value=str(state["controller"]))

  def _set_controller() -> None:
    cmd_queue.put(("controller", ctrl_var.get()))

  ttk.Radiobutton(backend_row, text="ACT 神经网络 (System 1)", variable=ctrl_var, value="act", command=_set_controller).pack(side=tk.LEFT, padx=4)
  ttk.Radiobutton(backend_row, text="Geo-IK 几何反投影 (5-DoF IK)", variable=ctrl_var, value="geo_ik", command=_set_controller).pack(side=tk.LEFT, padx=4)

  # Bottom split: Left = Live YOLOE Mask Preview (200x200), Right = Status + Log
  bot_row = ttk.Frame(main_f)
  bot_row.pack(fill=tk.BOTH, expand=True)

  left_col = ttk.Frame(bot_row)
  left_col.pack(side=tk.LEFT, fill=tk.Y, padx=(0, 8))
  ttk.Label(left_col, text="System 2B 实时目标 Mask:").pack(anchor=tk.W)
  img_label = tk.Label(left_col, width=200, height=200, bg="#111317", text="等待指令...", fg="#888888")
  img_label.pack(pady=(3, 4))
  status_var = tk.StringVar(value="IDLE | 3D窗按 [ / ] 切视角")
  ttk.Label(left_col, textvariable=status_var, style="Status.TLabel", wraplength=200).pack(fill=tk.X)

  right_col = ttk.Frame(bot_row)
  right_col.pack(side=tk.LEFT, fill=tk.BOTH, expand=True)
  ttk.Label(right_col, text="System 2A 解析队列 & 闭环日志:").pack(anchor=tk.W)
  log_box = tk.Text(
      right_col,
      height=14,
      font=("Consolas", 9),
      bg="#111317",
      fg="#d8dee9",
      relief=tk.FLAT,
      state=tk.DISABLED,
      wrap=tk.WORD,
  )
  log_box.pack(fill=tk.BOTH, expand=True, pady=(3, 0))

  def _append_log(msg: str) -> None:
    log_box.configure(state=tk.NORMAL)
    log_box.insert(tk.END, msg + "\n")
    log_box.see(tk.END)
    log_box.configure(state=tk.DISABLED)

  _append_log(f"[READY] DualVLA-Edge ({state['controller'].upper()}) + YOLOE-11s-seg SAVPE (零训练)")
  _append_log(f"        当前未见无序布局 seed={state['seed']} | 视觉源={state['mask_mode']} | 后端={state['controller']}")
  _append_log("        可直接输入中英文（支持: 红/绿/黄方块 + 蓝碗/白盘/纸箱/灰托盘 + 回home + 停）")
  _append_log("        推荐测试: 连续发多条指令无需回Home，或点「不回Home连续抓3块」！")

  photo_ref: list[Any] = [None]

  def _poll() -> None:
    while True:
      try:
        msg = log_queue.get_nowait()
      except queue.Empty:
        break
      _append_log(msg)

    latest_prev = None
    while True:
      try:
        latest_prev = preview_queue.get_nowait()
      except queue.Empty:
        break
    if latest_prev is not None:
      ppm_bytes, st_text = latest_prev
      try:
        img_obj = tk.PhotoImage(data=ppm_bytes)
        photo_ref[0] = img_obj
        img_label.configure(image=img_obj, text="")
      except Exception:
        pass
      status_var.set(st_text)

    if not viewer.is_running() or stop_event.is_set():
      root.destroy()
      return
    root.after(60, _poll)

  def _on_close() -> None:
    stop_event.set()
    root.destroy()

  root.protocol("WM_DELETE_WINDOW", _on_close)
  root.after(60, _poll)
  prompt_entry.focus_set()
  root.mainloop()


def main() -> None:
  ap = argparse.ArgumentParser(description="Interactive 3D MuJoCo DualVLA-Edge Playground")
  ap.add_argument("--host", type=str, default="127.0.0.1")
  ap.add_argument("--port", type=int, default=18555)
  ap.add_argument("--ckpt_dir", type=pathlib.Path, default=DEFAULT_CKPT_DIR)
  ap.add_argument("--seed", type=int, default=20001)
  ap.add_argument("--mask_mode", type=str, choices=["yoloe", "gt"], default="yoloe")
  ap.add_argument("--controller", type=str, choices=["act", "geo_ik"], default="act")
  ap.add_argument("--exec_steps", type=int, default=4)
  ap.add_argument("--temporal_ensemble", type=float, default=0.01)
  ap.add_argument("--no_auto_server", action="store_true")
  args = ap.parse_args()

  server_proc: subprocess.Popen | None = None
  if not args.no_auto_server:
    server_proc = _maybe_start_wsl_server(args.host, args.port, args.ckpt_dir)

  sock = _connect_tcp(args.host, args.port, wait_s=70.0)
  print(f"[client] Connected to DualVLA GPU server at {args.host}:{args.port}!", flush=True)

  model = st.load_textured_model()
  data = mujoco.MjData(model)
  st.reset_disordered_scene(model, data, seed=args.seed)

  j_qadr = [int(model.joint(n).qposadr[0]) for n in sb.ALL_JOINT_NAMES]
  act_ids = [int(model.actuator(n).id) for n in sb.ALL_JOINT_NAMES]
  opt_vis = mujoco.MjvOption()
  opt_vis.geomgroup[:] = [1, 1, 1, 0, 0, 0]

  cmd_queue: queue.Queue[tuple[str, Any]] = queue.Queue()
  log_queue: queue.Queue[str] = queue.Queue()
  preview_queue: queue.Queue[tuple[bytes, str]] = queue.Queue(maxsize=4)
  stop_event = threading.Event()

  def _log(msg: str) -> None:
    print(msg, flush=True)
    log_queue.put(msg)

  def _push_preview(top_rgb: np.ndarray, mask_256: np.ndarray | None, bbox: list[float] | None, text: str) -> None:
    try:
      ppm = _make_preview_ppm(top_rgb, mask_256, bbox=bbox, size=200)
      while preview_queue.full():
        try:
          preview_queue.get_nowait()
        except queue.Empty:
          break
      preview_queue.put_nowait((ppm, text))
    except Exception:
      pass

  state: dict[str, Any] = {
      "seed": int(args.seed),
      "mask_mode": str(args.mask_mode),
      "controller": str(args.controller),
  }

  sm = SkillStateMachine(SkillTransitionConfig())

  def _sim_loop(viewer: mujoco.viewer.Handle) -> None:
    renderer = mujoco.Renderer(model, height=sb.CAMERA_HEIGHT, width=sb.CAMERA_WIDTH)
    te_hist: list[tuple[int, np.ndarray]] = []
    buf_cursor = 999
    geo_traj: np.ndarray | None = None
    geo_cursor = 0
    geo_place_rescans = 0
    prev_skill_key: tuple[str, str] | None = None
    global_step = 0
    q_hold = np.array([float(data.qpos[a]) for a in j_qadr], dtype=np.float32)

    # Push initial preview once
    with viewer.lock():
      renderer.update_scene(data, camera="top_cam", scene_option=opt_vis)
      init_top = renderer.render().copy()
    _push_preview(init_top, None, None, f"IDLE | seed={state['seed']}")

    try:
      while not stop_event.is_set() and viewer.is_running():
        t_tick = time.perf_counter()

        # Drain GUI commands
        while True:
          try:
            kind, val = cmd_queue.get_nowait()
          except queue.Empty:
            break

          if kind == "cmd":
            raw_txt = str(val)
            try:
              parsed = sm.set_command(raw_txt)
              te_hist = []
              buf_cursor = 999
              geo_traj = None
              geo_cursor = 0
              prev_skill_key = None
              q_str = " -> ".join(f"{s.op}({s.target})" if s.target else s.op for s in parsed)
              _log(f"[S2A] \"{raw_txt}\"")
              _log(f"      => 技能队列: {q_str}")
            except ValueError as exc:
              _log(f"[ERR] 无法解析指令: {exc}")
          elif kind == "reset":
            sm.set_queue([])
            te_hist = []
            buf_cursor = 999
            geo_traj = None
            geo_cursor = 0
            prev_skill_key = None
            with viewer.lock():
              st.reset_disordered_scene(model, data, seed=state["seed"])
              q_hold = np.array([float(data.qpos[a]) for a in j_qadr], dtype=np.float32)
              renderer.update_scene(data, camera="top_cam", scene_option=opt_vis)
              top_r = renderer.render().copy()
            _push_preview(top_r, None, None, f"RESET | seed={state['seed']}")
            _log(f"[RESET] 已复位至无序布局 seed={state['seed']}")
          elif kind == "seed":
            state["seed"] = int(val)
            sm.set_queue([])
            te_hist = []
            buf_cursor = 999
            geo_traj = None
            geo_cursor = 0
            prev_skill_key = None
            with viewer.lock():
              st.reset_disordered_scene(model, data, seed=state["seed"])
              q_hold = np.array([float(data.qpos[a]) for a in j_qadr], dtype=np.float32)
              renderer.update_scene(data, camera="top_cam", scene_option=opt_vis)
              top_r = renderer.render().copy()
            _push_preview(top_r, None, None, f"SEED={state['seed']} | IDLE")
            _log(f"[SEED] 已切换至全新无序布局 seed={state['seed']}")
          elif kind == "mask_mode":
            state["mask_mode"] = str(val)
            _log(f"[MODE] 视觉提示源已切换为: {state['mask_mode'].upper()}")
          elif kind == "controller":
            state["controller"] = str(val)
            te_hist = []
            buf_cursor = 999
            geo_traj = None
            geo_cursor = 0
            _log(f"[CTRL] 控制后端已切换为: {state['controller'].upper()}")

        # Step active skill or hold position
        if sm.is_idle or sm.is_stopped:
          if sm.is_stopped:
            with viewer.lock():
              q_hold = np.array([float(data.qpos[a]) for a in j_qadr], dtype=np.float32)
            sm.set_queue([])
            _log("[STOP] 已急停并零抖动保持当前姿态。")
          with viewer.lock():
            for k, aid in enumerate(act_ids):
              data.ctrl[aid] = float(q_hold[k])
            for _ in range(sb.PHYSICS_SUBSTEPS):
              mujoco.mj_step(model, data)
            viewer.sync()
        else:
          act = sm.active
          assert act is not None
          with viewer.lock():
            q_obs = np.array([float(data.qpos[a]) for a in j_qadr], dtype=np.float32)
            ee_z = float(pa.get_ee_pos(model, data)[2])

          if act.op == "home":
            q_cmd, done_home = sm.step_home(q_obs, ee_z)
            with viewer.lock():
              for k, aid in enumerate(act_ids):
                data.ctrl[aid] = float(q_cmd[k])
              for _ in range(sb.PHYSICS_SUBSTEPS):
                mujoco.mj_step(model, data)
              q_hold = q_cmd.copy()
              viewer.sync()
            if done_home:
              _log("[HOME] 确定性安全归位完成（零抖动）！")
              with viewer.lock():
                renderer.update_scene(data, camera="top_cam", scene_option=opt_vis)
                top_r = renderer.render().copy()
              _push_preview(top_r, None, None, "HOME DONE | IDLE")
          elif sm.in_pick_retry:
            q_cmd, retract_done = sm.step_pick_retry()
            with viewer.lock():
              for k, aid in enumerate(act_ids):
                data.ctrl[aid] = float(q_cmd[k])
              for _ in range(sb.PHYSICS_SUBSTEPS):
                mujoco.mj_step(model, data)
              q_hold = q_cmd.copy()
              viewer.sync()
            if retract_done:
              te_hist = []
              buf_cursor = 999
              geo_traj = None
              geo_cursor = 0
              prev_skill_key = None
              _log(f"[RETRY] 抬升复位完成，重新切入抓取 {act.target} ...")
          else:
            # Policy skill: `pick` or `place`
            cur_key = (act.op, act.target)
            changed = (cur_key != prev_skill_key)
            if changed:
              te_hist = []
              buf_cursor = 999
              geo_traj = None
              geo_cursor = 0
              prev_skill_key = cur_key
              _log(f"[SKILL] 开始执行 {act.op.upper()}({act.target}) [{state['controller'].upper()}] ...")

            if state["controller"] == "geo_ik":
              if geo_traj is None:
                with viewer.lock():
                  renderer.update_scene(data, camera="top_cam", scene_option=opt_vis)
                  top_rgb = renderer.render().copy()
                  renderer.update_scene(data, camera="wrist_cam", scene_option=opt_vis)
                  wrist_rgb = renderer.render().copy()
                  gt_mask_256 = None
                  eff_mode = "yoloe" if (state["mask_mode"] == "gt" and act.target == "table") else state["mask_mode"]
                  if eff_mode == "gt":
                    gt_masks = st.render_gt_masks(model, data, renderer, camera="top_cam")
                    gt_mask_256 = _resize_mask_nearest(gt_masks[LABEL_TO_BODY[act.target]], 256)

                meta = {
                    "step_id": global_step,
                    "state": [float(v) for v in q_obs],
                    "skill_op": act.op,
                    "target_label": act.target,
                    "step_in_skill": sm.step_in_skill,
                    "mask_mode": eff_mode,
                    "reset_mask_tracker": True,
                    "return_mask": True,
                    "skip_act": True,
                }
                if eff_mode == "gt" and gt_mask_256 is not None:
                  meta["gt_mask_b64"] = _pack_mask_b64(gt_mask_256)

                hp.send_request(sock, meta, hp.encode_rgb_jpeg(top_rgb, 90), hp.encode_rgb_jpeg(wrist_rgb, 90))
                resp, board_actions = hp.recv_response(sock)

                vis_mask = gt_mask_256
                if eff_mode == "yoloe" and resp.get("pred_mask_b64"):
                  vis_mask = _unpack_mask_b64(resp["pred_mask_b64"], size=256)

                if int(resp.get("mask_px", 0)) == 0 or not bool(resp.get("geo_ik_ok", False)):
                  # Arm may be occluding target right after previous skill: retract safely to clear top_cam view
                  if act.op == "pick" and sm.pick_retries_used < sm.cfg.max_pick_retries:
                    sm.retry_traj = plan_pick_retry_retract(q_obs, retry_idx=sm.pick_retries_used)
                    sm.retry_cursor = 0
                    sm.pick_retries_used += 1
                    sm.total_pick_retries += 1
                    _log(f"[GEO-IK] 目标被机械臂遮挡或不可达，触发抬升清视野重试 ({act.target})...")
                    continue
                  if act.op == "place" and geo_place_rescans < 2:
                    sm.retry_traj = plan_place_occlusion_lift(q_obs, n_steps=12)
                    sm.retry_cursor = 0
                    geo_place_rescans += 1
                    _log(f"[GEO-IK] 容器被机械臂遮挡或不可达，保持夹爪闭合抬升清视野重扫 ({act.target})...")
                    continue
                  q_cmd = q_obs.copy()
                else:
                  geo_traj = board_actions.copy()
                  geo_cursor = 0
                  ik_ms = float(resp.get("ik_ms", 0.0))
                  supp = str(resp.get("support_container", "table"))
                  tx = float(resp.get("geo_tx", 0.0))
                  ty = float(resp.get("geo_ty", 0.0))
                  pz = float(resp.get("geo_plane_z", 0.0))
                  st_txt = (
                      f"GEO-IK {act.op.upper()}({act.target}) | {resp.get('mask_source','?')}\n"
                      f"Y={resp.get('yoloe_ms',0):.0f}ms IK={ik_ms:.1f}ms | z={pz:.3f}m ({supp})"
                  )
                  _push_preview(top_rgb, vis_mask, resp.get("yoloe_bbox"), st_txt)
                  _log(
                      f"[GEO-IK] 板端目标=({tx:.3f}, {ty:.3f}, z={pz:.3f}) "
                      f"support={supp} steps={len(geo_traj)} (Y={resp.get('yoloe_ms',0):.1f}ms IK={ik_ms:.2f}ms)"
                  )

              if geo_traj is not None:
                q_cmd = geo_traj[min(geo_cursor, len(geo_traj) - 1)].copy()
                geo_cursor += 1
              else:
                q_cmd = q_obs.copy()
              global_step += 1
            else:
              if buf_cursor >= args.exec_steps or not te_hist:
                with viewer.lock():
                  renderer.update_scene(data, camera="top_cam", scene_option=opt_vis)
                  top_rgb = renderer.render().copy()
                  renderer.update_scene(data, camera="wrist_cam", scene_option=opt_vis)
                  wrist_rgb = renderer.render().copy()
                  gt_mask_256 = None
                  eff_mode = "yoloe" if (state["mask_mode"] == "gt" and act.target == "table") else state["mask_mode"]
                  if eff_mode == "gt":
                    gt_masks = st.render_gt_masks(model, data, renderer, camera="top_cam")
                    gt_mask_256 = _resize_mask_nearest(gt_masks[LABEL_TO_BODY[act.target]], 256)

                meta: dict[str, Any] = {
                    "step_id": global_step,
                    "state": [float(v) for v in q_obs],
                    "skill_op": act.op,
                    "target_label": act.target,
                    "step_in_skill": sm.step_in_skill,
                    "mask_mode": eff_mode,
                    "reset_mask_tracker": bool(changed),
                    "return_mask": True,
                }
                if eff_mode == "gt" and gt_mask_256 is not None:
                  meta["gt_mask_b64"] = _pack_mask_b64(gt_mask_256)

                hp.send_request(sock, meta, hp.encode_rgb_jpeg(top_rgb, 90), hp.encode_rgb_jpeg(wrist_rgb, 90))
                resp, chunk = hp.recv_response(sock)

                te_hist.append((sm.step_in_skill, chunk.copy()))
                te_hist = [(s0, ch) for (s0, ch) in te_hist if (sm.step_in_skill - s0) < len(ch)]
                buf_cursor = 0

                vis_mask = gt_mask_256
                if eff_mode == "yoloe" and resp.get("pred_mask_b64"):
                  vis_mask = _unpack_mask_b64(resp["pred_mask_b64"], size=256)
                st_txt = (
                    f"{act.op.upper()}({act.target}) | {resp.get('mask_source','?')}\n"
                    f"conf={resp.get('yoloe_conf',0):.2f} | Y={resp.get('yoloe_ms',0):.0f}ms A={resp.get('act_ms',0):.0f}ms"
                )
                _push_preview(top_rgb, vis_mask, resp.get("yoloe_bbox"), st_txt)

              preds, ws = [], []
              for idx_h, (s0, ch) in enumerate(te_hist):
                off = sm.step_in_skill - s0
                if 0 <= off < len(ch):
                  preds.append(ch[off])
                  ws.append(np.exp(-args.temporal_ensemble * float(idx_h)))
              w_arr = np.asarray(ws, dtype=np.float32)
              w_arr /= float(w_arr.sum())
              q_cmd = np.sum(np.stack(preds, axis=0) * w_arr[:, None], axis=0).astype(np.float32)
              # During `pick` open descent, guard jaw against premature close from stale chunks; keep full TE for `place`
              if act.op == "pick" and float(q_obs[5]) > 0.55:
                q_cmd[5] = max(float(q_cmd[5]), float(preds[-1][5]))
              buf_cursor += 1
              global_step += 1

            with viewer.lock():
              for k, aid in enumerate(act_ids):
                data.ctrl[aid] = float(q_cmd[k])
              for _ in range(sb.PHYSICS_SUBSTEPS):
                mujoco.mj_step(model, data)
              q_after = np.array([float(data.qpos[a]) for a in j_qadr], dtype=np.float32)
              ee_z_after = float(pa.get_ee_pos(model, data)[2])
              q_hold = q_after.copy()
              viewer.sync()

            status = sm.update_policy_skill(float(q_after[5]), ee_z_after, q_curr=q_after)
            if (
                state["controller"] == "geo_ik"
                and status == "running"
                and act.op == "pick"
                and geo_traj is not None
                and geo_cursor >= len(geo_traj) + 4
                and sm.done_streak == 0
                and sm.pick_retries_used < sm.cfg.max_pick_retries
            ):
              sm.retry_traj = plan_pick_retry_retract(q_after, retry_idx=sm.pick_retries_used)
              sm.retry_cursor = 0
              sm.pick_retries_used += 1
              sm.total_pick_retries += 1
              status = "retry"
            if status == "retry":
              te_hist = []
              buf_cursor = 999
              geo_traj = None
              geo_cursor = 0
              _log(f"[RETRY] 检测到抓取停滞，触发本体安全抬升重试 ({act.target})...")
            elif status == "transitioned":
              te_hist = []
              buf_cursor = 999
              geo_traj = None
              geo_cursor = 0
              geo_place_rescans = 0
              _log(f"[DONE] {act.op.upper()}({act.target}) 完成 (ee_z={ee_z_after:.3f}m, grip={q_after[5]:.2f})，无缝衔接下一技能！")
            elif status == "completed":
              te_hist = []
              buf_cursor = 999
              geo_traj = None
              geo_cursor = 0
              geo_place_rescans = 0
              _log(f"[ALL DONE] 全部指令执行完毕！(悬停在安全过渡区，可直接输入下一条指令无需回Home)")
            elif status == "timeout":
              te_hist = []
              buf_cursor = 999
              geo_traj = None
              geo_cursor = 0
              geo_place_rescans = 0
              _log(f"[TIMEOUT] {sm.failed_reason}")

        # Pace strictly at 20 Hz real-time for natural 3D viewing
        elapsed = time.perf_counter() - t_tick
        rem = sb.CONTROL_DT_S - elapsed
        if rem > 0.001:
          time.sleep(rem)
    finally:
      renderer.close()

  try:
    with mujoco.viewer.launch_passive(model, data) as viewer:
      # Frame a nice clean 3/4 tabletop view by default
      viewer.cam.lookat[:] = [0.18, 0.0, 0.04]
      viewer.cam.distance = 0.62
      viewer.cam.elevation = -38.0
      viewer.cam.azimuth = 180.0

      sim_thread = threading.Thread(target=_sim_loop, args=(viewer,), daemon=True)
      sim_thread.start()
      _run_tk_panel(cmd_queue, log_queue, preview_queue, state, viewer, stop_event)
      stop_event.set()
      sim_thread.join(timeout=3.0)
  finally:
    try:
      sock.close()
    except Exception:
      pass
    if server_proc is not None and server_proc.poll() is None:
      server_proc.terminate()


if __name__ == "__main__":
  main()
