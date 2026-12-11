"""Unified 3-Mode MuJoCo Simulation, Offscreen 3D Orbit Renderer & RK3588 HIL Engine.

Supports:
  - `smolvla`  : E2E-VLA · SmolVLA (original solid-color XML, RK3588 :5561, 50-step chunk @ 20 Hz)
  - `dual_act` : DualSys · VP-ACT  (locked v2 textured XML, RK3588 :5560, YOLOE INT8 + 4-ch ACT FP16)
  - `dual_ik`  : DualSys · Geo-IK  (locked v2 textured XML, RK3588 :5560, YOLOE INT8 + RK3588 C++17 5-DoF IK)
  - System 2A  : `rule` (<0.2 ms regex) vs `qwen3` (RK3588 4xA76 CPU Qwen3-0.6B :8081 + YOLOE spatial context)

All `mujoco.Renderer` OpenGL contexts are created, rendered, and closed strictly on the
single simulation worker thread for 100% Windows WGL stability.
"""

from __future__ import annotations

import base64
import collections
import io
import math
import pathlib
import queue
import socket
import sys
import threading
import time
import zlib
from typing import Any

import mujoco
import numpy as np
from PIL import Image, ImageDraw

COCKPIT_DIR = pathlib.Path(__file__).resolve().parent
ROOT_DIR = COCKPIT_DIR.parent
DUAL_DIR = ROOT_DIR / "dual_vla"
for _p in (str(ROOT_DIR), str(DUAL_DIR), str(DUAL_DIR / "system2"), str(DUAL_DIR / "llm")):
  if _p not in sys.path:
    sys.path.insert(0, _p)

import hil_protocol as hp  # noqa: E402
import planner_atomic as pa  # noqa: E402
import scene_builder as sb  # noqa: E402
import scene_textured as st  # noqa: E402
from intent_parser import (  # noqa: E402
    CANONICAL_CUBES,
    LABEL_TO_BODY,
    SkillStateMachine,
    SkillStep,
    SkillTransitionConfig,
    parse_instruction,
    plan_pick_retry_retract,
    plan_place_occlusion_lift,
    plan_safe_home_trajectory,
)
from qwen3_system2a import Qwen3System2AClient  # noqa: E402

from cockpit.board_manager import (  # noqa: E402
    BOARD_IP,
    DUAL_VLA_PORT,
    QWEN_PORT,
    RK3588BoardManager,
    SMOLVLA_PORT,
)


ALL_6_LABELS = (
    "red cube",
    "green cube",
    "yellow cube",
    "blue bowl",
    "white plate",
    "cardboard box",
)

MODE_META = {
    "smolvla": {
        "id": "smolvla",
        "title": "E2E-VLA · SmolVLA",
        "subtitle": "端到端单体 VLA",
        "xml_label": "Original Solid-Color XML",
        "port": SMOLVLA_PORT,
        "accent": "#a78bfa",
    },
    "dual_act": {
        "id": "dual_act",
        "title": "DualSys · VP-ACT",
        "subtitle": "双系统 · 视觉提示 ACT 小脑",
        "xml_label": "v2 Textured Realistic XML",
        "port": DUAL_VLA_PORT,
        "accent": "#38bdf8",
    },
    "dual_ik": {
        "id": "dual_ik",
        "title": "DualSys · Geo-IK",
        "subtitle": "双系统 · 几何反投影 IK 小脑",
        "xml_label": "v2 Textured Realistic XML",
        "port": DUAL_VLA_PORT,
        "accent": "#10b981",
    },
}

CAMERA_PRESETS = {
    "default": {"lookat": [0.18, 0.0, 0.04], "distance": 0.62, "elevation": -38.0, "azimuth": 180.0},
    "front": {"lookat": [0.17, 0.0, 0.05], "distance": 0.58, "elevation": -22.0, "azimuth": 180.0},
    "side": {"lookat": [0.17, 0.0, 0.05], "distance": 0.56, "elevation": -26.0, "azimuth": 95.0},
    "top": {"lookat": [0.18, 0.0, 0.02], "distance": 0.64, "elevation": -86.0, "azimuth": 180.0},
    "closeup": {"lookat": [0.19, 0.0, 0.03], "distance": 0.42, "elevation": -32.0, "azimuth": 152.0},
}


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


def _encode_jpeg_b64(rgb: np.ndarray, quality: int = 78, max_size: tuple[int, int] | None = None) -> str:
  im = Image.fromarray(rgb)
  if max_size is not None and (im.width != max_size[0] or im.height != max_size[1]):
    im = im.resize(max_size, resample=Image.Resampling.BILINEAR)
  buf = io.BytesIO()
  im.save(buf, format="JPEG", quality=quality, optimize=False)
  return base64.b64encode(buf.getvalue()).decode("ascii")


def _overlay_top_cam(
    top_rgb: np.ndarray,
    mask_256: np.ndarray | None,
    bbox: list[float] | None,
    detections: list[dict[str, Any]] | None = None,
) -> np.ndarray:
  """Draws YOLOE cyan mask tint, yellow contour, bbox, and optional scene detections on top_cam."""
  im = top_rgb.copy()
  if mask_256 is not None and int(mask_256.sum()) > 0:
    m512 = _resize_mask_nearest(mask_256, 512)
    tint = np.array([30, 235, 255], dtype=np.float32)
    im[m512] = np.clip(0.56 * im[m512].astype(np.float32) + 0.44 * tint, 0, 255).astype(np.uint8)
    edge = m512 & ~(
        np.roll(m512, 2, axis=0)
        & np.roll(m512, -2, axis=0)
        & np.roll(m512, 2, axis=1)
        & np.roll(m512, -2, axis=1)
    )
    im[edge] = np.array([255, 245, 40], dtype=np.uint8)

  pil_im = Image.fromarray(im)
  draw = ImageDraw.Draw(pil_im)
  if bbox is not None and len(bbox) == 4 and (bbox[2] - bbox[0]) > 2:
    draw.rectangle([bbox[0], bbox[1], bbox[2], bbox[3]], outline=(255, 245, 40), width=3)

  if detections:
    for d in detections:
      cx, cy = float(d.get("cx", 0)), float(d.get("cy", 0))
      if cx > 1 and cy > 1:
        r = 6
        draw.ellipse([cx - r, cy - r, cx + r, cy + r], outline=(56, 189, 248), width=2)
        lbl = str(d.get("label", ""))
        draw.text((cx + 8, max(2, cy - 8)), lbl, fill=(226, 232, 240))

  return np.asarray(pil_im, dtype=np.uint8)


def _match_smolvla_task(raw_text: str) -> tuple[int, str] | None:
  """Maps Chinese/English user input to one of SmolVLA v4's 3 trained tasks."""
  s = raw_text.strip().lower()
  if s in ("0", "t0") or ("red" in s or "红" in s):
    return 0, sb.TASKS[0]
  if s in ("1", "t1") or ("green" in s or "绿" in s or "box" in s or "纸箱" in s):
    return 1, sb.TASKS[1]
  if s in ("2", "t2") or ("yellow" in s or "黄" in s or "gray" in s or "灰" in s):
    return 2, sb.TASKS[2]
  for idx, t in enumerate(sb.TASKS):
    if s == t.lower():
      return idx, t
  return None


class CockpitSimEngine:
  """Runs 20 Hz MuJoCo physics + 25~30 FPS offscreen 3D/DualCam rendering + RK3588 HIL."""

  def __init__(
      self,
      board_mgr: RK3588BoardManager,
      host: str = BOARD_IP,
      initial_mode: str = "dual_ik",
      initial_brain: str = "rule",
      initial_seed: int = 20001,
      auto_board_switch: bool = True,
  ) -> None:
    self.board_mgr = board_mgr
    self.host = host
    self.auto_board_switch = bool(auto_board_switch)

    self._cmd_q: queue.Queue[tuple[str, Any]] = queue.Queue()
    self._state_lock = threading.Lock()
    self._frame_lock = threading.Lock()
    self._cam_lock = threading.Lock()
    self._stop_event = threading.Event()
    self._thread: threading.Thread | None = None

    self._logs: collections.deque[dict[str, Any]] = collections.deque(maxlen=160)
    self._log_seq = 0
    # Sliding window of real RK3588 NPU execution events: (wall_ts, npu_busy_ms)
    self._npu_events: collections.deque[tuple[float, float]] = collections.deque(maxlen=128)

    # Interactive 3D camera state
    self._cam_cfg = {
        "lookat": list(CAMERA_PRESETS["default"]["lookat"]),
        "distance": float(CAMERA_PRESETS["default"]["distance"]),
        "elevation": float(CAMERA_PRESETS["default"]["elevation"]),
        "azimuth": float(CAMERA_PRESETS["default"]["azimuth"]),
    }

    # Latest encoded frames for WebSocket video broadcast
    self._latest_frames: dict[str, Any] = {
        "seq": 0,
        "fps": 0.0,
        "main_3d": "",
        "top_cam": "",
        "wrist_cam": "",
        "hud": {},
    }

    # Unified cockpit state snapshot
    self._state: dict[str, Any] = {
        "mode": initial_mode if initial_mode in MODE_META else "dual_ik",
        "brain": initial_brain if initial_brain in ("rule", "qwen3") else "rule",
        "mask_mode": "yoloe",
        "seed": int(initial_seed),
        "auto_board_switch": self.auto_board_switch,
        "connected": False,
        "busy_status": "IDLE",
        "active_command": "",
        "skill_queue": [],
        "active_skill_idx": -1,
        "qwen_last": None,
        "detections": [],
        "ee_pos": [0.0, 0.0, 0.0],
        "qpos": [0.0] * 6,
        "inference": {
            "rtt_ms": 0.0,
            "yoloe_ms": 0.0,
            "act_ms": 0.0,
            "ik_ms": 0.0,
            "rga_ms": 0.0,
            "vision_ms": 0.0,
            "prefix_ms": 0.0,
            "expert_ms": 0.0,
            "qwen_ms": 0.0,
            "qwen_tps": 0.0,
            "npu_duty_pct": 0.0,
            "underruns": 0,
            "total_reqs": 0,
            "mask_source": "-",
            "yoloe_conf": 0.0,
            "support_container": "-",
        },
        "smolvla_status": {
            "task_id": 0,
            "task_text": sb.TASKS[0],
            "step": 0,
            "max_steps": 200,
            "chunk_idx": 0,
            "success": False,
        },
    }

    # TCP sockets (managed strictly inside worker thread)
    self._sock_dual: socket.socket | None = None
    self._sock_smol: socket.socket | None = None
    self._qwen_client = Qwen3System2AClient(host=self.host, port=QWEN_PORT, timeout_s=18.0)

    # Visualization cache
    self._vis_mask_256: np.ndarray | None = None
    self._vis_bbox: list[float] | None = None
    self._vis_detections: list[dict[str, Any]] = []

  def add_log(self, msg: str, level: str = "info") -> None:
    ts = time.strftime("%H:%M:%S")
    with self._state_lock:
      self._log_seq += 1
      self._logs.append({"seq": self._log_seq, "ts": ts, "level": level, "msg": msg})
    print(f"[{ts}] {msg}", flush=True)

  def start(self) -> None:
    if self._thread is not None and self._thread.is_alive():
      return
    self._stop_event.clear()
    self._thread = threading.Thread(target=self._run_loop, daemon=True, name="mujoco-cockpit-sim")
    self._thread.start()

  def stop(self) -> None:
    self._stop_event.set()
    if self._thread is not None:
      self._thread.join(timeout=3.0)

  def enqueue(self, kind: str, payload: Any = None) -> None:
    self._cmd_q.put((kind, payload))

  def update_camera(self, action: str, dx: float = 0.0, dy: float = 0.0, preset: str | None = None) -> None:
    with self._cam_lock:
      if action == "preset" and preset in CAMERA_PRESETS:
        p = CAMERA_PRESETS[preset]
        self._cam_cfg["lookat"] = list(p["lookat"])
        self._cam_cfg["distance"] = float(p["distance"])
        self._cam_cfg["elevation"] = float(p["elevation"])
        self._cam_cfg["azimuth"] = float(p["azimuth"])
        return
      if action == "orbit":
        self._cam_cfg["azimuth"] = (self._cam_cfg["azimuth"] - dx * 0.35) % 360.0
        self._cam_cfg["elevation"] = max(-89.0, min(-4.0, self._cam_cfg["elevation"] - dy * 0.28))
      elif action == "zoom":
        scale = 1.0 + (dy * 0.0012)
        self._cam_cfg["distance"] = max(0.24, min(1.35, self._cam_cfg["distance"] * scale))
      elif action == "pan":
        az = math.radians(self._cam_cfg["azimuth"])
        dist = self._cam_cfg["distance"]
        step = dist * 0.0015
        # Screen-right & screen-up projected onto XY tabletop
        rx, ry = -math.sin(az), math.cos(az)
        fx, fy = math.cos(az), math.sin(az)
        self._cam_cfg["lookat"][0] = max(-0.2, min(0.5, self._cam_cfg["lookat"][0] - dx * step * rx + dy * step * fx))
        self._cam_cfg["lookat"][1] = max(-0.4, min(0.4, self._cam_cfg["lookat"][1] - dx * step * ry + dy * step * fy))

  def _record_npu_busy(self, busy_ms: float) -> None:
    if busy_ms > 0.0:
      self._npu_events.append((time.monotonic(), float(busy_ms)))

  def _compute_npu_duty_pct(self, window_s: float = 2.0) -> float:
    now = time.monotonic()
    cutoff = now - window_s
    while self._npu_events and self._npu_events[0][0] < cutoff:
      self._npu_events.popleft()
    total_ms = sum(ms for _, ms in self._npu_events)
    return round(min(100.0, 100.0 * total_ms / (window_s * 1000.0)), 1)

  def get_state_snapshot(self) -> dict[str, Any]:
    with self._state_lock:
      snap = dict(self._state)
      snap["inference"] = dict(self._state["inference"])
      snap["inference"]["npu_duty_pct"] = self._compute_npu_duty_pct()
      snap["smolvla_status"] = dict(self._state["smolvla_status"])
      snap["logs"] = list(self._logs)[-80:]
      snap["modes"] = MODE_META
      snap["smolvla_tasks"] = list(sb.TASKS)
      return snap

  def get_latest_frames(self) -> dict[str, Any]:
    with self._frame_lock:
      return dict(self._latest_frames)

  # ---------- Internal TCP helpers ----------
  def _close_sockets(self) -> None:
    for attr in ("_sock_dual", "_sock_smol"):
      s = getattr(self, attr)
      if s is not None:
        try:
          s.close()
        except OSError:
          pass
        setattr(self, attr, None)
    with self._state_lock:
      self._state["connected"] = False

  def _ensure_socket(self, mode: str) -> socket.socket:
    if mode == "smolvla":
      if self._sock_smol is not None:
        return self._sock_smol
      s = socket.create_connection((self.host, SMOLVLA_PORT), timeout=8.0)
      hp.configure_tcp_socket(s)
      s.settimeout(30.0)
      self._sock_smol = s
      with self._state_lock:
        self._state["connected"] = True
      self.add_log(f"[TCP] 已连接 RK3588 SmolVLA v4 ({self.host}:{SMOLVLA_PORT})", "ok")
      return s
    else:
      if self._sock_dual is not None:
        return self._sock_dual
      s = socket.create_connection((self.host, DUAL_VLA_PORT), timeout=8.0)
      hp.configure_tcp_socket(s)
      s.settimeout(15.0)
      self._sock_dual = s
      with self._state_lock:
        self._state["connected"] = True
      self.add_log(f"[TCP] 已连接 RK3588 DualSys ({self.host}:{DUAL_VLA_PORT})", "ok")
      return s

  def _scan_scene_yoloe(
      self,
      top_rgb: np.ndarray,
      wrist_rgb: np.ndarray,
      q_obs: np.ndarray,
  ) -> tuple[list[dict[str, Any]], float]:
    """Scans all 6 canonical objects via RK3588 Core 0 YOLOE (`skip_act=True`) for Qwen3 spatial context."""
    top_jpg = hp.encode_rgb_jpeg(top_rgb, 90)
    wrist_jpg = hp.encode_rgb_jpeg(wrist_rgb, 80)
    last_exc: Exception | None = None
    for attempt in range(2):
      try:
        sock = self._ensure_socket("dual_act")
        dets: list[dict[str, Any]] = []
        t0 = time.perf_counter()
        for idx, lbl in enumerate(ALL_6_LABELS):
          meta = {
              "step_id": idx,
              "step_in_skill": 0,
              "state": [float(v) for v in q_obs[:6]],
              "skill_op": "pick" if lbl in CANONICAL_CUBES else "place",
              "target_label": lbl,
              "reset_mask_tracker": (idx == 0),
              "return_mask": False,
              "skip_act": True,
              "scan_only": True,
          }
          hp.send_request(sock, meta, top_jpg, wrist_jpg)
          resp, _ = hp.recv_response(sock)
          self._record_npu_busy(float(resp.get("yoloe_ms", 0.0)))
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
      except Exception as exc:
        last_exc = exc
        self._close_sockets()
        if attempt == 0:
          self.add_log(f"[TCP] 检测到旧连接失效 ({exc})，自动重连 RK3588 DualSys...", "warn")
          time.sleep(0.2)
    assert last_exc is not None
    raise last_exc

  # ---------- Scene Loading ----------
  def _load_scene_for_mode(self, mode: str, seed: int) -> tuple[mujoco.MjModel, mujoco.MjData, list[int], list[int]]:
    if mode == "smolvla":
      spec = sb.build_scene_spec(seed=0)
      model = spec.compile()
      data = mujoco.MjData(model)
      sb.reset_scene(model, data, seed=seed, settle_steps=60)
    else:
      model = st.load_textured_model()
      data = mujoco.MjData(model)
      st.reset_disordered_scene(model, data, seed=seed)
    # Expand in-memory offscreen framebuffer for 780x500 3D viewport without touching locked XMLs
    model.vis.global_.offwidth = max(int(model.vis.global_.offwidth), 960)
    model.vis.global_.offheight = max(int(model.vis.global_.offheight), 600)
    j_qadr = [int(model.joint(n).qposadr[0]) for n in sb.ALL_JOINT_NAMES]
    act_ids = [int(model.actuator(n).id) for n in sb.ALL_JOINT_NAMES]
    return model, data, j_qadr, act_ids

  def _sync_skill_queue_ui(self, sm: SkillStateMachine, full_plan: list[SkillStep]) -> None:
    done_n = len(sm.completed_skills)
    items = []
    for idx, s in enumerate(full_plan):
      st_str = "pending"
      if idx < done_n:
        st_str = sm.completed_skills[idx].get("status", "done")
      elif idx == done_n and sm.active is not None:
        st_str = "active"
      items.append({"op": s.op, "target": s.target, "status": st_str})
    with self._state_lock:
      self._state["skill_queue"] = items
      self._state["active_skill_idx"] = done_n if sm.active is not None else -1

  @staticmethod
  def _plan_geo_ik_clear_fov_swing(q_curr: np.ndarray, retry_idx: int) -> np.ndarray:
    """Swings SO-101 arm cleanly out of `top_cam`'s line of sight (`q0 = ±0.82 rad`) for Geo-IK rescan.

    Unlike `plan_pick_retry_retract` (which returns to HOME `q0 ≈ ±0.06` to stay in ACT's
    training distribution and can leave a center cube occluded directly under the wrist),
    Geo-IK is invariant to initial base pan — swinging 47 deg away clears 100% of the center FOV.
    """
    q0 = np.asarray(q_curr, dtype=np.float64).copy()
    # Always swing to the opposite side from current q0 so consecutive retries scan both sides
    sign = -1.0 if q0[0] >= 0.0 else 1.0

    q_lift = q0.copy()
    q_lift[1] = min(q0[1], -1.25)
    q_lift[2] = min(max(q0[2], 0.65), 0.85)
    q_lift[3] = 1.38
    q_lift[5] = 0.78

    q_clear = sb.HOME_QPOS.copy()
    q_clear[0] = float(sign * 0.82)
    q_clear[1] = -1.35
    q_clear[2] = 0.70
    q_clear[3] = 1.38
    q_clear[5] = 0.78

    def _cos_seg(a: np.ndarray, b: np.ndarray, n: int) -> np.ndarray:
      u = np.linspace(0.0, 1.0, n, dtype=np.float64)
      w = 0.5 * (1.0 - np.cos(np.pi * u))
      return a[None, :] + w[:, None] * (b - a)[None, :]

    seg1 = _cos_seg(q0, q_lift, 10)
    seg2 = _cos_seg(q_lift, q_clear, 16)
    hold = np.repeat(q_clear[None, :], 4, axis=0)
    return np.concatenate([seg1, seg2[1:], hold], axis=0).astype(np.float32)

  # ---------- Main Simulation + Render Loop (Single OpenGL Thread) ----------
  def _run_loop(self) -> None:
    opt_vis = mujoco.MjvOption()
    opt_vis.geomgroup[:] = [1, 1, 1, 0, 0, 0]

    with self._state_lock:
      cur_mode = self._state["mode"]
      cur_brain = self._state["brain"]
      cur_seed = self._state["seed"]

    cur_xml_kind = "smolvla" if cur_mode == "smolvla" else "textured"
    model, data, j_qadr, act_ids = self._load_scene_for_mode(cur_mode, cur_seed)
    renderer_3d = mujoco.Renderer(model, height=500, width=780)
    renderer_cam = mujoco.Renderer(model, height=sb.CAMERA_HEIGHT, width=sb.CAMERA_WIDTH)
    mj_cam = mujoco.MjvCamera()
    mj_cam.type = mujoco.mjtCamera.mjCAMERA_FREE

    sm = SkillStateMachine(SkillTransitionConfig())
    full_plan: list[SkillStep] = []

    # DualSys execution state
    te_hist: list[tuple[int, np.ndarray]] = []
    buf_cursor = 999
    geo_traj: np.ndarray | None = None
    geo_cursor = 0
    geo_place_rescans = 0
    prev_skill_key: tuple[str, str] | None = None
    global_step = 0

    # SmolVLA execution state
    smol_active = False
    smol_task_id = 0
    smol_task_text = sb.TASKS[0]
    smol_action_buf: list[np.ndarray] = []
    smol_step = 0
    smol_chunk_idx = 0
    smol_success_streak = 0
    smol_home_traj: np.ndarray | None = None
    smol_home_cursor = 0
    smol_ep_id = 0

    q_hold = np.array([float(data.qpos[a]) for a in j_qadr], dtype=np.float32)

    def _clear_exec() -> None:
      nonlocal te_hist, buf_cursor, geo_traj, geo_cursor, geo_place_rescans, prev_skill_key
      nonlocal smol_active, smol_action_buf, smol_step, smol_chunk_idx, smol_success_streak
      nonlocal smol_home_traj, smol_home_cursor, full_plan
      sm.set_queue([])
      full_plan = []
      te_hist = []
      buf_cursor = 999
      geo_traj = None
      geo_cursor = 0
      geo_place_rescans = 0
      prev_skill_key = None
      smol_active = False
      smol_action_buf = []
      smol_step = 0
      smol_chunk_idx = 0
      smol_success_streak = 0
      smol_home_traj = None
      smol_home_cursor = 0
      self._vis_mask_256 = None
      self._vis_bbox = None
      with self._state_lock:
        self._state["skill_queue"] = []
        self._state["active_skill_idx"] = -1
        self._state["busy_status"] = "IDLE"

    self.add_log(
        f"[READY] 阶段 C 三模式整合中控台已启动 | 当前模式: {MODE_META[cur_mode]['title']} | Seed={cur_seed}",
        "ok",
    )

    frame_seq = 0
    last_fps_t = time.perf_counter()
    fps_frames = 0
    live_fps = 20.0

    try:
      while not self._stop_event.is_set():
        t_tick = time.perf_counter()

        # 1. Drain commands
        while True:
          try:
            kind, val = self._cmd_q.get_nowait()
          except queue.Empty:
            break

          if kind == "mode":
            new_mode = str(val)
            if new_mode not in MODE_META:
              continue
            _clear_exec()
            self._close_sockets()
            cur_mode = new_mode
            with self._state_lock:
              self._state["mode"] = cur_mode
              # Reset stale latency metrics from previous mode
              inf = self._state["inference"]
              inf["rtt_ms"] = 0.0
              inf["yoloe_ms"] = 0.0
              inf["act_ms"] = 0.0
              inf["ik_ms"] = 0.0
              inf["vision_ms"] = 0.0
              inf["prefix_ms"] = 0.0
              inf["expert_ms"] = 0.0
              # Use sensible default seed when crossing XML domains
              if cur_mode == "smolvla" and self._state["seed"] >= 20000:
                self._state["seed"] = 9000
              elif cur_mode != "smolvla" and self._state["seed"] < 10000:
                self._state["seed"] = 20001
              cur_seed = self._state["seed"]
              cur_brain = self._state["brain"]

            want_xml = "smolvla" if cur_mode == "smolvla" else "textured"
            if want_xml != cur_xml_kind:
              renderer_3d.close()
              renderer_cam.close()
              model, data, j_qadr, act_ids = self._load_scene_for_mode(cur_mode, cur_seed)
              renderer_3d = mujoco.Renderer(model, height=500, width=780)
              renderer_cam = mujoco.Renderer(model, height=sb.CAMERA_HEIGHT, width=sb.CAMERA_WIDTH)
              cur_xml_kind = want_xml
              q_hold = np.array([float(data.qpos[a]) for a in j_qadr], dtype=np.float32)
              self.add_log(f"[XML] 已自动切换 MuJoCo 场景为: {MODE_META[cur_mode]['xml_label']} (Seed={cur_seed})", "info")
            else:
              self.add_log(f"[MODE] 已切换至 {MODE_META[cur_mode]['title']}", "ok")

            if self.auto_board_switch:
              threading.Thread(
                  target=self.board_mgr.ensure_services_for_mode,
                  args=(cur_mode, cur_brain),
                  daemon=True,
              ).start()

          elif kind == "brain":
            new_brain = str(val)
            if new_brain not in ("rule", "qwen3"):
              continue
            cur_brain = new_brain
            with self._state_lock:
              self._state["brain"] = cur_brain
            self.add_log(
                f"[S2A] System 2A 大脑已切换为: {'Qwen3-0.6B (RK3588 4×A76 CPU)' if cur_brain == 'qwen3' else 'Rule 规则引擎 (<0.2ms)'}",
                "info",
            )
            if self.auto_board_switch and cur_mode != "smolvla":
              threading.Thread(
                  target=self.board_mgr.ensure_services_for_mode,
                  args=(cur_mode, cur_brain),
                  daemon=True,
              ).start()

          elif kind == "mask_mode":
            with self._state_lock:
              self._state["mask_mode"] = str(val)
            self.add_log(f"[S2B] 视觉提示源已切换为: {str(val).upper()}", "info")

          elif kind == "auto_board_switch":
            self.auto_board_switch = bool(val)
            with self._state_lock:
              self._state["auto_board_switch"] = self.auto_board_switch

          elif kind == "reset":
            _clear_exec()
            self._vis_detections = []
            if cur_mode == "smolvla":
              sb.reset_scene(model, data, seed=cur_seed, settle_steps=60)
            else:
              st.reset_disordered_scene(model, data, seed=cur_seed)
            q_hold = np.array([float(data.qpos[a]) for a in j_qadr], dtype=np.float32)
            self.add_log(f"[RESET] 场景已复位 (Seed={cur_seed})", "info")

          elif kind == "seed":
            cur_seed = int(val)
            _clear_exec()
            self._vis_detections = []
            with self._state_lock:
              self._state["seed"] = cur_seed
            if cur_mode == "smolvla":
              sb.reset_scene(model, data, seed=cur_seed, settle_steps=60)
            else:
              st.reset_disordered_scene(model, data, seed=cur_seed)
            q_hold = np.array([float(data.qpos[a]) for a in j_qadr], dtype=np.float32)
            self.add_log(f"[SEED] 已切换全新桌面布局 Seed={cur_seed}", "info")

          elif kind == "stop":
            _clear_exec()
            q_hold = np.array([float(data.qpos[a]) for a in j_qadr], dtype=np.float32)
            self.add_log("[STOP] 已急停并零抖动锁死当前关节姿态。", "warn")

          elif kind == "cmd":
            raw_txt = str(val).strip()
            if not raw_txt:
              continue
            with self._state_lock:
              self._state["active_command"] = raw_txt

            if cur_mode == "smolvla":
              low = raw_txt.lower()
              if low in ("stop", "急停", "停"):
                _clear_exec()
                q_hold = np.array([float(data.qpos[a]) for a in j_qadr], dtype=np.float32)
                self.add_log("[STOP] SmolVLA 已急停。", "warn")
              elif low in ("home", "go home", "回home", "归位", "回家"):
                _clear_exec()
                q_obs = np.array([float(data.qpos[a]) for a in j_qadr], dtype=np.float32)
                ee_z = float(pa.get_ee_pos(model, data)[2])
                smol_home_traj = plan_safe_home_trajectory(q_obs, ee_z)
                smol_home_cursor = 0
                with self._state_lock:
                  self._state["busy_status"] = "HOME"
                self.add_log("[HOME] 正在执行确定性安全归位...", "info")
              else:
                matched = _match_smolvla_task(raw_txt)
                if matched is None:
                  self.add_log(
                      "[ERR] SmolVLA 仅支持 3 条原生配对任务（红块→蓝托盘 / 绿块→纸箱顶 / 黄块→灰托盘），请点击左侧任务预设或输入对应颜色。",
                      "err",
                  )
                else:
                  _clear_exec()
                  smol_task_id, smol_task_text = matched
                  smol_active = True
                  smol_ep_id += 1
                  with self._state_lock:
                    self._state["busy_status"] = f"SMOLVLA T{smol_task_id}"
                    self._state["smolvla_status"] = {
                        "task_id": smol_task_id,
                        "task_text": smol_task_text,
                        "step": 0,
                        "max_steps": 200,
                        "chunk_idx": 0,
                        "success": False,
                    }
                  self.add_log(f"[SMOLVLA] 开始执行 T{smol_task_id}: \"{smol_task_text}\"", "ok")
            else:
              # DualSys (`dual_act` or `dual_ik`)
              try:
                if cur_brain == "qwen3":
                  with self._state_lock:
                    self._state["busy_status"] = "QWEN3 PARSING"
                  renderer_cam.update_scene(data, camera="top_cam", scene_option=opt_vis)
                  top_rgb = renderer_cam.render().copy()
                  renderer_cam.update_scene(data, camera="wrist_cam", scene_option=opt_vis)
                  wrist_rgb = renderer_cam.render().copy()
                  q_obs = np.array([float(data.qpos[a]) for a in j_qadr], dtype=np.float32)

                  dets, scan_ms = self._scan_scene_yoloe(top_rgb, wrist_rgb, q_obs)
                  self._vis_detections = dets
                  with self._state_lock:
                    self._state["detections"] = dets
                  self.add_log(f"[S2B→S2A] YOLOE 扫描全桌 {len(dets)} 个物体 ({scan_ms:.0f} ms)，送入 Qwen3-0.6B...", "info")

                  steps, qmeta = self._qwen_client.parse(raw_txt, dets)
                  with self._state_lock:
                    self._state["qwen_last"] = qmeta
                    self._state["inference"]["qwen_ms"] = qmeta["rtt_ms"]
                    self._state["inference"]["qwen_tps"] = qmeta["predicted_per_second"]
                  q_str = " → ".join(f"{s.op}({s.target})" if s.target else s.op for s in steps)
                  self.add_log(
                      f"[QWEN3] {qmeta['rtt_ms']:.0f}ms ({qmeta['predicted_per_second']:.1f} tok/s) => {q_str}",
                      "ok",
                  )
                else:
                  t_r0 = time.perf_counter()
                  steps = parse_instruction(raw_txt)
                  r_ms = (time.perf_counter() - t_r0) * 1000.0
                  q_str = " → ".join(f"{s.op}({s.target})" if s.target else s.op for s in steps)
                  self.add_log(f"[RULE] {r_ms:.2f}ms => {q_str}", "ok")

                _clear_exec()
                parsed = sm.set_queue(steps)
                full_plan = list(parsed)
                self._sync_skill_queue_ui(sm, full_plan)
              except Exception as exc:
                self._close_sockets()
                self.add_log(f"[S2A ERR] 指令解析失败（请检查板端服务是否已拉起）: {exc}", "err")
                with self._state_lock:
                  self._state["busy_status"] = "IDLE"

        # 2. Step Physics & Active Policy
        if cur_mode == "smolvla":
          if smol_home_traj is not None:
            q_cmd = smol_home_traj[min(smol_home_cursor, len(smol_home_traj) - 1)].copy()
            smol_home_cursor += 1
            for k, aid in enumerate(act_ids):
              data.ctrl[aid] = float(q_cmd[k])
            for _ in range(sb.PHYSICS_SUBSTEPS):
              mujoco.mj_step(model, data)
            q_hold = q_cmd.copy()
            if smol_home_cursor >= len(smol_home_traj):
              smol_home_traj = None
              with self._state_lock:
                self._state["busy_status"] = "IDLE"
              self.add_log("[HOME] 确定性归位完成。", "ok")
          elif smol_active:
            try:
              if not smol_action_buf:
                sock = self._ensure_socket("smolvla")
                renderer_cam.update_scene(data, camera="top_cam", scene_option=opt_vis)
                top_rgb = renderer_cam.render().copy()
                renderer_cam.update_scene(data, camera="wrist_cam", scene_option=opt_vis)
                wrist_rgb = renderer_cam.render().copy()
                q_obs = np.array([float(data.qpos[a]) for a in j_qadr], dtype=np.float32)
                meta = {
                    "obs_step_id": int(smol_step),
                    "episode_id": int(smol_ep_id),
                    "task_id": int(smol_task_id),
                    "task": smol_task_text,
                    "qpos": [float(x) for x in q_obs],
                    "num_steps": 5,
                    "noise_seed": int(cur_seed * 1009 + smol_task_id * 131 + smol_chunk_idx),
                }
                t0 = time.perf_counter()
                hp.send_request(sock, meta, hp.encode_rgb_jpeg(top_rgb, 92), hp.encode_rgb_jpeg(wrist_rgb, 92))
                resp, chunk = hp.recv_response(sock)
                rtt_ms = (time.perf_counter() - t0) * 1000.0
                take = min(50, int(chunk.shape[0]))
                smol_action_buf = [chunk[i].astype(np.float64) for i in range(take)]
                smol_chunk_idx += 1
                with self._state_lock:
                  inf = self._state["inference"]
                  inf["rtt_ms"] = round(rtt_ms, 1)
                  inf["vision_ms"] = round(float(resp.get("vision_ms", 0.0)), 1)
                  inf["prefix_ms"] = round(float(resp.get("prefix_ms", 0.0)), 1)
                  inf["expert_ms"] = round(float(resp.get("expert_ms", 0.0)), 1)
                  inf["total_reqs"] += 1
                  if rtt_ms > 2500.0:
                    inf["underruns"] += 1
                self._record_npu_busy(
                    float(resp.get("vision_ms", 0.0))
                    + float(resp.get("prefix_ms", 0.0))
                    + float(resp.get("expert_ms", 0.0))
                )
                self.add_log(
                    f"[SMOLVLA] Chunk #{smol_chunk_idx}: RTT={rtt_ms:.0f}ms "
                    f"(Vis={resp.get('vision_ms',0):.0f} / Pref={resp.get('prefix_ms',0):.0f} / Exp={resp.get('expert_ms',0):.0f}ms)",
                    "info",
                )

              act_vec = smol_action_buf.pop(0)
              for k, aid in enumerate(act_ids):
                data.ctrl[aid] = float(act_vec[k])
              for _ in range(sb.PHYSICS_SUBSTEPS):
                mujoco.mj_step(model, data)
              q_hold = act_vec.astype(np.float32).copy()
              smol_step += 1

              if sb.check_task_success(model, data, smol_task_text):
                smol_success_streak += 1
              else:
                smol_success_streak = 0

              with self._state_lock:
                self._state["smolvla_status"].update({
                    "step": smol_step,
                    "chunk_idx": smol_chunk_idx,
                    "success": smol_success_streak >= 6,
                })

              if smol_success_streak >= 6:
                smol_active = False
                with self._state_lock:
                  self._state["busy_status"] = "SUCCESS"
                self.add_log(f"[SMOLVLA DONE] T{smol_task_id} 任务成功！(步数={smol_step})", "ok")
              elif smol_step >= 200:
                smol_active = False
                with self._state_lock:
                  self._state["busy_status"] = "TIMEOUT"
                self.add_log(f"[SMOLVLA] 达到 200 步上限，任务结束。", "warn")
            except Exception as exc:
              self._close_sockets()
              smol_active = False
              with self._state_lock:
                self._state["busy_status"] = "ERROR"
              self.add_log(f"[SMOLVLA ERR] 连接或推理异常（请点击“拉起板端服务”）: {exc}", "err")
          else:
            for k, aid in enumerate(act_ids):
              data.ctrl[aid] = float(q_hold[k])
            for _ in range(sb.PHYSICS_SUBSTEPS):
              mujoco.mj_step(model, data)

        else:
          # DualSys (`dual_act` or `dual_ik`)
          if sm.is_idle or sm.is_stopped:
            if sm.is_stopped:
              q_hold = np.array([float(data.qpos[a]) for a in j_qadr], dtype=np.float32)
              sm.set_queue([])
              with self._state_lock:
                self._state["busy_status"] = "STOPPED"
              self.add_log("[STOP] 已急停并零抖动保持姿态。", "warn")
            for k, aid in enumerate(act_ids):
              data.ctrl[aid] = float(q_hold[k])
            for _ in range(sb.PHYSICS_SUBSTEPS):
              mujoco.mj_step(model, data)
          else:
            act = sm.active
            assert act is not None
            q_obs = np.array([float(data.qpos[a]) for a in j_qadr], dtype=np.float32)
            ee_z = float(pa.get_ee_pos(model, data)[2])

            if act.op == "home":
              with self._state_lock:
                self._state["busy_status"] = "HOME"
              q_cmd, done_home = sm.step_home(q_obs, ee_z)
              for k, aid in enumerate(act_ids):
                data.ctrl[aid] = float(q_cmd[k])
              for _ in range(sb.PHYSICS_SUBSTEPS):
                mujoco.mj_step(model, data)
              q_hold = q_cmd.copy()
              if done_home:
                self._sync_skill_queue_ui(sm, full_plan)
                self.add_log("[HOME] 确定性安全归位完成！", "ok")
                if sm.is_idle:
                  with self._state_lock:
                    self._state["busy_status"] = "IDLE"
            elif sm.in_pick_retry:
              with self._state_lock:
                self._state["busy_status"] = f"RETRY({act.target})"
              q_cmd, retract_done = sm.step_pick_retry()
              for k, aid in enumerate(act_ids):
                data.ctrl[aid] = float(q_cmd[k])
              for _ in range(sb.PHYSICS_SUBSTEPS):
                mujoco.mj_step(model, data)
              q_hold = q_cmd.copy()
              if retract_done:
                te_hist = []
                buf_cursor = 999
                geo_traj = None
                geo_cursor = 0
                prev_skill_key = None
                self.add_log(f"[RETRY] 抬升清视野完成，重新切入 {act.op.upper()}({act.target})...", "info")
            else:
              cur_key = (act.op, act.target)
              changed = (cur_key != prev_skill_key)
              if changed:
                te_hist = []
                buf_cursor = 999
                geo_traj = None
                geo_cursor = 0
                prev_skill_key = cur_key
                with self._state_lock:
                  self._state["busy_status"] = f"{act.op.upper()}({act.target})"
                self.add_log(f"[SKILL] 执行 {act.op.upper()}({act.target}) [{MODE_META[cur_mode]['title']}]", "info")

              try:
                with self._state_lock:
                  mask_mode = self._state["mask_mode"]
                eff_mode = "yoloe" if (mask_mode == "gt" and act.target == "table") else mask_mode

                if cur_mode == "dual_ik":
                  if geo_traj is None:
                    sock = self._ensure_socket("dual_ik")
                    renderer_cam.update_scene(data, camera="top_cam", scene_option=opt_vis)
                    top_rgb = renderer_cam.render().copy()
                    renderer_cam.update_scene(data, camera="wrist_cam", scene_option=opt_vis)
                    wrist_rgb = renderer_cam.render().copy()
                    gt_mask_256 = None
                    if eff_mode == "gt":
                      gt_masks = st.render_gt_masks(model, data, renderer_cam, camera="top_cam")
                      gt_mask_256 = _resize_mask_nearest(gt_masks[LABEL_TO_BODY[act.target]], 256)

                    meta: dict[str, Any] = {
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

                    t0 = time.perf_counter()
                    hp.send_request(sock, meta, hp.encode_rgb_jpeg(top_rgb, 90), hp.encode_rgb_jpeg(wrist_rgb, 90))
                    resp, board_actions = hp.recv_response(sock)
                    rtt_ms = (time.perf_counter() - t0) * 1000.0
                    ik_ms = float(resp.get("ik_ms", 0.0))

                    vis_mask = gt_mask_256
                    if eff_mode == "yoloe" and resp.get("pred_mask_b64"):
                      vis_mask = _unpack_mask_b64(resp["pred_mask_b64"], size=256)
                    self._vis_mask_256 = vis_mask
                    self._vis_bbox = resp.get("yoloe_bbox")

                    with self._state_lock:
                      inf = self._state["inference"]
                      inf["rtt_ms"] = round(rtt_ms, 1)
                      inf["yoloe_ms"] = round(float(resp.get("yoloe_ms", 0.0)), 1)
                      inf["act_ms"] = 0.0
                      inf["ik_ms"] = round(ik_ms, 2)
                      inf["rga_ms"] = round(float(resp.get("rga_prep_ms", 0.0)), 1)
                      inf["mask_source"] = str(resp.get("mask_source", "-"))
                      inf["yoloe_conf"] = round(float(resp.get("yoloe_conf", 0.0)), 2)
                      inf["support_container"] = str(resp.get("support_container", "table"))
                      inf["total_reqs"] += 1
                    self._record_npu_busy(float(resp.get("yoloe_ms", 0.0)))

                    mask_px = int(resp.get("mask_px", 0))
                    board_ik_ok = bool(resp.get("geo_ik_ok", False)) and board_actions.shape[0] > 1
                    if mask_px == 0 or not board_ik_ok:
                      if act.op == "pick" and sm.pick_retries_used < sm.cfg.max_pick_retries:
                        sm.retry_traj = self._plan_geo_ik_clear_fov_swing(q_obs, retry_idx=sm.pick_retries_used)
                        sm.retry_cursor = 0
                        sm.pick_retries_used += 1
                        sm.total_pick_retries += 1
                        reason = "目标被机械臂遮挡" if mask_px == 0 else "板端 IK 局部不可达"
                        self.add_log(f"[GEO-IK] {reason}，大角度侧摆清视野重扫 ({act.target})...", "warn")
                        continue
                      if act.op == "place" and geo_place_rescans < 2:
                        sm.retry_traj = plan_place_occlusion_lift(q_obs, n_steps=12)
                        sm.retry_cursor = 0
                        geo_place_rescans += 1
                        reason = "容器被遮挡" if mask_px == 0 else "板端 IK 局部不可达"
                        self.add_log(f"[GEO-IK] {reason}，保持闭合抬升重扫 ({act.target})...", "warn")
                        continue
                      q_cmd = q_obs.copy()
                    else:
                      geo_traj = board_actions.copy()
                      geo_cursor = 0
                      supp = str(resp.get("support_container", "table"))
                      tx = float(resp.get("geo_tx", 0.0))
                      ty = float(resp.get("geo_ty", 0.0))
                      pz = float(resp.get("geo_plane_z", 0.0))
                      self.add_log(
                          f"[GEO-IK] 目标=({tx:.3f},{ty:.3f},z={pz:.3f}) "
                          f"supp={supp} N={len(geo_traj)} | Y={resp.get('yoloe_ms',0):.1f}ms IK={ik_ms:.2f}ms RTT={rtt_ms:.1f}ms",
                          "ok",
                      )

                  q_cmd = geo_traj[min(geo_cursor, len(geo_traj) - 1)].copy() if geo_traj is not None else q_obs.copy()
                  geo_cursor += 1
                  global_step += 1

                else:
                  # DualSys · VP-ACT
                  if buf_cursor >= 4 or not te_hist:
                    sock = self._ensure_socket("dual_act")
                    renderer_cam.update_scene(data, camera="top_cam", scene_option=opt_vis)
                    top_rgb = renderer_cam.render().copy()
                    renderer_cam.update_scene(data, camera="wrist_cam", scene_option=opt_vis)
                    wrist_rgb = renderer_cam.render().copy()
                    gt_mask_256 = None
                    if eff_mode == "gt":
                      gt_masks = st.render_gt_masks(model, data, renderer_cam, camera="top_cam")
                      gt_mask_256 = _resize_mask_nearest(gt_masks[LABEL_TO_BODY[act.target]], 256)

                    meta = {
                        "step_id": global_step,
                        "state": [float(v) for v in q_obs],
                        "skill_op": act.op,
                        "target_label": act.target,
                        "step_in_skill": sm.step_in_skill,
                        "mask_mode": eff_mode,
                        "reset_mask_tracker": bool(changed),
                        "return_mask": True,
                        "skip_act": False,
                    }
                    if eff_mode == "gt" and gt_mask_256 is not None:
                      meta["gt_mask_b64"] = _pack_mask_b64(gt_mask_256)

                    t0 = time.perf_counter()
                    hp.send_request(sock, meta, hp.encode_rgb_jpeg(top_rgb, 90), hp.encode_rgb_jpeg(wrist_rgb, 90))
                    resp, chunk = hp.recv_response(sock)
                    rtt_ms = (time.perf_counter() - t0) * 1000.0

                    te_hist.append((sm.step_in_skill, chunk.copy()))
                    te_hist = [(s0, ch) for (s0, ch) in te_hist if (sm.step_in_skill - s0) < len(ch)]
                    buf_cursor = 0

                    vis_mask = gt_mask_256
                    if eff_mode == "yoloe" and resp.get("pred_mask_b64"):
                      vis_mask = _unpack_mask_b64(resp["pred_mask_b64"], size=256)
                    self._vis_mask_256 = vis_mask
                    self._vis_bbox = resp.get("yoloe_bbox")

                    with self._state_lock:
                      inf = self._state["inference"]
                      inf["rtt_ms"] = round(rtt_ms, 1)
                      inf["yoloe_ms"] = round(float(resp.get("yoloe_ms", 0.0)), 1)
                      inf["act_ms"] = round(float(resp.get("act_ms", 0.0)), 1)
                      inf["ik_ms"] = 0.0
                      inf["rga_ms"] = round(float(resp.get("rga_prep_ms", 0.0)), 1)
                      inf["mask_source"] = str(resp.get("mask_source", "-"))
                      inf["yoloe_conf"] = round(float(resp.get("yoloe_conf", 0.0)), 2)
                      inf["support_container"] = str(resp.get("support_container", "table"))
                      inf["total_reqs"] += 1
                      if rtt_ms > 200.0:
                        inf["underruns"] += 1
                    self._record_npu_busy(float(resp.get("yoloe_ms", 0.0)) + float(resp.get("act_ms", 0.0)))

                  preds, ws = [], []
                  for idx_h, (s0, ch) in enumerate(te_hist):
                    off = sm.step_in_skill - s0
                    if 0 <= off < len(ch):
                      preds.append(ch[off])
                      ws.append(np.exp(-0.01 * float(idx_h)))
                  w_arr = np.asarray(ws, dtype=np.float32)
                  w_arr /= float(w_arr.sum())
                  q_cmd = np.sum(np.stack(preds, axis=0) * w_arr[:, None], axis=0).astype(np.float32)
                  if act.op == "pick" and float(q_obs[5]) > 0.55:
                    q_cmd[5] = max(float(q_cmd[5]), float(preds[-1][5]))
                  buf_cursor += 1
                  global_step += 1

                for k, aid in enumerate(act_ids):
                  data.ctrl[aid] = float(q_cmd[k])
                for _ in range(sb.PHYSICS_SUBSTEPS):
                  mujoco.mj_step(model, data)
                q_after = np.array([float(data.qpos[a]) for a in j_qadr], dtype=np.float32)
                ee_z_after = float(pa.get_ee_pos(model, data)[2])
                q_hold = q_after.copy()

                status = sm.update_policy_skill(float(q_after[5]), ee_z_after, q_curr=q_after)
                if (
                    cur_mode == "dual_ik"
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
                  self.add_log(f"[RETRY] 抓取停滞，本体安全抬升重试 ({act.target})...", "warn")
                elif status == "transitioned":
                  te_hist = []
                  buf_cursor = 999
                  geo_traj = None
                  geo_cursor = 0
                  geo_place_rescans = 0
                  self._sync_skill_queue_ui(sm, full_plan)
                  self.add_log(f"[DONE] {act.op.upper()}({act.target}) 完成，无缝衔接下一技能！", "ok")
                elif status == "completed":
                  te_hist = []
                  buf_cursor = 999
                  geo_traj = None
                  geo_cursor = 0
                  geo_place_rescans = 0
                  self._sync_skill_queue_ui(sm, full_plan)
                  with self._state_lock:
                    self._state["busy_status"] = "ALL DONE"
                  self.add_log("[ALL DONE] 全部技能队列执行完毕！(悬停安全区，可直接下发下一条指令)", "ok")
                elif status == "timeout":
                  te_hist = []
                  buf_cursor = 999
                  geo_traj = None
                  geo_cursor = 0
                  geo_place_rescans = 0
                  self._sync_skill_queue_ui(sm, full_plan)
                  with self._state_lock:
                    self._state["busy_status"] = "TIMEOUT"
                  self.add_log(f"[TIMEOUT] {sm.failed_reason}", "err")

              except Exception as exc:
                is_ik_err = "geo_ik" in str(exc).lower()
                if not is_ik_err:
                  self._close_sockets()
                _clear_exec()
                with self._state_lock:
                  self._state["busy_status"] = "ERROR"
                if is_ik_err:
                  self.add_log(f"[GEO-IK ERR] 局部逆解不可达: {exc}", "err")
                else:
                  self.add_log(f"[RK3588 ERR] 板端连接或推理异常（请确认板端服务已启动）: {exc}", "err")

        # 3. Render 3D Main Viewport + Dual Cameras
        ee_pos = pa.get_ee_pos(model, data)
        q_now = [round(float(data.qpos[a]), 3) for a in j_qadr]
        with self._state_lock:
          self._state["ee_pos"] = [round(float(ee_pos[0]), 3), round(float(ee_pos[1]), 3), round(float(ee_pos[2]), 3)]
          self._state["qpos"] = q_now

        with self._cam_lock:
          mj_cam.lookat[:] = self._cam_cfg["lookat"]
          mj_cam.distance = self._cam_cfg["distance"]
          mj_cam.elevation = self._cam_cfg["elevation"]
          mj_cam.azimuth = self._cam_cfg["azimuth"]

        renderer_3d.update_scene(data, camera=mj_cam, scene_option=opt_vis)
        rgb_3d = renderer_3d.render()

        # Render dual cameras every 2nd tick (~10-15 Hz) to keep 3D viewport buttery smooth
        if frame_seq % 2 == 0:
          renderer_cam.update_scene(data, camera="top_cam", scene_option=opt_vis)
          top_rgb = renderer_cam.render()
          if cur_mode != "smolvla":
            top_disp = _overlay_top_cam(top_rgb, self._vis_mask_256, self._vis_bbox, self._vis_detections)
          else:
            top_disp = top_rgb
          top_b64 = _encode_jpeg_b64(top_disp, quality=76, max_size=(320, 320))

          renderer_cam.update_scene(data, camera="wrist_cam", scene_option=opt_vis)
          wrist_rgb = renderer_cam.render()
          wrist_b64 = _encode_jpeg_b64(wrist_rgb, quality=74, max_size=(320, 320))
        else:
          with self._frame_lock:
            top_b64 = self._latest_frames["top_cam"]
            wrist_b64 = self._latest_frames["wrist_cam"]

        main_b64 = _encode_jpeg_b64(rgb_3d, quality=80)
        frame_seq += 1
        fps_frames += 1
        now_t = time.perf_counter()
        if now_t - last_fps_t >= 1.0:
          live_fps = round(fps_frames / (now_t - last_fps_t), 1)
          fps_frames = 0
          last_fps_t = now_t

        with self._frame_lock:
          self._latest_frames = {
              "seq": frame_seq,
              "fps": live_fps,
              "main_3d": main_b64,
              "top_cam": top_b64,
              "wrist_cam": wrist_b64,
              "hud": {
                  "ee": [round(float(ee_pos[0]), 3), round(float(ee_pos[1]), 3), round(float(ee_pos[2]), 3)],
                  "grip": q_now[5],
                  "qpos": q_now,
              },
          }

        # Pace at ~20-25 Hz
        elapsed = time.perf_counter() - t_tick
        rem = sb.CONTROL_DT_S - elapsed
        if rem > 0.001:
          time.sleep(rem)
    finally:
      self._close_sockets()
      renderer_3d.close()
      renderer_cam.close()
