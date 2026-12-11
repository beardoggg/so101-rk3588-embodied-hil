"""Milestone 3 PC Closed-Loop Evaluation for DualVLA-Edge (GT Mask Baseline & Real YOLOE-11s-seg SAVPE).

Connects Windows MuJoCo (`so101_dual_vla_textured.xml`, 20 Hz) over `VLA1`/`VLA2` TCP to
WSL RTX 4070 `pc_policy_server.py` and evaluates all 4 DualVLA-Edge boundaries:
  1. Suite 1: All 9 object x container free combinations on unseen disordered layouts (18 episodes).
  2. Suite 2: 3-cube continuous chaining WITHOUT returning Home (4 episodes x 3 cubes = 12 tasks).
  3. Suite 3: Deterministic `stop` (mid-descent zero-jitter hold) & `go home` (safe lift + return).
  4. Optional audit MP4 recording with live Mask contour overlay (`top_cam` + `wrist_cam` + HUD).
"""

from __future__ import annotations

import argparse
import base64
import json
import pathlib
import shutil
import socket
import subprocess
import sys
import time
import zlib
from typing import Any

import mujoco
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
    HOME_QPOS,
    LABEL_TO_BODY,
    SkillStateMachine,
    SkillTransitionConfig,
    plan_pick_retry_retract,
    plan_place_occlusion_lift,
)


def pack_mask_b64(mask_bool: np.ndarray) -> str:
  packed = np.packbits(mask_bool.astype(np.uint8).reshape(-1))
  comp = zlib.compress(packed.tobytes(), level=1)
  return base64.b64encode(comp).decode("ascii")


def unpack_mask_b64(b64_str: str, size: int = 256) -> np.ndarray:
  raw = zlib.decompress(base64.b64decode(b64_str.encode("ascii")))
  arr = np.frombuffer(raw, dtype=np.uint8)
  return np.unpackbits(arr)[: size * size].reshape(size, size).astype(bool)


def resize_mask_nearest(mask_bool: np.ndarray, size: int) -> np.ndarray:
  if mask_bool.shape[0] == size and mask_bool.shape[1] == size:
    return mask_bool
  im = Image.fromarray((mask_bool.astype(np.uint8) * 255), mode="L").resize(
      (size, size), resample=Image.Resampling.NEAREST
  )
  return np.asarray(im) > 127


def check_cube_in_container(
    data: mujoco.MjData,
    cube_body: str,
    cont_body: str,
) -> tuple[bool, dict[str, float]]:
  cube_pos = data.body(cube_body).xpos
  cube_vel = float(np.linalg.norm(data.joint(f"{cube_body}_freejoint").qvel[:3]))
  cz = float(cube_pos[2])

  if cont_body == "table_spot":
    # Compute true geometric center Z (invariant to 90-deg cube roll on touchdown)
    cmat = data.body(cube_body).xmat.reshape(3, 3)
    center_z = float((cube_pos + cmat @ np.array([0.0, 0.0, sb.CUBE_HALF_SIZE]))[2])
    min_cont_clear = min(
        float(np.hypot(cube_pos[0] - data.body(c).xpos[0], cube_pos[1] - data.body(c).xpos[1]))
        - st.CONTAINER_FOOTPRINT_R[c]
        for c in st.CONTAINER_NAMES
    )
    ok = bool(cube_vel <= 0.08 and 0.014 <= center_z <= 0.025 and min_cont_clear >= 0.005)
    return ok, {"min_cont_clear": round(min_cont_clear, 4), "center_z": round(center_z, 4), "vel": round(cube_vel, 4)}

  tpos = data.body(cont_body).xpos
  dx = float(cube_pos[0] - tpos[0])
  dy = float(cube_pos[1] - tpos[1])
  r_xy = float(np.hypot(dx, dy))

  if cont_body == "cardboard_box":
    ok = bool(
        cube_vel <= 0.08
        and abs(dx) <= sb.BOX_HALF_XY + 0.002
        and abs(dy) <= sb.BOX_HALF_XY + 0.002
        and abs(cz - sb.BOX_HEIGHT) <= 0.012
    )
  else:
    ok = bool(
        cube_vel <= 0.08
        and r_xy <= 0.052
        and 0.001 <= cz <= 0.032
    )
  return ok, {"dx": round(dx, 4), "dy": round(dy, 4), "r_xy": round(r_xy, 4), "cz": round(cz, 4), "vel": round(cube_vel, 4)}


def render_overlay_frame(
    top_rgb: np.ndarray,
    wrist_rgb: np.ndarray,
    mask_256: np.ndarray | None,
    hud_lines: list[str],
    bbox: list[float] | None = None,
) -> np.ndarray:
  """Composes 1024x560 side-by-side frame (top_cam + mask tint/contour | wrist_cam + HUD bar)."""
  top = top_rgb.copy()
  if mask_256 is not None and int(mask_256.sum()) > 0:
    m512 = resize_mask_nearest(mask_256, 512)
    # Bright cyan tint + crisp yellow-green contour
    tint = np.array([30, 235, 255], dtype=np.float32)
    top[m512] = np.clip(0.62 * top[m512].astype(np.float32) + 0.38 * tint, 0, 255).astype(np.uint8)
    # 2px contour via shifted XOR
    edge = m512 & ~(
        np.roll(m512, 2, axis=0)
        & np.roll(m512, -2, axis=0)
        & np.roll(m512, 2, axis=1)
        & np.roll(m512, -2, axis=1)
    )
    top[edge] = np.array([255, 245, 40], dtype=np.uint8)

  top_im = Image.fromarray(top)
  if bbox is not None and len(bbox) == 4 and (bbox[2] - bbox[0]) > 2:
    draw_t = ImageDraw.Draw(top_im)
    draw_t.rectangle([bbox[0], bbox[1], bbox[2], bbox[3]], outline=(255, 245, 40), width=2)

  canvas = Image.new("RGB", (1024, 564), (18, 20, 24))
  canvas.paste(top_im, (0, 52))
  canvas.paste(Image.fromarray(wrist_rgb), (512, 52))
  draw = ImageDraw.Draw(canvas)
  y = 6
  for line in hud_lines[:3]:
    draw.text((10, y), line, fill=(242, 246, 250))
    y += 15
  return np.asarray(canvas, dtype=np.uint8)


class FfmpegWriter:
  def __init__(self, out_mp4: pathlib.Path, width: int = 1024, height: int = 564, fps: int = 20) -> None:
    ffmpeg = shutil.which("ffmpeg")
    if not ffmpeg:
      raise RuntimeError("ffmpeg not found in PATH")
    out_mp4.parent.mkdir(parents=True, exist_ok=True)
    cmd = [
        ffmpeg, "-y", "-v", "error",
        "-f", "rawvideo", "-pix_fmt", "rgb24",
        "-s", f"{width}x{height}", "-r", str(fps),
        "-i", "-",
        "-c:v", "libx264", "-pix_fmt", "yuv420p", "-crf", "22", "-preset", "fast",
        str(out_mp4),
    ]
    self.proc = subprocess.Popen(cmd, stdin=subprocess.PIPE, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)

  def write(self, frame_rgb: np.ndarray) -> None:
    assert self.proc.stdin is not None
    self.proc.stdin.write(np.ascontiguousarray(frame_rgb).tobytes())

  def close(self) -> None:
    if self.proc.stdin is not None:
      self.proc.stdin.close()
    self.proc.wait(timeout=30)


class DualVlaClosedLoopRunner:
  def __init__(
      self,
      host: str,
      port: int,
      *,
      mask_mode: str = "gt",
      controller: str = "act",
      exec_steps: int = 8,
      blend_steps: int = 2,
      temporal_ensemble: float = 0.0,
      max_pick_retries: int = 1,
      jpeg_quality: int = 90,
  ) -> None:
    self.mask_mode = mask_mode
    self.controller = str(controller)
    self.exec_steps = int(exec_steps)
    self.blend_steps = int(blend_steps)
    self.temporal_ensemble = float(temporal_ensemble)
    self.max_pick_retries = int(max_pick_retries)
    self.jpeg_quality = int(jpeg_quality)

    self.model = st.load_textured_model()
    self.data = mujoco.MjData(self.model)
    self.renderer = mujoco.Renderer(self.model, height=sb.CAMERA_HEIGHT, width=sb.CAMERA_WIDTH)
    self.opt_vis = mujoco.MjvOption()
    self.opt_vis.geomgroup[:] = [1, 1, 1, 0, 0, 0]
    self.j_qadr = [int(self.model.joint(n).qposadr[0]) for n in sb.ALL_JOINT_NAMES]
    self.act_ids = [int(self.model.actuator(n).id) for n in sb.ALL_JOINT_NAMES]

    self.sock = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
    hp.configure_tcp_socket(self.sock)
    last_err: Exception | None = None
    for _ in range(30):
      try:
        self.sock.connect((host, port))
        last_err = None
        break
      except OSError as exc:
        last_err = exc
        time.sleep(0.5)
    if last_err is not None:
      raise last_err
    self._global_step = 0

  def close(self) -> None:
    try:
      self.sock.close()
    except Exception:
      pass
    self.renderer.close()

  def _get_qpos(self) -> np.ndarray:
    return np.array([float(self.data.qpos[a]) for a in self.j_qadr], dtype=np.float32)

  def _render_cams(self) -> tuple[np.ndarray, np.ndarray]:
    self.renderer.update_scene(self.data, camera="top_cam", scene_option=self.opt_vis)
    top_rgb = self.renderer.render().copy()
    self.renderer.update_scene(self.data, camera="wrist_cam", scene_option=self.opt_vis)
    wrist_rgb = self.renderer.render().copy()
    return top_rgb, wrist_rgb

  def _step_physics(self, q_cmd: np.ndarray) -> None:
    for k, aid in enumerate(self.act_ids):
      self.data.ctrl[aid] = float(q_cmd[k])
    for _ in range(sb.PHYSICS_SUBSTEPS):
      mujoco.mj_step(self.model, self.data)

  def _query_server(
      self,
      top_rgb: np.ndarray,
      wrist_rgb: np.ndarray,
      q_obs: np.ndarray,
      skill_op: str,
      target_label: str,
      step_in_skill: int,
      *,
      reset_tracker: bool = False,
      return_mask: bool = False,
      skip_act: bool = False,
  ) -> tuple[dict[str, Any], np.ndarray, np.ndarray]:
    gt_mask_256 = np.zeros((256, 256), dtype=bool)
    eff_mode = "yoloe" if (self.mask_mode == "gt" and target_label == "table") else self.mask_mode
    meta: dict[str, Any] = {
        "step_id": self._global_step,
        "state": [float(v) for v in q_obs],
        "skill_op": skill_op,
        "target_label": target_label,
        "step_in_skill": int(step_in_skill),
        "mask_mode": eff_mode,
        "reset_mask_tracker": bool(reset_tracker),
        "return_mask": bool(return_mask),
        "skip_act": bool(skip_act),
    }
    if eff_mode == "gt":
      gt_masks = st.render_gt_masks(self.model, self.data, self.renderer, camera="top_cam")
      body_name = LABEL_TO_BODY[target_label]
      gt_mask_256 = resize_mask_nearest(gt_masks[body_name], 256)
      meta["gt_mask_b64"] = pack_mask_b64(gt_mask_256)

    top_jpg = hp.encode_rgb_jpeg(top_rgb, quality=self.jpeg_quality)
    wrist_jpg = hp.encode_rgb_jpeg(wrist_rgb, quality=self.jpeg_quality)
    hp.send_request(self.sock, meta, top_jpg, wrist_jpg)
    resp_meta, actions = hp.recv_response(self.sock)

    if self.mask_mode == "gt":
      vis_mask = gt_mask_256
    elif return_mask and resp_meta.get("pred_mask_b64"):
      vis_mask = unpack_mask_b64(resp_meta["pred_mask_b64"], size=256)
    else:
      vis_mask = np.zeros((256, 256), dtype=bool)
    return resp_meta, actions, vis_mask

  def run_instruction_episode(
      self,
      seed: int,
      instruction: str,
      expected_pairs: list[tuple[str, str]],
      *,
      record_writer: FfmpegWriter | None = None,
      title_tag: str = "",
      stop_after_steps: int | None = None,
  ) -> dict[str, Any]:
    """Runs a full closed-loop episode from a disordered layout using System 2A + 2B + 1."""
    st.reset_disordered_scene(self.model, self.data, seed=seed)
    init_cube_pos = {c: self.data.body(c).xpos.copy() for c in sb.CUBE_NAMES}

    sm = SkillStateMachine(SkillTransitionConfig(max_pick_retries=self.max_pick_retries))
    parsed_queue = sm.set_command(instruction)

    action_buf: np.ndarray | None = None
    buf_cursor = 0
    prev_tail: np.ndarray | None = None
    # Temporal ensembling buffer: list of (start_skill_step, chunk[T, 6])
    te_history: list[tuple[int, np.ndarray]] = []
    geo_traj: np.ndarray | None = None
    geo_cursor = 0
    geo_place_rescans = 0
    last_vis_mask: np.ndarray | None = None
    last_resp: dict[str, Any] = {}
    prev_skill_key: tuple[str, str] | None = None

    yoloe_times: list[float] = []
    act_times: list[float] = []
    ik_times: list[float] = []
    rtt_times: list[float] = []
    srv_total_times: list[float] = []
    decode_times: list[float] = []
    rga_times: list[float] = []
    peak_rss_mb = 0.0
    peak_hwm_mb = 0.0
    underrun_20hz = 0
    mask_sources: dict[str, int] = {"gt": 0, "yoloe": 0, "hold_ttl": 0, "empty": 0}
    total_steps = 0
    stop_hold_max_dq = 0.0

    while not sm.is_idle:
      # Optional mid-episode emergency stop test
      if stop_after_steps is not None and total_steps == stop_after_steps:
        sm.set_command("stop")
        action_buf = None
        q_freeze = self._get_qpos()
        max_dq = 0.0
        for h_i in range(20):
          if record_writer is not None:
            top_rgb, wrist_rgb = self._render_cams()
            hud = [
                f"{title_tag} | CMD: stop (EMERGENCY HOLD {h_i + 1}/20)",
                f"mode={self.mask_mode} | freeze max_dq={max_dq:.5f} rad",
            ]
            record_writer.write(render_overlay_frame(top_rgb, wrist_rgb, None, hud))
          self._step_physics(q_freeze)
          q_now = self._get_qpos()
          max_dq = max(max_dq, float(np.max(np.abs(q_now - q_freeze))))
          total_steps += 1
        stop_hold_max_dq = max_dq
        break

      act = sm.active
      assert act is not None
      q_obs = self._get_qpos()
      ee_z = float(pa.get_ee_pos(self.model, self.data)[2])

      if act.op == "stop":
        self._step_physics(q_obs)
        total_steps += 1
        break

      if act.op == "home":
        q_cmd, _ = sm.step_home(q_obs, ee_z)
        if record_writer is not None:
          top_rgb, wrist_rgb = self._render_cams()
          hud = [
              f"{title_tag} | CMD: {instruction[:70]}",
              f"mode={self.mask_mode} | op=HOME (deterministic safe lift) | step={sm.step_in_skill} | ee_z={ee_z:.3f}m",
          ]
          record_writer.write(render_overlay_frame(top_rgb, wrist_rgb, None, hud))
        self._step_physics(q_cmd)
        total_steps += 1
        continue

      if sm.in_pick_retry:
        q_cmd, retract_done = sm.step_pick_retry()
        if record_writer is not None:
          top_rgb, wrist_rgb = self._render_cams()
          hud = [
              f"{title_tag} | CMD: {instruction[:70]}",
              f"mode={self.mask_mode} | op=PICK_RETRY({act.target}) safe retract | ee_z={ee_z:.3f}m grip={q_obs[5]:.2f}",
          ]
          record_writer.write(render_overlay_frame(top_rgb, wrist_rgb, last_vis_mask, hud))
        self._step_physics(q_cmd)
        total_steps += 1
        if retract_done:
          action_buf = None
          buf_cursor = 0
          prev_tail = None
          te_history = []
          geo_traj = None
          geo_cursor = 0
          prev_skill_key = None  # force fresh mask tracker reset after retract
        continue

      # Policy skill: `pick` or `place`
      cur_key = (act.op, act.target)
      skill_changed = (cur_key != prev_skill_key)
      if skill_changed:
        action_buf = None
        buf_cursor = 0
        prev_tail = None
        te_history = []
        geo_traj = None
        geo_cursor = 0
        prev_skill_key = cur_key

      top_rgb: np.ndarray | None = None
      wrist_rgb: np.ndarray | None = None

      if self.controller == "geo_ik":
        if geo_traj is None:
          top_rgb, wrist_rgb = self._render_cams()
          t_rtt0 = time.perf_counter()
          resp, board_actions, vis_mask = self._query_server(
              top_rgb,
              wrist_rgb,
              q_obs,
              act.op,
              act.target,
              sm.step_in_skill,
              reset_tracker=True,
              return_mask=(record_writer is not None),
              skip_act=True,
          )
          rtt_ms = (time.perf_counter() - t_rtt0) * 1000.0
          rtt_times.append(rtt_ms)
          srv_total_times.append(float(resp.get("total_ms", 0.0)))
          decode_times.append(float(resp.get("decode_ms", 0.0)))
          rga_times.append(float(resp.get("rga_prep_ms", 0.0)))
          peak_rss_mb = max(peak_rss_mb, float(resp.get("rss_mb", 0.0)))
          peak_hwm_mb = max(peak_hwm_mb, float(resp.get("vmhwm_mb", 0.0)))
          if rtt_ms > 200.0:
            underrun_20hz += 1
          last_vis_mask = vis_mask
          last_resp = resp
          yoloe_times.append(float(resp.get("yoloe_ms", 0.0)))
          if float(resp.get("ik_ms", 0.0)) > 0.0:
            ik_times.append(float(resp.get("ik_ms", 0.0)))
          src = str(resp.get("mask_source", "empty"))
          mask_sources[src] = mask_sources.get(src, 0) + 1

          if int(resp.get("mask_px", 0)) == 0 or not bool(resp.get("geo_ik_ok", False)):
            if act.op == "pick" and sm.pick_retries_used < sm.cfg.max_pick_retries:
              sm.retry_traj = plan_pick_retry_retract(q_obs, retry_idx=sm.pick_retries_used)
              sm.retry_cursor = 0
              sm.pick_retries_used += 1
              sm.total_pick_retries += 1
              continue
            if act.op == "place" and geo_place_rescans < 2:
              sm.retry_traj = plan_place_occlusion_lift(q_obs, n_steps=12)
              sm.retry_cursor = 0
              geo_place_rescans += 1
              continue
            geo_traj = q_obs[None, :].copy()
            geo_cursor = 0
          else:
            geo_traj = board_actions.copy()
            geo_cursor = 0

        q_cmd = geo_traj[min(geo_cursor, len(geo_traj) - 1)].copy()
        geo_cursor += 1
      else:
        need_replan = (action_buf is None) or (buf_cursor >= self.exec_steps) or (buf_cursor >= len(action_buf))
        if need_replan:
          top_rgb, wrist_rgb = self._render_cams()
          t_rtt0 = time.perf_counter()
          resp, chunk, vis_mask = self._query_server(
              top_rgb,
              wrist_rgb,
              q_obs,
              act.op,
              act.target,
              sm.step_in_skill,
              reset_tracker=skill_changed,
              return_mask=(record_writer is not None),
          )
          rtt_ms = (time.perf_counter() - t_rtt0) * 1000.0
          rtt_times.append(rtt_ms)
          srv_total_times.append(float(resp.get("total_ms", 0.0)))
          decode_times.append(float(resp.get("decode_ms", 0.0)))
          rga_times.append(float(resp.get("rga_prep_ms", 0.0)))
          peak_rss_mb = max(peak_rss_mb, float(resp.get("rss_mb", 0.0)))
          peak_hwm_mb = max(peak_hwm_mb, float(resp.get("vmhwm_mb", 0.0)))
          # 20 Hz async chunk budget = exec_steps * 50 ms
          if rtt_ms > float(self.exec_steps) * 50.0:
            underrun_20hz += 1
          if self.temporal_ensemble > 0.0:
            te_history.append((sm.step_in_skill, chunk.copy()))
            # Keep only chunks that still cover current step
            te_history = [(s0, ch) for (s0, ch) in te_history if (sm.step_in_skill - s0) < len(ch)]
            action_buf = chunk
            buf_cursor = 0
          else:
            # Smooth cosine blend with remaining tail of previous chunk (anti-jitter)
            if prev_tail is not None and self.blend_steps > 0 and len(prev_tail) >= self.blend_steps:
              b = min(self.blend_steps, len(chunk))
              alpha = np.linspace(0.35, 0.85, b, dtype=np.float32)[:, None]
              chunk[:b] = (1.0 - alpha) * prev_tail[:b] + alpha * chunk[:b]
            action_buf = chunk
            buf_cursor = 0
            prev_tail = chunk[self.exec_steps : self.exec_steps + self.blend_steps].copy() if len(chunk) > self.exec_steps else None
          last_vis_mask = vis_mask
          last_resp = resp

          yoloe_times.append(float(resp.get("yoloe_ms", 0.0)))
          act_times.append(float(resp.get("act_ms", 0.0)))
          src = str(resp.get("mask_source", "empty"))
          mask_sources[src] = mask_sources.get(src, 0) + 1

        if self.temporal_ensemble > 0.0 and te_history:
          # Tony Zhao ACT exponential temporal ensemble: oldest chunk has highest weight (exp(-k * i))
          # so committed trajectories smoothly progress through hover -> descent without Zeno reset!
          preds = []
          weights = []
          for idx_h, (s0, ch) in enumerate(te_history):
            off = sm.step_in_skill - s0
            if 0 <= off < len(ch):
              preds.append(ch[off])
              weights.append(np.exp(-self.temporal_ensemble * float(idx_h)))
          w_arr = np.asarray(weights, dtype=np.float32)
          w_arr /= float(w_arr.sum())
          q_cmd = np.sum(np.stack(preds, axis=0) * w_arr[:, None], axis=0).astype(np.float32)
          # During `pick` open descent, prevent stale old chunks from closing jaw early on top of cube;
          # during `place`, preserve full Temporal Ensembling so jaw opens reliably without Zeno lock!
          if act.op == "pick" and float(q_obs[5]) > 0.55:
            q_cmd[5] = max(float(q_cmd[5]), float(preds[-1][5]))
          buf_cursor += 1
        else:
          assert action_buf is not None
          q_cmd = action_buf[buf_cursor]
          buf_cursor += 1

      if record_writer is not None:
        if top_rgb is None or wrist_rgb is None:
          top_rgb, wrist_rgb = self._render_cams()
        hud = [
            f"{title_tag} [{self.controller.upper()}] | CMD: {instruction[:70]}",
            f"mode={self.mask_mode} | op={act.op.upper()}({act.target}) step={sm.step_in_skill} streak={sm.done_streak}/6 | ee_z={ee_z:.3f}m grip={q_obs[5]:.2f}",
            f"mask={last_resp.get('mask_source','?')} conf={last_resp.get('yoloe_conf',0):.2f} px={last_resp.get('mask_px',0)} | yoloe={last_resp.get('yoloe_ms',0):.1f}ms act={last_resp.get('act_ms',0):.1f}ms",
        ]
        record_writer.write(
            render_overlay_frame(top_rgb, wrist_rgb, last_vis_mask, hud, bbox=last_resp.get("yoloe_bbox"))
        )

      self._step_physics(q_cmd)
      total_steps += 1
      self._global_step += 1

      # Update atomic skill state machine after physics step
      q_after = self._get_qpos()
      ee_z_after = float(pa.get_ee_pos(self.model, self.data)[2])
      status = sm.update_policy_skill(float(q_after[5]), ee_z_after, q_curr=q_after)
      if (
          self.controller == "geo_ik"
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
      if status in ("transitioned", "completed", "retry"):
        action_buf = None
        buf_cursor = 0
        prev_tail = None
        te_history = []
        geo_traj = None
        geo_cursor = 0
        if status in ("transitioned", "completed"):
          geo_place_rescans = 0
      elif status == "timeout":
        break

    # Final physics settle (0.4 s)
    q_last = self._get_qpos()
    for _ in range(8):
      self._step_physics(q_last)

    # Evaluate physical goals for all expected (cube, container) pairs
    pair_results = []
    moved_cubes = {LABEL_TO_BODY[c] for c, _ in expected_pairs}
    for cube_lbl, cont_lbl in expected_pairs:
      c_body = LABEL_TO_BODY[cube_lbl]
      t_body = LABEL_TO_BODY[cont_lbl]
      ok, info = check_cube_in_container(self.data, c_body, t_body)
      pair_results.append({
          "cube": cube_lbl,
          "container": cont_lbl,
          "success": ok,
          **info,
      })

    other_cubes = [c for c in sb.CUBE_NAMES if c not in moved_cubes]
    max_other_disp_mm = (
        max(float(np.linalg.norm(self.data.body(c).xpos - init_cube_pos[c])) * 1000.0 for c in other_cubes)
        if other_cubes
        else 0.0
    )

    all_pairs_ok = all(r["success"] for r in pair_results) if pair_results else True
    pick_skills = [s for s in sm.completed_skills if s["op"] == "pick"]
    place_skills = [s for s in sm.completed_skills if s["op"] == "place"]

    return {
        "seed": seed,
        "instruction": instruction,
        "mask_mode": self.mask_mode,
        "parsed_steps": [s.to_dict() for s in parsed_queue],
        "completed_skills": sm.completed_skills,
        "failed_reason": sm.failed_reason,
        "total_steps": total_steps,
        "all_pairs_success": bool(all_pairs_ok),
        "pairs_succeeded": sum(1 for r in pair_results if r["success"]),
        "pairs_total": len(pair_results),
        "pair_results": pair_results,
        "pick_done_count": sum(1 for s in pick_skills if s["status"] == "done"),
        "place_done_count": sum(1 for s in place_skills if s["status"] == "done"),
        "pick_retries_total": int(sm.total_pick_retries),
        "max_other_disp_mm": round(max_other_disp_mm, 2),
        "collision_free_15mm": bool(max_other_disp_mm < 15.0),
        "collision_free_25mm": bool(max_other_disp_mm < 25.0),
        "final_home_err_rad": round(float(np.max(np.abs(self._get_qpos() - HOME_QPOS))), 4),
        "stop_hold_max_dq_rad": round(stop_hold_max_dq, 5),
        "yoloe_mean_ms": round(float(np.mean(yoloe_times)), 2) if yoloe_times else 0.0,
        "act_mean_ms": round(float(np.mean(act_times)), 2) if act_times else 0.0,
        "ik_mean_ms": round(float(np.mean(ik_times)), 2) if ik_times else 0.0,
        "rtt_mean_ms": round(float(np.mean(rtt_times)), 2) if rtt_times else 0.0,
        "rtt_p95_ms": round(float(np.percentile(rtt_times, 95)), 2) if rtt_times else 0.0,
        "rtt_max_ms": round(float(np.max(rtt_times)), 2) if rtt_times else 0.0,
        "server_total_mean_ms": round(float(np.mean(srv_total_times)), 2) if srv_total_times else 0.0,
        "decode_mean_ms": round(float(np.mean(decode_times)), 2) if decode_times else 0.0,
        "rga_mean_ms": round(float(np.mean(rga_times)), 2) if rga_times else 0.0,
        "peak_rss_mb": round(peak_rss_mb, 2),
        "peak_vmhwm_mb": round(peak_hwm_mb, 2),
        "underrun_20hz_count": int(underrun_20hz),
        "requests_count": len(rtt_times),
        "mask_sources": mask_sources,
    }


def build_eval_suites() -> dict[str, list[dict[str, Any]]]:
  # Suite 1: All 9 cube x container combinations x 2 unseen seeds = 18 episodes (English + Chinese mix)
  cubes = ("red cube", "green cube", "yellow cube")
  conts = ("blue bowl", "white plate", "cardboard box")
  suite1 = []
  seed = 20001
  templates = [
      "pick the {c} and place it into the {t}",
      "put the {c} into the {t}",
  ]
  for ci, c in enumerate(cubes):
    for ti, t in enumerate(conts):
      for rep in range(2):
        instr = templates[rep].format(c=c, t=t)
        if rep == 1 and ci == 0 and ti == 2:
          instr = "把红方块放到纸箱上"
        elif rep == 1 and ci == 1 and ti == 0:
          instr = "将绿方块放入蓝碗里"
        elif rep == 1 and ci == 2 and ti == 1:
          instr = "把黄方块放到白盘子里"
        suite1.append({
            "seed": seed,
            "instruction": instr,
            "expected_pairs": [(c, t)],
            "tag": f"S1_{seed}_{c.split()[0]}_{t.split()[-1]}",
        })
        seed += 1

  # Suite 2: 3-cube continuous chaining WITHOUT returning Home (4 unseen seeds x 3 tasks = 12 tasks)
  perms = [
      [("red cube", "blue bowl"), ("green cube", "white plate"), ("yellow cube", "cardboard box")],
      [("yellow cube", "blue bowl"), ("red cube", "cardboard box"), ("green cube", "white plate")],
      [("green cube", "cardboard box"), ("yellow cube", "white plate"), ("red cube", "blue bowl")],
      [("red cube", "white plate"), ("yellow cube", "cardboard box"), ("green cube", "blue bowl")],
  ]
  suite2 = []
  for idx, plist in enumerate(perms):
    s = 21001 + idx
    instr = "; then ".join(f"pick the {c} and place it into the {t}" for c, t in plist)
    suite2.append({
        "seed": s,
        "instruction": instr,
        "expected_pairs": plist,
        "tag": f"S2_chain3_{s}",
    })

  # Suite 3: Deterministic `go home` after pick+place (no jitter) + mid-descent `stop`
  suite3_home = [
      {
          "seed": 22001,
          "instruction": "pick the red cube and place it into the white plate; then go home",
          "expected_pairs": [("red cube", "white plate")],
          "tag": "S3_home_en_22001",
      },
      {
          "seed": 22002,
          "instruction": "把绿方块放到蓝碗里，然后回home",
          "expected_pairs": [("green cube", "blue bowl")],
          "tag": "S3_home_zh_22002",
      },
  ]
  suite3_stop = [
      {
          "seed": 22003,
          "instruction": "pick the yellow cube and place it into the cardboard box",
          "expected_pairs": [],
          "stop_after_steps": 28,
          "tag": "S3_stop_22003",
      },
      {
          "seed": 22004,
          "instruction": "pick the red cube and place it into the blue bowl",
          "expected_pairs": [],
          "stop_after_steps": 32,
          "tag": "S3_stop_22004",
      },
  ]
  return {
      "suite1_9pairs": suite1,
      "suite2_chain3": suite2,
      "suite3_home": suite3_home,
      "suite3_stop": suite3_stop,
  }


def main() -> None:
  ap = argparse.ArgumentParser(description="Milestone 3 PC Closed-Loop Evaluation for DualVLA-Edge")
  ap.add_argument("--host", type=str, default="127.0.0.1")
  ap.add_argument("--port", type=int, default=18555)
  ap.add_argument("--mask_mode", type=str, choices=["gt", "yoloe"], required=True)
  ap.add_argument("--controller", type=str, choices=["act", "geo_ik"], default="act")
  ap.add_argument("--exec_steps", type=int, default=8)
  ap.add_argument("--blend_steps", type=int, default=2)
  ap.add_argument("--temporal_ensemble", type=float, default=0.0)
  ap.add_argument("--max_pick_retries", type=int, default=1)
  ap.add_argument("--out_dir", type=pathlib.Path, required=True)
  ap.add_argument("--record_video", action="store_true")
  args = ap.parse_args()

  args.out_dir.mkdir(parents=True, exist_ok=True)
  suites = build_eval_suites()
  runner = DualVlaClosedLoopRunner(
      args.host,
      args.port,
      mask_mode=args.mask_mode,
      controller=args.controller,
      exec_steps=args.exec_steps,
      blend_steps=args.blend_steps,
      temporal_ensemble=args.temporal_ensemble,
      max_pick_retries=args.max_pick_retries,
  )

  t_start = time.perf_counter()
  results: dict[str, list[dict[str, Any]]] = {k: [] for k in suites}
  writer: FfmpegWriter | None = None
  video_path = args.out_dir / f"audit_m3_{args.mask_mode}.mp4"
  if args.record_video:
    writer = FfmpegWriter(video_path)

  # Record representative episodes across all suites into one crisp showcase/audit video
  record_tags = {
      "S1_20002_red_bowl",
      "S1_20006_red_box",
      "S1_20010_green_plate",
      "S1_20013_yellow_bowl",
      "S2_chain3_21001",
      "S3_home_en_22001",
      "S3_stop_22003",
  }

  try:
    print(f"=== [Milestone 3 Eval] mask_mode={args.mask_mode} | exec_steps={args.exec_steps} ===", flush=True)

    for sname, ep_list in suites.items():
      print(f"\n--- Running {sname} ({len(ep_list)} episodes) ---", flush=True)
      for ep in ep_list:
        rec = writer if (writer is not None and ep["tag"] in record_tags) else None
        r = runner.run_instruction_episode(
            seed=ep["seed"],
            instruction=ep["instruction"],
            expected_pairs=ep["expected_pairs"],
            record_writer=rec,
            title_tag=ep["tag"],
            stop_after_steps=ep.get("stop_after_steps"),
        )
        r["tag"] = ep["tag"]
        results[sname].append(r)

        if sname == "suite3_stop":
          print(
              f"  [{ep['tag']}] stop_hold_max_dq={r['stop_hold_max_dq_rad']:.5f} rad | steps={r['total_steps']}",
              flush=True,
          )
        elif sname == "suite3_home":
          print(
              f"  [{ep['tag']}] pair_ok={r['all_pairs_success']} | home_err={r['final_home_err_rad']:.4f} rad | "
              f"other_disp={r['max_other_disp_mm']:.1f}mm | steps={r['total_steps']}",
              flush=True,
          )
        else:
          print(
              f"  [{ep['tag']}] ok={r['pairs_succeeded']}/{r['pairs_total']} | "
              f"other_disp={r['max_other_disp_mm']:.1f}mm | steps={r['total_steps']} | "
              f"yoloe={r['yoloe_mean_ms']:.1f}ms act={r['act_mean_ms']:.1f}ms | src={r['mask_sources']} | "
              f"{'FAIL: ' + r['failed_reason'] if r['failed_reason'] else 'OK'}",
              flush=True,
          )
  finally:
    if writer is not None:
      writer.close()
    runner.close()

  # Aggregate summary metrics
  s1 = results["suite1_9pairs"]
  s2 = results["suite2_chain3"]
  s3h = results["suite3_home"]
  s3s = results["suite3_stop"]

  s1_sr = 100.0 * sum(1 for r in s1 if r["all_pairs_success"]) / max(len(s1), 1)
  s1_pick = 100.0 * sum(1 for r in s1 if r["pick_done_count"] >= 1) / max(len(s1), 1)
  s1_col25 = 100.0 * sum(1 for r in s1 if r["collision_free_25mm"]) / max(len(s1), 1)

  s2_task_ok = sum(r["pairs_succeeded"] for r in s2)
  s2_task_tot = sum(r["pairs_total"] for r in s2)
  s2_full_chain = sum(1 for r in s2 if r["all_pairs_success"])

  s3h_ok = sum(1 for r in s3h if r["all_pairs_success"] and r["final_home_err_rad"] < 0.02)
  s3s_ok = sum(1 for r in s3s if r["stop_hold_max_dq_rad"] < 0.005)

  all_eps = s1 + s2 + s3h
  summary = {
      "mask_mode": args.mask_mode,
      "controller": args.controller,
      "exec_steps": args.exec_steps,
      "blend_steps": args.blend_steps,
      "elapsed_s": round(time.perf_counter() - t_start, 1),
      "suite1_9pairs": {
          "episodes": len(s1),
          "success_count": sum(1 for r in s1 if r["all_pairs_success"]),
          "success_rate_pct": round(s1_sr, 1),
          "pick_done_rate_pct": round(s1_pick, 1),
          "collision_free_25mm_pct": round(s1_col25, 1),
          "per_pair": {
              f"{r['pair_results'][0]['cube']} -> {r['pair_results'][0]['container']}": None
              for r in s1
          },
      },
      "suite2_chain3_no_home": {
          "episodes": len(s2),
          "full_3of3_chains": s2_full_chain,
          "full_chain_rate_pct": round(100.0 * s2_full_chain / max(len(s2), 1), 1),
          "task_success_count": s2_task_ok,
          "task_total": s2_task_tot,
          "task_success_rate_pct": round(100.0 * s2_task_ok / max(s2_task_tot, 1), 1),
      },
      "suite3_home": {
          "episodes": len(s3h),
          "success_count": s3h_ok,
          "max_final_home_err_rad": round(max(r["final_home_err_rad"] for r in s3h), 4),
      },
      "suite3_stop": {
          "episodes": len(s3s),
          "zero_jitter_pass_count": s3s_ok,
          "max_hold_dq_rad": round(max(r["stop_hold_max_dq_rad"] for r in s3s), 5),
      },
      "timing": {
          "yoloe_mean_ms": round(float(np.mean([r["yoloe_mean_ms"] for r in all_eps])), 2),
          "act_mean_ms": round(float(np.mean([r["act_mean_ms"] for r in all_eps])), 2),
          "ik_mean_ms": round(float(np.mean([r["ik_mean_ms"] for r in all_eps])), 2),
          "rtt_mean_ms": round(float(np.mean([r["rtt_mean_ms"] for r in all_eps])), 2),
          "rtt_p95_ms": round(float(max(r["rtt_p95_ms"] for r in all_eps)), 2),
          "rtt_max_ms": round(float(max(r["rtt_max_ms"] for r in all_eps)), 2),
          "server_total_mean_ms": round(float(np.mean([r["server_total_mean_ms"] for r in all_eps])), 2),
          "decode_mean_ms": round(float(np.mean([r["decode_mean_ms"] for r in all_eps])), 2),
          "rga_mean_ms": round(float(np.mean([r["rga_mean_ms"] for r in all_eps])), 2),
          "peak_rss_mb": round(float(max(r["peak_rss_mb"] for r in all_eps)), 2),
          "peak_vmhwm_mb": round(float(max(r["peak_vmhwm_mb"] for r in all_eps)), 2),
          "underrun_20hz_total": int(sum(r["underrun_20hz_count"] for r in all_eps)),
          "requests_total": int(sum(r["requests_count"] for r in all_eps)),
      },
      "video_path": str(video_path) if args.record_video else "",
      "details": results,
  }
  # Fill per-pair breakdown cleanly
  per_pair_counts: dict[str, list[int]] = {}
  for r in s1:
    k = f"{r['pair_results'][0]['cube']} -> {r['pair_results'][0]['container']}"
    per_pair_counts.setdefault(k, [0, 0])
    per_pair_counts[k][0] += int(r["all_pairs_success"])
    per_pair_counts[k][1] += 1
  summary["suite1_9pairs"]["per_pair"] = {k: f"{v[0]}/{v[1]}" for k, v in per_pair_counts.items()}

  out_json = args.out_dir / f"eval_m3_{args.mask_mode}.json"
  out_json.write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")

  print("\n==================================================================", flush=True)
  print(f"[SUMMARY] Milestone 3 ({args.mask_mode.upper()}) done in {summary['elapsed_s']}s", flush=True)
  print(f"  Suite 1 (9 free pairs x 2): {summary['suite1_9pairs']['success_count']}/{len(s1)} ({s1_sr:.1f}%)", flush=True)
  print(f"  Suite 2 (3-cube chain, no Home): full={s2_full_chain}/{len(s2)} | tasks={s2_task_ok}/{s2_task_tot} ({summary['suite2_chain3_no_home']['task_success_rate_pct']:.1f}%)", flush=True)
  print(f"  Suite 3 (go home): {s3h_ok}/{len(s3h)} (max err={summary['suite3_home']['max_final_home_err_rad']} rad)", flush=True)
  print(f"  Suite 3 (stop)   : {s3s_ok}/{len(s3s)} (max dq={summary['suite3_stop']['max_hold_dq_rad']} rad)", flush=True)
  print(f"  Latency: YOLOE={summary['timing']['yoloe_mean_ms']} ms | ACT={summary['timing']['act_mean_ms']} ms | IK={summary['timing']['ik_mean_ms']} ms", flush=True)
  print(f"  Report : {out_json}", flush=True)
  print("==================================================================", flush=True)


if __name__ == "__main__":
  main()
