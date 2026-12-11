"""Precision DAgger Corrective Trajectory Collector (~300 episodes) with 5-Frame Steady Grip Dwell.

Strictly isolated under `dual_vla/`. Combines:
1. Live closed-loop `act_vprompt_phase2_ft` rollout handover (freezes the exact off-center /
   corner-graze / stall MuJoCo state encountered by ACT and hands over to the unimodal expert).
2. Multi-process perturbed-approach corrective demos targeting hard regimes found in our 72-task
   stress test: tight clutter (< 22 mm), outer radius (r in 0.185..0.222 m), arbitrary cube yaw,
   and container picks (blue_bowl / white_plate / cardboard_box).

Every corrective trajectory enforces:
- Unimodal grasp-yaw selection (`pl._choose_topdown_jaw_yaw`),
- Clean wrist-cam-visible micro-centering & yaw alignment before descent,
- **5-frame steady grip dwell (`hold_steps=5` = 0.25 s)** after jaw closure BEFORE lifting,
  eliminating mid-lift cube slip!
"""

from __future__ import annotations

import argparse
import concurrent.futures as cf
import json
import math
import os
import pathlib
import shutil
import sys
import time
from typing import Any

import mujoco
import numpy as np

DUAL_DIR = pathlib.Path(__file__).resolve().parent
ROOT_DIR = DUAL_DIR.parent
for p in (str(ROOT_DIR), str(DUAL_DIR), str(DUAL_DIR / "system2")):
  if p not in sys.path:
    sys.path.insert(0, p)

import collect_atomic_dataset as cad  # noqa: E402
import collect_lerobot_dataset as cld  # noqa: E402
import eval_pc_closed_loop as ev  # noqa: E402
import planner_atomic as pa_mod  # noqa: E402
import planner_so101 as pl  # noqa: E402
import scene_builder as sb  # noqa: E402
import scene_textured as st  # noqa: E402
from intent_parser import LABEL_TO_BODY  # noqa: E402


def _nearest_obs_mm(data: mujoco.MjData, cube_body: str, ignore_container: str | None) -> float:
  cxy = data.body(cube_body).xpos[:2]
  best = 999.0
  for cname in st.CONTAINER_NAMES:
    if cname == ignore_container:
      continue
    d = float(np.linalg.norm(cxy - data.body(cname).xpos[:2])) - st.CONTAINER_FOOTPRINT_R[cname] - st.CUBE_FOOTPRINT_R
    best = min(best, d * 1000.0)
  for kname in sb.CUBE_NAMES:
    if kname == cube_body:
      continue
    d = float(np.linalg.norm(cxy - data.body(kname).xpos[:2])) - 2.0 * st.CUBE_FOOTPRINT_R
    best = min(best, d * 1000.0)
  return best


def plan_corrective_pick_from_live_state(
    model: mujoco.MjModel,
    data: mujoco.MjData,
    *,
    cube_name: str,
    source_container: str | None,
    seed: int,
    start_tag: str,
    dwell_steps: int = 5,
) -> tuple[np.ndarray, dict[str, Any]]:
  """Plans a smooth corrective micro-alignment + grasp + 5-frame dwell + lift from LIVE MuJoCo state."""
  q_start_arm = pa_mod.get_arm_qpos(model, data)
  ee_start = pa_mod.get_ee_pos(model, data)
  cube_pos = data.body(cube_name).xpos.copy()
  cube_quat = data.body(cube_name).xquat.copy()
  cx, cy, cz = float(cube_pos[0]), float(cube_pos[1]), float(cube_pos[2])
  cube_yaw = pl._cube_yaw_from_quat(cube_quat)
  # Strict unimodal grasp yaw rule (consistent across all demos!)
  pick_yaw = pl._choose_topdown_jaw_yaw([cx, cy], cube_yaw)

  is_box = (source_container == "cardboard_box") or (cz >= 0.042)
  r_cube = float(math.hypot(cx - sb.SHOULDER_XY[0], cy - sb.SHOULDER_XY[1]))

  z_grasp = float(pl.Z_GRASP + cz)
  z_align = (pa_mod.Z_BOX_HOVER if is_box else max(pl.Z_PRE_GRASP, float(ee_start[2]) + 0.014))
  z_align = min(z_align, 0.122 if is_box else 0.082)
  z_lift = pa_mod.Z_PICK_BOX_LIFT if is_box else (pa_mod.Z_PICK_BOWL_LIFT if source_container else pa_mod.Z_PICK_LIFT)

  tilt_align = pa_mod.BOX_HOVER_TILT_DEG if is_box else 0.0
  ok_a = False
  for t_c in (tilt_align, 0.0, 10.0, 16.0):
    ok_a, q_align, _, _ = pl._solve_arm_pose(
        model, [cx, cy, z_align], q_seed=q_start_arm, tilt_deg=t_c, closing_yaw_rad=pick_yaw
    )
    if ok_a:
      tilt_align = t_c
      break
  if not ok_a:
    raise RuntimeError(f"corrective align IK failed at ({cx:.3f}, {cy:.3f}, {z_align:.3f})")

  tilt_grasp = 0.0
  ok_g, q_grasp, _, _ = pl._solve_arm_pose(
      model, [cx, cy, z_grasp], q_seed=q_align, tilt_deg=0.0, closing_yaw_rad=pick_yaw
  )
  if not ok_g and is_box:
    tilt_grasp = 8.0
    ok_g, q_grasp, _, _ = pl._solve_arm_pose(
        model, [cx, cy, z_grasp], q_seed=q_align, tilt_deg=tilt_grasp, closing_yaw_rad=pick_yaw
    )
  if not ok_g:
    raise RuntimeError(f"corrective grasp IK failed at ({cx:.3f}, {cy:.3f}, {z_grasp:.3f})")

  tilt_lift = pa_mod.BOX_HOVER_TILT_DEG if is_box else (0.0 if r_cube < 0.140 else pa_mod.PICK_LIFT_TILT_DEG)
  ok_l = False
  for t_c in (tilt_lift, 10.0, 0.0, 15.0):
    ok_l, q_lift, _, _ = pl._solve_arm_pose(
        model, [cx, cy, z_lift], q_seed=q_align, tilt_deg=t_c, closing_yaw_rad=pick_yaw
    )
    if ok_l:
      tilt_lift = t_c
      break
  if not ok_l:
    raise RuntimeError(f"corrective lift IK failed at ({cx:.3f}, {cy:.3f}, {z_lift:.3f})")

  traj: list[np.ndarray] = []

  # 1. If currently grazing low over cube (< z_grasp + 0.042), gently step slightly up & center first
  q_curr = q_start_arm
  if float(ee_start[2]) < z_grasp + 0.042:
    z_clear = min(z_align, max(float(ee_start[2]) + 0.022, z_grasp + 0.045))
    ok_c, q_clear, _, _ = pl._solve_arm_pose(
        model, [float(ee_start[0]), float(ee_start[1]), z_clear],
        q_seed=q_curr, tilt_deg=tilt_align, closing_yaw_rad=pick_yaw,
    )
    if ok_c:
      max_dq_c = float(np.max(np.abs(q_clear - q_curr)))
      n_c = max(4, int(math.ceil(max_dq_c / (1.0 * sb.CONTROL_DT_S))))
      u = np.linspace(0.0, 1.0, n_c)
      w = 0.5 * (1.0 - np.cos(np.pi * u))
      seg_c = q_curr[None, :] + w[:, None] * (q_clear - q_curr)[None, :]
      pl._append_arm_segment(traj, seg_c, pl.GRIP_OPEN)
      q_curr = q_clear

  # 2. Smooth micro-alignment into centered unimodal `q_align` (looking at wrist_cam!)
  max_dq = float(np.max(np.abs(q_align - q_curr)))
  n_align = max(6, int(math.ceil(max_dq / (0.95 * sb.CONTROL_DT_S))))
  u = np.linspace(0.0, 1.0, n_align)
  w = 0.5 * (1.0 - np.cos(np.pi * u))
  seg_align = q_curr[None, :] + w[:, None] * (q_align - q_curr)[None, :]
  pl._append_arm_segment(traj, seg_align[1:] if traj else seg_align, pl.GRIP_OPEN)

  # 3. Linear vertical descent ALIGN -> GRASP
  seg_desc = pl._interpolate_cartesian_5dof(
      model, np.array([cx, cy, z_align]), np.array([cx, cy, z_grasp]),
      q_align, tilt_start=tilt_align, tilt_end=tilt_grasp,
      closing_yaw=pick_yaw, n_knots=7, max_joint_vel=0.85,
  )
  pl._append_arm_segment(traj, seg_desc[1:], pl.GRIP_OPEN)
  q_grasp_actual = seg_desc[-1]

  # 4. Gentle gripper closure + MANDATORY 5-FRAME STEADY GRIP DWELL before lifting!
  pl._append_gripper_ramp(traj, q_grasp_actual, pl.GRIP_OPEN, pl.GRIP_CLOSE, n_steps=6, hold_steps=dwell_steps)

  # 5. Smooth vertical lift GRASP -> SAFE_TRANSIT_REGION + 8-step steady hold
  seg_lift = pl._interpolate_cartesian_5dof(
      model, np.array([cx, cy, z_grasp]), np.array([cx, cy, z_lift]),
      q_grasp_actual, tilt_start=tilt_grasp, tilt_end=tilt_lift,
      closing_yaw=pick_yaw, n_knots=8, max_joint_vel=0.95,
  )
  pl._append_arm_segment(traj, seg_lift[1:], pl.GRIP_CLOSE)
  q_lift_actual = seg_lift[-1]
  for _ in range(8):
    traj.append(np.append(q_lift_actual, pl.GRIP_CLOSE))

  q_traj = np.asarray(traj, dtype=np.float64)
  meta = {
      "skill_op": "pick",
      "target_body": cube_name,
      "target_label": st.BODY_TO_LABEL[cube_name],
      "held_cube": cube_name,
      "source_container": source_container or "table",
      "cube_init_z": round(cz, 4),
      "start_mode": start_tag,
      "nonempty_containers": [],
      "num_nonempty": 0,
      "num_steps": int(len(q_traj)),
      "seed": int(seed),
  }
  return q_traj, meta


def _collect_live_rollout_dagger(
    n_target: int,
    out_dir: pathlib.Path,
    host: str,
    port: int,
    base_seed: int,
    mask_size: int,
) -> list[dict[str, Any]]:
  """Runs real `act_vprompt_phase2_ft` rollouts, freezes off-center/stall states, and collects expert fixes."""
  runner = ev.DualVlaClosedLoopRunner(host, port, mask_mode="yoloe", exec_steps=4, temporal_ensemble=0.01, max_pick_retries=0)
  ffmpeg_bin = shutil.which("ffmpeg")
  assert ffmpeg_bin
  collected: list[dict[str, Any]] = []
  cubes = list(sb.CUBE_NAMES)
  conts = [None, None, "blue_bowl", "white_plate", "cardboard_box"]

  seed = base_seed
  attempts = 0
  t0 = time.perf_counter()
  try:
    while len(collected) < n_target and attempts < n_target * 5:
      attempts += 1
      seed += 1
      rng = np.random.default_rng(seed)
      cube = cubes[attempts % len(cubes)]
      src_cont = conts[attempts % len(conts)]

      layout = st.reset_disordered_scene(runner.model, runner.data, seed=seed, settle_steps=40)
      if src_cont is not None:
        # Place target cube inside/on container + start from random hover or above_source
        cpos_cont = runner.data.body(src_cont).xpos.copy()
        j_xy = 0.005 if src_cont == "cardboard_box" else 0.009
        z_fl = st.CONTAINER_FLOOR_Z[src_cont]
        yc = float(rng.uniform(-np.pi, np.pi))
        fj = runner.model.joint(f"{cube}_freejoint")
        adr, vadr = int(fj.qposadr[0]), int(fj.dofadr[0])
        runner.data.qpos[adr : adr + 3] = [float(cpos_cont[0] + rng.uniform(-j_xy, j_xy)), float(cpos_cont[1] + rng.uniform(-j_xy, j_xy)), z_fl + 0.002]
        runner.data.qpos[adr + 3 : adr + 7] = [math.cos(0.5 * yc), 0.0, 0.0, math.sin(0.5 * yc)]
        runner.data.qvel[vadr : vadr + 6] = 0.0
        mujoco.mj_forward(runner.model, runner.data)
        for _ in range(35):
          mujoco.mj_step(runner.model, runner.data)
      else:
        # Non-empty container clutter augmentation on tabletop picks
        pa_mod._preplace_nonempty_cubes(
            runner.model, runner.data, layout, rng,
            excluded_cubes={cube}, excluded_containers=set(), num_nonempty=int(attempts % 3),
        )

      # Roll out live ACT up to 60 steps; freeze at the exact critical off-center / stall moment!
      cube_init_z = float(runner.data.body(cube).xpos[2])
      te_hist: list[tuple[int, np.ndarray]] = []
      buf_c = 999
      handover_ready = False
      target_lbl = st.BODY_TO_LABEL[cube]

      for step in range(62):
        q_obs = runner._get_qpos()
        if buf_c >= 4 or not te_hist:
          top_rgb, wrist_rgb = runner._render_cams()
          _, ch, _ = runner._query_server(top_rgb, wrist_rgb, q_obs, "pick", target_lbl, step, reset_tracker=(step == 0))
          te_hist.append((step, ch.copy()))
          te_hist = [(s0, c) for (s0, c) in te_hist if (step - s0) < len(c)]
          buf_c = 0
        preds, ws = [], []
        for idx_h, (s0, c) in enumerate(te_hist):
          off = step - s0
          if 0 <= off < len(c):
            preds.append(c[off])
            ws.append(np.exp(-0.01 * float(idx_h)))
        w_arr = np.asarray(ws, dtype=np.float32); w_arr /= float(w_arr.sum())
        q_cmd = np.sum(np.stack(preds, axis=0) * w_arr[:, None], axis=0).astype(np.float32)
        if float(q_obs[5]) > 0.55:
          q_cmd[5] = max(float(q_cmd[5]), float(preds[-1][5]))
        buf_c += 1
        runner._step_physics(q_cmd)

        ee = pa_mod.get_ee_pos(runner.model, runner.data)
        cp = runner.data.body(cube).xpos
        xy_err_mm = float(np.linalg.norm(ee[:2] - cp[:2])) * 1000.0
        q_now = runner._get_qpos()

        # Stop rollout if cube already lifted cleanly
        if float(cp[2]) >= cube_init_z + 0.025:
          break

        # Trigger DAgger handover when arm is in critical approach/descent with realistic offset or stall
        in_z_band = (cube_init_z + 0.025) <= float(ee[2]) <= (cube_init_z + 0.088)
        if step >= 18 and in_z_band and float(q_now[5]) >= 0.45:
          if (5.0 <= xy_err_mm <= 26.0) or (step >= 40 and xy_err_mm <= 32.0):
            handover_ready = True
            break

      if not handover_ready:
        continue

      # Hand over from exact frozen MuJoCo state to unimodal expert with 5-frame grip dwell!
      ep_idx = len(collected)
      try:
        q_traj, pmeta = plan_corrective_pick_from_live_state(
            runner.model, runner.data,
            cube_name=cube, source_container=src_cont, seed=seed,
            start_tag="dagger_live_rollout", dwell_steps=5,
        )
        res = pa_mod.execute_and_verify_atomic(
            runner.model, runner.data, q_traj, pmeta,
            renderer=runner.renderer, record_frames=True, mask_size=mask_size,
        )
      except Exception:
        continue

      if not res["success"]:
        continue

      task_idx = cad.TARGET_TO_TASK_IDX[("pick", cube)]
      chunk_idx = ep_idx // cad.CHUNK_SIZE
      top_mp4 = out_dir / f"videos/chunk-{chunk_idx:03d}/observation.images.top_cam/episode_{ep_idx:06d}.mp4"
      wrist_mp4 = out_dir / f"videos/chunk-{chunk_idx:03d}/observation.images.wrist_cam/episode_{ep_idx:06d}.mp4"
      mask_rel = f"masks/chunk-{chunk_idx:03d}/episode_{ep_idx:06d}.npz"
      top_b = cad._encode_mp4_safe(res["top_frames"], top_mp4, sb.CONTROL_HZ, ffmpeg_bin)
      wrist_b = cad._encode_mp4_safe(res["wrist_frames"], wrist_mp4, sb.CONTROL_HZ, ffmpeg_bin)
      mask_b = cad.save_lossless_masks_npz(out_dir / mask_rel, res["target_masks"], pmeta, res["ee_z_hist"])

      collected.append({
          "ep_idx": ep_idx,
          "task_idx": task_idx,
          "task_text": cad.ATOMIC_TASKS[task_idx],
          "obs_states_8d": res["obs_states_8d"],
          "actions_6d": res["actions_6d"],
          "top_img_stats": cld._image_stats(res["top_frames"]),
          "wrist_img_stats": cld._image_stats(res["wrist_frames"]),
          "top_bytes": top_b,
          "wrist_bytes": wrist_b,
          "mask_bytes": mask_b,
          "manifest_row": {
              "episode_index": ep_idx,
              "task_index": task_idx,
              "task": cad.ATOMIC_TASKS[task_idx],
              "skill_op": "pick",
              "target_body": cube,
              "target_label": target_lbl,
              "held_cube": cube,
              "start_mode": "dagger_live_rollout",
              "num_nonempty": 0,
              "nonempty_containers": [],
              "seed": seed,
              "length": len(res["obs_states_8d"]),
              "mask_relpath": mask_rel,
              "max_other_cube_disp_mm": res["max_other_cube_disp_mm"],
              "final_ee_z_m": res["final_ee_z_m"],
              "final_q_grip_rad": res["final_q_grip_rad"],
          },
      })
      if len(collected) % 20 == 0 or len(collected) == n_target:
        el = time.perf_counter() - t0
        print(f"  [DAgger Live] {len(collected)}/{n_target} harvested (attempts={attempts}, elapsed={el:.1f}s)", flush=True)
  finally:
    runner.close()
  return collected


def _worker_perturbed_dagger(task_arg: tuple[int, dict[str, Any], str, int, int]) -> dict[str, Any]:
  """Worker process for hard-regime perturbed-approach corrective demos (tight clutter / outer radius / containers)."""
  ep_idx, job, out_dir_str, seed_start, mask_size = task_arg
  out_dir = pathlib.Path(out_dir_str)
  assert cad._W_MODEL is not None and cad._W_DATA is not None and cad._W_RENDERER is not None and cad._W_FFMPEG is not None

  cube = job["cube"]
  src_cont = job["source_container"]
  regime = job["regime"]

  for retry_k in range(120):
    cur_seed = seed_start + retry_k
    rng = np.random.default_rng(cur_seed)
    try:
      layout = st.reset_disordered_scene(cad._W_MODEL, cad._W_DATA, seed=cur_seed, settle_steps=35)
      if src_cont is not None:
        cpos_cont = cad._W_DATA.body(src_cont).xpos.copy()
        j_xy = 0.006 if src_cont == "cardboard_box" else 0.010
        z_fl = st.CONTAINER_FLOOR_Z[src_cont]
        yc = float(rng.uniform(-np.pi, np.pi))
        fj = cad._W_MODEL.joint(f"{cube}_freejoint")
        adr, vadr = int(fj.qposadr[0]), int(fj.dofadr[0])
        cad._W_DATA.qpos[adr : adr + 3] = [float(cpos_cont[0] + rng.uniform(-j_xy, j_xy)), float(cpos_cont[1] + rng.uniform(-j_xy, j_xy)), z_fl + 0.002]
        cad._W_DATA.qpos[adr + 3 : adr + 7] = [math.cos(0.5 * yc), 0.0, 0.0, math.sin(0.5 * yc)]
        cad._W_DATA.qvel[vadr : vadr + 6] = 0.0
        mujoco.mj_forward(cad._W_MODEL, cad._W_DATA)
        for _ in range(35):
          mujoco.mj_step(cad._W_MODEL, cad._W_DATA)
      else:
        pa_mod._preplace_nonempty_cubes(
            cad._W_MODEL, cad._W_DATA, layout, rng,
            excluded_cubes={cube}, excluded_containers=set(), num_nonempty=int(job["num_nonempty"]),
        )
        # Filter for hard tabletop regimes when requested
        cpos = cad._W_DATA.body(cube).xpos
        r_sh = float(math.hypot(float(cpos[0]) - sb.SHOULDER_XY[0], float(cpos[1]) - sb.SHOULDER_XY[1]))
        obs_mm = _nearest_obs_mm(cad._W_DATA, cube, None)
        if regime == "outer_radius" and r_sh < 0.188 and retry_k < 50:
          continue
        if regime == "tight_clutter" and obs_mm > 26.0 and retry_k < 50:
          continue

      # Place arm at realistic off-center perturbed approach state (5..16 mm XY, +/- 8..18 deg yaw)
      cpos = cad._W_DATA.body(cube).xpos.copy()
      cx, cy, cz = float(cpos[0]), float(cpos[1]), float(cpos[2])
      cube_yaw = pl._cube_yaw_from_quat(cad._W_DATA.body(cube).xquat)
      ideal_yaw = pl._choose_topdown_jaw_yaw([cx, cy], cube_yaw)

      ang_off = float(rng.uniform(0.0, 2.0 * math.pi))
      rad_off = float(rng.uniform(0.005, 0.016))
      px = cx + rad_off * math.cos(ang_off)
      py = cy + rad_off * math.sin(ang_off)
      pz = cz + (float(rng.uniform(0.045, 0.068)) if src_cont == "cardboard_box" else float(rng.uniform(0.036, 0.072)))
      yaw_off = float(rng.choice([-1.0, 1.0]) * math.radians(rng.uniform(8.0, 18.0)))
      p_yaw = ideal_yaw + yaw_off

      tilt_p = pa_mod.BOX_HOVER_TILT_DEG if src_cont == "cardboard_box" else 0.0
      ok_p = False
      for tc in (tilt_p, 0.0, 10.0, 16.0):
        ok_p, q_pert, _, _ = pl._solve_arm_pose(
            cad._W_MODEL, [px, py, pz], q_seed=sb.HOME_QPOS[:5], tilt_deg=tc, closing_yaw_rad=p_yaw
        )
        if ok_p:
          break
      if not ok_p:
        continue

      pa_mod.set_robot_qpos(cad._W_MODEL, cad._W_DATA, np.append(q_pert, pl.GRIP_OPEN), settle_steps=15)

      q_traj, pmeta = plan_corrective_pick_from_live_state(
          cad._W_MODEL, cad._W_DATA,
          cube_name=cube, source_container=src_cont, seed=cur_seed,
          start_tag=f"dagger_pert_{regime}", dwell_steps=5,
      )
      res = pa_mod.execute_and_verify_atomic(
          cad._W_MODEL, cad._W_DATA, q_traj, pmeta,
          renderer=cad._W_RENDERER, record_frames=True, mask_size=mask_size,
      )
      if not res["success"]:
        continue

      task_idx = cad.TARGET_TO_TASK_IDX[("pick", cube)]
      chunk_idx = ep_idx // cad.CHUNK_SIZE
      top_mp4 = out_dir / f"videos/chunk-{chunk_idx:03d}/observation.images.top_cam/episode_{ep_idx:06d}.mp4"
      wrist_mp4 = out_dir / f"videos/chunk-{chunk_idx:03d}/observation.images.wrist_cam/episode_{ep_idx:06d}.mp4"
      mask_rel = f"masks/chunk-{chunk_idx:03d}/episode_{ep_idx:06d}.npz"
      top_b = cad._encode_mp4_safe(res["top_frames"], top_mp4, sb.CONTROL_HZ, cad._W_FFMPEG)
      wrist_b = cad._encode_mp4_safe(res["wrist_frames"], wrist_mp4, sb.CONTROL_HZ, cad._W_FFMPEG)
      mask_b = cad.save_lossless_masks_npz(out_dir / mask_rel, res["target_masks"], pmeta, res["ee_z_hist"])

      return {
          "ep_idx": ep_idx,
          "task_idx": task_idx,
          "task_text": cad.ATOMIC_TASKS[task_idx],
          "obs_states_8d": res["obs_states_8d"],
          "actions_6d": res["actions_6d"],
          "top_img_stats": cld._image_stats(res["top_frames"]),
          "wrist_img_stats": cld._image_stats(res["wrist_frames"]),
          "top_bytes": top_b,
          "wrist_bytes": wrist_b,
          "mask_bytes": mask_b,
          "manifest_row": {
              "episode_index": ep_idx,
              "task_index": task_idx,
              "task": cad.ATOMIC_TASKS[task_idx],
              "skill_op": "pick",
              "target_body": cube,
              "target_label": st.BODY_TO_LABEL[cube],
              "held_cube": cube,
              "start_mode": f"dagger_pert_{regime}",
              "num_nonempty": job["num_nonempty"],
              "nonempty_containers": [],
              "seed": cur_seed,
              "length": len(res["obs_states_8d"]),
              "mask_relpath": mask_rel,
              "max_other_cube_disp_mm": res["max_other_cube_disp_mm"],
              "final_ee_z_m": res["final_ee_z_m"],
              "final_q_grip_rad": res["final_q_grip_rad"],
          },
      }
    except Exception:
      continue
  raise RuntimeError(f"Exhausted retries for perturbed DAgger ep={ep_idx}")


def main() -> None:
  ap = argparse.ArgumentParser()
  ap.add_argument("--out_dir", type=pathlib.Path, default=DUAL_DIR / "datasets" / "dual_vla_dagger300_v21")
  ap.add_argument("--host", type=str, default="127.0.0.1")
  ap.add_argument("--port", type=int, default=18558)
  ap.add_argument("--num_live", type=int, default=100)
  ap.add_argument("--num_perturbed", type=int, default=200)
  ap.add_argument("--workers", type=int, default=4)
  ap.add_argument("--base_seed", type=int, default=950000)
  ap.add_argument("--mask_size", type=int, default=256)
  args = ap.parse_args()

  out_dir = args.out_dir
  if out_dir.exists():
    shutil.rmtree(out_dir)
  (out_dir / "meta").mkdir(parents=True, exist_ok=True)
  (out_dir / "data/chunk-000").mkdir(parents=True, exist_ok=True)
  (out_dir / "masks/chunk-000").mkdir(parents=True, exist_ok=True)
  for vk in cad.VIDEO_KEYS:
    (out_dir / f"videos/chunk-000/{vk}").mkdir(parents=True, exist_ok=True)

  t0 = time.perf_counter()
  results_by_ep: dict[int, dict[str, Any]] = {}

  # Stage 1: Real closed-loop ACT rollout handover
  if args.num_live > 0:
    print(f"[DAgger] Stage 1: Collecting {args.num_live} live ACT-rollout handover corrective episodes...", flush=True)
    live_rows = _collect_live_rollout_dagger(
        args.num_live, out_dir, args.host, args.port, args.base_seed, args.mask_size
    )
    for r in live_rows:
      results_by_ep[r["ep_idx"]] = r
    print(f"[DAgger] Stage 1 complete: {len(live_rows)} live corrective episodes", flush=True)

  # Stage 2: Parallel hard-regime perturbed-approach corrective demos
  n_live_done = len(results_by_ep)
  regimes = ("tight_clutter", "outer_radius", "general", "box_top", "bowl_plate")
  pert_tasks = []
  for i in range(args.num_perturbed):
    ep_idx = n_live_done + i
    cube = sb.CUBE_NAMES[i % len(sb.CUBE_NAMES)]
    reg = regimes[i % len(regimes)]
    src_cont = None
    if reg == "box_top":
      src_cont = "cardboard_box"
    elif reg == "bowl_plate":
      src_cont = "blue_bowl" if (i % 2 == 0) else "white_plate"
    job = {"cube": cube, "source_container": src_cont, "regime": reg, "num_nonempty": i % 3}
    pert_tasks.append((ep_idx, job, str(out_dir), args.base_seed + 50000 + i * 150, args.mask_size))

  print(f"[DAgger] Stage 2: Collecting {len(pert_tasks)} hard-regime perturbed corrective episodes ({args.workers} workers)...", flush=True)
  done_p = 0
  pending = list(pert_tasks)
  while pending:
    batch = pending[:100]
    retry_b = []
    try:
      with cf.ProcessPoolExecutor(max_workers=args.workers, initializer=cad._worker_init) as ex:
        fmap = {ex.submit(_worker_perturbed_dagger, ta): ta for ta in batch}
        for fut in cf.as_completed(fmap):
          ta = fmap[fut]
          try:
            r = fut.result()
            results_by_ep[r["ep_idx"]] = r
            done_p += 1
            if done_p % 40 == 0 or done_p == len(pert_tasks):
              print(f"  [DAgger Perturbed] {done_p}/{len(pert_tasks)} done ({time.perf_counter()-t0:.1f}s)", flush=True)
          except cf.process.BrokenProcessPool:
            retry_b.append(ta)
    except cf.process.BrokenProcessPool:
      retry_b = [ta for ta in batch if ta[0] not in results_by_ep]
    pending = retry_b + pending[100:]

  # Write LeRobot v2.1 parquet + metadata + masks manifest
  total_eps = len(results_by_ep)
  global_idx = 0
  ep_meta_rows = []
  ep_stats_rows = []
  manifest_rows = []
  for ep_idx in range(total_eps):
    r = results_by_ep[ep_idx]
    n_f = len(r["obs_states_8d"])
    chunk_idx = ep_idx // cad.CHUNK_SIZE
    pq_path = out_dir / f"data/chunk-{chunk_idx:03d}/episode_{ep_idx:06d}.parquet"
    tab_stats = cad.write_episode_parquet_8d(
        pq_path, r["obs_states_8d"], r["actions_6d"], ep_idx, global_idx, r["task_idx"], sb.CONTROL_HZ
    )
    tab_stats["observation.images.top_cam"] = r["top_img_stats"]
    tab_stats["observation.images.wrist_cam"] = r["wrist_img_stats"]
    global_idx += n_f
    ep_meta_rows.append({"episode_index": ep_idx, "tasks": [r["task_text"]], "length": n_f})
    ep_stats_rows.append({"episode_index": ep_idx, "stats": tab_stats})
    manifest_rows.append(r["manifest_row"])

  meta_dir = out_dir / "meta"
  (meta_dir / "info.json").write_text(json.dumps(cad.build_info_json_8d(total_eps, global_idx), indent=2), encoding="utf-8")
  with (meta_dir / "tasks.jsonl").open("w", encoding="utf-8") as f:
    for ti, tt in enumerate(cad.ATOMIC_TASKS):
      f.write(json.dumps({"task_index": ti, "task": tt}) + "\n")
  with (meta_dir / "episodes.jsonl").open("w", encoding="utf-8") as f:
    for row in ep_meta_rows:
      f.write(json.dumps(row) + "\n")
  with (meta_dir / "episodes_stats.jsonl").open("w", encoding="utf-8") as f:
    for row in ep_stats_rows:
      f.write(json.dumps(row) + "\n")
  (out_dir / "masks" / "manifest.json").write_text(
      json.dumps({"mask_size": args.mask_size, "episodes": manifest_rows}, indent=2), encoding="utf-8"
  )

  print(
      f"\n=== DAGGER COLLECTION COMPLETE: {total_eps} episodes ({n_live_done} live + {done_p} perturbed), "
      f"{global_idx} frames, elapsed={(time.perf_counter()-t0)/60:.1f}m -> {out_dir} ===",
      flush=True,
  )


if __name__ == "__main__":
  main()
