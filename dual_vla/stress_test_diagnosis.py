"""Extreme Continuous Multi-Action Stress Test & Failure-Mode Forensics for DualVLA-Edge.

Runs 12 unseen disordered layouts x 6 continuous random tasks WITHOUT resetting or returning Home
(= 72 pick+place tasks = 144 atomic skills) using real zero-training `YOLOE-11s-seg` SAVPE +
Phase 2 4-channel ACT, logging rich perception, geometry, contact, and yaw forensics for every
single skill and saving visual snapshots of every failure for root-cause diagnosis.
"""

from __future__ import annotations

import argparse
import json
import math
import pathlib
import sys
import time
from collections import Counter
from typing import Any

import mujoco
import numpy as np
from PIL import Image, ImageDraw

DUAL_DIR = pathlib.Path(__file__).resolve().parent
ROOT_DIR = DUAL_DIR.parent
for p in (str(ROOT_DIR), str(DUAL_DIR), str(DUAL_DIR / "system2")):
  if p not in sys.path:
    sys.path.insert(0, p)

import eval_pc_closed_loop as ev  # noqa: E402
import planner_atomic as pa  # noqa: E402
import planner_so101 as pl  # noqa: E402
import scene_builder as sb  # noqa: E402
import scene_textured as st  # noqa: E402
from intent_parser import (  # noqa: E402
    LABEL_TO_BODY,
    SkillStateMachine,
    SkillTransitionConfig,
    plan_pick_retry_retract,
    plan_place_occlusion_lift,
)


def compute_iou(a: np.ndarray, b: np.ndarray) -> float:
  inter = int(np.logical_and(a, b).sum())
  union = int(np.logical_or(a, b).sum())
  return float(inter) / float(union) if union > 0 else 0.0


def compute_jaw_yaw_err_deg(model: mujoco.MjModel, data: mujoco.MjData, cube_body: str) -> float:
  """Computes minimal angle (0..45 deg) between gripper jaw closing axis and cube face normals."""
  sid = model.site("gripperframe").id
  ee_rot = data.site_xmat[sid].reshape(3, 3)
  jaw_axis_xy = ee_rot[:2, 2]  # +Z_ee is jaw closing normal
  jaw_yaw = math.atan2(float(jaw_axis_xy[1]), float(jaw_axis_xy[0]))
  cube_quat = data.body(cube_body).xquat
  cube_yaw = pl._cube_yaw_from_quat(cube_quat)
  # Cube has 90-degree (pi/2) rotational symmetry
  diff = (jaw_yaw - cube_yaw) % (0.5 * math.pi)
  if diff > 0.25 * math.pi:
    diff = 0.5 * math.pi - diff
  return round(math.degrees(diff), 1)


def detect_cube_location(data: mujoco.MjData, cube_body: str) -> str:
  cpos = data.body(cube_body).xpos
  for cname in st.CONTAINER_NAMES:
    tpos = data.body(cname).xpos
    r_xy = float(np.hypot(cpos[0] - tpos[0], cpos[1] - tpos[1]))
    if cname == "cardboard_box":
      if abs(cpos[0] - tpos[0]) <= sb.BOX_HALF_XY + 0.015 and abs(cpos[1] - tpos[1]) <= sb.BOX_HALF_XY + 0.015 and cpos[2] >= 0.040:
        return cname
    else:
      if r_xy <= st.CONTAINER_FOOTPRINT_R[cname] + 0.005:
        return cname
  return "table"


def nearest_obstacle_dist_mm(data: mujoco.MjData, cube_body: str, ignore_container: str) -> float:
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
  return round(best, 1)


def build_marathon_plan(seed: int) -> list[dict[str, Any]]:
  """Builds a 6-command extreme continuous marathon (no reset, no Home!) for one disordered layout."""
  rng = np.random.default_rng(seed * 97 + 13)
  cubes = list(("red cube", "green cube", "yellow cube"))
  conts = list(("blue bowl", "white plate", "cardboard box"))
  rng.shuffle(cubes)
  rng.shuffle(conts)
  c0, c1, c2 = cubes
  t0, t1, t2 = conts

  return [
      {"step_type": "table_to_cont_1", "cube": c0, "dest": t0, "instr": f"pick the {c0} and place it into the {t0}"},
      {"step_type": "immediate_retransfer_cont_to_cont", "cube": c0, "dest": t1, "instr": f"pick the {c0} and place it into the {t1}"},
      {"step_type": "table_to_cont_nonempty", "cube": c1, "dest": t2, "instr": f"pick the {c1} and place it into the {t2}"},
      {"step_type": "immediate_unload_cont_to_table", "cube": c1, "dest": "table", "instr": f"pick the {c1} and place it on the table"},
      {"step_type": "table_to_cont_3rd_cube", "cube": c2, "dest": t0, "instr": f"pick the {c2} and place it into the {t0}"},
      {"step_type": "repick_dropped_table_to_cont", "cube": c1, "dest": t2, "instr": f"pick the {c1} and place it into the {t2}"},
  ]


def classify_failure(rec: dict[str, Any]) -> str:
  """Assigns a crisp root-cause category to a failed pick or place skill."""
  op = rec["op"]
  if op == "pick":
    if rec["yoloe_start_iou"] < 0.30 and rec["yoloe_mean_iou"] < 0.30:
      return "P1_perception_miss_or_wrong_mask"
    if rec["cube_max_z_m"] >= 0.048 + rec["cube_init_z_m"] * 0.5:
      # Cube actually got lifted off surface, then either slipped or failed lift-height threshold!
      if rec["final_cube_z_m"] < rec["cube_init_z_m"] + 0.020:
        return "P2_grasp_slip_during_lift"
      return "P3_lifted_but_below_state_threshold"
    if rec["min_ee_z_m"] <= rec["cube_init_z_m"] + 0.025 and rec["min_xy_err_mm"] <= 14.0:
      if rec["min_grip_rad"] > 0.55:
        return "P4_descended_but_never_closed_jaw"
      return "P5_closed_on_air_or_missed_cube"
    if rec["min_ee_z_m"] <= rec["cube_init_z_m"] + 0.056:
      if rec["at_min_z_xy_err_mm"] > 9.0 or rec["at_min_z_yaw_err_deg"] > 18.0:
        return "P6_jaw_corner_graze_stall_above_cube"
      return "P7_mid_descent_hover_stall"
    return "P8_high_hover_never_descended"
  else:
    if rec["yoloe_start_iou"] < 0.25 and rec["target"] != "table":
      return "L1_container_perception_miss"
    if rec["timeout"]:
      return "L2_place_retreat_or_release_timeout"
    if rec["target"] == "table":
      return "L3_table_drop_too_close_to_container"
    return "L4_place_missed_container_rim"


def main() -> None:
  ap = argparse.ArgumentParser()
  ap.add_argument("--host", type=str, default="127.0.0.1")
  ap.add_argument("--port", type=int, default=18556)
  ap.add_argument("--mask_mode", type=str, choices=["yoloe", "gt"], default="yoloe")
  ap.add_argument("--controller", type=str, choices=["act", "geo_ik"], default="act")
  ap.add_argument("--n_layouts", type=int, default=12)
  ap.add_argument("--base_seed", type=int, default=30001)
  ap.add_argument("--exec_steps", type=int, default=4)
  ap.add_argument("--temporal_ensemble", type=float, default=0.01)
  ap.add_argument("--max_pick_retries", type=int, default=2)
  ap.add_argument("--pick_retry_trigger", type=int, default=68)
  ap.add_argument("--out_dir", type=pathlib.Path, default=DUAL_DIR / "audit_out" / "stress_diag")
  args = ap.parse_args()

  args.out_dir.mkdir(parents=True, exist_ok=True)
  snap_dir = args.out_dir / "fail_snapshots"
  snap_dir.mkdir(parents=True, exist_ok=True)

  runner = ev.DualVlaClosedLoopRunner(
      args.host,
      args.port,
      mask_mode=args.mask_mode,
      controller=args.controller,
      exec_steps=args.exec_steps,
      temporal_ensemble=args.temporal_ensemble,
      max_pick_retries=args.max_pick_retries,
  )

  t0 = time.perf_counter()
  all_tasks: list[dict[str, Any]] = []
  all_skills: list[dict[str, Any]] = []
  yoloe_latencies: list[float] = []
  act_latencies: list[float] = []
  ik_latencies: list[float] = []
  rtt_latencies: list[float] = []
  srv_latencies: list[float] = []
  peak_rss_mb = 0.0
  peak_hwm_mb = 0.0
  underrun_20hz = 0
  snap_count = 0

  try:
    print(f"=== [Extreme Stress Test] controller={args.controller.upper()} | mask={args.mask_mode} | {args.n_layouts} layouts x 6 = {args.n_layouts * 6} tasks ===", flush=True)
    for li in range(args.n_layouts):
      seed = args.base_seed + li
      st.reset_disordered_scene(runner.model, runner.data, seed=seed)
      plan = build_marathon_plan(seed)
      layout_ok = 0

      print(f"\n--- Layout {li + 1}/{args.n_layouts} (seed={seed}, continuous no-reset marathon) ---", flush=True)
      for ci, item in enumerate(plan):
        cube_lbl = item["cube"]
        dest_lbl = item["dest"]
        c_body = LABEL_TO_BODY[cube_lbl]
        d_body = LABEL_TO_BODY[dest_lbl]
        src_loc = detect_cube_location(runner.data, c_body)

        sm = SkillStateMachine(
            SkillTransitionConfig(
                max_pick_retries=args.max_pick_retries,
                pick_retry_trigger_steps=args.pick_retry_trigger,
            )
        )
        sm.set_command(item["instr"])

        te_hist: list[tuple[int, np.ndarray]] = []
        buf_cursor = 999
        geo_traj: np.ndarray | None = None
        geo_cursor = 0
        geo_place_rescans = 0
        prev_key: tuple[str, str] | None = None

        # Per-skill forensic accumulators
        skill_recs: list[dict[str, Any]] = []
        cur_f: dict[str, Any] | None = None
        last_vis_mask: np.ndarray | None = None
        last_resp: dict[str, Any] = {}
        last_top_rgb: np.ndarray | None = None
        last_wrist_rgb: np.ndarray | None = None

        def _init_forensics(op_name: str, tgt_lbl: str) -> dict[str, Any]:
          ee = pa.get_ee_pos(runner.model, runner.data)
          cpos = runner.data.body(c_body).xpos.copy()
          loc_now = detect_cube_location(runner.data, c_body)
          r_sh = float(np.hypot(cpos[0] - sb.SHOULDER_XY[0], cpos[1] - sb.SHOULDER_XY[1]))
          ang_deg = math.degrees(math.atan2(float(cpos[1] - sb.SHOULDER_XY[1]), float(cpos[0] - sb.SHOULDER_XY[0])))
          return {
              "seed": seed,
              "cmd_idx": ci,
              "step_type": item["step_type"],
              "op": op_name,
              "target": tgt_lbl,
              "cube": cube_lbl,
              "source_loc": loc_now,
              "cube_init_z_m": round(float(cpos[2]), 4),
              "cube_r_shoulder_m": round(r_sh, 4),
              "cube_ang_deg": round(ang_deg, 1),
              "cube_yaw_deg": round(math.degrees(pl._cube_yaw_from_quat(runner.data.body(c_body).xquat)), 1),
              "nearest_obs_mm": nearest_obstacle_dist_mm(runner.data, c_body, loc_now),
              "start_ee_xy_dist_mm": round(float(np.linalg.norm(ee[:2] - cpos[:2])) * 1000.0, 1),
              "start_ee_z_m": round(float(ee[2]), 4),
              "min_ee_z_m": 9.9,
              "at_min_z_xy_err_mm": 999.0,
              "at_min_z_yaw_err_deg": 999.0,
              "min_xy_err_mm": 999.0,
              "min_grip_rad": 9.9,
              "close_dwell_steps": 0,
              "had_lift_slip": False,
              "cube_max_z_m": float(cpos[2]),
              "yoloe_ious": [],
              "yoloe_confs": [],
              "mask_sources": Counter(),
              "retries": 0,
              "steps": 0,
              "timeout": False,
              "skill_done": False,
              "phys_ok": False,
          }

        while not sm.is_idle:
          act = sm.active
          assert act is not None
          q_obs = runner._get_qpos()

          if sm.in_pick_retry:
            q_cmd, retract_done = sm.step_pick_retry()
            runner._step_physics(q_cmd)
            if cur_f is not None:
              cur_f["retries"] = sm.pick_retries_used
            if retract_done:
              te_hist = []
              buf_cursor = 999
              geo_traj = None
              geo_cursor = 0
              prev_key = None
            continue

          cur_key = (act.op, act.target)
          changed = (cur_key != prev_key)
          if changed:
            if cur_f is not None and not cur_f["skill_done"] and not cur_f["timeout"]:
              pass
            cur_f = _init_forensics(act.op, act.target)
            te_hist = []
            buf_cursor = 999
            geo_traj = None
            geo_cursor = 0
            prev_key = cur_key

          assert cur_f is not None
          if args.controller == "geo_ik":
            if geo_traj is None:
              top_rgb, wrist_rgb = runner._render_cams()
              last_top_rgb, last_wrist_rgb = top_rgb, wrist_rgb
              t_rtt0 = time.perf_counter()
              resp, board_actions, vis_mask = runner._query_server(
                  top_rgb, wrist_rgb, q_obs, act.op, act.target, sm.step_in_skill,
                  reset_tracker=True, return_mask=True, skip_act=True,
              )
              rtt_ms = (time.perf_counter() - t_rtt0) * 1000.0
              rtt_latencies.append(rtt_ms)
              srv_latencies.append(float(resp.get("total_ms", 0.0)))
              peak_rss_mb = max(peak_rss_mb, float(resp.get("rss_mb", 0.0)))
              peak_hwm_mb = max(peak_hwm_mb, float(resp.get("vmhwm_mb", 0.0)))
              if rtt_ms > 200.0:
                underrun_20hz += 1
              last_vis_mask = vis_mask
              last_resp = resp
              yoloe_latencies.append(float(resp.get("yoloe_ms", 0.0)))
              if float(resp.get("ik_ms", 0.0)) > 0.0:
                ik_latencies.append(float(resp.get("ik_ms", 0.0)))
              cur_f["mask_sources"][str(resp.get("mask_source", "empty"))] += 1
              cur_f["yoloe_confs"].append(float(resp.get("yoloe_conf", 0.0)))
              if act.target != "table":
                gt_masks = st.render_gt_masks(runner.model, runner.data, runner.renderer, camera="top_cam")
                gt_256 = ev.resize_mask_nearest(gt_masks[LABEL_TO_BODY[act.target]], 256)
                cur_f["yoloe_ious"].append(compute_iou(vis_mask, gt_256))

              if int(resp.get("mask_px", 0)) == 0 or not bool(resp.get("geo_ik_ok", False)):
                if act.op == "pick" and sm.pick_retries_used < sm.cfg.max_pick_retries:
                  sm.retry_traj = plan_pick_retry_retract(q_obs, retry_idx=sm.pick_retries_used)
                  sm.retry_cursor = 0
                  sm.pick_retries_used += 1
                  sm.total_pick_retries += 1
                  cur_f["retries"] = sm.pick_retries_used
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
            runner._step_physics(q_cmd)
          else:
            if buf_cursor >= args.exec_steps or not te_hist:
              top_rgb, wrist_rgb = runner._render_cams()
              last_top_rgb, last_wrist_rgb = top_rgb, wrist_rgb
              t_rtt0 = time.perf_counter()
              resp, chunk, vis_mask = runner._query_server(
                  top_rgb, wrist_rgb, q_obs, act.op, act.target, sm.step_in_skill,
                  reset_tracker=changed, return_mask=True,
              )
              rtt_ms = (time.perf_counter() - t_rtt0) * 1000.0
              rtt_latencies.append(rtt_ms)
              srv_latencies.append(float(resp.get("total_ms", 0.0)))
              peak_rss_mb = max(peak_rss_mb, float(resp.get("rss_mb", 0.0)))
              peak_hwm_mb = max(peak_hwm_mb, float(resp.get("vmhwm_mb", 0.0)))
              if rtt_ms > float(args.exec_steps) * 50.0:
                underrun_20hz += 1
              last_vis_mask = vis_mask
              last_resp = resp
              yoloe_latencies.append(float(resp.get("yoloe_ms", 0.0)))
              act_latencies.append(float(resp.get("act_ms", 0.0)))
              te_hist.append((sm.step_in_skill, chunk.copy()))
              te_hist = [(s0, ch) for (s0, ch) in te_hist if (sm.step_in_skill - s0) < len(ch)]
              buf_cursor = 0

              cur_f["mask_sources"][str(resp.get("mask_source", "empty"))] += 1
              cur_f["yoloe_confs"].append(float(resp.get("yoloe_conf", 0.0)))
              if act.target != "table":
                gt_masks = st.render_gt_masks(runner.model, runner.data, runner.renderer, camera="top_cam")
                gt_256 = ev.resize_mask_nearest(gt_masks[LABEL_TO_BODY[act.target]], 256)
                cur_f["yoloe_ious"].append(compute_iou(vis_mask, gt_256))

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
            runner._step_physics(q_cmd)

          q_after = runner._get_qpos()
          ee = pa.get_ee_pos(runner.model, runner.data)
          cpos = runner.data.body(c_body).xpos
          xy_err = float(np.linalg.norm(ee[:2] - cpos[:2])) * 1000.0
          cur_f["steps"] += 1
          cur_f["min_xy_err_mm"] = min(cur_f["min_xy_err_mm"], xy_err)
          cur_f["min_grip_rad"] = min(cur_f["min_grip_rad"], float(q_after[5]))
          cur_f["cube_max_z_m"] = max(cur_f["cube_max_z_m"], float(cpos[2]))
          # Track grasp dwell frames (jaw closed below 0.42 rad while near grasp Z before lifting)
          if act.op == "pick" and float(q_after[5]) <= 0.42 and float(ee[2]) <= cur_f["cube_init_z_m"] + 0.032:
            cur_f["close_dwell_steps"] += 1
          # Detect mid-lift slip: cube was lifted >= 2.2 cm above initial Z then fell back down >= 1.5 cm
          if act.op == "pick" and cur_f["cube_max_z_m"] >= cur_f["cube_init_z_m"] + 0.022 and float(cpos[2]) <= cur_f["cube_max_z_m"] - 0.015:
            cur_f["had_lift_slip"] = True
          if float(ee[2]) < cur_f["min_ee_z_m"]:
            cur_f["min_ee_z_m"] = float(ee[2])
            cur_f["at_min_z_xy_err_mm"] = round(xy_err, 1)
            cur_f["at_min_z_yaw_err_deg"] = compute_jaw_yaw_err_deg(runner.model, runner.data, c_body)

          status = sm.update_policy_skill(float(q_after[5]), float(ee[2]), q_curr=q_after)
          if (
              args.controller == "geo_ik"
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
            cur_f["retries"] = sm.pick_retries_used
            status = "retry"
          if status == "retry":
            te_hist = []
            buf_cursor = 999
            geo_traj = None
            geo_cursor = 0
          elif status in ("transitioned", "completed", "timeout"):
            cur_f["final_ee_z_m"] = round(float(ee[2]), 4)
            cur_f["final_q_grip"] = round(float(q_after[5]), 3)
            cur_f["final_cube_z_m"] = round(float(cpos[2]), 4)
            cur_f["min_ee_z_m"] = round(cur_f["min_ee_z_m"], 4)
            cur_f["min_xy_err_mm"] = round(cur_f["min_xy_err_mm"], 1)
            cur_f["min_grip_rad"] = round(cur_f["min_grip_rad"], 3)
            cur_f["cube_max_z_m"] = round(cur_f["cube_max_z_m"], 4)
            cur_f["yoloe_start_iou"] = round(cur_f["yoloe_ious"][0], 3) if cur_f["yoloe_ious"] else 1.0
            cur_f["yoloe_mean_iou"] = round(float(np.mean(cur_f["yoloe_ious"])), 3) if cur_f["yoloe_ious"] else 1.0
            cur_f["yoloe_mean_conf"] = round(float(np.mean(cur_f["yoloe_confs"])), 3) if cur_f["yoloe_confs"] else 0.0
            cur_f["mask_sources"] = dict(cur_f["mask_sources"])
            del cur_f["yoloe_ious"]
            del cur_f["yoloe_confs"]
            cur_f["timeout"] = (status == "timeout")
            cur_f["skill_done"] = (status in ("transitioned", "completed"))

            if cur_f["op"] == "pick":
              dist_ee = float(np.linalg.norm((cpos + np.array([0.0, 0.0, sb.CUBE_HALF_SIZE])) - ee))
              cur_f["phys_ok"] = bool(cur_f["skill_done"] and cpos[2] >= cur_f["cube_init_z_m"] + 0.030 and dist_ee <= 0.032)
            else:
              # Settle briefly to check physical placement
              for _ in range(6):
                runner._step_physics(q_after)
              ok_p, pinfo = ev.check_cube_in_container(runner.data, c_body, d_body)
              cur_f["phys_ok"] = bool(ok_p)
              cur_f["place_info"] = pinfo

            if not cur_f["phys_ok"]:
              cur_f["failure_class"] = classify_failure(cur_f)
              if snap_count < 24 and last_top_rgb is not None and last_wrist_rgb is not None:
                top_now, wrist_now = runner._render_cams()
                hud = [
                    f"FAIL #{snap_count:02d} seed={seed} cmd={ci} {cur_f['op'].upper()}({cur_f['target']}) src={cur_f['source_loc']}",
                    f"class={cur_f['failure_class']} | min_z={cur_f['min_ee_z_m']} xy@minZ={cur_f['at_min_z_xy_err_mm']}mm yaw@minZ={cur_f['at_min_z_yaw_err_deg']}deg",
                    f"yoloe_iou={cur_f['yoloe_start_iou']}/{cur_f['yoloe_mean_iou']} conf={cur_f['yoloe_mean_conf']} grip={cur_f['final_q_grip']} r={cur_f['cube_r_shoulder_m']}m",
                ]
                frame = ev.render_overlay_frame(top_now, wrist_now, last_vis_mask, hud, bbox=last_resp.get("yoloe_bbox"))
                sp = snap_dir / f"fail_{snap_count:02d}_s{seed}_c{ci}_{cur_f['op']}.png"
                Image.fromarray(frame).save(sp)
                cur_f["snapshot"] = str(sp)
                snap_count += 1
            else:
              cur_f["failure_class"] = "OK"

            skill_recs.append(cur_f)
            all_skills.append(cur_f)
            te_hist = []
            buf_cursor = 999
            geo_traj = None
            geo_cursor = 0
            geo_place_rescans = 0
            if status == "timeout":
              break

        # Final task check
        task_ok, pinfo_end = ev.check_cube_in_container(runner.data, c_body, d_body)
        layout_ok += int(task_ok)
        pick_rec = next((r for r in skill_recs if r["op"] == "pick"), None)
        place_rec = next((r for r in skill_recs if r["op"] == "place"), None)
        all_tasks.append({
            "seed": seed,
            "cmd_idx": ci,
            "step_type": item["step_type"],
            "cube": cube_lbl,
            "src_loc": src_loc,
            "dest": dest_lbl,
            "task_ok": bool(task_ok),
            "pick_ok": bool(pick_rec["phys_ok"]) if pick_rec else False,
            "place_ok": bool(place_rec["phys_ok"]) if place_rec else False,
            "pick_fail": pick_rec["failure_class"] if pick_rec else "SKIPPED",
            "place_fail": place_rec["failure_class"] if place_rec else "SKIPPED",
            "retries": pick_rec["retries"] if pick_rec else 0,
        })
        st_str = "OK" if task_ok else f"FAIL(pick={all_tasks[-1]['pick_fail']}, place={all_tasks[-1]['place_fail']})"
        print(f"  [#{ci+1} {item['step_type']:32s}] {cube_lbl:11s} ({src_loc:13s} -> {dest_lbl:13s}) => {st_str}", flush=True)
      print(f"  => Layout {seed} continuous score: {layout_ok}/6", flush=True)
  finally:
    runner.close()

  # Aggregate rich failure taxonomy
  picks = [s for s in all_skills if s["op"] == "pick"]
  places = [s for s in all_skills if s["op"] == "place"]
  pick_ok_cnt = sum(1 for s in picks if s["phys_ok"])
  place_ok_cnt = sum(1 for s in places if s["phys_ok"])
  task_ok_cnt = sum(1 for t in all_tasks if t["task_ok"])

  by_step_type: dict[str, dict[str, Any]] = {}
  for t in all_tasks:
    d = by_step_type.setdefault(t["step_type"], {"ok": 0, "tot": 0, "pick_ok": 0, "place_ok": 0})
    d["tot"] += 1
    d["ok"] += int(t["task_ok"])
    d["pick_ok"] += int(t["pick_ok"])
    d["place_ok"] += int(t["place_ok"])
  for d in by_step_type.values():
    d["task_sr_pct"] = round(100.0 * d["ok"] / max(d["tot"], 1), 1)
    d["pick_sr_pct"] = round(100.0 * d["pick_ok"] / max(d["tot"], 1), 1)

  by_src_loc: dict[str, dict[str, Any]] = {}
  for p in picks:
    d = by_src_loc.setdefault(p["source_loc"], {"ok": 0, "tot": 0})
    d["tot"] += 1
    d["ok"] += int(p["phys_ok"])
  for d in by_src_loc.values():
    d["pick_sr_pct"] = round(100.0 * d["ok"] / max(d["tot"], 1), 1)

  pick_fail_hist = Counter(p["failure_class"] for p in picks if not p["phys_ok"])
  place_fail_hist = Counter(p["failure_class"] for p in places if not p["phys_ok"])

  # Compare geometry distributions of OK vs FAIL picks
  ok_picks = [p for p in picks if p["phys_ok"]]
  bad_picks = [p for p in picks if not p["phys_ok"]]

  def _mean(lst: list[dict[str, Any]], key: str) -> float:
    return round(float(np.mean([x[key] for x in lst])), 3) if lst else 0.0

  summary = {
      "elapsed_s": round(time.perf_counter() - t0, 1),
      "config": {
          "mask_mode": args.mask_mode,
          "controller": args.controller,
          "n_layouts": args.n_layouts,
          "tasks_total": len(all_tasks),
          "exec_steps": args.exec_steps,
          "temporal_ensemble": args.temporal_ensemble,
          "max_pick_retries": args.max_pick_retries,
      },
      "overall": {
          "task_ok": task_ok_cnt,
          "task_total": len(all_tasks),
          "task_sr_pct": round(100.0 * task_ok_cnt / max(len(all_tasks), 1), 1),
          "pick_ok": pick_ok_cnt,
          "pick_total": len(picks),
          "pick_sr_pct": round(100.0 * pick_ok_cnt / max(len(picks), 1), 1),
          "pick_lift_slip_count": sum(1 for p in picks if p.get("had_lift_slip", False)),
          "pick_mean_dwell_ok": round(float(np.mean([p["close_dwell_steps"] for p in ok_picks])), 2) if ok_picks else 0.0,
          "pick_mean_dwell_fail": round(float(np.mean([p["close_dwell_steps"] for p in bad_picks])), 2) if bad_picks else 0.0,
          "place_ok": place_ok_cnt,
          "place_total": len(places),
          "place_cond_sr_pct": round(100.0 * place_ok_cnt / max(len(places), 1), 1),
          "yoloe_mean_ms": round(float(np.mean(yoloe_latencies)), 2) if yoloe_latencies else 0.0,
          "act_mean_ms": round(float(np.mean(act_latencies)), 2) if act_latencies else 0.0,
          "ik_mean_ms": round(float(np.mean(ik_latencies)), 2) if ik_latencies else 0.0,
          "rtt_mean_ms": round(float(np.mean(rtt_latencies)), 2) if rtt_latencies else 0.0,
          "rtt_p95_ms": round(float(np.percentile(rtt_latencies, 95)), 2) if rtt_latencies else 0.0,
          "rtt_max_ms": round(float(np.max(rtt_latencies)), 2) if rtt_latencies else 0.0,
          "server_total_mean_ms": round(float(np.mean(srv_latencies)), 2) if srv_latencies else 0.0,
          "peak_rss_mb": round(peak_rss_mb, 2),
          "peak_vmhwm_mb": round(peak_hwm_mb, 2),
          "underrun_20hz_count": int(underrun_20hz),
          "requests_total": len(rtt_latencies),
      },
      "by_step_type": by_step_type,
      "pick_by_source_location": by_src_loc,
      "pick_failure_taxonomy": dict(pick_fail_hist.most_common()),
      "place_failure_taxonomy": dict(place_fail_hist.most_common()),
      "pick_ok_vs_fail_means": {
          "ok_count": len(ok_picks),
          "fail_count": len(bad_picks),
          "cube_r_shoulder_m": {"ok": _mean(ok_picks, "cube_r_shoulder_m"), "fail": _mean(bad_picks, "cube_r_shoulder_m")},
          "abs_cube_ang_deg": {
              "ok": round(float(np.mean([abs(x["cube_ang_deg"]) for x in ok_picks])), 1) if ok_picks else 0.0,
              "fail": round(float(np.mean([abs(x["cube_ang_deg"]) for x in bad_picks])), 1) if bad_picks else 0.0,
          },
          "nearest_obs_mm": {"ok": _mean(ok_picks, "nearest_obs_mm"), "fail": _mean(bad_picks, "nearest_obs_mm")},
          "at_min_z_xy_err_mm": {"ok": _mean(ok_picks, "at_min_z_xy_err_mm"), "fail": _mean(bad_picks, "at_min_z_xy_err_mm")},
          "at_min_z_yaw_err_deg": {"ok": _mean(ok_picks, "at_min_z_yaw_err_deg"), "fail": _mean(bad_picks, "at_min_z_yaw_err_deg")},
          "yoloe_start_iou": {"ok": _mean(ok_picks, "yoloe_start_iou"), "fail": _mean(bad_picks, "yoloe_start_iou")},
          "yoloe_mean_iou": {"ok": _mean(ok_picks, "yoloe_mean_iou"), "fail": _mean(bad_picks, "yoloe_mean_iou")},
      },
      "tasks": all_tasks,
      "skills": all_skills,
  }

  out_json = args.out_dir / "stress_diag_report.json"
  out_json.write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")
  print("\n==================================================================", flush=True)
  print(f"[STRESS TEST DONE in {summary['elapsed_s']}s]", flush=True)
  print(f"  Overall Task SR : {task_ok_cnt}/{len(all_tasks)} ({summary['overall']['task_sr_pct']}%)", flush=True)
  print(f"  Overall Pick SR : {pick_ok_cnt}/{len(picks)} ({summary['overall']['pick_sr_pct']}%)", flush=True)
  print(f"  Cond. Place SR  : {place_ok_cnt}/{len(places)} ({summary['overall']['place_cond_sr_pct']}%)", flush=True)
  print(f"  Pick by Source  : {by_src_loc}", flush=True)
  print(f"  Pick Failures   : {dict(pick_fail_hist.most_common())}", flush=True)
  print(f"  Place Failures  : {dict(place_fail_hist.most_common())}", flush=True)
  print(f"  OK vs FAIL means: {json.dumps(summary['pick_ok_vs_fail_means'])}", flush=True)
  print(f"  Snapshots saved : {snap_count} -> {snap_dir}", flush=True)
  print("==================================================================", flush=True)


if __name__ == "__main__":
  main()
