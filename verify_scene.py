"""Comprehensive SimReady, 5-DoF IK reachability, and 512x512 camera verification."""

from __future__ import annotations

import json
import pathlib
import sys

import mujoco
import numpy as np
from PIL import Image

ROOT = pathlib.Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))

import scene_builder as sb


def verify_ik_reachability(model: mujoco.MjModel) -> dict:
  """Sweeps dense grid of spawn zone + all 3 placement targets."""
  # 1. Dense grid over valid cube spawn points
  xs = np.linspace(sb.SPAWN_X_RANGE[0], sb.SPAWN_X_RANGE[1], 16)
  ys = np.linspace(sb.SPAWN_Y_RANGE[0], sb.SPAWN_Y_RANGE[1], 23)
  valid_pts = []
  grasp_ok = 0
  pregrasp_ok = 0
  min_sv_grasp = 1e9
  max_pos_err = 0.0
  failed_pts = []

  for x in xs:
    for y in ys:
      if not sb._point_clear_of_targets(float(x), float(y)):
        continue
      valid_pts.append((float(x), float(y)))
      ok_g, q_g, perr_g, oerr_g, sv_g = sb.solve_so101_ik(
          model, [x, y, sb.CUBE_HALF_SIZE], tilt_deg=0.0
      )
      ok_p, q_p, perr_p, oerr_p, sv_p = sb.solve_so101_ik(
          model, [x, y, 0.068], q_seed=q_g, tilt_deg=0.0
      )
      if ok_g and sv_g > 0.015:
        grasp_ok += 1
        min_sv_grasp = min(min_sv_grasp, sv_g)
        max_pos_err = max(max_pos_err, perr_g)
      else:
        failed_pts.append(("grasp", round(float(x), 3), round(float(y), 3), round(perr_g, 4), round(sv_g, 4)))
      if ok_p and sv_p > 0.015:
        pregrasp_ok += 1
      else:
        failed_pts.append(("pregrasp", round(float(x), 3), round(float(y), 3), round(perr_p, 4), round(sv_p, 4)))

  # 2. Check all 3 placement targets (place + hover)
  target_checks = {}
  for name, tpos in sb.TARGET_POSITIONS.items():
    tx, ty = float(tpos[0]), float(tpos[1])
    if name == "small_box":
      z_place = sb.BOX_HEIGHT + sb.CUBE_HALF_SIZE  # 0.071 m
      z_hover = sb.BOX_HEIGHT + 2 * sb.CUBE_HALF_SIZE + 0.028  # 0.116 m
      hover_tilt = 15.0
    else:
      z_place = sb.TRAY_BOTTOM_TOP_Z + sb.CUBE_HALF_SIZE + 0.010  # 0.033 m
      z_hover = 0.075
      hover_tilt = 0.0

    ok_pl, q_pl, perr_pl, oerr_pl, sv_pl = sb.solve_so101_ik(
        model, [tx, ty, z_place], tilt_deg=0.0
    )
    ok_hv, q_hv, perr_hv, oerr_hv, sv_hv = sb.solve_so101_ik(
        model, [tx, ty, z_hover], q_seed=q_pl, tilt_deg=hover_tilt
    )
    target_checks[name] = {
        "xy": [tx, ty],
        "place": {
            "z": round(z_place, 4),
            "ok": bool(ok_pl and sv_pl > 0.015),
            "pos_err_mm": round(perr_pl * 1000.0, 3),
            "ori_err_deg": round(float(np.rad2deg(oerr_pl)), 2),
            "min_sv": round(sv_pl, 4),
        },
        "hover": {
            "z": round(z_hover, 4),
            "tilt_deg": hover_tilt,
            "ok": bool(ok_hv and sv_hv > 0.015),
            "pos_err_mm": round(perr_hv * 1000.0, 3),
            "ori_err_deg": round(float(np.rad2deg(oerr_hv)), 2),
            "min_sv": round(sv_hv, 4),
        },
    }

  return {
      "spawn_grid_points": len(valid_pts),
      "grasp_pass": grasp_ok,
      "grasp_pass_rate": round(100.0 * grasp_ok / max(len(valid_pts), 1), 2),
      "pregrasp_pass": pregrasp_ok,
      "pregrasp_pass_rate": round(100.0 * pregrasp_ok / max(len(valid_pts), 1), 2),
      "min_singular_value_grasp": round(min_sv_grasp, 4),
      "max_pos_err_mm": round(max_pos_err * 1000.0, 3),
      "failed_points": failed_pts[:10],
      "targets": target_checks,
  }


def verify_physics_and_resets(model: mujoco.MjModel, n_seeds: int = 100) -> dict:
  """Verifies 100 random resets: zero penetration, zero drift, 20 Hz stability."""
  data = mujoco.MjData(model)
  max_penetration_mm = 0.0
  max_cube_drift_mm = 0.0
  max_z_err_mm = 0.0
  nan_count = 0
  min_pair_dist_mm = 1e9

  for seed in range(n_seeds):
    poses = sb.reset_scene(model, data, seed=seed, settle_steps=50)
    # Check pairwise cube spacing
    pts = [poses[c][0][:2] for c in sb.CUBE_NAMES]
    for i in range(len(pts)):
      for j in range(i + 1, len(pts)):
        min_pair_dist_mm = min(
            min_pair_dist_mm, float(np.linalg.norm(pts[i] - pts[j])) * 1000.0
        )

    init_pos = {c: data.body(c).xpos.copy() for c in sb.CUBE_NAMES}

    # Simulate 20 control steps at 20 Hz (1.0 s total)
    for _ in range(20):
      for _ in range(sb.PHYSICS_SUBSTEPS):
        mujoco.mj_step(model, data)
      if not np.all(np.isfinite(data.qpos)) or not np.all(np.isfinite(data.qvel)):
        nan_count += 1
        break
      for ci in range(data.ncon):
        dist = float(data.contact[ci].dist)
        if dist < 0.0:
          max_penetration_mm = max(max_penetration_mm, -dist * 1000.0)

    for c in sb.CUBE_NAMES:
      p_end = data.body(c).xpos
      drift = float(np.linalg.norm(p_end - init_pos[c])) * 1000.0
      max_cube_drift_mm = max(max_cube_drift_mm, drift)
      max_z_err_mm = max(max_z_err_mm, abs(float(p_end[2])) * 1000.0)

  return {
      "n_seeds": n_seeds,
      "nan_or_inf": nan_count,
      "min_cube_pair_dist_mm": round(min_pair_dist_mm, 2),
      "max_contact_penetration_mm": round(max_penetration_mm, 3),
      "max_cube_drift_1s_mm": round(max_cube_drift_mm, 3),
      "max_cube_resting_z_err_mm": round(max_z_err_mm, 3),
      "passed": (
          nan_count == 0
          and max_penetration_mm < 1.5
          and max_cube_drift_mm < 1.0
          and max_z_err_mm < 1.0
          and min_pair_dist_mm >= sb.MIN_CUBE_CENTER_DIST * 1000.0 - 0.1
      ),
  }


def render_cameras(model: mujoco.MjModel, out_dir: pathlib.Path) -> dict:
  """Renders 512x512 RGB images from top_cam, wrist_cam, and collision overlay."""
  out_dir.mkdir(parents=True, exist_ok=True)
  data = mujoco.MjData(model)
  sb.reset_scene(model, data, seed=42, settle_steps=100)

  renderer = mujoco.Renderer(model, height=sb.CAMERA_HEIGHT, width=sb.CAMERA_WIDTH)
  saved = {}

  # Visual-only (groups 0, 1, 2 visible; collision group 3 hidden)
  opt_vis = mujoco.MjvOption()
  opt_vis.geomgroup[:] = [1, 1, 1, 0, 0, 0]

  for cam_name in sb.CAMERA_NAMES:
    renderer.update_scene(data, camera=cam_name, scene_option=opt_vis)
    rgb = renderer.render()
    assert rgb.shape == (512, 512, 3), f"Unexpected shape {rgb.shape}"
    p = out_dir / f"{cam_name}_512x512.png"
    Image.fromarray(rgb).save(p)
    saved[cam_name] = {"path": str(p), "shape": list(rgb.shape)}

  # Collision overlay from top_cam (visual + group 3 colliders + group 4 sites)
  opt_col = mujoco.MjvOption()
  opt_col.geomgroup[:] = [1, 1, 1, 1, 0, 0]
  opt_col.sitegroup[:] = [0, 0, 0, 0, 1, 0]
  renderer.update_scene(data, camera="top_cam", scene_option=opt_col)
  rgb_col = renderer.render()
  p_col = out_dir / "top_cam_collision_overlay.png"
  Image.fromarray(rgb_col).save(p_col)
  saved["collision_overlay"] = {"path": str(p_col), "shape": list(rgb_col.shape)}

  renderer.close()
  return saved


def main() -> None:
  spec = sb.build_scene_spec(seed=42)
  model = spec.compile()
  print(
      f"Compiled scene '{spec.modelname}': nbody={model.nbody}, "
      f"ngeom={model.ngeom}, njnt={model.njnt}, nu={model.nu}, ncam={model.ncam}"
  )

  ik_report = verify_ik_reachability(model)
  phys_report = verify_physics_and_resets(model, n_seeds=100)
  out_dir = ROOT / "audit_out"
  cam_report = render_cameras(model, out_dir)

  report = {
      "ik_reachability": ik_report,
      "physics_resets": phys_report,
      "cameras": cam_report,
  }
  report_path = out_dir / "scene_verification_report.json"
  report_path.write_text(json.dumps(report, indent=2), encoding="utf-8")
  print(json.dumps(report, indent=2))

  assert ik_report["grasp_pass_rate"] == 100.0, "Not 100% grasp IK reachable!"
  assert ik_report["pregrasp_pass_rate"] == 100.0, "Not 100% pregrasp IK reachable!"
  for tname, tinfo in ik_report["targets"].items():
    assert tinfo["place"]["ok"], f"Target {tname} place IK failed!"
    assert tinfo["hover"]["ok"], f"Target {tname} hover IK failed!"
  assert phys_report["passed"], "Physics reset verification failed!"
  print("\nALL SCENE IK, PHYSICS, AND 512x512 CAMERA CHECKS PASSED!")


if __name__ == "__main__":
  main()
