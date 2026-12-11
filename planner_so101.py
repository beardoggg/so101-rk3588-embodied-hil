"""Collision-free 5-DoF pick-and-place trajectory planner for SO-ARM101.

Combines:
- `motion_planner` (`mp.Scene3D`, `mp.RobotArmPlanner`, `mp.MultiSphereObject`)
  for collision-checked free-space motion planning (`plan_arm`) and smooth
  cosine resampling at 20 Hz (`control_dt_s = 0.05 s`).
- Analytical 5-DoF top-down / tilted IK aligned with SO-101's `gripperframe`
  (`+X_ee` approach, `±Z_ee` jaw closing, `±Y_ee` slim / camera-mount axis)
  and exact jaw-asymmetry centering.
"""

from __future__ import annotations

import pathlib
import sys
from typing import Sequence

import mujoco
import numpy as np

# Import official robotics plugin motion_planner
_MP_SCRIPTS = (
    pathlib.Path.home()
    / ".gemini/config/plugins/robotics/skills/motion-planning/scripts"
)
if str(_MP_SCRIPTS) not in sys.path:
  sys.path.insert(0, str(_MP_SCRIPTS))

import motion_planner as mp  # noqa: E402
import scene_builder as sb  # noqa: E402

# Tuned SO-101 grasp & placement geometry (verified against jaw pad bounds for 3.8 cm cubes)
GRIP_OPEN = 0.78  # ~7.8 cm pad gap (generous clearance around 3.8 cm cube)
GRIP_CLOSE = 0.16  # firm compliant squeeze on 3.8 cm cube
JAW_Z_EE_OFFSET = -0.003  # shift gripperframe -3 mm along +Z_ee for 7 mm fixed-jaw clearance
Z_GRASP = 0.013  # pads grip center of 3.8 cm cube cleanly
Z_PRE_GRASP = 0.072  # 100% pure-vertical IK reachable; 3.4 cm clear above 3.8 cm cubes
Z_TRAY_PLACE = 0.025  # ~1 cm drop inside hollow tray cavity (floor at z=0.006)
Z_TRAY_HOVER = 0.078
TRAY_HOVER_TILT_DEG = 10.0  # 10 deg radial pitch keeps z=0.078 m far from limits
Z_BOX_PLACE = sb.BOX_HEIGHT + 0.014  # 0.068 m -> cube bottom ~1 mm above 5.4 cm box top
Z_BOX_HOVER = 0.118  # clears 5.4 cm box + 3.8 cm held cube cleanly
BOX_HOVER_TILT_DEG = 15.0  # 15 deg radial pitch unlocks z=0.116 m on 5-DoF SO-101


def _cube_yaw_from_quat(quat_wxyz: np.ndarray) -> float:
  """Extracts planar Z-yaw from quaternion [w, x, y, z]."""
  w, x, y, z = [float(v) for v in quat_wxyz]
  return float(np.arctan2(2.0 * (w * z + x * y), 1.0 - 2.0 * (y * y + z * z)))


def _choose_topdown_jaw_yaw(
    cube_pos: Sequence[float], cube_yaw: float
) -> float:
  """Picks a cube-face-aligned closing axis (+Z_ee) keeping wrist_roll near -pi/2.

  With wrist_roll ≈ -pi/2, SO-101's wrist camera mount stays upright facing
  radially outward/upward and avoids joint-limit windup.
  """
  phi = float(
      np.arctan2(cube_pos[1] - sb.SHOULDER_XY[1], cube_pos[0] - sb.SHOULDER_XY[0])
  )
  # Preferred closing axis (+Z_ee) is phi - pi/2 so wrist_roll stays near -pi/2
  # (keeping camera_mount upright and centered without 180-deg flip).
  pref = phi - 0.5 * np.pi
  candidates = [cube_yaw + k * (0.5 * np.pi) for k in range(4)]

  def _ang_diff(a: float, b: float) -> float:
    return float(abs(np.arctan2(np.sin(a - b), np.cos(a - b))))

  return min(candidates, key=lambda c: _ang_diff(c, pref))


def _solve_arm_pose(
    model: mujoco.MjModel,
    pos_world: Sequence[float],
    *,
    q_seed: Sequence[float] | None = None,
    tilt_deg: float = 0.0,
    closing_yaw_rad: float | None = None,
    apply_jaw_center_offset: bool = True,
    max_iters: int = 220,
    pos_tol_m: float = 0.0022,
    ori_tol_rad: float = 0.07,
) -> tuple[bool, np.ndarray, float, float]:
  """5-DoF IK for SO-101 `gripperframe` with explicit closing-axis (+Z_ee) yaw."""
  data = mujoco.MjData(model)
  sid = model.site("gripperframe").id
  arm_j = [model.joint(n) for n in sb.ARM_JOINT_NAMES]
  q_idx = [int(j.qposadr[0]) for j in arm_j]
  dof_idx = [int(j.dofadr[0]) for j in arm_j]
  q_min = np.array([float(j.range[0]) for j in arm_j], dtype=np.float64)
  q_max = np.array([float(j.range[1]) for j in arm_j], dtype=np.float64)

  pos_des = np.asarray(pos_world, dtype=np.float64)[:3].copy()
  phi = float(np.arctan2(pos_des[1] - sb.SHOULDER_XY[1], pos_des[0] - sb.SHOULDER_XY[0]))
  tilt = np.deg2rad(tilt_deg)
  a_des = np.array(
      [np.cos(phi) * np.sin(tilt), np.sin(phi) * np.sin(tilt), -np.cos(tilt)],
      dtype=np.float64,
  )
  a_des /= np.linalg.norm(a_des)

  # Desired closing axis (+Z_ee) orthogonal to a_des
  z_des = None
  if closing_yaw_rad is not None:
    zd = np.array([np.cos(closing_yaw_rad), np.sin(closing_yaw_rad), 0.0], dtype=np.float64)
    zd -= float(np.dot(zd, a_des)) * a_des
    if np.linalg.norm(zd) > 1e-6:
      z_des = zd / np.linalg.norm(zd)
      if apply_jaw_center_offset:
        pos_des = pos_des + JAW_Z_EE_OFFSET * z_des

  # Build full target rotation matrix when closing yaw is specified:
  # X_ee = a_des, Z_ee = z_des, Y_ee = Z_ee x X_ee (right-handed)
  r_des = None
  if z_des is not None:
    y_des = np.cross(z_des, a_des)
    y_des /= np.linalg.norm(y_des)
    r_des = np.column_stack([a_des, y_des, z_des])

  roll_guess = -0.5 * np.pi
  seeds = []
  if q_seed is not None:
    seeds.append(np.asarray(q_seed, dtype=np.float64)[:5])
  seeds.extend([
      np.array([phi, -0.55, 0.75, 1.10, roll_guess], dtype=np.float64),
      np.array([phi, -1.10, 0.90, 1.30, roll_guess], dtype=np.float64),
      np.array([phi, 0.15, 0.65, 0.85, roll_guess], dtype=np.float64),
      np.array([phi, -0.25, 0.45, 1.25, 0.0], dtype=np.float64),
      np.array([phi, 0.45, -0.30, 1.35, roll_guess], dtype=np.float64),
  ])

  jacp = np.zeros((3, model.nv), dtype=np.float64)
  jacr = np.zeros((3, model.nv), dtype=np.float64)
  best = (False, seeds[0].copy(), 1e9, 1e9)

  for seed in seeds:
    q = np.clip(seed.copy(), q_min, q_max)
    for _ in range(max_iters):
      data.qpos[:] = model.qpos0
      data.qpos[q_idx] = q
      mujoco.mj_kinematics(model, data)
      mujoco.mj_comPos(model, data)

      r_cur = data.site_xmat[sid].reshape(3, 3)
      e_pos = pos_des - data.site_xpos[sid]
      cur_ax = r_cur[:, 0]
      dot_ax = float(np.clip(np.dot(cur_ax, a_des), -1.0, 1.0))
      o_err = float(np.arccos(dot_ax))

      if r_des is not None:
        # Full orientation error with soft weight on roll around a_des
        e_tilt = np.cross(cur_ax, a_des)
        if dot_ax < 0.0:
          e_tilt = np.array([0.0, 1.0, 0.0], dtype=np.float64)
        cur_z = r_cur[:, 2]
        # Align +Z_ee with +z_des (keeps camera mount on consistent upright side)
        yaw_err = float(np.dot(np.cross(cur_z, z_des), a_des))
        if float(np.dot(cur_z, z_des)) < -0.5:
          yaw_err = np.sign(yaw_err if abs(yaw_err) > 1e-4 else 1.0) * 1.0
        e_rot = e_tilt + 0.55 * yaw_err * a_des
        z_ang = float(np.arccos(np.clip(np.dot(cur_z, z_des), -1.0, 1.0)))
        ori_ok = o_err <= ori_tol_rad and z_ang <= 0.14
      else:
        e_rot = np.cross(cur_ax, a_des)
        if dot_ax < 0.0:
          e_rot = np.array([0.0, 1.0, 0.0], dtype=np.float64)
        ori_ok = o_err <= ori_tol_rad

      p_err = float(np.linalg.norm(e_pos))
      if p_err <= pos_tol_m and ori_ok:
        return True, q.copy(), p_err, o_err

      score = p_err + 0.05 * o_err
      if score < best[2] + 0.05 * best[3]:
        best = (False, q.copy(), p_err, o_err)

      mujoco.mj_jacSite(model, data, jacp, jacr, sid)
      J = np.vstack([jacp[:, dof_idx], 0.30 * jacr[:, dof_idx]])
      err = np.concatenate([e_pos, 0.30 * e_rot])
      dq = J.T @ np.linalg.solve(J @ J.T + (0.018**2) * np.eye(6), err)
      step = float(np.max(np.abs(dq)))
      if step > 0.16:
        dq *= 0.16 / step
      q = np.clip(q + dq, q_min, q_max)

  return best


def _build_collision_scene(
    model: mujoco.MjModel,
    data: mujoco.MjData,
    target_cube_name: str,
) -> mp.Scene3D:
  """Builds mp.Scene3D obstacle representation (table, hollow trays, box, other cubes)."""
  scene = mp.Scene3D()
  # Table surface
  scene.add_aligned_box(
      "table", center=[0.18, 0.0, -0.02], half_extents=[0.38, 0.42, 0.02], group="table"
  )
  # Hollow trays (5 thin wall/bottom boxes, 3 mm padding, open cavity)
  for tname in ("blue_tray", "gray_tray"):
    tx, ty, _ = sb.TARGET_POSITIONS[tname]
    scene.add_aligned_box(
        f"{tname}_bottom", [tx, ty, 0.003], [0.049, 0.049, 0.004], group="trays"
    )
    scene.add_aligned_box(
        f"{tname}_wf", [tx + 0.045, ty, 0.014], [0.005, 0.049, 0.009], group="trays"
    )
    scene.add_aligned_box(
        f"{tname}_wb", [tx - 0.045, ty, 0.014], [0.005, 0.049, 0.009], group="trays"
    )
    scene.add_aligned_box(
        f"{tname}_wl", [tx, ty + 0.045, 0.014], [0.043, 0.005, 0.009], group="trays"
    )
    scene.add_aligned_box(
        f"{tname}_wr", [tx, ty - 0.045, 0.014], [0.043, 0.005, 0.009], group="trays"
    )
  # Small flat-top box (2 mm XY safety pad)
  bx, by, _ = sb.TARGET_POSITIONS["small_box"]
  scene.add_aligned_box(
      "small_box",
      center=[bx, by, 0.5 * sb.BOX_HEIGHT],
      half_extents=[sb.BOX_HALF_XY + 0.002, sb.BOX_HALF_XY + 0.002, 0.5 * sb.BOX_HEIGHT],
      group="box",
  )
  # Other 2 cubes as live obstacles
  for cname in sb.CUBE_NAMES:
    if cname == target_cube_name:
      continue
    pos = data.body(cname).xpos
    scene.add_aligned_box(
        cname,
        center=[float(pos[0]), float(pos[1]), sb.CUBE_HALF_SIZE],
        half_extents=[sb.CUBE_HALF_SIZE + 0.003] * 3,
        group="other_cubes",
    )
  return scene


def _interpolate_cartesian_5dof(
    model: mujoco.MjModel,
    p_start: np.ndarray,
    p_end: np.ndarray,
    q_start: np.ndarray,
    *,
    tilt_start: float = 0.0,
    tilt_end: float = 0.0,
    closing_yaw: float | None = None,
    apply_jaw_offset: bool = True,
    n_knots: int = 8,
    max_joint_vel: float = 1.0,
) -> np.ndarray:
  """Solves linear Cartesian waypoints via 5-DoF IK and cosine-resamples at 20 Hz."""
  waypoints = [q_start.copy()]
  q_prev = q_start.copy()
  for k in range(1, n_knots + 1):
    alpha = k / n_knots
    p = (1.0 - alpha) * p_start + alpha * p_end
    tilt = (1.0 - alpha) * tilt_start + alpha * tilt_end
    ok, q_k, perr, oerr = _solve_arm_pose(
        model,
        p,
        q_seed=q_prev,
        tilt_deg=tilt,
        closing_yaw_rad=closing_yaw,
        apply_jaw_center_offset=apply_jaw_offset,
    )
    if not ok:
      raise RuntimeError(
          f"Cartesian IK failed at alpha={alpha:.2f}, pos={np.round(p, 3)}, "
          f"perr={perr:.4f}, oerr={oerr:.3f}"
      )
    waypoints.append(q_k)
    q_prev = q_k
  return mp.resample_waypoints_cosine(
      np.asarray(waypoints, dtype=np.float64),
      max_joint_vel_rad_s=max_joint_vel,
      control_dt_s=sb.CONTROL_DT_S,
  )


def _append_arm_segment(
    traj: list[np.ndarray], q_arm_seq: np.ndarray, grip_rad: float
) -> None:
  for q_arm in q_arm_seq:
    traj.append(np.append(q_arm, grip_rad))


def _append_gripper_ramp(
    traj: list[np.ndarray],
    q_arm: np.ndarray,
    g_start: float,
    g_end: float,
    n_steps: int,
    hold_steps: int = 2,
) -> None:
  for k in range(1, n_steps + 1):
    a = 0.5 * (1.0 - np.cos(np.pi * k / n_steps))
    g = (1.0 - a) * g_start + a * g_end
    traj.append(np.append(q_arm, g))
  for _ in range(hold_steps):
    traj.append(np.append(q_arm, g_end))


def plan_pick_and_place_trajectory(
    model: mujoco.MjModel,
    data: mujoco.MjData,
    task_text: str,
) -> tuple[np.ndarray, dict]:
  """Plans a complete collision-free 20 Hz 6-DoF joint trajectory for `task_text`.

  Returns:
    (q_traj [T, 6], plan_info dict)
  """
  tspec = sb.TASK_SPEC[task_text]
  cube_name = tspec["cube"]
  target_name = tspec["target"]
  is_box_top = tspec["mode"] == "box_top"

  cube_pos = data.body(cube_name).xpos.copy()
  cube_quat = data.body(cube_name).xquat.copy()
  cube_yaw = _cube_yaw_from_quat(cube_quat)
  cx, cy = float(cube_pos[0]), float(cube_pos[1])
  tx, ty = float(sb.TARGET_POSITIONS[target_name][0]), float(
      sb.TARGET_POSITIONS[target_name][1]
  )

  # 1. Compute optimal face-aligned closing yaw at pick and clean yaw at place
  pick_yaw = _choose_topdown_jaw_yaw([cx, cy], cube_yaw)
  place_yaw = _choose_topdown_jaw_yaw([tx, ty], 0.0)

  # 2. Solve key 5-DoF poses starting from the robot's live arm posture
  q_home = np.array(
      [float(data.qpos[model.joint(n).qposadr[0]]) for n in sb.ARM_JOINT_NAMES],
      dtype=np.float64,
  )

  ok, q_pre_grasp, _, _ = _solve_arm_pose(
      model, [cx, cy, Z_PRE_GRASP], q_seed=q_home, tilt_deg=0.0, closing_yaw_rad=pick_yaw
  )
  if not ok:
    raise RuntimeError(f"Failed IK for pre_grasp at ({cx:.3f}, {cy:.3f})")

  ok, q_grasp, _, _ = _solve_arm_pose(
      model, [cx, cy, Z_GRASP], q_seed=q_pre_grasp, tilt_deg=0.0, closing_yaw_rad=pick_yaw
  )
  if not ok:
    raise RuntimeError(f"Failed IK for grasp at ({cx:.3f}, {cy:.3f})")

  # Lift straight up to safe clearance above table/other cubes (reachable across 100% of spawn zone);
  # plan_arm then smoothly arcs up to Z_BOX_HOVER (0.116 m) over small_box with held-cube collision checks.
  z_lift = Z_TRAY_HOVER
  tilt_lift = TRAY_HOVER_TILT_DEG
  ok, q_lift, _, _ = _solve_arm_pose(
      model,
      [cx, cy, z_lift],
      q_seed=q_pre_grasp,
      tilt_deg=tilt_lift,
      closing_yaw_rad=pick_yaw,
  )
  if not ok:
    raise RuntimeError(f"Failed IK for lift at ({cx:.3f}, {cy:.3f}, {z_lift:.3f})")

  z_pre_place = Z_BOX_HOVER if is_box_top else Z_TRAY_HOVER
  tilt_pre_place = BOX_HOVER_TILT_DEG if is_box_top else TRAY_HOVER_TILT_DEG
  z_place = Z_BOX_PLACE if is_box_top else Z_TRAY_PLACE

  ok, q_pre_place, _, _ = _solve_arm_pose(
      model,
      [tx, ty, z_pre_place],
      q_seed=q_lift,
      tilt_deg=tilt_pre_place,
      closing_yaw_rad=place_yaw,
  )
  if not ok:
    raise RuntimeError(f"Failed IK for pre_place at ({tx:.3f}, {ty:.3f}, {z_pre_place:.3f})")

  ok, q_place, _, _ = _solve_arm_pose(
      model,
      [tx, ty, z_place],
      q_seed=q_pre_place,
      tilt_deg=0.0,
      closing_yaw_rad=place_yaw,
  )
  if not ok:
    raise RuntimeError(f"Failed IK for place at ({tx:.3f}, {ty:.3f}, {z_place:.3f})")

  # 3. Build collision-aware planner (`mp.RobotArmPlanner`)
  scene = _build_collision_scene(model, data, target_cube_name=cube_name)
  planner = mp.RobotArmPlanner(mjcf_path=str(sb.SO101_XML), gripper_cmd=0.55)

  traj: list[np.ndarray] = []

  # Stage 1: Free-space collision-free transit HOME -> PRE_GRASP
  res_to_pick = planner.plan_arm(
      scene,
      q_home,
      q_pre_grasp,
      max_joint_vel_rad_s=1.4,
      control_dt_s=sb.CONTROL_DT_S,
      safety_margin_m=0.008,
  )
  if not res_to_pick["solved"]:
    raise RuntimeError("plan_arm failed: HOME -> PRE_GRASP")
  _append_arm_segment(traj, res_to_pick["q_trajectory"], GRIP_OPEN)

  # Stage 2: Linear vertical descent PRE_GRASP -> GRASP
  seg_descend = _interpolate_cartesian_5dof(
      model,
      np.array([cx, cy, Z_PRE_GRASP]),
      np.array([cx, cy, Z_GRASP]),
      q_pre_grasp,
      closing_yaw=pick_yaw,
      n_knots=6,
      max_joint_vel=0.95,
  )
  _append_arm_segment(traj, seg_descend[1:], GRIP_OPEN)
  q_grasp_actual = seg_descend[-1]

  # Stage 3: Gentle gripper closure onto cube
  _append_gripper_ramp(traj, q_grasp_actual, GRIP_OPEN, GRIP_CLOSE, n_steps=6, hold_steps=3)

  # Stage 4a: Vertical lift GRASP -> LIFT
  seg_lift = _interpolate_cartesian_5dof(
      model,
      np.array([cx, cy, Z_GRASP]),
      np.array([cx, cy, z_lift]),
      q_grasp_actual,
      tilt_start=0.0,
      tilt_end=tilt_lift,
      closing_yaw=pick_yaw,
      n_knots=8,
      max_joint_vel=1.05,
  )
  _append_arm_segment(traj, seg_lift[1:], GRIP_CLOSE)
  q_lift_actual = seg_lift[-1]

  # Stage 4b: Collision-free transit LIFT -> PRE_PLACE with held cube attached!
  held_cube = mp.MultiSphereObject(name=cube_name)
  held_cube.add_sphere([0.0, 0.0, 0.0], radius=sb.CUBE_HALF_SIZE * 1.15)
  planner.set_gripper_opening(0.85)  # closed state in planner [0=open, 1=closed]
  cube_pose6d = mp.pose6d_from_pos_rot(
      [cx, cy, sb.CUBE_HALF_SIZE], mp.quat_wxyz_to_matrix(cube_quat)
  )
  planner.attach_object_at_world_pose(held_cube, q_grasp_actual, cube_pose6d)

  res_transit = planner.plan_arm(
      scene,
      q_lift_actual,
      q_pre_place,
      max_joint_vel_rad_s=1.25,
      control_dt_s=sb.CONTROL_DT_S,
      safety_margin_m=0.008,
  )
  planner.detach_object()
  if not res_transit["solved"]:
    raise RuntimeError("plan_arm failed: LIFT -> PRE_PLACE (with held cube)")
  _append_arm_segment(traj, res_transit["q_trajectory"][1:], GRIP_CLOSE)

  # Stage 5: Smooth vertical descent PRE_PLACE -> PLACE (0 deg pitch at touchdown!)
  seg_place = _interpolate_cartesian_5dof(
      model,
      np.array([tx, ty, z_pre_place]),
      np.array([tx, ty, z_place]),
      q_pre_place,
      tilt_start=tilt_pre_place,
      tilt_end=0.0,
      closing_yaw=place_yaw,
      n_knots=8,
      max_joint_vel=0.80,
  )
  _append_arm_segment(traj, seg_place[1:], GRIP_CLOSE)
  q_place_actual = seg_place[-1]

  # Brief 2-step pause to damp residual swing before release
  for _ in range(2):
    traj.append(np.append(q_place_actual, GRIP_CLOSE))

  # Stage 6a: Gentle release
  _append_gripper_ramp(traj, q_place_actual, GRIP_CLOSE, GRIP_OPEN, n_steps=6, hold_steps=2)

  # Stage 6b: Vertical retreat clear of placed cube
  seg_retreat = _interpolate_cartesian_5dof(
      model,
      np.array([tx, ty, z_place]),
      np.array([tx, ty, z_pre_place]),
      q_place_actual,
      tilt_start=0.0,
      tilt_end=tilt_pre_place,
      closing_yaw=place_yaw,
      n_knots=6,
      max_joint_vel=1.10,
  )
  _append_arm_segment(traj, seg_retreat[1:], GRIP_OPEN)

  q_traj = np.asarray(traj, dtype=np.float64)
  info = {
      "cube": cube_name,
      "target": target_name,
      "cube_init_xy": [round(cx, 4), round(cy, 4)],
      "target_xy": [round(tx, 4), round(ty, 4)],
      "num_steps_20hz": int(len(q_traj)),
      "duration_s": round(len(q_traj) * sb.CONTROL_DT_S, 2),
      "to_pick_waypoints": int(len(res_to_pick["waypoints"])),
      "transit_waypoints": int(len(res_transit["waypoints"])),
  }
  return q_traj, info


def execute_and_verify_rollout(
    model: mujoco.MjModel,
    data: mujoco.MjData,
    task_text: str,
    q_traj: np.ndarray,
    *,
    renderer: mujoco.Renderer | None = None,
    record_frames: bool = False,
    record_settle_frames: bool = True,
) -> dict:
  """Executes a 20 Hz trajectory in MuJoCo, verifies release & settle, optionally records RGB."""
  tspec = sb.TASK_SPEC[task_text]
  target_cube = tspec["cube"]
  other_cubes = [c for c in sb.CUBE_NAMES if c != target_cube]
  other_init_pos = {c: data.body(c).xpos.copy() for c in other_cubes}

  opt_vis = mujoco.MjvOption()
  opt_vis.geomgroup[:] = [1, 1, 1, 0, 0, 0]

  obs_states = []
  actions = []
  top_frames = []
  wrist_frames = []

  j_qadr = [int(model.joint(n).qposadr[0]) for n in sb.ALL_JOINT_NAMES]
  act_ids = [int(model.actuator(n).id) for n in sb.ALL_JOINT_NAMES]

  for step_idx in range(len(q_traj)):
    q_obs = np.array([float(data.qpos[a]) for a in j_qadr], dtype=np.float32)
    q_cmd = q_traj[step_idx].astype(np.float32)
    obs_states.append(q_obs)
    actions.append(q_cmd)

    if record_frames and renderer is not None:
      renderer.update_scene(data, camera="top_cam", scene_option=opt_vis)
      top_frames.append(renderer.render().copy())
      renderer.update_scene(data, camera="wrist_cam", scene_option=opt_vis)
      wrist_frames.append(renderer.render().copy())

    for k, aid in enumerate(act_ids):
      data.ctrl[aid] = float(q_cmd[k])
    for _ in range(sb.PHYSICS_SUBSTEPS):
      mujoco.mj_step(model, data)

  # Extra settle steps (0.5 s = 10 steps at 20 Hz) holding final retreated pose
  for _ in range(10):
    if record_frames and record_settle_frames and renderer is not None:
      renderer.update_scene(data, camera="top_cam", scene_option=opt_vis)
      top_frames.append(renderer.render().copy())
      renderer.update_scene(data, camera="wrist_cam", scene_option=opt_vis)
      wrist_frames.append(renderer.render().copy())
    for _ in range(sb.PHYSICS_SUBSTEPS):
      mujoco.mj_step(model, data)

  # Measure physical completion after release & settle
  success = sb.check_task_success(model, data, task_text)
  final_cube_pos = data.body(target_cube).xpos.copy()
  final_cube_vel = float(
      np.linalg.norm(data.joint(f"{target_cube}_freejoint").qvel[:3])
  )
  max_other_disp_mm = max(
      float(np.linalg.norm(data.body(c).xpos - other_init_pos[c])) * 1000.0
      for c in other_cubes
  )

  return {
      "success": bool(success and max_other_disp_mm < 15.0),
      "task_goal_met": bool(success),
      "final_cube_pos": [round(float(v), 4) for v in final_cube_pos],
      "final_cube_vel_m_s": round(final_cube_vel, 4),
      "max_other_cube_disp_mm": round(max_other_disp_mm, 2),
      "obs_states": np.asarray(obs_states, dtype=np.float32),
      "actions": np.asarray(actions, dtype=np.float32),
      "top_frames": top_frames,
      "wrist_frames": wrist_frames,
  }
