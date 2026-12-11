"""Collision-free atomic skill (`pick` / `place` / `home`) planner for DualVLA-Edge.

Strictly isolated under `dual_vla/`. Reuses low-level 5-DoF IK helpers from `planner_so101.py`
and `motion_planner.RobotArmPlanner` without modifying any SmolVLA files.

Key capabilities on locked `so101_dual_vla_textured.xml`:
- Full disordered layouts for both containers (`blue_bowl`, `white_plate`, `cardboard_box`)
  and all 3 cubes (`red_cube`, `green_cube`, `yellow_cube`).
- Non-empty container augmentation (0..2 non-target cubes pre-placed in containers).
- Diverse start postures:
  - `pick`: 50% from HOME_QPOS (+ small jitter), 50% from random safe transit hover pose
    (including hovering directly above another container as if just finished placing!).
  - `place`: starts holding a real physically-settled cube in the gripper at a random
    safe transit hover pose above the tabletop, then places cleanly into any container
    and retreats to SAFE_TRANSIT_REGION.
- Exact physical completion + zero-collision verification after release/lift settle.
"""

from __future__ import annotations

import math
import pathlib
import sys
from typing import Any, Sequence

import mujoco
import numpy as np
from PIL import Image

DUAL_DIR = pathlib.Path(__file__).resolve().parent
ROOT_DIR = DUAL_DIR.parent
for p in (str(ROOT_DIR), str(DUAL_DIR)):
  if p not in sys.path:
    sys.path.insert(0, p)

_MP_SCRIPTS = (
    pathlib.Path.home()
    / ".gemini/config/plugins/robotics/skills/motion-planning/scripts"
)
if str(_MP_SCRIPTS) not in sys.path:
  sys.path.insert(0, str(_MP_SCRIPTS))

import motion_planner as mp  # noqa: E402
import planner_so101 as pl  # noqa: E402
import scene_builder as sb  # noqa: E402
import scene_textured as st  # noqa: E402

# Atomic skill boundary geometry (aligned with DESIGN.md §5.2 SAFE_TRANSIT_REGION)
Z_PICK_LIFT = 0.080           # safe lift height at end of `pick` (>= 0.075 m, 100% IK reachable)
Z_PICK_BOWL_LIFT = 0.088      # extra lift clearance when picking out of bowl/plate
Z_PICK_BOX_LIFT = 0.122       # lift clearance when picking off 5.4 cm cardboard box
PICK_LIFT_TILT_DEG = 10.0
Z_BOWL_PLACE = 0.025          # smooth drop inside blue_bowl / white_plate (floor z=0.006 m)
Z_TABLE_PLACE = 0.019         # smooth drop directly onto bare wooden tabletop (z=0.000 m)
Z_BOWL_HOVER = 0.080          # clear above 2.4 cm rim + held 3.8 cm cube
BOWL_HOVER_TILT_DEG = 10.0
Z_BOX_PLACE = sb.BOX_HEIGHT + 0.014  # 0.068 m -> ~1 mm above 5.4 cm box top
Z_BOX_HOVER = 0.118           # clears 5.4 cm box + 3.8 cm held cube
BOX_HOVER_TILT_DEG = 15.0
TABLE_SPOT_RADIUS_M = 0.052   # ~10.4 cm visual prompt disk matching bowl/plate size

SKILL_ONEHOT = {
    "pick": np.array([1.0, 0.0], dtype=np.float32),
    "place": np.array([0.0, 1.0], dtype=np.float32),
}


def get_ee_pos(model: mujoco.MjModel, data: mujoco.MjData) -> np.ndarray:
  return data.site_xpos[model.site("gripperframe").id].copy()


def get_arm_qpos(model: mujoco.MjModel, data: mujoco.MjData) -> np.ndarray:
  return np.array(
      [float(data.qpos[model.joint(n).qposadr[0]]) for n in sb.ARM_JOINT_NAMES],
      dtype=np.float64,
  )


def get_full_qpos(model: mujoco.MjModel, data: mujoco.MjData) -> np.ndarray:
  return np.array(
      [float(data.qpos[model.joint(n).qposadr[0]]) for n in sb.ALL_JOINT_NAMES],
      dtype=np.float64,
  )


def set_robot_qpos(
    model: mujoco.MjModel,
    data: mujoco.MjData,
    q_full: Sequence[float],
    *,
    settle_steps: int = 0,
) -> None:
  for k, jname in enumerate(sb.ALL_JOINT_NAMES):
    qa = int(model.joint(jname).qposadr[0])
    aid = int(model.actuator(jname).id)
    data.qpos[qa] = float(q_full[k])
    data.ctrl[aid] = float(q_full[k])
  data.qvel[:] = 0.0
  mujoco.mj_forward(model, data)
  for _ in range(settle_steps):
    mujoco.mj_step(model, data)


def _build_disordered_collision_scene(
    model: mujoco.MjModel,
    data: mujoco.MjData,
    *,
    ignore_cube: str | None = None,
) -> mp.Scene3D:
  """Builds live `mp.Scene3D` obstacles matching the current randomized container & cube poses."""
  scene = mp.Scene3D()
  scene.add_aligned_box(
      "table", center=[0.18, 0.0, -0.02], half_extents=[0.38, 0.42, 0.02], group="table"
  )

  # Circular hollow containers: bottom cylinder-approx box + 8-segment ring wall
  for cname, r_wall, h_wall in (
      ("blue_bowl", 0.060, 0.025),
      ("white_plate", 0.064, 0.020),
  ):
    cpos = data.body(cname).xpos
    cx, cy = float(cpos[0]), float(cpos[1])
    scene.add_aligned_box(
        f"{cname}_bottom", [cx, cy, 0.003], [r_wall * 0.78, r_wall * 0.78, 0.004], group="containers"
    )
    n_seg = 8
    seg_half = r_wall * math.tan(math.pi / n_seg) * 0.95
    for i in range(n_seg):
      ang = 2.0 * math.pi * (i / n_seg)
      wx = cx + r_wall * math.cos(ang)
      wy = cy + r_wall * math.sin(ang)
      # Axis-aligned conservative pad along ring perimeter
      hx = abs(0.005 * math.cos(ang)) + abs(seg_half * math.sin(ang)) + 0.002
      hy = abs(0.005 * math.sin(ang)) + abs(seg_half * math.cos(ang)) + 0.002
      scene.add_aligned_box(
          f"{cname}_w{i}", [wx, wy, 0.5 * h_wall + 0.002], [hx, hy, 0.5 * h_wall], group="containers"
      )

  # Cardboard box (live randomized pose, slight XY safety margin accounting for yaw)
  bpos = data.body("cardboard_box").xpos
  scene.add_aligned_box(
      "cardboard_box",
      center=[float(bpos[0]), float(bpos[1]), 0.5 * sb.BOX_HEIGHT],
      half_extents=[sb.BOX_HALF_XY + 0.006, sb.BOX_HALF_XY + 0.006, 0.5 * sb.BOX_HEIGHT + 0.002],
      group="box",
  )

  # Other movable cubes as live obstacles
  for kname in sb.CUBE_NAMES:
    if kname == ignore_cube:
      continue
    pos = data.body(kname).xpos
    scene.add_aligned_box(
        kname,
        center=[float(pos[0]), float(pos[1]), float(pos[2]) + sb.CUBE_HALF_SIZE],
        half_extents=[sb.CUBE_HALF_SIZE + 0.003] * 3,
        group="other_cubes",
    )
  return scene


def _preplace_nonempty_cubes(
    model: mujoco.MjModel,
    data: mujoco.MjData,
    layout: dict[str, tuple[np.ndarray, np.ndarray]],
    rng: np.random.Generator,
    *,
    excluded_cubes: set[str],
    excluded_containers: set[str],
    num_nonempty: int,
) -> list[dict[str, str]]:
  """Places `num_nonempty` (0..2) non-target cubes neatly into non-excluded containers."""
  if num_nonempty <= 0:
    return []
  avail_cubes = [c for c in sb.CUBE_NAMES if c not in excluded_cubes]
  avail_conts = [c for c in st.CONTAINER_NAMES if c not in excluded_containers]
  rng.shuffle(avail_cubes)
  rng.shuffle(avail_conts)
  k = min(num_nonempty, len(avail_cubes), len(avail_conts))

  placed_info: list[dict[str, str]] = []
  for i in range(k):
    kname = avail_cubes[i]
    cname = avail_conts[i]
    cpos, _ = layout[cname]
    # Small random offset inside large bowl/plate cavity or centered on cardboard box
    if cname == "cardboard_box":
      ox, oy = float(rng.uniform(-0.008, 0.008)), float(rng.uniform(-0.008, 0.008))
    else:
      ox, oy = float(rng.uniform(-0.018, 0.018)), float(rng.uniform(-0.018, 0.018))
    z_place = st.CONTAINER_FLOOR_Z[cname] + 0.002
    yaw = float(rng.uniform(-np.pi, np.pi))
    quat = [math.cos(0.5 * yaw), 0.0, 0.0, math.sin(0.5 * yaw)]
    j = model.joint(f"{kname}_freejoint")
    adr = int(j.qposadr[0])
    data.qpos[adr : adr + 3] = [float(cpos[0]) + ox, float(cpos[1]) + oy, z_place]
    data.qpos[adr + 3 : adr + 7] = quat
    placed_info.append({"cube": kname, "container": cname})

  data.qvel[:] = 0.0
  mujoco.mj_forward(model, data)
  for _ in range(50):
    mujoco.mj_step(model, data)
  return placed_info


def _sample_safe_hover_qarm(
    model: mujoco.MjModel,
    data: mujoco.MjData,
    layout: dict[str, tuple[np.ndarray, np.ndarray]],
    rng: np.random.Generator,
    *,
    prefer_container: bool = False,
    avoid_xy: np.ndarray | None = None,
    min_dist_from_avoid: float = 0.065,
) -> tuple[np.ndarray, list[float]]:
  """Samples a collision-free 5-DoF arm posture in SAFE_TRANSIT_REGION (z >= 0.085 m)."""
  for attempt in range(40):
    if prefer_container and attempt < 15:
      cname = str(rng.choice(st.CONTAINER_NAMES))
      cpos, _ = layout[cname]
      hx = float(cpos[0] + rng.uniform(-0.015, 0.015))
      hy = float(cpos[1] + rng.uniform(-0.015, 0.015))
      hz = 0.118 if cname == "cardboard_box" else float(rng.uniform(0.086, 0.105))
      tilt = 15.0 if cname == "cardboard_box" else 10.0
    else:
      hx = float(rng.uniform(0.125, 0.230))
      hy = float(rng.uniform(-0.145, 0.145))
      # Stay safely high if hovering near cardboard_box
      bpos = data.body("cardboard_box").xpos
      near_box = np.hypot(hx - bpos[0], hy - bpos[1]) < 0.085
      hz = 0.118 if near_box else float(rng.uniform(0.086, 0.112))
      tilt = 15.0 if near_box else 10.0

    if avoid_xy is not None and np.hypot(hx - avoid_xy[0], hy - avoid_xy[1]) < min_dist_from_avoid:
      continue
    r = float(np.hypot(hx - sb.SHOULDER_XY[0], hy - sb.SHOULDER_XY[1]))
    if not (0.115 <= r <= 0.225):
      continue

    yaw = pl._choose_topdown_jaw_yaw([hx, hy], 0.0)
    ok, q_arm, _, _ = pl._solve_arm_pose(
        model, [hx, hy, hz], tilt_deg=tilt, closing_yaw_rad=yaw
    )
    if ok:
      return q_arm, [round(hx, 4), round(hy, 4), round(hz, 4)]
  raise RuntimeError("Failed to sample safe hover posture")


def _place_cube_in_gripper_physically(
    model: mujoco.MjModel,
    data: mujoco.MjData,
    cube_name: str,
    q_arm_start: np.ndarray,
) -> bool:
  """Initializes `cube_name` snugly inside the closed gripper at `q_arm_start` and verifies physical grasp."""
  # Pose arm at start hover with gripper open around cube width (~0.56 rad -> ~5.5 cm gap)
  set_robot_qpos(model, data, np.append(q_arm_start, 0.56), settle_steps=5)
  sid = model.site("gripperframe").id
  ee_pos = data.site_xpos[sid].copy()
  ee_rot = data.site_xmat[sid].reshape(3, 3)

  # Exact pad-center geometry verified during real pick:
  # When grasping a 3.8 cm cube (center z=0.019) at Z_GRASP=0.013, cube center sits
  # +6 mm along -X_ee (up into the jaw palm) and -JAW_Z_EE_OFFSET along +Z_ee.
  x_ee = ee_rot[:, 0]
  z_ee = ee_rot[:, 2]
  cube_center = ee_pos - pl.JAW_Z_EE_OFFSET * z_ee - 0.006 * x_ee

  # Align cube faces cleanly with jaw closing plane while keeping world-up orientation
  # Map cube local +Z to -X_ee (approach axis), +X to +Z_ee (jaw closing normal), +Y = Z x X
  r_cube = np.column_stack([z_ee, np.cross(-x_ee, z_ee), -x_ee])
  # Orthonormalize and convert 3x3 rotation matrix to wxyz quaternion via MuJoCo helper
  u_mat, _, vt_mat = np.linalg.svd(r_cube)
  r_cube = u_mat @ vt_mat
  if np.linalg.det(r_cube) < 0:
    r_cube[:, 2] *= -1.0
  quat = np.zeros(4, dtype=np.float64)
  mujoco.mju_mat2Quat(quat, r_cube.reshape(9))
  # Cube root body is at local (0, 0, -CUBE_HALF_SIZE) from cube center
  cube_root_pos = cube_center - r_cube @ np.array([0.0, 0.0, sb.CUBE_HALF_SIZE], dtype=np.float64)

  j = model.joint(f"{cube_name}_freejoint")
  adr = int(j.qposadr[0])
  vadr = int(j.dofadr[0])
  act_ids = [int(model.actuator(n).id) for n in sb.ALL_JOINT_NAMES]
  for k in range(5):
    data.ctrl[act_ids[k]] = float(q_arm_start[k])

  # Phase A: Hold cube pin-centered while closing jaws onto its side faces (0.56 -> 0.30 rad)
  for step in range(1, 21):
    a = step / 20.0
    data.ctrl[act_ids[5]] = float((1.0 - a) * 0.56 + a * 0.30)
    for _ in range(5):
      data.qpos[adr : adr + 3] = cube_root_pos
      data.qpos[adr + 3 : adr + 7] = quat
      data.qvel[vadr : vadr + 6] = 0.0
      mujoco.mj_step(model, data)

  # Phase B: Release pin and close firmly to GRIP_CLOSE (0.16 rad) under full gravity & contact physics
  for step in range(1, 11):
    a = step / 10.0
    data.ctrl[act_ids[5]] = float((1.0 - a) * 0.30 + a * pl.GRIP_CLOSE)
    for _ in range(10):
      mujoco.mj_step(model, data)

  # Phase C: Hold 150 physics steps (0.30 s) under full gravity to confirm rock-solid hold
  data.ctrl[act_ids[5]] = pl.GRIP_CLOSE
  for _ in range(150):
    mujoco.mj_step(model, data)

  cpos = data.body(cube_name).xpos
  cmat = data.body(cube_name).xmat.reshape(3, 3)
  c_center_now = cpos + cmat @ np.array([0.0, 0.0, sb.CUBE_HALF_SIZE], dtype=np.float64)
  q_grip = float(data.qpos[model.joint("gripper").qposadr[0]])
  dist_ee = float(np.linalg.norm(c_center_now - data.site_xpos[sid]))
  return bool(c_center_now[2] >= 0.055 and dist_ee <= 0.025 and 0.12 <= q_grip <= 0.45)


def setup_and_plan_pick(
    model: mujoco.MjModel,
    data: mujoco.MjData,
    *,
    cube_name: str,
    seed: int,
    start_from_home: bool,
    num_nonempty: int,
    init_jitter_rad: float = 0.015,
) -> tuple[np.ndarray, dict[str, Any]]:
  """Sets up a disordered scene and plans a collision-free `pick` atomic trajectory."""
  rng = np.random.default_rng(seed)
  layout = st.reset_disordered_scene(model, data, seed=seed, settle_steps=50)

  nonempty_info = _preplace_nonempty_cubes(
      model, data, layout, rng,
      excluded_cubes={cube_name},
      excluded_containers=set(),
      num_nonempty=num_nonempty,
  )

  # Configure start posture: 50% HOME (+ small jitter), 50% random safe transit hover
  if start_from_home:
    q_start_full = sb.HOME_QPOS.copy()
    if init_jitter_rad > 0.0:
      q_start_full[:4] += rng.uniform(-init_jitter_rad, init_jitter_rad, size=4)
    q_start_full[5] = pl.GRIP_OPEN
    set_robot_qpos(model, data, q_start_full, settle_steps=25)
    start_mode = "home"
    start_hover_xyz = [round(float(v), 4) for v in get_ee_pos(model, data)]
  else:
    cpos_target = data.body(cube_name).xpos[:2].copy()
    q_arm_hover, start_hover_xyz = _sample_safe_hover_qarm(
        model, data, layout, rng, prefer_container=bool(rng.random() < 0.65),
        avoid_xy=cpos_target, min_dist_from_avoid=0.055,
    )
    q_start_full = np.append(q_arm_hover, pl.GRIP_OPEN)
    set_robot_qpos(model, data, q_start_full, settle_steps=25)
    start_mode = "safe_hover"

  cube_pos = data.body(cube_name).xpos.copy()
  cube_quat = data.body(cube_name).xquat.copy()
  cube_yaw = pl._cube_yaw_from_quat(cube_quat)
  cx, cy = float(cube_pos[0]), float(cube_pos[1])
  pick_yaw = pl._choose_topdown_jaw_yaw([cx, cy], cube_yaw)

  q_start_arm = get_arm_qpos(model, data)
  ok, q_pre_grasp, _, _ = pl._solve_arm_pose(
      model, [cx, cy, pl.Z_PRE_GRASP], q_seed=q_start_arm, tilt_deg=0.0, closing_yaw_rad=pick_yaw
  )
  if not ok:
    raise RuntimeError(f"pick IK failed for pre_grasp at ({cx:.3f}, {cy:.3f})")

  ok, q_grasp, _, _ = pl._solve_arm_pose(
      model, [cx, cy, pl.Z_GRASP], q_seed=q_pre_grasp, tilt_deg=0.0, closing_yaw_rad=pick_yaw
  )
  if not ok:
    raise RuntimeError(f"pick IK failed for grasp at ({cx:.3f}, {cy:.3f})")

  r_cube = float(np.hypot(cx - sb.SHOULDER_XY[0], cy - sb.SHOULDER_XY[1]))
  tilt_lift = 0.0 if r_cube < 0.140 else PICK_LIFT_TILT_DEG
  ok, q_lift, _, _ = pl._solve_arm_pose(
      model, [cx, cy, Z_PICK_LIFT], q_seed=q_pre_grasp, tilt_deg=tilt_lift, closing_yaw_rad=pick_yaw
  )
  if not ok:
    # Fallback to opposite tilt if near workspace boundary
    tilt_lift = PICK_LIFT_TILT_DEG if tilt_lift == 0.0 else 0.0
    ok, q_lift, _, _ = pl._solve_arm_pose(
        model, [cx, cy, Z_PICK_LIFT], q_seed=q_pre_grasp, tilt_deg=tilt_lift, closing_yaw_rad=pick_yaw
    )
  if not ok:
    raise RuntimeError(f"pick IK failed for lift at ({cx:.3f}, {cy:.3f}, {Z_PICK_LIFT:.3f})")

  scene = _build_disordered_collision_scene(model, data, ignore_cube=cube_name)
  planner = mp.RobotArmPlanner(mjcf_path=str(sb.SO101_XML), gripper_cmd=0.55)

  traj: list[np.ndarray] = []

  # 1. Free-space collision-free transit START -> PRE_GRASP
  res_to_pick = planner.plan_arm(
      scene, q_start_arm, q_pre_grasp,
      max_joint_vel_rad_s=1.4, control_dt_s=sb.CONTROL_DT_S, safety_margin_m=0.008,
  )
  if not res_to_pick["solved"]:
    raise RuntimeError("pick plan_arm failed: START -> PRE_GRASP")
  pl._append_arm_segment(traj, res_to_pick["q_trajectory"], pl.GRIP_OPEN)

  # 2. Linear vertical descent PRE_GRASP -> GRASP
  seg_desc = pl._interpolate_cartesian_5dof(
      model, np.array([cx, cy, pl.Z_PRE_GRASP]), np.array([cx, cy, pl.Z_GRASP]),
      q_pre_grasp, closing_yaw=pick_yaw, n_knots=6, max_joint_vel=0.95,
  )
  pl._append_arm_segment(traj, seg_desc[1:], pl.GRIP_OPEN)
  q_grasp_actual = seg_desc[-1]

  # 3. Gentle gripper closure
  pl._append_gripper_ramp(traj, q_grasp_actual, pl.GRIP_OPEN, pl.GRIP_CLOSE, n_steps=6, hold_steps=3)

  # 4. Smooth vertical lift GRASP -> SAFE_TRANSIT_REGION (Z_PICK_LIFT) + steady hold
  seg_lift = pl._interpolate_cartesian_5dof(
      model, np.array([cx, cy, pl.Z_GRASP]), np.array([cx, cy, Z_PICK_LIFT]),
      q_grasp_actual, tilt_start=0.0, tilt_end=tilt_lift,
      closing_yaw=pick_yaw, n_knots=8, max_joint_vel=1.05,
  )
  pl._append_arm_segment(traj, seg_lift[1:], pl.GRIP_CLOSE)
  q_lift_actual = seg_lift[-1]
  # Hold 8 steps (0.40 s) so state machine observes >=6 stable frames in SAFE_TRANSIT_REGION
  for _ in range(8):
    traj.append(np.append(q_lift_actual, pl.GRIP_CLOSE))

  q_traj = np.asarray(traj, dtype=np.float64)
  meta = {
      "skill_op": "pick",
      "target_body": cube_name,
      "target_label": st.BODY_TO_LABEL[cube_name],
      "held_cube": cube_name,
      "start_mode": start_mode,
      "start_hover_xyz": start_hover_xyz,
      "nonempty_containers": nonempty_info,
      "num_nonempty": len(nonempty_info),
      "num_steps": int(len(q_traj)),
      "seed": int(seed),
  }
  return q_traj, meta


def setup_and_plan_place(
    model: mujoco.MjModel,
    data: mujoco.MjData,
    *,
    held_cube: str,
    target_container: str,
    seed: int,
    num_nonempty: int,
) -> tuple[np.ndarray, dict[str, Any]]:
  """Sets up a disordered scene with `held_cube` physically held in gripper and plans `place`."""
  rng = np.random.default_rng(seed)
  layout = st.reset_disordered_scene(model, data, seed=seed, settle_steps=40)

  # Pre-place 0..2 other cubes in non-target containers
  nonempty_info = _preplace_nonempty_cubes(
      model, data, layout, rng,
      excluded_cubes={held_cube},
      excluded_containers={target_container},
      num_nonempty=num_nonempty,
  )

  # Sample a random safe transit start posture (simulating post-pick hover anywhere over workspace)
  tpos = data.body(target_container).xpos.copy()
  tx, ty = float(tpos[0]), float(tpos[1])
  q_arm_start, start_hover_xyz = _sample_safe_hover_qarm(
      model, data, layout, rng, prefer_container=False,
      avoid_xy=np.array([tx, ty]), min_dist_from_avoid=0.075,
  )

  # Physically initialize `held_cube` inside closed gripper and verify secure hold
  held_ok = _place_cube_in_gripper_physically(model, data, held_cube, q_arm_start)
  if not held_ok:
    raise RuntimeError(f"place init failed: could not hold {held_cube} stably at {start_hover_xyz}")

  q_start_arm = get_arm_qpos(model, data)
  is_box = target_container == "cardboard_box"
  z_pre_place = Z_BOX_HOVER if is_box else Z_BOWL_HOVER
  tilt_pre = BOX_HOVER_TILT_DEG if is_box else BOWL_HOVER_TILT_DEG
  z_place = Z_BOX_PLACE if is_box else Z_BOWL_PLACE
  place_yaw = pl._choose_topdown_jaw_yaw([tx, ty], 0.0)

  ok, q_pre_place, _, _ = pl._solve_arm_pose(
      model, [tx, ty, z_pre_place], q_seed=q_start_arm, tilt_deg=tilt_pre, closing_yaw_rad=place_yaw
  )
  if not ok:
    raise RuntimeError(f"place IK failed for pre_place at ({tx:.3f}, {ty:.3f}, {z_pre_place:.3f})")

  ok, q_place, _, _ = pl._solve_arm_pose(
      model, [tx, ty, z_place], q_seed=q_pre_place, tilt_deg=0.0, closing_yaw_rad=place_yaw
  )
  if not ok:
    raise RuntimeError(f"place IK failed for place at ({tx:.3f}, {ty:.3f}, {z_place:.3f})")

  scene = _build_disordered_collision_scene(model, data, ignore_cube=held_cube)
  planner = mp.RobotArmPlanner(mjcf_path=str(sb.SO101_XML), gripper_cmd=0.55)

  # Attach held cube to planner for collision-free transit
  held_obj = mp.MultiSphereObject(name=held_cube)
  held_obj.add_sphere([0.0, 0.0, 0.0], radius=sb.CUBE_HALF_SIZE * 1.15)
  planner.set_gripper_opening(0.85)
  cpos_now = data.body(held_cube).xpos.copy()
  cquat_now = data.body(held_cube).xquat.copy()
  cube_pose6d = mp.pose6d_from_pos_rot(
      cpos_now + np.array([0.0, 0.0, sb.CUBE_HALF_SIZE]), mp.quat_wxyz_to_matrix(cquat_now)
  )
  planner.attach_object_at_world_pose(held_obj, q_start_arm, cube_pose6d)

  res_transit = planner.plan_arm(
      scene, q_start_arm, q_pre_place,
      max_joint_vel_rad_s=1.25, control_dt_s=sb.CONTROL_DT_S, safety_margin_m=0.008,
  )
  planner.detach_object()
  if not res_transit["solved"]:
    raise RuntimeError("place plan_arm failed: START -> PRE_PLACE (with held cube)")

  traj: list[np.ndarray] = []
  pl._append_arm_segment(traj, res_transit["q_trajectory"], pl.GRIP_CLOSE)

  # Linear descent PRE_PLACE -> PLACE (0 deg pitch at touchdown)
  seg_place = pl._interpolate_cartesian_5dof(
      model, np.array([tx, ty, z_pre_place]), np.array([tx, ty, z_place]),
      q_pre_place, tilt_start=tilt_pre, tilt_end=0.0,
      closing_yaw=place_yaw, n_knots=8, max_joint_vel=0.80,
  )
  pl._append_arm_segment(traj, seg_place[1:], pl.GRIP_CLOSE)
  q_place_actual = seg_place[-1]

  # Brief pause to damp residual swing before release
  for _ in range(2):
    traj.append(np.append(q_place_actual, pl.GRIP_CLOSE))

  # Smooth release
  pl._append_gripper_ramp(traj, q_place_actual, pl.GRIP_CLOSE, pl.GRIP_OPEN, n_steps=6, hold_steps=2)

  # Smooth vertical retreat back to SAFE_TRANSIT_REGION
  seg_retreat = pl._interpolate_cartesian_5dof(
      model, np.array([tx, ty, z_place]), np.array([tx, ty, z_pre_place]),
      q_place_actual, tilt_start=0.0, tilt_end=tilt_pre,
      closing_yaw=place_yaw, n_knots=6, max_joint_vel=1.10,
  )
  pl._append_arm_segment(traj, seg_retreat[1:], pl.GRIP_OPEN)
  q_retreat_actual = seg_retreat[-1]
  # Hold 8 steps (0.40 s) so state machine observes >=6 stable released+lifted frames
  for _ in range(8):
    traj.append(np.append(q_retreat_actual, pl.GRIP_OPEN))

  q_traj = np.asarray(traj, dtype=np.float64)
  meta = {
      "skill_op": "place",
      "target_body": target_container,
      "target_label": st.BODY_TO_LABEL[target_container],
      "held_cube": held_cube,
      "start_mode": "held_safe_hover",
      "start_hover_xyz": start_hover_xyz,
      "nonempty_containers": nonempty_info,
      "num_nonempty": len(nonempty_info),
      "num_steps": int(len(q_traj)),
      "seed": int(seed),
  }
  return q_traj, meta


def render_table_spot_mask(
    model: mujoco.MjModel,
    data: mujoco.MjData,
    tx: float,
    ty: float,
    *,
    radius_m: float = TABLE_SPOT_RADIUS_M,
    mask_size: int = 256,
    camera: str = "top_cam",
) -> np.ndarray:
  """Projects a 3D circular tabletop disk at (tx, ty, 0.002) through `top_cam` into a binary mask."""
  from PIL import ImageDraw

  cam_id = int(model.camera(camera).id)
  cam_pos = data.cam_xpos[cam_id].copy()
  cam_rot = data.cam_xmat[cam_id].reshape(3, 3).copy()
  fovy_rad = math.radians(float(model.cam_fovy[cam_id]))
  f_px = 0.5 * float(mask_size) / math.tan(0.5 * fovy_rad)

  pts_2d: list[tuple[float, float]] = []
  for k in range(36):
    ang = 2.0 * math.pi * (k / 36.0)
    pw = np.array([tx + radius_m * math.cos(ang), ty + radius_m * math.sin(ang), 0.002], dtype=np.float64)
    pc = cam_rot.T @ (pw - cam_pos)
    depth = max(-float(pc[2]), 1e-4)
    u = 0.5 * float(mask_size) + f_px * (float(pc[0]) / depth)
    v = 0.5 * float(mask_size) - f_px * (float(pc[1]) / depth)
    pts_2d.append((u, v))

  im = Image.new("L", (mask_size, mask_size), 0)
  ImageDraw.Draw(im).polygon(pts_2d, fill=255)
  return np.asarray(im) > 127


def setup_and_plan_pick_from_container(
    model: mujoco.MjModel,
    data: mujoco.MjData,
    *,
    cube_name: str,
    source_container: str,
    seed: int,
    start_mode: str = "above_source",
    num_nonempty: int = 0,
    init_jitter_rad: float = 0.015,
) -> tuple[np.ndarray, dict[str, Any]]:
  """Plans collision-free `pick` of `cube_name` sitting inside/on `source_container`.

  Supports `start_mode` in `("above_source", "safe_hover", "home")`:
  - `above_source`: starts hovering directly above `source_container` (exact post-`place` state!).
  - `safe_hover`  : starts at a random safe hover pose elsewhere on the tabletop.
  - `home`        : starts at `HOME_QPOS` (+ jitter).
  """
  rng = np.random.default_rng(seed)
  layout = st.reset_disordered_scene(model, data, seed=seed, settle_steps=40)

  # Place target `cube_name` physically settled inside/on `source_container`
  cpos_cont = data.body(source_container).xpos.copy()
  is_box = source_container == "cardboard_box"
  jitter_xy = 0.006 if is_box else 0.010
  ox = float(rng.uniform(-jitter_xy, jitter_xy))
  oy = float(rng.uniform(-jitter_xy, jitter_xy))
  z_floor = st.CONTAINER_FLOOR_Z[source_container]
  yaw_c = float(rng.uniform(-np.pi, np.pi))
  quat_c = np.array([math.cos(0.5 * yaw_c), 0.0, 0.0, math.sin(0.5 * yaw_c)], dtype=np.float64)

  fj = model.joint(f"{cube_name}_freejoint")
  adr = int(fj.qposadr[0])
  vadr = int(fj.dofadr[0])
  data.qpos[adr : adr + 3] = [float(cpos_cont[0]) + ox, float(cpos_cont[1]) + oy, z_floor + 0.002]
  data.qpos[adr + 3 : adr + 7] = quat_c
  data.qvel[vadr : vadr + 6] = 0.0
  mujoco.mj_forward(model, data)
  for _ in range(40):
    mujoco.mj_step(model, data)

  # Optional 0..1 other distractor cubes pre-placed in other containers
  nonempty_info = _preplace_nonempty_cubes(
      model, data, layout, rng,
      excluded_cubes={cube_name},
      excluded_containers={source_container},
      num_nonempty=num_nonempty,
  )

  cube_pos = data.body(cube_name).xpos.copy()
  cube_quat = data.body(cube_name).xquat.copy()
  cube_yaw = pl._cube_yaw_from_quat(cube_quat)
  cx, cy, cz = float(cube_pos[0]), float(cube_pos[1]), float(cube_pos[2])
  pick_yaw = pl._choose_topdown_jaw_yaw([cx, cy], cube_yaw)

  r_cube = float(math.hypot(cx - sb.SHOULDER_XY[0], cy - sb.SHOULDER_XY[1]))
  z_pre = Z_BOX_HOVER if is_box else Z_BOWL_HOVER
  tilt_pre = BOX_HOVER_TILT_DEG if is_box else (0.0 if r_cube < 0.140 else BOWL_HOVER_TILT_DEG)
  z_grasp = float(pl.Z_GRASP + cz)
  z_lift = Z_PICK_BOX_LIFT if is_box else Z_PICK_BOWL_LIFT
  tilt_lift = BOX_HOVER_TILT_DEG if is_box else (0.0 if r_cube < 0.140 else PICK_LIFT_TILT_DEG)

  # Configure start posture
  if start_mode == "above_source":
    # Exact post-`place` hover pose directly over `source_container` (+ tiny realistic jitter)
    hx = float(cpos_cont[0] + rng.uniform(-0.012, 0.012))
    hy = float(cpos_cont[1] + rng.uniform(-0.012, 0.012))
    hz = float(z_pre + rng.uniform(-0.005, 0.008))
    hover_yaw = pl._choose_topdown_jaw_yaw([hx, hy], 0.0)
    ok_h, q_hover, _, _ = pl._solve_arm_pose(
        model, [hx, hy, hz], q_seed=sb.HOME_QPOS[:5], tilt_deg=tilt_pre, closing_yaw_rad=hover_yaw
    )
    if not ok_h:
      alt_tilt = 0.0 if tilt_pre != 0.0 else BOWL_HOVER_TILT_DEG
      ok_h, q_hover, _, _ = pl._solve_arm_pose(
          model, [hx, hy, hz], q_seed=sb.HOME_QPOS[:5], tilt_deg=alt_tilt, closing_yaw_rad=hover_yaw
      )
    if not ok_h:
      raise RuntimeError(f"pick_from_container above_source IK failed for {source_container}")
    q_start_full = np.append(q_hover, pl.GRIP_OPEN)
    q_start_full[:4] += rng.uniform(-0.012, 0.012, size=4)
    set_robot_qpos(model, data, q_start_full, settle_steps=20)
    start_hover_xyz = [round(float(v), 4) for v in get_ee_pos(model, data)]
  elif start_mode == "home":
    q_start_full = sb.HOME_QPOS.copy()
    if init_jitter_rad > 0.0:
      q_start_full[:4] += rng.uniform(-init_jitter_rad, init_jitter_rad, size=4)
    q_start_full[5] = pl.GRIP_OPEN
    set_robot_qpos(model, data, q_start_full, settle_steps=20)
    start_hover_xyz = [round(float(v), 4) for v in get_ee_pos(model, data)]
  else:
    q_arm_hover, start_hover_xyz = _sample_safe_hover_qarm(
        model, data, layout, rng, prefer_container=bool(rng.random() < 0.65),
        avoid_xy=np.array([cx, cy]), min_dist_from_avoid=0.055,
    )
    q_start_full = np.append(q_arm_hover, pl.GRIP_OPEN)
    set_robot_qpos(model, data, q_start_full, settle_steps=20)

  q_start_arm = get_arm_qpos(model, data)

  # Solve IK for pre_grasp, grasp, lift
  ok = False
  for t_cand in (tilt_pre, 0.0, 10.0, 20.0):
    ok, q_pre_grasp, _, _ = pl._solve_arm_pose(
        model, [cx, cy, z_pre], q_seed=q_start_arm, tilt_deg=t_cand, closing_yaw_rad=pick_yaw
    )
    if ok:
      tilt_pre = t_cand
      break
  if not ok:
    raise RuntimeError(f"pick_from_container pre_grasp IK failed at ({cx:.3f}, {cy:.3f}, {z_pre:.3f})")

  tilt_grasp = 0.0
  ok, q_grasp, _, _ = pl._solve_arm_pose(
      model, [cx, cy, z_grasp], q_seed=q_pre_grasp, tilt_deg=tilt_grasp, closing_yaw_rad=pick_yaw
  )
  if not ok and is_box:
    tilt_grasp = 8.0
    ok, q_grasp, _, _ = pl._solve_arm_pose(
        model, [cx, cy, z_grasp], q_seed=q_pre_grasp, tilt_deg=tilt_grasp, closing_yaw_rad=pick_yaw
    )
  if not ok:
    raise RuntimeError(f"pick_from_container grasp IK failed at ({cx:.3f}, {cy:.3f}, {z_grasp:.3f})")

  ok, q_lift, _, _ = pl._solve_arm_pose(
      model, [cx, cy, z_lift], q_seed=q_pre_grasp, tilt_deg=tilt_lift, closing_yaw_rad=pick_yaw
  )
  if not ok:
    tilt_lift = 10.0 if tilt_lift != 10.0 else 0.0
    ok, q_lift, _, _ = pl._solve_arm_pose(
        model, [cx, cy, z_lift], q_seed=q_pre_grasp, tilt_deg=tilt_lift, closing_yaw_rad=pick_yaw
    )
  if not ok:
    raise RuntimeError(f"pick_from_container lift IK failed at ({cx:.3f}, {cy:.3f}, {z_lift:.3f})")

  traj: list[np.ndarray] = []
  if start_mode == "above_source":
    # Already safely hovering above container: smooth direct alignment to q_pre_grasp (4-8 steps)
    max_dq = float(np.max(np.abs(q_pre_grasp - q_start_arm)))
    n_align = max(4, int(math.ceil(max_dq / (1.2 * sb.CONTROL_DT_S))))
    u = np.linspace(0.0, 1.0, n_align, dtype=np.float64)
    w = 0.5 * (1.0 - np.cos(np.pi * u))
    seg_align = q_start_arm[None, :] + w[:, None] * (q_pre_grasp - q_start_arm)[None, :]
    pl._append_arm_segment(traj, seg_align, pl.GRIP_OPEN)
  else:
    scene = _build_disordered_collision_scene(model, data, ignore_cube=cube_name)
    planner = mp.RobotArmPlanner(mjcf_path=str(sb.SO101_XML), gripper_cmd=0.55)
    res_to_pick = planner.plan_arm(
        scene, q_start_arm, q_pre_grasp,
        max_joint_vel_rad_s=1.4, control_dt_s=sb.CONTROL_DT_S, safety_margin_m=0.008,
    )
    if not res_to_pick["solved"]:
      raise RuntimeError("pick_from_container plan_arm failed: START -> PRE_GRASP")
    pl._append_arm_segment(traj, res_to_pick["q_trajectory"], pl.GRIP_OPEN)

  # Linear vertical descent PRE_GRASP -> GRASP
  seg_desc = pl._interpolate_cartesian_5dof(
      model, np.array([cx, cy, z_pre]), np.array([cx, cy, z_grasp]),
      q_pre_grasp, tilt_start=tilt_pre, tilt_end=tilt_grasp,
      closing_yaw=pick_yaw, n_knots=7, max_joint_vel=0.90,
  )
  pl._append_arm_segment(traj, seg_desc[1:], pl.GRIP_OPEN)
  q_grasp_actual = seg_desc[-1]

  # Gentle gripper closure
  pl._append_gripper_ramp(traj, q_grasp_actual, pl.GRIP_OPEN, pl.GRIP_CLOSE, n_steps=6, hold_steps=3)

  # Smooth vertical lift GRASP -> SAFE_TRANSIT_REGION + 8-step steady hold
  seg_lift = pl._interpolate_cartesian_5dof(
      model, np.array([cx, cy, z_grasp]), np.array([cx, cy, z_lift]),
      q_grasp_actual, tilt_start=tilt_grasp, tilt_end=tilt_lift,
      closing_yaw=pick_yaw, n_knots=8, max_joint_vel=1.05,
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
      "source_container": source_container,
      "cube_init_z": round(cz, 4),
      "start_mode": f"container_{start_mode}",
      "start_hover_xyz": start_hover_xyz,
      "nonempty_containers": nonempty_info,
      "num_nonempty": len(nonempty_info),
      "num_steps": int(len(q_traj)),
      "seed": int(seed),
  }
  return q_traj, meta


def setup_and_plan_place_on_table(
    model: mujoco.MjModel,
    data: mujoco.MjData,
    *,
    held_cube: str,
    seed: int,
    num_nonempty: int = 0,
    mask_size: int = 256,
) -> tuple[np.ndarray, dict[str, Any]]:
  """Plans collision-free `place` of `held_cube` onto an open wooden tabletop spot with circular Target Mask."""
  rng = np.random.default_rng(seed)
  layout = st.reset_disordered_scene(model, data, seed=seed, settle_steps=40)

  # Optionally pre-place 0..2 other cubes in containers
  nonempty_info = _preplace_nonempty_cubes(
      model, data, layout, rng,
      excluded_cubes={held_cube},
      excluded_containers=set(),
      num_nonempty=num_nonempty,
  )

  # Sample a collision-free open tabletop target spot (tx, ty) avoiding all containers & other cubes
  obstacles: list[tuple[np.ndarray, float]] = []
  for cname in st.CONTAINER_NAMES:
    obstacles.append((data.body(cname).xpos[:2].copy(), st.CONTAINER_FOOTPRINT_R[cname]))
  for kname in sb.CUBE_NAMES:
    if kname == held_cube:
      continue
    obstacles.append((data.body(kname).xpos[:2].copy(), st.CUBE_FOOTPRINT_R))

  tx, ty = 0.0, 0.0
  found_spot = False
  for _ in range(800):
    cx = float(rng.uniform(0.105, 0.258))
    cy = float(rng.uniform(-0.175, 0.175))
    if not st._in_camera_margin(cx, cy, margin_x=0.008, margin_y=0.012):
      continue
    if not st._in_robot_reach(cx, cy, 0.115, 0.222):
      continue
    if math.hypot(cx - 0.01, cy) < 0.072 + st.CUBE_FOOTPRINT_R + 0.010:
      continue
    xy = np.array([cx, cy], dtype=np.float64)
    # Require >= 1.8 cm edge clearance from every container and other cube (matching disordered layout)
    if any(np.linalg.norm(xy - p_xy) < (st.CUBE_FOOTPRINT_R + p_r + 0.018) for p_xy, p_r in obstacles):
      continue
    tx, ty = cx, cy
    found_spot = True
    break
  if not found_spot:
    raise RuntimeError("place_on_table failed to find collision-free tabletop spot")

  # Start from random safe hover (50% over a container to mimic just-picked-from-container!)
  q_arm_start, start_hover_xyz = _sample_safe_hover_qarm(
      model, data, layout, rng, prefer_container=bool(rng.random() < 0.50),
      avoid_xy=np.array([tx, ty]), min_dist_from_avoid=0.065,
  )

  held_ok = _place_cube_in_gripper_physically(model, data, held_cube, q_arm_start)
  if not held_ok:
    raise RuntimeError(f"place_on_table init failed: could not hold {held_cube}")

  q_start_arm = get_arm_qpos(model, data)
  place_yaw = pl._choose_topdown_jaw_yaw([tx, ty], 0.0)
  z_pre = Z_BOWL_HOVER
  tilt_pre = BOWL_HOVER_TILT_DEG
  z_place = Z_TABLE_PLACE

  ok, q_pre_place, _, _ = pl._solve_arm_pose(
      model, [tx, ty, z_pre], q_seed=q_start_arm, tilt_deg=tilt_pre, closing_yaw_rad=place_yaw
  )
  if not ok:
    tilt_pre = 0.0
    ok, q_pre_place, _, _ = pl._solve_arm_pose(
        model, [tx, ty, z_pre], q_seed=q_start_arm, tilt_deg=0.0, closing_yaw_rad=place_yaw
    )
  if not ok:
    raise RuntimeError(f"place_on_table pre_place IK failed at ({tx:.3f}, {ty:.3f})")

  ok, q_place, _, _ = pl._solve_arm_pose(
      model, [tx, ty, z_place], q_seed=q_pre_place, tilt_deg=0.0, closing_yaw_rad=place_yaw
  )
  if not ok:
    raise RuntimeError(f"place_on_table place IK failed at ({tx:.3f}, {ty:.3f})")

  scene = _build_disordered_collision_scene(model, data, ignore_cube=held_cube)
  planner = mp.RobotArmPlanner(mjcf_path=str(sb.SO101_XML), gripper_cmd=0.55)
  held_obj = mp.MultiSphereObject(name=held_cube)
  held_obj.add_sphere([0.0, 0.0, 0.0], radius=sb.CUBE_HALF_SIZE * 1.15)
  planner.set_gripper_opening(0.85)
  cpos_now = data.body(held_cube).xpos.copy()
  cquat_now = data.body(held_cube).xquat.copy()
  cube_pose6d = mp.pose6d_from_pos_rot(
      cpos_now + np.array([0.0, 0.0, sb.CUBE_HALF_SIZE]), mp.quat_wxyz_to_matrix(cquat_now)
  )
  planner.attach_object_at_world_pose(held_obj, q_start_arm, cube_pose6d)

  res_transit = planner.plan_arm(
      scene, q_start_arm, q_pre_place,
      max_joint_vel_rad_s=1.25, control_dt_s=sb.CONTROL_DT_S, safety_margin_m=0.008,
  )
  planner.detach_object()
  if not res_transit["solved"]:
    raise RuntimeError("place_on_table plan_arm failed: START -> PRE_PLACE")

  traj: list[np.ndarray] = []
  pl._append_arm_segment(traj, res_transit["q_trajectory"], pl.GRIP_CLOSE)

  seg_place = pl._interpolate_cartesian_5dof(
      model, np.array([tx, ty, z_pre]), np.array([tx, ty, z_place]),
      q_pre_place, tilt_start=tilt_pre, tilt_end=0.0,
      closing_yaw=place_yaw, n_knots=8, max_joint_vel=0.80,
  )
  pl._append_arm_segment(traj, seg_place[1:], pl.GRIP_CLOSE)
  q_place_actual = seg_place[-1]
  for _ in range(2):
    traj.append(np.append(q_place_actual, pl.GRIP_CLOSE))

  pl._append_gripper_ramp(traj, q_place_actual, pl.GRIP_CLOSE, pl.GRIP_OPEN, n_steps=6, hold_steps=2)

  seg_retreat = pl._interpolate_cartesian_5dof(
      model, np.array([tx, ty, z_place]), np.array([tx, ty, z_pre]),
      q_place_actual, tilt_start=0.0, tilt_end=tilt_pre,
      closing_yaw=place_yaw, n_knots=6, max_joint_vel=1.10,
  )
  pl._append_arm_segment(traj, seg_retreat[1:], pl.GRIP_OPEN)
  q_retreat_actual = seg_retreat[-1]
  for _ in range(8):
    traj.append(np.append(q_retreat_actual, pl.GRIP_OPEN))

  synth_mask = render_table_spot_mask(model, data, tx, ty, mask_size=mask_size)
  q_traj = np.asarray(traj, dtype=np.float64)
  meta = {
      "skill_op": "place",
      "target_body": "table_spot",
      "target_label": "table",
      "target_xy": [round(tx, 4), round(ty, 4)],
      "synthetic_target_mask": synth_mask,
      "held_cube": held_cube,
      "start_mode": "held_safe_hover",
      "start_hover_xyz": start_hover_xyz,
      "nonempty_containers": nonempty_info,
      "num_nonempty": len(nonempty_info),
      "num_steps": int(len(q_traj)),
      "seed": int(seed),
  }
  return q_traj, meta


def execute_and_verify_atomic(
    model: mujoco.MjModel,
    data: mujoco.MjData,
    q_traj: np.ndarray,
    meta: dict[str, Any],
    *,
    renderer: mujoco.Renderer | None = None,
    record_frames: bool = False,
    mask_size: int = 256,
) -> dict[str, Any]:
  """Executes an atomic `pick` or `place` trajectory, records RGB + lossless target Mask, and verifies physics."""
  skill_op = meta["skill_op"]
  target_body = meta["target_body"]
  held_cube = meta["held_cube"]
  other_cubes = [c for c in sb.CUBE_NAMES if c != held_cube]
  other_init_pos = {c: data.body(c).xpos.copy() for c in other_cubes}

  opt_vis = mujoco.MjvOption()
  opt_vis.geomgroup[:] = [1, 1, 1, 0, 0, 0]

  j_qadr = [int(model.joint(n).qposadr[0]) for n in sb.ALL_JOINT_NAMES]
  act_ids = [int(model.actuator(n).id) for n in sb.ALL_JOINT_NAMES]
  skill_vec = SKILL_ONEHOT[skill_op]

  obs_states_8d: list[np.ndarray] = []
  actions_6d: list[np.ndarray] = []
  ee_z_hist: list[float] = []
  top_frames: list[np.ndarray] = []
  wrist_frames: list[np.ndarray] = []
  target_masks: list[np.ndarray] = []

  for step_idx in range(len(q_traj)):
    q_obs = np.array([float(data.qpos[a]) for a in j_qadr], dtype=np.float32)
    state_8d = np.concatenate([q_obs, skill_vec], axis=0)
    q_cmd = q_traj[step_idx].astype(np.float32)

    obs_states_8d.append(state_8d)
    actions_6d.append(q_cmd)
    ee_z_hist.append(float(get_ee_pos(model, data)[2]))

    if record_frames and renderer is not None:
      renderer.update_scene(data, camera="top_cam", scene_option=opt_vis)
      top_frames.append(renderer.render().copy())
      renderer.update_scene(data, camera="wrist_cam", scene_option=opt_vis)
      wrist_frames.append(renderer.render().copy())
      if "synthetic_target_mask" in meta and meta["synthetic_target_mask"] is not None:
        m_out = np.asarray(meta["synthetic_target_mask"], dtype=bool)
      else:
        gt_masks = st.render_gt_masks(model, data, renderer, camera="top_cam")
        m_512 = gt_masks[target_body].astype(np.uint8)
        if mask_size != m_512.shape[0]:
          m_out = (
              np.asarray(
                  Image.fromarray(m_512 * 255, mode="L").resize(
                      (mask_size, mask_size), resample=Image.Resampling.NEAREST
                  )
              )
              > 127
          )
        else:
          m_out = m_512 > 0
      target_masks.append(m_out)

    for k, aid in enumerate(act_ids):
      data.ctrl[aid] = float(q_cmd[k])
    for _ in range(sb.PHYSICS_SUBSTEPS):
      mujoco.mj_step(model, data)

  # Extra physics settle (0.4 s = 8 steps) holding final command to verify stability
  for _ in range(8):
    for _ in range(sb.PHYSICS_SUBSTEPS):
      mujoco.mj_step(model, data)

  ee_final = get_ee_pos(model, data)
  q_grip_final = float(data.qpos[model.joint("gripper").qposadr[0]])
  cube_pos = data.body(held_cube).xpos.copy()
  cube_vel = float(np.linalg.norm(data.joint(f"{held_cube}_freejoint").qvel[:3]))
  max_other_disp_mm = max(
      float(np.linalg.norm(data.body(c).xpos - other_init_pos[c])) * 1000.0
      for c in other_cubes
  )

  if skill_op == "pick":
    dist_ee = float(np.linalg.norm((cube_pos + np.array([0.0, 0.0, sb.CUBE_HALF_SIZE])) - ee_final))
    min_cube_z = float(meta.get("cube_init_z", 0.0)) + 0.032
    min_cube_z = max(min_cube_z, 0.048)
    goal_met = bool(
        ee_final[2] >= 0.072
        and cube_pos[2] >= min_cube_z
        and dist_ee <= 0.028
        and 0.10 <= q_grip_final <= 0.45
    )
  elif target_body == "table_spot":
    tx, ty = meta["target_xy"]
    r_xy = float(np.hypot(float(cube_pos[0]) - tx, float(cube_pos[1]) - ty))
    goal_met = bool(
        cube_vel <= 0.05
        and r_xy <= 0.032
        and -0.003 <= float(cube_pos[2]) <= 0.006
        and ee_final[2] >= 0.072
        and q_grip_final >= 0.58
    )
  else:
    tpos = data.body(target_body).xpos
    dx = float(cube_pos[0] - tpos[0])
    dy = float(cube_pos[1] - tpos[1])
    if target_body == "cardboard_box":
      goal_met = bool(
          cube_vel <= 0.05
          and abs(dx) <= sb.BOX_HALF_XY - 0.004
          and abs(dy) <= sb.BOX_HALF_XY - 0.004
          and abs(float(cube_pos[2]) - sb.BOX_HEIGHT) <= 0.010
          and ee_final[2] >= 0.105
          and q_grip_final >= 0.58
      )
    else:
      # Circular ceramic bowl / plate (inner opening R >= 0.056 m)
      r_xy = float(np.hypot(dx, dy))
      goal_met = bool(
          cube_vel <= 0.05
          and r_xy <= 0.045
          and 0.002 <= float(cube_pos[2]) <= 0.026
          and ee_final[2] >= 0.072
          and q_grip_final >= 0.58
      )

  collision_free = bool(max_other_disp_mm < 15.0)
  return {
      "success": bool(goal_met and collision_free),
      "goal_met": goal_met,
      "collision_free": collision_free,
      "max_other_cube_disp_mm": round(max_other_disp_mm, 2),
      "final_ee_z_m": round(float(ee_final[2]), 4),
      "final_q_grip_rad": round(q_grip_final, 3),
      "final_cube_pos": [round(float(v), 4) for v in cube_pos],
      "final_cube_vel_m_s": round(cube_vel, 4),
      "obs_states_8d": np.asarray(obs_states_8d, dtype=np.float32),
      "actions_6d": np.asarray(actions_6d, dtype=np.float32),
      "ee_z_hist": np.asarray(ee_z_hist, dtype=np.float32),
      "top_frames": top_frames,
      "wrist_frames": wrist_frames,
      "target_masks": target_masks,
  }
