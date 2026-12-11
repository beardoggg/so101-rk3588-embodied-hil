"""SO-ARM101 multi-object tabletop scene builder, kinematics, and task definitions.

Single source of truth shared by:
- sim_plugin.py (MuJoCo Studio live preview & hot-reload)
- Data collection scripts (150 trajectories in LeRobot format at 20 Hz)
- hil_client.py (PC <-> RK3588 async hardware-in-the-loop evaluation)
"""

from __future__ import annotations

import pathlib
from typing import Mapping, Sequence

import mujoco
import numpy as np

ROOT_DIR = pathlib.Path(__file__).resolve().parent
ASSETS_DIR = ROOT_DIR / "assets"
SO101_XML = ASSETS_DIR / "robotstudio_so101" / "so101.xml"
PROPS_DIR = ASSETS_DIR / "props"

# Simulation & control contract (unified across Studio, dataset, and HIL)
TIMESTEP_S = 0.002
CONTROL_HZ = 20
CONTROL_DT_S = 1.0 / CONTROL_HZ  # 0.05 s
PHYSICS_SUBSTEPS = round(CONTROL_DT_S / TIMESTEP_S)  # 25 substeps per 20 Hz step

# Camera contract (aligned with SmolVLA native 512x512 vision encoder)
CAMERA_WIDTH = 512
CAMERA_HEIGHT = 512
CAMERA_NAMES = ("top_cam", "wrist_cam")

# SO-101 joint order (6-DoF = 5-DoF arm + 1-DoF gripper)
ARM_JOINT_NAMES = (
    "shoulder_pan",
    "shoulder_lift",
    "elbow_flex",
    "wrist_flex",
    "wrist_roll",
)
GRIPPER_JOINT_NAME = "gripper"
ALL_JOINT_NAMES = (*ARM_JOINT_NAMES, GRIPPER_JOINT_NAME)

# Ready/home posture: high upright hover so wrist_cam looks down over workspace
# and top_cam sees all cubes, trays, and box unobstructed.
HOME_QPOS = np.array([0.0, -1.45, 0.72, 1.40, -1.5708, 0.55], dtype=np.float64)
GRIPPER_OPEN_RAD = 0.70
GRIPPER_CLOSE_RAD = 0.14

# Language instructions (3 tasks x 50 demos = 150 demos)
TASKS = (
    "pick the red cube and place it into the blue tray",
    "pick the green cube and place it on top of the box",
    "pick the yellow cube and place it into the gray tray",
)

TASK_SPEC = {
    TASKS[0]: {"cube": "red_cube", "target": "blue_tray", "mode": "tray"},
    TASKS[1]: {"cube": "green_cube", "target": "small_box", "mode": "box_top"},
    TASKS[2]: {"cube": "yellow_cube", "target": "gray_tray", "mode": "tray"},
}

# Prop dimensions (meters, matching assets/props/*/model.xml)
CUBE_HALF_SIZE = 0.019  # 3.8 cm cube (within 3-4 cm spec, higher visual token coverage)
CUBE_NAMES = ("red_cube", "green_cube", "yellow_cube")

TRAY_HALF_XY = 0.048  # 9.6 cm outer width
TRAY_INNER_HALF_XY = 0.042  # 8.4 cm inner cavity
TRAY_BOTTOM_TOP_Z = 0.006  # interior floor surface height

BOX_HALF_XY = 0.040  # 8.0 cm x 8.0 cm flat top
BOX_HEIGHT = 0.054  # 5.4 cm height (within 5-6 cm spec)

# Fixed target poses (verified inside SO-101 5-DoF IK envelope)
# Shoulder pivot is at (0.0388, 0.0, 0.1166) in world frame.
SHOULDER_XY = np.array([0.0388, 0.0], dtype=np.float64)
TARGET_POSITIONS = {
    "blue_tray": np.array([0.115, 0.185, 0.0], dtype=np.float64),
    "gray_tray": np.array([0.115, -0.185, 0.0], dtype=np.float64),
    "small_box": np.array([0.262, 0.000, 0.0], dtype=np.float64),
}

# Cube spawn sampling bounds (verified 100% IK reachable & obstacle-free)
SPAWN_X_RANGE = (0.135, 0.240)
SPAWN_Y_RANGE = (-0.135, 0.135)
SPAWN_R_MIN = 0.110  # min distance from shoulder pivot (verified 100% IK reachable)
SPAWN_R_MAX = 0.222  # max distance from shoulder pivot (verified 100% IK reachable across all angles)
MIN_CUBE_CENTER_DIST = 0.072  # >= 1.9x 3.8 cm cube width for clean jaw clearance
TARGET_CLEARANCE_M = 0.022  # edge-to-edge clearance from trays and box

# Localized per-cube spawn zones (+/-3 cm XY perturbation, +/-15 deg yaw) matched to
# SmolVLA's 8x8 frozen SigLIP visual token resolution while keeping all 3 cubes on table.
LOCALIZED_CUBE_ZONES = {
    "red_cube": (0.205, -0.095),
    "green_cube": (0.165, 0.000),
    "yellow_cube": (0.205, 0.095),
}
LOCALIZED_XY_HALF_M = 0.030  # +/- 3.0 cm in X and Y
LOCALIZED_YAW_HALF_RAD = float(np.deg2rad(15.0))  # +/- 15 deg yaw


def _point_clear_of_targets(x: float, y: float) -> bool:
  """Returns True if a cube centered at (x, y) clears all fixed targets."""
  # Keep-out around trays
  for name in ("blue_tray", "gray_tray"):
    tx, ty = TARGET_POSITIONS[name][:2]
    margin = TRAY_HALF_XY + CUBE_HALF_SIZE + TARGET_CLEARANCE_M
    if abs(x - tx) < margin and abs(y - ty) < margin:
      return False
  # Keep-out around small_box
  bx, by = TARGET_POSITIONS["small_box"][:2]
  margin_box = BOX_HALF_XY + CUBE_HALF_SIZE + TARGET_CLEARANCE_M
  if abs(x - bx) < margin_box and abs(y - by) < margin_box:
    return False
  # Radial reachability around shoulder pivot
  r = float(np.hypot(x - SHOULDER_XY[0], y - SHOULDER_XY[1]))
  return SPAWN_R_MIN <= r <= SPAWN_R_MAX


def sample_cube_poses(
    seed: int | np.random.Generator,
    max_attempts: int = 2000,
) -> dict[str, tuple[np.ndarray, np.ndarray]]:
  """Samples non-overlapping tabletop (pos, quat) for red, green, yellow cubes in localized +-3cm zones."""
  rng = seed if isinstance(seed, np.random.Generator) else np.random.default_rng(seed)
  placed: list[np.ndarray] = []
  poses: dict[str, tuple[np.ndarray, np.ndarray]] = {}

  for name in CUBE_NAMES:
    cx, cy = LOCALIZED_CUBE_ZONES[name]
    found = False
    for _ in range(max_attempts):
      x = float(cx + rng.uniform(-LOCALIZED_XY_HALF_M, LOCALIZED_XY_HALF_M))
      y = float(cy + rng.uniform(-LOCALIZED_XY_HALF_M, LOCALIZED_XY_HALF_M))
      if not _point_clear_of_targets(x, y):
        continue
      xy = np.array([x, y], dtype=np.float64)
      if any(np.linalg.norm(xy - prev) < MIN_CUBE_CENTER_DIST for prev in placed):
        continue
      yaw = float(rng.uniform(-LOCALIZED_YAW_HALF_RAD, LOCALIZED_YAW_HALF_RAD))
      quat = np.array([np.cos(0.5 * yaw), 0.0, 0.0, np.sin(0.5 * yaw)], dtype=np.float64)
      # Root body of each cube has bottom at z=0.0 in local frame
      pos = np.array([x, y, 0.0], dtype=np.float64)
      placed.append(xy)
      poses[name] = (pos, quat)
      found = True
      break
    if not found:
      raise RuntimeError(f"Failed to sample collision-free pose for {name}")
  return poses


def watched_asset_paths() -> list[str]:
  """Asset files watched by MuJoCo Studio hot-reload."""
  paths = [str(SO101_XML)]
  for name in (*CUBE_NAMES, "blue_tray", "gray_tray", "small_box"):
    paths.append(str(PROPS_DIR / name / "model.xml"))
  return paths


def _lookat_xyaxes(cam_pos: Sequence[float], target: Sequence[float]) -> list[float]:
  """Computes MuJoCo camera xyaxes looking from cam_pos toward target (+Z up)."""
  p = np.asarray(cam_pos, dtype=np.float64)
  t = np.asarray(target, dtype=np.float64)
  z_axis = p - t  # MuJoCo camera looks along -Z
  z_axis /= np.linalg.norm(z_axis)
  up = np.array([0.0, 0.0, 1.0], dtype=np.float64)
  if abs(float(np.dot(z_axis, up))) > 0.99:
    up = np.array([-1.0, 0.0, 0.0], dtype=np.float64)
  x_axis = np.cross(up, z_axis)
  x_axis /= np.linalg.norm(x_axis)
  y_axis = np.cross(z_axis, x_axis)
  y_axis /= np.linalg.norm(y_axis)
  return [*x_axis.tolist(), *y_axis.tolist()]


def build_scene_spec(
    seed: int = 0,
    cube_poses: Mapping[str, tuple[np.ndarray, np.ndarray]] | None = None,
) -> mujoco.MjSpec:
  """Builds the complete SO-ARM101 multi-object tabletop MjSpec."""
  if cube_poses is None:
    cube_poses = sample_cube_poses(seed)

  spec = mujoco.MjSpec()
  spec.modelname = "so101_multi_object_tabletop"
  spec.compiler.degree = False
  spec.compiler.autolimits = True

  # Physics solver tuned for stable 3.4 cm cube grasping at 20 Hz control (dt=2ms)
  spec.option.timestep = TIMESTEP_S
  spec.option.integrator = mujoco.mjtIntegrator.mjINT_IMPLICITFAST
  spec.option.cone = mujoco.mjtCone.mjCONE_ELLIPTIC
  spec.option.impratio = 10.0
  spec.option.iterations = 30
  spec.option.ls_iterations = 20

  # Visual / offscreen framebuffer config for 512x512 RGB cameras
  spec.visual.global_.offwidth = CAMERA_WIDTH
  spec.visual.global_.offheight = CAMERA_HEIGHT
  spec.visual.quality.shadowsize = 4096
  spec.visual.quality.offsamples = 4
  spec.visual.global_.azimuth = 140.0
  spec.visual.global_.elevation = -28.0
  spec.visual.headlight.diffuse = [0.32, 0.32, 0.32]
  spec.visual.headlight.ambient = [0.24, 0.24, 0.24]
  spec.visual.headlight.specular = [0.05, 0.05, 0.05]
  spec.visual.rgba.haze = [0.12, 0.16, 0.22, 1.0]

  # Skybox & workbench materials
  spec.add_texture(
      name="studio_skybox",
      type=mujoco.mjtTexture.mjTEXTURE_SKYBOX,
      builtin=mujoco.mjtBuiltin.mjBUILTIN_GRADIENT,
      rgb1=[0.78, 0.84, 0.92],
      rgb2=[0.22, 0.26, 0.32],
      width=512,
      height=3072,
  )
  spec.add_texture(
      name="floor_checker",
      type=mujoco.mjtTexture.mjTEXTURE_2D,
      builtin=mujoco.mjtBuiltin.mjBUILTIN_CHECKER,
      mark=mujoco.mjtMark.mjMARK_EDGE,
      rgb1=[0.24, 0.27, 0.31],
      rgb2=[0.19, 0.22, 0.26],
      markrgb=[0.35, 0.38, 0.42],
      width=256,
      height=256,
  )
  floor_mat = spec.add_material(
      name="floor_mat", texrepeat=[8, 8], texuniform=True, reflectance=0.05
  )
  floor_mat.textures[mujoco.mjtTextureRole.mjTEXROLE_RGB] = "floor_checker"

  spec.add_material(
      name="tabletop_mat",
      rgba=[0.74, 0.70, 0.64, 1.0],
      roughness=0.82,
      metallic=0.0,
  )
  spec.add_material(
      name="table_leg_mat",
      rgba=[0.22, 0.24, 0.27, 1.0],
      roughness=0.55,
      metallic=0.3,
  )

  world = spec.worldbody

  # Soft balanced lighting without specular washout
  world.add_light(
      name="key_light",
      pos=[0.35, 0.25, 1.4],
      dir=[-0.15, -0.15, -1.0],
      diffuse=[0.42, 0.42, 0.42],
      specular=[0.08, 0.08, 0.08],
      type=mujoco.mjtLightType.mjLIGHT_DIRECTIONAL,
  )
  world.add_light(
      name="fill_light",
      pos=[-0.3, -0.3, 1.2],
      dir=[0.2, 0.2, -1.0],
      diffuse=[0.18, 0.18, 0.20],
      specular=[0.0, 0.0, 0.0],
      type=mujoco.mjtLightType.mjLIGHT_DIRECTIONAL,
  )

  # Room floor below table
  world.add_geom(
      name="room_floor",
      type=mujoco.mjtGeom.mjGEOM_PLANE,
      pos=[0.0, 0.0, -0.72],
      size=[0.0, 0.0, 0.05],
      material="floor_mat",
      group=0,
  )

  # Workbench table (top surface flush at z = 0.0)
  table = world.add_body(name="workbench_table", pos=[0.18, 0.0, 0.0])
  table.add_geom(
      name="tabletop_visual",
      type=mujoco.mjtGeom.mjGEOM_BOX,
      pos=[0.0, 0.0, -0.02],
      size=[0.38, 0.42, 0.02],
      material="tabletop_mat",
      group=2,
      contype=0,
      conaffinity=0,
      density=0.0,
      mass=0.0,
  )
  table.add_geom(
      name="tabletop_col",
      type=mujoco.mjtGeom.mjGEOM_BOX,
      pos=[0.0, 0.0, -0.02],
      size=[0.38, 0.42, 0.02],
      group=3,
      contype=1,
      conaffinity=1,
      condim=4,
      friction=[0.85, 0.02, 0.005],
      solref=[0.006, 1.0],
      solimp=[0.95, 0.99, 0.001, 0.5, 2.0],
      rgba=[0.20, 0.75, 0.35, 0.40],
  )
  # Decorative table legs (visual-only)
  for lx, ly, lname in (
      (-0.33, -0.37, "leg_bl"),
      (0.33, -0.37, "leg_fl"),
      (-0.33, 0.37, "leg_br"),
      (0.33, 0.37, "leg_fr"),
  ):
    table.add_geom(
        name=f"table_{lname}_visual",
        type=mujoco.mjtGeom.mjGEOM_CYLINDER,
        pos=[lx, ly, -0.38],
        size=[0.022, 0.34, 0.0],
        material="table_leg_mat",
        group=2,
        contype=0,
        conaffinity=0,
        density=0.0,
        mass=0.0,
    )

  # Fixed front-overhead camera (`top_cam`, 512x512 RGB)
  # Tightly zoomed (fovy=36 deg) on workspace + both trays + box to maximize SmolVLA 8x8 visual token resolution
  top_cam_pos = [0.56, 0.0, 0.58]
  top_cam_target = [0.165, 0.0, 0.02]
  world.add_camera(
      name="top_cam",
      pos=top_cam_pos,
      xyaxes=_lookat_xyaxes(top_cam_pos, top_cam_target),
      fovy=36.0,
  )

  # Attach official SO-ARM101 robot at table origin (keeps standard joint & wrist_cam names)
  so101_spec = mujoco.MjSpec.from_file(str(SO101_XML))
  robot_frame = world.add_frame(name="so101_mount", pos=[0.0, 0.0, 0.0])
  spec.attach(so101_spec, frame=robot_frame, prefix="")

  # Attach fixed placement targets (welded to table — no freejoint)
  for target_name, pos in TARGET_POSITIONS.items():
    prop_spec = mujoco.MjSpec.from_file(str(PROPS_DIR / target_name / "model.xml"))
    t_frame = world.add_frame(name=f"{target_name}_frame", pos=pos.tolist())
    spec.attach(prop_spec, frame=t_frame, prefix="")

  # Attach the 3 movable cubes with freejoints
  for cube_name in CUBE_NAMES:
    pos, quat = cube_poses[cube_name]
    cube_spec = mujoco.MjSpec.from_file(str(PROPS_DIR / cube_name / "model.xml"))
    cube_body = cube_spec.worldbody.first_body()
    cube_body.add_freejoint(name=f"{cube_name}_freejoint")
    c_frame = world.add_frame(
        name=f"{cube_name}_frame",
        pos=pos.tolist(),
        quat=quat.tolist(),
    )
    spec.attach(cube_spec, frame=c_frame, prefix="")

  # Add a clean ready keyframe (6 robot joints + 3 x 7 freejoint qpos)
  qpos_home = list(HOME_QPOS)
  for cube_name in CUBE_NAMES:
    pos, quat = cube_poses[cube_name]
    qpos_home.extend(pos.tolist())
    qpos_home.extend(quat.tolist())
  spec.add_key(name="home", qpos=qpos_home, ctrl=HOME_QPOS.tolist())

  return spec


def reset_scene(
    model: mujoco.MjModel,
    data: mujoco.MjData,
    seed: int | np.random.Generator,
    settle_steps: int = 100,
) -> dict[str, tuple[np.ndarray, np.ndarray]]:
  """Resets robot to HOME_QPOS and randomizes the 3 cubes without overlap."""
  mujoco.mj_resetData(model, data)
  for i, jname in enumerate(ALL_JOINT_NAMES):
    j = model.joint(jname)
    data.qpos[j.qposadr[0]] = HOME_QPOS[i]
    data.ctrl[model.actuator(jname).id] = HOME_QPOS[i]

  poses = sample_cube_poses(seed)
  for cube_name, (pos, quat) in poses.items():
    j = model.joint(f"{cube_name}_freejoint")
    adr = int(j.qposadr[0])
    data.qpos[adr : adr + 3] = pos
    data.qpos[adr + 3 : adr + 7] = quat

  data.qvel[:] = 0.0
  mujoco.mj_forward(model, data)
  for _ in range(settle_steps):
    mujoco.mj_step(model, data)
  return poses


def solve_so101_ik(
    model: mujoco.MjModel,
    pos_world: Sequence[float],
    *,
    q_seed: Sequence[float] | None = None,
    tilt_deg: float = 0.0,
    jaw_yaw_rad: float | None = None,
    max_iters: int = 200,
    pos_tol_m: float = 0.002,
    ori_tol_rad: float = 0.08,
    damping: float = 0.02,
) -> tuple[bool, np.ndarray, float, float, float]:
  """Damped least-squares 5-DoF IK for SO-101 `gripperframe`.

  Returns:
    (ok, q_arm_5dof, pos_err_m, ori_err_rad, min_singular_value)
  """
  data = mujoco.MjData(model)
  sid = model.site("gripperframe").id
  arm_j = [model.joint(n) for n in ARM_JOINT_NAMES]
  q_idx = [int(j.qposadr[0]) for j in arm_j]
  dof_idx = [int(j.dofadr[0]) for j in arm_j]
  q_min = np.array([float(j.range[0]) for j in arm_j], dtype=np.float64)
  q_max = np.array([float(j.range[1]) for j in arm_j], dtype=np.float64)

  pos_des = np.asarray(pos_world, dtype=np.float64)[:3]
  phi = float(np.arctan2(pos_des[1] - SHOULDER_XY[1], pos_des[0] - SHOULDER_XY[0]))
  tilt = np.deg2rad(tilt_deg)
  # Approach direction: straight down (tilt=0) or slightly pitched radially outward
  a_des = np.array(
      [np.cos(phi) * np.sin(tilt), np.sin(phi) * np.sin(tilt), -np.cos(tilt)],
      dtype=np.float64,
  )
  a_des /= np.linalg.norm(a_des)

  seeds = []
  if q_seed is not None:
    seeds.append(np.asarray(q_seed, dtype=np.float64)[:5])
  seeds.extend([
      np.array([phi, -0.35, 0.70, 1.00, 0.0], dtype=np.float64),
      np.array([phi, 0.20, 0.65, 0.85, 0.0], dtype=np.float64),
      np.array([phi, -0.75, 0.85, 1.25, 0.0], dtype=np.float64),
      np.array([phi, 0.50, -0.35, 1.35, 0.0], dtype=np.float64),
      np.array([phi, -0.10, 0.25, 1.35, 0.0], dtype=np.float64),
  ])

  jacp = np.zeros((3, model.nv), dtype=np.float64)
  jacr = np.zeros((3, model.nv), dtype=np.float64)
  best = (False, seeds[0].copy(), 1e9, 1e9, 0.0)

  for seed in seeds:
    q = np.clip(seed.copy(), q_min, q_max)
    for _ in range(max_iters):
      data.qpos[:] = model.qpos0
      data.qpos[q_idx] = q
      mujoco.mj_kinematics(model, data)
      mujoco.mj_comPos(model, data)

      r_cur = data.site_xmat[sid].reshape(3, 3)
      e_pos = pos_des - data.site_xpos[sid]
      # In so101.xml, gripperframe +X points along the jaw approach axis
      cur_ax = r_cur[:, 0]
      dot_ax = float(np.clip(np.dot(cur_ax, a_des), -1.0, 1.0))
      e_rot = np.cross(cur_ax, a_des)
      if dot_ax < 0.0:
        e_rot = np.array([0.0, 1.0, 0.0], dtype=np.float64)
      if jaw_yaw_rad is not None:
        yd = np.array([np.cos(jaw_yaw_rad), np.sin(jaw_yaw_rad), 0.0])
        yd -= float(np.dot(yd, a_des)) * a_des
        n_yd = float(np.linalg.norm(yd))
        if n_yd > 1e-6:
          yd /= n_yd
          cur_y = r_cur[:, 1]
          if float(np.dot(cur_y, yd)) < 0.0:
            yd = -yd
          e_rot = e_rot + 0.4 * float(np.dot(np.cross(cur_y, yd), a_des)) * a_des

      p_err = float(np.linalg.norm(e_pos))
      o_err = float(np.arccos(dot_ax))
      if p_err <= pos_tol_m and o_err <= ori_tol_rad:
        mujoco.mj_jacSite(model, data, jacp, jacr, sid)
        svals = np.linalg.svd(jacp[:, dof_idx], compute_uv=False)
        return True, q.copy(), p_err, o_err, float(svals[-1])

      if p_err + 0.05 * o_err < best[2] + 0.05 * best[3]:
        best = (False, q.copy(), p_err, o_err, 0.0)

      mujoco.mj_jacSite(model, data, jacp, jacr, sid)
      J = np.vstack([jacp[:, dof_idx], 0.30 * jacr[:, dof_idx]])
      err = np.concatenate([e_pos, 0.30 * e_rot])
      jjt = J @ J.T + (damping**2) * np.eye(6)
      dq = J.T @ np.linalg.solve(jjt, err)
      step = float(np.max(np.abs(dq)))
      if step > 0.18:
        dq *= 0.18 / step
      q = np.clip(q + dq, q_min, q_max)

  return best


def check_task_success(
    model: mujoco.MjModel,
    data: mujoco.MjData,
    task_text: str,
) -> bool:
  """Evaluates whether the target cube rests cleanly at the instructed target."""
  spec = TASK_SPEC[task_text]
  cube_pos = data.body(spec["cube"]).xpos
  cube_vel = np.linalg.norm(data.joint(f"{spec['cube']}_freejoint").qvel[:3])
  if cube_vel > 0.05:
    return False
  t_pos = TARGET_POSITIONS[spec["target"]]
  dx = abs(float(cube_pos[0] - t_pos[0]))
  dy = abs(float(cube_pos[1] - t_pos[1]))
  if spec["mode"] == "tray":
    return (
        dx <= TRAY_INNER_HALF_XY - 0.005
        and dy <= TRAY_INNER_HALF_XY - 0.005
        and 0.002 <= float(cube_pos[2]) <= 0.025
    )
  # mode == "box_top" (cube root body sits on top of box at z = BOX_HEIGHT)
  return (
      dx <= BOX_HALF_XY - 0.005
      and dy <= BOX_HALF_XY - 0.005
      and abs(float(cube_pos[2]) - BOX_HEIGHT) <= 0.010
  )
