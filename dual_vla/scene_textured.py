"""DualVLA-Edge realistic MuJoCo scene utilities: disordered layout & GT segmentation masks.

Supports the refined v2 containers (`blue_bowl`, `white_plate`, `cardboard_box`)
and 3 beveled wooden cubes (`red_cube`, `green_cube`, `yellow_cube`), strictly isolated
under `dual_vla/`.
"""

from __future__ import annotations

import pathlib
import sys
from typing import Sequence

import mujoco
import numpy as np

DUAL_DIR = pathlib.Path(__file__).resolve().parent
ROOT_DIR = DUAL_DIR.parent
if str(ROOT_DIR) not in sys.path:
  sys.path.insert(0, str(ROOT_DIR))

import scene_builder as sb  # noqa: E402

TEXTURED_XML = DUAL_DIR / "assets" / "so101_dual_vla_textured.xml"

CONTAINER_NAMES = ("blue_bowl", "white_plate", "cardboard_box")
ALL_PROP_NAMES = (*sb.CUBE_NAMES, *CONTAINER_NAMES)

# Natural open-vocabulary label mapping for DualVLA-Edge System 2B
BODY_TO_LABEL = {
    "red_cube": "red cube",
    "green_cube": "green cube",
    "yellow_cube": "yellow cube",
    "blue_bowl": "blue bowl",
    "white_plate": "white plate",
    "cardboard_box": "cardboard box",
}
LABEL_TO_BODY = {v: k for k, v in BODY_TO_LABEL.items()}

# Container outer radii (for non-overlapping layout sampling)
CONTAINER_FOOTPRINT_R = {
    "blue_bowl": 0.064,      # D = 12.6 cm bowl
    "white_plate": 0.068,    # D = 13.4 cm ceramic plate
    "cardboard_box": 0.058,  # 8.0 x 8.0 cm box half-diagonal
}
CUBE_FOOTPRINT_R = 0.028  # 3.8 cm cube half-diagonal

# Interior floor Z for pre-placing cubes inside/on containers
CONTAINER_FLOOR_Z = {
    "blue_bowl": 0.007,
    "white_plate": 0.007,
    "cardboard_box": sb.BOX_HEIGHT + 0.001,
}

# Disordered full-tabletop sampling ranges inside SO-101 5-DoF IK reach & top_cam FOV
CONTAINER_R_BOUNDS = {
    "blue_bowl": (0.140, 0.228),
    "white_plate": (0.142, 0.228),
    "cardboard_box": (0.145, 0.232),
}
CUBE_R_BOUNDS = (0.112, 0.222)


def load_textured_model() -> mujoco.MjModel:
  """Loads the DualVLA-Edge realistic MuJoCo model."""
  if not TEXTURED_XML.exists():
    raise FileNotFoundError(
        f"Textured XML not found: {TEXTURED_XML}. Run `dual_vla/build_textured_scene.py` first."
    )
  return mujoco.MjModel.from_xml_path(str(TEXTURED_XML))


def _in_camera_margin(x: float, y: float, margin_x: float = 0.0, margin_y: float = 0.0) -> bool:
  """World-XY frustum check keeping every prop cleanly inside top_cam 512x512 borders."""
  y_lim = 0.225 - 0.18 * max(0.0, x - 0.10) - margin_y
  return (0.095 + margin_x) <= x <= (0.275 - margin_x) and (-y_lim) <= y <= y_lim


def _in_robot_reach(x: float, y: float, r_min: float, r_max: float) -> bool:
  r = float(np.hypot(x - sb.SHOULDER_XY[0], y - sb.SHOULDER_XY[1]))
  ang = float(np.arctan2(y - sb.SHOULDER_XY[1], x - sb.SHOULDER_XY[0]))
  return r_min <= r <= r_max and abs(ang) <= np.deg2rad(76.0)


def sample_disordered_layout(
    seed: int | np.random.Generator,
    *,
    max_layout_tries: int = 400,
    container_clearance: float = 0.015,
    cube_clearance: float = 0.017,
) -> dict[str, tuple[np.ndarray, np.ndarray]]:
  """Samples a collision-free, fully disordered tabletop layout for all 3 containers + 3 cubes."""
  rng = seed if isinstance(seed, np.random.Generator) else np.random.default_rng(seed)

  for _ in range(max_layout_tries):
    placed: list[tuple[np.ndarray, float]] = []
    layout: dict[str, tuple[np.ndarray, np.ndarray]] = {}
    ok = True

    c_order = list(CONTAINER_NAMES)
    rng.shuffle(c_order)
    for cname in c_order:
      r_min, r_max = CONTAINER_R_BOUNDS[cname]
      rad = CONTAINER_FOOTPRINT_R[cname]
      found = False
      for _ in range(450):
        x = float(rng.uniform(0.100, 0.268))
        y = float(rng.uniform(-0.175, 0.175))
        if not _in_camera_margin(x, y, margin_x=0.008, margin_y=rad + 0.003):
          continue
        if not _in_robot_reach(x, y, r_min, r_max):
          continue
        if np.hypot(x - 0.01, y) < 0.072 + rad:
          continue
        xy = np.array([x, y], dtype=np.float64)
        if any(np.linalg.norm(xy - p_xy) < (rad + p_r + container_clearance) for p_xy, p_r in placed):
          continue
        yaw = float(rng.uniform(-np.deg2rad(25.0), np.deg2rad(25.0)))
        quat = np.array([np.cos(0.5 * yaw), 0.0, 0.0, np.sin(0.5 * yaw)], dtype=np.float64)
        placed.append((xy, rad))
        layout[cname] = (np.array([x, y, 0.0], dtype=np.float64), quat)
        found = True
        break
      if not found:
        ok = False
        break

    if not ok:
      continue

    k_order = list(sb.CUBE_NAMES)
    rng.shuffle(k_order)
    for kname in k_order:
      found = False
      for _ in range(450):
        x = float(rng.uniform(0.100, 0.265))
        y = float(rng.uniform(-0.185, 0.185))
        if not _in_camera_margin(x, y, margin_x=0.005, margin_y=0.005):
          continue
        if not _in_robot_reach(x, y, CUBE_R_BOUNDS[0], CUBE_R_BOUNDS[1]):
          continue
        if np.hypot(x - 0.01, y) < 0.072 + CUBE_FOOTPRINT_R + 0.010:
          continue
        xy = np.array([x, y], dtype=np.float64)
        if any(np.linalg.norm(xy - p_xy) < (CUBE_FOOTPRINT_R + p_r + cube_clearance) for p_xy, p_r in placed):
          continue
        yaw = float(rng.uniform(-np.pi, np.pi))
        quat = np.array([np.cos(0.5 * yaw), 0.0, 0.0, np.sin(0.5 * yaw)], dtype=np.float64)
        placed.append((xy, CUBE_FOOTPRINT_R))
        layout[kname] = (np.array([x, y, 0.0], dtype=np.float64), quat)
        found = True
        break
      if not found:
        ok = False
        break

    if ok:
      return layout

  raise RuntimeError("Failed to sample collision-free disordered tabletop layout")


def reset_disordered_scene(
    model: mujoco.MjModel,
    data: mujoco.MjData,
    seed: int | np.random.Generator,
    *,
    q_init: Sequence[float] | None = None,
    settle_steps: int = 80,
) -> dict[str, tuple[np.ndarray, np.ndarray]]:
  """Applies a disordered layout to both static containers (`model.body_pos/quat`) and freejoint cubes."""
  layout = sample_disordered_layout(seed)

  for cname in CONTAINER_NAMES:
    bid = model.body(cname).id
    pos, quat = layout[cname]
    model.body_pos[bid] = pos
    model.body_quat[bid] = quat

  mujoco.mj_resetData(model, data)

  q_target = sb.HOME_QPOS if q_init is None else np.asarray(q_init, dtype=np.float64)
  for i, jname in enumerate(sb.ALL_JOINT_NAMES):
    j = model.joint(jname)
    data.qpos[j.qposadr[0]] = q_target[i]
    data.ctrl[model.actuator(jname).id] = q_target[i]

  for kname in sb.CUBE_NAMES:
    pos, quat = layout[kname]
    j = model.joint(f"{kname}_freejoint")
    adr = int(j.qposadr[0])
    data.qpos[adr : adr + 3] = pos
    data.qpos[adr + 3 : adr + 7] = quat

  data.qvel[:] = 0.0
  mujoco.mj_forward(model, data)
  for _ in range(settle_steps):
    mujoco.mj_step(model, data)
  return layout


def render_gt_masks(
    model: mujoco.MjModel,
    data: mujoco.MjData,
    renderer: mujoco.Renderer,
    camera: str = "top_cam",
) -> dict[str, np.ndarray]:
  """Extracts exact 2D binary masks {body_name: bool[H, W]} using MuJoCo segmentation rendering."""
  opt_vis = mujoco.MjvOption()
  opt_vis.geomgroup[:] = [1, 1, 1, 0, 0, 0]

  renderer.enable_segmentation_rendering()
  try:
    renderer.update_scene(data, camera=camera, scene_option=opt_vis)
    seg = renderer.render()
  finally:
    renderer.disable_segmentation_rendering()

  geom_ids = seg[..., 0]
  obj_types = seg[..., 1]
  is_geom = obj_types == int(mujoco.mjtObj.mjOBJ_GEOM)

  masks: dict[str, np.ndarray] = {}
  for bname in ALL_PROP_NAMES:
    bid = model.body(bname).id
    body_gids = [
        gid for gid in range(model.ngeom)
        if int(model.geom_bodyid[gid]) == bid and int(model.geom_group[gid]) in (0, 1, 2)
    ]
    if not body_gids:
      masks[bname] = np.zeros(geom_ids.shape, dtype=bool)
    else:
      masks[bname] = is_geom & np.isin(geom_ids, body_gids)

  robot_body_ids = {
      int(model.body(b).id)
      for b in ("base", "shoulder", "upper_arm", "lower_arm", "wrist", "gripper", "camera_mount", "moving_jaw_so101_v1")
  }
  robot_gids = [
      gid for gid in range(model.ngeom)
      if int(model.geom_bodyid[gid]) in robot_body_ids and int(model.geom_group[gid]) in (0, 1, 2)
  ]
  masks["robot_arm"] = is_geom & np.isin(geom_ids, robot_gids)
  return masks
