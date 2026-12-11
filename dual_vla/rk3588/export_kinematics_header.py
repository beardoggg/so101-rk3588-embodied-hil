"""Automatically extracts locked SO-ARM101 kinematics and top_cam calibration
from `dual_vla/assets/so101_dual_vla_textured.xml` into a zero-dependency C++17 header:
`dual_vla/rk3588/so101_kinematics_const.hpp`.

Zero manual copy-paste of XML transforms, joint limits, or camera matrices.
"""

from __future__ import annotations

import math
import pathlib
import sys

import mujoco
import numpy as np

RK_DIR = pathlib.Path(__file__).resolve().parent
DUAL_DIR = RK_DIR.parent
ROOT_DIR = DUAL_DIR.parent
for p in (str(ROOT_DIR), str(DUAL_DIR)):
  if p not in sys.path:
    sys.path.insert(0, p)

import planner_atomic as pa  # noqa: E402
import planner_so101 as pl  # noqa: E402
import scene_builder as sb  # noqa: E402
import scene_textured as st  # noqa: E402

OUT_HEADER = RK_DIR / "so101_kinematics_const.hpp"


def _fmt_f64(v: float) -> str:
  return f"{float(v):.17g}"


def _fmt_arr(vals) -> str:
  return "{" + ", ".join(_fmt_f64(x) for x in vals) + "}"


def main() -> None:
  model = st.load_textured_model()
  data = mujoco.MjData(model)
  st.reset_disordered_scene(model, data, seed=20001)
  mujoco.mj_kinematics(model, data)

  # 1. Trace exact body chain from world (0) to gripperframe site's body
  sid = int(model.site("gripperframe").id)
  ee_body = int(model.site_bodyid[sid])
  chain_rev = []
  b = ee_body
  while b != 0:
    chain_rev.append(b)
    b = int(model.body_parentid[b])
  chain = list(reversed(chain_rev))

  arm_joint_ids = [int(model.joint(n).id) for n in sb.ARM_JOINT_NAMES]
  j_body_to_arm_idx = {}
  for arm_idx, jid in enumerate(arm_joint_ids):
    jb = int(model.jnt_bodyid[jid])
    j_body_to_arm_idx[jb] = (arm_idx, jid)

  chain_entries = []
  print("=== SO-ARM101 Kinematic Chain (world -> gripperframe) ===")
  for b_id in chain:
    b_name = mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_BODY, b_id) or f"body_{b_id}"
    b_pos = model.body_pos[b_id].copy()
    b_quat = model.body_quat[b_id].copy()
    if b_id in j_body_to_arm_idx:
      arm_idx, jid = j_body_to_arm_idx[b_id]
      j_name = sb.ARM_JOINT_NAMES[arm_idx]
      j_pos = model.jnt_pos[jid].copy()
      j_axis = model.jnt_axis[jid].copy()
      qadr = int(model.jnt_qposadr[jid])
      j_qpos0 = float(model.qpos0[qadr])
      j_range = model.jnt_range[jid].copy()
    else:
      arm_idx = -1
      j_name = "FIXED"
      j_pos = np.zeros(3, dtype=np.float64)
      j_axis = np.array([0.0, 0.0, 1.0], dtype=np.float64)
      j_qpos0 = 0.0
      j_range = np.array([0.0, 0.0], dtype=np.float64)
    print(
        f"  body={b_name:18s} arm_idx={arm_idx:2d} ({j_name:13s}) "
        f"pos={np.round(b_pos, 5)} quat={np.round(b_quat, 5)} "
        f"jpos={np.round(j_pos, 5)} jaxis={np.round(j_axis, 5)} qpos0={j_qpos0:.5f}"
    )
    chain_entries.append({
        "body_name": b_name,
        "joint_name": j_name,
        "arm_idx": arm_idx,
        "body_pos": b_pos,
        "body_quat": b_quat,
        "jnt_pos": j_pos,
        "jnt_axis": j_axis,
        "jnt_qpos0": j_qpos0,
        "jnt_range": j_range,
    })

  site_pos = model.site_pos[sid].copy()
  site_quat = model.site_quat[sid].copy()
  print(f"  site=gripperframe on {mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_BODY, ee_body)} "
        f"pos={np.round(site_pos, 6)} quat={np.round(site_quat, 6)}")

  q_min = [float(model.jnt_range[jid][0]) for jid in arm_joint_ids]
  q_max = [float(model.jnt_range[jid][1]) for jid in arm_joint_ids]
  print(f"  q_min = {np.round(q_min, 5)}")
  print(f"  q_max = {np.round(q_max, 5)}")

  # 2. Extract locked top_cam intrinsics & extrinsics
  cam_id = int(model.camera("top_cam").id)
  cam_xpos = data.cam_xpos[cam_id].copy()
  cam_xmat = data.cam_xmat[cam_id].reshape(3, 3).copy()
  cam_fovy = float(model.cam_fovy[cam_id])
  print(f"=== top_cam Calibration ===")
  print(f"  cam_xpos = {np.round(cam_xpos, 6)}")
  print(f"  cam_xmat =\n{np.round(cam_xmat, 6)}")
  print(f"  cam_fovy = {cam_fovy:.6f} deg | img = {sb.CAMERA_WIDTH}x{sb.CAMERA_HEIGHT}")

  # 3. Quick Python sanity check of chain FK against MuJoCo across 10 random arm configs
  def qmul(q1, q2):
    w1, x1, y1, z1 = q1
    w2, x2, y2, z2 = q2
    return np.array([
        w1 * w2 - x1 * x2 - y1 * y2 - z1 * z2,
        w1 * x2 + x1 * w2 + y1 * z2 - z1 * y2,
        w1 * y2 - x1 * z2 + y1 * w2 + z1 * x2,
        w1 * z2 + x1 * y2 - y1 * x2 + z1 * w2,
    ], dtype=np.float64)

  def qrot(q, v):
    w, x, y, z = q
    t = 2.0 * np.cross(np.array([x, y, z]), v)
    return v + w * t + np.cross(np.array([x, y, z]), t)

  def q2mat(q):
    w, x, y, z = q
    return np.array([
        [1 - 2 * (y * y + z * z), 2 * (x * y - w * z), 2 * (x * z + w * y)],
        [2 * (x * y + w * z), 1 - 2 * (x * x + z * z), 2 * (y * z - w * x)],
        [2 * (x * z - w * y), 2 * (y * z + w * x), 1 - 2 * (x * x + y * y)],
    ], dtype=np.float64)

  rng = np.random.default_rng(42)
  q_idx = [int(model.joint(n).qposadr[0]) for n in sb.ARM_JOINT_NAMES]
  dof_idx = [int(model.joint(n).dofadr[0]) for n in sb.ARM_JOINT_NAMES]
  max_p_err = 0.0
  max_r_err = 0.0
  max_jp_err = 0.0
  max_jr_err = 0.0
  jacp_mj = np.zeros((3, model.nv), dtype=np.float64)
  jacr_mj = np.zeros((3, model.nv), dtype=np.float64)

  for _ in range(10):
    q5 = rng.uniform(q_min, q_max)
    data.qpos[:] = model.qpos0
    data.qpos[q_idx] = q5
    mujoco.mj_kinematics(model, data)
    mujoco.mj_comPos(model, data)
    mujoco.mj_jacSite(model, data, jacp_mj, jacr_mj, sid)

    p = np.zeros(3, dtype=np.float64)
    q = np.array([1.0, 0.0, 0.0, 0.0], dtype=np.float64)
    j_anchors = [None] * 5
    j_axes = [None] * 5
    for e in chain_entries:
      p0 = p + qrot(q, e["body_pos"])
      q0 = qmul(q, e["body_quat"])
      if e["arm_idx"] >= 0:
        ang = float(q5[e["arm_idx"]]) - e["jnt_qpos0"]
        ax = e["jnt_axis"] / max(np.linalg.norm(e["jnt_axis"]), 1e-12)
        anchor_w = p0 + qrot(q0, e["jnt_pos"])
        q_rot = np.array([math.cos(0.5 * ang), *(math.sin(0.5 * ang) * ax)], dtype=np.float64)
        q = qmul(q0, q_rot)
        p = anchor_w - qrot(q, e["jnt_pos"])
        j_anchors[e["arm_idx"]] = anchor_w
        j_axes[e["arm_idx"]] = qrot(q, ax)
      else:
        p, q = p0, q0

    ee_p = p + qrot(q, site_pos)
    ee_q = qmul(q, site_quat)
    ee_R = q2mat(ee_q)

    jp = np.zeros((3, 5), dtype=np.float64)
    jr = np.zeros((3, 5), dtype=np.float64)
    for k in range(5):
      jp[:, k] = np.cross(j_axes[k], ee_p - j_anchors[k])
      jr[:, k] = j_axes[k]

    max_p_err = max(max_p_err, float(np.linalg.norm(ee_p - data.site_xpos[sid])))
    max_r_err = max(max_r_err, float(np.max(np.abs(ee_R - data.site_xmat[sid].reshape(3, 3)))))
    max_jp_err = max(max_jp_err, float(np.max(np.abs(jp - jacp_mj[:, dof_idx]))))
    max_jr_err = max(max_jr_err, float(np.max(np.abs(jr - jacr_mj[:, dof_idx]))))

  print(f"=== Self-Check vs MuJoCo (10 random q5) ===")
  print(f"  max_pos_err = {max_p_err:.3e} m | max_rot_err = {max_r_err:.3e}")
  print(f"  max_jacp_err = {max_jp_err:.3e} | max_jacr_err = {max_jr_err:.3e}")
  assert max_p_err < 1e-12 and max_r_err < 1e-12 and max_jp_err < 1e-12 and max_jr_err < 1e-12, "FK/Jac mismatch!"

  # 4. Emit pure C++17 header (zero external deps)
  lines = [
      "// AUTO-GENERATED by dual_vla/rk3588/export_kinematics_header.py",
      "// Source XML: dual_vla/assets/so101_dual_vla_textured.xml (LOCKED v2 scene)",
      "// Do NOT hand-edit numeric constants; re-run export_kinematics_header.py if XML changes.",
      "#pragma once",
      "",
      "#include <array>",
      "#include <cmath>",
      "",
      "namespace so101_kin {",
      "",
      "struct ChainLink {",
      "  int arm_joint_idx;                 // -1 for fixed link, 0..4 for SO-101 arm hinge joints",
      "  std::array<double, 3> body_pos;    // local translation relative to parent body (m)",
      "  std::array<double, 4> body_quat;   // local quaternion [w, x, y, z] relative to parent body",
      "  std::array<double, 3> jnt_pos;     // hinge anchor in body local frame (m)",
      "  std::array<double, 3> jnt_axis;    // unit hinge axis in body local frame",
      "  double jnt_qpos0;                  // MuJoCo qpos0 reference angle (rad)",
      "};",
      "",
      f"constexpr int kNumArmJoints = {len(sb.ARM_JOINT_NAMES)};",
      f"constexpr int kNumChainLinks = {len(chain_entries)};",
      "",
      "// Joint order: shoulder_pan(0), shoulder_lift(1), elbow_flex(2), wrist_flex(3), wrist_roll(4)",
      f"constexpr std::array<double, 5> kJointMin = {_fmt_arr(q_min)};",
      f"constexpr std::array<double, 5> kJointMax = {_fmt_arr(q_max)};",
      "",
      "constexpr std::array<ChainLink, kNumChainLinks> kArmChain = {{",
  ]
  for e in chain_entries:
    ax = e["jnt_axis"] / max(np.linalg.norm(e["jnt_axis"]), 1e-12)
    lines.append(
        f"    // body: {e['body_name']} | joint: {e['joint_name']}"
    )
    lines.append(
        f"    {{{e['arm_idx']}, {_fmt_arr(e['body_pos'])}, {_fmt_arr(e['body_quat'])}, "
        f"{_fmt_arr(e['jnt_pos'])}, {_fmt_arr(ax)}, {_fmt_f64(e['jnt_qpos0'])}}},"
    )
  lines += [
      "}};",
      "",
      "// End-effector site `gripperframe` offset on last chain link (`gripper`)",
      f"constexpr std::array<double, 3> kEeSitePos = {_fmt_arr(site_pos)};",
      f"constexpr std::array<double, 4> kEeSiteQuat = {_fmt_arr(site_quat)};",
      "",
      "// Locked `top_cam` camera calibration (world frame, MuJoCo convention: +X right, +Y up, -Z forward)",
      f"constexpr int kTopCamWidth = {int(sb.CAMERA_WIDTH)};",
      f"constexpr int kTopCamHeight = {int(sb.CAMERA_HEIGHT)};",
      f"constexpr double kTopCamFovyDeg = {_fmt_f64(cam_fovy)};",
      f"constexpr std::array<double, 3> kTopCamPos = {_fmt_arr(cam_xpos)};",
      "// Row-major 3x3 rotation matrix `cam_xmat`: columns = [+X_right, +Y_up, +Z_back]",
      f"constexpr std::array<double, 9> kTopCamXmat = {_fmt_arr(cam_xmat.reshape(9))};",
      "",
      "// Shared SO-ARM101 geometry & skill constants (aligned with locked scene_builder / planner_so101 / planner_atomic)",
      f"constexpr std::array<double, 2> kShoulderXY = {_fmt_arr(sb.SHOULDER_XY)};",
      f"constexpr double kControlDtS = {_fmt_f64(sb.CONTROL_DT_S)};",
      f"constexpr double kGripOpen = {_fmt_f64(pl.GRIP_OPEN)};",
      f"constexpr double kGripClose = {_fmt_f64(pl.GRIP_CLOSE)};",
      f"constexpr double kJawZEeOffset = {_fmt_f64(pl.JAW_Z_EE_OFFSET)};",
      f"constexpr double kBoxHeight = {_fmt_f64(sb.BOX_HEIGHT)};",
      f"constexpr double kZGrasp = {_fmt_f64(pl.Z_GRASP)};",
      f"constexpr double kZPickLift = {_fmt_f64(pa.Z_PICK_LIFT)};",
      f"constexpr double kZPickBowlLift = {_fmt_f64(pa.Z_PICK_BOWL_LIFT)};",
      f"constexpr double kZPickBoxLift = {_fmt_f64(pa.Z_PICK_BOX_LIFT)};",
      f"constexpr double kPickLiftTiltDeg = {_fmt_f64(pa.PICK_LIFT_TILT_DEG)};",
      f"constexpr double kZBowlHover = {_fmt_f64(pa.Z_BOWL_HOVER)};",
      f"constexpr double kBowlHoverTiltDeg = {_fmt_f64(pa.BOWL_HOVER_TILT_DEG)};",
      f"constexpr double kZBoxHover = {_fmt_f64(pa.Z_BOX_HOVER)};",
      f"constexpr double kBoxHoverTiltDeg = {_fmt_f64(pa.BOX_HOVER_TILT_DEG)};",
      f"constexpr double kZBowlPlace = {_fmt_f64(pa.Z_BOWL_PLACE)};",
      f"constexpr double kZTablePlace = {_fmt_f64(pa.Z_TABLE_PLACE)};",
      f"constexpr double kZBoxPlace = {_fmt_f64(pa.Z_BOX_PLACE)};",
      "",
      "// Support surface floor heights & calibrated 2D mask centroid Z offsets (m)",
      "constexpr double kSupportBaseTable = 0.000;",
      "constexpr double kSupportBaseBowl = 0.006;",
      "constexpr double kSupportBasePlate = 0.006;",
      f"constexpr double kSupportBaseBox = {_fmt_f64(sb.BOX_HEIGHT)};",
      "constexpr double kCubeCentroidZOffset = 0.0205;",
      "constexpr double kBowlCentroidZOffset = 0.0180;",
      "constexpr double kPlateCentroidZOffset = 0.0125;",
      "constexpr double kBoxCentroidZOffset = 0.0270;",
      "",
      "}  // namespace so101_kin",
      "",
  ]

  OUT_HEADER.write_text("\n".join(lines), encoding="utf-8", newline="\n")
  print(f"[OK] Wrote {OUT_HEADER} ({OUT_HEADER.stat().st_size} bytes)")


if __name__ == "__main__":
  main()
