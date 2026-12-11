"""Sample 20 test frames + 3 disjoint reference frames on refined realistic scene v2.

Saves into `dual_vla/audit_out/yoloe_probe_v2/`:
- `ref_frames/ref_00..02.png` + `ref_masks/ref_00..02.npz`: 3 disjoint layouts (seeds 901..903)
  strictly for extracting zero-shot YOLOE Visual Prompt (SAVPE) embeddings without test leakage.
- `frames/frame_00..19.png` + `gt_masks/frame_00..19.npz`:
  - 00..09: Full disordered layouts (HOME + random safe hover)
  - 10..19: Challenging close-approach / jaw-occlusion poses + 5 non-empty container frames
"""

from __future__ import annotations

import json
import pathlib
import sys

import mujoco
import numpy as np
from PIL import Image

DUAL_DIR = pathlib.Path(__file__).resolve().parent
ROOT_DIR = DUAL_DIR.parent
for p in (str(ROOT_DIR), str(DUAL_DIR)):
  if p not in sys.path:
    sys.path.insert(0, p)

import planner_so101 as pl  # noqa: E402
import scene_builder as sb  # noqa: E402
import scene_textured as st  # noqa: E402

OUT_DIR = DUAL_DIR / "audit_out" / "yoloe_probe_v2"


def _mask_to_xyxy(mask: np.ndarray) -> list[float] | None:
  ys, xs = np.where(mask)
  if len(xs) == 0:
    return None
  return [float(xs.min()), float(ys.min()), float(xs.max()), float(ys.max())]


def main() -> None:
  frames_dir = OUT_DIR / "frames"
  masks_dir = OUT_DIR / "gt_masks"
  ref_frames_dir = OUT_DIR / "ref_frames"
  ref_masks_dir = OUT_DIR / "ref_masks"
  for d in (frames_dir, masks_dir, ref_frames_dir, ref_masks_dir):
    d.mkdir(parents=True, exist_ok=True)

  model = st.load_textured_model()
  data = mujoco.MjData(model)
  renderer = mujoco.Renderer(model, height=sb.CAMERA_HEIGHT, width=sb.CAMERA_WIDTH)
  opt_vis = mujoco.MjvOption()
  opt_vis.geomgroup[:] = [1, 1, 1, 0, 0, 0]

  j_qadr = [int(model.joint(n).qposadr[0]) for n in sb.ALL_JOINT_NAMES]
  act_ids = [int(model.actuator(n).id) for n in sb.ALL_JOINT_NAMES]

  # 1. Sample 3 disjoint reference frames for SAVPE Visual Prompting
  ref_rows = []
  for ridx, rseed in enumerate((901, 902, 903)):
    st.reset_disordered_scene(model, data, seed=rseed, settle_steps=60)
    renderer.update_scene(data, camera="top_cam", scene_option=opt_vis)
    rgb = renderer.render().copy()
    masks = st.render_gt_masks(model, data, renderer, camera="top_cam")
    ip = ref_frames_dir / f"ref_{ridx:02d}.png"
    mp = ref_masks_dir / f"ref_{ridx:02d}.npz"
    Image.fromarray(rgb).save(ip)
    np.savez_compressed(mp, **{k: v.astype(np.uint8) for k, v in masks.items()})
    bboxes = {k: _mask_to_xyxy(masks[k]) for k in st.ALL_PROP_NAMES}
    ref_rows.append({
        "ref_idx": ridx,
        "seed": rseed,
        "image_path": str(ip),
        "mask_npz_path": str(mp),
        "bboxes": bboxes,
    })
  (OUT_DIR / "ref_meta.json").write_text(json.dumps(ref_rows, indent=2), encoding="utf-8")

  # 2. Sample 20 evaluation frames (10 open disordered + 10 occluded/approach + 5 non-empty containers)
  meta_rows = []
  rng = np.random.default_rng(202699)

  for idx in range(20):
    seed = 7500 + idx * 19
    is_occluded = idx >= 10
    layout = st.reset_disordered_scene(model, data, seed=seed, settle_steps=60)

    pose_desc = "home"
    nonempty_container = None
    approached_cube = None

    if idx >= 15:
      c_name = st.CONTAINER_NAMES[(idx - 15) % len(st.CONTAINER_NAMES)]
      k_name = sb.CUBE_NAMES[(idx - 15) % len(sb.CUBE_NAMES)]
      c_pos, _ = layout[c_name]
      z_place = st.CONTAINER_FLOOR_Z[c_name] + 0.002
      j = model.joint(f"{k_name}_freejoint")
      adr = int(j.qposadr[0])
      data.qpos[adr : adr + 3] = [float(c_pos[0]), float(c_pos[1]), z_place]
      data.qpos[adr + 3 : adr + 7] = [1.0, 0.0, 0.0, 0.0]
      data.qvel[:] = 0.0
      mujoco.mj_forward(model, data)
      for _ in range(50):
        mujoco.mj_step(model, data)
      nonempty_container = {"container": c_name, "cube": k_name}

    if 5 <= idx <= 9:
      hx = float(rng.uniform(0.14, 0.22))
      hy = float(rng.uniform(-0.12, 0.12))
      hz = float(rng.uniform(0.085, 0.110))
      ok, q_arm, _, _ = pl._solve_arm_pose(model, [hx, hy, hz], tilt_deg=10.0)
      if ok:
        q_full = np.append(q_arm, pl.GRIP_OPEN)
        for k, (qa, aid) in enumerate(zip(j_qadr, act_ids)):
          data.qpos[qa] = float(q_full[k])
          data.ctrl[aid] = float(q_full[k])
        data.qvel[:] = 0.0
        mujoco.mj_forward(model, data)
        for _ in range(30):
          mujoco.mj_step(model, data)
        pose_desc = f"safe_hover({hx:.2f},{hy:.2f},{hz:.2f})"
    elif is_occluded:
      cand_cubes = ["yellow_cube", "red_cube", "green_cube", "yellow_cube", "red_cube"]
      target_k = cand_cubes[(idx - 10) % len(cand_cubes)]
      if nonempty_container and nonempty_container["cube"] == target_k:
        target_k = "yellow_cube" if target_k != "yellow_cube" else "green_cube"
      cpos = data.body(target_k).xpos.copy()
      z_tgt = 0.036 if (idx % 2 == 1) else 0.056
      ok, q_arm, _, _ = pl._solve_arm_pose(
          model, [float(cpos[0]), float(cpos[1]), z_tgt], tilt_deg=0.0
      )
      if not ok:
        ok, q_arm, _, _ = pl._solve_arm_pose(
            model, [float(cpos[0]), float(cpos[1]), 0.068], tilt_deg=8.0
        )
      if ok:
        grip = pl.GRIP_OPEN if (idx % 2 == 0) else 0.35
        q_full = np.append(q_arm, grip)
        for k, (qa, aid) in enumerate(zip(j_qadr, act_ids)):
          data.qpos[qa] = float(q_full[k])
          data.ctrl[aid] = float(q_full[k])
        data.qvel[:] = 0.0
        mujoco.mj_forward(model, data)
        for _ in range(15):
          mujoco.mj_step(model, data)
        approached_cube = target_k
        pose_desc = f"approach_{target_k}_z{z_tgt:.3f}"

    renderer.update_scene(data, camera="top_cam", scene_option=opt_vis)
    rgb = renderer.render().copy()
    masks = st.render_gt_masks(model, data, renderer, camera="top_cam")

    img_path = frames_dir / f"frame_{idx:02d}.png"
    npz_path = masks_dir / f"frame_{idx:02d}.npz"
    Image.fromarray(rgb).save(img_path)
    np.savez_compressed(npz_path, **{k: v.astype(np.uint8) for k, v in masks.items()})

    px_counts = {k: int(v.sum()) for k, v in masks.items()}
    meta_rows.append({
        "frame_idx": idx,
        "seed": seed,
        "group": "occluded_approach" if is_occluded else "open_disordered",
        "pose_desc": pose_desc,
        "approached_cube": approached_cube,
        "nonempty_container": nonempty_container,
        "gt_pixel_counts": px_counts,
        "image_path": str(img_path),
        "mask_npz_path": str(npz_path),
    })

  renderer.close()
  (OUT_DIR / "probe_meta.json").write_text(
      json.dumps(meta_rows, indent=2, ensure_ascii=False), encoding="utf-8"
  )
  print(f"[sample_v2] Exported 3 ref frames + 20 eval frames to {OUT_DIR}")
  for r in meta_rows:
    c = r["gt_pixel_counts"]
    print(
        f"  #{r['frame_idx']:02d} [{r['group']:17s}] {r['pose_desc']:28s} | "
        f"px: R={c['red_cube']:4d} G={c['green_cube']:4d} Y={c['yellow_cube']:4d} "
        f"BB={c['blue_bowl']:5d} WP={c['white_plate']:5d} CB={c['cardboard_box']:5d}"
    )


if __name__ == "__main__":
  main()
