"""Procedural realistic OBJ mesh generator for DualVLA-Edge tabletop props.

Generates smooth, UV-mapped OBJ meshes under `dual_vla/assets/meshes/`:
- `beveled_cube.obj`   : 3.8 cm wooden block with 2.2 mm rounded bevels (matches CUBE_HALF_SIZE=0.019)
- `beveled_box.obj`    : 8.0 x 8.0 x 5.4 cm cardboard box with 2.0 mm crisp chamfered edges
- `blue_bowl.obj`      : Matte ceramic bowl (outer D=12.6 cm, inner opening >=11.2 cm, H=2.4 cm)
- `white_plate.obj`    : Matte ceramic plate (outer D=13.4 cm, inner flat >=11.2 cm, H=1.9 cm)

All meshes use smooth vertex normals and clean UV coordinates for high-realism shading.
"""

from __future__ import annotations

import math
import pathlib
import numpy as np


def _write_obj(
    path: pathlib.Path,
    verts: np.ndarray,
    uvs: np.ndarray,
    normals: np.ndarray,
    faces: list[tuple[int, int, int]],
) -> None:
  path.parent.mkdir(parents=True, exist_ok=True)
  lines = [f"# Procedural mesh: {path.name}\n"]
  for v in verts:
    lines.append(f"v {v[0]:.6f} {v[1]:.6f} {v[2]:.6f}\n")
  for uv in uvs:
    lines.append(f"vt {uv[0]:.5f} {uv[1]:.5f}\n")
  for n in normals:
    lines.append(f"vn {n[0]:.6f} {n[1]:.6f} {n[2]:.6f}\n")
  for a, b, c in faces:
    lines.append(f"f {a+1}/{a+1}/{a+1} {b+1}/{b+1}/{b+1} {c+1}/{c+1}/{c+1}\n")
  path.write_text("".join(lines), encoding="utf-8")


def generate_revolved_mesh(
    out_path: pathlib.Path,
    profile_rz: list[tuple[float, float]],
    n_seg: int = 72,
    uv_scale: float = 7.5,
) -> pathlib.Path:
  """Revolves a closed 2D (radius, z) profile around +Z with smooth normals and radial/planar UVs."""
  # Deduplicate near-identical consecutive points & compute smooth 2D profile normals
  pts = np.asarray(profile_rz, dtype=np.float64)
  m = len(pts)
  # Ensure outward-pointing normals assuming CCW profile in (r, z) plane:
  # tangent = (dr, dz) -> outward normal = (dz, -dr)
  prof_n = np.zeros((m, 2), dtype=np.float64)
  for i in range(m):
    p_prev = pts[(i - 1) % m]
    p_next = pts[(i + 1) % m]
    t = p_next - p_prev
    n2 = np.array([t[1], -t[0]], dtype=np.float64)
    nlen = np.linalg.norm(n2)
    prof_n[i] = n2 / max(nlen, 1e-9)

  # Check signed area to ensure outward normals
  area2 = 0.0
  for i in range(m):
    j = (i + 1) % m
    area2 += pts[i, 0] * pts[j, 1] - pts[j, 0] * pts[i, 1]
  if area2 < 0:
    prof_n = -prof_n

  verts = []
  uvs = []
  normals = []
  ring_stride = n_seg + 1

  for i in range(m):
    r, z = float(pts[i, 0]), float(pts[i, 1])
    nr, nz = float(prof_n[i, 0]), float(prof_n[i, 1])
    for s in range(ring_stride):
      ang = 2.0 * math.pi * (s / n_seg)
      ca, sa = math.cos(ang), math.sin(ang)
      x, y = r * ca, r * sa
      verts.append((x, y, z))
      # Smooth radial UV mapped centered around (0.5, 0.5) so top-down ceramic texture has no polar seam
      u = 0.5 + x * uv_scale
      v = 0.5 + y * uv_scale
      uvs.append((u, v))
      if r < 1e-6:
        normals.append((0.0, 0.0, 1.0 if nz >= 0 else -1.0))
      else:
        nx, ny = nr * ca, nr * sa
        nl = math.sqrt(nx * nx + ny * ny + nz * nz)
        normals.append((nx / max(nl, 1e-9), ny / max(nl, 1e-9), nz / max(nl, 1e-9)))

  faces: list[tuple[int, int, int]] = []
  flip = area2 < 0
  for i in range(m):
    i_next = (i + 1) % m
    for s in range(n_seg):
      v00 = i * ring_stride + s
      v01 = i * ring_stride + (s + 1)
      v10 = i_next * ring_stride + s
      v11 = i_next * ring_stride + (s + 1)
      if flip:
        faces.append((v00, v10, v11))
        faces.append((v00, v11, v01))
      else:
        faces.append((v00, v11, v10))
        faces.append((v00, v01, v11))

  _write_obj(
      out_path,
      np.asarray(verts, dtype=np.float64),
      np.asarray(uvs, dtype=np.float64),
      np.asarray(normals, dtype=np.float64),
      faces,
  )
  return out_path


def generate_beveled_box(
    out_path: pathlib.Path,
    hx: float,
    hy: float,
    hz: float,
    bevel_r: float = 0.0022,
    n_sub: int = 12,
    z_center: float | None = None,
) -> pathlib.Path:
  """Generates a smooth rounded-edge box via spherified subdivided cube projection.

  Centered at (0, 0, z_center) (defaults to z_center=hz so bottom sits cleanly at z=0).
  """
  if z_center is None:
    z_center = hz

  ix = max(hx - bevel_r, 1e-4)
  iy = max(hy - bevel_r, 1e-4)
  iz = max(hz - bevel_r, 1e-4)

  verts: list[tuple[float, float, float]] = []
  uvs: list[tuple[float, float]] = []
  normals: list[tuple[float, float, float]] = []
  faces: list[tuple[int, int, int]] = []

  # 6 cube faces: (origin_sign, u_axis, v_axis, normal_axis)
  face_defs = [
      (np.array([0, 0, 1.0]), np.array([1.0, 0, 0]), np.array([0, 1.0, 0])),   # +Z (top)
      (np.array([0, 0, -1.0]), np.array([1.0, 0, 0]), np.array([0, -1.0, 0])), # -Z (bottom)
      (np.array([1.0, 0, 0]), np.array([0, 1.0, 0]), np.array([0, 0, 1.0])),   # +X
      (np.array([-1.0, 0, 0]), np.array([0, -1.0, 0]), np.array([0, 0, 1.0])), # -X
      (np.array([0, 1.0, 0]), np.array([-1.0, 0, 0]), np.array([0, 0, 1.0])),  # +Y
      (np.array([0, -1.0, 0]), np.array([1.0, 0, 0]), np.array([0, 0, 1.0])),  # -Y
  ]

  inner = np.array([ix, iy, iz], dtype=np.float64)
  full = np.array([hx, hy, hz], dtype=np.float64)

  for n_dir, u_dir, v_dir in face_defs:
    base_idx = len(verts)
    for iv in range(n_sub + 1):
      tv = iv / n_sub
      sv = -1.0 + 2.0 * tv
      for iu in range(n_sub + 1):
        tu = iu / n_sub
        su = -1.0 + 2.0 * tu
        # Point on outer unit cube surface
        p_cube = (n_dir + su * u_dir + sv * v_dir) * full
        # Clamp to inner core box to get exact Minkowski sum with sphere(bevel_r)
        p_clamped = np.clip(p_cube, -inner, inner)
        delta = p_cube - p_clamped
        dnorm = float(np.linalg.norm(delta))
        if dnorm > 1e-9:
          n_vec = delta / dnorm
          p_surf = p_clamped + bevel_r * n_vec
        else:
          n_vec = n_dir
          p_surf = p_cube
        verts.append((float(p_surf[0]), float(p_surf[1]), float(p_surf[2] + z_center)))
        normals.append((float(n_vec[0]), float(n_vec[1]), float(n_vec[2])))
        uvs.append((tu, tv))

    stride = n_sub + 1
    for iv in range(n_sub):
      for iu in range(n_sub):
        a = base_idx + iv * stride + iu
        b = a + 1
        c = a + stride
        d = c + 1
        faces.append((a, b, d))
        faces.append((a, d, c))

  _write_obj(
      out_path,
      np.asarray(verts, dtype=np.float64),
      np.asarray(uvs, dtype=np.float64),
      np.asarray(normals, dtype=np.float64),
      faces,
  )
  return out_path


def generate_all_meshes(mesh_dir: pathlib.Path) -> dict[str, pathlib.Path]:
  """Generates all realistic prop OBJ meshes into `mesh_dir`."""
  mesh_dir.mkdir(parents=True, exist_ok=True)
  out: dict[str, pathlib.Path] = {}

  # 1. Beveled wooden cube (3.8 cm, bottom at z=0, bevel r=2.4 mm)
  out["beveled_cube"] = generate_beveled_box(
      mesh_dir / "beveled_cube.obj", 0.019, 0.019, 0.019, bevel_r=0.0024, n_sub=12, z_center=0.019
  )

  # 2. Chamfered cardboard box (8.0 x 8.0 x 5.4 cm, bottom at z=0, crisp 2.0 mm edge bevel)
  out["beveled_box"] = generate_beveled_box(
      mesh_dir / "beveled_box.obj", 0.040, 0.040, 0.027, bevel_r=0.0020, n_sub=10, z_center=0.027
  )

  # 3. Deep-blue matte ceramic bowl:
  #    Outer diameter = 12.6 cm (R=0.063), inner opening = 11.4 cm (R=0.057 >= 11 cm),
  #    Height = 2.4 cm (0.024 m), interior floor at z = 0.006 m.
  bowl_profile = [
      (0.000, 0.0000),
      (0.040, 0.0000),  # flat stable foot ring
      (0.046, 0.0012),
      (0.052, 0.0045),
      (0.057, 0.0095),
      (0.0605, 0.0155),
      (0.0628, 0.0210),
      (0.0630, 0.0232),
      (0.0618, 0.0242),  # rounded smooth lip top
      (0.0598, 0.0242),
      (0.0582, 0.0230),  # inner opening R = 0.0582 -> D = 11.64 cm!
      (0.0568, 0.0185),
      (0.0545, 0.0135),
      (0.0505, 0.0092),
      (0.0445, 0.0068),
      (0.0360, 0.0060),  # smooth flat interior floor at z = 0.006 m
      (0.000, 0.0060),
  ]
  out["blue_bowl"] = generate_revolved_mesh(
      mesh_dir / "blue_bowl.obj", bowl_profile, n_seg=72, uv_scale=6.8
  )

  # 4. Light-gray/white matte ceramic dinner plate:
  #    Outer diameter = 13.4 cm (R=0.067), inner usable opening = 11.8 cm (>= 11 cm),
  #    Height = 1.9 cm (0.019 m), flat interior well at z = 0.006 m with gently flared rim.
  plate_profile = [
      (0.000, 0.0000),
      (0.044, 0.0000),  # flat ceramic foot
      (0.048, 0.0010),
      (0.054, 0.0040),
      (0.060, 0.0090),
      (0.0645, 0.0145),
      (0.0670, 0.0176),
      (0.0666, 0.0190),  # smooth rounded rim
      (0.0646, 0.0192),
      (0.0620, 0.0175),
      (0.0575, 0.0132),  # gentle inner slope
      (0.0515, 0.0090),
      (0.0450, 0.0066),
      (0.0380, 0.0060),  # flat interior well at z = 0.006 m
      (0.000, 0.0060),
  ]
  out["white_plate"] = generate_revolved_mesh(
      mesh_dir / "white_plate.obj", plate_profile, n_seg=72, uv_scale=6.4
  )

  return out


if __name__ == "__main__":
  m_dir = pathlib.Path(__file__).resolve().parent / "assets" / "meshes"
  res = generate_all_meshes(m_dir)
  for k, p in res.items():
    print(f"  {k:14s} -> {p.name} ({p.stat().st_size // 1024} KB)")
