"""Realistic textured MuJoCo scene builder for DualVLA-Edge (Refined v2).

Strictly isolated under `dual_vla/` (zero modification to existing SmolVLA assets):
1. Crisp, artifact-free soft shadows via `<statistic extent="0.65"/>`, `<quality shadowsize="4096" offsamples="4"/>`,
   `<map shadowclip="0.85"/>`, and balanced 3-point studio lighting.
2. High-realism 3D containers (all compatible with SO-101 5-DoF IK, inner opening >= 11 cm, H = 1.9~2.4 cm):
   - `blue_bowl`     : deep cobalt matte ceramic bowl (outer D=12.6 cm, inner D=11.6 cm, H=2.4 cm)
   - `white_plate`   : light off-white matte ceramic plate with subtle rim glaze (outer D=13.4 cm, inner D=11.6 cm, H=1.9 cm)
   - `cardboard_box` : chamfered corrugated kraft shipping box with tape & shipping label (8.0 x 8.0 x 5.4 cm)
3. Upgraded prop & robot visual realism:
   - Beveled wooden painted cubes (3.8 cm physical collision unchanged, 2.4 mm rounded edges + fine wood-grain lacquer)
   - Seamless natural light-oak tabletop texture (rich fine wood fibers, no harsh grid seams)
   - Matte charcoal-gray 3D-printed PLA shell on SO-ARM101 (eliminates yellow-arm false positives vs `yellow cube`)
4. 100% preserved robot kinematics, joints, actuators, cube collision physics, and `top_cam`/`wrist_cam` poses.
"""

from __future__ import annotations

import json
import math
import pathlib
import sys
import time
import xml.etree.ElementTree as ET

import mujoco
import numpy as np
from PIL import Image, ImageDraw

DUAL_DIR = pathlib.Path(__file__).resolve().parent
ROOT_DIR = DUAL_DIR.parent
for p in (str(ROOT_DIR), str(DUAL_DIR)):
  if p not in sys.path:
    sys.path.insert(0, p)

import generate_prop_meshes as gpm  # noqa: E402
import scene_builder as sb  # noqa: E402

ASSETS_OUT = DUAL_DIR / "assets"
TEX_DIR = ASSETS_OUT / "textures"
MESH_DIR = ASSETS_OUT / "meshes"
XML_OUT = ASSETS_OUT / "so101_dual_vla_textured.xml"
PREVIEW_DIR = DUAL_DIR / "audit_out" / "previews"


def _fbm_2d(h: int, w: int, rng: np.random.Generator, octaves: tuple[int, ...] = (8, 16, 32, 64)) -> np.ndarray:
  acc = np.zeros((h, w), dtype=np.float32)
  wsum = 0.0
  wt = 1.0
  for g in octaves:
    base = rng.random((max(2, g), max(2, g)), dtype=np.float32)
    img = Image.fromarray((base * 255.0).astype(np.uint8), mode="L").resize(
        (w, h), resample=Image.Resampling.BICUBIC
    )
    acc += wt * (np.asarray(img, dtype=np.float32) / 255.0)
    wsum += wt
    wt *= 0.5
  return np.clip(acc / max(wsum, 1e-6), 0.0, 1.0)


def _save_rgb(arr: np.ndarray, path: pathlib.Path) -> None:
  path.parent.mkdir(parents=True, exist_ok=True)
  Image.fromarray(np.clip(arr, 0, 255).astype(np.uint8), mode="RGB").save(path)


def generate_realistic_textures() -> dict[str, pathlib.Path]:
  """Generates high-realism procedural PNG textures locally (zero external downloads)."""
  TEX_DIR.mkdir(parents=True, exist_ok=True)
  rng = np.random.default_rng(20261210)
  paths: dict[str, pathlib.Path] = {}

  # 1. Natural light-oak tabletop (1024x1024): fine organic wood fibers, subtle tone variation, NO harsh seams
  h, w = 1024, 1024
  yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
  # Anisotropic wood fibers stretched along X (high freq along Y, low freq along X)
  fiber_raw = rng.random((128, 16), dtype=np.float32)
  fiber_img = Image.fromarray((fiber_raw * 255.0).astype(np.uint8), mode="L").resize(
      (w, h), resample=Image.Resampling.BICUBIC
  )
  fiber = np.asarray(fiber_img, dtype=np.float32) / 255.0

  fine_raw = rng.random((256, 48), dtype=np.float32)
  fine_img = Image.fromarray((fine_raw * 255.0).astype(np.uint8), mode="L").resize(
      (w, h), resample=Image.Resampling.BICUBIC
  )
  fine = np.asarray(fine_img, dtype=np.float32) / 255.0

  warp = _fbm_2d(h, w, rng, (4, 8, 16))
  rings = 0.5 + 0.5 * np.sin((yy / 16.0) + 6.5 * warp + 1.8 * fiber)
  grain = 0.42 * rings + 0.36 * fiber + 0.22 * fine
  # Subtle warm-neutral light oak tones (great contrast vs white plate, blue bowl, kraft box, RGBY cubes, dark arm)
  light_oak = np.array([196.0, 180.0, 158.0], dtype=np.float32)
  dark_oak = np.array([164.0, 146.0, 123.0], dtype=np.float32)
  table_rgb = dark_oak + grain[..., None] * (light_oak - dark_oak)
  # Very soft plank tone variation (no dark artificial lines)
  plank_id = (yy // 256).astype(np.int32)
  plank_tint = np.array([0.0, 4.0, -3.5, 2.0], dtype=np.float32)[plank_id]
  table_rgb += plank_tint[..., None]
  table_rgb += rng.normal(0.0, 1.8, size=(h, w, 3)).astype(np.float32)
  p_tab = TEX_DIR / "tabletop_light_oak.png"
  _save_rgb(table_rgb, p_tab)
  paths["tabletop_tex"] = p_tab

  # 2. Painted wooden toy blocks (saturated lacquer with subtle real wood grain underneath)
  def _make_painted_wood_block(rgb_base: tuple[float, float, float], fname: str) -> pathlib.Path:
    ch, cw = 512, 512
    f_raw = rng.random((96, 16), dtype=np.float32)
    f_wood = np.asarray(
        Image.fromarray((f_raw * 255.0).astype(np.uint8), mode="L").resize(
            (cw, ch), resample=Image.Resampling.BICUBIC
        ),
        dtype=np.float32,
    ) / 255.0
    n_med = _fbm_2d(ch, cw, rng, (8, 24, 64))
    micro = rng.normal(0.0, 2.0, size=(ch, cw, 1)).astype(np.float32)
    img = np.empty((ch, cw, 3), dtype=np.float32)
    for c in range(3):
      img[..., c] = rgb_base[c] + (f_wood - 0.5) * 14.0 + (n_med - 0.5) * 10.0
    img += micro
    out_p = TEX_DIR / fname
    _save_rgb(img, out_p)
    return out_p

  paths["red_cube_tex"] = _make_painted_wood_block((214.0, 42.0, 38.0), "red_cube_wood.png")
  paths["green_cube_tex"] = _make_painted_wood_block((34.0, 162.0, 66.0), "green_cube_wood.png")
  paths["yellow_cube_tex"] = _make_painted_wood_block((242.0, 206.0, 28.0), "yellow_cube_wood.png")

  # 3. Deep-blue matte stoneware ceramic bowl (subtle concentric wheel-thrown glaze + micro speckles)
  ch, cw = 512, 512
  yy, xx = np.mgrid[0:ch, 0:cw].astype(np.float32)
  rr = np.hypot(xx - cw * 0.5, yy - ch * 0.5) / (cw * 0.5)
  rings_b = 0.5 + 0.5 * np.sin(rr * 38.0)
  n_glaze = _fbm_2d(ch, cw, rng, (8, 24, 64))
  speck_b = (rng.random((ch, cw), dtype=np.float32) < 0.012).astype(np.float32) * (-14.0)
  # Slightly richer rim tone
  rim_band = np.clip((rr - 0.72) / 0.25, 0.0, 1.0)
  bowl_base = np.array([32.0, 82.0, 168.0], dtype=np.float32)
  bowl_rim = np.array([22.0, 62.0, 138.0], dtype=np.float32)
  bowl_rgb = bowl_base * (1.0 - rim_band[..., None]) + bowl_rim * rim_band[..., None]
  bowl_rgb += (n_glaze[..., None] - 0.5) * 16.0 + (rings_b[..., None] - 0.5) * 5.0 + speck_b[..., None]
  bowl_rgb += rng.normal(0.0, 1.8, size=(ch, cw, 3)).astype(np.float32)
  p_bowl = TEX_DIR / "blue_bowl_ceramic.png"
  _save_rgb(bowl_rgb, p_bowl)
  paths["blue_bowl_tex"] = p_bowl

  # 4. Off-white / light-gray matte ceramic plate with delicate slate-gray rim & inner well ring
  n_p = _fbm_2d(ch, cw, rng, (6, 18, 48))
  speck_p = (rng.random((ch, cw), dtype=np.float32) < 0.010).astype(np.float32) * (-14.0)
  plate_base = np.array([216.0, 213.0, 208.0], dtype=np.float32)
  plate_rgb = np.broadcast_to(plate_base, (ch, cw, 3)).copy()
  plate_rgb += (n_p[..., None] - 0.5) * 9.0 + speck_p[..., None]
  # Subtle inner well contour shadow + delicate ceramic rim glaze accent line (rr ~ 0.62 and 0.84)
  inner_well = np.exp(-((rr - 0.62) / 0.045) ** 2)
  ring_line = np.exp(-((rr - 0.84) / 0.018) ** 2)
  edge_shade = np.clip((rr - 0.88) / 0.12, 0.0, 1.0)
  ring_col = np.array([132.0, 142.0, 154.0], dtype=np.float32)
  plate_rgb *= (1.0 - 0.06 * inner_well[..., None])
  plate_rgb = plate_rgb * (1.0 - 0.58 * ring_line[..., None]) + ring_col * (0.58 * ring_line[..., None])
  plate_rgb *= (1.0 - 0.09 * edge_shade[..., None])
  plate_rgb += rng.normal(0.0, 1.4, size=(ch, cw, 3)).astype(np.float32)
  p_plate = TEX_DIR / "white_plate_ceramic.png"
  _save_rgb(plate_rgb, p_plate)
  paths["white_plate_tex"] = p_plate

  # 5. Detailed corrugated kraft cardboard shipping box (side with shipping label + top with tape)
  def _make_kraft_base() -> np.ndarray:
    n_fib = _fbm_2d(ch, cw, rng, (8, 24, 64, 128))
    corrug = 0.5 + 0.5 * np.sin(xx * (2.0 * np.pi / 14.0))
    specks = (rng.random((ch, cw), dtype=np.float32) < 0.035).astype(np.float32) * (-22.0)
    light_sp = (rng.random((ch, cw), dtype=np.float32) < 0.020).astype(np.float32) * 14.0
    base = np.array([176.0, 130.0, 84.0], dtype=np.float32)
    img = np.empty((ch, cw, 3), dtype=np.float32)
    for c in range(3):
      img[..., c] = base[c] + (n_fib - 0.5) * 24.0 + (corrug - 0.5) * 7.5 + specks + light_sp
    # Subtle edge darkening for crisp box silhouette
    edge_d = np.minimum(np.minimum(xx, cw - 1 - xx), np.minimum(yy, ch - 1 - yy))
    bevel = 0.90 + 0.10 * np.clip(edge_d / 24.0, 0.0, 1.0)
    return img * bevel[..., None]

  # Box side with realistic white shipping label & barcode stripes
  side_arr = _make_kraft_base()
  side_im = Image.fromarray(np.clip(side_arr, 0, 255).astype(np.uint8), mode="RGB")
  draw = ImageDraw.Draw(side_im)
  # Top flap horizontal shadow line near top edge
  draw.rectangle([0, 0, cw, 10], fill=(138, 98, 60))
  # White shipping sticker on lower-left quadrant
  lx0, ly0, lx1, ly1 = 72, 190, 248, 330
  draw.rectangle([lx0, ly0, lx1, ly1], fill=(238, 236, 230), outline=(185, 180, 170), width=2)
  # Text/address lines & barcode bars on sticker
  draw.rectangle([lx0 + 14, ly0 + 16, lx1 - 36, ly0 + 26], fill=(55, 55, 58))
  draw.rectangle([lx0 + 14, ly0 + 36, lx1 - 60, ly0 + 44], fill=(95, 95, 100))
  draw.rectangle([lx0 + 14, ly0 + 52, lx1 - 48, ly0 + 59], fill=(95, 95, 100))
  draw.line([(lx0 + 12, ly0 + 72), (lx1 - 12, ly0 + 72)], fill=(120, 120, 125), width=2)
  bx = lx0 + 18
  for k in range(28):
    bw = 2 if (k % 3 == 0) else (4 if (k % 5 == 0) else 1)
    if bx + bw < lx1 - 16:
      draw.rectangle([bx, ly0 + 82, bx + bw, ly1 - 14], fill=(35, 35, 38))
    bx += bw + (3 if k % 2 == 0 else 2)
  # Subtle dark-brown "this side up" arrows icon on lower-right
  ax = 390
  for dx_a in (0, 28):
    draw.polygon([(ax + dx_a, 290), (ax + dx_a - 9, 306), (ax + dx_a + 9, 306)], fill=(96, 66, 38))
    draw.rectangle([ax + dx_a - 3, 306, ax + dx_a + 3, 326], fill=(96, 66, 38))
  draw.rectangle([ax - 12, 331, ax + 40, 336], fill=(96, 66, 38))
  p_bside = TEX_DIR / "cardboard_box_side.png"
  side_im.save(p_bside)
  paths["cardboard_box_side_tex"] = p_bside

  # Box top with realistic flap seam + translucent tan packing tape + edge highlights
  top_arr = _make_kraft_base()
  tape_half = 44.0
  tape_mask = (np.abs(yy - ch * 0.5) < tape_half).astype(np.float32)
  tape_col = np.array([208.0, 174.0, 128.0], dtype=np.float32)
  top_arr = top_arr * (1.0 - 0.64 * tape_mask[..., None]) + tape_col * (0.64 * tape_mask[..., None])
  # Crisp tape border sheen
  tape_edge = (np.abs(np.abs(yy - ch * 0.5) - tape_half) < 2.2).astype(np.float32)
  top_arr += 16.0 * tape_edge[..., None]
  # Center flap seam underneath tape
  seam = np.exp(-((yy - ch * 0.5) / 2.2) ** 2)
  top_arr *= (1.0 - 0.28 * seam[..., None])
  p_btop = TEX_DIR / "cardboard_box_top.png"
  _save_rgb(top_arr, p_btop)
  paths["cardboard_box_top_tex"] = p_btop

  # 6. Floor slate texture
  n_fl = _fbm_2d(ch, cw, rng, (8, 32, 64))
  grout = ((xx % 128 < 3) | (yy % 128 < 3)).astype(np.float32)
  fl_base = np.array([56.0, 60.0, 66.0], dtype=np.float32)
  fl_img = (fl_base + (n_fl[..., None] - 0.5) * 12.0) * (1.0 - 0.22 * grout[..., None])
  p_fl = TEX_DIR / "floor_slate.png"
  _save_rgb(fl_img, p_fl)
  paths["floor_tex"] = p_fl

  return paths


def _add_ring_wall_collisions(
    body,
    prefix: str,
    *,
    r_mid: float,
    wall_half_thick: float,
    z_bot: float,
    z_top: float,
    n_seg: int = 12,
    total_mass: float = 0.060,
    col_class: str = "",
) -> None:
  """Adds `n_seg` oriented box geoms forming a smooth hollow circular collision wall."""
  half_h = 0.5 * (z_top - z_bot)
  z_mid = 0.5 * (z_top + z_bot)
  seg_half_len = r_mid * math.tan(math.pi / n_seg) * 1.04
  seg_mass = total_mass / n_seg
  for i in range(n_seg):
    ang = 2.0 * math.pi * (i / n_seg)
    cx = r_mid * math.cos(ang)
    cy = r_mid * math.sin(ang)
    quat = [math.cos(0.5 * ang), 0.0, 0.0, math.sin(0.5 * ang)]
    body.add_geom(
        name=f"{prefix}_wall_col_{i:02d}",
        type=mujoco.mjtGeom.mjGEOM_BOX,
        pos=[cx, cy, z_mid],
        quat=quat,
        size=[wall_half_thick, seg_half_len, half_h],
        mass=seg_mass,
        group=3,
        contype=1,
        conaffinity=1,
        condim=4,
        friction=[0.80, 0.02, 0.005],
        solref=[0.006, 1.0],
        solimp=[0.95, 0.99, 0.001, 0.5, 2.0],
        rgba=[0.20, 0.75, 0.35, 0.45],
    )


def build_realistic_xml(
    tex_paths: dict[str, pathlib.Path],
    mesh_paths: dict[str, pathlib.Path],
) -> pathlib.Path:
  """Builds the refined realistic DualVLA-Edge standalone XML (100% isolated from SmolVLA)."""
  spec = mujoco.MjSpec()
  spec.modelname = "so101_dual_vla_textured"
  spec.compiler.degree = False
  spec.compiler.autolimits = True
  spec.compiler.meshdir = (sb.ASSETS_DIR / "robotstudio_so101" / "assets").as_posix()
  spec.compiler.texturedir = TEX_DIR.as_posix()

  # 100% identical physics solver settings to original `scene_builder.py`
  spec.option.timestep = sb.TIMESTEP_S
  spec.option.integrator = mujoco.mjtIntegrator.mjINT_IMPLICITFAST
  spec.option.cone = mujoco.mjtCone.mjCONE_ELLIPTIC
  spec.option.impratio = 10.0
  spec.option.iterations = 30
  spec.option.ls_iterations = 20

  # Tightly scoped shadow statistic & high-res shadowmap -> eliminates jagged hard shadows!
  spec.stat.extent = 0.65
  spec.stat.center = [0.18, 0.0, 0.04]

  spec.visual.global_.offwidth = sb.CAMERA_WIDTH
  spec.visual.global_.offheight = sb.CAMERA_HEIGHT
  spec.visual.quality.shadowsize = 4096
  spec.visual.quality.offsamples = 4
  spec.visual.map.shadowclip = 0.85
  spec.visual.map.znear = 0.01
  spec.visual.global_.azimuth = 140.0
  spec.visual.global_.elevation = -28.0
  # Soft balanced ambient + low-contrast headlight
  spec.visual.headlight.ambient = [0.34, 0.34, 0.33]
  spec.visual.headlight.diffuse = [0.18, 0.18, 0.18]
  spec.visual.headlight.specular = [0.02, 0.02, 0.02]
  spec.visual.rgba.haze = [0.12, 0.16, 0.22, 1.0]

  # Skybox + 2D textures
  spec.add_texture(
      name="studio_skybox",
      type=mujoco.mjtTexture.mjTEXTURE_SKYBOX,
      builtin=mujoco.mjtBuiltin.mjBUILTIN_GRADIENT,
      rgb1=[0.78, 0.84, 0.92],
      rgb2=[0.22, 0.26, 0.32],
      width=512,
      height=3072,
  )
  for tex_name, p in tex_paths.items():
    spec.add_texture(name=tex_name, type=mujoco.mjtTexture.mjTEXTURE_2D, file=p.name)

  # Procedural realistic prop meshes
  for mname, mp_path in mesh_paths.items():
    spec.add_mesh(name=mname, file=mp_path.as_posix())

  # Materials
  def _add_tex_mat(
      name: str,
      tex_key: str,
      *,
      texrepeat: list[float] = [1.0, 1.0],
      texuniform: bool = False,
      roughness: float = 0.72,
      metallic: float = 0.0,
      reflectance: float = 0.01,
      specular: float = 0.08,
      shininess: float = 0.15,
  ) -> None:
    m = spec.add_material(
        name=name,
        rgba=[1.0, 1.0, 1.0, 1.0],
        texrepeat=texrepeat,
        texuniform=texuniform,
        roughness=roughness,
        metallic=metallic,
        reflectance=reflectance,
        specular=specular,
        shininess=shininess,
    )
    m.textures[mujoco.mjtTextureRole.mjTEXROLE_RGB] = tex_key

  _add_tex_mat("floor_mat", "floor_tex", texrepeat=[10.0, 10.0], texuniform=True, roughness=0.82, specular=0.04)
  _add_tex_mat("tabletop_mat", "tabletop_tex", texrepeat=[1.5, 1.5], texuniform=True, roughness=0.84, specular=0.04, shininess=0.08)
  _add_tex_mat("red_cube_mat", "red_cube_tex", roughness=0.62, specular=0.12, shininess=0.20)
  _add_tex_mat("green_cube_mat", "green_cube_tex", roughness=0.62, specular=0.12, shininess=0.20)
  _add_tex_mat("yellow_cube_mat", "yellow_cube_tex", roughness=0.62, specular=0.12, shininess=0.20)
  _add_tex_mat("blue_bowl_mat", "blue_bowl_tex", roughness=0.48, specular=0.18, shininess=0.30, reflectance=0.02)
  _add_tex_mat("white_plate_mat", "white_plate_tex", roughness=0.42, specular=0.22, shininess=0.35, reflectance=0.03)
  _add_tex_mat("cardboard_box_side_mat", "cardboard_box_side_tex", roughness=0.88, specular=0.03, shininess=0.05, reflectance=0.0)
  _add_tex_mat("cardboard_box_top_mat", "cardboard_box_top_tex", roughness=0.84, specular=0.05, shininess=0.08, reflectance=0.0)
  spec.add_material(name="table_leg_mat", rgba=[0.20, 0.22, 0.25, 1.0], roughness=0.55, metallic=0.3)

  world = spec.worldbody

  # Balanced 3-point soft studio lighting (soft main + warm side fill + subtle rim)
  world.add_light(
      name="key_light",
      pos=[0.42, 0.30, 1.35],
      dir=[-0.18, -0.18, -1.0],
      diffuse=[0.34, 0.33, 0.31],
      specular=[0.06, 0.06, 0.06],
      castshadow=True,
      type=mujoco.mjtLightType.mjLIGHT_DIRECTIONAL,
  )
  world.add_light(
      name="fill_light",
      pos=[-0.35, -0.40, 1.15],
      dir=[0.25, 0.28, -1.0],
      diffuse=[0.25, 0.25, 0.27],
      specular=[0.02, 0.02, 0.02],
      castshadow=False,
      type=mujoco.mjtLightType.mjLIGHT_DIRECTIONAL,
  )
  world.add_light(
      name="rim_light",
      pos=[-0.20, 0.45, 0.95],
      dir=[0.22, -0.35, -1.0],
      diffuse=[0.13, 0.13, 0.15],
      specular=[0.03, 0.03, 0.03],
      castshadow=False,
      type=mujoco.mjtLightType.mjLIGHT_DIRECTIONAL,
  )

  # Room floor
  world.add_geom(
      name="room_floor",
      type=mujoco.mjtGeom.mjGEOM_PLANE,
      pos=[0.0, 0.0, -0.72],
      size=[0.0, 0.0, 0.05],
      material="floor_mat",
      group=0,
  )

  # Workbench table (exact same geometry & collision as scene_builder.py)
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

  # Exact same `top_cam` pose & fovy as `scene_builder.py`
  top_cam_pos = [0.56, 0.0, 0.58]
  top_cam_target = [0.165, 0.0, 0.02]
  world.add_camera(
      name="top_cam",
      pos=top_cam_pos,
      xyaxes=sb._lookat_xyaxes(top_cam_pos, top_cam_target),
      fovy=36.0,
  )

  # Attach official SO-ARM101 robot (100% preserved kinematics/collisions/wrist_cam)
  # and upgrade ONLY the 3D-printed PLA shell material to realistic matte charcoal-gray PLA!
  so101_spec = mujoco.MjSpec.from_file(str(sb.SO101_XML))
  for mat in so101_spec.materials:
    if "sts3215" in mat.name:
      # Servos: matte deep black ABS
      mat.rgba = [0.09, 0.09, 0.10, 1.0]
      mat.roughness = 0.58
      mat.metallic = 0.08
      mat.specular = 0.12
    else:
      # 3D-printed SO-101 shell & camera_mount: realistic matte charcoal / graphite PLA
      mat.rgba = [0.22, 0.24, 0.27, 1.0]
      mat.roughness = 0.62
      mat.metallic = 0.05
      mat.specular = 0.10
  robot_frame = world.add_frame(name="so101_mount", pos=[0.0, 0.0, 0.0])
  spec.attach(so101_spec, frame=robot_frame, prefix="")

  # Container 1: `blue_bowl` (deep blue matte ceramic bowl, outer D=12.6 cm, inner D=11.6 cm, H=2.4 cm)
  bowl_body = world.add_body(name="blue_bowl", pos=[0.14, 0.14, 0.0])
  bowl_body.add_geom(
      name="blue_bowl_visual",
      type=mujoco.mjtGeom.mjGEOM_MESH,
      meshname="blue_bowl",
      material="blue_bowl_mat",
      group=2,
      contype=0,
      conaffinity=0,
      density=0.0,
      mass=0.0,
  )
  bowl_body.add_geom(
      name="blue_bowl_bottom_col",
      type=mujoco.mjtGeom.mjGEOM_CYLINDER,
      pos=[0.0, 0.0, 0.003],
      size=[0.048, 0.003, 0.0],
      mass=0.080,
      group=3,
      contype=1,
      conaffinity=1,
      condim=4,
      friction=[0.80, 0.02, 0.005],
      solref=[0.006, 1.0],
      solimp=[0.95, 0.99, 0.001, 0.5, 2.0],
      rgba=[0.20, 0.75, 0.35, 0.45],
  )
  _add_ring_wall_collisions(
      bowl_body, "blue_bowl", r_mid=0.0585, wall_half_thick=0.0035, z_bot=0.004, z_top=0.024, n_seg=12
  )
  bowl_body.add_site(
      name="blue_bowl_cavity_site",
      type=mujoco.mjtGeom.mjGEOM_CYLINDER,
      pos=[0.0, 0.0, 0.014],
      size=[0.048, 0.008, 0.0],
      group=4,
      rgba=[0.15, 0.80, 0.85, 0.25],
  )

  # Container 2: `white_plate` (matte ceramic plate, outer D=13.4 cm, inner D=11.6 cm, H=1.9 cm)
  plate_body = world.add_body(name="white_plate", pos=[0.14, -0.14, 0.0])
  plate_body.add_geom(
      name="white_plate_visual",
      type=mujoco.mjtGeom.mjGEOM_MESH,
      meshname="white_plate",
      material="white_plate_mat",
      group=2,
      contype=0,
      conaffinity=0,
      density=0.0,
      mass=0.0,
  )
  plate_body.add_geom(
      name="white_plate_bottom_col",
      type=mujoco.mjtGeom.mjGEOM_CYLINDER,
      pos=[0.0, 0.0, 0.003],
      size=[0.052, 0.003, 0.0],
      mass=0.090,
      group=3,
      contype=1,
      conaffinity=1,
      condim=4,
      friction=[0.80, 0.02, 0.005],
      solref=[0.006, 1.0],
      solimp=[0.95, 0.99, 0.001, 0.5, 2.0],
      rgba=[0.20, 0.75, 0.35, 0.45],
  )
  _add_ring_wall_collisions(
      plate_body, "white_plate", r_mid=0.0625, wall_half_thick=0.0035, z_bot=0.004, z_top=0.019, n_seg=12
  )
  plate_body.add_site(
      name="white_plate_cavity_site",
      type=mujoco.mjtGeom.mjGEOM_CYLINDER,
      pos=[0.0, 0.0, 0.012],
      size=[0.050, 0.006, 0.0],
      group=4,
      rgba=[0.15, 0.80, 0.85, 0.25],
  )

  # Container 3: `cardboard_box` (chamfered 8.0 x 8.0 x 5.4 cm corrugated kraft box)
  box_body = world.add_body(name="cardboard_box", pos=[0.24, 0.0, 0.0])
  box_body.add_geom(
      name="cardboard_box_body_visual",
      type=mujoco.mjtGeom.mjGEOM_MESH,
      meshname="beveled_box",
      material="cardboard_box_side_mat",
      group=2,
      contype=0,
      conaffinity=0,
      density=0.0,
      mass=0.0,
  )
  # Clean flat top decal plate recessed slightly inside the bevel so tape & flap seam render crisply
  box_body.add_geom(
      name="cardboard_box_top_visual",
      type=mujoco.mjtGeom.mjGEOM_BOX,
      pos=[0.0, 0.0, 0.0537],
      size=[0.0382, 0.0382, 0.0005],
      material="cardboard_box_top_mat",
      group=2,
      contype=0,
      conaffinity=0,
      density=0.0,
      mass=0.0,
  )
  box_body.add_geom(
      name="cardboard_box_col",
      type=mujoco.mjtGeom.mjGEOM_BOX,
      pos=[0.0, 0.0, 0.027],
      size=[0.040, 0.040, 0.027],
      mass=0.220,
      group=3,
      contype=1,
      conaffinity=1,
      condim=4,
      friction=[0.85, 0.02, 0.005],
      solref=[0.006, 1.0],
      solimp=[0.95, 0.99, 0.001, 0.5, 2.0],
      rgba=[0.20, 0.75, 0.35, 0.45],
  )
  box_body.add_site(
      name="cardboard_box_top_site",
      type=mujoco.mjtGeom.mjGEOM_BOX,
      pos=[0.0, 0.0, 0.0545],
      size=[0.036, 0.036, 0.001],
      group=4,
      rgba=[0.15, 0.80, 0.85, 0.25],
  )

  # 3 movable beveled wooden blocks (exact same 3.8 cm physical box collision & mass=0.044 kg)
  init_cube_pos = {
      "red_cube": [0.18, -0.07, 0.0],
      "green_cube": [0.15, 0.01, 0.0],
      "yellow_cube": [0.18, 0.07, 0.0],
  }
  for cname in sb.CUBE_NAMES:
    cbody = world.add_body(name=cname, pos=init_cube_pos[cname])
    cbody.add_freejoint(name=f"{cname}_freejoint")
    cbody.add_geom(
        name=f"{cname}_visual",
        type=mujoco.mjtGeom.mjGEOM_MESH,
        meshname="beveled_cube",
        material=f"{cname}_mat",
        group=2,
        contype=0,
        conaffinity=0,
        density=0.0,
        mass=0.0,
    )
    cbody.add_geom(
        name=f"{cname}_col",
        type=mujoco.mjtGeom.mjGEOM_BOX,
        pos=[0.0, 0.0, 0.019],
        size=[0.019, 0.019, 0.019],
        mass=0.044,
        group=3,
        contype=1,
        conaffinity=1,
        condim=4,
        friction=[0.90, 0.02, 0.005],
        solref=[0.006, 1.0],
        solimp=[0.95, 0.99, 0.001, 0.5, 2.0],
        rgba=[0.20, 0.75, 0.35, 0.45],
    )
    cbody.add_site(
        name=f"{cname}_grasp_site",
        type=mujoco.mjtGeom.mjGEOM_SPHERE,
        pos=[0.0, 0.0, 0.019],
        size=[0.006, 0.0, 0.0],
        group=4,
        rgba=[0.95, 0.25, 0.25, 0.35],
    )

  # Home keyframe
  qpos_home = list(sb.HOME_QPOS)
  for cname in sb.CUBE_NAMES:
    qpos_home.extend(init_cube_pos[cname])
    qpos_home.extend([1.0, 0.0, 0.0, 0.0])
  spec.add_key(name="home", qpos=qpos_home, ctrl=sb.HOME_QPOS.tolist())

  # Validate in memory & serialize
  _ = spec.compile()
  xml_str = spec.to_xml()

  # Clean portable relative asset paths in XML
  so101_abs_fwd = (sb.ASSETS_DIR / "robotstudio_so101" / "assets").as_posix()
  so101_abs_bck = str(sb.ASSETS_DIR / "robotstudio_so101" / "assets")
  tex_abs_fwd = TEX_DIR.as_posix()
  tex_abs_bck = str(TEX_DIR)
  mesh_abs_fwd = MESH_DIR.as_posix()
  mesh_abs_bck = str(MESH_DIR)

  xml_str = xml_str.replace(f'meshdir="{so101_abs_fwd}"', 'meshdir="../../assets/robotstudio_so101/assets"')
  xml_str = xml_str.replace(f'meshdir="{so101_abs_bck}"', 'meshdir="../../assets/robotstudio_so101/assets"')
  xml_str = xml_str.replace(f'texturedir="{tex_abs_fwd}"', 'texturedir="textures"')
  xml_str = xml_str.replace(f'texturedir="{tex_abs_bck}"', 'texturedir="textures"')

  xml_str = xml_str.replace(so101_abs_fwd + "/", "")
  xml_str = xml_str.replace(so101_abs_bck + "\\", "")
  xml_str = xml_str.replace(so101_abs_bck + "/", "")
  xml_str = xml_str.replace(tex_abs_fwd + "/", "")
  xml_str = xml_str.replace(tex_abs_bck + "\\", "")
  xml_str = xml_str.replace(tex_abs_bck + "/", "")
  # Point procedural OBJ meshes relative to meshdir="../../assets/robotstudio_so101/assets"
  rel_mesh_prefix = "../../../dual_vla/assets/meshes/"
  xml_str = xml_str.replace(mesh_abs_fwd + "/", rel_mesh_prefix)
  xml_str = xml_str.replace(mesh_abs_bck + "\\", rel_mesh_prefix)
  xml_str = xml_str.replace(mesh_abs_bck + "/", rel_mesh_prefix)

  # Explicitly guarantee `<visual><quality shadowsize="4096" offsamples="4"/>` and `<map shadowclip="0.85"/>`
  root_el = ET.fromstring(xml_str)
  vis_el = root_el.find("visual")
  if vis_el is None:
    vis_el = ET.SubElement(root_el, "visual")
  q_el = vis_el.find("quality")
  if q_el is None:
    q_el = ET.SubElement(vis_el, "quality")
  q_el.attrib["shadowsize"] = "4096"
  q_el.attrib["offsamples"] = "4"
  m_el = vis_el.find("map")
  if m_el is None:
    m_el = ET.SubElement(vis_el, "map")
  m_el.attrib["shadowclip"] = "0.85"
  m_el.attrib["znear"] = "0.01"

  ET.indent(root_el, space="  ")
  xml_str = ET.tostring(root_el, encoding="unicode") + "\n"

  XML_OUT.parent.mkdir(parents=True, exist_ok=True)
  XML_OUT.write_text(xml_str, encoding="utf-8")
  return XML_OUT


def verify_and_render(xml_path: pathlib.Path) -> dict:
  """Verifies robot/camera/cube physics parity, checks 5-DoF IK on new containers, benchmarks render & saves 4 previews."""
  base_model = sb.build_scene_spec(seed=0).compile()
  tex_model = mujoco.MjModel.from_xml_path(str(xml_path))

  # 1. Core robot, joint, actuator, camera, timestep parity checks
  assert int(tex_model.nq) == int(base_model.nq) == 27
  assert int(tex_model.nv) == int(base_model.nv) == 24
  assert int(tex_model.nu) == int(base_model.nu) == 6
  assert abs(float(tex_model.opt.timestep) - float(base_model.opt.timestep)) < 1e-9
  assert int(tex_model.vis.global_.offwidth) == 512
  assert int(tex_model.vis.global_.offheight) == 512
  assert int(tex_model.vis.quality.shadowsize) == 4096

  cam_errs = {}
  for cname in ("top_cam", "wrist_cam"):
    c0 = base_model.camera(cname)
    c1 = tex_model.camera(cname)
    pos_err = float(np.max(np.abs(c0.pos - c1.pos)))
    quat_err = float(np.max(np.abs(c0.quat - c1.quat)))
    fovy_err = abs(float(c0.fovy[0]) - float(c1.fovy[0]))
    assert pos_err < 1e-6 and quat_err < 1e-6 and fovy_err < 1e-6
    cam_errs[cname] = {"pos_err": pos_err, "quat_err": quat_err, "fovy_err": fovy_err}

  import planner_so101 as pl  # noqa: E402
  import scene_textured as st  # noqa: E402

  # 2. Verify 5-DoF IK reachability over 30 random disordered layouts for all 3 new containers & 3 cubes
  ik_checks = 0
  ik_ok = 0
  for s in range(30):
    lay = st.sample_disordered_layout(500 + s)
    for cname in st.CONTAINER_NAMES:
      pos, _ = lay[cname]
      z_place = pl.Z_BOX_PLACE if cname == "cardboard_box" else pl.Z_TRAY_PLACE
      z_hover = pl.Z_BOX_HOVER if cname == "cardboard_box" else pl.Z_TRAY_HOVER
      tilt_h = pl.BOX_HOVER_TILT_DEG if cname == "cardboard_box" else pl.TRAY_HOVER_TILT_DEG
      ok1, q1, _, _ = pl._solve_arm_pose(tex_model, [pos[0], pos[1], z_hover], tilt_deg=tilt_h)
      ok2, _, _, _ = pl._solve_arm_pose(tex_model, [pos[0], pos[1], z_place], q_seed=q1, tilt_deg=0.0)
      ik_checks += 1
      if ok1 and ok2:
        ik_ok += 1

  # 3. Render 4 preview images (2 disordered layouts x 2 cameras)
  data = mujoco.MjData(tex_model)
  renderer = mujoco.Renderer(tex_model, height=sb.CAMERA_HEIGHT, width=sb.CAMERA_WIDTH)
  opt_vis = mujoco.MjvOption()
  opt_vis.geomgroup[:] = [1, 1, 1, 0, 0, 0]

  PREVIEW_DIR.mkdir(parents=True, exist_ok=True)
  preview_files = []
  layouts_info = {}
  for idx, seed in enumerate((101, 309), start=1):
    layout = st.reset_disordered_scene(tex_model, data, seed=seed, settle_steps=80)
    layouts_info[f"layout_{idx}_seed_{seed}"] = {
        k: [round(float(v), 4) for v in pos] for k, (pos, _) in layout.items()
    }
    renderer.update_scene(data, camera="top_cam", scene_option=opt_vis)
    top_img = renderer.render().copy()
    renderer.update_scene(data, camera="wrist_cam", scene_option=opt_vis)
    wrist_img = renderer.render().copy()

    p_top = PREVIEW_DIR / f"preview_v2_layout{idx}_seed{seed}_top_cam.png"
    p_wrist = PREVIEW_DIR / f"preview_v2_layout{idx}_seed{seed}_wrist_cam.png"
    Image.fromarray(top_img).save(p_top)
    Image.fromarray(wrist_img).save(p_wrist)
    preview_files.extend([str(p_top), str(p_wrist)])

  # 4. Benchmark dual-camera 512x512 render latency (50 rounds)
  for _ in range(5):
    renderer.update_scene(data, camera="top_cam", scene_option=opt_vis)
    _ = renderer.render()
    renderer.update_scene(data, camera="wrist_cam", scene_option=opt_vis)
    _ = renderer.render()

  n_bench = 50
  t_top, t_wrist, t_both = [], [], []
  for _ in range(n_bench):
    t0 = time.perf_counter()
    renderer.update_scene(data, camera="top_cam", scene_option=opt_vis)
    _ = renderer.render()
    t1 = time.perf_counter()
    renderer.update_scene(data, camera="wrist_cam", scene_option=opt_vis)
    _ = renderer.render()
    t2 = time.perf_counter()
    t_top.append((t1 - t0) * 1000.0)
    t_wrist.append((t2 - t1) * 1000.0)
    t_both.append((t2 - t0) * 1000.0)

  renderer.close()

  report = {
      "version": "v2_realistic_containers_and_soft_shadows",
      "xml_path": str(xml_path),
      "shadowsize": int(tex_model.vis.quality.shadowsize),
      "offsamples": int(tex_model.vis.quality.offsamples),
      "stat_extent": round(float(tex_model.stat.extent), 3),
      "camera_parity_errors": cam_errs,
      "container_ik_reachability": f"{ik_ok}/{ik_checks} ({round(100.0 * ik_ok / max(ik_checks, 1), 1)}%)",
      "render_bench_512x512_ms": {
          "rounds": n_bench,
          "top_cam_mean_ms": round(float(np.mean(t_top)), 2),
          "wrist_cam_mean_ms": round(float(np.mean(t_wrist)), 2),
          "dual_cam_mean_ms": round(float(np.mean(t_both)), 2),
          "dual_cam_p95_ms": round(float(np.percentile(t_both, 95)), 2),
          "budget_10ms_ok": float(np.mean(t_both)) < 10.0,
      },
      "previews": preview_files,
      "preview_layouts": layouts_info,
  }
  out_json = DUAL_DIR / "audit_out" / "textured_scene_verify.json"
  out_json.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
  return report


def main() -> None:
  mesh_paths = gpm.generate_all_meshes(MESH_DIR)
  print(f"[build] Generated {len(mesh_paths)} realistic OBJ meshes in {MESH_DIR}")
  tex_paths = generate_realistic_textures()
  print(f"[build] Generated {len(tex_paths)} realistic PNG textures in {TEX_DIR}")
  xml_path = build_realistic_xml(tex_paths, mesh_paths)
  print(f"[build] Wrote standalone realistic XML: {xml_path} ({xml_path.stat().st_size} bytes)")
  report = verify_and_render(xml_path)
  print("\n=== REALISTIC SCENE V2 VERIFY & RENDER REPORT ===")
  print(json.dumps(report, indent=2, ensure_ascii=False))


if __name__ == "__main__":
  main()
