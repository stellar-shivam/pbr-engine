"""
Offline Asset & Toksvig Mip Baker for Endless Android GLES 3.2 Forest Engine
===========================================================================
Extends d:/Games/pbr/pbr.py without modifying existing PC assets.
Generates:
  - 256x256 PBR Array Slices (with full 9-level Toksvig normal-variance mips):
      L0 pine_bark | L1 granite | L2 pine_needles | L3 snow_crust |
      L8 horizon_carpet | L9 timber_planks | L10 moss_cushion | L11 brushed_iron
  - 256x256 Alpha-Cutout Scots Pine Twig Sprig Atlas (`u_twigCutoutTex`, 9 mips
    with coverage-preserving needle thickening across mips!)
  - 128x128 L1-Resident Noise/IGN LUT (`u_noiseLut`)
  - 16x8 Biome Palette Swap Strip (`u_biomeLut`, 512 B)
Packs everything cleanly into `app/src/main/assets/world_assets.pak` (b"PGPK")
plus writes `twig_cutout_256.png` & `preview_phase0_assets.png` for inspection.
"""

from pathlib import Path
import struct
import sys
import numpy as np
from PIL import Image, ImageDraw

ROOT_PBR_DIR = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT_PBR_DIR))
import pbr  # noqa: E402


# -----------------------------------------------------------------------------
# Additional Procedural Materials Required by plan.md (Snow, Needles, Planks, Moss, Iron, Horizon)
# -----------------------------------------------------------------------------

def _height_to_pbr_maps(height, roughness, bump_scale, size, ao_strength=2.85):
    ao = pbr.compute_cavity_enhanced_ao(height, size, strength=ao_strength, macro_weight=0.30)
    eps = 1.0 / size
    dh_du = (np.roll(height, -1, axis=1) - np.roll(height, 1, axis=1)) / (2.0 * eps)
    dh_dv = (np.roll(height, -1, axis=0) - np.roll(height, 1, axis=0)) / (2.0 * eps)
    nx = -dh_du * bump_scale
    ny = -dh_dv * bump_scale
    nz = np.ones_like(nx, dtype=np.float32)
    inv = 1.0 / (np.sqrt(nx * nx + ny * ny + nz * nz) + 1e-8)
    nx *= inv
    ny *= inv
    nz *= inv
    return {"height": height, "ao": ao, "roughness": roughness, "nx": nx, "ny": ny, "nz": nz}


def gen_pine_needles_fields(size=1024):
    coords = np.linspace(0.0, 1.0, size, endpoint=False, dtype=np.float32)
    u, v = np.meshgrid(coords, coords)
    gaps = pbr.periodic_fbm(u, v, px=6, py=6, octaves=3, seed_x=11, seed_y=29)
    fine1 = pbr.periodic_fbm(u, v, px=24, py=24, octaves=3, seed_x=37, seed_y=13)
    fine2 = pbr.periodic_fbm(u + 0.31, v + 0.17, px=36, py=36, octaves=2, seed_x=71, seed_y=43)
    grit = pbr.periodic_value_noise(u, v, px=64, py=64, seed_x=19, seed_y=83)
    height = np.clip(0.32 * gaps + 0.30 * fine1 + 0.22 * fine2 + 0.16 * grit, 0.22, 0.94).astype(np.float32)
    roughness = np.clip(0.90 - height * 0.18, 0.68, 0.94).astype(np.float32)
    return _height_to_pbr_maps(height, roughness, bump_scale=0.018, size=size, ao_strength=2.1)


def gen_snow_crust_fields(size=1024):
    coords = np.linspace(0.0, 1.0, size, endpoint=False, dtype=np.float32)
    u, v = np.meshgrid(coords, coords)
    warp = (pbr.periodic_fbm(u, v, px=3, py=3, octaves=2, seed_x=17, seed_y=41) - 0.5) * 0.26
    sas_f = pbr.periodic_fbm(u + warp, v + warp * 0.65, px=3, py=3, octaves=3, seed_x=67, seed_y=83)
    crust = pbr.periodic_fbm(u, v, px=8, py=8, octaves=2, seed_x=97, seed_y=109)
    grit = pbr.periodic_value_noise(u, v, px=24, py=24, seed_x=13, seed_y=37)
    height = np.clip(0.58 * sas_f + 0.30 * crust + 0.12 * grit, 0.32, 0.96).astype(np.float32)
    roughness = np.clip(0.82 - 0.36 * pbr.smoothstep(0.38, 0.88, height), 0.38, 0.84).astype(np.float32)
    return _height_to_pbr_maps(height, roughness, bump_scale=0.010, size=size, ao_strength=1.25)


def gen_timber_planks_fields(size=1024):
    coords = np.linspace(0.0, 1.0, size, endpoint=False, dtype=np.float32)
    u, v = np.meshgrid(coords, coords)
    # 4 coarse sawmill timber planks along V (grain stretches cleanly along U with macro contrast surviving 256px mip0!)
    v_scaled = v * 4.0
    plank_id = np.floor(v_scaled)
    frac_v = v_scaled % 1.0
    seam_dist = np.abs(frac_v - 0.5)
    plank_seam = pbr.smoothstep(0.468, 0.492, 0.5 - seam_dist)
    plank_jit = (plank_id * 0.6180339) % 1.0
    u_off = (u + plank_jit) % 1.0

    # Macro waves (py=10..24) remain bold & readable at 256x256 while fine fibers (py=48) add closeup crispness
    knot_u = (u_off * 2.0 + 0.30) % 1.0 - 0.5
    knot_v = frac_v - 0.5
    knot_r = np.sqrt((knot_u * 2.0) ** 2 + (knot_v * 4.2) ** 2)
    knot_swirl = np.exp(-knot_r * 3.0) * 0.55
    knot_core = pbr.smoothstep(0.05, 0.25, knot_r)

    warp = (pbr.periodic_fbm(u_off, v, px=2, py=8, octaves=3, seed_x=7, seed_y=23) - 0.5) * 0.55 + knot_swirl
    rings_raw = 1.0 - np.abs(np.sin((v * 14.0 + warp * 3.5 + plank_jit * 6.283) * np.pi))
    rings = pbr.smoothstep(0.20, 0.85, rings_raw)

    f_bold = pbr.periodic_fbm(u_off, v, px=3, py=20, octaves=3, gain=0.58, seed_x=59, seed_y=91)
    fibers = pbr.smoothstep(0.22, 0.78, 1.0 - np.abs(2.0 * f_bold - 1.0))

    crack_n = pbr.periodic_fbm(u_off, v, px=2, py=16, octaves=2, seed_x=83, seed_y=19)
    cracks = pbr.smoothstep(0.03, 0.14, np.abs(crack_n - 0.49))

    hewn = pbr.periodic_value_noise(u_off, v, px=8, py=36, seed_x=43, seed_y=67)
    raw = (0.48 * rings + 0.36 * fibers + 0.16 * hewn) * (0.24 + 0.76 * cracks) * (0.30 + 0.70 * knot_core)
    raw = raw * (0.78 + 0.32 * ((plank_id * 0.41) % 1.0))
    height = np.clip(0.08 + 0.88 * plank_seam * np.clip(raw, 0.04, 1.0), 0.04, 0.96).astype(np.float32)
    roughness = np.clip(0.97 - 0.18 * height + (1.0 - cracks) * 0.08, 0.76, 0.98).astype(np.float32)
    maps = _height_to_pbr_maps(height, roughness, bump_scale=0.048, size=size, ao_strength=2.2)
    # Mix direct macro timber albedo-height modulation into AO channel so plank grain is bold & zero edge halo!
    maps["ao"] = np.clip(maps["ao"] * (0.58 + 0.56 * raw) * (0.45 + 0.55 * plank_seam), 0.05, 1.0).astype(np.float32)
    return maps


def gen_moss_cushion_fields(size=1024):
    coords = np.linspace(0.0, 1.0, size, endpoint=False, dtype=np.float32)
    u, v = np.meshgrid(coords, coords)
    f1, _ = pbr.periodic_worley_f1_f2(u, v, px=8, py=8, seed=19)
    puff = np.clip(1.0 - f1 * 1.4, 0.0, 1.0)
    micro = pbr.periodic_fbm(u, v, px=24, py=24, octaves=3, seed_x=31, seed_y=47)
    height = np.clip(0.62 * puff + 0.38 * micro, 0.04, 0.98).astype(np.float32)
    roughness = np.clip(0.95 - 0.16 * height, 0.74, 0.97).astype(np.float32)
    return _height_to_pbr_maps(height, roughness, bump_scale=0.024, size=size, ao_strength=3.0)


def gen_brushed_iron_fields(size=1024):
    coords = np.linspace(0.0, 1.0, size, endpoint=False, dtype=np.float32)
    u, v = np.meshgrid(coords, coords)
    scratch = pbr.periodic_fbm(u, v, px=24, py=3, octaves=3, seed_x=5, seed_y=61)
    pits = pbr.periodic_fbm(u, v, px=16, py=16, octaves=3, seed_x=73, seed_y=89)
    height = np.clip(0.64 + (scratch - 0.5) * 0.34 - (1.0 - pits) * 0.20, 0.10, 0.96).astype(np.float32)
    roughness = np.clip(0.46 - 0.22 * pbr.smoothstep(0.4, 0.85, height), 0.20, 0.54).astype(np.float32)
    return _height_to_pbr_maps(height, roughness, bump_scale=0.015, size=size, ao_strength=2.4)


def gen_horizon_carpet(size=256):
    coords = np.linspace(0.0, 1.0, size, endpoint=False, dtype=np.float32)
    u, v = np.meshgrid(coords, coords)  # v=0 spire tip, v=1 forest floor
    tree_col = pbr.periodic_fbm(u, v, px=24, py=4, octaves=3, seed_x=13, seed_y=29)
    needle = pbr.periodic_fbm(u, v, px=36, py=24, octaves=2, seed_x=41, seed_y=67)
    spire_ao = np.clip((1.0 - v * 0.72) * (0.48 + 0.60 * tree_col), 0.18, 0.96)
    frost_tip = np.clip((1.0 - v * 1.25) * 0.55 + (needle - 0.40) * 0.65, 0.0, 0.88)
    nx = np.clip(0.5 + (tree_col - 0.5) * 0.72, 0.0, 1.0)
    ny = np.clip(0.5 + (needle - 0.45) * 0.52 + (1.0 - v) * 0.18, 0.0, 1.0)
    rgba = np.stack([
        (spire_ao * 255).astype(np.uint8),
        (frost_tip * 255).astype(np.uint8),
        (nx * 255).astype(np.uint8),
        (ny * 255).astype(np.uint8),
    ], axis=-1)
    mips = []
    cur = rgba
    while cur.shape[0] >= 1:
        mips.append(cur)
        s = cur.shape[0] // 2
        if s < 1:
            break
        cur = cur.reshape(s, 2, s, 2, 4).mean(axis=(1, 3)).astype(np.uint8)
    return mips


# -----------------------------------------------------------------------------
# High-Detail 256x256 Frosted Scots-Pine Cutout Twig Sprig (`u_twigCutoutTex`)
# R = Needle/Bark Detail Mask | G = Snow/Hoarfrost Tip | B = Thin SSS | A = Coverage-Preserving Alpha
# -----------------------------------------------------------------------------

def gen_pine_twig_cutout_mips(size=256):
    # Render crisp analytical pine sprig at 512x512 then downsample cleanly with mip-coverage thickening!
    S = size * 2
    y_grid, x_grid = np.mgrid[0:S, 0:S].astype(np.float32) / float(S)
    # y=1 bottom stem attach, y=0 twig tip
    ux = x_grid * 2.0 - 1.0
    vy = 1.0 - y_grid  # 0 at stem base -> 1 at branch tip

    # Central wispy woody stem + 6 delicate fine side sub-twigs with dense hoarfrost pine needles!
    stem_d = np.abs(ux - 0.02 * np.sin(vy * 6.0)) - (0.022 * (1.0 - 0.65 * vy))
    b1_x = ux - (vy - 0.16) * 0.86
    b1_d = np.where((vy > 0.14) & (vy < 0.74), np.abs(b1_x) - 0.013 * (1.0 - (vy - 0.14) / 0.60), 1.0)
    b2_x = ux + (vy - 0.22) * 0.86
    b2_d = np.where((vy > 0.20) & (vy < 0.80), np.abs(b2_x) - 0.013 * (1.0 - (vy - 0.20) / 0.60), 1.0)
    b3_x = ux - (vy - 0.42) * 0.72
    b3_d = np.where((vy > 0.40) & (vy < 0.88), np.abs(b3_x) - 0.010 * (1.0 - (vy - 0.40) / 0.48), 1.0)
    b4_x = ux + (vy - 0.46) * 0.70
    b4_d = np.where((vy > 0.44) & (vy < 0.90), np.abs(b4_x) - 0.010 * (1.0 - (vy - 0.44) / 0.46), 1.0)
    b5_x = ux - (vy - 0.64) * 0.56
    b5_d = np.where((vy > 0.62) & (vy < 0.94), np.abs(b5_x) - 0.008 * (1.0 - (vy - 0.62) / 0.32), 1.0)
    b6_x = ux + (vy - 0.68) * 0.54
    b6_d = np.where((vy > 0.66) & (vy < 0.95), np.abs(b6_x) - 0.008 * (1.0 - (vy - 0.66) / 0.29), 1.0)
    wood_d = np.minimum(np.minimum(np.minimum(stem_d, np.minimum(b1_d, b2_d)), np.minimum(b3_d, b4_d)), np.minimum(b5_d, b6_d))

    # Crisp fine radiating needle tufts (~3x thinner + heavier frosted needle lace)
    needle_sdf = np.full_like(ux, 1.0)
    frost_acc = np.zeros_like(ux)
    sss_acc = np.zeros_like(ux)
    rng = np.random.default_rng(42)

    centers = []
    for k in range(56):
        t = 0.06 + (k / 55.0) * 0.84
        centers.append((0.02 * np.sin(t * 6.0), t, 0.92))
    for k in range(44):
        t = 0.16 + (k / 43.0) * 0.56
        centers.append(((t - 0.16) * 0.86, t, 0.84))
        centers.append((-(t - 0.22) * 0.86, t + 0.02, 0.84))
    for k in range(32):
        t = 0.42 + (k / 31.0) * 0.44
        centers.append(((t - 0.42) * 0.72, t, 0.72))
        centers.append((-(t - 0.46) * 0.70, t + 0.02, 0.72))

    for (cx, cy, scl) in centers:
        side = -1.0 if rng.random() < 0.5 else 1.0
        for _n in range(8):
            ang = side * (0.30 + rng.random() * 1.12) + (rng.random() - 0.5) * 0.38
            nlen = (0.088 + rng.random() * 0.105) * scl * (1.0 - 0.20 * cy)
            dx, dy = np.sin(ang), np.cos(ang) * 0.88
            px = ux - cx
            py = vy - cy
            proj = np.clip(px * dx + py * dy, 0.0, nlen)
            perp = np.abs(px * dy - py * dx)
            half_w = 0.0056 * (1.0 - 0.40 * (proj / max(nlen, 1e-4)))
            d = perp - half_w
            inside = np.where((proj > 0.0) & (proj < nlen), d, 1.0)
            needle_sdf = np.minimum(needle_sdf, inside)
            tip_t = proj / max(nlen, 1e-4)
            is_hit = inside < 0.0085
            frost_acc = np.where(is_hit, np.maximum(frost_acc, np.clip((tip_t - 0.14) * 1.45 + dy * 0.36, 0.0, 1.0)), frost_acc)
            sss_acc = np.where(is_hit, np.maximum(sss_acc, 0.48 + 0.52 * tip_t), sss_acc)

    combined_d = np.minimum(wood_d, needle_sdf)
    alpha = np.clip(0.5 - combined_d / 0.008, 0.0, 1.0)
    is_wood = wood_d < needle_sdf + 0.002
    detail = np.where(is_wood, 0.34, 0.62 + 0.28 * (1.0 - frost_acc))
    frost_acc = np.where(is_wood, 0.15, frost_acc)
    sss_acc = np.where(is_wood, 0.08, sss_acc)

    rgba_hi = np.stack([
        np.clip(detail * 255, 0, 255).astype(np.uint8),
        np.clip(frost_acc * 255, 0, 255).astype(np.uint8),
        np.clip(sss_acc * 255, 0, 255).astype(np.uint8),
        np.clip(alpha * 255, 0, 255).astype(np.uint8),
    ], axis=-1)

    # First downsample 512 -> 256 base level
    lvl0 = rgba_hi.reshape(size, 2, size, 2, 4).mean(axis=(1, 3)).astype(np.uint8)
    mips = [lvl0]
    cur_f = lvl0.astype(np.float32) / 255.0
    mip_idx = 1
    while cur_f.shape[0] > 1:
        ns = cur_f.shape[0] // 2
        cur_f = cur_f.reshape(ns, 2, ns, 2, 4).mean(axis=(1, 3))
        # Alpha-Coverage Preservation: boost mip alpha gently so distant cutout pine needles stay solid!
        boost = 1.0 + min(mip_idx, 4) * 0.22
        cur_out = cur_f.copy()
        cur_out[..., 3] = np.clip(cur_f[..., 3] * boost, 0.0, 1.0)
        mips.append(np.clip(cur_out * 255.0, 0, 255).astype(np.uint8))
        mip_idx += 1
    return mips


def gen_noise_lut_128():
    N = 128
    coords = np.linspace(0.0, 1.0, N, endpoint=False, dtype=np.float32)
    u, v = np.meshgrid(coords, coords)
    y_i, x_i = np.mgrid[0:N, 0:N].astype(np.float32)
    fbm = pbr.periodic_fbm(u, v, px=8, py=8, octaves=3, seed_x=3, seed_y=11)
    grit = np.power(pbr.periodic_value_noise(u, v, px=24, py=24, seed_x=17, seed_y=43), 0.8)
    ign = (52.9829189 * ((0.06711056 * x_i + 0.00583715 * y_i) % 1.0)) % 1.0
    b2 = pbr.hash2(x_i * 1.7 + y_i * 17.0, y_i * 1.3 + x_i * 31.0)
    blue = (ign * 0.72 + b2 * 0.28) % 1.0
    sss = pbr.periodic_fbm(u + 0.37, v + 0.19, px=6, py=6, octaves=3, seed_x=53, seed_y=79)
    return np.stack([
        (np.clip(fbm, 0, 1) * 255).astype(np.uint8),
        (np.clip(grit, 0, 1) * 255).astype(np.uint8),
        (np.clip(blue, 0, 1) * 255).astype(np.uint8),
        (np.clip(sss, 0, 1) * 255).astype(np.uint8),
    ], axis=-1)


def gen_biome_lut_16x8():
    palettes = [
        [[61,56,59],[138,87,61],[82,92,112],[222,235,252],[51,61,56],[194,133,97],[128,89,61],[56,94,54],[72,76,84],[224,214,224]],
        [[58,54,52],[122,82,60],[94,102,116],[238,244,255],[42,72,56],[168,176,192],[142,102,72],[64,108,58],[80,86,96],[228,236,246]],
        [[55,46,42],[118,74,48],[86,84,82],[168,142,108],[184,96,38],[198,112,48],[132,88,52],[78,104,42],[70,70,74],[202,138,68]],
        [[38,44,58],[68,74,94],[64,74,96],[172,196,232],[32,48,62],[98,118,162],[84,78,86],[40,68,76],[56,64,82],[184,204,234]],
    ]
    arr = np.zeros((8, 16, 4), dtype=np.uint8)
    for r, cols in enumerate(palettes):
        for c, rgb in enumerate(cols):
            arr[r, c, :3] = rgb
            arr[r, c, 3] = 255
    return arr


def build_mips_from_maps(maps, start_size=256, toksvig_k=0.45):
    mips = []
    s = start_size
    while s >= 1:
        mips.append(pbr.downsample_tile_toksvig(maps, s, toksvig_k=toksvig_k))
        s //= 2
    return mips


def write_pak_and_previews():
    tools_dir = Path(__file__).resolve().parent
    assets_dir = tools_dir.parent / "app" / "src" / "main" / "assets"
    assets_dir.mkdir(parents=True, exist_ok=True)

    print("Generating 256x256 PBR array slices + 9-level Toksvig mips...")
    pbr_entries = [
        ("L0_bark", 0, pbr.get_master_maps("pine_log", 512)),
        ("L1_stone", 1, pbr.get_master_maps("stone", 512)),
        ("L2_needles", 2, gen_pine_needles_fields(512)),
        ("L3_snow", 3, gen_snow_crust_fields(512)),
        ("L9_timber", 9, gen_timber_planks_fields(512)),
        ("L10_moss", 10, gen_moss_cushion_fields(512)),
        ("L11_iron", 11, gen_brushed_iron_fields(512)),
    ]

    packed_blobs = []
    def add_blob(name, w, h, layers, mip_cnt, fmt_tag, data_bytes):
        packed_blobs.append((name.encode("ascii")[:31].ljust(32, b"\x00"), w, h, layers, mip_cnt, fmt_tag, data_bytes))

    layer_lvl0_imgs = {}
    for name, _idx, maps in pbr_entries:
        mips = build_mips_from_maps(maps, start_size=256, toksvig_k=0.45)
        layer_lvl0_imgs[name] = mips[0]
        raw = b"".join(np.ascontiguousarray(m, dtype=np.uint8).tobytes() for m in mips)
        add_blob(name, 256, 256, 1, len(mips), 1, raw)

    horizon_mips = gen_horizon_carpet(256)
    layer_lvl0_imgs["L8_horizon"] = horizon_mips[0]
    add_blob("L8_horizon", 256, 256, 1, len(horizon_mips), 1, b"".join(np.ascontiguousarray(m).tobytes() for m in horizon_mips))

    print("Generating 256x256 coverage-preserving Scots-pine twig cutout mips...")
    twig_mips = gen_pine_twig_cutout_mips(256)
    Image.fromarray(twig_mips[0], mode="RGBA").save(str(tools_dir / "twig_cutout_256.png"), optimize=True)
    add_blob("twig_cutout", 256, 256, 1, len(twig_mips), 2, b"".join(np.ascontiguousarray(m).tobytes() for m in twig_mips))

    noise_lut = gen_noise_lut_128()
    add_blob("noise_lut", 128, 128, 1, 1, 1, np.ascontiguousarray(noise_lut).tobytes())

    biome_lut = gen_biome_lut_16x8()
    add_blob("biome_lut", 16, 8, 1, 1, 1, np.ascontiguousarray(biome_lut).tobytes())

    # Assemble PGPK v1 binary container (`PGPK`, u32 count, table: 32s + 7*u32, raw payloads)
    header_sz = 8 + len(packed_blobs) * (32 + 28)
    offset = header_sz
    out = bytearray(struct.pack("<4sI", b"PGPK", len(packed_blobs)))
    payload = bytearray()
    for name_b, w, h, layers, mip_cnt, fmt_tag, data_b in packed_blobs:
        out.extend(struct.pack("<32s7I", name_b, w, h, layers, mip_cnt, fmt_tag, offset, len(data_b)))
        payload.extend(data_b)
        offset += len(data_b)
    pak_path = assets_dir / "world_assets.pak"
    pak_path.write_bytes(bytes(out) + bytes(payload))
    total_b = len(out) + len(payload)
    print(f"Wrote {pak_path} ({total_b} bytes total -> {total_b/1024:.1f} KB, {len(packed_blobs)} assets)")

    # Build clean visual preview grid showing Twig Cutout + Snow + Timber + Moss + Iron!
    tile = 256
    pad = 12
    sheet = Image.new("RGB", (tile * 4 + pad * 5, tile * 2 + pad * 3), (18, 22, 30))
    draw = ImageDraw.Draw(sheet)

    def tint_preview(rgba, base_rgb):
        ao = rgba[..., 0].astype(np.float32) / 255.0
        sh = np.clip((0.35 + 0.9 * ao)[..., None] * np.array(base_rgb, dtype=np.float32), 0, 1)
        return Image.fromarray((sh * 255).astype(np.uint8), mode="RGB")

    # Composite Twig Cutout cleanly over Golden Sunset Sky backdrop to inspect alpha cutout crispness!
    tw = twig_mips[0].astype(np.float32) / 255.0
    tw_a = (tw[..., 3] > 0.36).astype(np.float32)[..., None]
    tw_col = tw[..., :1] * (1.0 - tw[..., 1:2]) * np.array([0.14, 0.22, 0.14]) + tw[..., 1:2] * np.array([0.96, 0.94, 0.98])
    bg_y = np.linspace(0.95, 0.65, 256)[:, None, None]
    bg_sky = np.repeat(np.array([0.96, 0.66, 0.38]) * bg_y, 256, axis=1)
    twig_comp = Image.fromarray((np.clip(tw_col * tw_a + bg_sky * (1.0 - tw_a), 0, 1) * 255).astype(np.uint8))

    panels = [
        (twig_comp, "Twig Cutout (Sunset Alpha Test)"),
        (Image.fromarray(np.stack([twig_mips[0][..., 3]] * 3, axis=-1)), "Twig Alpha Mask (Mips Thickened)"),
        (tint_preview(layer_lvl0_imgs["L3_snow"], (0.88, 0.93, 1.0)), "L3 Snow Sastrugi (256x256 Toksvig)"),
        (tint_preview(layer_lvl0_imgs["L2_needles"], (0.16, 0.24, 0.16)), "L2 Pine Needles (256x256)"),
        (tint_preview(layer_lvl0_imgs["L9_timber"], (0.55, 0.36, 0.22)), "L9 Hewn Timber Planks"),
        (tint_preview(layer_lvl0_imgs["L10_moss"], (0.24, 0.42, 0.20)), "L10 Forest Moss Cushion"),
        (tint_preview(layer_lvl0_imgs["L11_iron"], (0.34, 0.37, 0.42)), "L11 Brushed Dark Iron"),
        (Image.fromarray(noise_lut[..., :3]).resize((tile, tile)), "128x128 Noise+Grit+BlueDither LUT"),
    ]
    for i, (im, label) in enumerate(panels):
        c, r = i % 4, i // 4
        px, py = pad + c * (tile + pad), pad + r * (tile + pad)
        sheet.paste(im.resize((tile, tile)), (px, py))
        draw.rectangle([px, py, px + tile, py + 18], fill=(10, 13, 19))
        draw.text((px + 6, py + 3), label, fill=(240, 232, 210))

    prev_path = tools_dir / "preview_phase0_assets.png"
    sheet.save(str(prev_path), optimize=True)
    print(f"Saved visual inspection sheet: {prev_path}")


if __name__ == "__main__":
    write_pak_and_previews()
