"""
Smart 1-Texture-Tap Game PBR Asset Collection & Atlas Generator
==============================================================
Produces a unified collection of 100% seamless, zero-albedo-tap PBR materials:
  1. Pine Tree Log (`pine_log`)        — rugged layered bark plates, fissures & fibers.
  2. Weathered Stone (`stone`)          — stratified rock facets, fracture cracks & mineral grain.
  3. Leaf Canopy Cluster (`leaf`)       — overlapping 3D botanical leaves for bushes & tree canopies.
  4. Ground Turf Grass (`grass`)        — flat ground soil, moss & short natural grass tufts for terrain.
  5. Swaying Grass Blade (`swaying_grass`) — folded keel, vascular veins & waxy cuticle for 3D grass blades.

Smart 1-Tap RGBA Packing Format (`assets/<name>_pbr_packed.png`, 1024x1024):
  - Albedo (0 taps): Uniform linear RGB color per material.
  - R: Enhanced AO (centered at 0.50 via periodic multi-scale FFT cavity occlusion:
       < 0.50 darkens crevices/undercuts/roots, > 0.50 adds material-specific specular highlights).
  - G: Roughness (microfacet roughness).
  - B: Tangent Normal X (nx in [-1, 1] -> [0, 1]).
  - A: Tangent Normal Y (ny in [-1, 1] -> [0, 1]).
    Shader reconstructs nz = sqrt(max(0.0, 1.0 - nx^2 - ny^2)).

Texture Atlases (2x2: TL=pine_log, TR=stone, BL=leaf, BR=grass):
  - `assets/pbr_atlas_full_2048.png`: 2048x2048 (4 x 1024x1024 quadrants, 16 MB RGBA8).
  - `assets/pbr_atlas_galaxy_a12_512.png`: 512x512 (4 x 256x256 vector-renormalized quadrants,
    1.0 MB RGBA8 / ~16-64 KB active mip footprint for Galaxy A12 PowerVR GE8320 / Mali-G52 L1/L2 cache).
Dedicated Swaying Grass Textures:
  - `assets/swaying_grass_pbr_packed.png`: 1024x1024 RGBA8 (Full-Res).
  - `assets/swaying_grass_galaxy_a12_256.png`: 256x256 RGBA8 (Galaxy A12 cache-fit).
"""

import argparse
from pathlib import Path
import struct
import numpy as np
from PIL import Image, ImageDraw, ImageFont


# =============================================================================
# 1. Periodic C2 Procedural Noise & FFT Cavity Engine
# =============================================================================

def hash2(ix, iy):
    """Deterministic 2D hash returning values in [0, 1)."""
    n = np.sin(ix * 127.1 + iy * 311.7) * 43758.5453123
    return n - np.floor(n)


def hash2_2d(ix, iy):
    """2-component deterministic hash for Worley/cellular points."""
    n1 = np.sin(ix * 127.1 + iy * 311.7) * 43758.5453123
    n2 = np.sin(ix * 269.5 + iy * 183.3) * 43758.5453123
    return n1 - np.floor(n1), n2 - np.floor(n2)


def periodic_value_noise(u, v, px, py, seed_x=0, seed_y=0):
    """C2-continuous seamless 2D value noise periodic over [0, 1) with integer periods."""
    u_w = u - np.floor(u)
    v_w = v - np.floor(v)

    x = u_w * px
    y = v_w * py

    ix0 = np.floor(x).astype(np.int64) % px
    iy0 = np.floor(y).astype(np.int64) % py
    ix1 = (ix0 + 1) % px
    iy1 = (iy0 + 1) % py

    fx = x - np.floor(x)
    fy = y - np.floor(y)

    ux = fx * fx * fx * (fx * (fx * 6.0 - 15.0) + 10.0)
    uy = fy * fy * fy * (fy * (fy * 6.0 - 15.0) + 10.0)

    a = hash2(ix0 + seed_x, iy0 + seed_y)
    b = hash2(ix1 + seed_x, iy0 + seed_y)
    c = hash2(ix0 + seed_x, iy1 + seed_y)
    d = hash2(ix1 + seed_x, iy1 + seed_y)

    return a + (b - a) * ux + (c - a) * uy + (a - b - c + d) * ux * uy


def periodic_fbm(u, v, px, py, octaves=4, gain=0.5, seed_x=0, seed_y=0):
    """Seamless multi-octave FBM doubling integer periods per octave."""
    val = np.zeros_like(u, dtype=np.float32)
    amp = 1.0
    norm = 0.0
    cur_px, cur_py = int(px), int(py)
    for oct_idx in range(octaves):
        val += amp * periodic_value_noise(
            u, v, cur_px, cur_py, seed_x=seed_x + oct_idx * 17, seed_y=seed_y + oct_idx * 31
        )
        norm += amp
        amp *= gain
        cur_px *= 2
        cur_py *= 2
    return val / norm


def periodic_worley_f1_f2(u, v, px, py, seed=0):
    """Seamless periodic Voronoi/Worley F1 and F2 distances."""
    u_w = u - np.floor(u)
    v_w = v - np.floor(v)
    x = u_w * px
    y = v_w * py
    ix = np.floor(x).astype(np.int64)
    iy = np.floor(y).astype(np.int64)
    fx = x - ix
    fy = y - iy

    f1 = np.full_like(x, 1e9, dtype=np.float32)
    f2 = np.full_like(x, 1e9, dtype=np.float32)
    for dy in (-1, 0, 1):
        for dx in (-1, 0, 1):
            cx = (ix + dx) % px + seed * 37
            cy = (iy + dy) % py + seed * 59
            jx, jy = hash2_2d(cx, cy)
            rx = dx + jx - fx
            ry = dy + jy - fy
            d = np.sqrt(rx * rx + ry * ry)
            m = d < f1
            f2 = np.where(m, f1, np.minimum(f2, d))
            f1 = np.where(m, d, f1)
    return f1, f2


def periodic_gaussian_blur(field, sigma):
    """Exact 100% periodic 2D Gaussian blur via FFT."""
    H, W = field.shape
    fy = np.fft.fftfreq(H)[:, None]
    fx = np.fft.rfftfreq(W)[None, :]
    gauss_fft = np.exp(-2.0 * (np.pi ** 2) * (sigma ** 2) * (fx ** 2 + fy ** 2))
    return np.fft.irfft2(np.fft.rfft2(field) * gauss_fft, s=(H, W)).astype(np.float32)


def compute_cavity_enhanced_ao(height, size, strength=2.85, macro_weight=0.32):
    """Computes multi-scale periodic cavity Enhanced AO centered around 0.50."""
    blur_fine = periodic_gaussian_blur(height, sigma=max(2.0, size / 200.0))
    blur_med = periodic_gaussian_blur(height, sigma=max(6.0, size / 64.0))
    blur_wide = periodic_gaussian_blur(height, sigma=max(16.0, size / 24.0))

    cavity = (
        0.35 * (height - blur_fine)
        + 0.40 * (height - blur_med)
        + 0.25 * (height - blur_wide)
    )
    ao_signal = (1.0 - macro_weight) * cavity + macro_weight * (height - float(np.mean(height)))
    return np.clip(0.50 + ao_signal * strength, 0.0, 1.0)


def smoothstep(edge0, edge1, x):
    t = np.clip((x - edge0) / (edge1 - edge0 + 1e-8), 0.0, 1.0)
    return t * t * (3.0 - 2.0 * t)


# =============================================================================
# 2. Material Generators
#    - pine_log & stone: KEPT IDENTICAL as requested.
#    - leaf: REWORKED into a realistic collection of overlapping canopy leaves.
#    - grass: REWORKED into realistic flat-ground meadow turf & soil.
#    - swaying_grass: NEW realistic 3D grass-blade texture (keel, veins, root AO).
# =============================================================================

def generate_pine_log_fields(size=1024):
    """Pine Tree Log Bark (kept unchanged): vertical bark ridges, shingled scales, fibers & corky grain."""
    coords = np.linspace(0.0, 1.0, size, endpoint=False, dtype=np.float32)
    u, v = np.meshgrid(coords, coords)

    warp_u = (periodic_fbm(u, v, px=5, py=2, octaves=4, seed_x=11, seed_y=5) - 0.5) * 0.11
    warp_v = (periodic_fbm(u, v, px=5, py=2, octaves=4, seed_x=43, seed_y=19) - 0.5) * 0.08
    uw, vw = u + warp_u, v + warp_v

    r_n1 = periodic_fbm(uw, vw, px=14, py=2, octaves=5, gain=0.52, seed_x=3, seed_y=7)
    r_n2 = periodic_fbm(uw + 0.23, vw + 0.11, px=22, py=3, octaves=4, gain=0.50, seed_x=29, seed_y=41)
    ridges_1 = np.power(np.clip(1.0 - np.abs(2.0 * r_n1 - 1.0), 0.0, 1.0), 0.70)
    ridges_2 = np.power(np.clip(1.0 - np.abs(2.0 * r_n2 - 1.0), 0.0, 1.0), 0.85)
    bark_mass = smoothstep(0.14, 0.76, 0.58 * ridges_1 + 0.42 * ridges_2)

    scale_base = periodic_fbm(uw, vw, px=14, py=6, octaves=4, gain=0.5, seed_x=79, seed_y=97)
    phase = scale_base * (2.0 * np.pi * 4.5) + v * (2.0 * np.pi * 4.0)
    asym_wave = np.sin(phase) + 0.38 * np.sin(2.0 * phase) + 0.14 * np.sin(3.0 * phase)
    layered_scales = np.clip(asym_wave * 0.37 + 0.5, 0.0, 1.0) * smoothstep(0.15, 0.65, bark_mass)

    fibers = periodic_fbm(uw, vw, px=56, py=8, octaves=4, gain=0.55, seed_x=107, seed_y=53)
    fine_fibers = periodic_fbm(uw, vw, px=112, py=14, octaves=3, gain=0.5, seed_x=131, seed_y=71)
    cork_micro = periodic_fbm(u, v, px=192, py=96, octaves=2, gain=0.5, seed_x=163, seed_y=89)

    height = np.clip(
        0.46 * bark_mass
        + 0.24 * layered_scales
        + 0.16 * fibers * (0.35 + 0.65 * bark_mass)
        + 0.08 * fine_fibers
        + 0.06 * cork_micro,
        0.0,
        1.0,
    )
    enhanced_ao = compute_cavity_enhanced_ao(height, size, strength=2.85, macro_weight=0.32)
    roughness = np.clip(0.95 - 0.22 * bark_mass - 0.14 * layered_scales - 0.04 * fibers, 0.55, 0.98)
    return height, enhanced_ao, roughness, 0.022


def generate_stone_fields(size=1024):
    """Weathered Granite/Slate Stone (kept unchanged): angular rock facets, strata ledges, cracks & mineral grain."""
    coords = np.linspace(0.0, 1.0, size, endpoint=False, dtype=np.float32)
    u, v = np.meshgrid(coords, coords)

    warp_u = (periodic_fbm(u, v, px=4, py=4, octaves=4, seed_x=21, seed_y=9) - 0.5) * 0.12
    warp_v = (periodic_fbm(u, v, px=4, py=4, octaves=4, seed_x=57, seed_y=33) - 0.5) * 0.12
    uw, vw = u + warp_u, v + warp_v

    f1, f2 = periodic_worley_f1_f2(uw, vw, px=5, py=5, seed=3)
    facet_blocks = smoothstep(0.02, 0.24, f2 - f1) * (0.55 + 0.45 * np.clip(1.0 - f1 * 0.85, 0.0, 1.0))

    strata_n = periodic_fbm(uw, vw, px=4, py=7, octaves=4, gain=0.5, seed_x=83, seed_y=12)
    strata_phase = strata_n * (2.0 * np.pi * 4.0) + v * (2.0 * np.pi * 2.0)
    strata = np.clip((np.sin(strata_phase) + 0.35 * np.sin(2.0 * strata_phase)) * 0.40 + 0.5, 0.0, 1.0)

    crack_n1 = periodic_fbm(uw, vw, px=7, py=7, octaves=5, gain=0.52, seed_x=91, seed_y=47)
    crack_1 = smoothstep(0.03, 0.18, np.abs(2.0 * crack_n1 - 1.0))

    crack_n2 = periodic_fbm(uw + 0.19, vw - 0.13, px=16, py=16, octaves=4, gain=0.50, seed_x=115, seed_y=77)
    crack_2 = smoothstep(0.02, 0.14, np.abs(2.0 * crack_n2 - 1.0))
    fractures = crack_1 * (0.55 + 0.45 * crack_2)

    pits_n = periodic_fbm(u, v, px=28, py=28, octaves=3, seed_x=141, seed_y=63)
    pits = smoothstep(0.24, 0.42, pits_n)
    mineral_grain = periodic_fbm(u, v, px=144, py=144, octaves=3, gain=0.55, seed_x=173, seed_y=101)

    height = np.clip(
        (0.42 * facet_blocks + 0.28 * strata + 0.12 * mineral_grain) * (0.28 + 0.72 * fractures) * (0.76 + 0.24 * pits)
        + 0.08 * mineral_grain,
        0.0,
        1.0,
    )

    enhanced_ao = compute_cavity_enhanced_ao(height, size, strength=3.10, macro_weight=0.35)
    roughness = np.clip(
        0.92 - 0.28 * fractures * facet_blocks - 0.15 * strata - 0.12 * (mineral_grain > 0.62).astype(np.float32),
        0.38,
        0.96,
    )
    return height, enhanced_ao, roughness, 0.024


def generate_leaf_fields(size=1024):
    """
    Reworked Botanical Foliage Cluster (`leaf`):
    A dense, 100% seamless collection of ~280 overlapping 3D-tilted leaves layered across
    6 canopy depths for bushes and tree canopies.
    Each leaf has ovate silhouette, central midrib, branching lateral veins, 3D cupping & tilt.
    """
    rng = np.random.default_rng(4207)

    # Dark shadowed inner-canopy twig/foliage background
    coords = np.linspace(0.0, 1.0, size, endpoint=False, dtype=np.float32)
    u, v = np.meshgrid(coords, coords)
    bg_foliage = periodic_fbm(u, v, px=16, py=16, octaves=3, seed_x=5, seed_y=11) * 0.20 + 0.08
    height = bg_foliage.astype(np.float32)
    rough_buf = np.full((size, size), 0.62, dtype=np.float32)
    vein_buf = np.zeros((size, size), dtype=np.float32)

    scale = size / 1024.0
    num_layers = 6
    leaves_per_layer = 64

    # Stratified jittered grid centers per layer to avoid empty gaps & maintain lush overlap
    grid_n = 8  # 8x8 = 64 cells
    for layer in range(num_layers):
        z_base = 0.18 + (layer / (num_layers - 1)) * 0.56
        layer_idx = 0
        for gy in range(grid_n):
            for gx in range(grid_n):
                if layer_idx >= leaves_per_layer:
                    break
                layer_idx += 1

                cx = int(((gx + rng.uniform(0.15, 0.85)) / grid_n) * size) % size
                cy = int(((gy + rng.uniform(0.15, 0.85)) / grid_n) * size) % size

                half_h = rng.uniform(58.0, 88.0) * scale
                half_w = half_h * rng.uniform(0.44, 0.58)
                angle = rng.uniform(0.0, 2.0 * np.pi)
                bend = rng.uniform(-0.22, 0.22)
                tilt_x = rng.uniform(-0.07, 0.07)
                tilt_y = rng.uniform(-0.09, 0.09)

                r_px = int(np.ceil(half_h * 1.18))
                dy_1d = np.arange(-r_px, r_px + 1, dtype=np.float32)
                dx_1d = np.arange(-r_px, r_px + 1, dtype=np.float32)
                dy_g, dx_g = np.meshgrid(dy_1d, dx_1d, indexing="ij")

                ca, sa = np.cos(angle), np.sin(angle)
                lx = dx_g * ca + dy_g * sa
                ly = -dx_g * sa + dy_g * ca

                ul = lx / half_w
                vl = ly / half_h
                uc = ul - bend * (vl * vl - 0.3)

                tv = np.clip((vl + 1.0) * 0.5, 0.0, 1.0)
                w_prof = np.power(np.sin(tv * np.pi), 0.72) * (1.0 - 0.25 * tv)
                inside = (np.abs(vl) <= 1.0) & (np.abs(uc) <= w_prof)

                # Normalized lateral position inside leaf blade [-1, 1]
                lat_norm = np.clip(np.abs(uc) / (w_prof + 1e-5), 0.0, 1.0)

                # Raised central midrib + curved V-fold lamina + branching chevron veins
                midrib = np.exp(-np.abs(uc) * 12.0) * (0.09 * (1.0 - tv * 0.55))
                vein_phase = (np.abs(uc) * 4.2 - tv * 5.8) * np.pi
                lat_veins = np.power(np.clip(1.0 - np.abs(np.sin(vein_phase)), 0.0, 1.0), 4.5) * 0.038 * (1.0 - lat_norm * 0.4)
                # Natural leaf cupping & rolled margin bevel
                cup = 0.055 * (1.0 - np.power(lat_norm, 1.6)) + 0.035 * np.sin(tv * np.pi)
                margin_bevel = smoothstep(1.0, 0.82, lat_norm)

                leaf_h = (
                    z_base
                    + (cup + midrib + lat_veins + tilt_x * ul + tilt_y * vl) * margin_bevel
                )
                leaf_h = np.clip(leaf_h, 0.02, 0.99)

                # Smooth edge feather over 1.5 pixels to keep normals clean
                ys = (cy + np.arange(-r_px, r_px + 1, dtype=np.int64)) % size
                xs = (cx + np.arange(-r_px, r_px + 1, dtype=np.int64)) % size
                patch_idx = np.ix_(ys, xs)

                cur_h = height[patch_idx]
                # Painter's Z-buffer overwrite on each overlapping upper layer
                mask = inside & (leaf_h > cur_h)
                if np.any(mask):
                    height[patch_idx] = np.where(mask, leaf_h, cur_h)
                    leaf_vein = np.clip(midrib * 9.0 + lat_veins * 15.0, 0.0, 1.0)
                    vein_buf[patch_idx] = np.where(mask, leaf_vein, vein_buf[patch_idx])
                    # Waxy smooth cuticle on leaf blade (~0.24-0.34), slightly rougher on veins (~0.52)
                    leaf_r = np.clip(0.26 + 0.26 * leaf_vein + 0.06 * (1.0 - layer / num_layers), 0.20, 0.65)
                    rough_buf[patch_idx] = np.where(mask, leaf_r, rough_buf[patch_idx])

    # Subtle waxy epidermal micro-texture across leaves
    epidermis = periodic_fbm(u, v, px=160, py=160, octaves=2, seed_x=97, seed_y=131)
    height = np.clip(height * 0.96 + epidermis * 0.04, 0.0, 1.0)

    # Strong cavity AO: darkens leaf overlaps & deep canopy gaps (< 0.50), lifts sunlit top leaves & midribs (> 0.50)
    enhanced_ao = compute_cavity_enhanced_ao(height, size, strength=2.95, macro_weight=0.42)
    roughness = np.clip(rough_buf + (epidermis - 0.5) * 0.06, 0.20, 0.72)
    return height, enhanced_ao, roughness, 0.022


def generate_grass_fields(size=1024):
    """
    Reworked Flat Ground Grass Turf (`grass`):
    Designed specifically to tile seamlessly across flat terrain ground!
    Features organic forest-floor humus, soft mossy cushions, rounded soil granules,
    and ~960 wind-swept natural tangled meadow grass blades & creeping shoots
    (zero Voronoi cracks or spiky caltrop stars).
    """
    rng = np.random.default_rng(7713)
    coords = np.linspace(0.0, 1.0, size, endpoint=False, dtype=np.float32)
    u, v = np.meshgrid(coords, coords)

    # 1. Organic ground humus, mossy cushions & fine rounded soil crumbs (no Voronoi lines)
    soil_macro = periodic_fbm(u, v, px=6, py=6, octaves=4, seed_x=13, seed_y=29)
    humus_clumps = periodic_fbm(u, v, px=18, py=18, octaves=4, seed_x=37, seed_y=83)
    moss_pads = smoothstep(0.45, 0.78, periodic_fbm(u, v, px=12, py=12, octaves=3, seed_x=101, seed_y=149))
    soil_granules = periodic_fbm(u, v, px=96, py=96, octaves=3, seed_x=53, seed_y=71)

    base_ground = np.clip(
        0.12 + 0.14 * soil_macro + 0.12 * humus_clumps + 0.10 * moss_pads + 0.07 * soil_granules,
        0.04,
        0.48,
    )
    height = base_ground.astype(np.float32)
    blade_mask_buf = np.zeros((size, size), dtype=np.float32)

    # Natural wind-flow direction field so meadow grass clusters lie organically rather than in star spokes
    flow_x = periodic_fbm(u, v, px=5, py=5, octaves=3, seed_x=151, seed_y=193) - 0.5
    flow_y = periodic_fbm(u, v, px=5, py=5, octaves=3, seed_x=223, seed_y=271) - 0.5

    scale = size / 1024.0
    # 2. Stamp 4 layers of dense, matted curved meadow turf blades across a stratified grid
    grid_n = 16  # 16x16 = 256 turf shoots per layer => 1024 organic meadow blades
    for layer in range(4):
        z_layer = 0.24 + layer * 0.13
        for gy in range(grid_n):
            for gx in range(grid_n):
                cx = int(((gx + rng.uniform(0.08, 0.92)) / grid_n) * size) % size
                cy = int(((gy + rng.uniform(0.08, 0.92)) / grid_n) * size) % size

                local_flow = np.arctan2(flow_y[cy, cx], flow_x[cy, cx])
                ang = local_flow + rng.uniform(-1.35, 1.35)
                blade_len = rng.uniform(26.0, 52.0) * scale
                blade_w = rng.uniform(5.2, 8.8) * scale
                curve = rng.uniform(-0.42, 0.42)

                r_px = int(np.ceil(blade_len * 1.18))
                dy_1d = np.arange(-r_px, r_px + 1, dtype=np.float32)
                dx_1d = np.arange(-r_px, r_px + 1, dtype=np.float32)
                dy_g, dx_g = np.meshgrid(dy_1d, dx_1d, indexing="ij")

                ca, sa = np.cos(ang), np.sin(ang)
                lx = dx_g * ca + dy_g * sa
                ly = -dx_g * sa + dy_g * ca

                t_len = lx / blade_len
                ly_c = ly - curve * blade_len * (t_len * t_len)
                # Rounded botanical blade taper (wider midriff, smooth tapered tip, soft base)
                w_prof = blade_w * np.power(np.clip(1.0 - t_len * 0.92, 0.0, 1.0), 0.48) * smoothstep(-0.04, 0.14, t_len)
                inside = (t_len >= 0.0) & (t_len <= 1.0) & (np.abs(ly_c) <= w_prof)

                across = np.clip(np.abs(ly_c) / (w_prof + 1e-5), 0.0, 1.0)
                # Natural grass leaf midrib groove + convex camber + gentle arching bend over soil
                keel = np.exp(-across * 4.5) * 0.035
                camber = (1.0 - np.power(across, 1.8)) * 0.065
                arch = np.power(np.sin(np.clip(t_len, 0.0, 1.0) * np.pi * 0.82), 0.85)
                blade_h = z_layer + (0.20 * arch + camber + keel) * rng.uniform(0.86, 1.14)
                blade_h = np.clip(blade_h, 0.0, 0.98)

                ys = (cy + np.arange(-r_px, r_px + 1, dtype=np.int64)) % size
                xs = (cx + np.arange(-r_px, r_px + 1, dtype=np.int64)) % size
                patch_idx = np.ix_(ys, xs)

                cur_h = height[patch_idx]
                m = inside & (blade_h > cur_h)
                if np.any(m):
                    height[patch_idx] = np.where(m, blade_h, cur_h)
                    blade_mask_buf[patch_idx] = np.where(m, np.clip(0.45 + 0.55 * t_len, 0.0, 1.0), blade_mask_buf[patch_idx])

    # 3. Fine mossy turf & soil grit micro-detail
    turf_micro = periodic_fbm(u, v, px=160, py=160, octaves=2, seed_x=181, seed_y=211)
    height = np.clip(height * 0.94 + turf_micro * 0.06, 0.0, 1.0)

    enhanced_ao = compute_cavity_enhanced_ao(height, size, strength=2.65, macro_weight=0.38)
    # Earthy soil & deep thatch matte (~0.92), ground grass tufts satin-matte (~0.46-0.68)
    roughness = np.clip(0.93 - 0.40 * blade_mask_buf - 0.08 * moss_pads + 0.05 * turf_micro, 0.42, 0.96)
    return height, enhanced_ao, roughness, 0.019


def generate_swaying_grass_fields(size=1024):
    """
    NEW Dedicated Swaying Grass Blade PBR Texture (`swaying_grass`):
    Designed specifically for 3D swaying grass blade geometry where:
      - U (0.0 -> 1.0): spans across the blade width (rolled margins + central V-fold keel at u=0.50).
      - V (0.0 -> 1.0): spans vertically along the blade from root sheath (v=0) to sunlit tip (v=1).
    Features 16 fine parallel vascular leaf veins, fibrous lower root sheath, subtle cellular growth
    nodes, deep vein/root Enhanced AO (<0.50), and waxy longitudinal ridge sheen (>0.50).
    """
    coords = np.linspace(0.0, 1.0, size, endpoint=False, dtype=np.float32)
    u, v = np.meshgrid(coords, coords)
    # Note: image row 0 is top (v_img=0 -> blade tip v_blade=1), row max is root (v_blade=0)
    v_blade = 1.0 - v

    # Subtle organic lateral wobble so vascular veins feel botanical, not machine-ruled
    wobble = (periodic_fbm(u, v, px=4, py=6, octaves=3, seed_x=19, seed_y=43) - 0.5) * 0.025
    uw = u + wobble

    # 1. Blade Cross-Section Profile: folded central midrib keel at u=0.50 + rolled blade edges
    dist_center = np.abs(uw - 0.50) * 2.0  # 0 at center keel, 1 at margins
    keel_ridge = np.exp(-np.power(dist_center * 5.2, 2.0)) * 0.30
    lamina_camber = (1.0 - np.power(np.clip(dist_center, 0.0, 1.0), 2.2)) * 0.24

    # 2. 16 Parallel Longitudinal Vascular Veins (fine raised ribs running root-to-tip)
    vein_freq = 16.0
    vein_wave = np.cos(uw * (2.0 * np.pi * vein_freq))
    vascular_veins = np.power(np.clip(vein_wave * 0.5 + 0.5, 0.0, 1.0), 1.6) * 0.16

    # 3. Fibrous Lower Root Sheath (v_blade < 0.28) + Subtle Transverse Cellular Growth Nodes
    root_zone = smoothstep(0.32, 0.0, v_blade)
    sheath_fibers = periodic_fbm(uw, v, px=32, py=6, octaves=3, seed_x=67, seed_y=103)
    cell_nodes = periodic_fbm(u, v, px=24, py=96, octaves=3, seed_x=139, seed_y=173)
    epidermis = periodic_fbm(u, v, px=128, py=192, octaves=2, seed_x=211, seed_y=251)

    height = np.clip(
        0.22
        + keel_ridge
        + lamina_camber
        + vascular_veins * (0.65 + 0.35 * (1.0 - root_zone))
        + 0.10 * sheath_fibers * root_zone
        + 0.08 * cell_nodes
        + 0.05 * epidermis,
        0.0,
        1.0,
    )

    # Enhanced AO (<0.50 darkens root sheath & recessed vein channels; >0.50 highlights waxy keel & vein ridges)
    cavity_ao = compute_cavity_enhanced_ao(height, size, strength=2.65, macro_weight=0.28)
    # Root base natural self-shadowing gradient (darkens lower 25% of blade naturally)
    root_ao_bias = np.clip(1.0 - root_zone * 0.55, 0.35, 1.0)
    enhanced_ao = np.clip(cavity_ao * root_ao_bias, 0.0, 1.0)

    # Roughness: fibrous root sheath matte (~0.78), recessed vein grooves (~0.52), waxy blade ridges & keel (~0.24-0.36)
    roughness = np.clip(
        0.34
        + 0.38 * root_zone
        + 0.16 * (1.0 - vascular_veins / 0.16)
        - 0.10 * (keel_ridge / 0.30)
        + 0.05 * epidermis,
        0.22,
        0.86,
    )
    return height, enhanced_ao, roughness, 0.018


# Material Registry
MATERIAL_SPECS = {
    "pine_log": {
        "title": "Pine Tree Log",
        "subtitle": "Layered Bark & Fissures",
        "uniform_color": np.array([0.28, 0.15, 0.085], dtype=np.float32),
        "field_fn": generate_pine_log_fields,
        "spec_tint": np.array([1.0, 0.88, 0.72], dtype=np.float32),
        "ao_darken": 0.80,
        "ao_spec_strength": 0.42,
        "ao_spec_power": 18.0,
        "default_roughness": 0.80,
    },
    "stone": {
        "title": "Weathered Stone",
        "subtitle": "Granite-Slate Fractures",
        "uniform_color": np.array([0.26, 0.265, 0.275], dtype=np.float32),
        "field_fn": generate_stone_fields,
        "spec_tint": np.array([0.96, 0.98, 1.0], dtype=np.float32),
        "ao_darken": 0.84,
        "ao_spec_strength": 0.55,
        "ao_spec_power": 28.0,
        "default_roughness": 0.72,
    },
    "leaf": {
        "title": "Canopy Leaf Cluster",
        "subtitle": "Overlapping 3D Bush/Tree Leaves",
        "uniform_color": np.array([0.11, 0.25, 0.07], dtype=np.float32),
        "field_fn": generate_leaf_fields,
        "spec_tint": np.array([0.92, 1.0, 0.86], dtype=np.float32),
        "ao_darken": 0.82,
        "ao_spec_strength": 0.62,
        "ao_spec_power": 30.0,
        "default_roughness": 0.38,
    },
    "grass": {
        "title": "Ground Turf Grass",
        "subtitle": "Flat Ground Soil, Moss & Tufts",
        "uniform_color": np.array([0.14, 0.24, 0.06], dtype=np.float32),
        "field_fn": generate_grass_fields,
        "spec_tint": np.array([0.94, 1.0, 0.82], dtype=np.float32),
        "ao_darken": 0.82,
        "ao_spec_strength": 0.45,
        "ao_spec_power": 22.0,
        "default_roughness": 0.68,
    },
    "swaying_grass": {
        "title": "Swaying Grass Blade",
        "subtitle": "Keel Fold, Veins & Root AO",
        "uniform_color": np.array([0.15, 0.31, 0.065], dtype=np.float32),
        "field_fn": generate_swaying_grass_fields,
        "spec_tint": np.array([0.95, 1.0, 0.82], dtype=np.float32),
        "ao_darken": 0.80,
        "ao_spec_strength": 0.68,
        "ao_spec_power": 34.0,
        "default_roughness": 0.38,
    },
}


_MASTER_CACHE = {}


def get_master_maps(material_key, size=1024):
    """Generates and caches seamless 1-tap RGBA packed PBR maps for any material."""
    cache_key = (material_key, size)
    if cache_key in _MASTER_CACHE:
        return _MASTER_CACHE[cache_key]

    spec = MATERIAL_SPECS[material_key]
    height, enhanced_ao, roughness, bump_scale = spec["field_fn"](size=size)

    eps = 1.0 / size
    dh_du = (np.roll(height, -1, axis=1) - np.roll(height, 1, axis=1)) / (2.0 * eps)
    dh_dv = (np.roll(height, -1, axis=0) - np.roll(height, 1, axis=0)) / (2.0 * eps)

    nx = -dh_du * bump_scale
    ny = -dh_dv * bump_scale
    nz = np.ones_like(nx)
    norm = np.sqrt(nx * nx + ny * ny + nz * nz) + 1e-8
    nx /= norm
    ny /= norm
    nz /= norm

    ao_u8 = np.clip(enhanced_ao * 255.0, 0, 255).astype(np.uint8)
    rough_u8 = np.clip(roughness * 255.0, 0, 255).astype(np.uint8)
    nx_u8 = np.clip((nx * 0.5 + 0.5) * 255.0, 0, 255).astype(np.uint8)
    ny_u8 = np.clip((ny * 0.5 + 0.5) * 255.0, 0, 255).astype(np.uint8)
    packed_rgba = np.stack([ao_u8, rough_u8, nx_u8, ny_u8], axis=-1)

    _MASTER_CACHE[cache_key] = {
        "height": height,
        "ao": enhanced_ao,
        "roughness": roughness,
        "nx": nx,
        "ny": ny,
        "nz": nz,
        "packed_rgba": packed_rgba,
    }
    return _MASTER_CACHE[cache_key]


def downsample_tile_toksvig(maps, target_size=256, toksvig_k=0.45):
    """
    Downsamples 1024x1024 master PBR maps to `target_size x target_size` with:
      1) Per-tile exact block averaging (zero cross-quadrant bleeding),
      2) Toksvig normal-variance -> roughness widening (anti-shimmering),
      3) Band-limited AO contrast preservation around 0.50 (macro relief across distance),
      4) Confidence-weighted 3D normal renormalization.
    """
    h, w = maps["ao"].shape
    factor = h // target_size
    assert h == w and h % target_size == 0

    def block_mean(arr):
        if factor == 1:
            return arr
        return arr.reshape(target_size, factor, target_size, factor).mean(axis=(1, 3))

    ao_ds = block_mean(maps["ao"])
    rough_ds = block_mean(maps["roughness"])
    nx_ds = block_mean(maps["nx"])
    ny_ds = block_mean(maps["ny"])
    nz_ds = block_mean(maps["nz"])

    n_len = np.sqrt(nx_ds * nx_ds + ny_ds * ny_ds + nz_ds * nz_ds) + 1e-8
    if factor > 1:
        mip_depth = float(np.log2(factor))
        # Preserve distance macro-relief while tapering on tiny mips
        fade_tiny = min(max(target_size / 8.0, 0.0), 1.0)
        ao_gain = 1.0 + (0.15 + 0.14 * min(mip_depth, 3.0)) * fade_tiny
        ao_ds = np.clip(0.50 + (ao_ds - 0.50) * ao_gain, 0.0, 1.0)

        # Toksvig variance: gently ramp antialiasing across mip depth so close mips stay punchy
        # while mid/far mips eliminate sub-texel specular shimmering
        eff_k = toksvig_k * min(mip_depth / 2.5, 1.0)
        norm_var = np.clip((1.0 - n_len) / np.maximum(n_len, 0.15), 0.0, 2.0)
        rough_ds = np.sqrt(np.clip(rough_ds * rough_ds + eff_k * norm_var, 0.0, 0.96))

        conf = np.power(np.clip(n_len, 0.0, 1.0), 0.35)
        nx_ds = (nx_ds / n_len) * conf
        ny_ds = (ny_ds / n_len) * conf
    else:
        nx_ds = nx_ds / n_len
        ny_ds = ny_ds / n_len

    return np.stack([
        np.clip(ao_ds * 255.0, 0, 255).astype(np.uint8),
        np.clip(rough_ds * 255.0, 0, 255).astype(np.uint8),
        np.clip((nx_ds * 0.5 + 0.5) * 255.0, 0, 255).astype(np.uint8),
        np.clip((ny_ds * 0.5 + 0.5) * 255.0, 0, 255).astype(np.uint8),
    ], axis=-1)


def downsample_tile_vector_safe(maps, target_size=256):
    """
    Downsamples a 1024x1024 master PBR map down to `target_size x target_size`
    with 3D vector-space normal renormalization & AO contrast preservation.
    """
    H, W = maps["ao"].shape
    factor = H // target_size
    assert H == W and H % target_size == 0

    def block_mean(arr):
        return arr.reshape(target_size, factor, target_size, factor).mean(axis=(1, 3))

    ao_ds = block_mean(maps["ao"])
    ao_ds = np.clip(0.50 + (ao_ds - 0.50) * 1.15, 0.0, 1.0)
    rough_ds = np.clip(block_mean(maps["roughness"]), 0.0, 1.0)

    nx_ds = block_mean(maps["nx"])
    ny_ds = block_mean(maps["ny"])
    nz_ds = block_mean(maps["nz"])
    n_len = np.sqrt(nx_ds * nx_ds + ny_ds * ny_ds + nz_ds * nz_ds) + 1e-8
    nx_ds /= n_len
    ny_ds /= n_len

    return np.stack([
        np.clip(ao_ds * 255.0, 0, 255).astype(np.uint8),
        np.clip(rough_ds * 255.0, 0, 255).astype(np.uint8),
        np.clip((nx_ds * 0.5 + 0.5) * 255.0, 0, 255).astype(np.uint8),
        np.clip((ny_ds * 0.5 + 0.5) * 255.0, 0, 255).astype(np.uint8),
    ], axis=-1)


# =============================================================================
# 3. Single-Tap Bilinear Sampler & Unified PBR Shader
# =============================================================================

def sample_packed_pbr_single_tap(packed_rgba_norm, u, v):
    """Simulates a single hardware bilinear RGBA fetch: vec4 pbr = texture(u_pbr_packed, uv)."""
    H, W = packed_rgba_norm.shape[:2]
    u_px = (u % 1.0) * W - 0.5
    v_px = (v % 1.0) * H - 0.5

    x0 = np.floor(u_px).astype(np.int64) % W
    y0 = np.floor(v_px).astype(np.int64) % H
    x1 = (x0 + 1) % W
    y1 = (y0 + 1) % H

    fx = (u_px - np.floor(u_px))[..., None]
    fy = (v_px - np.floor(v_px))[..., None]

    top = packed_rgba_norm[y0, x0] * (1.0 - fx) + packed_rgba_norm[y0, x1] * fx
    bot = packed_rgba_norm[y1, x0] * (1.0 - fx) + packed_rgba_norm[y1, x1] * fx
    tex_sample = top * (1.0 - fy) + bot * fy

    ao = tex_sample[..., 0:1]
    roughness = tex_sample[..., 1:2]
    nx = tex_sample[..., 2] * 2.0 - 1.0
    ny = tex_sample[..., 3] * 2.0 - 1.0
    nz = np.sqrt(np.maximum(0.0, 1.0 - nx * nx - ny * ny))
    return ao, roughness, np.stack([nx, ny, nz], axis=-1)


def shade_pbr_surface(N, V, albedo, roughness, ao, spec, apply_roughness=True, apply_enhanced_ao=True):
    """Shared PBR shader using uniform albedo + 1-tap packed RGBA channels."""
    if not apply_roughness:
        roughness = np.full_like(roughness, spec["default_roughness"])

    if apply_enhanced_ao:
        darken_amount = np.clip((0.50 - ao) / 0.50, 0.0, 1.0)
        ao_diffuse_factor = 1.0 - darken_amount * spec["ao_darken"]
        highlight_amount = np.clip((ao - 0.50) / 0.50, 0.0, 1.0)
    else:
        ao_diffuse_factor = np.ones_like(ao)
        highlight_amount = np.zeros_like(ao)

    L1 = np.array([0.62, 0.65, 0.50], dtype=np.float32)
    L1 /= np.linalg.norm(L1)
    H1 = L1 + V
    H1 /= np.linalg.norm(H1, axis=-1, keepdims=True) + 1e-8

    NdotL1 = np.clip(np.sum(N * L1, axis=-1, keepdims=True), 0.0, 1.0)
    NdotH1 = np.clip(np.sum(N * H1, axis=-1, keepdims=True), 0.0, 1.0)
    NdotV = np.clip(np.sum(N * V, axis=-1, keepdims=True), 0.0, 1.0)

    L2 = np.array([-0.68, -0.18, 0.45], dtype=np.float32)
    L2 /= np.linalg.norm(L2)
    NdotL2 = np.clip(np.sum(N * L2, axis=-1, keepdims=True), 0.0, 1.0)

    fresnel = 0.04 + 0.96 * np.power(1.0 - NdotV, 5.0)
    spec_power = np.clip(2.0 / (roughness * roughness + 1e-4) - 2.0, 4.0, 160.0)
    base_specular = (
        np.power(NdotH1, spec_power)
        * (1.0 - roughness * 0.80)
        * (0.25 + 0.65 * fresnel)
        * NdotL1
        * spec["spec_tint"]
    )

    ao_specular = (
        np.power(highlight_amount, 1.7)
        * spec["ao_spec_strength"]
        * np.power(NdotH1, spec["ao_spec_power"])
        * NdotL1
        * spec["spec_tint"]
    )

    ambient_sky = np.array([0.23, 0.22, 0.21], dtype=np.float32)
    ambient_ground = np.array([0.09, 0.07, 0.055], dtype=np.float32)
    up_w = np.clip(N[..., 1:2] * 0.5 + 0.5, 0.0, 1.0)
    ambient_term = albedo * (ambient_ground + (ambient_sky - ambient_ground) * up_w) * ao_diffuse_factor
    direct_diffuse = albedo * (NdotL1 * 1.48 + NdotL2 * 0.26) * ao_diffuse_factor

    color = ambient_term + direct_diffuse + base_specular + ao_specular
    a, b, c, d, e = 2.51, 0.03, 2.43, 0.59, 0.14
    color = np.clip((color * (a * color + b)) / (color * (c * color + d) + e), 0.0, 1.0)
    return np.power(color, 1.0 / 2.2)


# =============================================================================
# 4. 3D Asset Prop, Sphere & Atlas Renderers
# =============================================================================

def render_material_sphere(material_key, apply_maps=True, size=270, packed_override=None):
    """Renders a 3D PBR sphere using either master maps or a downsampled atlas quadrant."""
    spec = MATERIAL_SPECS[material_key]
    if packed_override is None:
        packed_norm = get_master_maps(material_key, 1024)["packed_rgba"].astype(np.float32) / 255.0
    else:
        packed_norm = packed_override.astype(np.float32) / 255.0

    y, x = np.mgrid[-1.12:1.12:complex(size), -1.12:1.12:complex(size)].astype(np.float32)
    y = -y
    r2 = x * x + y * y
    mask = r2 <= 1.0
    z = np.sqrt(np.maximum(0.0, 1.0 - r2))

    p = np.stack([x, y, z], axis=-1)
    N_geom = p / (np.linalg.norm(p, axis=-1, keepdims=True) + 1e-8)

    u = (0.5 + np.arctan2(p[..., 0], p[..., 2]) / (2.0 * np.pi)) * 2.0
    v = (0.5 - np.arcsin(np.clip(p[..., 1], -1.0, 1.0)) / np.pi) * 1.25

    ao, roughness, tangent_N = sample_packed_pbr_single_tap(packed_norm, u, v)

    if apply_maps:
        phi = np.arctan2(p[..., 0], p[..., 2])
        tangent = np.stack([-np.sin(phi), np.zeros_like(phi), np.cos(phi)], axis=-1)
        bitangent = np.cross(N_geom, tangent)
        N = tangent * tangent_N[..., 0:1] + bitangent * tangent_N[..., 1:2] + N_geom * tangent_N[..., 2:3]
        N /= np.linalg.norm(N, axis=-1, keepdims=True) + 1e-8
    else:
        N = N_geom

    V = np.array([0.0, 0.0, 1.0], dtype=np.float32)
    albedo = np.tile(spec["uniform_color"], (size, size, 1))
    color = shade_pbr_surface(
        N, V, albedo, roughness, ao, spec,
        apply_roughness=apply_maps, apply_enhanced_ao=apply_maps,
    )

    bg_color = np.array([0.055, 0.058, 0.065], dtype=np.float32)
    img_linear = np.where(mask[..., None], color, bg_color)
    alpha = np.clip((1.0 - r2) / 0.03, 0.0, 1.0)[..., None]
    img_linear = img_linear * alpha + bg_color * (1.0 - alpha)
    return Image.fromarray(np.ascontiguousarray(np.clip(img_linear * 255.0, 0, 255), dtype=np.uint8), mode="RGB")


def render_pine_log_prop(size=270):
    """3D Tilted Pine Tree Log cylinder with seamless bark wrap & heartwood rings."""
    spec = MATERIAL_SPECS["pine_log"]
    packed_norm = get_master_maps("pine_log", 1024)["packed_rgba"].astype(np.float32) / 255.0

    y_s, x_s = np.mgrid[-1.12:1.12:complex(size), -1.12:1.12:complex(size)].astype(np.float32)
    y_s = -y_s
    pitch = np.deg2rad(20.0)
    cp, sp = np.cos(pitch), np.sin(pitch)

    ox, oy, oz = x_s, y_s * cp + 3.0 * sp, -y_s * sp + 3.0 * cp
    dx, dy, dz = np.zeros_like(x_s), -sp * np.ones_like(x_s), -cp * np.ones_like(x_s)
    R, H = 0.62, 0.78

    a, b, c = dx * dx + dz * dz, 2.0 * (ox * dx + oz * dz), ox * ox + oz * oz - R * R
    disc = b * b - 4.0 * a * c
    t_side = (-b - np.sqrt(np.maximum(0.0, disc))) / (2.0 * a + 1e-8)
    y_hit_side = oy + t_side * dy
    side_mask = (disc >= 0.0) & (np.abs(y_hit_side) <= H) & (t_side > 0)

    t_cap = (H - oy) / (dy - 1e-8)
    x_cap, z_cap = ox + t_cap * dx, oz + t_cap * dz
    cap_mask = (t_cap > 0) & (x_cap * x_cap + z_cap * z_cap <= R * R)

    hit_side = side_mask & (~cap_mask | (t_side < t_cap))
    hit_cap = cap_mask & (~side_mask | (t_cap <= t_side))

    px_s, pz_s = ox + t_side * dx, oz + t_side * dz
    nx_l, nz_l = px_s / R, pz_s / R
    N_side_geom = np.stack([nx_l, -nz_l * sp, nz_l * cp], axis=-1)
    N_side_geom /= np.linalg.norm(N_side_geom, axis=-1, keepdims=True) + 1e-8

    phi = np.arctan2(px_s, pz_s)
    u = (0.5 + phi / (2.0 * np.pi)) * 2.0
    v = (0.5 - y_hit_side / (2.0 * H)) * 1.25
    ao, roughness, tangent_N = sample_packed_pbr_single_tap(packed_norm, u, v)

    tx_l, tz_l = np.cos(phi), -np.sin(phi)
    T_w = np.stack([tx_l, -tz_l * sp, tz_l * cp], axis=-1)
    B_w = np.stack([np.zeros_like(phi), np.full_like(phi, cp), np.full_like(phi, sp)], axis=-1)
    N_side = T_w * tangent_N[..., 0:1] + B_w * tangent_N[..., 1:2] + N_side_geom * tangent_N[..., 2:3]
    N_side /= np.linalg.norm(N_side, axis=-1, keepdims=True) + 1e-8

    V = np.array([0.0, 0.0, 1.0], dtype=np.float32)
    albedo_bark = np.tile(spec["uniform_color"], (size, size, 1))
    side_color = shade_pbr_surface(N_side, V, albedo_bark, roughness, ao, spec)

    r_cap = np.sqrt(x_cap * x_cap + z_cap * z_cap) / R
    ang_cap = np.arctan2(z_cap, x_cap)
    cap_wobble = periodic_fbm(r_cap * 0.5, ang_cap / (2.0 * np.pi), px=2, py=4, octaves=3) * 0.12
    ring_wave = 0.5 + 0.5 * np.sin((r_cap + cap_wobble) * 52.0)
    radial_crack = np.power(np.clip(np.cos(ang_cap * 3.0 + 0.8), 0.0, 1.0), 40.0) * smoothstep(0.05, 0.45, 0.7 - r_cap)
    cap_ao = np.clip(0.38 + 0.25 * ring_wave - 0.35 * radial_crack, 0.05, 0.72)[..., None]

    N_cap = np.tile(np.array([0.0, cp, sp], dtype=np.float32), (size, size, 1))
    albedo_sap = np.tile(np.array([0.62, 0.44, 0.25], dtype=np.float32), (size, size, 1))
    albedo_heart = np.tile(np.array([0.46, 0.28, 0.14], dtype=np.float32), (size, size, 1))
    heart_mask = smoothstep(0.45, 0.65, r_cap + cap_wobble * 0.5)[..., None]
    cap_wood = albedo_heart * (1.0 - heart_mask) + albedo_sap * heart_mask

    is_rim = (r_cap + cap_wobble * 0.25)[..., None] > 0.90
    cap_albedo = np.where(is_rim, albedo_bark, cap_wood)
    cap_ao = np.where(is_rim, np.full_like(cap_ao, 0.25), cap_ao)
    cap_color = shade_pbr_surface(N_cap, V, cap_albedo, np.full((size, size, 1), 0.82, dtype=np.float32), cap_ao, spec)

    bg = np.array([0.055, 0.058, 0.065], dtype=np.float32)
    img = np.where(hit_side[..., None], side_color, bg)
    img = np.where(hit_cap[..., None], cap_color, img)
    return Image.fromarray(np.ascontiguousarray(np.clip(img * 255.0, 0, 255), dtype=np.uint8), mode="RGB")


def render_stone_boulder_prop(size=270):
    """3D Sculpted Rock Boulder prop via sphere-tracing on displaced rock SDF."""
    spec = MATERIAL_SPECS["stone"]
    maps = get_master_maps("stone", 1024)
    packed_norm = maps["packed_rgba"].astype(np.float32) / 255.0
    height_grid = maps["height"]

    y_s, x_s = np.mgrid[-1.12:1.12:complex(size), -1.12:1.12:complex(size)].astype(np.float32)
    y_s = -y_s

    z_ray = np.full_like(x_s, 1.5)
    for _ in range(18):
        p = np.stack([x_s, y_s, z_ray], axis=-1)
        r = np.linalg.norm(p, axis=-1) + 1e-8
        p_unit = p / r[..., None]
        u = 0.5 + np.arctan2(p_unit[..., 0], p_unit[..., 2]) / (2.0 * np.pi)
        v = 0.5 - np.arcsin(np.clip(p_unit[..., 1], -1.0, 1.0)) / np.pi

        macro_chip = (
            0.09 * np.sin(p_unit[..., 0] * 3.1 + 0.5) * np.cos(p_unit[..., 1] * 2.7 - 0.3)
            + 0.06 * np.cos(p_unit[..., 2] * 3.7 + p_unit[..., 0] * 2.1)
        )
        ix = (np.floor((u % 1.0) * 1024).astype(np.int64)) % 1024
        iy = (np.floor((v % 1.0) * 1024).astype(np.int64)) % 1024
        h_disp = (height_grid[iy, ix] - 0.5) * 0.12
        sdf = r - (0.86 + macro_chip + h_disp)
        z_ray = z_ray - sdf * 0.65

    p_hit = np.stack([x_s, y_s, z_ray], axis=-1)
    r_hit = np.linalg.norm(p_hit, axis=-1) + 1e-8
    p_unit = p_hit / r_hit[..., None]
    u = 0.5 + np.arctan2(p_unit[..., 0], p_unit[..., 2]) / (2.0 * np.pi)
    v = 0.5 - np.arcsin(np.clip(p_unit[..., 1], -1.0, 1.0)) / np.pi
    mask = (z_ray > -0.8) & (r_hit < 1.08)

    N_geom = p_unit.copy()
    N_geom[..., 0] -= 0.18 * np.cos(p_unit[..., 0] * 3.1 + 0.5) * np.cos(p_unit[..., 1] * 2.7 - 0.3)
    N_geom[..., 1] += 0.16 * np.sin(p_unit[..., 0] * 3.1 + 0.5) * np.sin(p_unit[..., 1] * 2.7 - 0.3)
    N_geom /= np.linalg.norm(N_geom, axis=-1, keepdims=True) + 1e-8

    ao, roughness, tangent_N = sample_packed_pbr_single_tap(packed_norm, u * 1.5, v * 1.2)
    phi = np.arctan2(p_unit[..., 0], p_unit[..., 2])
    T = np.stack([-np.sin(phi), np.zeros_like(phi), np.cos(phi)], axis=-1)
    B = np.cross(N_geom, T)
    N = T * tangent_N[..., 0:1] + B * tangent_N[..., 1:2] + N_geom * tangent_N[..., 2:3]
    N /= np.linalg.norm(N, axis=-1, keepdims=True) + 1e-8

    V = np.array([0.0, 0.0, 1.0], dtype=np.float32)
    albedo = np.tile(spec["uniform_color"], (size, size, 1))
    color = shade_pbr_surface(N, V, albedo, roughness, ao, spec)

    bg = np.array([0.055, 0.058, 0.065], dtype=np.float32)
    img = np.where(mask[..., None], color, bg)
    return Image.fromarray(np.ascontiguousarray(np.clip(img * 255.0, 0, 255), dtype=np.uint8), mode="RGB")


def render_bush_canopy_prop(size=270):
    """3D Shrub / Tree Canopy Dome showing the collection of overlapping leaves."""
    spec = MATERIAL_SPECS["leaf"]
    maps = get_master_maps("leaf", 1024)
    packed_norm = maps["packed_rgba"].astype(np.float32) / 255.0
    height_grid = maps["height"]

    y_s, x_s = np.mgrid[-1.12:1.12:complex(size), -1.12:1.12:complex(size)].astype(np.float32)
    y_s = -y_s

    z_ray = np.full_like(x_s, 1.45)
    for _ in range(16):
        p = np.stack([x_s, y_s * 1.08, z_ray], axis=-1)
        r = np.linalg.norm(p, axis=-1) + 1e-8
        p_unit = p / r[..., None]
        u = (0.5 + np.arctan2(p_unit[..., 0], p_unit[..., 2]) / (2.0 * np.pi)) * 1.5
        v = (0.5 - np.arcsin(np.clip(p_unit[..., 1], -1.0, 1.0)) / np.pi) * 1.2
        ix = (np.floor((u % 1.0) * 1024).astype(np.int64)) % 1024
        iy = (np.floor((v % 1.0) * 1024).astype(np.int64)) % 1024
        # Fluffy shrub lobe silhouette + leaf displacement
        lobe = 0.08 * np.sin(p_unit[..., 0] * 4.5) * np.cos(p_unit[..., 1] * 4.0)
        h_disp = (height_grid[iy, ix] - 0.35) * 0.12
        sdf = r - (0.85 + lobe + h_disp)
        z_ray = z_ray - sdf * 0.65

    p_hit = np.stack([x_s, y_s * 1.08, z_ray], axis=-1)
    r_hit = np.linalg.norm(p_hit, axis=-1) + 1e-8
    p_unit = p_hit / r_hit[..., None]
    u = (0.5 + np.arctan2(p_unit[..., 0], p_unit[..., 2]) / (2.0 * np.pi)) * 1.5
    v = (0.5 - np.arcsin(np.clip(p_unit[..., 1], -1.0, 1.0)) / np.pi) * 1.2
    mask = (z_ray > -0.6) & (r_hit < 1.08)

    N_geom = p_unit.copy()
    N_geom[..., 1] *= 1.08
    N_geom /= np.linalg.norm(N_geom, axis=-1, keepdims=True) + 1e-8

    ao, roughness, tangent_N = sample_packed_pbr_single_tap(packed_norm, u, v)
    phi = np.arctan2(p_unit[..., 0], p_unit[..., 2])
    T = np.stack([-np.sin(phi), np.zeros_like(phi), np.cos(phi)], axis=-1)
    B = np.cross(N_geom, T)
    N = T * tangent_N[..., 0:1] + B * tangent_N[..., 1:2] + N_geom * tangent_N[..., 2:3]
    N /= np.linalg.norm(N, axis=-1, keepdims=True) + 1e-8

    V = np.array([0.0, 0.0, 1.0], dtype=np.float32)
    albedo = np.tile(spec["uniform_color"], (size, size, 1))
    color = shade_pbr_surface(N, V, albedo, roughness, ao, spec)

    bg = np.array([0.055, 0.058, 0.065], dtype=np.float32)
    img = np.where(mask[..., None], color, bg)
    return Image.fromarray(np.ascontiguousarray(np.clip(img * 255.0, 0, 255), dtype=np.uint8), mode="RGB")


def render_flat_ground_patch_prop(size=270):
    """Perspective tilted flat terrain ground patch demonstrating the reworked Ground Turf Grass."""
    spec = MATERIAL_SPECS["grass"]
    packed_norm = get_master_maps("grass", 1024)["packed_rgba"].astype(np.float32) / 255.0

    y_s, x_s = np.mgrid[-1.0:1.0:complex(size), -1.0:1.0:complex(size)].astype(np.float32)
    # Perspective plane projection looking down at ~32 deg angle onto flat ground
    ground_mask = y_s > -0.22
    depth = 1.15 / np.maximum(y_s + 0.38, 0.05)
    u = x_s * depth * 0.45 + 0.5
    v = depth * 0.55

    ao, roughness, tangent_N = sample_packed_pbr_single_tap(packed_norm, u, v)
    # Ground plane geometric normal points up (world Y -> view tilt)
    tilt = np.deg2rad(32.0)
    N_base = np.array([0.0, np.cos(tilt), np.sin(tilt)], dtype=np.float32)
    T = np.array([1.0, 0.0, 0.0], dtype=np.float32)
    B = np.array([0.0, -np.sin(tilt), np.cos(tilt)], dtype=np.float32)
    N = T * tangent_N[..., 0:1] + B * tangent_N[..., 1:2] + N_base * tangent_N[..., 2:3]
    N /= np.linalg.norm(N, axis=-1, keepdims=True) + 1e-8

    V = np.array([0.0, 0.0, 1.0], dtype=np.float32)
    albedo = np.tile(spec["uniform_color"], (size, size, 1))
    color = shade_pbr_surface(N, V, albedo, roughness, ao, spec)
    # Soft atmospheric fade toward back horizon
    horizon_fade = smoothstep(-0.22, -0.02, y_s)[..., None]
    bg = np.array([0.055, 0.058, 0.065], dtype=np.float32)
    img = np.where(ground_mask[..., None], color * horizon_fade + bg * (1.0 - horizon_fade), bg)
    return Image.fromarray(np.ascontiguousarray(np.clip(img * 255.0, 0, 255), dtype=np.uint8), mode="RGB")


def render_swaying_grass_clump_prop(size=270):
    """3D Swaying Grass Clump of 9 arched blades mapped with the new Swaying Grass PBR texture."""
    spec = MATERIAL_SPECS["swaying_grass"]
    packed_norm = get_master_maps("swaying_grass", 1024)["packed_rgba"].astype(np.float32) / 255.0

    y, x = np.mgrid[-1.05:1.05:complex(size), -1.05:1.05:complex(size)].astype(np.float32)
    y = -y  # +Y is up

    # Composite 9 overlapping 3D curved grass blades rising from root y=-0.82
    z_buf = np.full((size, size), -1e9, dtype=np.float32)
    u_buf = np.zeros((size, size), dtype=np.float32)
    v_buf = np.zeros((size, size), dtype=np.float32)
    nx_geom = np.zeros((size, size), dtype=np.float32)
    ny_geom = np.zeros((size, size), dtype=np.float32)
    nz_geom = np.ones((size, size), dtype=np.float32)

    blades = [
        # (x_root, height, max_w, lean, z_depth)
        (-0.36, 1.25, 0.13, -0.45, 0.10),
        ( 0.34, 1.22, 0.13,  0.48, 0.12),
        (-0.20, 1.48, 0.14, -0.25, 0.25),
        ( 0.22, 1.45, 0.14,  0.28, 0.28),
        (-0.04, 1.62, 0.15, -0.08, 0.40),
        ( 0.08, 1.54, 0.14,  0.14, 0.44),
        (-0.28, 1.10, 0.12, -0.52, 0.52),
        ( 0.26, 1.08, 0.12,  0.50, 0.54),
        ( 0.00, 1.38, 0.15,  0.04, 0.65),
    ]
    y_root = -0.82
    for xr, bh, bw, lean, zd in blades:
        t_v = (y - y_root) / bh
        x_center = xr + lean * (t_v * t_v)
        half_w = bw * np.power(np.clip(1.0 - t_v, 0.0, 1.0), 0.58)
        dx = x - x_center
        inside = (t_v >= 0.0) & (t_v <= 1.0) & (np.abs(dx) <= half_w)

        u_blade = np.clip(0.5 + dx / (2.0 * half_w + 1e-6), 0.0, 1.0)
        # Depth curves slightly forward as blade leans
        z_blade = zd + 0.18 * np.sin(t_v * np.pi * 0.6) - 0.04 * np.abs(dx / (half_w + 1e-6))
        m = inside & (z_blade > z_buf)
        if np.any(m):
            z_buf = np.where(m, z_blade, z_buf)
            u_buf = np.where(m, u_blade, u_buf)
            v_buf = np.where(m, 1.0 - t_v, v_buf)  # texture v=0 is tip, v=1 is root
            # Geometric blade normal tilted slightly by lean & blade arch
            nx_g = np.clip((u_blade - 0.5) * 0.65, -0.5, 0.5)
            ny_g = np.clip(-0.18 * t_v, -0.4, 0.2)
            nz_g = np.sqrt(np.maximum(0.1, 1.0 - nx_g * nx_g - ny_g * ny_g))
            nx_geom = np.where(m, nx_g, nx_geom)
            ny_geom = np.where(m, ny_g, ny_geom)
            nz_geom = np.where(m, nz_g, nz_geom)

    mask = z_buf > -1e8
    ao, roughness, tangent_N = sample_packed_pbr_single_tap(packed_norm, u_buf, v_buf)
    N_g = np.stack([nx_geom, ny_geom, nz_geom], axis=-1)
    T = np.stack([nz_geom, np.zeros_like(nz_geom), -nx_geom], axis=-1)
    T /= np.linalg.norm(T, axis=-1, keepdims=True) + 1e-8
    B = np.cross(N_g, T)
    N = T * tangent_N[..., 0:1] + B * tangent_N[..., 1:2] + N_g * tangent_N[..., 2:3]
    N /= np.linalg.norm(N, axis=-1, keepdims=True) + 1e-8

    V = np.array([0.0, 0.0, 1.0], dtype=np.float32)
    albedo = np.tile(spec["uniform_color"], (size, size, 1))
    color = shade_pbr_surface(N, V, albedo, roughness, ao, spec)

    bg = np.array([0.055, 0.058, 0.065], dtype=np.float32)
    img = np.where(mask[..., None], color, bg)
    return Image.fromarray(np.ascontiguousarray(np.clip(img * 255.0, 0, 255), dtype=np.uint8), mode="RGB")


def render_shaded_2x2_tile(material_key, size=270, draw_crosshair=True, packed_override=None):
    """Renders 2x2 tiled shaded PBR relief plane proving seamless tiling."""
    spec = MATERIAL_SPECS[material_key]
    if packed_override is None:
        packed_norm = get_master_maps(material_key, 1024)["packed_rgba"].astype(np.float32) / 255.0
    else:
        packed_norm = packed_override.astype(np.float32) / 255.0

    if material_key == "swaying_grass":
        # Swaying grass blades tile horizontally (u=0..2) and span root-to-tip vertically (v clamped 0.01..0.99)
        v, u = np.mgrid[0.01:0.99:complex(size), 0.0:2.0:complex(size)].astype(np.float32)
    else:
        v, u = np.mgrid[0.0:2.0:complex(size), 0.0:2.0:complex(size)].astype(np.float32)
    ao, roughness, tangent_N = sample_packed_pbr_single_tap(packed_norm, u, v)

    V = np.array([0.0, 0.0, 1.0], dtype=np.float32)
    albedo = np.tile(spec["uniform_color"], (size, size, 1))
    color = shade_pbr_surface(tangent_N, V, albedo, roughness, ao, spec)

    im = Image.fromarray(np.ascontiguousarray(np.clip(color * 255.0, 0, 255), dtype=np.uint8), mode="RGB")
    if draw_crosshair:
        draw = ImageDraw.Draw(im)
        mid = size // 2
        for offset in range(0, size, 12):
            if (offset // 12) % 2 == 0:
                draw.line([(mid, offset), (mid, min(offset + 5, size - 1))], fill=(255, 220, 130), width=1)
                if material_key != "swaying_grass":
                    draw.line([(offset, mid), (min(offset + 5, size - 1), mid)], fill=(255, 220, 130), width=1)
    return im


def render_channel_quad(material_key, size=270):
    """Builds a 2x2 quad preview showing Uniform Swatch, Channel R (AO), Channel G (Roughness), and B+A (Normal)."""
    spec = MATERIAL_SPECS[material_key]
    packed = get_master_maps(material_key, 1024)["packed_rgba"]

    half = size // 2
    quad = Image.new("RGB", (size, size), (18, 20, 24))

    albedo_srgb = np.power(np.clip(spec["uniform_color"], 0.0, 1.0), 1.0 / 2.2)
    swatch_rgb = tuple((albedo_srgb * 255).astype(int).tolist())
    quad.paste(Image.new("RGB", (half, half), swatch_rgb), (0, 0))
    quad.paste(Image.fromarray(np.stack([packed[..., 0]] * 3, axis=-1)).resize((half, half)), (half, 0))
    quad.paste(Image.fromarray(np.stack([packed[..., 1]] * 3, axis=-1)).resize((half, half)), (0, half))

    nx_f = packed[..., 2].astype(np.float32) / 255.0 * 2.0 - 1.0
    ny_f = packed[..., 3].astype(np.float32) / 255.0 * 2.0 - 1.0
    nz_u8 = np.clip((np.sqrt(np.maximum(0.0, 1.0 - nx_f * nx_f - ny_f * ny_f)) * 0.5 + 0.5) * 255.0, 0, 255).astype(np.uint8)
    quad.paste(Image.fromarray(np.stack([packed[..., 2], packed[..., 3], nz_u8], axis=-1), mode="RGB").resize((half, half)), (half, half))

    draw = ImageDraw.Draw(quad)
    draw.line([(half, 0), (half, size)], fill=(25, 28, 35), width=2)
    draw.line([(0, half), (size, half)], fill=(25, 28, 35), width=2)
    for lx, ly, txt in [(6, 4, "Uniform"), (half + 6, 4, "R: AO"), (6, half + 4, "G: Rough"), (half + 6, half + 4, "BA: Norm")]:
        draw.rectangle([lx - 2, ly - 1, lx + 56, ly + 13], fill=(15, 17, 22))
        draw.text((lx, ly), txt, fill=(235, 238, 245))
    return quad


# =============================================================================
# 5. Export Asset Collection, Atlases & Showcase
# =============================================================================

def load_fonts():
    for font_path in [
        r"C:\Windows\Fonts\segoeui.ttf",
        r"C:\Windows\Fonts\arial.ttf",
        r"C:\Windows\Fonts\calibri.ttf",
    ]:
        if Path(font_path).exists():
            try:
                return (
                    ImageFont.truetype(font_path, 22),
                    ImageFont.truetype(font_path, 14),
                    ImageFont.truetype(font_path, 13),
                    ImageFont.truetype(font_path, 12),
                )
            except Exception:
                pass
    d = ImageFont.load_default()
    return d, d, d, d


def export_asset_collection_and_atlases(size=1024):
    """Exports all 5 PBR assets, the 2048x2048 & 512x512 2x2 atlases, and swaying_grass mobile 256."""
    root = Path(__file__).resolve().parent
    assets_dir = root / "assets"
    assets_dir.mkdir(exist_ok=True)

    atlas_order = ["pine_log", "stone", "leaf", "grass"]
    all_keys = atlas_order + ["swaying_grass"]
    full_quads = {}
    a12_quads = {}

    for key in all_keys:
        maps = get_master_maps(key, size=size)
        full_quads[key] = maps["packed_rgba"]
        a12_quads[key] = downsample_tile_vector_safe(maps, target_size=256)

        packed_path = assets_dir / f"{key}_pbr_packed.png"
        Image.fromarray(maps["packed_rgba"], mode="RGBA").save(str(packed_path), format="PNG", optimize=True)

        tiled_im = render_shaded_2x2_tile(key, size=1024, draw_crosshair=False)
        tiled_path = assets_dir / f"{key}_tiled_preview.png"
        tiled_im.save(str(tiled_path), format="PNG", optimize=True)
        print(f"Saved [{key}]: {packed_path.name} & {tiled_path.name} ({size}x{size})")

    # Also save Galaxy A12 cache-fit 256x256 swaying grass blade texture
    sway_a12_path = assets_dir / "swaying_grass_galaxy_a12_256.png"
    Image.fromarray(a12_quads["swaying_grass"], mode="RGBA").save(str(sway_a12_path), format="PNG", optimize=True)
    print(f"Saved Galaxy A12 Swaying Grass: {sway_a12_path.name} (256x256 RGBA8)")

    Image.fromarray(full_quads["pine_log"], mode="RGBA").save(str(root / "pine_pbr_packed.png"), format="PNG", optimize=True)

    # Full-Res 2x2 Atlas (2048x2048)
    atlas_full = np.zeros((size * 2, size * 2, 4), dtype=np.uint8)
    atlas_full[0:size, 0:size] = full_quads["pine_log"]
    atlas_full[0:size, size:size * 2] = full_quads["stone"]
    atlas_full[size:size * 2, 0:size] = full_quads["leaf"]
    atlas_full[size:size * 2, size:size * 2] = full_quads["grass"]
    Image.fromarray(atlas_full, mode="RGBA").save(str(assets_dir / "pbr_atlas_full_2048.png"), format="PNG", optimize=True)
    print("Saved Full-Res 2x2 Atlas: pbr_atlas_full_2048.png (2048x2048)")

    # Galaxy A12 2x2 Atlas (512x512 = 4 x 256x256)
    q_sz = 256
    atlas_a12 = np.zeros((q_sz * 2, q_sz * 2, 4), dtype=np.uint8)
    atlas_a12[0:q_sz, 0:q_sz] = a12_quads["pine_log"]
    atlas_a12[0:q_sz, q_sz:q_sz * 2] = a12_quads["stone"]
    atlas_a12[q_sz:q_sz * 2, 0:q_sz] = a12_quads["leaf"]
    atlas_a12[q_sz:q_sz * 2, q_sz:q_sz * 2] = a12_quads["grass"]
    Image.fromarray(atlas_a12, mode="RGBA").save(str(assets_dir / "pbr_atlas_galaxy_a12_512.png"), format="PNG", optimize=True)
    print("Saved Galaxy A12 Cache-Fit Atlas: pbr_atlas_galaxy_a12_512.png (512x512)")

    return atlas_full, atlas_a12, a12_quads


def create_collection_showcase():
    """Renders 5-material x 5-column Game PBR Collection Showcase."""
    tile = 250
    pad = 14
    header_h = 98
    row_section_h = 26
    row_header_h = 32
    footer_h = 40

    cols = 5
    rows = 5

    total_w = cols * tile + (cols + 1) * pad
    total_h = header_h + rows * (tile + row_header_h + row_section_h) + (rows + 1) * pad + footer_h

    canvas = Image.new("RGB", (total_w, total_h), (16, 18, 22))
    draw = ImageDraw.Draw(canvas)
    font_large, font_sub, font_label, font_note = load_fonts()

    draw.text(
        (pad + 8, 14),
        "Smart 1-Tap PBR Asset Collection: Log, Stone, Leaf Canopy, Ground Turf & Swaying Grass",
        fill=(255, 255, 255),
        font=font_large,
    )
    draw.text(
        (pad + 8, 46),
        "0 Albedo Taps (Uniform Color) | 1 Seamless RGBA Tap: R = Enhanced AO (<0.5 darken, >0.5 spec), G = Roughness, BA = Normals",
        fill=(195, 205, 220),
        font=font_sub,
    )
    draw.text(
        (pad + 8, 70),
        "Reworked Leaf Canopy Cluster & Ground Turf inside 2x2 Atlas (2048 & A12 512) + dedicated Swaying Grass Blade PBR.",
        fill=(145, 165, 185),
        font=font_note,
    )

    prop_renderers = {
        "pine_log": ("3D Pine Tree Log", "Seamless 2x wrap + end-grain rings", render_pine_log_prop),
        "stone": ("3D Sculpted Boulder", "Displaced rock SDF + mineral glint", render_stone_boulder_prop),
        "leaf": ("3D Bush / Tree Canopy", "Collection of 280 overlapping 3D leaves", render_bush_canopy_prop),
        "grass": ("Perspective Ground Turf", "Flat ground soil, moss & grass tufts", render_flat_ground_patch_prop),
        "swaying_grass": ("3D Swaying Grass Clump", "Arched blades with keel & vascular veins", render_swaying_grass_clump_prop),
    }

    materials = ["pine_log", "stone", "leaf", "grass", "swaying_grass"]

    for r_idx, mat_key in enumerate(materials):
        spec = MATERIAL_SPECS[mat_key]
        y_section = header_h + r_idx * (tile + row_header_h + row_section_h + pad)

        draw.rectangle([pad, y_section, total_w - pad, y_section + row_section_h - 4], fill=(24, 28, 36))
        draw.text(
            (pad + 10, y_section + 4),
            f"ASSET {r_idx + 1}: {spec['title'].upper()} ({spec['subtitle']}) — assets/{mat_key}_pbr_packed.png",
            fill=(225, 195, 130),
            font=font_sub,
        )

        prop_title, prop_sub, prop_fn = prop_renderers[mat_key]
        row_panels = [
            (
                render_material_sphere(mat_key, apply_maps=False, size=tile),
                "1. Flat Uniform Base",
                "0 maps applied (albedo color only)",
            ),
            (
                render_material_sphere(mat_key, apply_maps=True, size=tile),
                "2. Full 1-Tap PBR Sphere",
                "1 RGBA tap (AO + Rough + Normal)",
            ),
            (
                prop_fn(size=tile),
                f"3. {prop_title}",
                prop_sub,
            ),
            (
                render_shaded_2x2_tile(mat_key, size=tile, draw_crosshair=True),
                "4. Seamless 2x2 Tile Proof",
                "Zero seams across dashed borders",
            ),
            (
                render_channel_quad(mat_key, size=tile),
                "5. Packed Channel Quad",
                "Uniform | R: AO | G: Rough | BA: Norm",
            ),
        ]

        y_pos = y_section + row_section_h
        for col_idx, (im, title, subtitle) in enumerate(row_panels):
            x_pos = pad + col_idx * (tile + pad)
            canvas.paste(im, (x_pos, y_pos + row_header_h))
            draw.rectangle([x_pos, y_pos, x_pos + tile, y_pos + row_header_h - 2], fill=(26, 29, 36))
            draw.text((x_pos + 8, y_pos + 4), title, fill=(245, 245, 248), font=font_label)
            draw.text((x_pos + 8, y_pos + 17), subtitle, fill=(160, 168, 178), font=font_note)

    legend_y = total_h - footer_h + 10
    draw.line([(pad, legend_y - 8), (total_w - pad, legend_y - 8)], fill=(45, 50, 60), width=1)
    draw.text(
        (pad + 8, legend_y),
        "Smart PBR Collection: Tree/Stone preserved, Leaf Canopy & Ground Turf reworked, plus dedicated Swaying Grass Blade PBR.",
        fill=(175, 185, 200),
        font=font_note,
    )

    out_path = Path(__file__).resolve().parent / "pbr_collection_showcase.png"
    canvas.save(str(out_path), format="PNG", optimize=True)
    print(f"Successfully generated collection showcase: {out_path} ({total_w}x{total_h})")


def _write_mipbin(out_path, width, height, mip_arrays):
    """Writes binary RGBA8 mipmap chain: magic b'PMIP', u32 w, u32 h, u32 mip_cnt, raw RGBA bytes."""
    buf = bytearray()
    buf.extend(struct.pack("<4sIII", b"PMIP", width, height, len(mip_arrays)))
    for arr in mip_arrays:
        buf.extend(np.ascontiguousarray(arr, dtype=np.uint8).tobytes())
    out_path.write_bytes(buf)
    print(f"Wrote {out_path.name}: {width}x{height}, {len(mip_arrays)} mip levels ({len(buf) // 1024} KB)")


def _build_atlas_mip_levels(master_map_dict, keys, quad_start_size, toksvig_k=0.45):
    """Builds complete per-quadrant Toksvig mip chain down to 1x1 with zero cross-quadrant bleed."""
    mips = []
    q = quad_start_size
    while q >= 1:
        qs = [downsample_tile_toksvig(master_map_dict[k], q, toksvig_k=toksvig_k) for k in keys]
        atlas_m = np.zeros((q * 2, q * 2, 4), dtype=np.uint8)
        atlas_m[0:q, 0:q] = qs[0]
        atlas_m[0:q, q:q * 2] = qs[1]
        atlas_m[q:q * 2, 0:q] = qs[2]
        atlas_m[q:q * 2, q:q * 2] = qs[3]
        mips.append(atlas_m)
        q //= 2
    # Final 1x1 GLES3 completeness root mip (clamped unused by shader)
    mips.append(mips[-1].mean(axis=(0, 1), keepdims=True).astype(np.uint8))
    return mips


def _build_single_mip_levels(maps, start_size, toksvig_k=0.45):
    """Builds complete single-texture Toksvig mip chain from `start_size` down to 1x1."""
    mips = []
    s = start_size
    while s >= 1:
        mips.append(downsample_tile_toksvig(maps, s, toksvig_k=toksvig_k))
        s //= 2
    return mips


def export_custom_mip_bins(out_dir=None, size=1024, toksvig_k=0.45):
    """Exports Toksvig custom mipmap binaries (.mipbin) for Godot conversion."""
    root = Path(__file__).resolve().parent
    target = Path(out_dir) if out_dir else (root / "assets" / "mips")
    target.mkdir(parents=True, exist_ok=True)

    atlas_order = ["pine_log", "stone", "leaf", "grass"]
    all_keys = atlas_order + ["swaying_grass"]
    master_maps = {k: get_master_maps(k, size=size) for k in all_keys}

    _write_mipbin(
        target / "pbr_atlas_full_2048.mipbin",
        size * 2,
        size * 2,
        _build_atlas_mip_levels(master_maps, atlas_order, size, toksvig_k=toksvig_k),
    )
    _write_mipbin(
        target / "pbr_atlas_galaxy_a12_512.mipbin",
        512,
        512,
        _build_atlas_mip_levels(master_maps, atlas_order, 256, toksvig_k=toksvig_k),
    )
    _write_mipbin(
        target / "swaying_grass_pbr_packed.mipbin",
        size,
        size,
        _build_single_mip_levels(master_maps["swaying_grass"], size, toksvig_k=toksvig_k),
    )
    _write_mipbin(
        target / "swaying_grass_galaxy_a12_256.mipbin",
        256,
        256,
        _build_single_mip_levels(master_maps["swaying_grass"], 256, toksvig_k=toksvig_k),
    )
    return target


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Smart 1-Tap PBR Asset & Custom Mipmap Generator")
    parser.add_argument("--mips-only", action="store_true", help="Export custom Toksvig .mipbin pyramids only")
    parser.add_argument("--mips-dir", type=str, default=None, help="Output directory for .mipbin files")
    args = parser.parse_args()
    if args.mips_only:
        export_custom_mip_bins(out_dir=args.mips_dir, size=1024)
    else:
        export_asset_collection_and_atlases(size=1024)
        export_custom_mip_bins(out_dir=args.mips_dir, size=1024)
        create_collection_showcase()
