#include "world/height_clipmap.hpp"
#include "world/village.hpp"
#include <algorithm>
#include <cmath>
#include <cstring>

namespace taiga {

float HeightClipmap::river_center_z(float wx) {
    return -27.5f + 12.5f * std::sin(wx * 0.022f + 0.35f)
                  + 5.2f  * std::sin(wx * 0.058f - 1.15f);
}

float HeightClipmap::river_slope_dx(float wx) {
    return 12.5f * 0.022f * std::cos(wx * 0.022f + 0.35f)
         + 5.2f  * 0.058f * std::cos(wx * 0.058f - 1.15f);
}

float HeightClipmap::river_half_width(float wx) {
    return 6.4f + 1.4f * std::sin(wx * 0.041f + 0.9f);
}

float HeightClipmap::river_perp_dist(float wx, float wz) {
    float dzdx = river_slope_dx(wx);
    return std::abs(wz - river_center_z(wx)) / std::sqrt(1.0f + dzdx * dzdx);
}

float HeightClipmap::thin_ice_factor(float wx, float wz) {
    float hw = river_half_width(wx);
    float pd = river_perp_dist(wx, wz);
    if (pd >= hw || std::abs(wx - BRIDGE_X) < 6.0f) return 0.0f;
    float d_rel = (wz - river_center_z(wx)) / std::max(1.0f, hw);
    float p = std::sin(wx * 0.135f + 0.7f) * std::cos(d_rel * 1.45f) + 0.32f * std::sin(wx * 0.31f - 1.2f);
    return clampf((p - 0.38f) / 0.55f, 0.0f, 1.0f);
}

float HeightClipmap::bridge_center_z() {
    return river_center_z(BRIDGE_X);
}

float HeightClipmap::bridge_yaw() {
    return std::atan(river_slope_dx(BRIDGE_X));
}

bool HeightClipmap::eval_bridge_walk(float wx, float wz, float cur_feet_y, bool stay_on_bridge, float& out_floor_y, float& out_nx, float& out_nz) {
    float bz0 = bridge_center_z();
    float yaw = bridge_yaw();
    float ca = std::cos(yaw), sa = std::sin(yaw);
    float dx = wx - BRIDGE_X, dz = wz - bz0;
    float lx = dx * ca + dz * sa;
    float lz = -dx * sa + dz * ca;
    if (std::abs(lz) > 9.75f) return false;
    if (!stay_on_bridge && std::abs(lx) > 1.38f) return false;
    float u = clampf(std::abs(lz) / 9.6f, 0.0f, 1.0f);
    float deck_y = RIVER_Y + 0.42f + 1.05f * (1.0f - u * u);
    if (!stay_on_bridge && cur_feet_y < deck_y - 0.9f) return false;
    out_floor_y = deck_y;
    if (std::abs(lz) < 9.30f && (stay_on_bridge || std::abs(lx) > 0.98f)) {
        lx = clampf(lx, -0.98f, 0.98f);
        out_nx = BRIDGE_X + lx * ca - lz * sa;
        out_nz = bz0 + lx * sa + lz * ca;
    }
    return true;
}

bool HeightClipmap::eval_tower_walk(float wx, float wz, float cur_feet_y, bool stay_on_tower, float& out_floor_y, float& out_nx, float& out_nz) {
    float lx = (wx - TOWER_X) / LANDMARK_SCALE;
    float lz = (wz - TOWER_Z) / LANDMARK_SCALE;
    constexpr float kPostPos[4][2] = {{-2.05f, -2.05f}, {2.05f, -2.05f}, {-2.05f, 2.05f}, {2.05f, 2.05f}};
    for (const auto& pp : kPostPos) {
        float px = lx - pp[0], pz = lz - pp[1];
        float d2 = px * px + pz * pz;
        constexpr float minR = 0.52f;
        if (d2 < minR * minR && d2 > 1e-6f && cur_feet_y < TOWER_BASE_Y + TOWER_Y_SCALE * 13.0f) {
            float d = std::sqrt(d2);
            lx = pp[0] + (px / d) * minR;
            lz = pp[1] + (pz / d) * minR;
        }
    }

    float lh = (cur_feet_y - TOWER_BASE_Y) / TOWER_Y_SCALE;
    // Block walking sideways through bottom perimeter guardrails from outside (only South entrance x in [-1.65, -0.05] is open!)
    if (!stay_on_tower && lh < 0.70f && std::abs(lx) < 2.38f && std::abs(lz) < 2.38f) {
        bool in_entry = (lx >= -1.65f && lx <= -0.05f && lz > 0.65f);
        if (!in_entry) {
            float d_e = 2.38f - std::abs(lx);
            float d_n = 2.38f - std::abs(lz);
            if (d_e < d_n) lx = (lx >= 0.0f) ? 2.38f : -2.38f;
            else lz = (lz >= 0.0f && lx > -0.05f) ? 2.38f : -2.38f;
            out_nx = TOWER_X + lx * LANDMARK_SCALE;
            out_nz = TOWER_Z + lz * LANDMARK_SCALE;
            return false;
        }
    }

    if (!stay_on_tower && (std::abs(lx) > 2.48f || std::abs(lz) > 2.65f)) {
        out_nx = TOWER_X + lx * LANDMARK_SCALE;
        out_nz = TOWER_Z + lz * LANDMARK_SCALE;
        return false;
    }

    if (lh >= 12.15f) {
        bool in_hatch = (lx >= -1.52f && lx <= -0.15f && lz >= -1.05f && lz <= 1.15f);
        if (in_hatch && lh < 13.05f) {
            float t = clampf((1.15f - lz) / 2.30f, 0.0f, 1.0f);
            out_floor_y = TOWER_BASE_Y + TOWER_Y_SCALE * (10.60f + t * 2.65f);
        } else {
            out_floor_y = TOWER_BASE_Y + TOWER_Y_SCALE * (13.25f);
            lx = clampf(lx, -2.14f, 2.14f);
            lz = clampf(lz, -2.14f, 2.14f);
        }
        out_nx = TOWER_X + lx * LANDMARK_SCALE;
        out_nz = TOWER_Z + lz * LANDMARK_SCALE;
        return true;
    }

    // Hard escape-proof perimeter confinement while elevated inside tower stairs/landings!
    if (stay_on_tower && lh >= 0.55f) {
        lx = clampf(lx, -1.82f, 1.82f);
        lz = clampf(lz, -1.94f, 1.94f);
    }
    if (lh > 0.60f && std::abs(lz) < 1.06f && std::abs(lx) < 0.22f) {
        lx = (lx < 0.0f) ? -0.22f : 0.22f;
    }

    float best_y = -999.0f;
    float best_diff = 1.65f;
    auto consider = [&](float cand_y) {
        float diff = std::abs(cand_y - lh);
        if (diff < best_diff) { best_diff = diff; best_y = cand_y; }
    };

    if (lx >= -1.65f && lx <= 0.15f && lz >= 1.15f && lz <= 2.60f) consider(0.05f);
    if (lx >= -1.60f && lx <= -0.15f && lz >= -1.15f && lz <= 1.15f) {
        float t = clampf((1.15f - lz) / 2.30f, 0.0f, 1.0f);
        for (int k : {0, 2, 4}) consider(static_cast<float>(k) * 2.65f + t * 2.65f);
    }
    if (lx >= 0.15f && lx <= 1.60f && lz >= -1.15f && lz <= 1.15f) {
        float t = clampf((lz + 1.15f) / 2.30f, 0.0f, 1.0f);
        for (int k : {1, 3}) consider(static_cast<float>(k) * 2.65f + t * 2.65f);
    }
    if (lx >= -1.92f && lx <= 1.92f && lz >= -2.06f && lz <= -1.08f) {
        consider(2.65f);
        consider(7.95f);
    }
    if (lx >= -1.92f && lx <= 1.92f && lz >= 1.08f && lz <= 2.06f) {
        consider(5.30f);
        consider(10.60f);
    }

    if (best_y < -500.0f) {
        out_nx = TOWER_X + lx * LANDMARK_SCALE;
        out_nz = TOWER_Z + lz * LANDMARK_SCALE;
        return false;
    }
    if (best_y > 0.55f) {
        lx = clampf(lx, -1.82f, 1.82f);
        lz = clampf(lz, -1.94f, 1.94f);
    }
    out_floor_y = TOWER_BASE_Y + TOWER_Y_SCALE * (best_y);
    out_nx = TOWER_X + lx * LANDMARK_SCALE;
    out_nz = TOWER_Z + lz * LANDMARK_SCALE;
    return true;
}

bool HeightClipmap::is_inside_cabin(float wx, float wz, float wy) {
    float lx = (wx - CABIN_X) / LANDMARK_SCALE;
    float lz = (wz - CABIN_Z) / LANDMARK_SCALE;
    return std::abs(lx) < 2.85f && std::abs(lz) < 2.35f &&
           wy >= CABIN_BASE_Y - 0.25f && wy <= CABIN_BASE_Y + LANDMARK_SCALE * 3.60f;
}

bool HeightClipmap::eval_cabin_walk(float wx, float wz, float cur_feet_y, bool stay_in_cabin, float& out_floor_y, float& out_nx, float& out_nz) {
    float lx = (wx - CABIN_X) / LANDMARK_SCALE;
    float lz = (wz - CABIN_Z) / LANDMARK_SCALE;
    constexpr float kHalfW = 2.90f, kHalfD = 2.40f;
    // South-West doorway cutout along front (-Z) wall: lx in [-0.95, 0.75]
    bool in_door = (lx >= -0.95f && lx <= 0.75f);
    if (cur_feet_y > CABIN_BASE_Y + LANDMARK_SCALE * 3.1f) {
        out_nx = wx; out_nz = wz;
        return false;
    }
    if (!stay_in_cabin && (std::abs(lx) > kHalfW + 0.45f || std::abs(lz) > kHalfD + 0.65f)) {
        out_nx = wx; out_nz = wz;
        return false;
    }
    if (!stay_in_cabin) {
        if (std::abs(lx) < kHalfW + 0.24f && std::abs(lz) < kHalfD + 0.24f) {
            bool on_porch_entry = (lz < -kHalfD + 0.55f && in_door);
            if (!on_porch_entry) {
                float dx_wall = (kHalfW + 0.26f) - std::abs(lx);
                float dz_wall = (kHalfD + 0.26f) - std::abs(lz);
                if (dx_wall < dz_wall) lx = (lx >= 0.0f) ? (kHalfW + 0.26f) : -(kHalfW + 0.26f);
                else if (lz >= 0.0f || !in_door) lz = (lz >= 0.0f) ? (kHalfD + 0.26f) : -(kHalfD + 0.26f);
                out_nx = CABIN_X + lx * LANDMARK_SCALE;
                out_nz = CABIN_Z + lz * LANDMARK_SCALE;
                return false;
            }
        } else {
            out_nx = wx; out_nz = wz;
            return false;
        }
    } else {
        // Inside cabin: confine smoothly inside walls unless stepping cleanly out doorway
        if (lz < -kHalfD + 0.22f && in_door && lz < -kHalfD - 0.15f) {
            out_floor_y = CABIN_BASE_Y + LANDMARK_SCALE * (0.14f);
            out_nx = CABIN_X + lx * LANDMARK_SCALE;
            out_nz = CABIN_Z + lz * LANDMARK_SCALE;
            return false;
        }
        lx = clampf(lx, -kHalfW + 0.35f, kHalfW - 0.35f);
        if (lz < -kHalfD + 0.35f && !in_door) lz = -kHalfD + 0.35f;
        lz = std::min(lz, kHalfD - 0.35f);
        // Stove collision island in NE interior corner (+1.65, +1.15)
        float sdx = lx - 1.65f, sdz = lz - 1.15f;
        float sd = std::hypot(sdx, sdz);
        if (sd < 0.85f && sd > 1e-4f) {
            lx = 1.65f + (sdx / sd) * 0.85f;
            lz = 1.15f + (sdz / sd) * 0.85f;
        }
    }
    out_floor_y = CABIN_BASE_Y + LANDMARK_SCALE * (0.34f);
    out_nx = CABIN_X + lx * LANDMARK_SCALE;
    out_nz = CABIN_Z + lz * LANDMARK_SCALE;
    return true;
}

SectorPondInfo HeightClipmap::get_sector_pond(int32_t sx, int32_t sz) {
    if (sx == 0 && sz == 0) {
        return {true, -5.2f, 6.2f, WATER_Y, 3.8f};
    }
    float h = hash2u(sx * 19 + 7, sz * 31 + 11);
    if (h < 0.72f) return {};
    float px = static_cast<float>(sx) * 64.0f + 14.0f + hash2u(sx + 3, sz) * 36.0f;
    float pz = static_cast<float>(sz) * 64.0f + 14.0f + hash2u(sz + 5, sx) * 36.0f;
    if (pz < -32 && pz > -141 && std::abs(px-village::X) < 47) return {};
    if (river_perp_dist(px, pz) < river_half_width(px) * 3.0f) return {};
    if (std::hypot(px - TOWER_X, pz - TOWER_Z) < 12.0f) return {};
    float wy = terrain_base(px, pz) - 0.12f;
    float rad = 3.4f + hash2u(sx * 7, sz * 13) * 1.4f;
    return {true, px, pz, wy, rad};
}

float HeightClipmap::terrain_base(float x, float z) {
    float d2 = x * x + z * z;
    float clear_blend = std::exp(-d2 * 0.00028f);
    float local_slope = clampf((z - 12.0f) * 0.24f + 9.2f, -5.2f, 14.5f) +
                        (z < -52.0f ? ((-52.0f - z) * 0.115f) : 0.0f);

    float n_macro = fbm2(x * 0.011f + 4.3f, z * 0.011f - 2.7f, 3);
    float ridge_raw = 1.0f - std::abs(fbm2(x * 0.0065f - 1.9f, z * 0.0065f + 5.1f, 3) * 2.0f - 1.0f);
    float open_base = -1.5f + n_macro * 14.5f + (ridge_raw * ridge_raw) * 11.0f;
    float base_h = open_base + (local_slope - open_base) * clear_blend;

    float wx = x + (fbm2(x * 0.07f, z * 0.07f, 2) - 0.5f) * 4.0f;
    float wz = z + (fbm2(x * 0.07f + 7.1f, z * 0.07f - 3.4f, 2) - 0.5f) * 4.0f;
    float dunes = (fbm2(wx * 0.09f, wz * 0.09f, 3) - 0.5f) * 2.0f +
                  (fbm2(wx * 0.34f, wz * 0.34f, 2) - 0.5f) * 0.40f;
    return base_h + dunes;
}

namespace {
float apply_pond_basin(float x, float z, float px, float pz, float water_y, float rad, float cur_h) {
    float dx = (x - px) / std::max(0.5f, rad);
    float dz = (z - pz) / std::max(0.5f, rad * 0.72f);
    float er = std::sqrt(dx * dx + dz * dz);
    if (er >= 1.82f) return cur_h;
    float bank = smoothstepf((1.82f - er) / 0.68f);  // Guarantees shore height >= water_y + 0.30m cleanly around all sides!
    float basin = smoothstepf((1.04f - er) / 0.36f); // Carves submerged bowl slightly wider than 0.88x water disc!
    float lip_h = cur_h + ((water_y + 0.30f) - cur_h) * bank;
    return lip_h - basin * 1.64f;
}

float apply_river_channel(float x, float z, float cur_h) {
    float hw = HeightClipmap::river_half_width(x);
    float pd = HeightClipmap::river_perp_dist(x, z);
    float er = pd / std::max(1.0f, hw);
    if (er >= 2.65f) return cur_h;
    float bank = smoothstepf((2.65f - er) / 1.45f);
    float bed  = smoothstepf((1.04f - er) / 0.36f);
    float bank_target = HeightClipmap::RIVER_Y + 0.44f;
    float lip_h = cur_h + (bank_target - cur_h) * bank;
    return lip_h - bed * 2.02f;
}

float apply_tower_pad(float x, float z, float cur_h) {
    float d = std::hypot(x - HeightClipmap::TOWER_X, z - HeightClipmap::TOWER_Z);
    if (d >= 9.6f) return cur_h;
    float t = smoothstepf((9.6f - d) / 4.2f);
    return cur_h + (HeightClipmap::TOWER_BASE_Y - cur_h) * t;
}

float apply_cabin_pad(float x, float z, float cur_h) {
    const float dx = x - HeightClipmap::CABIN_X, dz = z - HeightClipmap::CABIN_Z;
    const float d2 = dx * dx + dz * dz;
    if (d2 >= 8.5f * 8.5f) return cur_h;
    const float t = smoothstepf((8.5f - std::sqrt(d2)) / 3.0f);
    const float pad = cur_h + (HeightClipmap::CABIN_BASE_Y - cur_h) * t;

    // Broad lee drifts survive the 1.5 m height grid. Keep the porch approach clear.
    const float wall = std::max(std::abs(dx) - 3.05f, std::abs(dz) - 2.55f);
    const float entry = smoothstepf((-dz - 1.0f) * 0.8f) *
                        (1.0f - smoothstepf((std::abs(dx + 0.10f) - 1.55f) * 0.75f));
    const float skirt = std::max(0.0f, 1.0f - (wall - 0.18f) * (wall - 0.18f) * 0.28f);
    const float drift = 0.19f + 0.10f * smoothstepf((dz + 1.8f) * 0.45f);
    return pad + drift * skirt * skirt * (1.0f - entry) * t;
}
} // namespace

float HeightClipmap::terrain_height(float x, float z) {
    float h = terrain_base(x, z);
    h = apply_river_channel(x, z, h);
    h = apply_tower_pad(x, z, h);
    if (z < -36 && z > -141 && std::abs(x-village::X) < 49) {
        // Ease out of the river bank onto a gently rising terrace.
        float blend = smoothstepf((-z-36)*0.083333f) * smoothstepf((z+141)*0.0625f)
                    * smoothstepf((49-std::abs(x-village::X))*0.076923f);
        float deck = village::Y - (z-village::Z)*0.052f + 0.24f*std::sin(x*0.22f);
        float lane = std::min(std::abs(x-village::road(z)),std::min(std::abs(z+75),std::abs(z+103)));
        float drift = std::max(0.0f,1.0f-0.55f*(lane-2.0f)*(lane-2.0f));
        h += blend * (deck + drift*drift*0.19f - 0.13f*smoothstepf(1.6f-lane) - h);
    }
    // Accumulation beside the clearing trail, shared by collision, decals and rendering.
    if (x > -5.0f && x < 4.0f && z > 9.0f && z < 30.0f) {
        const float phase = std::sin((25.0f - z) * 0.14f);
        const float lateral = x + 0.8f - phase * 0.9f;
        const float shoulder = std::abs(lateral) - 1.75f;
        const float mound = std::max(0.0f, 1.0f - 0.48f * shoulder * shoulder);
        const float edge = smoothstepf((z - 9.0f) * 0.22f) * smoothstepf((30.0f - z) * 0.25f);
        const float trough = std::max(0.0f, 1.0f - lateral * lateral);
        h += edge * ((0.27f + lateral * phase * 0.046f) * mound * mound - 0.07f * trough * trough);
    }
    h = apply_cabin_pad(x, z, h);
    if (std::abs(x + 5.2f) < 12.0f && std::abs(z - 6.2f) < 10.0f) {
        h = apply_pond_basin(x, z, -5.2f, 6.2f, WATER_Y, 3.8f, h);
    }

    int32_t sx = static_cast<int32_t>(std::floor(x / 64.0f));
    int32_t sz = static_cast<int32_t>(std::floor(z / 64.0f));
    if (sx != 0 || sz != 0) {
        SectorPondInfo pond = get_sector_pond(sx, sz);
        if (pond.has_pond) {
            h = apply_pond_basin(x, z, pond.x, pond.z, pond.water_y, pond.radius, h);
        }
    }
    return h;
}

Vec3 HeightClipmap::terrain_normal(float x, float z) {
    constexpr float e = 0.35f;
    float hL = terrain_height(x - e, z), hR = terrain_height(x + e, z);
    float hD = terrain_height(x, z - e), hU = terrain_height(x, z + e);
    return normalize3({hL - hR, 2.0f * e, hD - hU});
}

void HeightClipmap::init_gl() {
    rgba_bytes_.assign(SIZE * SIZE * 4, 0);
    glGenTextures(1, &tex_);
    glBindTexture(GL_TEXTURE_2D, tex_);
    glTexStorage2D(GL_TEXTURE_2D, 1, GL_RGBA8, SIZE, SIZE);
    glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_MIN_FILTER, GL_NEAREST);
    glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_MAG_FILTER, GL_NEAREST);
    glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_WRAP_S, GL_CLAMP_TO_EDGE);
    glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_WRAP_T, GL_CLAMP_TO_EDGE);
    glBindTexture(GL_TEXTURE_2D, 0);
}

void HeightClipmap::destroy_gl() {
    if (tex_) { glDeleteTextures(1, &tex_); tex_ = 0; }
    min_x_ = -99999.0f;
    min_z_ = -99999.0f;
}

float HeightClipmap::Snapshot::sample(float wx, float wz) const {
    if (rgba_bytes.empty() || min_x < -90000.0f) return HeightClipmap::terrain_height(wx, wz);
    constexpr float TEXEL_M = SPAN / static_cast<float>(SIZE);
    int ix = static_cast<int>(std::floor((wx - min_x) / TEXEL_M));
    int iz = static_cast<int>(std::floor((wz - min_z) / TEXEL_M));
    if (ix < 0 || ix >= SIZE || iz < 0 || iz >= SIZE) return HeightClipmap::terrain_height(wx, wz);
    int idx = (iz * SIZE + ix) * 4;
    uint16_t hq = (static_cast<uint16_t>(rgba_bytes[idx + 0]) << 8u) | static_cast<uint16_t>(rgba_bytes[idx + 1]);
    return (static_cast<float>(hq) / 65535.0f) * 128.0f - 32.0f;
}

void HeightClipmap::take_snapshot(Snapshot& out) const {
    out.min_x = min_x_;
    out.min_z = min_z_;
    out.rgba_bytes = rgba_bytes_;
}

float HeightClipmap::sample_cached(float wx, float wz) const {
    if (rgba_bytes_.empty() || min_x_ < -90000.0f) return terrain_height(wx, wz);
    constexpr float TEXEL_M = SPAN / static_cast<float>(SIZE);
    int ix = static_cast<int>(std::floor((wx - min_x_) / TEXEL_M));
    int iz = static_cast<int>(std::floor((wz - min_z_) / TEXEL_M));
    if (ix < 0 || ix >= SIZE || iz < 0 || iz >= SIZE) return terrain_height(wx, wz);
    int idx = (iz * SIZE + ix) * 4;
    uint16_t hq = (static_cast<uint16_t>(rgba_bytes_[idx + 0]) << 8u) | static_cast<uint16_t>(rgba_bytes_[idx + 1]);
    return (static_cast<float>(hq) / 65535.0f) * 128.0f - 32.0f;
}

void HeightClipmap::update(float cam_wx, float cam_wz) {
    constexpr float TEXEL_M = SPAN / static_cast<float>(SIZE);
    float raw_min_x = std::floor((cam_wx - SPAN * 0.5f) / TEXEL_M) * TEXEL_M;
    float raw_min_z = std::floor((cam_wz - SPAN * 0.5f) / TEXEL_M) * TEXEL_M;

    if (min_x_ < -90000.0f) {
        min_x_ = raw_min_x;
        min_z_ = raw_min_z;
        for (int z = 0; z < SIZE; ++z) {
            float wz = min_z_ + (static_cast<float>(z) + 0.5f) * TEXEL_M;
            for (int x = 0; x < SIZE; ++x) {
                float wx = min_x_ + (static_cast<float>(x) + 0.5f) * TEXEL_M;
                float h = terrain_height(wx, wz);
                Vec3 n = terrain_normal(wx, wz);
                uint16_t hq = static_cast<uint16_t>(clampf((h + 32.0f) / 128.0f, 0.0f, 1.0f) * 65535.0f + 0.5f);
                int idx = (z * SIZE + x) * 4;
                rgba_bytes_[idx + 0] = static_cast<uint8_t>((hq >> 8) & 0xFF);
                rgba_bytes_[idx + 1] = static_cast<uint8_t>(hq & 0xFF);
                rgba_bytes_[idx + 2] = static_cast<uint8_t>(clampf(n.x * 0.5f + 0.5f, 0.0f, 1.0f) * 255.0f);
                rgba_bytes_[idx + 3] = static_cast<uint8_t>(clampf(n.z * 0.5f + 0.5f, 0.0f, 1.0f) * 255.0f);
            }
        }
        glBindTexture(GL_TEXTURE_2D, tex_);
        glTexSubImage2D(GL_TEXTURE_2D, 0, 0, 0, SIZE, SIZE, GL_RGBA, GL_UNSIGNED_BYTE, rgba_bytes_.data());
        glBindTexture(GL_TEXTURE_2D, 0);
        return;
    }

    int dx_tex = static_cast<int>(std::round((raw_min_x - min_x_) / TEXEL_M));
    int dz_tex = static_cast<int>(std::round((raw_min_z - min_z_) / TEXEL_M));
    if (std::abs(dx_tex) < 3 && std::abs(dz_tex) < 3) return;

    auto fill_texel = [&](int x, int z) {
        float wx = min_x_ + (static_cast<float>(x) + 0.5f) * TEXEL_M;
        float wz = min_z_ + (static_cast<float>(z) + 0.5f) * TEXEL_M;
        float h = terrain_height(wx, wz);
        Vec3 n = terrain_normal(wx, wz);
        uint16_t hq = static_cast<uint16_t>(clampf((h + 32.0f) / 128.0f, 0.0f, 1.0f) * 65535.0f + 0.5f);
        int idx = (z * SIZE + x) * 4;
        rgba_bytes_[idx + 0] = static_cast<uint8_t>((hq >> 8) & 0xFF);
        rgba_bytes_[idx + 1] = static_cast<uint8_t>(hq & 0xFF);
        rgba_bytes_[idx + 2] = static_cast<uint8_t>(clampf(n.x * 0.5f + 0.5f, 0.0f, 1.0f) * 255.0f);
        rgba_bytes_[idx + 3] = static_cast<uint8_t>(clampf(n.z * 0.5f + 0.5f, 0.0f, 1.0f) * 255.0f);
    };

    min_x_ += static_cast<float>(dx_tex) * TEXEL_M;
    min_z_ += static_cast<float>(dz_tex) * TEXEL_M;

    if (std::abs(dx_tex) >= SIZE || std::abs(dz_tex) >= SIZE) {
        for (int z = 0; z < SIZE; ++z) for (int x = 0; x < SIZE; ++x) fill_texel(x, z);
    } else {
        // Shift existing Z rows without recalculating unchanged texels!
        if (dz_tex > 0) {
            for (int z = 0; z < SIZE - dz_tex; ++z) {
                std::memmove(&rgba_bytes_[z * SIZE * 4], &rgba_bytes_[(z + dz_tex) * SIZE * 4], SIZE * 4u);
            }
        } else if (dz_tex < 0) {
            for (int z = SIZE - 1; z >= -dz_tex; --z) {
                std::memmove(&rgba_bytes_[z * SIZE * 4], &rgba_bytes_[(z + dz_tex) * SIZE * 4], SIZE * 4u);
            }
        }
        // Shift X columns along remaining valid rows!
        if (dx_tex != 0) {
            int x_cnt = SIZE - std::abs(dx_tex);
            for (int z = 0; z < SIZE; ++z) {
                uint8_t* row = &rgba_bytes_[z * SIZE * 4];
                if (dx_tex > 0) std::memmove(row, row + dx_tex * 4, static_cast<size_t>(x_cnt) * 4u);
                else std::memmove(row + (-dx_tex) * 4, row, static_cast<size_t>(x_cnt) * 4u);
            }
        }
        // Compute only the newly uncovered L-strip (~3% of texels)!
        int z_new0 = (dz_tex > 0) ? (SIZE - dz_tex) : 0;
        int z_new1 = (dz_tex > 0) ? SIZE : -dz_tex;
        for (int z = z_new0; z < z_new1; ++z) for (int x = 0; x < SIZE; ++x) fill_texel(x, z);
        int x_new0 = (dx_tex > 0) ? (SIZE - dx_tex) : 0;
        int x_new1 = (dx_tex > 0) ? SIZE : -dx_tex;
        for (int z = 0; z < SIZE; ++z) {
            if (z >= z_new0 && z < z_new1) continue;
            for (int x = x_new0; x < x_new1; ++x) fill_texel(x, z);
        }
    }
    glBindTexture(GL_TEXTURE_2D, tex_);
    glTexSubImage2D(GL_TEXTURE_2D, 0, 0, 0, SIZE, SIZE, GL_RGBA, GL_UNSIGNED_BYTE, rgba_bytes_.data());
    glBindTexture(GL_TEXTURE_2D, 0);
}

} // namespace taiga
