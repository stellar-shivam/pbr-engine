#include "lighting/cascaded_3d.hpp"
#include "core/worker_pool.hpp"
#include "world/height_clipmap.hpp"
#include "world/village.hpp"
#include <algorithm>
#include <cmath>
#include <thread>

namespace taiga {

namespace {
void upload_rgba8_slice_rect(GLuint tex_array, int layer, int stride_px, int ox, int oz, int w, int h, const uint8_t* vol_slice) {
    (void)tex_array;
    glPixelStorei(GL_UNPACK_ROW_LENGTH, stride_px);
    const uint8_t* ptr = vol_slice + (static_cast<size_t>(oz) * stride_px + ox) * 4u;
    glTexSubImage3D(GL_TEXTURE_2D_ARRAY, 0, ox, oz, layer, w, h, 1, GL_RGBA, GL_UNSIGNED_BYTE, ptr);
    glPixelStorei(GL_UNPACK_ROW_LENGTH, 0);
}

float dist_point_seg_sq(float px, float pz, float ax, float az, float bx, float bz) {
    float vx = bx - ax, vz = bz - az, wx = px - ax, wz = pz - az;
    float c1 = vx * wx + vz * wz;
    if (c1 <= 0.0f) return wx * wx + wz * wz;
    float c2 = vx * vx + vz * vz;
    if (c2 <= c1) { float dx = px - bx, dz = pz - bz; return dx * dx + dz * dz; }
    float t = c1 / c2, projx = ax + vx * t, projz = az + vz * t;
    return (px - projx) * (px - projx) + (pz - projz) * (pz - projz);
}
} // namespace

void Cascaded3DLightMap::init_gl() {
    specs_[0] = {28.0f, 8.0f, 0, 0, 0.0f, 0.0f, 1.0f / 28.0f};
    specs_[1] = {56.0f, 20.0f, 1, 0, 0.0f, 0.0f, 1.0f / 56.0f};
    specs_[2] = {112.0f, 42.0f, 0, 1, 0.0f, 0.0f, 1.0f / 112.0f};
    specs_[3] = {224.0f, 84.0f, 1, 1, 0.0f, 0.0f, 1.0f / 224.0f};
    for (int i = 0; i < 4; ++i) {
        pending_specs_[i] = specs_[i];
        slot_specs_[i][0] = specs_[i];
        slot_specs_[i][1] = specs_[i];
        row_cursor_[i] = Q_SZ;
        cur_slot_[i] = 0;
        blend_t_[i] = 1.0f;
    }

    vol_bytes_.assign(CLIP_SZ * CLIP_SZ * SLICES * 4, 255);
    for (int i = 0; i < 4; ++i) {
        stage_bytes_[i].assign(Q_SZ * Q_SZ * SLICES * 4, 255);
    }
    irr_rgb_.assign(24 * 24 * SLICES * 3, 0.0f);
    bounce_tmp_.assign(24 * 24 * SLICES * 3, 0.0f);
    trans_q0_.assign(24 * 24 * SLICES, 1.0f);
    irr_rgb_q1_.assign(16 * 16 * SLICES * 3, 0.0f);
    bounce_tmp_q1_.assign(16 * 16 * SLICES * 3, 0.0f);
    trans_q1_.assign(16 * 16 * SLICES, 1.0f);

    job_.irr_q0.assign(24 * 24 * SLICES * 3, 0.0f);
    job_.bounce_q0.assign(24 * 24 * SLICES * 3, 0.0f);
    job_.trans_q0.assign(24 * 24 * SLICES, 1.0f);
    job_.irr_q1.assign(16 * 16 * SLICES * 3, 0.0f);
    job_.bounce_q1.assign(16 * 16 * SLICES * 3, 0.0f);
    job_.trans_q1.assign(16 * 16 * SLICES, 1.0f);

    glGenTextures(1, &tex_array_);
    glBindTexture(GL_TEXTURE_2D_ARRAY, tex_array_);
    // Lossless double-buffered RGBA8 2x4 slice array: eliminates 4x4/2x4 ETC2 block artifacts on snow shadows & AO!
    glTexStorage3D(GL_TEXTURE_2D_ARRAY, 1, GL_RGBA8, CLIP_SZ, CLIP_SZ, SLICES * 2);
    glTexParameteri(GL_TEXTURE_2D_ARRAY, GL_TEXTURE_MIN_FILTER, GL_LINEAR);
    glTexParameteri(GL_TEXTURE_2D_ARRAY, GL_TEXTURE_MAG_FILTER, GL_LINEAR);
    glTexParameteri(GL_TEXTURE_2D_ARRAY, GL_TEXTURE_WRAP_S, GL_CLAMP_TO_EDGE);
    glTexParameteri(GL_TEXTURE_2D_ARRAY, GL_TEXTURE_WRAP_T, GL_CLAMP_TO_EDGE);
    glBindTexture(GL_TEXTURE_2D_ARRAY, 0);
}

void Cascaded3DLightMap::destroy_gl() {
    while (worker_running_.load(std::memory_order_acquire)) {
        std::this_thread::yield();
    }
    worker_done_.store(false, std::memory_order_relaxed);
    worker_busy_.store(false, std::memory_order_relaxed);
    if (tex_array_) { glDeleteTextures(1, &tex_array_); tex_array_ = 0; }
    last_sun_ = {0.0f, 0.0f, 0.0f};
    pending_any_ = false;
    for (int i = 0; i < 4; ++i) { row_cursor_[i] = Q_SZ; cur_slot_[i] = 0; blend_t_[i] = 1.0f; }
}

void Cascaded3DLightMap::solve_2bounce_grid(const CascadeSpec& sp0, const CascadeSpec& sp1, bool solve_q0, bool solve_q1,
                                             Vec3 sun_dir, Vec3 sun_col, int32_t biome_row,
                                             const HeightClipmap* hclip, const HeightClipmap::Snapshot* hsnap,
                                             const CellStreamer* streamer,
                                             const std::vector<TreeInstance>* extra_trees,
                                             const std::vector<RockInstance>* extra_rocks,
                                             const std::vector<LocalLightInject>& lights,
                                             std::vector<float>& irr_q0, std::vector<float>& bounce_q0, std::vector<float>& trans_q0,
                                             std::vector<float>& irr_q1, std::vector<float>& bounce_q1, std::vector<float>& trans_q1) {
    auto sample_h = [&](float wx, float wz) -> float {
        return hsnap ? hsnap->sample(wx, wz) : hclip->sample_cached(wx, wz);
    };
    // Surface-albedo secondary emitters + solid-transmittance-gated 2-bounce irradiance solver (Q0 24x24x4 + Q1 16x16x4)!
    auto solve_grid = [&](const CascadeSpec& sp, int grid_n, std::vector<float>& irr, std::vector<float>& tmp, std::vector<float>& trans) {
        const float cell_w = sp.span / static_cast<float>(grid_n);
        const float cell_w2 = cell_w * 0.45f;
        const float sun_up = std::max(0.0f, sun_dir.y);
        const float sky_r = clampf(sun_col.x * 0.20f, 0.03f, 0.35f);
        const float sky_g = clampf(sun_col.y * 0.20f, 0.03f, 0.35f);
        const float sky_b = clampf(sun_col.z * 0.20f, 0.03f, 0.35f);
        const float bz_c = HeightClipmap::bridge_center_z();

        // Gather local streamer cells covering this cascade once (O(cells), <= ~25 cells)
        std::vector<const TreeInstance*> local_trees;
        std::vector<const RockInstance*> local_rocks;
        if (extra_trees && extra_rocks) {
            float min_x = sp.min_x - CellStreamer::CELL_SIZE;
            float max_x = sp.min_x + sp.span + CellStreamer::CELL_SIZE;
            float min_z = sp.min_z - CellStreamer::CELL_SIZE;
            float max_z = sp.min_z + sp.span + CellStreamer::CELL_SIZE;
            local_trees.reserve(extra_trees->size());
            local_rocks.reserve(extra_rocks->size());
            for (const auto& t : *extra_trees) {
                if (t.x >= min_x && t.x <= max_x && t.z >= min_z && t.z <= max_z) local_trees.push_back(&t);
            }
            for (const auto& r : *extra_rocks) {
                if (r.x >= min_x && r.x <= max_x && r.z >= min_z && r.z <= max_z) local_rocks.push_back(&r);
            }
        } else if (streamer) {
            int cminx = static_cast<int>(std::floor(sp.min_x / CellStreamer::CELL_SIZE)) - 1;
            int cmaxx = static_cast<int>(std::floor((sp.min_x + sp.span) / CellStreamer::CELL_SIZE)) + 1;
            int cminz = static_cast<int>(std::floor(sp.min_z / CellStreamer::CELL_SIZE)) - 1;
            int cmaxz = static_cast<int>(std::floor((sp.min_z + sp.span) / CellStreamer::CELL_SIZE)) + 1;
            for (int cz = cminz; cz <= cmaxz; ++cz) {
                for (int cx = cminx; cx <= cmaxx; ++cx) {
                    if (const SpatialCell* c = streamer->find_cell(cx, cz)) {
                        for (const auto& t : c->trees) local_trees.push_back(&t);
                        for (const auto& r : c->rocks) local_rocks.push_back(&r);
                    }
                }
            }
        }

        std::fill(trans.begin(), trans.end(), 1.0f);
        for (int z = 0; z < grid_n; ++z) {
            float wz = sp.min_z + (static_cast<float>(z) + 0.5f) * cell_w;
            for (int x = 0; x < grid_n; ++x) {
                float wx = sp.min_x + (static_cast<float>(x) + 0.5f) * cell_w;
                float gh = sample_h(wx, wz);
                float gx = sample_h(wx + 1.0f, wz) - gh;
                float gz = sample_h(wx, wz + 1.0f) - gh;
                float inv_n = 1.0f / std::sqrt(gx * gx + 1.0f + gz * gz);
                float ny = inv_n;
                float ndotl = std::max(0.05f, (-gx * sun_dir.x + sun_dir.y - gz * sun_dir.z) * inv_n);
                float scree = clampf((0.80f - ny) * 4.5f, 0.0f, 0.78f);

                // Biome-accurate ground surface albedo for secondary radiosity bounce!
                float alb_r = (biome_row == 2) ? 0.36f : ((biome_row == 1) ? 0.78f : 0.84f);
                float alb_g = (biome_row == 2) ? 0.29f : ((biome_row == 1) ? 0.87f : 0.90f);
                float alb_b = (biome_row == 2) ? 0.19f : ((biome_row == 1) ? 0.97f : 0.97f);
                alb_r = alb_r * (1.0f - scree) + 0.24f * scree;
                alb_g = alb_g * (1.0f - scree) + 0.22f * scree;
                alb_b = alb_b * (1.0f - scree) + 0.28f * scree;

                bool in_river = (HeightClipmap::river_perp_dist(wx, wz) < HeightClipmap::river_half_width(wx) + 0.3f && gh < HeightClipmap::RIVER_Y + 0.16f);
                if (in_river) { alb_r = 0.08f; alb_g = 0.18f; alb_b = 0.22f; }

                bool on_tower = ((wx - HeightClipmap::TOWER_X) * (wx - HeightClipmap::TOWER_X) +
                                 (wz - HeightClipmap::TOWER_Z) * (wz - HeightClipmap::TOWER_Z)) < (3.4f * 3.4f * HeightClipmap::LANDMARK_SCALE * HeightClipmap::LANDMARK_SCALE);
                bool on_bridge = (std::abs(wx - HeightClipmap::BRIDGE_X) < 3.4f && std::abs(wz - bz_c) < 11.2f);
                bool on_cabin = (std::abs(wx - HeightClipmap::CABIN_X) < 3.1f * HeightClipmap::LANDMARK_SCALE &&
                                 std::abs(wz - HeightClipmap::CABIN_Z) < 2.6f * HeightClipmap::LANDMARK_SCALE);
                bool on_village = false;
                if (std::abs(wx - village::X) < 44.0f && std::abs(wz - village::Z) < 50.0f) {
                    for (const auto& lot : village::lots) {
                        float hw = (lot.turn & 1) ? lot.d : lot.w;
                        float hd = (lot.turn & 1) ? lot.w : lot.d;
                        if (std::abs(wx - lot.x) < hw && std::abs(wz - lot.z) < hd) { on_village = true; break; }
                    }
                }
                if (on_tower || on_bridge || on_cabin || on_village) { alb_r = 0.46f; alb_g = 0.33f; alb_b = 0.21f; }

                // Cliff/ridge steepness blocks cross-ridge light bleed at low slice
                float cliff_trans = (ny < 0.78f) ? clampf(0.18f + (ny - 0.35f) * 1.90f, 0.14f, 1.0f) : 1.0f;

                for (int s = 0; s < SLICES; ++s) {
                    float vy = gh + kSliceH[s];
                    float sky_w = (s == 0) ? 1.0f : (s == 1 ? 0.52f : 0.36f);
                    float br = 0.12f * sky_w * sky_r;
                    float bg = 0.14f * sky_w * sky_g;
                    float bb = 0.20f * sky_w * sky_b;

                    // Direct sunlit ground albedo secondary emitter strongest near snow/timber/ground!
                    float emit_s = (s == 0 ? 0.34f : (s == 1 ? 0.14f : 0.04f)) * ndotl * clampf(sun_up * 2.2f, 0.08f, 1.0f);
                    br += alb_r * sun_col.x * emit_s;
                    bg += alb_g * sun_col.y * emit_s;
                    bb += alb_b * sun_col.z * emit_s;

                    float cell_tr = (s == 0) ? cliff_trans : 1.0f;
                    if (on_tower && s <= 2) cell_tr = std::min(cell_tr, 0.20f);
                    if (on_bridge && s == 0) cell_tr = std::min(cell_tr, 0.25f);
                    if ((on_cabin || on_village) && s <= 1) cell_tr = std::min(cell_tr, 0.16f);

                    for (const auto& l : lights) {
                        float dx = wx - l.wx, dy = vy - l.wy, dz = wz - l.wz;
                        float d2 = dx * dx + dy * dy + dz * dz;
                        float r2 = l.radius * l.radius;
                        if (d2 < r2) {
                            // Midpoint ridge check prevents firelight popping cleanly through steep terrain knolls
                            float mid_gh = sample_h(0.5f * (wx + l.wx), 0.5f * (wz + l.wz));
                            float ray_mid_y = 0.5f * (vy + l.wy);
                            float hill_vis = (d2 > 9.0f && mid_gh > ray_mid_y + 0.55f) ? 0.18f : 1.0f;
                            float att = 1.0f - d2 / r2;
                            float w = att * att * 0.85f * hill_vis;
                            br += l.r * w; bg += l.g * w; bb += l.b * w;
                        }
                    }

                    int ci = (s * grid_n + z) * grid_n + x;
                    trans[ci] = cell_tr;
                    int idx = ci * 3;
                    irr[idx + 0] = std::max(0.0f, br);
                    irr[idx + 1] = std::max(0.0f, bg);
                    irr[idx + 2] = std::max(0.0f, bb);
                }
            }
        }

        // Stamp forest canopy colored bounce emitters & solid trunk/boulder transmittance barriers
        const float inv_cw = 1.0f / cell_w;
        for (const TreeInstance* trp : local_trees) {
            const TreeInstance& tr = *trp;
            float cr = std::max(tr.crown_r * 1.05f, cell_w);
            int x0 = std::max(0, static_cast<int>(std::floor((tr.x - cr - sp.min_x) * inv_cw)));
            int x1 = std::min(grid_n - 1, static_cast<int>(std::floor((tr.x + cr - sp.min_x) * inv_cw)));
            int z0 = std::max(0, static_cast<int>(std::floor((tr.z - cr - sp.min_z) * inv_cw)));
            int z1 = std::min(grid_n - 1, static_cast<int>(std::floor((tr.z + cr - sp.min_z) * inv_cw)));
            if (x0 > x1 || z0 > z1) continue;
            bool is_birch = ((tr.seed & 3) == 0 && tr.h < 10.5f);
            float er = is_birch ? 0.52f : 0.11f;
            float eg = is_birch ? 0.48f : 0.21f;
            float eb = is_birch ? 0.34f : 0.11f;
            float cr2 = cr * cr, tr_r2 = (tr.r * 1.35f + cell_w2) * (tr.r * 1.35f + cell_w2);

            for (int z = z0; z <= z1; ++z) {
                float wz = sp.min_z + (static_cast<float>(z) + 0.5f) * cell_w;
                for (int x = x0; x <= x1; ++x) {
                    float wx = sp.min_x + (static_cast<float>(x) + 0.5f) * cell_w;
                    float d2 = (wx - tr.x) * (wx - tr.x) + (wz - tr.z) * (wz - tr.z);
                    if (d2 > cr2) continue;
                    float gh = sample_h(wx, wz);
                    float fall = 1.0f - std::sqrt(d2) / cr;
                    for (int s = 0; s < SLICES; ++s) {
                        float vy = gh + kSliceH[s];
                        if (vy > tr.y + tr.h) break;
                        int ci = (s * grid_n + z) * grid_n + x;
                        if (d2 < tr_r2 && vy < tr.y + tr.h * 0.72f) {
                            trans[ci] *= 0.28f;
                        }
                        if (vy > tr.y + tr.h * 0.24f) {
                            float top_w = clampf((vy - tr.y) / std::max(1.5f, tr.h), 0.15f, 1.0f);
                            float emit_c = 0.22f * fall * top_w * clampf(sun_up * 2.0f, 0.05f, 1.0f);
                            irr[ci * 3 + 0] += er * sun_col.x * emit_c;
                            irr[ci * 3 + 1] += eg * sun_col.y * emit_c;
                            irr[ci * 3 + 2] += eb * sun_col.z * emit_c;
                            trans[ci] *= (1.0f - 0.52f * fall);
                        }
                    }
                }
            }
        }
        for (const RockInstance* rkp : local_rocks) {
            const RockInstance& rk = *rkp;
            float rr = std::max(rk.rad * 1.15f, cell_w * 0.65f);
            int x0 = std::max(0, static_cast<int>(std::floor((rk.x - rr - sp.min_x) * inv_cw)));
            int x1 = std::min(grid_n - 1, static_cast<int>(std::floor((rk.x + rr - sp.min_x) * inv_cw)));
            int z0 = std::max(0, static_cast<int>(std::floor((rk.z - rr - sp.min_z) * inv_cw)));
            int z1 = std::min(grid_n - 1, static_cast<int>(std::floor((rk.z + rr - sp.min_z) * inv_cw)));
            for (int z = z0; z <= z1; ++z) {
                for (int x = x0; x <= x1; ++x) {
                    int ci = z * grid_n + x; // slice 0 solid rock body
                    trans[ci] *= 0.18f;
                    float emit_r = 0.14f * clampf(sun_up * 2.0f, 0.04f, 1.0f);
                    irr[ci * 3 + 0] += 0.30f * sun_col.x * emit_r;
                    irr[ci * 3 + 1] += 0.31f * sun_col.y * emit_r;
                    irr[ci * 3 + 2] += 0.33f * sun_col.z * emit_r;
                }
            }
        }

        // Transmittance-gated 6-neighbor diffusion pass (walls, rocks, bridge decks & cliffs stop bleed!)
        const int offs[6][3] = {{-1,0,0},{1,0,0},{0,-1,0},{0,1,0},{0,0,-1},{0,0,1}};
        for (int s = 0; s < SLICES; ++s) {
            for (int z = 0; z < grid_n; ++z) {
                for (int x = 0; x < grid_n; ++x) {
                    int ci = (s * grid_n + z) * grid_n + x;
                    int c3 = ci * 3;
                    float tc = trans[ci];
                    float sr = irr[c3 + 0] * 0.38f;
                    float sg = irr[c3 + 1] * 0.38f;
                    float sb = irr[c3 + 2] * 0.38f;
                    for (auto& o : offs) {
                        int nx = std::clamp(x + o[0], 0, grid_n - 1);
                        int nz = std::clamp(z + o[1], 0, grid_n - 1);
                        int ns = std::clamp(s + o[2], 0, SLICES - 1);
                        int ni = (ns * grid_n + nz) * grid_n + nx;
                        float w = 0.112f * std::min(tc, trans[ni]);
                        sr += irr[ni * 3 + 0] * w;
                        sg += irr[ni * 3 + 1] * w;
                        sb += irr[ni * 3 + 2] * w;
                    }
                    tmp[c3 + 0] = std::max(0.0f, sr);
                    tmp[c3 + 1] = std::max(0.0f, sg);
                    tmp[c3 + 2] = std::max(0.0f, sb);
                }
            }
        }
        irr.swap(tmp);
    };

    if (solve_q0) solve_grid(sp0, 24, irr_q0, bounce_q0, trans_q0);
    if (solve_q1) solve_grid(sp1, 16, irr_q1, bounce_q1, trans_q1);
}

void Cascaded3DLightMap::evaluate_block(int cascade_k, const CascadeSpec& sp, int x0, int x1, int z0, int z1,
                                        Vec3 sun_dir, Vec3 sun_col, const HeightClipmap* hclip,
                                        const HeightClipmap::Snapshot* hsnap,
                                        const std::vector<LocalLightInject>& lights,
                                        const std::vector<TreeInstance>& near_trees,
                                        const std::vector<RockInstance>& near_rocks,
                                        const std::vector<CampInstance>& near_camps,
                                        const float* irr_q0_ptr, const float* irr_q1_ptr,
                                        uint8_t* dst_buf, int dst_stride, int dst_ox, int dst_oz) {
    const int bw = x1 - x0, bh = z1 - z0;
    if (bw <= 0 || bh <= 0) return;
    auto sample_h = [&](float wx, float wz) -> float {
        return hsnap ? hsnap->sample(wx, wz) : hclip->sample_cached(wx, wz);
    };

    const float m_per_px = sp.span / static_cast<float>(Q_SZ);
    const float inv_m = 1.0f / m_per_px;
    const float inv_sun_y = -1.0f / std::max(0.10f, sun_dir.y);
    const float sh_x = sun_dir.x * inv_sun_y, sh_z = sun_dir.z * inv_sun_y;
    const float sh_reach_xy = std::hypot(sh_x, sh_z);

    // Column terrain height cache (1 evaluation across all 4 slices + O(1) HeightClipmap reads!)
    std::vector<float> col_h(static_cast<size_t>(bw) * bh);
    std::vector<float> col_h1(static_cast<size_t>(bw) * bh);
    std::vector<float> col_h2(static_cast<size_t>(bw) * bh);
    for (int dz = 0; dz < bh; ++dz) {
        float wz = sp.min_z + (static_cast<float>(z0 + dz) + 0.5f) * m_per_px;
        for (int dx = 0; dx < bw; ++dx) {
            float wx = sp.min_x + (static_cast<float>(x0 + dx) + 0.5f) * m_per_px;
            size_t ci = static_cast<size_t>(dz) * bw + dx;
            col_h[ci]  = sample_h(wx, wz);
            col_h1[ci] = sample_h(wx + sun_dir.x * 3.2f, wz + sun_dir.z * 3.2f);
            col_h2[ci] = sample_h(wx + sun_dir.x * 8.5f, wz + sun_dir.z * 8.5f);
        }
    }

    const size_t n_vox = static_cast<size_t>(SLICES) * bh * bw;
    std::vector<float> sun_buf(n_vox, 1.0f);
    std::vector<float> ao_buf(n_vox, 1.0f);

    // Pass A: Terrain self-shadow penumbra
    for (int s = 0; s < SLICES; ++s) {
        float h_off = kSliceH[s];
        for (int dz = 0; dz < bh; ++dz) {
            for (int dx = 0; dx < bw; ++dx) {
                size_t ci = static_cast<size_t>(dz) * bw + dx;
                float texel_y = col_h[ci] + h_off;
                float sd1 = col_h1[ci] - (texel_y + sun_dir.y * 3.2f);
                float sd2 = col_h2[ci] - (texel_y + sun_dir.y * 8.5f);
                float sv = 1.0f;
                if (sd1 > -0.45f) sv *= (1.0f - 0.72f * smoothstepf((sd1 + 0.45f) / 0.95f));
                if (sd2 > -0.75f) sv *= (1.0f - 0.58f * smoothstepf((sd2 + 0.75f) / 1.50f));
                sun_buf[static_cast<size_t>(s) * bh * bw + ci] = sv;
            }
        }
    }

    // Pass B: Inverted Tree-AABB Projection (100x-400x faster than looping 600 trees per texel!)
    const float blk_min_x = sp.min_x + static_cast<float>(x0) * m_per_px;
    const float blk_max_x = sp.min_x + static_cast<float>(x1) * m_per_px;
    const float blk_min_z = sp.min_z + static_cast<float>(z0) * m_per_px;
    const float blk_max_z = sp.min_z + static_cast<float>(z1) * m_per_px;

    for (const TreeInstance& tr : near_trees) {
        float occ_r = std::max(tr.crown_r * 1.40f, m_per_px * 2.55f);
        float crad = tr.crown_r * 1.12f;
        float trunk_r = std::max(tr.r * 1.55f, m_per_px * 0.92f);
        float max_reach = tr.h * sh_reach_xy + std::max(crad, trunk_r) + 1.0f;

        float bx0 = std::min(tr.x - occ_r, tr.x + std::min(0.0f, sh_x * tr.h) - crad) - 0.5f;
        float bx1 = std::max(tr.x + occ_r, tr.x + std::max(0.0f, sh_x * tr.h) + crad) + 0.5f;
        float bz0 = std::min(tr.z - occ_r, tr.z + std::min(0.0f, sh_z * tr.h) - crad) - 0.5f;
        float bz1 = std::max(tr.z + occ_r, tr.z + std::max(0.0f, sh_z * tr.h) + crad) + 0.5f;
        (void)max_reach;
        if (bx1 < blk_min_x || bx0 > blk_max_x || bz1 < blk_min_z || bz0 > blk_max_z) continue;

        int lx0 = std::max(x0, static_cast<int>(std::floor((bx0 - sp.min_x) * inv_m)));
        int lx1 = std::min(x1 - 1, static_cast<int>(std::floor((bx1 - sp.min_x) * inv_m)));
        int lz0 = std::max(z0, static_cast<int>(std::floor((bz0 - sp.min_z) * inv_m)));
        int lz1 = std::min(z1 - 1, static_cast<int>(std::floor((bz1 - sp.min_z) * inv_m)));
        if (lx0 > lx1 || lz0 > lz1) continue;

        float occ_r2 = occ_r * occ_r;
        float trunk_r2 = trunk_r * trunk_r;
        float trunk_occ_r = std::max(tr.r * 5.2f, m_per_px * 1.85f);
        float sh_len2 = sh_x * sh_x + sh_z * sh_z + 1e-4f;

        for (int lz = lz0; lz <= lz1; ++lz) {
            float wz = sp.min_z + (static_cast<float>(lz) + 0.5f) * m_per_px;
            int dz = lz - z0;
            for (int lx = lx0; lx <= lx1; ++lx) {
                float wx = sp.min_x + (static_cast<float>(lx) + 0.5f) * m_per_px;
                int dx = lx - x0;
                size_t ci = static_cast<size_t>(dz) * bw + dx;
                float h0 = col_h[ci];
                float dx_b = wx - tr.x, dz_b = wz - tr.z;
                float d2_b = dx_b * dx_b + dz_b * dz_b;
                float d_b = (d2_b < occ_r2) ? std::sqrt(d2_b) : occ_r;

                for (int s = 0; s < SLICES; ++s) {
                    float texel_y = h0 + kSliceH[s];
                    if (tr.y + tr.h < texel_y + 0.25f) break; // Slices are ascending: higher slices also above tree!
                    size_t vi = static_cast<size_t>(s) * bh * bw + ci;

                    if (d2_b < occ_r2 && texel_y < tr.y + tr.h * 0.90f) {
                        float crown_occ = clampf(1.0f - d_b / occ_r, 0.0f, 1.0f);
                        float h_fade = clampf((tr.y + tr.h * 0.90f - texel_y) / std::max(2.0f, tr.h * 0.45f), 0.15f, 1.0f);
                        float occ_mul = 1.0f - 0.68f * (crown_occ * crown_occ * (3.0f - 2.0f * crown_occ)) * h_fade;
                        if (d_b < trunk_occ_r && texel_y < tr.y + 3.4f) {
                            float rt = clampf(1.0f - d_b / trunk_occ_r, 0.0f, 1.0f);
                            occ_mul *= (1.0f - 0.78f * (rt * rt * (3.0f - 2.0f * rt)));
                        }
                        ao_buf[vi] *= occ_mul;
                    }

                    float seg_h = std::max(0.1f, tr.y + tr.h * 0.98f - texel_y);
                    float frac_h = clampf(seg_h / std::max(1.0f, tr.h), 0.0f, 1.0f);
                    float tip_x = tr.x + tr.lean * tr.h * frac_h + sh_x * seg_h;
                    float tip_z = tr.z + sh_z * seg_h;
                    float seg_d2 = dist_point_seg_sq(wx, wz, tr.x, tr.z, tip_x, tip_z);
                    if (seg_d2 < trunk_r2) {
                        float fall = 1.0f - seg_d2 / trunk_r2;
                        float ratio = (tr.r * 1.55f) / trunk_r;
                        float ts = (ratio < 1.0f) ? (ratio * std::sqrt(ratio)) : 1.0f;
                        sun_buf[vi] *= (1.0f - 0.92f * ts * std::sqrt(fall));
                    }

                    // Crisp Single-Cone Triangular Pine Shadow Envelope (zero pinched two-lobe blobs!)
                    float h_bot = std::max(0.1f, tr.y + tr.h * 0.26f - texel_y);
                    float h_top = std::max(h_bot + 0.15f, tr.y + tr.h * 1.00f - texel_y);
                    float t_proj = clampf(((wx - tr.x) * sh_x + (wz - tr.z) * sh_z) / sh_len2, h_bot, h_top);
                    float cone_frac = clampf((t_proj - h_bot) / std::max(0.2f, tr.h * 0.74f), 0.0f, 1.0f);
                    float cone_r = std::max(m_per_px * 0.65f, crad * (1.0f - cone_frac * 0.92f));
                    float cx_cone = tr.x + tr.lean * tr.h * (0.26f + 0.74f * cone_frac) + sh_x * t_proj;
                    float cz_cone = tr.z + sh_z * t_proj;
                    float dc2 = (wx - cx_cone) * (wx - cx_cone) + (wz - cz_cone) * (wz - cz_cone);
                    if (dc2 < cone_r * cone_r) {
                        float cf = 1.0f - std::sqrt(dc2) / cone_r;
                        sun_buf[vi] *= (1.0f - 0.84f * smoothstepf(cf));
                    }
                }
            }
        }
    }

    // Pass B2: Voronoi Rock & Timber Shelter Contact AO + Directional Sun Shadows onto Snow!
    for (const RockInstance& rk : near_rocks) {
        float occ_r = std::max(rk.rad * 1.95f, m_per_px * 1.15f);
        float sh_r  = std::max(rk.rad * 1.05f, m_per_px * 0.85f);
        float max_h = rk.rad * 1.1f;
        float bx0 = std::min(rk.x - occ_r, rk.x + std::min(0.0f, sh_x * max_h) - sh_r) - 0.3f;
        float bx1 = std::max(rk.x + occ_r, rk.x + std::max(0.0f, sh_x * max_h) + sh_r) + 0.3f;
        float bz0 = std::min(rk.z - occ_r, rk.z + std::min(0.0f, sh_z * max_h) - sh_r) - 0.3f;
        float bz1 = std::max(rk.z + occ_r, rk.z + std::max(0.0f, sh_z * max_h) + sh_r) + 0.3f;
        if (bx1 < blk_min_x || bx0 > blk_max_x || bz1 < blk_min_z || bz0 > blk_max_z) continue;

        int lx0 = std::max(x0, static_cast<int>(std::floor((bx0 - sp.min_x) * inv_m)));
        int lx1 = std::min(x1 - 1, static_cast<int>(std::floor((bx1 - sp.min_x) * inv_m)));
        int lz0 = std::max(z0, static_cast<int>(std::floor((bz0 - sp.min_z) * inv_m)));
        int lz1 = std::min(z1 - 1, static_cast<int>(std::floor((bz1 - sp.min_z) * inv_m)));
        if (lx0 > lx1 || lz0 > lz1) continue;

        float occ_r2 = occ_r * occ_r, sh_r2 = sh_r * sh_r;
        for (int lz = lz0; lz <= lz1; ++lz) {
            float wz = sp.min_z + (static_cast<float>(lz) + 0.5f) * m_per_px;
            int dz = lz - z0;
            for (int lx = lx0; lx <= lx1; ++lx) {
                float wx = sp.min_x + (static_cast<float>(lx) + 0.5f) * m_per_px;
                int dx = lx - x0;
                size_t ci = static_cast<size_t>(dz) * bw + dx;
                float texel_y = col_h[ci];
                if (rk.y + max_h < texel_y - 0.1f) continue;

                float d2_b = (wx - rk.x) * (wx - rk.x) + (wz - rk.z) * (wz - rk.z);
                if (d2_b < occ_r2) {
                    float fall = 1.0f - std::sqrt(d2_b) / occ_r;
                    ao_buf[ci] *= (1.0f - 0.72f * fall * fall);
                }
                float tip_x = rk.x + sh_x * max_h, tip_z = rk.z + sh_z * max_h;
                float sd2 = dist_point_seg_sq(wx, wz, rk.x, rk.z, tip_x, tip_z);
                if (sd2 < sh_r2) {
                    float fall = 1.0f - sd2 / sh_r2;
                    sun_buf[ci] *= (1.0f - 0.85f * std::sqrt(fall));
                }
            }
        }
    }

    for (const CampInstance& cp : near_camps) {
        float occ_r = 2.6f;
        if (cp.x + occ_r < blk_min_x || cp.x - occ_r > blk_max_x || cp.z + occ_r < blk_min_z || cp.z - occ_r > blk_max_z) continue;
        int lx0 = std::max(x0, static_cast<int>(std::floor((cp.x - occ_r - sp.min_x) * inv_m)));
        int lx1 = std::min(x1 - 1, static_cast<int>(std::floor((cp.x + occ_r - sp.min_x) * inv_m)));
        int lz0 = std::max(z0, static_cast<int>(std::floor((cp.z - occ_r - sp.min_z) * inv_m)));
        int lz1 = std::min(z1 - 1, static_cast<int>(std::floor((cp.z + occ_r - sp.min_z) * inv_m)));
        auto stamp_disk = [&](float ox, float oz, float rad, float strength) {
            float r2 = rad * rad;
            for (int lz = lz0; lz <= lz1; ++lz) {
                float wz = sp.min_z + (static_cast<float>(lz) + 0.5f) * m_per_px;
                int dz = lz - z0;
                for (int lx = lx0; lx <= lx1; ++lx) {
                    float wx = sp.min_x + (static_cast<float>(lx) + 0.5f) * m_per_px;
                    float d2 = (wx - ox) * (wx - ox) + (wz - oz) * (wz - oz);
                    if (d2 < r2) {
                        float fall = 1.0f - std::sqrt(d2) / rad;
                        size_t ci = static_cast<size_t>(dz) * bw + (lx - x0);
                        ao_buf[ci] *= (1.0f - strength * fall * fall);
                    }
                }
            }
        };
        stamp_disk(cp.x, cp.z, 2.2f, 0.46f);               // Fire stone ring
        stamp_disk(cp.x - 1.15f, cp.z - 0.60f, 1.05f, 0.40f); // Split-plank bench
        stamp_disk(cp.x - 1.19f, cp.z + 0.91f, 0.72f, 0.42f); // Firewood stack
        stamp_disk(cp.x - 0.68f, cp.z + 0.56f, 0.48f, 0.36f); // Lantern post base
    }

    // Ground contacts in the existing visibility channel. Bound the work to the
    // updated rectangle, and skip distant levels where a texel exceeds the falloff.
    if (m_per_px <= 1.0f) {
        auto contact = [&](float cx, float cz, float hx, float hz, float fade,
                           float strength, float ca = 1.0f, float sa = 0.0f) {
            float rx = hx * std::abs(ca) + hz * std::abs(sa) + fade;
            float rz = hx * std::abs(sa) + hz * std::abs(ca) + fade;
            if (cx + rx < blk_min_x || cx - rx > blk_max_x ||
                cz + rz < blk_min_z || cz - rz > blk_max_z) return;
            int left = std::max(x0, static_cast<int>(std::floor((cx - rx - sp.min_x) * inv_m)));
            int right = std::min(x1, static_cast<int>(std::ceil((cx + rx - sp.min_x) * inv_m)));
            int front = std::max(z0, static_cast<int>(std::floor((cz - rz - sp.min_z) * inv_m)));
            int back = std::min(z1, static_cast<int>(std::ceil((cz + rz - sp.min_z) * inv_m)));
            float invFade2 = 1.0f / (fade * fade);
            for (int z = front; z < back; ++z) {
                float dz = sp.min_z + (z + 0.5f) * m_per_px - cz;
                for (int x = left; x < right; ++x) {
                    float dx = sp.min_x + (x + 0.5f) * m_per_px - cx;
                    float u = std::max(0.0f, std::abs(dx * ca + dz * sa) - hx);
                    float v = std::max(0.0f, std::abs(dz * ca - dx * sa) - hz);
                    float w = std::max(0.0f, 1.0f - (u * u + v * v) * invFade2);
                    size_t ci = static_cast<size_t>(z - z0) * bw + (x - x0);
                    float occlusion = strength * w * w;
                    ao_buf[ci] *= 1.0f - occlusion;
                    ao_buf[ci + static_cast<size_t>(bw) * bh] *= 1.0f - 0.46f * occlusion;
                }
            }
        };
        constexpr float cx = HeightClipmap::CABIN_X, cz = HeightClipmap::CABIN_Z;
        constexpr float scale = HeightClipmap::LANDMARK_SCALE;
        contact(cx, cz, 3.03f * scale, 2.53f * scale, 1.05f * scale, 0.40f);
        contact(cx, cz - 3.00f * scale, 2.92f * scale, 0.50f * scale, 0.68f * scale, 0.26f);
        contact(cx - 0.10f * scale, cz - 3.80f * scale, 0.90f * scale, 0.32f * scale, 0.52f * scale, 0.41f);
        const float yaw = HeightClipmap::bridge_yaw();
        const float ca = std::cos(yaw), sa = std::sin(yaw);
        for (float end : {-9.25f, 9.25f}) {
            contact(HeightClipmap::BRIDGE_X - sa * end, HeightClipmap::bridge_center_z() + ca * end,
                    1.42f, 0.45f, 0.82f, 0.58f, ca, sa);
        }
        for (const auto& lot : village::lots) {
            float lca = (lot.turn & 1) ? 0.0f : 1.0f;
            float lsa = (lot.turn & 1) ? 1.0f : 0.0f;
            contact(lot.x, lot.z, lot.w, lot.d, 1.45f, 0.42f, lca, lsa);
        }
    }

    // Pass B3: Taiga Fire Lookout Watchtower Roof Occlusion & Long Diagonal Shadow
    {
        constexpr float tx = HeightClipmap::TOWER_X, tz = HeightClipmap::TOWER_Z, tby = HeightClipmap::TOWER_BASE_Y;
        constexpr float tower_h = 17.4f * HeightClipmap::LANDMARK_SCALE, occ_r = 4.2f * HeightClipmap::LANDMARK_SCALE;
        constexpr float radius = 2.8f * HeightClipmap::LANDMARK_SCALE;
        float bx0 = std::min(tx - occ_r, tx + std::min(0.0f, sh_x * tower_h) - radius);
        float bx1 = std::max(tx + occ_r, tx + std::max(0.0f, sh_x * tower_h) + radius);
        float bz0 = std::min(tz - occ_r, tz + std::min(0.0f, sh_z * tower_h) - radius);
        float bz1 = std::max(tz + occ_r, tz + std::max(0.0f, sh_z * tower_h) + radius);
        if (bx1 >= blk_min_x && bx0 <= blk_max_x && bz1 >= blk_min_z && bz0 <= blk_max_z) {
            int lx0 = std::max(x0, static_cast<int>(std::floor((bx0 - sp.min_x) * inv_m)));
            int lx1 = std::min(x1 - 1, static_cast<int>(std::floor((bx1 - sp.min_x) * inv_m)));
            int lz0 = std::max(z0, static_cast<int>(std::floor((bz0 - sp.min_z) * inv_m)));
            int lz1 = std::min(z1 - 1, static_cast<int>(std::floor((bz1 - sp.min_z) * inv_m)));
            for (int lz = lz0; lz <= lz1; ++lz) {
                float wz = sp.min_z + (static_cast<float>(lz) + 0.5f) * m_per_px;
                int dz = lz - z0;
                for (int lx = lx0; lx <= lx1; ++lx) {
                    float wx = sp.min_x + (static_cast<float>(lx) + 0.5f) * m_per_px;
                    size_t ci = static_cast<size_t>(dz) * bw + (lx - x0);
                    float d2_b = (wx - tx) * (wx - tx) + (wz - tz) * (wz - tz);
                    float h0 = col_h[ci];
                    for (int s = 0; s < SLICES; ++s) {
                        size_t vi = static_cast<size_t>(s) * bh * bw + ci;
                        float texel_y = h0 + kSliceH[s];
                        if (d2_b < occ_r * occ_r) {
                            float fall = 1.0f - std::sqrt(d2_b) / occ_r;
                            ao_buf[vi] *= (1.0f - (s == 3 ? 0.55f : 0.42f) * fall * fall);
                        }
                        float seg_h = std::max(0.1f, tby + tower_h - texel_y);
                        float tip_x = tx + sh_x * seg_h, tip_z = tz + sh_z * seg_h;
                        float sd2 = dist_point_seg_sq(wx, wz, tx, tz, tip_x, tip_z);
                        if (sd2 < radius * radius) {
                            sun_buf[vi] *= (1.0f - 0.58f * (1.0f - sd2 / (radius * radius)));
                        }
                    }
                }
            }
        }
    }

    // Pass C: Pack GI + Canopy AO into vol_bytes_
    auto sample_irr_bilinear = [&](const float* grid, int N, int s, float fu, float fv, float& or_, float& og, float& ob) {
        float x = clampf(fu, 0.0f, static_cast<float>(N - 1) - 0.001f);
        float z = clampf(fv, 0.0f, static_cast<float>(N - 1) - 0.001f);
        int x0b = static_cast<int>(x), z0b = static_cast<int>(z);
        int x1b = std::min(N - 1, x0b + 1), z1b = std::min(N - 1, z0b + 1);
        float fx = x - static_cast<float>(x0b), fz = z - static_cast<float>(z0b);
        int base = s * N * N;
        const float* p00 = &grid[(base + z0b * N + x0b) * 3];
        const float* p10 = &grid[(base + z0b * N + x1b) * 3];
        const float* p01 = &grid[(base + z1b * N + x0b) * 3];
        const float* p11 = &grid[(base + z1b * N + x1b) * 3];
        float w00 = (1.0f - fx) * (1.0f - fz), w10 = fx * (1.0f - fz);
        float w01 = (1.0f - fx) * fz,          w11 = fx * fz;
        or_ = p00[0] * w00 + p10[0] * w10 + p01[0] * w01 + p11[0] * w11;
        og  = p00[1] * w00 + p10[1] * w10 + p01[1] * w01 + p11[1] * w11;
        ob  = p00[2] * w00 + p10[2] * w10 + p01[2] * w01 + p11[2] * w11;
    };

    for (int s = 0; s < SLICES; ++s) {
        float h_off = kSliceH[s];
        for (int dz = 0; dz < bh; ++dz) {
            int lz = z0 + dz;
            int iy = dst_oz + lz;
            float wz = sp.min_z + (static_cast<float>(lz) + 0.5f) * m_per_px;
            for (int dx = 0; dx < bw; ++dx) {
                int lx = x0 + dx;
                int ix = dst_ox + lx;
                size_t ci = static_cast<size_t>(dz) * bw + dx;
                size_t vi = static_cast<size_t>(s) * bh * bw + ci;
                float canopy_ao = clampf(ao_buf[vi], 0.0f, 1.0f);
                float sun_vis = clampf(sun_buf[vi], 0.0f, 1.0f);

                float ir = 0.0f, ig = 0.0f, ib = 0.0f;
                if (cascade_k == 0 && irr_q0_ptr) {
                    sample_irr_bilinear(irr_q0_ptr, 24, s, (static_cast<float>(lx) + 0.5f) * 0.1875f - 0.5f,
                                        (static_cast<float>(lz) + 0.5f) * 0.1875f - 0.5f, ir, ig, ib);
                } else if (cascade_k == 1 && irr_q1_ptr) {
                    sample_irr_bilinear(irr_q1_ptr, 16, s, (static_cast<float>(lx) + 0.5f) * 0.125f - 0.5f,
                                        (static_cast<float>(lz) + 0.5f) * 0.125f - 0.5f, ir, ig, ib);
                } else {
                    float wx = sp.min_x + (static_cast<float>(lx) + 0.5f) * m_per_px;
                    float texel_y = col_h[ci] + h_off;
                    // Match Q0/Q1 steady baseline cleanly across far cascades
                    ir = (s == 0 ? 0.145f : 0.068f) * clampf(sun_col.x * 0.20f, 0.03f, 0.35f);
                    ig = (s == 0 ? 0.165f : 0.088f) * clampf(sun_col.y * 0.20f, 0.03f, 0.35f);
                    ib = (s == 0 ? 0.238f : 0.106f) * clampf(sun_col.z * 0.20f, 0.03f, 0.35f);
                    for (const auto& l : lights) {
                        float d2 = (wx - l.wx) * (wx - l.wx) + (texel_y - l.wy) * (texel_y - l.wy) + (wz - l.wz) * (wz - l.wz);
                        float r2 = l.radius * l.radius;
                        if (d2 < r2) {
                            float w = 1.0f - d2 / r2; w *= w * 0.7f;
                            ir += l.r * w; ig += l.g * w; ib += l.b * w;
                        }
                    }
                }
                // Channel Isolation: R,G = smooth 2-bounce irradiance; B = pure 8-bit canopy_ao; A = pure 8-bit sun_vis!
                float bounce_scale = 0.46f + 0.54f * sun_vis;
                float out_r = clampf((ir * bounce_scale + 0.06f) * canopy_ao, 0.0f, 1.0f);
                float out_g = clampf((ig * bounce_scale + 0.07f + ib * 0.22f) * canopy_ao, 0.0f, 1.0f);
                uint8_t* dst = &dst_buf[((s * dst_stride + iy) * dst_stride + ix) * 4];
                dst[0] = static_cast<uint8_t>(out_r * 255.0f);
                dst[1] = static_cast<uint8_t>(out_g * 255.0f);
                dst[2] = static_cast<uint8_t>(canopy_ao * 255.0f);
                dst[3] = static_cast<uint8_t>(sun_vis * 255.0f);
            }
        }
    }
}

void Cascaded3DLightMap::update(Vec3 cam_world_pos, Vec2 cam_fwd_xz, Vec3 sun_dir, Vec3 sun_col,
                                 const HeightClipmap& hclip, const CellStreamer& streamer,
                                 const std::vector<LocalLightInject>& local_lights, bool force_all,
                                 int32_t biome_row, float dt_sec, WorkerPool* workers) {
    static constexpr float kBlendDur[4] = {0.22f, 0.45f, 0.65f, 0.85f};
    for (int k = 0; k < 4; ++k) {
        if (blend_t_[k] < 1.0f) {
            blend_t_[k] = std::min(1.0f, blend_t_[k] + std::max(0.004f, dt_sec) / kBlendDur[k]);
        }
    }

    // Drain completed async worker job and upload finished cascades on main GL thread
    if (worker_done_.load(std::memory_order_acquire)) {
        if (job_.solve_q0) irr_rgb_ = job_.irr_q0;
        if (job_.solve_q1) irr_rgb_q1_ = job_.irr_q1;
        glBindTexture(GL_TEXTURE_2D_ARRAY, tex_array_);
        for (int k = 0; k < 4; ++k) {
            if ((job_.cascade_mask & (1u << k)) == 0) continue;
            int next_slot = 1 - cur_slot_[k];
            int ox = job_.specs[k].qx * Q_SZ, oz = job_.specs[k].qz * Q_SZ;
            if (k == 0) {
                for (int s = 0; s < SLICES; ++s) {
                    for (int y = 0; y < Q_SZ; ++y) {
                        const uint8_t* src_row = &stage_bytes_[0][((s * Q_SZ + y) * Q_SZ) * 4];
                        uint8_t* dst_row = &vol_bytes_[((s * CLIP_SZ + oz + y) * CLIP_SZ + ox) * 4];
                        std::copy_n(src_row, Q_SZ * 4, dst_row);
                    }
                }
            }
            for (int s = 0; s < SLICES; ++s) {
                const uint8_t* src_ptr = &stage_bytes_[k][static_cast<size_t>(s) * Q_SZ * Q_SZ * 4u];
                glTexSubImage3D(GL_TEXTURE_2D_ARRAY, 0, ox, oz, next_slot * SLICES + s, Q_SZ, Q_SZ, 1,
                                GL_RGBA, GL_UNSIGNED_BYTE, src_ptr);
            }
            slot_specs_[k][next_slot] = job_.specs[k];
            specs_[k] = job_.specs[k];
            cur_slot_[k] = next_slot;
            blend_t_[k] = 0.0f;
        }
        glBindTexture(GL_TEXTURE_2D_ARRAY, 0);
        worker_done_.store(false, std::memory_order_relaxed);
        worker_busy_.store(false, std::memory_order_release);
    }

    auto gather_occluders_into = [&](const CascadeSpec& sp,
                                     std::vector<TreeInstance>& out_trees,
                                     std::vector<RockInstance>& out_rocks,
                                     std::vector<CampInstance>& out_camps) {
        out_trees.clear();
        out_rocks.clear();
        out_camps.clear();
        float sun_reach = (sp.span < 130.0f) ? 44.0f : 32.0f;
        float sun_ext_x = std::max(0.0f, sun_dir.x) * sun_reach;
        float sun_neg_x = std::min(0.0f, sun_dir.x) * sun_reach;
        float sun_ext_z = std::max(0.0f, sun_dir.z) * sun_reach;
        float sun_neg_z = std::min(0.0f, sun_dir.z) * sun_reach;
        int cminx = static_cast<int>(std::floor((sp.min_x + sun_neg_x) / CellStreamer::CELL_SIZE)) - 1;
        int cmaxx = static_cast<int>(std::floor((sp.min_x + sp.span + sun_ext_x) / CellStreamer::CELL_SIZE)) + 1;
        int cminz = static_cast<int>(std::floor((sp.min_z + sun_neg_z) / CellStreamer::CELL_SIZE)) - 1;
        int cmaxz = static_cast<int>(std::floor((sp.min_z + sp.span + sun_ext_z) / CellStreamer::CELL_SIZE)) + 1;
        for (int cz = cminz; cz <= cmaxz; ++cz) {
            for (int cx = cminx; cx <= cmaxx; ++cx) {
                if (const SpatialCell* c = streamer.find_cell(cx, cz)) {
                    out_trees.insert(out_trees.end(), c->trees.begin(), c->trees.end());
                    out_rocks.insert(out_rocks.end(), c->rocks.begin(), c->rocks.end());
                    out_camps.insert(out_camps.end(), c->camps.begin(), c->camps.end());
                }
            }
        }
    };

    if (force_all) {
        while (worker_running_.load(std::memory_order_acquire)) {
            std::this_thread::yield();
        }
        worker_done_.store(false, std::memory_order_relaxed);
        worker_busy_.store(false, std::memory_order_relaxed);
        last_sun_ = sun_dir;
        for (int k = 0; k < 4; ++k) {
            float m_per_px = pending_specs_[k].span / static_cast<float>(Q_SZ);
            float fx = cam_world_pos.x + cam_fwd_xz.x * pending_specs_[k].fwd;
            float fz = cam_world_pos.z + cam_fwd_xz.y * pending_specs_[k].fwd;
            pending_specs_[k].min_x = (std::floor(fx / m_per_px) - (Q_SZ >> 1)) * m_per_px;
            pending_specs_[k].min_z = (std::floor(fz / m_per_px) - (Q_SZ >> 1)) * m_per_px;
            pending_specs_[k].inv_span = 1.0f / pending_specs_[k].span;
            specs_[k] = pending_specs_[k];
            slot_specs_[k][0] = specs_[k];
            slot_specs_[k][1] = specs_[k];
            cur_slot_[k] = 0;
            blend_t_[k] = 1.0f;
            row_cursor_[k] = Q_SZ;
        }
        solve_2bounce_grid(specs_[0], specs_[1], true, true, sun_dir, sun_col, biome_row,
                           &hclip, nullptr, &streamer, nullptr, nullptr, local_lights,
                           irr_rgb_, bounce_tmp_, trans_q0_, irr_rgb_q1_, bounce_tmp_q1_, trans_q1_);
        std::vector<TreeInstance> occ_t;
        std::vector<RockInstance> occ_r;
        std::vector<CampInstance> occ_c;
        for (int k = 0; k < 4; ++k) {
            gather_occluders_into(specs_[k], occ_t, occ_r, occ_c);
            evaluate_block(k, specs_[k], 0, Q_SZ, 0, Q_SZ, sun_dir, sun_col, &hclip, nullptr, local_lights,
                           occ_t, occ_r, occ_c, irr_rgb_.data(), irr_rgb_q1_.data(),
                           vol_bytes_.data(), CLIP_SZ, specs_[k].qx * Q_SZ, specs_[k].qz * Q_SZ);
        }
        pending_any_ = false;
        glBindTexture(GL_TEXTURE_2D_ARRAY, tex_array_);
        for (int s = 0; s < SLICES; ++s) {
            const uint8_t* slice_ptr = &vol_bytes_[static_cast<size_t>(s) * CLIP_SZ * CLIP_SZ * 4u];
            upload_rgba8_slice_rect(tex_array_, s, CLIP_SZ, 0, 0, CLIP_SZ, CLIP_SZ, slice_ptr);
            upload_rgba8_slice_rect(tex_array_, SLICES + s, CLIP_SZ, 0, 0, CLIP_SZ, CLIP_SZ, slice_ptr);
        }
        glBindTexture(GL_TEXTURE_2D_ARRAY, 0);
        return;
    }

    // Track sun ticks (0.025) cleanly; GPU double-buffer handles smooth blending across updates!
    bool sun_changed = std::abs(sun_dir.x - last_sun_.x) + std::abs(sun_dir.y - last_sun_.y) + std::abs(sun_dir.z - last_sun_.z) > 0.025f;

    // Async WorkerPool path: zero main-thread stalls for 2-bounce GI & cascade ray-marching
    if (workers) {
        if (worker_busy_.load(std::memory_order_acquire)) return;

        uint8_t dirty_mask = 0;
        for (int k = 0; k < 4; ++k) {
            if (blend_t_[k] < 0.999f) continue;
            float m_per_px = specs_[k].span / static_cast<float>(Q_SZ);
            float fx = cam_world_pos.x + cam_fwd_xz.x * specs_[k].fwd;
            float fz = cam_world_pos.z + cam_fwd_xz.y * specs_[k].fwd;
            float cur_cx = specs_[k].min_x + specs_[k].span * 0.5f;
            float cur_cz = specs_[k].min_z + specs_[k].span * 0.5f;
            float deadband = std::max(1.5f, specs_[k].span * 0.055f);
            if (sun_changed || std::abs(fx - cur_cx) >= deadband || std::abs(fz - cur_cz) >= deadband) {
                job_.specs[k] = specs_[k];
                job_.specs[k].min_x = (std::floor(fx / m_per_px) - (Q_SZ >> 1)) * m_per_px;
                job_.specs[k].min_z = (std::floor(fz / m_per_px) - (Q_SZ >> 1)) * m_per_px;
                job_.specs[k].inv_span = 1.0f / job_.specs[k].span;
                dirty_mask |= static_cast<uint8_t>(1u << k);
            } else {
                job_.specs[k] = specs_[k];
            }
        }
        if (dirty_mask == 0) return;

        if (sun_changed) last_sun_ = sun_dir;
        job_.cascade_mask = dirty_mask;
        job_.solve_q0 = (dirty_mask & 1u) != 0;
        job_.solve_q1 = (dirty_mask & 2u) != 0;
        job_.sun_dir = sun_dir;
        job_.sun_col = sun_col;
        job_.biome_row = biome_row;
        job_.lights = local_lights;
        hclip.take_snapshot(job_.hsnap);
        for (int k = 0; k < 4; ++k) {
            if (dirty_mask & (1u << k)) {
                gather_occluders_into(job_.specs[k], job_.trees[k], job_.rocks[k], job_.camps[k]);
            }
        }
        job_.grid_trees.clear();
        job_.grid_rocks.clear();
        if (job_.solve_q0 || job_.solve_q1) {
            const CascadeSpec& gsp = job_.solve_q1 ? job_.specs[1] : job_.specs[0];
            int cminx = static_cast<int>(std::floor(gsp.min_x / CellStreamer::CELL_SIZE)) - 1;
            int cmaxx = static_cast<int>(std::floor((gsp.min_x + gsp.span) / CellStreamer::CELL_SIZE)) + 1;
            int cminz = static_cast<int>(std::floor(gsp.min_z / CellStreamer::CELL_SIZE)) - 1;
            int cmaxz = static_cast<int>(std::floor((gsp.min_z + gsp.span) / CellStreamer::CELL_SIZE)) + 1;
            for (int cz = cminz; cz <= cmaxz; ++cz) {
                for (int cx = cminx; cx <= cmaxx; ++cx) {
                    if (const SpatialCell* c = streamer.find_cell(cx, cz)) {
                        job_.grid_trees.insert(job_.grid_trees.end(), c->trees.begin(), c->trees.end());
                        job_.grid_rocks.insert(job_.grid_rocks.end(), c->rocks.begin(), c->rocks.end());
                    }
                }
            }
        }
        worker_done_.store(false, std::memory_order_relaxed);
        worker_running_.store(true, std::memory_order_release);
        worker_busy_.store(true, std::memory_order_release);
        workers->enqueue([this]() {
            if (job_.solve_q0 || job_.solve_q1) {
                solve_2bounce_grid(job_.specs[0], job_.specs[1], job_.solve_q0, job_.solve_q1,
                                   job_.sun_dir, job_.sun_col, job_.biome_row,
                                   nullptr, &job_.hsnap, nullptr, &job_.grid_trees, &job_.grid_rocks,
                                   job_.lights,
                                   job_.irr_q0, job_.bounce_q0, job_.trans_q0,
                                   job_.irr_q1, job_.bounce_q1, job_.trans_q1);
            }
            for (int k = 0; k < 4; ++k) {
                if ((job_.cascade_mask & (1u << k)) == 0) continue;
                evaluate_block(k, job_.specs[k], 0, Q_SZ, 0, Q_SZ, job_.sun_dir, job_.sun_col,
                               nullptr, &job_.hsnap, job_.lights,
                               job_.trees[k], job_.rocks[k], job_.camps[k],
                               job_.irr_q0.data(), job_.irr_q1.data(),
                               stage_bytes_[k].data(), Q_SZ, 0, 0);
            }
            worker_done_.store(true, std::memory_order_release);
            worker_running_.store(false, std::memory_order_release);
        });
        return;
    }

    if (sun_changed) last_sun_ = sun_dir;

    // Synchronous fallback when no WorkerPool is supplied
    bool dirty_q0 = false, dirty_q1 = false;
    for (int k = 0; k < 4; ++k) {
        if (row_cursor_[k] < Q_SZ || blend_t_[k] < 0.999f) continue;
        float m_per_px = specs_[k].span / static_cast<float>(Q_SZ);
        float fx = cam_world_pos.x + cam_fwd_xz.x * specs_[k].fwd;
        float fz = cam_world_pos.z + cam_fwd_xz.y * specs_[k].fwd;
        float cur_cx = specs_[k].min_x + specs_[k].span * 0.5f;
        float cur_cz = specs_[k].min_z + specs_[k].span * 0.5f;
        float deadband = std::max(1.5f, specs_[k].span * 0.055f);
        if (sun_changed || std::abs(fx - cur_cx) >= deadband || std::abs(fz - cur_cz) >= deadband) {
            pending_specs_[k] = specs_[k];
            pending_specs_[k].min_x = (std::floor(fx / m_per_px) - (Q_SZ >> 1)) * m_per_px;
            pending_specs_[k].min_z = (std::floor(fz / m_per_px) - (Q_SZ >> 1)) * m_per_px;
            pending_specs_[k].inv_span = 1.0f / pending_specs_[k].span;
            row_cursor_[k] = 0;
            pending_any_ = true;
            if (k == 0) dirty_q0 = true;
            if (k == 1) dirty_q1 = true;
        }
    }
    if (dirty_q0 && dirty_q1) {
        row_cursor_[1] = -1;
        dirty_q1 = false;
    } else if (!dirty_q0 && row_cursor_[1] < 0) {
        row_cursor_[1] = 0;
        dirty_q1 = true;
    }
    if (dirty_q0 || dirty_q1) {
        solve_2bounce_grid(dirty_q0 ? pending_specs_[0] : specs_[0],
                           dirty_q1 ? pending_specs_[1] : specs_[1],
                           dirty_q0, dirty_q1, sun_dir, sun_col, biome_row,
                           &hclip, nullptr, &streamer, nullptr, nullptr, local_lights,
                           irr_rgb_, bounce_tmp_, trans_q0_, irr_rgb_q1_, bounce_tmp_q1_, trans_q1_);
    }

    if (pending_any_) {
        int picked_k = -1;
        if (row_cursor_[0] >= 0 && row_cursor_[0] < Q_SZ && ((clip_slice_ & 1) == 0)) {
            picked_k = 0;
        } else {
            for (int off = 0; off < 4; ++off) {
                int cand = (clip_slice_ + off) & 3;
                if (row_cursor_[cand] >= 0 && row_cursor_[cand] < Q_SZ) { picked_k = cand; break; }
            }
        }
        clip_slice_ = (clip_slice_ + 1) & 3;
        bool any_left = false;
        if (picked_k >= 0) {
            int k = picked_k;
            int r0 = row_cursor_[k];
            int r1 = std::min(Q_SZ, r0 + 16);
            std::vector<TreeInstance> occ_t;
            std::vector<RockInstance> occ_r;
            std::vector<CampInstance> occ_c;
            gather_occluders_into(pending_specs_[k], occ_t, occ_r, occ_c);
            evaluate_block(k, pending_specs_[k], 0, Q_SZ, r0, r1, sun_dir, sun_col, &hclip, nullptr, local_lights,
                           occ_t, occ_r, occ_c, irr_rgb_.data(), irr_rgb_q1_.data(),
                           stage_bytes_[k].data(), Q_SZ, 0, 0);
            row_cursor_[k] = r1;
            if (row_cursor_[k] >= Q_SZ) {
                int next_slot = 1 - cur_slot_[k];
                int ox = pending_specs_[k].qx * Q_SZ, oz = pending_specs_[k].qz * Q_SZ;
                if (k == 0) {
                    for (int s = 0; s < SLICES; ++s) {
                        for (int y = 0; y < Q_SZ; ++y) {
                            const uint8_t* src_row = &stage_bytes_[0][((s * Q_SZ + y) * Q_SZ) * 4];
                            uint8_t* dst_row = &vol_bytes_[((s * CLIP_SZ + oz + y) * CLIP_SZ + ox) * 4];
                            std::copy_n(src_row, Q_SZ * 4, dst_row);
                        }
                    }
                }
                glBindTexture(GL_TEXTURE_2D_ARRAY, tex_array_);
                for (int s = 0; s < SLICES; ++s) {
                    const uint8_t* src_ptr = &stage_bytes_[k][static_cast<size_t>(s) * Q_SZ * Q_SZ * 4u];
                    glTexSubImage3D(GL_TEXTURE_2D_ARRAY, 0, ox, oz, next_slot * SLICES + s, Q_SZ, Q_SZ, 1,
                                    GL_RGBA, GL_UNSIGNED_BYTE, src_ptr);
                }
                glBindTexture(GL_TEXTURE_2D_ARRAY, 0);
                slot_specs_[k][next_slot] = pending_specs_[k];
                specs_[k] = pending_specs_[k];
                cur_slot_[k] = next_slot;
                blend_t_[k] = 0.0f;
            }
        }
        for (int k = 0; k < 4; ++k) if (row_cursor_[k] < Q_SZ) any_left = true;
        pending_any_ = any_left;
    }
    pending_any_ = (row_cursor_[0] < Q_SZ || row_cursor_[1] < Q_SZ || row_cursor_[2] < Q_SZ || row_cursor_[3] < Q_SZ);
}

void Cascaded3DLightMap::dirty_stamp_world(float wx, float wz, float reach_m, Vec3 sun_dir, Vec3 sun_col,
                                            const HeightClipmap& hclip, const CellStreamer& streamer) {
    const CascadeSpec& sp = specs_[0];
    float m_per_px = sp.span / static_cast<float>(Q_SZ);
    int x0 = std::max(0, static_cast<int>(std::floor((wx - reach_m - sp.min_x) / m_per_px)) & ~3);
    int x1 = std::min(Q_SZ, (static_cast<int>(std::ceil((wx + reach_m - sp.min_x) / m_per_px)) + 4) & ~3);
    int z0 = std::max(0, static_cast<int>(std::floor((wz - reach_m - sp.min_z) / m_per_px)) & ~3);
    int z1 = std::min(Q_SZ, (static_cast<int>(std::ceil((wz + reach_m - sp.min_z) / m_per_px)) + 4) & ~3);
    if (x0 >= x1 || z0 >= z1) return;

    std::vector<TreeInstance> near_t;
    std::vector<RockInstance> near_r;
    std::vector<CampInstance> near_c;
    int cx = static_cast<int>(std::floor(wx / CellStreamer::CELL_SIZE));
    int cz = static_cast<int>(std::floor(wz / CellStreamer::CELL_SIZE));
    for (int dz = -1; dz <= 1; ++dz) {
        for (int dx = -1; dx <= 1; ++dx) {
            if (const SpatialCell* c = streamer.find_cell(cx + dx, cz + dz)) {
                near_t.insert(near_t.end(), c->trees.begin(), c->trees.end());
                near_r.insert(near_r.end(), c->rocks.begin(), c->rocks.end());
                near_c.insert(near_c.end(), c->camps.begin(), c->camps.end());
            }
        }
    }
    std::vector<LocalLightInject> empty_l;
    evaluate_block(0, sp, x0, x1, z0, z1, sun_dir, sun_col, &hclip, nullptr, empty_l, near_t, near_r, near_c,
                   irr_rgb_.data(), irr_rgb_q1_.data(),
                   vol_bytes_.data(), CLIP_SZ, sp.qx * Q_SZ, sp.qz * Q_SZ);
    glBindTexture(GL_TEXTURE_2D_ARRAY, tex_array_);
    int ox = sp.qx * Q_SZ + x0, oz = sp.qz * Q_SZ + z0;
    int slot0 = cur_slot_[0];
    for (int s = 0; s < SLICES; ++s) {
        upload_rgba8_slice_rect(tex_array_, slot0 * SLICES + s, CLIP_SZ, ox, oz, x1 - x0, z1 - z0,
                                &vol_bytes_[static_cast<size_t>(s) * CLIP_SZ * CLIP_SZ * 4u]);
    }
    glBindTexture(GL_TEXTURE_2D_ARRAY, 0);
}

} // namespace taiga
