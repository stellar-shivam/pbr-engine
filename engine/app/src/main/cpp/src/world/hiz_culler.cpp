#include "world/hiz_culler.hpp"
#include "world/height_clipmap.hpp"
#include <algorithm>
#include <cmath>

namespace taiga {

void HiZCuller::rasterize_soft_hiz(const OriginState& origin, const Mat4& vp, const HeightClipmap& hclip) {
    std::fill(std::begin(hiz0_), std::end(hiz0_), 1.0f);
    constexpr float STEP = 14.0f;
    for (int gz = -11; gz <= 11; ++gz) {
        for (int gx = -11; gx <= 11; ++gx) {
            float wx = static_cast<float>(origin.world_x) + static_cast<float>(gx) * STEP;
            float wz = static_cast<float>(origin.world_z) + static_cast<float>(gz) * STEP;
            float lx = wx - origin.origin_x, lz = wz - origin.origin_z;
            float ly = hclip.sample_cached(wx, wz) - 0.35f;
            float cw = vp.m[3] * lx + vp.m[7] * ly + vp.m[11] * lz + vp.m[15];
            if (cw <= 0.4f) continue;
            float ndcx = (vp.m[0] * lx + vp.m[4] * ly + vp.m[8] * lz + vp.m[12]) / cw;
            float ndcy = (vp.m[1] * lx + vp.m[5] * ly + vp.m[9] * lz + vp.m[13]) / cw;
            float ndcz = (vp.m[2] * lx + vp.m[6] * ly + vp.m[10] * lz + vp.m[14]) / cw;
            if (ndcx < -1.05f || ndcx > 1.05f || ndcy < -1.05f || ndcy > 1.05f || ndcz < 0.0f || ndcz > 1.0f) continue;
            int px = std::clamp(static_cast<int>((ndcx * 0.5f + 0.5f) * HIZ_W), 0, HIZ_W - 1);
            int py = std::clamp(static_cast<int>((ndcy * 0.5f + 0.5f) * HIZ_H), 0, HIZ_H - 1);
            if (ndcz < hiz0_[py * HIZ_W + px]) hiz0_[py * HIZ_W + px] = ndcz;
        }
    }
    for (int y = 0; y < 18; ++y) {
        for (int x = 0; x < 32; ++x) {
            int i = (y * 2) * HIZ_W + (x * 2);
            hiz1_[y * 32 + x] = std::max({hiz0_[i], hiz0_[i + 1], hiz0_[i + HIZ_W], hiz0_[i + HIZ_W + 1]});
        }
    }
    for (int y = 0; y < 9; ++y) {
        for (int x = 0; x < 16; ++x) {
            int i = (y * 2) * 32 + (x * 2);
            hiz2_[y * 16 + x] = std::max({hiz1_[i], hiz1_[i + 1], hiz1_[i + 32], hiz1_[i + 33]});
        }
    }
}

bool HiZCuller::is_occluded_by_hiz(Vec3 mn, Vec3 mx, const Mat4& vp) const {
    float min_nx = 2.0f, max_nx = -2.0f, min_ny = 2.0f, max_ny = -2.0f, min_z = 1.0f;
    for (int cz = 0; cz < 2; ++cz) {
        for (int cy = 0; cy < 2; ++cy) {
            for (int cx = 0; cx < 2; ++cx) {
                float px = cx ? mx.x : mn.x, py = cy ? mx.y : mn.y, pz = cz ? mx.z : mn.z;
                float cw = vp.m[3] * px + vp.m[7] * py + vp.m[11] * pz + vp.m[15];
                if (cw <= 0.35f) return false;
                float nx = (vp.m[0] * px + vp.m[4] * py + vp.m[8] * pz + vp.m[12]) / cw;
                float ny = (vp.m[1] * px + vp.m[5] * py + vp.m[9] * pz + vp.m[13]) / cw;
                float nz = (vp.m[2] * px + vp.m[6] * py + vp.m[10] * pz + vp.m[14]) / cw;
                if (nx < min_nx) min_nx = nx; if (nx > max_nx) max_nx = nx;
                if (ny < min_ny) min_ny = ny; if (ny > max_ny) max_ny = ny;
                if (nz < min_z) min_z = nz;
            }
        }
    }
    if (min_nx > 1.0f || max_nx < -1.0f || min_ny > 1.0f || max_ny < -1.0f) return true;
    int hx0 = std::clamp(static_cast<int>((min_nx * 0.5f + 0.5f) * 16.0f), 0, 15);
    int hx1 = std::clamp(static_cast<int>((max_nx * 0.5f + 0.5f) * 16.0f), 0, 15);
    int hy0 = std::clamp(static_cast<int>((min_ny * 0.5f + 0.5f) * 9.0f), 0, 8);
    int hy1 = std::clamp(static_cast<int>((max_ny * 0.5f + 0.5f) * 9.0f), 0, 8);
    float max_bg_z = 0.0f;
    for (int hy = hy0; hy <= hy1; ++hy) {
        for (int hx = hx0; hx <= hx1; ++hx) {
            if (hiz2_[hy * 16 + hx] > max_bg_z) max_bg_z = hiz2_[hy * 16 + hx];
        }
    }
    return min_z > max_bg_z + 0.014f;
}

void HiZCuller::evaluate(const OriginState& origin, float yaw, float pitch, Vec3 /*fwd_xz*/,
                         const Mat4& vp, uint64_t cell_epoch, const std::vector<const SpatialCell*>& cells,
                         const HeightClipmap& hclip, uint32_t terrain_horiz_tris, uint32_t mob_tris,
                         uint32_t dynamic_tri_cap, CullOutput& out,
                         const std::vector<FallingTree>* falling, int32_t lod_level) {
    bool has_falling = (falling != nullptr && !falling->empty());
    double dx = origin.world_x - last_x_, dy = origin.world_y - last_y_, dz = origin.world_z - last_z_;
    bool need = has_falling || (lod_level != last_lod_) || (cell_epoch != last_epoch_) || (dx * dx + dy * dy + dz * dz > 0.014) ||
                (std::abs(yaw - last_yaw_) + std::abs(pitch - last_pitch_) > 0.012f);
    if (!need) {
        out.deadband_hit = true;
        return;
    }
    out.deadband_hit = false;
    last_x_ = origin.world_x; last_y_ = origin.world_y; last_z_ = origin.world_z;
    last_yaw_ = yaw; last_pitch_ = pitch; last_epoch_ = cell_epoch; last_lod_ = lod_level;

    static constexpr float kLodScale[3] = {1.0f, 1.55f, 2.25f};
    int li = (lod_level < 0) ? 0 : (lod_level > 2 ? 2 : lod_level);
    float lod_mul = kLodScale[li];
    float d_fringe = 16.5f * lod_mul;
    float d_lod0   = 22.5f * lod_mul;
    float d_lod1   = 74.0f * (1.0f + 0.42f * static_cast<float>(li));
    float d_lod2   = 152.0f + 34.0f * static_cast<float>(li);

    Vec4 planes[6];
    extract_frustum_planes(vp, planes);
    rasterize_soft_hiz(origin, vp, hclip);

    out.trunks_3d.clear(); out.trunks.clear(); out.lod0_cores.clear(); out.lod0_fringe_cutout.clear();
    out.lod1.clear(); out.lod2.clear(); out.rocks.clear(); out.camps.clear();
    out.waters.clear(); out.shadow_trees.clear(); out.shadow_rocks.clear(); out.grass_rel.clear();
    out.visible_cells = 0; out.hiz_culled_cells = 0;

    struct DistGrass { float d2; GrassInstance g; };
    std::vector<DistGrass> near_grass;

    std::vector<RenderInstItem> lod0_all, lod1_all;
    for (const SpatialCell* cell : cells) {
        float cd = std::hypot(cell->x0 + 8.0f - static_cast<float>(origin.world_x), cell->z0 + 8.0f - static_cast<float>(origin.world_z));
        if (cd < 32.0f) {
            for (const auto& tr : cell->trees) {
                float rx = tr.x - origin.origin_x, rz = tr.z - origin.origin_z;
                float d = std::hypot(rx - origin.rel_pos.x, rz - origin.rel_pos.z);
                if (d < 24.0f && tr.h > 4.0f) {
                    out.shadow_trees.push_back({d, rx, tr.y, rz, tr.h, tr.crown_r, tr.r, tr.lean, tr.seed * 1.17f, tr.seed, false});
                }
            }
            for (const auto& rk : cell->rocks) {
                float rx = rk.x - origin.origin_x, rz = rk.z - origin.origin_z;
                float d = std::hypot(rx - origin.rel_pos.x, rz - origin.rel_pos.z);
                if (d < 20.0f) {
                    out.shadow_rocks.push_back({d, rx, rk.y, rz, 1.0f, rk.rad, rk.rad, 0.0f, rk.yaw, 0, false});
                }
            }
        }

        float pad = (cd < 32.0f) ? 4.8f : 5.8f;
        Vec3 mn{cell->x0 - origin.origin_x - pad, cell->min_y - 2.5f, cell->z0 - origin.origin_z - pad};
        Vec3 mx{cell->x1 - origin.origin_x + pad, cell->max_y + 4.5f, cell->z1 - origin.origin_z + pad};
        if (!test_aabb_frustum(mn, mx, planes)) continue;
        out.visible_cells++;

        for (const auto& tr : cell->trees) {
            float rx = tr.x - origin.origin_x, rz = tr.z - origin.origin_z;
            float d = std::hypot(rx - origin.rel_pos.x, rz - origin.rel_pos.z);
            RenderInstItem it{d, rx, tr.y, rz, tr.h, tr.crown_r, tr.r, tr.lean, tr.seed * 1.17f, tr.seed, d < d_fringe, 0.0f};
            if (d < d_lod0) lod0_all.push_back(it);
            else if (d < d_lod1) lod1_all.push_back(it);
            else if (d < d_lod2) out.lod2.push_back(it);
        }
        for (const auto& rk : cell->rocks) {
            float rx = rk.x - origin.origin_x, rz = rk.z - origin.origin_z;
            float d = std::hypot(rx - origin.rel_pos.x, rz - origin.rel_pos.z);
            if (d < 105.0f) out.rocks.push_back({d, rx, rk.y, rz, 1.0f, rk.rad, rk.rad, 0.0f, rk.yaw, 0, false});
        }
        for (const auto& cp : cell->camps) {
            float rx = cp.x - origin.origin_x, rz = cp.z - origin.origin_z;
            float d = std::hypot(rx - origin.rel_pos.x, rz - origin.rel_pos.z);
            if (d < 110.0f) out.camps.push_back({d, rx, cp.y, rz, 1.0f, 1.0f, 1.0f, 0.0f, cp.yaw, 0, false});
        }
        for (const auto& wt : cell->waters) {
            float rx = wt.x - origin.origin_x, rz = wt.z - origin.origin_z;
            float d = std::hypot(rx - origin.rel_pos.x, rz - origin.rel_pos.z);
            out.waters.push_back({d, rx, wt.y, rz, 1.0f, wt.rad, wt.rad, 0.0f, 0.0f, 0, false});
        }
        if (cd < 42.0f) {
            for (const auto& g : cell->grass) {
                float rx = g.x - origin.origin_x, rz = g.z - origin.origin_z;
                float gdx = rx - origin.rel_pos.x, gdz = rz - origin.rel_pos.z;
                float d2 = gdx * gdx + gdz * gdz;
                if (d2 < 38.0f * 38.0f) near_grass.push_back({d2, {rx, g.y, rz, g.scale}});
            }
        }
    }

    auto cmp_d = [](const RenderInstItem& a, const RenderInstItem& b) { return a.dist < b.dist; };
    std::sort(lod0_all.begin(), lod0_all.end(), cmp_d);
    std::sort(lod1_all.begin(), lod1_all.end(), cmp_d);
    std::sort(out.lod2.begin(), out.lod2.end(), cmp_d);
    std::sort(out.rocks.begin(), out.rocks.end(), cmp_d);
    std::sort(out.camps.begin(), out.camps.end(), cmp_d);
    std::sort(out.waters.begin(), out.waters.end(), cmp_d);
    std::sort(out.shadow_trees.begin(), out.shadow_trees.end(), cmp_d);
    std::sort(out.shadow_rocks.begin(), out.shadow_rocks.end(), cmp_d);
    if (out.shadow_trees.size() > 32u) out.shadow_trees.resize(32u);
    if (out.shadow_rocks.size() > 24u) out.shadow_rocks.resize(24u);
    std::sort(near_grass.begin(), near_grass.end(), [](const DistGrass& a, const DistGrass& b) { return a.d2 < b.d2; });

    uint32_t lod_caps[3] = {dynamic_tri_cap, 100000u, 140000u};
    uint32_t cap = std::min(lod_caps[li], MAX_TRIS_BUDGET);
    uint32_t base_fixed = terrain_horiz_tris + mob_tris + 32u;
    int32_t left = static_cast<int32_t>(cap) - static_cast<int32_t>(base_fixed);
    auto trim = [&](std::vector<RenderInstItem>& v, uint32_t tris_per) {
        size_t keep = (left > 0) ? std::min(v.size(), static_cast<size_t>(left / static_cast<int32_t>(tris_per))) : 0;
        v.resize(keep);
        left -= static_cast<int32_t>(keep * tris_per);
    };
    if (out.rocks.size() > 64u) out.rocks.resize(64u);
    trim(out.rocks, 48u);
    if (out.camps.size() > 3u) out.camps.resize(3u);
    trim(out.camps, 440u);
    trim(out.waters, 22u);

    // Guarantee nearest 3D winter sticks/bushes FIRST (<= 132) so mobile thermal scaling never wipes them!
    size_t keep_grass = (left > 0) ? std::min<size_t>({near_grass.size(), 132u, static_cast<size_t>(left / 24)}) : 0u;
    out.grass_rel.reserve(keep_grass);
    for (size_t gi = 0; gi < keep_grass; ++gi) out.grass_rel.push_back(near_grass[gi].g);
    left -= static_cast<int32_t>(keep_grass * 24u);

    // Reserve protected distant horizon budget FIRST so close forest density changes NEVER blink far trees!
    size_t lod2_protected = std::min<size_t>(out.lod2.size(), (li == 0 && cap <= 56000u) ? 160u : (190u + li * 70u));
    int32_t reserved_lod2_tris = std::min(left > 0 ? left : 0, static_cast<int32_t>(lod2_protected * 36u));
    left -= reserved_lod2_tris;

    // Atomic 1:1 trunk + crown allocation: a tree crown NEVER renders without its trunk!
    size_t lod0_limit = (li == 0) ? ((cap <= 56000u) ? 14u : 18u) : (li == 1 ? 34u : 56u);
    size_t fringe_limit = (li == 0) ? ((cap <= 56000u) ? 7u : 9u) : (li == 1 ? 16u : 26u);
    size_t max_lod0 = std::min<size_t>(lod0_all.size(), lod0_limit);
    for (size_t i = 0; i < max_lod0; ++i) {
        const auto& it = lod0_all[i];
        int32_t cost = 336 + ((it.dist < d_fringe) ? 110 : 0) + ((it.dist >= d_fringe - 2.0f) ? 16 : 0);
        if (left < cost) break;
        left -= cost;
        out.lod0_cores.push_back(it);
        if (it.dist < d_fringe + 1.0f) out.trunks_3d.push_back(it);
        if (it.dist >= d_fringe - 1.0f) out.trunks.push_back(it);
        if (it.dist < d_fringe && it.height > 4.2f && out.lod0_fringe_cutout.size() < fringe_limit && left >= 144) {
            left -= 144;
            out.lod0_fringe_cutout.push_back(it);
        }
    }

    // Overflow close trees beyond lod0_limit cleanly demote into LOD1 + trunk_sdf
    for (size_t i = max_lod0; i < lod0_all.size(); ++i) lod1_all.push_back(lod0_all[i]);
    if (max_lod0 < lod0_all.size()) std::sort(lod1_all.begin(), lod1_all.end(), cmp_d);

    size_t lod1_limit = (li == 0) ? ((cap <= 56000u) ? 58u : 68u) : (li == 1 ? 110u : 160u);
    size_t max_lod1 = std::min<size_t>(lod1_all.size(), lod1_limit);
    size_t demote_lod1_start = max_lod1;
    for (size_t i = 0; i < max_lod1; ++i) {
        const auto& it = lod1_all[i];
        if (left < 101) { demote_lod1_start = i; break; }
        left -= 101;
        out.lod1.push_back(it);
        out.trunks.push_back(it);
    }
    // Demote any excess LOD1 beyond cap into lightweight LOD2 spires instead of vanishing into thin air!
    for (size_t i = demote_lod1_start; i < lod1_all.size(); ++i) {
        out.lod2.push_back(lod1_all[i]);
    }
    std::sort(out.lod2.begin(), out.lod2.end(), cmp_d);

    left += reserved_lod2_tris;
    if (out.lod2.size() > 280u) out.lod2.resize(280u);
    trim(out.lod2, 36u);

    // Inject active falling chopped trees smoothly into hero pools (including shadow casters!)
    if (has_falling) {
        for (const auto& ft : *falling) {
            float rx = ft.tree.x - origin.origin_x, rz = ft.tree.z - origin.origin_z;
            float d = std::hypot(rx - origin.rel_pos.x, rz - origin.rel_pos.z);
            RenderInstItem it{d, rx, ft.tree.y, rz, ft.tree.h, ft.tree.crown_r, ft.tree.r, ft.tree.lean,
                              ft.yaw, ft.tree.seed, false, ft.fall_angle};
            out.lod0_cores.push_back(it);
            out.trunks_3d.push_back(it);
            if (d < 26.0f && out.shadow_trees.size() < 40u) out.shadow_trees.push_back(it);
        }
    }

    out.total_tris = static_cast<uint32_t>(std::max<int32_t>(0, static_cast<int32_t>(cap) - left));
}

} // namespace taiga
