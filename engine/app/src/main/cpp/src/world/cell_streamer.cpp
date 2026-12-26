#include "world/cell_streamer.hpp"
#include "world/village.hpp"
#include "world/height_clipmap.hpp"
#include <algorithm>
#include <cmath>

namespace taiga {

namespace {
struct HeroTreeDef { float x, z, h, r, lean; };
constexpr HeroTreeDef kHeroDefs[] = {
    {-13.5f, 13.5f, 13.8f, 0.20f,  0.03f}, {-10.5f, 11.2f, 13.0f, 0.19f, -0.02f}, {-8.6f, 15.2f, 11.2f, 0.16f,  0.04f},
    {-15.2f,  6.2f, 15.6f, 0.22f,  0.02f}, { -9.2f,  6.8f, 13.6f, 0.18f, -0.03f}, {-6.8f,  9.8f, 12.2f, 0.16f,  0.02f},
    { -2.8f, 11.8f, 10.6f, 0.15f, -0.02f}, { -1.5f,  4.2f, 12.5f, 0.17f,  0.01f}, {-3.8f, -3.5f, 13.2f, 0.18f,  0.02f},
    { -7.2f, -2.5f, 13.8f, 0.19f, -0.02f}, {-11.5f, -5.8f, 14.5f, 0.20f,  0.02f},
    {  2.8f,  8.8f, 12.8f, 0.17f,  0.02f}, {  4.6f, 11.6f, 11.6f, 0.16f, -0.03f}, { 6.2f,  6.8f, 14.2f, 0.19f,  0.01f},
    {  7.8f, 12.5f, 12.6f, 0.18f,  0.03f}, {  9.4f,  8.2f, 14.8f, 0.20f, -0.02f}, {11.8f, 10.5f, 14.0f, 0.19f,  0.02f},
    {  3.8f,  2.2f, 13.6f, 0.18f, -0.01f}, {  6.5f,  1.0f, 14.8f, 0.20f,  0.02f}, {15.0f, 13.5f, 14.0f, 0.19f, -0.03f},
    {  1.8f, -5.5f, 13.6f, 0.18f,  0.01f}, {  4.8f, -7.2f, 13.4f, 0.18f, -0.02f}, {-1.2f, -9.8f, 13.2f, 0.17f,  0.02f},
    { -5.0f,-11.5f, 13.8f, 0.19f, -0.02f}, { -9.4f,-13.2f, 13.8f, 0.18f,  0.01f}, {-14.2f,-10.5f, 14.8f, 0.20f,  0.03f},
    {-17.2f,  1.5f, 14.5f, 0.19f, -0.03f}, { 18.8f, -3.5f, 14.8f, 0.20f,  0.02f},
};

bool is_landmark_or_water(float x, float z, float tree_pad) {
    if (z < -6 && z > -21 && std::abs(x + 3.4f * smoothstepf((-z-6.0f)/14.0f)) < 1.6f+tree_pad) return true;
    if (village::reserved(x,z,tree_pad)) return true;
    // Keep the downhill approach to the fire clear of enlarged tree crowns.
    if (z > 6.0f && z < 15.0f && std::abs(x - 0.72f*(z-7.0f)) < 3.6f) return true;
    float rpd = HeightClipmap::river_perp_dist(x, z);
    float rhw = HeightClipmap::river_half_width(x);
    if (rpd < rhw + tree_pad + 1.0f) return true;
    if (std::hypot(x - HeightClipmap::TOWER_X, z - HeightClipmap::TOWER_Z) < 5.6f * HeightClipmap::LANDMARK_SCALE + tree_pad * 0.6f) return true;
    if (std::hypot(x - HeightClipmap::CABIN_X, z - HeightClipmap::CABIN_Z) < 5.8f * HeightClipmap::LANDMARK_SCALE + tree_pad * 0.6f) return true;
    float bz = HeightClipmap::river_center_z(HeightClipmap::BRIDGE_X);
    if (std::abs(x - HeightClipmap::BRIDGE_X) < 3.8f + tree_pad * 0.5f && std::abs(z - bz) < rhw + 7.0f) return true;
    // Keep narrow scenic sightline trails open from spawn -> bridge & watchtower!
    if (std::abs(x - 7.8f) < 2.6f && z > -2.0f && z < 11.0f) return true;
    if (std::abs(x + 0.5f) < 2.5f && z > -20.0f && z < 4.0f) return true;
    return false;
}
} // namespace

std::shared_ptr<SpatialCell> CellStreamer::build_cell_cpu(int32_t cx, int32_t cz) {
    auto cell = std::make_shared<SpatialCell>();
    cell->cx = cx; cell->cz = cz;
    cell->x0 = static_cast<float>(cx) * CELL_SIZE;
    cell->z0 = static_cast<float>(cz) * CELL_SIZE;
    cell->x1 = cell->x0 + CELL_SIZE;
    cell->z1 = cell->z0 + CELL_SIZE;

    float min_y = 1e9f, max_y = -1e9f;
    auto plant = [&](TreeInstance tree) {
        // Species proportions stay fixed when the camera crosses an LOD boundary.
        const bool sapling = tree.h < 5.0f;
        const float variation = hash2u(tree.seed, 71);
        const float stretch = sapling ? 1.10f + 0.20f * variation :
            (tree.hero ? 1.70f + 0.30f * variation : 1.40f + 0.20f * variation);
        tree.h *= HeightClipmap::LANDMARK_SCALE * stretch;
        tree.r *= HeightClipmap::LANDMARK_SCALE * (sapling ? 1.12f : 1.35f);
        tree.crown_r *= HeightClipmap::LANDMARK_SCALE * (sapling ? 1.08f : 1.20f);
        if (!sapling)
            tree.lean = (tree.lean < 0.0f ? -1.0f : 1.0f) * (0.035f + 0.050f * hash2u(tree.seed, 83));
        if (tree.y < min_y) min_y = tree.y;
        if (tree.y + tree.h > max_y) max_y = tree.y + tree.h;
        cell->trees.push_back(tree);
    };
    auto track_y = [&](float y) {
        if (y < min_y) min_y = y;
        if (y > max_y) max_y = y;
    };

    int32_t sx = static_cast<int32_t>(std::floor(cell->x0 / 64.0f));
    int32_t sz = static_cast<int32_t>(std::floor(cell->z0 / 64.0f));
    SectorPondInfo pond = HeightClipmap::get_sector_pond(sx, sz);
    if (pond.has_pond && !(sx == 0 && sz == 0) &&
        static_cast<int32_t>(std::floor(pond.x / CELL_SIZE)) == cx &&
        static_cast<int32_t>(std::floor(pond.z / CELL_SIZE)) == cz) {
        cell->waters.push_back({pond.x, pond.water_y, pond.z, pond.radius * 0.92f});
        track_y(pond.water_y);
    }
    if (cx == -1 && cz == 0) {
        cell->waters.push_back({-5.2f, HeightClipmap::WATER_Y, 6.2f, 3.8f * 0.92f});
        track_y(HeightClipmap::WATER_Y);
    }

    bool in_hero = (std::abs(cx) <= 2 && cz >= -1 && cz <= 1);
    if (in_hero) {
        for (int i = 0; i < static_cast<int>(sizeof(kHeroDefs) / sizeof(kHeroDefs[0])); ++i) {
            const auto& hd = kHeroDefs[i];
            if (is_landmark_or_water(hd.x, hd.z, 0.8f)) continue;
            if (static_cast<int32_t>(std::floor(hd.x / CELL_SIZE)) == cx &&
                static_cast<int32_t>(std::floor(hd.z / CELL_SIZE)) == cz) {
                float y = HeightClipmap::terrain_height(hd.x, hd.z);
                plant({hd.x, y, hd.z, hd.h, hd.r, hd.lean, 1.35f + hash2u(i, 5) * 0.85f, i + 1, true});
            }
        }
        if (cx == -1 && cz == 0) {
            for (int i = 0; i < 6; ++i) {
                float pa = (static_cast<float>(i) / 6.0f) * 6.2831853f + 0.4f;
                float rx = -5.2f + std::cos(pa) * 3.85f, rz = 6.2f + std::sin(pa) * 2.75f;
                cell->rocks.push_back({rx, HeightClipmap::WATER_Y - 0.05f, rz, 0.30f + hash2u(i, 93) * 0.24f, i * 1.1f});
                track_y(HeightClipmap::WATER_Y);
            }
        }
        if (cx == 0 && cz == 0) {
            float fy = HeightClipmap::terrain_height(4.6f, 13.8f);
            cell->camps.push_back({4.6f, fy, 13.8f, 0.45f});
            track_y(fy); track_y(fy + 2.5f);
        }
    }

    float center_x = cell->x0 + 8.0f, center_z = cell->z0 + 8.0f;
    float f_dens = fbm2(cx * 0.31f + 2.1f, cz * 0.31f - 1.7f, 2);
    int tree_target = (std::abs(center_x) < 19.0f && center_z > -14.0f && center_z < 22.0f)
        ? 0 : (f_dens < 0.30f ? 1 : (2 + static_cast<int>(hash2u(cx * 7, cz * 13) * 4.0f)));
    for (int i = 0; i < tree_target; ++i) {
        float tx = cell->x0 + 1.2f + hash2u(cx * 17 + i, cz * 23 + 3) * (CELL_SIZE - 2.4f);
        float tz = cell->z0 + 1.2f + hash2u(cz * 19 + i, cx * 29 + 7) * (CELL_SIZE - 2.4f);
        if (std::hypot(tx + 5.2f, tz - 6.2f) < 5.2f || std::hypot(tx - 4.6f, tz - 13.8f) < 3.0f ||
            std::hypot(tx, tz - 27.2f) < 7.8f || is_landmark_or_water(tx, tz, 2.2f)) continue;
        float ty = HeightClipmap::terrain_height(tx, tz);
        float h = 10.2f + hash2u(i * 11 + cx, cz * 5) * 5.6f;
        plant({
            tx, ty, tz, h,
            0.14f + hash2u(i, cx + cz * 7) * 0.06f,
            (hash2u(cx * 3 + i, cz * 5) - 0.5f) * 0.07f,
            1.25f + hash2u(i * 3, cx * 13 - cz) * 0.85f,
            ((cx & 255) << 8) ^ (cz & 255) ^ (i * 37),
            std::abs(cx) <= 2 && std::abs(cz) <= 2
        });
    }

    int rock_count = 1 + static_cast<int>(hash2u(cx * 5 + 11, cz - 7) * 4.0f);
    for (int i = 0; i < rock_count; ++i) {
        float rx = cell->x0 + 1.2f + hash2u(cx * 13 + i, 41) * (CELL_SIZE - 2.4f);
        float rz = cell->z0 + 1.2f + hash2u(cz * 17 + i, 67) * (CELL_SIZE - 2.4f);
        if (std::hypot(rx + 5.2f, rz - 6.2f) < 4.4f || std::hypot(rx, rz - 27.2f) < 3.5f || is_landmark_or_water(rx, rz, 0.3f)) continue;
        float ry = HeightClipmap::terrain_height(rx, rz) - 0.14f;
        cell->rocks.push_back({rx, ry, rz, 0.34f + hash2u(i + cx, cz) * 0.72f, hash2u(cx, i + cz) * 6.283f});
        track_y(ry + 1.1f);
    }

    // Add 1-2 low frosted spruce saplings/shrubs per cell using existing tree pools (0 extra draw calls!)
    int sapling_count = 1 + static_cast<int>(hash2u(cx * 19, cz * 29) * 2.5f);
    for (int i = 0; i < sapling_count; ++i) {
        float sx_p = cell->x0 + 1.5f + hash2u(cx * 31 + i, cz * 7) * (CELL_SIZE - 3.0f);
        float sz_p = cell->z0 + 1.5f + hash2u(cz * 37 + i, cx * 11) * (CELL_SIZE - 3.0f);
        if (std::hypot(sx_p + 5.2f, sz_p - 6.2f) < 4.8f || std::hypot(sx_p, sz_p - 27.2f) < 4.5f || is_landmark_or_water(sx_p, sz_p, 1.4f)) continue;
        float sy = HeightClipmap::terrain_height(sx_p, sz_p);
        float sh = 2.4f + hash2u(i * 7 + cx, cz * 13) * 2.2f;
        plant({
            sx_p, sy, sz_p, sh, 0.08f,
            (hash2u(cx + i, cz) - 0.5f) * 0.04f,
            0.55f + hash2u(i, cx + cz) * 0.35f,
            ((cx & 255) << 8) ^ (cz & 255) ^ (i * 59 + 7), false
        });
    }

    if (!in_hero && hash2u(cx * 29, cz * 37) > 0.94f) {
        float bx = cell->x0 + 8.0f, bz = cell->z0 + 8.0f;
        if (!is_landmark_or_water(bx, bz, 2.5f)) {
            float by = HeightClipmap::terrain_height(bx, bz);
            cell->camps.push_back({bx, by, bz, hash2u(cx, cz) * 6.283f});
            track_y(by + 2.5f);
        }
    }

    int grass_count = 16 + static_cast<int>(hash2u(cx + 3, cz + 9) * 10.0f);
    for (int i = 0; i < grass_count; ++i) {
        float gx = 0.0f, gz = 0.0f;
        // Cluster ~65% of thickets organically near rocks & tree collars instead of uniform grid dotting!
        if (!cell->rocks.empty() && hash2u(cx * 7 + i, cz * 11) < 0.45f) {
            const auto& rk = cell->rocks[static_cast<size_t>(i) % cell->rocks.size()];
            float a = hash2u(i * 19 + cx, cz * 23) * 6.283185f;
            float r = rk.rad + 0.35f + hash2u(i * 31, cx - cz) * 1.65f;
            gx = rk.x + std::cos(a) * r; gz = rk.z + std::sin(a) * r;
        } else if (!cell->trees.empty() && hash2u(cx * 13 + i, cz * 5) < 0.55f) {
            const auto& tr = cell->trees[static_cast<size_t>(i) % cell->trees.size()];
            float a = hash2u(i * 17 + cx, cz * 29) * 6.283185f;
            float r = 0.85f + hash2u(i * 41, cx + cz) * 2.15f;
            gx = tr.x + std::cos(a) * r; gz = tr.z + std::sin(a) * r;
        } else {
            gx = cell->x0 + 0.5f + hash2u(cx * 23 + i, 19) * (CELL_SIZE - 1.0f);
            gz = cell->z0 + 0.5f + hash2u(cz * 31 + i, 53) * (CELL_SIZE - 1.0f);
        }
        if (std::hypot(gx + 5.2f, (gz - 6.2f) / 0.72f) < 4.5f) continue;
        if (pond.has_pond && std::hypot(gx - pond.x, (gz - pond.z) / 0.72f) < pond.radius + 0.6f) continue;
        if (is_landmark_or_water(gx, gz, 0.35f)) continue;
        float gy = HeightClipmap::terrain_height(gx, gz);
        cell->grass.push_back({gx, gy - 0.03f, gz, 0.50f + hash2u(i + cx, cz + 17) * 0.75f});
        track_y(gy); track_y(gy + 3.65f * cell->grass.back().scale);
    }

    for (int sx_i = 0; sx_i <= 1; ++sx_i) {
        for (int sz_i = 0; sz_i <= 1; ++sz_i) {
            track_y(HeightClipmap::terrain_height(cell->x0 + sx_i * CELL_SIZE, cell->z0 + sz_i * CELL_SIZE));
        }
    }
    if (min_y > max_y) { min_y = 0.0f; max_y = 20.0f; }
    cell->min_y = min_y - 2.5f;
    cell->max_y = max_y + 2.5f;
    return cell;
}

void CellStreamer::init_sync(float cam_wx, float cam_wz) {
    center_cx_ = static_cast<int32_t>(std::floor(cam_wx / CELL_SIZE));
    center_cz_ = static_cast<int32_t>(std::floor(cam_wz / CELL_SIZE));
    active_list_.clear();
    for (int32_t dz = -RING_RADIUS; dz <= RING_RADIUS; ++dz) {
        for (int32_t dx = -RING_RADIUS; dx <= RING_RADIUS; ++dx) {
            int32_t cx = center_cx_ + dx, cz = center_cz_ + dz;
            int64_t k = pack_key(cx, cz);
            auto it = cache_.find(k);
            if (it == cache_.end()) it = cache_.emplace(k, build_cell_cpu(cx, cz)).first;
            active_list_.push_back(it->second.get());
        }
    }
    ++epoch_;
}

bool CellStreamer::tick_async(float cam_wx, float cam_wz, WorkerPool& pool) {
    bool merged_any = false;
    for (int merged = 0; merged < 4; ++merged) {
        std::shared_ptr<SpatialCell> ready;
        {
            std::lock_guard<std::mutex> lock(ready_mtx_);
            if (ready_queue_.empty()) break;
            ready = std::move(ready_queue_.front());
            ready_queue_.pop_front();
        }
        if (ready) {
            int64_t k = pack_key(ready->cx, ready->cz);
            cache_[k] = std::move(ready);
            inflight_.erase(k);
            merged_any = true;
        }
    }

    int32_t ncx = static_cast<int32_t>(std::floor(cam_wx / CELL_SIZE));
    int32_t ncz = static_cast<int32_t>(std::floor(cam_wz / CELL_SIZE));
    bool moved_cell = (ncx != center_cx_ || ncz != center_cz_);
    if (!moved_cell && !merged_any) return false;

    center_cx_ = ncx;
    center_cz_ = ncz;
    active_list_.clear();
    for (int32_t dz = -RING_RADIUS; dz <= RING_RADIUS; ++dz) {
        for (int32_t dx = -RING_RADIUS; dx <= RING_RADIUS; ++dx) {
            int32_t cx = center_cx_ + dx, cz = center_cz_ + dz;
            int64_t k = pack_key(cx, cz);
            auto it = cache_.find(k);
            if (it != cache_.end()) {
                active_list_.push_back(it->second.get());
            } else if (inflight_.find(k) == inflight_.end()) {
                inflight_[k] = true;
                pool.enqueue([this, cx, cz]() {
                    auto c = build_cell_cpu(cx, cz);
                    std::lock_guard<std::mutex> lock(ready_mtx_);
                    ready_queue_.push_back(std::move(c));
                });
            }
        }
    }

    if (cache_.size() > 950) {
        for (auto it = cache_.begin(); it != cache_.end();) {
            if (std::abs(it->second->cx - center_cx_) > 16 || std::abs(it->second->cz - center_cz_) > 16) {
                it = cache_.erase(it);
            } else {
                ++it;
            }
        }
    }
    ++epoch_;
    return true;
}

const SpatialCell* CellStreamer::find_cell(int32_t cx, int32_t cz) const {
    auto it = cache_.find(pack_key(cx, cz));
    return it == cache_.end() ? nullptr : it->second.get();
}

bool CellStreamer::chop_nearest_tree(float wx, float wz, float max_dist, Vec3* out_pos, float* out_rad,
                                       float player_wx, float player_wz) {
    int32_t cx = static_cast<int32_t>(std::floor(wx / CELL_SIZE));
    int32_t cz = static_cast<int32_t>(std::floor(wz / CELL_SIZE));
    float best_d2 = max_dist * max_dist;
    SpatialCell* best_cell = nullptr;
    size_t best_idx = 0;

    for (int32_t dz = -1; dz <= 1; ++dz) {
        for (int32_t dx = -1; dx <= 1; ++dx) {
            auto it = cache_.find(pack_key(cx + dx, cz + dz));
            if (it == cache_.end()) continue;
            auto& trees = it->second->trees;
            for (size_t i = 0; i < trees.size(); ++i) {
                float ddx = trees[i].x - wx, ddz = trees[i].z - wz;
                float d2 = ddx * ddx + ddz * ddz;
                if (d2 < best_d2) { best_d2 = d2; best_cell = it->second.get(); best_idx = i; }
            }
        }
    }
    if (!best_cell) return false;
    TreeInstance tr = best_cell->trees[best_idx];
    if (out_pos) *out_pos = {tr.x, tr.y, tr.z};
    if (out_rad) *out_rad = tr.crown_r + tr.h * 0.8f;
    // Swap out of standing cell and spawn animated falling tree away from player
    best_cell->trees[best_idx] = best_cell->trees.back();
    best_cell->trees.pop_back();

    if (falling_.size() >= 6u) falling_.erase(falling_.begin());
    float fdx = tr.x - player_wx, fdz = tr.z - player_wz;
    float fyaw = (fdx * fdx + fdz * fdz > 0.01f) ? std::atan2(-fdx, fdz) : 0.4f;
    falling_.push_back({tr, 0.0f, 0.25f, 0.02f, fyaw, false});
    ++epoch_;
    return true;
}

void CellStreamer::tick_falling_trees(float dt_sec) {
    for (size_t i = 0; i < falling_.size();) {
        auto& f = falling_[i];
        f.elapsed += dt_sec;
        if (!f.settled) {
            f.vel_ang += (2.2f + 4.4f * std::sin(std::max(0.18f, f.fall_angle))) * dt_sec;
            f.fall_angle += f.vel_ang * dt_sec;
            if (f.fall_angle >= 1.50f) {
                f.fall_angle = 1.50f;
                if (std::abs(f.vel_ang) > 0.85f) {
                    f.vel_ang = -f.vel_ang * 0.24f;
                } else {
                    f.vel_ang = 0.0f;
                    f.settled = true;
                }
            }
        }
        if (f.elapsed > 4.6f) {
            f.tree.y -= dt_sec * 1.4f; // Softly sink into snow after resting cleanly
        }
        if (f.elapsed >= 5.6f) {
            falling_.erase(falling_.begin() + static_cast<ptrdiff_t>(i));
        } else {
            ++i;
        }
    }
}

} // namespace taiga
