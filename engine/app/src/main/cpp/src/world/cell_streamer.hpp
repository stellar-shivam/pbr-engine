#pragma once
// Amortized Async 16x16m Spatial Cell Streamer + Deterministic Open-World Biome Layout
#include "core/neon_math.hpp"
#include "core/worker_pool.hpp"
#include <cstdint>
#include <deque>
#include <memory>
#include <unordered_map>
#include <vector>

namespace taiga {

struct TreeInstance {
    float x, y, z, h, r, lean, crown_r;
    int32_t seed;
    bool hero;
};

struct FallingTree {
    TreeInstance tree;
    float elapsed = 0.0f;
    float vel_ang = 0.0f;
    float fall_angle = 0.0f;
    float yaw = 0.0f;
    bool settled = false;
};

struct RockInstance {
    float x, y, z, rad, yaw;
};

struct CampInstance {
    float x, y, z, yaw;
};

struct WaterInstance {
    float x, y, z, rad;
};

struct GrassInstance {
    float x, y, z, scale;
};

struct SpatialCell {
    int32_t cx = 0, cz = 0;
    float x0 = 0.0f, z0 = 0.0f, x1 = 16.0f, z1 = 16.0f;
    float min_y = 0.0f, max_y = 20.0f;
    std::vector<TreeInstance> trees;
    std::vector<RockInstance> rocks;
    std::vector<CampInstance> camps;
    std::vector<WaterInstance> waters;
    std::vector<GrassInstance> grass;
};

class CellStreamer {
public:
    static constexpr float CELL_SIZE = 16.0f;
    static constexpr int32_t RING_RADIUS = 11; // 23x23 active cells (+-176m loaded around player!)

    // Generates synchronous initial ring at boot, then streams asynchronously <= 2 cells/frame!
    void init_sync(float cam_wx, float cam_wz);
    bool tick_async(float cam_wx, float cam_wz, WorkerPool& pool);

    // Runtime tree destruction (initiates physical gravitational fall animation + returns dirty rect radius)
    bool chop_nearest_tree(float wx, float wz, float max_dist, Vec3* out_pos, float* out_rad,
                           float player_wx = 0.0f, float player_wz = 0.0f);
    void tick_falling_trees(float dt_sec);
    const std::vector<FallingTree>& falling_trees() const { return falling_; }

    const std::vector<const SpatialCell*>& active_cells() const { return active_list_; }
    const SpatialCell* find_cell(int32_t cx, int32_t cz) const;
    uint64_t epoch() const { return epoch_; }

private:
    static std::shared_ptr<SpatialCell> build_cell_cpu(int32_t cx, int32_t cz);
    static int64_t pack_key(int32_t cx, int32_t cz) {
        return (static_cast<int64_t>(cx) << 32) | static_cast<uint32_t>(cz);
    }

    int32_t center_cx_ = 999999;
    int32_t center_cz_ = 999999;
    uint64_t epoch_ = 1;
    std::unordered_map<int64_t, std::shared_ptr<SpatialCell>> cache_;
    std::unordered_map<int64_t, bool> inflight_;
    std::deque<std::shared_ptr<SpatialCell>> ready_queue_;
    std::mutex ready_mtx_;
    std::vector<const SpatialCell*> active_list_;
    std::vector<FallingTree> falling_;
};

} // namespace taiga
