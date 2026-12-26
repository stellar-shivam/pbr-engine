#pragma once
// Bit-Identical Continuous Boreal Terrain + Scrolling Toroidal Heightfield Clipmap (R16F/RG16F/RGBA16UI)
#include "core/neon_math.hpp"
#include <GLES3/gl3.h>
#include <cstdint>
#include <vector>

namespace taiga {

struct SectorPondInfo {
    bool has_pond = false;
    float x = 0.0f;
    float z = 0.0f;
    float water_y = 7.72f;
    float radius = 3.8f;
};

class HeightClipmap {
public:
    static constexpr int SIZE = 256;
    static constexpr float SPAN = 384.0f; // 1.5m/texel bilinear height & normal clipmap covering full 19x19 cells!
    static constexpr float WATER_Y = 7.72f;
    static constexpr float RIVER_Y = 4.20f;
    static constexpr float LANDMARK_SCALE = 1.25992105f; // cube root of two
    static constexpr float TOWER_Y_SCALE = LANDMARK_SCALE * 1.25f;
    static constexpr float TOWER_X = 12.0f;
    static constexpr float TOWER_Z = -3.0f;
    static constexpr float TOWER_BASE_Y = 6.60f;
    static constexpr float CABIN_X = 9.2f;
    static constexpr float CABIN_Z = 18.8f;
    static constexpr float CABIN_BASE_Y = 10.20f;
    static constexpr float BRIDGE_X = 0.0f;

    static float river_center_z(float wx);
    static float river_slope_dx(float wx);
    static float river_half_width(float wx);
    static float river_perp_dist(float wx, float wz);
    static float thin_ice_factor(float wx, float wz);
    static float bridge_center_z();
    static float bridge_yaw();
    static bool eval_bridge_walk(float wx, float wz, float cur_feet_y, bool stay_on_bridge, float& out_floor_y, float& out_nx, float& out_nz);
    static bool eval_tower_walk(float wx, float wz, float cur_feet_y, bool stay_on_tower, float& out_floor_y, float& out_nx, float& out_nz);
    static bool eval_cabin_walk(float wx, float wz, float cur_feet_y, bool stay_in_cabin, float& out_floor_y, float& out_nx, float& out_nz);
    static bool is_inside_cabin(float wx, float wz, float wy);
    static SectorPondInfo get_sector_pond(int32_t sx, int32_t sz);
    static float terrain_base(float wx, float wz);
    static float terrain_height(float wx, float wz);
    static Vec3 terrain_normal(float wx, float wz);

    struct Snapshot {
        float min_x = -99999.0f;
        float min_z = -99999.0f;
        std::vector<uint8_t> rgba_bytes;
        float sample(float wx, float wz) const;
    };

    void init_gl();
    void destroy_gl();
    // Incremental scroll update (shifts cached rows/cols & computes only uncovered edge strip ~3% work!)
    void update(float cam_wx, float cam_wz);
    // O(1) CPU cached height lookup (avoids hundreds of fbm2 evals inside Hi-Z!)
    float sample_cached(float wx, float wz) const;
    void take_snapshot(Snapshot& out) const;

    GLuint texture() const { return tex_; }
    float min_x() const { return min_x_; }
    float min_z() const { return min_z_; }
    float inv_span() const { return 1.0f / SPAN; }

private:
    GLuint tex_ = 0;
    float min_x_ = -99999.0f;
    float min_z_ = -99999.0f;
    std::vector<uint8_t> rgba_bytes_; // RG=encoded 16-bit height [-32..+96m], B=Nx snorm, A=Nz snorm
};

} // namespace taiga
