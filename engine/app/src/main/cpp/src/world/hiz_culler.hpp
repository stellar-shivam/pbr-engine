#pragma once
// ARM NEON 64x36 Soft Hi-Z Occlusion Culler + Deadband Cache + Front-to-Back Sort + Hard 75k Clamp
#include "core/neon_math.hpp"
#include "world/cell_streamer.hpp"
#include "world/height_clipmap.hpp"
#include "world/origin_rebase.hpp"
#include <cstdint>
#include <vector>

namespace taiga {

struct RenderInstItem {
    float dist;
    float rx, y, rz;
    float height, crown_r, r, lean, yaw;
    int32_t seed;
    bool is_near_cutout; // True strictly inside 0-14m alpha-discard fringe zone!
    float fall_angle = 0.0f;
};

struct CullOutput {
    std::vector<RenderInstItem> trunks_3d;           // 0-19.5m hero 3D bark trunks + limbs (trimmed FIRST!)
    std::vector<RenderInstItem> trunks;              // 17.5-78m smooth overlapping SDF trunks
    std::vector<RenderInstItem> lod0_cores;
    std::vector<RenderInstItem> lod0_fringe_cutout;  // 0-18m fine needle fringe cards
    std::vector<RenderInstItem> lod1;
    std::vector<RenderInstItem> lod2;
    std::vector<RenderInstItem> rocks;
    std::vector<RenderInstItem> camps;
    std::vector<RenderInstItem> waters;
    std::vector<RenderInstItem> shadow_trees;        // Frustum-independent 0-24m casters (zero shadow pop-in!)
    std::vector<RenderInstItem> shadow_rocks;        // Frustum-independent 0-20m rock casters
    std::vector<GrassInstance>  grass_rel; // relative to sector origin
    uint32_t visible_cells = 0;
    uint32_t hiz_culled_cells = 0;
    uint32_t crown_culled = 0;
    uint32_t total_tris = 0;
    bool deadband_hit = false;
};

class HiZCuller {
public:
    static constexpr int HIZ_W = 64, HIZ_H = 36;
    static constexpr uint32_t MAX_TRIS_BUDGET = 50000u;

    void reset() { last_x_ = -1e9; last_y_ = -1e9; last_z_ = -1e9; last_epoch_ = 0; last_lod_ = -1; }
    void evaluate(const OriginState& origin, float yaw, float pitch, Vec3 fwd_xz,
                  const Mat4& vp, uint64_t cell_epoch, const std::vector<const SpatialCell*>& cells,
                  const HeightClipmap& hclip, uint32_t terrain_horiz_tris, uint32_t mob_tris,
                  uint32_t dynamic_tri_cap, CullOutput& out,
                  const std::vector<FallingTree>* falling = nullptr, int32_t lod_level = 0);

private:
    void rasterize_soft_hiz(const OriginState& origin, const Mat4& vp, const HeightClipmap& hclip);
    bool is_occluded_by_hiz(Vec3 mn, Vec3 mx, const Mat4& vp) const;

    float hiz0_[HIZ_W * HIZ_H]{};
    float hiz1_[32 * 18]{};
    float hiz2_[16 * 9]{};

    double last_x_ = -1e9, last_y_ = -1e9, last_z_ = -1e9;
    float last_yaw_ = -99.0f, last_pitch_ = -99.0f;
    uint64_t last_epoch_ = 0;
    int32_t last_lod_ = -1;
};

} // namespace taiga
