#pragma once
// Galaxy-A12 Optimized 108-Animal SoA ECS + Spline Trail Network + Zero-Skinning VAT GPU Instancing
#include "core/neon_math.hpp"
#include "render/mesh_archetypes.hpp"
#include "world/origin_rebase.hpp"
#include <GLES3/gl3.h>
#include <array>
#include <cstdint>
#include <vector>

namespace taiga {

class WildlifeVatSystem {
public:
    static constexpr int NUM_ANIMALS = 108;
    static constexpr int NUM_SPLINES = 12;
    static constexpr int SPLINE_PTS = 8;
    static constexpr int VAT_W = 512;      // >= sculpted deer vertex count (~400 verts)
    static constexpr int VAT_CLIPS = 4;    // 0:Graze, 1:Walk, 2:Trot, 3:Stampede
    static constexpr int VAT_FRAMES = 16;  // 16 keyframes per clip -> 64 rows RGBA16F (~131 KB VRAM)
    static constexpr int VAT_H = VAT_CLIPS * VAT_FRAMES;

    void init_gl();
    void destroy_gl();

    // Tiered SoA update: Tier 0 (<30m) 60Hz, Tier 1 (30..80m) 10Hz, Tier 2 (>80m) 2Hz + frustum cull
    void step_and_cull(float dt_sec, float time_sec, const OriginState& origin,
                       const Mat4& vp, Vec3 wendigo_pos, bool wendigo_active,
                       float max_draw_dist = 135.0f);

    void upload_instances_gl();

    GLuint vat_tex() const { return vat_tex_; }
    GLuint vao() const { return vao_; }
    GLsizei index_count() const { return idx_count_; }
    uint32_t visible_count() const { return vis_count_; }
    uint32_t visible_tris() const { return vis_count_ * static_cast<uint32_t>(idx_count_ / 3); }
    bool any_near_cam() const { return near_cam_; }
    int32_t stampeding_count() const { return stampede_cnt_; }
    bool any_near_alert() const { return stampede_cnt_ > 0; }

private:
    void eval_spline(int spline_idx, float s_norm, Vec2& out_pos, Vec2& out_tangent) const;

    // Strict SoA layout (zero per-frame heap allocations)
    std::array<float, NUM_ANIMALS> px_{}, py_{}, pz_{};
    std::array<float, NUM_ANIMALS> spline_s_{}, lane_off_{}, yaw_{}, speed_{}, phase_{}, panic_t_{};
    std::array<uint8_t, NUM_ANIMALS> spline_id_{}, clip_{}, tier_{};

    std::array<std::array<Vec2, SPLINE_PTS>, NUM_SPLINES> splines_{};
    uint32_t frame_tick_ = 0;
    int32_t stampede_cnt_ = 0;

    GLuint vat_tex_ = 0;
    GLuint vao_ = 0, vbo_ = 0, ibo_ = 0, inst_vbo_ = 0;
    GLsizei idx_count_ = 0;

    std::vector<float> vis_insts_; // Pre-reserved NUM_ANIMALS * 4 floats
    uint32_t vis_count_ = 0;
    bool near_cam_ = false;
};

} // namespace taiga
