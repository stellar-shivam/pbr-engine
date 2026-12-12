#pragma once
// Skeletal Mob Rig (Hack 14.2: 128x3 RGBA16F u_boneTex) + 2-Bone Analytical IK + Wendigo Face Expressions
#include "core/neon_math.hpp"
#include "gameplay/wendigo_director.hpp"
#include "render/mesh_archetypes.hpp"
#include <GLES3/gl3.h>
#include <cstdint>
#include <vector>

namespace taiga {

struct MobInstance {
    Vec3 world_pos;
    float yaw = 0.0f;
    float walk_phase = 0.0f;
    float contact_rad = 0.95f;
    Vec2 vel{0.0f, 0.0f};
    float head_yaw = 0.0f;
    float head_pitch = 0.0f;
    float head_roll = 0.0f;
    float speed = 0.0f;
    bool alert = false;
};

struct BeastFootStepEvent {
    Vec3 pos{};
    float yaw = 0.0f;
    float side = 1.0f;
};

class SkeletalMobs {
public:
    static constexpr int MAX_MOBS = 16;
    static constexpr int BONES_PER_MOB = 6;      // 0:Torso, 1:Articulated Neck/Head, 2:FL, 3:FR, 4:HR, 5:HL
    static constexpr int WENDIGO_BONE_BASE = 48; // Bone slots 48..63 (16 articulated bones for Wendigo!)
    static constexpr int WENDIGO_BONES = 16;
    static constexpr int BONE_TEX_W = 128;

    void init_gl();
    void destroy_gl();

    void step(float dt_sec, float time_sec, const BeastTelemetry& beast, float preview_jaw_hint = 0.0f);
    void upload_bones_gl();

    GLuint bone_tex() const { return bone_tex_; }
    GLuint mesh_vao() const { return vao_; }
    GLsizei index_count() const { return idx_count_; }
    GLuint wendigo_vao() const { return w_vao_; }
    GLsizei wendigo_index_count() const { return w_idx_count_; }
    uint32_t tris_total() const {
        return static_cast<uint32_t>(mobs_.size()) * static_cast<uint32_t>(idx_count_ / 3)
             + static_cast<uint32_t>(w_idx_count_ / 3);
    }
    const std::vector<MobInstance>& mobs() const { return mobs_; }
    const Vec3& wendigo_pos() const { return w_pos_; }
    float wendigo_contact_rad() const { return 2.45f; }
    std::vector<BeastFootStepEvent> consume_step_events();

private:
    GLuint bone_tex_ = 0;
    GLuint vao_ = 0, vbo_ = 0, ibo_ = 0;
    GLsizei idx_count_ = 0;

    GLuint w_vao_ = 0, w_vbo_ = 0, w_ibo_ = 0;
    GLsizei w_idx_count_ = 0;

    std::vector<MobInstance> mobs_;
    std::vector<uint16_t> bone_f16_; // 128 bones x 3 rows x RGBA16F

    // World-locked 2-bone analytical IK foot planter state for the Wendigo
    Vec3 w_pos_{12.5f, 9.0f, 5.5f};
    Vec3 foot_cur_[2]{};
    Vec3 foot_start_[2]{};
    Vec3 foot_goal_[2]{};
    float foot_t_[2]{1.0f, 1.0f};
    int next_step_foot_ = 0;
    bool foot_ik_init_ = false;
    float breath_phase_ = 0.0f;
    float wendigo_head_roll_ = 0.0f;
    std::vector<BeastFootStepEvent> step_events_;
};

} // namespace taiga
