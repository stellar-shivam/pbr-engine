#pragma once
// Focused 512x512 DEPTH16 Dynamic Shadow Atlas Strictly for 0-18m Creatures, Doors & Cabin Overhangs (~0.7ms!)
#include "core/neon_math.hpp"
#include <GLES3/gl3.h>

namespace taiga {

class HeroShadowPass {
public:
    static constexpr int SHADOW_SZ = 768;

    void init_gl();
    void destroy_gl();

    // Builds tight texel-snapped ortho shadow projection covering 18m box around player!
    Mat4 begin_pass(Vec3 rel_cam_pos, Vec3 sun_dir);
    void end_pass();

    GLuint shadow_tex() const { return depth_tex_; }
    const Mat4& light_vp() const { return light_vp_; }

private:
    GLuint fbo_ = 0;
    GLuint depth_tex_ = 0;
    Mat4 light_vp_ = Mat4::identity();
};

} // namespace taiga
