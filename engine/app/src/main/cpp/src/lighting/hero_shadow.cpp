#include "lighting/hero_shadow.hpp"
#include <cmath>

namespace taiga {

void HeroShadowPass::init_gl() {
    glGenTextures(1, &depth_tex_);
    glBindTexture(GL_TEXTURE_2D, depth_tex_);
    glTexStorage2D(GL_TEXTURE_2D, 1, GL_DEPTH_COMPONENT16, SHADOW_SZ, SHADOW_SZ);
    // Hardware 2x2 PCF comparison via GLSL sampler2DShadow (zero extra taps!)
    glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_MIN_FILTER, GL_LINEAR);
    glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_MAG_FILTER, GL_LINEAR);
    glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_WRAP_S, GL_CLAMP_TO_EDGE);
    glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_WRAP_T, GL_CLAMP_TO_EDGE);
    glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_COMPARE_MODE, GL_COMPARE_REF_TO_TEXTURE);
    glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_COMPARE_FUNC, GL_LEQUAL);
    glBindTexture(GL_TEXTURE_2D, 0);

    glGenFramebuffers(1, &fbo_);
    glBindFramebuffer(GL_FRAMEBUFFER, fbo_);
    glFramebufferTexture2D(GL_FRAMEBUFFER, GL_DEPTH_ATTACHMENT, GL_TEXTURE_2D, depth_tex_, 0);
    GLenum none = GL_NONE;
    glDrawBuffers(1, &none);
    glReadBuffer(GL_NONE);
    glBindFramebuffer(GL_FRAMEBUFFER, 0);
}

void HeroShadowPass::destroy_gl() {
    if (fbo_) { glDeleteFramebuffers(1, &fbo_); fbo_ = 0; }
    if (depth_tex_) { glDeleteTextures(1, &depth_tex_); depth_tex_ = 0; }
}

Mat4 HeroShadowPass::begin_pass(Vec3 rel_cam_pos, Vec3 sun_dir) {
    constexpr float HALF_SPAN = 34.0f;
    float texel = (HALF_SPAN * 2.0f) / static_cast<float>(SHADOW_SZ);
    // Project & snap in LIGHT-SPACE basis so shadow texels stay rock-solid while moving!
    Vec3 fwd = normalize3(sun_dir * -1.0f);
    Vec3 up{0.0f, 1.0f, 0.0f};
    Vec3 right = normalize3(cross3(fwd, up));
    Vec3 real_up = cross3(right, fwd);
    float su = std::floor(dot3(rel_cam_pos, right) / texel) * texel;
    float sv = std::floor(dot3(rel_cam_pos, real_up) / texel) * texel;
    float sd = std::floor(dot3(rel_cam_pos, fwd) / texel) * texel;
    Vec3 focus = right * su + real_up * sv + fwd * sd;
    Vec3 eye = focus + sun_dir * 38.0f;

    Mat4 view{};
    view.m[0] = right.x; view.m[1] = real_up.x; view.m[2] = -fwd.x; view.m[3] = 0.0f;
    view.m[4] = right.y; view.m[5] = real_up.y; view.m[6] = -fwd.y; view.m[7] = 0.0f;
    view.m[8] = right.z; view.m[9] = real_up.z; view.m[10] = -fwd.z; view.m[11] = 0.0f;
    view.m[12] = -dot3(right, eye);
    view.m[13] = -dot3(real_up, eye);
    view.m[14] = dot3(fwd, eye);
    view.m[15] = 1.0f;

    Mat4 proj = mat4_ortho(-HALF_SPAN, HALF_SPAN, -HALF_SPAN, HALF_SPAN, 2.0f, 96.0f);
    light_vp_ = mat4_mul(proj, view);

    glBindFramebuffer(GL_FRAMEBUFFER, fbo_);
    glViewport(0, 0, SHADOW_SZ, SHADOW_SZ);
    glClear(GL_DEPTH_BUFFER_BIT);
    glEnable(GL_DEPTH_TEST);
    glDepthFunc(GL_LESS);
    glDepthMask(GL_TRUE);
    glEnable(GL_POLYGON_OFFSET_FILL);
    glPolygonOffset(1.5f, 3.0f);
    return light_vp_;
}

void HeroShadowPass::end_pass() {
    glDisable(GL_POLYGON_OFFSET_FILL);
    glBindFramebuffer(GL_FRAMEBUFFER, 0);
}

} // namespace taiga
