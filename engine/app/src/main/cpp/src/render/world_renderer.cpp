#include "render/world_renderer.hpp"
#include "world/village.hpp"
#include "render/shaders.hpp"
#include <algorithm>
#include <cmath>
#include <cstring>

namespace taiga {

namespace {
bool mat4_invert(const Mat4& mat, Mat4& out) {
    const float* m = mat.m;
    float inv[16]{};
    inv[0] = m[5]*m[10]*m[15] - m[5]*m[11]*m[14] - m[9]*m[6]*m[15] + m[9]*m[7]*m[14] + m[13]*m[6]*m[11] - m[13]*m[7]*m[10];
    inv[4] = -m[4]*m[10]*m[15] + m[4]*m[11]*m[14] + m[8]*m[6]*m[15] - m[8]*m[7]*m[14] - m[12]*m[6]*m[11] + m[12]*m[7]*m[10];
    inv[8] = m[4]*m[9]*m[15] - m[4]*m[11]*m[13] - m[8]*m[5]*m[15] + m[8]*m[7]*m[13] + m[12]*m[5]*m[11] - m[12]*m[7]*m[9];
    inv[12] = -m[4]*m[9]*m[14] + m[4]*m[10]*m[13] + m[8]*m[5]*m[14] - m[8]*m[6]*m[13] - m[12]*m[5]*m[10] + m[12]*m[6]*m[9];
    inv[1] = -m[1]*m[10]*m[15] + m[1]*m[11]*m[14] + m[9]*m[2]*m[15] - m[9]*m[3]*m[14] - m[13]*m[2]*m[11] + m[13]*m[3]*m[10];
    inv[5] = m[0]*m[10]*m[15] - m[0]*m[11]*m[14] - m[8]*m[2]*m[15] + m[8]*m[3]*m[14] + m[12]*m[2]*m[11] - m[12]*m[3]*m[10];
    inv[9] = -m[0]*m[9]*m[15] + m[0]*m[11]*m[13] + m[8]*m[1]*m[15] - m[8]*m[3]*m[13] - m[12]*m[1]*m[11] + m[12]*m[3]*m[9];
    inv[13] = m[0]*m[9]*m[14] - m[0]*m[10]*m[13] - m[8]*m[1]*m[14] + m[8]*m[2]*m[13] + m[12]*m[1]*m[10] - m[12]*m[2]*m[9];
    inv[2] = m[1]*m[6]*m[15] - m[1]*m[7]*m[14] - m[5]*m[2]*m[15] + m[5]*m[3]*m[14] + m[13]*m[2]*m[7] - m[13]*m[3]*m[6];
    inv[6] = -m[0]*m[6]*m[15] + m[0]*m[7]*m[14] + m[4]*m[2]*m[15] - m[4]*m[3]*m[14] - m[12]*m[2]*m[7] + m[12]*m[3]*m[6];
    inv[10] = m[0]*m[5]*m[15] - m[0]*m[7]*m[13] - m[4]*m[1]*m[15] + m[4]*m[3]*m[13] + m[12]*m[1]*m[7] - m[12]*m[3]*m[5];
    inv[14] = -m[0]*m[5]*m[14] + m[0]*m[6]*m[13] + m[4]*m[1]*m[14] - m[4]*m[2]*m[13] - m[12]*m[1]*m[6] + m[12]*m[2]*m[5];
    inv[3] = -m[1]*m[6]*m[11] + m[1]*m[7]*m[10] + m[5]*m[2]*m[11] - m[5]*m[3]*m[10] - m[9]*m[2]*m[7] + m[9]*m[3]*m[6];
    inv[7] = m[0]*m[6]*m[11] - m[0]*m[7]*m[10] - m[4]*m[2]*m[11] + m[4]*m[3]*m[10] + m[8]*m[2]*m[7] - m[8]*m[3]*m[6];
    inv[11] = -m[0]*m[5]*m[11] + m[0]*m[7]*m[9] + m[4]*m[1]*m[11] - m[4]*m[3]*m[9] - m[8]*m[1]*m[7] + m[8]*m[3]*m[5];
    inv[15] = m[0]*m[5]*m[10] - m[0]*m[6]*m[9] - m[4]*m[1]*m[10] + m[4]*m[2]*m[9] + m[8]*m[1]*m[6] - m[8]*m[2]*m[5];
    float det = m[0]*inv[0] + m[1]*inv[4] + m[2]*inv[8] + m[3]*inv[12];
    if (std::abs(det) < 1e-8f) return false;
    float id = 1.0f / det;
    for (int i = 0; i < 16; ++i) out.m[i] = inv[i] * id;
    return true;
}

// Lengyel's oblique near-plane clipping matrix: clips mirrored geometry cleanly along water plane with 0 shader discard!
bool mat4_oblique_near_plane(const Mat4& proj, Vec4 clip_plane_view, Mat4& out) {
    Mat4 inv_p = Mat4::identity();
    if (!mat4_invert(proj, inv_p)) return false;
    float sx = (clip_plane_view.x >= 0.0f) ? 1.0f : -1.0f;
    float sy = (clip_plane_view.y >= 0.0f) ? 1.0f : -1.0f;
    Vec4 q{
        inv_p.m[0]*sx + inv_p.m[4]*sy + inv_p.m[8]  + inv_p.m[12],
        inv_p.m[1]*sx + inv_p.m[5]*sy + inv_p.m[9]  + inv_p.m[13],
        inv_p.m[2]*sx + inv_p.m[6]*sy + inv_p.m[10] + inv_p.m[14],
        inv_p.m[3]*sx + inv_p.m[7]*sy + inv_p.m[11] + inv_p.m[15]
    };
    float pdq = clip_plane_view.x * q.x + clip_plane_view.y * q.y + clip_plane_view.z * q.z + clip_plane_view.w * q.w;
    if (pdq <= 1e-4f) return false;
    float r3q = proj.m[3]*q.x + proj.m[7]*q.y + proj.m[11]*q.z + proj.m[15]*q.w;
    float scale = (2.0f * r3q) / pdq;
    if (scale <= 0.0f) return false;
    out = proj;
    out.m[2]  = clip_plane_view.x * scale - proj.m[3];
    out.m[6]  = clip_plane_view.y * scale - proj.m[7];
    out.m[10] = clip_plane_view.z * scale - proj.m[11];
    out.m[14] = clip_plane_view.w * scale - proj.m[15];
    return true;
}
} // namespace

bool WorldRenderer::ensure_scene_fbo(int32_t w, int32_t h) {
    if (scene_fbo_ && fbo_w_ == w && fbo_h_ == h) return true;
    destroy_scene_fbo();
    glGenTextures(1, &scene_tex_);
    glBindTexture(GL_TEXTURE_2D, scene_tex_);
    glTexStorage2D(GL_TEXTURE_2D, 1, GL_RGBA8, w, h);
    glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_MIN_FILTER, GL_LINEAR);
    glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_MAG_FILTER, GL_LINEAR);
    glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_WRAP_S, GL_CLAMP_TO_EDGE);
    glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_WRAP_T, GL_CLAMP_TO_EDGE);
    glBindTexture(GL_TEXTURE_2D, 0);

    glGenRenderbuffers(1, &scene_depth_rb_);
    glBindRenderbuffer(GL_RENDERBUFFER, scene_depth_rb_);
    glRenderbufferStorage(GL_RENDERBUFFER, GL_DEPTH_COMPONENT24, w, h);
    glBindRenderbuffer(GL_RENDERBUFFER, 0);

    glGenFramebuffers(1, &scene_fbo_);
    glBindFramebuffer(GL_FRAMEBUFFER, scene_fbo_);
    glFramebufferTexture2D(GL_FRAMEBUFFER, GL_COLOR_ATTACHMENT0, GL_TEXTURE_2D, scene_tex_, 0);
    glFramebufferRenderbuffer(GL_FRAMEBUFFER, GL_DEPTH_ATTACHMENT, GL_RENDERBUFFER, scene_depth_rb_);
    GLenum ok = glCheckFramebufferStatus(GL_FRAMEBUFFER);
    glBindFramebuffer(GL_FRAMEBUFFER, 0);
    if (ok != GL_FRAMEBUFFER_COMPLETE) {
        destroy_scene_fbo();
        return false;
    }
    fbo_w_ = w;
    fbo_h_ = h;
    return true;
}

void WorldRenderer::destroy_scene_fbo() {
    if (scene_fbo_) { glDeleteFramebuffers(1, &scene_fbo_); scene_fbo_ = 0; }
    if (scene_tex_) { glDeleteTextures(1, &scene_tex_); scene_tex_ = 0; }
    if (scene_depth_rb_) { glDeleteRenderbuffers(1, &scene_depth_rb_); scene_depth_rb_ = 0; }
    fbo_w_ = 0;
    fbo_h_ = 0;
}

bool WorldRenderer::ensure_refl_fbo(int32_t w, int32_t h) {
    if (refl_fbo_) return true;
    for (GLuint* color : {&refl_tex_, &refl_history_}) {
        glGenTextures(1, color);
        glBindTexture(GL_TEXTURE_2D, *color);
        glTexStorage2D(GL_TEXTURE_2D, 1, GL_RGBA8, w, h);
        glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_MIN_FILTER, GL_LINEAR);
        glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_MAG_FILTER, GL_LINEAR);
        glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_WRAP_S, GL_CLAMP_TO_EDGE);
        glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_WRAP_T, GL_CLAMP_TO_EDGE);
    }
    has_refl_cache_ = false;
    glBindTexture(GL_TEXTURE_2D, 0);

    glGenRenderbuffers(1, &refl_depth_rb_);
    glBindRenderbuffer(GL_RENDERBUFFER, refl_depth_rb_);
    glRenderbufferStorage(GL_RENDERBUFFER, GL_DEPTH_COMPONENT16, w, h);
    glBindRenderbuffer(GL_RENDERBUFFER, 0);

    glGenFramebuffers(1, &refl_fbo_);
    glBindFramebuffer(GL_FRAMEBUFFER, refl_fbo_);
    glFramebufferTexture2D(GL_FRAMEBUFFER, GL_COLOR_ATTACHMENT0, GL_TEXTURE_2D, refl_tex_, 0);
    glFramebufferRenderbuffer(GL_FRAMEBUFFER, GL_DEPTH_ATTACHMENT, GL_RENDERBUFFER, refl_depth_rb_);
    GLenum ok = glCheckFramebufferStatus(GL_FRAMEBUFFER);
    glBindFramebuffer(GL_FRAMEBUFFER, 0);
    if (ok != GL_FRAMEBUFFER_COMPLETE) {
        destroy_refl_fbo();
        return false;
    }
    return true;
}

void WorldRenderer::destroy_refl_fbo() {
    if (refl_fbo_) { glDeleteFramebuffers(1, &refl_fbo_); refl_fbo_ = 0; }
    if (refl_tex_) { glDeleteTextures(1, &refl_tex_); refl_tex_ = 0; }
    if (refl_history_) { glDeleteTextures(1, &refl_history_); refl_history_ = 0; }
    has_refl_cache_ = false;
    if (refl_depth_rb_) { glDeleteRenderbuffers(1, &refl_depth_rb_); refl_depth_rb_ = 0; }
}

bool WorldRenderer::init(GlContext& gl_ctx, AAssetManager* asset_mgr) {
    prog_world_   = gl_ctx.compile_or_load_program("world_v101", shaders::kVS_World, shaders::kFS_World);
    prog_terrain_ = gl_ctx.compile_or_load_program("terrain_v9", shaders::kVS_World, shaders::kFS_Terrain);
    prog_cutout_  = gl_ctx.compile_or_load_program("cutout_v53", shaders::kVS_World, shaders::kFS_CutoutTwig);
    prog_depth_   = gl_ctx.compile_or_load_program("depth_v6", shaders::kVS_DepthHero, shaders::kFS_DepthEmpty);
    prog_decal_   = gl_ctx.compile_or_load_program("decal_v12", shaders::kVS_ContactDecal, shaders::kFS_ContactDecal);
    prog_sky_     = gl_ctx.compile_or_load_program("sky_v12", shaders::kVS_Fullscreen, shaders::kFS_SkyClouds);
    prog_weather_ = gl_ctx.compile_or_load_program("weather_v11", shaders::kVS_Weather, shaders::kFS_Weather);
    prog_shafts_  = gl_ctx.compile_or_load_program("shafts_v5", shaders::kVS_SunShafts, shaders::kFS_SunShafts);
    prog_post_    = gl_ctx.compile_or_load_program("post_v5", shaders::kVS_Fullscreen, shaders::kFS_PostMotion);
    prog_hud_     = gl_ctx.compile_or_load_program("hud_v8", shaders::kVS_Hud, shaders::kFS_Hud);
    glGenVertexArrays(1, &empty_vao_);
    meshes_.init_gl(asset_mgr);
    scratch_inst_.reserve(8192);
    scratch_decals_.reserve(512);

    auto init_world_locs = [](GLuint prog, WorldLocs& L) {
        if (!prog) return;
        glUseProgram(prog);
        L.viewProj       = glGetUniformLocation(prog, "u_viewProj");
        L.lightVP        = glGetUniformLocation(prog, "u_lightVP");
        L.camPos         = glGetUniformLocation(prog, "u_camPos");
        L.originXZ       = glGetUniformLocation(prog, "u_originXZ");
        L.terrainSnap    = glGetUniformLocation(prog, "u_terrainSnap");
        L.heightClip     = glGetUniformLocation(prog, "u_heightClip");
        L.lutPhase       = glGetUniformLocation(prog, "u_lutPhase");
        L.sunDir         = glGetUniformLocation(prog, "u_sunDir");
        L.sunCol         = glGetUniformLocation(prog, "u_sunCol");
        L.shSky          = glGetUniformLocation(prog, "u_shSky");
        L.shGround       = glGetUniformLocation(prog, "u_shGround");
        L.shBounce       = glGetUniformLocation(prog, "u_shBounce");
        L.skyTopCol      = glGetUniformLocation(prog, "u_skyTopCol");
        L.horizonCol     = glGetUniformLocation(prog, "u_horizonCol");
        L.time           = glGetUniformLocation(prog, "u_time");
        L.windMul        = glGetUniformLocation(prog, "u_windMul");
        L.moveSpd        = glGetUniformLocation(prog, "u_moveSpd");
        L.biomeRow       = glGetUniformLocation(prog, "u_biomeRow");
        L.boneBase       = glGetUniformLocation(prog, "u_boneBase");
        L.boneStride     = glGetUniformLocation(prog, "u_boneStride");
        L.beastPos       = glGetUniformLocation(prog, "u_beastPos");
        L.splashes       = glGetUniformLocation(prog, "u_splashes");
        L.splashAge      = glGetUniformLocation(prog, "u_splashAge");
        L.minPixRad      = glGetUniformLocation(prog, "u_minPixRad");
        L.windOffset     = glGetUniformLocation(prog, "u_windOffset");
        L.weatherVec     = glGetUniformLocation(prog, "u_weatherVec");
        L.exposure       = glGetUniformLocation(prog, "u_exposure");
        L.casc[0]        = glGetUniformLocation(prog, "u_casc0");
        L.casc[1]        = glGetUniformLocation(prog, "u_casc1");
        L.casc[2]        = glGetUniformLocation(prog, "u_casc2");
        L.casc[3]        = glGetUniformLocation(prog, "u_casc3");
        L.cascPrev[0]    = glGetUniformLocation(prog, "u_cascPrev0");
        L.cascPrev[1]    = glGetUniformLocation(prog, "u_cascPrev1");
        L.cascPrev[2]    = glGetUniformLocation(prog, "u_cascPrev2");
        L.cascPrev[3]    = glGetUniformLocation(prog, "u_cascPrev3");
        L.cascSlot       = glGetUniformLocation(prog, "u_cascSlot");
        L.reflBounds     = glGetUniformLocation(prog, "u_reflBounds");
        L.reflPrevVP     = glGetUniformLocation(prog, "u_reflPrevVP");
        L.reflMix        = glGetUniformLocation(prog, "u_reflMix");
        L.reflVP         = glGetUniformLocation(prog, "u_reflVP");
        L.reflPlaneY     = glGetUniformLocation(prog, "u_reflPlaneY");
        L.reflFade       = glGetUniformLocation(prog, "u_reflFade");
        L.cellLightCount = glGetUniformLocation(prog, "u_cellLightCount");
        L.cellLightsPos  = glGetUniformLocation(prog, "u_cellLightsPos");
        L.cellLightsCol  = glGetUniformLocation(prog, "u_cellLightsCol");
        L.flashDir       = glGetUniformLocation(prog, "u_flashDir");
        L.passMode       = glGetUniformLocation(prog, "u_passMode");
        L.pomOn          = glGetUniformLocation(prog, "u_pomOn");
        L.simplePass     = glGetUniformLocation(prog, "u_simplePass");
        L.lodScale       = glGetUniformLocation(prog, "u_lodScale");
        L.coldSnap       = glGetUniformLocation(prog, "u_coldSnap");
        L.furShell       = glGetUniformLocation(prog, "u_furShell");
        L.stickTuning0   = glGetUniformLocation(prog, "u_stickTuning0");
        L.stickTuning1   = glGetUniformLocation(prog, "u_stickTuning1");
        L.aoTuning0      = glGetUniformLocation(prog, "u_aoTuning0");
        L.aoTuning1      = glGetUniformLocation(prog, "u_aoTuning1");
        L.windTuning0    = glGetUniformLocation(prog, "u_windTuning0");
        L.windTuning1    = glGetUniformLocation(prog, "u_windTuning1");
        L.vmModel        = glGetUniformLocation(prog, "u_vmModel");
        glUniform1i(glGetUniformLocation(prog, "u_pbrArray"), 0);
        glUniform1i(glGetUniformLocation(prog, "u_casc3d"), 1);
        glUniform1i(glGetUniformLocation(prog, "u_noiseLut"), 2);
        glUniform1i(glGetUniformLocation(prog, "u_reflMap"), 3);
        glUniform1i(glGetUniformLocation(prog, "u_heroShadow"), 4);
        glUniform1i(glGetUniformLocation(prog, "u_heightMap"), 5);
        glUniform1i(glGetUniformLocation(prog, "u_dataRam"), 6);
        glUniform1i(glGetUniformLocation(prog, "u_biomeLut"), 7);
        glUniform1i(glGetUniformLocation(prog, "u_boneTex"), 8);
        glUniform1i(glGetUniformLocation(prog, "u_reflHistory"), 9);
    };
    init_world_locs(prog_world_, uW_);
    init_world_locs(prog_terrain_, uT_);
    if (prog_cutout_) {
        glUseProgram(prog_cutout_);
        uC_.viewProj   = glGetUniformLocation(prog_cutout_, "u_viewProj");
        uC_.camPos     = glGetUniformLocation(prog_cutout_, "u_camPos");
        uC_.originXZ   = glGetUniformLocation(prog_cutout_, "u_originXZ");
        uC_.sunDir     = glGetUniformLocation(prog_cutout_, "u_sunDir");
        uC_.sunCol     = glGetUniformLocation(prog_cutout_, "u_sunCol");
        uC_.shSky      = glGetUniformLocation(prog_cutout_, "u_shSky");
        uC_.skyTopCol  = glGetUniformLocation(prog_cutout_, "u_skyTopCol");
        uC_.horizonCol = glGetUniformLocation(prog_cutout_, "u_horizonCol");
        uC_.passMode   = glGetUniformLocation(prog_cutout_, "u_passMode");
        uC_.time       = glGetUniformLocation(prog_cutout_, "u_time");
        uC_.windMul    = glGetUniformLocation(prog_cutout_, "u_windMul");
        uC_.biomeRow   = glGetUniformLocation(prog_cutout_, "u_biomeRow");
        uC_.exposure   = glGetUniformLocation(prog_cutout_, "u_exposure");
        uC_.casc0      = glGetUniformLocation(prog_cutout_, "u_casc0");
        uC_.cascSlot0  = glGetUniformLocation(prog_cutout_, "u_cascSlot0");
        uC_.fogRange   = glGetUniformLocation(prog_cutout_, "u_fogRange");
        uC_.lodScale   = glGetUniformLocation(prog_cutout_, "u_lodScale");
        uC_.windTuning0 = glGetUniformLocation(prog_cutout_, "u_windTuning0");
        uC_.windTuning1 = glGetUniformLocation(prog_cutout_, "u_windTuning1");
        uC_.leafTuning0 = glGetUniformLocation(prog_cutout_, "u_leafTuning0");
        uC_.leafTuning1 = glGetUniformLocation(prog_cutout_, "u_leafTuning1");
        glUniform1i(glGetUniformLocation(prog_cutout_, "u_twigCutoutTex"), 0);
        glUniform1i(glGetUniformLocation(prog_cutout_, "u_casc3d"), 1);
        glUniform1i(glGetUniformLocation(prog_cutout_, "u_pbrArray"), 2);
        glUniform1i(glGetUniformLocation(prog_cutout_, "u_heightMap"), 5);
        glUniform1i(glGetUniformLocation(prog_cutout_, "u_dataRam"), 6);
        glUniform1i(glGetUniformLocation(prog_cutout_, "u_biomeLut"), 7);
        glUniform1i(glGetUniformLocation(prog_cutout_, "u_boneTex"), 8);
    }
    if (prog_depth_) {
        glUseProgram(prog_depth_);
        uD_.lightVP    = glGetUniformLocation(prog_depth_, "u_lightVP");
        uD_.originXZ   = glGetUniformLocation(prog_depth_, "u_originXZ");
        uD_.isMob      = glGetUniformLocation(prog_depth_, "u_isMob");
        uD_.boneBase   = glGetUniformLocation(prog_depth_, "u_boneBase");
        uD_.boneStride = glGetUniformLocation(prog_depth_, "u_boneStride");
        glUniform1i(glGetUniformLocation(prog_depth_, "u_dataRam"), 0);
        glUniform1i(glGetUniformLocation(prog_depth_, "u_boneTex"), 1);
    }
    if (prog_decal_) {
        glUseProgram(prog_decal_);
        uDec_.viewProj   = glGetUniformLocation(prog_decal_, "u_viewProj");
        uDec_.camPos     = glGetUniformLocation(prog_decal_, "u_camPos");
        uDec_.originXZ   = glGetUniformLocation(prog_decal_, "u_originXZ");
        uDec_.heightClip = glGetUniformLocation(prog_decal_, "u_heightClip");
        uDec_.decalMode  = glGetUniformLocation(prog_decal_, "u_decalMode");
        uDec_.sunDir     = glGetUniformLocation(prog_decal_, "u_sunDir");
        uDec_.sunCol     = glGetUniformLocation(prog_decal_, "u_sunCol");
        uDec_.shSky      = glGetUniformLocation(prog_decal_, "u_shSky");
        uDec_.decalStrength = glGetUniformLocation(prog_decal_, "u_decalStrength");
        glUniform1i(glGetUniformLocation(prog_decal_, "u_heightMap"), 5);
    }
    if (prog_sky_) {
        glUseProgram(prog_sky_);
        uS_.invViewProj = glGetUniformLocation(prog_sky_, "u_invViewProj");
        uS_.camPos      = glGetUniformLocation(prog_sky_, "u_camPos");
        uS_.sunDir      = glGetUniformLocation(prog_sky_, "u_sunDir");
        uS_.sunCol      = glGetUniformLocation(prog_sky_, "u_sunCol");
        uS_.shSky       = glGetUniformLocation(prog_sky_, "u_shSky");
        uS_.windOffset  = glGetUniformLocation(prog_sky_, "u_windOffset");
        uS_.cloudCover  = glGetUniformLocation(prog_sky_, "u_cloudCover");
        uS_.aurora      = glGetUniformLocation(prog_sky_, "u_aurora");
        uS_.exposure    = glGetUniformLocation(prog_sky_, "u_exposure");
        uS_.cloudTuning0 = glGetUniformLocation(prog_sky_, "u_cloudTuning0");
        uS_.cloudTuning1 = glGetUniformLocation(prog_sky_, "u_cloudTuning1");
        glUniform1i(glGetUniformLocation(prog_sky_, "u_skyLut"), 0);
        glUniform1i(glGetUniformLocation(prog_sky_, "u_noiseLut"), 1);
    }
    if (prog_weather_) {
        glUseProgram(prog_weather_);
        uWe_.viewProj = glGetUniformLocation(prog_weather_, "u_viewProj");
        uWe_.camPos   = glGetUniformLocation(prog_weather_, "u_camPos");
        uWe_.camFwd   = glGetUniformLocation(prog_weather_, "u_camFwd");
        uWe_.camRight = glGetUniformLocation(prog_weather_, "u_camRight");
        uWe_.campPos  = glGetUniformLocation(prog_weather_, "u_campPos");
        uWe_.camVel   = glGetUniformLocation(prog_weather_, "u_camVel");
        uWe_.splashes = glGetUniformLocation(prog_weather_, "u_splashes");
        uWe_.splashAge = glGetUniformLocation(prog_weather_, "u_splashAge");
        uWe_.sunDir   = glGetUniformLocation(prog_weather_, "u_sunDir");
        uWe_.sunCol   = glGetUniformLocation(prog_weather_, "u_sunCol");
        uWe_.exposure = glGetUniformLocation(prog_weather_, "u_exposure");
        uWe_.casc0    = glGetUniformLocation(prog_weather_, "u_casc0");
        uWe_.cascSlot0 = glGetUniformLocation(prog_weather_, "u_cascSlot0");
        uWe_.time     = glGetUniformLocation(prog_weather_, "u_time");
        uWe_.partMode = glGetUniformLocation(prog_weather_, "u_partMode");
        uWe_.coldAmt  = glGetUniformLocation(prog_weather_, "u_coldAmt");
        uWe_.shSky    = glGetUniformLocation(prog_weather_, "u_shSky");
        uWe_.cabinSmoke = glGetUniformLocation(prog_weather_, "u_cabinSmoke");
        glUniform1i(glGetUniformLocation(prog_weather_, "u_casc3d"), 1);
    }
    if (prog_shafts_) {
        glUseProgram(prog_shafts_);
        uSh_.viewProj   = glGetUniformLocation(prog_shafts_, "u_invViewProj");
        uSh_.camPos     = glGetUniformLocation(prog_shafts_, "u_camPos");
        uSh_.sunDir     = glGetUniformLocation(prog_shafts_, "u_sunDir");
        uSh_.sunCol     = glGetUniformLocation(prog_shafts_, "u_sunCol");
        uSh_.casc0      = glGetUniformLocation(prog_shafts_, "u_casc0");
        uSh_.cascSlot0  = glGetUniformLocation(prog_shafts_, "u_cascSlot0");
        uSh_.exposure   = glGetUniformLocation(prog_shafts_, "u_exposure");
        uSh_.windOffset = glGetUniformLocation(prog_shafts_, "u_windOffset");
        glUniform1i(glGetUniformLocation(prog_shafts_, "u_casc3d"), 1);
        glUniform1i(glGetUniformLocation(prog_shafts_, "u_noiseLut"), 2);
    }
    if (prog_post_) {
        glUseProgram(prog_post_);
        uPost_.reprojMat = glGetUniformLocation(prog_post_, "u_reprojMat");
        uPost_.blurScale = glGetUniformLocation(prog_post_, "u_blurScale");
        uPost_.beastFocus = glGetUniformLocation(prog_post_, "u_beastFocus");
        uPost_.time      = glGetUniformLocation(prog_post_, "u_time");
        glUniform1i(glGetUniformLocation(prog_post_, "u_sceneTex"), 0);
    }
    if (prog_hud_) {
        glUseProgram(prog_hud_);
        uHud_.isFlying    = glGetUniformLocation(prog_hud_, "u_isFlying");
        uHud_.pomOn       = glGetUniformLocation(prog_hud_, "u_pomOn");
        uHud_.flashOn     = glGetUniformLocation(prog_hud_, "u_flashOn");
        uHud_.menuOpen    = glGetUniformLocation(prog_hud_, "u_menuOpen");
        uHud_.blurLevel   = glGetUniformLocation(prog_hud_, "u_blurLevel");
        uHud_.flashMode   = glGetUniformLocation(prog_hud_, "u_flashMode");
        uHud_.raysOn      = glGetUniformLocation(prog_hud_, "u_raysOn");
        uHud_.reflOn      = glGetUniformLocation(prog_hud_, "u_reflOn");
        uHud_.lodLevel    = glGetUniformLocation(prog_hud_, "u_lodLevel");
        uHud_.showStats   = glGetUniformLocation(prog_hud_, "u_showStats");
        uHud_.timeMode    = glGetUniformLocation(prog_hud_, "u_timeMode");
        uHud_.weatherIdx  = glGetUniformLocation(prog_hud_, "u_weatherIdx");
        uHud_.biomeIdx    = glGetUniformLocation(prog_hud_, "u_biomeIdx");
        uHud_.statFps     = glGetUniformLocation(prog_hud_, "u_statFps");
        uHud_.statTrisK   = glGetUniformLocation(prog_hud_, "u_statTrisK");
        uHud_.statPixelsK = glGetUniformLocation(prog_hud_, "u_statPixelsK");
        uHud_.statDraws   = glGetUniformLocation(prog_hud_, "u_statDraws");
        uHud_.survHud0    = glGetUniformLocation(prog_hud_, "u_survHud0");
        uHud_.survHud1    = glGetUniformLocation(prog_hud_, "u_survHud1");
        uHud_.haulingOn   = glGetUniformLocation(prog_hud_, "u_haulingOn");
    }
    glUseProgram(0);
    has_prev_cam_ = false;
    return prog_world_ != 0 && prog_cutout_ != 0 && prog_sky_ != 0;
}

void WorldRenderer::destroy() {
    destroy_scene_fbo();
    destroy_refl_fbo();
    auto del = [](GLuint& p) { if (p) { glDeleteProgram(p); p = 0; } };
    del(prog_world_); del(prog_terrain_); del(prog_cutout_); del(prog_depth_); del(prog_decal_);
    del(prog_sky_); del(prog_weather_); del(prog_shafts_); del(prog_post_); del(prog_hud_);
    if (empty_vao_) { glDeleteVertexArrays(1, &empty_vao_); empty_vao_ = 0; }
    has_prev_cam_ = false;
    meshes_.destroy_gl();
}

void WorldRenderer::pack_instances_to_ram(const CullOutput& cull, const OriginState& origin, PakAssetStore& pak) {
    uint32_t ram_slot = 0;
    auto write_ram = [&](int32_t seed, float h, float lean, float crown, float yaw, float fall_angle = 0.0f) -> float {
        constexpr uint32_t kMaxSlots = PakAssetStore::DATA_RAM_W * PakAssetStore::DATA_RAM_H;
        uint32_t slot = (ram_slot < kMaxSlots) ? ram_slot++ : (kMaxSlots - 1u);
        uint16_t* dst = &data_ram_cpu_[slot * 4u];
        uint16_t seed_lo = static_cast<uint16_t>((seed * 73) & 0xFFu);
        uint16_t fall_hi = static_cast<uint16_t>(clampf(std::round(fall_angle * (255.0f / 1.70f)), 0.0f, 255.0f));
        dst[0] = seed_lo | (fall_hi << 8u);
        // Six steps per metre fit 42.5 m in the shared world/depth height byte.
        uint16_t hq = static_cast<uint16_t>(clampf(std::round(h * 6.0f), 0.0f, 255.0f));
        uint16_t lq = static_cast<uint16_t>(clampf(std::round(lean / 0.0012f + 128.0f), 0.0f, 255.0f));
        dst[1] = hq | (lq << 8u);
        float y_norm = std::fmod(std::fmod(yaw, 6.2831853f) + 6.2831853f, 6.2831853f);
        uint16_t yq = static_cast<uint16_t>(clampf(std::round(y_norm / 0.02464f), 0.0f, 255.0f));
        uint16_t cq = static_cast<uint16_t>(clampf(std::round(crown * 20.0f), 1.0f, 255.0f));
        dst[2] = yq | (cq << 8u);
        dst[3] = 1;
        return static_cast<float>(slot);
    };

    auto upload_list = [&](const StaticInstancedMesh& m, const std::vector<RenderInstItem>& items, bool use_crown) {
        if (items.empty()) return;
        scratch_inst_.resize(items.size() * 4u);
        for (size_t i = 0; i < items.size(); ++i) {
            const auto& it = items[i];
            scratch_inst_[i * 4u + 0] = it.rx;
            scratch_inst_[i * 4u + 1] = it.y;
            scratch_inst_[i * 4u + 2] = it.rz;
            scratch_inst_[i * 4u + 3] = write_ram(it.seed, it.height, it.lean, use_crown ? it.crown_r : it.r, it.yaw, it.fall_angle);
        }
        MeshArchetypeStore::upload_inst_data(m, scratch_inst_.data(), static_cast<uint32_t>(items.size()));
    };

    upload_list(meshes_.trunk_sdf, cull.trunks, false);
    upload_list(meshes_.lod0_trunk_3d, cull.trunks_3d, true);
    upload_list(meshes_.lod0_core, cull.lod0_cores, true);
    upload_list(meshes_.lod0_twig_card, cull.lod0_fringe_cutout, true);
    upload_list(meshes_.lod1_crown, cull.lod1, true);
    upload_list(meshes_.lod2_spire, cull.lod2, true);
    upload_list(meshes_.rock_voronoi, cull.rocks, true);
    upload_list(meshes_.camp_bevel, cull.camps, true);
    upload_list(meshes_.water_disc, cull.waters, true);

    {
        float tw_inst[4] = {
            HeightClipmap::TOWER_X - origin.origin_x,
            HeightClipmap::TOWER_BASE_Y,
            HeightClipmap::TOWER_Z - origin.origin_z,
            write_ram(701, 1.0f, 0.0f, 1.0f, 0.0f)
        };
        MeshArchetypeStore::upload_inst_data(meshes_.watchtower_mesh, tw_inst, 1u);

        float br_inst[4] = {
            HeightClipmap::BRIDGE_X - origin.origin_x,
            HeightClipmap::RIVER_Y,
            HeightClipmap::bridge_center_z() - origin.origin_z,
            write_ram(702, 1.0f, 0.0f, 1.0f, HeightClipmap::bridge_yaw())
        };
        MeshArchetypeStore::upload_inst_data(meshes_.bridge_mesh, br_inst, 1u);

        float cb_inst[4] = {
            HeightClipmap::CABIN_X - origin.origin_x,
            HeightClipmap::CABIN_BASE_Y,
            HeightClipmap::CABIN_Z - origin.origin_z,
            write_ram(703, 1.0f, 0.0f, 1.0f, 0.0f)
        };
        MeshArchetypeStore::upload_inst_data(meshes_.cabin_mesh, cb_inst, 1u);
        // The village shares the cabin's identity transform in data RAM.
        float town[4] = {village::X-origin.origin_x, village::Y, village::Z-origin.origin_z, cb_inst[3]};
        MeshArchetypeStore::upload_inst_data(meshes_.village_mesh, town, 1u);
    }

    auto upload_shadow_list = [&](GLuint inst_vbo, const std::vector<RenderInstItem>& items, bool use_crown) {
        if (items.empty() || !inst_vbo) return;
        scratch_inst_.resize(items.size() * 4u);
        for (size_t i = 0; i < items.size(); ++i) {
            const auto& it = items[i];
            scratch_inst_[i * 4u + 0] = it.rx;
            scratch_inst_[i * 4u + 1] = it.y;
            scratch_inst_[i * 4u + 2] = it.rz;
            scratch_inst_[i * 4u + 3] = write_ram(it.seed, it.height, it.lean, use_crown ? it.crown_r : it.r, it.yaw, it.fall_angle);
        }
        MeshArchetypeStore::upload_inst_vbo(inst_vbo, scratch_inst_.data(), static_cast<uint32_t>(items.size()));
    };
    upload_shadow_list(meshes_.shadow_tree_inst_vbo, cull.shadow_trees, true);
    upload_shadow_list(meshes_.shadow_rock_inst_vbo, cull.shadow_rocks, true);

    if (!cull.grass_rel.empty()) {
        size_t g_cnt = std::min<size_t>(cull.grass_rel.size(), 4096u);
        glBindBuffer(GL_ARRAY_BUFFER, meshes_.grass_inst_vbo);
        glBufferSubData(GL_ARRAY_BUFFER, 0, g_cnt * sizeof(GrassInstance), cull.grass_rel.data());
        glBindBuffer(GL_ARRAY_BUFFER, 0);
    }
    pak.upload_data_ram(data_ram_cpu_);
}

void WorldRenderer::pack_coop_props(const OriginState& origin, const CoopSurvivalSystem* coop, PakAssetStore& pak) {
    dynamic_board_cnt_ = 0;
    dynamic_marker_cnt_ = 0;
    dynamic_carcass_cnt_ = 0;
    dynamic_mate_cnt_ = 0;
    if (!coop) return;

    uint32_t ram_slot = PakAssetStore::DATA_RAM_W * 15u; // Dedicated top row (slots 3840..4095)
    auto write_prop_ram = [&](int32_t seed, float yaw) -> float {
        constexpr uint32_t kMax = PakAssetStore::DATA_RAM_W * PakAssetStore::DATA_RAM_H;
        uint32_t slot = (ram_slot < kMax) ? ram_slot++ : (kMax - 1u);
        uint16_t* dst = &data_ram_cpu_[slot * 4u];
        dst[0] = static_cast<uint16_t>((seed * 73) & 0xFFu);
        dst[1] = 8u | (128u << 8u);
        float y_norm = std::fmod(std::fmod(yaw, 6.2831853f) + 6.2831853f, 6.2831853f);
        uint16_t yq = static_cast<uint16_t>(clampf(std::round(y_norm / 0.02464f), 0.0f, 255.0f));
        dst[2] = yq | (20u << 8u);
        dst[3] = 1;
        return static_cast<float>(slot);
    };

    const CabinState& cb = coop->cabin();
    float b_inst[16]{};
    static constexpr float kWinYaw[4] = {0.0f, 1.570796f, 1.570796f, 0.0f};
    for (int w = 0; w < 4; ++w) {
        if (cb.window_boards[w] == 0) continue;
        Vec3 wp = coop->cabin_window_world(w);
        b_inst[dynamic_board_cnt_ * 4u + 0] = wp.x - origin.origin_x;
        b_inst[dynamic_board_cnt_ * 4u + 1] = wp.y;
        b_inst[dynamic_board_cnt_ * 4u + 2] = wp.z - origin.origin_z;
        b_inst[dynamic_board_cnt_ * 4u + 3] = write_prop_ram(800 + w, kWinYaw[w]);
        dynamic_board_cnt_++;
    }
    if (dynamic_board_cnt_ > 0) MeshArchetypeStore::upload_inst_data(meshes_.window_board_mesh, b_inst, dynamic_board_cnt_);

    scratch_inst_.clear();
    for (const auto& m : coop->markers()) {
        if (!m.active || dynamic_marker_cnt_ >= 64u) continue;
        scratch_inst_.push_back(m.pos.x - origin.origin_x);
        scratch_inst_.push_back(m.pos.y);
        scratch_inst_.push_back(m.pos.z - origin.origin_z);
        scratch_inst_.push_back(write_prop_ram(m.kind == MarkerKind::FakeWendigoBlaze ? 911 : (m.lit ? 905 : 901), m.yaw));
        dynamic_marker_cnt_++;
    }
    if (dynamic_marker_cnt_ > 0) MeshArchetypeStore::upload_inst_data(meshes_.marker_mesh, scratch_inst_.data(), dynamic_marker_cnt_);

    scratch_inst_.clear();
    for (const auto& c : coop->carcasses()) {
        if (!c.active || dynamic_carcass_cnt_ >= 16u) continue;
        scratch_inst_.push_back(c.pos.x - origin.origin_x);
        scratch_inst_.push_back(c.pos.y);
        scratch_inst_.push_back(c.pos.z - origin.origin_z);
        scratch_inst_.push_back(write_prop_ram(940, c.yaw));
        dynamic_carcass_cnt_++;
    }
    if (dynamic_carcass_cnt_ > 0) MeshArchetypeStore::upload_inst_data(meshes_.carcass_mesh, scratch_inst_.data(), dynamic_carcass_cnt_);

    float p_inst[16]{};
    const auto& pls = coop->players();
    for (int i = 1; i < CoopSurvivalSystem::MAX_PLAYERS; ++i) {
        if (!pls[i].alive) continue;
        p_inst[dynamic_mate_cnt_ * 4u + 0] = pls[i].pos.x - origin.origin_x;
        p_inst[dynamic_mate_cnt_ * 4u + 1] = pls[i].pos.y + (pls[i].downed ? 0.15f : 0.0f);
        p_inst[dynamic_mate_cnt_ * 4u + 2] = pls[i].pos.z - origin.origin_z;
        p_inst[dynamic_mate_cnt_ * 4u + 3] = write_prop_ram(960 + i, pls[i].yaw);
        dynamic_mate_cnt_++;
    }
    if (dynamic_mate_cnt_ > 0) MeshArchetypeStore::upload_inst_data(meshes_.survivor_mesh, p_inst, dynamic_mate_cnt_);
    pak.upload_data_ram(data_ram_cpu_);
}

void WorldRenderer::render_frame(int32_t view_w, int32_t view_h, float yaw, float pitch, float time_sec,
                                 const OriginState& origin, const CellStreamer& /*streamer*/,
                                 const HeightClipmap& hclip, const Cascaded3DLightMap& c3d,
                                 HeroShadowPass& hero_shadow, const WeatherSkySystem& weather,
                                 const SkeletalMobs& mobs, PakAssetStore& pak,
                                 const CullOutput& cull, const std::vector<LocalLightInject>& lights,
                                 const EngineSettings& cfg, const std::vector<FootprintInst>& footprints,
                                 Vec3 flash_dir, Vec3 camp_world_pos, uint32_t frame_idx, Vec4 cam_vel,
                                 float beast_shake, const Vec4 splashes[4], const Vec4* splash_age, float cam_roll, float beast_terror,
                                 const WildlifeVatSystem* wildlife, const CoopSurvivalSystem* coop) {
    if (!cull.deadband_hit) pack_instances_to_ram(cull, origin, pak);
    pack_coop_props(origin, coop, pak);

    const AtmosphereState& atmo = weather.state();
    float aspect = static_cast<float>(view_w) / std::max(1.0f, static_cast<float>(view_h));
    Mat4 view = mat4_look(origin.rel_pos, yaw, pitch);
    if (std::abs(cam_roll) > 1e-4f) {
        Mat4 rz = Mat4::identity();
        float cr = std::cos(cam_roll), sr = std::sin(cam_roll);
        rz.m[0] = cr; rz.m[1] = sr;
        rz.m[4] = -sr; rz.m[5] = cr;
        view = mat4_mul(rz, view);
    }
    Mat4 proj = mat4_persp(cfg.fov_deg * (3.14159265f / 180.0f), aspect, 0.3f, 540.0f);
    Mat4 vp = mat4_mul(proj, view);
    Mat4 inv_vp = Mat4::identity();
    mat4_invert(vp, inv_vp);

    uint32_t draws = 0;
    village_tris_ = 0;
    float wind_mul = ((weather.state().particle_intensity > 0.5f) ? 2.6f : 1.0f) * cfg.wind_mul;

    // -------------------------------------------------------------------------
    // PASS 1: Ultra-Focused 768x768 Hero Dynamic Shadow Pass (28m behind .. 40m ahead!)
    // -------------------------------------------------------------------------
    Vec3 shadow_focus = origin.rel_pos + Vec3{std::sin(yaw) * 6.0f, 0.0f, -std::cos(yaw) * 6.0f};
    Mat4 light_vp = hero_shadow.begin_pass(shadow_focus, atmo.sun_dir);
    if (atmo.sun_dir.y > 0.02f) {
    glUseProgram(prog_depth_);
    glUniformMatrix4fv(uD_.lightVP, 1, GL_FALSE, light_vp.m);
    glUniform2f(uD_.originXZ, origin.origin_x, origin.origin_z);
    glActiveTexture(GL_TEXTURE0); glBindTexture(GL_TEXTURE_2D, pak.data_ram());
    glActiveTexture(GL_TEXTURE1); glBindTexture(GL_TEXTURE_2D, mobs.bone_tex());

    glEnable(GL_CULL_FACE); glCullFace(GL_BACK);
    glUniform1f(uD_.isMob, 0.0f);
    if (cfg.tree_shadow_on && !cull.shadow_trees.empty()) {
        glDisable(GL_CULL_FACE); // shadow sprays are two-sided
        glBindVertexArray(meshes_.shadow_core_vao);
        glDrawElementsInstanced(GL_TRIANGLES, meshes_.shadow_tree.index_count, GL_UNSIGNED_SHORT, nullptr,
                                static_cast<GLsizei>(cull.shadow_trees.size()));
        draws++;
        glEnable(GL_CULL_FACE);
    }
    if (!cull.shadow_rocks.empty()) {
        glBindVertexArray(meshes_.shadow_rock_vao);
        glDrawElementsInstanced(GL_TRIANGLES, meshes_.rock_voronoi.index_count, GL_UNSIGNED_SHORT, nullptr,
                                static_cast<GLsizei>(cull.shadow_rocks.size()));
        draws++;
    }
    if (!cull.camps.empty()) {
        glBindVertexArray(meshes_.camp_bevel.vao);
        glDrawElementsInstanced(GL_TRIANGLES, meshes_.camp_bevel.index_count, GL_UNSIGNED_SHORT, nullptr, static_cast<GLsizei>(cull.camps.size()));
        draws++;
    }
    if (std::hypot(static_cast<float>(origin.world_x) - HeightClipmap::TOWER_X,
                   static_cast<float>(origin.world_z) - HeightClipmap::TOWER_Z) < 42.0f) {
        glBindVertexArray(meshes_.shadow_tower_vao);
        glDrawElementsInstanced(GL_TRIANGLES, meshes_.watchtower_mesh.index_count, GL_UNSIGNED_SHORT, nullptr, 1);
        draws++;
    }
    if (std::hypot(static_cast<float>(origin.world_x) - HeightClipmap::BRIDGE_X,
                   static_cast<float>(origin.world_z) - HeightClipmap::bridge_center_z()) < 42.0f) {
        glBindVertexArray(meshes_.shadow_bridge_vao);
        glDrawElementsInstanced(GL_TRIANGLES, meshes_.bridge_mesh.index_count, GL_UNSIGNED_SHORT, nullptr, 1);
        draws++;
    }
    if (std::hypot(static_cast<float>(origin.world_x) - HeightClipmap::CABIN_X,
                   static_cast<float>(origin.world_z) - HeightClipmap::CABIN_Z) < 42.0f) {
        glBindVertexArray(meshes_.shadow_cabin_vao);
        glDrawElementsInstanced(GL_TRIANGLES, meshes_.cabin_mesh.index_count, GL_UNSIGNED_SHORT, nullptr, 1);
        draws++;
    }
    if (std::abs(origin.world_x-village::X) < 62 && std::abs(origin.world_z-village::Z) < 73) {
        glBindVertexArray(meshes_.shadow_village_vao);
        glDrawElementsInstanced(GL_TRIANGLES, meshes_.village_mesh.index_count, GL_UNSIGNED_SHORT, nullptr, 1);
        village_tris_ += meshes_.village_mesh.tris_per_inst;
        draws++;
    }
    glDisable(GL_CULL_FACE);
    if (!mobs.mobs().empty()) {
        glUniform1f(uD_.isMob, 1.0f);
        glUniform1i(uD_.boneBase, 0);
        glUniform1i(uD_.boneStride, SkeletalMobs::BONES_PER_MOB);
        glBindVertexArray(mobs.mesh_vao());
        glDrawElementsInstanced(GL_TRIANGLES, mobs.index_count(), GL_UNSIGNED_SHORT, nullptr, static_cast<GLsizei>(mobs.mobs().size()));
        draws++;
    }
    if (mobs.wendigo_vao() && mobs.wendigo_index_count() > 0) {
        glUniform1f(uD_.isMob, 1.0f);
        glUniform1i(uD_.boneBase, SkeletalMobs::WENDIGO_BONE_BASE);
        glUniform1i(uD_.boneStride, SkeletalMobs::WENDIGO_BONES);
        glBindVertexArray(mobs.wendigo_vao());
        glDrawElementsInstanced(GL_TRIANGLES, mobs.wendigo_index_count(), GL_UNSIGNED_SHORT, nullptr, 1);
        draws++;
    }
    }
    hero_shadow.end_pass();

    // -------------------------------------------------------------------------
    // PASS 2: Solid Opaque HSR World FIRST (with shared helper + quarter-res Planar Water Mirror FBO!)
    // -------------------------------------------------------------------------
    float snap_x = std::floor(origin.rel_pos.x / 16.0f) * 16.0f, snap_z = std::floor(origin.rel_pos.z / 16.0f) * 16.0f;
    const float fog_end = std::min(atmo.fog_end, 248.0f);
    const float fog_start = std::min(atmo.fog_start, fog_end - 1.0f);
    float sp_arr[16]{};
    if (splashes) {
        for (int i = 0; i < 4; ++i) {
            sp_arr[i * 4 + 0] = splashes[i].x - origin.origin_x;
            sp_arr[i * 4 + 1] = splashes[i].y;
            sp_arr[i * 4 + 2] = splashes[i].z - origin.origin_z;
            sp_arr[i * 4 + 3] = splashes[i].w;
        }
    }
    Vec4 sa = splash_age ? *splash_age : Vec4{0.25f, 0.25f, 0.25f, 0.25f};
    int lc = static_cast<int>(std::min<size_t>(4, lights.size()));
    float lpos[16]{}, lcol[16]{};
    for (int i = 0; i < lc; ++i) {
        lpos[i * 4 + 0] = lights[i].wx - origin.origin_x; lpos[i * 4 + 1] = lights[i].wy;
        lpos[i * 4 + 2] = lights[i].wz - origin.origin_z; lpos[i * 4 + 3] = 1.0f / (lights[i].radius * lights[i].radius);
        bool is_spot = (cfg.flash_active && i == 2);
        lcol[i * 4 + 0] = lights[i].r; lcol[i * 4 + 1] = lights[i].g; lcol[i * 4 + 2] = lights[i].b;
        lcol[i * 4 + 3] = is_spot ? 2.0f : 1.0f;
    }
    auto upload_world_common = [&](GLuint prog, const WorldLocs& L) {
        if (!prog) return;
        glUseProgram(prog);
        glUniformMatrix4fv(L.lightVP, 1, GL_FALSE, light_vp.m);
        glUniform2f(L.originXZ, origin.origin_x, origin.origin_z);
        glUniform2f(L.terrainSnap, snap_x, snap_z);
        glUniform3f(L.heightClip, hclip.min_x(), hclip.min_z(), hclip.inv_span());
        glUniform2f(L.lutPhase, origin.lut_phase.x, origin.lut_phase.y);
        glUniform3f(L.sunDir, atmo.sun_dir.x, atmo.sun_dir.y, atmo.sun_dir.z);
        glUniform3f(L.sunCol, atmo.sun_col.x, atmo.sun_col.y, atmo.sun_col.z);
        glUniform3f(L.shSky, atmo.sh_sky.x, atmo.sh_sky.y, atmo.sh_sky.z);
        glUniform3f(L.shGround, atmo.sh_ground.x, atmo.sh_ground.y, atmo.sh_ground.z);
        glUniform3f(L.shBounce, atmo.sh_bounce.x, atmo.sh_bounce.y, atmo.sh_bounce.z);
        glUniform3f(L.skyTopCol, atmo.sky_top.x, atmo.sky_top.y, atmo.sky_top.z);
        glUniform3f(L.horizonCol, atmo.horizon_col.x, atmo.horizon_col.y, atmo.horizon_col.z);
        glUniform1f(L.time, time_sec);
        glUniform1f(L.windMul, wind_mul);
        glUniform1f(L.moveSpd, cam_vel.w);
        glUniform1i(L.biomeRow, atmo.biome_row);
        glUniform1i(L.boneBase, 0);
        glUniform1i(L.boneStride, SkeletalMobs::BONES_PER_MOB);
        glUniform4f(L.beastPos, mobs.wendigo_pos().x - origin.origin_x, mobs.wendigo_pos().y, mobs.wendigo_pos().z - origin.origin_z, beast_shake);
        glUniform4fv(L.splashes, 4, sp_arr);
        glUniform4f(L.splashAge, sa.x, sa.y, sa.z, sa.w);
        glUniform2f(L.windOffset, atmo.cloud_wind_offset.x, atmo.cloud_wind_offset.y);
        glUniform4f(L.weatherVec, atmo.cloud_cover, atmo.wetness, fog_start, fog_end);
        glUniform4f(L.coldSnap, cfg.stat_cold_snap, atmo.snow_accum, atmo.light_glare, cfg.frozen_river ? 1.0f : 0.0f);
        glUniform1f(L.exposure, atmo.cpu_exposure * cfg.exposure_mul);
        for (int i = 0; i < 4; ++i) {
            const auto& sp = c3d.cascade(i);
            const auto& psp = c3d.prev_cascade(i);
            glUniform4f(L.casc[i], sp.min_x - origin.origin_x, sp.min_z - origin.origin_z, sp.inv_span, sp.inv_span);
            glUniform4f(L.cascPrev[i], psp.min_x - origin.origin_x, psp.min_z - origin.origin_z, psp.inv_span, c3d.blend_t(i));
        }
        glUniform4f(L.cascSlot,
                    static_cast<float>(c3d.cur_slot(0) * 4),
                    static_cast<float>(c3d.cur_slot(1) * 4),
                    static_cast<float>(c3d.cur_slot(2) * 4),
                    static_cast<float>(c3d.cur_slot(3) * 4));
        glUniform4f(L.reflBounds,
                    pak.refl_min_x() - origin.origin_x, pak.refl_min_z() - origin.origin_z,
                    1.0f / PakAssetStore::REFL_SPAN, 1.0f / PakAssetStore::REFL_SPAN);
        glUniform1i(L.cellLightCount, lc);
        glUniform4fv(L.cellLightsPos, 4, lpos);
        glUniform4fv(L.cellLightsCol, 4, lcol);
        glUniform3f(L.flashDir, flash_dir.x, flash_dir.y, flash_dir.z);
        glUniform4f(L.stickTuning0, cfg.stick_uv_x, cfg.stick_uv_y, cfg.stick_width, cfg.stick_height);
        glUniform4f(L.stickTuning1, cfg.stick_ao, cfg.stick_frost, cfg.stick_bright, cfg.stick_collar);
        glUniform4f(L.aoTuning0, cfg.ao_vertex, cfg.ao_cavity, cfg.ao_canopy, cfg.ao_canopy_floor);
        glUniform4f(L.aoTuning1, cfg.ao_bounce, cfg.ao_decal, 0.0f, 0.0f);
        glUniform4f(L.windTuning0, cfg.wind_sway, cfg.wind_gust, cfg.wind_flutter, cfg.wind_jitter);
        glUniform4f(L.windTuning1, cfg.wind_freq, cfg.wind_height, 0.0f, 0.0f);
    };
    upload_world_common(prog_terrain_, uT_);
    upload_world_common(prog_world_, uW_);

    // Bind Fragment Taps (0..4) + Vertex Tables (5..8)
    glActiveTexture(GL_TEXTURE0); glBindTexture(GL_TEXTURE_2D_ARRAY, pak.pbr_array());
    glActiveTexture(GL_TEXTURE1); glBindTexture(GL_TEXTURE_2D_ARRAY, c3d.texture());
    glActiveTexture(GL_TEXTURE2); glBindTexture(GL_TEXTURE_2D, pak.noise_lut());
    glActiveTexture(GL_TEXTURE3); glBindTexture(GL_TEXTURE_2D, pak.refl_map());
    glActiveTexture(GL_TEXTURE4); glBindTexture(GL_TEXTURE_2D, hero_shadow.shadow_tex());
    glActiveTexture(GL_TEXTURE5); glBindTexture(GL_TEXTURE_2D, hclip.texture());
    glActiveTexture(GL_TEXTURE6); glBindTexture(GL_TEXTURE_2D, pak.data_ram());
    glActiveTexture(GL_TEXTURE7); glBindTexture(GL_TEXTURE_2D, pak.biome_lut());
    glActiveTexture(GL_TEXTURE8); glBindTexture(GL_TEXTURE_2D, mobs.bone_tex());

    auto draw_inst = [&](const StaticInstancedMesh& m, size_t cnt) {
        if (cnt == 0) return;
        glBindVertexArray(m.vao);
        glDrawElementsInstanced(GL_TRIANGLES, m.index_count, GL_UNSIGNED_SHORT, nullptr, static_cast<GLsizei>(cnt));
        draws++;
    };

    float fx = std::sin(yaw), fz = -std::cos(yaw);
    auto draw_opaque_world = [&](const Mat4& pass_vp, Vec3 pass_cam, float pix_h, bool is_refl_pass) {
        glUseProgram(prog_world_);
        glUniformMatrix4fv(uW_.viewProj, 1, GL_FALSE, pass_vp.m);
        glUniform3f(uW_.camPos, pass_cam.x, pass_cam.y, pass_cam.z);
        glUniform1f(uW_.minPixRad, 0.65f / pix_h);
        glUniform1f(uW_.pomOn, (!is_refl_pass && cfg.pom_enabled) ? 1.0f : 0.0f);
        glUniform1f(uW_.simplePass, is_refl_pass ? 1.0f : 0.0f);
        glUniform1f(uW_.lodScale, cfg.lod_scale());
        glUniform1f(uW_.furShell, 0.0f);

        // Front-to-back opaque ordering + hardware backface culling on verified CCW closed geometry for Mali Early-Z!
        glEnable(GL_CULL_FACE); glCullFace(GL_BACK);
        glUniform1f(uW_.passMode, 1.0f);
        if (!is_refl_pass && cfg.tree_trunk_on) draw_inst(meshes_.lod0_trunk_3d, cull.trunks_3d.size());
        if (!is_refl_pass) draw_inst(meshes_.camp_bevel, cull.camps.size());
        if (!is_refl_pass) draw_inst(meshes_.rock_voronoi, cull.rocks.size());
        Vec4 fplanes[6]; extract_frustum_planes(pass_vp, fplanes);
        // Keep the existing streaming radii, then cull against this pass (including mirrors).
        auto visible_landmark = [&](float x, float z, float radius, float halfWidth, float bottom, float top) {
            const float dx = static_cast<float>(origin.world_x) - x;
            const float dz = static_cast<float>(origin.world_z) - z;
            if (dx * dx + dz * dz >= radius * radius) return false;
            x -= origin.origin_x;
            z -= origin.origin_z;
            return test_aabb_frustum({x - halfWidth, bottom, z - halfWidth},
                                     {x + halfWidth, top, z + halfWidth}, fplanes);
        };
        if (visible_landmark(village::X, village::Z, 178.0f, 43.0f, 2.0f, 35.0f)) {
            draw_inst(meshes_.village_mesh, 1u);
            village_tris_ += meshes_.village_mesh.tris_per_inst;
        }
        if (visible_landmark(HeightClipmap::TOWER_X, HeightClipmap::TOWER_Z, 320.0f, 6.0f,
                             HeightClipmap::TOWER_BASE_Y - 4.0f, HeightClipmap::TOWER_BASE_Y + 18.0f * HeightClipmap::TOWER_Y_SCALE)) {
            draw_inst(meshes_.watchtower_mesh, 1u);
        }
        if (visible_landmark(HeightClipmap::BRIDGE_X, HeightClipmap::bridge_center_z(), 260.0f, 18.0f,
                             HeightClipmap::RIVER_Y - 4.0f, HeightClipmap::RIVER_Y + 9.0f)) {
            draw_inst(meshes_.bridge_mesh, 1u);
        }
        if (visible_landmark(HeightClipmap::CABIN_X, HeightClipmap::CABIN_Z, 260.0f, 5.0f,
                             HeightClipmap::CABIN_BASE_Y - 1.0f, HeightClipmap::CABIN_BASE_Y + 7.0f)) {
            draw_inst(meshes_.cabin_mesh, 1u);
            if (!is_refl_pass && dynamic_board_cnt_ > 0) draw_inst(meshes_.window_board_mesh, dynamic_board_cnt_);
        }
        if (!is_refl_pass && dynamic_marker_cnt_ > 0) draw_inst(meshes_.marker_mesh, dynamic_marker_cnt_);
        if (!is_refl_pass && dynamic_carcass_cnt_ > 0) draw_inst(meshes_.carcass_mesh, dynamic_carcass_cnt_);
        if (!is_refl_pass && dynamic_mate_cnt_ > 0) draw_inst(meshes_.survivor_mesh, dynamic_mate_cnt_);
        if (cfg.tree_core_on) draw_inst(meshes_.lod0_core, cull.lod0_cores.size());

        glUniform1f(uW_.passMode, 0.0f);
        // Consecutive visible ranges share one draw. Never bridge a culled gap.
        auto draw_ranges = [&](GLuint vao, const auto& ranges, auto visible) {
            GLsizei first = 0, count = 0;
            glBindVertexArray(vao);
            auto flush = [&]() {
                if (!count) return;
                glDrawElements(GL_TRIANGLES, count, GL_UNSIGNED_SHORT,
                               reinterpret_cast<const void*>(first * sizeof(uint16_t)));
                ++draws;
                first += count;
                count = 0;
            };
            for (const auto& range : ranges) {
                if (visible(range)) count += range.index_count;
                else {
                    flush();
                    first += range.index_count;
                }
            }
            flush();
        };
        auto draw_terrain = [&](int lo, int hi) {
            draw_ranges(meshes_.terrain_batch.vao, meshes_.terrain_sectors, [&](const TerrainSectorMesh& ts) {
                if (ts.level < lo || ts.level > hi) return false;
                Vec3 mn{snap_x + (ts.sx < 0 ? -ts.max_r : 0.0f), -25.0f, snap_z + (ts.sz < 0 ? -ts.max_r : 0.0f)};
                Vec3 mx{snap_x + (ts.sx > 0 ? ts.max_r : 0.0f), 45.0f, snap_z + (ts.sz > 0 ? ts.max_r : 0.0f)};
                return test_aabb_frustum(mn, mx, fplanes);
            });
        };
        if (prog_terrain_) {
            glUseProgram(prog_terrain_);
            glUniformMatrix4fv(uT_.viewProj, 1, GL_FALSE, pass_vp.m);
            glUniform3f(uT_.camPos, pass_cam.x, pass_cam.y, pass_cam.z);
            glUniform1f(uT_.pomOn, (!is_refl_pass && cfg.pom_enabled) ? 1.0f : 0.0f);
            glUniform1f(uT_.simplePass, is_refl_pass ? 1.0f : 0.0f);
            glUniform1f(uT_.passMode, 0.0f);
        }
        draw_terrain(is_refl_pass ? 1 : 0, 1);

        if (is_refl_pass) {
            glUseProgram(prog_world_);
            glUniform1f(uW_.passMode, 1.0f);
            if (cfg.tree_lod1_on) draw_inst(meshes_.lod1_crown, cull.lod1.size());
        }

        if (prog_terrain_) glUseProgram(prog_terrain_);
        else { glUseProgram(prog_world_); glUniform1f(uW_.passMode, 0.0f); }
        draw_terrain(2, is_refl_pass ? 2 : 4);

        glUseProgram(prog_world_);
        glUniform1f(uW_.passMode, 1.0f);

        glDisable(GL_CULL_FACE);
        if (cfg.tree_sdf_on) draw_inst(meshes_.trunk_sdf, cull.trunks.size());

        glEnable(GL_CULL_FACE); glCullFace(GL_BACK);
        if (!is_refl_pass && !mobs.mobs().empty()) {
            glUniform1f(uW_.passMode, 4.0f);
            glUniform1i(uW_.boneBase, 0);
            glUniform1i(uW_.boneStride, SkeletalMobs::BONES_PER_MOB);
            glBindVertexArray(mobs.mesh_vao());
            glDrawElementsInstanced(GL_TRIANGLES, mobs.index_count(), GL_UNSIGNED_SHORT, nullptr, static_cast<GLsizei>(mobs.mobs().size()));
            draws++;
        }
        if (!is_refl_pass && mobs.wendigo_vao() && mobs.wendigo_index_count() > 0) {
            glUniform1f(uW_.passMode, 4.0f);
            glUniform1i(uW_.boneBase, SkeletalMobs::WENDIGO_BONE_BASE);
            glUniform1i(uW_.boneStride, SkeletalMobs::WENDIGO_BONES);
            glBindVertexArray(mobs.wendigo_vao());
            glDrawElementsInstanced(GL_TRIANGLES, mobs.wendigo_index_count(), GL_UNSIGNED_SHORT, nullptr, 1);
            draws++;
        }
        if (!is_refl_pass && wildlife && wildlife->visible_count() > 0 && wildlife->vao()) {
            glUniform1f(uW_.passMode, 6.0f);
            glActiveTexture(GL_TEXTURE8); glBindTexture(GL_TEXTURE_2D, wildlife->vat_tex());
            glBindVertexArray(wildlife->vao());
            glDrawElementsInstanced(GL_TRIANGLES, wildlife->index_count(), GL_UNSIGNED_SHORT, nullptr, static_cast<GLsizei>(wildlife->visible_count()));
            glBindTexture(GL_TEXTURE_2D, mobs.bone_tex());
            draws++;
        }
        // Adaptive mobile-friendly shell fur pass: disabled by default on mobile (fur_enabled=false) to save 12 discard draws!
        const int num_shells = (!cfg.fur_enabled || cfg.thermal_rung >= 2) ? 0 : ((cfg.thermal_rung == 1) ? 8 : 12);
        if (!is_refl_pass && num_shells > 0) {
            bool mob_near = false;
            for (const auto& mb : mobs.mobs()) {
                if (std::hypot(mb.world_pos.x - static_cast<float>(origin.world_x),
                               mb.world_pos.z - static_cast<float>(origin.world_z)) < 15.0f) {
                    mob_near = true;
                    break;
                }
            }
            bool wendigo_near = mobs.wendigo_vao() && mobs.wendigo_index_count() > 0 &&
                std::hypot(mobs.wendigo_pos().x - static_cast<float>(origin.world_x),
                           mobs.wendigo_pos().z - static_cast<float>(origin.world_z)) < 18.0f;
            bool wild_near = wildlife && wildlife->visible_count() > 0 && wildlife->vao() && wildlife->any_near_cam();
            if (mob_near || wendigo_near || wild_near) {
                for (int si = 1; si <= num_shells; ++si) {
                    float sh = static_cast<float>(si) / static_cast<float>(num_shells);
                    glUniform1f(uW_.furShell, sh);
                    if (mob_near) {
                        glUniform1f(uW_.passMode, 4.0f);
                        glUniform1i(uW_.boneBase, 0);
                        glUniform1i(uW_.boneStride, SkeletalMobs::BONES_PER_MOB);
                        glBindVertexArray(mobs.mesh_vao());
                        glDrawElementsInstanced(GL_TRIANGLES, mobs.index_count(), GL_UNSIGNED_SHORT, nullptr, static_cast<GLsizei>(mobs.mobs().size()));
                        draws++;
                    }
                    if (wendigo_near) {
                        glUniform1f(uW_.passMode, 4.0f);
                        glUniform1i(uW_.boneBase, SkeletalMobs::WENDIGO_BONE_BASE);
                        glUniform1i(uW_.boneStride, SkeletalMobs::WENDIGO_BONES);
                        glBindVertexArray(mobs.wendigo_vao());
                        glDrawElementsInstanced(GL_TRIANGLES, mobs.wendigo_index_count(), GL_UNSIGNED_SHORT, nullptr, 1);
                        draws++;
                    }
                    if (wild_near) {
                        glUniform1f(uW_.passMode, 6.0f);
                        glActiveTexture(GL_TEXTURE8); glBindTexture(GL_TEXTURE_2D, wildlife->vat_tex());
                        glBindVertexArray(wildlife->vao());
                        glDrawElementsInstanced(GL_TRIANGLES, wildlife->index_count(), GL_UNSIGNED_SHORT, nullptr, static_cast<GLsizei>(wildlife->visible_count()));
                        glBindTexture(GL_TEXTURE_2D, mobs.bone_tex());
                        draws++;
                    }
                }
                glUniform1f(uW_.furShell, 0.0f);
            }
        }
        glDisable(GL_CULL_FACE);

        if (!is_refl_pass) {
            glUniform1f(uW_.passMode, 2.0f);
            draw_ranges(meshes_.horizon_batch.vao, meshes_.horizon_wedges, [&](const HorizonWedgeMesh& hw) {
                return hw.dir_x * fx + hw.dir_z * fz > -0.25f;
            });
        }

        if (!is_refl_pass && !cull.grass_rel.empty()) {
            glUniform1f(uW_.passMode, 3.0f);
            glBindVertexArray(meshes_.grass_vao);
            glDrawElementsInstanced(GL_TRIANGLES, meshes_.grass_idx_count, GL_UNSIGNED_SHORT, nullptr,
                                    static_cast<GLsizei>(std::min<size_t>(cull.grass_rel.size(), 4096u)));
            draws++;
        }
    };

    // Quarter-Res Shore Planar Reflection Pass (256x128 RGBA8 + oblique clip + invalidated depth!)
    float d_river = HeightClipmap::river_perp_dist(static_cast<float>(origin.world_x), static_cast<float>(origin.world_z))
                  - HeightClipmap::river_half_width(static_cast<float>(origin.world_x));
    float water_plane_y = HeightClipmap::RIVER_Y;
    if (!cull.waters.empty() && origin.world_y >= cull.waters[0].y + 0.1f &&
        (cull.waters[0].dist < 11.0f || d_river >= 68.0f)) {
        water_plane_y = cull.waters[0].y;
    }
    bool near_water = (!cull.waters.empty() || d_river < 135.0f);
    float dist_to_water = (water_plane_y == HeightClipmap::RIVER_Y || cull.waters.empty()) ? d_river : cull.waters[0].dist;
    float max_water_d = (water_plane_y == HeightClipmap::RIVER_Y) ? 135.0f : 52.0f;
    float fade_span = (water_plane_y == HeightClipmap::RIVER_Y) ? 30.0f : 14.0f;
    float dist_fade = clampf((max_water_d - dist_to_water) / fade_span, 0.0f, 1.0f);
    float alt_fade = clampf((static_cast<float>(origin.world_y) - water_plane_y - 0.15f) / 1.35f, 0.0f, 1.0f);
    float refl_fade = (cfg.refl_on && near_water) ? (dist_fade * alt_fade) : 0.0f;
    Mat4 refl_std_vp = vp;
    bool refl_ok = false;
    bool water_in_view = false;
    if (refl_fade > 0.01f) {
        Vec4 main_planes[6];
        extract_frustum_planes(vp, main_planes);
        for (const auto& wi : cull.waters) {
            if (test_aabb_frustum({wi.rx - wi.r, wi.y - 0.5f, wi.rz - wi.r},
                                  {wi.rx + wi.r, wi.y + 0.5f, wi.rz + wi.r}, main_planes)) {
                water_in_view = true;
                break;
            }
        }
        if (!water_in_view && d_river < 135.0f) {
            float rcz = HeightClipmap::river_center_z(static_cast<float>(origin.world_x)) - origin.origin_z;
            water_in_view = test_aabb_frustum(
                {origin.rel_pos.x - 135.0f, HeightClipmap::RIVER_Y - 0.8f, rcz - 28.0f},
                {origin.rel_pos.x + 135.0f, HeightClipmap::RIVER_Y + 0.8f, rcz + 28.0f}, main_planes);
        }
    }
    // Keep each color buffer paired with its own reflection camera.
    if (!water_in_view || refl_origin_x_ != origin.origin_x || refl_origin_z_ != origin.origin_z)
        has_refl_cache_ = false;
    if (water_in_view && ensure_refl_fbo(320, 148)) {
        const bool compatible = has_refl_cache_ && std::abs(water_plane_y - refl_cached_y_) < 0.01f;
        const bool need_refl = !compatible || frame_idx - refl_frame_ >= 4u
            || std::abs(origin.rel_pos.y - refl_cached_pos_.y) > 0.65f
            || std::hypot(origin.rel_pos.x - refl_cached_pos_.x, origin.rel_pos.z - refl_cached_pos_.z) > 0.65f
            || std::abs(yaw - refl_cached_yaw_) > 0.08f || std::abs(pitch - refl_cached_pitch_) > 0.08f;
        if (!need_refl) {
            refl_std_vp = refl_cached_vp_;
            refl_ok = true;
        } else {
        Vec3 refl_cam{origin.rel_pos.x, 2.0f * water_plane_y - origin.rel_pos.y, origin.rel_pos.z};
        Mat4 refl_view = mat4_look(refl_cam, yaw, -pitch);
        refl_std_vp = mat4_mul(proj, refl_view);
        Mat4 refl_inv_vp = Mat4::identity(), inv_rv = Mat4::identity(), obl_proj = proj;
        if (mat4_invert(refl_std_vp, refl_inv_vp) && mat4_invert(refl_view, inv_rv)) {
            Vec4 pw{0.0f, 1.0f, 0.0f, -(water_plane_y - 0.06f)};
            Vec4 p_view{
                inv_rv.m[0]*pw.x + inv_rv.m[1]*pw.y + inv_rv.m[2]*pw.z  + inv_rv.m[3]*pw.w,
                inv_rv.m[4]*pw.x + inv_rv.m[5]*pw.y + inv_rv.m[6]*pw.z  + inv_rv.m[7]*pw.w,
                inv_rv.m[8]*pw.x + inv_rv.m[9]*pw.y + inv_rv.m[10]*pw.z + inv_rv.m[11]*pw.w,
                inv_rv.m[12]*pw.x + inv_rv.m[13]*pw.y + inv_rv.m[14]*pw.z + inv_rv.m[15]*pw.w
            };
            if (mat4_oblique_near_plane(proj, p_view, obl_proj)) {
                Mat4 refl_obl_vp = mat4_mul(obl_proj, refl_view);
                // Never sample the attachment being written, even on a skipped water path.
                glActiveTexture(GL_TEXTURE9);
                glBindTexture(GL_TEXTURE_2D, pak.refl_map());
                glActiveTexture(GL_TEXTURE0);
                glBindFramebuffer(GL_FRAMEBUFFER, refl_fbo_);
                std::swap(refl_tex_, refl_history_);
                glFramebufferTexture2D(GL_FRAMEBUFFER, GL_COLOR_ATTACHMENT0, GL_TEXTURE_2D, refl_tex_, 0);
                glViewport(0, 0, 320, 148);
                glClearColor(atmo.horizon_col.x, atmo.horizon_col.y, atmo.horizon_col.z, 1.0f);
                glClear(GL_COLOR_BUFFER_BIT | GL_DEPTH_BUFFER_BIT);
                glDisable(GL_BLEND); glDisable(GL_CULL_FACE);

                // Sky behind mirror first (GL_ALWAYS with standard projection so clouds & horizon aurora match!)
                glEnable(GL_DEPTH_TEST); glDepthFunc(GL_ALWAYS); glDepthMask(GL_FALSE);
                glUseProgram(prog_sky_);
                glUniformMatrix4fv(uS_.invViewProj, 1, GL_FALSE, refl_inv_vp.m);
                glUniform3f(uS_.camPos, refl_cam.x, refl_cam.y, refl_cam.z);
                glUniform3f(uS_.sunDir, atmo.sun_dir.x, atmo.sun_dir.y, atmo.sun_dir.z);
                glUniform3f(uS_.sunCol, atmo.sun_col.x, atmo.sun_col.y, atmo.sun_col.z);
                glUniform3f(uS_.shSky, atmo.sh_sky.x, atmo.sh_sky.y, atmo.sh_sky.z);
                glUniform2f(uS_.windOffset, atmo.cloud_wind_offset.x * cfg.cloud_speed, atmo.cloud_wind_offset.y * cfg.cloud_speed);
                glUniform1f(uS_.cloudCover, atmo.cloud_cover);
                glUniform1f(uS_.aurora, atmo.cloud_cover > 0.8f ? 0.0f : atmo.night_aurora);
                glUniform1f(uS_.exposure, atmo.cpu_exposure);
                glUniform4f(uS_.cloudTuning0, cfg.cloud_scale, cfg.cloud_shape, cfg.cloud_cover_bias, cfg.cloud_sun_lit);
                glUniform4f(uS_.cloudTuning1, cfg.cloud_contrast, cfg.cloud_warmth, cfg.cloud_shade, 0.0f);
                glActiveTexture(GL_TEXTURE0); glBindTexture(GL_TEXTURE_2D, weather.sky_lut_tex());
                glActiveTexture(GL_TEXTURE1); glBindTexture(GL_TEXTURE_2D, pak.noise_lut());
                glBindVertexArray(empty_vao_); glDrawArrays(GL_TRIANGLES, 0, 3); draws++;

                // Clipped inverted world geometry (re-bind fragment textures after sky pass!)
                glDepthFunc(GL_LESS); glDepthMask(GL_TRUE);
                glActiveTexture(GL_TEXTURE0); glBindTexture(GL_TEXTURE_2D_ARRAY, pak.pbr_array());
                glActiveTexture(GL_TEXTURE1); glBindTexture(GL_TEXTURE_2D_ARRAY, c3d.texture());
                glActiveTexture(GL_TEXTURE2); glBindTexture(GL_TEXTURE_2D, pak.noise_lut());
                draw_opaque_world(refl_obl_vp, refl_cam, 148.0f, true);

                const GLenum disc_r[1] = {GL_DEPTH_ATTACHMENT};
                glInvalidateFramebuffer(GL_FRAMEBUFFER, 1, disc_r);
                refl_ok = true;
                // Fast camera motion and plane switches need a fresh image, not a trail.
                refl_blend_ = compatible && frame_idx - refl_frame_ == 4u
                    && std::abs(yaw - refl_cached_yaw_) < 0.08f && std::abs(pitch - refl_cached_pitch_) < 0.08f
                    && std::abs(origin.rel_pos.y - refl_cached_pos_.y) < 1.25f
                    && std::hypot(origin.rel_pos.x - refl_cached_pos_.x, origin.rel_pos.z - refl_cached_pos_.z) < 1.25f;
                refl_history_pos_ = refl_cached_pos_;
                refl_history_vp_ = refl_cached_vp_;
                refl_frame_ = frame_idx;
                refl_origin_x_ = origin.origin_x;
                refl_origin_z_ = origin.origin_z;
                has_refl_cache_ = true;
                refl_cached_vp_ = refl_std_vp;
                refl_cached_y_ = water_plane_y;
                refl_cached_pos_ = origin.rel_pos;
                refl_cached_yaw_ = yaw;
                refl_cached_pitch_ = pitch;
            }
        }
        }
    }

    // Compute screen-space Monster Focus UV for Adrenaline Tunnel Vision blur!
    Vec4 beast_focus{0.5f, 0.5f, aspect, 0.0f};
    float tunnel_amt = clampf((beast_terror - 0.48f) / 0.46f, 0.0f, 1.0f) * (cfg.blur_level > 0 ? 1.0f : 0.0f);
    if (tunnel_amt > 0.02f) {
        Vec3 b_head{mobs.wendigo_pos().x - origin.origin_x, mobs.wendigo_pos().y + 4.95f, mobs.wendigo_pos().z - origin.origin_z};
        Vec4 bc{
            vp.m[0]*b_head.x + vp.m[4]*b_head.y + vp.m[8]*b_head.z  + vp.m[12],
            vp.m[1]*b_head.x + vp.m[5]*b_head.y + vp.m[9]*b_head.z  + vp.m[13],
            vp.m[2]*b_head.x + vp.m[6]*b_head.y + vp.m[10]*b_head.z + vp.m[14],
            vp.m[3]*b_head.x + vp.m[7]*b_head.y + vp.m[11]*b_head.z + vp.m[15]
        };
        if (bc.w > 0.25f) {
            float sx = (bc.x / bc.w) * 0.5f + 0.5f;
            float sy = (bc.y / bc.w) * 0.5f + 0.5f;
            float in_view = clampf(1.0f - std::max(std::abs(sx - 0.5f), std::abs(sy - 0.5f)) * 1.15f, 0.0f, 1.0f);
            beast_focus.x = 0.5f + (sx - 0.5f) * in_view;
            beast_focus.y = 0.5f + (sy - 0.5f) * in_view;
        }
        beast_focus.w = tunnel_amt;
    }

    // Bind main scene framebuffer & render main world (skip offscreen FBO unless blur or tunnel is visibly active!)
    bool cam_moving = has_prev_cam_ && (std::abs(yaw - prev_yaw_) > 0.008f || std::abs(pitch - prev_pitch_) > 0.008f
        || std::hypot(cam_vel.x, cam_vel.y, cam_vel.z) > 2.2f || prev_ox_ != origin.origin_x || prev_oz_ != origin.origin_z);
    bool use_fbo = (prog_post_ != 0) && ((cfg.blur_strength() >= 0.05f && cam_moving) || tunnel_amt > 0.04f) && ensure_scene_fbo(view_w, view_h);
    glBindFramebuffer(GL_FRAMEBUFFER, use_fbo ? scene_fbo_ : 0);
    glViewport(0, 0, view_w, view_h);
    glClearColor(atmo.horizon_col.x, atmo.horizon_col.y, atmo.horizon_col.z, 1.0f);
    glClear(GL_COLOR_BUFFER_BIT | GL_DEPTH_BUFFER_BIT);
    glEnable(GL_DEPTH_TEST); glDepthFunc(GL_LESS); glDepthMask(GL_TRUE);
    glDisable(GL_BLEND); glDisable(GL_CULL_FACE);

    glUseProgram(prog_world_);
    glUniform1f(uW_.reflPlaneY, refl_ok ? water_plane_y : -9999.0f);
    glUniform1f(uW_.reflFade, refl_ok ? refl_fade : 0.0f);
    const bool blendMirror = refl_ok && refl_blend_ && frame_idx - refl_frame_ < 3u;
    glUniform1f(uW_.reflMix, blendMirror ? 0.25f * float(frame_idx - refl_frame_ + 1u) : 1.0f);
    // Approximate reflection parallax for scenery beyond the water surface.
    // Correct only translation. Each frame keeps its original view rotation.
    auto uploadMirror = [&](GLint loc, Mat4 m, Vec3 pos) {
        Vec3 delta = origin.rel_pos - pos;
        for (int i=0; i<4; ++i)
            m.m[12+i] -= 0.70f * (m.m[i]*delta.x - m.m[4+i]*delta.y + m.m[8+i]*delta.z);
        glUniformMatrix4fv(loc, 1, GL_FALSE, m.m);
    };
    if (refl_ok) uploadMirror(uW_.reflVP, refl_std_vp, refl_cached_pos_);
    if (blendMirror) uploadMirror(uW_.reflPrevVP, refl_history_vp_, refl_history_pos_);
    draw_opaque_world(vp, origin.rel_pos, std::max(360.0f, static_cast<float>(view_h)), false);

    // -------------------------------------------------------------------------
    // PASS 3: All cutout crowns
    // -------------------------------------------------------------------------
    if (!cull.lod0_fringe_cutout.empty() || !cull.lod1.empty() || !cull.lod2.empty()) {
        glDisable(GL_SAMPLE_ALPHA_TO_COVERAGE);
        glUseProgram(prog_cutout_);
        glUniformMatrix4fv(uC_.viewProj, 1, GL_FALSE, vp.m);
        glUniform3f(uC_.camPos, origin.rel_pos.x, origin.rel_pos.y, origin.rel_pos.z);
        glUniform2f(uC_.originXZ, origin.origin_x, origin.origin_z);
        glUniform3f(uC_.sunDir, atmo.sun_dir.x, atmo.sun_dir.y, atmo.sun_dir.z);
        glUniform3f(uC_.sunCol, atmo.sun_col.x, atmo.sun_col.y, atmo.sun_col.z);
        glUniform3f(uC_.shSky, atmo.sh_sky.x, atmo.sh_sky.y, atmo.sh_sky.z);
        glUniform3f(uC_.skyTopCol, atmo.sky_top.x, atmo.sky_top.y, atmo.sky_top.z);
        glUniform3f(uC_.horizonCol, atmo.horizon_col.x, atmo.horizon_col.y, atmo.horizon_col.z);
        glUniform1f(uC_.passMode, 1.0f);
        glUniform1f(uC_.time, time_sec);
        glUniform1f(uC_.windMul, wind_mul);
        glUniform1i(uC_.biomeRow, atmo.biome_row);
        glUniform1f(uC_.exposure, atmo.cpu_exposure * cfg.exposure_mul);
        const auto& sp0 = c3d.cascade(0);
        glUniform4f(uC_.casc0, sp0.min_x - origin.origin_x, sp0.min_z - origin.origin_z, sp0.inv_span, sp0.inv_span);
        glUniform1f(uC_.cascSlot0, static_cast<float>(c3d.cur_slot(0) * 4));
        glUniform2f(uC_.fogRange, fog_start, fog_end);
        glUniform1f(uC_.lodScale, cfg.lod_scale());
        glUniform4f(uC_.windTuning0, cfg.wind_sway, cfg.wind_gust, cfg.wind_flutter, cfg.wind_jitter);
        glUniform4f(uC_.windTuning1, cfg.wind_freq, cfg.wind_height, 0.0f, 0.0f);
        glUniform4f(uC_.leafTuning0, cfg.leaf_uv_x, cfg.leaf_uv_y, cfg.leaf_alpha, cfg.leaf_snow);
        glUniform4f(uC_.leafTuning1, cfg.leaf_bright, cfg.leaf_wrap, 0.0f, 0.0f);
        glActiveTexture(GL_TEXTURE0); glBindTexture(GL_TEXTURE_2D, pak.twig_cutout());
        glActiveTexture(GL_TEXTURE1); glBindTexture(GL_TEXTURE_2D_ARRAY, c3d.texture());
        if (cfg.tree_twig_on) draw_inst(meshes_.lod0_twig_card, cull.lod0_fringe_cutout.size());
        if (cfg.tree_lod1_on) draw_inst(meshes_.lod1_crown, cull.lod1.size());
        if (cfg.tree_lod2_on) draw_inst(meshes_.lod2_spire, cull.lod2.size());
    }

    // -------------------------------------------------------------------------
    // PASS 4: Contact Shadow Decals + Persistent Terrain-Conforming Snow Footstep Trails (0 Fragment Taps!)
    // -------------------------------------------------------------------------
    if (!mobs.mobs().empty() || mobs.wendigo_vao() || !footprints.empty()) {
        glUseProgram(prog_decal_);
        glUniformMatrix4fv(uDec_.viewProj, 1, GL_FALSE, vp.m);
        glUniform3f(uDec_.camPos, origin.rel_pos.x, origin.rel_pos.y, origin.rel_pos.z);
        glUniform2f(uDec_.originXZ, origin.origin_x, origin.origin_z);
        glUniform3f(uDec_.heightClip, hclip.min_x(), hclip.min_z(), hclip.inv_span());
        glUniform3f(uDec_.sunDir, atmo.sun_dir.x, atmo.sun_dir.y, atmo.sun_dir.z);
        glUniform3f(uDec_.sunCol, atmo.sun_col.x, atmo.sun_col.y, atmo.sun_col.z);
        glUniform3f(uDec_.shSky, atmo.sh_sky.x, atmo.sh_sky.y, atmo.sh_sky.z);
        glUniform1f(uDec_.decalStrength, cfg.ao_decal);
        glActiveTexture(GL_TEXTURE5); glBindTexture(GL_TEXTURE_2D, hclip.texture());

        // Dynamic actors only; static rocks/campfires/cabin/watchtower use CPU-baked wmap.b AO.
        size_t total_c = mobs.mobs().size() + (mobs.wendigo_vao() ? 1u : 0u);
        scratch_decals_.clear();
        scratch_decals_.reserve(total_c * 4u);
        auto push_decal = [&](float rx, float y, float rz, float rad) {
            scratch_decals_.push_back(rx);
            scratch_decals_.push_back(y);
            scratch_decals_.push_back(rz);
            scratch_decals_.push_back(rad);
        };
        for (size_t i = 0; i < mobs.mobs().size(); ++i) {
            push_decal(mobs.mobs()[i].world_pos.x - origin.origin_x, mobs.mobs()[i].world_pos.y,
                       mobs.mobs()[i].world_pos.z - origin.origin_z, mobs.mobs()[i].contact_rad);
        }
        if (mobs.wendigo_vao()) {
            push_decal(mobs.wendigo_pos().x - origin.origin_x, mobs.wendigo_pos().y,
                       mobs.wendigo_pos().z - origin.origin_z, mobs.wendigo_contact_rad());
        }
        size_t actual_c = scratch_decals_.size() / 4u;
        if (actual_c > 0) {
            MeshArchetypeStore::upload_inst_data(meshes_.contact_decal, scratch_decals_.data(), static_cast<uint32_t>(actual_c));
            glUniform1f(uDec_.decalMode, 0.0f);
            glEnable(GL_BLEND); glBlendFunc(GL_DST_COLOR, GL_ZERO); glDepthMask(GL_FALSE);
            glEnable(GL_POLYGON_OFFSET_FILL); glPolygonOffset(-1.5f, -1.5f);
            draw_inst(meshes_.contact_decal, actual_c);
            glDisable(GL_POLYGON_OFFSET_FILL);
        }
        if (!footprints.empty()) {
            size_t f_cnt = std::min<size_t>(footprints.size(), 256u);
            scratch_decals_.resize(f_cnt * 4u);
            size_t start_i = footprints.size() - f_cnt;
            for (size_t i = 0; i < f_cnt; ++i) {
                const auto& fp = footprints[start_i + i];
                float life = clampf(1.0f - std::max(0.0f, fp.age_sec - 70.0f) / 25.0f, 0.05f, 1.0f);
                scratch_decals_[i * 4u + 0] = static_cast<float>(fp.wx - origin.origin_x);
                scratch_decals_[i * 4u + 1] = static_cast<float>(fp.wz - origin.origin_z);
                scratch_decals_[i * 4u + 2] = fp.yaw;
                scratch_decals_[i * 4u + 3] = (std::abs(fp.side) > 1.5f)
                    ? (fp.side >= 0.0f ? (2.0f + life) : -(2.0f + life))
                    : (fp.side * life);
            }
            MeshArchetypeStore::upload_inst_data(meshes_.footprint_decal, scratch_decals_.data(), static_cast<uint32_t>(f_cnt));
            glUniform1f(uDec_.decalMode, 1.0f);
            glEnable(GL_BLEND); glBlendFunc(GL_SRC_ALPHA, GL_ONE_MINUS_SRC_ALPHA); glDepthMask(GL_FALSE);
            glEnable(GL_POLYGON_OFFSET_FILL); glPolygonOffset(-2.0f, -2.0f);
            draw_inst(meshes_.footprint_decal, f_cnt);
            glDisable(GL_POLYGON_OFFSET_FILL);
        }
        glDisable(GL_BLEND); glDepthMask(GL_TRUE);
    }

    // -------------------------------------------------------------------------
    // PASS 5: GL_LEQUAL z=1.0 Dual-Scroll Dynamic Sky + Clouds + Aurora + Sun Shafts + Weather!
    // -------------------------------------------------------------------------
    glDepthFunc(GL_LEQUAL); glDepthMask(GL_FALSE);
    glUseProgram(prog_sky_);
    glUniformMatrix4fv(uS_.invViewProj, 1, GL_FALSE, inv_vp.m);
    glUniform3f(uS_.camPos, origin.rel_pos.x, origin.rel_pos.y, origin.rel_pos.z);
    glUniform3f(uS_.sunDir, atmo.sun_dir.x, atmo.sun_dir.y, atmo.sun_dir.z);
    glUniform3f(uS_.sunCol, atmo.sun_col.x, atmo.sun_col.y, atmo.sun_col.z);
    glUniform3f(uS_.shSky, atmo.sh_sky.x, atmo.sh_sky.y, atmo.sh_sky.z);
    glUniform2f(uS_.windOffset, atmo.cloud_wind_offset.x * cfg.cloud_speed, atmo.cloud_wind_offset.y * cfg.cloud_speed);
    glUniform1f(uS_.cloudCover, atmo.cloud_cover);
    glUniform1f(uS_.aurora, atmo.cloud_cover > 0.8f ? 0.0f : atmo.night_aurora);
    glUniform1f(uS_.exposure, atmo.cpu_exposure);
    glUniform4f(uS_.cloudTuning0, cfg.cloud_scale, cfg.cloud_shape, cfg.cloud_cover_bias, cfg.cloud_sun_lit);
    glUniform4f(uS_.cloudTuning1, cfg.cloud_contrast, cfg.cloud_warmth, cfg.cloud_shade, 0.0f);
    glActiveTexture(GL_TEXTURE0); glBindTexture(GL_TEXTURE_2D, weather.sky_lut_tex());
    glActiveTexture(GL_TEXTURE1); glBindTexture(GL_TEXTURE_2D, pak.noise_lut());
    glBindVertexArray(empty_vao_); glDrawArrays(GL_TRIANGLES, 0, 3); draws++;

    // PASS 5B: Translucent Crystal-Clear Pond & Flowing River Water (Planar Mirror Reflections!)
    glDepthFunc(GL_LESS); glDepthMask(GL_FALSE);
    glEnable(GL_BLEND); glBlendFunc(GL_SRC_ALPHA, GL_ONE_MINUS_SRC_ALPHA);
    glUseProgram(prog_world_);
    glActiveTexture(GL_TEXTURE0); glBindTexture(GL_TEXTURE_2D_ARRAY, pak.pbr_array());
    glActiveTexture(GL_TEXTURE1); glBindTexture(GL_TEXTURE_2D_ARRAY, c3d.texture());
    glActiveTexture(GL_TEXTURE2); glBindTexture(GL_TEXTURE_2D, pak.noise_lut());
    glActiveTexture(GL_TEXTURE9); glBindTexture(GL_TEXTURE_2D, blendMirror ? refl_history_ : pak.refl_map());
    glActiveTexture(GL_TEXTURE3); glBindTexture(GL_TEXTURE_2D, refl_ok ? refl_tex_ : pak.refl_map());
    glUniform1f(uW_.passMode, 1.0f);
    draw_inst(meshes_.water_disc, cull.waters.size());
    glUniform1f(uW_.passMode, 5.0f);
    glBindVertexArray(meshes_.river_strip.vao);
    glDrawElements(GL_TRIANGLES, meshes_.river_strip.index_count, GL_UNSIGNED_SHORT, nullptr);
    draws++;
    glDisable(GL_BLEND);

    if (cfg.sun_rays_on && atmo.sun_dir.y > 0.04f && atmo.night_aurora < 0.5f && atmo.cloud_cover < 0.80f && prog_shafts_) {
        glDepthFunc(GL_LEQUAL); glEnable(GL_BLEND); glBlendFunc(GL_ONE, GL_ONE);
        glUseProgram(prog_shafts_);
        glUniformMatrix4fv(uSh_.viewProj, 1, GL_FALSE, inv_vp.m);
        glUniform3f(uSh_.camPos, origin.rel_pos.x, origin.rel_pos.y, origin.rel_pos.z);
        glUniform3f(uSh_.sunDir, atmo.sun_dir.x, atmo.sun_dir.y, atmo.sun_dir.z);
        glUniform3f(uSh_.sunCol, atmo.sun_col.x, atmo.sun_col.y, atmo.sun_col.z);
        const auto& sp0 = c3d.cascade(0);
        glUniform4f(uSh_.casc0, sp0.min_x - origin.origin_x, sp0.min_z - origin.origin_z, sp0.inv_span, sp0.inv_span);
        glUniform1f(uSh_.cascSlot0, static_cast<float>(c3d.cur_slot(0) * 4));
        glUniform1f(uSh_.exposure, atmo.cpu_exposure);
        glUniform2f(uSh_.windOffset, atmo.cloud_wind_offset.x, atmo.cloud_wind_offset.y);
        glActiveTexture(GL_TEXTURE1); glBindTexture(GL_TEXTURE_2D_ARRAY, c3d.texture());
        glActiveTexture(GL_TEXTURE2); glBindTexture(GL_TEXTURE_2D, pak.noise_lut());
        glBindVertexArray(empty_vao_); glDrawArrays(GL_TRIANGLES, 0, 3);
        draws++;
        glDisable(GL_BLEND);
    }

    // Unified Premultiplied Particle Pass: Cold Breath Vapor + Campfire Flames/Sparks + Optional Snow/Rain!
    {
        float cp_p = std::cos(pitch), sp_p = std::sin(pitch);
        Vec3 cam_fwd{fx * cp_p, sp_p, fz * cp_p};
        Vec3 cam_right{std::cos(yaw), 0.0f, std::sin(yaw)};
        float cold_amt = (cfg.biome_row == 2) ? 0.35f : 1.0f;
        int quad_cnt = (std::abs(atmo.particle_intensity) > 0.08f) ? 412 : 154;
        glDepthFunc(GL_LESS); glEnable(GL_BLEND); glBlendFunc(GL_ONE, GL_ONE_MINUS_SRC_ALPHA);
        glUseProgram(prog_weather_);
        glUniformMatrix4fv(uWe_.viewProj, 1, GL_FALSE, vp.m);
        glUniform3f(uWe_.camPos, origin.rel_pos.x, origin.rel_pos.y, origin.rel_pos.z);
        glUniform3f(uWe_.camFwd, cam_fwd.x, cam_fwd.y, cam_fwd.z);
        glUniform3f(uWe_.camRight, cam_right.x, cam_right.y, cam_right.z);
        glUniform3f(uWe_.campPos, camp_world_pos.x - origin.origin_x, camp_world_pos.y, camp_world_pos.z - origin.origin_z);
        glUniform4f(uWe_.camVel, cam_vel.x, cam_vel.y, cam_vel.z, cam_vel.w);
        glUniform4fv(uWe_.splashes, 4, sp_arr);
        glUniform4f(uWe_.splashAge, sa.x, sa.y, sa.z, sa.w);
        glUniform3f(uWe_.sunDir, atmo.sun_dir.x, atmo.sun_dir.y, atmo.sun_dir.z);
        glUniform3f(uWe_.sunCol, atmo.sun_col.x, atmo.sun_col.y, atmo.sun_col.z);
        glUniform1f(uWe_.exposure, atmo.cpu_exposure);
        const auto& sp0 = c3d.cascade(0);
        glUniform4f(uWe_.casc0, sp0.min_x - origin.origin_x, sp0.min_z - origin.origin_z, sp0.inv_span, sp0.inv_span);
        glUniform1f(uWe_.cascSlot0, static_cast<float>(c3d.cur_slot(0) * 4));
        glUniform1f(uWe_.time, time_sec);
        glUniform1f(uWe_.partMode, atmo.particle_intensity);
        glUniform1f(uWe_.coldAmt, cold_amt);
        float smoke_lvl = coop ? clampf(coop->cabin().stove_heat * 1.1f, 0.0f, 1.0f) : 0.85f;
        glUniform4f(uWe_.cabinSmoke,
                    HeightClipmap::CABIN_X + 1.65f * HeightClipmap::LANDMARK_SCALE - origin.origin_x,
                    HeightClipmap::CABIN_BASE_Y + 5.30f * HeightClipmap::LANDMARK_SCALE,
                    HeightClipmap::CABIN_Z + 1.15f * HeightClipmap::LANDMARK_SCALE - origin.origin_z, smoke_lvl);
        glUniform3f(uWe_.shSky, atmo.sh_sky.x, atmo.sh_sky.y, atmo.sh_sky.z);
        glActiveTexture(GL_TEXTURE1); glBindTexture(GL_TEXTURE_2D_ARRAY, c3d.texture());
        glBindVertexArray(empty_vao_); glDrawArrays(GL_TRIANGLES, 0, quad_cnt * 6); draws++;
        glDisable(GL_BLEND);
    }

    // -------------------------------------------------------------------------
    // PASS 5B: First-Person Double-Barrel Shotgun Viewmodel (1 draw, real IBL reflections, depth-cleared!)
    // -------------------------------------------------------------------------
    if (prog_world_ && meshes_.shotgun_mesh.vao) {
        // Build camera basis vectors from yaw & pitch (matches mat4_look right-handed convention)
        float cy = std::cos(yaw), sy = std::sin(yaw);
        float cp = std::cos(pitch), sp = std::sin(pitch);
        Vec3 cam_r{cy, 0.0f, sy};
        Vec3 cam_f{sy * cp, sp, -cy * cp};
        Vec3 cam_u = cross3(cam_r, cam_f);
        // Subtle idle breathing + walk bob so the shotgun feels alive in your hands
        float move_amt = clampf(cam_vel.w / 4.0f, 0.0f, 1.0f);
        float bob_mul = cfg.gun_bob;
        float bob_x = (std::sin(time_sec * 1.4f) * 0.0025f + std::sin(time_sec * 6.8f) * 0.011f * move_amt) * bob_mul;
        float bob_y = (std::cos(time_sec * 2.8f) * 0.0020f + std::abs(std::cos(time_sec * 6.8f)) * -0.012f * move_amt) * bob_mul;
        // Local weapon offset (configurable via F8 GUN tab)
        Vec3 gun_pos = origin.rel_pos + cam_r * (cfg.gun_x + bob_x) + cam_u * (cfg.gun_y + bob_y) + cam_f * cfg.gun_z;
        constexpr float kDeg2Rad = 0.0174532925f;
        float y_rad = cfg.gun_yaw_deg * kDeg2Rad;
        float p_rad = cfg.gun_pitch_deg * kDeg2Rad;
        float r_rad = cfg.gun_roll_deg * kDeg2Rad;
        float cyg = std::cos(y_rad), syg = std::sin(y_rad);
        float cpg = std::cos(p_rad), spg = std::sin(p_rad);
        float crg = std::cos(r_rad), srg = std::sin(r_rad);
        // Apply yaw (about camera up), then pitch (about gun right), then roll (about gun forward)
        Vec3 g_r0 = cam_r * cyg + cam_f * syg;
        Vec3 g_f0 = cam_f * cyg - cam_r * syg;
        Vec3 g_u0 = cam_u;
        Vec3 g_r1 = g_r0;
        Vec3 g_f1 = g_f0 * cpg + g_u0 * spg;
        Vec3 g_u1 = g_u0 * cpg - g_f0 * spg;
        Vec3 g_r = (g_r1 * crg + g_u1 * srg) * cfg.gun_scale;
        Vec3 g_u = (g_u1 * crg - g_r1 * srg) * cfg.gun_scale;
        Vec3 g_b = (g_f1 * -1.0f) * cfg.gun_scale; // +Z points back toward shoulder
        Mat4 vm{};
        vm.m[0] = g_r.x; vm.m[1] = g_r.y; vm.m[2] = g_r.z; vm.m[3] = 0.0f;
        vm.m[4] = g_u.x; vm.m[5] = g_u.y; vm.m[6] = g_u.z; vm.m[7] = 0.0f;
        vm.m[8] = g_b.x; vm.m[9] = g_b.y; vm.m[10] = g_b.z; vm.m[11] = 0.0f;
        vm.m[12] = gun_pos.x; vm.m[13] = gun_pos.y; vm.m[14] = gun_pos.z; vm.m[15] = 1.0f;

        glClear(GL_DEPTH_BUFFER_BIT);
        glEnable(GL_DEPTH_TEST); glDepthFunc(GL_LESS); glDepthMask(GL_TRUE);
        glDisable(GL_BLEND); glEnable(GL_CULL_FACE); glCullFace(GL_BACK);
        glUseProgram(prog_world_);
        glUniformMatrix4fv(uW_.viewProj, 1, GL_FALSE, vp.m);
        glUniformMatrix4fv(uW_.vmModel, 1, GL_FALSE, vm.m);
        glUniform3f(uW_.camPos, origin.rel_pos.x, origin.rel_pos.y, origin.rel_pos.z);
        glUniform1f(uW_.passMode, 7.0f);
        glUniform1f(uW_.simplePass, 0.0f);
        glUniform1f(uW_.pomOn, 0.0f);
        glUniform1f(uW_.furShell, 0.0f);
        glActiveTexture(GL_TEXTURE0); glBindTexture(GL_TEXTURE_2D_ARRAY, pak.pbr_array());
        glActiveTexture(GL_TEXTURE1); glBindTexture(GL_TEXTURE_2D_ARRAY, c3d.texture());
        glActiveTexture(GL_TEXTURE2); glBindTexture(GL_TEXTURE_2D, pak.noise_lut());
        glActiveTexture(GL_TEXTURE3); glBindTexture(GL_TEXTURE_2D, pak.refl_map());
        glActiveTexture(GL_TEXTURE4); glBindTexture(GL_TEXTURE_2D, hero_shadow.shadow_tex());
        draw_inst(meshes_.shotgun_mesh, 1u);
    }

    // PASS 6A: Lightweight 3D Reprojected Camera Motion Blur Resolve onto Backbuffer 0 (<= 3 Taps!)
    if (use_fbo) {
        const GLenum disc[1] = {GL_DEPTH_ATTACHMENT};
        glInvalidateFramebuffer(GL_FRAMEBUFFER, 1, disc);
        glBindFramebuffer(GL_FRAMEBUFFER, 0);
        glViewport(0, 0, view_w, view_h);
        glDisable(GL_DEPTH_TEST); glDepthMask(GL_FALSE); glDisable(GL_BLEND);

        Mat4 reproj = Mat4::identity();
        float blur_scale = 0.0f;
        if (has_prev_cam_ && prev_ox_ == origin.origin_x && prev_oz_ == origin.origin_z) {
            Vec3 prev_rel{
                static_cast<float>(prev_wx_ - origin.origin_x),
                static_cast<float>(prev_wy_),
                static_cast<float>(prev_wz_ - origin.origin_z)
            };
            Mat4 prev_vp = mat4_mul(proj, mat4_look(prev_rel, prev_yaw_, prev_pitch_));
            reproj = mat4_mul(prev_vp, inv_vp);
            blur_scale = cfg.blur_strength();
        }
        glUseProgram(prog_post_);
        glUniformMatrix4fv(uPost_.reprojMat, 1, GL_FALSE, reproj.m);
        glUniform1f(uPost_.blurScale, blur_scale);
        glUniform4f(uPost_.beastFocus, beast_focus.x, beast_focus.y, beast_focus.z, beast_focus.w);
        glUniform1f(uPost_.time, time_sec);
        glActiveTexture(GL_TEXTURE0); glBindTexture(GL_TEXTURE_2D, scene_tex_);
        glBindVertexArray(empty_vao_);
        glDrawArrays(GL_TRIANGLES, 0, 3);
        draws++;
    }
    prev_yaw_ = yaw; prev_pitch_ = pitch;
    prev_ox_ = origin.origin_x; prev_oz_ = origin.origin_z;
    prev_wx_ = origin.world_x; prev_wy_ = origin.world_y; prev_wz_ = origin.world_z;
    has_prev_cam_ = true;

    // -------------------------------------------------------------------------
    // PASS 6B: Crisp Unblurred HUD Pills ([FLY] [CUT] [LIT] [SET]) + Optional Settings Drawer
    // -------------------------------------------------------------------------
    if (prog_hud_ && !cfg.hide_hud) {
        glDisable(GL_DEPTH_TEST); glDepthMask(GL_FALSE);
        glEnable(GL_BLEND); glBlendFunc(GL_SRC_ALPHA, GL_ONE_MINUS_SRC_ALPHA);
        glUseProgram(prog_hud_);
        glUniform1f(uHud_.isFlying,    cfg.is_flying ? 1.0f : 0.0f);
        glUniform1f(uHud_.pomOn,       cfg.pom_enabled ? 1.0f : 0.0f);
        glUniform1f(uHud_.flashOn,     cfg.flash_active ? 1.0f : 0.0f);
        glUniform1f(uHud_.menuOpen,    cfg.menu_open ? 1.0f : 0.0f);
        glUniform1f(uHud_.blurLevel,   static_cast<float>(cfg.blur_level));
        glUniform1f(uHud_.flashMode,   static_cast<float>(cfg.flash_mode));
        glUniform1f(uHud_.raysOn,      cfg.sun_rays_on ? 1.0f : 0.0f);
        glUniform1f(uHud_.reflOn,      cfg.refl_on ? 1.0f : 0.0f);
        glUniform1f(uHud_.lodLevel,    static_cast<float>(cfg.lod_level));
        glUniform1f(uHud_.showStats,   cfg.show_stats ? 1.0f : 0.0f);
        glUniform1f(uHud_.timeMode,    static_cast<float>(cfg.time_preset));
        glUniform1f(uHud_.weatherIdx,  static_cast<float>(cfg.weather_idx));
        glUniform1f(uHud_.biomeIdx,    static_cast<float>(cfg.biome_row));
        float shaded_px_k = static_cast<float>(view_w * view_h + (refl_ok ? 224 * 104 : 0)) * 0.001f;
        glUniform1f(uHud_.statFps,     cfg.stat_fps);
        glUniform1f(uHud_.statTrisK,   static_cast<float>(cfg.stat_tris) * 0.001f);
        glUniform1f(uHud_.statPixelsK, shaded_px_k);
        glUniform1f(uHud_.statDraws,   static_cast<float>(draws + 1));
        glUniform4f(uHud_.survHud0, cfg.stat_temp_n, cfg.stat_dread_n, cfg.stat_spear_heat, cfg.stat_cold_snap);
        glUniform4f(uHud_.survHud1, cfg.stat_day_num, cfg.stat_cabin_boards, cfg.stat_beast_armor, cfg.stat_walkie_packed);
        glUniform1f(uHud_.haulingOn, cfg.is_hauling ? 1.0f : 0.0f);
        glBindVertexArray(empty_vao_);
        glDrawArrays(GL_TRIANGLES, 0, cfg.menu_open ? 138 : 66);
        draws++;
        glDisable(GL_BLEND); glEnable(GL_DEPTH_TEST);
    }

    glDepthFunc(GL_LESS); glDepthMask(GL_TRUE);
    last_draws_ = draws;
}

} // namespace taiga
