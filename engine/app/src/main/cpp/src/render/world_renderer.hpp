#pragma once
// Master GE8320 World Renderer: Hero Shadow -> Solid HSR World -> 0-14m Cutout -> Contact Decals -> GL_EQUAL Sky -> Weather
#include "core/ring_allocator.hpp"
#include "lighting/cascaded_3d.hpp"
#include "lighting/hero_shadow.hpp"
#include "lighting/weather_sky.hpp"
#include "platform/gl_context.hpp"
#include "render/mesh_archetypes.hpp"
#include "render/pak_loader.hpp"
#include "render/skeletal_mobs.hpp"
#include "render/wildlife_vat.hpp"
#include "gameplay/cabin_survival.hpp"
#include "world/height_clipmap.hpp"
#include "world/hiz_culler.hpp"
#include "world/origin_rebase.hpp"
#include <GLES3/gl3.h>
#include <cstdint>

namespace taiga {

struct EngineSettings {
    bool is_flying = false;
    bool pom_enabled = false;
    bool fur_enabled = false;
    bool menu_open = false;
    bool sun_rays_on = true;
    bool refl_on = true;
    bool show_stats = false;
    bool hide_hud = false;
    bool auto_day_cycle = true;
    int32_t lod_level = 0;     // 0=Std (1.0x), 1=High (1.55x), 2=Ultra (2.25x)
    int32_t blur_level = 2;    // 0=Off (0.0), 1=Low (0.45), 2=Med (0.85), 3=High (1.35)
    int32_t flash_mode = 0;    // 0=Auto (night/blizzard), 1=On, 2=Off
    int32_t time_preset = 0;   // 0=Auto cycle, 1=Noon, 2=Golden, 3=Night
    int32_t weather_idx = 0;   // 0..4
    int32_t biome_row = 0;     // 0..3
    bool flash_active = false; // Resolved flashlight beam active this frame
    float stat_fps = 60.0f;
    uint32_t stat_tris = 0;
    float stat_temp_n = 0.95f;
    float stat_dread_n = 0.06f;
    float stat_spear_heat = 0.0f;
    float stat_cold_snap = 0.0f;
    float stat_day_num = 1.0f;
    float stat_cabin_boards = 2.0f;
    float stat_beast_armor = 1.0f;
    float stat_walkie_packed = 0.0f;
    bool is_hauling = false;
    bool frozen_river = true;
    int32_t thermal_rung = 0;
    float fov_deg = 66.05f;
    float exposure_mul = 0.500f;
    float wind_mul = 3.000f;
    float blur_mul = 1.004f;
    float cloud_scale = 2.500f;
    float cloud_shape = 1.224f;
    float cloud_cover_bias = -0.393f;
    float cloud_sun_lit = 1.220f;
    float cloud_contrast = 1.002f;
    float cloud_warmth = 1.206f;
    float cloud_shade = 0.648f;
    float cloud_speed = 1.0f;
    float stick_uv_x = 0.100f;
    float stick_uv_y = 5.000f;
    float stick_width = 1.183f;
    float stick_height = 0.789f;
    float stick_ao = 0.050f;
    float stick_frost = 1.352f;
    float stick_bright = 2.200f;
    float stick_collar = 0.400f;
    float ao_vertex = 1.000f;
    float ao_cavity = 1.077f;
    float ao_canopy = 1.000f;
    float ao_canopy_floor = 0.349f;
    float ao_bounce = 1.000f;
    float ao_decal = 1.000f;
    float wind_sway = 0.140f;
    float wind_gust = 1.000f;
    float wind_flutter = 0.350f;
    float wind_jitter = 0.045f;
    float wind_freq = 1.003f;
    float wind_height = 1.000f;
    float leaf_uv_x = 0.989f;
    float leaf_uv_y = 1.000f;
    float leaf_alpha = 0.204f;
    float leaf_snow = 0.479f;
    float leaf_bright = 2.200f;
    float leaf_wrap = 1.000f;
    float gun_x = 0.200f;
    float gun_y = -0.145f;
    float gun_z = 0.470f;
    float gun_scale = 1.000f;
    float gun_yaw_deg = 5.16f;
    float gun_pitch_deg = 0.00f;
    float gun_roll_deg = 0.00f;
    float gun_bob = 1.000f;
    bool tree_trunk_on = true;
    bool tree_sdf_on = true;
    bool tree_core_on = true;
    bool tree_twig_on = true;
    bool tree_lod1_on = true;
    bool tree_lod2_on = true;
    bool tree_shadow_on = true;
    float tree_lod_mul = 1.0f;
    float lod_scale() const {
        static constexpr float kLod[3] = {1.0f, 1.55f, 2.25f};
        return kLod[lod_level < 0 ? 0 : (lod_level > 2 ? 2 : lod_level)] * tree_lod_mul;
    }
    float blur_strength() const {
        static constexpr float kBlur[4] = {0.0f, 0.45f, 0.85f, 1.35f};
        return kBlur[blur_level < 0 ? 0 : (blur_level > 3 ? 3 : blur_level)] * blur_mul;
    }
};

struct FootprintInst {
    double wx = 0.0, wz = 0.0;
    float wy = 0.0f;
    float yaw = 0.0f;
    float side = 1.0f;
    float age_sec = 0.0f;
};

class WorldRenderer {
public:
    bool init(GlContext& gl_ctx, AAssetManager* asset_mgr);
    void destroy();

    void render_frame(int32_t view_w, int32_t view_h, float yaw, float pitch, float time_sec,
                      const OriginState& origin, const CellStreamer& streamer,
                      const HeightClipmap& hclip, const Cascaded3DLightMap& c3d,
                      HeroShadowPass& hero_shadow, const WeatherSkySystem& weather,
                      const SkeletalMobs& mobs, PakAssetStore& pak,
                      const CullOutput& cull, const std::vector<LocalLightInject>& lights,
                      const EngineSettings& cfg, const std::vector<FootprintInst>& footprints,
                      Vec3 flash_dir, Vec3 camp_world_pos, uint32_t frame_idx, Vec4 cam_vel = {},
                      float beast_shake = 0.0f, const Vec4 splashes[4] = nullptr,
                      const Vec4* splash_age = nullptr, float cam_roll = 0.0f, float beast_terror = 0.0f,
                      const WildlifeVatSystem* wildlife = nullptr, const CoopSurvivalSystem* coop = nullptr);

    uint32_t village_tris() const { return village_tris_; }
    uint32_t last_draws() const { return last_draws_; }
    void reset_temporal() { has_prev_cam_ = false; has_refl_cache_ = false; }

private:
    GLuint prog_world_ = 0;
    GLuint prog_terrain_ = 0;
    GLuint prog_cutout_ = 0;
    GLuint prog_depth_ = 0;
    GLuint prog_decal_ = 0;
    GLuint prog_sky_ = 0;
    GLuint prog_weather_ = 0;
    GLuint prog_shafts_ = 0;
    GLuint prog_post_ = 0;
    GLuint prog_hud_ = 0;
    GLuint empty_vao_ = 0;

    GLuint scene_fbo_ = 0;
    GLuint scene_tex_ = 0;
    GLuint scene_depth_rb_ = 0;
    int32_t fbo_w_ = 0;
    int32_t fbo_h_ = 0;
    bool ensure_scene_fbo(int32_t w, int32_t h);
    void destroy_scene_fbo();

    GLuint refl_fbo_ = 0;
    GLuint refl_tex_ = 0, refl_history_ = 0;
    Vec3 refl_history_pos_{};
    Mat4 refl_history_vp_ = Mat4::identity();
    uint32_t refl_frame_ = 0;
    bool refl_blend_ = false;
    double refl_origin_x_ = 0, refl_origin_z_ = 0;
    GLuint refl_depth_rb_ = 0;
    bool ensure_refl_fbo(int32_t w = 320, int32_t h = 148);
    void destroy_refl_fbo();

    bool has_prev_cam_ = false;
    float prev_yaw_ = 0.0f, prev_pitch_ = 0.0f;
    double prev_ox_ = 0.0, prev_oz_ = 0.0;
    double prev_wx_ = 0.0, prev_wy_ = 0.0, prev_wz_ = 0.0;
    bool has_refl_cache_ = false;
    Mat4 refl_cached_vp_ = Mat4::identity();
    float refl_cached_y_ = -9999.0f;
    Vec3 refl_cached_pos_{};
    float refl_cached_yaw_ = 0.0f, refl_cached_pitch_ = 0.0f;

    struct WorldLocs {
        GLint viewProj = -1, lightVP = -1, camPos = -1, originXZ = -1, terrainSnap = -1;
        GLint heightClip = -1, lutPhase = -1, sunDir = -1, sunCol = -1, shSky = -1;
        GLint shGround = -1, shBounce = -1, skyTopCol = -1, horizonCol = -1, time = -1;
        GLint windMul = -1, moveSpd = -1, biomeRow = -1, boneBase = -1, boneStride = -1, beastPos = -1, splashes = -1, splashAge = -1, minPixRad = -1, windOffset = -1, weatherVec = -1;
        GLint exposure = -1, casc[4]{-1, -1, -1, -1}, cascPrev[4]{-1, -1, -1, -1}, cascSlot = -1;
        GLint reflBounds = -1, reflVP = -1, reflPrevVP = -1, reflMix = -1, reflPlaneY = -1, reflFade = -1;
        GLint cellLightCount = -1, cellLightsPos = -1, cellLightsCol = -1, flashDir = -1, passMode = -1, pomOn = -1, simplePass = -1, lodScale = -1, coldSnap = -1, furShell = -1;
        GLint stickTuning0 = -1, stickTuning1 = -1;
        GLint aoTuning0 = -1, aoTuning1 = -1;
        GLint windTuning0 = -1, windTuning1 = -1;
        GLint vmModel = -1;
    } uW_, uT_;

    struct CutoutLocs {
        GLint viewProj = -1, camPos = -1, originXZ = -1, sunDir = -1, sunCol = -1;
        GLint shSky = -1, skyTopCol = -1, horizonCol = -1, passMode = -1, time = -1;
        GLint windMul = -1, biomeRow = -1, exposure = -1, casc0 = -1, cascSlot0 = -1, lodScale = -1, fogRange = -1;
        GLint windTuning0 = -1, windTuning1 = -1;
        GLint leafTuning0 = -1, leafTuning1 = -1;
    } uC_;

    struct DepthLocs {
        GLint lightVP = -1, originXZ = -1, isMob = -1, boneBase = -1, boneStride = -1;
    } uD_;

    struct DecalLocs {
        GLint viewProj = -1, camPos = -1, originXZ = -1, heightClip = -1, decalMode = -1;
        GLint sunDir = -1, sunCol = -1, shSky = -1, decalStrength = -1;
    } uDec_;

    struct SkyLocs {
        GLint invViewProj = -1, camPos = -1, sunDir = -1, sunCol = -1, shSky = -1;
        GLint windOffset = -1, cloudCover = -1, aurora = -1, exposure = -1;
        GLint cloudTuning0 = -1, cloudTuning1 = -1;
    } uS_;

    struct WeatherLocs {
        GLint viewProj = -1, camPos = -1, camFwd = -1, camRight = -1, campPos = -1;
        GLint camVel = -1, splashes = -1, splashAge = -1, sunDir = -1, sunCol = -1, shSky = -1;
        GLint exposure = -1, casc0 = -1, cascSlot0 = -1, time = -1, partMode = -1, coldAmt = -1, cabinSmoke = -1;
    } uWe_;

    struct ShaftLocs {
        GLint viewProj = -1, camPos = -1, sunDir = -1, sunCol = -1, casc0 = -1, cascSlot0 = -1, exposure = -1, windOffset = -1;
    } uSh_;

    struct HudLocs {
        GLint isFlying = -1, pomOn = -1, flashOn = -1, menuOpen = -1, blurLevel = -1;
        GLint flashMode = -1, raysOn = -1, reflOn = -1, lodLevel = -1, showStats = -1;
        GLint timeMode = -1, weatherIdx = -1, biomeIdx = -1;
        GLint statFps = -1, statTrisK = -1, statPixelsK = -1, statDraws = -1;
        GLint survHud0 = -1, survHud1 = -1, haulingOn = -1;
    } uHud_;

    struct PostLocs {
        GLint reprojMat = -1, blurScale = -1, beastFocus = -1, time = -1;
    } uPost_;

    MeshArchetypeStore meshes_;
    uint16_t data_ram_cpu_[PakAssetStore::DATA_RAM_W * PakAssetStore::DATA_RAM_H * 4]{};
    std::vector<float> scratch_inst_;
    std::vector<float> scratch_decals_;
    uint32_t village_tris_ = 0;
    uint32_t last_draws_ = 0;

    uint32_t dynamic_marker_cnt_ = 0, dynamic_board_cnt_ = 0, dynamic_carcass_cnt_ = 0, dynamic_mate_cnt_ = 0;
    void pack_instances_to_ram(const CullOutput& cull, const OriginState& origin, PakAssetStore& pak);
    void pack_coop_props(const OriginState& origin, const CoopSurvivalSystem* coop, PakAssetStore& pak);
};

} // namespace taiga
