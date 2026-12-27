#pragma once
// Master Simulation & Render Orchestrator
#include "audio/oboe_synth.hpp"
#include "core/worker_pool.hpp"
#include "gameplay/cabin_survival.hpp"
#include "gameplay/wendigo_director.hpp"
#include "lighting/cascaded_3d.hpp"
#include "lighting/hero_shadow.hpp"
#include "lighting/weather_sky.hpp"
#include "platform/gl_context.hpp"
#include "platform/hwc_display.hpp"
#include "render/pak_loader.hpp"
#include "render/skeletal_mobs.hpp"
#include "render/wildlife_vat.hpp"
#include "render/world_renderer.hpp"
#include "world/cell_streamer.hpp"
#include "world/height_clipmap.hpp"
#include "world/hiz_culler.hpp"
#include "world/origin_rebase.hpp"
#include <android/asset_manager.h>

namespace taiga {

struct PlayerInput {
    float move_forward = 0.0f;
    float move_right = 0.0f;
    float fly_up = 0.0f;
    float look_dx = 0.0f;
    float look_dy = 0.0f;
    bool toggle_walk = false;
    bool toggle_pom = false;
    bool cycle_weather = false;
    bool cycle_biome = false;
    bool chop_tree = false;
    bool toggle_menu = false;
    bool toggle_flashlight = false;
    bool cycle_blur = false;
    bool toggle_rays = false;
    bool toggle_refl = false;
    bool cycle_lod = false;
    bool toggle_stats = false;
    bool cycle_time = false;
    bool interact_act = false;
    bool attack_spear = false;
    bool toggle_walkie = false;
    bool cycle_marker = false;
    bool cycle_day = false;
    bool toggle_pause = false;
};

struct FeelConfig {
    float walk_speed = 4.014f;
    float fly_speed = 24.79f;
    float look_sens = 0.00400f;
    float rot_smooth = 16.65f;
    float fov_deg = 66.05f;
    float shake_mul = 2.430f;
    float wind_mul = 3.000f;
    float blur_mul = 1.004f;
    float exposure_mul = 0.500f;
    // Cloud tuning
    float cloud_scale = 2.500f;
    float cloud_shape = 1.224f;
    float cloud_cover_bias = -0.393f;
    float cloud_sun_lit = 1.220f;
    float cloud_contrast = 1.002f;
    float cloud_warmth = 1.206f;
    float cloud_shade = 0.648f;
    float cloud_speed = 1.0f;
    // Stick/shrub tuning
    float stick_uv_x = 0.100f;
    float stick_uv_y = 5.000f;
    float stick_width = 1.183f;
    float stick_height = 0.789f;
    float stick_ao = 0.050f;
    float stick_frost = 1.352f;
    float stick_bright = 2.200f;
    float stick_collar = 0.400f;
    // AO tuning
    float ao_vertex = 1.000f;
    float ao_cavity = 1.077f;
    float ao_canopy = 1.000f;
    float ao_canopy_floor = 0.349f;
    float ao_bounce = 1.000f;
    float ao_decal = 1.000f;
    // Wind/flutter tuning
    float wind_sway = 0.140f;
    float wind_gust = 1.000f;
    float wind_flutter = 0.350f;
    float wind_jitter = 0.045f;
    float wind_freq = 1.003f;
    float wind_height = 1.000f;
    // Leaves/cutout twig tuning
    float leaf_uv_x = 0.989f;
    float leaf_uv_y = 1.000f;
    float leaf_alpha = 0.204f;
    float leaf_snow = 0.479f;
    float leaf_bright = 2.200f;
    float leaf_wrap = 1.000f;
    // Shotgun viewmodel tuning (hip/default)
    float gun_x = 0.200f;
    float gun_y = -0.145f;
    float gun_z = 0.470f;
    float gun_scale = 1.000f;
    float gun_yaw_deg = 5.16f;
    float gun_pitch_deg = 0.00f;
    float gun_roll_deg = 0.00f;
    float gun_bob = 1.000f;
    // Tree profiling toggles (1.0 = ON, 0.0 = OFF) & LOD multiplier
    float tree_trunk_on = 1.0f;
    float tree_sdf_on = 1.0f;
    float tree_core_on = 1.0f;
    float tree_twig_on = 1.0f;
    float tree_lod1_on = 1.0f;
    float tree_lod2_on = 1.0f;
    float tree_shadow_on = 1.0f;
    float tree_lod_mul = 1.0f;
};

struct GunPose {
    float x, y, z, scale, yaw_deg, pitch_deg, roll_deg, bob;
};

// Saved from /home/shivamkp/feel_config.json as the ADS / Aim keyframe for the future animation layer
inline constexpr GunPose kShotgunAimPose = {
    0.008f, -0.145f, 0.701f, 1.710f, 0.00f, 1.69f, 0.85f, 3.000f
};

class GameSimulation {
public:
    bool init(AAssetManager* mgr, GlContext& gl, HwcDisplayGovernor& hwc);
    bool recreate_gl(AAssetManager* mgr, GlContext& gl, HwcDisplayGovernor& hwc);
    void release_gl();
    void shutdown();
    void set_paused(bool paused) { audio_.set_paused(paused); }

    void step_and_render(float dt_sec, const PlayerInput& input, GlContext& gl, HwcDisplayGovernor& hwc);

    void set_view_state(double wx, double wy, double wz, float yaw, float pitch, WeatherState w, int32_t biome, float sun_elev, bool grounded, bool pom = false);
    void set_ui_overrides(bool menu_open, int32_t blur_level, int32_t flash_mode, bool sun_rays_on, bool refl_on = true, bool show_stats = false, int32_t lod_level = 0);
    void seed_demo_footprints();
    void set_hud_hidden(bool hidden) { settings_.hide_hud = hidden; }
    void seed_demo_splash(float wx, float amp = 1.25f);
    void set_wendigo_preview(float wx, float wz, WendigoState st, float yaw, float crouch, float aggro, float jaw_open_hint = 0.0f);
    void seed_wendigo_trail(float start_x, float start_z, float yaw, int count = 8);
    void spawn_carcass_preview(float wx, float wz, float yaw) { coop_.spawn_uncanny_carcass({wx, 0.0f, wz}, yaw); }
    const WendigoDirector& director() const { return director_; }
    const EngineSettings& settings() const { return settings_; }
    bool is_flying() const { return !walk_grounded_; }
    bool is_time_paused() const { return time_paused_; }
    bool is_pom_enabled() const { return pom_enabled_; }
    bool is_menu_open() const { return settings_.menu_open; }
    int32_t lod_level() const { return settings_.lod_level; }
    uint32_t last_draws() const { return renderer_.last_draws(); }
    uint32_t last_tris() const { return cull_out_.total_tris + renderer_.village_tris(); }
    uint32_t last_crown_culled() const { return cull_out_.crown_culled; }
    uint32_t frame_idx() const { return frame_idx_; }
    uint32_t visible_cells() const { return cull_out_.visible_cells; }
    size_t camp_count() const { return cull_out_.camps.size(); }
    double world_x() const { return origin_.world_x; }
    double world_y() const { return origin_.world_y; }
    double world_z() const { return origin_.world_z; }

    FeelConfig& feel() { return feel_; }
    const FeelConfig& feel() const { return feel_; }

private:
    FeelConfig feel_;
    WorkerPool workers_{1};
    OriginState origin_{};
    HeightClipmap height_clip_;
    CellStreamer cells_;
    HiZCuller culler_;
    CullOutput cull_out_{};
    Cascaded3DLightMap cascaded_3d_;
    HeroShadowPass hero_shadow_;
    WeatherSkySystem weather_sky_;
    SkeletalMobs mobs_;
    PakAssetStore pak_;
    WorldRenderer renderer_;
    AmbientAudioSynth audio_;
    WildlifeVatSystem wildlife_;
    CoopSurvivalSystem coop_;
    WendigoDirector director_;

    float yaw_ = 0.01f;
    float pitch_ = -0.155f;
    float target_yaw_ = 0.01f;
    float target_pitch_ = -0.155f;
    float vel_y_ = 0.0f;
    float landing_dip_ = 0.0f;
    bool on_bridge_ = false;
    bool on_tower_ = false;
    bool in_cabin_ = false;
    int32_t day_number_ = 1;
    float thin_ice_accum_ = 0.0f;
    float ice_crack_cd_ = 0.0f;
    double prev_wx_ = 0.0, prev_wy_ = 18.4, prev_wz_ = 27.2;
    float prev_yaw_ = 0.01f, prev_pitch_ = -0.155f;
    float time_sec_ = 0.0f;
    float day_time_sec_ = 0.0f;
    float sun_elev_deg_ = 8.5f;
    float sun_az_rad_ = 0.88f;
    bool auto_day_cycle_ = true;
    bool walk_grounded_ = true;
    bool time_paused_ = false;
    bool pom_enabled_ = false;
    int32_t biome_row_ = 0;
    WeatherState weather_ = WeatherState::ClearFrost;
    EngineSettings settings_{};
    Vec4 splashes_[4]{};
    Vec4 splash_age_{};
    float beast_quake_ = 0.0f;
    float quake_phase_ = 0.0f;
    float ambient_sfx_timer_ = 2.0f;
    float beast_sfx_timer_ = 1.5f;
    bool prev_in_water_ = false;
    bool beast_in_water_ = false;
    bool mobs_in_water_[16]{};
    std::vector<FootprintInst> footprints_;
    double last_step_wx_ = 0.0, last_step_wz_ = 0.0;
    bool step_init_ = false;
    bool next_left_foot_ = true;
    bool was_moving_ = false;
    float step_sfx_cd_ = 0.0f;
    uint32_t step_seq_ = 0u;
    float smooth_fps_ = 60.0f;
    uint32_t frame_idx_ = 0;
};

} // namespace taiga
