#include "gameplay/sim_loop.hpp"
#include "world/village.hpp"
#include <algorithm>
#include <chrono>
#include <cmath>

namespace taiga {

bool GameSimulation::recreate_gl(AAssetManager* mgr, GlContext& gl, HwcDisplayGovernor& /*hwc*/) {
    if (!pak_.load_and_init_gl(mgr, "world_assets.pak")) return false;
    height_clip_.init_gl();
    height_clip_.update(static_cast<float>(origin_.world_x), static_cast<float>(origin_.world_z));
    cascaded_3d_.init_gl();
    hero_shadow_.init_gl();
    weather_sky_.init_gl();
    mobs_.init_gl();
    wildlife_.init_gl();
    renderer_.init(gl, mgr);
    culler_.reset();
    // Force immediate full upload of sky + CASCADED_3D on the fresh GL context!
    weather_sky_.step(0.016f, time_sec_, sun_elev_deg_, weather_, biome_row_, 1.0f, true, sun_az_rad_);
    std::vector<LocalLightInject> empty_lights;
    cascaded_3d_.update({static_cast<float>(origin_.world_x), static_cast<float>(origin_.world_y), static_cast<float>(origin_.world_z)},
                        {std::sin(yaw_), -std::cos(yaw_)}, weather_sky_.state().sun_dir, weather_sky_.state().sun_col,
                        height_clip_, cells_, empty_lights, true, biome_row_);
    director_.init(14.5f, 4.5f);
    return true;
}

void GameSimulation::release_gl() {
    renderer_.destroy();
    wildlife_.destroy_gl();
    mobs_.destroy_gl();
    weather_sky_.destroy_gl();
    hero_shadow_.destroy_gl();
    cascaded_3d_.destroy_gl();
    height_clip_.destroy_gl();
    pak_.destroy_gl();
}

bool GameSimulation::init(AAssetManager* mgr, GlContext& gl, HwcDisplayGovernor& hwc) {
    origin_.world_x = 0.0; origin_.world_y = 18.4; origin_.world_z = 27.2;
    target_yaw_ = yaw_; target_pitch_ = pitch_;
    vel_y_ = 0.0f; landing_dip_ = 0.0f;
    on_bridge_ = false; on_tower_ = false; in_cabin_ = false;
    day_number_ = 1; thin_ice_accum_ = 0.0f; ice_crack_cd_ = 0.0f;
    footprints_.clear();
    step_init_ = false;
    coop_.init(static_cast<float>(origin_.world_x), static_cast<float>(origin_.world_z));
    prev_wx_ = origin_.world_x; prev_wy_ = origin_.world_y; prev_wz_ = origin_.world_z;
    prev_yaw_ = yaw_; prev_pitch_ = pitch_;
    origin_.sync();
    cells_.init_sync(static_cast<float>(origin_.world_x), static_cast<float>(origin_.world_z));
    if (!recreate_gl(mgr, gl, hwc)) return false;
    audio_.init(mgr);
    return true;
}

void GameSimulation::shutdown() {
    audio_.shutdown();
    release_gl();
}

void GameSimulation::step_and_render(float dt_sec, const PlayerInput& input, GlContext& /*gl*/, HwcDisplayGovernor& hwc) {
    if (input.toggle_pause) time_paused_ = !time_paused_;
    const float sim_dt = time_paused_ ? 0.0f : dt_sec;
    time_sec_ += sim_dt;
    cells_.tick_falling_trees(sim_dt);

    if (input.toggle_walk) {
        walk_grounded_ = !walk_grounded_;
        if (!walk_grounded_) { on_bridge_ = false; on_tower_ = false; in_cabin_ = false; vel_y_ = 0.0f; }
    }
    ice_crack_cd_ = std::max(0.0f, ice_crack_cd_ - dt_sec);
    if (input.cycle_day) {
        day_number_ = (day_number_ < 4) ? 4 : ((day_number_ < 7) ? 7 : ((day_number_ < 10) ? 10 : 1));
    }
    if (input.toggle_pom) pom_enabled_ = !pom_enabled_;
    if (input.cycle_biome) biome_row_ = (biome_row_ + 1) % 4;
    if (input.cycle_weather) {
        weather_ = static_cast<WeatherState>((static_cast<int>(weather_) + 1) % 5);
    }
    if (input.toggle_menu) settings_.menu_open = !settings_.menu_open;
    if (input.toggle_flashlight) {
        settings_.flash_mode = (settings_.flash_mode + 1) % 3;
        director_.notify_player_sound(static_cast<float>(origin_.world_x), static_cast<float>(origin_.world_z), 0.30f);
    }
    if (input.cycle_blur) settings_.blur_level = (settings_.blur_level + 1) % 4;
    if (input.toggle_rays) settings_.sun_rays_on = !settings_.sun_rays_on;
    if (input.toggle_refl) settings_.refl_on = !settings_.refl_on;
    if (input.cycle_lod) settings_.lod_level = (settings_.lod_level + 1) % 3;
    if (input.toggle_stats) settings_.show_stats = !settings_.show_stats;
    if (input.cycle_time) {
        settings_.time_preset = (settings_.time_preset + 1) % 4;
        auto_day_cycle_ = (settings_.time_preset == 0);
        if (settings_.time_preset == 1) { sun_elev_deg_ = 28.0f; sun_az_rad_ = 1.15f; }
        else if (settings_.time_preset == 2) { sun_elev_deg_ = 7.5f; sun_az_rad_ = 0.88f; }
        else if (settings_.time_preset == 3) { sun_elev_deg_ = -6.0f; sun_az_rad_ = 1.40f; }
    }
    if (auto_day_cycle_ && !time_paused_) {
        day_time_sec_ += dt_sec;
        float ph = day_time_sec_ * (6.2831853f / 150.0f);
        sun_elev_deg_ = 13.0f + 22.0f * std::sin(ph - 0.206f);
        sun_az_rad_ = 0.88f + ph * 0.28f;
    }

    target_yaw_ += input.look_dx * feel_.look_sens;
    target_pitch_ = clampf(target_pitch_ - input.look_dy * feel_.look_sens, -1.55f, 1.55f);
    float rot_smooth = 1.0f - std::exp(-feel_.rot_smooth * dt_sec);
    yaw_ += (target_yaw_ - yaw_) * rot_smooth;
    pitch_ += (target_pitch_ - pitch_) * rot_smooth;

    float fx = std::sin(yaw_), fz = -std::cos(yaw_);
    float rx = std::cos(yaw_), rz = std::sin(yaw_);
    float spd = (walk_grounded_ ? feel_.walk_speed * coop_.haul_speed_multiplier() : feel_.fly_speed) * dt_sec;
    float cp = std::cos(pitch_), sp = std::sin(pitch_);
    double nx = origin_.world_x + ((walk_grounded_ ? fx : fx * cp) * input.move_forward + rx * input.move_right) * spd;
    double nz = origin_.world_z + ((walk_grounded_ ? fz : fz * cp) * input.move_forward + rz * input.move_right) * spd;
    double ny = origin_.world_y + (walk_grounded_ ? 0.0 : (sp * input.move_forward + input.fly_up) * spd);

    if (walk_grounded_) {
        // Simple capsule collision pushing against nearby trees inside current 16m cell!
        int32_t cx = static_cast<int32_t>(std::floor(nx / CellStreamer::CELL_SIZE));
        int32_t cz = static_cast<int32_t>(std::floor(nz / CellStreamer::CELL_SIZE));
        for (int dz = -1; dz <= 1; ++dz) {
            for (int dx = -1; dx <= 1; ++dx) {
                if (const SpatialCell* c = cells_.find_cell(cx + dx, cz + dz)) {
                    for (const auto& tr : c->trees) {
                        float ddx = static_cast<float>(nx) - tr.x, ddz = static_cast<float>(nz) - tr.z;
                        float min_r = tr.r + 0.42f;
                        float d2 = ddx * ddx + ddz * ddz;
                        if (d2 < min_r * min_r && d2 > 1e-6f) {
                            float d = std::sqrt(d2);
                            nx = tr.x + (ddx / d) * min_r;
                            nz = tr.z + (ddz / d) * min_r;
                        }
                    }
                }
            }
        }
    }
    float ground_y = HeightClipmap::terrain_height(static_cast<float>(nx), static_cast<float>(nz));
    float floor_y = ground_y;
    float in_water_y = -9999.0f;
    auto check_pond_floor = [&](const SectorPondInfo& pond) {
        if (!pond.has_pond) return;
        float pdx = (static_cast<float>(nx) - pond.x) / std::max(0.5f, pond.radius);
        float pdz = (static_cast<float>(nz) - pond.z) / std::max(0.5f, pond.radius * 0.72f);
        if (pdx * pdx + pdz * pdz < 1.0f && ground_y < pond.water_y - 0.04f) {
            floor_y = std::max(floor_y, pond.water_y - 0.88f);
            in_water_y = pond.water_y;
        }
    };
    check_pond_floor({true, -5.2f, 6.2f, HeightClipmap::WATER_Y, 3.8f});
    if (origin_.sector_x != 0 || origin_.sector_z != 0) {
        check_pond_floor(HeightClipmap::get_sector_pond(origin_.sector_x, origin_.sector_z));
    }
    if (HeightClipmap::river_perp_dist(static_cast<float>(nx), static_cast<float>(nz)) < HeightClipmap::river_half_width(static_cast<float>(nx)) &&
        ground_y < HeightClipmap::RIVER_Y - 0.04f) {
        if (!settings_.frozen_river) {
            floor_y = std::max(floor_y, HeightClipmap::RIVER_Y - 0.82f);
            in_water_y = HeightClipmap::RIVER_Y;
            thin_ice_accum_ = 0.0f;
        } else {
            float thin = HeightClipmap::thin_ice_factor(static_cast<float>(nx), static_cast<float>(nz));
            if (walk_grounded_ && !on_bridge_ && thin > 0.70f) {
                thin_ice_accum_ += dt_sec * 1.35f;
                if (thin_ice_accum_ > 0.25f && ice_crack_cd_ <= 0.0f) {
                    audio_.play_3d(CLIP_TWIG_SNAP, {static_cast<float>(nx), HeightClipmap::RIVER_Y, static_cast<float>(nz)}, 0.75f, 0.58f, false, 0.04f);
                    ice_crack_cd_ = 1.1f;
                }
            } else {
                thin_ice_accum_ = std::max(0.0f, thin_ice_accum_ - dt_sec * 1.0f);
            }
            if (thin > 0.70f && thin_ice_accum_ > 0.85f) {
                floor_y = std::max(floor_y, HeightClipmap::RIVER_Y - 0.82f);
                in_water_y = HeightClipmap::RIVER_Y;
            } else {
                floor_y = std::max(floor_y, HeightClipmap::RIVER_Y);
            }
        }
    } else {
        thin_ice_accum_ = std::max(0.0f, thin_ice_accum_ - dt_sec * 1.2f);
    }

    float cur_feet_y = static_cast<float>(origin_.world_y) - (walk_grounded_ ? 2.15f : 1.15f);
    float adj_x = static_cast<float>(nx), adj_z = static_cast<float>(nz);
    float struct_floor_y = floor_y;
    bool hit_bridge = HeightClipmap::eval_bridge_walk(adj_x, adj_z, cur_feet_y, on_bridge_, struct_floor_y, adj_x, adj_z);
    if (hit_bridge) {
        floor_y = std::max(floor_y, struct_floor_y);
        on_bridge_ = walk_grounded_;
    } else if (walk_grounded_) {
        on_bridge_ = false;
    }
    float tower_nx = adj_x, tower_nz = adj_z;
    bool hit_tower = HeightClipmap::eval_tower_walk(adj_x, adj_z, cur_feet_y, on_tower_, struct_floor_y, tower_nx, tower_nz);
    if (hit_tower) {
        floor_y = std::max(floor_y, struct_floor_y);
        adj_x = tower_nx;
        adj_z = tower_nz;
        on_tower_ = walk_grounded_ && (floor_y - HeightClipmap::TOWER_BASE_Y >= 0.45f);
    } else if (walk_grounded_) {
        adj_x = tower_nx;
        adj_z = tower_nz;
        on_tower_ = false;
    }
    float cabin_nx = adj_x, cabin_nz = adj_z;
    bool hit_cabin = HeightClipmap::eval_cabin_walk(adj_x, adj_z, cur_feet_y, in_cabin_, struct_floor_y, cabin_nx, cabin_nz);
    if (hit_cabin) {
        floor_y = std::max(floor_y, struct_floor_y);
        adj_x = cabin_nx;
        adj_z = cabin_nz;
        in_cabin_ = walk_grounded_;
    } else if (walk_grounded_) {
        adj_x = cabin_nx;
        adj_z = cabin_nz;
        in_cabin_ = false;
    }
    if (walk_grounded_) {
        village::collide(adj_x,adj_z);
        nx = adj_x;
        nz = adj_z;
    }
    origin_.world_x = nx;
    origin_.world_z = nz;

    if (walk_grounded_) {
        step_sfx_cd_ = std::max(0.0f, step_sfx_cd_ - dt_sec);
        float feet_y = static_cast<float>(origin_.world_y) - 2.15f - landing_dip_;
        if (feet_y <= floor_y + 0.06f) {
            if (vel_y_ < -4.2f) {
                landing_dip_ = clampf(vel_y_ * 0.022f, -0.26f, 0.0f);
                director_.notify_player_sound(static_cast<float>(nx), static_cast<float>(nz), 0.72f);
                Vec3 lp{static_cast<float>(nx), floor_y, static_cast<float>(nz)};
                if (in_water_y > -100.0f) audio_.play_3d(CLIP_SPLASH_0, lp, 0.85f, 0.96f, false, 0.03f);
                else audio_.play_3d(CLIP_SNOW_2, lp, 0.65f, 0.82f, false, 0.05f);
            }
            feet_y = floor_y;
            vel_y_ = 0.0f;
        } else if (vel_y_ >= -0.05f && (feet_y - floor_y) <= 0.44f) {
            // Crisp stair & slope descent without bouncy air skips
            feet_y = floor_y;
            vel_y_ = 0.0f;
        } else {
            // Authentic accelerating gravitational free-fall
            vel_y_ -= 21.5f * dt_sec;
            feet_y += vel_y_ * dt_sec;
            if (feet_y <= floor_y) {
                if (vel_y_ < -4.2f) {
                    landing_dip_ = clampf(vel_y_ * 0.022f, -0.26f, 0.0f);
                    director_.notify_player_sound(static_cast<float>(nx), static_cast<float>(nz), 0.72f);
                    Vec3 lp{static_cast<float>(nx), floor_y, static_cast<float>(nz)};
                    if (in_water_y > -100.0f) audio_.play_3d(CLIP_SPLASH_1, lp, 0.85f, 0.96f, false, 0.03f);
                    else audio_.play_3d(CLIP_SNOW_3, lp, 0.65f, 0.82f, false, 0.05f);
                }
                feet_y = floor_y;
                vel_y_ = 0.0f;
            }
        }
        landing_dip_ *= std::exp(-13.0f * dt_sec);
        origin_.world_y = feet_y + 2.15f + landing_dip_;

        // Persistent boot trail + well-spaced natural footsteps (instant step-off, ~2.1 steps/s running)
        float rpd = HeightClipmap::river_perp_dist(static_cast<float>(origin_.world_x), static_cast<float>(origin_.world_z));
        float rhw = HeightClipmap::river_half_width(static_cast<float>(origin_.world_x));
        bool on_dry_terrain = !on_bridge_ && !on_tower_ && (in_water_y < -100.0f) && (std::abs(feet_y - ground_y) < 0.22f) &&
                              (rpd > rhw + 0.15f) && (feet_y > HeightClipmap::RIVER_Y + 0.12f);
        float move_mag = std::hypot(input.move_forward, input.move_right);
        bool moving_now = (move_mag > 0.12f);
        bool step_off = (moving_now && !was_moving_ && step_sfx_cd_ <= 0.0f);
        if (!step_init_) {
            last_step_wx_ = origin_.world_x;
            last_step_wz_ = origin_.world_z;
            step_init_ = true;
        } else {
            double sdx = origin_.world_x - last_step_wx_;
            double sdz = origin_.world_z - last_step_wz_;
            double step_len = std::hypot(sdx, sdz);
            if ((step_off || step_len >= 0.78) && step_sfx_cd_ <= 0.0f) {
                float step_yaw = (step_len > 0.02)
                    ? std::atan2(static_cast<float>(sdx), static_cast<float>(-sdz))
                    : yaw_;
                float right_x = std::cos(step_yaw), right_z = std::sin(step_yaw);
                float side = next_left_foot_ ? -1.0f : 1.0f;
                float fx_p = static_cast<float>(origin_.world_x) + right_x * (side * 0.16f);
                float fz_p = static_cast<float>(origin_.world_z) + right_z * (side * 0.16f);
                float fy_p = HeightClipmap::terrain_height(fx_p, fz_p);
                if (on_dry_terrain && step_len >= 0.60) {
                    if (footprints_.size() >= 256u) footprints_.erase(footprints_.begin());
                    footprints_.push_back({static_cast<double>(fx_p), static_cast<double>(fz_p), fy_p + 0.025f, step_yaw, side, 0.0f});
                }
                uint32_t sq = step_seq_++;
                float base_pitch = (next_left_foot_ ? 0.73f : 0.79f) + static_cast<float>(sq & 3u) * 0.015f;
                if (in_water_y > -100.0f) {
                    AudioClipId wclip = next_left_foot_ ? CLIP_WADE_0 : CLIP_WADE_1;
                    audio_.play_3d(wclip, {fx_p, in_water_y, fz_p}, 0.44f, base_pitch + 0.12f, false, 0.06f);
                    splash_age_.x = 0.0f;
                } else if (on_bridge_ || on_tower_) {
                    AudioClipId wdclip = next_left_foot_ ? CLIP_WOOD_STEP_0 : CLIP_WOOD_STEP_1;
                    audio_.play_3d(wdclip, {fx_p, feet_y, fz_p}, 0.34f, base_pitch + 0.10f, false, 0.08f);
                } else {
                    static constexpr AudioClipId kSnowSteps[4] = {CLIP_SNOW_0, CLIP_SNOW_1, CLIP_SNOW_2, CLIP_SNOW_3};
                    audio_.play_3d(kSnowSteps[sq & 3u], {fx_p, fy_p, fz_p}, 0.28f, base_pitch, false, 0.08f);
                }
                next_left_foot_ = !next_left_foot_;
                last_step_wx_ = origin_.world_x;
                last_step_wz_ = origin_.world_z;
                step_sfx_cd_ = (move_mag >= 0.65f) ? 0.46f : 0.58f;
            }
        }
        was_moving_ = moving_now;
    } else {
        was_moving_ = false;
        vel_y_ = 0.0f; landing_dip_ = 0.0f;
        origin_.world_y = clampf(static_cast<float>(ny), floor_y + 1.15f, 115.0f);
    }
    for (auto it = footprints_.begin(); it != footprints_.end();) {
        it->age_sec += sim_dt * ((std::abs(it->side) > 1.5f) ? 1.0f : weather_sky_.state().footprint_decay_mul);
        float max_age = (std::abs(it->side) > 1.5f) ? 140.0f : 95.0f;
        if (it->age_sec > max_age) it = footprints_.erase(it);
        else ++it;
    }
    origin_.sync();

    // Update Async Cell Streamer, Scrolling HeightClipmap, Weather & Director AI + Rig IK
    cells_.tick_async(static_cast<float>(origin_.world_x), static_cast<float>(origin_.world_z), workers_);
    height_clip_.update(static_cast<float>(origin_.world_x), static_cast<float>(origin_.world_z));
    weather_sky_.step(sim_dt, time_sec_, sun_elev_deg_, weather_, biome_row_, 1.0f, frame_idx_ == 0, sun_az_rad_);
    float camp_dist = std::hypot(static_cast<float>(origin_.world_x) - 4.6f, static_cast<float>(origin_.world_z) - 13.8f);
    float wind_lvl = weather_ == WeatherState::Blizzard ? 0.9f : 0.25f;

    const AtmosphereState& atmo = weather_sky_.state();
    // Warm golden-orange firelight + Cabin Wood Stove interior thermal glow!
    std::vector<LocalLightInject> static_lights;
    float flick = 0.88f + std::sin(time_sec_ * 14.0f) * 0.08f + std::sin(time_sec_ * 23.0f) * 0.06f;
    float cfy = HeightClipmap::terrain_height(4.6f, 13.8f) + 0.35f;
    static_lights.push_back({4.6f, cfy, 13.8f, 14.5f, 2.95f * flick, 2.05f * flick, 0.42f * flick});
    if (coop_.cabin().stove_heat > 0.12f) {
        float sh = coop_.cabin().stove_heat * flick;
        static_lights.push_back({HeightClipmap::CABIN_X + 1.15f, HeightClipmap::CABIN_BASE_Y + 0.95f, HeightClipmap::CABIN_Z + 0.85f,
                                 9.5f, 2.85f * sh, 0.98f * sh, 0.22f * sh});
    } else {
        static_lights.push_back({HeightClipmap::TOWER_X + 1.62f * HeightClipmap::LANDMARK_SCALE,
                                 HeightClipmap::TOWER_BASE_Y + 15.63f * HeightClipmap::TOWER_Y_SCALE,
                                 HeightClipmap::TOWER_Z - 1.84f * HeightClipmap::LANDMARK_SCALE,
                                 16.0f, 2.50f, 0.96f, 0.24f});
    }
    std::vector<LocalLightInject> lights = static_lights;
    bool flash_on = (settings_.flash_mode == 1) ||
                    (settings_.flash_mode == 0 && (atmo.night_aurora > 0.45f || weather_ == WeatherState::Blizzard));
    settings_.flash_active = flash_on;
    settings_.is_flying = !walk_grounded_;
    settings_.pom_enabled = pom_enabled_;
    settings_.auto_day_cycle = auto_day_cycle_;
    settings_.weather_idx = static_cast<int32_t>(weather_);
    settings_.fov_deg = feel_.fov_deg;
    settings_.exposure_mul = feel_.exposure_mul;
    settings_.wind_mul = feel_.wind_mul;
    settings_.blur_mul = feel_.blur_mul;
    settings_.cloud_scale = feel_.cloud_scale;
    settings_.cloud_shape = feel_.cloud_shape;
    settings_.cloud_cover_bias = feel_.cloud_cover_bias;
    settings_.cloud_sun_lit = feel_.cloud_sun_lit;
    settings_.cloud_contrast = feel_.cloud_contrast;
    settings_.cloud_warmth = feel_.cloud_warmth;
    settings_.cloud_shade = feel_.cloud_shade;
    settings_.cloud_speed = feel_.cloud_speed;
    settings_.stick_uv_x = feel_.stick_uv_x;
    settings_.stick_uv_y = feel_.stick_uv_y;
    settings_.stick_width = feel_.stick_width;
    settings_.stick_height = feel_.stick_height;
    settings_.stick_ao = feel_.stick_ao;
    settings_.stick_frost = feel_.stick_frost;
    settings_.stick_bright = feel_.stick_bright;
    settings_.stick_collar = feel_.stick_collar;
    settings_.ao_vertex = feel_.ao_vertex;
    settings_.ao_cavity = feel_.ao_cavity;
    settings_.ao_canopy = feel_.ao_canopy;
    settings_.ao_canopy_floor = feel_.ao_canopy_floor;
    settings_.ao_bounce = feel_.ao_bounce;
    settings_.ao_decal = feel_.ao_decal;
    settings_.wind_sway = feel_.wind_sway;
    settings_.wind_gust = feel_.wind_gust;
    settings_.wind_flutter = feel_.wind_flutter;
    settings_.wind_jitter = feel_.wind_jitter;
    settings_.wind_freq = feel_.wind_freq;
    settings_.wind_height = feel_.wind_height;
    settings_.leaf_uv_x = feel_.leaf_uv_x;
    settings_.leaf_uv_y = feel_.leaf_uv_y;
    settings_.leaf_alpha = feel_.leaf_alpha;
    settings_.leaf_snow = feel_.leaf_snow;
    settings_.leaf_bright = feel_.leaf_bright;
    settings_.leaf_wrap = feel_.leaf_wrap;
    settings_.gun_x = feel_.gun_x;
    settings_.gun_y = feel_.gun_y;
    settings_.gun_z = feel_.gun_z;
    settings_.gun_scale = feel_.gun_scale;
    settings_.gun_yaw_deg = feel_.gun_yaw_deg;
    settings_.gun_pitch_deg = feel_.gun_pitch_deg;
    settings_.gun_roll_deg = feel_.gun_roll_deg;
    settings_.gun_bob = feel_.gun_bob;
    settings_.tree_trunk_on = (feel_.tree_trunk_on >= 0.5f);
    settings_.tree_sdf_on = (feel_.tree_sdf_on >= 0.5f);
    settings_.tree_core_on = (feel_.tree_core_on >= 0.5f);
    settings_.tree_twig_on = (feel_.tree_twig_on >= 0.5f);
    settings_.tree_lod1_on = (feel_.tree_lod1_on >= 0.5f);
    settings_.tree_lod2_on = (feel_.tree_lod2_on >= 0.5f);
    settings_.tree_shadow_on = (feel_.tree_shadow_on >= 0.5f);
    settings_.tree_lod_mul = feel_.tree_lod_mul;
    settings_.biome_row = biome_row_;

    float vx_pre = static_cast<float>(origin_.world_x - prev_wx_) / std::max(0.004f, dt_sec);
    float vz_pre = static_cast<float>(origin_.world_z - prev_wz_) / std::max(0.004f, dt_sec);
    float pl_spd = std::hypot(vx_pre, vz_pre);
    const BeastTelemetry& pre_b = director_.telemetry();
    float b_dx = pre_b.pos.x - static_cast<float>(origin_.world_x), b_dz = pre_b.pos.z - static_cast<float>(origin_.world_z);
    float b_d = std::max(0.1f, std::hypot(b_dx, b_dz));
    bool look_at_beast = ((b_dx * fx + b_dz * fz) / b_d) > 0.65f;
    float move_noise = pl_spd / 9.0f * (weather_sky_.state().step_crunch_mul);
    CoopEventFlags coop_ev{};
    coop_.step(sim_dt, time_sec_, atmo, day_number_, pre_b.phase, pre_b.pos, pre_b.aggro,
               pre_b.frost_aura_rad, look_at_beast,
               {static_cast<float>(origin_.world_x), static_cast<float>(origin_.world_y), static_cast<float>(origin_.world_z)},
               {vx_pre, 0.0f, vz_pre}, yaw_, flash_on, move_noise, in_cabin_, (in_water_y > -100.0f),
               input.interact_act, input.attack_spear, input.toggle_walkie, input.cycle_marker, cells_, coop_ev);
    if (coop_ev.trigger_trap_flare) {
        audio_.play_3d(CLIP_TREE_SNAP, coop_ev.trap_flare_pos, 0.90f, 0.85f, true, 0.015f);
    }

    director_.step(sim_dt, time_sec_,
                   {static_cast<float>(origin_.world_x), static_cast<float>(origin_.world_y), static_cast<float>(origin_.world_z)},
                   pl_spd, {fx, 0.0f, fz}, flash_on, camp_dist < 7.8f, on_tower_, wind_lvl, cells_,
                   &coop_, day_number_, weather_ == WeatherState::Blizzard, weather_ == WeatherState::AuroraNight, &coop_ev);
    if (coop_ev.trigger_wood_knock) {
        audio_.play_3d(CLIP_TWIG_SNAP, coop_ev.wood_knock_pos, 0.85f, 0.56f, true, 0.008f);
    }
    if (coop_ev.trigger_mimic_voice) {
        audio_.play_3d(CLIP_BEAST_BREATH, coop_ev.mimic_pos, 0.78f, 1.38f, true, 0.012f);
    }
    const BeastTelemetry& beast = director_.telemetry();
    if (beast.damaged_tree_this_step) {
        cascaded_3d_.dirty_stamp_world(beast.damaged_tree_pos.x, beast.damaged_tree_pos.z, beast.damaged_tree_reach,
                                       atmo.sun_dir, atmo.sun_col, height_clip_, cells_);
        audio_.play_3d(CLIP_TREE_SNAP, beast.damaged_tree_pos, 0.95f, 0.94f, true, 0.008f);
        audio_.play_3d(CLIP_TREE_FALL, beast.damaged_tree_pos, 0.90f, 0.90f, true, 0.008f);
    }
    mobs_.step(sim_dt, time_sec_, beast, director_.preview_jaw_hint());
    mobs_.upload_bones_gl();
    beast_quake_ *= std::exp(-6.5f * sim_dt);
    quake_phase_ += sim_dt * 36.0f;
    for (const auto& ev : mobs_.consume_step_events()) {
        if (footprints_.size() >= 256u) footprints_.erase(footprints_.begin());
        footprints_.push_back({static_cast<double>(ev.pos.x), static_cast<double>(ev.pos.z),
                               ev.pos.y + 0.025f, ev.yaw, ev.side * 2.0f, 0.0f});
        float d_step = std::hypot(ev.pos.x - static_cast<float>(origin_.world_x),
                                  ev.pos.z - static_cast<float>(origin_.world_z));
        float seis = clampf(1.0f / (1.0f + d_step * d_step * 0.012f), 0.0f, 1.0f);
        beast_quake_ = std::min(1.0f, beast_quake_ + seis * (0.48f + beast.aggro * 0.45f));
        audio_.play_3d(CLIP_BEAST_THUD, ev.pos, 0.85f + beast.aggro * 0.35f, 0.86f + (ev.side > 0 ? 0.04f : -0.03f), true, 0.012f);
        if (beast.aggro > 0.55f && seis > 0.15f) {
            audio_.play_3d(CLIP_BEAST_RUMBLE, ev.pos, 0.50f * beast.aggro, 0.92f, false, 0.015f);
        }
    }
    settings_.fov_deg = feel_.fov_deg;
    settings_.exposure_mul = feel_.exposure_mul;
    settings_.wind_mul = feel_.wind_mul;
    settings_.blur_mul = feel_.blur_mul;
    settings_.cloud_scale = feel_.cloud_scale;
    settings_.cloud_shape = feel_.cloud_shape;
    settings_.cloud_cover_bias = feel_.cloud_cover_bias;
    settings_.cloud_sun_lit = feel_.cloud_sun_lit;
    settings_.cloud_contrast = feel_.cloud_contrast;
    settings_.cloud_warmth = feel_.cloud_warmth;
    settings_.cloud_shade = feel_.cloud_shade;
    settings_.cloud_speed = feel_.cloud_speed;
    settings_.stick_uv_x = feel_.stick_uv_x;
    settings_.stick_uv_y = feel_.stick_uv_y;
    settings_.stick_width = feel_.stick_width;
    settings_.stick_height = feel_.stick_height;
    settings_.stick_ao = feel_.stick_ao;
    settings_.stick_frost = feel_.stick_frost;
    settings_.stick_bright = feel_.stick_bright;
    settings_.stick_collar = feel_.stick_collar;
    settings_.ao_vertex = feel_.ao_vertex;
    settings_.ao_cavity = feel_.ao_cavity;
    settings_.ao_canopy = feel_.ao_canopy;
    settings_.ao_canopy_floor = feel_.ao_canopy_floor;
    settings_.ao_bounce = feel_.ao_bounce;
    settings_.ao_decal = feel_.ao_decal;
    settings_.wind_sway = feel_.wind_sway;
    settings_.wind_gust = feel_.wind_gust;
    settings_.wind_flutter = feel_.wind_flutter;
    settings_.wind_jitter = feel_.wind_jitter;
    settings_.wind_freq = feel_.wind_freq;
    settings_.wind_height = feel_.wind_height;
    settings_.leaf_uv_x = feel_.leaf_uv_x;
    settings_.leaf_uv_y = feel_.leaf_uv_y;
    settings_.leaf_alpha = feel_.leaf_alpha;
    settings_.leaf_snow = feel_.leaf_snow;
    settings_.leaf_bright = feel_.leaf_bright;
    settings_.leaf_wrap = feel_.leaf_wrap;
    settings_.gun_x = feel_.gun_x;
    settings_.gun_y = feel_.gun_y;
    settings_.gun_z = feel_.gun_z;
    settings_.gun_scale = feel_.gun_scale;
    settings_.gun_yaw_deg = feel_.gun_yaw_deg;
    settings_.gun_pitch_deg = feel_.gun_pitch_deg;
    settings_.gun_roll_deg = feel_.gun_roll_deg;
    settings_.gun_bob = feel_.gun_bob;
    settings_.tree_trunk_on = (feel_.tree_trunk_on >= 0.5f);
    settings_.tree_sdf_on = (feel_.tree_sdf_on >= 0.5f);
    settings_.tree_core_on = (feel_.tree_core_on >= 0.5f);
    settings_.tree_twig_on = (feel_.tree_twig_on >= 0.5f);
    settings_.tree_lod1_on = (feel_.tree_lod1_on >= 0.5f);
    settings_.tree_lod2_on = (feel_.tree_lod2_on >= 0.5f);
    settings_.tree_shadow_on = (feel_.tree_shadow_on >= 0.5f);
    settings_.tree_lod_mul = feel_.tree_lod_mul;
    settings_.biome_row = biome_row_;

    Vec3 flash_dir = {fx * cp, sp, fz * cp};
    if (flash_on) {
        // Handheld spotlight origin slightly right & below eye, aiming along full 3D view ray
        float hx = static_cast<float>(origin_.world_x) + rx * 0.20f + fx * 0.25f;
        float hy = static_cast<float>(origin_.world_y) - 0.22f;
        float hz = static_cast<float>(origin_.world_z) + rz * 0.20f + fz * 0.25f;
        lights.push_back({hx, hy, hz, 28.0f, 3.60f, 3.25f, 2.70f});

        // Single-ray 1-bounce flashlight VPL (slot 3): illuminates shadows/eaves around beam impact point!
        float hit_x = hx, hit_y = hy, hit_z = hz, hit_d = 0.0f;
        float alb_r = 0.80f, alb_g = 0.85f, alb_b = 0.92f;
        bool found_hit = false;
        for (int st = 1; st <= 8 && !found_hit; ++st) {
            float d = static_cast<float>(st) * 2.55f;
            float px = hx + flash_dir.x * d;
            float py = hy + flash_dir.y * d;
            float pz = hz + flash_dir.z * d;
            float gh = height_clip_.sample_cached(px, pz);
            if (py <= gh + 0.16f) {
                found_hit = true;
                hit_d = d;
                hit_x = px - flash_dir.x * 0.45f;
                hit_y = gh + 0.55f;
                hit_z = pz - flash_dir.z * 0.45f;
                if (biome_row_ == 2) { alb_r = 0.48f; alb_g = 0.40f; alb_b = 0.26f; }
                bool in_riv = (HeightClipmap::river_perp_dist(px, pz) < HeightClipmap::river_half_width(px) && gh < HeightClipmap::RIVER_Y + 0.15f);
                if (in_riv) { alb_r = 0.16f; alb_g = 0.26f; alb_b = 0.30f; }
                break;
            }
            int cx = static_cast<int>(std::floor(px / CellStreamer::CELL_SIZE));
            int cz = static_cast<int>(std::floor(pz / CellStreamer::CELL_SIZE));
            if (const SpatialCell* cell = cells_.find_cell(cx, cz)) {
                for (const auto& tr : cell->trees) {
                    if (py > tr.y + tr.h || py < tr.y) continue;
                    float dx = px - tr.x, dz = pz - tr.z;
                    float rad = (py > tr.y + tr.h * 0.30f) ? tr.crown_r : std::max(tr.r * 1.4f, 0.55f);
                    if (dx * dx + dz * dz < rad * rad) {
                        found_hit = true;
                        hit_d = d;
                        hit_x = px - flash_dir.x * 0.65f;
                        hit_y = std::max(gh + 0.45f, py);
                        hit_z = pz - flash_dir.z * 0.65f;
                        bool is_birch = ((tr.seed & 3) == 0 && tr.h < 10.5f);
                        alb_r = is_birch ? 0.72f : 0.24f;
                        alb_g = is_birch ? 0.68f : 0.36f;
                        alb_b = is_birch ? 0.58f : 0.22f;
                        break;
                    }
                }
            }
        }
        if (found_hit) {
            float att = clampf(1.0f - hit_d / 23.0f, 0.18f, 1.0f);
            float gain = att * att * 1.25f;
            lights.push_back({hit_x, hit_y, hit_z, 11.5f, gain * alb_r * 1.15f, gain * alb_g * 1.05f, gain * alb_b * 0.90f});
        }
    }

    // Physical Chop + Gravitational Fall Animation + Sound Telemetry + Dirty Rect Update!
    if (input.chop_tree) {
        Vec3 pos{}; float reach = 0.0f;
        if (cells_.chop_nearest_tree(static_cast<float>(origin_.world_x) + fx * 2.5f,
                                     static_cast<float>(origin_.world_z) + fz * 2.5f,
                                     5.5f, &pos, &reach,
                                     static_cast<float>(origin_.world_x), static_cast<float>(origin_.world_z))) {
            cascaded_3d_.dirty_stamp_world(pos.x, pos.z, reach, atmo.sun_dir, atmo.sun_col, height_clip_, cells_);
            director_.notify_player_sound(pos.x, pos.z, 1.45f);
            audio_.play_3d(CLIP_CHOP_0, pos, 0.95f, 0.96f, true, 0.025f);
            audio_.play_3d(CLIP_TREE_SNAP, pos, 0.85f, 1.0f, true, 0.015f);
            audio_.play_3d(CLIP_TREE_FALL, pos, 0.80f, 0.95f, true, 0.012f);
        }
    }

    cascaded_3d_.update({static_cast<float>(origin_.world_x), static_cast<float>(origin_.world_y), static_cast<float>(origin_.world_z)},
                        {fx, fz}, atmo.sun_dir, atmo.sun_col, height_clip_, cells_, static_lights, frame_idx_ == 0, biome_row_, dt_sec, &workers_);
    pak_.update_refl_map(static_cast<float>(origin_.world_x), static_cast<float>(origin_.world_z), cells_);

    // 3D Atmospheric Soundscape + Directional Wendigo Breath/Growls + Nocturnal Wood Creaks
    float riv_px = static_cast<float>(origin_.world_x);
    float riv_pz = HeightClipmap::river_center_z(riv_px);
    float wind_shelter = 0.0f;
    if (const SpatialCell* cc = cells_.find_cell(origin_.sector_x, origin_.sector_z)) {
        wind_shelter = clampf(static_cast<float>(cc->trees.size()) / 12.0f, 0.0f, 0.85f);
    }
    float stalk_lvl = (beast.state == WendigoState::Stalk || beast.state == WendigoState::Investigate) ? beast.terror : 0.0f;
    AudioListenerState alst{};
    alst.cam_pos = {static_cast<float>(origin_.world_x), static_cast<float>(origin_.world_y), static_cast<float>(origin_.world_z)};
    alst.cam_right = {rx, 0.0f, rz};
    alst.cam_fwd = {fx * cp, sp, fz * cp};
    alst.camp_pos = {4.6f, cfy - 0.35f, 13.8f};
    alst.river_pos = {riv_px, HeightClipmap::RIVER_Y, riv_pz};
    alst.wind_intensity = (weather_ == WeatherState::Blizzard ? 0.92f : (weather_ == WeatherState::BrokenDrift ? 0.45f : 0.25f));
    alst.wind_shelter = wind_shelter;
    alst.rain_lvl = (weather_ == WeatherState::ThawRain) ? 1.0f : 0.0f;
    alst.night_lvl = atmo.night_aurora;
    alst.terror_level = beast.terror;
    alst.stalk_pulse = stalk_lvl;
    alst.scream_pulse = beast.scream_pulse;
    alst.heartbeat_lvl = clampf((beast.terror - 0.15f) * 1.15f * clampf((camp_dist - 4.0f) / 10.0f, 0.2f, 1.0f), 0.0f, 1.0f);
    alst.walkie_static = coop_.active_walkie_static();
    alst.forest_silence = beast.forest_silence;
    alst.on_tower = on_tower_;
    audio_.set_listener(alst);

    beast_sfx_timer_ -= dt_sec;
    if (beast_sfx_timer_ <= 0.0f) {
        if (beast.scream_pulse > 0.45f) {
            audio_.play_3d(CLIP_BEAST_SCREECH, beast.pos + Vec3{0, 4.8f, 0}, 1.0f, 0.92f, true, 0.008f);
            beast_sfx_timer_ = 3.5f;
        } else if (beast.state == WendigoState::Hunt) {
            audio_.play_3d((frame_idx_ & 1u) ? CLIP_BEAST_GROWL_0 : CLIP_BEAST_GROWL_1, beast.pos + Vec3{0, 4.6f, 0}, 0.95f, 0.88f, true, 0.010f);
            beast_sfx_timer_ = 2.6f;
        } else if (beast.state == WendigoState::Stalk && beast.terror > 0.2f) {
            audio_.play_3d(CLIP_BEAST_BREATH, beast.pos + Vec3{0, 4.6f, 0}, 0.68f, 0.85f, false, 0.018f);
            beast_sfx_timer_ = 3.2f;
        } else {
            beast_sfx_timer_ = 2.0f;
        }
    }
    ambient_sfx_timer_ -= dt_sec;
    if (ambient_sfx_timer_ <= 0.0f) {
        float ang = static_cast<float>((frame_idx_ * 1103515245u) & 1023u) * (6.2831853f / 1024.0f);
        float rad = 18.0f + static_cast<float>((frame_idx_ >> 4) & 15u);
        Vec3 fx_p{static_cast<float>(origin_.world_x) + std::cos(ang) * rad, ground_y + 1.0f,
                  static_cast<float>(origin_.world_z) + std::sin(ang) * rad};
        if ((weather_ == WeatherState::ThawRain || weather_ == WeatherState::Blizzard) && ((frame_idx_ & 3u) == 0u)) {
            audio_.play_3d(CLIP_THUNDER_01, fx_p * 1.2f, 0.72f, 0.92f, true, 0.002f);
        } else {
            audio_.play_3d(CLIP_TWIG_SNAP, fx_p, 0.40f + 0.25f * atmo.night_aurora, 0.85f + ((frame_idx_ & 3u) * 0.08f), true, 0.018f);
        }
        ambient_sfx_timer_ = 5.5f + static_cast<float>((frame_idx_ * 7u) & 7u);
    }

    // Cull & Render inside Thermal Triangle Cap (scales down gracefully if thermal rung rises!)
    float aspect = static_cast<float>(hwc.active_w()) / std::max(1.0f, static_cast<float>(hwc.active_h()));
    Mat4 vp = mat4_mul(mat4_persp(46.0f * (3.14159265f / 180.0f), aspect, 0.3f, 540.0f), mat4_look(origin_.rel_pos, yaw_, pitch_));
    wildlife_.step_and_cull(sim_dt, time_sec_, origin_, vp, beast.pos, !beast.defeated, 135.0f);
    wildlife_.upload_instances_gl();
    uint32_t dyn_tri_cap = (hwc.rung() >= 2) ? 55000u : 0u;
    uint32_t dynamic_mob_tris = mobs_.tris_total() + wildlife_.visible_tris() + 650u;
    culler_.evaluate(origin_, yaw_, pitch_, {fx, 0.0f, fz}, vp, cells_.epoch(), cells_.active_cells(),
                     height_clip_, 7500u, dynamic_mob_tris, dyn_tri_cap, cull_out_, &cells_.falling_trees(), settings_.lod_level);

    float vx = static_cast<float>(origin_.world_x - prev_wx_) / std::max(0.004f, dt_sec);
    float vy = static_cast<float>(origin_.world_y - prev_wy_) / std::max(0.004f, dt_sec);
    float vz = static_cast<float>(origin_.world_z - prev_wz_) / std::max(0.004f, dt_sec);
    float horiz_spd = clampf(std::hypot(vx, vz) / 9.0f, 0.0f, 1.5f);
    Vec4 cam_vel{vx, vy, vz, horiz_spd};
    prev_wx_ = origin_.world_x; prev_wy_ = origin_.world_y; prev_wz_ = origin_.world_z;
    prev_yaw_ = yaw_; prev_pitch_ = pitch_;

    float inst_fps = 1.0f / clampf(dt_sec, 0.004f, 0.25f);
    smooth_fps_ += (inst_fps - smooth_fps_) * clampf(dt_sec * 4.5f, 0.04f, 0.35f);
    settings_.stat_fps = smooth_fps_;
    settings_.stat_tris = last_tris();
    settings_.stat_temp_n = clampf(coop_.local_player().body_temp * 0.01f, 0.0f, 1.0f);
    settings_.stat_dread_n = clampf(coop_.global_fear_pool() / 500.0f, 0.0f, 1.0f);
    settings_.stat_spear_heat = coop_.local_player().spear_heat;
    settings_.stat_cold_snap = coop_.cold_snap_intensity();
    settings_.stat_day_num = static_cast<float>(day_number_);
    settings_.stat_cabin_boards = static_cast<float>(coop_.active_board_count());
    settings_.stat_beast_armor = clampf(beast.frost_armor * 0.01f, 0.0f, 1.0f);
    settings_.stat_walkie_packed = coop_.walkie_active() ? (1.0f + coop_.active_walkie_static()) : 0.0f;
    settings_.is_hauling = coop_.local_player().hauling;

    // Update Water Splash Emitters & Wave Ages for Player, Wendigo & Caribou Herd wading/running in water!
    float* sage[4] = {&splash_age_.x, &splash_age_.y, &splash_age_.z, &splash_age_.w};
    for (int s = 0; s < 4; ++s) {
        splashes_[s].w = std::max(0.0f, splashes_[s].w - sim_dt * 0.55f);
        *sage[s] += sim_dt;
    }
    auto check_entity_water = [&](float ex, float ez, float ey_ground, float& out_wy) -> bool {
        float pdx = (ex - (-5.2f)) / 3.8f, pdz = (ez - 6.2f) / (3.8f * 0.72f);
        if (pdx * pdx + pdz * pdz < 1.0f && ey_ground < HeightClipmap::WATER_Y - 0.05f) {
            out_wy = HeightClipmap::WATER_Y; return true;
        }
        if (HeightClipmap::river_perp_dist(ex, ez) < HeightClipmap::river_half_width(ex) &&
            ey_ground < HeightClipmap::RIVER_Y - 0.05f) {
            out_wy = HeightClipmap::RIVER_Y; return true;
        }
        return false;
    };
    bool p_in_w = (walk_grounded_ && !on_bridge_ && in_water_y > -100.0f && (in_water_y - ground_y) > 0.01f);
    if (p_in_w) {
        float amp = clampf(0.45f + pl_spd * 0.18f, 0.40f, 1.35f);
        if (!prev_in_water_ || splash_age_.x > 0.42f) {
            splash_age_.x = 0.0f;
            if (!prev_in_water_) {
                audio_.play_3d(CLIP_SPLASH_0, {static_cast<float>(origin_.world_x), in_water_y, static_cast<float>(origin_.world_z)}, 0.72f, 0.96f, false, 0.04f);
                step_sfx_cd_ = std::max(step_sfx_cd_, 0.36f);
            }
        }
        splashes_[0] = {static_cast<float>(origin_.world_x), in_water_y, static_cast<float>(origin_.world_z), amp};
    }
    prev_in_water_ = p_in_w;

    float b_wy = 0.0f;
    bool b_in_w = check_entity_water(beast.pos.x, beast.pos.z, beast.pos.y, b_wy);
    if (b_in_w) {
        if (!beast_in_water_ || splash_age_.y > 0.38f) {
            splash_age_.y = 0.0f;
            if (!beast_in_water_) audio_.play_3d(CLIP_SPLASH_1, {beast.pos.x, b_wy, beast.pos.z}, 0.90f, 0.85f, true, 0.02f);
        }
        splashes_[1] = {beast.pos.x, b_wy, beast.pos.z, clampf(0.80f + beast.speed * 0.15f, 0.72f, 1.50f)};
    }
    beast_in_water_ = b_in_w;

    int mob_sp_idx = 2;
    for (size_t mi = 0; mi < mobs_.mobs().size() && mi < 16u; ++mi) {
        const auto& m = mobs_.mobs()[mi];
        float m_wy = 0.0f;
        bool m_in_w = check_entity_water(m.world_pos.x, m.world_pos.z, m.world_pos.y, m_wy);
        if (m_in_w && mob_sp_idx < 4) {
            if (!mobs_in_water_[mi] || *sage[mob_sp_idx] > 0.45f) {
                *sage[mob_sp_idx] = 0.0f;
                if (!mobs_in_water_[mi]) audio_.play_3d(CLIP_WADE_0, {m.world_pos.x, m_wy, m.world_pos.z}, 0.60f, 1.05f, false, 0.04f);
            }
            splashes_[mob_sp_idx] = {m.world_pos.x, m_wy, m.world_pos.z, clampf(0.48f + m.speed * 0.14f, 0.42f, 1.25f)};
            mob_sp_idx++;
        }
        mobs_in_water_[mi] = m_in_w;
    }

    // Distance-Synchronized Wendigo Seismic Footstep Camera Shake (applied strictly to render view matrix!)
    float shake_yaw = std::sin(quake_phase_ * 1.15f) * 0.0085f * beast_quake_ * feel_.shake_mul;
    float shake_pitch = std::abs(std::sin(quake_phase_)) * -0.014f * beast_quake_ * feel_.shake_mul;
    float shake_roll = std::cos(quake_phase_ * 0.85f) * 0.016f * beast_quake_ * feel_.shake_mul;

    Vec3 nearest_camp{4.6f, cfy - 0.35f, 13.8f};
    settings_.thermal_rung = hwc.rung();
    renderer_.render_frame(hwc.active_w(), hwc.active_h(), yaw_ + shake_yaw, pitch_ + shake_pitch, time_sec_,
                           origin_, cells_, height_clip_, cascaded_3d_, hero_shadow_,
                           weather_sky_, mobs_, pak_, cull_out_, lights,
                           settings_, footprints_, flash_dir, nearest_camp, frame_idx_, cam_vel,
                           beast.tree_shake, splashes_, &splash_age_, shake_roll, beast.terror, &wildlife_, &coop_);
    frame_idx_++;
}

void GameSimulation::set_view_state(double wx, double wy, double wz, float yaw, float pitch,
                                    WeatherState w, int32_t biome, float sun_elev, bool grounded, bool pom) {
    origin_.world_x = wx;
    origin_.world_y = wy;
    origin_.world_z = wz;
    prev_wx_ = wx; prev_wy_ = wy; prev_wz_ = wz;
    prev_yaw_ = yaw; prev_pitch_ = pitch;
    target_yaw_ = yaw; target_pitch_ = pitch;
    vel_y_ = 0.0f; landing_dip_ = 0.0f;
    on_bridge_ = false; on_tower_ = false;
    step_init_ = false;
    origin_.sync();
    yaw_ = yaw;
    pitch_ = pitch;
    renderer_.reset_temporal();
    weather_ = w;
    biome_row_ = biome;
    sun_elev_deg_ = sun_elev;
    auto_day_cycle_ = false;
    walk_grounded_ = grounded;
    pom_enabled_ = pom;
}

void GameSimulation::set_ui_overrides(bool menu_open, int32_t blur_level, int32_t flash_mode, bool sun_rays_on, bool refl_on, bool show_stats, int32_t lod_level) {
    settings_.menu_open = menu_open;
    settings_.blur_level = std::clamp(blur_level, 0, 3);
    settings_.flash_mode = std::clamp(flash_mode, 0, 2);
    settings_.sun_rays_on = sun_rays_on;
    settings_.refl_on = refl_on;
    settings_.show_stats = show_stats;
    settings_.lod_level = std::clamp(lod_level, 0, 2);
}

void GameSimulation::set_wendigo_preview(float wx, float wz, WendigoState st, float yaw, float crouch, float aggro, float jaw_open_hint) {
    director_.reset_for_preview(wx, wz, st, yaw, crouch, aggro, jaw_open_hint);
}

void GameSimulation::seed_wendigo_trail(float start_x, float start_z, float yaw, int count) {
    float fx = std::sin(yaw), fz = -std::cos(yaw);
    float rx = std::cos(yaw), rz = std::sin(yaw);
    for (int i = 0; i < count; ++i) {
        float t = static_cast<float>(i) * 1.15f;
        float side = (i & 1) ? 1.0f : -1.0f;
        float wx = start_x - fx * t + rx * (side * 0.26f);
        float wz = start_z - fz * t + rz * (side * 0.26f);
        float fy = HeightClipmap::terrain_height(wx, wz);
        footprints_.push_back({static_cast<double>(wx), static_cast<double>(wz), fy + 0.025f, yaw, side * 2.0f, static_cast<float>(i) * 0.8f});
    }
}

void GameSimulation::seed_demo_splash(float wx, float amp) {
    float wz = HeightClipmap::river_center_z(wx);
    splashes_[0] = {wx, HeightClipmap::RIVER_Y, wz, amp};
    splash_age_.x = 0.0f;
}

void GameSimulation::seed_demo_footprints() {
    footprints_.clear();
    for (int i = 0; i < 24; ++i) {
        float t = static_cast<float>(i) * 0.62f;
        float wx = -0.8f + std::sin(t * 0.14f) * 0.9f;
        float wz = 25.0f - t;
        float yaw = std::atan2(std::cos(t * 0.14f) * 0.14f * 0.9f, 1.0f);
        float side = (i & 1) ? 1.0f : -1.0f;
        float fx = wx + std::cos(yaw) * (side * 0.16f);
        float fz = wz + std::sin(yaw) * (side * 0.16f);
        float fy = HeightClipmap::terrain_height(fx, fz);
        footprints_.push_back({static_cast<double>(fx), static_cast<double>(fz), fy + 0.025f, yaw, side, static_cast<float>(24 - i) * 0.5f});
    }
}

} // namespace taiga
