#include "gameplay/wendigo_director.hpp"
#include "world/height_clipmap.hpp"
#include <algorithm>
#include <cmath>

namespace taiga {

namespace {
float wrap_angle(float a) {
    while (a > 3.14159265f) a -= 6.2831853f;
    while (a < -3.14159265f) a += 6.2831853f;
    return a;
}
} // namespace

void WendigoDirector::init(float start_wx, float start_wz) {
    preview_locked_ = false;
    preview_jaw_hint_ = 0.0f;
    tel_ = {};
    tel_.state = WendigoState::Patrol;
    tel_.tactic = WendigoTactic::UncannySigns;
    tel_.pos = {start_wx, HeightClipmap::terrain_height(start_wx, start_wz), start_wz};
    tel_.yaw = 2.85f;
    tel_.frost_armor = 100.0f;
    tel_.beast_hp = 100.0f;
    target_xz_ = tel_.pos;
    crumbs_.clear();
    crumbs_.reserve(48);
    has_crumb_anchor_ = false;
    patrol_angle_ = 0.65f;
    state_timer_ = 0.0f;
    investigate_timer_ = 0.0f;
    stalk_patience_ = 0.0f;
    tree_smash_cd_ = 4.0f;
    screech_cd_ = 0.0f;
    ability_cd_ = 5.0f;
    window_probe_cd_ = 4.0f;
    leap_timer_ = 0.0f;
    target_window_ = 0;
}

void WendigoDirector::reset_for_preview(float wx, float wz, WendigoState st, float yaw, float crouch, float aggro, float jaw_open_hint) {
    preview_locked_ = true;
    preview_jaw_hint_ = jaw_open_hint;
    tel_.state = st;
    tel_.pos = {wx, HeightClipmap::terrain_height(wx, wz), wz};
    tel_.yaw = yaw;
    tel_.speed = (st == WendigoState::Hunt) ? 6.8f : ((st == WendigoState::Patrol) ? 2.4f : 0.45f);
    tel_.crouch = crouch;
    tel_.aggro = aggro;
    tel_.terror = clampf(aggro * 0.85f, 0.0f, 1.0f);
    tel_.tree_shake = clampf(aggro, 0.25f, 1.0f);
    tel_.stealth_veiled = false;
    target_xz_ = tel_.pos;
}

void WendigoDirector::notify_player_sound(float wx, float wz, float intensity) {
    tel_.sound_level = std::min(1.8f, tel_.sound_level + intensity);
    float dx = wx - tel_.pos.x, dz = wz - tel_.pos.z;
    float d = std::hypot(dx, dz);
    float hear_rad = 32.0f + intensity * 62.0f;
    if (d < hear_rad && tel_.state != WendigoState::Retreat && !tel_.defeated) {
        target_xz_ = {wx, 0.0f, wz};
        if (tel_.state == WendigoState::Patrol && tel_.phase >= 2) {
            tel_.state = WendigoState::Investigate;
            investigate_timer_ = 7.5f;
            if (screech_cd_ <= 0.0f) {
                tel_.scream_pulse = 0.72f;
                screech_cd_ = 6.5f;
            }
        }
    }
}

void WendigoDirector::apply_combat_hit(float armor_melt, float lethal_damage) {
    if (tel_.defeated) return;
    tel_.frost_armor = std::max(0.0f, tel_.frost_armor - armor_melt);
    float armor_factor = (tel_.frost_armor > 15.0f) ? 0.06f : 1.0f;
    tel_.beast_hp = std::max(0.0f, tel_.beast_hp - lethal_damage * armor_factor);
    if (lethal_damage > 10.0f && tel_.frost_armor <= 15.0f) {
        tel_.scream_pulse = 1.0f;
        tel_.state = WendigoState::Retreat;
        state_timer_ = 0.0f;
    }
    if (tel_.beast_hp <= 0.01f) {
        tel_.defeated = true;
        tel_.tactic = WendigoTactic::Banished;
        tel_.speed = 0.0f;
        tel_.aggro = 0.0f;
    }
}

void WendigoDirector::step(float dt_sec, float time_sec, Vec3 player_pos, float player_speed,
                           Vec3 player_fwd, bool flashlight_on, bool in_campfire_warmth,
                           bool on_watchtower, float wind_intensity, CellStreamer& cells,
                           CoopSurvivalSystem* coop, int32_t day_number,
                           bool is_blizzard, bool is_aurora, CoopEventFlags* out_ev) {
    tel_.damaged_tree_this_step = false;
    if (tel_.defeated) {
        tel_.crouch = 1.0f;
        tel_.speed = 0.0f;
        return;
    }

    // Determine Escalating Game Phase from Day 1..10+
    int32_t new_phase = (day_number <= 3) ? 1 : ((day_number <= 6) ? 2 : ((day_number <= 9) ? 3 : 4));
    if (is_aurora && new_phase < 4) new_phase = std::min(4, new_phase + 1); // Aurora emboldens the beast!
    tel_.phase = new_phase;

    // Slow frost-armor regeneration outside direct stove/trap fire
    tel_.frost_armor = std::min(100.0f, tel_.frost_armor + dt_sec * (is_blizzard ? 2.4f : 0.7f));
    if (out_ev && (out_ev->wendigo_armor_melted > 0.0f || out_ev->wendigo_damage_dealt > 0.0f)) {
        apply_combat_hit(out_ev->wendigo_armor_melted, out_ev->wendigo_damage_dealt);
    }

    // Global Fear Pool (0..500) -> Wendigo Speed, Frost-Aura Radius & Cooldown Scaling
    float fear_pool = coop ? coop->global_fear_pool() : 45.0f;
    float fear_scale = clampf(fear_pool / 320.0f, 0.0f, 1.45f);
    tel_.frost_aura_rad = 6.0f + fear_scale * 5.8f + (is_blizzard ? 2.2f : 0.0f);

    tel_.sound_level = std::max(0.0f, tel_.sound_level - dt_sec * 0.42f);
    tel_.scream_pulse = std::max(0.0f, tel_.scream_pulse - dt_sec * 0.78f);
    tree_smash_cd_ = std::max(0.0f, tree_smash_cd_ - dt_sec);
    screech_cd_ = std::max(0.0f, screech_cd_ - dt_sec);
    ability_cd_ = std::max(0.0f, ability_cd_ - dt_sec * (1.0f + fear_scale * 0.55f));
    window_probe_cd_ = std::max(0.0f, window_probe_cd_ - dt_sec);
    leap_timer_ = std::max(0.0f, leap_timer_ - dt_sec);
    state_timer_ += dt_sec;

    if (player_speed > 3.6f) {
        tel_.sound_level = std::min(1.6f, tel_.sound_level + (player_speed - 3.0f) * 0.10f * dt_sec);
    }
    if (!has_crumb_anchor_) {
        last_crumb_pos_ = player_pos;
        has_crumb_anchor_ = true;
    } else if (std::hypot(player_pos.x - last_crumb_pos_.x, player_pos.z - last_crumb_pos_.z) >= 2.6f) {
        float str = in_campfire_warmth ? 0.35f : (0.95f - wind_intensity * 0.35f);
        if (crumbs_.size() >= 48u) crumbs_.erase(crumbs_.begin());
        crumbs_.push_back({player_pos.x, player_pos.z, clampf(str, 0.2f, 1.0f), 0.0f});
        last_crumb_pos_ = player_pos;
    }
    for (auto it = crumbs_.begin(); it != crumbs_.end();) {
        it->age_sec += dt_sec * (1.0f + wind_intensity * 0.85f);
        it->strength = std::max(0.0f, 1.0f - it->age_sec / 42.0f);
        if (it->age_sec >= 42.0f) it = crumbs_.erase(it);
        else ++it;
    }

    // 5-Player Utility Blackboard Scoring: Pick Best Target Across Slots 0..4
    Vec3 prey_pos = player_pos;
    float best_util = -1e9f;
    int best_slot = 0;
    int downed_slot = -1;
    if (coop) {
        const auto& pls = coop->players();
        for (int i = 0; i < CoopSurvivalSystem::MAX_PLAYERS; ++i) {
            const PlayerSlot& ps = pls[i];
            if (!ps.alive) continue;
            if (ps.downed) { downed_slot = i; continue; }
            float min_mate = 60.0f;
            for (int j = 0; j < CoopSurvivalSystem::MAX_PLAYERS; ++j) {
                if (i == j || !pls[j].alive || pls[j].downed) continue;
                min_mate = std::min(min_mate, std::hypot(pls[j].pos.x - ps.pos.x, pls[j].pos.z - ps.pos.z));
            }
            float d_beast = std::hypot(ps.pos.x - tel_.pos.x, ps.pos.z - tel_.pos.z);
            float cold_u = (100.0f - ps.body_temp) * 0.45f + (100.0f - ps.health) * 0.35f;
            float light_u = ps.has_light ? 14.0f : 0.0f;
            float cabin_def = ps.in_cabin ? (coop->active_board_count() * 14.0f) : 0.0f;
            float u = min_mate * 1.45f + ps.noise_radius * 2.1f + cold_u + light_u - d_beast * 0.55f - cabin_def;
            if (u > best_util) { best_util = u; best_slot = i; }
        }
        tel_.target_slot = best_slot;
        prey_pos = pls[best_slot].pos;
    }

    float dxp = player_pos.x - tel_.pos.x;
    float dzp = player_pos.z - tel_.pos.z;
    float dyp = (player_pos.y - 0.5f) - (tel_.pos.y + 4.80f);
    float dist_p = std::max(0.1f, std::hypot(dxp, dzp));
    float d_prey = std::max(0.1f, std::hypot(prey_pos.x - tel_.pos.x, prey_pos.z - tel_.pos.z));
    Vec2 dir_to_p = {dxp / dist_p, dzp / dist_p};

    float look_dot = -(dir_to_p.x * player_fwd.x + dir_to_p.y * player_fwd.z);
    bool spotted = (look_dot > 0.72f) && (dist_p < (flashlight_on ? 46.0f : 30.0f));

    float best_scent = 0.0f;
    Vec3 scent_target = target_xz_;
    for (const auto& c : crumbs_) {
        float cd = std::hypot(c.wx - tel_.pos.x, c.wz - tel_.pos.z);
        if (cd < 22.0f && c.strength > best_scent) {
            best_scent = c.strength;
            scent_target = {c.wx, 0.0f, c.wz};
        }
    }
    tel_.scent_lock = best_scent;

    if (preview_locked_) {
        float abs_yaw = std::atan2(dxp, -dzp);
        tel_.gaze_yaw = clampf(wrap_angle(abs_yaw - tel_.yaw), -1.05f, 1.05f);
        tel_.gaze_pitch = clampf(std::atan2(dyp, dist_p), -0.45f, 0.85f);
        tel_.pos.y = HeightClipmap::terrain_height(tel_.pos.x, tel_.pos.z);
        return;
    }

    // Cabin Window Blocking Check (boarded windows block LoS & indoor reach!)
    bool prey_shielded_in_cabin = coop && coop->players()[best_slot].in_cabin && coop->active_board_count() >= 3;
    tel_.stealth_veiled = (tel_.phase == 1);
    tel_.forest_silence = (tel_.phase == 1 && dist_p < 70.0f) ? clampf(0.45f + 0.35f * std::sin(time_sec * 0.45f), 0.0f, 0.85f) : 0.0f;

    // Phase-Specific Tactics & Environmental Interaction
    if (tel_.phase == 1) {
        // Phase 1 (Days 1-3 Uncanny): Never close in directly; spawn upright carcasses + wood knocks + silence!
        tel_.state = WendigoState::Patrol;
        tel_.tactic = WendigoTactic::UncannySigns;
        patrol_angle_ += dt_sec * 0.09f;
        target_xz_ = {player_pos.x + std::cos(patrol_angle_) * 56.0f, 0.0f,
                      player_pos.z + std::sin(patrol_angle_) * 56.0f};
        if (coop && out_ev && ability_cd_ <= 0.0f) {
            float sx = player_pos.x + std::cos(patrol_angle_ + 0.6f) * 32.0f;
            float sz = player_pos.z + std::sin(patrol_angle_ + 0.6f) * 32.0f;
            if ((static_cast<int>(time_sec) & 1) == 0) {
                coop->spawn_uncanny_carcass({sx, 0.0f, sz}, patrol_angle_);
            } else {
                out_ev->trigger_wood_knock = true;
                out_ev->wood_knock_pos = {sx, HeightClipmap::terrain_height(sx, sz) + 2.0f, sz};
            }
            ability_cd_ = 16.0f;
        }
    } else if (downed_slot >= 0 && tel_.phase >= 3 && coop) {
        // Bait Tactic: Guard downed player from flanking cover & ambush rescuers!
        const Vec3 dp = coop->players()[downed_slot].pos;
        float ba = time_sec * 0.55f;
        tel_.state = WendigoState::Stalk;
        tel_.tactic = WendigoTactic::DownedBait;
        target_xz_ = {dp.x + std::cos(ba) * 10.5f, 0.0f, dp.z + std::sin(ba) * 10.5f};
    } else {
        switch (tel_.state) {
            case WendigoState::Patrol: {
                patrol_angle_ += dt_sec * (0.095f + fear_scale * 0.04f);
                float orbit_r = (tel_.phase == 2) ? 38.0f : (tel_.phase == 4 ? 24.0f : 31.0f);
                target_xz_ = {HeightClipmap::CABIN_X + std::cos(patrol_angle_) * orbit_r, 0.0f,
                              HeightClipmap::CABIN_Z + std::sin(patrol_angle_) * orbit_r};
                tel_.tactic = (tel_.phase == 2) ? WendigoTactic::RidgelineStalk : WendigoTactic::DivideAndHerd;

                if (coop && out_ev && tel_.phase >= 2 && ability_cd_ <= 0.0f) {
                    Vec3 sab_p{};
                    if (coop->sabotage_nearest_marker(tel_.pos, sab_p)) {
                        ability_cd_ = 14.0f;
                    } else if (tel_.phase >= 2) {
                        out_ev->trigger_mimic_voice = true;
                        out_ev->mimic_pos = tel_.pos + Vec3{0.0f, 4.0f, 0.0f};
                        ability_cd_ = 12.0f;
                    }
                }
                if (best_scent > 0.35f && d_prey < 58.0f) {
                    target_xz_ = scent_target;
                    tel_.state = WendigoState::Investigate;
                    investigate_timer_ = 8.0f;
                } else if ((d_prey < 36.0f && !in_campfire_warmth) || tel_.phase == 4) {
                    tel_.state = WendigoState::Stalk;
                    stalk_patience_ = 0.0f;
                }
                break;
            }
            case WendigoState::Investigate: {
                investigate_timer_ -= dt_sec;
                if (best_scent > 0.45f) target_xz_ = scent_target;
                if (d_prey < 29.0f) {
                    tel_.state = WendigoState::Stalk;
                    stalk_patience_ = 0.0f;
                } else if (investigate_timer_ <= 0.0f) {
                    tel_.state = WendigoState::Patrol;
                }
                break;
            }
            case WendigoState::Stalk: {
                // Divide & Herd: position between isolated prey and the safe Cabin!
                if (tel_.phase >= 3 && d_prey > 14.0f && !prey_shielded_in_cabin) {
                    tel_.tactic = WendigoTactic::DivideAndHerd;
                    float cx = HeightClipmap::CABIN_X - prey_pos.x, cz = HeightClipmap::CABIN_Z - prey_pos.z;
                    float cl = std::max(0.1f, std::hypot(cx, cz));
                    target_xz_ = {prey_pos.x + (cx / cl) * 11.5f, 0.0f, prey_pos.z + (cz / cl) * 11.5f};
                } else {
                    tel_.tactic = WendigoTactic::RidgelineStalk;
                    float flank_ang = std::atan2(tel_.pos.z - prey_pos.z, tel_.pos.x - prey_pos.x) + dt_sec * (spotted ? 0.25f : -0.18f);
                    float desired_r = on_watchtower ? 16.5f : (spotted ? 22.0f : 15.5f);
                    target_xz_ = {prey_pos.x + std::cos(flank_ang) * desired_r, 0.0f,
                                  prey_pos.z + std::sin(flank_ang) * desired_r};
                }
                if (coop && tel_.phase >= 3 && ability_cd_ <= 0.0f) {
                    Vec3 snp{};
                    if (coop->snuff_nearest_fire_marker(tel_.pos, snp)) ability_cd_ = 10.0f;
                }
                stalk_patience_ += dt_sec * (spotted ? 0.55f : 1.15f) * (1.0f + fear_scale * 0.45f) * (flashlight_on ? 1.25f : 1.0f);
                if (tel_.phase >= 3 && ((d_prey < 14.0f && !in_campfire_warmth) || stalk_patience_ > 7.5f || tel_.phase == 4)) {
                    tel_.state = WendigoState::Hunt;
                    state_timer_ = 0.0f;
                    if (is_blizzard) leap_timer_ = 2.4f;
                    if (screech_cd_ <= 0.0f) {
                        tel_.scream_pulse = 1.0f;
                        screech_cd_ = 6.5f;
                    }
                } else if (d_prey > 56.0f && tel_.phase < 4) {
                    tel_.state = WendigoState::Patrol;
                }
                break;
            }
            case WendigoState::Hunt: {
                if (on_watchtower) {
                    tel_.tactic = WendigoTactic::DivideAndHerd;
                    float tw_ang = time_sec * 1.45f;
                    target_xz_ = {HeightClipmap::TOWER_X + std::cos(tw_ang) * 7.5f, 0.0f,
                                  HeightClipmap::TOWER_Z + std::sin(tw_ang) * 7.5f};
                    if (state_timer_ > 5.0f) { tel_.state = WendigoState::Retreat; state_timer_ = 0.0f; }
                } else if (coop && coop->players()[best_slot].in_cabin) {
                    // Pressure Switching: hit boarded window side, leap/rotate to another cabin window!
                    tel_.tactic = (leap_timer_ > 0.0f) ? WendigoTactic::BlizzardLeap : WendigoTactic::CabinPressureSwitch;
                    Vec3 wp = coop->cabin_window_world(target_window_);
                    target_xz_ = {wp.x + (wp.x - HeightClipmap::CABIN_X) * 0.45f, 0.0f, wp.z + (wp.z - HeightClipmap::CABIN_Z) * 0.45f};
                    float dw = std::hypot(wp.x - tel_.pos.x, wp.z - tel_.pos.z);
                    if (dw < 2.6f && window_probe_cd_ <= 0.0f) {
                        coop->damage_cabin_window(target_window_, 22.0f + fear_scale * 10.0f);
                        target_window_ = (target_window_ + 1) & 3; // Rotate immediately to next window!
                        window_probe_cd_ = 2.6f;
                        if (is_blizzard) leap_timer_ = 1.6f;
                    }
                    if (state_timer_ > 7.5f) { tel_.state = WendigoState::Retreat; state_timer_ = 0.0f; }
                } else {
                    tel_.tactic = (leap_timer_ > 0.0f) ? WendigoTactic::BlizzardLeap : WendigoTactic::DivideAndHerd;
                    target_xz_ = {prey_pos.x, 0.0f, prey_pos.z};
                    if (d_prey < 3.4f || in_campfire_warmth || state_timer_ > 6.5f) {
                        tel_.state = WendigoState::Retreat;
                        state_timer_ = 0.0f;
                        target_xz_ = {tel_.pos.x - dir_to_p.x * 38.0f, 0.0f, tel_.pos.z - dir_to_p.y * 38.0f};
                    }
                }
                break;
            }
            case WendigoState::Retreat: {
                if (state_timer_ > 4.8f || d_prey > 42.0f) {
                    tel_.state = WendigoState::Patrol;
                    state_timer_ = 0.0f;
                }
                break;
            }
        }
    }

    float tdx = target_xz_.x - tel_.pos.x;
    float tdz = target_xz_.z - tel_.pos.z;
    float tdist = std::hypot(tdx, tdz);
    float fear_spd = 1.0f + fear_scale * 0.34f;
    float des_speed = 0.0f;
    if (tel_.state == WendigoState::Patrol) des_speed = 2.8f * fear_spd;
    else if (tel_.state == WendigoState::Investigate) des_speed = 4.0f * fear_spd;
    else if (tel_.state == WendigoState::Stalk) des_speed = spotted ? 0.65f : (2.35f * fear_spd);
    else if (tel_.state == WendigoState::Hunt) des_speed = ((leap_timer_ > 0.0f) ? 11.4f : 7.1f) * fear_spd;
    else des_speed = 5.6f;

    if (tdist > 0.35f) {
        float step_yaw = std::atan2(tdx, -tdz);
        if (tel_.state == WendigoState::Stalk && dist_p < 28.0f) {
            step_yaw = std::atan2(dxp, -dzp);
        }
        float d_yaw = wrap_angle(step_yaw - tel_.yaw);
        tel_.yaw = wrap_angle(tel_.yaw + d_yaw * clampf(dt_sec * 5.2f, 0.0f, 1.0f));
        float mv = std::min(tdist, des_speed * dt_sec);
        float next_x = tel_.pos.x + (tdx / tdist) * mv;
        float next_z = tel_.pos.z + (tdz / tdist) * mv;
        // Boarded walls block Wendigo clipping inside the Cabin!
        float clx = next_x - HeightClipmap::CABIN_X, clz = next_z - HeightClipmap::CABIN_Z;
        if (std::abs(clx) < 3.45f * HeightClipmap::LANDMARK_SCALE && std::abs(clz) < 2.95f * HeightClipmap::LANDMARK_SCALE) {
            float dxw = 3.45f * HeightClipmap::LANDMARK_SCALE - std::abs(clx), dzw = 2.95f * HeightClipmap::LANDMARK_SCALE - std::abs(clz);
            if (dxw < dzw) next_x = HeightClipmap::CABIN_X + (clx >= 0 ? 3.45f * HeightClipmap::LANDMARK_SCALE : -3.45f * HeightClipmap::LANDMARK_SCALE);
            else           next_z = HeightClipmap::CABIN_Z + (clz >= 0 ? 2.95f * HeightClipmap::LANDMARK_SCALE : -2.95f * HeightClipmap::LANDMARK_SCALE);
        }
        tel_.pos.x = next_x;
        tel_.pos.z = next_z;
    }

    tel_.pos.y = HeightClipmap::terrain_height(tel_.pos.x, tel_.pos.z);
    tel_.speed += (des_speed - tel_.speed) * clampf(dt_sec * 6.0f, 0.0f, 1.0f);

    float target_crouch = (tel_.state == WendigoState::Stalk) ? 0.72f
                        : ((tel_.state == WendigoState::Hunt) ? 0.48f : 0.14f);
    float target_aggro = (tel_.state == WendigoState::Hunt) ? 1.0f
                       : ((tel_.state == WendigoState::Stalk) ? 0.76f
                       : ((tel_.state == WendigoState::Investigate) ? 0.45f : 0.18f));
    tel_.crouch += (target_crouch - tel_.crouch) * clampf(dt_sec * 3.8f, 0.0f, 1.0f);
    tel_.aggro += (target_aggro - tel_.aggro) * clampf(dt_sec * 3.5f, 0.0f, 1.0f);

    float prox_w = 1.0f - smoothstepf(clampf((dist_p - 8.0f) / 40.0f, 0.0f, 1.0f));
    tel_.terror = clampf(prox_w * (0.45f + 0.55f * tel_.aggro) + tel_.scream_pulse * 0.35f + fear_scale * 0.16f, 0.0f, 1.0f);
    tel_.tree_shake = clampf(tel_.speed / 6.0f, 0.12f, 1.0f) * (0.45f + 0.55f * tel_.aggro);

    float abs_yaw = std::atan2(dxp, -dzp);
    float rel_yaw = wrap_angle(abs_yaw - tel_.yaw);
    float want_gy = (std::abs(rel_yaw) > 2.35f && dist_p > 12.0f) ? 0.0f : clampf(rel_yaw, -1.05f, 1.05f);
    float want_gp = clampf(std::atan2(dyp, dist_p), -0.45f, 0.88f);
    float gaze_sm = clampf(dt_sec * 7.5f, 0.0f, 1.0f);
    tel_.gaze_yaw += (want_gy - tel_.gaze_yaw) * gaze_sm;
    tel_.gaze_pitch += (want_gp - tel_.gaze_pitch) * gaze_sm;

    if ((tel_.state == WendigoState::Hunt || tel_.state == WendigoState::Investigate) &&
        tree_smash_cd_ <= 0.0f && dist_p < 65.0f) {
        Vec3 tp{}; float tr_reach = 0.0f;
        if (cells.chop_nearest_tree(tel_.pos.x, tel_.pos.z, 2.35f, &tp, &tr_reach, tel_.pos.x, tel_.pos.z)) {
            tel_.damaged_tree_this_step = true;
            tel_.damaged_tree_pos = tp;
            tel_.damaged_tree_reach = tr_reach;
            tel_.scream_pulse = std::max(tel_.scream_pulse, 0.58f);
            tree_smash_cd_ = 7.5f;
        }
    }
}

} // namespace taiga
