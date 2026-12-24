#include "gameplay/cabin_survival.hpp"
#include "world/height_clipmap.hpp"
#include <algorithm>
#include <cmath>

namespace taiga {

void CoopSurvivalSystem::init(float spawn_wx, float spawn_wz) {
    cabin_ = CabinState{};
    markers_.fill(TrailMarker{});
    carcasses_.fill(UprightCarcass{});
    next_marker_slot_ = 0;
    next_carcass_slot_ = 0;

    // Seed 2 starter trail markers guiding from river bridge & watchtower back to cozy cabin!
    markers_[0] = {{HeightClipmap::CABIN_X - 2.2f * HeightClipmap::LANDMARK_SCALE, HeightClipmap::terrain_height(HeightClipmap::CABIN_X - 2.2f * HeightClipmap::LANDMARK_SCALE, HeightClipmap::CABIN_Z - 4.5f * HeightClipmap::LANDMARK_SCALE), HeightClipmap::CABIN_Z - 4.5f * HeightClipmap::LANDMARK_SCALE}, 0.4f, MarkerKind::TrailLantern, 300.0f, true, true};
    markers_[1] = {{2.0f, HeightClipmap::terrain_height(2.0f, -12.0f), -12.0f}, 0.2f, MarkerKind::ClothScrap, 300.0f, true, false};
    next_marker_slot_ = 2;

    static constexpr float kBotOff[4][2] = {{-1.8f, -1.6f}, {1.6f, -2.0f}, {0.4f, 0.8f}, {-3.2f, -3.5f}};
    for (int i = 0; i < MAX_PLAYERS; ++i) {
        PlayerSlot& p = players_[i];
        p = PlayerSlot{};
        if (i == 0) {
            p.pos = {spawn_wx, HeightClipmap::terrain_height(spawn_wx, spawn_wz), spawn_wz};
        } else {
            float bx = HeightClipmap::CABIN_X + kBotOff[i - 1][0] * HeightClipmap::LANDMARK_SCALE;
            float bz = HeightClipmap::CABIN_Z + kBotOff[i - 1][1] * HeightClipmap::LANDMARK_SCALE;
            p.pos = {bx, HeightClipmap::terrain_height(bx, bz), bz};
            p.bot_task = (i - 1) & 3;
            p.has_light = (i <= 2);
        }
    }
    global_fear_pool_ = 30.0f;
    cold_snap_ = 0.0f;
    walkie_on_ = false;
    effective_static_ = 0.0f;
    local_haul_coop_ = false;
}

Vec3 CoopSurvivalSystem::cabin_window_world(int idx) const {
    static constexpr float kOff[4][2] = {
        { 1.78f, -2.35f}, // 0: Front-East window
        {-2.85f,  0.00f}, // 1: West wall window
        { 2.85f,  0.00f}, // 2: East wall window
        { 0.00f,  2.35f}, // 3: North rear window
    };
    int i = std::clamp(idx, 0, 3);
    return {HeightClipmap::CABIN_X + kOff[i][0] * HeightClipmap::LANDMARK_SCALE, HeightClipmap::CABIN_BASE_Y + 1.45f * HeightClipmap::LANDMARK_SCALE, HeightClipmap::CABIN_Z + kOff[i][1] * HeightClipmap::LANDMARK_SCALE};
}

int32_t CoopSurvivalSystem::active_board_count() const {
    int32_t sum = 0;
    for (uint8_t b : cabin_.window_boards) if (b > 0) sum++;
    return sum;
}

void CoopSurvivalSystem::spawn_uncanny_carcass(Vec3 pos, float yaw) {
    UprightCarcass& c = carcasses_[next_carcass_slot_ % MAX_CARCASSES];
    c.pos = {pos.x, HeightClipmap::terrain_height(pos.x, pos.z), pos.z};
    c.yaw = yaw;
    c.active = true;
    next_carcass_slot_ = (next_carcass_slot_ + 1) % MAX_CARCASSES;
}

bool CoopSurvivalSystem::sabotage_nearest_marker(Vec3 wendigo_pos, Vec3& out_pos) {
    float best_d = 18.0f;
    TrailMarker* target = nullptr;
    for (auto& m : markers_) {
        if (!m.active || m.kind == MarkerKind::FakeWendigoBlaze) continue;
        float d = std::hypot(m.pos.x - wendigo_pos.x, m.pos.z - wendigo_pos.z);
        if (d < best_d) { best_d = d; target = &m; }
    }
    if (!target) return false;
    if (target->kind == MarkerKind::ClothScrap) {
        target->active = false; // Tear down trail marker!
    } else {
        // Carve deceptive fake blaze drifting target deeper into wilderness!
        target->kind = MarkerKind::FakeWendigoBlaze;
        target->lit = false;
        target->yaw += 1.45f;
    }
    out_pos = target->pos;
    return true;
}

bool CoopSurvivalSystem::snuff_nearest_fire_marker(Vec3 wendigo_pos, Vec3& out_pos) {
    float best_d = 14.0f;
    TrailMarker* target = nullptr;
    for (auto& m : markers_) {
        if (!m.active || !m.lit) continue;
        float d = std::hypot(m.pos.x - wendigo_pos.x, m.pos.z - wendigo_pos.z);
        if (d < best_d) { best_d = d; target = &m; }
    }
    if (!target) return false;
    target->lit = false;
    out_pos = target->pos;
    return true;
}

bool CoopSurvivalSystem::damage_cabin_window(int idx, float dmg) {
    int i = std::clamp(idx, 0, 3);
    if (cabin_.window_boards[i] == 0) return false;
    cabin_.window_hp[i] = std::max(0.0f, cabin_.window_hp[i] - dmg);
    if (cabin_.window_hp[i] <= 0.1f) {
        cabin_.window_boards[i] = 0;
        return true; // Breached!
    }
    return false;
}

void CoopSurvivalSystem::step(float dt_sec, float time_sec, const AtmosphereState& atmo,
                              int32_t /*day_number*/, int32_t /*wendigo_phase*/, Vec3 wendigo_pos,
                              float wendigo_aggro, float wendigo_frost_rad, bool wendigo_looking_at_local,
                              Vec3 local_pos, Vec3 local_vel, float local_yaw, bool local_light,
                              float local_move_noise, bool local_in_cabin, bool local_wet_hit,
                              bool act_pressed, bool attack_pressed, bool walkie_toggle, bool cycle_marker_pressed,
                              CellStreamer& /*cells*/, CoopEventFlags& out_ev) {
    out_ev = CoopEventFlags{};
    if (walkie_toggle && players_[0].walkie_battery > 1.0f) walkie_on_ = !walkie_on_;
    if (cycle_marker_pressed) {
        selected_marker_ = static_cast<MarkerKind>((static_cast<int>(selected_marker_) + 1) % 4);
    }

    // 1) Cabin Wood Stove Consumption & Cozy Indoor Environment
    cabin_.tea_cooldown = std::max(0.0f, cabin_.tea_cooldown - dt_sec);
    float target_heat = (cabin_.stove_fuel > 0.5f) ? clampf(0.35f + cabin_.stove_fuel * 0.0065f, 0.2f, 1.0f) : 0.0f;
    cabin_.stove_heat += (target_heat - cabin_.stove_heat) * clampf(dt_sec * 1.5f, 0.0f, 1.0f);
    cabin_.stove_fuel = std::max(0.0f, cabin_.stove_fuel - dt_sec * 0.22f);

    int open_windows = 4 - active_board_count();
    float cabin_draft_chill = static_cast<float>(open_windows) * 0.18f;

    // 2) Sync Local Player (Slot 0) Telemetry
    PlayerSlot& lp = players_[0];
    lp.pos = local_pos;
    lp.vel = local_vel;
    lp.yaw = local_yaw;
    lp.has_light = local_light;
    lp.in_cabin = local_in_cabin;
    if (local_wet_hit) lp.wetness = clampf(lp.wetness + 0.55f, 0.0f, 1.0f);
    float local_rug_noise = (local_in_cabin && cabin_.has_rugs) ? 0.35f : 1.0f;
    lp.noise_radius = clampf((1.4f + local_move_noise * 8.5f) * local_rug_noise, 0.8f, 18.0f);

    if (walkie_on_) {
        lp.walkie_battery = std::max(0.0f, lp.walkie_battery - dt_sec * 1.8f);
        if (lp.walkie_battery <= 0.05f) walkie_on_ = false;
    } else {
        lp.walkie_battery = std::min(100.0f, lp.walkie_battery + dt_sec * 0.4f); // Dynamo trickle
    }

    // 3) Contextual Player Actions: [ACT] inside Cabin (Board Windows / Stove / Tea / Rack / Rugs) OR Outdoors (Place Trail Marker / Fire Trap / Rescue Haul)
    Vec3 stove_w{HeightClipmap::CABIN_X + 1.65f * HeightClipmap::LANDMARK_SCALE, HeightClipmap::CABIN_BASE_Y + 0.82f * HeightClipmap::LANDMARK_SCALE, HeightClipmap::CABIN_Z + 1.15f * HeightClipmap::LANDMARK_SCALE};
    float d_stove = std::hypot(lp.pos.x - stove_w.x, lp.pos.z - stove_w.z);
    if (act_pressed) {
        if (lp.in_cabin) {
            if (d_stove < 2.35f) {
                if (cabin_.wood_logs_stock > 0 && cabin_.stove_fuel < 90.0f) {
                    cabin_.stove_fuel = std::min(100.0f, cabin_.stove_fuel + 35.0f);
                    cabin_.wood_logs_stock--;
                }
                if (cabin_.stove_heat > 0.25f) {
                    lp.spear_heat = 1.0f; // Heat iron spear tip on glowing stove!
                    if (cabin_.tea_cooldown <= 0.0f) {
                        lp.body_temp = std::min(100.0f, lp.body_temp + 28.0f);
                        lp.stamina = 100.0f;
                        lp.dread = std::max(0.0f, lp.dread - 18.0f);
                        cabin_.tea_cooldown = 18.0f;
                    }
                }
            } else {
                // Board nearest open/damaged window OR build Drying Rack / Rugs!
                int best_w = -1;
                float bw_d = 2.6f;
                for (int w = 0; w < 4; ++w) {
                    Vec3 wp = cabin_window_world(w);
                    float d = std::hypot(lp.pos.x - wp.x, lp.pos.z - wp.z);
                    if (d < bw_d && cabin_.window_boards[w] < 2) { bw_d = d; best_w = w; }
                }
                if (best_w >= 0 && cabin_.wood_logs_stock > 0) {
                    cabin_.window_boards[best_w]++;
                    cabin_.window_hp[best_w] = cabin_.window_boards[best_w] * 55.0f;
                    cabin_.wood_logs_stock--;
                } else if (!cabin_.has_drying_rack && cabin_.wood_logs_stock > 0) {
                    cabin_.has_drying_rack = true;
                    cabin_.wood_logs_stock--;
                } else if (!cabin_.has_rugs) {
                    cabin_.has_rugs = true;
                }
            }
        } else {
            // Check downed teammate rescue/haul OR place Trail Marker / Resin Trap
            bool rescued = false;
            for (int i = 1; i < MAX_PLAYERS; ++i) {
                if (players_[i].downed && std::hypot(players_[i].pos.x - lp.pos.x, players_[i].pos.z - lp.pos.z) < 2.8f) {
                    lp.hauling = !lp.hauling;
                    players_[i].hauling = lp.hauling;
                    rescued = true;
                    break;
                }
            }
            if (!rescued) {
                TrailMarker& m = markers_[next_marker_slot_ % MAX_MARKERS];
                float fx = std::sin(lp.yaw), fz = -std::cos(lp.yaw);
                float mx = lp.pos.x + fx * 1.15f, mz = lp.pos.z + fz * 1.15f;
                m.pos = {mx, HeightClipmap::terrain_height(mx, mz), mz};
                m.yaw = lp.yaw;
                m.kind = selected_marker_;
                m.active = true;
                m.lit = (selected_marker_ == MarkerKind::TrailLantern || selected_marker_ == MarkerKind::ResinFireTrap);
                m.fuel_sec = (selected_marker_ == MarkerKind::ResinFireTrap) ? 45.0f : 220.0f;
                next_marker_slot_ = (next_marker_slot_ + 1) % MAX_MARKERS;
            }
        }
    }

    // 4) Spear Combat & Pine-Resin Fire Traps vs Wendigo
    lp.spear_heat = std::max(0.0f, lp.spear_heat - dt_sec * 0.045f);
    if (d_stove < 2.4f && cabin_.stove_heat > 0.35f) {
        lp.spear_heat = std::min(1.0f, lp.spear_heat + dt_sec * 0.65f);
    }
    if (attack_pressed) {
        float bw_d = std::hypot(wendigo_pos.x - lp.pos.x, wendigo_pos.z - lp.pos.z);
        if (bw_d < 4.8f) {
            if (lp.spear_heat > 0.25f) {
                out_ev.wendigo_armor_melted += 26.0f + lp.spear_heat * 18.0f;
                out_ev.wendigo_damage_dealt += 22.0f;
                lp.spear_heat = std::max(0.0f, lp.spear_heat - 0.35f);
            } else {
                out_ev.hit_wendigo_armored = true;
                out_ev.wendigo_damage_dealt += 2.0f; // Bare iron barely scratches Frost Armor!
            }
        }
    }

    // Stove thermal radius + active Pine-Resin Fire Traps melt Wendigo Frost Armor
    float d_beast_stove = std::hypot(wendigo_pos.x - stove_w.x, wendigo_pos.z - stove_w.z);
    if (d_beast_stove < 7.5f && cabin_.stove_heat > 0.25f) {
        out_ev.wendigo_armor_melted += cabin_.stove_heat * 9.5f * dt_sec;
    }
    for (auto& m : markers_) {
        if (!m.active) continue;
        if (m.lit) {
            m.fuel_sec -= dt_sec;
            if (m.fuel_sec <= 0.0f) m.lit = false;
            if (m.kind == MarkerKind::ResinFireTrap && m.lit) {
                float bd = std::hypot(wendigo_pos.x - m.pos.x, wendigo_pos.z - m.pos.z);
                if (bd < 4.5f) {
                    out_ev.wendigo_armor_melted += 42.0f;
                    out_ev.wendigo_damage_dealt += 18.0f;
                    out_ev.trigger_trap_flare = true;
                    out_ev.trap_flare_pos = m.pos;
                    m.active = false;
                }
            }
        }
    }

    // 5) Update All 5 Players: AI Teammate Roles, Warmth, Wetness, Isolation, Dread, Downed/Rescue
    local_haul_coop_ = false;
    float beast_d0 = std::hypot(wendigo_pos.x - lp.pos.x, wendigo_pos.z - lp.pos.z);
    float d_camp0 = std::hypot(lp.pos.x - 4.6f, lp.pos.z - 13.8f);

    for (int i = 0; i < MAX_PLAYERS; ++i) {
        PlayerSlot& pl = players_[i];
        if (!pl.alive) continue;

        if (i > 0) {
            // Simple goal-driven 4-teammate AI co-op behavior
            pl.task_timer -= dt_sec;
            float db = std::hypot(wendigo_pos.x - pl.pos.x, wendigo_pos.z - pl.pos.z);
            if (!pl.downed && db < 3.1f && wendigo_aggro > 0.65f) {
                pl.health = std::max(0.0f, pl.health - dt_sec * 24.0f);
                if (pl.health <= 1.0f) { pl.downed = true; pl.dread = 95.0f; }
            }
            if (pl.downed) {
                // Local haul drag pulls teammate toward cabin & revives
                if (lp.hauling && std::hypot(lp.pos.x - pl.pos.x, lp.pos.z - pl.pos.z) < 3.4f) {
                    pl.pos.x += (lp.pos.x - pl.pos.x) * clampf(dt_sec * 4.5f, 0.0f, 1.0f);
                    pl.pos.z += (lp.pos.z - pl.pos.z) * clampf(dt_sec * 4.5f, 0.0f, 1.0f);
                    pl.pos.y = HeightClipmap::terrain_height(pl.pos.x, pl.pos.z);
                    if (std::hypot(pl.pos.x - HeightClipmap::CABIN_X, pl.pos.z - HeightClipmap::CABIN_Z) < 4.0f) {
                        pl.downed = false; pl.health = 55.0f; lp.hauling = false; pl.hauling = false;
                    }
                }
            } else {
                // Check if teammate can assist local hauling (2-player log/rescue boost!)
                float dl0 = std::hypot(pl.pos.x - lp.pos.x, pl.pos.z - lp.pos.z);
                if (lp.hauling && dl0 < 3.2f) local_haul_coop_ = true;

                Vec3 goal{HeightClipmap::CABIN_X + std::cos(i * 1.4f) * 1.4f, 0.0f, HeightClipmap::CABIN_Z + std::sin(i * 1.4f) * 1.2f};
                if (atmo.night_aurora < 0.45f && db > 20.0f && cabin_.wood_logs_stock < 8 && (i == 1 || i == 2)) {
                    float f_ang = time_sec * 0.14f + static_cast<float>(i) * 2.3f;
                    goal = {HeightClipmap::CABIN_X + std::cos(f_ang) * 15.0f, 0.0f, HeightClipmap::CABIN_Z + std::sin(f_ang) * 15.0f - 10.0f};
                    if (pl.task_timer <= 0.0f) { cabin_.wood_logs_stock = std::min(12, cabin_.wood_logs_stock + 1); pl.task_timer = 14.0f; }
                } else if (i == 3 && !lp.hauling) {
                    // Follower / flanker stays ~4-8m near user unless panicked
                    goal = {lp.pos.x - std::cos(lp.yaw) * 4.5f, 0.0f, lp.pos.z - std::sin(lp.yaw) * 4.5f};
                }
                float gdx = goal.x - pl.pos.x, gdz = goal.z - pl.pos.z;
                float gd = std::hypot(gdx, gdz);
                float spd = (db < 18.0f) ? 4.8f : 2.6f;
                if (gd > 0.65f) {
                    pl.vel = {(gdx / gd) * spd, 0.0f, (gdz / gd) * spd};
                    pl.pos.x += pl.vel.x * dt_sec;
                    pl.pos.z += pl.vel.z * dt_sec;
                    pl.yaw = std::atan2(gdx, -gdz);
                    pl.noise_radius = spd * 1.5f;
                } else {
                    pl.vel = {};
                    pl.noise_radius = 0.8f;
                }
                pl.pos.y = HeightClipmap::terrain_height(pl.pos.x, pl.pos.z);
                pl.in_cabin = HeightClipmap::is_inside_cabin(pl.pos.x, pl.pos.z, pl.pos.y + 0.5f);
                if (pl.in_cabin && cabin_.stove_fuel < 45.0f && cabin_.wood_logs_stock > 0 && pl.task_timer <= 0.0f) {
                    cabin_.stove_fuel = std::min(100.0f, cabin_.stove_fuel + 25.0f);
                    cabin_.wood_logs_stock--;
                    pl.task_timer = 10.0f;
                }
            }
        }

        // Common Heat, Wetness & Dread Update (0..100)
        float d_fire = std::hypot(pl.pos.x - 4.6f, pl.pos.z - 13.8f);
        bool near_warmth = (pl.in_cabin && cabin_.stove_heat > 0.15f) || (d_fire < 5.5f);
        float dry_rate = (pl.in_cabin && cabin_.has_drying_rack) ? 0.35f : (near_warmth ? 0.14f : 0.02f);
        pl.wetness = std::max(0.0f, pl.wetness - dt_sec * dry_rate);

        if (near_warmth) {
            float warm_gain = (pl.in_cabin ? (11.0f * cabin_.stove_heat - cabin_draft_chill * 4.5f) : 7.5f);
            pl.body_temp = clampf(pl.body_temp + std::max(1.5f, warm_gain) * dt_sec, 0.0f, 100.0f);
        } else {
            float chill = (2.1f * atmo.body_heat_drain + pl.wetness * 3.8f) * (pl.has_light ? 0.85f : 1.0f);
            pl.body_temp = clampf(pl.body_temp - chill * dt_sec, 0.0f, 100.0f);
        }

        // Isolation from nearest healthy teammate
        float min_mate_d = 99.0f;
        for (int j = 0; j < MAX_PLAYERS; ++j) {
            if (i == j || players_[j].downed || !players_[j].alive) continue;
            min_mate_d = std::min(min_mate_d, std::hypot(players_[j].pos.x - pl.pos.x, players_[j].pos.z - pl.pos.z));
        }
        float iso_w = smoothstepf(clampf((min_mate_d - 10.0f) / 26.0f, 0.0f, 1.0f));
        float dark_w = clampf(atmo.night_aurora * (pl.has_light ? 0.25f : 1.0f), 0.0f, 1.0f);
        float cold_w = clampf((40.0f - pl.body_temp) / 40.0f, 0.0f, 1.0f);
        float beast_d = std::hypot(wendigo_pos.x - pl.pos.x, wendigo_pos.z - pl.pos.z);
        float sight_w = clampf(1.0f - beast_d / 32.0f, 0.0f, 1.0f) * (0.4f + 0.6f * wendigo_aggro);
        if (i == 0 && wendigo_looking_at_local && beast_d < 36.0f) sight_w = std::max(sight_w, 0.65f);

        // Cozy Cabin Sanity Loop: gathering indoors drains team Dread!
        int inside_cnt = 0;
        for (const auto& pp : players_) if (pp.in_cabin && !pp.downed) inside_cnt++;
        if (pl.in_cabin && cabin_.stove_heat > 0.20f) {
            float sanity_drain = 4.2f + static_cast<float>(inside_cnt) * 1.4f + (cabin_.has_rugs ? 1.5f : 0.0f);
            pl.dread = std::max(0.0f, pl.dread - sanity_drain * dt_sec);
        } else {
            float dread_gain = (iso_w * 3.8f + dark_w * 2.4f + cold_w * 3.2f + sight_w * 11.5f);
            float calm = (d_fire < 5.5f) ? 3.5f : 1.0f;
            pl.dread = clampf(pl.dread + (dread_gain - calm) * dt_sec, 0.0f, 100.0f);
        }
    }

    // 6) Global Fear Pool + Cold-Snap Warning + Walkie Static
    float sum_dread = 0.0f;
    for (const auto& pp : players_) sum_dread += pp.dread;
    global_fear_pool_ = sum_dread;

    float snap_cold = clampf((45.0f - lp.body_temp) / 38.0f, 0.0f, 1.0f);
    float snap_aura = clampf(1.0f - (beast_d0 - 3.0f) / std::max(6.0f, wendigo_frost_rad), 0.0f, 1.0f);
    float target_snap = std::max(snap_cold * 0.72f, snap_aura);
    cold_snap_ += (target_snap - cold_snap_) * clampf(dt_sec * 4.5f, 0.0f, 1.0f);

    float beast_static = clampf(1.0f - beast_d0 / 34.0f, 0.0f, 1.0f) * 0.85f;
    effective_static_ = walkie_on_ ? clampf(std::max(atmo.walkie_static, beast_static), 0.08f, 1.0f) : 0.0f;
    (void)d_camp0;
}

} // namespace taiga
