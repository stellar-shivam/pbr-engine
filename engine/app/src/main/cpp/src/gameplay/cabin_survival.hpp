#pragma once
// 5-Player Co-op Survival State, Cozy Cabin Renovation/Defense, Trail Markers, Hauling & Fear Pool
#include "core/neon_math.hpp"
#include "lighting/weather_sky.hpp"
#include "world/cell_streamer.hpp"
#include <array>
#include <cstdint>

namespace taiga {

enum class MarkerKind : uint8_t {
    AxeBlaze = 0,
    ClothScrap = 1,
    TrailLantern = 2,
    ResinFireTrap = 3,
    FakeWendigoBlaze = 4, // Phase 2 sabotage!
};

struct TrailMarker {
    Vec3 pos{};
    float yaw = 0.0f;
    MarkerKind kind = MarkerKind::ClothScrap;
    float fuel_sec = 180.0f; // Traps/lanterns burn out or get snuffed
    bool active = false;
    bool lit = false;
};

struct UprightCarcass {
    Vec3 pos{};
    float yaw = 0.0f;
    bool active = false;
};

struct PlayerSlot {
    Vec3 pos{};
    Vec3 vel{};
    float yaw = 0.0f;
    float health = 100.0f;
    float body_temp = 95.0f;      // 0..100 warmth (<25 hypothermia)
    float wetness = 0.0f;         // 0..1 (thin-ice/damp fog, cleared by drying rack/stove)
    float stamina = 100.0f;       // 0..100
    float dread = 6.0f;           // 0..100 (feeds Global Fear Pool!)
    float noise_radius = 1.0f;    // Meters audible (reduced indoors on rugs)
    float walkie_battery = 100.0f;
    float spear_heat = 0.0f;      // 0..1 stove-heated spear melts Wendigo frost armor
    float frost_bite_accum = 0.0f;
    float rescue_progress = 0.0f;
    int32_t bot_task = 0;         // 0=ForageTimber, 1=WarmAtCabin, 2=Rescue/Support, 3=PatrolLantern
    float task_timer = 0.0f;
    bool has_light = false;
    bool in_cabin = false;
    bool downed = false;
    bool alive = true;
    bool hauling = false;
};

struct CabinState {
    uint8_t window_boards[4]{1, 0, 1, 0}; // 0=open draft/attack gap, 1=patched, 2=fortified timber
    float window_hp[4]{45.0f, 0.0f, 45.0f, 0.0f};
    float stove_fuel = 68.0f;    // 0..100 firewood logs
    float stove_heat = 0.72f;    // 0..1 thermal output
    bool has_drying_rack = false;
    bool has_rugs = false;
    bool has_tea_pot = true;
    int32_t wood_logs_stock = 4;
    int32_t pine_resin_stock = 2;
    float tea_cooldown = 0.0f;
    float cozy_sanity_timer = 0.0f;
};

struct CoopEventFlags {
    bool trigger_wood_knock = false;
    Vec3 wood_knock_pos{};
    bool trigger_ice_crack = false;
    bool trigger_mimic_voice = false;
    Vec3 mimic_pos{};
    bool trigger_trap_flare = false;
    Vec3 trap_flare_pos{};
    bool hit_wendigo_armored = false;
    float wendigo_damage_dealt = 0.0f;
    float wendigo_armor_melted = 0.0f;
};

class CoopSurvivalSystem {
public:
    static constexpr int MAX_PLAYERS = 5;
    static constexpr int MAX_MARKERS = 64;
    static constexpr int MAX_CARCASSES = 16;

    void init(float spawn_wx, float spawn_wz);

    void step(float dt_sec, float time_sec, const AtmosphereState& atmo,
              int32_t day_number, int32_t wendigo_phase, Vec3 wendigo_pos,
              float wendigo_aggro, float wendigo_frost_rad, bool wendigo_looking_at_local,
              Vec3 local_pos, Vec3 local_vel, float local_yaw, bool local_light,
              float local_move_noise, bool local_in_cabin, bool local_wet_hit,
              bool act_pressed, bool attack_pressed, bool walkie_toggle, bool cycle_marker_pressed,
              CellStreamer& cells, CoopEventFlags& out_ev);

    // Phase 1 / Phase 2 AI interactions cleanly driven by WendigoDirector
    void spawn_uncanny_carcass(Vec3 pos, float yaw);
    bool sabotage_nearest_marker(Vec3 wendigo_pos, Vec3& out_pos);
    bool snuff_nearest_fire_marker(Vec3 wendigo_pos, Vec3& out_pos);
    bool damage_cabin_window(int idx, float dmg);
    Vec3 cabin_window_world(int idx) const;

    PlayerSlot& local_player() { return players_[0]; }
    const PlayerSlot& local_player() const { return players_[0]; }
    const std::array<PlayerSlot, MAX_PLAYERS>& players() const { return players_; }
    const CabinState& cabin() const { return cabin_; }
    CabinState& cabin_mut() { return cabin_; }
    const std::array<TrailMarker, MAX_MARKERS>& markers() const { return markers_; }
    const std::array<UprightCarcass, MAX_CARCASSES>& carcasses() const { return carcasses_; }

    float global_fear_pool() const { return global_fear_pool_; } // 0..500 sum of all 5 players' dread!
    float cold_snap_intensity() const { return cold_snap_; }    // 0..1 edge frost + breath cadence
    bool walkie_active() const { return walkie_on_; }
    float active_walkie_static() const { return effective_static_; }
    MarkerKind selected_marker_kind() const { return selected_marker_; }
    bool is_hauling_boosted() const { return local_haul_coop_; }
    float haul_speed_multiplier() const { return players_[0].hauling ? (local_haul_coop_ ? 1.25f : 0.62f) : 1.0f; }
    int32_t active_board_count() const;

private:
    std::array<PlayerSlot, MAX_PLAYERS> players_{};
    CabinState cabin_{};
    std::array<TrailMarker, MAX_MARKERS> markers_{};
    std::array<UprightCarcass, MAX_CARCASSES> carcasses_{};
    int next_marker_slot_ = 0;
    int next_carcass_slot_ = 0;

    float global_fear_pool_ = 30.0f;
    float cold_snap_ = 0.0f;
    bool walkie_on_ = false;
    float effective_static_ = 0.0f;
    bool local_haul_coop_ = false;
    MarkerKind selected_marker_ = MarkerKind::TrailLantern;
    float downed_haul_log_timer_ = 0.0f;
};

} // namespace taiga
