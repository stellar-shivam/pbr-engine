#pragma once
// 4-Phase Fear-Fueled Utility AI + 5-Player Blackboard + Sabotage/Bait/Frost-Armor Wendigo Director
#include "core/neon_math.hpp"
#include "gameplay/cabin_survival.hpp"
#include "world/cell_streamer.hpp"
#include <cstdint>
#include <vector>

namespace taiga {

enum class WendigoState : uint8_t {
    Patrol = 0,
    Investigate = 1,
    Stalk = 2,
    Hunt = 3,
    Retreat = 4,
};

enum class WendigoTactic : uint8_t {
    UncannySigns = 0,
    RidgelineStalk = 1,
    DivideAndHerd = 2,
    DownedBait = 3,
    CabinPressureSwitch = 4,
    BlizzardLeap = 5,
    Banished = 6,
};

struct ScentCrumb {
    float wx = 0.0f;
    float wz = 0.0f;
    float strength = 1.0f;
    float age_sec = 0.0f;
};

struct BeastTelemetry {
    WendigoState state = WendigoState::Patrol;
    WendigoTactic tactic = WendigoTactic::UncannySigns;
    Vec3 pos{12.5f, 9.0f, 5.5f};
    float yaw = 2.75f;
    float speed = 0.0f;
    float crouch = 0.15f;        // 0=tall towering stand, 1=deep predatory stalk crouch
    float aggro = 0.25f;         // 0..1 psychopathic tension / hunt fervor
    float terror = 0.0f;         // 0..1 player dread intensity
    float scream_pulse = 0.0f;   // 1..0 decay spike on state shriek / tree smash
    float gaze_yaw = 0.0f;       // Local head yaw toward target (-1.1..+1.1 rad)
    float gaze_pitch = 0.0f;     // Vertical pitch (-0.5..+0.9 rad)
    float sound_level = 0.0f;
    float scent_lock = 0.0f;
    float tree_shake = 0.0f;
    bool damaged_tree_this_step = false;
    Vec3 damaged_tree_pos{};
    float damaged_tree_reach = 0.0f;

    // 4-Phase Co-op Horror AI & Frost Armor State
    int32_t phase = 1;           // 1=Uncanny(D1-3), 2=Stalker(D4-6), 3=Aggressive(D7-9), 4=Manhunt(D10+)
    int32_t target_slot = 0;     // 0..4 player currently hunted
    float frost_armor = 100.0f;  // 0..100 (invulnerable while high; melted by stove/resin traps/hot spear!)
    float beast_hp = 100.0f;     // 0..100 lethal once frost_armor < 15
    float frost_aura_rad = 6.5f; // Scales with GlobalFearPool
    float forest_silence = 0.0f; // Phase 1 uncanny silence pulse
    bool stealth_veiled = false; // True in Phase 1 far from clearing
    bool defeated = false;
};

class WendigoDirector {
public:
    void init(float start_wx, float start_wz);
    void reset_for_preview(float wx, float wz, WendigoState st, float yaw, float crouch, float aggro, float jaw_open_hint = 0.0f);

    void notify_player_sound(float wx, float wz, float intensity);
    void apply_combat_hit(float armor_melt, float lethal_damage);

    void step(float dt_sec, float time_sec, Vec3 player_pos, float player_speed,
              Vec3 player_fwd, bool flashlight_on, bool in_campfire_warmth,
              bool on_watchtower, float wind_intensity, CellStreamer& cells,
              CoopSurvivalSystem* coop = nullptr, int32_t day_number = 1,
              bool is_blizzard = false, bool is_aurora = false,
              CoopEventFlags* out_ev = nullptr);

    const BeastTelemetry& telemetry() const { return tel_; }
    const std::vector<ScentCrumb>& scent_trail() const { return crumbs_; }
    float preview_jaw_hint() const { return preview_jaw_hint_; }

private:
    BeastTelemetry tel_{};
    std::vector<ScentCrumb> crumbs_;
    Vec3 target_xz_{12.5f, 0.0f, 5.5f};
    Vec3 last_crumb_pos_{0.0f, 0.0f, 0.0f};
    bool has_crumb_anchor_ = false;
    float patrol_angle_ = 0.55f;
    float state_timer_ = 0.0f;
    float investigate_timer_ = 0.0f;
    float stalk_patience_ = 0.0f;
    float tree_smash_cd_ = 3.0f;
    float screech_cd_ = 0.0f;
    float ability_cd_ = 6.0f;
    float window_probe_cd_ = 4.0f;
    float leap_timer_ = 0.0f;
    float preview_jaw_hint_ = 0.0f;
    bool preview_locked_ = false;
    int target_window_ = 0;
};

} // namespace taiga
