#pragma once
// 3D Spatial & Atmospheric OpenSL ES Audio Engine (48 kHz FastMixer Stereo, Lock-Free 16-Voice IMA-ADPCM)
#include "audio/audio_clips.hpp"
#include "core/neon_math.hpp"
#include <android/asset_manager.h>
#include <cstdint>

namespace taiga {

struct AudioListenerState {
    Vec3 cam_pos{};
    Vec3 cam_right{1.0f, 0.0f, 0.0f};
    Vec3 cam_fwd{0.0f, 0.0f, -1.0f};
    Vec3 camp_pos{4.6f, 9.0f, 13.8f};
    Vec3 river_pos{0.0f, 4.2f, -27.5f};
    float wind_intensity = 0.25f;
    float wind_shelter = 0.0f;   // 0=exposed, 1=dense canopy
    float rain_lvl = 0.0f;
    float night_lvl = 0.0f;
    float terror_level = 0.0f;
    float stalk_pulse = 0.0f;
    float scream_pulse = 0.0f;
    float heartbeat_lvl = 0.0f;
    float walkie_static = 0.0f;  // Walkie-talkie RF static near beast / AuroraNight
    float forest_silence = 0.0f; // Phase 1 uncanny silence dampening ambient loops
    bool on_tower = false;
};

class AmbientAudioSynth {
public:
    bool init(AAssetManager* mgr = nullptr);
    void shutdown();
    void set_paused(bool paused);

    void set_listener(const AudioListenerState& st);
    void set_state(float wind_intensity, float campfire_prox,
                   float terror_level = 0.0f, float stalk_pulse = 0.0f, float scream_pulse = 0.0f);

    void play_3d(AudioClipId id, Vec3 world_pos, float gain = 1.0f, float pitch = 1.0f,
                 bool echo = false, float rolloff = 0.024f);

private:
    struct Impl;
    Impl* impl_ = nullptr;
};

} // namespace taiga
