#pragma once
// Unified 5-State Weather & Dynamic Atmosphere Controller + Time-Sliced 256x128 Sky Panorama LUT + CPU Exposure
#include "core/neon_math.hpp"
#include <GLES3/gl3.h>
#include <cstdint>
#include <vector>

namespace taiga {

enum class WeatherState : int32_t {
    ClearFrost = 0,
    ClearFreezing = 0,
    BrokenDrift = 1,
    LightSnow = 1,
    Blizzard = 2,
    HeavyBlizzard = 2,
    ThawRain = 3,
    FreezingFog = 3,
    AuroraNight = 4
};

struct AtmosphereState {
    Vec3 sun_dir{};
    Vec3 sun_col{};
    Vec3 sky_top{};
    Vec3 horizon_col{};
    Vec3 sh_sky{};
    Vec3 sh_ground{};
    Vec3 sh_bounce{};
    Vec2 cloud_wind_offset{};
    float cloud_cover = 0.25f;
    float wetness = 0.22f;
    float fog_start = 68.0f;
    float fog_end = 345.0f;
    float particle_intensity = 0.0f; // >0 = snow (positive) or icy mist (negative small)
    float night_aurora = 0.0f;
    float cpu_exposure = 1.0f;
    int32_t biome_row = 0;

    // 5-Player Horror Atmosphere Telemetry Driven by Weather & Day Clock
    float ambient_temp_c = -18.0f;
    float snow_accum = 0.25f;
    float footprint_decay_mul = 1.0f;
    float voice_range_mul = 1.0f;
    float light_glare = 1.0f;
    float walkie_static = 0.0f;
    float body_heat_drain = 1.0f;
    float step_crunch_mul = 1.25f;
};

class WeatherSkySystem {
public:
    static constexpr int SKY_W = 256, SKY_H = 128;

    void init_gl();
    void destroy_gl();

    void step(float dt_sec, float time_sec, float sun_elev_deg, WeatherState weather, int32_t biome_row, float indoor_openness, bool force_full = false, float sun_az_rad = 0.88f);

    const AtmosphereState& state() const { return state_; }
    GLuint sky_lut_tex() const { return sky_tex_; }

private:
    AtmosphereState state_{};
    GLuint sky_tex_ = 0;
    std::vector<uint8_t> sky_bytes_;
    int sky_row_cursor_ = 0;
    float last_sun_x_ = -999.0f;
    float last_sun_y_ = -999.0f;
    WeatherState last_weather_ = WeatherState::ClearFrost;
};

} // namespace taiga
