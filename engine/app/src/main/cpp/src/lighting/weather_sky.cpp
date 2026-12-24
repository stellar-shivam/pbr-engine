#include "lighting/weather_sky.hpp"
#include <algorithm>
#include <cmath>

namespace taiga {

void WeatherSkySystem::init_gl() {
    sky_bytes_.assign(SKY_W * SKY_H * 4, 255);
    glGenTextures(1, &sky_tex_);
    glBindTexture(GL_TEXTURE_2D, sky_tex_);
    glTexStorage2D(GL_TEXTURE_2D, 1, GL_RGBA8, SKY_W, SKY_H);
    glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_MIN_FILTER, GL_LINEAR);
    glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_MAG_FILTER, GL_LINEAR);
    glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_WRAP_S, GL_REPEAT);
    glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_WRAP_T, GL_CLAMP_TO_EDGE);
    glBindTexture(GL_TEXTURE_2D, 0);
}

void WeatherSkySystem::destroy_gl() {
    if (sky_tex_) { glDeleteTextures(1, &sky_tex_); sky_tex_ = 0; }
    last_sun_x_ = -999.0f;
    last_sun_y_ = -999.0f;
    sky_row_cursor_ = 0;
}

void WeatherSkySystem::step(float dt_sec, float time_sec, float sun_elev_deg, WeatherState weather, int32_t biome_row, float indoor_openness, bool force_full, float sun_az_rad) {
    float el_rad = sun_elev_deg * (3.14159265f / 180.0f);
    state_.sun_dir = {std::sin(sun_az_rad) * std::cos(el_rad), std::sin(el_rad), -std::cos(sun_az_rad) * std::cos(el_rad)};
    state_.biome_row = biome_row;

    // Wrap mod 5.0 (exact integer multiple of 1.0 and 1.4 in n1/n2 and 2*pi in aurora curtain -> zero shape jumps!)
    float wind_spd = (weather == WeatherState::Blizzard) ? 0.058f : (weather == WeatherState::FreezingFog ? 0.012f : 0.018f);
    state_.cloud_wind_offset.x = std::fmod(time_sec * wind_spd, 5.0f);
    state_.cloud_wind_offset.y = std::fmod(time_sec * wind_spd * 0.45f, 5.0f);

    float golden_t = 1.0f - clampf((sun_elev_deg - 4.0f) / 28.0f, 0.0f, 1.0f);
    float night_t = (weather == WeatherState::AuroraNight || biome_row == 3)
        ? 1.0f : smoothstepf((2.0f - sun_elev_deg) / 8.0f);
    float day_t = 1.0f - night_t;

    float storm_dim = (weather == WeatherState::Blizzard) ? 0.34f : (weather == WeatherState::FreezingFog ? 0.46f : 1.0f);
    Vec3 d_sun = {(2.95f + golden_t * 1.15f) * storm_dim, (1.68f + (1.0f - golden_t) * 0.72f) * storm_dim, (0.76f + (1.0f - golden_t) * 1.24f) * storm_dim};
    Vec3 d_top = {(0.40f * golden_t + 0.28f) * (0.65f + 0.35f * storm_dim), (0.44f * golden_t + 0.42f) * (0.7f + 0.3f * storm_dim), 0.56f * golden_t + 0.64f};
    Vec3 d_hor = {1.58f * storm_dim + (1.0f - storm_dim) * 0.62f, (0.78f + (1.0f - golden_t) * 0.22f) * storm_dim + (1.0f - storm_dim) * 0.66f, (0.44f + (1.0f - golden_t) * 0.42f) * storm_dim + (1.0f - storm_dim) * 0.76f};
    Vec3 d_shSky = {0.20f + (1.0f - golden_t) * 0.14f, 0.36f + (1.0f - golden_t) * 0.16f, 0.80f};
    Vec3 d_shGnd = {0.11f, 0.19f, 0.38f};
    Vec3 d_shBnc = {0.58f * storm_dim, 0.36f * storm_dim, 0.26f * storm_dim};

    Vec3 n_sun = {0.32f, 0.46f, 0.86f};
    Vec3 n_top = {0.02f, 0.04f, 0.10f};
    Vec3 n_hor = {0.06f, 0.09f, 0.19f};
    Vec3 n_shSky = {0.04f, 0.07f, 0.16f};
    Vec3 n_shGnd = {0.015f, 0.025f, 0.055f};
    Vec3 n_shBnc = {0.03f, 0.05f, 0.09f};

    auto mix3 = [&](Vec3 a, Vec3 b, float t) -> Vec3 { return {a.x + (b.x - a.x) * t, a.y + (b.y - a.y) * t, a.z + (b.z - a.z) * t}; };
    state_.sun_col = mix3(d_sun, n_sun, night_t);
    state_.sky_top = mix3(d_top, n_top, night_t);
    state_.horizon_col = mix3(d_hor, n_hor, night_t);
    state_.sh_sky = mix3(d_shSky, n_shSky, night_t);
    state_.sh_ground = mix3(d_shGnd, n_shGnd, night_t);
    state_.sh_bounce = mix3(d_shBnc, n_shBnc, night_t);
    if (weather == WeatherState::ClearFrost) {
        float low = day_t * smoothstepf((13.0f - sun_elev_deg) / 9.0f);
        state_.sh_sky = mix3(state_.sh_sky, {0.23f, 0.30f, 0.43f}, low);
        state_.sun_col = mix3(state_.sun_col, {4.1f, 2.65f, 1.61f}, low);
        state_.horizon_col = mix3(state_.horizon_col, {1.36f, 0.88f, 0.56f}, low);
    }
    state_.night_aurora = night_t;
    if (weather == WeatherState::FreezingFog) {
        float dusk = smoothstepf((10.0f - sun_elev_deg) / 10.0f);
        state_.sun_col = mix3(state_.sun_col, {0.16f, 0.21f, 0.29f}, dusk);
        state_.sky_top = mix3(state_.sky_top, {0.05f, 0.10f, 0.17f}, dusk);
        state_.horizon_col = mix3(state_.horizon_col, {0.12f, 0.19f, 0.29f}, dusk);
        state_.sh_sky = mix3(state_.sh_sky, {0.095f, 0.16f, 0.245f}, dusk);
        state_.sh_ground = mix3(state_.sh_ground, {0.03f, 0.055f, 0.085f}, dusk);
    }

    state_.cloud_cover = (weather == WeatherState::ClearFrost) ? (0.46f * day_t + 0.34f * night_t) :
                         (weather == WeatherState::LightSnow ? 0.72f :
                         (weather == WeatherState::AuroraNight ? 0.30f : 0.90f));
    state_.wetness = (weather == WeatherState::FreezingFog) ? 0.52f : 0.18f;
    state_.fog_start = (weather == WeatherState::Blizzard) ? 11.0f : (weather == WeatherState::FreezingFog ? 3.0f : (weather == WeatherState::LightSnow ? 42.0f : 72.0f));
    state_.fog_end = (weather == WeatherState::Blizzard) ? 64.0f : (weather == WeatherState::FreezingFog ? 49.0f : (weather == WeatherState::LightSnow ? 210.0f : 355.0f));
    state_.particle_intensity = (weather == WeatherState::Blizzard) ? 1.0f : (weather == WeatherState::LightSnow ? 0.38f : 0.0f);

    state_.ambient_temp_c = (weather == WeatherState::Blizzard) ? -29.0f : (weather == WeatherState::AuroraNight ? -25.0f : (weather == WeatherState::ClearFrost ? -18.0f : (weather == WeatherState::LightSnow ? -12.0f : -9.0f)));
    state_.snow_accum = clampf(state_.snow_accum + dt_sec * ((weather == WeatherState::Blizzard) ? 0.045f : (weather == WeatherState::LightSnow ? 0.018f : -0.004f)), 0.20f, 1.0f);
    state_.footprint_decay_mul = (weather == WeatherState::Blizzard) ? 5.2f : (weather == WeatherState::LightSnow ? 3.2f : 1.0f);
    state_.voice_range_mul = (weather == WeatherState::Blizzard) ? 0.32f : (weather == WeatherState::FreezingFog ? 0.80f : 1.0f);
    state_.light_glare = (weather == WeatherState::FreezingFog) ? 1.80f : (weather == WeatherState::Blizzard ? 1.25f : 1.0f);
    state_.walkie_static = (weather == WeatherState::AuroraNight) ? 0.72f : (weather == WeatherState::Blizzard ? 0.34f : 0.05f);
    state_.body_heat_drain = (weather == WeatherState::Blizzard) ? 2.35f : (weather == WeatherState::AuroraNight ? 1.48f : (weather == WeatherState::ClearFrost ? 1.15f : 1.0f));
    state_.step_crunch_mul = (weather == WeatherState::ClearFrost) ? 1.38f : (weather == WeatherState::LightSnow ? 0.85f : 1.05f);

    float target_exp = (night_t > 0.5f) ? 0.88f : (0.95f * (1.0f - night_t) + 0.88f * night_t + (1.0f - clampf(indoor_openness, 0.0f, 1.0f)) * 0.28f);
    state_.cpu_exposure += (target_exp - state_.cpu_exposure) * clampf(dt_sec * 3.0f, 0.0f, 1.0f);

    bool dirty_sky = (std::abs(state_.sun_dir.y - last_sun_y_) > 0.008f ||
                      std::abs(state_.sun_dir.x - last_sun_x_) > 0.008f ||
                      weather != last_weather_);
    if (dirty_sky) {
        last_sun_x_ = state_.sun_dir.x;
        last_sun_y_ = state_.sun_dir.y;
        last_weather_ = weather;
        sky_row_cursor_ = 0;
    }

    int row_start = (force_full || (dirty_sky && sky_row_cursor_ == 0)) ? 0 : sky_row_cursor_;
    int row_end = std::min(SKY_H, row_start + ((force_full || time_sec < 0.1f) ? SKY_H : 32));
    for (int y = row_start; y < row_end; ++y) {
        float elev = (static_cast<float>(y) / static_cast<float>(SKY_H - 1)) * 0.65f - 0.06f;
        float dy = std::sin(elev * 1.5707963f), ch = std::cos(elev * 1.5707963f);
        for (int x = 0; x < SKY_W; ++x) {
            float az = ((static_cast<float>(x) / static_cast<float>(SKY_W)) - 0.5f) * 6.2831853f;
            float dx = std::sin(az) * ch, dz = -std::cos(az) * ch;
            float sun_dot = std::max(0.0f, dx * state_.sun_dir.x + dy * state_.sun_dir.y + dz * state_.sun_dir.z);
            float up_t = smoothstepf((dy + 0.02f) / 0.44f);
            float r = state_.horizon_col.x * (1.0f - up_t) + state_.sky_top.x * up_t;
            float g = state_.horizon_col.y * (1.0f - up_t) + state_.sky_top.y * up_t;
            float b = state_.horizon_col.z * (1.0f - up_t) + state_.sky_top.z * up_t;
            float glow = std::pow(sun_dot, 2.2f) * 0.40f + std::pow(sun_dot, 10.0f) * 0.62f + std::pow(sun_dot, 56.0f) * 0.45f;
            r += glow * state_.sun_col.x * 0.42f;
            g += glow * state_.sun_col.y * 0.36f;
            b += glow * state_.sun_col.z * 0.28f;
            int idx = (y * SKY_W + x) * 4;
            sky_bytes_[idx + 0] = static_cast<uint8_t>(clampf((r / 3.0f) * 255.0f, 0.0f, 255.0f));
            sky_bytes_[idx + 1] = static_cast<uint8_t>(clampf((g / 3.0f) * 255.0f, 0.0f, 255.0f));
            sky_bytes_[idx + 2] = static_cast<uint8_t>(clampf((b / 3.0f) * 255.0f, 0.0f, 255.0f));
            sky_bytes_[idx + 3] = 255;
        }
    }
    glBindTexture(GL_TEXTURE_2D, sky_tex_);
    glTexSubImage2D(GL_TEXTURE_2D, 0, 0, row_start, SKY_W, row_end - row_start, GL_RGBA, GL_UNSIGNED_BYTE,
                    &sky_bytes_[row_start * SKY_W * 4]);
    glBindTexture(GL_TEXTURE_2D, 0);
    sky_row_cursor_ = (row_end >= SKY_H) ? 0 : row_end;
}

} // namespace taiga
