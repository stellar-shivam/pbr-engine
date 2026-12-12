#pragma once
// 64m Camera-Relative Origin Rebasing + Wrapped LUT Phase Tracker (Precision Safe to 100+ km!)
#include "core/neon_math.hpp"
#include <cmath>
#include <cstdint>

namespace taiga {

struct OriginState {
    static constexpr float SECTOR_SIZE = 64.0f;
    double world_x = 0.0;
    double world_y = 18.4;
    double world_z = 27.2;

    int32_t sector_x = 0;
    int32_t sector_z = 0;
    float origin_x = 0.0f;
    float origin_z = 0.0f;
    Vec3 rel_pos = {0.0f, 18.4f, 27.2f};
    Vec2 lut_phase = {0.0f, 0.0f};

    void sync() {
        sector_x = static_cast<int32_t>(std::floor(world_x / SECTOR_SIZE));
        sector_z = static_cast<int32_t>(std::floor(world_z / SECTOR_SIZE));
        origin_x = static_cast<float>(sector_x) * SECTOR_SIZE;
        origin_z = static_cast<float>(sector_z) * SECTOR_SIZE;
        rel_pos = {
            static_cast<float>(world_x - static_cast<double>(origin_x)),
            static_cast<float>(world_y),
            static_cast<float>(world_z - static_cast<double>(origin_z))
        };
        double px = std::fmod(static_cast<double>(origin_x) * 0.14, 1.0);
        double pz = std::fmod(static_cast<double>(origin_z) * 0.14, 1.0);
        if (px < 0.0) px += 1.0;
        if (pz < 0.0) pz += 1.0;
        lut_phase = {static_cast<float>(px), static_cast<float>(pz)};
    }
};

} // namespace taiga
