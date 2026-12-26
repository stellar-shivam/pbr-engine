#pragma once
#include <algorithm>
#include <cmath>

namespace taiga::village {
constexpr float X = 4.0f, Z = -82.0f, Y = 7.0f;
struct Lot {
    float x, z, w, d, eave, rise;
    int turn;
    bool chapel;
    float halfX() const { return turn & 1 ? d : w; }
    float halfZ() const { return turn & 1 ? w : d; }
};

// Local +Z is the front door. Quarter turns keep the collision footprints exact.
inline constexpr Lot lots[] = {
    {-2,-54, 3.2f,3.7f,3.2f,2.8f,1,false}, {16,-55,3.7f,4,4,3.5f,3,false},
    {-18,-56,4,3,3.6f,3,0,false}, {28,-58,3,4,3.2f,2.7f,0,false},
    {-5,-67,4,3,4.8f,3.7f,0,false}, {14,-66,3,4,3.3f,3.4f,3,false},
    {-20,-68,3.6f,4,3.5f,3,2,false}, {27,-69,4,3,5,3.3f,2,false},
    {-10,-84,3.4f,4,3.5f,3.6f,1,false}, {11,-84,4,4,5.2f,3.8f,0,false},
    {-22,-83,3,3.6f,4,3.1f,0,false}, {26,-82,4,3,3,2.7f,0,false},
    {-8,-97,3.8f,3.6f,4.6f,3.5f,1,false}, {15,-96,3.5f,4,3.6f,3.4f,3,false},
    {-21,-95,4,3,3.2f,2.9f,2,false}, {28,-96,3.2f,4,4.7f,3.3f,2,false},
    {-5,-111,4,4,3.5f,3.6f,0,false}, {19,-111,3.5f,4,3.4f,3.7f,0,false},
    {-19,-110,3,4,4.1f,3,1,false}, {31,-111,3,3,3.2f,2.8f,0,false},
    {7,-117,5,7,6,5,0,true}
};

inline float road(float z) { return X + 3.3f * std::sin((-z - 37.0f) * 0.10f); }
inline constexpr float lampZ[] = {-47,-61,-71,-81,-92,-106};
inline float lampSide(float z) { return int(-z)%2 ? 1.0f : -1.0f; }
inline bool district(float x, float z) {
    return z < -36 && z > -131 && std::abs(x-X) < 38;
}
inline bool reserved(float x, float z, float pad) {
    if (!district(x,z)) return false;
    if (std::abs(x-road(z)) < 3.25f+pad || std::abs(z+75) < 2.4f+pad ||
        std::abs(z+103) < 1.8f+pad || std::abs(std::abs(x-X)-15) < 1.6f+pad) return true;
    for (const auto& l : lots)
        if (std::abs(x-l.x) < l.halfX()+pad+1 && std::abs(z-l.z) < l.halfZ()+pad+1) return true;
    return false;
}
inline void collide(float& x, float& z) {
    if (!district(x,z)) return;
    auto push = [&](float cx,float cz,float w,float d) {
        float dx=x-cx, dz=z-cz;
        float px=w+0.34f-std::abs(dx), pz=d+0.34f-std::abs(dz);
        if (px <= 0 || pz <= 0) return;
        if (px < pz) x += std::copysign(px,dx);
        else z += std::copysign(pz,dz);
    };
    push(-4,-76,1.52f,1.52f);
    for (float at : lampZ)
        if (std::abs(at-z)<0.5f) push(road(at)+lampSide(at)*2.8f,at,0.11f,0.11f);
    for (const auto& l : lots) {
        push(l.x,l.z,l.halfX(),l.halfZ());
    }
}
} // namespace taiga::village
