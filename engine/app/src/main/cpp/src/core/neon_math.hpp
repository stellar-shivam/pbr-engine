#pragma once
// Bit-identical uint32 PRNG, FBM, Camera/Frustum Matrix Math & ARM64 NEON SIMD Fast Paths
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstring>

#if defined(__ARM_NEON) || defined(__aarch64__)
#include <arm_neon.h>
#define TAIGA_HAS_NEON 1
#else
#define TAIGA_HAS_NEON 0
#endif

namespace taiga {

struct Vec2 { float x = 0.0f, y = 0.0f; };
struct Vec3 { float x = 0.0f, y = 0.0f, z = 0.0f; };
struct Vec4 { float x = 0.0f, y = 0.0f, z = 0.0f, w = 0.0f; };

struct Mat4 {
    float m[16] = {};
    static Mat4 identity() {
        Mat4 o{};
        o.m[0] = o.m[5] = o.m[10] = o.m[15] = 1.0f;
        return o;
    }
};

inline Vec3 operator+(Vec3 a, Vec3 b) { return {a.x + b.x, a.y + b.y, a.z + b.z}; }
inline Vec3 operator-(Vec3 a, Vec3 b) { return {a.x - b.x, a.y - b.y, a.z - b.z}; }
inline Vec3 operator*(Vec3 a, float s) { return {a.x * s, a.y * s, a.z * s}; }
inline float dot3(Vec3 a, Vec3 b) { return a.x * b.x + a.y * b.y + a.z * b.z; }
inline float len3(Vec3 a) { return std::sqrt(dot3(a, a)); }
inline Vec3 normalize3(Vec3 a) {
    float l = len3(a);
    return l > 1e-6f ? (a * (1.0f / l)) : Vec3{0.0f, 1.0f, 0.0f};
}
inline Vec3 cross3(Vec3 a, Vec3 b) {
    return {a.y * b.z - a.z * b.y, a.z * b.x - a.x * b.z, a.x * b.y - a.y * b.x};
}
inline float clampf(float x, float lo, float hi) {
    return x < lo ? lo : (x > hi ? hi : x);
}
inline float smoothstepf(float t) {
    t = clampf(t, 0.0f, 1.0f);
    return t * t * (3.0f - 2.0f * t);
}

// IEEE float32 -> IEEE float16 encoder for 20-byte quantized VBOs & RGBA16F bone textures
inline uint16_t float_to_half(float value) {
    uint32_t bits = 0;
    std::memcpy(&bits, &value, sizeof(bits));
    uint32_t sign = (bits >> 16) & 0x8000u;
    int32_t exp = static_cast<int32_t>((bits >> 23) & 0xFFu) - 127 + 15;
    uint32_t mant = bits & 0x007FFFFFu;
    if (exp <= 0) {
        if (exp < -10) return static_cast<uint16_t>(sign);
        mant |= 0x00800000u;
        uint32_t shift = static_cast<uint32_t>(14 - exp);
        return static_cast<uint16_t>(sign | (mant >> shift));
    }
    if (exp >= 31) return static_cast<uint16_t>(sign | 0x7BFFu);
    return static_cast<uint16_t>(sign | (static_cast<uint32_t>(exp) << 10) | (mant >> 13));
}

inline int8_t float_to_snorm8(float v) {
    float c = clampf(v, -1.0f, 1.0f) * 127.0f;
    return static_cast<int8_t>(c >= 0.0f ? c + 0.5f : c - 0.5f);
}

inline uint16_t float_to_unorm16(float v) {
    return static_cast<uint16_t>(clampf(v, 0.0f, 1.0f) * 65535.0f + 0.5f);
}

// Bit-identical uint32 deterministic spatial hash shared across CPU & GLSL ES 3.00
inline float hash2u(int32_t ix, int32_t iz) {
    uint32_t n = static_cast<uint32_t>(ix) * 374761393u + static_cast<uint32_t>(iz) * 668265263u;
    n = (n ^ (n >> 13u)) * 1274126177u;
    return static_cast<float>(n ^ (n >> 16u)) * (1.0f / 4294967295.0f);
}

inline float vnoise2(float x, float z) {
    float fx_f = std::floor(x), fz_f = std::floor(z);
    int32_t ix = static_cast<int32_t>(fx_f), iz = static_cast<int32_t>(fz_f);
    float fx = smoothstepf(x - fx_f), fz = smoothstepf(z - fz_f);
    float a = hash2u(ix, iz), b = hash2u(ix + 1, iz);
    float c = hash2u(ix, iz + 1), d = hash2u(ix + 1, iz + 1);
    return (a + (b - a) * fx) + ((c + (d - c) * fx) - (a + (b - a) * fx)) * fz;
}

inline float fbm2(float x, float z, int oct = 3) {
    float v = 0.0f, amp = 0.5f, freq = 1.0f;
    for (int i = 0; i < oct; ++i) {
        v += amp * vnoise2(x * freq, z * freq);
        freq *= 2.03f;
        amp *= 0.5f;
    }
    return v;
}

inline Mat4 mat4_mul(const Mat4& a, const Mat4& b) {
    Mat4 o{};
    for (int c = 0; c < 4; ++c) {
        for (int r = 0; r < 4; ++r) {
            o.m[c * 4 + r] = a.m[r] * b.m[c * 4] + a.m[4 + r] * b.m[c * 4 + 1] +
                             a.m[8 + r] * b.m[c * 4 + 2] + a.m[12 + r] * b.m[c * 4 + 3];
        }
    }
    return o;
}

inline Mat4 mat4_persp(float fov_y_rad, float aspect, float near_p, float far_p) {
    float k = 1.0f / std::tan(fov_y_rad * 0.5f);
    float nf = 1.0f / (near_p - far_p);
    Mat4 o{};
    o.m[0] = k / aspect;
    o.m[5] = k;
    o.m[10] = (far_p + near_p) * nf;
    o.m[11] = -1.0f;
    o.m[14] = 2.0f * far_p * near_p * nf;
    return o;
}

inline Mat4 mat4_look(Vec3 pos, float yaw, float pitch) {
    float cy = std::cos(yaw), sy = std::sin(yaw);
    float cp = std::cos(pitch), sp = std::sin(pitch);
    float fx = sy * cp, fy = sp, fz = -cy * cp;
    float rx = cy, rz = sy;
    float ux = -rz * fy, uy = rz * fx - rx * fz, uz = rx * fy;
    Mat4 o{};
    o.m[0] = rx; o.m[1] = ux; o.m[2] = -fx; o.m[3] = 0.0f;
    o.m[4] = 0.0f; o.m[5] = uy; o.m[6] = -fy; o.m[7] = 0.0f;
    o.m[8] = rz; o.m[9] = uz; o.m[10] = -fz; o.m[11] = 0.0f;
    o.m[12] = -(rx * pos.x + rz * pos.z);
    o.m[13] = -(ux * pos.x + uy * pos.y + uz * pos.z);
    o.m[14] = (fx * pos.x + fy * pos.y + fz * pos.z);
    o.m[15] = 1.0f;
    return o;
}

inline Mat4 mat4_ortho(float l, float r, float b, float t, float n, float f) {
    Mat4 o{};
    o.m[0] = 2.0f / (r - l);
    o.m[5] = 2.0f / (t - b);
    o.m[10] = -2.0f / (f - n);
    o.m[12] = -(r + l) / (r - l);
    o.m[13] = -(t + b) / (t - b);
    o.m[14] = -(f + n) / (f - n);
    o.m[15] = 1.0f;
    return o;
}

inline void extract_frustum_planes(const Mat4& vp, Vec4 planes[6]) {
    auto norm_plane = [](float a, float b, float c, float d) -> Vec4 {
        float inv = 1.0f / std::max(1e-6f, std::sqrt(a * a + b * b + c * c));
        return {a * inv, b * inv, c * inv, d * inv};
    };
    const float* m = vp.m;
    planes[0] = norm_plane(m[3] + m[0], m[7] + m[4], m[11] + m[8], m[15] + m[12]);
    planes[1] = norm_plane(m[3] - m[0], m[7] - m[4], m[11] - m[8], m[15] - m[12]);
    planes[2] = norm_plane(m[3] + m[1], m[7] + m[5], m[11] + m[9], m[15] + m[13]);
    planes[3] = norm_plane(m[3] - m[1], m[7] - m[5], m[11] - m[9], m[15] - m[13]);
    planes[4] = norm_plane(m[3] + m[2], m[7] + m[6], m[11] + m[10], m[15] + m[14]);
    planes[5] = norm_plane(m[3] - m[2], m[7] - m[6], m[11] - m[10], m[15] - m[14]);
}

inline bool test_aabb_frustum(Vec3 mn, Vec3 mx, const Vec4 planes[6]) {
    for (int i = 0; i < 6; ++i) {
        Vec4 p = planes[i];
        float px = p.x > 0.0f ? mx.x : mn.x;
        float py = p.y > 0.0f ? mx.y : mn.y;
        float pz = p.z > 0.0f ? mx.z : mn.z;
        if (p.x * px + p.y * py + p.z * pz + p.w < 0.0f) return false;
    }
    return true;
}

// SoA 4-Sphere Batch Frustum Culler (ARM64 NEON float32x4_t when built for Android arm64-v8a!)
inline uint32_t cull_spheres_4(const float cx[4], const float cy[4], const float cz[4], const float rad[4], const Vec4 planes[6]) {
#if TAIGA_HAS_NEON
    float32x4_t vx = vld1q_f32(cx), vy = vld1q_f32(cy), vz = vld1q_f32(cz), vr = vld1q_f32(rad);
    uint32x4_t mask = vdupq_n_u32(0xFFFFFFFFu);
    for (int p = 0; p < 6; ++p) {
        float32x4_t dist = vdupq_n_f32(planes[p].w);
        dist = vmlaq_n_f32(dist, vx, planes[p].x);
        dist = vmlaq_n_f32(dist, vy, planes[p].y);
        dist = vmlaq_n_f32(dist, vz, planes[p].z);
        mask = vandq_u32(mask, vcgeq_f32(vaddq_f32(dist, vr), vdupq_n_f32(0.0f)));
    }
    uint32_t tmp[4];
    vst1q_u32(tmp, mask);
    return ((tmp[0] & 1u)) | ((tmp[1] & 1u) << 1u) | ((tmp[2] & 1u) << 2u) | ((tmp[3] & 1u) << 3u);
#else
    uint32_t mask = 0;
    for (int k = 0; k < 4; ++k) {
        bool ok = true;
        for (int p = 0; p < 6; ++p) {
            if (planes[p].x * cx[k] + planes[p].y * cy[k] + planes[p].z * cz[k] + planes[p].w + rad[k] < 0.0f) {
                ok = false; break;
            }
        }
        if (ok) mask |= (1u << k);
    }
    return mask;
#endif
}

} // namespace taiga
