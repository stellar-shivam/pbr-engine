#include "render/skeletal_mobs.hpp"
#include "world/height_clipmap.hpp"
#include <algorithm>
#include <cmath>

namespace taiga {

namespace {

// Analytic 2-Bone IK Solver (Law of Cosines) with bend pole vector!
void solve_two_bone_ik(Vec3 root, Vec3 target, float l1, float l2, Vec3 pole_dir, Vec3& out_mid, Vec3& out_end) {
    Vec3 delta = target - root;
    float raw_d = len3(delta);
    Vec3 dir = (raw_d > 1e-4f) ? (delta * (1.0f / raw_d)) : Vec3{0.0f, -1.0f, 0.0f};
    float d = clampf(raw_d, std::abs(l1 - l2) + 0.03f, l1 + l2 - 0.015f);

    Vec3 p_ortho = pole_dir - dir * dot3(pole_dir, dir);
    float p_len = len3(p_ortho);
    Vec3 bend = (p_len > 1e-4f) ? (p_ortho * (1.0f / p_len))
                                : normalize3(cross3(dir, (std::abs(dir.y) > 0.9f) ? Vec3{1, 0, 0} : Vec3{0, 1, 0}));

    float cos_a = clampf((l1 * l1 + d * d - l2 * l2) / (2.0f * l1 * d), -1.0f, 1.0f);
    float sin_a = std::sqrt(std::max(0.0f, 1.0f - cos_a * cos_a));
    out_mid = root + dir * (l1 * cos_a) + bend * (l1 * sin_a);
    out_end = root + dir * d;
}

void write_bone_mat3x4(std::vector<uint16_t>& buf, int slot, const float r0[4], const float r1[4], const float r2[4]) {
    for (int c = 0; c < 4; ++c) {
        buf[(0 * SkeletalMobs::BONE_TEX_W + slot) * 4 + c] = float_to_half(r0[c]);
        buf[(1 * SkeletalMobs::BONE_TEX_W + slot) * 4 + c] = float_to_half(r1[c]);
        buf[(2 * SkeletalMobs::BONE_TEX_W + slot) * 4 + c] = float_to_half(r2[c]);
    }
}

void write_basis_bone(std::vector<uint16_t>& buf, int slot, Vec3 pos, Vec3 rx, Vec3 ry, Vec3 rz) {
    float r0[4] = {rx.x, ry.x, rz.x, pos.x};
    float r1[4] = {rx.y, ry.y, rz.y, pos.y};
    float r2[4] = {rx.z, ry.z, rz.z, pos.z};
    write_bone_mat3x4(buf, slot, r0, r1, r2);
}

void write_aimed_bone(std::vector<uint16_t>& buf, int slot, Vec3 a, Vec3 b, Vec3 up_hint) {
    Vec3 d = b - a;
    float l = len3(d);
    Vec3 fwd = (l > 1e-4f) ? (d * (1.0f / l)) : Vec3{0.0f, 0.0f, 1.0f};
    Vec3 right = cross3(up_hint, fwd);
    float rl = len3(right);
    if (rl < 1e-4f) right = cross3(Vec3{1.0f, 0.0f, 0.0f}, fwd);
    right = normalize3(right);
    Vec3 up = normalize3(cross3(fwd, right));
    write_basis_bone(buf, slot, a, right, up, fwd);
}

// World yaw follows engine convention: yaw=0 -> fwd=(0,0,-1), right=(-1,0,0), det=+1 SO(3)!
void make_world_euler_basis(float yaw, float pitch, float roll, Vec3& out_r, Vec3& out_u, Vec3& out_f) {
    float cy = -std::cos(yaw), sy = std::sin(yaw); // Y-rotation by (-yaw + PI)
    float cp = std::cos(pitch), sp = std::sin(pitch);
    float cr = std::cos(roll), sr = std::sin(roll);
    Vec3 f0{0.0f, sp, cp};
    Vec3 r0{cr, sr * cp, -sr * sp};
    Vec3 u0{-sr, cr * cp, -cr * sp};
    auto rot_y = [&](Vec3 v) -> Vec3 {
        return {v.x * cy + v.z * sy, v.y, -v.x * sy + v.z * cy};
    };
    out_r = normalize3(rot_y(r0));
    out_u = normalize3(rot_y(u0));
    out_f = normalize3(rot_y(f0));
}

// Local child euler relative to parent matrix (+Z forward, +X right, +Y up), det=+1 SO(3)!
void make_local_euler_basis(float yaw, float pitch, float roll, Vec3& out_r, Vec3& out_u, Vec3& out_f) {
    float cy = std::cos(yaw), sy = std::sin(yaw);
    float cp = std::cos(pitch), sp = std::sin(pitch);
    float cr = std::cos(roll), sr = std::sin(roll);
    Vec3 f0{0.0f, sp, cp};
    Vec3 r0{cr, sr * cp, -sr * sp};
    Vec3 u0{-sr, cr * cp, -cr * sp};
    auto rot_y = [&](Vec3 v) -> Vec3 {
        return {v.x * cy + v.z * sy, v.y, -v.x * sy + v.z * cy};
    };
    out_r = normalize3(rot_y(r0));
    out_u = normalize3(rot_y(u0));
    out_f = normalize3(rot_y(f0));
}

void add_tapered_limb(std::vector<QuantVertex20>& verts, std::vector<uint16_t>& idx,
                      Vec3 p0, Vec3 p1, float rx0, float rz0, float rx1, float rz1, int sides,
                      uint8_t mat_id, uint8_t bone, float ao0, float ao1, uint8_t tint_lo, uint8_t tint_hi, float rough = 0.82f) {
    Vec3 d = p1 - p0;
    float len = len3(d);
    if (len < 1e-4f) return;
    Vec3 fwd = d * (1.0f / len);
    Vec3 ref_up = (std::abs(fwd.y) > 0.92f) ? Vec3{0.0f, 0.0f, 1.0f} : Vec3{0.0f, 1.0f, 0.0f};
    Vec3 right = normalize3(cross3(ref_up, fwd));
    Vec3 up = cross3(fwd, right);
    uint16_t b0 = static_cast<uint16_t>(verts.size());
    for (int s = 0; s <= sides; ++s) {
        float a = (static_cast<float>(s) / static_cast<float>(sides)) * 6.2831853f;
        float ca = std::cos(a), sa = std::sin(a);
        Vec3 nr = normalize3(right * ca + up * sa);
        float u = static_cast<float>(s) / static_cast<float>(sides);
        auto push_v = [&](Vec3 p, float ao, float v_uv, uint8_t tint) {
            QuantVertex20 q{};
            q.pos_ao[0] = float_to_half(p.x); q.pos_ao[1] = float_to_half(p.y);
            q.pos_ao[2] = float_to_half(p.z); q.pos_ao[3] = float_to_half(ao);
            q.norm_rough[0] = float_to_snorm8(nr.x); q.norm_rough[1] = float_to_snorm8(nr.y);
            q.norm_rough[2] = float_to_snorm8(nr.z); q.norm_rough[3] = float_to_snorm8(rough);
            q.uv[0] = float_to_unorm16(u * 0.4f + 0.3f); q.uv[1] = float_to_unorm16(v_uv * 0.4f + 0.3f);
            q.mat_flags[0] = mat_id; q.mat_flags[1] = bone; q.mat_flags[2] = 0; q.mat_flags[3] = tint;
            verts.push_back(q);
        };
        push_v(p0 + right * (ca * rx0) + up * (sa * rz0), ao0, 0.0f, tint_lo);
        push_v(p1 + right * (ca * rx1) + up * (sa * rz1), ao1, 1.0f, tint_hi);
    }
    for (int s = 0; s < sides; ++s) {
        uint16_t a = b0 + static_cast<uint16_t>(s * 2), c = a + 2;
        idx.push_back(a); idx.push_back(c); idx.push_back(a + 1);
        idx.push_back(c); idx.push_back(c + 1); idx.push_back(a + 1);
    }
    auto add_cap = [&](Vec3 center, Vec3 n_dir, float ao, uint8_t tint, bool is_end) {
        uint16_t vc = static_cast<uint16_t>(verts.size());
        QuantVertex20 qc{};
        qc.pos_ao[0] = float_to_half(center.x); qc.pos_ao[1] = float_to_half(center.y);
        qc.pos_ao[2] = float_to_half(center.z); qc.pos_ao[3] = float_to_half(ao);
        qc.norm_rough[0] = float_to_snorm8(n_dir.x); qc.norm_rough[1] = float_to_snorm8(n_dir.y);
        qc.norm_rough[2] = float_to_snorm8(n_dir.z); qc.norm_rough[3] = float_to_snorm8(rough);
        qc.uv[0] = float_to_unorm16(0.5f); qc.uv[1] = float_to_unorm16(0.5f);
        qc.mat_flags[0] = mat_id; qc.mat_flags[1] = bone; qc.mat_flags[2] = 0; qc.mat_flags[3] = tint;
        verts.push_back(qc);
        for (int s = 0; s < sides; ++s) {
            uint16_t v0 = b0 + static_cast<uint16_t>(s * 2 + (is_end ? 1 : 0));
            uint16_t v1 = b0 + static_cast<uint16_t>((s + 1) * 2 + (is_end ? 1 : 0));
            if (is_end) { idx.push_back(vc); idx.push_back(v0); idx.push_back(v1); }
            else        { idx.push_back(vc); idx.push_back(v1); idx.push_back(v0); }
        }
    };
    add_cap(p0, fwd * -1.0f, ao0, tint_lo, false);
    add_cap(p1, fwd,         ao1, tint_hi, true);
}

// High-density sculpted Wendigo Cranium + Zygomatic Arches + Orbital Hollows + Nasal Pit + Expressive Brows & Teeth!
void build_wendigo_mesh(std::vector<QuantVertex20>& verts, std::vector<uint16_t>& idx) {
    constexpr uint8_t kWMat = 6;
    constexpr float kH = 2.0f;
    constexpr float kSW = 1.40f;
    constexpr float kHeadS = 1.72f;
    // BONE 0: Massive Gaunt Pelvis / Hips & Wide Hip Sockets (2x tall, 1.4x wide)
    add_tapered_limb(verts, idx, {0, -0.04f * kH, -0.05f * kSW}, {0, 0.25f * kH, 0.04f * kSW},
                     0.135f * kSW, 0.105f * kSW, 0.110f * kSW, 0.095f * kSW, 8, kWMat, 0, 0.65f, 0.72f, 18, 38);
    for (float sgn : {-1.0f, 1.0f}) {
        add_tapered_limb(verts, idx, {sgn * 0.03f * kSW, 0.02f * kH, 0.0f}, {sgn * 0.21f * kSW, -0.01f * kH, 0.01f},
                         0.105f * kSW, 0.095f * kSW, 0.110f * kSW, 0.098f * kSW, 8, kWMat, 0, 0.64f, 0.74f, 12, 30);
    }

    // BONE 1: Towering 2x Spine, Protruding Ribcage & Massive 1.4x Broad Hunched Shoulders!
    add_tapered_limb(verts, idx, {0, 0.0f, 0.0f}, {0, 0.44f * kH, 0.03f * kSW},
                     0.105f * kSW, 0.092f * kSW, 0.155f * kSW, 0.135f * kSW, 8, kWMat, 1, 0.58f, 0.74f, 32, 78);
    add_tapered_limb(verts, idx, {0, 0.40f * kH, 0.03f * kSW}, {0, 0.90f * kH, 0.14f * kSW},
                     0.165f * kSW, 0.145f * kSW, 0.265f * kSW, 0.200f * kSW, 10, kWMat, 1, 0.68f, 0.82f, 16, 36);
    add_tapered_limb(verts, idx, {0, 0.42f * kH, 0.17f * kSW}, {0, 0.88f * kH, 0.29f * kSW},
                     0.036f * kSW, 0.028f * kSW, 0.045f * kSW, 0.032f * kSW, 5, kWMat, 1, 0.80f, 0.92f, 165, 205);
    for (int v = 0; v < 7; ++v) {
        float t = static_cast<float>(v) / 6.0f;
        float vy = (0.08f + t * 0.82f) * kH;
        float vz = (-0.08f + t * 0.05f) * kSW;
        add_tapered_limb(verts, idx, {0, vy, vz}, {0, vy + 0.04f * kH, vz - 0.11f * kSW},
                         0.034f, 0.028f, 0.010f, 0.012f, 4, kWMat, 1, 0.75f, 0.98f, 155, 215);
    }
    for (int rb = 0; rb < 6; ++rb) {
        float f = static_cast<float>(rb) / 5.0f;
        float ry = (0.34f + f * 0.44f) * kH;
        float w = (0.155f + std::sin(f * 2.4f) * 0.085f) * kSW;
        for (float sgn : {-1.0f, 1.0f}) {
            add_tapered_limb(verts, idx, {sgn * 0.05f * kSW, ry + 0.04f * kH, 0.02f}, {sgn * w, ry, 0.14f * kSW},
                             0.028f * kSW, 0.022f * kSW, 0.024f * kSW, 0.020f * kSW, 4, kWMat, 1, 0.55f, 0.85f, 110, 195);
            add_tapered_limb(verts, idx, {sgn * w, ry, 0.14f * kSW}, {sgn * 0.04f * kSW, ry - 0.04f * kH, 0.25f * kSW},
                             0.024f * kSW, 0.020f * kSW, 0.018f * kSW, 0.016f * kSW, 4, kWMat, 1, 0.85f, 0.78f, 195, 150);
        }
    }
    // Massive 1.4x Broad Hunched Deltoid & Matted Fur Collar Mantle (flares smoothly into IK arm sockets!)
    for (float sgn : {-1.0f, 1.0f}) {
        add_tapered_limb(verts, idx, {sgn * 0.11f * kSW, 0.82f * kH, 0.06f * kSW}, {sgn * 0.39f * kSW, 0.82f * kH, 0.10f * kSW},
                         0.265f, 0.240f, 0.165f, 0.165f, 8, kWMat, 1, 0.60f, 0.78f, 4, 16);
        for (int k = 0; k < 5; ++k) {
            float sx = sgn * (0.12f + k * 0.068f) * kSW;
            float sz = (-0.04f + (k & 1) * 0.08f) * kSW;
            add_tapered_limb(verts, idx, {sx, 0.86f * kH, sz}, {sx * 1.14f, (0.44f - k * 0.045f) * kH, sz - 0.05f},
                             0.105f, 0.085f, 0.018f, 0.018f, 5, kWMat, 1, 0.52f, 0.35f, 4, 15);
        }
    }
    add_tapered_limb(verts, idx, {0, 0.84f * kH, 0.12f * kSW}, {0, 1.08f * kH, 0.21f * kSW},
                     0.175f, 0.160f, 0.118f, 0.118f, 8, kWMat, 1, 0.55f, 0.72f, 12, 38);

    // BONES 2, 3, 4, 5, 6, 15: HIGH-DENSITY SUBDIVIDED ANATOMICAL DEER SKULL & SINISTER EXPRESSIVE FACE!
    const size_t skull_v_start = verts.size();
    {
        constexpr int NU = 24;
        constexpr int NV = 16;
        auto eval_skull_pt = [&](float su, float sv, float& out_ao, uint8_t& out_tint) -> Vec3 {
            // Smooth C2-continuous front vertex clustering (zero su=0 pinch/seam!)
            float raw_t = su * 3.14159265f;
            float theta = raw_t - 0.38f * std::sin(raw_t);
            float phi = sv * 1.48f;
            float ct = std::cos(theta), st = std::sin(theta);
            float cp = std::cos(phi), sp = std::sin(phi);

            float snout_front = std::max(0.0f, ct);
            float face_mask = smoothstepf(clampf((0.45f - sv) / 0.90f, 0.0f, 1.0f));
            // True Cervid (Stag/Deer) Skull Proportions:
            // Narrower parietal cranium -> flared supraorbital eye arches -> long narrow forward-sloping deer rostrum!
            float crown_taper = (sv > 0.18f) ? (1.0f - 0.30f * smoothstepf((sv - 0.18f) / 0.82f)) : 1.0f;
            float rostrum_pinch = 1.0f - 0.62f * std::pow(snout_front, 1.35f) * face_mask;
            float r_x = 0.132f * crown_taper * rostrum_pinch;
            float r_y = 0.138f * (1.0f - 0.32f * std::pow(snout_front, 1.25f) * face_mask);
            float r_z = 0.185f + 0.275f * std::pow(snout_front, 1.45f) * face_mask;

            float x = cp * st * r_x;
            float snout_slope = std::pow(snout_front, 1.35f) * 0.095f * face_mask;
            float y = 0.068f + sp * r_y - snout_slope;
            float z = 0.032f + cp * ct * r_z;
            float abs_x = std::sqrt(x * x + 0.00035f);
            float x_sgn = x / std::sqrt(x * x + 0.0005f);

            // Smooth parietal crown crest between antlers (no sharp x=0 seam!)
            float crown_w = std::exp(-std::pow(x / 0.068f, 2.0f)) * smoothstepf(clampf((y - 0.110f) / 0.10f, 0.0f, 1.0f)) * (1.0f - snout_front * 0.65f);
            y += crown_w * 0.015f;

            float temple = std::exp(-std::pow((y - 0.095f) / 0.044f, 2.0f)) * std::exp(-std::pow((abs_x - 0.092f) / 0.038f, 2.0f)) * (1.0f - std::pow(snout_front, 2.0f));
            x *= (1.0f - 0.24f * temple);

            // Broad cervid zygomatic flare flanking upper orbits -> gaunt pinched buccal hollow along snout!
            float cheek_ridge = std::exp(-std::pow((z - 0.112f) / 0.075f, 2.0f)) * std::exp(-std::pow((y - 0.018f) / 0.032f, 2.0f)) * smoothstepf(clampf((abs_x - 0.052f) / 0.050f, 0.0f, 1.0f));
            x += x_sgn * cheek_ridge * 0.044f;
            z += cheek_ridge * 0.012f;

            // Infraorbital deer-skull pre-lacrimal pit + hollowed muzzle cheeks
            float lacrimal_pit = std::exp(-std::pow((z - 0.235f) / 0.065f, 2.0f)) * std::exp(-std::pow((y + 0.004f) / 0.036f, 2.0f)) * smoothstepf(clampf((abs_x - 0.028f) / 0.042f, 0.0f, 1.0f));
            x *= (1.0f - 0.38f * lacrimal_pit);

            // Deeply recessed forward-angled cervid eye sockets + thick supraorbital bony brow rim
            float eye_dy = (y - 0.054f) / 0.038f;
            float eye_dz = (z - 0.130f) / 0.046f;
            float eye_dx = (abs_x - 0.076f) / 0.044f;
            float eye_r2 = eye_dx * eye_dx + eye_dy * eye_dy + eye_dz * eye_dz * 0.55f;
            float eye_pit = (snout_front > 0.12f) ? std::exp(-eye_r2 * 1.40f) * smoothstepf(clampf((z - 0.04f) / 0.07f, 0.0f, 1.0f)) : 0.0f;
            x -= x_sgn * eye_pit * 0.030f;
            z -= eye_pit * 0.052f;

            float rim_ring = (snout_front > 0.12f) ? std::exp(-std::pow(std::sqrt(std::max(1e-5f, eye_r2)) - 1.08f, 2.0f) * 8.5f) : 0.0f;
            x += x_sgn * rim_ring * 0.022f;
            z += rim_ring * 0.018f;

            // Elongated split cervid nasal aperture (deep black hollow down distal muzzle bridge!)
            float nose_dx = x / 0.022f;
            float nose_dz = (z - 0.360f) / 0.072f;
            float nose_pit = (ct > 0.55f && y > -0.042f) ? std::exp(-(nose_dx * nose_dx + nose_dz * nose_dz) * 1.45f) : 0.0f;
            y -= nose_pit * 0.048f;
            float nasal_septum = (ct > 0.52f && y > -0.025f) ? std::exp(-std::pow(x / 0.007f, 2.0f)) * std::exp(-std::pow((z - 0.31f) / 0.11f, 2.0f)) : 0.0f;
            y += nasal_septum * 0.022f;

            // Subtle upper cervid maxilla gum ridge along distal fang arc
            float snarl_y = std::exp(-std::pow((y + 0.052f + snout_slope * 0.5f) / 0.022f, 2.0f)) * smoothstepf(clampf((z - 0.16f) / 0.14f, 0.0f, 1.0f));
            float tooth_flute = 0.5f + 0.5f * std::cos(z * 110.0f);
            x += x_sgn * snarl_y * (0.006f + 0.008f * tooth_flute);

            float pit = std::max(eye_pit * 1.15f, std::max(nose_pit * 1.06f, lacrimal_pit * 0.72f));
            out_ao = clampf(0.95f - pit * 0.90f, 0.05f, 0.98f);

            float bone_w = smoothstepf(clampf((ct + 0.08f) / 0.60f, 0.0f, 1.0f)) * (1.0f - pit * 0.85f);
            float blood_w = std::max(nose_pit * 0.65f, snarl_y * 0.52f) * (1.0f - bone_w * 0.40f);
            int t_val = static_cast<int>(16.0f + bone_w * 208.0f - blood_w * 64.0f);
            out_tint = static_cast<uint8_t>(std::clamp(t_val, 6, 228));
            return {x, y, z};
        };

        uint16_t grid_base = static_cast<uint16_t>(verts.size());
        for (int iv = 0; iv <= NV; ++iv) {
            float sv = -0.82f + (static_cast<float>(iv) / static_cast<float>(NV)) * 1.88f;
            for (int iu = 0; iu <= NU; ++iu) {
                float su = -1.0f + (static_cast<float>(iu) / static_cast<float>(NU)) * 2.0f;
                float ao = 0.8f; uint8_t tint = 180;
                Vec3 p = eval_skull_pt(su, sv, ao, tint);
                float ao_tmp; uint8_t t_tmp;
                Vec3 pu = eval_skull_pt(su + 0.012f, sv, ao_tmp, t_tmp) - eval_skull_pt(su - 0.012f, sv, ao_tmp, t_tmp);
                Vec3 pv = eval_skull_pt(su, sv + 0.012f, ao_tmp, t_tmp) - eval_skull_pt(su, sv - 0.012f, ao_tmp, t_tmp);
                Vec3 n = cross3(pu, pv);
                n = (len3(n) > 1e-6f) ? normalize3(n) : Vec3{0.0f, 1.0f, 0.0f};
                if (dot3(n, p - Vec3{0.0f, 0.048f, 0.065f}) < 0.0f) n = n * -1.0f;

                QuantVertex20 q{};
                q.pos_ao[0] = float_to_half(p.x); q.pos_ao[1] = float_to_half(p.y);
                q.pos_ao[2] = float_to_half(p.z); q.pos_ao[3] = float_to_half(ao);
                q.norm_rough[0] = float_to_snorm8(n.x); q.norm_rough[1] = float_to_snorm8(n.y);
                q.norm_rough[2] = float_to_snorm8(n.z); q.norm_rough[3] = float_to_snorm8(0.66f);
                q.uv[0] = float_to_unorm16(0.5f + su * 0.25f);
                q.uv[1] = float_to_unorm16(0.5f + sv * 0.25f);
                q.mat_flags[0] = kWMat; q.mat_flags[1] = 2; q.mat_flags[2] = 0; q.mat_flags[3] = tint;
                verts.push_back(q);
            }
        }
        for (int iv = 0; iv < NV; ++iv) {
            for (int iu = 0; iu < NU; ++iu) {
                uint16_t a = grid_base + static_cast<uint16_t>(iv * (NU + 1) + iu);
                uint16_t b = a + 1;
                uint16_t c = a + static_cast<uint16_t>(NU + 1);
                uint16_t d = c + 1;
                idx.push_back(a); idx.push_back(b); idx.push_back(c);
                idx.push_back(b); idx.push_back(d); idx.push_back(c);
            }
        }

        // Elongated Stag Maxilla Razor Fangs & Premolars (14 sculpted daggers cleanly seated along jawbone!)
        for (int t = 0; t < 14; ++t) {
            float ft = (static_cast<float>(t) / 13.0f) * 2.0f - 1.0f;
            float ang = ft * 1.32f;
            float arc_u = std::cos(ang);
            float tx = std::sin(ang) * (0.052f - 0.016f * arc_u);
            float tz = 0.210f + arc_u * 0.225f;
            float base_y = -0.050f - arc_u * 0.042f;
            bool canine = (std::abs(ft) > 0.20f && std::abs(ft) < 0.42f);
            float t_len = canine ? 0.072f : (0.042f + (1.0f - std::abs(ft)) * 0.008f);
            float t_rad = canine ? 0.013f : 0.0085f;
            add_tapered_limb(verts, idx, {tx, base_y, tz}, {tx * 0.96f, base_y - t_len, tz + 0.005f},
                             t_rad, t_rad, 0.002f, 0.002f, 4, kWMat, 2, 0.72f, 0.96f, 155, 240, 0.42f);
        }

        // Sweeping Twisted Blackened Wendigo Antlers (anchored cleanly into tapered cervid crown!)
        for (float sgn : {-1.0f, 1.0f}) {
            Vec3 a0{sgn * 0.058f, 0.165f, -0.010f};
            Vec3 a1{sgn * 0.24f,  0.52f, -0.09f};
            Vec3 a2{sgn * 0.48f,  0.88f, -0.03f};
            Vec3 a3{sgn * 0.64f,  1.23f,  0.14f};
            Vec3 a4{sgn * 0.58f,  1.40f,  0.26f};
            add_tapered_limb(verts, idx, a0, a1, 0.038f, 0.038f, 0.030f, 0.030f, 6, kWMat, 2, 0.85f, 0.92f, 18, 28);
            add_tapered_limb(verts, idx, a1, a2, 0.030f, 0.030f, 0.022f, 0.022f, 5, kWMat, 2, 0.92f, 0.95f, 22, 34);
            add_tapered_limb(verts, idx, a2, a3, 0.022f, 0.022f, 0.012f, 0.012f, 5, kWMat, 2, 0.95f, 0.98f, 28, 45);
            add_tapered_limb(verts, idx, a3, a4, 0.012f, 0.012f, 0.004f, 0.004f, 4, kWMat, 2, 0.98f, 1.00f, 45, 78);
            add_tapered_limb(verts, idx, a1, {sgn * 0.19f, 0.66f, 0.24f}, 0.018f, 0.018f, 0.004f, 0.004f, 4, kWMat, 2, 0.92f, 1.00f, 24, 65);
            add_tapered_limb(verts, idx, a2, {sgn * 0.35f, 1.12f, 0.25f}, 0.016f, 0.016f, 0.004f, 0.004f, 4, kWMat, 2, 0.94f, 1.00f, 26, 70);
            add_tapered_limb(verts, idx, a2, {sgn * 0.66f, 1.04f, -0.14f}, 0.015f, 0.015f, 0.004f, 0.004f, 4, kWMat, 2, 0.94f, 1.00f, 22, 55);
            add_tapered_limb(verts, idx, a3, {sgn * 0.80f, 1.33f, 0.04f}, 0.010f, 0.010f, 0.003f, 0.003f, 4, kWMat, 2, 0.96f, 1.00f, 35, 75);
        }

        // BONE 3: Articulated Elongated Deer Mandible + Seated Symphysis + 12 Jagged Lower Teeth
        add_tapered_limb(verts, idx, {-0.072f, 0.0f, 0.0f}, {-0.052f, -0.095f, 0.175f}, 0.025f, 0.026f, 0.022f, 0.024f, 6, kWMat, 3, 0.68f, 0.84f, 175, 214);
        add_tapered_limb(verts, idx, { 0.072f, 0.0f, 0.0f}, { 0.052f, -0.095f, 0.175f}, 0.025f, 0.026f, 0.022f, 0.024f, 6, kWMat, 3, 0.68f, 0.84f, 175, 214);
        add_tapered_limb(verts, idx, {-0.052f, -0.095f, 0.175f}, {-0.020f, -0.145f, 0.375f}, 0.022f, 0.024f, 0.022f, 0.022f, 6, kWMat, 3, 0.84f, 0.96f, 208, 224);
        add_tapered_limb(verts, idx, { 0.052f, -0.095f, 0.175f}, { 0.020f, -0.145f, 0.375f}, 0.022f, 0.024f, 0.022f, 0.022f, 6, kWMat, 3, 0.84f, 0.96f, 208, 224);
        add_tapered_limb(verts, idx, {-0.020f, -0.145f, 0.375f}, {0.020f, -0.145f, 0.375f}, 0.022f, 0.022f, 0.022f, 0.022f, 5, kWMat, 3, 0.92f, 0.96f, 212, 224);
        add_tapered_limb(verts, idx, {0.0f, -0.144f, 0.365f}, {0.0f, -0.180f, 0.388f}, 0.020f, 0.018f, 0.008f, 0.008f, 5, kWMat, 3, 0.88f, 0.95f, 188, 138);
        for (int t = 0; t < 12; ++t) {
            float ft = (static_cast<float>(t) / 11.0f) * 2.0f - 1.0f;
            float ang = ft * 1.24f;
            float arc_u = std::cos(ang);
            float tx = std::sin(ang) * (0.044f - 0.016f * arc_u);
            float tz = 0.170f + arc_u * 0.200f;
            float base_y = -0.096f - arc_u * 0.044f;
            bool canine = (std::abs(ft) > 0.22f && std::abs(ft) < 0.44f);
            float t_len = canine ? 0.060f : 0.036f;
            float t_rad = canine ? 0.012f : 0.008f;
            add_tapered_limb(verts, idx, {tx, base_y, tz}, {tx * 0.94f, base_y + t_len, tz + 0.004f},
                             t_rad, t_rad, 0.002f, 0.002f, 4, kWMat, 3, 0.72f, 0.96f, 145, 240, 0.42f);
        }

        // BONES 4 & 5: Sinister Articulated Furrowed Brow Arches framing outer cervid orbital rim!
        auto add_brow_arch = [&](uint8_t b_idx, float side_sgn) {
            add_tapered_limb(verts, idx, {-side_sgn * 0.030f, 0.0f, -0.010f}, {0.0f, 0.010f, 0.012f}, 0.010f, 0.012f, 0.012f, 0.015f, 6, kWMat, b_idx, 0.50f, 0.78f, 38, 92);
            add_tapered_limb(verts, idx, {0.0f, 0.010f, 0.012f}, {side_sgn * 0.032f, -0.008f, -0.014f}, 0.012f, 0.015f, 0.009f, 0.010f, 6, kWMat, b_idx, 0.78f, 0.52f, 92, 42);
        };
        add_brow_arch(4, -1.0f);
        add_brow_arch(5,  1.0f);

        // BONE 6: Deep Dark Cervid Orbital Sockets + Piercing Forward-Angled Glowing Irises!
        for (float sgn : {-1.0f, 1.0f}) {
            add_tapered_limb(verts, idx, {sgn * 0.074f, 0.0f, -0.012f}, {sgn * 0.090f, 0.0f, 0.024f}, 0.029f, 0.029f, 0.025f, 0.025f, 8, kWMat, 6, 0.12f, 0.22f, 1, 3, 0.15f);
            add_tapered_limb(verts, idx, {sgn * 0.088f, 0.0f,  0.020f}, {sgn * 0.098f, 0.0f, 0.042f}, 0.0155f, 0.0155f, 0.010f, 0.010f, 8, kWMat, 6, 1.00f, 1.00f, 253, 255, 0.10f);
        }

        // BONE 15: Taut Flayed Cheek Tendons & Torn Gum Flaps stretching across elongated deer hinge!
        for (float sgn : {-1.0f, 1.0f}) {
            add_tapered_limb(verts, idx, {sgn * 0.076f, -0.010f, 0.155f}, {sgn * 0.056f, -0.115f, 0.235f}, 0.016f, 0.011f, 0.011f, 0.009f, 5, kWMat, 15, 0.55f, 0.45f, 132, 145);
        }
    }
    // Scale entire skull + mandible + antlers + facial expression bones uniformly by kHeadS = 1.72x
    auto half_to_f = [](uint16_t h) -> float {
        uint32_t s = (static_cast<uint32_t>(h) & 0x8000u) << 16;
        uint32_t e = (h >> 10) & 0x1Fu;
        uint32_t m = h & 0x3FFu;
        uint32_t bits = 0;
        if (e == 0) {
            if (m != 0) {
                e = 113;
                while ((m & 0x400u) == 0) { m <<= 1; e--; }
                m &= 0x3FFu;
                bits = s | (e << 23) | (m << 13);
            } else bits = s;
        } else {
            bits = s | ((e + 112u) << 23) | (m << 13);
        }
        float v = 0.0f; std::memcpy(&v, &bits, 4); return v;
    };
    for (size_t vi = skull_v_start; vi < verts.size(); ++vi) {
        verts[vi].pos_ao[0] = float_to_half(half_to_f(verts[vi].pos_ao[0]) * kHeadS);
        verts[vi].pos_ao[1] = float_to_half(half_to_f(verts[vi].pos_ao[1]) * kHeadS);
        verts[vi].pos_ao[2] = float_to_half(half_to_f(verts[vi].pos_ao[2]) * kHeadS);
    }

    // MASSIVE 2X PREDATORY IK ARMS (Bones 7/8 L, Bones 9/10 R -> organic 1.4x deltoid socket!)
    auto add_ik_arm = [&](uint8_t b_up, uint8_t b_low) {
        add_tapered_limb(verts, idx, {0, 0, -0.06f * kH}, {0, 0, 0.98f * kH},
                         0.155f, 0.155f, 0.082f, 0.082f, 7, kWMat, b_up, 0.60f, 0.78f, 8, 36);
        add_tapered_limb(verts, idx, {0, 0, -0.02f * kH}, {0, 0, 1.05f * kH},
                         0.084f, 0.084f, 0.056f, 0.068f, 6, kWMat, b_low, 0.78f, 0.86f, 36, 128);
        add_tapered_limb(verts, idx, {0, 0, 1.03f * kH}, {0, 0.015f * kH, 1.15f * kH},
                         0.065f, 0.044f, 0.074f, 0.036f, 5, kWMat, b_low, 0.80f, 0.85f, 95, 135);
        for (int cl = 0; cl < 4; ++cl) {
            float ox = (-1.5f + static_cast<float>(cl)) * 0.044f;
            Vec3 mid_c{ox * 1.1f, -0.04f, 1.28f * kH};
            Vec3 tip_c{ox * 1.3f, -0.20f, 1.41f * kH};
            add_tapered_limb(verts, idx, {ox, 0.0f, 1.14f * kH}, mid_c, 0.018f, 0.018f, 0.013f, 0.013f, 4, kWMat, b_low, 0.85f, 0.95f, 135, 225);
            add_tapered_limb(verts, idx, mid_c, tip_c, 0.013f, 0.013f, 0.004f, 0.004f, 4, kWMat, b_low, 0.95f, 1.00f, 225, 145);
        }
    };
    add_ik_arm(7, 8);
    add_ik_arm(9, 10);

    // COLOSSAL 2X DIGITIGRADE IK LEGS WITH CORDED QUADS & HAMSTRINGS (Bones 11/12 L, Bones 13/14 R)
    auto add_ik_leg = [&](uint8_t b_thigh, uint8_t b_shin, float thigh_side) {
        add_tapered_limb(verts, idx, {0, 0, -0.06f * kH}, {0, 0, 0.86f * kH},
                         0.165f, 0.172f, 0.088f, 0.094f, 7, kWMat, b_thigh, 0.58f, 0.78f, 14, 34);
        add_tapered_limb(verts, idx, {thigh_side * 0.032f, 0.062f, 0.04f * kH}, {thigh_side * 0.042f, 0.094f, 0.44f * kH},
                         0.105f, 0.130f, 0.138f, 0.155f, 7, kWMat, b_thigh, 0.68f, 0.86f, 22, 46);
        add_tapered_limb(verts, idx, {thigh_side * 0.042f, 0.094f, 0.44f * kH}, {0.0f, 0.034f, 0.80f * kH},
                         0.138f, 0.155f, 0.064f, 0.072f, 6, kWMat, b_thigh, 0.86f, 0.74f, 46, 30);
        add_tapered_limb(verts, idx, {-thigh_side * 0.040f, -0.048f, 0.02f * kH}, {-thigh_side * 0.036f, -0.072f, 0.48f * kH},
                         0.095f, 0.115f, 0.118f, 0.130f, 6, kWMat, b_thigh, 0.56f, 0.72f, 16, 38);
        add_tapered_limb(verts, idx, {-thigh_side * 0.036f, -0.072f, 0.48f * kH}, {0.0f, -0.022f, 0.82f * kH},
                         0.118f, 0.130f, 0.056f, 0.062f, 5, kWMat, b_thigh, 0.72f, 0.65f, 38, 28);

        Vec3 hock_pt{0.0f, -0.44f, 0.44f * kH};
        add_tapered_limb(verts, idx, {0, 0, -0.02f * kH}, hock_pt, 0.092f, 0.096f, 0.068f, 0.074f, 6, kWMat, b_shin, 0.78f, 0.74f, 34, 78);
        add_tapered_limb(verts, idx, hock_pt, {0.0f, 0.0f, 0.86f * kH}, 0.065f, 0.072f, 0.060f, 0.066f, 5, kWMat, b_shin, 0.74f, 0.62f, 78, 128);
        add_tapered_limb(verts, idx, {0.0f, 0.0f, 0.84f * kH}, {0.0f, 0.0f, 0.92f * kH}, 0.074f, 0.088f, 0.092f, 0.108f, 5, kWMat, b_shin, 0.60f, 0.48f, 18, 12);
    };
    add_ik_leg(11, 12, -1.0f);
    add_ik_leg(13, 14,  1.0f);
}

} // namespace

void SkeletalMobs::init_gl() {
    mobs_.clear(); // Zero CPU-skinned background animals (108-animal VAT system handles herds on GPU!)
    foot_ik_init_ = false;
    step_events_.clear();

    bone_f16_.assign(BONE_TEX_W * 3 * 4, 0);
    glGenTextures(1, &bone_tex_);
    glBindTexture(GL_TEXTURE_2D, bone_tex_);
    glTexStorage2D(GL_TEXTURE_2D, 1, GL_RGBA16F, BONE_TEX_W, 3);
    glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_MIN_FILTER, GL_NEAREST);
    glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_MAG_FILTER, GL_NEAREST);
    glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_WRAP_S, GL_CLAMP_TO_EDGE);
    glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_WRAP_T, GL_CLAMP_TO_EDGE);
    glBindTexture(GL_TEXTURE_2D, 0);

    // 1) Sculpted Adult Boreal Caribou Mesh (VAO 1)
    {
        std::vector<QuantVertex20> verts;
        std::vector<uint16_t> idx;
        auto add_caribou = [&](Vec3 p0, Vec3 p1, float rx0, float rz0, float rx1, float rz1, int sides,
                               uint8_t bone, float ao0, float ao1, uint8_t tint_lo, uint8_t tint_hi) {
            add_tapered_limb(verts, idx, p0, p1, rx0, rz0, rx1, rz1, sides, 10, bone, ao0, ao1, tint_lo, tint_hi);
        };
        // Smooth 3-segment sculpted torso (hindquarters -> barrel -> broad winter shoulders)
        add_caribou({0.0f, 0.858f, -0.613f}, {0.0f, 0.885f, -0.250f}, 0.168f, 0.214f, 0.186f, 0.232f, 10, 0, 0.70f, 0.78f, 152, 165);
        add_caribou({0.0f, 0.885f, -0.250f}, {0.0f, 0.915f,  0.140f}, 0.186f, 0.232f, 0.205f, 0.258f, 10, 0, 0.78f, 0.83f, 165, 178);
        add_caribou({0.0f, 0.915f,  0.140f}, {0.0f, 0.935f,  0.470f}, 0.205f, 0.258f, 0.220f, 0.275f, 10, 0, 0.83f, 0.87f, 178, 190);
        add_caribou({0.0f, 0.805f,  0.350f}, {0.0f, 1.033f,  0.605f}, 0.166f, 0.189f, 0.140f, 0.161f, 8,  0, 0.82f, 0.90f, 195, 240);
        // Frosted winter mane/chest ruff & shoulder/rump silhouette fur fins (0 extra draws!)
        for (int rf = 0; rf < 7; ++rf) {
            float rx = (static_cast<float>(rf) - 3.0f) * 0.036f;
            float ry = 0.88f - std::abs(rx) * 0.22f;
            add_caribou({rx, ry, 0.44f}, {rx * 1.22f, ry - 0.18f, 0.59f - std::abs(rx) * 0.14f}, 0.044f, 0.038f, 0.006f, 0.006f, 4, 1, 0.76f, 0.96f, 208, 250);
        }
        for (float sgn : {-1.0f, 1.0f}) {
            add_caribou({sgn * 0.16f, 0.92f, 0.28f}, {sgn * 0.23f, 0.76f, 0.22f}, 0.038f, 0.032f, 0.005f, 0.005f, 4, 0, 0.78f, 0.92f, 175, 210);
            add_caribou({sgn * 0.13f, 0.88f, -0.46f}, {sgn * 0.18f, 0.75f, -0.58f}, 0.034f, 0.028f, 0.005f, 0.005f, 4, 0, 0.75f, 0.90f, 165, 205);
        }
        add_caribou({0.0f, 0.928f, -0.578f}, {0.0f, 1.033f, -0.753f}, 0.067f, 0.077f, 0.026f, 0.032f, 6, 0, 0.88f, 0.98f, 245, 255);
        add_caribou({0.0f, 0.960f, -0.620f}, {0.0f, 1.095f, -0.815f}, 0.040f, 0.042f, 0.006f, 0.006f, 4, 0, 0.92f, 1.00f, 248, 255);

        // Smooth neck, skull & tapered muzzle
        add_caribou({0.0f, 0.980f,  0.420f}, {0.0f, 1.365f,  0.648f}, 0.154f, 0.179f, 0.109f, 0.126f, 8, 1, 0.78f, 0.92f, 170, 175);
        add_caribou({0.0f, 1.365f,  0.613f}, {0.0f, 1.418f,  0.840f}, 0.119f, 0.116f, 0.088f, 0.091f, 8, 1, 0.92f, 0.96f, 172, 160);
        add_caribou({0.0f, 1.400f,  0.823f}, {0.0f, 1.330f,  1.050f}, 0.081f, 0.077f, 0.044f, 0.039f, 6, 1, 0.92f, 0.88f, 145, 72);
        for (float sgn : {-1.0f, 1.0f}) {
            add_caribou({sgn * 0.078f, 1.430f, 0.770f}, {sgn * 0.094f, 1.430f, 0.815f}, 0.016f, 0.016f, 0.012f, 0.012f, 4, 1, 0.95f, 0.95f, 8, 8);
            add_caribou({sgn * 0.084f, 1.470f, 0.648f}, {sgn * 0.166f, 1.628f, 0.595f}, 0.032f, 0.025f, 0.009f, 0.007f, 4, 1, 0.88f, 0.96f, 155, 190);
            add_caribou({sgn * 0.056f, 1.488f, 0.700f}, {sgn * 0.193f, 1.820f, 0.560f}, 0.025f, 0.025f, 0.016f, 0.016f, 4, 1, 0.95f, 1.00f, 240, 250);
            add_caribou({sgn * 0.193f, 1.820f, 0.560f}, {sgn * 0.289f, 2.065f, 0.700f}, 0.016f, 0.016f, 0.007f, 0.007f, 4, 1, 0.98f, 1.00f, 248, 255);
            add_caribou({sgn * 0.109f, 1.645f, 0.648f}, {sgn * 0.158f, 1.838f, 0.840f}, 0.014f, 0.014f, 0.005f, 0.005f, 4, 1, 0.96f, 1.00f, 244, 255);
        }

        auto add_leg = [&](float lx, float lz, float upper_r, uint8_t bone) {
            add_caribou({lx * 0.96f, 0.963f, lz},         {lx * 0.94f, 0.438f, lz - 0.035f}, upper_r, upper_r * 1.18f, 0.046f, 0.049f, 6, bone, 0.70f, 0.78f, 155, 140);
            add_caribou({lx * 0.94f, 0.438f, lz - 0.035f}, {lx * 0.92f, 0.070f, lz}, 0.044f, 0.046f, 0.035f, 0.039f, 6, bone, 0.78f, 0.72f, 140, 78);
            add_caribou({lx * 0.92f, 0.070f, lz}, {lx * 0.92f, 0.00f, lz + 0.021f}, 0.039f, 0.046f, 0.042f, 0.053f, 6, bone, 0.65f, 0.55f, 52, 42);
        };
        add_leg(-0.144f,  0.350f, 0.098f, 2); // Front-L
        add_leg( 0.144f,  0.350f, 0.098f, 3); // Front-R
        add_leg( 0.144f, -0.385f, 0.126f, 4); // Hind-R
        add_leg(-0.144f, -0.385f, 0.126f, 5); // Hind-L

        idx_count_ = static_cast<GLsizei>(idx.size());
        glGenVertexArrays(1, &vao_);
        glBindVertexArray(vao_);
        glGenBuffers(1, &vbo_);
        glBindBuffer(GL_ARRAY_BUFFER, vbo_);
        glBufferData(GL_ARRAY_BUFFER, verts.size() * sizeof(QuantVertex20), verts.data(), GL_STATIC_DRAW);
        glEnableVertexAttribArray(0); glVertexAttribPointer(0, 4, GL_HALF_FLOAT, GL_FALSE, sizeof(QuantVertex20), reinterpret_cast<void*>(0));
        glEnableVertexAttribArray(1); glVertexAttribPointer(1, 4, GL_BYTE, GL_TRUE, sizeof(QuantVertex20), reinterpret_cast<void*>(8));
        glEnableVertexAttribArray(2); glVertexAttribPointer(2, 2, GL_UNSIGNED_SHORT, GL_TRUE, sizeof(QuantVertex20), reinterpret_cast<void*>(12));
        glEnableVertexAttribArray(3); glVertexAttribIPointer(3, 4, GL_UNSIGNED_BYTE, sizeof(QuantVertex20), reinterpret_cast<void*>(16));
        glGenBuffers(1, &ibo_);
        glBindBuffer(GL_ELEMENT_ARRAY_BUFFER, ibo_);
        glBufferData(GL_ELEMENT_ARRAY_BUFFER, idx.size() * sizeof(uint16_t), idx.data(), GL_STATIC_DRAW);
        glBindVertexArray(0);
    }

    // 2) Towering High-Detail Wendigo Apex Predator Mesh (VAO 2)
    {
        std::vector<QuantVertex20> wv;
        std::vector<uint16_t> wi;
        build_wendigo_mesh(wv, wi);
        w_idx_count_ = static_cast<GLsizei>(wi.size());
        glGenVertexArrays(1, &w_vao_);
        glBindVertexArray(w_vao_);
        glGenBuffers(1, &w_vbo_);
        glBindBuffer(GL_ARRAY_BUFFER, w_vbo_);
        glBufferData(GL_ARRAY_BUFFER, wv.size() * sizeof(QuantVertex20), wv.data(), GL_STATIC_DRAW);
        glEnableVertexAttribArray(0); glVertexAttribPointer(0, 4, GL_HALF_FLOAT, GL_FALSE, sizeof(QuantVertex20), reinterpret_cast<void*>(0));
        glEnableVertexAttribArray(1); glVertexAttribPointer(1, 4, GL_BYTE, GL_TRUE, sizeof(QuantVertex20), reinterpret_cast<void*>(8));
        glEnableVertexAttribArray(2); glVertexAttribPointer(2, 2, GL_UNSIGNED_SHORT, GL_TRUE, sizeof(QuantVertex20), reinterpret_cast<void*>(12));
        glEnableVertexAttribArray(3); glVertexAttribIPointer(3, 4, GL_UNSIGNED_BYTE, sizeof(QuantVertex20), reinterpret_cast<void*>(16));
        glGenBuffers(1, &w_ibo_);
        glBindBuffer(GL_ELEMENT_ARRAY_BUFFER, w_ibo_);
        glBufferData(GL_ELEMENT_ARRAY_BUFFER, wi.size() * sizeof(uint16_t), wi.data(), GL_STATIC_DRAW);
        glBindVertexArray(0);
    }
}

void SkeletalMobs::destroy_gl() {
    if (bone_tex_) { glDeleteTextures(1, &bone_tex_); bone_tex_ = 0; }
    if (vao_) { glDeleteVertexArrays(1, &vao_); vao_ = 0; }
    if (vbo_) { glDeleteBuffers(1, &vbo_); vbo_ = 0; }
    if (ibo_) { glDeleteBuffers(1, &ibo_); ibo_ = 0; }
    if (w_vao_) { glDeleteVertexArrays(1, &w_vao_); w_vao_ = 0; }
    if (w_vbo_) { glDeleteBuffers(1, &w_vbo_); w_vbo_ = 0; }
    if (w_ibo_) { glDeleteBuffers(1, &w_ibo_); w_ibo_ = 0; }
}

std::vector<BeastFootStepEvent> SkeletalMobs::consume_step_events() {
    std::vector<BeastFootStepEvent> out = std::move(step_events_);
    step_events_.clear();
    return out;
}

void SkeletalMobs::step(float dt_sec, float time_sec, const BeastTelemetry& beast, float preview_jaw_hint) {
    // 1) Towering 2x Massive Wendigo Rig (16 Articulated Bones + 2-Bone Analytical IK + 1.4x Shoulders!)
    w_pos_ = beast.pos;
    breath_phase_ += dt_sec * (2.4f + beast.aggro * 2.8f + beast.scream_pulse * 4.0f);
    Vec3 b_r, b_u, b_f;
    make_world_euler_basis(beast.yaw, 0.0f, 0.0f, b_r, b_u, b_f);

    float stand_hip_y = 2.96f - beast.crouch * 0.68f + std::sin(breath_phase_) * 0.050f;
    float walk_bounce = (1.0f - std::min(foot_t_[0], foot_t_[1])) * 0.11f;
    Vec3 pelvis_pos = {beast.pos.x, beast.pos.y + stand_hip_y + walk_bounce, beast.pos.z};

    if (!foot_ik_init_ || std::hypot(foot_cur_[0].x - beast.pos.x, foot_cur_[0].z - beast.pos.z) > 10.5f) {
        for (int f = 0; f < 2; ++f) {
            float sgn = (f == 0) ? -1.0f : 1.0f;
            float fx = beast.pos.x + b_r.x * (sgn * 0.36f) + b_f.x * (f == 0 ? 0.28f : -0.28f);
            float fz = beast.pos.z + b_r.z * (sgn * 0.36f) + b_f.z * (f == 0 ? 0.28f : -0.28f);
            foot_cur_[f] = foot_start_[f] = foot_goal_[f] = {fx, HeightClipmap::terrain_height(fx, fz), fz};
            foot_t_[f] = 1.0f;
        }
        foot_ik_init_ = true;
    }

    float stride_trigger = 1.05f + clampf(beast.speed * 0.10f, 0.0f, 0.78f);
    float stride_lead = clampf(beast.speed * 0.24f, 0.22f, 1.25f);
    for (int f = 0; f < 2; ++f) {
        float sgn = (f == 0) ? -1.0f : 1.0f;
        Vec3 ideal_xz = {beast.pos.x + b_r.x * (sgn * 0.36f) + b_f.x * stride_lead, 0.0f,
                         beast.pos.z + b_r.z * (sgn * 0.36f) + b_f.z * stride_lead};
        if (foot_t_[f] >= 1.0f && foot_t_[1 - f] >= 1.0f && next_step_foot_ == f) {
            float drift = std::hypot(ideal_xz.x - foot_cur_[f].x, ideal_xz.z - foot_cur_[f].z);
            if (drift > stride_trigger) {
                foot_start_[f] = foot_cur_[f];
                foot_goal_[f] = {ideal_xz.x, HeightClipmap::terrain_height(ideal_xz.x, ideal_xz.z), ideal_xz.z};
                foot_t_[f] = 0.0f;
                next_step_foot_ = 1 - f;
            }
        }
        if (foot_t_[f] < 1.0f) {
            float step_rate = 2.0f + beast.speed * 0.90f;
            foot_t_[f] = std::min(1.0f, foot_t_[f] + dt_sec * step_rate);
            float t = foot_t_[f];
            float sm = t * t * (3.0f - 2.0f * t);
            float lift = std::sin(t * 3.14159265f) * (0.52f + beast.aggro * 0.32f);
            Vec3 p = foot_start_[f] + (foot_goal_[f] - foot_start_[f]) * sm;
            p.y = std::max(HeightClipmap::terrain_height(p.x, p.z), p.y) + lift;
            foot_cur_[f] = p;
            if (t >= 1.0f) {
                foot_cur_[f] = foot_goal_[f];
                step_events_.push_back({foot_cur_[f], beast.yaw, sgn});
            }
        }
    }

    float body_roll = (foot_cur_[1].y - foot_cur_[0].y) * 0.14f + std::sin(time_sec * 3.2f) * 0.025f;
    float spine_pitch = 0.32f + beast.crouch * 0.34f + std::sin(breath_phase_) * 0.045f - beast.gaze_pitch * 0.18f;
    Vec3 pel_r = normalize3(b_r * std::cos(body_roll) + b_u * std::sin(body_roll));
    Vec3 pel_u = normalize3(cross3(b_f, pel_r));
    write_basis_bone(bone_f16_, WENDIGO_BONE_BASE + 0, pelvis_pos, pel_r, pel_u, b_f);

    float csp = std::cos(spine_pitch), ssp = std::sin(spine_pitch);
    Vec3 sp_u = normalize3(pel_u * csp + b_f * ssp);
    Vec3 sp_f = normalize3(b_f * csp - pel_u * ssp);
    Vec3 spine_pos = pelvis_pos + pel_u * 0.32f;
    write_basis_bone(bone_f16_, WENDIGO_BONE_BASE + 1, spine_pos, pel_r, sp_u, sp_f);

    for (int f = 0; f < 2; ++f) {
        float sgn = (f == 0) ? -1.0f : 1.0f;
        Vec3 hip = pelvis_pos + pel_r * (sgn * 0.31f) + pel_u * (-0.04f);
        Vec3 knee{}, hoof{};
        Vec3 pole = b_f * 0.86f + b_r * (sgn * 0.34f) + b_u * 0.15f;
        solve_two_bone_ik(hip, foot_cur_[f], 1.72f, 1.84f, pole, knee, hoof);
        write_aimed_bone(bone_f16_, WENDIGO_BONE_BASE + (f == 0 ? 11 : 13), hip, knee, b_u);
        write_aimed_bone(bone_f16_, WENDIGO_BONE_BASE + (f == 0 ? 12 : 14), knee, hoof, b_f);
    }

    Vec3 spine_top = spine_pos + sp_u * 1.72f + sp_f * 0.20f;
    for (int a = 0; a < 2; ++a) {
        float sgn = (a == 0) ? -1.0f : 1.0f;
        Vec3 sh = spine_top + pel_r * (sgn * 0.504f) + sp_u * (-0.12f) + sp_f * (-0.02f);
        float arm_swing = std::sin(breath_phase_ * 0.65f + a * 3.14159f) * (0.52f + beast.speed * 0.14f);
        float lunge_reach = beast.aggro * (0.85f + beast.scream_pulse * 1.05f);
        float hand_h = clampf(beast.pos.y + 1.04f + beast.crouch * 0.44f + lunge_reach * 1.65f + std::sin(time_sec * 4.5f + a) * 0.16f,
                              HeightClipmap::terrain_height(sh.x, sh.z) + 0.44f, beast.pos.y + 4.70f);
        Vec3 hand_target{
            sh.x + b_r.x * (sgn * (0.28f + beast.aggro * 0.32f)) + b_f.x * (0.70f + arm_swing + lunge_reach * 1.50f),
            hand_h,
            sh.z + b_r.z * (sgn * (0.28f + beast.aggro * 0.32f)) + b_f.z * (0.70f + arm_swing + lunge_reach * 1.50f)
        };
        Vec3 elbow{}, wrist{};
        Vec3 arm_pole = b_f * (-0.85f) + b_r * (sgn * 0.42f) + b_u * 0.20f;
        solve_two_bone_ik(sh, hand_target, 1.96f, 2.10f, arm_pole, elbow, wrist);
        write_aimed_bone(bone_f16_, WENDIGO_BONE_BASE + (a == 0 ? 7 : 9), sh, elbow, b_u);
        write_aimed_bone(bone_f16_, WENDIGO_BONE_BASE + (a == 0 ? 8 : 10), elbow, wrist, b_u);
    }

    // SINISTER SKULL & PSYCHOPATHIC FACIAL EXPRESSION ANIMATOR (Bones 2, 3, 4, 5, 6, 15!)
    Vec3 skull_pivot = spine_pos + sp_u * 2.12f + sp_f * 0.32f;
    // Eerie predator head-cock: holds unsettling crooked tilts ~2-3s, snaps briskly (spring-damped ~80ms) instead of 1-frame left-right popping!
    float cock_epoch = std::floor(time_sec * (0.42f + beast.aggro * 0.35f));
    float snap_clock = cock_epoch;
    float cock_hash = std::sin(cock_epoch * 12.9898f + 1.3f);
    float target_roll = (std::abs(cock_hash) > 0.32f)
        ? ((cock_hash >= 0.0f ? 1.0f : -1.0f) * (0.24f + beast.aggro * 0.18f))
        : (std::sin(time_sec * 0.9f) * 0.07f);
    wendigo_head_roll_ += (target_roll - wendigo_head_roll_) * clampf(dt_sec * 16.0f, 0.0f, 1.0f);
    float head_roll = wendigo_head_roll_ + std::sin(time_sec * 19.0f) * (0.012f + beast.aggro * 0.015f);
    float head_yaw = beast.yaw + beast.gaze_yaw;
    float head_pitch = clampf(beast.gaze_pitch - 0.10f + beast.scream_pulse * 0.24f, -0.42f, 0.85f);

    Vec3 sk_r, sk_u, sk_f;
    make_world_euler_basis(head_yaw, head_pitch, head_roll, sk_r, sk_u, sk_f);
    write_basis_bone(bone_f16_, WENDIGO_BONE_BASE + 2, skull_pivot, sk_r, sk_u, sk_f);

    // Jaw skew / brow smirk signs work seamlessly in +X right, +Y up, +Z forward local skull space!
    auto write_skull_child = [&](int slot, Vec3 local_off, float cyaw, float cpitch, float croll) {
        Vec3 world_off = skull_pivot + sk_r * local_off.x + sk_u * local_off.y + sk_f * local_off.z;
        Vec3 lr, lu, lf;
        make_local_euler_basis(cyaw, cpitch, croll, lr, lu, lf);
        auto xform = [&](Vec3 v) -> Vec3 { return normalize3(sk_r * v.x + sk_u * v.y + sk_f * v.z); };
        write_basis_bone(bone_f16_, WENDIGO_BONE_BASE + slot, world_off, xform(lr), xform(lu), xform(lf));
    };

    float chatter = std::sin(time_sec * (18.0f + beast.aggro * 16.0f)) * (0.045f + beast.aggro * 0.055f);
    float jaw_open = (preview_jaw_hint > 0.01f)
        ? (preview_jaw_hint + std::sin(time_sec * 9.0f) * 0.03f)
        : clampf(0.14f + beast.aggro * 0.22f + beast.scream_pulse * 0.36f + chatter, 0.04f, 0.62f);
    float jaw_skew = std::sin(time_sec * 2.1f) * 0.07f + 0.09f;
    write_skull_child(3, {0.0f, -0.020f * 1.72f, 0.045f * 1.72f}, jaw_skew, -jaw_open, -jaw_skew * 0.7f);

    float smirk_phase = std::sin(time_sec * 1.6f + snap_clock * 0.7f);
    float brow_l_pitch = -0.18f - beast.aggro * 0.14f + smirk_phase * 0.22f;
    float brow_l_roll  =  0.28f + beast.aggro * 0.16f + smirk_phase * 0.14f;
    float brow_r_pitch = -0.22f - beast.aggro * 0.16f - smirk_phase * 0.18f;
    float brow_r_roll  = -0.26f - beast.aggro * 0.18f + smirk_phase * 0.14f;
    write_skull_child(4, {-0.082f * 1.72f, 0.092f * 1.72f, 0.142f * 1.72f},  0.34f, brow_l_pitch, brow_l_roll);
    write_skull_child(5, { 0.082f * 1.72f, 0.092f * 1.72f, 0.142f * 1.72f}, -0.34f, brow_r_pitch, brow_r_roll);

    float dart_x = std::sin(snap_clock * 19.3f) * 0.03f;
    float dart_y = std::cos(snap_clock * 11.1f) * 0.025f;
    write_skull_child(6, {0.0f, 0.056f * 1.72f, 0.140f * 1.72f}, dart_x, dart_y, 0.0f);

    write_skull_child(15, {0.0f, 0.0f, jaw_open * 0.032f * 1.72f}, jaw_skew * 0.35f, -jaw_open * 0.35f, 0.0f);
}

void SkeletalMobs::upload_bones_gl() {
    glBindTexture(GL_TEXTURE_2D, bone_tex_);
    glTexSubImage2D(GL_TEXTURE_2D, 0, 0, 0, BONE_TEX_W, 3, GL_RGBA, GL_HALF_FLOAT, bone_f16_.data());
    glBindTexture(GL_TEXTURE_2D, 0);
}

} // namespace taiga
