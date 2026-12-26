#include "render/wildlife_vat.hpp"
#include "world/height_clipmap.hpp"
#include <algorithm>
#include <cmath>

namespace taiga {

namespace {
struct VatSkinnedVert {
    Vec3 pos;
    Vec3 norm;
    Vec2 uv;
    float ao;
    float rough;
    uint8_t bone;
    uint8_t tint;
};

void push_limb(std::vector<VatSkinnedVert>& v, std::vector<uint16_t>& idx,
               Vec3 p0, Vec3 p1, float rx0, float rz0, float rx1, float rz1,
               int sides, uint8_t bone, float ao0, float ao1, uint8_t tint_lo, uint8_t tint_hi) {
    Vec3 d = p1 - p0;
    float len = len3(d);
    if (len < 1e-4f) return;
    Vec3 fwd = d * (1.0f / len);
    Vec3 ref_up = (std::abs(fwd.y) > 0.92f) ? Vec3{0.0f, 0.0f, 1.0f} : Vec3{0.0f, 1.0f, 0.0f};
    Vec3 right = normalize3(cross3(ref_up, fwd));
    Vec3 up = cross3(fwd, right);
    uint16_t b0 = static_cast<uint16_t>(v.size());
    for (int s = 0; s <= sides; ++s) {
        float a = (static_cast<float>(s) / static_cast<float>(sides)) * 6.2831853f;
        float ca = std::cos(a), sa = std::sin(a);
        Vec3 nr = normalize3(right * ca + up * sa);
        float u = static_cast<float>(s) / static_cast<float>(sides);
        v.push_back({p0 + right * (ca * rx0) + up * (sa * rz0), nr, {u * 0.4f + 0.3f, 0.3f}, ao0, 0.84f, bone, tint_lo});
        v.push_back({p1 + right * (ca * rx1) + up * (sa * rz1), nr, {u * 0.4f + 0.3f, 0.7f}, ao1, 0.84f, bone, tint_hi});
    }
    for (int s = 0; s < sides; ++s) {
        uint16_t a = b0 + static_cast<uint16_t>(s * 2), c = a + 2;
        idx.push_back(a); idx.push_back(c); idx.push_back(a + 1);
        idx.push_back(c); idx.push_back(c + 1); idx.push_back(a + 1);
    }
}

struct LoftRing {
    Vec3 center;
    Vec3 fwd;
    float rx;
    float ry;
    float ao;
    uint8_t bone;
    uint8_t tint;
};

void push_loft(std::vector<VatSkinnedVert>& v, std::vector<uint16_t>& idx,
               const std::vector<LoftRing>& rings, int sides, bool cap_start, bool cap_end) {
    if (rings.size() < 2) return;
    const uint16_t stride = static_cast<uint16_t>(sides + 1);
    const uint16_t base = static_cast<uint16_t>(v.size());
    for (size_t r = 0; r < rings.size(); ++r) {
        const auto& rg = rings[r];
        Vec3 fwd = normalize3(rg.fwd);
        Vec3 ref_up = (std::abs(fwd.y) > 0.92f) ? Vec3{0.0f, 0.0f, 1.0f} : Vec3{0.0f, 1.0f, 0.0f};
        Vec3 right = normalize3(cross3(ref_up, fwd));
        Vec3 up = cross3(fwd, right);
        float vcoord = static_cast<float>(r) / static_cast<float>(rings.size() - 1);
        for (int s = 0; s <= sides; ++s) {
            float a = (static_cast<float>(s) / static_cast<float>(sides)) * 6.2831853f;
            float ca = std::cos(a), sa = std::sin(a);
            Vec3 nr = normalize3(right * ca + up * sa);
            float u = static_cast<float>(s) / static_cast<float>(sides);
            v.push_back({rg.center + right * (ca * rg.rx) + up * (sa * rg.ry), nr, {u * 0.4f + 0.3f, vcoord * 0.6f + 0.2f}, rg.ao, 0.84f, rg.bone, rg.tint});
        }
    }
    for (size_t r = 0; r + 1 < rings.size(); ++r) {
        uint16_t r0 = base + static_cast<uint16_t>(r) * stride;
        uint16_t r1 = r0 + stride;
        for (int s = 0; s < sides; ++s) {
            uint16_t a = r0 + static_cast<uint16_t>(s), b = r1 + static_cast<uint16_t>(s);
            idx.push_back(a); idx.push_back(a + 1); idx.push_back(b);
            idx.push_back(a + 1); idx.push_back(b + 1); idx.push_back(b);
        }
    }
    if (cap_start) {
        const auto& rg = rings.front();
        uint16_t c = static_cast<uint16_t>(v.size());
        v.push_back({rg.center, normalize3(rg.fwd * -1.0f), {0.5f, 0.2f}, rg.ao, 0.84f, rg.bone, rg.tint});
        for (int s = 0; s < sides; ++s) {
            idx.push_back(c); idx.push_back(base + static_cast<uint16_t>(s + 1)); idx.push_back(base + static_cast<uint16_t>(s));
        }
    }
    if (cap_end) {
        const auto& rg = rings.back();
        uint16_t c = static_cast<uint16_t>(v.size());
        uint16_t last = base + static_cast<uint16_t>(rings.size() - 1) * stride;
        v.push_back({rg.center, normalize3(rg.fwd), {0.5f, 0.8f}, rg.ao, 0.84f, rg.bone, rg.tint});
        for (int s = 0; s < sides; ++s) {
            idx.push_back(c); idx.push_back(last + static_cast<uint16_t>(s)); idx.push_back(last + static_cast<uint16_t>(s + 1));
        }
    }
}

void build_lowpoly_caribou(std::vector<VatSkinnedVert>& v, std::vector<uint16_t>& idx) {
    // Seamless, gap-free 6-bone sculpted boreal deer/caribou (< 512 verts for VAT texelFetch!)
    // Bone 0: Torso, Bone 1: Neck/Head/Eyes/Ears/Antlers, 2:FL, 3:FR, 4:HR, 5:HL

    // 1. Continuous seamless torso (closed rump -> loin -> ribcage -> chest -> closed brisket)
    push_loft(v, idx, {
        {{0.0f, 0.86f, -0.58f}, {0.0f, 0.08f, 1.0f}, 0.11f, 0.13f, 0.68f, 0, 152},
        {{0.0f, 0.89f, -0.44f}, {0.0f, 0.05f, 1.0f}, 0.17f, 0.21f, 0.74f, 0, 162},
        {{0.0f, 0.90f, -0.10f}, {0.0f, 0.05f, 1.0f}, 0.18f, 0.22f, 0.80f, 0, 170},
        {{0.0f, 0.92f,  0.26f}, {0.0f, 0.06f, 1.0f}, 0.20f, 0.25f, 0.85f, 0, 178},
        {{0.0f, 0.95f,  0.48f}, {0.0f, 0.06f, 1.0f}, 0.15f, 0.18f, 0.88f, 0, 192},
        {{0.0f, 0.95f,  0.56f}, {0.0f, 0.02f, 1.0f}, 0.09f, 0.11f, 0.88f, 0, 205},
    }, 8, true, true);
    // White tail & rump patch (anchored inside rump)
    push_limb(v, idx, {0.0f, 0.92f, -0.52f}, {0.0f, 1.05f, -0.72f}, 0.055f, 0.060f, 0.012f, 0.014f, 4, 0, 0.88f, 0.98f, 244, 255);

    // 2. Continuous seamless neck -> skull -> snout -> nose (Bone 1, zero joint gaps!)
    push_loft(v, idx, {
        {{0.0f, 0.90f,  0.40f}, {0.0f,  0.85f, 0.50f}, 0.145f, 0.165f, 0.80f, 1, 215},
        {{0.0f, 1.04f,  0.48f}, {0.0f,  0.85f, 0.52f}, 0.132f, 0.148f, 0.84f, 1, 182},
        {{0.0f, 1.24f,  0.58f}, {0.0f,  0.82f, 0.56f}, 0.110f, 0.122f, 0.90f, 1, 176},
        {{0.0f, 1.40f,  0.66f}, {0.0f,  0.25f, 0.96f}, 0.100f, 0.105f, 0.94f, 1, 168},
        {{0.0f, 1.41f,  0.83f}, {0.0f, -0.22f, 0.97f}, 0.072f, 0.074f, 0.94f, 1, 152},
        {{0.0f, 1.35f,  1.05f}, {0.0f, -0.25f, 0.96f}, 0.034f, 0.032f, 0.88f, 1, 22},
    }, 8, true, true);

    // Glossy dark eyes + ears + curved branching antlers (Bone 1)
    for (float sgn : {-1.0f, 1.0f}) {
        push_limb(v, idx, {sgn * 0.076f, 1.435f, 0.77f}, {sgn * 0.092f, 1.435f, 0.81f}, 0.015f, 0.015f, 0.012f, 0.012f, 4, 1, 0.95f, 0.95f, 8, 8); // Eye
        push_limb(v, idx, {sgn * 0.070f, 1.45f, 0.65f}, {sgn * 0.165f, 1.60f, 0.60f}, 0.028f, 0.022f, 0.008f, 0.006f, 4, 1, 0.88f, 0.96f, 160, 195); // Ear
        push_loft(v, idx, {
            {{sgn * 0.048f, 1.46f, 0.68f}, {sgn * 0.35f, 0.85f, -0.35f}, 0.022f, 0.022f, 0.95f, 1, 232},
            {{sgn * 0.175f, 1.72f, 0.56f}, {sgn * 0.25f, 0.90f,  0.30f}, 0.015f, 0.015f, 0.98f, 1, 244},
            {{sgn * 0.235f, 1.96f, 0.66f}, {sgn * 0.20f, 0.90f,  0.35f}, 0.006f, 0.006f, 1.00f, 1, 255},
        }, 4, false, true);
        push_limb(v, idx, {sgn * 0.110f, 1.62f, 0.62f}, {sgn * 0.135f, 1.77f, 0.79f}, 0.012f, 0.012f, 0.005f, 0.005f, 3, 1, 0.96f, 1.00f, 240, 255);
    }

    // 3. Continuous seamless 3-segment legs (hip -> knee/hock -> cannon -> hoof)
    auto add_leg = [&](float lx, float lz, float r0, float knee_z, uint8_t b) {
        push_loft(v, idx, {
            {{lx * 0.96f, 0.96f, lz},          {0.0f, -1.0f, knee_z * 2.0f}, r0,     r0 * 1.15f, 0.72f, b, 155},
            {{lx * 0.94f, 0.46f, lz + knee_z}, {0.0f, -1.0f, 0.0f},          0.044f, 0.047f,     0.78f, b, 140},
            {{lx * 0.92f, 0.07f, lz},          {0.0f, -1.0f, 0.15f},         0.034f, 0.038f,     0.70f, b, 76},
            {{lx * 0.92f, 0.00f, lz + 0.02f},  {0.0f, -1.0f, 0.15f},         0.040f, 0.050f,     0.55f, b, 32},
        }, 6, true, true);
    };
    add_leg(-0.14f,  0.34f, 0.095f, -0.025f, 2); // Front-L
    add_leg( 0.14f,  0.34f, 0.095f, -0.025f, 3); // Front-R
    add_leg( 0.14f, -0.38f, 0.120f, -0.055f, 4); // Hind-R
    add_leg(-0.14f, -0.38f, 0.120f, -0.055f, 5); // Hind-L
}

Vec3 rotate_pivot_x(Vec3 p, Vec3 pivot, float angle) {
    float c = std::cos(angle), s = std::sin(angle);
    Vec3 d = p - pivot;
    return {p.x, pivot.y + d.y * c - d.z * s, pivot.z + d.y * s + d.z * c};
}
} // namespace

void WildlifeVatSystem::init_gl() {
    // 1) Pre-bake 12 non-overlapping natural spline loops spanning clearings, valleys & ridgelines
    for (int s = 0; s < NUM_SPLINES; ++s) {
        float ring_r = (s < 4) ? (22.0f + s * 8.0f) : (48.0f + (s - 4) * 11.5f);
        float cx = (s & 1) ? -14.0f * std::cos(s * 1.3f) : 16.0f * std::sin(s * 1.1f);
        float cz = (s < 4) ? (26.0f + s * 10.0f) : ((s & 2) ? -68.0f : 58.0f);
        for (int k = 0; k < SPLINE_PTS; ++k) {
            float a = (static_cast<float>(k) / static_cast<float>(SPLINE_PTS)) * 6.2831853f;
            float rx = cx + std::cos(a) * ring_r * (0.82f + 0.34f * hash2u(s * 11 + k, 3));
            float rz = cz + std::sin(a) * ring_r * (0.76f + 0.36f * hash2u(k * 7, s * 19));
            // Gently keep trails clear of cabin hub & deep center river channel
            float pd = HeightClipmap::river_perp_dist(rx, rz);
            float hw = HeightClipmap::river_half_width(rx);
            if (pd < hw + 3.5f) {
                float rcz = HeightClipmap::river_center_z(rx);
                rz = rcz + ((rz >= rcz) ? (hw + 4.2f) : -(hw + 4.2f));
            }
            if (std::hypot(rx - HeightClipmap::CABIN_X, rz - HeightClipmap::CABIN_Z) < 10.5f) {
                rz += 11.5f;
            }
            splines_[s][k] = {rx, rz};
        }
    }

    for (int i = 0; i < NUM_ANIMALS; ++i) {
        spline_id_[i] = static_cast<uint8_t>(i % NUM_SPLINES);
        spline_s_[i] = static_cast<float>(i / NUM_SPLINES) / static_cast<float>(NUM_ANIMALS / NUM_SPLINES) + hash2u(i, 41) * 0.08f;
        lane_off_[i] = (hash2u(i * 3, 17) - 0.5f) * 5.2f;
        phase_[i] = hash2u(i * 7, 29);
        clip_[i] = ((i % 5) == 0) ? 0 : (((i % 3) == 0) ? 2 : 1);
        speed_[i] = (clip_[i] == 0) ? 0.15f : ((clip_[i] == 2) ? 2.6f : 1.45f);
        panic_t_[i] = 0.0f;
        tier_[i] = 2;
        Vec2 sp{}, tg{};
        eval_spline(spline_id_[i], spline_s_[i], sp, tg);
        px_[i] = sp.x; pz_[i] = sp.y;
        py_[i] = HeightClipmap::terrain_height(px_[i], pz_[i]);
        yaw_[i] = std::atan2(-tg.x, tg.y);
    }

    vis_insts_.reserve(NUM_ANIMALS * 4u);

    // 2) Build low-poly mesh & bake 256x64 RGBA16F Vertex Animation Texture (4 clips x 16 frames)
    std::vector<VatSkinnedVert> verts;
    std::vector<uint16_t> idx;
    build_lowpoly_caribou(verts, idx);
    int v_cnt = static_cast<int>(verts.size());
    idx_count_ = static_cast<GLsizei>(idx.size());

    std::vector<QuantVertex20> qverts(verts.size());
    for (size_t i = 0; i < verts.size(); ++i) {
        const auto& sv = verts[i];
        QuantVertex20 q{};
        q.pos_ao[0] = float_to_half(sv.pos.x);
        q.pos_ao[1] = float_to_half(sv.pos.y);
        q.pos_ao[2] = float_to_half(sv.pos.z);
        q.pos_ao[3] = float_to_half(sv.ao);
        q.norm_rough[0] = float_to_snorm8(sv.norm.x);
        q.norm_rough[1] = float_to_snorm8(sv.norm.y);
        q.norm_rough[2] = float_to_snorm8(sv.norm.z);
        q.norm_rough[3] = float_to_snorm8(sv.rough);
        q.uv[0] = float_to_unorm16(sv.uv.x);
        q.uv[1] = float_to_unorm16(sv.uv.y);
        q.mat_flags[0] = 10; // Caribou fur material
        q.mat_flags[1] = sv.bone;
        q.mat_flags[2] = 0;
        q.mat_flags[3] = sv.tint;
        qverts[i] = q;
    }

    std::vector<uint16_t> vat_f16(VAT_W * VAT_H * 4, 0);
    for (int cl = 0; cl < VAT_CLIPS; ++cl) {
        for (int fr = 0; fr < VAT_FRAMES; ++fr) {
            float cyc = (static_cast<float>(fr) / static_cast<float>(VAT_FRAMES)) * 6.2831853f;
            float bob = (cl == 0) ? 0.0f : (std::abs(std::sin(cyc)) * (cl == 3 ? 0.10f : (cl == 2 ? 0.065f : 0.032f)));
            float neck_ang = (cl == 0) ? (-0.72f + std::sin(cyc) * 0.14f) : ((cl == 3) ? (0.14f + std::sin(cyc) * 0.10f) : std::sin(cyc * 2.0f) * 0.05f);
            float fl_ang = (cl == 0) ? 0.0f : std::sin(cyc) * ((cl == 3) ? 0.54f : (cl == 2 ? 0.40f : 0.26f));
            float fr_ang = (cl == 0) ? 0.0f : std::sin(cyc + (cl == 3 ? 0.55f : 3.14159f)) * ((cl == 3) ? 0.54f : (cl == 2 ? 0.40f : 0.26f));
            float hr_ang = (cl == 0) ? 0.0f : std::sin(cyc + (cl == 3 ? 3.14159f : 0.0f)) * ((cl == 3) ? 0.56f : (cl == 2 ? 0.42f : 0.28f));
            float hl_ang = (cl == 0) ? 0.0f : std::sin(cyc + (cl == 3 ? 3.65f : 3.14159f)) * ((cl == 3) ? 0.56f : (cl == 2 ? 0.42f : 0.28f));

            auto bend_leg = [&](Vec3 p, float lx, float lz, float ang, float knee_off, bool is_front) {
                Vec3 hip{lx, 0.94f, lz};
                Vec3 knee{lx * 0.94f, 0.46f, lz + knee_off};
                float knee_bend = is_front ? std::max(0.0f, -ang) * 0.65f : -std::max(0.0f, ang) * 0.55f;
                if (p.y < 0.46f) {
                    p = rotate_pivot_x(p, knee, knee_bend);
                }
                return rotate_pivot_x(p, hip, ang);
            };

            int row = cl * VAT_FRAMES + fr;
            for (int vi = 0; vi < v_cnt && vi < VAT_W; ++vi) {
                const VatSkinnedVert& sv = verts[vi];
                Vec3 p = sv.pos;
                if (sv.bone == 1) p = rotate_pivot_x(p, {0.0f, 0.98f, 0.44f}, neck_ang);
                else if (sv.bone == 2) p = bend_leg(p, -0.14f,  0.34f, fl_ang, -0.025f, true);
                else if (sv.bone == 3) p = bend_leg(p,  0.14f,  0.34f, fr_ang, -0.025f, true);
                else if (sv.bone == 4) p = bend_leg(p,  0.14f, -0.38f, hr_ang, -0.055f, false);
                else if (sv.bone == 5) p = bend_leg(p, -0.14f, -0.38f, hl_ang, -0.055f, false);
                p.y += bob;
                size_t dst = (static_cast<size_t>(row) * VAT_W + static_cast<size_t>(vi)) * 4u;
                vat_f16[dst + 0] = float_to_half(p.x);
                vat_f16[dst + 1] = float_to_half(p.y);
                vat_f16[dst + 2] = float_to_half(p.z);
                vat_f16[dst + 3] = float_to_half(sv.ao);
            }
        }
    }

    glGenTextures(1, &vat_tex_);
    glBindTexture(GL_TEXTURE_2D, vat_tex_);
    glTexStorage2D(GL_TEXTURE_2D, 1, GL_RGBA16F, VAT_W, VAT_H);
    glTexSubImage2D(GL_TEXTURE_2D, 0, 0, 0, VAT_W, VAT_H, GL_RGBA, GL_HALF_FLOAT, vat_f16.data());
    glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_MIN_FILTER, GL_NEAREST);
    glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_MAG_FILTER, GL_NEAREST);
    glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_WRAP_S, GL_CLAMP_TO_EDGE);
    glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_WRAP_T, GL_CLAMP_TO_EDGE);
    glBindTexture(GL_TEXTURE_2D, 0);

    glGenVertexArrays(1, &vao_);
    glBindVertexArray(vao_);
    glGenBuffers(1, &vbo_);
    glBindBuffer(GL_ARRAY_BUFFER, vbo_);
    glBufferData(GL_ARRAY_BUFFER, qverts.size() * sizeof(QuantVertex20), qverts.data(), GL_STATIC_DRAW);
    glEnableVertexAttribArray(0); glVertexAttribPointer(0, 4, GL_HALF_FLOAT, GL_FALSE, sizeof(QuantVertex20), reinterpret_cast<void*>(0));
    glEnableVertexAttribArray(1); glVertexAttribPointer(1, 4, GL_BYTE, GL_TRUE, sizeof(QuantVertex20), reinterpret_cast<void*>(8));
    glEnableVertexAttribArray(2); glVertexAttribPointer(2, 2, GL_UNSIGNED_SHORT, GL_TRUE, sizeof(QuantVertex20), reinterpret_cast<void*>(12));
    glEnableVertexAttribArray(3); glVertexAttribIPointer(3, 4, GL_UNSIGNED_BYTE, sizeof(QuantVertex20), reinterpret_cast<void*>(16));

    glGenBuffers(1, &inst_vbo_);
    glBindBuffer(GL_ARRAY_BUFFER, inst_vbo_);
    glBufferData(GL_ARRAY_BUFFER, NUM_ANIMALS * 4u * sizeof(float), nullptr, GL_DYNAMIC_DRAW);
    glEnableVertexAttribArray(4);
    glVertexAttribPointer(4, 4, GL_FLOAT, GL_FALSE, 4 * sizeof(float), reinterpret_cast<void*>(0));
    glVertexAttribDivisor(4, 1);

    glGenBuffers(1, &ibo_);
    glBindBuffer(GL_ELEMENT_ARRAY_BUFFER, ibo_);
    glBufferData(GL_ELEMENT_ARRAY_BUFFER, idx.size() * sizeof(uint16_t), idx.data(), GL_STATIC_DRAW);
    glBindVertexArray(0);
}

void WildlifeVatSystem::destroy_gl() {
    if (vat_tex_) { glDeleteTextures(1, &vat_tex_); vat_tex_ = 0; }
    if (vao_) { glDeleteVertexArrays(1, &vao_); vao_ = 0; }
    if (vbo_) { glDeleteBuffers(1, &vbo_); vbo_ = 0; }
    if (inst_vbo_) { glDeleteBuffers(1, &inst_vbo_); inst_vbo_ = 0; }
    if (ibo_) { glDeleteBuffers(1, &ibo_); ibo_ = 0; }
}

void WildlifeVatSystem::eval_spline(int spline_idx, float s_norm, Vec2& out_pos, Vec2& out_tangent) const {
    const auto& pts = splines_[spline_idx % NUM_SPLINES];
    float fs = std::fmod(std::fmod(s_norm, 1.0f) + 1.0f, 1.0f) * static_cast<float>(SPLINE_PTS);
    int i1 = static_cast<int>(fs) % SPLINE_PTS;
    int i0 = (i1 + SPLINE_PTS - 1) % SPLINE_PTS;
    int i2 = (i1 + 1) % SPLINE_PTS;
    int i3 = (i1 + 2) % SPLINE_PTS;
    float t = fs - std::floor(fs);
    float t2 = t * t, t3 = t2 * t;
    auto cm = [&](float p0, float p1, float p2, float p3) -> float {
        return 0.5f * ((2.0f * p1) + (-p0 + p2) * t + (2.0f * p0 - 5.0f * p1 + 4.0f * p2 - p3) * t2 + (-p0 + 3.0f * p1 - 3.0f * p2 + p3) * t3);
    };
    auto cmd = [&](float p0, float p1, float p2, float p3) -> float {
        return 0.5f * ((-p0 + p2) + 2.0f * (2.0f * p0 - 5.0f * p1 + 4.0f * p2 - p3) * t + 3.0f * (-p0 + 3.0f * p1 - 3.0f * p2 + p3) * t2);
    };
    out_pos = {cm(pts[i0].x, pts[i1].x, pts[i2].x, pts[i3].x), cm(pts[i0].y, pts[i1].y, pts[i2].y, pts[i3].y)};
    Vec2 tg{cmd(pts[i0].x, pts[i1].x, pts[i2].x, pts[i3].x), cmd(pts[i0].y, pts[i1].y, pts[i2].y, pts[i3].y)};
    float tl = std::hypot(tg.x, tg.y);
    out_tangent = (tl > 1e-4f) ? Vec2{tg.x / tl, tg.y / tl} : Vec2{0.0f, 1.0f};
}

void WildlifeVatSystem::step_and_cull(float dt_sec, float time_sec, const OriginState& origin,
                                      const Mat4& vp, Vec3 wendigo_pos, bool wendigo_active,
                                      float max_draw_dist) {
    frame_tick_++;
    stampede_cnt_ = 0;
    vis_insts_.clear();
    vis_count_ = 0;
    near_cam_ = false;

    Vec4 planes[6];
    extract_frustum_planes(vp, planes);
    float cam_x = static_cast<float>(origin.world_x);
    float cam_z = static_cast<float>(origin.world_z);

    for (int i = 0; i < NUM_ANIMALS; ++i) {
        float dp = std::hypot(px_[i] - cam_x, pz_[i] - cam_z);
        uint8_t tr = (dp < 30.0f) ? 0 : ((dp < 80.0f) ? 1 : 2);
        tier_[i] = tr;

        bool do_step = (tr == 0) || (tr == 1 && (static_cast<int>(frame_tick_ + i) % 6) == 0)
                                   || (tr == 2 && (static_cast<int>(frame_tick_ + i) % 30) == 0);
        if (do_step) {
            float step_dt = (tr == 0) ? dt_sec : ((tr == 1) ? dt_sec * 6.0f : dt_sec * 30.0f);
            float db = wendigo_active ? std::hypot(px_[i] - wendigo_pos.x, pz_[i] - wendigo_pos.z) : 999.0f;
            if (db < 38.0f) panic_t_[i] = std::min(6.5f, 3.8f + (38.0f - db) * 0.12f);
            else if (dp < 9.0f && tr == 0) panic_t_[i] = std::max(panic_t_[i], 1.8f);
            else panic_t_[i] = std::max(0.0f, panic_t_[i] - step_dt);

            bool is_flee = panic_t_[i] > 0.1f;
            if (is_flee) {
                clip_[i] = 3;
                speed_[i] = 6.8f;
            } else {
                float cycle = std::sin(time_sec * 0.25f + static_cast<float>(i) * 1.37f);
                clip_[i] = (cycle > 0.45f) ? 0 : ((cycle < -0.55f) ? 2 : 1);
                speed_[i] = (clip_[i] == 0) ? 0.0f : ((clip_[i] == 2) ? 2.8f : 1.35f);
            }

            // Advance smoothly along natural trail spline with local lane offset
            float spline_len_est = 150.0f;
            spline_s_[i] = std::fmod(spline_s_[i] + (speed_[i] * step_dt) / spline_len_est, 1.0f);
            Vec2 sp{}, tg{};
            eval_spline(spline_id_[i], spline_s_[i], sp, tg);
            Vec2 perp{-tg.y, tg.x};
            float tx = sp.x + perp.x * lane_off_[i];
            float tz = sp.y + perp.y * lane_off_[i];

            if (tr == 0) {
                // Lightweight O(1) Tier-0 neighbor separation (step through adjacent slot IDs)
                for (int k = 1; k <= 6; ++k) {
                    int nb = (i + k) % NUM_ANIMALS;
                    if (tier_[nb] != 0) continue;
                    float dx = tx - px_[nb], dz = tz - pz_[nb];
                    float d2 = dx * dx + dz * dz;
                    if (d2 < 3.6f && d2 > 0.001f) {
                        float inv = 1.0f / std::sqrt(d2);
                        tx += dx * inv * 0.45f;
                        tz += dz * inv * 0.45f;
                    }
                }
            }
            float sm = clampf(step_dt * 4.2f, 0.0f, 1.0f);
            px_[i] += (tx - px_[i]) * sm;
            pz_[i] += (tz - pz_[i]) * sm;
            py_[i] = HeightClipmap::terrain_height(px_[i], pz_[i]);
            float want_yaw = std::atan2(-tg.x, tg.y);
            float dy = want_yaw - yaw_[i];
            while (dy > 3.14159265f) dy -= 6.2831853f;
            while (dy < -3.14159265f) dy += 6.2831853f;
            yaw_[i] += dy * sm;
        }

        if (tr < 2 || do_step) {
            float p_dt = (tr < 2) ? dt_sec : (dt_sec * 30.0f);
            phase_[i] += p_dt * ((clip_[i] == 3) ? 2.4f : ((clip_[i] == 2) ? 1.55f : ((clip_[i] == 1) ? 0.95f : 0.35f)));
        }
        phase_[i] = std::fmod(phase_[i], 1.0f);
        if (panic_t_[i] > 0.1f && dp < 72.0f) stampede_cnt_++;

        if (dp > max_draw_dist) continue;
        float rx = px_[i] - origin.origin_x;
        float rz = pz_[i] - origin.origin_z;
        Vec3 mn{rx - 1.2f, py_[i] - 0.2f, rz - 1.2f};
        Vec3 mx{rx + 1.2f, py_[i] + 2.2f, rz + 1.2f};
        if (!test_aabb_frustum(mn, mx, planes)) continue;

        float yn = std::fmod(std::fmod(yaw_[i], 6.2831853f) + 6.2831853f, 6.2831853f) / 6.2831853f;
        uint32_t yaw_b = static_cast<uint32_t>(clampf(yn * 255.0f, 0.0f, 255.0f));
        uint32_t ph_b  = static_cast<uint32_t>(clampf(phase_[i] * 63.0f, 0.0f, 63.0f));
        uint32_t cl_b  = static_cast<uint32_t>(clip_[i] & 3u);
        uint32_t code  = yaw_b | (ph_b << 8u) | (cl_b << 14u);

        if (dp < 14.5f) near_cam_ = true;
        vis_insts_.push_back(rx);
        vis_insts_.push_back(py_[i]);
        vis_insts_.push_back(rz);
        vis_insts_.push_back(static_cast<float>(code));
        vis_count_++;
    }
}

void WildlifeVatSystem::upload_instances_gl() {
    if (vis_count_ == 0 || !inst_vbo_) return;
    glBindBuffer(GL_ARRAY_BUFFER, inst_vbo_);
    glBufferSubData(GL_ARRAY_BUFFER, 0, vis_count_ * 4u * sizeof(float), vis_insts_.data());
    glBindBuffer(GL_ARRAY_BUFFER, 0);
}

} // namespace taiga
