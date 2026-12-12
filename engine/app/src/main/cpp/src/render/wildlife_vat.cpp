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

void build_lowpoly_caribou(std::vector<VatSkinnedVert>& v, std::vector<uint16_t>& idx) {
    // Stylized 6-bone boreal caribou (~116 tris total, strictly < 256 verts for VAT texelFetch!)
    // Bone 0: Torso, Bone 1: Neck/Head/Antlers, 2:FL, 3:FR, 4:HR, 5:HL
    push_limb(v, idx, {0.0f, 0.86f, -0.58f}, {0.0f, 0.91f,  0.46f}, 0.18f, 0.22f, 0.22f, 0.26f, 6, 0, 0.74f, 0.84f, 155, 185);
    push_limb(v, idx, {0.0f, 0.92f, -0.54f}, {0.0f, 1.05f, -0.74f}, 0.06f, 0.06f, 0.01f, 0.01f, 3, 0, 0.88f, 0.98f, 244, 255); // White tail
    push_limb(v, idx, {0.0f, 0.82f,  0.34f}, {0.0f, 1.02f,  0.56f}, 0.16f, 0.18f, 0.13f, 0.15f, 5, 1, 0.82f, 0.92f, 200, 245); // Ruff
    push_limb(v, idx, {0.0f, 0.98f,  0.42f}, {0.0f, 1.38f,  0.65f}, 0.14f, 0.16f, 0.10f, 0.11f, 4, 1, 0.80f, 0.92f, 170, 175); // Neck
    push_limb(v, idx, {0.0f, 1.38f,  0.62f}, {0.0f, 1.35f,  1.02f}, 0.11f, 0.11f, 0.045f, 0.042f, 4, 1, 0.92f, 0.88f, 165, 80); // Head+snout
    for (float sgn : {-1.0f, 1.0f}) {
        push_limb(v, idx, {sgn * 0.06f, 1.48f, 0.68f}, {sgn * 0.22f, 1.92f, 0.58f}, 0.022f, 0.022f, 0.008f, 0.008f, 3, 1, 0.95f, 1.00f, 240, 255);
    }
    auto add_leg = [&](float lx, float lz, float r0, uint8_t b) {
        push_limb(v, idx, {lx, 0.94f, lz}, {lx * 0.94f, 0.04f, lz + 0.01f}, r0, r0 * 1.1f, 0.038f, 0.042f, 4, b, 0.72f, 0.56f, 150, 46);
    };
    add_leg(-0.14f,  0.34f, 0.090f, 2);
    add_leg( 0.14f,  0.34f, 0.090f, 3);
    add_leg( 0.14f, -0.38f, 0.110f, 4);
    add_leg(-0.14f, -0.38f, 0.110f, 5);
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
            float bob = (cl == 0) ? 0.0f : (std::abs(std::sin(cyc)) * (cl == 3 ? 0.14f : (cl == 2 ? 0.09f : 0.045f)));
            float neck_ang = (cl == 0) ? (-0.72f + std::sin(cyc) * 0.14f) : ((cl == 3) ? (0.14f + std::sin(cyc) * 0.10f) : std::sin(cyc * 2.0f) * 0.05f);
            float fl_ang = (cl == 0) ? 0.0f : std::sin(cyc) * ((cl == 3) ? 0.72f : (cl == 2 ? 0.50f : 0.32f));
            float fr_ang = (cl == 0) ? 0.0f : std::sin(cyc + (cl == 3 ? 0.55f : 3.14159f)) * ((cl == 3) ? 0.72f : (cl == 2 ? 0.50f : 0.32f));
            float hr_ang = (cl == 0) ? 0.0f : std::sin(cyc + (cl == 3 ? 3.14159f : 0.0f)) * ((cl == 3) ? 0.75f : (cl == 2 ? 0.52f : 0.34f));
            float hl_ang = (cl == 0) ? 0.0f : std::sin(cyc + (cl == 3 ? 3.65f : 3.14159f)) * ((cl == 3) ? 0.75f : (cl == 2 ? 0.52f : 0.34f));

            int row = cl * VAT_FRAMES + fr;
            for (int vi = 0; vi < v_cnt && vi < VAT_W; ++vi) {
                const VatSkinnedVert& sv = verts[vi];
                Vec3 p = sv.pos;
                if (sv.bone == 1) p = rotate_pivot_x(p, {0.0f, 0.98f, 0.42f}, neck_ang);
                else if (sv.bone == 2) p = rotate_pivot_x(p, {-0.14f, 0.94f, 0.34f}, fl_ang);
                else if (sv.bone == 3) p = rotate_pivot_x(p, { 0.14f, 0.94f, 0.34f}, fr_ang);
                else if (sv.bone == 4) p = rotate_pivot_x(p, { 0.14f, 0.94f, -0.38f}, hr_ang);
                else if (sv.bone == 5) p = rotate_pivot_x(p, {-0.14f, 0.94f, -0.38f}, hl_ang);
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
