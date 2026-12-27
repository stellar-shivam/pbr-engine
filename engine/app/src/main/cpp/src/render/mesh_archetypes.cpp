#include "world/height_clipmap.hpp"
#include "world/village.hpp"
#include "render/mesh_archetypes.hpp"
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>

namespace taiga {

void StaticInstancedMesh::destroy() {
    if (vao) { glDeleteVertexArrays(1, &vao); vao = 0; }
    if (vbo) { glDeleteBuffers(1, &vbo); vbo = 0; }
    if (inst_vbo) { glDeleteBuffers(1, &inst_vbo); inst_vbo = 0; }
    if (ibo) { glDeleteBuffers(1, &ibo); ibo = 0; }
}
void StaticBatch::destroy() {
    if (vao) { glDeleteVertexArrays(1, &vao); vao = 0; }
    if (vbo) { glDeleteBuffers(1, &vbo); vbo = 0; }
    if (ibo) { glDeleteBuffers(1, &ibo); ibo = 0; }
}

namespace {
struct RawBuilder {
    float model_scale = 1.0f;
    float vertical_scale = 1.0f;
    std::vector<QuantVertex20> verts;
    std::vector<uint16_t> indices;
    uint32_t tris = 0;

    // Temporary contact geometry. Only the existing vertex AO survives upload.
    struct Box { Vec3 center, half; uint16_t first; };
    struct Receiver { Vec3 p, n; float ao; uint16_t index, owner; };
    std::vector<Box> solids;
    std::vector<Receiver> receivers;

    void bake_contacts() {
        for (const auto& r : receivers) {
            float blocked = 0.0f;
            Vec3 p = r.p + r.n * 0.028f;
            for (const auto& box : solids) {
                if (box.first == r.owner) continue;
                Vec3 d = box.center - p;
                float dx = std::abs(d.x) - box.half.x;
                float dy = std::abs(d.y) - box.half.y;
                float dz = std::abs(d.z) - box.half.z;
                float gap = std::max(dx, std::max(dy, dz));
                if (gap >= 0.48f) continue;
                // Reject coplanar neighbours and solids behind the receiving face.
                float extent = std::abs(r.n.x) * box.half.x + std::abs(r.n.y) * box.half.y
                             + std::abs(r.n.z) * box.half.z;
                float front = d.x * r.n.x + d.y * r.n.y + d.z * r.n.z + extent;
                float reach = clampf(front * 5.0f, 0.0f, 1.0f);
                float fade = 1.0f - smoothstepf(gap / 0.48f);
                blocked += reach * fade;
            }
            float visibility = 1.0f - 0.54f * blocked / (1.0f + blocked);
            verts[r.index].pos_ao[3] = float_to_half(r.ao * visibility);
        }
    }

    uint16_t push(Vec3 p, float ao, Vec3 n, float rough, Vec2 uv_in, uint8_t mat_id, float sss_wet, uint8_t rim_flag = 0) {
        QuantVertex20 v{};
        v.pos_ao[0] = float_to_half(p.x * model_scale);
        v.pos_ao[1] = float_to_half(p.y * model_scale * vertical_scale);
        v.pos_ao[2] = float_to_half(p.z * model_scale);
        v.pos_ao[3] = float_to_half(rim_flag ? 1.0f : ao);
        v.norm_rough[0] = float_to_snorm8(n.x);
        v.norm_rough[1] = float_to_snorm8(n.y);
        v.norm_rough[2] = float_to_snorm8(n.z);
        v.norm_rough[3] = float_to_snorm8(rough);
        // Remap UV [-8..+8] -> [0..1] in UNORM16 so UVs retain 0.24mm sub-texel tiling cleanly!
        v.uv[0] = float_to_unorm16(uv_in.x * 0.0625f + 0.5f);
        v.uv[1] = float_to_unorm16(uv_in.y * 0.0625f + 0.5f);
        v.mat_flags[0] = mat_id;
        v.mat_flags[1] = 0;
        v.mat_flags[2] = 0;
        v.mat_flags[3] = static_cast<uint8_t>(clampf(sss_wet * 127.0f + 128.0f, 1.0f, 255.0f));
        verts.push_back(v);
        return static_cast<uint16_t>(verts.size() - 1);
    }
    void tri(uint16_t a, uint16_t b, uint16_t c) {
        indices.push_back(a); indices.push_back(b); indices.push_back(c); ++tris;
    }
};

void upload_batch(StaticBatch& batch, const RawBuilder& m) {
    glGenVertexArrays(1, &batch.vao); glBindVertexArray(batch.vao);
    glGenBuffers(1, &batch.vbo); glBindBuffer(GL_ARRAY_BUFFER, batch.vbo);
    glBufferData(GL_ARRAY_BUFFER, m.verts.size() * sizeof(QuantVertex20), m.verts.data(), GL_STATIC_DRAW);
    glEnableVertexAttribArray(0); glVertexAttribPointer(0, 4, GL_HALF_FLOAT, GL_FALSE, sizeof(QuantVertex20), reinterpret_cast<void*>(0));
    glEnableVertexAttribArray(1); glVertexAttribPointer(1, 4, GL_BYTE, GL_TRUE, sizeof(QuantVertex20), reinterpret_cast<void*>(8));
    glEnableVertexAttribArray(2); glVertexAttribPointer(2, 2, GL_UNSIGNED_SHORT, GL_TRUE, sizeof(QuantVertex20), reinterpret_cast<void*>(12));
    glEnableVertexAttribArray(3); glVertexAttribIPointer(3, 4, GL_UNSIGNED_BYTE, sizeof(QuantVertex20), reinterpret_cast<void*>(16));
    glGenBuffers(1, &batch.ibo); glBindBuffer(GL_ELEMENT_ARRAY_BUFFER, batch.ibo);
    glBufferData(GL_ELEMENT_ARRAY_BUFFER, m.indices.size() * sizeof(uint16_t), m.indices.data(), GL_STATIC_DRAW);
    glBindVertexArray(0);
}

StaticInstancedMesh upload_inst_mesh(RawBuilder& b, uint32_t max_insts) {
    b.bake_contacts();
    StaticInstancedMesh out{};
    out.index_count = static_cast<GLsizei>(b.indices.size());
    out.tris_per_inst = b.tris;
    glGenVertexArrays(1, &out.vao);
    glBindVertexArray(out.vao);

    glGenBuffers(1, &out.vbo);
    glBindBuffer(GL_ARRAY_BUFFER, out.vbo);
    glBufferData(GL_ARRAY_BUFFER, b.verts.size() * sizeof(QuantVertex20), b.verts.data(), GL_STATIC_DRAW);
    glEnableVertexAttribArray(0); glVertexAttribPointer(0, 4, GL_HALF_FLOAT, GL_FALSE, sizeof(QuantVertex20), reinterpret_cast<void*>(0));
    glEnableVertexAttribArray(1); glVertexAttribPointer(1, 4, GL_BYTE, GL_TRUE, sizeof(QuantVertex20), reinterpret_cast<void*>(8));
    glEnableVertexAttribArray(2); glVertexAttribPointer(2, 2, GL_UNSIGNED_SHORT, GL_TRUE, sizeof(QuantVertex20), reinterpret_cast<void*>(12));
    glEnableVertexAttribArray(3); glVertexAttribIPointer(3, 4, GL_UNSIGNED_BYTE, sizeof(QuantVertex20), reinterpret_cast<void*>(16));

    glGenBuffers(1, &out.inst_vbo);
    glBindBuffer(GL_ARRAY_BUFFER, out.inst_vbo);
    glBufferData(GL_ARRAY_BUFFER, max_insts * 4u * sizeof(float), nullptr, GL_DYNAMIC_DRAW);
    glEnableVertexAttribArray(4);
    glVertexAttribPointer(4, 4, GL_FLOAT, GL_FALSE, 4 * sizeof(float), reinterpret_cast<void*>(0));
    glVertexAttribDivisor(4, 1);

    glGenBuffers(1, &out.ibo);
    glBindBuffer(GL_ELEMENT_ARRAY_BUFFER, out.ibo);
    glBufferData(GL_ELEMENT_ARRAY_BUFFER, b.indices.size() * sizeof(uint16_t), b.indices.data(), GL_STATIC_DRAW);
    glBindVertexArray(0);
    return out;
}

void add_conical_pine_tier(RawBuilder& m, float y_edge, float outer_r, float tier_h, float droop, float ang_off,
                           int lobes, float ao_inner, float ao_outer, int seed, uint8_t mat_id, bool with_mid_ring) {
    // True boreal conical pine whorl tier: sharp serrated outer tips, deep V-notches, curved upper drape, closed dark underside!
    const int pts = lobes * 2;
    const float y_apex = y_edge + tier_h;
    const float y_under = y_edge + tier_h * 0.22f;
    const float u_off = (hash2u(seed, 71) - 0.5f) * 0.8f;
    const float v_off = (hash2u(seed, 89) - 0.5f) * 0.8f;
    auto cone_uv = [&](float x, float z) -> Vec2 {
        return {clampf(x * 22.0f + u_off, -6.5f, 6.5f), clampf(z * 22.0f + v_off, -6.5f, 6.5f)};
    };

    uint16_t v_apex = m.push({0.0f, y_apex, 0.0f}, ao_inner * 0.45f, {0.0f, 0.92f, 0.0f}, 0.88f, cone_uv(0.0f, 0.0f), mat_id, 0.16f);
    uint16_t v_under = m.push({0.0f, y_under, 0.0f}, 0.05f, {0.0f, -0.35f, 0.0f}, 0.95f, cone_uv(0.0f, 0.0f), mat_id, 0.0f);

    std::vector<uint16_t> mid_ring, outer_ring, under_ring;
    if (with_mid_ring) mid_ring.resize(pts);
    outer_ring.resize(pts);
    under_ring.resize(pts);

    for (int i = 0; i < pts; ++i) {
        bool is_tip = (i & 1) == 0;
        float jitter = (hash2u(seed + i * 11, 29 + i) - 0.5f) * (is_tip ? 0.16f : 0.09f);
        float a = (static_cast<float>(i) / static_cast<float>(pts)) * 6.2831853f + ang_off + jitter;
        float ca = std::cos(a), sa = std::sin(a);
        float r_var = 0.72f + hash2u(seed * 3 + i, 41) * 0.50f;
        float r_out = outer_r * (is_tip ? r_var : (0.50f + 0.14f * r_var));
        float wave = (hash2u(seed + i, 53) - 0.5f) * 0.036f;
        float y_out = y_edge - (is_tip ? droop : droop * 0.22f) + wave;

        Vec3 p_out{ca * r_out, y_out, sa * r_out};
        Vec3 n_top = normalize3({ca * (is_tip ? 0.78f : 0.62f), is_tip ? 0.68f : 0.76f, sa * (is_tip ? 0.78f : 0.62f)});
        Vec3 n_bot = normalize3({ca * 0.55f, -0.35f, sa * 0.55f});

        float ao_tip = is_tip ? ao_outer : clampf(ao_outer * 0.42f, 0.14f, 0.62f);
        float snow_tip = is_tip ? clampf(0.55f + ao_outer * 0.42f, 0.22f, 0.96f) : 0.08f;
        Vec2 uv_out = cone_uv(p_out.x, p_out.z);

        outer_ring[i] = m.push(p_out, ao_tip, n_top, 0.88f, uv_out, mat_id, snow_tip);
        under_ring[i] = m.push({p_out.x, p_out.y - 0.001f, p_out.z}, is_tip ? 0.11f : 0.06f, n_bot, 0.95f, uv_out, mat_id, 0.0f);

        if (with_mid_ring) {
            float r_mid = r_out * (0.52f + hash2u(seed + i * 7, 19) * 0.12f);
            float y_mid = y_apex - (y_apex - y_out) * (0.34f + hash2u(seed + i, 23) * 0.14f);
            Vec3 n_mid = normalize3({ca * 0.70f, 0.72f, sa * 0.70f});
            float ao_mid = clampf(ao_inner * 0.32f + ao_tip * 0.52f, 0.14f, 0.90f);
            float snow_mid = is_tip ? clampf(0.35f + ao_outer * 0.35f, 0.12f, 0.78f) : 0.05f;
            mid_ring[i] = m.push({ca * r_mid, y_mid, sa * r_mid}, ao_mid, n_mid, 0.88f, cone_uv(ca * r_mid, sa * r_mid), mat_id, snow_mid);
        }
    }

    for (int i = 0; i < pts; ++i) {
        int i1 = (i + 1) % pts;
        if (with_mid_ring) {
            m.tri(v_apex, mid_ring[i1], mid_ring[i]);
            m.tri(mid_ring[i], mid_ring[i1], outer_ring[i]);
            m.tri(mid_ring[i1], outer_ring[i1], outer_ring[i]);
        } else {
            m.tri(v_apex, outer_ring[i1], outer_ring[i]);
        }
        m.tri(v_under, under_ring[i], under_ring[i1]);
    }
}

void add_bevel_box(RawBuilder& m, Vec3 c, Vec3 h, float yaw, uint8_t mat, float ao_enclosure, int buried_face = -1, bool log_wall = false) {
    float ca = std::cos(yaw), sa = std::sin(yaw);
    float ix = h.x, iy = h.y, iz = h.z;
    const float pts[24][3] = {
        {-ix,-iy,h.z},{ix,-iy,h.z},{ix,iy,h.z},{-ix,iy,h.z}, {-ix,-iy,-h.z},{ix,-iy,-h.z},{ix,iy,-h.z},{-ix,iy,-h.z},
        {h.x,-iy,-iz},{h.x,-iy,iz},{h.x,iy,iz},{h.x,iy,-iz}, {-h.x,-iy,-iz},{-h.x,-iy,iz},{-h.x,iy,iz},{-h.x,iy,-iz},
        {-ix,h.y,-iz},{ix,h.y,-iz},{ix,h.y,iz},{-ix,h.y,iz}, {-ix,-h.y,-iz},{ix,-h.y,-iz},{ix,-h.y,iz},{-ix,-h.y,iz}
    };
    const float nrms[6][3] = {{0,0,1},{0,0,-1},{1,0,0},{-1,0,0},{0,1,0},{0,-1,0}};
    uint16_t b = static_cast<uint16_t>(m.verts.size());
    if (mat != 14) {
        m.solids.push_back({c, {std::abs(ca) * h.x + std::abs(sa) * h.z, h.y,
                                std::abs(sa) * h.x + std::abs(ca) * h.z}, b});
    }
    bool vertical_post = (h.y > h.x * 2.0f && h.y > h.z * 2.0f);
    for (int i = 0; i < 24; ++i) {
        int f = i / 4;
        Vec3 wp{c.x + pts[i][0] * ca - pts[i][2] * sa, c.y + pts[i][1], c.z + pts[i][0] * sa + pts[i][2] * ca};
        Vec3 wn{nrms[f][0] * ca - nrms[f][2] * sa, nrms[f][1], nrms[f][0] * sa + nrms[f][2] * ca};
        float crease_ao = (pts[i][1] < 0.0f ? 0.55f : 0.98f) * ao_enclosure;
        if (mat != 14) m.receivers.push_back({wp, wn, crease_ao, static_cast<uint16_t>(b + i), b});
        float fu = (f < 2) ? pts[i][0] : ((f < 4) ? pts[i][2] : pts[i][0]);
        float fv = (f < 4) ? pts[i][1] : pts[i][2];
        Vec2 buv = vertical_post
            ? Vec2{clampf(fv * 0.45f, -7.0f, 7.0f), clampf(fu * 0.90f + 0.12f, -7.0f, 7.0f)}
            : Vec2{clampf(fu * 0.65f, -7.0f, 7.0f), clampf(fv * 0.65f, -7.0f, 7.0f)};
        float tag = mat == 9 ? 0.20f : 0.0f;
        if (log_wall && f < 4) {
            // Metres from the window center, continuous across separate wall pieces.
            bool front = c.z < -2.0f;
            buv = {f < 2 ? wp.x - (front ? 1.79f : 0.0f) : wp.z, wp.y - 1.63f};
            tag = front ? 0.315f : 0.28f;
        } else if (mat == 14 && h.y > h.x && h.y > h.z) {
            // Normalized lantern faces. Collapse the caps onto the dark border.
            buv = {fu / (f < 2 ? h.x : h.z), f < 4 ? fv / h.y : 1.0f};
            tag = 0.36f;
        }
        m.push(wp, crease_ao, wn, mat == 11 ? 0.30f : 0.86f, buv, mat, tag);
    }
    for (int f = 0; f < 6; ++f) {
        if (f == buried_face) continue;
        uint16_t o = b + f * 4;
        if (f == 1 || f == 2 || f == 4) { m.tri(o, o+2, o+1); m.tri(o, o+3, o+2); }
        else { m.tri(o, o+1, o+2); m.tri(o, o+2, o+3); }
    }
}

void add_beam(RawBuilder& m, Vec3 p0, Vec3 p1, float rw, float rh, uint8_t mat, float ao_enclosure) {
    Vec3 d = p1 - p0;
    float len = std::sqrt(d.x * d.x + d.y * d.y + d.z * d.z);
    if (len < 1e-4f) return;
    Vec3 fwd = d * (1.0f / len);
    Vec3 ref_up = (std::abs(fwd.y) > 0.94f) ? Vec3{0.0f, 0.0f, 1.0f} : Vec3{0.0f, 1.0f, 0.0f};
    Vec3 right = normalize3(cross3(fwd, ref_up));
    Vec3 up = cross3(right, fwd);
    Vec3 ctr = (p0 + p1) * 0.5f;
    float hz = len * 0.5f;
    float ir = rw, iu = rh;
    const float loc[24][3] = {
        {-ir,-iu, hz},{ ir,-iu, hz},{ ir, iu, hz},{-ir, iu, hz}, {-ir,-iu,-hz},{ ir,-iu,-hz},{ ir, iu,-hz},{-ir, iu,-hz},
        { rw,-iu,-hz},{ rw,-iu, hz},{ rw, iu, hz},{ rw, iu,-hz}, {-rw,-iu,-hz},{-rw,-iu, hz},{-rw, iu, hz},{-rw, iu,-hz},
        {-ir, rh,-hz},{ ir, rh,-hz},{ ir, rh, hz},{-ir, rh, hz}, {-ir,-rh,-hz},{ ir,-rh,-hz},{ ir,-rh, hz},{-ir,-rh, hz}
    };
    const float nloc[6][3] = {{0,0,1},{0,0,-1},{1,0,0},{-1,0,0},{0,1,0},{0,-1,0}};
    uint16_t b = static_cast<uint16_t>(m.verts.size());
    float rough = (mat == 11) ? 0.30f : 0.86f;
    for (int i = 0; i < 24; ++i) {
        int f = i / 4;
        Vec3 wp = ctr + right * loc[i][0] + up * loc[i][1] + fwd * loc[i][2];
        Vec3 wn = normalize3(right * nloc[f][0] + up * nloc[f][1] + fwd * nloc[f][2]);
        m.receivers.push_back({wp, wn, ao_enclosure, static_cast<uint16_t>(b + i), b});
        // Align grain along beam longitudinal axis (fwd = loc[i][2] -> buv.x)
        float along = loc[i][2];
        float across = (f < 2) ? loc[i][0] : ((f < 4) ? loc[i][1] : loc[i][0]);
        m.push(wp, ao_enclosure, wn, rough, {clampf(along * 0.42f, -7.0f, 7.0f), clampf(across * 1.15f, -7.0f, 7.0f)},
               mat, mat == 9 ? 0.20f : 0.0f);
    }
    for (int f = 0; f < 6; ++f) {
        uint16_t o = b + f * 4;
        if (f == 0 || f == 3 || f == 5) { m.tri(o, o+2, o+1); m.tri(o, o+3, o+2); }
        else { m.tri(o, o+1, o+2); m.tri(o, o+2, o+3); }
    }
}

// Smooth-normal tapered cylinder between p0 and p1 with per-end AO, roughness & optional caps
void add_smooth_cyl(RawBuilder& m, Vec3 p0, Vec3 p1, float r0, float r1, int sides, uint8_t mat,
                    float rough0, float rough1, float ao0, float ao1, bool cap0 = false, bool cap1 = false,
                    float tag_override = -99.0f) {
    Vec3 d = p1 - p0;
    float len = len3(d);
    if (len < 1e-5f) return;
    Vec3 fwd = d * (1.0f / len);
    Vec3 ref = (std::abs(fwd.y) > 0.92f) ? Vec3{0.0f, 0.0f, 1.0f} : Vec3{0.0f, 1.0f, 0.0f};
    Vec3 right = normalize3(cross3(fwd, ref));
    Vec3 up = cross3(right, fwd);
    float slope = (r0 - r1) / len;
    float tag = (tag_override > -10.0f) ? tag_override : (mat == 9 ? 0.20f : 0.0f);
    std::vector<uint16_t> a0(sides + 1), a1(sides + 1);
    for (int s = 0; s <= sides; ++s) {
        float ang = static_cast<float>(s) / static_cast<float>(sides) * 6.2831853f;
        Vec3 rad = right * std::cos(ang) + up * std::sin(ang);
        Vec3 n = normalize3(rad + fwd * slope);
        float u = static_cast<float>(s) / static_cast<float>(sides) * 1.6f;
        a0[s] = m.push(p0 + rad * r0, ao0, n, rough0, {0.0f, u}, mat, tag);
        a1[s] = m.push(p1 + rad * r1, ao1, n, rough1, {clampf(len * 0.45f, 0.2f, 4.0f), u}, mat, tag);
    }
    for (int s = 0; s < sides; ++s) {
        m.tri(a0[s], a1[s], a0[s + 1]);
        m.tri(a0[s + 1], a1[s], a1[s + 1]);
    }
    if (cap0) {
        uint16_t c = m.push(p0, ao0 * 0.88f, fwd * -1.0f, rough0, {0.5f, 0.5f}, mat, tag);
        for (int s = 0; s < sides; ++s) m.tri(c, a0[s], a0[s + 1]);
    }
    if (cap1) {
        uint16_t c = m.push(p1, ao1 * 0.92f, fwd, rough1, {0.5f, 0.5f}, mat, tag);
        for (int s = 0; s < sides; ++s) m.tri(c, a1[s + 1], a1[s]);
    }
}

// Smooth-normal ellipsoid / rounded stone (zero hard box corners!)
void add_smooth_ell(RawBuilder& m, Vec3 c, Vec3 rad, float yaw, int sides, int rings, uint8_t mat,
                    float rough, float ao_bot, float ao_top, float tag_override = -99.0f) {
    float cy = std::cos(yaw), sy = std::sin(yaw);
    float tag = (tag_override > -10.0f) ? tag_override : (mat == 9 ? 0.20f : 0.0f);
    std::vector<uint16_t> idx((rings + 1) * (sides + 1));
    for (int ir = 0; ir <= rings; ++ir) {
        float t = static_cast<float>(ir) / static_cast<float>(rings);
        float phi = (t - 0.5f) * 3.1415926f;
        float cp = std::cos(phi), sp = std::sin(phi);
        float ao = ao_bot + (ao_top - ao_bot) * t;
        for (int s = 0; s <= sides; ++s) {
            float ang = static_cast<float>(s) / static_cast<float>(sides) * 6.2831853f;
            float ca = std::cos(ang), sa = std::sin(ang);
            float lx = ca * cp * rad.x, ly = sp * rad.y, lz = sa * cp * rad.z;
            Vec3 p{c.x + lx * cy - lz * sy, c.y + ly, c.z + lx * sy + lz * cy};
            Vec3 nl{ca * cp / std::max(0.001f, rad.x), sp / std::max(0.001f, rad.y), sa * cp / std::max(0.001f, rad.z)};
            Vec3 wn = normalize3({nl.x * cy - nl.z * sy, nl.y, nl.x * sy + nl.z * cy});
            float u = static_cast<float>(s) / static_cast<float>(sides);
            idx[ir * (sides + 1) + s] = m.push(p, ao, wn, rough, {u, t}, mat, tag);
        }
    }
    for (int ir = 0; ir < rings; ++ir) {
        for (int s = 0; s < sides; ++s) {
            uint16_t a = idx[ir * (sides + 1) + s];
            uint16_t b = idx[ir * (sides + 1) + s + 1];
            uint16_t c0 = idx[(ir + 1) * (sides + 1) + s];
            uint16_t d = idx[(ir + 1) * (sides + 1) + s + 1];
            m.tri(a, c0, b);
            m.tri(b, c0, d);
        }
    }
}

// Baked once in village-local coordinates. A single instance handles origin rebasing.
StaticInstancedMesh build_village() {
    RawBuilder m;
    int id = 0;
    for (const auto& l : village::lots) {
        // Deterministic per-house scale & subtle yaw jitter so village breaks free of rigid grid/cube clones
        float hs_x = l.chapel ? 1.0f : (0.90f + hash2u(id + 3, 17) * 0.22f);
        float hs_y = l.chapel ? 1.0f : (0.91f + hash2u(id + 7, 29) * 0.22f);
        float hs_z = l.chapel ? 1.0f : (0.90f + hash2u(id + 11, 43) * 0.22f);
        float yaw_jit = l.chapel ? 0.0f : ((hash2u(id + 5, 61) - 0.5f) * 0.24f); // ±~7 deg
        float c_jit = std::cos(yaw_jit), s_jit = std::sin(yaw_jit);
        const float w=l.w, d=l.d, h=l.eave, peak=h+l.rise;
        const float ground = HeightClipmap::terrain_height(l.x,l.z) - village::Y;
        auto point = [&](float x, float y, float z) {
            x *= hs_x; y *= hs_y; z *= hs_z;
            float rx = x * c_jit - z * s_jit;
            float rz = x * s_jit + z * c_jit;
            x = rx; z = rz;
            for (int i=0; i<l.turn; ++i) { float old=x; x=z; z=-old; }
            return Vec3{l.x-village::X+x,ground+y,l.z-village::Z+z};
        };
        auto face = [&](Vec3 a, Vec3 b, Vec3 c, Vec3 e, int mat, float ao, bool tri=false, bool siding=false) {
            Vec3 n=normalize3(cross3(b-a,c-a));
            const float u=mat==14 ? 1.0f : std::min(7.9f,len3(b-a));
            const float v=mat==14 ? 1.0f : std::min(7.9f,len3(e-a));
            auto put = [&](Vec3 p, float s, float t) {
                if (siding) {
                    // Wall-local coordinates align the spill with both sashes.
                    Vec2 wall{s/u-0.5f,t-1.19f};
                    float edge_ao = (t==0 ? 0.48f : ((t > v * 0.90f) ? 0.62f : 1.0f));
                    return m.push(p,ao*edge_ao,n,0.82f,wall,9,0.48f);
                }
                return m.push(p,ao,n,0.82f,{s,t},mat,mat==14 ? 0.65f : 0.2f);
            };
            uint16_t k=put(a,0,0);
            put(b,u,0); put(c,u,v);
            m.tri(k,k+1,k+2);
            if (!tri) { put(e,0,v); m.tri(k,k+2,k+3); }
        };
        auto beam = [&](Vec3 a, Vec3 b, float r, int mat=9) {
            add_beam(m,a,b,r,r,mat,0.69f);
        };
        const float tone = 0.66f + (id%4)*0.09f;
        for (float side : {-1.0f,1.0f}) {
            // Panels and trim are coplanar strips offset from their supporting wall.
            auto panel = [&](bool end, float a, float b, float lo, float hi, float lift, int mat, float ao) {
                auto at=[&](float t,float y) { return end ? point(side*t,y,side*(d+lift))
                                                       : point(side*(w+lift),y,-side*t); };
                face(at(a,lo),at(b,lo),at(b,hi),at(a,hi),mat,ao,false,mat==9 && lift==0);
            };
            for (bool end : {true,false}) {
                float span=end?w:d;
                panel(end,-span,span,-1.25f,0.46f,0,1,0.64f);
                panel(end,-span,span,0.46f,h,0,l.chapel || id%5==2 ? 1:9,tone);
                for (float s : {-1.0f,1.0f}) {
                    float x=s*span*0.58f, y=l.chapel ? 2.2f : 1.65f;
                    float r=l.chapel ? 1.12f : 0.65f;
                    auto wpt = [&](float t, float wy, float out) {
                        return end ? point(side*t, wy, side*(d+out)) : point(side*(w+out), wy, -side*t);
                    };
                    // 3D projecting window lintel, snow-dusted sill, and side jambs!
                    beam(wpt(x-0.66f, y+r+0.09f, 0.06f), wpt(x+0.66f, y+r+0.09f, 0.06f), 0.09f);
                    beam(wpt(x-0.70f, y-r-0.09f, 0.08f), wpt(x+0.70f, y-r-0.09f, 0.08f), 0.09f);
                    beam(wpt(x-0.58f, y-r, 0.05f), wpt(x-0.58f, y+r, 0.05f), 0.065f);
                    beam(wpt(x+0.58f, y-r, 0.05f), wpt(x+0.58f, y+r, 0.05f), 0.065f);
                    panel(end,x-0.53f,x+0.53f,y-r,y+r,0.035f,
                          (l.chapel || (id + int(s) + int(side) + int(end))%3) ? 14:11,0.48f);
                }
            }
            face(point(-side*w,h,side*d),point(side*w,h,side*d),point(0,peak,side*d),
                 point(0,peak,side*d),9,tone*0.87f,true);
            // Protruding 3D ridge beam & eave purlin ends for crisp roof silhouette
            beam(point(0,peak-0.08f,side*(d+0.02f)),point(0,peak-0.08f,side*(d+0.62f)),0.13f);
            for (float s : {-1.0f,1.0f}) {
                beam(point(side*s*w*0.52f,h+l.rise*0.44f,side*(d+0.02f)),
                     point(side*s*w*0.52f,h+l.rise*0.44f,side*(d+0.52f)),0.10f);
            }
            // 3D doorway jambs, lintel, stone threshold step, and recessed plank door
            beam(point(side*-0.74f, -0.10f, side*(d+0.07f)), point(side*-0.74f, 2.58f, side*(d+0.07f)), 0.095f);
            beam(point(side* 0.74f, -0.10f, side*(d+0.07f)), point(side* 0.74f, 2.58f, side*(d+0.07f)), 0.095f);
            beam(point(side*-0.86f,  2.60f, side*(d+0.08f)), point(side* 0.86f, 2.60f, side*(d+0.08f)), 0.11f);
            beam(point(side*-0.88f, -0.16f, side*(d+0.14f)), point(side* 0.88f,-0.16f, side*(d+0.14f)), 0.14f, 1);
            panel(true,-0.64f,0.64f,-0.08f,2.48f,0.035f,9,0.58f);
            panel(true,-0.36f,0.36f,h+0.34f,h+1.13f,0.05f,id%3 ? 11:14,0.35f);
            float ridge=peak+0.18f, drip=h-0.55f*l.rise/w+0.18f;
            Vec3 a=point(0,ridge,side*(d+0.55f)), b=point(side*(w+0.55f),drip,side*(d+0.55f));
            Vec3 c=point(side*(w+0.55f),drip,-side*(d+0.55f)), e=point(0,ridge,-side*(d+0.55f));
            face(a,b,c,e,3,0.96f);
            Vec3 soffit{0,0.26f,0};
            face(e-soffit,c-soffit,b-soffit,a-soffit,9,0.32f);
            for (auto edge : {std::pair{a,b},std::pair{b,c},std::pair{c,e}}) {
                Vec3 drop{0,0.26f,0};
                face(edge.first-drop,edge.second-drop,edge.second,edge.first,9,0.50f);
            }
            beam(point(side*w,0,d),point(side*w,h,d),0.14f);
        }
        if (!l.chapel) {
            float x=(id%2 ? -1:1)*w*0.51f;
            // Smooth 6-sided stone chimney + flared cap & snow rim (breaks blocky silhouette!)
            add_smooth_cyl(m, point(x,h,-1), point(x,peak+0.72f,-1), 0.44f, 0.36f, 6, 1, 0.86f, 0.82f, 0.62f, 0.88f, false, true);
            add_smooth_cyl(m, point(x,peak+0.68f,-1), point(x,peak+0.90f,-1), 0.50f, 0.46f, 6, 3, 0.90f, 0.90f, 0.92f, 0.96f, true, true);
            if (id%3!=1) {
                // Smooth 8-sided tapered porch posts + pitched porch awning roof
                for (float px : {-1.15f, 1.15f}) {
                    add_smooth_cyl(m, point(px, -0.04f, d+0.92f), point(px, 2.78f, d+0.92f), 0.115f, 0.088f, 8, 9, 0.82f, 0.78f, 0.60f, 0.92f, false, true);
                }
                beam(point(-1.25f,2.78f,d+0.92f),point(1.25f,2.78f,d+0.92f),0.11f);
                face(point(-1.32f,2.76f,d+1.06f),point(1.32f,2.76f,d+1.06f),
                     point(1.32f,3.24f,d),point(-1.32f,3.24f,d),3,0.91f);
            }
            // Alternating side lean-to woodshed annex breaks the rectangular cube silhouette!
            if (id%2==0) {
                float sx = (id%4==0) ? 1.0f : -1.0f;
                float ex = sx * (w + 1.48f), ix = sx * (w - 0.02f);
                float z0 = -d * 0.42f, z1 = d * 0.42f;
                Vec3 p_roof0 = point(ex, 1.98f, z0), p_roof1 = point(ex, 1.98f, z1);
                Vec3 p_wall0 = point(ix, 2.86f, z0), p_wall1 = point(ix, 2.86f, z1);
                if (sx > 0.0f) face(p_roof0, p_roof1, p_wall1, p_wall0, 3, 0.92f);
                else           face(p_roof1, p_roof0, p_wall0, p_wall1, 3, 0.92f);
                // Tapered outer support posts + horizontal header + dark recessed firewood stack
                add_smooth_cyl(m, point(ex - sx*0.14f, -0.10f, z0 + 0.14f), point(ex - sx*0.14f, 2.00f, z0 + 0.14f), 0.10f, 0.08f, 6, 9, 0.84f, 0.80f, 0.56f, 0.86f, false, true);
                add_smooth_cyl(m, point(ex - sx*0.14f, -0.10f, z1 - 0.14f), point(ex - sx*0.14f, 2.00f, z1 - 0.14f), 0.10f, 0.08f, 6, 9, 0.84f, 0.80f, 0.56f, 0.86f, false, true);
                beam(point(ex - sx*0.14f, 1.96f, z0 + 0.06f), point(ex - sx*0.14f, 1.96f, z1 - 0.06f), 0.085f);
                for (float lz : {z0 + 0.55f, 0.0f, z1 - 0.55f}) {
                    add_smooth_cyl(m, point(ix + sx*0.12f, 0.28f, lz), point(ex - sx*0.26f, 0.28f, lz), 0.24f, 0.22f, 6, 0, 0.88f, 0.88f, 0.42f, 0.54f, true, true);
                }
            }
        } else {
            // Stone belfry, recessed louvers and a steep four-sided spire.
            const float z=d-2.3f;
            beam(point(0,5,z),point(0,15,z),2.0f,1);
            beam(point(0,14.8f,z),point(0,15.25f,z),2.35f);
            for (int i=0;i<4;++i) {
                auto corner=[&](float x,float y,float v){
                    for(int j=0;j<i;++j){float t=x; x=v; v=-t;}
                    return point(x,y,z+v);
                };
                face(corner(-0.86f,11.8f,2.04f),corner(0.86f,11.8f,2.04f),
                     corner(0.86f,14.2f,2.04f),corner(-0.86f,14.2f,2.04f),11,0.22f);
                Vec3 tip=point(0,23,z);
                face(corner(-2.5f,15.25f,2.5f),corner(2.5f,15.25f,2.5f),tip,tip,3,0.89f,true);
            }
            beam(point(0,22,z),point(0,24.5f,z),0.12f,11);
            beam(point(-0.7f,23.8f,z),point(0.7f,23.8f,z),0.10f,11);
        }
        ++id;
    }
    // A roofed well beside the crossing and pools of lamplight along the ascent.
    auto timber = [&](Vec3 a, Vec3 b, float r, int mat=9) {
        add_beam(m,a,b,r,r,mat,0.75f);
    };
    auto base = [](float x,float z) {
        return Vec3{x-village::X,HeightClipmap::terrain_height(x,z)-village::Y,z-village::Z};
    };
    Vec3 well=base(-4,-76);
    for (float s : {-1.0f,1.0f}) {
        Vec3 foot=well+Vec3{s*1.18f,0,0};
        add_smooth_cyl(m, foot-Vec3{0,0.36f,0}, foot+Vec3{0,3.1f,0}, 0.125f, 0.105f, 8, 9, 0.82f, 0.78f, 0.56f, 0.88f, false, true);
        timber(foot-Vec3{0,0,1.2f}+Vec3{0,0.41f,0},foot+Vec3{0,0.41f,1.2f},0.34f,1);
        timber(well+Vec3{-1.2f,0.41f,s*1.18f},well+Vec3{1.2f,0.41f,s*1.18f},0.34f,1);
        add_beam(m,well+Vec3{0,3.6f,0},well+Vec3{1.8f*s,2.55f,0},1.72f,0.14f,3,0.94f);
    }
    add_smooth_cyl(m, well+Vec3{-1.45f,2,0}, well+Vec3{1.45f,2,0}, 0.095f, 0.095f, 6, 9, 0.82f, 0.82f, 0.74f, 0.74f, true, true);
    for (float z : village::lampZ) {
        float side = village::lampSide(z);
        Vec3 root=base(village::road(z)+side*2.8f,z);
        Vec3 top=root+Vec3{0,3.38f,0}, hook=top-Vec3{side*0.76f,0,0};
        add_smooth_cyl(m, root-Vec3{0,0.36f,0}, top+Vec3{0,0.28f,0}, 0.12f, 0.092f, 8, 9, 0.82f, 0.78f, 0.52f, 0.88f, false, true);
        add_smooth_cyl(m, top+Vec3{side*0.23f,0,0}, hook, 0.088f, 0.068f, 6, 9, 0.80f, 0.76f, 0.76f, 0.84f, false, true);
        add_smooth_cyl(m, hook, hook-Vec3{0,0.29f,0}, 0.036f, 0.036f, 6, 11, 0.34f, 0.34f, 0.85f, 0.90f, false, false);
        add_smooth_cyl(m, hook-Vec3{0,0.29f,0}, hook-Vec3{0,0.74f,0}, 0.16f, 0.17f, 8, 14, 0.35f, 0.35f, 1.0f, 1.0f, false, false, 0.36f);
        add_smooth_cyl(m, hook-Vec3{0,0.24f,0}, hook-Vec3{0,0.34f,0}, 0.25f, 0.12f, 8, 11, 0.28f, 0.26f, 0.88f, 0.96f, true, true);
        add_smooth_cyl(m, hook-Vec3{0,0.74f,0}, hook-Vec3{0,0.82f,0}, 0.20f, 0.18f, 8, 11, 0.32f, 0.32f, 0.82f, 0.88f, true, true);
    }
    return upload_inst_mesh(m,1);
}

void add_round_log(RawBuilder& m, Vec3 p0, Vec3 p1, float radius, uint8_t mat, float ao_low, float ao_high) {
    Vec3 d = p1 - p0;
    float len = std::sqrt(d.x * d.x + d.y * d.y + d.z * d.z);
    if (len < 1e-4f) return;
    Vec3 fwd = d * (1.0f / len);
    Vec3 ref_up = (std::abs(fwd.y) > 0.94f) ? Vec3{0.0f, 0.0f, 1.0f} : Vec3{0.0f, 1.0f, 0.0f};
    Vec3 right = normalize3(cross3(fwd, ref_up));
    Vec3 up = cross3(right, fwd);
    uint16_t r0[7], r1[7];
    for (int s = 0; s <= 6; ++s) {
        float a = static_cast<float>(s) / 6.0f * 6.2831853f;
        Vec3 radial = right * std::cos(a) + up * std::sin(a);
        Vec3 n = normalize3(radial);
        float u_coord = static_cast<float>(s) / 6.0f * 2.0f;
        r0[s] = m.push(p0 + radial * radius, ao_low, n, 0.88f, {u_coord, 0.0f}, mat, mat == 9 ? 0.18f : 0.0f);
        r1[s] = m.push(p1 + radial * radius, ao_high, n, 0.88f, {u_coord, clampf(len * 1.35f, 0.2f, 6.5f)}, mat, mat == 9 ? 0.18f : 0.0f);
    }
    for (int s = 0; s < 6; ++s) {
        m.tri(r0[s], r1[s], r0[s + 1]);
        m.tri(r0[s + 1], r1[s], r1[s + 1]);
    }
    uint16_t c0 = m.push(p0, ao_low * 0.85f, fwd * -1.0f, 0.92f, {0.5f, 0.5f}, mat, 0.0f);
    uint16_t c1 = m.push(p1, ao_high * 0.85f, fwd, 0.92f, {0.5f, 0.5f}, mat, 0.0f);
    for (int s = 0; s < 6; ++s) {
        m.tri(c0, r0[s], r0[s + 1]);
        m.tri(c1, r1[s + 1], r1[s]);
    }
}
} // namespace

void MeshArchetypeStore::upload_inst_data(const StaticInstancedMesh& mesh, const float* float4_data, uint32_t count) {
    upload_inst_vbo(mesh.inst_vbo, float4_data, count);
}
void MeshArchetypeStore::upload_inst_vbo(GLuint inst_vbo, const float* float4_data, uint32_t count) {
    if (!count || !inst_vbo) return;
    glBindBuffer(GL_ARRAY_BUFFER, inst_vbo);
    glBufferSubData(GL_ARRAY_BUFFER, 0, count * 4u * sizeof(float), float4_data);
    glBindBuffer(GL_ARRAY_BUFFER, 0);
}

void MeshArchetypeStore::init_gl(AAssetManager* asset_mgr) {
    // 1. 20 Concentric Square Clipmap Terrain Quadrant Sectors (seamlessly out to 360m radius!)
    struct LvSpec { float step; int r_in; int r_out; };
    constexpr LvSpec kLevels[5] = {{1.0f, 0, 16}, {2.0f, 16, 48}, {4.0f, 48, 112}, {8.0f, 112, 224}, {16.0f, 224, 384}};
    constexpr int kQuads[4][2] = {{-1, -1}, {1, -1}, {-1, 1}, {1, 1}};
    RawBuilder terrain; // All 20 quadrants fit in a 16-bit index buffer.
    for (int l = 0; l < 5; ++l) {
        int half_c = static_cast<int>(kLevels[l].r_out / kLevels[l].step);
        int inner_c = static_cast<int>(kLevels[l].r_in / kLevels[l].step);
        int N = half_c + 1;
        for (int q = 0; q < 4; ++q) {
            auto& m = terrain;
            const size_t first = m.indices.size();
            std::vector<uint16_t> grid(static_cast<size_t>(N * N));
            int sx = kQuads[q][0], sz = kQuads[q][1];
            for (int j = 0; j < N; ++j) {
                for (int i = 0; i < N; ++i) {
                    float lx = static_cast<float>(i) * kLevels[l].step * static_cast<float>(sx);
                    float lz = static_cast<float>(j) * kLevels[l].step * static_cast<float>(sz);
                    uint8_t is_rim = (l < 4 && ((i == half_c && (j & 1)) || (j == half_c && (i & 1)))) ? 1 : 0;
                    grid[j * N + i] = m.push({lx, 0.0f, lz}, 0.92f, {0, 1, 0}, clampf(kLevels[l].step / 16.0f, 0.0f, 1.0f), {0, 0}, 3, 0.8f, is_rim);
                }
            }
            for (int j = 0; j < half_c; ++j) {
                for (int i = 0; i < half_c; ++i) {
                    if (i < inner_c && j < inner_c) continue;
                    uint16_t a = grid[j * N + i], b = grid[j * N + i + 1];
                    uint16_t c = grid[(j + 1) * N + i], d = grid[(j + 1) * N + i + 1];
                    if (sx * sz > 0) { m.tri(a, c, b); m.tri(b, c, d); }
                    else { m.tri(a, b, c); m.tri(b, d, c); }
                }
            }
            TerrainSectorMesh ts{};
            ts.level = l; ts.sx = sx; ts.sz = sz; ts.max_r = static_cast<float>(kLevels[l].r_out);
            ts.index_count = static_cast<GLsizei>(m.indices.size() - first);
            ts.tris = ts.index_count / 3;
            terrain_sectors.push_back(ts);
        }
    }

    upload_batch(terrain_batch, terrain);

    // 2. Hero SDF Cylinder Trunk (17.5-78m smooth billboard with packed radius*12 so snorm8 keeps top taper!) + Real 3D Tapered Fluted Trunk
    {
        RawBuilder m;
        for (int s = 0; s <= 4; ++s) {
            float f = static_cast<float>(s) / 4.0f, y = -0.15f + f * 1.09f;
            float rad = 0.18f * (1.0f - 0.72f * f + (s == 0 ? 0.50f : 0.0f)); // Stored *12 in snorm8 -> smooth 6..23 step taper!
            float ao = (s == 0) ? 0.20f : (0.58f + f * 0.40f);
            m.push({0, y, 0}, ao, {0, 1, 0}, rad, {0.0f, f * 6.5f}, 13, 0.15f);
            m.push({0, y, 0}, ao, {0, 1, 0}, -rad, {1.0f, f * 6.5f}, 13, 0.15f);
        }
        for (int s = 0; s < 4; ++s) { uint16_t i0 = s * 2; m.tri(i0, i0 + 1, i0 + 2); m.tri(i0 + 1, i0 + 3, i0 + 2); }
        trunk_sdf = upload_inst_mesh(m, 2048);
    }
    {
        RawBuilder m;
        // 6-sided tapered bark trunk + flared root collar (-0.22..0.95) + 5 crown limbs + 6 lower dry deadwood snag twigs!
        constexpr float kRingY[5] = {-0.22f, 0.05f, 0.38f, 0.68f, 0.95f};
        constexpr float kRingR[5] = {0.044f, 0.020f, 0.015f, 0.011f, 0.007f};
        for (int r = 0; r < 5; ++r) {
            float ao = (r == 0) ? 0.20f : (0.58f + kRingY[r] * 0.38f);
            for (int s = 0; s <= 6; ++s) {
                float a = (static_cast<float>(s) / 6.0f) * 6.2831853f;
                float flute = (r == 0) ? (1.0f + 0.42f * std::cos(a * 3.0f)) : 1.0f;
                float rad = kRingR[r] * flute;
                Vec3 n{std::cos(a), r == 0 ? 0.25f : 0.12f, std::sin(a)};
                m.push({std::cos(a) * rad, kRingY[r], std::sin(a) * rad}, ao, normalize3(n), 0.84f,
                       {static_cast<float>(s) / 6.0f * 2.0f, kRingY[r] * 6.0f}, 17, 0.12f);
            }
        }
        for (int r = 0; r < 4; ++r) {
            for (int s = 0; s < 6; ++s) {
                uint16_t a = r * 7 + s, b = a + 1, c = a + 7, d = c + 1;
                m.tri(a, c, b); m.tri(b, c, d);
            }
        }
        // 5 tucked crown limbs (hidden neatly inside conifer cones) + 6 slender delicate lower dry snag twigs!
        for (int br = 0; br < 11; ++br) {
            bool is_snag = (br >= 5);
            int k = is_snag ? (br - 5) : br;
            float bf = is_snag ? (0.16f + k * 0.038f) : (0.52f + k * 0.075f);
            float ang = br * 2.3999632f + (is_snag ? 0.9f : 0.0f);
            float ca = std::cos(ang), sa = std::sin(ang);
            float len = is_snag ? (0.022f + (k & 1) * 0.012f) : 0.056f;
            float tip_dy = is_snag ? -0.014f : 0.016f;
            float w0 = is_snag ? 0.0009f : 0.0022f;
            float h0 = is_snag ? 0.0012f : 0.0028f;
            Vec3 p0{0.0f, bf, 0.0f}, p1{ca * len, bf + tip_dy, sa * len};
            Vec3 side{-sa, 0.0f, ca}, up{0.0f, 1.0f, 0.0f};
            uint16_t bi = static_cast<uint16_t>(m.verts.size());
            m.push(p0 - side * w0, is_snag ? 0.58f : 0.35f, up, 0.88f, {0.0f, 0.0f}, 17, 0.05f);
            m.push(p0 + side * w0, is_snag ? 0.58f : 0.35f, up, 0.88f, {0.5f, 0.0f}, 17, 0.05f);
            m.push(p0 + up * h0,   is_snag ? 0.68f : 0.45f, {ca, 0.6f, sa}, 0.88f, {0.25f, 0.0f}, 17, 0.05f);
            m.push(p1 - side * 0.0004f, 0.78f, up, 0.88f, {0.0f, 1.0f}, 17, 0.05f);
            m.push(p1 + side * 0.0004f, 0.78f, up, 0.88f, {0.5f, 1.0f}, 17, 0.05f);
            m.push(p1 + up * 0.0006f,   0.84f, {ca, 0.6f, sa}, 0.88f, {0.25f, 1.0f}, 17, 0.05f);
            m.tri(bi, bi+3, bi+1); m.tri(bi+1, bi+3, bi+4);
            m.tri(bi+1, bi+4, bi+2); m.tri(bi+2, bi+4, bi+5);
            m.tri(bi+2, bi+5, bi);   m.tri(bi, bi+5, bi+3);
        }
        lod0_trunk_3d = upload_inst_mesh(m, 512);
    }

    // One tapered limb per pair of sprays. Open roots sit inside the trunk.
    {
        RawBuilder core, m, mid, distant, caster;
        uint16_t sp_tip = core.push({0.0f, 1.03f, 0.0f}, 0.96f, {0.0f, 1.0f, 0.0f}, 0.86f, {0.0f, 0.0f}, 2, 0.88f);
        uint16_t sp_ring[5];
        for (int s = 0; s < 5; ++s) {
            float a = (static_cast<float>(s) / 5.0f) * 6.2831853f;
            float rx = std::cos(a) * 0.009f, rz = std::sin(a) * 0.009f;
            sp_ring[s] = core.push({rx, 0.91f, rz}, 0.42f,
                                normalize3({std::cos(a), 0.72f, std::sin(a)}), 0.88f, {rx * 22.0f, rz * 22.0f}, 2, 0.40f);
        }
        for (int s = 0; s < 5; ++s) core.tri(sp_tip, sp_ring[(s + 1) % 5], sp_ring[s]);
        for (int b = 0; b < 26; ++b) {
            float bf = static_cast<float>(b) / 25.0f;
            float wy = 0.31f + bf * 0.64f;
            float ang = b * 2.3999632f + 0.35f;
            float cone_r = 0.118f * std::pow(1.0f - 0.82f * bf, 0.86f) + 0.014f;
            float card_w = 0.041f - 0.016f * bf;
            float card_l = cone_r * (1.08f + 0.20f * hash2u(b, 43)) + 0.006f;
            float drop = (0.061f + 0.023f * hash2u(b, 81)) * (1.0f - 0.55f * bf);
            Vec3 axis{std::cos(ang), 0, std::sin(ang)};
            Vec3 side{-axis.z, 0, axis.x};
            Vec3 base{0, wy, 0};
            float w = 0.0026f - 0.0016f * bf;
            uint16_t i = static_cast<uint16_t>(core.verts.size());
            core.push(base - side * w, 0.22f, side * -1.0f, 0.9f, {0,0}, 2, 0.04f);
            core.push(base + side * w, 0.22f, side, 0.9f, {1,0}, 2, 0.04f);
            core.push(base + Vec3{0, w * 2, 0}, 0.38f, {0,1,0}, 0.9f, {0.5f,0}, 2, 0.28f);
            core.push(base + (axis * card_l - Vec3{0,drop,0}) * 0.64f,
                      0.58f, axis, 0.9f, {0.5f,1}, 2, 0.18f);
            core.tri(i, i+2, i+3);
            core.tri(i+2, i+1, i+3);
            core.tri(i+1, i, i+3);
            Vec3 n = normalize3({std::cos(ang) * 0.72f, 0.69f, std::sin(ang) * 0.72f});
            for (int card = 0; card < 2; ++card) {
                float fold = card == 0 ? -1.0f : 1.0f;
                // A shorter lateral spray fills the root without duplicating the outer tip.
                float scale = card == 0 ? 1.0f : 0.70f + 0.14f * hash2u(b, 87);
                Vec3 right = (side + Vec3{0, fold * 0.66f, 0}) * (card_w * scale);
                Vec3 up = (axis + side * (card == 0 ? 0.0f : 0.39f)) * (card_l * scale)
                        - Vec3{0, drop * scale + fold * 0.006f, 0};
                // Both reduced crowns inherit the exact branch axis, tilt and atlas.
                auto spray = [&](RawBuilder& dst, uint8_t mat, Vec3 width) {
                    uint16_t k = static_cast<uint16_t>(dst.verts.size());
                    dst.push(base - width * 0.86f, 0.38f, n, 0.86f, {0.05f,0.97f}, mat, 0.16f);
                    dst.push(base + up - width * 0.60f, 0.94f, n, 0.82f, {0.12f,0.05f}, mat, 0.78f);
                    dst.push(base + up + width * 0.60f, 0.94f, n, 0.82f, {0.88f,0.05f}, mat, 0.78f);
                    dst.push(base + width * 0.86f, 0.38f, n, 0.86f, {0.95f,0.97f}, mat, 0.16f);
                    dst.tri(k,k+1,k+2);
                    dst.tri(k,k+2,k+3);
                };
                // A tapered primary spray and shorter side needle cluster. Leave light
                // gaps between sprays without sampling alpha in the depth pass.
                uint16_t k0 = static_cast<uint16_t>(caster.verts.size());
                Vec3 shoulder = base + up * 0.42f;
                Vec3 span = right * (0.51f + 0.18f * hash2u(b, 63));
                auto point = [&](Vec3 pos) { caster.push(pos, 1, n, 0.86f, {0,0}, 2, 0); };
                point(shoulder - span);
                point(shoulder + span);
                point(base + up * (0.87f + 0.12f * hash2u(b, 64)));
                caster.tri(k0,k0+1,k0+2);
                if (card == 0) {
                    point(base);
                    caster.tri(k0,k0+3,k0+1);
                }
                spray(mid, 2, right);
                // 16 main sprays distributed from the lowest branch to the tip.
                if (card == 0 && (b % 5 == 0 || b % 5 == 2 || b % 5 == 3))
                    spray(distant, 8, right * 1.28f);
                uint16_t s0 = static_cast<uint16_t>(m.verts.size());
                float ao_base = 0.16f + bf * 0.20f;
                float ao_tip  = 0.78f + bf * 0.22f;
                m.push(base, ao_base, n, 0.86f, {0.50f, 0.96f}, 16, 0.22f);
                m.push(base - right * 0.90f + up * 0.32f, ao_base + 0.20f, n, 0.85f, {0.06f, 0.66f}, 16, 0.46f);
                m.push(base - right * 0.78f + up * 0.76f, ao_tip  * 0.90f, n, 0.85f, {0.14f, 0.22f}, 16, 0.78f);
                m.push(base + up * 1.0f, ao_tip, n, 0.82f, {0.50f, 0.04f}, 16, 0.94f);
                m.push(base + right * 0.78f + up * 0.76f, ao_tip  * 0.90f, n, 0.85f, {0.86f, 0.22f}, 16, 0.78f);
                m.push(base + right * 0.90f + up * 0.32f, ao_base + 0.20f, n, 0.85f, {0.94f, 0.66f}, 16, 0.46f);
                m.tri(s0, s0+1, s0+2); m.tri(s0, s0+2, s0+3); m.tri(s0, s0+3, s0+4); m.tri(s0, s0+4, s0+5);
            }
        }
        // The trunk uses height scaling (material 17), the sprays use crown radius.
        const uint16_t stem = static_cast<uint16_t>(caster.verts.size());
        for (int j=0; j<4; ++j) {
            const float a = j * 1.57079633f;
            Vec3 dir{std::cos(a),0,std::sin(a)};
            caster.push(dir*0.021f + Vec3{0,-0.03f,0}, 1, dir, 0.84f, {0,0}, 17, 0);
            caster.push(dir*0.007f + Vec3{0,0.97f,0}, 1, dir, 0.84f, {0,0}, 17, 0);
        }
        for (int j=0; j<4; ++j) {
            uint16_t a = stem+2*j, b = stem+2*((j+1)%4);
            caster.tri(a,b,a+1);
            caster.tri(a+1,b,b+1);
        }
        shadow_tree = upload_inst_mesh(caster, 64);
        lod0_core = upload_inst_mesh(core, 1024);
        lod0_twig_card = upload_inst_mesh(m, 512);
        // Four trunk faces plus 32 branch triangles match the culler reservation.
        {
            uint16_t b = static_cast<uint16_t>(distant.verts.size());
            distant.push({0.0f, 1.0f, 0.0f}, 0.28f, {0.0f, 0.4f, 0.0f}, 0.92f, {0.5f, 0.1f}, 8, 0.05f);
            for (int s = 0; s < 4; ++s) {
                float a = (static_cast<float>(s) / 4.0f) * 6.283185f + 0.25f;
                distant.push({std::cos(a) * 0.008f, -0.03f, std::sin(a) * 0.008f}, 0.18f, {std::cos(a), 0.1f, std::sin(a)}, 0.94f, {0.5f, 0.9f}, 8, 0.02f);
            }
            for (int s = 0; s < 4; ++s) distant.tri(b, b + 1 + ((s + 1) & 3), b + 1 + s);
        }
        lod2_spire = upload_inst_mesh(distant, 2048);
        lod1_crown = upload_inst_mesh(mid, 2048);
    }



    // 6. 48-Tri Organic Sculpted Voronoi Granite Boulder (subdivided dome + buried snow-collar skirt!)
    {
        RawBuilder m;
        Vec4 planes[6];
        for (int k = 0; k < 6; ++k) {
            float pa = hash2u(k, 19) * 6.283185f, py = hash2u(k, 7) * 0.85f - 0.15f;
            planes[k] = {std::cos(pa), py, std::sin(pa), 0.72f + hash2u(3, k * 11) * 0.22f};
        }
        auto shape_rv = [&](float dx, float dy, float dz) -> Vec3 {
            float x = dx, y = (dy > 0.0f ? dy * 0.68f : dy * 0.76f), z = dz;
            float n = (fbm2(dx * 2.1f + 3.1f, dz * 2.1f - 1.7f, 2) - 0.5f) * 0.18f;
            x *= (1.0f + n); z *= (1.0f + n);
            for (const auto& p : planes) {
                float d = x * p.x + y * p.y + z * p.z;
                if (d > p.w) { x -= (d - p.w) * p.x; y -= (d - p.w) * p.y; z -= (d - p.w) * p.z; }
            }
            return {x, y + 0.20f, z};
        };
        auto emit_rock_tri = [&](Vec3 a, Vec3 b, Vec3 c) {
            Vec3 fn = normalize3({(b.y-a.y)*(c.z-a.z) - (b.z-a.z)*(c.y-a.y),
                                  (b.z-a.z)*(c.x-a.x) - (b.x-a.x)*(c.z-a.z),
                                  (b.x-a.x)*(c.y-a.y) - (b.y-a.y)*(c.x-a.x)});
            Vec3 t_ax = std::abs(fn.y) > 0.65f ? Vec3{1.0f, 0.0f, 0.0f} : normalize3({-fn.z, 0.0f, fn.x});
            Vec3 b_ax{fn.y*t_ax.z - fn.z*t_ax.y, fn.z*t_ax.x - fn.x*t_ax.z, fn.x*t_ax.y - fn.y*t_ax.x};
            auto p3 = [&](Vec3 p) -> uint16_t {
                Vec3 n = normalize3({(p.x * 0.72f + fn.x * 0.28f), (p.y - 0.30f) * 0.72f + fn.y * 0.28f, (p.z * 0.72f + fn.z * 0.28f)});
                float u = (p.x * t_ax.x + p.y * t_ax.y + p.z * t_ax.z) * 1.15f + 0.5f;
                float v = (p.x * b_ax.x + p.y * b_ax.y + p.z * b_ax.z) * 1.15f + 0.5f;
                float ao = p.y < 0.20f ? 0.22f : (0.50f + 0.50f * std::max(0.0f, n.y));
                return m.push(p, ao, n, 0.84f, {u, v}, 1, clampf((p.y - 0.27f) * 3.1f + 0.18f * n.y, 0.0f, 1.0f));
            };
            uint16_t i0 = p3(a), i1 = p3(b), i2 = p3(c);
            m.tri(i0, i1, i2);
        };
        Vec3 vT = shape_rv(0.08f, 1.0f, -0.05f), vB = shape_rv(0.0f, -0.82f, 0.0f);
        Vec3 mid[6], eq[12], sk[6];
        for (int s = 0; s < 6; ++s) {
            float a = (static_cast<float>(s) / 6.0f) * 6.283185f;
            mid[s] = shape_rv(std::cos(a) * 0.58f, 0.62f + (s & 1) * 0.08f, std::sin(a) * 0.58f);
            sk[s]  = shape_rv(std::cos(a + 0.15f) * 0.92f, -0.49f, std::sin(a + 0.15f) * 0.92f);
        }
        for (int s = 0; s < 12; ++s) {
            float a = (static_cast<float>(s) / 12.0f) * 6.283185f;
            float r_bulge = 0.94f + 0.14f * std::cos(a * 3.0f);
            eq[s] = shape_rv(std::cos(a) * r_bulge, 0.14f + (s & 1) * 0.10f, std::sin(a) * r_bulge);
        }
        for (int s = 0; s < 6; ++s) {
            int s1 = (s + 1) % 6, e0 = s * 2, e1 = (s * 2 + 1) % 12, e2 = (s * 2 + 2) % 12;
            emit_rock_tri(vT, mid[s1], mid[s]);
            emit_rock_tri(mid[s], eq[e1], eq[e0]);
            emit_rock_tri(mid[s], mid[s1], eq[e1]);
            emit_rock_tri(mid[s1], eq[e2], eq[e1]);
            emit_rock_tri(eq[e0], eq[e1], sk[s]);
            emit_rock_tri(eq[e1], sk[s1], sk[s]);
            emit_rock_tri(eq[e1], eq[e2], sk[s1]);
            emit_rock_tri(vB, sk[s], sk[s1]);
        }
        rock_voronoi = upload_inst_mesh(m, 1024);
    }

    // 7. Bushcraft Timber Camp: 9-Stone Hearth, Crossed Round Logs, Ash Ember Mound, Tripod + Hanging Kettle, Plank Bench & Woodpile
    {
        RawBuilder m;
        auto add_bevel = [&](Vec3 c, Vec3 h, float yaw, uint8_t mat, float ao_enclosure) {
            add_bevel_box(m, c, h, yaw, mat, ao_enclosure);
        };
        // Organic 9-stone hearth ring (smooth rounded river cobbles — zero boxy bricks!)
        for (int s = 0; s < 9; ++s) {
            float sa = static_cast<float>(s) / 9.0f * 6.283185f + hash2u(s, 3) * 0.22f;
            float rad = 0.44f + (hash2u(s, 11) - 0.5f) * 0.08f;
            float rx = 0.115f + hash2u(s, 19) * 0.045f;
            float ry = 0.072f + hash2u(s, 29) * 0.032f;
            float rz = 0.105f + hash2u(s, 41) * 0.042f;
            add_smooth_ell(m, {std::cos(sa) * rad, 0.035f + ry * 0.40f, std::sin(sa) * rad},
                           {rx, ry, rz}, sa + 0.35f, 6, 3, 1, 0.78f, 0.40f, 0.84f);
        }
        // Domed glowing ember/charcoal bed recessed inside stones (no fake box flame!)
        uint16_t eb_c = m.push({0.0f, 0.085f, 0.0f}, 1.0f, {0.0f, 1.0f, 0.0f}, 0.90f, {0.5f, 0.5f}, 14, 1.0f);
        uint16_t eb_r[8];
        for (int i = 0; i < 8; ++i) {
            float a = static_cast<float>(i) / 8.0f * 6.283185f;
            float rr = 0.23f + hash2u(i, 61) * 0.05f;
            eb_r[i] = m.push({std::cos(a) * rr, 0.025f, std::sin(a) * rr}, 0.85f, {std::cos(a) * 0.4f, 0.9f, std::sin(a) * 0.4f},
                             0.92f, {0.5f + std::cos(a) * 0.4f, 0.5f + std::sin(a) * 0.4f}, 14, 0.8f);
        }
        for (int i = 0; i < 8; ++i) m.tri(eb_c, eb_r[(i + 1) % 8], eb_r[i]);

        // 4 crisscrossed round split firewood logs angled into hearth pyramid
        add_round_log(m, {-0.38f, 0.05f, -0.14f}, { 0.24f, 0.19f,  0.10f}, 0.058f, 0, 0.42f, 0.72f);
        add_round_log(m, { 0.36f, 0.05f, -0.18f}, {-0.22f, 0.20f,  0.14f}, 0.055f, 0, 0.42f, 0.72f);
        add_round_log(m, {-0.12f, 0.05f,  0.38f}, { 0.14f, 0.22f, -0.20f}, 0.052f, 0, 0.45f, 0.74f);
        add_round_log(m, { 0.16f, 0.06f,  0.34f}, {-0.16f, 0.16f, -0.24f}, 0.048f, 0, 0.42f, 0.70f);

        // 3 slender smooth-normal tapered lashed timber tripod stakes + hanging cast-iron kettle
        Vec3 apex{0.0f, 1.32f, 0.0f};
        for (int p = 0; p < 3; ++p) {
            float pa = static_cast<float>(p) * 2.0943951f + 0.42f;
            add_smooth_cyl(m, {std::cos(pa) * 0.76f, -0.04f, std::sin(pa) * 0.76f}, apex,
                           0.032f, 0.019f, 6, 9, 0.84f, 0.78f, 0.52f, 0.88f, false, true);
        }
        add_smooth_cyl(m, {0.0f, 1.28f, 0.0f}, {0.0f, 0.66f, 0.0f}, 0.011f, 0.011f, 6, 11, 0.36f, 0.36f, 0.86f, 0.92f, false, false);
        add_round_log(m, {0.0f, 0.44f, 0.0f}, {0.0f, 0.65f, 0.0f}, 0.145f, 11, 0.52f, 0.85f); // Cast-iron cooking pot
        add_round_log(m, {0.0f, 0.65f, 0.0f}, {0.0f, 0.68f, 0.0f}, 0.158f, 11, 0.82f, 0.94f); // Pot lid rim

        // Split-plank weathered timber bench on 2 round log pedestals (never a single rectangular block!)
        add_round_log(m, {-1.68f, 0.13f, -0.18f}, {-1.54f, 0.13f, -0.70f}, 0.095f, 9, 0.36f, 0.78f);
        add_round_log(m, {-0.82f, 0.13f, -0.48f}, {-0.68f, 0.13f, -1.00f}, 0.095f, 9, 0.36f, 0.78f);
        add_beam(m, {-1.76f, 0.28f, -0.32f}, {-0.62f, 0.28f, -0.74f}, 0.095f, 0.036f, 9, 0.90f);
        add_beam(m, {-1.69f, 0.28f, -0.54f}, {-0.55f, 0.28f, -0.96f}, 0.095f, 0.036f, 9, 0.90f);

        // Neatly stacked 3-log firewood pile beside the bench
        add_round_log(m, {-1.38f, 0.06f, 0.76f}, {-0.96f, 0.06f, 0.92f}, 0.068f, 0, 0.48f, 0.78f);
        add_round_log(m, {-1.42f, 0.06f, 0.90f}, {-1.00f, 0.06f, 1.06f}, 0.066f, 0, 0.48f, 0.78f);
        add_round_log(m, {-1.40f, 0.17f, 0.83f}, {-0.98f, 0.17f, 0.99f}, 0.064f, 0, 0.65f, 0.92f);

        // Smooth tapered timber lantern post + curved iron bracket + cylindrical glowing lantern
        add_smooth_cyl(m, {-0.68f, -0.02f, 0.56f}, {-0.68f, 1.94f, 0.56f}, 0.088f, 0.068f, 8, 9, 0.82f, 0.76f, 0.50f, 0.92f, false, true);
        add_smooth_cyl(m, {-0.68f, 1.38f, 0.56f}, {-0.40f, 1.82f, 0.52f}, 0.032f, 0.026f, 6, 9, 0.80f, 0.76f, 0.82f, 0.90f, false, false);
        add_smooth_cyl(m, {-0.72f, 1.84f, 0.55f}, {-0.26f, 1.84f, 0.49f}, 0.028f, 0.024f, 6, 11, 0.30f, 0.30f, 0.92f, 0.96f, true, true);
        add_smooth_cyl(m, {-0.32f, 1.70f, 0.50f}, {-0.32f, 1.77f, 0.50f}, 0.125f, 0.045f, 8, 11, 0.28f, 0.26f, 0.88f, 0.98f, true, true);
        add_smooth_cyl(m, {-0.32f, 1.46f, 0.50f}, {-0.32f, 1.70f, 0.50f}, 0.068f, 0.072f, 8, 14, 0.35f, 0.35f, 1.0f, 1.0f, false, false, 0.36f);
        add_smooth_cyl(m, {-0.32f, 1.41f, 0.50f}, {-0.32f, 1.46f, 0.50f}, 0.095f, 0.105f, 8, 11, 0.32f, 0.32f, 0.82f, 0.90f, true, true);
        camp_bevel = upload_inst_mesh(m, 256);
    }

    // 7b. Tall Walkable Wooden Fire Lookout Watchtower (Stone Piers + X-Braced Framing + 5 Flights + Panorama Deck + Hipped Roof!)
    {
        RawBuilder m;
        m.vertical_scale = HeightClipmap::TOWER_Y_SCALE / HeightClipmap::LANDMARK_SCALE;
        m.model_scale = HeightClipmap::LANDMARK_SCALE;
        constexpr float kCorners[4][2] = {{-2.05f, -2.05f}, {2.05f, -2.05f}, {2.05f, 2.05f}, {-2.05f, 2.05f}};
        for (const auto& cp : kCorners) {
            // Tapered stone pier + smooth 8-sided tapered heavy corner post & upper cabin post
            add_smooth_cyl(m, {cp[0], -0.70f, cp[1]}, {cp[0],  0.40f, cp[1]}, 0.44f, 0.34f, 8, 1, 0.62f, 0.86f, 0.46f, 0.84f, false, true);
            add_smooth_cyl(m, {cp[0],  0.30f, cp[1]}, {cp[0], 13.26f, cp[1]}, 0.185f, 0.155f, 8, 9, 0.82f, 0.78f, 0.70f, 0.92f, false, true);
            add_smooth_cyl(m, {cp[0], 13.20f, cp[1]}, {cp[0], 16.20f, cp[1]}, 0.150f, 0.130f, 8, 9, 0.80f, 0.76f, 0.86f, 0.94f, false, true);
        }
        // Horizontal tier girts & exterior X-braces across 4 structural tiers + continuous bottom & landing guardrails!
        for (int tier = 0; tier < 4; ++tier) {
            float y0 = (tier == 0) ? 0.38f : (0.38f + tier * 3.18f);
            float y1 = (tier == 3) ? 13.10f : (0.38f + (tier + 1) * 3.18f);
            for (int side = 0; side < 4; ++side) {
                int s1 = (side + 1) % 4;
                Vec3 a0{kCorners[side][0], y0, kCorners[side][1]}, b0{kCorners[s1][0], y0, kCorners[s1][1]};
                Vec3 a1{kCorners[side][0], y1, kCorners[side][1]}, b1{kCorners[s1][0], y1, kCorners[s1][1]};
                add_beam(m, a1, b1, 0.09f, 0.11f, 9, 0.86f);
                if (tier == 0 && side == 2) {
                    add_beam(m, {2.05f, 1.04f, 2.05f}, {-0.05f, 1.04f, 2.05f}, 0.055f, 0.05f, 9, 0.90f);
                    add_beam(m, {2.05f, 0.56f, 2.05f}, {-0.05f, 0.56f, 2.05f}, 0.042f, 0.04f, 9, 0.88f);
                    add_bevel_box(m, {-0.05f, 0.52f, 2.05f}, {0.06f, 0.56f, 0.06f}, 0.0f, 9, 0.90f);
                    add_bevel_box(m, { 1.00f, 0.52f, 2.05f}, {0.05f, 0.56f, 0.05f}, 0.0f, 9, 0.90f);
                    continue;
                }
                if (tier == 0) {
                    add_beam(m, {a0.x, 1.04f, a0.z}, {b0.x, 1.04f, b0.z}, 0.055f, 0.05f, 9, 0.90f);
                    add_beam(m, {a0.x, 0.56f, a0.z}, {b0.x, 0.56f, b0.z}, 0.042f, 0.04f, 9, 0.88f);
                    for (int p = 1; p <= 2; ++p) {
                        float u = static_cast<float>(p) / 3.0f;
                        add_bevel_box(m, {a0.x + (b0.x - a0.x) * u, 0.52f, a0.z + (b0.z - a0.z) * u}, {0.045f, 0.56f, 0.045f}, 0.0f, 9, 0.88f);
                    }
                }
                add_beam(m, a0, b1, 0.06f, 0.06f, 9, 0.78f);
                add_beam(m, b0, a1, 0.06f, 0.06f, 9, 0.78f);
            }
        }
        // Ground entry threshold sill & 4 intermediate turn landings WITH full 3-side perimeter safety rails!
        add_bevel_box(m, {-0.70f, -0.02f, 1.85f}, {0.92f, 0.08f, 0.65f}, 0.0f, 9, 0.86f);
        auto add_landing_with_rails = [&](float ly, float cz, float dir_z) {
            add_bevel_box(m, {0.0f, ly - 0.06f, cz}, {1.94f, 0.065f, 0.48f}, 0.0f, 9, 0.86f);
            float ez = cz + dir_z * 0.44f;
            float mz = cz - dir_z * 0.44f;
            add_beam(m, {-1.92f, ly + 1.00f, ez}, { 1.92f, ly + 1.00f, ez}, 0.052f, 0.048f, 9, 0.92f);
            add_beam(m, {-1.92f, ly + 0.52f, ez}, { 1.92f, ly + 0.52f, ez}, 0.038f, 0.036f, 9, 0.88f);
            for (float sx : {-1.92f, 1.92f}) {
                add_beam(m, {sx, ly + 1.00f, ez}, {sx, ly + 1.00f, mz}, 0.052f, 0.048f, 9, 0.92f);
                add_beam(m, {sx, ly + 0.52f, ez}, {sx, ly + 0.52f, mz}, 0.038f, 0.036f, 9, 0.88f);
                add_bevel_box(m, {sx, ly + 0.50f, ez}, {0.05f, 0.52f, 0.05f}, 0.0f, 9, 0.90f);
            }
            for (float px : {-0.95f, 0.0f, 0.95f}) {
                add_bevel_box(m, {px, ly + 0.50f, ez}, {0.042f, 0.52f, 0.042f}, 0.0f, 9, 0.88f);
            }
        };
        add_landing_with_rails(2.65f, -1.62f, -1.0f);
        add_landing_with_rails(5.30f,  1.62f,  1.0f);
        add_landing_with_rails(7.95f, -1.62f, -1.0f);
        add_landing_with_rails(10.60f, 1.62f,  1.0f);
        // 5 walkable switchback stair flights (7 treads + dual stringers + rails)
        for (int k = 0; k < 5; ++k) {
            bool left_up = ((k & 1) == 0);
            float cx = left_up ? -0.85f : 0.85f;
            float z0 = left_up ? 1.15f : -1.15f, z1 = -z0;
            float y0 = static_cast<float>(k) * 2.65f, y1 = y0 + 2.65f;
            add_beam(m, {cx - 0.60f, y0 - 0.14f, z0}, {cx - 0.60f, y1 - 0.14f, z1}, 0.055f, 0.095f, 9, 0.84f);
            add_beam(m, {cx + 0.60f, y0 - 0.14f, z0}, {cx + 0.60f, y1 - 0.14f, z1}, 0.055f, 0.095f, 9, 0.84f);
            add_beam(m, {cx - 0.64f, y0 + 0.90f, z0}, {cx - 0.64f, y1 + 0.90f, z1}, 0.042f, 0.042f, 9, 0.90f);
            add_beam(m, {cx + 0.64f, y0 + 0.90f, z0}, {cx + 0.64f, y1 + 0.90f, z1}, 0.042f, 0.042f, 9, 0.90f);
            for (int s = 0; s < 7; ++s) {
                float tf = (static_cast<float>(s) + 0.5f) / 7.0f;
                add_bevel_box(m, {cx, y0 + tf * 2.65f - 0.045f, z0 + (z1 - z0) * tf}, {0.62f, 0.045f, 0.19f}, 0.0f, 9, 0.86f);
            }
        }
        // Top panoramic deck (3 interlocking slabs leaving Flight 4 stairwell hatch cleanly open!)
        add_bevel_box(m, { 0.00f, 13.17f, -1.80f}, {2.45f, 0.085f, 0.65f}, 0.0f, 9, 0.88f);
        add_bevel_box(m, { 1.15f, 13.17f,  0.65f}, {1.30f, 0.085f, 1.80f}, 0.0f, 9, 0.88f);
        add_bevel_box(m, {-2.00f, 13.17f,  0.65f}, {0.45f, 0.085f, 1.80f}, 0.0f, 9, 0.88f);
        add_bevel_box(m, {-0.85f, 13.17f,  1.80f}, {0.70f, 0.085f, 0.65f}, 0.0f, 9, 0.88f);
        // Perimeter safety balustrade + stairwell guardrails
        constexpr float kRailR = 2.34f;
        for (int s = 0; s < 4; ++s) {
            int s1 = (s + 1) % 4;
            float ax = (s == 0 || s == 3) ? -kRailR : kRailR, az = (s < 2) ? -kRailR : kRailR;
            float bx = (s1 == 0 || s1 == 3) ? -kRailR : kRailR, bz = (s1 < 2) ? -kRailR : kRailR;
            add_beam(m, {ax, 14.30f, az}, {bx, 14.30f, bz}, 0.055f, 0.048f, 9, 0.94f);
            add_beam(m, {ax, 13.78f, az}, {bx, 13.78f, bz}, 0.040f, 0.036f, 9, 0.90f);
            for (int p = 1; p <= 2; ++p) {
                float u = static_cast<float>(p) / 3.0f;
                add_bevel_box(m, {ax + (bx - ax) * u, 13.78f, az + (bz - az) * u}, {0.045f, 0.54f, 0.045f}, 0.0f, 9, 0.90f);
            }
        }
        add_beam(m, {-0.15f, 14.22f, -1.15f}, {-0.15f, 14.22f, 1.15f}, 0.042f, 0.042f, 9, 0.90f);
        add_beam(m, {-1.55f, 14.22f, -1.15f}, {-1.55f, 14.22f, 1.15f}, 0.042f, 0.042f, 9, 0.90f);
        add_beam(m, {-1.55f, 14.22f,  1.15f}, {-0.15f, 14.22f, 1.15f}, 0.042f, 0.042f, 9, 0.90f);
        // Cabin hipped overhanging timber roof (eaves +-2.92m at y=16.16 -> peak cap y=17.84m) + iron finial + corner lookout lantern
        constexpr float kEave = 2.92f, kY0 = 16.16f, kY1 = 17.84f;
        for (int s = 0; s < 4; ++s) {
            float a = static_cast<float>(s) * 1.5707963f;
            float ca = std::cos(a), sa = std::sin(a);
            Vec3 eL{-kEave, kY0, kEave}, eR{kEave, kY0, kEave}, pR{0.20f, kY1, 0.20f}, pL{-0.20f, kY1, 0.20f};
            auto rrot = [&](Vec3 p) -> Vec3 { return {p.x * ca - p.z * sa, p.y, p.x * sa + p.z * ca}; };
            Vec3 nTop = rrot(normalize3({0.0f, 0.80f, 0.60f}));
            Vec3 nBot = rrot(normalize3({0.0f, -0.82f, -0.58f}));
            uint16_t t0 = m.push(rrot(eL), 0.92f, nTop, 0.78f, {0.0f, 0.0f}, 9, 0.85f);
            uint16_t t1 = m.push(rrot(eR), 0.92f, nTop, 0.78f, {3.0f, 0.0f}, 9, 0.85f);
            uint16_t t2 = m.push(rrot(pR), 0.98f, nTop, 0.78f, {1.6f, 2.2f}, 9, 0.95f);
            uint16_t t3 = m.push(rrot(pL), 0.98f, nTop, 0.78f, {1.4f, 2.2f}, 9, 0.95f);
            m.tri(t0, t1, t2); m.tri(t0, t2, t3);
            uint16_t b0 = m.push(rrot(eL + Vec3{0,-0.12f,0}), 0.42f, nBot, 0.80f, {0.0f, 0.0f}, 9, 0.0f);
            uint16_t b1 = m.push(rrot(eR + Vec3{0,-0.12f,0}), 0.42f, nBot, 0.80f, {3.0f, 0.0f}, 9, 0.0f);
            uint16_t b2 = m.push(rrot(pR + Vec3{0,-0.12f,0}), 0.36f, nBot, 0.80f, {1.6f, 2.2f}, 9, 0.0f);
            uint16_t b3 = m.push(rrot(pL + Vec3{0,-0.12f,0}), 0.36f, nBot, 0.80f, {1.4f, 2.2f}, 9, 0.0f);
            m.tri(b0, b2, b1); m.tri(b0, b3, b2);
        }
        add_bevel_box(m, {0.0f, 17.94f, 0.0f}, {0.26f, 0.14f, 0.26f}, 0.0f, 11, 1.0f);
        add_bevel_box(m, {0.0f, 18.20f, 0.0f}, {0.05f, 0.28f, 0.05f}, 0.0f, 11, 1.0f);
        // Hanging iron lookout lantern tucked cleanly under NE corner eave (unobstructed panorama view!)
        add_bevel_box(m, {1.62f, 15.96f, -1.84f}, {0.025f, 0.18f, 0.025f}, 0.0f, 11, 1.0f);
        add_bevel_box(m, {1.62f, 15.77f, -1.84f}, {0.10f,  0.03f, 0.10f},  0.0f, 11, 1.0f);
        add_bevel_box(m, {1.62f, 15.63f, -1.84f}, {0.065f, 0.095f,0.065f}, 0.0f, 14, 1.0f);
        add_bevel_box(m, {1.62f, 15.51f, -1.84f}, {0.09f,  0.025f,0.09f},  0.0f, 11, 1.0f);
        watchtower_mesh = upload_inst_mesh(m, 4);
    }

    // 7b-2. Cozy Survival Cabin (6x5m timber lodge, 4 window bays, wood stove, drying rack, rug & stone chimney!)
    {
        RawBuilder m;
        m.model_scale = HeightClipmap::LANDMARK_SCALE;
        // Stone foundation piers & hearth pad
        add_bevel_box(m, {0.0f, -0.05f, 0.0f}, {3.05f, 0.36f, 2.55f}, 0.0f, 1, 0.85f);
        add_bevel_box(m, {-0.10f, -0.08f, -2.75f}, {1.25f, 0.24f, 0.42f}, 0.0f, 1, 0.85f); // Front entry step
        // Cozy timber floor deck (y=0.34m) + Covered Front Porch Deck & Steps!
        add_bevel_box(m, {0.0f, 0.30f, 0.0f}, {2.96f, 0.06f, 2.46f}, 0.0f, 9, 0.90f);
        add_bevel_box(m, {0.0f, 0.27f, -2.92f}, {2.96f, 0.06f, 0.60f}, 0.0f, 9, 0.86f);
        for (int st = 0; st < 3; ++st) {
            float sf = static_cast<float>(st);
            add_bevel_box(m, {-0.10f, 0.20f - sf * 0.095f, -3.54f - sf * 0.24f}, {0.92f, 0.05f, 0.14f}, 0.0f, 9, 0.82f);
        }
        // Covered Front Porch Posts, Railings, Spindles & Hanging Doorway Lantern
        for (float px : {-2.85f, -1.05f, 0.85f, 2.85f}) {
            add_bevel_box(m, {px, 1.35f, -3.42f}, {0.085f, 1.05f, 0.085f}, 0.0f, 9, 0.85f);
        }
        add_bevel_box(m, {0.0f, 2.33f, -3.42f}, {2.98f, 0.10f, 0.12f}, 0.0f, 9, 0.86f);
        add_beam(m, {-2.85f, 1.06f, -3.42f}, {-1.05f, 1.06f, -3.42f}, 0.048f, 0.045f, 9, 0.90f);
        add_beam(m, { 0.85f, 1.06f, -3.42f}, { 2.85f, 1.06f, -3.42f}, 0.048f, 0.045f, 9, 0.90f);
        for (float sx : {-2.40f, -1.95f, -1.50f, 1.35f, 1.85f, 2.35f}) {
            add_bevel_box(m, {sx, 0.68f, -3.42f}, {0.032f, 0.36f, 0.032f}, 0.0f, 9, 0.86f);
        }
        add_bevel_box(m, {0.92f, 1.72f, -2.52f}, {0.07f, 0.11f, 0.07f}, 0.0f, 14, 1.0f);
        add_bevel_box(m, {0.92f, 1.86f, -2.44f}, {0.09f, 0.025f, 0.12f}, 0.0f, 11, 1.0f);
        auto add_log_wall = [&](Vec3 c, Vec3 h) {
            add_bevel_box(m, c, h, 0.0f, 9, 0.84f, -1, true);
        };
        // 4 sturdy corner log posts + Protruding Interlocking Round-Log Corner Notches!
        for (float sx : {-2.85f, 2.85f}) {
            for (float sz : {-2.35f, 2.35f}) {
                add_bevel_box(m, {sx, 1.56f, sz}, {0.14f, 1.24f, 0.14f}, 0.0f, 9, 0.85f);
                float xsgn = (sx > 0.0f) ? 1.0f : -1.0f, zsgn = (sz > 0.0f) ? 1.0f : -1.0f;
                for (int lc = 0; lc < 8; ++lc) {
                    float ly = 0.44f + static_cast<float>(lc) * 0.28f;
                    add_bevel_box(m, {sx + xsgn * 0.20f, ly, sz}, {0.11f, 0.09f, 0.10f}, 0.0f, 9, 0.78f, sx > 0 ? 3 : 2);
                    add_bevel_box(m, {sx, ly + 0.12f, sz + zsgn * 0.20f}, {0.10f, 0.09f, 0.11f}, 0.0f, 9, 0.78f, sz > 0 ? 1 : 0);
                }
            }
        }
        // Lower knee-walls + upper lintel headers preserving doorway (-Z [-0.95..0.75]) and 4 glowing paned window bays!
        add_log_wall({-1.90f, 1.56f, -2.35f}, {0.95f, 1.22f, 0.12f});
        add_log_wall({ 1.80f, 0.72f, -2.35f}, {1.05f, 0.38f, 0.12f});
        add_log_wall({ 1.80f, 2.48f, -2.35f}, {1.05f, 0.30f, 0.12f});
        add_log_wall({ 0.95f, 1.56f, -2.35f}, {0.16f, 1.22f, 0.12f});
        add_log_wall({ 2.65f, 1.56f, -2.35f}, {0.18f, 1.22f, 0.12f});
        add_log_wall({-0.10f, 2.50f, -2.35f}, {0.92f, 0.28f, 0.12f});
        add_log_wall({-1.85f, 1.56f,  2.35f}, {1.02f, 1.22f, 0.12f});
        add_log_wall({ 1.85f, 1.56f,  2.35f}, {1.02f, 1.22f, 0.12f});
        add_log_wall({ 0.0f,  0.72f,  2.35f}, {0.88f, 0.38f, 0.12f});
        add_log_wall({ 0.0f,  2.48f,  2.35f}, {0.88f, 0.30f, 0.12f});
        for (float sx : {-2.85f, 2.85f}) {
            add_log_wall({sx, 1.56f, -1.55f}, {0.12f, 1.22f, 0.82f});
            add_log_wall({sx, 1.56f,  1.55f}, {0.12f, 1.22f, 0.82f});
            add_log_wall({sx, 0.72f,  0.0f},  {0.12f, 0.38f, 0.78f});
            add_log_wall({sx, 2.48f,  0.0f},  {0.12f, 0.30f, 0.78f});
        }
        // Glowing 2x2 paned cabin window glass quads (mat=14, sssWet=0.65 -> golden interior glow + dark mullions!)
        auto add_window_glow = [&](Vec3 p0, Vec3 p1, Vec3 p2, Vec3 p3, Vec3 n) {
            uint16_t w0 = m.push(p0, 1.0f, n, 0.15f, {0.0f, 0.0f}, 14, 0.65f);
            uint16_t w1 = m.push(p1, 1.0f, n, 0.15f, {1.0f, 0.0f}, 14, 0.65f);
            uint16_t w2 = m.push(p2, 1.0f, n, 0.15f, {1.0f, 1.0f}, 14, 0.65f);
            uint16_t w3 = m.push(p3, 1.0f, n, 0.15f, {0.0f, 1.0f}, 14, 0.65f);
            m.tri(w0, w1, w2); m.tri(w0, w2, w3); m.tri(w0, w2, w1); m.tri(w0, w3, w2);
        };
        add_window_glow({1.10f, 1.08f, -2.35f}, {2.48f, 1.08f, -2.35f}, {2.48f, 2.18f, -2.35f}, {1.10f, 2.18f, -2.35f}, {0,0,-1});
        add_window_glow({-0.84f, 1.08f,  2.35f}, {0.84f, 1.08f,  2.35f}, {0.84f, 2.18f,  2.35f}, {-0.84f, 2.18f,  2.35f}, {0,0,1});
        add_window_glow({-2.85f, 1.08f, -0.76f}, {-2.85f, 1.08f, 0.76f}, {-2.85f, 2.18f, 0.76f}, {-2.85f, 2.18f, -0.76f}, {-1,0,0});
        add_window_glow({ 2.85f, 1.08f, -0.76f}, { 2.85f, 1.08f, 0.76f}, { 2.85f, 2.18f, 0.76f}, { 2.85f, 2.18f, -0.76f}, {1,0,0});
        // Steep Snow-Dusted Timber Roof + Extended Front Porch Shed Roof + Pillowy Snow Overhang!
        for (float side : {-1.0f, 1.0f}) {
            float eave_z = (side < 0.0f) ? -3.65f : 2.95f;
            float eave_y = (side < 0.0f) ? 2.52f : 2.66f;
            Vec3 e0{-3.48f, eave_y, eave_z}, e1{3.48f, eave_y, eave_z};
            Vec3 r1{3.48f, 4.44f, 0.0f},     r0{-3.48f, 4.44f, 0.0f};
            Vec3 nT = normalize3({0.0f, std::abs(eave_z), side * (4.44f - eave_y)});
            Vec3 nB = nT * -1.0f;
            uint16_t t0 = m.push(e0, 0.92f, nT, 0.82f, {0,0}, 3, 0.42f);
            uint16_t t1 = m.push(e1, 0.92f, nT, 0.82f, {4,0}, 3, 0.42f);
            uint16_t t2 = m.push(r1, 0.98f, nT, 0.82f, {4,2}, 3, 0.55f);
            uint16_t t3 = m.push(r0, 0.98f, nT, 0.82f, {0,2}, 3, 0.55f);
            if (side > 0.0f) { m.tri(t0, t1, t2); m.tri(t0, t2, t3); }
            else             { m.tri(t0, t2, t1); m.tri(t0, t3, t2); }
            uint16_t b0 = m.push(e0 + Vec3{0,-0.16f,0}, 0.45f, nB, 0.82f, {0,0}, 9, 0.0f);
            uint16_t b1 = m.push(e1 + Vec3{0,-0.16f,0}, 0.45f, nB, 0.82f, {4,0}, 9, 0.0f);
            uint16_t b2 = m.push(r1 + Vec3{0,-0.16f,0}, 0.45f, nB, 0.82f, {4,2}, 9, 0.0f);
            uint16_t b3 = m.push(r0 + Vec3{0,-0.16f,0}, 0.45f, nB, 0.82f, {0,2}, 9, 0.0f);
            if (side > 0.0f) { m.tri(b0, b2, b1); m.tri(b0, b3, b2); }
            else             { m.tri(b0, b1, b2); m.tri(b0, b2, b3); }
            // Snow lip across the eave and both rake edges, facing outward.
            auto snow_edge = [&](Vec3 a, Vec3 b, Vec3 n) {
                Vec3 down{0,-0.16f,0};
                uint16_t v = m.push(a, 0.92f, n, 0.9f, {0,0}, 3, 0.42f);
                m.push(b, 0.92f, n, 0.9f, {2,0}, 3, 0.42f);
                m.push(b + down, 0.50f, n, 0.9f, {2,0.1f}, 3, 0.42f);
                m.push(a + down, 0.50f, n, 0.9f, {0,0.1f}, 3, 0.42f);
                m.tri(v,v+1,v+2); m.tri(v,v+2,v+3);
            };
            if (side < 0) {
                snow_edge(e0,e1,{0,0,-1});
                snow_edge(e1,r1,{1,0,0});
                snow_edge(r0,e0,{-1,0,0});
            } else {
                snow_edge(e1,e0,{0,0,1});
                snow_edge(r1,e1,{1,0,0});
                snow_edge(e0,r0,{-1,0,0});
            }
        }
        // Exposed weathered timber eave fascia boards under the snow roof cap + attic gable window!
        add_bevel_box(m, {0.0f, 2.30f, -3.62f}, {3.48f, 0.075f, 0.06f}, 0.0f, 9, 0.88f);
        add_bevel_box(m, {0.0f, 2.44f,  2.92f}, {3.48f, 0.075f, 0.06f}, 0.0f, 9, 0.88f);
        add_window_glow({ 2.86f, 3.18f, -0.28f}, { 2.86f, 3.18f, 0.28f}, { 2.86f, 3.68f, 0.28f}, { 2.86f, 3.68f, -0.28f}, { 1,0,0});
        add_window_glow({-2.86f, 3.18f, -0.28f}, {-2.86f, 3.18f, 0.28f}, {-2.86f, 3.68f, 0.28f}, {-2.86f, 3.68f, -0.28f}, {-1,0,0});
        for (float sx : {-2.85f, 2.85f}) {
            Vec3 gn{sx > 0 ? 1.0f : -1.0f, 0.0f, 0.0f};
            uint16_t g0 = m.push({sx, 2.75f, -2.35f}, 0.75f, gn, 0.85f, {0,0}, 9, 0.0f);
            uint16_t g1 = m.push({sx, 2.75f,  2.35f}, 0.75f, gn, 0.85f, {2,0}, 9, 0.0f);
            uint16_t g2 = m.push({sx, 4.35f,  0.0f},  0.82f, gn, 0.85f, {1,1}, 9, 0.0f);
            if (sx > 0) { m.tri(g0, g2, g1); m.tri(g0, g1, g2); }
            else        { m.tri(g0, g1, g2); m.tri(g0, g2, g1); }
        }
        // Stone Chimney + Cast-Iron Wood Stove + Ember Box + Rug + Drying Rack inside!
        add_bevel_box(m, {1.65f, 3.05f, 1.15f}, {0.34f, 2.25f, 0.34f}, 0.0f, 1, 0.85f); // Tall exterior chimney stack y=5.3m!
        add_bevel_box(m, {1.65f, 0.82f, 1.15f}, {0.38f, 0.44f, 0.34f}, 0.0f, 11, 1.0f); // Cast-iron wood stove
        add_bevel_box(m, {1.65f, 0.72f, 0.80f}, {0.18f, 0.14f, 0.04f}, 0.0f, 14, 1.0f); // Glowing ember firebox door
        add_bevel_box(m, {-0.25f, 0.365f, 0.15f}, {1.05f, 0.015f, 0.82f}, 0.0f, 10, 0.65f); // Warm wool cabin rug
        add_bevel_box(m, {0.55f, 1.42f, 1.85f}, {0.72f, 0.035f, 0.04f}, 0.0f, 9, 0.85f);  // Drying rack bar
        add_bevel_box(m, {-0.12f, 0.88f, 1.85f}, {0.035f, 0.54f, 0.035f}, 0.0f, 9, 0.85f);
        add_bevel_box(m, { 1.22f, 0.88f, 1.85f}, {0.035f, 0.54f, 0.035f}, 0.0f, 9, 0.85f);
        cabin_mesh = upload_inst_mesh(m, 4);
        village_mesh = build_village();
    }

    // 7b-3. Window Barricade Planks (up to 8 instanced window shutters + pine resin/spear rack markers)
    {
        RawBuilder m;
        m.model_scale = HeightClipmap::LANDMARK_SCALE;
        for (float py : {-0.26f, 0.0f, 0.26f}) {
            add_bevel_box(m, {0.0f, py, 0.0f}, {0.76f, 0.095f, 0.045f}, 0.0f, 9, 0.86f);
        }
        add_bevel_box(m, {-0.48f, 0.0f, 0.05f}, {0.07f, 0.42f, 0.035f}, 0.0f, 9, 0.82f);
        add_bevel_box(m, { 0.48f, 0.0f, 0.05f}, {0.07f, 0.42f, 0.035f}, 0.0f, 9, 0.82f);
        window_board_mesh = upload_inst_mesh(m, 16);
    }

    // 7b-4. Diegetic Player Trail Markers & Pine-Resin Fire Traps (smooth tapered stake + glowing ember finial)
    {
        RawBuilder m;
        add_smooth_cyl(m, {0.0f, 0.0f, 0.0f}, {0.0f, 1.16f, 0.0f}, 0.056f, 0.038f, 6, 9, 0.84f, 0.78f, 0.55f, 0.90f, false, true);
        add_smooth_cyl(m, {0.02f, 1.02f, 0.0f}, {0.29f, 0.97f, 0.0f}, 0.068f, 0.012f, 6, 14, 0.55f, 0.45f, 0.95f, 1.0f, false, true);
        add_smooth_ell(m, {0.0f, 1.24f, 0.0f}, {0.075f, 0.105f, 0.075f}, 0.0f, 6, 3, 14, 0.35f, 0.85f, 1.0f);
        marker_mesh = upload_inst_mesh(m, 128);
    }

    // 7b-5. Phase 1 Uncanny Wendigo Warning Sign (sculpted stag skull totem + curved branching antlers!)
    {
        RawBuilder m;
        add_smooth_cyl(m, {0.0f, 0.0f, 0.0f}, {0.0f, 1.68f, 0.0f}, 0.072f, 0.044f, 6, 0, 0.86f, 0.78f, 0.46f, 0.82f, false, false);
        add_smooth_ell(m, {0.0f, 1.72f, 0.06f}, {0.13f, 0.12f, 0.25f}, 0.0f, 8, 3, 10, 0.72f, 0.70f, 0.94f); // Bleached cranium & snout
        for (float sx : {-1.0f, 1.0f}) {
            add_smooth_cyl(m, {sx * 0.08f, 1.80f, 0.0f}, {sx * 0.26f, 2.08f, -0.02f}, 0.028f, 0.018f, 6, 11, 0.58f, 0.52f, 0.82f, 0.92f, false, false);
            add_smooth_cyl(m, {sx * 0.26f, 2.08f, -0.02f}, {sx * 0.40f, 2.42f, -0.06f}, 0.018f, 0.008f, 6, 11, 0.52f, 0.48f, 0.90f, 0.96f, false, true);
            add_smooth_cyl(m, {sx * 0.24f, 2.05f, -0.02f}, {sx * 0.34f, 2.26f, 0.14f}, 0.013f, 0.006f, 5, 11, 0.54f, 0.48f, 0.88f, 0.95f, false, true); // Brow tine
        }
        carcass_mesh = upload_inst_mesh(m, 32);
    }

    // 7b-6. Co-op Teammate Survivor Proxy (smooth winter parka silhouette — zero Minecraft boxes!)
    {
        RawBuilder m;
        // Tapered boots/legs
        for (float sx : {-0.115f, 0.115f}) {
            add_smooth_cyl(m, {sx, 0.0f, 0.0f}, {sx * 0.94f, 0.86f, 0.0f}, 0.072f, 0.105f, 8, 10, 0.78f, 0.74f, 0.42f, 0.76f, false, false);
        }
        // Rounded winter parka torso + fur-trimmed hood
        add_smooth_ell(m, {0.0f, 1.18f, 0.0f}, {0.25f, 0.38f, 0.18f}, 0.0f, 8, 3, 10, 0.74f, 0.62f, 0.92f);
        add_smooth_ell(m, {0.0f, 1.66f, 0.02f}, {0.14f, 0.16f, 0.15f}, 0.0f, 8, 3, 10, 0.78f, 0.78f, 0.96f);
        // Rounded expedition backpack + glowing cylindrical handheld lantern
        add_smooth_ell(m, {0.0f, 1.22f, -0.19f}, {0.17f, 0.24f, 0.10f}, 0.0f, 8, 3, 9, 0.82f, 0.56f, 0.86f);
        add_smooth_cyl(m, {0.26f, 0.97f, 0.22f}, {0.26f, 1.13f, 0.22f}, 0.052f, 0.056f, 8, 14, 0.35f, 0.35f, 1.0f, 1.0f, true, true, 0.36f);
        survivor_mesh = upload_inst_mesh(m, 8);
    }

    // 7c. Arched Timber Footbridge (smooth-normal cylinders, continuous curved rails/stringers,
    //     slope-tilted arch planks, waterline AO/roughness, tapered stone abutments — ~23% FEWER tris!)
    {
        RawBuilder m;
        auto deck_y = [](float lz) -> float {
            float u = clampf(std::abs(lz) / 9.6f, 0.0f, 1.0f);
            return 0.42f + 1.05f * (1.0f - u * u);
        };
        auto deck_slope = [](float lz) -> float {
            float u = clampf(lz / 9.6f, -1.0f, 1.0f);
            return -2.10f * u / 9.6f; // dy/dz
        };
        // Smooth-normal cylinder segment with per-end AO & roughness (for wet pilings, posts & rails)
        auto b_cyl = [&](Vec3 p0, Vec3 p1, float r0, float r1, int sides, uint8_t mat,
                         float rough0, float rough1, float ao0, float ao1, bool cap0, bool cap1) {
            Vec3 d = p1 - p0;
            float len = len3(d);
            if (len < 1e-4f) return;
            Vec3 fwd = d * (1.0f / len);
            Vec3 ref = (std::abs(fwd.y) > 0.92f) ? Vec3{0.0f, 0.0f, 1.0f} : Vec3{0.0f, 1.0f, 0.0f};
            Vec3 right = normalize3(cross3(fwd, ref));
            Vec3 up = cross3(right, fwd);
            float slope = (r0 - r1) / len;
            float tag = mat == 9 ? 0.20f : 0.0f;
            std::vector<uint16_t> a0(sides + 1), a1(sides + 1);
            for (int s = 0; s <= sides; ++s) {
                float ang = static_cast<float>(s) / static_cast<float>(sides) * 6.2831853f;
                Vec3 rad = right * std::cos(ang) + up * std::sin(ang);
                Vec3 n = normalize3(rad + fwd * slope);
                float u = static_cast<float>(s) / static_cast<float>(sides) * 1.6f;
                a0[s] = m.push(p0 + rad * r0, ao0, n, rough0, {0.0f, u}, mat, tag);
                a1[s] = m.push(p1 + rad * r1, ao1, n, rough1, {clampf(len * 0.45f, 0.2f, 4.0f), u}, mat, tag);
            }
            for (int s = 0; s < sides; ++s) {
                m.tri(a0[s], a1[s], a0[s + 1]);
                m.tri(a0[s + 1], a1[s], a1[s + 1]);
            }
            if (cap0) {
                uint16_t c = m.push(p0, ao0 * 0.90f, fwd * -1.0f, rough0, {0.5f, 0.5f}, mat, tag);
                for (int s = 0; s < sides; ++s) m.tri(c, a0[s], a0[s + 1]);
            }
            if (cap1) {
                uint16_t c = m.push(p1, ao1 * 0.92f, fwd, rough1, {0.5f, 0.5f}, mat, tag);
                for (int s = 0; s < sides; ++s) m.tri(c, a1[s + 1], a1[s]);
            }
        };
        // Continuous smooth-normal curved tube following the bridge arch (zero seams!)
        auto b_tube = [&](float sx, float y_off, float z0, float z1, int segs, float rad, int sides,
                          float rough, float ao_val) {
            float tag = 0.20f;
            int nr = segs + 1;
            std::vector<uint16_t> idx(nr * (sides + 1));
            for (int i = 0; i < nr; ++i) {
                float t = static_cast<float>(i) / static_cast<float>(segs);
                float z = z0 + (z1 - z0) * t;
                float y = deck_y(z) + y_off;
                Vec3 fwd = normalize3({0.0f, deck_slope(z), 1.0f});
                Vec3 right{1.0f, 0.0f, 0.0f};
                Vec3 up = cross3(right, fwd);
                float along = (z - z0) * 0.42f;
                for (int s = 0; s <= sides; ++s) {
                    float ang = static_cast<float>(s) / static_cast<float>(sides) * 6.2831853f;
                    Vec3 rdir = right * std::cos(ang) + up * std::sin(ang);
                    float u = static_cast<float>(s) / static_cast<float>(sides) * 1.4f;
                    idx[i * (sides + 1) + s] = m.push(
                        Vec3{sx, y, z} + rdir * rad,
                        ao_val * (0.78f + 0.22f * std::max(0.0f, rdir.y)),
                        rdir, rough, {clampf(along, -7.0f, 7.0f), u}, 9, tag);
                }
            }
            for (int i = 0; i < segs; ++i) {
                for (int s = 0; s < sides; ++s) {
                    uint16_t b0 = idx[i * (sides + 1) + s];
                    uint16_t b1 = idx[i * (sides + 1) + s + 1];
                    uint16_t t0 = idx[(i + 1) * (sides + 1) + s];
                    uint16_t t1 = idx[(i + 1) * (sides + 1) + s + 1];
                    m.tri(b0, t0, b1);
                    m.tri(b1, t0, t1);
                }
            }
            // End caps
            Vec3 c0_p{sx, deck_y(z0) + y_off, z0};
            Vec3 c0_n = normalize3({0.0f, -deck_slope(z0), -1.0f});
            uint16_t c0 = m.push(c0_p, ao_val * 0.78f, c0_n, rough, {0.5f, 0.5f}, 9, tag);
            for (int s = 0; s < sides; ++s) m.tri(c0, idx[s], idx[s + 1]);
            Vec3 c1_p{sx, deck_y(z1) + y_off, z1};
            Vec3 c1_n = normalize3({0.0f, deck_slope(z1), 1.0f});
            int off = segs * (sides + 1);
            uint16_t c1 = m.push(c1_p, ao_val * 0.78f, c1_n, rough, {0.5f, 0.5f}, 9, tag);
            for (int s = 0; s < sides; ++s) m.tri(c1, idx[off + s + 1], idx[off + s]);
        };
        // Tapered stone bank abutment (wider at base so it seats organically into riverbank)
        auto add_abutment = [&](float zc) {
            float bx = 1.56f, tx = 1.36f, y0 = -1.18f, y1 = 0.28f, bz = 0.62f, tz = 0.40f;
            Vec3 p[8] = {
                {-bx, y0, zc - bz}, {bx, y0, zc - bz}, {bx, y0, zc + bz}, {-bx, y0, zc + bz},
                {-tx, y1, zc - tz}, {tx, y1, zc - tz}, {tx, y1, zc + tz}, {-tx, y1, zc + tz},
            };
            const int faces[6][4] = {
                {0, 1, 5, 4}, {2, 3, 7, 6}, {1, 2, 6, 5}, {3, 0, 4, 7}, {4, 5, 6, 7}, {3, 2, 1, 0}
            };
            for (int f = 0; f < 6; ++f) {
                Vec3 a = p[faces[f][0]], b = p[faces[f][1]], c = p[faces[f][2]], d = p[faces[f][3]];
                Vec3 n = normalize3(cross3(c - a, b - a));
                if (f == 4) n = {0.0f, 1.0f, 0.0f};
                uint16_t v0 = m.push(a, a.y < 0.0f ? 0.42f : 0.86f, n, a.y < 0.0f ? 0.52f : 0.88f, {a.x * 0.5f, a.y * 0.6f}, 1, 0.0f);
                uint16_t v1 = m.push(b, b.y < 0.0f ? 0.42f : 0.86f, n, b.y < 0.0f ? 0.52f : 0.88f, {b.x * 0.5f, b.y * 0.6f}, 1, 0.0f);
                uint16_t v2 = m.push(c, c.y < 0.0f ? 0.42f : 0.86f, n, c.y < 0.0f ? 0.52f : 0.88f, {c.x * 0.5f, c.y * 0.6f}, 1, 0.0f);
                uint16_t v3 = m.push(d, d.y < 0.0f ? 0.42f : 0.86f, n, d.y < 0.0f ? 0.52f : 0.88f, {d.x * 0.5f, d.y * 0.6f}, 1, 0.0f);
                m.tri(v0, v2, v1);
                m.tri(v0, v3, v2);
            }
        };
        add_abutment(-9.25f);
        add_abutment( 9.25f);

        // Smooth 8-sided river pilings with wet darkened waterline base + 6-sided crossbeams
        for (float sz : {-4.2f, 4.2f}) {
            float dy = deck_y(sz);
            for (float sx : {-1.05f, 1.05f}) {
                b_cyl({sx, -2.1f, sz}, {sx, dy - 0.10f, sz}, 0.145f, 0.125f, 8, 9, 0.36f, 0.78f, 0.36f, 0.86f, false, false);
            }
            b_cyl({-1.22f, dy - 0.18f, sz}, {1.22f, dy - 0.18f, sz}, 0.105f, 0.105f, 6, 9, 0.76f, 0.76f, 0.74f, 0.74f, true, true);
        }

        // Slope-tilted arch deck planks (0 extra tris, seamless flowing arch!)
        constexpr int PLANKS = 15;
        for (int i = 0; i < PLANKS; ++i) {
            float z0 = -9.1f + (static_cast<float>(i) / static_cast<float>(PLANKS)) * 18.2f;
            float z1 = -9.1f + (static_cast<float>(i + 1) / static_cast<float>(PLANKS)) * 18.2f;
            float zc = 0.5f * (z0 + z1);
            float yc = deck_y(zc) - 0.06f;
            float sl = deck_slope(zc);
            Vec3 fwd = normalize3({0.0f, sl, 1.0f});
            Vec3 up{0.0f, fwd.z, -fwd.y};
            Vec3 right{1.0f, 0.0f, 0.0f};
            float hx = 1.30f, hy = 0.062f, hz = 0.54f;
            Vec3 c{0.0f, yc, zc};
            Vec3 q[8] = {
                c - right * hx - up * hy + fwd * hz, c + right * hx - up * hy + fwd * hz,
                c + right * hx + up * hy + fwd * hz, c - right * hx + up * hy + fwd * hz,
                c - right * hx - up * hy - fwd * hz, c + right * hx - up * hy - fwd * hz,
                c + right * hx + up * hy - fwd * hz, c - right * hx + up * hy - fwd * hz,
            };
            const int pf[6][4] = {
                {0, 1, 2, 3}, {5, 4, 7, 6}, {1, 5, 6, 2}, {4, 0, 3, 7}, {3, 2, 6, 7}, {4, 5, 1, 0}
            };
            const Vec3 pn[6] = {fwd, fwd * -1.0f, right, right * -1.0f, up, up * -1.0f};
            for (int f = 0; f < 6; ++f) {
                float p_ao = (f == 4) ? 0.96f : ((f == 5) ? 0.54f : 0.78f);
                float p_r  = (f == 4) ? 0.68f : 0.84f;
                Vec3 a = q[pf[f][0]], b = q[pf[f][1]], d = q[pf[f][2]], e = q[pf[f][3]];
                Vec2 ua{a.x * 0.6f, (f < 2 ? a.y : a.z) * 0.6f};
                Vec2 ub{b.x * 0.6f, (f < 2 ? b.y : b.z) * 0.6f};
                Vec2 ud{d.x * 0.6f, (f < 2 ? d.y : d.z) * 0.6f};
                Vec2 ue{e.x * 0.6f, (f < 2 ? e.y : e.z) * 0.6f};
                uint16_t v0 = m.push(a, p_ao, pn[f], p_r, ua, 9, 0.20f);
                uint16_t v1 = m.push(b, p_ao, pn[f], p_r, ub, 9, 0.20f);
                uint16_t v2 = m.push(d, p_ao, pn[f], p_r, ud, 9, 0.20f);
                uint16_t v3 = m.push(e, p_ao, pn[f], p_r, ue, 9, 0.20f);
                m.tri(v0, v1, v2);
                m.tri(v0, v2, v3);
            }
        }

        // Continuous curved 6-sided under-deck stringers + smooth round posts + continuous arched rails!
        for (float sx : {-1.12f, 1.12f}) {
            b_tube(sx, -0.145f, -9.1f, 9.1f, 8, 0.095f, 6, 0.82f, 0.72f);
        }
        for (float sx : {-1.22f, 1.22f}) {
            for (int p = 0; p < 7; ++p) {
                float pz = -8.7f + static_cast<float>(p) * 2.9f;
                float py = deck_y(pz);
                b_cyl({sx, py - 0.02f, pz}, {sx, py + 1.07f, pz}, 0.068f, 0.060f, 6, 9, 0.76f, 0.72f, 0.60f, 0.98f, false, true);
            }
            b_tube(sx, 1.00f, -8.78f, 8.78f, 8, 0.056f, 6, 0.68f, 0.94f);
            b_tube(sx, 0.55f, -8.74f, 8.74f, 8, 0.040f, 6, 0.78f, 0.86f);
        }
        bridge_mesh = upload_inst_mesh(m, 4);
    }

    // 8. Water Disc (Vertex shoreDepth packed cleanly into sssWet for Beer absorption & foam!)
    {
        RawBuilder m;
        m.push({0, 0, 0}, 1.0f, {0, 1, 0}, 0.06f, {0.5f, 0.5f}, 15, -1.0f); // Deep center = 1.4m
        for (int i = 0; i < 22; ++i) {
            float a = static_cast<float>(i) / 22.0f * 6.283185f;
            m.push({std::cos(a), 0, std::sin(a) * 0.72f}, 1.0f, {0, 1, 0}, 0.06f, {0.5f + 0.5f * std::cos(a), 0.5f + 0.5f * std::sin(a)}, 15, -0.04f); // Rim shoreDepth ~ 0.04m!
        }
        for (int i = 0; i < 22; ++i) m.tri(0, 1 + ((i + 1) % 22), 1 + i);
        water_disc = upload_inst_mesh(m, 64);
    }

    // 8b. Seamless 576m Winding Taiga River Ribbon (Vertex-Displaced along Exact Terrain-Carved Channel!)
    {
        std::vector<float> xs;
        for (float x = -284.0f; x < -140.0f; x += 12.0f) xs.push_back(x);
        for (float x = -140.0f; x < -60.0f;  x += 4.0f)  xs.push_back(x);
        for (float x = -60.0f;  x <= 60.0f;  x += 1.5f)  xs.push_back(x);
        for (float x = 64.0f;   x <= 140.0f; x += 4.0f)  xs.push_back(x);
        for (float x = 152.0f;  x <= 284.0f; x += 12.0f) xs.push_back(x);

        constexpr float kTrans[4] = {-1.06f, -0.34f, 0.34f, 1.06f};
        constexpr float kDepth[4] = {-0.03f, -1.42f, -1.42f, -0.03f};
        RawBuilder m;
        int nx = static_cast<int>(xs.size());
        for (int ix = 0; ix < nx; ++ix) {
            for (int iw = 0; iw < 4; ++iw) {
                m.push({xs[ix], 0.0f, kTrans[iw]}, 1.0f, {0.0f, 1.0f, 0.0f}, 0.06f,
                       {0.0f, kTrans[iw] * 0.5f + 0.5f}, 15, kDepth[iw]);
            }
        }
        for (int ix = 0; ix < nx - 1; ++ix) {
            for (int iw = 0; iw < 3; ++iw) {
                uint16_t a = static_cast<uint16_t>(ix * 4 + iw);
                uint16_t b = static_cast<uint16_t>((ix + 1) * 4 + iw);
                m.tri(a, b, static_cast<uint16_t>(a + 1));
                m.tri(b, static_cast<uint16_t>(b + 1), static_cast<uint16_t>(a + 1));
            }
        }
        river_strip.tris = m.tris;
        river_strip.index_count = static_cast<GLsizei>(m.indices.size());
        glGenVertexArrays(1, &river_strip.vao); glBindVertexArray(river_strip.vao);
        glGenBuffers(1, &river_strip.vbo); glBindBuffer(GL_ARRAY_BUFFER, river_strip.vbo);
        glBufferData(GL_ARRAY_BUFFER, m.verts.size() * sizeof(QuantVertex20), m.verts.data(), GL_STATIC_DRAW);
        glEnableVertexAttribArray(0); glVertexAttribPointer(0, 4, GL_HALF_FLOAT, GL_FALSE, sizeof(QuantVertex20), reinterpret_cast<void*>(0));
        glEnableVertexAttribArray(1); glVertexAttribPointer(1, 4, GL_BYTE, GL_TRUE, sizeof(QuantVertex20), reinterpret_cast<void*>(8));
        glEnableVertexAttribArray(2); glVertexAttribPointer(2, 2, GL_UNSIGNED_SHORT, GL_TRUE, sizeof(QuantVertex20), reinterpret_cast<void*>(12));
        glEnableVertexAttribArray(3); glVertexAttribIPointer(3, 4, GL_UNSIGNED_BYTE, sizeof(QuantVertex20), reinterpret_cast<void*>(16));
        glGenBuffers(1, &river_strip.ibo); glBindBuffer(GL_ELEMENT_ARRAY_BUFFER, river_strip.ibo);
        glBufferData(GL_ELEMENT_ARRAY_BUFFER, m.indices.size() * sizeof(uint16_t), m.indices.data(), GL_STATIC_DRAW);
        glBindVertexArray(0);
    }

    // 9. 8-Tri Flat Ground Contact Shadow Decal (terrain-height conformed in VS -> zero leg intersection!)
    {
        RawBuilder m;
        m.push({0, 0.0f, 0}, 1.0f, {0, 1, 0}, 0.5f, {0.5f, 0.5f}, 0, 1.0f);
        for (int i = 0; i < 8; ++i) {
            float a = static_cast<float>(i) / 8.0f * 6.283185f;
            m.push({std::cos(a), 0.0f, std::sin(a)}, 0.0f, {0, 1, 0}, 0.5f, {0.5f + 0.5f * std::cos(a), 0.5f + 0.5f * std::sin(a)}, 0, 0.0f);
        }
        for (int i = 0; i < 8; ++i) m.tri(0, 1 + ((i + 1) % 8), 1 + i);
        contact_decal = upload_inst_mesh(m, 128);
    }

    // 9b. 2-Tri Terrain-Conforming Snow Boot Footprint Quad (up to 256 persistent steps!)
    {
        RawBuilder m;
        m.push({-1.0f, 0.0f, -1.0f}, 1.0f, {0, 1, 0}, 0.5f, {0.0f, 0.0f}, 0, 0.0f);
        m.push({ 1.0f, 0.0f, -1.0f}, 1.0f, {0, 1, 0}, 0.5f, {1.0f, 0.0f}, 0, 0.0f);
        m.push({ 1.0f, 0.0f,  1.0f}, 1.0f, {0, 1, 0}, 0.5f, {1.0f, 1.0f}, 0, 0.0f);
        m.push({-1.0f, 0.0f,  1.0f}, 1.0f, {0, 1, 0}, 0.5f, {0.0f, 1.0f}, 0, 0.0f);
        m.tri(0, 1, 2);
        m.tri(0, 2, 3);
        footprint_decal = upload_inst_mesh(m, 256);
    }

    // 10. 16 Radial 360 Layered Mountain Rims (295-485m, zero paper sawtooth rings when flying high!)
    constexpr int WEDGE_N = 16;
    // Keep the existing 96 triangles per wedge, split evenly between ridges and trees.
    constexpr int ridge_steps = 6, trees_per_row = 24;
    static_assert(4 * 2 * ridge_steps + 2 * trees_per_row == 96);
    constexpr float kRidgeR[4] = {295, 350, 415, 485};
    RawBuilder horizon;
    for (int w = 0; w < WEDGE_N; ++w) {
        auto& m = horizon;
        const size_t first = m.indices.size();
        float a0 = static_cast<float>(w) / WEDGE_N * 6.283185f, a1 = static_cast<float>(w + 1) / WEDGE_N * 6.283185f;
        float mid = (a0 + a1) * 0.5f;
        for (int r = 0; r < 4; ++r) {
            uint16_t b = static_cast<uint16_t>(m.verts.size());
            for (int s = 0; s <= ridge_steps; ++s) {
                float tf = static_cast<float>(s) / ridge_steps, ang = a0 + (a1 - a0) * tf;
                float wx = std::sin(ang) * kRidgeR[r], wz = -std::cos(ang) * kRidgeR[r];
                float ridge_n = fbm2(std::sin(ang) * 4.5f + r * 2.1f, std::cos(ang) * 4.5f - r * 1.6f, 3);
                float rh = 6.0f + static_cast<float>(r) * 5.0f + ridge_n * (18.0f + r * 10.0f) + std::max(0.0f, std::sin(ang * 2.0f + 0.55f)) * (10.0f + r * 4.5f);
                m.push({wx, -80.0f, wz}, 0.40f, {std::sin(ang), 0.65f, -std::cos(ang)}, static_cast<float>(r) * 0.28f, {tf, 1.0f}, 12, 0.0f);
                m.push({wx, rh, wz},     0.95f, {std::sin(ang), 0.92f, -std::cos(ang)}, static_cast<float>(r) * 0.28f, {tf, 0.0f}, 12, 0.0f);
            }
            for (int s = 0; s < ridge_steps; ++s) { uint16_t i0 = b + s * 2; m.tri(i0, i0+2, i0+1); m.tri(i0+1, i0+2, i0+3); }
        }
        for (int row = 0; row < 2; ++row) {
            for (int t = 0; t < trees_per_row; ++t) {
                const int id = (row * WEDGE_N + w) * trees_per_row + t;
                const float u = (t + 0.25f + row * 0.5f + (hash2u(id, 11)-0.5f)*0.90f) / trees_per_row;
                const float angle = a0 + (a1-a0)*u;
                const float radius = 149.0f + row*28.0f + hash2u(id, 22)*21.0f;
                const float height = 7.5f + 6.5f*hash2u(id, 33) + 2.8f*std::sin(angle*13.0f + row);
                const float width = (0.16f + 0.08f*hash2u(id, 44)) * height;
                const float x = std::sin(angle)*radius, z = -std::cos(angle)*radius;
                // All three vertices sample one root. UV.x offsets the two feet tangentially.
                const uint16_t k = static_cast<uint16_t>(m.verts.size());
                for (float edge : {-1.0f, 0.0f, 1.0f}) {
                    const bool tip = edge == 0.0f;
                    m.push({x, tip ? height * 1.5f : -3.0f, z}, tip ? 0.96f : 0.32f,
                           {std::cos(angle),0,std::sin(angle)}, row ? -0.67f : -0.39f,
                           {width*edge,tip ? 1.0f : 0.0f}, 12, 0.0f);
                }
                m.tri(k,k+1,k+2);
            }
        }
        HorizonWedgeMesh hw{};
        hw.dir_x = std::sin(mid); hw.dir_z = -std::cos(mid);
        hw.index_count = static_cast<GLsizei>(m.indices.size() - first);
        hw.tris = hw.index_count / 3;
        horizon_wedges.push_back(hw);
    }

    upload_batch(horizon_batch, horizon);

    // 11. Screen-Space Volumetric Sun Shafts placeholder (unused buffer removed cleanly -> zero broken floor blades!)
    {
        RawBuilder m;
        m.push({0,0,0}, 1.0f, {0,1,0}, 1.0f, {0,0}, 0, 0.0f);
        m.push({0,0,0}, 1.0f, {0,1,0}, 1.0f, {1,0}, 0, 0.0f);
        m.push({0,0,0}, 1.0f, {0,1,0}, 1.0f, {0,1}, 0, 0.0f);
        m.tri(0, 1, 2);
        weather_shafts = upload_inst_mesh(m, 1);
    }

    // 12. 24-Tri 3D Gnarled Crooked Multi-Stem Winter Bush Clump VAO (zero flat twisting ribbons!)
    {
        RawBuilder m;
        // Broader forks on the taller stems. Preserve the original yaw seed.
        m.model_scale = 1.22f;
        m.vertical_scale = 1.0f / m.model_scale;
        auto add_crooked_stem = [&](Vec3 b0, Vec3 elbow, Vec3 tip, float rb, float rm, float rt) {
            uint16_t r0[3], r1[3];
            for (int s = 0; s < 3; ++s) {
                float a = static_cast<float>(s) * 2.0943951f;
                Vec3 n{std::cos(a), 0.20f, std::sin(a)};
                r0[s] = m.push({b0.x + std::cos(a) * rb, b0.y, b0.z + std::sin(a) * rb}, 0.24f, normalize3(n), 0.88f, {s * 0.33f, 0.0f}, 0, 0.05f);
                r1[s] = m.push({elbow.x + std::cos(a + 0.3f) * rm, elbow.y, elbow.z + std::sin(a + 0.3f) * rm}, 0.62f, normalize3(n), 0.86f, {s * 0.33f, 0.5f}, 0, 0.45f);
            }
            uint16_t vt = m.push({tip.x, tip.y, tip.z}, 0.96f, {0.0f, 1.0f, 0.0f}, 0.82f, {0.5f, 1.0f}, 0, 0.90f);
            (void)rt;
            for (int s = 0; s < 3; ++s) {
                int s1 = (s + 1) % 3;
                m.tri(r0[s], r0[s1], r1[s]); m.tri(r0[s1], r1[s1], r1[s]);
                m.tri(r1[s], r1[s1], vt);
            }
        };
        auto add_twig_fork = [&](Vec3 p0, Vec3 tip, float r0_w) {
            uint16_t b[3];
            for (int s = 0; s < 3; ++s) {
                float a = static_cast<float>(s) * 2.0943951f;
                Vec3 n{std::cos(a), 0.35f, std::sin(a)};
                b[s] = m.push({p0.x + std::cos(a) * r0_w, p0.y, p0.z + std::sin(a) * r0_w}, 0.58f, normalize3(n), 0.86f, {s * 0.33f, 0.0f}, 0, 0.40f);
            }
            uint16_t vt = m.push(tip, 0.98f, {0.0f, 0.95f, 0.0f}, 0.82f, {0.5f, 0.8f}, 0, 0.92f);
            for (int s = 0; s < 3; ++s) m.tri(b[s], b[(s + 1) % 3], vt);
        };
        // Two irregular gnarled curving main stems + two off-angle bent side shoots = 24 triangles!
        add_crooked_stem({-0.06f, -0.05f, -0.02f}, {-0.18f, 0.62f, 0.14f}, {-0.08f, 1.32f, 0.28f}, 0.030f, 0.018f, 0.005f);
        add_crooked_stem({ 0.08f, -0.05f,  0.05f}, { 0.22f, 0.50f,-0.10f}, { 0.30f, 1.08f,-0.20f}, 0.026f, 0.015f, 0.005f);
        add_twig_fork({-0.18f, 0.62f, 0.14f}, {-0.46f, 0.98f, -0.08f}, 0.014f);
        add_twig_fork({ 0.22f, 0.50f,-0.10f}, { 0.05f, 0.88f, -0.38f}, 0.013f);

        grass_idx_count = static_cast<GLsizei>(m.indices.size());
        glGenVertexArrays(1, &grass_vao); glBindVertexArray(grass_vao);
        glGenBuffers(1, &grass_vbo); glBindBuffer(GL_ARRAY_BUFFER, grass_vbo);
        glBufferData(GL_ARRAY_BUFFER, m.verts.size() * sizeof(QuantVertex20), m.verts.data(), GL_STATIC_DRAW);
        glEnableVertexAttribArray(0); glVertexAttribPointer(0, 4, GL_HALF_FLOAT, GL_FALSE, sizeof(QuantVertex20), reinterpret_cast<void*>(0));
        glEnableVertexAttribArray(1); glVertexAttribPointer(1, 4, GL_BYTE, GL_TRUE, sizeof(QuantVertex20), reinterpret_cast<void*>(8));
        glEnableVertexAttribArray(2); glVertexAttribPointer(2, 2, GL_UNSIGNED_SHORT, GL_TRUE, sizeof(QuantVertex20), reinterpret_cast<void*>(12));
        glEnableVertexAttribArray(3); glVertexAttribIPointer(3, 4, GL_UNSIGNED_BYTE, sizeof(QuantVertex20), reinterpret_cast<void*>(16));
        glGenBuffers(1, &grass_inst_vbo); glBindBuffer(GL_ARRAY_BUFFER, grass_inst_vbo);
        glBufferData(GL_ARRAY_BUFFER, 4096u * 4u * sizeof(float), nullptr, GL_DYNAMIC_DRAW);
        glEnableVertexAttribArray(4); glVertexAttribPointer(4, 4, GL_FLOAT, GL_FALSE, 16, reinterpret_cast<void*>(0)); glVertexAttribDivisor(4, 1);
        glGenBuffers(1, &grass_ibo); glBindBuffer(GL_ELEMENT_ARRAY_BUFFER, grass_ibo);
        glBufferData(GL_ELEMENT_ARRAY_BUFFER, m.indices.size() * sizeof(uint16_t), m.indices.data(), GL_STATIC_DRAW);
        glBindVertexArray(0);
    }

    // 13. Frustum-independent Shadow Casters VAOs (share geometry VBO/IBO, dedicated instance VBOs!)
    auto make_shadow_vao = [](const StaticInstancedMesh& base, GLuint inst_vbo, uint32_t max_cnt, GLuint& out_vao, GLuint& out_vbo) {
        (void)inst_vbo;
        glGenVertexArrays(1, &out_vao);
        glBindVertexArray(out_vao);
        glBindBuffer(GL_ARRAY_BUFFER, base.vbo);
        glEnableVertexAttribArray(0); glVertexAttribPointer(0, 4, GL_HALF_FLOAT, GL_FALSE, sizeof(QuantVertex20), reinterpret_cast<void*>(0));
        glEnableVertexAttribArray(3); glVertexAttribIPointer(3, 4, GL_UNSIGNED_BYTE, sizeof(QuantVertex20), reinterpret_cast<void*>(16));
        glGenBuffers(1, &out_vbo);
        glBindBuffer(GL_ARRAY_BUFFER, out_vbo);
        glBufferData(GL_ARRAY_BUFFER, max_cnt * 4u * sizeof(float), nullptr, GL_DYNAMIC_DRAW);
        glEnableVertexAttribArray(4); glVertexAttribPointer(4, 4, GL_FLOAT, GL_FALSE, 16, reinterpret_cast<void*>(0)); glVertexAttribDivisor(4, 1);
        glBindBuffer(GL_ELEMENT_ARRAY_BUFFER, base.ibo);
        glBindVertexArray(0);
    };
    make_shadow_vao(shadow_tree, 0, 64, shadow_core_vao, shadow_tree_inst_vbo);
    make_shadow_vao(rock_voronoi, 0, 64, shadow_rock_vao, shadow_rock_inst_vbo);
    auto make_shared_shadow = [](const StaticInstancedMesh& base, GLuint& out_vao) {
        glGenVertexArrays(1, &out_vao);
        glBindVertexArray(out_vao);
        glBindBuffer(GL_ARRAY_BUFFER, base.vbo);
        glEnableVertexAttribArray(0); glVertexAttribPointer(0, 4, GL_HALF_FLOAT, GL_FALSE, sizeof(QuantVertex20), reinterpret_cast<void*>(0));
        glEnableVertexAttribArray(3); glVertexAttribIPointer(3, 4, GL_UNSIGNED_BYTE, sizeof(QuantVertex20), reinterpret_cast<void*>(16));
        glBindBuffer(GL_ARRAY_BUFFER, base.inst_vbo);
        glEnableVertexAttribArray(4); glVertexAttribPointer(4, 4, GL_FLOAT, GL_FALSE, 16, reinterpret_cast<void*>(0)); glVertexAttribDivisor(4, 1);
        glBindBuffer(GL_ELEMENT_ARRAY_BUFFER, base.ibo);
        glBindVertexArray(0);
    };
    make_shared_shadow(watchtower_mesh, shadow_tower_vao);
    make_shared_shadow(bridge_mesh, shadow_bridge_vao);
    make_shared_shadow(cabin_mesh, shadow_cabin_vao);
    make_shared_shadow(village_mesh, shadow_village_vao);

    // 10. First-Person Double-Barrel Shotgun (100% smooth-normal cylinders & elliptical lofts, ZERO cuboids!)
    {
        RawBuilder m;
        // Smooth tapered cylinder between p0 and p1 with optional end caps
        auto cyl = [&](Vec3 p0, Vec3 p1, float r0, float r1, int sides, uint8_t mat,
                       float rough, float sss, float ao0, float ao1, bool cap0, bool cap1) {
            Vec3 d = p1 - p0;
            float len = len3(d);
            if (len < 1e-5f) return;
            Vec3 fwd = d * (1.0f / len);
            Vec3 ref = (std::abs(fwd.y) > 0.92f) ? Vec3{0.0f, 0.0f, 1.0f} : Vec3{0.0f, 1.0f, 0.0f};
            Vec3 right = normalize3(cross3(fwd, ref));
            Vec3 up = cross3(right, fwd);
            float slope = (r0 - r1) / len;
            std::vector<uint16_t> a0(sides + 1), a1(sides + 1);
            for (int s = 0; s <= sides; ++s) {
                float ang = static_cast<float>(s) / static_cast<float>(sides) * 6.2831853f;
                float ca = std::cos(ang), sa = std::sin(ang);
                Vec3 rad = right * ca + up * sa;
                Vec3 n = normalize3(rad + fwd * slope);
                float u = static_cast<float>(s) / static_cast<float>(sides) * 2.0f;
                a0[s] = m.push(p0 + rad * r0, ao0, n, rough, {u, 0.0f}, mat, sss);
                a1[s] = m.push(p1 + rad * r1, ao1, n, rough, {u, clampf(len * 4.0f, 0.1f, 3.0f)}, mat, sss);
            }
            for (int s = 0; s < sides; ++s) {
                m.tri(a0[s], a1[s], a0[s + 1]);
                m.tri(a0[s + 1], a1[s], a1[s + 1]);
            }
            if (cap0) {
                uint16_t c = m.push(p0, ao0 * 0.85f, fwd * -1.0f, rough, {0.5f, 0.5f}, mat, sss);
                for (int s = 0; s < sides; ++s) m.tri(c, a0[s], a0[s + 1]);
            }
            if (cap1) {
                uint16_t c = m.push(p1, ao1 * 0.85f, fwd, rough, {0.5f, 0.5f}, mat, sss);
                for (int s = 0; s < sides; ++s) m.tri(c, a1[s + 1], a1[s]);
            }
        };
        // Smooth lofted elliptical profile along Z (for sculpted receiver, fore-end, grip & buttstock!)
        struct Ring { float z, cy, rx, ry, ao; };
        auto loft_ell = [&](const std::vector<Ring>& rings, int sides, uint8_t mat, float rough, float sss, bool cap_back, bool cap_front) {
            int nr = static_cast<int>(rings.size());
            std::vector<uint16_t> idx(nr * (sides + 1));
            for (int i = 0; i < nr; ++i) {
                const auto& r = rings[i];
                float dz_prev = (i > 0) ? (r.z - rings[i - 1].z) : (rings[1].z - r.z);
                float dy_prev = (i > 0) ? (r.cy - rings[i - 1].cy) : (rings[1].cy - r.cy);
                Vec3 tang = normalize3({0.0f, dy_prev, dz_prev});
                for (int s = 0; s <= sides; ++s) {
                    float ang = static_cast<float>(s) / static_cast<float>(sides) * 6.2831853f;
                    float ca = std::cos(ang), sa = std::sin(ang);
                    Vec3 p{r.rx * ca, r.cy + r.ry * sa, r.z};
                    Vec3 rad = normalize3({ca / std::max(0.001f, r.rx), sa / std::max(0.001f, r.ry), 0.0f});
                    // Blend radial normal slightly against spine slope for clean longitudinal shading
                    Vec3 n = normalize3(rad - tang * dot3(rad, tang));
                    float u = static_cast<float>(s) / static_cast<float>(sides) * 2.0f;
                    float v = (r.z - rings[0].z) * 3.5f;
                    idx[i * (sides + 1) + s] = m.push(p, r.ao, n, rough, {u, clampf(v, -3.0f, 3.0f)}, mat, sss);
                }
            }
            for (int i = 0; i < nr - 1; ++i) {
                for (int s = 0; s < sides; ++s) {
                    uint16_t b0 = idx[i * (sides + 1) + s];
                    uint16_t b1 = idx[i * (sides + 1) + s + 1];
                    uint16_t t0 = idx[(i + 1) * (sides + 1) + s];
                    uint16_t t1 = idx[(i + 1) * (sides + 1) + s + 1];
                    m.tri(b0, b1, t0);
                    m.tri(b1, t1, t0);
                }
            }
            if (cap_front) {
                const auto& r = rings.front();
                uint16_t c = m.push({0.0f, r.cy, r.z}, r.ao * 0.85f, {0.0f, 0.0f, -1.0f}, rough, {0.5f, 0.5f}, mat, sss);
                for (int s = 0; s < sides; ++s) m.tri(c, idx[s + 1], idx[s]);
            }
            if (cap_back) {
                const auto& r = rings.back();
                int off = (nr - 1) * (sides + 1);
                uint16_t c = m.push({0.0f, r.cy, r.z}, r.ao * 0.85f, {0.0f, 0.0f, 1.0f}, rough, {0.5f, 0.5f}, mat, sss);
                for (int s = 0; s < sides; ++s) m.tri(c, idx[off + s], idx[off + s + 1]);
            }
        };
        // Smooth sphere helper (front brass bead sight)
        auto sphere = [&](Vec3 c, float r, int segs, uint8_t mat, float rough, float sss) {
            for (int iy = 0; iy < segs / 2; ++iy) {
                float p0 = (static_cast<float>(iy) / (segs / 2) - 0.5f) * 3.1415926f;
                float p1 = (static_cast<float>(iy + 1) / (segs / 2) - 0.5f) * 3.1415926f;
                float y0 = c.y + std::sin(p0) * r, r0 = std::cos(p0) * r;
                float y1 = c.y + std::sin(p1) * r, r1 = std::cos(p1) * r;
                cyl({c.x, y0, c.z}, {c.x, y1, c.z}, std::max(0.0004f, r0), std::max(0.0004f, r1), segs, mat, rough, sss, 0.95f, 1.0f, false, false);
            }
        };

        // --- Twin side-by-side blued steel barrels (16-sided smooth-normal cylinders) ---
        for (float sx : {-0.0155f, 0.0155f}) {
            cyl({sx, 0.0f, 0.020f},  {sx, 0.0f, -0.220f}, 0.0148f, 0.0138f, 16, 11, 0.18f, 0.0f, 0.85f, 0.96f, true, false);
            cyl({sx, 0.0f, -0.220f}, {sx, 0.0f, -0.555f}, 0.0138f, 0.0126f, 16, 11, 0.16f, 0.0f, 0.96f, 1.00f, false, false);
            // Flared choked muzzle lip + recessed dark hollow bore
            cyl({sx, 0.0f, -0.555f}, {sx, 0.0f, -0.585f}, 0.0126f, 0.0136f, 16, 11, 0.15f, 0.0f, 0.98f, 0.92f, false, true);
            cyl({sx, 0.0f, -0.586f}, {sx, 0.0f, -0.540f}, 0.0098f, 0.0094f, 12, 11, 0.92f, -0.5f, 0.30f, 0.12f, true, true);
            // Twin brass shell rims peeking cleanly at the breech seam (capped solid!)
            cyl({sx, 0.0f, 0.014f},  {sx, 0.0f, 0.032f},  0.0146f, 0.0146f, 12, 11, 0.16f, 0.8f, 0.90f, 0.95f, true, true);
        }
        // Center raised barrel sight rib + brass front bead sight
        cyl({0.0f, 0.0122f, 0.015f}, {0.0f, 0.0112f, -0.578f}, 0.0056f, 0.0046f, 10, 11, 0.20f, 0.0f, 0.92f, 1.0f, true, true);
        sphere({0.0f, 0.0185f, -0.562f}, 0.0036f, 10, 11, 0.12f, 0.8f);
        // Under-rib joining both barrels forward of the fore-end
        cyl({0.0f, -0.0105f, -0.240f}, {0.0f, -0.0098f, -0.565f}, 0.0050f, 0.0042f, 10, 11, 0.24f, 0.0f, 0.72f, 0.82f, true, true);

        // Rounded steel barrel band / lug clamping both barrels
        loft_ell({
            {-0.185f, -0.002f, 0.0315f, 0.0180f, 0.85f},
            {-0.168f, -0.002f, 0.0322f, 0.0186f, 0.94f},
            {-0.152f, -0.002f, 0.0315f, 0.0180f, 0.85f},
        }, 16, 11, 0.19f, 0.0f, true, true);

        // --- Contoured break-action steel receiver (smooth elliptical loft overlapping breech & grip seamlessly) ---
        loft_ell({
            {0.012f, -0.002f, 0.0315f, 0.0205f, 0.88f},
            {0.035f, -0.002f, 0.0325f, 0.0222f, 0.98f},
            {0.072f, -0.004f, 0.0312f, 0.0212f, 0.96f},
            {0.108f, -0.009f, 0.0272f, 0.0188f, 0.90f},
            {0.142f, -0.021f, 0.0215f, 0.0175f, 0.82f},
        }, 16, 11, 0.17f, 0.0f, true, true);

        // Sculpted top break-action locking lever (swept slightly right)
        cyl({0.0f, 0.019f, 0.056f}, {0.004f, 0.024f, 0.095f}, 0.0068f, 0.0052f, 10, 11, 0.16f, 0.0f, 0.92f, 1.0f, true, false);
        cyl({0.004f, 0.024f, 0.095f}, {0.011f, 0.022f, 0.124f}, 0.0052f, 0.0064f, 10, 11, 0.15f, 0.0f, 1.0f, 0.96f, false, true);

        // Twin curved side hammers (swept steel cylinders)
        for (float sx : {-0.023f, 0.023f}) {
            cyl({sx, 0.006f, 0.072f}, {sx * 1.08f, 0.026f, 0.088f}, 0.0046f, 0.0038f, 8, 11, 0.20f, 0.0f, 0.88f, 0.98f, true, false);
            cyl({sx * 1.08f, 0.026f, 0.088f}, {sx * 1.12f, 0.032f, 0.104f}, 0.0038f, 0.0048f, 8, 11, 0.18f, 0.0f, 0.98f, 0.95f, false, true);
        }

        // Smooth curved steel trigger guard loop + twin brass triggers
        const Vec3 tg[] = {
            {0.0f, -0.021f, 0.048f}, {0.0f, -0.036f, 0.062f}, {0.0f, -0.046f, 0.088f},
            {0.0f, -0.047f, 0.118f}, {0.0f, -0.040f, 0.142f}, {0.0f, -0.028f, 0.158f}
        };
        for (int i = 0; i < 5; ++i) {
            cyl(tg[i], tg[i + 1], 0.0034f, 0.0034f, 8, 11, 0.20f, 0.0f, 0.78f, 0.86f, i == 0, i == 4);
        }
        cyl({-0.0045f, -0.021f, 0.088f}, {-0.0045f, -0.039f, 0.098f}, 0.0022f, 0.0018f, 8, 11, 0.16f, 0.8f, 0.90f, 0.98f, true, true);
        cyl({ 0.0045f, -0.021f, 0.098f}, { 0.0045f, -0.039f, 0.108f}, 0.0022f, 0.0018f, 8, 11, 0.16f, 0.8f, 0.90f, 0.98f, true, true);

        // --- Sculpted walnut fore-end (smooth tapered elliptical tube cradling barrels) ---
        loft_ell({
            {-0.268f, -0.009f, 0.015f, 0.012f, 0.78f},
            {-0.235f, -0.011f, 0.028f, 0.018f, 0.90f},
            {-0.160f, -0.012f, 0.033f, 0.021f, 0.96f},
            {-0.060f, -0.012f, 0.033f, 0.022f, 0.94f},
            { 0.014f, -0.010f, 0.031f, 0.020f, 0.84f},
        }, 14, 9, 0.44f, 0.22f, true, true);

        // --- Sculpted walnut pistol grip & buttstock (continuous smooth elliptical loft) ---
        loft_ell({
            {0.105f, -0.011f, 0.025f, 0.018f, 0.86f},
            {0.145f, -0.024f, 0.021f, 0.020f, 0.92f},
            {0.188f, -0.044f, 0.019f, 0.022f, 0.96f},
            {0.235f, -0.056f, 0.020f, 0.028f, 0.95f},
            {0.310f, -0.068f, 0.022f, 0.042f, 0.94f},
            {0.400f, -0.082f, 0.023f, 0.056f, 0.92f},
            {0.460f, -0.092f, 0.024f, 0.062f, 0.88f},
        }, 14, 9, 0.42f, 0.24f, true, false);
        // Contoured matte-black recoil pad cap
        loft_ell({
            {0.460f, -0.092f, 0.0245f, 0.0625f, 0.72f},
            {0.482f, -0.095f, 0.0240f, 0.0615f, 0.65f},
        }, 14, 11, 0.88f, -0.5f, true, true);

        shotgun_mesh = upload_inst_mesh(m, 1);
    }
}

void MeshArchetypeStore::destroy_gl() {
    terrain_batch.destroy();
    horizon_batch.destroy();
    terrain_sectors.clear(); horizon_wedges.clear();
    river_strip.destroy();
    trunk_sdf.destroy(); lod0_trunk_3d.destroy(); lod0_core.destroy(); lod0_twig_card.destroy(); lod1_crown.destroy(); shadow_tree.destroy();
    lod2_spire.destroy(); rock_voronoi.destroy(); camp_bevel.destroy(); watchtower_mesh.destroy(); cabin_mesh.destroy();
    window_board_mesh.destroy(); marker_mesh.destroy(); carcass_mesh.destroy(); survivor_mesh.destroy(); bridge_mesh.destroy(); water_disc.destroy();
    contact_decal.destroy(); footprint_decal.destroy(); weather_shafts.destroy(); shotgun_mesh.destroy();
    if (grass_vao) { glDeleteVertexArrays(1, &grass_vao); grass_vao = 0; }
    if (grass_vbo) { glDeleteBuffers(1, &grass_vbo); grass_vbo = 0; }
    if (grass_inst_vbo) { glDeleteBuffers(1, &grass_inst_vbo); grass_inst_vbo = 0; }
    if (grass_ibo) { glDeleteBuffers(1, &grass_ibo); grass_ibo = 0; }
    if (shadow_core_vao) { glDeleteVertexArrays(1, &shadow_core_vao); shadow_core_vao = 0; }
    if (shadow_rock_vao) { glDeleteVertexArrays(1, &shadow_rock_vao); shadow_rock_vao = 0; }
    if (shadow_tower_vao) { glDeleteVertexArrays(1, &shadow_tower_vao); shadow_tower_vao = 0; }
    if (shadow_bridge_vao) { glDeleteVertexArrays(1, &shadow_bridge_vao); shadow_bridge_vao = 0; }
    village_mesh.destroy();
    if (shadow_village_vao) { glDeleteVertexArrays(1, &shadow_village_vao); shadow_village_vao = 0; }
    if (shadow_cabin_vao) { glDeleteVertexArrays(1, &shadow_cabin_vao); shadow_cabin_vao = 0; }
    if (shadow_tree_inst_vbo) { glDeleteBuffers(1, &shadow_tree_inst_vbo); shadow_tree_inst_vbo = 0; }
    if (shadow_rock_inst_vbo) { glDeleteBuffers(1, &shadow_rock_inst_vbo); shadow_rock_inst_vbo = 0; }
}

} // namespace taiga
