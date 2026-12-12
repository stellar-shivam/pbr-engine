#include "render/mesh_archetypes.hpp"
#include <cmath>

namespace taiga {

void StaticInstancedMesh::destroy() {
    if (vao) { glDeleteVertexArrays(1, &vao); vao = 0; }
    if (vbo) { glDeleteBuffers(1, &vbo); vbo = 0; }
    if (inst_vbo) { glDeleteBuffers(1, &inst_vbo); inst_vbo = 0; }
    if (ibo) { glDeleteBuffers(1, &ibo); ibo = 0; }
}
void TerrainSectorMesh::destroy() {
    if (vao) { glDeleteVertexArrays(1, &vao); vao = 0; }
    if (vbo) { glDeleteBuffers(1, &vbo); vbo = 0; }
    if (ibo) { glDeleteBuffers(1, &ibo); ibo = 0; }
}
void HorizonWedgeMesh::destroy() {
    if (vao) { glDeleteVertexArrays(1, &vao); vao = 0; }
    if (vbo) { glDeleteBuffers(1, &vbo); vbo = 0; }
    if (ibo) { glDeleteBuffers(1, &ibo); ibo = 0; }
}

namespace {
struct RawBuilder {
    std::vector<QuantVertex20> verts;
    std::vector<uint16_t> indices;
    uint32_t tris = 0;

    uint16_t push(Vec3 p, float ao, Vec3 n, float rough, Vec2 uv_in, uint8_t mat_id, float sss_wet, uint8_t rim_flag = 0) {
        QuantVertex20 v{};
        v.pos_ao[0] = float_to_half(p.x);
        v.pos_ao[1] = float_to_half(p.y);
        v.pos_ao[2] = float_to_half(p.z);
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

StaticInstancedMesh upload_inst_mesh(const RawBuilder& b, uint32_t max_insts) {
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

void add_bevel_box(RawBuilder& m, Vec3 c, Vec3 h, float yaw, uint8_t mat, float ao_enclosure) {
    float ca = std::cos(yaw), sa = std::sin(yaw);
    float ix = h.x, iy = h.y, iz = h.z;
    const float pts[24][3] = {
        {-ix,-iy,h.z},{ix,-iy,h.z},{ix,iy,h.z},{-ix,iy,h.z}, {-ix,-iy,-h.z},{ix,-iy,-h.z},{ix,iy,-h.z},{-ix,iy,-h.z},
        {h.x,-iy,-iz},{h.x,-iy,iz},{h.x,iy,iz},{h.x,iy,-iz}, {-h.x,-iy,-iz},{-h.x,-iy,iz},{-h.x,iy,iz},{-h.x,iy,-iz},
        {-ix,h.y,-iz},{ix,h.y,-iz},{ix,h.y,iz},{-ix,h.y,iz}, {-ix,-h.y,-iz},{ix,-h.y,-iz},{ix,-h.y,iz},{-ix,-h.y,iz}
    };
    const float nrms[6][3] = {{0,0,1},{0,0,-1},{1,0,0},{-1,0,0},{0,1,0},{0,-1,0}};
    uint16_t b = static_cast<uint16_t>(m.verts.size());
    bool vertical_post = (h.y > h.x * 2.0f && h.y > h.z * 2.0f);
    for (int i = 0; i < 24; ++i) {
        int f = i / 4;
        Vec3 wp{c.x + pts[i][0] * ca - pts[i][2] * sa, c.y + pts[i][1], c.z + pts[i][0] * sa + pts[i][2] * ca};
        Vec3 wn{nrms[f][0] * ca - nrms[f][2] * sa, nrms[f][1], nrms[f][0] * sa + nrms[f][2] * ca};
        float crease_ao = (pts[i][1] < 0.0f ? 0.34f : 0.94f) * ao_enclosure;
        float fu = (f < 2) ? pts[i][0] : ((f < 4) ? pts[i][2] : pts[i][0]);
        float fv = (f < 4) ? pts[i][1] : pts[i][2];
        Vec2 buv = vertical_post
            ? Vec2{clampf(fv * 0.45f, -7.0f, 7.0f), clampf(fu * 0.90f + 0.12f, -7.0f, 7.0f)}
            : Vec2{clampf(fu * 0.65f, -7.0f, 7.0f), clampf(fv * 0.65f, -7.0f, 7.0f)};
        m.push(wp, crease_ao, wn, mat == 11 ? 0.30f : 0.86f, buv, mat, mat == 9 ? 0.20f : 0.0f);
    }
    for (int f = 0; f < 6; ++f) {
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

void MeshArchetypeStore::init_gl() {
    // 1. 20 Concentric Square Clipmap Terrain Quadrant Sectors (seamlessly out to 360m radius!)
    struct LvSpec { float step; int r_in; int r_out; };
    constexpr LvSpec kLevels[5] = {{1.0f, 0, 16}, {2.0f, 16, 48}, {4.0f, 48, 112}, {8.0f, 112, 224}, {16.0f, 224, 384}};
    constexpr int kQuads[4][2] = {{-1, -1}, {1, -1}, {-1, 1}, {1, 1}};
    for (int l = 0; l < 5; ++l) {
        int half_c = static_cast<int>(kLevels[l].r_out / kLevels[l].step);
        int inner_c = static_cast<int>(kLevels[l].r_in / kLevels[l].step);
        int N = half_c + 1;
        for (int q = 0; q < 4; ++q) {
            RawBuilder m;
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
            ts.tris = m.tris; ts.index_count = static_cast<GLsizei>(m.indices.size());
            glGenVertexArrays(1, &ts.vao); glBindVertexArray(ts.vao);
            glGenBuffers(1, &ts.vbo); glBindBuffer(GL_ARRAY_BUFFER, ts.vbo);
            glBufferData(GL_ARRAY_BUFFER, m.verts.size() * sizeof(QuantVertex20), m.verts.data(), GL_STATIC_DRAW);
            glEnableVertexAttribArray(0); glVertexAttribPointer(0, 4, GL_HALF_FLOAT, GL_FALSE, sizeof(QuantVertex20), reinterpret_cast<void*>(0));
            glEnableVertexAttribArray(1); glVertexAttribPointer(1, 4, GL_BYTE, GL_TRUE, sizeof(QuantVertex20), reinterpret_cast<void*>(8));
            glEnableVertexAttribArray(2); glVertexAttribPointer(2, 2, GL_UNSIGNED_SHORT, GL_TRUE, sizeof(QuantVertex20), reinterpret_cast<void*>(12));
            glEnableVertexAttribArray(3); glVertexAttribIPointer(3, 4, GL_UNSIGNED_BYTE, sizeof(QuantVertex20), reinterpret_cast<void*>(16));
            glGenBuffers(1, &ts.ibo); glBindBuffer(GL_ELEMENT_ARRAY_BUFFER, ts.ibo);
            glBufferData(GL_ELEMENT_ARRAY_BUFFER, m.indices.size() * sizeof(uint16_t), m.indices.data(), GL_STATIC_DRAW);
            glBindVertexArray(0);
            terrain_sectors.push_back(ts);
        }
    }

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
        constexpr float kRingR[5] = {0.036f, 0.019f, 0.015f, 0.012f, 0.007f};
        for (int r = 0; r < 5; ++r) {
            float ao = (r == 0) ? 0.20f : (0.58f + kRingY[r] * 0.38f);
            for (int s = 0; s <= 6; ++s) {
                float a = (static_cast<float>(s) / 6.0f) * 6.2831853f;
                float flute = (r == 0) ? (1.0f + 0.34f * std::cos(a * 3.0f)) : 1.0f;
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

    // 3. Opaque LOD0 Tall Scots-Pine Whorls (trunks visible beneath 0.35H + staggered frosty conical tiers!)
    {
        RawBuilder m;
        for (int t = 0; t < 8; ++t) {
            float f = static_cast<float>(t) / 7.0f;
            float y_edge = 0.34f + f * 0.58f;
            float cone_r = 0.128f * std::pow(1.0f - 0.80f * f, 0.88f) + 0.016f;
            float tier_h = 0.142f * (1.0f - 0.24f * f);
            float droop = 0.034f * (1.0f - 0.45f * f);
            float ao_in = 0.14f + 0.16f * f;
            float ao_out = 0.68f + 0.32f * f;
            add_conical_pine_tier(m, y_edge, cone_r, tier_h, droop, t * 0.52f, 7, ao_in, ao_out, 500 + t * 17, 2, true);
        }
        // Crisp pointed conifer leader spire overlapped tightly over upper tiers (zero gap from below!)
        uint16_t sp_tip = m.push({0.0f, 1.05f, 0.0f}, 1.00f, {0.0f, 1.0f, 0.0f}, 0.86f, {0.0f, 0.0f}, 2, 0.90f);
        uint16_t sp_ring[6];
        for (int s = 0; s < 6; ++s) {
            float a = (static_cast<float>(s) / 6.0f) * 6.2831853f;
            float rx = std::cos(a) * 0.036f, rz = std::sin(a) * 0.036f;
            sp_ring[s] = m.push({rx, 0.87f, rz}, 0.52f,
                                normalize3({std::cos(a), 0.72f, std::sin(a)}), 0.88f, {rx * 22.0f, rz * 22.0f}, 2, 0.48f);
        }
        for (int s = 0; s < 6; ++s) m.tri(sp_tip, sp_ring[(s + 1) % 6], sp_ring[s]);
        lod0_core = upload_inst_mesh(m, 1024);
    }

    // 4. 0-17.5m Frosted Layered Conifer Bough V-Sprays (tucked cleanly inside outer cone tips -> zero floating loose fronds!)
    {
        RawBuilder m;
        for (int b = 0; b < 18; ++b) {
            float bf = static_cast<float>(b) / 17.0f, wy = 0.37f + bf * 0.56f, ang = b * 2.3999632f + 0.35f;
            float cone_r = 0.128f * std::pow(1.0f - 0.82f * bf, 0.88f) + 0.014f;
            float reach = (bf > 0.90f) ? 0.005f : cone_r * (0.48f + (b & 1) * 0.12f);
            float card_w = (0.015f + 0.020f * (1.0f - bf * 0.65f));
            float card_l = (0.018f + 0.024f * (1.0f - bf * 0.65f));
            Vec3 base{std::cos(ang) * reach, wy - 0.014f, std::sin(ang) * reach};
            Vec3 n = normalize3({std::cos(ang) * 0.72f, 0.69f, std::sin(ang) * 0.72f});
            for (int card = 0; card < 2; ++card) {
                float ca = ang + (card == 0 ? -0.48f : 0.48f);
                Vec3 right{-std::sin(ca) * card_w, card == 0 ? 0.013f : -0.013f, std::cos(ca) * card_w};
                Vec3 up{std::cos(ang) * card_l, -0.016f + bf * 0.022f, std::sin(ang) * card_l};
                uint16_t s0 = static_cast<uint16_t>(m.verts.size());
                float ao_base = 0.14f + bf * 0.18f;
                float ao_tip  = 0.78f + bf * 0.22f;
                m.push(base, ao_base, n, 0.86f, {0.50f, 0.96f}, 16, 0.22f);
                m.push(base - right * 0.85f + up * 0.30f, ao_base + 0.20f, n, 0.85f, {0.10f, 0.66f}, 16, 0.44f);
                m.push(base - right * 0.72f + up * 0.75f, ao_tip  * 0.88f, n, 0.85f, {0.16f, 0.24f}, 16, 0.76f);
                m.push(base + up * 1.0f, ao_tip, n, 0.82f, {0.50f, 0.04f}, 16, 0.94f);
                m.push(base + right * 0.72f + up * 0.75f, ao_tip  * 0.88f, n, 0.85f, {0.84f, 0.24f}, 16, 0.76f);
                m.push(base + right * 0.85f + up * 0.30f, ao_base + 0.20f, n, 0.85f, {0.90f, 0.66f}, 16, 0.44f);
                m.tri(s0, s0+1, s0+2); m.tri(s0, s0+2, s0+3); m.tri(s0, s0+3, s0+4); m.tri(s0, s0+4, s0+5);
            }
        }
        lod0_twig_card = upload_inst_mesh(m, 512);
    }

    // 5. Crisp Conical LOD1 Pine Tiers + Grounded LOD2 Spire (with base trunk+skirt to -0.18 -> ZERO floating far trees!)
    {
        RawBuilder m;
        for (int t = 0; t < 4; ++t) {
            float f = static_cast<float>(t) / 3.0f;
            float y_edge = 0.34f + f * 0.56f;
            float cone_r = 0.130f * std::pow(1.0f - 0.78f * f, 0.88f) + 0.017f;
            float tier_h = 0.195f * (1.0f - 0.22f * f);
            float droop = 0.034f * (1.0f - 0.45f * f);
            add_conical_pine_tier(m, y_edge, cone_r, tier_h, droop, t * 0.55f, 5, 0.16f + 0.14f * f, 0.68f + 0.32f * f, 900 + t * 13, 2, false);
        }
        uint16_t sp_tip = m.push({0.0f, 1.05f, 0.0f}, 1.00f, {0.0f, 1.0f, 0.0f}, 0.88f, {0.0f, 0.0f}, 2, 0.90f);
        uint16_t sp_ring[5];
        for (int s = 0; s < 5; ++s) {
            float a = (static_cast<float>(s) / 5.0f) * 6.2831853f;
            float rx = std::cos(a) * 0.036f, rz = std::sin(a) * 0.036f;
            sp_ring[s] = m.push({rx, 0.86f, rz}, 0.48f,
                                normalize3({std::cos(a), 0.72f, std::sin(a)}), 0.88f, {rx * 22.0f, rz * 22.0f}, 2, 0.44f);
        }
        for (int s = 0; s < 5; ++s) m.tri(sp_tip, sp_ring[(s + 1) % 5], sp_ring[s]);
        lod1_crown = upload_inst_mesh(m, 2048);
    }
    // 5B. Crisp 1-Triangle-Per-Face Single-Cone Shadow Canopy (4 tris total -> ultra-clean pine shadow silhouettes!)
    {
        RawBuilder m;
        uint16_t tip = m.push({0.0f, 1.04f, 0.0f}, 1.0f, {0.0f, 1.0f, 0.0f}, 0.88f, {0.5f, 0.1f}, 2, 0.90f);
        for (int s = 0; s < 4; ++s) {
            float a = (static_cast<float>(s) / 4.0f) * 6.2831853f + 0.35f;
            m.push({std::cos(a) * 0.132f, 0.28f, std::sin(a) * 0.132f}, 0.25f,
                   normalize3({std::cos(a), 0.35f, std::sin(a)}), 0.88f, {s * 0.25f, 0.9f}, 2, 0.35f);
        }
        for (int s = 0; s < 4; ++s) m.tri(tip, 1 + ((s + 1) & 3), 1 + s);
        shadow_crown_cone = upload_inst_mesh(m, 64);
    }
    {
        RawBuilder m;
        // Ground-anchored lower trunk + 3 conical pine tiers -> ZERO floating & matches LOD1 green silhouette!
        {
            uint16_t b = static_cast<uint16_t>(m.verts.size());
            m.push({0.0f, 0.56f, 0.0f}, 0.28f, {0.0f, 0.4f, 0.0f}, 0.92f, {0.5f, 0.1f}, 8, 0.05f);
            for (int s = 0; s < 4; ++s) {
                float a = (static_cast<float>(s) / 4.0f) * 6.283185f + 0.25f;
                m.push({std::cos(a) * 0.024f, -0.18f, std::sin(a) * 0.024f}, 0.18f, {std::cos(a), 0.1f, std::sin(a)}, 0.94f, {0.5f, 0.9f}, 8, 0.02f);
            }
            for (int s = 0; s < 4; ++s) m.tri(b, b + 1 + ((s + 1) & 3), b + 1 + s);
        }
        for (int tier = 0; tier < 3; ++tier) {
            uint16_t b = static_cast<uint16_t>(m.verts.size());
            float y0 = 0.34f + tier * 0.22f, yt = 0.62f + tier * 0.21f, rad = 0.122f * (1.0f - tier * 0.26f);
            m.push({0, yt, 0}, 0.95f, {0, 0.9f, 0.2f}, 0.9f, {0.5f, 0.1f}, 8, 0.85f);
            for (int s = 0; s < 4; ++s) {
                float a = (static_cast<float>(s) / 4.0f) * 6.283185f + tier * 0.52f;
                m.push({std::cos(a) * rad, y0, std::sin(a) * rad}, 0.28f, {std::cos(a)*0.8f, 0.4f, std::sin(a)*0.8f}, 0.9f, {s*0.25f, 0.88f}, 8, 0.30f);
            }
            for (int s = 0; s < 4; ++s) m.tri(b, b + 1 + ((s + 1) & 3), b + 1 + s);
        }
        lod2_spire = upload_inst_mesh(m, 2048);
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
            float x = dx, y = dy * 0.76f, z = dz;
            float n = (fbm2(dx * 2.4f + 3.1f, dz * 2.4f - 1.7f, 2) - 0.5f) * 0.22f;
            x *= (1.0f + n); z *= (1.0f + n);
            for (const auto& p : planes) {
                float d = x * p.x + y * p.y + z * p.z;
                if (d > p.w) { x -= (d - p.w) * p.x; y -= (d - p.w) * p.y; z -= (d - p.w) * p.z; }
            }
            return {x, y + 0.30f, z};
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
                return m.push(p, ao, n, 0.84f, {u, v}, 1, clampf((n.y - 0.28f) * 2.2f, 0.0f, 1.0f) * 0.92f);
            };
            uint16_t i0 = p3(a), i1 = p3(b), i2 = p3(c);
            m.tri(i0, i1, i2);
        };
        Vec3 vT = shape_rv(0.08f, 1.0f, -0.05f), vB = shape_rv(0.0f, -0.55f, 0.0f);
        Vec3 mid[6], eq[12], sk[6];
        for (int s = 0; s < 6; ++s) {
            float a = (static_cast<float>(s) / 6.0f) * 6.283185f;
            mid[s] = shape_rv(std::cos(a) * 0.58f, 0.62f + (s & 1) * 0.08f, std::sin(a) * 0.58f);
            sk[s]  = shape_rv(std::cos(a + 0.15f) * 0.92f, -0.25f, std::sin(a + 0.15f) * 0.92f);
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
        // Organic 9-stone hearth ring (staggered sizes, heights & tilt!)
        for (int s = 0; s < 9; ++s) {
            float sa = static_cast<float>(s) / 9.0f * 6.283185f + hash2u(s, 3) * 0.22f;
            float rad = 0.44f + (hash2u(s, 11) - 0.5f) * 0.08f;
            float rx = 0.095f + hash2u(s, 19) * 0.045f;
            float ry = 0.062f + hash2u(s, 29) * 0.032f;
            float rz = 0.088f + hash2u(s, 41) * 0.042f;
            add_bevel({std::cos(sa) * rad, 0.04f + ry * 0.35f, std::sin(sa) * rad}, {rx, ry, rz}, sa + 0.35f, 1, 0.74f);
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

        // 3 slender lashed timber tripod stakes + hanging cast-iron kettle over coals
        Vec3 apex{0.0f, 1.32f, 0.0f};
        for (int p = 0; p < 3; ++p) {
            float pa = static_cast<float>(p) * 2.0943951f + 0.42f;
            add_beam(m, {std::cos(pa) * 0.76f, -0.04f, std::sin(pa) * 0.76f}, apex, 0.024f, 0.024f, 9, 0.82f);
        }
        add_beam(m, {0.0f, 1.28f, 0.0f}, {0.0f, 0.66f, 0.0f}, 0.012f, 0.012f, 11, 0.90f); // Iron suspension chain rod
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

        // Braced timber lantern post + wrought iron bracket + warm lantern cage
        add_bevel({-0.68f, 0.96f, 0.56f}, {0.075f, 0.98f, 0.075f}, 0.15f, 9, 0.88f);
        add_beam(m, {-0.68f, 1.38f, 0.56f}, {-0.40f, 1.82f, 0.52f}, 0.030f, 0.030f, 9, 0.85f);
        add_bevel({-0.50f, 1.84f, 0.52f}, {0.26f, 0.035f, 0.038f}, 0.15f, 11, 1.0f);
        add_bevel({-0.32f, 1.72f, 0.50f}, {0.11f, 0.025f, 0.11f}, 0.15f, 11, 1.0f);
        add_bevel({-0.32f, 1.56f, 0.50f}, {0.065f, 0.095f, 0.065f}, 0.15f, 14, 1.0f);
        add_bevel({-0.32f, 1.43f, 0.50f}, {0.10f, 0.022f, 0.10f}, 0.15f, 11, 1.0f);
        camp_bevel = upload_inst_mesh(m, 256);
    }

    // 7b. Tall Walkable Wooden Fire Lookout Watchtower (Stone Piers + X-Braced Framing + 5 Flights + Panorama Deck + Hipped Roof!)
    {
        RawBuilder m;
        constexpr float kCorners[4][2] = {{-2.05f, -2.05f}, {2.05f, -2.05f}, {2.05f, 2.05f}, {-2.05f, 2.05f}};
        for (const auto& cp : kCorners) {
            add_bevel_box(m, {cp[0], -0.15f, cp[1]}, {0.34f, 0.55f, 0.34f}, 0.0f, 1, 0.82f);  // Embedded stone pier
            add_bevel_box(m, {cp[0],  6.78f, cp[1]}, {0.16f, 6.48f, 0.16f}, 0.0f, 9, 0.88f);  // Heavy corner post
            add_bevel_box(m, {cp[0], 14.70f, cp[1]}, {0.13f, 1.50f, 0.13f}, 0.0f, 9, 0.90f);  // Upper cabin post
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
        // Stone foundation piers & hearth pad
        add_bevel_box(m, {0.0f, -0.05f, 0.0f}, {3.05f, 0.36f, 2.55f}, 0.0f, 1, 0.85f);
        add_bevel_box(m, {-0.10f, -0.08f, -2.75f}, {1.25f, 0.24f, 0.42f}, 0.0f, 1, 0.85f); // Front entry step
        // Cozy timber floor deck (y=0.34m)
        add_bevel_box(m, {0.0f, 0.30f, 0.0f}, {2.96f, 0.06f, 2.46f}, 0.0f, 9, 0.90f);
        // 4 sturdy corner log posts
        for (float sx : {-2.85f, 2.85f}) {
            for (float sz : {-2.35f, 2.35f}) {
                add_bevel_box(m, {sx, 1.56f, sz}, {0.14f, 1.24f, 0.14f}, 0.0f, 9, 0.85f);
            }
        }
        // Lower knee-walls + upper lintel headers preserving doorway (-Z [-0.95..0.75]) and 4 window bays!
        // Front (-Z = -2.35): left wall [-2.85..-0.95], right lower [-0.95..2.85] -> window [1.10..2.35]
        add_bevel_box(m, {-1.90f, 1.56f, -2.35f}, {0.95f, 1.22f, 0.12f}, 0.0f, 9, 0.84f);
        add_bevel_box(m, { 1.80f, 0.72f, -2.35f}, {1.05f, 0.38f, 0.12f}, 0.0f, 9, 0.84f);
        add_bevel_box(m, { 1.80f, 2.48f, -2.35f}, {1.05f, 0.30f, 0.12f}, 0.0f, 9, 0.84f);
        add_bevel_box(m, { 0.95f, 1.56f, -2.35f}, {0.16f, 1.22f, 0.12f}, 0.0f, 9, 0.84f);
        add_bevel_box(m, { 2.65f, 1.56f, -2.35f}, {0.18f, 1.22f, 0.12f}, 0.0f, 9, 0.84f);
        add_bevel_box(m, {-0.10f, 2.50f, -2.35f}, {0.92f, 0.28f, 0.12f}, 0.0f, 9, 0.84f); // Doorway lintel
        // Rear (+Z = +2.35) with window bay [-0.8..0.8]
        add_bevel_box(m, {-1.85f, 1.56f,  2.35f}, {1.02f, 1.22f, 0.12f}, 0.0f, 9, 0.84f);
        add_bevel_box(m, { 1.85f, 1.56f,  2.35f}, {1.02f, 1.22f, 0.12f}, 0.0f, 9, 0.84f);
        add_bevel_box(m, { 0.0f,  0.72f,  2.35f}, {0.88f, 0.38f, 0.12f}, 0.0f, 9, 0.84f);
        add_bevel_box(m, { 0.0f,  2.48f,  2.35f}, {0.88f, 0.30f, 0.12f}, 0.0f, 9, 0.84f);
        // West (-X = -2.85) & East (+X = +2.85) walls each with center window bay [-0.75..0.75]
        for (float sx : {-2.85f, 2.85f}) {
            add_bevel_box(m, {sx, 1.56f, -1.55f}, {0.12f, 1.22f, 0.82f}, 0.0f, 9, 0.84f);
            add_bevel_box(m, {sx, 1.56f,  1.55f}, {0.12f, 1.22f, 0.82f}, 0.0f, 9, 0.84f);
            add_bevel_box(m, {sx, 0.72f,  0.0f},  {0.12f, 0.38f, 0.78f}, 0.0f, 9, 0.84f);
            add_bevel_box(m, {sx, 2.48f,  0.0f},  {0.12f, 0.30f, 0.78f}, 0.0f, 9, 0.84f);
        }
        // Steep Snow-Dusted Timber Roof + Gable Triangles
        for (float side : {-1.0f, 1.0f}) {
            Vec3 e0{-3.45f, 2.66f, side * 2.95f}, e1{3.45f, 2.66f, side * 2.95f};
            Vec3 r1{3.45f, 4.42f, 0.0f},         r0{-3.45f, 4.42f, 0.0f};
            Vec3 nT = normalize3({0.0f, 2.95f, side * 1.76f});
            Vec3 nB = nT * -1.0f;
            uint16_t t0 = m.push(e0, 0.92f, nT, 0.80f, {0,0}, 3, 0.35f);
            uint16_t t1 = m.push(e1, 0.92f, nT, 0.80f, {4,0}, 3, 0.35f);
            uint16_t t2 = m.push(r1, 0.98f, nT, 0.80f, {4,2}, 3, 0.45f);
            uint16_t t3 = m.push(r0, 0.98f, nT, 0.80f, {0,2}, 3, 0.45f);
            if (side > 0.0f) { m.tri(t0, t1, t2); m.tri(t0, t2, t3); }
            else             { m.tri(t0, t2, t1); m.tri(t0, t3, t2); }
            uint16_t b0 = m.push(e0 + Vec3{0,-0.12f,0}, 0.45f, nB, 0.82f, {0,0}, 9, 0.0f);
            uint16_t b1 = m.push(e1 + Vec3{0,-0.12f,0}, 0.45f, nB, 0.82f, {4,0}, 9, 0.0f);
            uint16_t b2 = m.push(r1 + Vec3{0,-0.12f,0}, 0.45f, nB, 0.82f, {4,2}, 9, 0.0f);
            uint16_t b3 = m.push(r0 + Vec3{0,-0.12f,0}, 0.45f, nB, 0.82f, {0,2}, 9, 0.0f);
            if (side > 0.0f) { m.tri(b0, b2, b1); m.tri(b0, b3, b2); }
            else             { m.tri(b0, b1, b2); m.tri(b0, b2, b3); }
        }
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
    }

    // 7b-3. Window Barricade Planks (up to 8 instanced window shutters + pine resin/spear rack markers)
    {
        RawBuilder m;
        for (float py : {-0.26f, 0.0f, 0.26f}) {
            add_bevel_box(m, {0.0f, py, 0.0f}, {0.76f, 0.095f, 0.045f}, 0.0f, 9, 0.86f);
        }
        add_bevel_box(m, {-0.48f, 0.0f, 0.05f}, {0.07f, 0.42f, 0.035f}, 0.0f, 9, 0.82f);
        add_bevel_box(m, { 0.48f, 0.0f, 0.05f}, {0.07f, 0.42f, 0.035f}, 0.0f, 9, 0.82f);
        window_board_mesh = upload_inst_mesh(m, 16);
    }

    // 7b-4. Diegetic Player Trail Markers & Pine-Resin Fire Traps (stake + ember/cloth pennant)
    {
        RawBuilder m;
        add_bevel_box(m, {0.0f, 0.58f, 0.0f}, {0.045f, 0.58f, 0.045f}, 0.0f, 9, 0.85f);
        add_bevel_box(m, {0.14f, 1.02f, 0.0f}, {0.16f, 0.075f, 0.018f}, 0.0f, 14, 1.0f);
        add_bevel_box(m, {0.0f, 1.22f, 0.0f}, {0.075f, 0.095f, 0.075f}, 0.0f, 14, 1.0f);
        marker_mesh = upload_inst_mesh(m, 128);
    }

    // 7b-5. Phase 1 Uncanny Wendigo Warning Sign (Upright Stag Carcass Totem)
    {
        RawBuilder m;
        add_bevel_box(m, {0.0f, 0.85f, 0.0f}, {0.055f, 0.85f, 0.055f}, 0.0f, 0, 0.72f);
        add_bevel_box(m, {0.0f, 1.72f, 0.06f}, {0.13f, 0.11f, 0.24f}, 0.0f, 10, 0.90f); // Bleached skull head
        add_beam(m, {-0.08f, 1.82f, 0.0f}, {-0.38f, 2.38f, -0.05f}, 0.025f, 0.010f, 11, 0.90f);
        add_beam(m, { 0.08f, 1.82f, 0.0f}, { 0.38f, 2.38f, -0.05f}, 0.025f, 0.010f, 11, 0.90f);
        carcass_mesh = upload_inst_mesh(m, 32);
    }

    // 7b-6. Co-op Teammate Survivor Proxy (Warm winter parka + pack + handheld lantern, 1 instanced draw!)
    {
        RawBuilder m;
        add_bevel_box(m, {-0.11f, 0.44f, 0.0f}, {0.08f, 0.44f, 0.09f}, 0.0f, 10, 0.55f); // L leg
        add_bevel_box(m, { 0.11f, 0.44f, 0.0f}, {0.08f, 0.44f, 0.09f}, 0.0f, 10, 0.55f); // R leg
        add_bevel_box(m, {0.0f, 1.18f, 0.0f}, {0.23f, 0.34f, 0.15f}, 0.0f, 10, 0.85f);   // Winter coat torso
        add_bevel_box(m, {0.0f, 1.66f, 0.02f}, {0.13f, 0.15f, 0.13f}, 0.0f, 10, 0.92f);  // Fur-trimmed hood
        add_bevel_box(m, {0.0f, 1.22f, -0.18f}, {0.16f, 0.22f, 0.08f}, 0.0f, 9, 0.72f);  // Field backpack
        add_bevel_box(m, {0.26f, 1.05f, 0.22f}, {0.05f, 0.08f, 0.05f}, 0.0f, 14, 1.0f);  // Handheld lantern glow
        survivor_mesh = upload_inst_mesh(m, 8);
    }

    // 7c. Arched Timber Footbridge Across Winding Taiga River (grounded in stone bank abutments!)
    {
        RawBuilder m;
        auto deck_y = [](float lz) -> float {
            float u = clampf(std::abs(lz) / 9.6f, 0.0f, 1.0f);
            return 0.42f + 1.05f * (1.0f - u * u);
        };
        add_bevel_box(m, {0.0f, -0.45f, -9.25f}, {1.42f, 0.72f, 0.45f}, 0.0f, 1, 0.80f);
        add_bevel_box(m, {0.0f, -0.45f,  9.25f}, {1.42f, 0.72f, 0.45f}, 0.0f, 1, 0.80f);
        for (float sz : {-4.2f, 4.2f}) {
            float dy = deck_y(sz);
            for (float sx : {-1.05f, 1.05f}) {
                add_bevel_box(m, {sx, (dy - 2.1f) * 0.5f, sz}, {0.12f, (dy + 2.1f) * 0.5f, 0.12f}, 0.0f, 9, 0.78f);
            }
            add_beam(m, {-1.18f, dy - 0.18f, sz}, {1.18f, dy - 0.18f, sz}, 0.10f, 0.10f, 9, 0.84f);
        }
        constexpr int PLANKS = 15;
        for (int i = 0; i < PLANKS; ++i) {
            float z0 = -9.1f + (static_cast<float>(i) / static_cast<float>(PLANKS)) * 18.2f;
            float z1 = -9.1f + (static_cast<float>(i + 1) / static_cast<float>(PLANKS)) * 18.2f;
            float zc = 0.5f * (z0 + z1);
            float yc = deck_y(zc);
            add_bevel_box(m, {0.0f, yc - 0.06f, zc}, {1.30f, 0.062f, 0.54f}, 0.0f, 9, 0.88f);
            if (i < PLANKS - 1) {
                float yn = deck_y(z1 + 0.6f);
                for (float sx : {-1.12f, 1.12f}) {
                    add_beam(m, {sx, yc - 0.14f, zc}, {sx, yn - 0.14f, z1 + 0.6f}, 0.08f, 0.10f, 9, 0.84f);
                }
            }
        }
        for (float sx : {-1.22f, 1.22f}) {
            for (int p = 0; p < 7; ++p) {
                float pz = -8.7f + static_cast<float>(p) * 2.9f;
                float py = deck_y(pz);
                add_bevel_box(m, {sx, py + 0.52f, pz}, {0.06f, 0.54f, 0.06f}, 0.0f, 9, 0.90f);
                if (p < 6) {
                    float nz = -8.7f + static_cast<float>(p + 1) * 2.9f;
                    float ny = deck_y(nz);
                    add_beam(m, {sx, py + 1.00f, pz}, {sx, ny + 1.00f, nz}, 0.055f, 0.05f, 9, 0.92f);
                    add_beam(m, {sx, py + 0.55f, pz}, {sx, ny + 0.55f, nz}, 0.040f, 0.036f, 9, 0.88f);
                }
            }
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
    constexpr float kRidgeR[4] = {295, 350, 415, 485};
    for (int w = 0; w < WEDGE_N; ++w) {
        RawBuilder m;
        float a0 = static_cast<float>(w) / WEDGE_N * 6.283185f, a1 = static_cast<float>(w + 1) / WEDGE_N * 6.283185f;
        float mid = (a0 + a1) * 0.5f;
        for (int r = 0; r < 4; ++r) {
            uint16_t b = static_cast<uint16_t>(m.verts.size());
            for (int s = 0; s <= 12; ++s) {
                float tf = static_cast<float>(s) / 12.0f, ang = a0 + (a1 - a0) * tf;
                float wx = std::sin(ang) * kRidgeR[r], wz = -std::cos(ang) * kRidgeR[r];
                float ridge_n = fbm2(std::sin(ang) * 4.5f + r * 2.1f, std::cos(ang) * 4.5f - r * 1.6f, 3);
                float rh = 6.0f + static_cast<float>(r) * 5.0f + ridge_n * (18.0f + r * 10.0f) + std::max(0.0f, std::sin(ang * 2.0f + 0.55f)) * (10.0f + r * 4.5f);
                m.push({wx, -80.0f, wz}, 0.40f, {std::sin(ang), 0.65f, -std::cos(ang)}, static_cast<float>(r) * 0.28f, {tf, 1.0f}, 12, 0.0f);
                m.push({wx, rh, wz},     0.95f, {std::sin(ang), 0.92f, -std::cos(ang)}, static_cast<float>(r) * 0.28f, {tf, 0.0f}, 12, 0.0f);
            }
            for (int s = 0; s < 12; ++s) { uint16_t i0 = b + s * 2; m.tri(i0, i0+2, i0+1); m.tri(i0+1, i0+2, i0+3); }
        }
        HorizonWedgeMesh hw{};
        hw.dir_x = std::sin(mid); hw.dir_z = -std::cos(mid);
        hw.tris = m.tris; hw.index_count = static_cast<GLsizei>(m.indices.size());
        glGenVertexArrays(1, &hw.vao); glBindVertexArray(hw.vao);
        glGenBuffers(1, &hw.vbo); glBindBuffer(GL_ARRAY_BUFFER, hw.vbo);
        glBufferData(GL_ARRAY_BUFFER, m.verts.size() * sizeof(QuantVertex20), m.verts.data(), GL_STATIC_DRAW);
        glEnableVertexAttribArray(0); glVertexAttribPointer(0, 4, GL_HALF_FLOAT, GL_FALSE, sizeof(QuantVertex20), reinterpret_cast<void*>(0));
        glEnableVertexAttribArray(1); glVertexAttribPointer(1, 4, GL_BYTE, GL_TRUE, sizeof(QuantVertex20), reinterpret_cast<void*>(8));
        glEnableVertexAttribArray(2); glVertexAttribPointer(2, 2, GL_UNSIGNED_SHORT, GL_TRUE, sizeof(QuantVertex20), reinterpret_cast<void*>(12));
        glEnableVertexAttribArray(3); glVertexAttribIPointer(3, 4, GL_UNSIGNED_BYTE, sizeof(QuantVertex20), reinterpret_cast<void*>(16));
        glGenBuffers(1, &hw.ibo); glBindBuffer(GL_ELEMENT_ARRAY_BUFFER, hw.ibo);
        glBufferData(GL_ELEMENT_ARRAY_BUFFER, m.indices.size() * sizeof(uint16_t), m.indices.data(), GL_STATIC_DRAW);
        glBindVertexArray(0);
        horizon_wedges.push_back(hw);
    }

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
    make_shadow_vao(shadow_crown_cone, 0, 64, shadow_core_vao, shadow_tree_inst_vbo);
    // shadow_trunk_vao shares shadow_tree_inst_vbo cleanly (same 32 tree instances!)
    glGenVertexArrays(1, &shadow_trunk_vao);
    glBindVertexArray(shadow_trunk_vao);
    glBindBuffer(GL_ARRAY_BUFFER, lod0_trunk_3d.vbo);
    glEnableVertexAttribArray(0); glVertexAttribPointer(0, 4, GL_HALF_FLOAT, GL_FALSE, sizeof(QuantVertex20), reinterpret_cast<void*>(0));
    glEnableVertexAttribArray(3); glVertexAttribIPointer(3, 4, GL_UNSIGNED_BYTE, sizeof(QuantVertex20), reinterpret_cast<void*>(16));
    glBindBuffer(GL_ARRAY_BUFFER, shadow_tree_inst_vbo);
    glEnableVertexAttribArray(4); glVertexAttribPointer(4, 4, GL_FLOAT, GL_FALSE, 16, reinterpret_cast<void*>(0)); glVertexAttribDivisor(4, 1);
    glBindBuffer(GL_ELEMENT_ARRAY_BUFFER, lod0_trunk_3d.ibo);
    glBindVertexArray(0);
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
}

void MeshArchetypeStore::destroy_gl() {
    for (auto& s : terrain_sectors) s.destroy();
    for (auto& h : horizon_wedges) h.destroy();
    terrain_sectors.clear(); horizon_wedges.clear();
    river_strip.destroy();
    trunk_sdf.destroy(); lod0_trunk_3d.destroy(); lod0_core.destroy(); lod0_twig_card.destroy(); lod1_crown.destroy(); shadow_crown_cone.destroy();
    lod2_spire.destroy(); rock_voronoi.destroy(); camp_bevel.destroy(); watchtower_mesh.destroy(); cabin_mesh.destroy();
    window_board_mesh.destroy(); marker_mesh.destroy(); carcass_mesh.destroy(); survivor_mesh.destroy(); bridge_mesh.destroy(); water_disc.destroy();
    contact_decal.destroy(); footprint_decal.destroy(); weather_shafts.destroy();
    if (grass_vao) { glDeleteVertexArrays(1, &grass_vao); grass_vao = 0; }
    if (grass_vbo) { glDeleteBuffers(1, &grass_vbo); grass_vbo = 0; }
    if (grass_inst_vbo) { glDeleteBuffers(1, &grass_inst_vbo); grass_inst_vbo = 0; }
    if (grass_ibo) { glDeleteBuffers(1, &grass_ibo); grass_ibo = 0; }
    if (shadow_core_vao) { glDeleteVertexArrays(1, &shadow_core_vao); shadow_core_vao = 0; }
    if (shadow_trunk_vao) { glDeleteVertexArrays(1, &shadow_trunk_vao); shadow_trunk_vao = 0; }
    if (shadow_rock_vao) { glDeleteVertexArrays(1, &shadow_rock_vao); shadow_rock_vao = 0; }
    if (shadow_tower_vao) { glDeleteVertexArrays(1, &shadow_tower_vao); shadow_tower_vao = 0; }
    if (shadow_bridge_vao) { glDeleteVertexArrays(1, &shadow_bridge_vao); shadow_bridge_vao = 0; }
    if (shadow_cabin_vao) { glDeleteVertexArrays(1, &shadow_cabin_vao); shadow_cabin_vao = 0; }
    if (shadow_tree_inst_vbo) { glDeleteBuffers(1, &shadow_tree_inst_vbo); shadow_tree_inst_vbo = 0; }
    if (shadow_rock_inst_vbo) { glDeleteBuffers(1, &shadow_rock_inst_vbo); shadow_rock_inst_vbo = 0; }
}

} // namespace taiga
