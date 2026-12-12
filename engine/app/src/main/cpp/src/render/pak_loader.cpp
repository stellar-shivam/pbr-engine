#include "render/pak_loader.hpp"
#include "core/neon_math.hpp"
#include "world/cell_streamer.hpp"
#include "world/height_clipmap.hpp"
#include <algorithm>
#include <cmath>
#include <cstring>

namespace taiga {

bool PakAssetStore::load_and_init_gl(AAssetManager* mgr, const char* pak_filename) {
    AAsset* asset = AAssetManager_open(mgr, pak_filename, AASSET_MODE_BUFFER);
    if (!asset) return false;
    off_t len = AAsset_getLength(asset);
    pak_bytes_.resize(static_cast<size_t>(len));
    AAsset_read(asset, pak_bytes_.data(), static_cast<size_t>(len));
    AAsset_close(asset);

    if (pak_bytes_.size() < 8 || std::memcmp(pak_bytes_.data(), "PGPK", 4) != 0) return false;
    uint32_t count = 0;
    std::memcpy(&count, pak_bytes_.data() + 4, 4);
    directory_.resize(count);
    constexpr size_t kEntryDiskBytes = 32 + 7 * 4;
    for (uint32_t i = 0; i < count; ++i) {
        const uint8_t* ptr = pak_bytes_.data() + 8 + i * kEntryDiskBytes;
        PakEntry& e = directory_[i];
        std::memcpy(e.name, ptr, 32);
        e.name[31] = '\0';
        std::memcpy(&e.width, ptr + 32, 28);
    }

    // 1. Upload 12-Layer PBR 2D Texture Array (L0..L3, L8..L11 from Toksvig .pak + L4..L7 voxel conifer views!)
    glGenTextures(1, &tex_pbr_array_);
    glBindTexture(GL_TEXTURE_2D_ARRAY, tex_pbr_array_);
    glTexStorage3D(GL_TEXTURE_2D_ARRAY, 9, GL_RGBA8, 256, 256, 12);
    struct SliceMap { const char* name; int layer; };
    constexpr SliceMap kPakSlices[] = {
        {"L0_bark", 0}, {"L1_stone", 1}, {"L2_needles", 2}, {"L3_snow", 3},
        {"L8_horizon", 8}, {"L9_timber", 9}, {"L10_moss", 10}, {"L11_iron", 11}
    };
    for (const auto& sm : kPakSlices) {
        const PakEntry* e = find_entry(sm.name);
        if (!e) continue;
        size_t off = e->offset;
        uint32_t sz = e->width;
        for (uint32_t mip = 0; mip < e->mips && sz >= 1; ++mip) {
            glTexSubImage3D(GL_TEXTURE_2D_ARRAY, static_cast<GLint>(mip), 0, 0, sm.layer,
                            static_cast<GLsizei>(sz), static_cast<GLsizei>(sz), 1,
                            GL_RGBA, GL_UNSIGNED_BYTE, pak_bytes_.data() + off);
            off += static_cast<size_t>(sz) * sz * 4u;
            sz >>= 1;
        }
    }

    // Synthesize L4..L7 48^3 voxel slices at cold boot & generate their mip chain
    std::vector<uint8_t> voxel_4slices(256u * 256u * 4u * 4u);
    bake_voxel_slices_4_to_7(voxel_4slices);
    for (int v = 0; v < 4; ++v) {
        std::vector<uint8_t> cur(voxel_4slices.begin() + v * 256u * 256u * 4u,
                                 voxel_4slices.begin() + (v + 1) * 256u * 256u * 4u);
        uint32_t s = 256;
        for (int mip = 0; mip < 9 && s >= 1; ++mip) {
            glTexSubImage3D(GL_TEXTURE_2D_ARRAY, mip, 0, 0, 4 + v, s, s, 1, GL_RGBA, GL_UNSIGNED_BYTE, cur.data());
            if (s == 1) break;
            uint32_t ns = s >> 1;
            std::vector<uint8_t> next(ns * ns * 4u);
            for (uint32_t y = 0; y < ns; ++y) {
                for (uint32_t x = 0; x < ns; ++x) {
                    uint32_t i0 = ((y * 2) * s + (x * 2)) * 4u;
                    uint32_t i1 = i0 + 4u, i2 = i0 + s * 4u, i3 = i2 + 4u;
                    for (int c = 0; c < 4; ++c) {
                        next[(y * ns + x) * 4u + c] = static_cast<uint8_t>((cur[i0 + c] + cur[i1 + c] + cur[i2 + c] + cur[i3 + c]) >> 2);
                    }
                }
            }
            cur.swap(next);
            s = ns;
        }
    }
    glTexParameteri(GL_TEXTURE_2D_ARRAY, GL_TEXTURE_MIN_FILTER, GL_LINEAR_MIPMAP_NEAREST);
    glTexParameteri(GL_TEXTURE_2D_ARRAY, GL_TEXTURE_MAG_FILTER, GL_LINEAR);
    glTexParameteri(GL_TEXTURE_2D_ARRAY, GL_TEXTURE_WRAP_S, GL_REPEAT);
    glTexParameteri(GL_TEXTURE_2D_ARRAY, GL_TEXTURE_WRAP_T, GL_REPEAT);

    // 2. Upload 0-14m Cutout Twig Sprig Texture (9 coverage-preserved mips!)
    if (const PakEntry* tw = find_entry("twig_cutout")) {
        glGenTextures(1, &tex_twig_cutout_);
        glBindTexture(GL_TEXTURE_2D, tex_twig_cutout_);
        glTexStorage2D(GL_TEXTURE_2D, static_cast<GLsizei>(tw->mips), GL_RGBA8, tw->width, tw->height);
        size_t off = tw->offset;
        uint32_t sz = tw->width;
        for (uint32_t m = 0; m < tw->mips && sz >= 1; ++m) {
            glTexSubImage2D(GL_TEXTURE_2D, static_cast<GLint>(m), 0, 0, sz, sz, GL_RGBA, GL_UNSIGNED_BYTE, pak_bytes_.data() + off);
            off += static_cast<size_t>(sz) * sz * 4u;
            sz >>= 1;
        }
        glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_MIN_FILTER, GL_LINEAR_MIPMAP_LINEAR);
        glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_MAG_FILTER, GL_LINEAR);
        glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_WRAP_S, GL_CLAMP_TO_EDGE);
        glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_WRAP_T, GL_CLAMP_TO_EDGE);
    }

    // 3. Upload 128x128 Noise/IGN LUT
    if (const PakEntry* nl = find_entry("noise_lut")) {
        glGenTextures(1, &tex_noise_lut_);
        glBindTexture(GL_TEXTURE_2D, tex_noise_lut_);
        glTexStorage2D(GL_TEXTURE_2D, 1, GL_RGBA8, nl->width, nl->height);
        glTexSubImage2D(GL_TEXTURE_2D, 0, 0, 0, nl->width, nl->height, GL_RGBA, GL_UNSIGNED_BYTE, pak_bytes_.data() + nl->offset);
        glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_MIN_FILTER, GL_LINEAR);
        glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_MAG_FILTER, GL_LINEAR);
        glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_WRAP_S, GL_REPEAT);
        glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_WRAP_T, GL_REPEAT);
    }

    // 4. Upload 16x8 512B Biome Palette Strip
    if (const PakEntry* bl = find_entry("biome_lut")) {
        glGenTextures(1, &tex_biome_lut_);
        glBindTexture(GL_TEXTURE_2D, tex_biome_lut_);
        glTexStorage2D(GL_TEXTURE_2D, 1, GL_RGBA8, bl->width, bl->height);
        glTexSubImage2D(GL_TEXTURE_2D, 0, 0, 0, bl->width, bl->height, GL_RGBA, GL_UNSIGNED_BYTE, pak_bytes_.data() + bl->offset);
        glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_MIN_FILTER, GL_NEAREST);
        glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_MAG_FILTER, GL_NEAREST);
        glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_WRAP_S, GL_CLAMP_TO_EDGE);
        glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_WRAP_T, GL_CLAMP_TO_EDGE);
    }

    // 5. Data-RAM Texture (RGBA16UI Vertex Fetch RAM) & Reflection Probe Map
    glGenTextures(1, &tex_data_ram_);
    glBindTexture(GL_TEXTURE_2D, tex_data_ram_);
    glTexStorage2D(GL_TEXTURE_2D, 1, GL_RGBA16UI, DATA_RAM_W, DATA_RAM_H);
    glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_MIN_FILTER, GL_NEAREST);
    glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_MAG_FILTER, GL_NEAREST);

    refl_bytes_.assign(128 * 128 * 4, 0);
    glGenTextures(1, &tex_refl_map_);
    glBindTexture(GL_TEXTURE_2D, tex_refl_map_);
    glTexStorage2D(GL_TEXTURE_2D, 1, GL_RGBA8, 128, 128);
    glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_MIN_FILTER, GL_LINEAR);
    glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_MAG_FILTER, GL_LINEAR);
    glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_WRAP_S, GL_CLAMP_TO_EDGE);
    glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_WRAP_T, GL_CLAMP_TO_EDGE);
    glBindTexture(GL_TEXTURE_2D, 0);
    return true;
}

void PakAssetStore::destroy_gl() {
    auto del = [](GLuint& t) { if (t) { glDeleteTextures(1, &t); t = 0; } };
    del(tex_pbr_array_); del(tex_twig_cutout_); del(tex_noise_lut_);
    del(tex_biome_lut_); del(tex_data_ram_); del(tex_refl_map_);
    refl_min_x_ = -99999.0f;
    refl_min_z_ = -99999.0f;
    refl_row_cursor_ = 128;
}

const PakEntry* PakAssetStore::find_entry(const char* name) const {
    for (const auto& e : directory_) {
        if (std::strncmp(e.name, name, 32) == 0) return &e;
    }
    return nullptr;
}

void PakAssetStore::upload_data_ram(const uint16_t* rgba16ui_256x16) {
    glBindTexture(GL_TEXTURE_2D, tex_data_ram_);
    glTexSubImage2D(GL_TEXTURE_2D, 0, 0, 0, DATA_RAM_W, DATA_RAM_H, GL_RGBA_INTEGER, GL_UNSIGNED_SHORT, rgba16ui_256x16);
    glBindTexture(GL_TEXTURE_2D, 0);
}

void PakAssetStore::update_refl_map(float cam_wx, float cam_wz, const CellStreamer& streamer) {
    float snap_x = std::floor(cam_wx / 16.0f) * 16.0f - REFL_SPAN * 0.5f;
    float snap_z = std::floor(cam_wz / 16.0f) * 16.0f - REFL_SPAN * 0.5f;
    bool first = (refl_min_x_ < -90000.0f);
    if (first) {
        refl_min_x_ = snap_x; refl_min_z_ = snap_z;
        pending_refl_x_ = snap_x; pending_refl_z_ = snap_z;
        refl_row_cursor_ = 0;
    } else if (refl_row_cursor_ >= 128 && (std::abs(snap_x - refl_min_x_) >= 12.0f || std::abs(snap_z - refl_min_z_) >= 12.0f)) {
        pending_refl_x_ = snap_x; pending_refl_z_ = snap_z;
        refl_row_cursor_ = 0;
    }
    if (refl_row_cursor_ >= 128) return;

    int z0 = refl_row_cursor_;
    int z1 = first ? 128 : std::min(128, z0 + 16); // Time-slice 16 rows/frame (0 lag spikes on cell crossings!)
    for (int z = z0; z < z1; ++z) {
        float wz = pending_refl_z_ + (static_cast<float>(z) + 0.5f) / 128.0f * REFL_SPAN;
        int32_t cz = static_cast<int32_t>(std::floor(wz / CellStreamer::CELL_SIZE));
        for (int x = 0; x < 128; ++x) {
            float wx = pending_refl_x_ + (static_cast<float>(x) + 0.5f) / 128.0f * REFL_SPAN;
            int32_t cx = static_cast<int32_t>(std::floor(wx / CellStreamer::CELL_SIZE));
            float th = HeightClipmap::terrain_height(wx, wz);
            float r = 0.68f, g = 0.76f, b = 0.90f, tree_cov = 0.0f;
            bool is_camp = false;
            bool is_tower = (std::abs(wx - HeightClipmap::TOWER_X) < 3.0f && std::abs(wz - HeightClipmap::TOWER_Z) < 3.0f);
            if (is_tower) th = std::max(th, HeightClipmap::TOWER_BASE_Y + 17.2f);

            if (const SpatialCell* c = streamer.find_cell(cx, cz)) {
                for (const auto& tr : c->trees) {
                    float d2 = (wx - tr.x) * (wx - tr.x) + (wz - tr.z) * (wz - tr.z);
                    float rad = tr.crown_r * 1.35f;
                    if (d2 < rad * rad) {
                        float cov = 1.0f - std::sqrt(d2) / rad;
                        if (cov > tree_cov) { tree_cov = cov; th = std::max(th, tr.y + tr.h * 0.95f * (0.45f + 0.55f * cov)); }
                    }
                }
                for (const auto& cp : c->camps) {
                    float d2 = (wx - cp.x) * (wx - cp.x) + (wz - cp.z) * (wz - cp.z);
                    if (d2 < 3.2f) { is_camp = true; th = std::max(th, cp.y + 2.0f); }
                }
            }
            if (is_tower) { r = 0.42f; g = 0.28f; b = 0.16f; }
            else if (is_camp) { r = 0.85f; g = 0.52f; b = 0.25f; }
            else if (tree_cov > 0.01f) { float s = smoothstepf(tree_cov); r = r * (1 - s) + 0.20f * s; g = g * (1 - s) + 0.30f * s; b = b * (1 - s) + 0.26f * s; }
            float norm_h = clampf((th + 8.0f) / 48.0f, 0.0f, 1.0f);
            int idx = (z * 128 + x) * 4;
            refl_bytes_[idx + 0] = static_cast<uint8_t>(std::sqrt(r) * 255.0f);
            refl_bytes_[idx + 1] = static_cast<uint8_t>(std::sqrt(g) * 255.0f);
            refl_bytes_[idx + 2] = static_cast<uint8_t>(std::sqrt(b) * 255.0f);
            refl_bytes_[idx + 3] = static_cast<uint8_t>(norm_h * 255.0f);
        }
    }
    refl_row_cursor_ = z1;
    if (refl_row_cursor_ >= 128) {
        refl_min_x_ = pending_refl_x_;
        refl_min_z_ = pending_refl_z_;
        glBindTexture(GL_TEXTURE_2D, tex_refl_map_);
        glTexSubImage2D(GL_TEXTURE_2D, 0, 0, 0, 128, 128, GL_RGBA, GL_UNSIGNED_BYTE, refl_bytes_.data());
        glBindTexture(GL_TEXTURE_2D, 0);
    }
}

void PakAssetStore::bake_voxel_slices_4_to_7(std::vector<uint8_t>& out) {
    constexpr int V = 48;
    std::vector<uint8_t> occ(V * V * V, 0), snow(V * V * V, 0);
    struct Tuft { float x, y, z, r, ry; };
    std::vector<Tuft> tufts; tufts.reserve(135);
    for (int i = 0; i < 135; ++i) {
        float a = static_cast<float>(i) * 2.3999632f;
        float rad = std::sqrt((static_cast<float>(i) + 0.5f) / 135.0f) * 0.78f;
        float droop = -0.35f * rad * rad + (hash2u(i, 17) - 0.5f) * 0.26f;
        float rr = 0.13f + hash2u(i, 91) * 0.12f;
        tufts.push_back({std::cos(a) * rad * 1.15f, 0.14f + droop + (i % 3 == 0 ? 0.22f : -0.05f), std::sin(a) * rad * 1.15f, rr, rr * 0.68f});
    }
    float inv_half = 2.0f / static_cast<float>(V - 1);
    for (int z = 0; z < V; ++z) {
        float pz = static_cast<float>(z) * inv_half - 1.0f;
        for (int y = 0; y < V; ++y) {
            float py = static_cast<float>(y) * inv_half - 1.0f;
            for (int x = 0; x < V; ++x) {
                float px = static_cast<float>(x) * inv_half - 1.0f;
                if (px * px + py * py + pz * pz > 0.98f) continue;
                float min_d = 9.0f;
                for (const auto& tf : tufts) {
                    float d = std::sqrt((px - tf.x) * (px - tf.x) + ((py - tf.y) * tf.r / tf.ry) * ((py - tf.y) * tf.r / tf.ry) + (pz - tf.z) * (pz - tf.z)) - tf.r;
                    if (d < min_d) min_d = d;
                }
                float jig = (vnoise2(px * 9.0f + py * 4.5f, pz * 9.0f - py * 3.5f) - 0.5f) * 0.11f;
                if (min_d + jig < 0.0f) {
                    int idx = (z * V + y) * V + x;
                    occ[idx] = 1;
                    snow[idx] = (py > -0.15f && jig < 0.028f) ? 1 : 0;
                }
            }
        }
    }
    auto sample = [&](const std::vector<uint8_t>& g, float vx, float vy, float vz) -> uint8_t {
        int ix = static_cast<int>(std::round((vx * 0.5f + 0.5f) * (V - 1)));
        int iy = static_cast<int>(std::round((vy * 0.5f + 0.5f) * (V - 1)));
        int iz = static_cast<int>(std::round((vz * 0.5f + 0.5f) * (V - 1)));
        if (ix < 0 || ix >= V || iy < 0 || iy >= V || iz < 0 || iz >= V) return 0;
        return g[(iz * V + iy) * V + ix];
    };
    for (int view = 0; view < 4; ++view) {
        float ang = static_cast<float>(view) * 1.5707963f, ca = std::cos(ang), sa = std::sin(ang);
        for (int py = 0; py < 256; ++py) {
            float sy = 1.0f - (static_cast<float>(py) / 255.0f) * 2.0f;
            for (int px = 0; px < 256; ++px) {
                float sx = (static_cast<float>(px) / 255.0f) * 2.0f - 1.0f;
                float ox = sx * ca + 1.05f * sa, oz = sx * sa - 1.05f * ca;
                bool hit = false; float hit_s = 0.0f, hx = 0, hy = 0, hz = 0;
                for (int step = 0; step < 52; ++step) {
                    float t = static_cast<float>(step) * 0.042f;
                    float rx = ox + sa * t, ry = sy, rz = oz + ca * t;
                    if (sample(occ, rx, ry, rz)) {
                        hit = true; hx = rx; hy = ry; hz = rz;
                        hit_s = sample(snow, rx, ry, rz) ? 1.0f : 0.0f;
                        if (!sample(occ, rx, ry + 0.075f, rz)) hit_s = std::max(hit_s, 0.85f);
                        break;
                    }
                }
                int dst_i = ((view * 256 * 256) + py * 256 + px) * 4;
                if (!hit) {
                    float rad = std::max(0.18f, 1.0f - std::hypot(sx, sy) * 0.65f);
                    out[dst_i + 0] = static_cast<uint8_t>(rad * 140.0f);
                    out[dst_i + 1] = static_cast<uint8_t>((sy > -0.1f ? 0.5f : 0.1f) * 180.0f);
                    out[dst_i + 2] = 128; out[dst_i + 3] = 128;
                } else {
                    float nx = sample(occ, hx - 0.055f, hy, hz) - sample(occ, hx + 0.055f, hy, hz) + hx * 0.4f;
                    float ny = sample(occ, hx, hy - 0.055f, hz) - sample(occ, hx, hy + 0.055f, hz) + hy * 0.4f + 0.18f;
                    float nz = sample(occ, hx, hy, hz - 0.055f) - sample(occ, hx, hy, hz + 0.055f) + hz * 0.4f;
                    Vec3 n = normalize3({nx, ny, nz});
                    out[dst_i + 0] = static_cast<uint8_t>(clampf(0.45f + 0.5f * n.y, 0.2f, 1.0f) * 255.0f);
                    out[dst_i + 1] = static_cast<uint8_t>(clampf(hit_s, 0.0f, 1.0f) * 255.0f);
                    out[dst_i + 2] = static_cast<uint8_t>((0.5f + 0.48f * (n.x * ca + n.z * sa)) * 255.0f);
                    out[dst_i + 3] = static_cast<uint8_t>((0.5f + 0.48f * n.y) * 255.0f);
                }
            }
        }
    }
}

} // namespace taiga
