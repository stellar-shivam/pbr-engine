#pragma once
// Memory-Asset PGPK v1 Archive Loader + Boot 48^3 Voxel Crown Baker + u_dataRam + u_biomeLut
#include <GLES3/gl3.h>
#include <android/asset_manager.h>
#include <cstdint>
#include <vector>

namespace taiga {

struct PakEntry {
    char name[32];
    uint32_t width, height, layers, mips, format, offset, byte_size;
};

class PakAssetStore {
public:
    bool load_and_init_gl(AAssetManager* mgr, const char* pak_filename);
    void destroy_gl();

    void upload_data_ram(const uint16_t* rgba16ui_256x16);
    void update_refl_map(float cam_wx, float cam_wz, const class CellStreamer& streamer);

    GLuint pbr_array() const { return tex_pbr_array_; }     // 256x256 x 12 layers + 9 Toksvig mips!
    GLuint twig_cutout() const { return tex_twig_cutout_; } // 256x256 x 9 coverage mips (0-14m twigs)
    GLuint noise_lut() const { return tex_noise_lut_; }     // 128x128 L1 resident
    GLuint biome_lut() const { return tex_biome_lut_; }     // 16x8 512B palette strip
    GLuint data_ram() const { return tex_data_ram_; }       // 256x16 RGBA16UI vertex data puller
    GLuint refl_map() const { return tex_refl_map_; }       // 128x128 material-tagged probe

    float refl_min_x() const { return refl_min_x_; }
    float refl_min_z() const { return refl_min_z_; }
    static constexpr float REFL_SPAN = 96.0f;
    static constexpr int DATA_RAM_W = 256;
    static constexpr int DATA_RAM_H = 16;

private:
    const PakEntry* find_entry(const char* name) const;
    void bake_voxel_slices_4_to_7(std::vector<uint8_t>& slice_buf_256);

    std::vector<uint8_t> pak_bytes_;
    std::vector<PakEntry> directory_;
    std::vector<uint8_t> refl_bytes_;
    float refl_min_x_ = -99999.0f;
    float refl_min_z_ = -99999.0f;
    float pending_refl_x_ = 0.0f, pending_refl_z_ = 0.0f;
    int32_t refl_row_cursor_ = 128;

    GLuint tex_pbr_array_ = 0;
    GLuint tex_twig_cutout_ = 0;
    GLuint tex_noise_lut_ = 0;
    GLuint tex_biome_lut_ = 0;
    GLuint tex_data_ram_ = 0;
    GLuint tex_refl_map_ = 0;
};

} // namespace taiga
