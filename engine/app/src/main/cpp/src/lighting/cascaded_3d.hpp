#pragma once
// 128x128x4 CASCADED_3D Radiance Volume (RGB = True 2-Bounce Colored Light + Fire Bounce, A = 8-bit Directional SunVis)
#include "core/neon_math.hpp"
#include "world/cell_streamer.hpp"
#include "world/height_clipmap.hpp"
#include <GLES3/gl3.h>
#include <atomic>
#include <cstdint>
#include <vector>

namespace taiga {

class WorkerPool;

struct CascadeSpec {
    float span = 28.0f;
    float fwd = 8.0f;
    int qx = 0, qz = 0;
    float min_x = 0.0f, min_z = 0.0f;
    float inv_span = 1.0f / 28.0f;
};

struct LocalLightInject {
    float wx, wy, wz, radius;
    float r, g, b;
};

class Cascaded3DLightMap {
public:
    static constexpr int CLIP_SZ = 256;
    static constexpr int Q_SZ = 128;
    static constexpr int SLICES = 4; // Non-linear Height Bands: 0.4m, 1.8m, 4.8m, 10.8m (Ground Logs -> Lookout Cab!)
    static constexpr float kSliceH[SLICES] = {0.4f, 1.8f, 4.8f, 10.8f};

    void init_gl();
    void destroy_gl();

    // Time-sliced cascade + colored 2-bounce irradiance sweep (offloaded to WorkerPool when provided!)
    void update(Vec3 cam_world_pos, Vec2 cam_fwd_xz, Vec3 sun_dir, Vec3 sun_col,
                const HeightClipmap& hclip, const CellStreamer& streamer,
                const std::vector<LocalLightInject>& local_lights, bool force_all,
                int32_t biome_row = 0, float dt_sec = 0.016f, WorkerPool* workers = nullptr);

    // O(1) immediate 12x12 dirty rect stamp when tree chopped or structure built!
    void dirty_stamp_world(float wx, float wz, float reach_m, Vec3 sun_dir, Vec3 sun_col,
                           const HeightClipmap& hclip, const CellStreamer& streamer);

    GLuint texture() const { return tex_array_; }
    const CascadeSpec& cascade(int idx) const { return specs_[idx]; }
    const CascadeSpec& prev_cascade(int idx) const { return slot_specs_[idx][1 - cur_slot_[idx]]; }
    int cur_slot(int idx) const { return cur_slot_[idx]; }
    float blend_t(int idx) const { return blend_t_[idx]; }

private:
    void evaluate_block(int cascade_k, const CascadeSpec& sp, int x0, int x1, int z0, int z1,
                        Vec3 sun_dir, Vec3 sun_col, const HeightClipmap* hclip,
                        const HeightClipmap::Snapshot* hsnap,
                        const std::vector<LocalLightInject>& lights,
                        const std::vector<TreeInstance>& near_trees,
                        const std::vector<RockInstance>& near_rocks,
                        const std::vector<CampInstance>& near_camps,
                        const float* irr_q0_ptr, const float* irr_q1_ptr,
                        uint8_t* dst_buf, int dst_stride, int dst_ox, int dst_oz);
    void solve_2bounce_grid(const CascadeSpec& sp0, const CascadeSpec& sp1, bool solve_q0, bool solve_q1,
                            Vec3 sun_dir, Vec3 sun_col, int32_t biome_row,
                            const HeightClipmap* hclip, const HeightClipmap::Snapshot* hsnap,
                            const CellStreamer* streamer,
                            const std::vector<TreeInstance>* extra_trees,
                            const std::vector<RockInstance>* extra_rocks,
                            const std::vector<LocalLightInject>& lights,
                            std::vector<float>& irr_q0, std::vector<float>& bounce_q0, std::vector<float>& trans_q0,
                            std::vector<float>& irr_q1, std::vector<float>& bounce_q1, std::vector<float>& trans_q1);

    struct WorkerJob {
        HeightClipmap::Snapshot hsnap;
        CascadeSpec specs[4]{};
        uint8_t cascade_mask = 0;
        bool solve_q0 = false;
        bool solve_q1 = false;
        Vec3 sun_dir{};
        Vec3 sun_col{};
        int32_t biome_row = 0;
        std::vector<LocalLightInject> lights;
        std::vector<TreeInstance> trees[4];
        std::vector<RockInstance> rocks[4];
        std::vector<CampInstance> camps[4];
        std::vector<TreeInstance> grid_trees;
        std::vector<RockInstance> grid_rocks;
        std::vector<float> irr_q0, bounce_q0, trans_q0;
        std::vector<float> irr_q1, bounce_q1, trans_q1;
    };

    GLuint tex_array_ = 0;
    CascadeSpec specs_[4]{};
    CascadeSpec slot_specs_[4][2]{};
    CascadeSpec pending_specs_[4]{};
    // 128 * 128 * 4 slices * 4 RGBA bytes = live host mirror (cascade 0 stamps) + 4x 64 KB atomic staging buffers!
    std::vector<uint8_t> vol_bytes_;
    std::vector<uint8_t> stage_bytes_[4];
    // 32x32x4 (Q0) + 16x16x4 (Q1) transmittance-gated 2-bounce colored RGB irradiance solver grids!
    std::vector<float> irr_rgb_;
    std::vector<float> bounce_tmp_;
    std::vector<float> trans_q0_;
    std::vector<float> irr_rgb_q1_;
    std::vector<float> bounce_tmp_q1_;
    std::vector<float> trans_q1_;

    int row_cursor_[4]{Q_SZ, Q_SZ, Q_SZ, Q_SZ};
    int cur_slot_[4]{0, 0, 0, 0};
    float blend_t_[4]{1.0f, 1.0f, 1.0f, 1.0f};
    int clip_slice_ = 1;
    bool pending_any_ = false;
    Vec3 last_sun_ = {0, 0, 0};

    WorkerJob job_{};
    std::atomic<bool> worker_busy_{false};
    std::atomic<bool> worker_running_{false};
    std::atomic<bool> worker_done_{false};
};

} // namespace taiga
