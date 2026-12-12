#pragma once
// Android HWC Display Resolution Ladder (1200x540 -> 960x432 Zero-Cost Upscale) + ADPF Thermal Governor
#include <android/native_window.h>
#include <cstdint>

namespace taiga {

class HwcDisplayGovernor {
public:
    void init(ANativeWindow* window, int32_t native_w, int32_t native_h);
    void shutdown();

    // Steps smoothly down 4 thermal rungs if rolling GPU/frame duration stays > 14.8ms (zero jagged checkerboard!)
    bool tick_thermal_ladder(double frame_ms);

    int32_t active_w() const { return cur_w_; }
    int32_t active_h() const { return cur_h_; }
    int32_t rung() const { return rung_; }
    void report_adpf_work(int64_t duration_ns);

private:
    ANativeWindow* window_ = nullptr;
    int32_t rung_ = 0; // 0: 1200x540 | 1: 1088x490 | 2: 960x432
    int32_t cur_w_ = 1200;
    int32_t cur_h_ = 540;
    double accum_ms_ = 0.0;
    int32_t samples_ = 0;
    void* adpf_lib_ = nullptr;
    void* adpf_mgr_ = nullptr;
    void* adpf_session_ = nullptr;
    void (*fn_report_)(void*, int64_t) = nullptr;
    void (*fn_close_)(void*) = nullptr;
};

} // namespace taiga
