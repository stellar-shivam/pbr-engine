#include "platform/hwc_display.hpp"
#include <dlfcn.h>
#include <unistd.h>

namespace taiga {

void HwcDisplayGovernor::init(ANativeWindow* window, int32_t /*native_w*/, int32_t /*native_h*/) {
    window_ = window;
    rung_ = 0;
    cur_w_ = 1200;
    cur_h_ = 540;
    if (window_) {
        ANativeWindow_setBuffersGeometry(window_, cur_w_, cur_h_, AHARDWAREBUFFER_FORMAT_R8G8B8A8_UNORM);
    }
    // Load Android 12+ ADPF PerformanceHint API dynamically so minSdk 24 stays 100% compatible
    adpf_lib_ = dlopen("libandroid.so", RTLD_NOW | RTLD_LOCAL);
    if (adpf_lib_) {
        using GetMgrFn = void* (*)();
        using CreateSessFn = void* (*)(void*, const int32_t*, size_t, int64_t);
        auto get_mgr = reinterpret_cast<GetMgrFn>(dlsym(adpf_lib_, "APerformanceHint_getManager"));
        auto create_sess = reinterpret_cast<CreateSessFn>(dlsym(adpf_lib_, "APerformanceHint_createSession"));
        fn_report_ = reinterpret_cast<void (*)(void*, int64_t)>(dlsym(adpf_lib_, "APerformanceHint_reportActualWorkDuration"));
        fn_close_ = reinterpret_cast<void (*)(void*)>(dlsym(adpf_lib_, "APerformanceHint_closeSession"));
        if (get_mgr && create_sess) {
            adpf_mgr_ = get_mgr();
            if (adpf_mgr_) {
                int32_t tid = static_cast<int32_t>(gettid());
                adpf_session_ = create_sess(adpf_mgr_, &tid, 1, 14500000LL); // 14.5ms sweet-spot target
            }
        }
    }
}

void HwcDisplayGovernor::shutdown() {
    if (adpf_session_ && fn_close_) {
        fn_close_(adpf_session_);
        adpf_session_ = nullptr;
    }
    if (adpf_lib_) {
        dlclose(adpf_lib_);
        adpf_lib_ = nullptr;
    }
}

void HwcDisplayGovernor::report_adpf_work(int64_t duration_ns) {
    if (adpf_session_ && fn_report_) fn_report_(adpf_session_, duration_ns);
}

bool HwcDisplayGovernor::tick_thermal_ladder(double frame_ms) {
    accum_ms_ += frame_ms;
    samples_++;
    if (samples_ < 90) return false; // Check every ~1.5s to eliminate ping-ponging
    double avg = accum_ms_ / samples_;
    accum_ms_ = 0.0;
    samples_ = 0;

    static constexpr int32_t RW[3] = {1200, 1120, 1024};
    static constexpr int32_t RH[3] = {540, 504, 460};
    int32_t next_rung = rung_;
    if (avg > 17.2 && rung_ < 2) next_rung++;
    else if (avg < 15.8 && rung_ > 0) next_rung--;

    if (next_rung != rung_ && window_) {
        rung_ = next_rung;
        cur_w_ = RW[rung_];
        cur_h_ = RH[rung_];
        ANativeWindow_setBuffersGeometry(window_, cur_w_, cur_h_, AHARDWAREBUFFER_FORMAT_R8G8B8A8_UNORM);
        return true;
    }
    return false;
}

} // namespace taiga
