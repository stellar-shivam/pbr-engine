#include "gameplay/sim_loop.hpp"
#include "platform/gl_context.hpp"
#include "platform/hwc_display.hpp"
#include <android_native_app_glue.h>
#include <android/log.h>
#include <android/window.h>
#include <cstdio>
#include <ctime>

namespace {
double now_sec() {
    struct timespec ts{};
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return static_cast<double>(ts.tv_sec) + static_cast<double>(ts.tv_nsec) * 1e-9;
}

struct EngineApp {
    taiga::GlContext gl;
    taiga::HwcDisplayGovernor hwc;
    taiga::GameSimulation sim;
    bool ready = false;
    bool sim_initialized = false;
    bool paused = false;
    bool lifecycle_paused = false;
    bool has_focus = true;

    int32_t touch_w = 1200;
    int32_t touch_h = 540;
    int32_t look_ptr = -1, move_ptr = -1;
    float move_origin_x = 0.0f, move_origin_y = 0.0f, look_last_x = 0.0f, look_last_y = 0.0f;
    taiga::PlayerInput input{};
};

void handle_cmd(android_app* app, int32_t cmd) {
    auto* eng = static_cast<EngineApp*>(app->userData);
    if (cmd == APP_CMD_INIT_WINDOW && app->window) {
        ANativeActivity_setWindowFlags(app->activity, AWINDOW_FLAG_KEEP_SCREEN_ON, 0);
        int32_t w = ANativeWindow_getWidth(app->window);
        int32_t h = ANativeWindow_getHeight(app->window);
        if (w > 0) eng->touch_w = w;
        if (h > 0) eng->touch_h = h;
        eng->hwc.init(app->window, w, h);
        const char* cache = app->activity->internalDataPath;
        if (eng->gl.init(app->window, cache)) {
            bool ok = eng->sim_initialized
                ? eng->sim.recreate_gl(app->activity->assetManager, eng->gl, eng->hwc)
                : eng->sim.init(app->activity->assetManager, eng->gl, eng->hwc);
            if (ok) {
                eng->sim_initialized = true;
                eng->ready = true;
                eng->paused = eng->lifecycle_paused || !eng->has_focus;
                eng->sim.set_paused(eng->paused);
            }
        }
    } else if (cmd == APP_CMD_TERM_WINDOW) {
        eng->ready = false;
        eng->sim.set_paused(true);
        eng->sim.release_gl();
        eng->hwc.shutdown();
        eng->gl.shutdown();
    } else if (cmd == APP_CMD_DESTROY) {
        eng->ready = false;
        eng->sim.set_paused(true);
        if (eng->sim_initialized) { eng->sim.shutdown(); eng->sim_initialized = false; }
    } else if (cmd == APP_CMD_START || cmd == APP_CMD_RESUME) {
        eng->lifecycle_paused = false;
        eng->paused = !eng->has_focus;
        eng->sim.set_paused(!eng->ready || eng->paused);
    } else if (cmd == APP_CMD_PAUSE || cmd == APP_CMD_STOP) {
        eng->lifecycle_paused = true;
        eng->paused = true;
        eng->input = {}; eng->move_ptr = -1; eng->look_ptr = -1;
        eng->sim.set_paused(true);
    } else if (cmd == APP_CMD_GAINED_FOCUS) {
        eng->has_focus = true;
        eng->paused = eng->lifecycle_paused;
        eng->sim.set_paused(!eng->ready || eng->paused);
    } else if (cmd == APP_CMD_LOST_FOCUS) {
        eng->has_focus = false;
        eng->paused = true;
        eng->input = {}; eng->move_ptr = -1; eng->look_ptr = -1;
        eng->sim.set_paused(true);
    }
}

int32_t handle_input(android_app* app, AInputEvent* ev) {
    if (AInputEvent_getType(ev) != AINPUT_EVENT_TYPE_MOTION) return 0;
    auto* eng = static_cast<EngineApp*>(app->userData);
    int32_t action = AMotionEvent_getAction(ev);
    int32_t code = action & AMOTION_EVENT_ACTION_MASK;
    int32_t pidx = (action & AMOTION_EVENT_ACTION_POINTER_INDEX_MASK) >> AMOTION_EVENT_ACTION_POINTER_INDEX_SHIFT;
    float screen_w = static_cast<float>(eng->touch_w > 0 ? eng->touch_w : 1200);
    float screen_h = static_cast<float>(eng->touch_h > 0 ? eng->touch_h : 540);
    float half_w = screen_w * 0.5f;

    if (code == AMOTION_EVENT_ACTION_DOWN || code == AMOTION_EVENT_ACTION_POINTER_DOWN) {
        int32_t pid = AMotionEvent_getPointerId(ev, pidx);
        float px = AMotionEvent_getX(ev, pidx), py = AMotionEvent_getY(ev, pidx);
        float nx = px / screen_w, ny = py / screen_h;
        // Top HUD button hitboxes match WorldRenderer PASS 6B ([FLY] [CUT] [LIT] [ACT] [ATK] [RAD] [SET]) + Settings Panel!
        if (ny < 0.155f) {
            if (nx >= 0.04f && nx < 0.18f)  { eng->input.toggle_walk = true; return 1; }
            if (nx >= 0.18f && nx < 0.31f)  { eng->input.chop_tree = true; return 1; }
            if (nx >= 0.31f && nx < 0.44f)  { eng->input.toggle_flashlight = true; return 1; }
            if (nx >= 0.44f && nx < 0.56f)  { eng->input.interact_act = true; return 1; }
            if (nx >= 0.56f && nx < 0.68f)  { eng->input.attack_spear = true; return 1; }
            if (nx >= 0.68f && nx < 0.80f)  { eng->input.toggle_walkie = true; return 1; }
            if (nx >= 0.80f && nx <= 0.94f) { eng->input.toggle_menu = true; return 1; }
        }
        if (eng->sim.is_menu_open() && nx >= 0.60f && nx <= 0.96f && ny >= 0.165f && ny <= 0.96f) {
            int row = static_cast<int>((ny - 0.175f) / 0.069f);
            if (row == 0)      eng->input.cycle_blur = true;
            else if (row == 1) eng->input.toggle_flashlight = true;
            else if (row == 2) eng->input.toggle_pom = true;
            else if (row == 3) eng->input.toggle_rays = true;
            else if (row == 4) eng->input.toggle_refl = true;
            else if (row == 5) eng->input.cycle_lod = true;
            else if (row == 6) eng->input.cycle_time = true;
            else if (row == 7) eng->input.cycle_weather = true;
            else if (row == 8) eng->input.cycle_biome = true;
            else if (row == 9) eng->input.toggle_stats = true;
            else if (row == 10) eng->input.cycle_day = true;
            return 1;
        }
        if (px < half_w) {
            eng->move_ptr = pid; eng->move_origin_x = px; eng->move_origin_y = py;
        } else {
            eng->look_ptr = pid; eng->look_last_x = px; eng->look_last_y = py;
        }
        return 1;
    }
    if (code == AMOTION_EVENT_ACTION_MOVE) {
        size_t cnt = AMotionEvent_getPointerCount(ev);
        for (size_t i = 0; i < cnt; ++i) {
            int32_t pid = AMotionEvent_getPointerId(ev, i);
            float px = AMotionEvent_getX(ev, i), py = AMotionEvent_getY(ev, i);
            if (pid == eng->move_ptr) {
                eng->input.move_right = taiga::clampf((px - eng->move_origin_x) / 90.0f, -1.0f, 1.0f);
                eng->input.move_forward = taiga::clampf((eng->move_origin_y - py) / 90.0f, -1.0f, 1.0f);
            } else if (pid == eng->look_ptr) {
                eng->input.look_dx += (px - eng->look_last_x);
                eng->input.look_dy += (py - eng->look_last_y);
                eng->look_last_x = px; eng->look_last_y = py;
            }
        }
        return 1;
    }
    if (code == AMOTION_EVENT_ACTION_UP || code == AMOTION_EVENT_ACTION_POINTER_UP || code == AMOTION_EVENT_ACTION_CANCEL) {
        int32_t pid = AMotionEvent_getPointerId(ev, pidx);
        if (pid == eng->move_ptr) { eng->move_ptr = -1; eng->input.move_forward = 0.0f; eng->input.move_right = 0.0f; }
        if (pid == eng->look_ptr) { eng->look_ptr = -1; }
        return 1;
    }
    return 0;
}
} // namespace

void android_main(android_app* app) {
    EngineApp eng{};
    app->userData = &eng;
    app->onAppCmd = handle_cmd;
    app->onInputEvent = handle_input;

    double prev_t = now_sec();
    bool was_inactive = false;
    uint32_t log_frames = 0;
    double log_accum = 0.0;
    while (!app->destroyRequested) {
        int events = 0;
        android_poll_source* src = nullptr;
        while (ALooper_pollOnce(eng.ready && !eng.paused ? 0 : -1, nullptr, &events, reinterpret_cast<void**>(&src)) >= 0) {
            if (src) src->process(app, src);
            if (app->destroyRequested) break;
        }
        if (app->destroyRequested) break;
        if (!eng.ready || eng.paused) {
            was_inactive = true;
            continue;
        }
        if (was_inactive) {
            prev_t = now_sec();
            was_inactive = false;
        }

        double frame_start = now_sec();
        float dt = static_cast<float>(std::min(0.05, std::max(0.001, frame_start - prev_t)));
        prev_t = frame_start;

        taiga::PlayerInput frame_in = eng.input;
        eng.input.look_dx = 0.0f; eng.input.look_dy = 0.0f;
        eng.input.toggle_walk = false; eng.input.toggle_pom = false; eng.input.cycle_weather = false;
        eng.input.cycle_biome = false; eng.input.chop_tree = false;
        eng.input.toggle_menu = false; eng.input.toggle_flashlight = false;
        eng.input.cycle_blur = false; eng.input.toggle_rays = false; eng.input.toggle_refl = false;
        eng.input.cycle_lod = false; eng.input.toggle_stats = false; eng.input.cycle_time = false;
        eng.input.interact_act = false; eng.input.attack_spear = false; eng.input.toggle_walkie = false;
        eng.input.cycle_marker = false; eng.input.cycle_day = false;

        eng.sim.step_and_render(dt, frame_in, eng.gl, eng.hwc);
        eng.gl.swap_and_invalidate();
        double frame_end = now_sec();
        double frame_ms = (frame_end - frame_start) * 1000.0;
        eng.hwc.report_adpf_work(static_cast<int64_t>((frame_end - frame_start) * 1e9));
        if (eng.sim.frame_idx() > 6u) eng.hwc.tick_thermal_ladder(frame_ms);
        log_accum += dt;
        log_frames++;
        if (log_accum >= 2.0) {
            __android_log_print(ANDROID_LOG_WARN, "TaigaGLES3",
                                "PERF %.1f FPS | %dx%d | draws=%u tris=%u | FLY=%d POM=%d LOD=%d | pos=(%.1f,%.1f,%.1f)",
                                log_frames / log_accum, eng.hwc.active_w(), eng.hwc.active_h(),
                                eng.sim.last_draws(), eng.sim.last_tris(),
                                eng.sim.is_flying() ? 1 : 0, eng.sim.is_pom_enabled() ? 1 : 0, eng.sim.lod_level(),
                                eng.sim.world_x(), eng.sim.world_y(), eng.sim.world_z());
            log_accum = 0.0;
            log_frames = 0;
        }
    }
}
