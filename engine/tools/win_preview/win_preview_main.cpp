#ifndef WIN32_LEAN_AND_MEAN
#define WIN32_LEAN_AND_MEAN 1
#endif
#include <windows.h>
#include <GLES3/gl3.h>
#include "gameplay/sim_loop.hpp"
#include <algorithm>
#include <chrono>
#include <cstdio>
#include <cstring>
#include <string>
#include <vector>

struct AAssetManager {
    std::string assets_root;
};

namespace {

bool g_running = true;
bool g_keys[256]{};
bool g_dragging = false;
int g_last_x = 0, g_last_y = 0;
float g_look_dx = 0.0f, g_look_dy = 0.0f;
bool g_cycle_weather = false, g_cycle_biome = false, g_chop_tree = false, g_toggle_walk = false, g_toggle_pom = false;
bool g_toggle_menu = false, g_toggle_flash = false, g_cycle_blur = false, g_toggle_rays = false, g_toggle_refl = false, g_cycle_lod = false, g_toggle_stats = false, g_cycle_time = false;
bool g_interact_act = false, g_attack_spear = false, g_toggle_walkie = false, g_cycle_marker = false, g_cycle_day = false;
bool g_menu_is_open = false;

LRESULT CALLBACK wnd_proc(HWND hwnd, UINT msg, WPARAM wp, LPARAM lp) {
    switch (msg) {
        case WM_CLOSE: g_running = false; DestroyWindow(hwnd); return 0;
        case WM_DESTROY: PostQuitMessage(0); g_running = false; return 0;
        case WM_KEYDOWN:
            if (wp < 256) g_keys[wp] = true;
            if (wp == 'V') g_cycle_weather = true;
            if (wp == 'B') g_cycle_biome = true;
            if (wp == 'F') g_chop_tree = true;
            if (wp == 'P') g_toggle_pom = true;
            if (wp == 'L') g_toggle_flash = true;
            if (wp == 'M') g_cycle_blur = true;
            if (wp == 'R') g_toggle_rays = true;
            if (wp == 'K') g_toggle_refl = true;
            if (wp == 'O') g_cycle_lod = true;
            if (wp == VK_F3 || wp == 'N') g_toggle_stats = true;
            if (wp == 'T') g_cycle_time = true;
            if (wp == 'E') g_interact_act = true;
            if (wp == 'Q') g_attack_spear = true;
            if (wp == 'X') g_toggle_walkie = true;
            if (wp == 'Z') g_cycle_marker = true;
            if (wp == 'Y') g_cycle_day = true;
            if (wp == 'G' || wp == VK_OEM_3) g_toggle_menu = true;
            if (wp == VK_TAB) g_toggle_walk = true;
            if (wp == VK_ESCAPE) g_running = false;
            return 0;
        case WM_KEYUP:
            if (wp < 256) g_keys[wp] = false;
            return 0;
        case WM_LBUTTONDOWN: {
            int x = static_cast<short>(LOWORD(lp));
            int y = static_cast<short>(HIWORD(lp));
            RECT cr{}; GetClientRect(hwnd, &cr);
            float w = static_cast<float>(std::max(1L, cr.right - cr.left));
            float h = static_cast<float>(std::max(1L, cr.bottom - cr.top));
            float nx = static_cast<float>(x) / w, ny = static_cast<float>(y) / h;
            if (ny < 0.155f) {
                if (nx >= 0.04f && nx < 0.18f)  { g_toggle_walk = true; return 0; }
                if (nx >= 0.18f && nx < 0.31f)  { g_chop_tree = true; return 0; }
                if (nx >= 0.31f && nx < 0.44f)  { g_toggle_flash = true; return 0; }
                if (nx >= 0.44f && nx < 0.56f)  { g_interact_act = true; return 0; }
                if (nx >= 0.56f && nx < 0.68f)  { g_attack_spear = true; return 0; }
                if (nx >= 0.68f && nx < 0.80f)  { g_toggle_walkie = true; return 0; }
                if (nx >= 0.80f && nx <= 0.94f) { g_toggle_menu = true; return 0; }
            }
            if (g_menu_is_open && nx >= 0.60f && nx <= 0.95f && ny >= 0.17f && ny <= 0.96f) {
                int row = static_cast<int>((ny - 0.175f) / 0.069f);
                if (row == 0)      g_cycle_blur = true;
                else if (row == 1) g_toggle_flash = true;
                else if (row == 2) g_toggle_pom = true;
                else if (row == 3) g_toggle_rays = true;
                else if (row == 4) g_toggle_refl = true;
                else if (row == 5) g_cycle_lod = true;
                else if (row == 6) g_cycle_time = true;
                else if (row == 7) g_cycle_weather = true;
                else if (row == 8) g_cycle_biome = true;
                else if (row == 9) g_toggle_stats = true;
                else if (row == 10) g_cycle_day = true;
                return 0;
            }
            g_dragging = true;
            g_last_x = x;
            g_last_y = y;
            SetCapture(hwnd);
            return 0;
        }
        case WM_LBUTTONUP:
            g_dragging = false;
            ReleaseCapture();
            return 0;
        case WM_MOUSEMOVE:
            if (g_dragging) {
                int x = static_cast<short>(LOWORD(lp));
                int y = static_cast<short>(HIWORD(lp));
                g_look_dx += static_cast<float>(x - g_last_x);
                g_look_dy += static_cast<float>(y - g_last_y);
                g_last_x = x;
                g_last_y = y;
            }
            return 0;
    }
    return DefWindowProcA(hwnd, msg, wp, lp);
}

void save_backbuffer_ppm(const std::string& path, int w, int h) {
    std::vector<uint8_t> rgba(static_cast<size_t>(w) * static_cast<size_t>(h) * 4u);
    glPixelStorei(GL_PACK_ALIGNMENT, 1);
    glReadPixels(0, 0, w, h, GL_RGBA, GL_UNSIGNED_BYTE, rgba.data());

    FILE* f = std::fopen(path.c_str(), "wb");
    if (!f) {
        std::fprintf(stderr, "Failed writing %s\n", path.c_str());
        return;
    }
    std::fprintf(f, "P6\n%d %d\n255\n", w, h);
    std::vector<uint8_t> row_rgb(static_cast<size_t>(w) * 3u);
    for (int y = h - 1; y >= 0; --y) {
        const uint8_t* src = &rgba[static_cast<size_t>(y) * static_cast<size_t>(w) * 4u];
        for (int x = 0; x < w; ++x) {
            row_rgb[x * 3 + 0] = src[x * 4 + 0];
            row_rgb[x * 3 + 1] = src[x * 4 + 1];
            row_rgb[x * 3 + 2] = src[x * 4 + 2];
        }
        std::fwrite(row_rgb.data(), 1, row_rgb.size(), f);
    }
    std::fclose(f);
}

} // namespace

int main(int argc, char** argv) {
    bool capture_mode = false;
    bool bench_mode = false;
    std::string out_dir = "shots";
    std::string assets_dir;
    for (int i = 1; i < argc; ++i) {
        if (std::strcmp(argv[i], "--capture") == 0) capture_mode = true;
        else if (std::strcmp(argv[i], "--bench") == 0) bench_mode = true;
        else if (std::strcmp(argv[i], "--out") == 0 && i + 1 < argc) out_dir = argv[++i];
        else if (std::strcmp(argv[i], "--assets") == 0 && i + 1 < argc) assets_dir = argv[++i];
    }
    if (assets_dir.empty()) {
        char exe_buf[MAX_PATH]{};
        GetModuleFileNameA(nullptr, exe_buf, MAX_PATH);
        std::string exe_dir(exe_buf);
        size_t sl = exe_dir.find_last_of("\\/");
        exe_dir = (sl != std::string::npos) ? exe_dir.substr(0, sl) : ".";
        const char* cands[] = {"", "\\..\\..\\..\\app\\src\\main\\assets", "\\..\\..\\app\\src\\main\\assets"};
        for (const char* rel : cands) {
            std::string probe = exe_dir + rel + "\\world_assets.pak";
            if (GetFileAttributesA(probe.c_str()) != INVALID_FILE_ATTRIBUTES) {
                assets_dir = exe_dir + rel;
                break;
            }
        }
        if (assets_dir.empty()) assets_dir = exe_dir;
    }

    constexpr int W = 1200, H = 540;
    WNDCLASSA wc{};
    wc.lpfnWndProc = wnd_proc;
    wc.hInstance = GetModuleHandleA(nullptr);
    wc.lpszClassName = "TaigaPreviewWnd";
    wc.hCursor = LoadCursorA(nullptr, IDC_ARROW);
    RegisterClassA(&wc);

    RECT rc{0, 0, W, H};
    AdjustWindowRect(&rc, WS_OVERLAPPEDWINDOW, FALSE);
    HWND hwnd = CreateWindowExA(0, wc.lpszClassName, "Taiga GLES 3.0 Engine (Windows ANGLE)",
                                WS_OVERLAPPEDWINDOW | (capture_mode ? 0 : WS_VISIBLE),
                                CW_USEDEFAULT, CW_USEDEFAULT, rc.right - rc.left, rc.bottom - rc.top,
                                nullptr, nullptr, wc.hInstance, nullptr);

    taiga::GlContext gl;
    taiga::HwcDisplayGovernor hwc;
    hwc.init(hwnd, W, H);
    if (!gl.init(hwnd, nullptr)) {
        MessageBoxA(hwnd, "ANGLE EGL/GLES 3.0 init failed! Ensure libEGL.dll & libGLESv2.dll sit next to taiga_win_preview.exe.", "Taiga Engine Error", MB_ICONERROR);
        return 2;
    }

    AAssetManager mgr{assets_dir};
    taiga::GameSimulation sim;
    if (!sim.init(&mgr, gl, hwc)) {
        std::string msg = "Failed loading world_assets.pak from:\n" + assets_dir;
        MessageBoxA(hwnd, msg.c_str(), "Taiga Engine Error", MB_ICONERROR);
        return 3;
    }

    GLenum err0 = glGetError();
    std::printf("Post-init glGetError = 0x%X\n", err0);

    if (capture_mode) {
        struct ShotSpec {
            const char* name;
            double x, y, z;
            float yaw, pitch;
            taiga::WeatherState weather;
            int32_t biome;
            float sun;
            bool grounded;
            bool pom;
        };
        const ShotSpec shots[] = {
            {"01_spawn_overview",     0.0,  18.4,  27.2,  0.08f, -0.155f, taiga::WeatherState::ClearFrost,  0,  8.5f, false, false},
            {"02_closeup_twigs",     -4.2,  12.2,  15.2, -0.52f,  0.02f,  taiga::WeatherState::ClearFrost,  0, 14.0f, false, true},
            {"03_campfire_ao",        2.3,  11.0,  15.7,  0.84f, -0.32f,  taiga::WeatherState::BrokenDrift, 0,  6.5f, false, true},
            {"04_river_bridge",      -6.5,   9.4, -13.5,  0.46f, -0.24f,  taiga::WeatherState::ClearFrost,  0, 13.0f, false, true},
            {"05_watchtower_stairs",  8.2,   8.8,   7.2,  0.34f,  0.24f,  taiga::WeatherState::ClearFrost,  0,  9.5f, false, true},
            {"06_aurora_night",      -2.5,  11.8,  20.5,  0.34f,  0.08f,  taiga::WeatherState::AuroraNight, 3, -6.0f, false, false},
            {"07_watchtower_horizon",11.8,  22.0,  -4.4, -0.38f, -0.11f,  taiga::WeatherState::ClearFrost,  0,  7.0f, false, true},
            {"08_settings_trail",    -0.8,  12.6,  23.4,  0.06f, -0.26f,  taiga::WeatherState::ClearFrost,  0, 14.0f, false, true},
            {"09_wendigo_forest",     7.8,  11.6,  14.8,  1.25f, -0.02f,  taiga::WeatherState::AuroraNight, 0, -4.0f, false, false},
            {"10_wendigo_face",      12.3,  10.8,   9.8,  0.22f,  0.08f,  taiga::WeatherState::BrokenDrift, 0, 12.0f, false, false},
        };
        for (size_t si = 0; si < sizeof(shots) / sizeof(shots[0]); ++si) {
            const auto& s = shots[si];
            sim.set_view_state(s.x, s.y, s.z, s.yaw, s.pitch, s.weather, s.biome, s.sun, s.grounded, s.pom);
            if (si == 3) {
                sim.seed_demo_splash(4.2f, 1.42f);
                sim.set_ui_overrides(false, 2, 0, true, true, false);
            } else if (si == 7) {
                sim.seed_demo_footprints();
                sim.set_ui_overrides(true, 2, 1, true, true, true);
            } else if (si == 8) {
                // Towering 2x massive night forest stalker pose in open clearing + clawed snow trail + tunnel focus!
                float bx = 1.2f, bz = 0.5f;
                float by = taiga::HeightClipmap::terrain_height(bx, bz);
                double cam_y = static_cast<double>(by) + 2.65;
                sim.set_view_state(bx - 1.4, cam_y, bz + 9.4, 0.14f, 0.16f, s.weather, s.biome, s.sun, s.grounded, s.pom);
                sim.set_wendigo_preview(bx, bz, taiga::WendigoState::Stalk, -2.95f, 0.18f, 0.85f, 0.42f);
                sim.seed_wendigo_trail(bx, bz, -2.95f, 10);
                sim.set_ui_overrides(false, 2, 1, true, true, false);
            } else if (si == 9) {
                // Clear 3/4 close-up of 1.72x deer-skull Wendigo face, massive 1.4x shoulders & expression!
                float bx = 1.2f, bz = 0.5f;
                float by = taiga::HeightClipmap::terrain_height(bx, bz);
                double cam_y = static_cast<double>(by) + 5.15;
                sim.set_view_state(bx - 0.78, cam_y, bz + 2.45, 0.28f, -0.04f, s.weather, s.biome, s.sun, s.grounded, s.pom);
                sim.set_wendigo_preview(bx, bz, taiga::WendigoState::Hunt, 3.12f, 0.12f, 0.96f, 0.42f);
                sim.set_ui_overrides(false, 2, 1, false, false, false);
            } else {
                sim.set_ui_overrides(false, 2, 0, true, true, false);
            }
            // Step 18 warmup frames so async cell streamer + time-sliced CASCADED_3D & sky LUT converge completely!
            for (int f = 0; f < 18; ++f) {
                sim.step_and_render(0.016f, taiga::PlayerInput{}, gl, hwc);
            }
            std::string ppm_path = out_dir + "/" + s.name + ".ppm";
            save_backbuffer_ppm(ppm_path, W, H);
            GLenum err = glGetError();
            std::printf("[SHOT] %-20s draws=%u tris=%u camps=%zu cells=%u glErr=0x%X -> %s\n",
                        s.name, sim.last_draws(), sim.last_tris(), sim.camp_count(), sim.visible_cells(), err, ppm_path.c_str());
            gl.swap_and_invalidate();
        }
        sim.shutdown();
        gl.shutdown();
        return 0;
    }

    if (bench_mode) {
        sim.set_view_state(0.0, 14.0, 26.0, 0.0f, -0.06f, taiga::WeatherState::ClearFrost, 0, 10.0f, true);
        for (int w = 0; w < 12; ++w) sim.step_and_render(0.016f, taiga::PlayerInput{}, gl, hwc);
        glFinish();
        std::vector<double> step_ms, full_ms;
        step_ms.reserve(180);
        full_ms.reserve(180);
        for (int f = 0; f < 180; ++f) {
            taiga::PlayerInput pin{};
            pin.move_forward = 1.0f;
            pin.look_dx = (f % 30 < 15) ? 0.35f : -0.35f;
            auto t0 = std::chrono::steady_clock::now();
            sim.step_and_render(0.016f, pin, gl, hwc);
            auto t1 = std::chrono::steady_clock::now();
            gl.swap_and_invalidate();
            auto t2 = std::chrono::steady_clock::now();
            step_ms.push_back(std::chrono::duration<double, std::milli>(t1 - t0).count());
            full_ms.push_back(std::chrono::duration<double, std::milli>(t2 - t0).count());
        }
        std::sort(step_ms.begin(), step_ms.end());
        std::sort(full_ms.begin(), full_ms.end());
        double s_sum = 0.0, f_sum = 0.0;
        for (double v : step_ms) s_sum += v;
        for (double v : full_ms) f_sum += v;
        std::printf("[BENCH] step_and_render (CPU+GL): min=%.2fms avg=%.2fms p95=%.2fms max=%.2fms | vsync_total: avg=%.2fms max=%.2fms | draws=%u tris=%u glErr=0x%X\n",
                    step_ms.front(), s_sum / step_ms.size(), step_ms[step_ms.size() * 95 / 100], step_ms.back(),
                    f_sum / full_ms.size(), full_ms.back(),
                    sim.last_draws(), sim.last_tris(), glGetError());
        sim.shutdown();
        gl.shutdown();
        return 0;
    }

    auto prev = std::chrono::steady_clock::now();
    double fps_accum = 0.0;
    int fps_frames = 0;
    while (g_running) {
        MSG msg{};
        while (PeekMessageA(&msg, nullptr, 0, 0, PM_REMOVE)) {
            TranslateMessage(&msg);
            DispatchMessageA(&msg);
        }
        auto now = std::chrono::steady_clock::now();
        float dt = std::chrono::duration<float>(now - prev).count();
        prev = now;
        if (dt < 0.001f) dt = 0.001f;
        if (dt > 0.05f) dt = 0.05f;

        taiga::PlayerInput in{};
        if (g_keys['W'] || g_keys[VK_UP]) in.move_forward += 1.0f;
        if (g_keys['S'] || g_keys[VK_DOWN]) in.move_forward -= 1.0f;
        if (g_keys['D'] || g_keys[VK_RIGHT]) in.move_right += 1.0f;
        if (g_keys['A'] || g_keys[VK_LEFT]) in.move_right -= 1.0f;
        if (g_keys[VK_SPACE]) in.fly_up += 1.0f;
        if (g_keys['C'] || g_keys[VK_CONTROL]) in.fly_up -= 1.0f;
        in.look_dx = g_look_dx; g_look_dx = 0.0f;
        in.look_dy = g_look_dy; g_look_dy = 0.0f;
        in.cycle_weather = g_cycle_weather; g_cycle_weather = false;
        in.cycle_biome = g_cycle_biome; g_cycle_biome = false;
        in.chop_tree = g_chop_tree; g_chop_tree = false;
        in.toggle_walk = g_toggle_walk; g_toggle_walk = false;
        in.toggle_pom = g_toggle_pom; g_toggle_pom = false;
        in.toggle_menu = g_toggle_menu; g_toggle_menu = false;
        in.toggle_flashlight = g_toggle_flash; g_toggle_flash = false;
        in.cycle_blur = g_cycle_blur; g_cycle_blur = false;
        in.toggle_rays = g_toggle_rays; g_toggle_rays = false;
        in.toggle_refl = g_toggle_refl; g_toggle_refl = false;
        in.cycle_lod = g_cycle_lod; g_cycle_lod = false;
        in.toggle_stats = g_toggle_stats; g_toggle_stats = false;
        in.cycle_time = g_cycle_time; g_cycle_time = false;
        in.interact_act = g_interact_act; g_interact_act = false;
        in.attack_spear = g_attack_spear; g_attack_spear = false;
        in.toggle_walkie = g_toggle_walkie; g_toggle_walkie = false;
        in.cycle_marker = g_cycle_marker; g_cycle_marker = false;
        in.cycle_day = g_cycle_day; g_cycle_day = false;

        sim.step_and_render(dt, in, gl, hwc);
        g_menu_is_open = sim.is_menu_open();
        gl.swap_and_invalidate();

        fps_accum += dt;
        fps_frames++;
        if (fps_accum >= 0.4) {
            char title[192]{};
            std::snprintf(title, sizeof(title),
                          "Taiga GLES3 | %.0f FPS | %s | LOD:%d POM:%s | Draws=%u Tris=%u | Tab=Fly O=LOD P=POM",
                          fps_frames / fps_accum, sim.is_flying() ? "FLY" : "WALK", sim.lod_level(), sim.is_pom_enabled() ? "ON" : "OFF",
                          sim.last_draws(), sim.last_tris());
            SetWindowTextA(hwnd, title);
            fps_accum = 0.0;
            fps_frames = 0;
        }
    }

    sim.shutdown();
    gl.shutdown();
    return 0;
}
