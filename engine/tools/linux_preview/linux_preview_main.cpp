#include <GLES3/gl3.h>
#include "gameplay/sim_loop.hpp"
#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <dlfcn.h>
#include <string>
#include <thread>
#include <unistd.h>
#include <vector>

struct AAssetManager {
    std::string assets_root;
};

namespace {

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

std::string find_assets_dir() {
    char buf[4096]{};
    ssize_t len = readlink("/proc/self/exe", buf, sizeof(buf) - 1);
    std::string exe_dir = (len > 0) ? std::string(buf, static_cast<size_t>(len)) : ".";
    size_t sl = exe_dir.find_last_of('/');
    exe_dir = (sl != std::string::npos) ? exe_dir.substr(0, sl) : ".";
    const char* cands[] = {
        "",
        "/../../../app/src/main/assets",
        "/../../app/src/main/assets",
        "/../app/src/main/assets"
    };
    for (const char* rel : cands) {
        std::string probe = exe_dir + rel + "/world_assets.pak";
        if (access(probe.c_str(), R_OK) == 0) {
            return exe_dir + rel;
        }
    }
    return exe_dir;
}

// Minimal runtime SDL2 loader (no SDL2 dev headers needed) for interactive Linux preview.
struct SdlHost {
    void* lib = nullptr;
    void* window = nullptr;
    void* gl_ctx = nullptr;

    int (*init)(uint32_t) = nullptr;
    void (*quit)() = nullptr;
    void* (*create_window)(const char*, int, int, int, int, uint32_t) = nullptr;
    void (*destroy_window)(void*) = nullptr;
    void (*set_window_title)(void*, const char*) = nullptr;
    int (*gl_set_attr)(int, int) = nullptr;
    void* (*gl_create_ctx)(void*) = nullptr;
    void (*gl_delete_ctx)(void*) = nullptr;
    int (*gl_set_swap)(int) = nullptr;
    void (*gl_swap)(void*) = nullptr;
    int (*poll_event)(void*) = nullptr;
    const uint8_t* (*get_kb_state)(int*) = nullptr;

    bool load_and_create(int w, int h) {
        lib = dlopen("libSDL2-2.0.so.0", RTLD_LAZY);
        if (!lib) return false;
        init = reinterpret_cast<decltype(init)>(dlsym(lib, "SDL_Init"));
        quit = reinterpret_cast<decltype(quit)>(dlsym(lib, "SDL_Quit"));
        create_window = reinterpret_cast<decltype(create_window)>(dlsym(lib, "SDL_CreateWindow"));
        destroy_window = reinterpret_cast<decltype(destroy_window)>(dlsym(lib, "SDL_DestroyWindow"));
        set_window_title = reinterpret_cast<decltype(set_window_title)>(dlsym(lib, "SDL_SetWindowTitle"));
        gl_set_attr = reinterpret_cast<decltype(gl_set_attr)>(dlsym(lib, "SDL_GL_SetAttribute"));
        gl_create_ctx = reinterpret_cast<decltype(gl_create_ctx)>(dlsym(lib, "SDL_GL_CreateContext"));
        gl_delete_ctx = reinterpret_cast<decltype(gl_delete_ctx)>(dlsym(lib, "SDL_GL_DeleteContext"));
        gl_set_swap = reinterpret_cast<decltype(gl_set_swap)>(dlsym(lib, "SDL_GL_SetSwapInterval"));
        gl_swap = reinterpret_cast<decltype(gl_swap)>(dlsym(lib, "SDL_GL_SwapWindow"));
        poll_event = reinterpret_cast<decltype(poll_event)>(dlsym(lib, "SDL_PollEvent"));
        get_kb_state = reinterpret_cast<decltype(get_kb_state)>(dlsym(lib, "SDL_GetKeyboardState"));
        if (!init || !create_window || !gl_set_attr || !gl_create_ctx || !gl_swap || !poll_event || !get_kb_state) {
            return false;
        }
        if (init(0x00000020u) != 0) return false; // SDL_INIT_VIDEO
        gl_set_attr(17, 3); // SDL_GL_CONTEXT_MAJOR_VERSION
        gl_set_attr(18, 0); // SDL_GL_CONTEXT_MINOR_VERSION
        gl_set_attr(21, 4); // SDL_GL_CONTEXT_PROFILE_MASK = SDL_GL_CONTEXT_PROFILE_ES
        gl_set_attr(6, 24); // SDL_GL_DEPTH_SIZE
        window = create_window("Taiga GLES 3.0 Engine (Linux)", 0x1FFF0000, 0x1FFF0000, w, h, 0x00000002u | 0x00000004u);
        if (!window) return false;
        gl_ctx = gl_create_ctx(window);
        if (!gl_ctx) return false;
        if (gl_set_swap) gl_set_swap(0);
        return true;
    }

    void teardown() {
        if (gl_ctx && gl_delete_ctx) gl_delete_ctx(gl_ctx);
        if (window && destroy_window) destroy_window(window);
        if (quit) quit();
        if (lib) dlclose(lib);
    }
};

} // namespace

int main(int argc, char** argv) {
    bool capture_mode = false;
    bool capture_all_mode = false, valley = false;
    bool bench_mode = false;
    std::string out_dir = "shots";
    std::string assets_dir;
    for (int i = 1; i < argc; ++i) {
        if (std::strcmp(argv[i], "--capture") == 0) capture_mode = true;
        else if (std::strcmp(argv[i], "--valley") == 0) valley = capture_all_mode = true;
        else if (std::strcmp(argv[i], "--capture-all") == 0) capture_all_mode = true;
        else if (std::strcmp(argv[i], "--bench") == 0) bench_mode = true;
        else if (std::strcmp(argv[i], "--out") == 0 && i + 1 < argc) out_dir = argv[++i];
        else if (std::strcmp(argv[i], "--assets") == 0 && i + 1 < argc) assets_dir = argv[++i];
    }
    if (assets_dir.empty()) assets_dir = find_assets_dir();

    constexpr int W = 1200, H = 540;
    const bool headless = capture_mode || capture_all_mode || bench_mode;

    ANativeWindow win{};
    win.width = W;
    win.height = H;
    win.headless = headless;

    SdlHost sdl;
    if (!headless) {
        if (sdl.load_and_create(W, H)) {
            win.native_handle = -1; // Signal GlContext to use active SDL2 GLES3 context
        } else {
            std::fprintf(stderr, "SDL2 window unavailable; falling back to headless bench run.\n");
            win.headless = true;
            bench_mode = true;
        }
    }

    taiga::GlContext gl;
    taiga::HwcDisplayGovernor hwc;
    hwc.init(&win, W, H);
    if (!gl.init(&win, nullptr)) {
        std::fprintf(stderr, "EGL/GLES 3.0 init failed!\n");
        sdl.teardown();
        return 2;
    }

    AAssetManager mgr{assets_dir};
    taiga::GameSimulation sim;
    if (!sim.init(&mgr, gl, hwc)) {
        std::fprintf(stderr, "Failed loading world_assets.pak from: %s\n", assets_dir.c_str());
        gl.shutdown();
        sdl.teardown();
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
                float bx = 1.2f, bz = 0.5f;
                float by = taiga::HeightClipmap::terrain_height(bx, bz);
                double cam_y = static_cast<double>(by) + 2.65;
                sim.set_view_state(bx - 1.4, cam_y, bz + 9.4, 0.14f, 0.16f, s.weather, s.biome, s.sun, s.grounded, s.pom);
                sim.set_wendigo_preview(bx, bz, taiga::WendigoState::Stalk, -2.95f, 0.18f, 0.85f, 0.42f);
                sim.seed_wendigo_trail(bx, bz, -2.95f, 10);
                sim.set_ui_overrides(false, 2, 1, true, true, false);
            } else if (si == 9) {
                float bx = 1.2f, bz = 0.5f;
                float by = taiga::HeightClipmap::terrain_height(bx, bz);
                double cam_y = static_cast<double>(by) + 5.15;
                sim.set_view_state(bx - 0.78, cam_y, bz + 2.45, 0.28f, -0.04f, s.weather, s.biome, s.sun, s.grounded, s.pom);
                sim.set_wendigo_preview(bx, bz, taiga::WendigoState::Hunt, 3.12f, 0.12f, 0.96f, 0.42f);
                sim.set_ui_overrides(false, 2, 1, false, false, false);
            } else {
                sim.set_ui_overrides(false, 2, 0, true, true, false);
            }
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

    // The same real-time views are available in the interactive Linux preview.
    auto cabin_view = [&](bool fog) {
        sim.set_ui_overrides(false, 0, 2, true, true, false);
        sim.set_hud_hidden(true);
        sim.set_view_state(fog ? -2.4 : -7.5, fog ? 12.35 : 13.3, fog ? 8.5 : 25.8,
                           fog ? 2.00f : 0.79f, fog ? -0.055f : -0.115f,
                           fog ? taiga::WeatherState::FreezingFog : taiga::WeatherState::ClearFrost,
                           0, fog ? -2.5f : 6.0f, false, true);
    };
    if (capture_all_mode) {
        auto look_at = [](double cx, double cy, double cz, double tx, double ty, double tz, float& yaw, float& pitch) {
            double dx = tx - cx, dy = ty - cy, dz = tz - cz;
            double hz = std::max(1e-4, std::hypot(dx, dz));
            yaw = static_cast<float>(std::atan2(dx, -dz));
            pitch = static_cast<float>(std::atan2(dy, hz));
        };
        auto ground_at = [](double x, double z) -> double {
            return static_cast<double>(taiga::HeightClipmap::terrain_height(static_cast<float>(x), static_cast<float>(z)));
        };
        auto snap = [&](const char* name, int settle_frames = 18, const taiga::PlayerInput& pin = taiga::PlayerInput{}) {
            for (int f = 0; f < settle_frames; ++f) {
                sim.step_and_render(0.016f, (f == 0) ? pin : taiga::PlayerInput{}, gl, hwc);
            }
            std::string ppm_path = out_dir + "/" + name + ".ppm";
            save_backbuffer_ppm(ppm_path, W, H);
            GLenum err = glGetError();
            std::printf("[ALL]  %-30s draws=%u tris=%u cells=%u glErr=0x%X -> %s\n",
                        name, sim.last_draws(), sim.last_tris(), sim.visible_cells(), err, ppm_path.c_str());
            gl.swap_and_invalidate();
        };
        float yaw = 0.0f, pitch = 0.0f;
        const double riv_z0 = static_cast<double>(taiga::HeightClipmap::river_center_z(0.0f));
        const double riv_z18 = static_cast<double>(taiga::HeightClipmap::river_center_z(18.0f));
        const double riv_z26 = static_cast<double>(taiga::HeightClipmap::river_center_z(26.0f));
        const double cab_x = static_cast<double>(taiga::HeightClipmap::CABIN_X);
        const double cab_y = static_cast<double>(taiga::HeightClipmap::CABIN_BASE_Y);
        const double cab_z = static_cast<double>(taiga::HeightClipmap::CABIN_Z);
        const double twr_x = static_cast<double>(taiga::HeightClipmap::TOWER_X);
        const double twr_y = static_cast<double>(taiga::HeightClipmap::TOWER_BASE_Y);
        const double twr_z = static_cast<double>(taiga::HeightClipmap::TOWER_Z);

        if (valley) {
            sim.seed_demo_footprints();
            cabin_view(true);
            snap("blue_hour", 310);
            cabin_view(false);
            snap("golden_hour", 64);
            sim.shutdown();
            gl.shutdown();
            return 0;
        }

        // 1. World Overviews
        look_at(0.0, 42.0, 56.0, 2.0, 8.0, -4.0, yaw, pitch);
        sim.set_view_state(0.0, 42.0, 56.0, yaw, pitch, taiga::WeatherState::ClearFrost, 0, 12.0f, false, false);
        sim.set_ui_overrides(false, 0, 0, true, true, false);
        snap("01_aerial_valley_overview");

        sim.set_view_state(0.0, 18.4, 27.2, 0.08f, -0.155f, taiga::WeatherState::ClearFrost, 0, 8.5f, false, false);
        snap("02_spawn_trail_clearing");

        // 2. Cabin Exterior + Cabin Interior + Co-op Teammates & Trail Markers
        look_at(4.5, ground_at(4.5, 11.8) + 2.4, 11.8, cab_x, cab_y + 2.0, cab_z, yaw, pitch);
        sim.set_view_state(4.5, ground_at(4.5, 11.8) + 2.4, 11.8, yaw, pitch, taiga::WeatherState::ClearFrost, 0, 13.0f, false, true);
        snap("03_cabin_exterior_front");

        look_at(cab_x - 1.0, cab_y + 1.65, cab_z - 1.85, cab_x + 1.55, cab_y + 0.90, cab_z + 1.10, yaw, pitch);
        sim.set_view_state(cab_x - 1.0, cab_y + 1.65, cab_z - 1.85, yaw, pitch, taiga::WeatherState::ClearFrost, 0, 12.0f, false, true);
        snap("04_cabin_interior_stove");

        // Place a lit ResinFireTrap + TrailLantern right beside cabin porch & frame teammates
        {
            taiga::PlayerInput drop_m{};
            drop_m.interact_act = true;
            look_at(5.0, ground_at(5.0, 14.0) + 1.9, 14.0, cab_x - 1.0, cab_y + 1.1, cab_z - 2.0, yaw, pitch);
            sim.set_view_state(5.0, ground_at(5.0, 14.0) + 1.9, 14.0, yaw, pitch, taiga::WeatherState::BrokenDrift, 0, 7.5f, false, true);
            sim.step_and_render(0.016f, drop_m, gl, hwc);
            gl.swap_and_invalidate();
            look_at(3.4, ground_at(3.4, 12.8) + 2.1, 12.8, cab_x - 0.8, cab_y + 1.1, cab_z - 2.0, yaw, pitch);
            sim.set_view_state(3.4, ground_at(3.4, 12.8) + 2.1, 12.8, yaw, pitch, taiga::WeatherState::BrokenDrift, 0, 7.5f, false, true);
            snap("05_coop_teammates_markers");
        }

        // 3. Campsite, Watchtower, Pond, River Bridge, Thin Ice
        double camp_y = ground_at(4.6, 13.8);
        look_at(1.8, camp_y + 2.2, 16.6, 4.6, camp_y + 0.8, 13.8, yaw, pitch);
        sim.set_view_state(1.8, camp_y + 2.2, 16.6, yaw, pitch, taiga::WeatherState::BrokenDrift, 0, 6.5f, false, true);
        snap("06_campsite_fire_shelter");

        look_at(7.8, ground_at(7.8, 10.5) + 2.4, 10.5, twr_x, twr_y + 7.5, twr_z, yaw, pitch);
        sim.set_view_state(7.8, ground_at(7.8, 10.5) + 2.4, 10.5, yaw, pitch, taiga::WeatherState::ClearFrost, 0, 11.0f, false, true);
        snap("07_watchtower_exterior");

        look_at(twr_x - 0.2, twr_y + 13.25 * taiga::HeightClipmap::TOWER_Y_SCALE + 1.95, twr_z - 0.8, -8.0, 6.0, -32.0, yaw, pitch);
        sim.set_view_state(twr_x - 0.2, twr_y + 13.25 * taiga::HeightClipmap::TOWER_Y_SCALE + 1.95, twr_z - 0.8, yaw, pitch, taiga::WeatherState::ClearFrost, 0, 7.0f, false, true);
        snap("08_watchtower_top_deck");

        look_at(-10.5, 9.8, 11.0, -5.2, 7.7, 6.2, yaw, pitch);
        sim.set_view_state(-10.5, 9.8, 11.0, yaw, pitch, taiga::WeatherState::ClearFrost, 0, 13.5f, false, true);
        snap("09_pond_water_reflection");

        sim.set_view_state(-6.5, 9.4, -13.5, 0.46f, -0.24f, taiga::WeatherState::ClearFrost, 0, 13.0f, false, true);
        sim.seed_demo_splash(4.2f, 1.45f);
        snap("10_river_bridge_splash");

        look_at(12.0, 7.6, riv_z18 + 9.5, 26.0, 4.2, riv_z26, yaw, pitch);
        sim.set_view_state(12.0, 7.6, riv_z18 + 9.5, yaw, pitch, taiga::WeatherState::ClearFrost, 0, 15.0f, false, true);
        snap("11_river_thin_ice");

        // 4. Vegetation, POM & Footprints (chopped tree shot captured after biome comparison so trees remain intact!)
        sim.set_view_state(-4.2, 12.2, 15.2, -0.52f, 0.02f, taiga::WeatherState::ClearFrost, 0, 14.0f, false, true);
        snap("12_closeup_twigs_bark_pom");

        sim.seed_demo_footprints();
        sim.set_view_state(-0.8, 12.6, 23.4, 0.06f, -0.26f, taiga::WeatherState::ClearFrost, 0, 14.0f, false, true);
        snap("13_snow_footprints_trail");

        // 5. Wildlife (108-Animal VAT Caribou Herd across clearings)
        look_at(13.5, ground_at(13.5, 24.5) + 2.5, 24.5, 21.0, ground_at(21.0, 31.0) + 1.1, 31.0, yaw, pitch);
        sim.set_view_state(13.5, ground_at(13.5, 24.5) + 2.5, 24.5, yaw, pitch, taiga::WeatherState::ClearFrost, 0, 13.0f, false, true);
        snap("15_wildlife_caribou_east", 36);

        look_at(-11.5, ground_at(-11.5, 35.0) + 2.6, 35.0, -20.5, ground_at(-20.5, 26.5) + 1.1, 26.5, yaw, pitch);
        sim.set_view_state(-11.5, ground_at(-11.5, 35.0) + 2.6, 35.0, yaw, pitch, taiga::WeatherState::ClearFrost, 0, 13.0f, false, true);
        snap("16_wildlife_caribou_west", 36);

        // 6. All 5 Weather States
        look_at(-2.0, 15.5, 22.0, 8.0, 11.0, 0.0, yaw, pitch);
        sim.set_view_state(-2.0, 15.5, 22.0, yaw, pitch, taiga::WeatherState::ClearFrost, 0, 11.0f, false, false);
        snap("17_weather_clear_frost");

        sim.set_view_state(-2.0, 15.5, 22.0, yaw, pitch, taiga::WeatherState::BrokenDrift, 0, 11.0f, false, false);
        snap("18_weather_broken_drift", 28);

        look_at(-2.0, 14.5, 20.0, cab_x, cab_y + 1.5, cab_z - 2.0, yaw, pitch);
        sim.set_view_state(-2.0, 14.5, 20.0, yaw, pitch, taiga::WeatherState::Blizzard, 0, 8.0f, false, false);
        snap("19_weather_blizzard", 28);

        look_at(-6.0, 11.2, 12.0, 4.6, camp_y + 0.8, 13.8, yaw, pitch);
        sim.set_view_state(-6.0, 11.2, 12.0, yaw, pitch, taiga::WeatherState::FreezingFog, 0, 9.0f, false, false);
        sim.set_ui_overrides(false, 0, 2, true, true, false);
        snap("20_weather_freezing_fog", 28);

        sim.set_ui_overrides(false, 0, 0, true, true, false);
        look_at(-2.5, 11.8, 20.5, 6.0, 16.5, 2.0, yaw, pitch);
        sim.set_view_state(-2.5, 11.8, 20.5, yaw, pitch, taiga::WeatherState::AuroraNight, 0, -6.0f, false, false);
        snap("21_weather_aurora_night");

        // 7. Time-of-Day, Sun Shafts & Night Flashlight
        look_at(0.0, 18.4, 27.2, 6.0, 10.5, 8.0, yaw, pitch);
        sim.set_view_state(0.0, 18.4, 27.2, yaw, pitch, taiga::WeatherState::ClearFrost, 0, 28.0f, false, false);
        snap("22_time_high_noon");

        sim.set_view_state(-4.5, ground_at(-4.5, 20.5) + 2.6, 20.5, 0.88f, 0.08f, taiga::WeatherState::ClearFrost, 0, 4.5f, false, false);
        sim.set_ui_overrides(false, 0, 2, true, true, false);
        snap("23_time_golden_sunset_shafts");

        look_at(2.5, ground_at(2.5, 14.5) + 2.1, 14.5, cab_x, cab_y + 1.6, cab_z, yaw, pitch);
        sim.set_view_state(2.5, ground_at(2.5, 14.5) + 2.1, 14.5, yaw, pitch, taiga::WeatherState::AuroraNight, 0, -6.0f, false, false);
        sim.set_ui_overrides(false, 0, 1, false, true, false);
        snap("24_time_midnight_flashlight");

        // 8. All 4 Biomes (SNOW, TAIG, FALL, DARK)
        sim.set_ui_overrides(false, 0, 2, true, true, false);
        look_at(0.0, 17.5, 26.0, 6.5, 11.5, 8.0, yaw, pitch);
        sim.set_view_state(0.0, 17.5, 26.0, yaw, pitch, taiga::WeatherState::ClearFrost, 0, 12.0f, false, false);
        snap("25_biome_0_snow");
        sim.set_view_state(0.0, 17.5, 26.0, yaw, pitch, taiga::WeatherState::ClearFrost, 1, 12.0f, false, false);
        snap("26_biome_1_taiga");
        sim.set_view_state(0.0, 17.5, 26.0, yaw, pitch, taiga::WeatherState::ClearFrost, 2, 12.0f, false, false);
        snap("27_biome_2_autumn_fall");
        sim.set_view_state(0.0, 17.5, 26.0, yaw, pitch, taiga::WeatherState::ClearFrost, 3, 6.0f, false, false);
        snap("28_biome_3_dark_haunted");

        // 4b. Live Tree Chop & Sideways Mid-Air Falling Tree Capture
        {
            double ty = ground_at(-2.8, 11.8);
            double cy = ground_at(-5.2, 14.2) + 2.5;
            look_at(-5.2, cy, 14.2, -2.8, ty + 4.2, 11.8, yaw, pitch);
            sim.set_view_state(-5.2, cy, 14.2, yaw, pitch, taiga::WeatherState::ClearFrost, 0, 12.0f, false, true);
            taiga::PlayerInput chop{};
            chop.chop_tree = true;
            sim.step_and_render(0.016f, chop, gl, hwc);
            gl.swap_and_invalidate();
            look_at(2.8, ground_at(2.8, 14.8) + 2.8, 14.8, -2.4, ty + 3.2, 11.4, yaw, pitch);
            sim.set_view_state(2.8, ground_at(2.8, 14.8) + 2.8, 14.8, yaw, pitch, taiga::WeatherState::ClearFrost, 0, 12.0f, false, true);
            snap("14_tree_falling_chop", 28);
        }

        // 9. Horror Elements, Wendigo States & HUD/Settings UI
        sim.spawn_carcass_preview(3.5f, 17.5f, -0.4f);
        look_at(1.2, ground_at(1.2, 20.8) + 1.9, 20.8, 3.5, ground_at(3.5, 17.5) + 1.3, 17.5, yaw, pitch);
        sim.set_view_state(1.2, ground_at(1.2, 20.8) + 1.9, 20.8, yaw, pitch, taiga::WeatherState::BrokenDrift, 0, 6.0f, false, true);
        snap("29_uncanny_carcass_totem");

        {
            float bx = 1.2f, bz = 0.5f;
            float by = taiga::HeightClipmap::terrain_height(bx, bz);
            sim.set_view_state(bx - 1.4, by + 2.65, bz + 9.4, 0.14f, 0.16f, taiga::WeatherState::AuroraNight, 0, -4.0f, false, false);
            sim.set_wendigo_preview(bx, bz, taiga::WendigoState::Stalk, -2.95f, 0.18f, 0.85f, 0.42f);
            sim.seed_wendigo_trail(bx, bz, -2.95f, 10);
            sim.set_ui_overrides(false, 2, 1, true, true, false);
            snap("30_wendigo_forest_stalk");

            sim.set_view_state(bx - 0.78, by + 5.15, bz + 2.45, 0.28f, -0.04f, taiga::WeatherState::BrokenDrift, 0, 12.0f, false, false);
            sim.set_wendigo_preview(bx, bz, taiga::WendigoState::Hunt, 3.12f, 0.12f, 0.96f, 0.42f);
            sim.set_ui_overrides(false, 2, 1, false, false, false);
            snap("31_wendigo_hunt_face_closeup");
        }

        look_at(0.0, 18.4, 27.2, 4.0, 11.0, 10.0, yaw, pitch);
        sim.set_view_state(0.0, 18.4, 27.2, yaw, pitch, taiga::WeatherState::ClearFrost, 0, 10.0f, false, true);
        sim.set_ui_overrides(false, 2, 1, true, true, true, 1);
        snap("32_hud_stats_survival");

        sim.set_view_state(-0.8, 12.6, 23.4, 0.06f, -0.26f, taiga::WeatherState::ClearFrost, 0, 14.0f, false, true);
        sim.set_ui_overrides(true, 2, 1, true, true, true, 0);
        snap("33_settings_drawer_open");

        sim.set_ui_overrides(false, 0, 0, false, false, false);
        auto street = [&](const char* name, double x, double y, double z, double tx, double ty, double tz, float hour) {
            look_at(x,y,z,tx,ty,tz,yaw,pitch);
            sim.set_view_state(x,y,z,yaw,pitch,taiga::WeatherState::ClearFrost,0,hour,false,false);
            snap(name,64);
        };
        street("34_village_approach",4,ground_at(4,-41)+2.1,-41,7,9,-63,8.5f);
        street("35_village_lane",2,ground_at(2,-75)+2.1,-75,5,17,-111,8.5f);
        street("36_village_overlook",33,42,-32,3,5,-87,8.5f);
        street("37_village_dusk",1,ground_at(1,-86)+2.1,-86,6,17,-112,16.7f);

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
        std::printf("[BENCH] step_and_render (CPU+GL): min=%.2fms avg=%.2fms p95=%.2fms max=%.2fms | swap_total: avg=%.2fms max=%.2fms | draws=%u tris=%u glErr=0x%X\n",
                    step_ms.front(), s_sum / step_ms.size(), step_ms[step_ms.size() * 95 / 100], step_ms.back(),
                    f_sum / full_ms.size(), full_ms.back(),
                    sim.last_draws(), sim.last_tris(), glGetError());
        sim.shutdown();
        gl.shutdown();
        return 0;
    }

    // Interactive SDL2 event loop
    struct SdlEventBuf { uint32_t type; uint8_t pad[124]; };
    bool running = true;
    bool dragging = false;
    int last_x = 0, last_y = 0;
    auto prev = std::chrono::steady_clock::now();
    double fps_accum = 0.0;
    double work_accum_ms = 0.0;
    int fps_frames = 0;

    // Track edge-triggered keys using SDL scancodes: W=26, A=4, S=22, D=7, Space=44, C=6, Tab=43, Esc=41
    // F=9, P=19, L=15, M=16, R=21, K=14, O=18, T=23, V=25, B=5, E=8, Q=20, X=27, Z=29, Y=28, G=10, N=17
    bool prev_edge[32]{};
    auto edge_key = [&](const uint8_t* kb, int sc, int slot) -> bool {
        bool down = kb && kb[sc] != 0;
        bool trig = down && !prev_edge[slot];
        prev_edge[slot] = down;
        return trig;
    };

    while (running) {
        SdlEventBuf ev{};
        float look_dx = 0.0f, look_dy = 0.0f;
        while (sdl.poll_event(&ev)) {
            if (ev.type == 0x100) running = false; // SDL_QUIT
            else if (ev.type == 0x401) { // SDL_MOUSEBUTTONDOWN
                dragging = true;
                std::memcpy(&last_x, ev.pad + 16, sizeof(int));
                std::memcpy(&last_y, ev.pad + 20, sizeof(int));
            } else if (ev.type == 0x402) { // SDL_MOUSEBUTTONUP
                dragging = false;
            } else if (ev.type == 0x400 && dragging) { // SDL_MOUSEMOTION
                int x = 0, y = 0;
                std::memcpy(&x, ev.pad + 16, sizeof(int));
                std::memcpy(&y, ev.pad + 20, sizeof(int));
                look_dx += static_cast<float>(x - last_x);
                look_dy += static_cast<float>(y - last_y);
                last_x = x;
                last_y = y;
            }
        }
        const uint8_t* kb = sdl.get_kb_state(nullptr);
        if (kb && kb[41]) running = false; // Escape

        auto now = std::chrono::steady_clock::now();
        float raw_dt = std::chrono::duration<float>(now - prev).count();
        prev = now;
        float dt = std::clamp(raw_dt, 0.001f, 0.05f);

        taiga::PlayerInput in{};
        if (kb) {
            if (kb[26] || kb[82]) in.move_forward += 1.0f;
            if (kb[22] || kb[81]) in.move_forward -= 1.0f;
            if (kb[7]  || kb[79]) in.move_right += 1.0f;
            if (kb[4]  || kb[80]) in.move_right -= 1.0f;
            if (kb[44]) in.fly_up += 1.0f;
            if (kb[6])  in.fly_up -= 1.0f;
        }
        in.look_dx = look_dx;
        in.look_dy = look_dy;
        in.cycle_weather = edge_key(kb, 25, 0);
        in.cycle_biome = edge_key(kb, 5, 1);
        in.chop_tree = edge_key(kb, 9, 2);
        in.toggle_walk = edge_key(kb, 43, 3);
        in.toggle_pom = edge_key(kb, 19, 4);
        in.toggle_menu = edge_key(kb, 10, 5);
        in.toggle_flashlight = edge_key(kb, 15, 6);
        in.cycle_blur = edge_key(kb, 16, 7);
        in.toggle_rays = edge_key(kb, 21, 8);
        in.toggle_refl = edge_key(kb, 14, 9);
        in.cycle_lod = edge_key(kb, 18, 10);
        in.toggle_stats = edge_key(kb, 17, 11);
        in.cycle_time = edge_key(kb, 23, 12);
        in.interact_act = edge_key(kb, 8, 13);
        in.attack_spear = edge_key(kb, 20, 14);
        in.toggle_walkie = edge_key(kb, 27, 15);
        in.cycle_marker = edge_key(kb, 29, 16);
        in.cycle_day = edge_key(kb, 28, 17);
        if (edge_key(kb, 64, 18)) cabin_view(false); // F7
        if (edge_key(kb, 65, 19)) cabin_view(true);  // F8
        if (edge_key(kb, 66, 20)) sim.set_hud_hidden(!sim.settings().hide_hud); // F9
        in.toggle_pause = edge_key(kb, 13, 21) || edge_key(kb, 67, 22); // J or F10

        sim.step_and_render(dt, in, gl, hwc);
        gl.swap_and_invalidate();
        sdl.gl_swap(sdl.window);
        auto frame_end = std::chrono::steady_clock::now();
        work_accum_ms += std::chrono::duration<double, std::milli>(frame_end - now).count();

        fps_accum += raw_dt;
        fps_frames++;
        if (fps_accum >= 0.4 && sdl.set_window_title) {
            char title[192]{};
            std::snprintf(title, sizeof(title),
                          "Taiga GLES3 (Linux) | %.0f FPS (%.2fms) | %s%s | LOD:%d POM:%s | Draws=%u Tris=%u Culled=%u",
                          fps_frames / fps_accum, work_accum_ms / fps_frames, sim.is_flying() ? "FLY" : "WALK",
                          sim.is_time_paused() ? " [PAUSED]" : "", sim.lod_level(),
                          sim.is_pom_enabled() ? "ON" : "OFF", sim.last_draws(), sim.last_tris(), sim.last_crown_culled());
            sdl.set_window_title(sdl.window, title);
            fps_accum = 0.0;
            work_accum_ms = 0.0;
            fps_frames = 0;
        }

        auto target_end = now + std::chrono::duration_cast<std::chrono::steady_clock::duration>(
            std::chrono::duration<double>(1.0 / 60.0));
        if (target_end > std::chrono::steady_clock::now()) {
            std::this_thread::sleep_until(target_end);
        }
    }

    sim.shutdown();
    gl.shutdown();
    sdl.teardown();
    return 0;
}
