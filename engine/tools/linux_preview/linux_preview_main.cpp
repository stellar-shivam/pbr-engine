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

struct FeelSliderSpec {
    const char* name;
    float min_v, max_v;
    float taiga::FeelConfig::* member;
    int decimals;
};

static constexpr FeelSliderSpec kFeelSliders[] = {
    {"WALK SPD",   1.5f,  12.0f,  &taiga::FeelConfig::walk_speed,   2},
    {"FLY SPD",    4.0f,  40.0f,  &taiga::FeelConfig::fly_speed,    1},
    {"LOOK SENS",  0.001f, 0.012f,&taiga::FeelConfig::look_sens,    4},
    {"CAM SMOOTH", 6.0f,  60.0f,  &taiga::FeelConfig::rot_smooth,   1},
    {"FOV DEG",    34.0f, 75.0f,  &taiga::FeelConfig::fov_deg,      1},
    {"CAM SHAKE",  0.0f,  3.0f,   &taiga::FeelConfig::shake_mul,    2},
    {"WIND MUL",   0.0f,  3.0f,   &taiga::FeelConfig::wind_mul,     2},
    {"BLUR MUL",   0.0f,  2.5f,   &taiga::FeelConfig::blur_mul,     2},
    {"EXPOSURE",   0.5f,  2.0f,   &taiga::FeelConfig::exposure_mul, 2},
};
static constexpr int kNumFeelSliders = static_cast<int>(sizeof(kFeelSliders) / sizeof(kFeelSliders[0]));

static constexpr FeelSliderSpec kCloudSliders[] = {
    {"CLD SIZE",   0.35f,  2.50f, &taiga::FeelConfig::cloud_scale,      2},
    {"CLD SHAPE",  0.25f,  2.00f, &taiga::FeelConfig::cloud_shape,      2},
    {"CLD COVER", -0.45f,  0.45f, &taiga::FeelConfig::cloud_cover_bias, 2},
    {"CLD SUNLIT", 0.20f,  2.50f, &taiga::FeelConfig::cloud_sun_lit,    2},
    {"CLD CNTRST", 0.25f,  2.00f, &taiga::FeelConfig::cloud_contrast,   2},
    {"CLD WARMTH", 0.60f,  1.60f, &taiga::FeelConfig::cloud_warmth,     2},
    {"CLD SHADE",  0.30f,  1.60f, &taiga::FeelConfig::cloud_shade,      2},
    {"CLD SPEED",  0.00f,  5.00f, &taiga::FeelConfig::cloud_speed,      2},
};
static constexpr int kNumCloudSliders = static_cast<int>(sizeof(kCloudSliders) / sizeof(kCloudSliders[0]));

static constexpr FeelSliderSpec kStickSliders[] = {
    {"STK UV X",   0.10f,  5.00f, &taiga::FeelConfig::stick_uv_x,       2},
    {"STK UV Y",   0.10f,  5.00f, &taiga::FeelConfig::stick_uv_y,       2},
    {"STK WIDTH",  0.35f,  2.50f, &taiga::FeelConfig::stick_width,      2},
    {"STK HEIGHT", 0.35f,  2.50f, &taiga::FeelConfig::stick_height,     2},
    {"STK AO",     0.05f,  0.90f, &taiga::FeelConfig::stick_ao,         2},
    {"STK FROST",  0.00f,  1.50f, &taiga::FeelConfig::stick_frost,      2},
    {"STK BRIGHT", 0.35f,  2.20f, &taiga::FeelConfig::stick_bright,     2},
    {"STK COLLAR", 0.00f,  0.40f, &taiga::FeelConfig::stick_collar,     2},
};
static constexpr int kNumStickSliders = static_cast<int>(sizeof(kStickSliders) / sizeof(kStickSliders[0]));

static constexpr FeelSliderSpec kAoSliders[] = {
    {"AO VERTEX",  0.00f,  1.50f, &taiga::FeelConfig::ao_vertex,        2},
    {"AO CAVITY",  0.00f,  1.50f, &taiga::FeelConfig::ao_cavity,        2},
    {"AO CANOPY",  0.00f,  1.50f, &taiga::FeelConfig::ao_canopy,        2},
    {"AO FLOOR",   0.00f,  0.80f, &taiga::FeelConfig::ao_canopy_floor,  2},
    {"AO BOUNCE",  0.00f,  1.80f, &taiga::FeelConfig::ao_bounce,        2},
    {"AO DECAL",   0.00f,  1.50f, &taiga::FeelConfig::ao_decal,         2},
};
static constexpr int kNumAoSliders = static_cast<int>(sizeof(kAoSliders) / sizeof(kAoSliders[0]));

static constexpr FeelSliderSpec kWindSliders[] = {
    {"WND SWAY",   0.00f,  0.60f, &taiga::FeelConfig::wind_sway,        3},
    {"WND GUST",   0.00f,  2.50f, &taiga::FeelConfig::wind_gust,        2},
    {"WND FLUTTR", 0.00f,  0.35f, &taiga::FeelConfig::wind_flutter,     3},
    {"WND JITTER", 0.00f,  0.20f, &taiga::FeelConfig::wind_jitter,      3},
    {"WND FREQ",   0.20f,  4.00f, &taiga::FeelConfig::wind_freq,        2},
    {"WND HEIGHT", 0.00f,  1.00f, &taiga::FeelConfig::wind_height,      2},
};
static constexpr int kNumWindSliders = static_cast<int>(sizeof(kWindSliders) / sizeof(kWindSliders[0]));

static constexpr FeelSliderSpec kLeafSliders[] = {
    {"LF UV X",    0.25f,  4.00f, &taiga::FeelConfig::leaf_uv_x,        2},
    {"LF UV Y",    0.25f,  4.00f, &taiga::FeelConfig::leaf_uv_y,        2},
    {"LF ALPHA",   0.15f,  0.85f, &taiga::FeelConfig::leaf_alpha,       2},
    {"LF SNOW",    0.00f,  2.00f, &taiga::FeelConfig::leaf_snow,        2},
    {"LF BRIGHT",  0.30f,  2.20f, &taiga::FeelConfig::leaf_bright,      2},
    {"LF WRAP",    0.00f,  1.00f, &taiga::FeelConfig::leaf_wrap,        2},
};
static constexpr int kNumLeafSliders = static_cast<int>(sizeof(kLeafSliders) / sizeof(kLeafSliders[0]));

static constexpr FeelSliderSpec kGunSliders[] = {
    {"GUN X",     -0.40f,  0.60f, &taiga::FeelConfig::gun_x,            3},
    {"GUN Y",     -0.50f,  0.30f, &taiga::FeelConfig::gun_y,            3},
    {"GUN Z",      0.15f,  1.00f, &taiga::FeelConfig::gun_z,            3},
    {"GUN SCALE",  0.30f,  2.50f, &taiga::FeelConfig::gun_scale,        2},
    {"GUN YAW",  -90.00f, 90.00f, &taiga::FeelConfig::gun_yaw_deg,      1},
    {"GUN PITCH",-60.00f, 60.00f, &taiga::FeelConfig::gun_pitch_deg,    1},
    {"GUN ROLL", -60.00f, 60.00f, &taiga::FeelConfig::gun_roll_deg,     1},
    {"GUN BOB",    0.00f,  3.00f, &taiga::FeelConfig::gun_bob,          2},
};
static constexpr int kNumGunSliders = static_cast<int>(sizeof(kGunSliders) / sizeof(kGunSliders[0]));

static constexpr FeelSliderSpec kTreeSliders[] = {
    {"TRUNK 3D",   0.00f,  1.00f, &taiga::FeelConfig::tree_trunk_on,    0},
    {"TRUNK SDF",  0.00f,  1.00f, &taiga::FeelConfig::tree_sdf_on,      0},
    {"LOD0 CORE",  0.00f,  1.00f, &taiga::FeelConfig::tree_core_on,     0},
    {"TWIG LEAF",  0.00f,  1.00f, &taiga::FeelConfig::tree_twig_on,     0},
    {"LOD1 LEAF",  0.00f,  1.00f, &taiga::FeelConfig::tree_lod1_on,     0},
    {"LOD2 SPIRE", 0.00f,  1.00f, &taiga::FeelConfig::tree_lod2_on,     0},
    {"SHADOWS",    0.00f,  1.00f, &taiga::FeelConfig::tree_shadow_on,   0},
    {"LOD MUL",    0.40f,  3.00f, &taiga::FeelConfig::tree_lod_mul,     2},
};
static constexpr int kNumTreeSliders = static_cast<int>(sizeof(kTreeSliders) / sizeof(kTreeSliders[0]));

static std::string feel_to_json(const taiga::FeelConfig& f) {
    char buf[3072]{};
    std::snprintf(buf, sizeof(buf),
        "{\n"
        "  \"walk_speed\": %.3f,\n"
        "  \"fly_speed\": %.2f,\n"
        "  \"look_sens\": %.5f,\n"
        "  \"rot_smooth\": %.2f,\n"
        "  \"fov_deg\": %.2f,\n"
        "  \"shake_mul\": %.3f,\n"
        "  \"wind_mul\": %.3f,\n"
        "  \"blur_mul\": %.3f,\n"
        "  \"exposure_mul\": %.3f,\n"
        "  \"cloud_scale\": %.3f,\n"
        "  \"cloud_shape\": %.3f,\n"
        "  \"cloud_cover_bias\": %.3f,\n"
        "  \"cloud_sun_lit\": %.3f,\n"
        "  \"cloud_contrast\": %.3f,\n"
        "  \"cloud_warmth\": %.3f,\n"
        "  \"cloud_shade\": %.3f,\n"
        "  \"cloud_speed\": %.3f,\n"
        "  \"stick_uv_x\": %.3f,\n"
        "  \"stick_uv_y\": %.3f,\n"
        "  \"stick_width\": %.3f,\n"
        "  \"stick_height\": %.3f,\n"
        "  \"stick_ao\": %.3f,\n"
        "  \"stick_frost\": %.3f,\n"
        "  \"stick_bright\": %.3f,\n"
        "  \"stick_collar\": %.3f,\n"
        "  \"ao_vertex\": %.3f,\n"
        "  \"ao_cavity\": %.3f,\n"
        "  \"ao_canopy\": %.3f,\n"
        "  \"ao_canopy_floor\": %.3f,\n"
        "  \"ao_bounce\": %.3f,\n"
        "  \"ao_decal\": %.3f,\n"
        "  \"wind_sway\": %.3f,\n"
        "  \"wind_gust\": %.3f,\n"
        "  \"wind_flutter\": %.3f,\n"
        "  \"wind_jitter\": %.3f,\n"
        "  \"wind_freq\": %.3f,\n"
        "  \"wind_height\": %.3f,\n"
        "  \"leaf_uv_x\": %.3f,\n"
        "  \"leaf_uv_y\": %.3f,\n"
        "  \"leaf_alpha\": %.3f,\n"
        "  \"leaf_snow\": %.3f,\n"
        "  \"leaf_bright\": %.3f,\n"
        "  \"leaf_wrap\": %.3f,\n"
        "  \"gun_x\": %.3f,\n"
        "  \"gun_y\": %.3f,\n"
        "  \"gun_z\": %.3f,\n"
        "  \"gun_scale\": %.3f,\n"
        "  \"gun_yaw_deg\": %.2f,\n"
        "  \"gun_pitch_deg\": %.2f,\n"
        "  \"gun_roll_deg\": %.2f,\n"
        "  \"gun_bob\": %.3f\n"
        "}\n",
        f.walk_speed, f.fly_speed, f.look_sens, f.rot_smooth,
        f.fov_deg, f.shake_mul, f.wind_mul, f.blur_mul, f.exposure_mul,
        f.cloud_scale, f.cloud_shape, f.cloud_cover_bias, f.cloud_sun_lit,
        f.cloud_contrast, f.cloud_warmth, f.cloud_shade, f.cloud_speed,
        f.stick_uv_x, f.stick_uv_y, f.stick_width, f.stick_height,
        f.stick_ao, f.stick_frost, f.stick_bright, f.stick_collar,
        f.ao_vertex, f.ao_cavity, f.ao_canopy, f.ao_canopy_floor,
        f.ao_bounce, f.ao_decal,
        f.wind_sway, f.wind_gust, f.wind_flutter, f.wind_jitter,
        f.wind_freq, f.wind_height,
        f.leaf_uv_x, f.leaf_uv_y, f.leaf_alpha, f.leaf_snow,
        f.leaf_bright, f.leaf_wrap,
        f.gun_x, f.gun_y, f.gun_z, f.gun_scale,
        f.gun_yaw_deg, f.gun_pitch_deg, f.gun_roll_deg, f.gun_bob);
    return buf;
}

static bool export_feel_json(const taiga::FeelConfig& f, const char* path = "feel_config.json") {
    std::string js = feel_to_json(f);
    FILE* fp = std::fopen(path, "wb");
    if (!fp) return false;
    std::fwrite(js.data(), 1, js.size(), fp);
    std::fclose(fp);
    std::printf("\n[FEEL_JSON] Saved %s:\n%s\n", path, js.c_str());
    std::fflush(stdout);
    // Best-effort clipboard copy on Wayland/X11
    if (FILE* cl = popen("wl-copy 2>/dev/null || xclip -selection clipboard 2>/dev/null", "w")) {
        std::fwrite(js.data(), 1, js.size(), cl);
        pclose(cl);
    }
    return true;
}

static void load_feel_json(taiga::FeelConfig& f, const char* path = "feel_config.json") {
    FILE* fp = std::fopen(path, "rb");
    if (!fp) return;
    char buf[3072]{};
    size_t n = std::fread(buf, 1, sizeof(buf) - 1, fp);
    std::fclose(fp);
    if (n == 0) return;
    auto read_key = [&](const char* key, float& dst) {
        std::string pat = std::string("\"") + key + "\"";
        if (const char* p = std::strstr(buf, pat.c_str())) {
            if (const char* col = std::strchr(p + pat.size(), ':')) {
                float v = 0.0f;
                if (std::sscanf(col + 1, "%f", &v) == 1) dst = v;
            }
        }
    };
    read_key("walk_speed", f.walk_speed);
    read_key("fly_speed", f.fly_speed);
    read_key("look_sens", f.look_sens);
    read_key("rot_smooth", f.rot_smooth);
    read_key("fov_deg", f.fov_deg);
    read_key("shake_mul", f.shake_mul);
    read_key("wind_mul", f.wind_mul);
    read_key("blur_mul", f.blur_mul);
    read_key("exposure_mul", f.exposure_mul);
    read_key("cloud_scale", f.cloud_scale);
    read_key("cloud_shape", f.cloud_shape);
    read_key("cloud_cover_bias", f.cloud_cover_bias);
    read_key("cloud_sun_lit", f.cloud_sun_lit);
    read_key("cloud_contrast", f.cloud_contrast);
    read_key("cloud_warmth", f.cloud_warmth);
    read_key("cloud_shade", f.cloud_shade);
    read_key("cloud_speed", f.cloud_speed);
    read_key("stick_uv_x", f.stick_uv_x);
    read_key("stick_uv_y", f.stick_uv_y);
    read_key("stick_width", f.stick_width);
    read_key("stick_height", f.stick_height);
    read_key("stick_ao", f.stick_ao);
    read_key("stick_frost", f.stick_frost);
    read_key("stick_bright", f.stick_bright);
    read_key("stick_collar", f.stick_collar);
    read_key("ao_vertex", f.ao_vertex);
    read_key("ao_cavity", f.ao_cavity);
    read_key("ao_canopy", f.ao_canopy);
    read_key("ao_canopy_floor", f.ao_canopy_floor);
    read_key("ao_bounce", f.ao_bounce);
    read_key("ao_decal", f.ao_decal);
    read_key("wind_sway", f.wind_sway);
    read_key("wind_gust", f.wind_gust);
    read_key("wind_flutter", f.wind_flutter);
    read_key("wind_jitter", f.wind_jitter);
    read_key("wind_freq", f.wind_freq);
    read_key("wind_height", f.wind_height);
    read_key("leaf_uv_x", f.leaf_uv_x);
    read_key("leaf_uv_y", f.leaf_uv_y);
    read_key("leaf_alpha", f.leaf_alpha);
    read_key("leaf_snow", f.leaf_snow);
    read_key("leaf_bright", f.leaf_bright);
    read_key("leaf_wrap", f.leaf_wrap);
    read_key("gun_x", f.gun_x);
    read_key("gun_y", f.gun_y);
    read_key("gun_z", f.gun_z);
    read_key("gun_scale", f.gun_scale);
    read_key("gun_yaw_deg", f.gun_yaw_deg);
    read_key("gun_pitch_deg", f.gun_pitch_deg);
    read_key("gun_roll_deg", f.gun_roll_deg);
    read_key("gun_bob", f.gun_bob);
    std::printf("[FEEL_JSON] Loaded %s\n", path);
}

struct FeelOverlayGL {
    GLuint prog = 0, vao = 0, vbo = 0;
    struct Vert { float x, y, r, g, b, a; };
    std::vector<Vert> verts;

    void init() {
        static constexpr const char* kVS = R"(#version 300 es
            layout(location=0) in vec2 a_pos;
            layout(location=1) in vec4 a_col;
            out vec4 v_col;
            void main() { gl_Position = vec4(a_pos, 0.0, 1.0); v_col = a_col; })";
        static constexpr const char* kFS = R"(#version 300 es
            precision mediump float;
            in vec4 v_col;
            out vec4 fragColor;
            void main() { fragColor = v_col; })";
        auto comp = [](GLenum t, const char* s) {
            GLuint sh = glCreateShader(t);
            glShaderSource(sh, 1, &s, nullptr);
            glCompileShader(sh);
            return sh;
        };
        GLuint vs = comp(GL_VERTEX_SHADER, kVS), fs = comp(GL_FRAGMENT_SHADER, kFS);
        prog = glCreateProgram();
        glAttachShader(prog, vs); glAttachShader(prog, fs);
        glLinkProgram(prog);
        glDeleteShader(vs); glDeleteShader(fs);
        glGenVertexArrays(1, &vao);
        glGenBuffers(1, &vbo);
        glBindVertexArray(vao);
        glBindBuffer(GL_ARRAY_BUFFER, vbo);
        glEnableVertexAttribArray(0);
        glVertexAttribPointer(0, 2, GL_FLOAT, GL_FALSE, sizeof(Vert), (void*)0);
        glEnableVertexAttribArray(1);
        glVertexAttribPointer(1, 4, GL_FLOAT, GL_FALSE, sizeof(Vert), (void*)8);
        glBindVertexArray(0);
    }

    void quad(float x, float y, float w, float h, float r, float g, float b, float a, int vw = 1200, int vh = 540) {
        float x0 = (x / vw) * 2.0f - 1.0f, x1 = ((x + w) / vw) * 2.0f - 1.0f;
        float y0 = 1.0f - (y / vh) * 2.0f, y1 = 1.0f - ((y + h) / vh) * 2.0f;
        verts.push_back({x0, y0, r, g, b, a}); verts.push_back({x1, y0, r, g, b, a}); verts.push_back({x1, y1, r, g, b, a});
        verts.push_back({x0, y0, r, g, b, a}); verts.push_back({x1, y1, r, g, b, a}); verts.push_back({x0, y1, r, g, b, a});
    }

    // Compact 3x5 bitmap font (each row 3 bits, 5 rows = 15 bits)
    static uint16_t glyph(char c) {
        if (c >= 'a' && c <= 'z') c = static_cast<char>(c - 'a' + 'A');
        switch (c) {
            case 'A': return 0b010101111101101; case 'B': return 0b110101110101110;
            case 'C': return 0b011100100100011; case 'D': return 0b110101101101110;
            case 'E': return 0b111100110100111; case 'F': return 0b111100110100100;
            case 'G': return 0b011100101101011; case 'H': return 0b101101111101101;
            case 'I': return 0b111010010010111; case 'J': return 0b001001001101010;
            case 'K': return 0b101101110101101; case 'L': return 0b100100100100111;
            case 'M': return 0b101111101101101; case 'N': return 0b110101101101101;
            case 'O': return 0b010101101101010; case 'P': return 0b110101110100100;
            case 'Q': return 0b010101101011001; case 'R': return 0b110101110101101;
            case 'S': return 0b011100010001110; case 'T': return 0b111010010010010;
            case 'U': return 0b101101101101111; case 'V': return 0b101101101101010;
            case 'W': return 0b101101101111101; case 'X': return 0b101101010101101;
            case 'Y': return 0b101101010010010; case 'Z': return 0b111001010100111;
            case '0': return 0b111101101101111; case '1': return 0b010110010010111;
            case '2': return 0b111001111100111; case '3': return 0b111001111001111;
            case '4': return 0b101101111001001; case '5': return 0b111100111001111;
            case '6': return 0b111100111101111; case '7': return 0b111001001001001;
            case '8': return 0b111101111101111; case '9': return 0b111101111001111;
            case '.': return 0b000000000000010; case ':': return 0b000010000010000;
            case '-': return 0b000000111000000; case '_': return 0b000000000000111;
            case '!': return 0b010010010000010; case '[': return 0b110100100100110;
            case ']': return 0b011001001001011; default: return 0;
        }
    }

    void text(float x, float y, float px, const char* s, float r, float g, float b, float a = 1.0f) {
        for (; *s; ++s, x += px * 4.0f) {
            uint16_t gm = glyph(*s);
            if (!gm) continue;
            for (int row = 0; row < 5; ++row) {
                for (int col = 0; col < 3; ++col) {
                    if (gm & (1u << ((4 - row) * 3 + (2 - col)))) {
                        quad(x + col * px, y + row * px, px, px, r, g, b, a);
                    }
                }
            }
        }
    }

    void render(const taiga::FeelConfig& feel, int tab, bool saved_flash) {
        if (!prog) init();
        verts.clear();
        // Panel: x=24..574, y=106..498
        quad(24, 106, 550, 392, 0.05f, 0.08f, 0.12f, 0.88f);
        quad(24, 106, 550, 2,   0.35f, 0.72f, 0.96f, 0.90f);
        // Tabs: [FEEL] [CLOUDS] [STICKS] [AO] [WIND] [LEAVES] [GUN] [TREE] [X]
        quad(32,  114, 52, 24, tab == 0 ? 0.22f : 0.10f, tab == 0 ? 0.48f : 0.14f, tab == 0 ? 0.70f : 0.20f, 0.95f);
        text(39,  120, 2.0f, "FEEL", tab == 0 ? 1.0f : 0.65f, tab == 0 ? 1.0f : 0.72f, tab == 0 ? 1.0f : 0.80f);
        quad(90,  114, 68, 24, tab == 1 ? 0.22f : 0.10f, tab == 1 ? 0.48f : 0.14f, tab == 1 ? 0.70f : 0.20f, 0.95f);
        text(97,  120, 2.0f, "CLOUDS", tab == 1 ? 1.0f : 0.65f, tab == 1 ? 1.0f : 0.72f, tab == 1 ? 1.0f : 0.80f);
        quad(164, 114, 68, 24, tab == 2 ? 0.22f : 0.10f, tab == 2 ? 0.48f : 0.14f, tab == 2 ? 0.70f : 0.20f, 0.95f);
        text(171, 120, 2.0f, "STICKS", tab == 2 ? 1.0f : 0.65f, tab == 2 ? 1.0f : 0.72f, tab == 2 ? 1.0f : 0.80f);
        quad(238, 114, 34, 24, tab == 3 ? 0.22f : 0.10f, tab == 3 ? 0.48f : 0.14f, tab == 3 ? 0.70f : 0.20f, 0.95f);
        text(246, 120, 2.0f, "AO", tab == 3 ? 1.0f : 0.65f, tab == 3 ? 1.0f : 0.72f, tab == 3 ? 1.0f : 0.80f);
        quad(278, 114, 52, 24, tab == 4 ? 0.22f : 0.10f, tab == 4 ? 0.48f : 0.14f, tab == 4 ? 0.70f : 0.20f, 0.95f);
        text(286, 120, 2.0f, "WIND", tab == 4 ? 1.0f : 0.65f, tab == 4 ? 1.0f : 0.72f, tab == 4 ? 1.0f : 0.80f);
        quad(336, 114, 70, 24, tab == 5 ? 0.22f : 0.10f, tab == 5 ? 0.48f : 0.14f, tab == 5 ? 0.70f : 0.20f, 0.95f);
        text(343, 120, 2.0f, "LEAVES", tab == 5 ? 1.0f : 0.65f, tab == 5 ? 1.0f : 0.72f, tab == 5 ? 1.0f : 0.80f);
        quad(412, 114, 48, 24, tab == 6 ? 0.22f : 0.10f, tab == 6 ? 0.48f : 0.14f, tab == 6 ? 0.70f : 0.20f, 0.95f);
        text(421, 120, 2.0f, "GUN", tab == 6 ? 1.0f : 0.65f, tab == 6 ? 1.0f : 0.72f, tab == 6 ? 1.0f : 0.80f);
        quad(466, 114, 52, 24, tab == 7 ? 0.22f : 0.10f, tab == 7 ? 0.48f : 0.14f, tab == 7 ? 0.70f : 0.20f, 0.95f);
        text(474, 120, 2.0f, "TREE", tab == 7 ? 1.0f : 0.65f, tab == 7 ? 1.0f : 0.72f, tab == 7 ? 1.0f : 0.80f);
        text(530, 120, 2.2f, "[X]", 0.85f, 0.45f, 0.45f);

        const FeelSliderSpec* specs = (tab == 1) ? kCloudSliders : ((tab == 2) ? kStickSliders : ((tab == 3) ? kAoSliders : ((tab == 4) ? kWindSliders : ((tab == 5) ? kLeafSliders : ((tab == 6) ? kGunSliders : ((tab == 7) ? kTreeSliders : kFeelSliders))))));
        int n_sliders = (tab == 1) ? kNumCloudSliders : ((tab == 2) ? kNumStickSliders : ((tab == 3) ? kNumAoSliders : ((tab == 4) ? kNumWindSliders : ((tab == 5) ? kNumLeafSliders : ((tab == 6) ? kNumGunSliders : ((tab == 7) ? kNumTreeSliders : kNumFeelSliders))))));
        for (int i = 0; i < n_sliders; ++i) {
            const auto& sp = specs[i];
            float y = 148.0f + i * 32.0f;
            float val = feel.*(sp.member);
            float t = std::clamp((val - sp.min_v) / (sp.max_v - sp.min_v), 0.0f, 1.0f);
            text(36, y + 4.0f, 2.0f, sp.name, 0.82f, 0.88f, 0.94f);
            char vbuf[24]{};
            std::snprintf(vbuf, sizeof(vbuf), "%.*f", sp.decimals, val);
            text(286, y + 4.0f, 2.0f, vbuf, 0.98f, 0.86f, 0.45f);
            // Slider bar: x=136..278, h=12
            quad(136, y + 4.0f, 142.0f, 10.0f, 0.14f, 0.19f, 0.26f, 0.95f);
            quad(136, y + 4.0f, 142.0f * t, 10.0f, 0.28f, 0.68f, 0.94f, 0.95f);
            quad(136 + 142.0f * t - 3.0f, y + 1.0f, 6.0f, 16.0f, 0.96f, 0.98f, 1.0f, 1.0f);
        }

        // Bottom buttons: [EXPORT JSON] (36..182), [RESET] (196..276)
        quad(36,  448, 152, 34, 0.14f, 0.45f, 0.28f, 0.95f);
        text(50,  459, 2.2f, "EXPORT JSON", 0.92f, 1.0f, 0.94f);
        quad(202, 448, 134, 34, 0.36f, 0.20f, 0.18f, 0.95f);
        text(224, 459, 2.2f, "RESET", 1.0f, 0.84f, 0.80f);
        if (saved_flash) {
            text(36, 486, 1.8f, "SAVED FEEL_CONFIG.JSON", 0.45f, 0.96f, 0.62f);
        }

        glDisable(GL_DEPTH_TEST); glDepthMask(GL_FALSE);
        glDisable(GL_CULL_FACE);
        glEnable(GL_BLEND); glBlendFunc(GL_SRC_ALPHA, GL_ONE_MINUS_SRC_ALPHA);
        glUseProgram(prog);
        glBindVertexArray(vao);
        glBindBuffer(GL_ARRAY_BUFFER, vbo);
        glBufferData(GL_ARRAY_BUFFER, verts.size() * sizeof(Vert), verts.data(), GL_STREAM_DRAW);
        glDrawArrays(GL_TRIANGLES, 0, static_cast<GLsizei>(verts.size()));
        glDisable(GL_BLEND);
        glEnable(GL_DEPTH_TEST);
        glDepthMask(GL_TRUE);
        glBindVertexArray(0);
    }
};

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
    int (*set_rel_mouse)(int) = nullptr;
    int (*set_fullscreen)(void*, uint32_t) = nullptr;
    void (*gl_drawable_size)(void*, int*, int*) = nullptr;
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
        set_rel_mouse = reinterpret_cast<decltype(set_rel_mouse)>(dlsym(lib, "SDL_SetRelativeMouseMode"));
        set_fullscreen = reinterpret_cast<decltype(set_fullscreen)>(dlsym(lib, "SDL_SetWindowFullscreen"));
        gl_drawable_size = reinterpret_cast<decltype(gl_drawable_size)>(dlsym(lib, "SDL_GL_GetDrawableSize"));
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
    load_feel_json(sim.feel());
    FeelOverlayGL feel_ui;
    bool feel_open = false;
    int feel_tab = 0; // 0=FEEL, 1=CLOUDS
    int active_slider = -1;
    double saved_flash_until = 0.0;
    struct SdlEventBuf { uint32_t type; uint8_t pad[124]; };
    bool running = true;
    bool dragging = false;
    bool mouse_locked = false;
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

    auto apply_slider_x = [&](int idx, int mx) {
        const FeelSliderSpec* specs = (feel_tab == 1) ? kCloudSliders : ((feel_tab == 2) ? kStickSliders : ((feel_tab == 3) ? kAoSliders : ((feel_tab == 4) ? kWindSliders : ((feel_tab == 5) ? kLeafSliders : ((feel_tab == 6) ? kGunSliders : ((feel_tab == 7) ? kTreeSliders : kFeelSliders))))));
        int n_sliders = (feel_tab == 1) ? kNumCloudSliders : ((feel_tab == 2) ? kNumStickSliders : ((feel_tab == 3) ? kNumAoSliders : ((feel_tab == 4) ? kNumWindSliders : ((feel_tab == 5) ? kNumLeafSliders : ((feel_tab == 6) ? kNumGunSliders : ((feel_tab == 7) ? kNumTreeSliders : kNumFeelSliders))))));
        if (idx < 0 || idx >= n_sliders) return;
        float t = std::clamp((static_cast<float>(mx) - 136.0f) / 142.0f, 0.0f, 1.0f);
        const auto& sp = specs[idx];
        sim.feel().*(sp.member) = sp.min_v + t * (sp.max_v - sp.min_v);
    };

    while (running) {
        SdlEventBuf ev{};
        float look_dx = 0.0f, look_dy = 0.0f;
        taiga::PlayerInput click_in{};
        while (sdl.poll_event(&ev)) {
            if (ev.type == 0x100) running = false; // SDL_QUIT
            else if (ev.type == 0x401) { // SDL_MOUSEBUTTONDOWN
                int mx = 0, my = 0;
                std::memcpy(&mx, ev.pad + 16, sizeof(int));
                std::memcpy(&my, ev.pad + 20, sizeof(int));
                int dw = win.width, dh = win.height;
                float nx = static_cast<float>(mx) / std::max(1, dw);
                float ny = static_cast<float>(my) / std::max(1, dh);
                bool hit_ui = false;
                if (feel_open && mx >= 24 && mx <= 574 && my >= 106 && my <= 498) {
                    hit_ui = true;
                    if (my >= 110 && my <= 142) {
                        if (mx >= 32 && mx <= 84) feel_tab = 0;
                        else if (mx >= 90 && mx <= 158) feel_tab = 1;
                        else if (mx >= 164 && mx <= 232) feel_tab = 2;
                        else if (mx >= 238 && mx <= 272) feel_tab = 3;
                        else if (mx >= 278 && mx <= 330) feel_tab = 4;
                        else if (mx >= 336 && mx <= 406) feel_tab = 5;
                        else if (mx >= 412 && mx <= 460) feel_tab = 6;
                        else if (mx >= 466 && mx <= 518) feel_tab = 7;
                        else if (mx >= 522) feel_open = false;
                    } else if (my >= 448 && my <= 482) {
                        if (mx >= 36 && mx <= 188) {
                            if (export_feel_json(sim.feel())) saved_flash_until = 2.0;
                        } else if (mx >= 202 && mx <= 336) {
                            sim.feel() = taiga::FeelConfig{};
                        }
                    } else {
                        int n_sliders = (feel_tab == 1) ? kNumCloudSliders : ((feel_tab == 2) ? kNumStickSliders : ((feel_tab == 3) ? kNumAoSliders : ((feel_tab == 4) ? kNumWindSliders : ((feel_tab == 5) ? kNumLeafSliders : ((feel_tab == 6) ? kNumGunSliders : ((feel_tab == 7) ? kNumTreeSliders : kNumFeelSliders))))));
                        for (int i = 0; i < n_sliders; ++i) {
                            float sy = 148.0f + i * 32.0f;
                            if (my >= sy - 2.0f && my <= sy + 24.0f && mx >= 126 && mx <= 290) {
                                active_slider = i;
                                apply_slider_x(i, mx);
                                break;
                            }
                        }
                    }
                } else if (!sim.settings().hide_hud) {
                    if (ny < 0.155f) {
                        if      (nx >= 0.04f && nx < 0.18f)  { click_in.toggle_walk = true; hit_ui = true; }
                        else if (nx >= 0.18f && nx < 0.31f)  { click_in.chop_tree = true; hit_ui = true; }
                        else if (nx >= 0.31f && nx < 0.44f)  { click_in.toggle_flashlight = true; hit_ui = true; }
                        else if (nx >= 0.44f && nx < 0.56f)  { click_in.interact_act = true; hit_ui = true; }
                        else if (nx >= 0.56f && nx < 0.68f)  { click_in.attack_spear = true; hit_ui = true; }
                        else if (nx >= 0.68f && nx < 0.80f)  { click_in.toggle_walkie = true; hit_ui = true; }
                        else if (nx >= 0.80f && nx <= 0.94f) { click_in.toggle_menu = true; hit_ui = true; }
                    } else if (sim.is_menu_open() && nx >= 0.60f && nx <= 0.96f && ny >= 0.165f && ny <= 0.96f) {
                        int row = static_cast<int>((ny - 0.175f) / 0.069f);
                        if      (row == 0)  click_in.cycle_blur = true;
                        else if (row == 1)  click_in.toggle_flashlight = true;
                        else if (row == 2)  click_in.toggle_pom = true;
                        else if (row == 3)  click_in.toggle_rays = true;
                        else if (row == 4)  click_in.toggle_refl = true;
                        else if (row == 5)  click_in.cycle_lod = true;
                        else if (row == 6)  click_in.cycle_time = true;
                        else if (row == 7)  click_in.cycle_weather = true;
                        else if (row == 8)  click_in.cycle_biome = true;
                        else if (row == 9)  click_in.toggle_stats = true;
                        else if (row == 10) click_in.cycle_day = true;
                        hit_ui = true;
                    }
                }
                if (!hit_ui) {
                    dragging = true;
                    last_x = mx;
                    last_y = my;
                }
            } else if (ev.type == 0x402) { // SDL_MOUSEBUTTONUP
                dragging = false;
                active_slider = -1;
            } else if (ev.type == 0x400) { // SDL_MOUSEMOTION
                int x = 0, y = 0, xrel = 0, yrel = 0;
                std::memcpy(&x, ev.pad + 16, sizeof(int));
                std::memcpy(&y, ev.pad + 20, sizeof(int));
                std::memcpy(&xrel, ev.pad + 24, sizeof(int));
                std::memcpy(&yrel, ev.pad + 28, sizeof(int));
                if (mouse_locked) {
                    look_dx += static_cast<float>(xrel) * 0.5f;
                    look_dy += static_cast<float>(yrel) * 0.5f;
                } else if (active_slider >= 0) {
                    apply_slider_x(active_slider, x);
                } else if (dragging) {
                    look_dx += static_cast<float>(x - last_x);
                    look_dy += static_cast<float>(y - last_y);
                    last_x = x;
                    last_y = y;
                }
            }
        }
        const uint8_t* kb = sdl.get_kb_state(nullptr);
        if (kb && kb[41]) running = false; // Escape

        auto now = std::chrono::steady_clock::now();
        float raw_dt = std::chrono::duration<float>(now - prev).count();
        prev = now;
        float dt = std::clamp(raw_dt, 0.001f, 0.05f);

        taiga::PlayerInput in = click_in;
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
        in.cycle_weather = in.cycle_weather || edge_key(kb, 25, 0);
        in.cycle_biome = in.cycle_biome || edge_key(kb, 5, 1);
        in.chop_tree = in.chop_tree || edge_key(kb, 9, 2);
        in.toggle_walk = in.toggle_walk || edge_key(kb, 43, 3);
        in.toggle_pom = in.toggle_pom || edge_key(kb, 19, 4);
        in.toggle_menu = in.toggle_menu || edge_key(kb, 10, 5);
        in.toggle_flashlight = in.toggle_flashlight || edge_key(kb, 15, 6);
        in.cycle_blur = in.cycle_blur || edge_key(kb, 16, 7);
        in.toggle_rays = in.toggle_rays || edge_key(kb, 21, 8);
        in.toggle_refl = in.toggle_refl || edge_key(kb, 14, 9);
        in.cycle_lod = in.cycle_lod || edge_key(kb, 18, 10);
        in.toggle_stats = in.toggle_stats || edge_key(kb, 17, 11);
        in.cycle_time = in.cycle_time || edge_key(kb, 23, 12);
        in.interact_act = in.interact_act || edge_key(kb, 8, 13);
        in.attack_spear = in.attack_spear || edge_key(kb, 20, 14);
        in.toggle_walkie = in.toggle_walkie || edge_key(kb, 27, 15);
        in.cycle_marker = in.cycle_marker || edge_key(kb, 29, 16);
        in.cycle_day = in.cycle_day || edge_key(kb, 28, 17);
        if (edge_key(kb, 63, 23)) cabin_view(true);  // F6
        if (edge_key(kb, 64, 18)) cabin_view(false); // F7
        if (edge_key(kb, 65, 19)) feel_open = !feel_open; // F8 Game Feel Sliders
        if (edge_key(kb, 68, 24)) { if (export_feel_json(sim.feel())) saved_flash_until = 2.0; } // F11 Export JSON
        if (edge_key(kb, 66, 20)) sim.set_hud_hidden(!sim.settings().hide_hud); // F9
        if (edge_key(kb, 224, 25) || edge_key(kb, 228, 26)) { // LCtrl / RCtrl: lock mouse + fullscreen
            mouse_locked = !mouse_locked;
            dragging = false;
            active_slider = -1;
            if (sdl.set_rel_mouse) sdl.set_rel_mouse(mouse_locked ? 1 : 0);
            if (sdl.set_fullscreen) sdl.set_fullscreen(sdl.window, mouse_locked ? 0x00001001u : 0u);
        }
        in.toggle_pause = edge_key(kb, 13, 21) || edge_key(kb, 67, 22); // J or F10

        if (sdl.gl_drawable_size) {
            int dw = win.width, dh = win.height;
            sdl.gl_drawable_size(sdl.window, &dw, &dh);
            if (dw > 0 && dh > 0 && (dw != win.width || dh != win.height)) {
                win.width = dw;
                win.height = dh;
                hwc.init(&win, dw, dh);
            }
        }
        sim.step_and_render(dt, in, gl, hwc);
        if (feel_open) {
            if (saved_flash_until > 0.0) saved_flash_until = std::max(0.0, saved_flash_until - raw_dt);
            feel_ui.render(sim.feel(), feel_tab, saved_flash_until > 0.0);
        }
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
