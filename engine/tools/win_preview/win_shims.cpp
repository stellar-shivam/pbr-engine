#include "audio/oboe_synth.hpp"
#include "platform/gl_context.hpp"
#include "platform/hwc_display.hpp"
#include <GLES3/gl3.h>
#include <android/asset_manager.h>
#include <android/log.h>
#include <cstdio>
#include <cstring>
#include <string>
#include <vector>

struct AAssetManager {
    std::string assets_root;
};

struct AAsset {
    std::vector<uint8_t> bytes;
    size_t pos = 0;
};

extern "C" {

AAsset* AAssetManager_open(struct AAssetManager* mgr, const char* filename, int /*mode*/) {
    std::string path = (mgr ? mgr->assets_root : "app/src/main/assets") + "/" + filename;
    FILE* f = std::fopen(path.c_str(), "rb");
    if (!f) {
        __android_log_print(ANDROID_LOG_ERROR, "WinShim", "Failed to open asset: %s", path.c_str());
        return nullptr;
    }
    std::fseek(f, 0, SEEK_END);
    long sz = std::ftell(f);
    std::fseek(f, 0, SEEK_SET);
    auto* a = new AAsset();
    a->bytes.resize(static_cast<size_t>(sz));
    if (sz > 0) std::fread(a->bytes.data(), 1, static_cast<size_t>(sz), f);
    std::fclose(f);
    return a;
}

off_t AAsset_getLength(AAsset* asset) {
    return asset ? static_cast<off_t>(asset->bytes.size()) : 0;
}

int AAsset_read(AAsset* asset, void* buf, size_t count) {
    if (!asset || asset->pos >= asset->bytes.size()) return 0;
    size_t avail = asset->bytes.size() - asset->pos;
    size_t n = count < avail ? count : avail;
    std::memcpy(buf, asset->bytes.data() + asset->pos, n);
    asset->pos += n;
    return static_cast<int>(n);
}

void AAsset_close(AAsset* asset) {
    delete asset;
}

} // extern "C"

namespace taiga {

bool AmbientAudioSynth::init(AAssetManager* /*mgr*/) { return true; }
void AmbientAudioSynth::shutdown() {}
void AmbientAudioSynth::set_paused(bool /*paused*/) {}
void AmbientAudioSynth::set_listener(const AudioListenerState& /*st*/) {}
void AmbientAudioSynth::set_state(float /*wind_intensity*/, float /*campfire_prox*/,
                                  float /*terror_level*/, float /*stalk_pulse*/, float /*scream_pulse*/) {}
void AmbientAudioSynth::play_3d(AudioClipId /*id*/, Vec3 /*world_pos*/, float /*gain*/, float /*pitch*/,
                                bool /*echo*/, float /*rolloff*/) {}

void HwcDisplayGovernor::init(ANativeWindow* window, int32_t native_w, int32_t native_h) {
    window_ = window;
    rung_ = 0;
    cur_w_ = native_w > 0 ? native_w : 1200;
    cur_h_ = native_h > 0 ? native_h : 540;
}
void HwcDisplayGovernor::shutdown() {}
void HwcDisplayGovernor::report_adpf_work(int64_t /*duration_ns*/) {}
bool HwcDisplayGovernor::tick_thermal_ladder(double /*frame_ms*/) { return false; }

bool GlContext::init(ANativeWindow* window, const char* cache_dir) {
    if (cache_dir) cache_dir_ = cache_dir;
    display_ = eglGetDisplay(EGL_DEFAULT_DISPLAY);
    if (display_ == EGL_NO_DISPLAY || !eglInitialize(display_, nullptr, nullptr)) {
        __android_log_print(ANDROID_LOG_ERROR, "WinANGLE", "eglInitialize failed: 0x%X", eglGetError());
        return false;
    }

    EGLConfig cfg{};
    EGLint num_cfg = 0;
    const int try_samples[3] = {0, 2, 0};
    for (int smp : try_samples) {
        const EGLint attribs[] = {
            EGL_RENDERABLE_TYPE, EGL_OPENGL_ES3_BIT,
            EGL_SURFACE_TYPE, EGL_WINDOW_BIT,
            EGL_RED_SIZE, 8, EGL_GREEN_SIZE, 8, EGL_BLUE_SIZE, 8, EGL_ALPHA_SIZE, 8,
            EGL_DEPTH_SIZE, 24, EGL_STENCIL_SIZE, 0,
            EGL_SAMPLE_BUFFERS, smp > 0 ? 1 : 0,
            EGL_SAMPLES, smp,
            EGL_NONE
        };
        if (eglChooseConfig(display_, attribs, &cfg, 1, &num_cfg) && num_cfg > 0) {
            samples_ = smp;
            break;
        }
    }
    if (num_cfg < 1) {
        __android_log_print(ANDROID_LOG_ERROR, "WinANGLE", "eglChooseConfig failed (num_cfg=0)");
        return false;
    }

    surface_ = eglCreateWindowSurface(display_, cfg, window, nullptr);
    if (surface_ == EGL_NO_SURFACE) {
        __android_log_print(ANDROID_LOG_ERROR, "WinANGLE", "eglCreateWindowSurface failed: 0x%X", eglGetError());
        return false;
    }

    const EGLint ctx_attribs[] = {EGL_CONTEXT_CLIENT_VERSION, 3, EGL_NONE};
    context_ = eglCreateContext(display_, cfg, EGL_NO_CONTEXT, ctx_attribs);
    if (context_ == EGL_NO_CONTEXT || !eglMakeCurrent(display_, surface_, surface_, context_)) {
        __android_log_print(ANDROID_LOG_ERROR, "WinANGLE", "eglCreateContext/MakeCurrent failed: 0x%X", eglGetError());
        return false;
    }

    eglSwapInterval(display_, 0);
    EGLint sw = 0, sh = 0;
    eglQuerySurface(display_, surface_, EGL_WIDTH, &sw);
    eglQuerySurface(display_, surface_, EGL_HEIGHT, &sh);
    __android_log_print(ANDROID_LOG_INFO, "WinANGLE", "GL Vendor=%s | Renderer=%s | Version=%s | Surface=%dx%d",
                        glGetString(GL_VENDOR), glGetString(GL_RENDERER), glGetString(GL_VERSION), sw, sh);
    return true;
}

void GlContext::shutdown() {
    if (display_ != EGL_NO_DISPLAY) {
        eglMakeCurrent(display_, EGL_NO_SURFACE, EGL_NO_SURFACE, EGL_NO_CONTEXT);
        if (context_ != EGL_NO_CONTEXT) eglDestroyContext(display_, context_);
        if (surface_ != EGL_NO_SURFACE) eglDestroySurface(display_, surface_);
        eglTerminate(display_);
    }
    display_ = EGL_NO_DISPLAY; surface_ = EGL_NO_SURFACE; context_ = EGL_NO_CONTEXT;
}

void GlContext::swap_and_invalidate() {
    const GLenum discard_att[2] = {GL_DEPTH, GL_STENCIL};
    glInvalidateFramebuffer(GL_FRAMEBUFFER, 2, discard_att);
    eglSwapBuffers(display_, surface_);
}

GLuint GlContext::compile_or_load_program(const char* cache_key, const char* vs_src, const char* fs_src) {
    GLuint prog = glCreateProgram();
    auto compile = [&](GLenum type, const char* src) -> GLuint {
        GLuint sh = glCreateShader(type);
        glShaderSource(sh, 1, &src, nullptr);
        glCompileShader(sh);
        GLint ok = 0, log_len = 0;
        glGetShaderiv(sh, GL_COMPILE_STATUS, &ok);
        glGetShaderiv(sh, GL_INFO_LOG_LENGTH, &log_len);
        if (!ok || log_len > 1) {
            std::vector<char> buf(static_cast<size_t>(log_len + 1));
            glGetShaderInfoLog(sh, log_len + 1, nullptr, buf.data());
            __android_log_print(ok ? ANDROID_LOG_INFO : ANDROID_LOG_ERROR, "WinANGLE",
                                "[%s %s] %s", cache_key, type == GL_VERTEX_SHADER ? "VS" : "FS", buf.data());
        }
        return sh;
    };

    GLuint vs = compile(GL_VERTEX_SHADER, vs_src);
    GLuint fs = compile(GL_FRAGMENT_SHADER, fs_src);
    glAttachShader(prog, vs);
    glAttachShader(prog, fs);
    glLinkProgram(prog);
    glDeleteShader(vs);
    glDeleteShader(fs);

    GLint linked = 0, log_len = 0;
    glGetProgramiv(prog, GL_LINK_STATUS, &linked);
    glGetProgramiv(prog, GL_INFO_LOG_LENGTH, &log_len);
    if (!linked || log_len > 1) {
        std::vector<char> buf(static_cast<size_t>(log_len + 1));
        glGetProgramInfoLog(prog, log_len + 1, nullptr, buf.data());
        __android_log_print(linked ? ANDROID_LOG_INFO : ANDROID_LOG_ERROR, "WinANGLE",
                            "[%s LINK] %s", cache_key, buf.data());
    }
    if (!linked) {
        glDeleteProgram(prog);
        return 0;
    }
    return prog;
}

} // namespace taiga
