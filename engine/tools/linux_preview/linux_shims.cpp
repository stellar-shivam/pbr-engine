#include "audio/oboe_synth.hpp"
#include "platform/gl_context.hpp"
#include "platform/hwc_display.hpp"
#include <GLES3/gl3.h>
#include <android/asset_manager.h>
#include <android/log.h>
#include <cstdio>
#include <cstring>
#include <dlfcn.h>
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
        __android_log_print(ANDROID_LOG_ERROR, "LinuxShim", "Failed to open asset: %s", path.c_str());
        return nullptr;
    }
    std::fseek(f, 0, SEEK_END);
    long sz = std::ftell(f);
    std::fseek(f, 0, SEEK_SET);
    auto* a = new AAsset();
    if (sz > 0) {
        a->bytes.resize(static_cast<size_t>(sz));
        size_t nread = std::fread(a->bytes.data(), 1, static_cast<size_t>(sz), f);
        a->bytes.resize(nread);
    }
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
    const int32_t w = window ? window->width : 1200;
    const int32_t h = window ? window->height : 540;
    const bool want_pbuffer = !window || window->headless || window->native_handle == 0;

    // External context (e.g., SDL2 GLES3 window) sets native_handle == -1
    if (window && !window->headless && window->native_handle == -1) {
        samples_ = 0;
        __android_log_print(ANDROID_LOG_INFO, "LinuxGLES", "External GL Vendor=%s | Renderer=%s | Version=%s | %dx%d",
                            glGetString(GL_VENDOR), glGetString(GL_RENDERER), glGetString(GL_VERSION), w, h);
        return true;
    }

    display_ = eglGetDisplay(EGL_DEFAULT_DISPLAY);
    if (display_ == EGL_NO_DISPLAY || !eglInitialize(display_, nullptr, nullptr)) {
        // Fallback to surfaceless / device platform display for headless Linux environments
        auto get_plat = reinterpret_cast<PFNEGLGETPLATFORMDISPLAYEXTPROC>(
            eglGetProcAddress("eglGetPlatformDisplayEXT"));
        if (get_plat) {
            constexpr EGLenum kSurfaceless = 0x31DD; // EGL_PLATFORM_SURFACELESS_MESA
            display_ = get_plat(kSurfaceless, EGL_DEFAULT_DISPLAY, nullptr);
        }
        if (display_ == EGL_NO_DISPLAY || !eglInitialize(display_, nullptr, nullptr)) {
            __android_log_print(ANDROID_LOG_ERROR, "LinuxEGL", "eglInitialize failed: 0x%X", eglGetError());
            return false;
        }
    }

    if (!eglBindAPI(EGL_OPENGL_ES_API)) {
        __android_log_print(ANDROID_LOG_ERROR, "LinuxEGL", "eglBindAPI(GLES) failed: 0x%X", eglGetError());
        return false;
    }

    EGLConfig cfg{};
    EGLint num_cfg = 0;
    const EGLint surf_bit = want_pbuffer ? EGL_PBUFFER_BIT : EGL_WINDOW_BIT;
    const EGLint attribs[] = {
        EGL_RENDERABLE_TYPE, EGL_OPENGL_ES3_BIT,
        EGL_SURFACE_TYPE, surf_bit,
        EGL_RED_SIZE, 8, EGL_GREEN_SIZE, 8, EGL_BLUE_SIZE, 8, EGL_ALPHA_SIZE, 8,
        EGL_DEPTH_SIZE, 24, EGL_STENCIL_SIZE, 0,
        EGL_NONE
    };
    if (!eglChooseConfig(display_, attribs, &cfg, 1, &num_cfg) || num_cfg < 1) {
        __android_log_print(ANDROID_LOG_ERROR, "LinuxEGL", "eglChooseConfig failed (num_cfg=%d, err=0x%X)",
                            num_cfg, eglGetError());
        return false;
    }
    samples_ = 0;

    if (want_pbuffer) {
        const EGLint pbuf_attribs[] = {
            EGL_WIDTH, w,
            EGL_HEIGHT, h,
            EGL_NONE
        };
        surface_ = eglCreatePbufferSurface(display_, cfg, pbuf_attribs);
    } else {
        surface_ = eglCreateWindowSurface(display_, cfg, static_cast<EGLNativeWindowType>(window->native_handle), nullptr);
    }
    if (surface_ == EGL_NO_SURFACE) {
        __android_log_print(ANDROID_LOG_ERROR, "LinuxEGL", "eglCreateSurface failed: 0x%X", eglGetError());
        return false;
    }

    const EGLint ctx_attribs[] = {EGL_CONTEXT_CLIENT_VERSION, 3, EGL_NONE};
    context_ = eglCreateContext(display_, cfg, EGL_NO_CONTEXT, ctx_attribs);
    if (context_ == EGL_NO_CONTEXT || !eglMakeCurrent(display_, surface_, surface_, context_)) {
        __android_log_print(ANDROID_LOG_ERROR, "LinuxEGL", "eglCreateContext/MakeCurrent failed: 0x%X", eglGetError());
        return false;
    }

    eglSwapInterval(display_, 0);
    EGLint sw = 0, sh = 0;
    eglQuerySurface(display_, surface_, EGL_WIDTH, &sw);
    eglQuerySurface(display_, surface_, EGL_HEIGHT, &sh);
    __android_log_print(ANDROID_LOG_INFO, "LinuxEGL", "GL Vendor=%s | Renderer=%s | Version=%s | Surface=%dx%d",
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
    if (display_ != EGL_NO_DISPLAY && surface_ != EGL_NO_SURFACE) {
        eglSwapBuffers(display_, surface_);
    }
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
            __android_log_print(ok ? ANDROID_LOG_INFO : ANDROID_LOG_ERROR, "LinuxEGL",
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
        __android_log_print(linked ? ANDROID_LOG_INFO : ANDROID_LOG_ERROR, "LinuxEGL",
                            "[%s LINK] %s", cache_key, buf.data());
    }
    if (!linked) {
        glDeleteProgram(prog);
        return 0;
    }
    return prog;
}

} // namespace taiga
