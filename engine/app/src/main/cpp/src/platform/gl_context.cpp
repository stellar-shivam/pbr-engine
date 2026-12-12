#include "platform/gl_context.hpp"
#include <GLES3/gl3.h>
#include <android/log.h>
#include <cstdio>
#include <vector>

#define LOGI(...) __android_log_print(ANDROID_LOG_INFO, "TaigaGLES3", __VA_ARGS__)
#define LOGE(...) __android_log_print(ANDROID_LOG_ERROR, "TaigaGLES3", __VA_ARGS__)

namespace taiga {

bool GlContext::init(ANativeWindow* window, const char* cache_dir) {
    if (cache_dir) cache_dir_ = cache_dir;
    display_ = eglGetDisplay(EGL_DEFAULT_DISPLAY);
    eglInitialize(display_, nullptr, nullptr);

    // Crisp single-sample FBO + analytical 3-tap post velocity pass keeps Mali-G57 MP1 locked near 60 FPS
    EGLConfig cfg{};
    EGLint num_cfg = 0;
    const EGLint attribs[] = {
        EGL_RENDERABLE_TYPE, EGL_OPENGL_ES3_BIT_KHR,
        EGL_SURFACE_TYPE, EGL_WINDOW_BIT,
        EGL_RED_SIZE, 8, EGL_GREEN_SIZE, 8, EGL_BLUE_SIZE, 8, EGL_ALPHA_SIZE, 8,
        EGL_DEPTH_SIZE, 24, EGL_STENCIL_SIZE, 0,
        EGL_SAMPLE_BUFFERS, 0,
        EGL_SAMPLES, 0,
        EGL_NONE
    };
    if (!eglChooseConfig(display_, attribs, &cfg, 1, &num_cfg) || num_cfg < 1) return false;
    samples_ = 0;

    surface_ = eglCreateWindowSurface(display_, cfg, window, nullptr);
    eglSurfaceAttrib(display_, surface_, EGL_SWAP_BEHAVIOR, EGL_BUFFER_DESTROYED);

    const EGLint ctx_attribs[] = {EGL_CONTEXT_CLIENT_VERSION, 3, EGL_NONE};
    context_ = eglCreateContext(display_, cfg, EGL_NO_CONTEXT, ctx_attribs);
    if (!eglMakeCurrent(display_, surface_, surface_, context_)) return false;

    eglSwapInterval(display_, 1);
    LOGI("Initialized GLES: %s | %s", glGetString(GL_VENDOR), glGetString(GL_RENDERER));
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

namespace {
uint64_t fnv1a_pair(const char* a, const char* b) {
    uint64_t h = 14695981039346656037ULL;
    auto mix = [&](const char* s) {
        if (!s) return;
        for (const unsigned char* p = reinterpret_cast<const unsigned char*>(s); *p; ++p) {
            h ^= *p;
            h *= 1099511628211ULL;
        }
        h ^= 0xFFu;
        h *= 1099511628211ULL;
    };
    mix(a);
    mix(b);
    return h;
}
} // namespace

GLuint GlContext::compile_or_load_program(const char* cache_key, const char* vs_src, const char* fs_src) {
    GLuint prog = glCreateProgram();
    std::string bin_path = cache_dir_.empty() ? "" : (cache_dir_ + "/" + cache_key + ".progbin");
    const uint64_t src_hash = fnv1a_pair(vs_src, fs_src);

    if (!bin_path.empty()) {
        if (FILE* f = std::fopen(bin_path.c_str(), "rb")) {
            uint64_t stored_hash = 0;
            GLenum fmt = 0;
            uint32_t sz = 0;
            if (std::fread(&stored_hash, sizeof(stored_hash), 1, f) == 1 && stored_hash == src_hash &&
                std::fread(&fmt, sizeof(fmt), 1, f) == 1 && std::fread(&sz, sizeof(sz), 1, f) == 1 &&
                sz < 16u * 1024u * 1024u) {
                std::vector<uint8_t> bin(sz);
                if (std::fread(bin.data(), 1, sz, f) == sz) {
                    glProgramBinary(prog, fmt, bin.data(), static_cast<GLsizei>(sz));
                    GLint linked = 0;
                    glGetProgramiv(prog, GL_LINK_STATUS, &linked);
                    if (linked == GL_TRUE) { std::fclose(f); return prog; }
                }
            }
            std::fclose(f);
        }
    }

    auto compile = [](GLenum type, const char* src) -> GLuint {
        GLuint sh = glCreateShader(type);
        glShaderSource(sh, 1, &src, nullptr);
        glCompileShader(sh);
        GLint ok = 0;
        glGetShaderiv(sh, GL_COMPILE_STATUS, &ok);
        if (!ok) {
            char buf[1024];
            glGetShaderInfoLog(sh, sizeof(buf), nullptr, buf);
            LOGE("Shader compile error:\n%s", buf);
        }
        return sh;
    };

    GLuint vs = compile(GL_VERTEX_SHADER, vs_src);
    GLuint fs = compile(GL_FRAGMENT_SHADER, fs_src);
    glAttachShader(prog, vs);
    glAttachShader(prog, fs);
    glProgramParameteri(prog, GL_PROGRAM_BINARY_RETRIEVABLE_HINT, GL_TRUE);
    glLinkProgram(prog);
    glDeleteShader(vs);
    glDeleteShader(fs);

    GLint linked = 0;
    glGetProgramiv(prog, GL_LINK_STATUS, &linked);
    if (linked != GL_TRUE) {
        char buf[1024]{};
        glGetProgramInfoLog(prog, sizeof(buf), nullptr, buf);
        LOGE("Program [%s] link error:\n%s", cache_key, buf);
        glDeleteProgram(prog);
        return 0;
    }
    if (!bin_path.empty()) {
        GLint bin_len = 0;
        glGetProgramiv(prog, GL_PROGRAM_BINARY_LENGTH, &bin_len);
        if (bin_len > 0) {
            std::vector<uint8_t> bin(static_cast<size_t>(bin_len));
            GLenum fmt = 0;
            GLsizei out_len = 0;
            glGetProgramBinary(prog, bin_len, &out_len, &fmt, bin.data());
            if (FILE* f = std::fopen(bin_path.c_str(), "wb")) {
                uint32_t ulen = static_cast<uint32_t>(out_len);
                std::fwrite(&src_hash, sizeof(src_hash), 1, f);
                std::fwrite(&fmt, sizeof(fmt), 1, f);
                std::fwrite(&ulen, sizeof(ulen), 1, f);
                std::fwrite(bin.data(), 1, ulen, f);
                std::fclose(f);
            }
        }
    }
    LOGI("Compiled fresh GLSL program [%s] hash=%016llx", cache_key, static_cast<unsigned long long>(src_hash));
    return prog;
}

} // namespace taiga
