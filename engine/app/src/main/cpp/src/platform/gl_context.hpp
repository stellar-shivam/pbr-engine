#pragma once
// EGL + ES 3.2 Setup, glInvalidateFramebuffer, Program Binary Disk Cache & Debug Helpers
#include <EGL/egl.h>
#include <EGL/eglext.h>
#include <GLES3/gl3.h>
#include <android/native_window.h>
#include <string>

namespace taiga {

class GlContext {
public:
    bool init(ANativeWindow* window, const char* cache_dir);
    void shutdown();
    void swap_and_invalidate();

    GLuint compile_or_load_program(const char* cache_key, const char* vs_src, const char* fs_src);
    int samples() const { return samples_; }

private:
    EGLDisplay display_ = EGL_NO_DISPLAY;
    EGLSurface surface_ = EGL_NO_SURFACE;
    EGLContext context_ = EGL_NO_CONTEXT;
    int samples_ = 0;
    std::string cache_dir_;
};

} // namespace taiga
