#pragma once
#include <cstdint>

struct ANativeWindow {
    int32_t width = 1200;
    int32_t height = 540;
    bool headless = true;
    intptr_t native_handle = 0;
};

#ifndef AHARDWAREBUFFER_FORMAT_R8G8B8A8_UNORM
#define AHARDWAREBUFFER_FORMAT_R8G8B8A8_UNORM 1
#endif

inline int32_t ANativeWindow_setBuffersGeometry(ANativeWindow*, int32_t, int32_t, int32_t) { return 0; }
inline int32_t ANativeWindow_getWidth(ANativeWindow* w) { return w ? w->width : 1200; }
inline int32_t ANativeWindow_getHeight(ANativeWindow* w) { return w ? w->height : 540; }
