#pragma once
#ifndef WIN32_LEAN_AND_MEAN
#define WIN32_LEAN_AND_MEAN 1
#endif
#include <windows.h>
#include <stdint.h>

typedef struct HWND__ ANativeWindow;

#ifndef AHARDWAREBUFFER_FORMAT_R8G8B8A8_UNORM
#define AHARDWAREBUFFER_FORMAT_R8G8B8A8_UNORM 1
#endif

inline int32_t ANativeWindow_setBuffersGeometry(ANativeWindow*, int32_t, int32_t, int32_t) { return 0; }
inline int32_t ANativeWindow_getWidth(ANativeWindow* w) {
    RECT rc{};
    if (w && GetClientRect(w, &rc)) return rc.right - rc.left;
    return 1200;
}
inline int32_t ANativeWindow_getHeight(ANativeWindow* w) {
    RECT rc{};
    if (w && GetClientRect(w, &rc)) return rc.bottom - rc.top;
    return 540;
}
