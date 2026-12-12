#pragma once
#include <stdarg.h>
#include <stdio.h>

#ifdef __cplusplus
extern "C" {
#endif

typedef enum android_LogPriority {
    ANDROID_LOG_UNKNOWN = 0,
    ANDROID_LOG_DEFAULT,
    ANDROID_LOG_VERBOSE,
    ANDROID_LOG_DEBUG,
    ANDROID_LOG_INFO,
    ANDROID_LOG_WARN,
    ANDROID_LOG_ERROR,
    ANDROID_LOG_FATAL
} android_LogPriority;

inline int __android_log_print(int prio, const char* tag, const char* fmt, ...) {
    const char* lvl = (prio >= ANDROID_LOG_ERROR) ? "E" : "I";
    fprintf(stderr, "[%s/%s] ", lvl, tag ? tag : "NDK");
    va_list ap;
    va_start(ap, fmt);
    int r = vfprintf(stderr, fmt, ap);
    va_end(ap);
    fprintf(stderr, "\n");
    return r;
}

#ifdef __cplusplus
}
#endif
