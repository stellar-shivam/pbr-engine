cmake_minimum_required(VERSION 3.22.1)
project(taiga_engine LANGUAGES C CXX)

set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)

# Built-in NDK NativeAppGlue (zero external Maven AAR downloads!)
add_library(native_app_glue STATIC
    ${ANDROID_NDK}/sources/android/native_app_glue/android_native_app_glue.c
)
target_include_directories(native_app_glue PUBLIC
    ${ANDROID_NDK}/sources/android/native_app_glue
)

add_library(taiga_engine SHARED
    src/core/worker_pool.cpp
    src/platform/gl_context.cpp
    src/platform/hwc_display.cpp
    src/platform/android_main.cpp
    src/world/height_clipmap.cpp
    src/world/cell_streamer.cpp
    src/world/hiz_culler.cpp
    src/lighting/cascaded_3d.cpp
    src/lighting/hero_shadow.cpp
    src/lighting/weather_sky.cpp
    src/render/pak_loader.cpp
    src/render/mesh_archetypes.cpp
    src/render/skeletal_mobs.cpp
    src/render/wildlife_vat.cpp
    src/render/world_renderer.cpp
    src/audio/oboe_synth.cpp
    src/gameplay/cabin_survival.cpp
    src/gameplay/wendigo_director.cpp
    src/gameplay/sim_loop.cpp
)

target_include_directories(taiga_engine PRIVATE
    ${CMAKE_CURRENT_SOURCE_DIR}/src
    ${ANDROID_NDK}/sources/android/native_app_glue
)

# Force native ARM64 NEON + fast math + zero exceptions/RTTI bloat on Galaxy A12
target_compile_options(taiga_engine PRIVATE
    -std=c++20 -O3 -ffast-math -fno-exceptions -fno-rtti -Wall -Wextra -Wno-unused-parameter
)

set(CMAKE_SHARED_LINKER_FLAGS "${CMAKE_SHARED_LINKER_FLAGS} -u ANativeActivity_onCreate")

find_library(log-lib log)
find_library(android-lib android)
find_library(egl-lib EGL)
find_library(gles3-lib GLESv3)
find_library(opensles-lib OpenSLES)

target_link_libraries(taiga_engine
    native_app_glue
    ${android-lib}
    ${egl-lib}
    ${gles3-lib}
    ${opensles-lib}
    ${log-lib}
    dl
)
