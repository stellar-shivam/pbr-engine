import pathlib
import shutil
import subprocess
import sys
from PIL import Image

HERE = pathlib.Path(__file__).resolve().parent
ENGINE = HERE.parent.parent
CPP_SRC = ENGINE / "app" / "src" / "main" / "cpp" / "src"
ASSETS = ENGINE / "app" / "src" / "main" / "assets"
WIN_PREVIEW = ENGINE / "tools" / "win_preview"

OUT_BIN = HERE / "bin"
OUT_BIN.mkdir(parents=True, exist_ok=True)
SHOTS_DIR = HERE / "shots"
SHOTS_DIR.mkdir(parents=True, exist_ok=True)

shutil.copy2(ASSETS / "world_assets.pak", OUT_BIN / "world_assets.pak")

sources = [
    CPP_SRC / "core" / "worker_pool.cpp",
    CPP_SRC / "world" / "height_clipmap.cpp",
    CPP_SRC / "world" / "cell_streamer.cpp",
    CPP_SRC / "world" / "hiz_culler.cpp",
    CPP_SRC / "lighting" / "cascaded_3d.cpp",
    CPP_SRC / "lighting" / "hero_shadow.cpp",
    CPP_SRC / "lighting" / "weather_sky.cpp",
    CPP_SRC / "render" / "pak_loader.cpp",
    CPP_SRC / "render" / "mesh_archetypes.cpp",
    CPP_SRC / "render" / "skeletal_mobs.cpp",
    CPP_SRC / "render" / "wildlife_vat.cpp",
    CPP_SRC / "render" / "world_renderer.cpp",
    CPP_SRC / "gameplay" / "cabin_survival.cpp",
    CPP_SRC / "gameplay" / "wendigo_director.cpp",
    CPP_SRC / "gameplay" / "sim_loop.cpp",
    HERE / "linux_shims.cpp",
    HERE / "linux_preview_main.cpp",
]

exe = OUT_BIN / "taiga_linux_preview"
cmd = [
    "g++", "-std=c++20", "-O2", "-DUSE_OZONE",
    f"-I{HERE / 'shims'}",
    f"-I{WIN_PREVIEW / 'shims'}",
    f"-I{WIN_PREVIEW / 'gles_inc'}",
    f"-I{CPP_SRC}",
    *[str(s) for s in sources],
    "/usr/lib/x86_64-linux-gnu/libEGL.so.1",
    "/usr/lib/x86_64-linux-gnu/libGLESv2.so.2",
    "-ldl", "-lpthread",
    "-o", str(exe),
]

print("Compiling taiga_linux_preview with g++ C++20...")
subprocess.run(cmd, check=True)
print(f"Built {exe}")

if "--build-only" in sys.argv:
    sys.exit(0)

if "--interactive" in sys.argv:
    subprocess.run([str(exe), "--assets", str(ASSETS)], cwd=str(OUT_BIN), check=True)
    sys.exit(0)

if "--capture-all" in sys.argv:
    ALL_DIR = HERE / "shots_all"
    ALL_DIR.mkdir(parents=True, exist_ok=True)
    for old_png in ALL_DIR.glob("*.png"):
        old_png.unlink()
    print("Running --capture-all showcase...")
    subprocess.run([str(exe), "--capture-all", "--out", str(ALL_DIR), "--assets", str(ASSETS)],
                   cwd=str(OUT_BIN), check=True)
    for ppm in sorted(ALL_DIR.glob("*.ppm")):
        png = ppm.with_suffix(".png")
        Image.open(ppm).save(png)
        ppm.unlink()
        print(f"Converted screenshot -> {png}")
    sys.exit(0)

print("Running --capture test...")
subprocess.run([str(exe), "--capture", "--out", str(SHOTS_DIR), "--assets", str(ASSETS)],
               cwd=str(OUT_BIN), check=True)
for ppm in sorted(SHOTS_DIR.glob("*.ppm")):
    png = ppm.with_suffix(".png")
    Image.open(ppm).save(png)
    ppm.unlink()
    print(f"Converted screenshot -> {png}")

print("Running --bench test...")
subprocess.run([str(exe), "--bench", "--assets", str(ASSETS)], cwd=str(OUT_BIN), check=True)
