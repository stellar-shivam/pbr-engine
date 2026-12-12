import os
import pathlib
import re
import shutil
import subprocess
import sys
from PIL import Image

HERE = pathlib.Path(__file__).resolve().parent
ENGINE = HERE.parent.parent
CPP_SRC = ENGINE / "app" / "src" / "main" / "cpp" / "src"
ASSETS = ENGINE / "app" / "src" / "main" / "assets"

SDK = pathlib.Path(os.environ["LOCALAPPDATA"]) / "Android" / "Sdk"
NDK = SDK / "ndk" / "26.1.10909125"
NDK_BIN = NDK / "toolchains" / "llvm" / "prebuilt" / "windows-x86_64" / "bin"
NDK_INC = NDK / "toolchains" / "llvm" / "prebuilt" / "windows-x86_64" / "sysroot" / "usr" / "include"
ANGLE_DIR = SDK / "emulator" / "lib64" / "gles_angle"

ZIG_CANDS = list((pathlib.Path(os.environ["LOCALAPPDATA"]) / "Microsoft" / "WinGet" / "Packages").rglob("zig.exe"))
ZIG = str(ZIG_CANDS[0]) if ZIG_CANDS else shutil.which("zig")
assert ZIG, "zig.exe not found!"

OUT_BIN = HERE / "bin"
OUT_BIN.mkdir(parents=True, exist_ok=True)
SHOTS_DIR = HERE / "shots"
SHOTS_DIR.mkdir(parents=True, exist_ok=True)
GLES_INC = HERE / "gles_inc"
GLES_INC.mkdir(parents=True, exist_ok=True)

for sub in ["EGL", "GLES2", "GLES3", "KHR"]:
    dst = GLES_INC / sub
    if not dst.exists():
        shutil.copytree(NDK_INC / sub, dst)

for dll in ["libEGL.dll", "libGLESv2.dll", "d3dcompiler_47.dll"]:
    shutil.copy2(ANGLE_DIR / dll, OUT_BIN / dll)
shutil.copy2(ASSETS / "world_assets.pak", OUT_BIN / "world_assets.pak")


def make_import_lib(dll_name: str, out_lib: pathlib.Path, out_def: pathlib.Path):
    r = subprocess.run([str(NDK_BIN / "llvm-readobj.exe"), "--coff-exports", str(ANGLE_DIR / dll_name)],
                       capture_output=True, text=True, check=True)
    names = sorted(set(re.findall(r"Name:\s*(\S+)", r.stdout)))
    lines = [f"LIBRARY {dll_name}", "EXPORTS"] + [f"    {n}" for n in names]
    out_def.write_text("\n".join(lines) + "\n", encoding="utf-8")
    subprocess.run([ZIG, "dlltool", "-d", str(out_def), "-l", str(out_lib), "-m", "i386:x86-64"], check=True)


make_import_lib("libEGL.dll", OUT_BIN / "libEGL.lib", OUT_BIN / "libEGL.def")
make_import_lib("libGLESv2.dll", OUT_BIN / "libGLESv2.lib", OUT_BIN / "libGLESv2.def")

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
    HERE / "win_shims.cpp",
    HERE / "win_preview_main.cpp",
]

exe = OUT_BIN / "taiga_win_preview.exe"
cmd = [
    ZIG, "c++", "-target", "x86_64-windows-gnu", "-std=c++20", "-O2",
    f"-I{HERE / 'shims'}",
    f"-I{GLES_INC}",
    f"-I{CPP_SRC}",
    "-DWIN32_LEAN_AND_MEAN",
    *[str(s) for s in sources],
    str(OUT_BIN / "libEGL.lib"),
    str(OUT_BIN / "libGLESv2.lib"),
    "-luser32", "-lgdi32",
    "-o", str(exe),
]
print("Compiling taiga_win_preview.exe with Zig C++20...")
subprocess.run(cmd, check=True)
print(f"Built {exe}")

if "--build-only" not in sys.argv:
    print("Running capture...")
    r = subprocess.run([str(exe), "--capture", "--out", str(SHOTS_DIR), "--assets", str(ASSETS)],
                       cwd=str(OUT_BIN), check=True)
    for ppm in sorted(SHOTS_DIR.glob("*.ppm")):
        png = ppm.with_suffix(".png")
        Image.open(ppm).save(png)
        ppm.unlink()
        print(f"Converted screenshot -> {png}")
