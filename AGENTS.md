# C++ / OpenGL ES 3.0 Engine Guardrails

## 1. Target & 3D Modeling
- **Target:** Custom C++ / OpenGL ES 3.0 (`#version 300 es`) engine for low-end mobile GPUs; avoid desktop-only GL calls and favor `mediump` where safe.
- **3D Modeling:** Always use the `sculta` MCP / pipe DSL for hard-surface & modular props (export `.glb`/`.obj`). Never hand-write raw vertex arrays or blind `bpy` scripts for props. Keep organic sculpting/rigging outside this loop.

## 2. Token Discipline & Verification
- Never dump whole `.cpp`/`.h` files or re-scan the entire repo; read only the target symbol/line range (`docs/ARCHITECTURE.md` first when exploring `src/`).
- Keep diffs minimal and surgical; never read `build/`, `bin/`, `obj/`, `.git/`, `assets/`, or `third_party/`.
- Do not run full verbose builds; validate with quick syntax/shader checks first (`clang++ -std=c++20 -fsyntax-only ...` / `glslangValidator ...`) and pipe build errors only (`2>&1 | grep -m 15 "error:"`).

## 3. Architecture Map
- `assets/` — Packed PBR textures, atlases, and exported prop assets
- `docs/` — Architecture and engine documentation (`ARCHITECTURE.md`)
- `engine/` — Gradle Android NDK (`arm64-v8a`) C++20 / OpenGL ES 3.0 engine and desktop preview tools
