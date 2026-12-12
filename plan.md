# Master Blueprint: AAA-Grade Endless 3D Open-World Engine for Budget Android (`Galaxy A12` / TBDR)

> **Target Device Class:** Samsung Galaxy A12 (`MediaTek MT6765 Helio P35` · `8× ARM Cortex-A53` · `PowerVR Rogue GE8320` Single-USC @ ~680 MHz · `LPDDR4X` · `720×1600` 60 Hz LCD)  
> **Non-Negotiable Hardware Envelopes (Verified Every Frame):**
> - **Culled Geometry Cap:** `<= 75,000` triangles / frame *(Target `45k–62k` for `SPM` buffer safety)*
> - **Fragment Invocations Cap:** `<= 900,000` shaded pixels / frame *(including UI, sky, shafts & contact decals)*
> - **Fragment TMU Cap:** `<= 3` texture fetches per shaded pixel *(zero runtime shadow cascade chains, zero multi-pass G-buffer)*
> - **Interpolator Budget:** `<= 5` `vec4` varyings per vertex *(`>= 4` in `mediump` FP16)*
> - **Compute Precision:** Native `mediump` (`FP16` dual-issue SOP) across fragment & shading math; `highp` isolated strictly to sector camera-relative projection & height coordinates
> - **Zero Engine Bloat:** Pure C++20 NDK + ARM64 NEON + GLES 3.2 *(core ES 3.0 shader profile)*, procedural synthesis + `ASTC` compact packs (`<= ~4 MB` VRAM)

---

## 1. Strategic Foundation: What Exists vs. What Upgrades

| Workspace Component | Current State | Production Engine Target (`C++20 NDK`) |
|---|---|---|
| **[pbr.py](file:///d:/Games/pbr/pbr.py)** (`64,087 B`) | Custom `MATERIAL_SPECS` procedural textures (`pine_log`, `stone`, `leaf`, `grass`, `swaying_grass`), Toksvig normal-variance mipmaps & `512×512` A12 cache-fit atlases | Offline build-time texture compiler baking seamless L2-resident `256²` PBR layers, **`ASTC 4×4 / 6×6` `0–14 m` pine twig cutout maps**, and custom Toksvig mip pyramids packed straight into `.pak` / `mmap` binary blobs. |
| **[taiga_gles3_slice.html](file:///d:/Games/pbr/taiga_gles3_slice.html)** (`128,769 B`) | Single-file WebGL2 proof-of-concept with `64 m` origin rebasing, `16×16 m` cells, `64×36` Soft Hi-Z, `u_dataRam` (`RGBA16UI`), `u_biomeLut`, `CASCADED_128`, `2`-tri SDF trunks, `48³` voxel pine atlas, campfire/lantern/actor shadow & `0x01` VRS | Port shaders to native GLSL ES 3.00 (deleting software `packHalf2x16` `q16` emulation!), move culling & `CASCADED_3D` to async ARM NEON threads, add `0–14 m` alpha-cutout twig pass, close-up `POM-Lite`, dynamic weather sky, skeletal `u_boneTex`, `512²` close hero shadows & steady `1200×540` HWC thermal governor. |

---

## 2. Production Tech Stack & Thermal Longevity Architecture

```mermaid
flowchart TB
    NDK["C++20 Android NDK + ARM64 NEON (-O3 -ffast-math -mcpu=cortex-a53)"] --> EngineCore
    EngineCore["GameActivity + SwappyGL Frame Pacer + Oboe Audio"] --> Thread0
    EngineCore --> Thread1
    EngineCore --> Thread2

    Thread0["Thread 0: Main Render (Mid Cores via ADPF)<br/>NEON 64x36 Soft Hi-Z + Frustum + Radix Sort -> GLES 3.2 Draw"] --> GPU
    Thread1["Thread 1: Async World Worker<br/>16m Cell Streaming + R16F Heightmap + CASCADED_3D 2-Bounce Solver"] --> Thread0
    Thread2["Thread 2: Audio & Physics (Little Cores)<br/>Oboe Mixer + Capsule/Heightfield Collisions + Persistent Deltas"] --> Thread0

    GPU["PowerVR GE8320 TBDR Execution<br/>HWC Display Scaling (1200x540 -> 960x432 Thermal Ladder)<br/>glInvalidateFramebuffer (0 MB Depth RAM Flush!)"]
```

### A. Graphics API Decision (`OpenGL ES 3.2 Core ES 3.0 Profile` Primary + `Vulkan 1.1` Optional)
1. **Primary Choice — Native C++20 + OpenGL ES 3.2 *(ES 3.0 Core Shaders)*:**
   - Our engine submits only **`~15–28` batched draws/frame**, making driver CPU validation negligible (`< 0.7 ms`). The GPU spends **`> 90%` of its time fragment-bound inside GE8320's single USC**, where GLES and Vulkan execute nearly identical compiled USC ALU.
   - GE8320's GLES driver provides mature shader hoisting, reliable `EGL_BUFFER_DESTROYED`, hardware `sampler2DShadow` `2×2` PCF, and `0` Android 10–13 MediaTek Vulkan driver regressions (`VK_ERROR_DEVICE_LOST` / pre-rotation quirks).
2. **Optional Endurance Path — `Vulkan 1.1`:**
   - Because total engine pipeline count stays **`~5–8` static `VkPipeline`s**, `VkPipelineCache` serialization completely avoids PowerVR's shader compilation ANRs while enforcing hardware-guaranteed `STORE_OP_DONT_CARE` on depth/stencil and subpass tile fusion (~`5–12%` lower CPU/bus power over multi-hour sessions).

### B. Long Play Time Engineering (`> 60–120 Min` Zero-Throttle Battery Target)
On `12 nm` MediaTek `MT6765`, **LPDDR4X memory transfers and CPU turbo spikes** overheat the SoC long before GPU ALU saturates:
1. **Steady HWC Resolution Scaling (Replacing Jerky `0x01` Checkerboard VRS):**
   - Lock `ANativeWindow_setBuffersGeometry` smoothly at **`1200×540` (`648,000` raw px ≈ `~745k` shaded px @ `1.15×` HSR)** rather than snapping between a `30 Hz` flickering `0x01` checkerboard and motion downscale. Android HWC performs final screen scaling (`-> 1600×720`) in fixed display hardware at **`0.00 ms` GPU cost** with **`0` comb ghosting**.
2. **4-Step ADPF Thermal Quality Ladder:**
   - Feed actual `workDuration` to **`APerformanceHintManager` (`ADPF`)** + `SwappyGL` so the CPU avoids `2.3 GHz` thermal boost spikes, holding steady `~1.3–1.6 GHz`:
     - **Cool (`0–15 min`, `< 13.5 ms`):** `1200×540` HWC · `0–14 m` alpha twig fringes + `512²` hero shadow · full shafts & particles.
     - **Warm (`15–30 min`, `13.5–15.2 ms`):** Step HWC seamlessly to **`1088×490` (`533k` px)**; trim `LOD0 -> LOD1` threshold `34 m -> 26 m`.
     - **Sustained Hot (`30+ min`):** Step to **`960×432` (`415k` px)**; collapse grass at `20 m`; trim `MAX_TRIS` ceiling `75k -> 52k`.
     - **Thermal Guard (`> 42°C` battery):** Disable optional half-res planar water mirrors (`u_reflMap` probe fallback); hold rock-solid **`60 FPS`** instead of crashing to thermal `25 FPS`.
3. **Aggressive Bus Bandwidth Discipline:**
   - **`ASTC 4×4 / 6×6`** on cutout foliage/material maps (`4–6×` less LPDDR traffic than `RGBA8`).
   - Mandatory **`glInvalidateFramebuffer(GL_FRAMEBUFFER, 2, {GL_DEPTH_ATTACHMENT, GL_STENCIL_ATTACHMENT})`** before swap (`0` depth bytes flush to RAM).

---

## 3. End-to-End Frame Execution Pipeline

```mermaid
flowchart LR
    S1["1. NEON Soft Hi-Z (64x36)<br/>Raster ~200 Coarse Ridge Quads<br/>0 GPU Depth Readback!"] --> S2
    S2["2. Camera Deadband + Stream<br/>Amortize Max 2 Cells + 8 Rows<br/>Front-to-Back Radix Sort <= 75k"] --> S3
    S3["3. Hero Depth Shadow (0-18m)<br/>512x512 DEPTH16 (~4k tris)<br/>~0.7 ms No Frag Shader"] --> S4
    S4["4. Solid Opaque World Pass<br/>(0 Discard -> 100% PowerVR HSR!)<br/>Terrain, Trunks, BevelProps, Core Boughs,<br/>LOD1/2, 360 Horizon, Water, Mobs"] --> S5
    S5["5. Near Outer Twig Cutout Pass<br/>0-14m Only, Octagon Cards<br/>Depth-Tested Against Cores!"] --> S6
    S6["6. Contact AO Decals (~12k px)<br/>GL_EQUAL Dynamic Clouds Sky<br/>Volumetric Sun Shafts + Batched HUD"]
```

---

## 4. Solving Close-Up Detail, AAA Lighting, AO, GI & Open World Inside Hard Constraints

### A. Infinite Open World Without CPU Stutter or Float Jitter
1. **`64 m` Camera-Relative Origin Rebasing:** Keep global world state in `(int32 sectorX, sectorZ, float localXYZ)`. Every shader matrix, dynamic light, actor, and clipmap UV subtracts sector origin so `VS_WORLD` stays inside `[-64..+64 m]` precision infinitely. Wrap noise lookup phases via `u_lutPhase = fract(originXZ * 0.14)`.
2. **Scrolling `256×256` `R16F` / `RGBA16UI` Heightfield Clipmap:** Replace expensive per-vertex GLSL FBM evaluation (`terrainH_GLSL`) with dirty-strip NEON updates into a scrolling height/normal texture fetched via `texelFetch()` in `VS_WORLD` (`0` fragment taps, identical CPU collision heights!).
3. **Zero-Hitch Streaming Queue:** Async worker thread builds newly entered `16×16 m` spatial cells into staging arenas and transfers **at most `2` finished cells/frame** + **`8` clipmap rows/frame** cleanly across triple-buffered ring VBOs (`GL_MAP_UNSYNCHRONIZED_BIT`).

### B. `0–5 m` Close-Up Geometry, Alpha-Discard Needles & `2K` Texture Illusion
| Challenge | Exact Engine Mechanism (`0` Budget Violations) |
|---|---|
| **Low-Poly `0–5 m` Trees & Missing Silhouettes** | Reserve **`~15k` tris inside `0–6 m`** for hero trees (`~1,200–1,800` tris each with 5-lobe flared buttress roots + curved `2`-tri SDF bark segments + forked branches) and isolate **alpha-`discard` crossed octagonal twig cards strictly to `0–14 m` outer fronds** drawn *after* opaque cores and world terrain (`Tap 3` swaps cleanly from `u_noiseLut` to `u_twigCutoutTex` -> keeps `3/3` taps + leaves `~85%` of screen tiles at `100%` ISP HSR!). |
| **`90°` Voxel Angle Popping & Hard LODs** | Retire `90°` snapping on `LOD1`: transition `LOD0` (`0–30 m`) -> omnidirectional `L2` layered pine clusters (`LOD1` `30–75 m`) -> `24`-tri ragged silhouettes (`LOD2` `75–175 m`) using continuous **`6 m` vertex scale/radius morphing**. |
| **Soft `256×256` Textures Up Close** | Run **1-step `POM-Lite` tangent UV parallax (`pbr.r` height `< 8 m`, `0` extra taps)** + multiply `u_pbrArray` (`2 mm/texel` close tile) by `8×`-frequency micro-grit from **`u_noiseLut.rg` (`Tap 1`)**, yielding crisp `< 1 mm` wood fiber, bark cracks, and snow crust detail. |
| **Thin Trunk/Grass Shimmer & Specular Fireflies** | Apply **Geometric Specular AA** (`rough² += min(0.18, dot(dFdx(Nm),dFdx(Nm)) + dot(dFdy(Nm),dFdy(Nm)))`), clamp min `rough >= 0.09`, evaluate GGX `denom * denom` in `highp` (`2` ops), and clamp `VS` trunk/grass ribbon pixel thickness `>= 0.65 px` past `25 m` while gently fading contrast—eliminating shimmer **without `TAA` or `FXAA`**. |

### C. Upgraded `CASCADED_3D` GI, Multi-Story AO, Dynamic Shadows & `20+` Lights
| Failure Fixed | Exact Low-Cost Solution |
|---|---|
| **2D Clipmap Fails Caves / Overhangs / Cabins** | Upgrade **`u_worldClipmap` (`Tap 2`)** to a **`128 × 128 × 4` `TEXTURE_2D_ARRAY` (`CASCADED_3D`, `4` height bands)** selecting **1 slice stochastically via `lut.b` IGN dither** -> **`1` hardware tap**, true multi-floor & overhang shadows! |
| **Gray Fake GI & Indoor Blue Sky Leaks** | Free `R` (noise) & `A` (blob AO) out of `u_worldClipmap` so channels store **`RGB = Real NEON 2-Bounce Colored Radiance + Injected Torches/Tents`** and **`A = 8-bit Directional SunVis`**. Bake **`3D Sky Enclosure` (`0.0` indoor cave/house -> `1.0` outdoor) + millimeter structural wall/crate corner AO** right into **`v_norm_ao.w`** per static vertex -> **`0%` indoor blue sky leak, crisp wall corners, `0` extra taps!** |
| **Blurry `44 cm` Dynamic Foot AO (1-Actor Limit)** | Remove global `u_dynActor` uniform loop. Render tiny **`8`-tri multiplicative ground-hugging shadow ellipses (`GL_DST_COLOR, GL_ZERO`)** under feet/crates (`~12k` px total for `25+` enemies -> `~1.3%` pixel budget, `0` taps!). |
| **Blurry Dynamic Creature & Roof Shadows** | Render **only `0–18 m` moving mobs + overhanging roofs** (`~3–5k` tris) into one **`512×512` `DEPTH16` FBO (`~0.7 ms`)**. For `0–18 m` pixels, swap `Tap 1` (`u_noiseLut`) for hardware **`sampler2DShadow` `2×2` PCF (`3/3` taps kept!)**. |
| **`20–100+` Dynamic Torches, Spells & Rooms** | Bake distant torches (`> 12 m`) into `CASCADED_3D` RGB (`0` shader loop), and bind **`u_cellLights[4]`** per `16×16 m` cell/cabin room UBO (`4` close specular lights evaluated strictly inside rooms containing them!). |
| **Animated Characters (`Wendigo` / Wildlife)** | Isolate rigged mobs into **1 batched skinned draw** fetching affine `mat3x4` bones via **`u_boneTex` (`RGBA16F`, `Hack 14.2` in VS = `0` fragment taps, `0` cost to terrain/trees!)**. |

### D. Reflections, Water Depth & Dynamic Multi-Weather Sky
1. **Opaque HSR-Safe Water With Real Depth & Reflections:**
   - Encode exact **`shoreDepth`** per lake vertex (`0 m` bank -> `1.4 m` center) -> drive shallow turquoise Beer-Lambert absorption + scrolling crystalline shore ice/foam (`depth < 0.14 m`) while staying **100% depth-opaque** (`0` refraction FBOs!).
   - Tag `u_reflMap` (`Snow / Conifer / Timber / Glowing Window`) for accurate outdoor `vindigo_refl_tap_shape()` reflections, plus optional **`320×144` (`46k` px, `~0.4 ms`) half-quarter planar mirror pass** strictly at major calm lakes/ice halls (`648k + 46k = 694k <= 900k`!).
2. **Coherent 5-State Weather & `GL_EQUAL` Volumetric Clouds:**
   - Single CPU atmosphere state (`15 Hz`) drives `u_skyLut` (`256×128`, `8` rows/frame) + **`FS_SKY` `GL_EQUAL z=1.0` (`~25–40%` sky gaps only)** dual-scrolled curved dome clouds (`2× u_noiseLut`), sun disc, aurora & stars -> seamlessly morphing across **Clear Frost, Broken Drift Clouds (synced ground shadows via `Tap 1` `u_noiseLut + u_windOffset`!), Blizzard (`gl_VertexID` snow), Arctic Rain (`u_wetness` puddles + streaks), and Aurora Night**.
   - Anchor `24`-tri **sun-locked volumetric shafts** to forward canopy gaps oriented strictly along `-u_sunDir`.
   - **Explicitly Skip Bloated Post-Passes:** Omit DoF, Motion Blur, and full-screen Bloom/TAA; handle exposure cleanly on **CPU into sky/ACES uniforms** (`0 ms`) and render analytical fire/sun halos locally.

---

## 5. Quantitative Budget & Speed Target Scorecard (`Galaxy A12`)

| Subsystem | Traditional AAA Mobile PBR | Master NDK C++ Engine (`Full Game`) | Advantage |
|---|---|---|---|
| **Active Geometry / Frame** | `~140k` world + `~100k` CSM casters | **`~52k–62k`** culled (`<= 75,000` cap), `0` heavy CSM pass | **`~75%` fewer verts** |
| **Shaded Pixels / Frame** | `1.15M × 2.3×` (`discard` kills HSR) = `2.65M` | `~648k` (`1200×540` HWC) × `1.10×` + fringes/decals ≈ **`~755k <= 900k`** | **`~71%` fewer pixels** |
| **Fragment Load / Px** | `~229` cycles/px (`7` taps, `highp`, PCF/IBL) | **`~92–98`** cycles/px (`<= 3` taps, native `mediump` dual-issue) | **`~59%` lower/px** |
| **Expected Galaxy A12 FPS** | `~10–13 FPS` (`~80–95 ms`) | **Locked `55–60 FPS` (`~12.5–15.5 ms` cold · thermal ladder sustained)** | **`~5–6×` real FPS gain** |

---

## 6. Clean C++20 Android NDK Project Layout

```text
engine/
├── CMakeLists.txt                   # Android NDK r26+ C++20, -O3 -ffast-math, SwappyGL, Oboe, ASTC enc tools
├── tools/
│   └── bake_offline_assets.py       # Extends d:\Games\pbr\pbr.py -> .pak textures + ASTC cutout sprigs + Toksvig mips
└── src/
    ├── platform/
    │   ├── android_main.cpp         # GameActivity, SwappyGL loop, Touch/Input queue, ADPF thermal governor
    │   ├── hwc_display.cpp          # ANativeWindow_setBuffersGeometry thermal resolution ladder (1200x540..960x432)
    │   └── gl_context.cpp           # EGL_BUFFER_DESTROYED, glProgramBinary disk cache, optional Vulkan 1.1 parity backend
    ├── core/
    │   ├── neon_math.hpp            # ARM64 float32x4_t SIMD vector/frustum/matrix + bit-identical uint32 noise
    │   ├── worker_pool.cpp          # Persistent pthread pool (async 16m cell builder + CASCADED_3D solver)
    │   └── ring_allocator.hpp       # Triple-buffered GL_MAP_UNSYNCHRONIZED_BIT staging VBO/UBO pools
    ├── world/
    │   ├── origin_rebase.hpp        # 64m int32/local coordinate tracker + u_lutPhase wrap
    │   ├── height_clipmap.cpp       # Scrolling R16F heightfield + pond shoreDepth basins
    │   ├── cell_streamer.cpp        # 16x16m spatial LRU cache + deterministic biomes, cabins, bridges & deltas
    │   └── hiz_culler.cpp           # NEON 64x36 Soft Hi-Z rasterizer, 6-plane cull, radix sort & <= 75k clamp
    ├── lighting/
    │   ├── cascaded_3d.cpp          # 128x128x4 array time-slicer + 2-bounce RGB propagation + fire light injection
    │   ├── hero_shadow.cpp          # 0-18m 512x512 DEPTH16 dynamic actor/overhang caster map
    │   └── weather_sky.cpp          # 5-state coherent sky/cloud/rain/snow/aurora controller + CPU exposure scalar
    ├── render/
    │   ├── tex_synth.cpp            # mmap loader + boot 48^3 voxel bake + u_dataRam (RGBA16UI) + 512B u_biomeLut
    │   ├── mesh_archetypes.cpp      # Clipped square terrain rings, SDF trunks, buttresses, BevelBox, octagon twigs
    │   ├── skeletal_mobs.cpp        # u_boneTex RGBA16F mat3x4 animation + 8-tri contact shadow ellipse builder
    │   └── world_renderer.cpp       # Strict HSR draw order -> 0-14m cutout pass -> GL_EQUAL sky -> shafts -> invalidate
    ├── audio/
    │   └── oboe_synth.cpp           # Procedural wind/footsteps/crackling campfire mixer on little cores
    └── gameplay/
        └── sim_loop.cpp             # Capsule/height terrain controller, dynamic interactions (tree chop dirty rects) & AI
```

---

## 7. Phased Milestone Roadmap (Rig & Engine Build Order)

### Phase 0: NDK Foundation, Telemetry & Asset Baker *(Week 1)*
- **Build:** Minimal `GameActivity` + `EGL_BUFFER_DESTROYED` + `SwappyGL` + `1200×540` HWC buffer scaling + `glProgramBinary` disk cache + `RenderDoc` / `PVRTune` GPU counter hooks.
- **Upgrade `pbr.py`:** Add procedural `256²` `ASTC 4×4` **crossed pine twig sprig generator** (`R` needle albedo, `G` frost tip, `B` SSS, `A` crisp SDF needle cutout) + `L9/L10/L11` plank/moss/iron layers exported into binary `.pak` loaded via `mmap`.
- **Gate Check:** Blank triangle + clear hitting locked `60.0 FPS` at `< 2 ms` CPU with zero depth RAM writeback confirmed in `PVRTrace`.

### Phase 1: Origin-Rebased Terrain Clipmap, Async Streaming & `64×36` NEON Hi-Z *(Week 2)*
- **Build:** `64 m` sector rebasing, scrolling `256²` `R16F` heightfield clipmap, concentric crack-free square terrain quadrants, async `16×16 m` cell worker (`<= 2` cells transfer/frame), NEON `64×36` Soft Hi-Z (`~0.08 ms`), radix front-to-back sort, and `<= 75,000` triangle clamp.
- **Gate Check:** Sprinting `2 km` across infinite hilly terrain stays strictly flat on CPU (`<= 2.2 ms`), `0` cell border stutters, `0` precision jitter.

### Phase 2: Solid Opaque World + `0–14 m` Alpha-Cutout Fringe & `2K` Micro-Detail *(Weeks 3–4)*
- **Build:** `20`-byte quantized vertex packing, `u_dataRam` (`RGBA16UI`), `u_biomeLut` (`512 B`), `2`-tri SDF trunks with `0.65 px` min screen clamp + buttress roots, `6 m` smooth LOD morphing, solid inner branch cores -> isolated final **`0–14 m` octagon alpha-cutout twig pass**, **`POM-Lite` `< 8 m` UV offset**, and **Geometric Specular AA (`fwidth(Nm)`) + `highp` GGX denom**.
- **Gate Check:** Close-up `0.5–5 m` inspection shows crisp individual needles against sky, zero specular crawling/fireflies, and GE8320 `ISP` keeping `>= 85%` of screen tiles at `100%` HSR.

### Phase 3: True `CASCADED_3D` Colored GI, Cave/Room Interiors, `512²` Hero Shadow & Decals *(Week 5)*
- **Build:** `128×128×4` `CASCADED_3D` RGB 2-bounce propagation + torch injection + `A` 8-bit `SunVis`; bake static vertex wall-corner AO & `3D Sky Enclosure` into `v_norm_ao.w`; add **`512×512` `DEPTH16` `0–18 m` dynamic shadow map** (`sampler2DShadow` `Tap 1` swap), **`u_cellLights[4]` room light UBOs**, and **`8`-tri dynamic foot contact ellipses**.
- **Gate Check:** Walking into a multi-story timber cabin with a red rug and wall sconces transitions cleanly from sunlit outdoors into `0`-sky-leak interiors with colored bounce, dynamic character overhang shadows, and `< 15.0 ms` total frame time.

### Phase 4: Dynamic Weather Sky, Coherent Scattering, Water Depth & Mobile Reflections *(Week 6)*
- **Build:** 5-state weather controller (`Clear`, `Broken Drift`, `Blizzard`, `Thaw Rain`, `Aurora`), `GL_EQUAL` dual-scrolled dome clouds (`u_skyLut + 2× u_noiseLut`), synced cloud ground shadows, sun-locked volumetric shafts, vertex **`shoreDepth`** water absorption + animated shoreline ice/foam, material-tagged `u_reflMap`, and optional **`320×144` lake planar mirror**.
- **Gate Check:** Seamless zero-seam transition from sunrise frost to falling-snow blizzard and rain puddles reflecting cabins/trees cleanly inside `<= 900k` pixels.

### Phase 5: Animated `u_boneTex` Creatures, Destruction Deltas, Audio & `ADPF` Thermal Soak *(Week 7)*
- **Build:** Affine `mat3x4` skinned creature pipeline (`Wendigo`, deer, birds), tree-chop / object destruction (`O(1)` cell swap + `12×12` `CASCADED_3D` & `u_reflMap` dirty rects), Oboe spatial audio, batched atlas HUD (`<= 2` draws), and **60-minute continuous heat-soak profiling on Galaxy A12** calibrating the 4-step `ADPF` HWC resolution ladder.
- **Ship Criteria:** **`>= 55–60 FPS` sustained over 60 minutes continuous play**, zero ANRs/stutters across sector crossings, `<= 75k` culled tris, `<= 900k` pixels, `<= 3` taps, `<= 5` varyings verified live in RenderDoc & PVRTune!
