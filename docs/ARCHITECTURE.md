# Taiga C++ / OpenGL ES 3.0 Engine Architecture

## 1. Folder Layout
- `/` — Asset/PBR bakers (`pbr.py`), procedural WebGL2 prototype (`taiga_gles3_slice.html`), generated `.png` textures, `AGENTS.md`, `docs/`.
- `engine/` — Gradle Android NDK (`arm64-v8a`, C++20) + Windows ANGLE project root.
  - `app/src/main/cpp/src/`
    - `core/` — `neon_math.hpp`, `ring_allocator.hpp`, `worker_pool.hpp`
    - `platform/` — `gl_context.hpp`, `hwc_display.hpp` (`android_main.cpp` entry)
    - `render/` — `world_renderer.hpp`, `shaders.hpp`, `mesh_archetypes.hpp`, `pak_loader.hpp`, `skeletal_mobs.hpp`
    - `lighting/` — `cascaded_3d.hpp`, `hero_shadow.hpp`, `weather_sky.hpp`
    - `world/` — `origin_rebase.hpp`, `height_clipmap.hpp`, `cell_streamer.hpp`, `hiz_culler.hpp`
    - `gameplay/` — `sim_loop.hpp`, `wendigo_director.hpp`
    - `audio/` — `oboe_synth.hpp`
  - `tools/win_preview/` — Desktop Windows ANGLE GLES 3.0 harness (`gles_inc/`, `shims/android/`, `bake_offline_assets.py`).

## 2. Core Classes & Structs (Paths & Key Public Methods)
- **Renderer (`engine/app/src/main/cpp/src/render/world_renderer.hpp`)**
  - `EngineSettings` — Runtime quality/debug toggles (`lod_level`, `pom_enabled`, `sun_rays_on`, `refl_on`, `blur_level`, `flash_mode`, `time_preset`, `weather_idx`, `biome_row`, `show_stats`, `stat_fps`, `stat_tris`).
  - `WorldRenderer` — Multi-pass renderer (`init`, `destroy`, `render_frame`, `last_draws`, `reset_temporal`). Passes: Hero Shadow -> Planar Water Mirror FBO -> Opaque World -> Cutout Twigs -> Contact/Footprint Decals -> Sky/Water/Shafts/Weather -> Reprojected Motion Blur -> Procedural SDF HUD.
- **Inline GLSL Shaders (`engine/app/src/main/cpp/src/render/shaders.hpp`, namespace `taiga::shaders`)**
  - 0 `.glsl` files on disk; 16 `#version 300 es` source constants: `kVS_World`, `kFS_World`, `kFS_CutoutTwig`, `kVS_DepthHero`, `kFS_DepthEmpty`, `kVS_ContactDecal`, `kFS_ContactDecal`, `kVS_Fullscreen`, `kFS_SkyClouds`, `kVS_Weather`, `kFS_Weather`, `kVS_SunShafts`, `kFS_SunShafts`, `kVS_Hud`, `kFS_Hud`, `kFS_PostMotion`.
- **Meshes & Assets (`mesh_archetypes.hpp`, `pak_loader.hpp`, `skeletal_mobs.hpp` in `render/`)**
  - `QuantVertex20`, `StaticInstancedMesh`, `TerrainSectorMesh`, `HorizonWedgeMesh`.
  - `MeshArchetypeStore` (`init_gl`, `destroy_gl`, `upload_inst_data`, `upload_inst_vbo`): holds `terrain_sectors`, `horizon_wedges`, LOD trees (`lod0_trunk_3d`, `lod0_core`, `lod0_twig_card`, `trunk_sdf`, `lod1_crown`, `lod2_spire`), props (`rock_voronoi`, `camp_bevel`, `watchtower_mesh`, `bridge_mesh`), `water_disc`, `river_strip`, decals, `grass_vao`, and separate `shadow_*_vao`s.
  - `PakAssetStore` (`load_and_init_gl`, `destroy_gl`, `upload_data_ram`, `update_refl_map`): PGPK loader + `pbr_array`, `twig_cutout`, `noise_lut`, `biome_lut`, `data_ram`, `refl_map`.
  - `SkeletalMobs` (`init_gl`, `destroy_gl`, `step`, `upload_bones_gl`, `consume_step_events`): `128x3 RGBA16F` `bone_tex` driving caribou herd + 16-bone Wendigo rig with 2-bone analytical IK & expressive facial bones.
- **Math, Ring Buffers & Workers (`core/neon_math.hpp`, `ring_allocator.hpp`, `worker_pool.hpp`)**
  - `Vec2`, `Vec3`, `Vec4`, `Mat4` (`identity`), `dot3`, `len3`, `normalize3`, `cross3`, `float_to_half`, `float_to_snorm8`, `float_to_unorm16`, `hash2u`, `vnoise2`, `fbm2`, `mat4_mul`, `mat4_persp`, `mat4_look`, `mat4_ortho`, `extract_frustum_planes`, `test_aabb_frustum`, NEON `cull_spheres_4`.
  - `RingBufferPool` (`init`, `destroy`, `upload_frame`, `current`): 3-slot `glMapBufferRange` unsynchronized streaming.
  - `WorkerPool` (`enqueue`, `drain_main_callbacks`, `enqueue_main_callback`).
- **Scene, Streaming & World (`world/`, `lighting/`, `gameplay/`, `platform/`, `audio/`)**
  - `OriginState` (`origin_rebase.hpp`, `sync`): 64 m camera-relative sector rebasing + LUT phase.
  - `HeightClipmap` (`height_clipmap.hpp`, `init_gl`, `update`, `sample_cached`, static `terrain_height` / river / bridge / tower queries): 256x256 scrolling `384 m` terrain/normal clipmap.
  - `CellStreamer` (`cell_streamer.hpp`, `init_sync`, `tick_async`, `chop_nearest_tree`, `tick_falling_trees`, `active_cells`, `find_cell`): `SpatialCell` 16x16 m grid (`TreeInstance`, `FallingTree`, `RockInstance`, `CampInstance`, `WaterInstance`, `GrassInstance`).
  - `HiZCuller` (`hiz_culler.hpp`, `reset`, `evaluate` -> `CullOutput`): 64x36 software Hi-Z + deadband cache + up to 140k tri cap (`lod_level` 0..2).
  - `Cascaded3DLightMap` (`cascaded_3d.hpp`, `init_gl`, `update`, `dirty_stamp_world`): 256x256x4 `GL_COMPRESSED_RGBA8_ETC2_EAC` radiance/SunVis clipmap.
  - `HeroShadowPass` (`hero_shadow.hpp`, `init_gl`, `begin_pass`, `end_pass`): 768x768 `DEPTH16` near shadow FBO.
  - `WeatherSkySystem` (`weather_sky.hpp`, `init_gl`, `step` -> `AtmosphereState`, `WeatherState` enum): 256x128 sky LUT.
  - `GameSimulation` (`gameplay/sim_loop.hpp`, `init`, `recreate_gl`, `release_gl`, `shutdown`, `step_and_render`, `set_view_state`, `set_ui_overrides`, `seed_demo_footprints`): top-level world/ECS coordinator & input state (`PlayerInput`).
  - `WendigoDirector` (`gameplay/wendigo_director.hpp`, `init`, `notify_player_sound`, `step`): patrol/investigate/stalk/hunt AI director tracking player scent trail & sound pings, Watchtower upward gaze, and tree destruction.
  - `GlContext` (`platform/gl_context.hpp`: EGL setup, `.progbin` cache `compile_or_load_program`, `swap_and_invalidate`), `HwcDisplayGovernor` (`platform/hwc_display.hpp`: `tick_thermal_ladder`, `report_adpf_work`), `AmbientAudioSynth` (`audio/oboe_synth.hpp`: OpenSL ES wind, fire, sub-bass dread, jaw clicks & shriek).

## 3. OpenGL ES 3.0 Conventions (`#version 300 es`)
- **Vertex Layout (`QuantVertex20`, 20 B stride, static/instanced VAOs):**
  - `loc 0` `a_pos_ao` (`4x GL_HALF_FLOAT`): local XYZ + vertex AO / terrain rim flag.
  - `loc 1` `a_norm_rough` (`4x GL_BYTE` snorm): normal/tangent XYZ + roughness/radius.
  - `loc 2` `a_uv` (`2x GL_UNSIGNED_SHORT` unorm): remapped `(uv - 0.5) * 16.0` (`[-8..+8]`).
  - `loc 3` `a_mat_flags` (`4x GL_UNSIGNED_BYTE` uint): `[matId, bone0, bone1, packedSssWet]`.
  - `loc 4` `a_inst` (`vec4` divisor=1): per-instance `[relX, worldY, relZ, dataRamSlot_or_scale]`.
- **Uniforms, No UBOs & Texture-Pulling Tables:**
  - Zero UBOs (`layout(std140)` is not used); scalar/vector/mat4 uniforms are bound explicitly per-program via cached `glGetUniformLocation` structs (`uW_`, `uC_`, `uD_`, `uDec_`, `uS_`, `uWe_`, `uSh_`, `uHud_`, `uPost_`).
  - Large per-instance/height/skeletal arrays use vertex-stage texture fetches instead of UBOs: `u_heightMap` (unit 5), `u_dataRam` (`RGBA16UI` `256x16`, unit 6 main / unit 0 depth), `u_biomeLut` (unit 7), `u_boneTex` (`RGBA16F` `mat3x4`, unit 8 main / unit 1 depth).
- **Fragment Constraints & Varyings:**
  - Strictly `<= 5` `vec4` varyings across world passes (`v_norm_ao`, `v_col_rough` `mediump`; `v_uv_mat`, `v_world_tile` `highp`; `v_fog_sh` `mediump`).
  - Strictly `<= 3` fragment texture taps on any shaded pixel path (`u_pbrArray` unit 0, `u_casc3d` unit 1, `u_noiseLut` unit 2, swapping to `u_reflMap` unit 3 on water and `u_heroShadow` `sampler2DShadow` unit 4 near player; sky uses `sky_lut` unit 0 + `noise_lut` unit 1; cutout uses `twig_cutout` unit 0 + `casc3d` unit 1).
  - Fragment shaders default to `precision mediump float` (using `highp` only on world/shadow/UV coords) and bump explicit `GlContext` `.progbin` cache keys (`world_v12`, `cutout_v6`, `decal_v3`, `hud_v7`, etc.) when editing shaders.
