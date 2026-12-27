#pragma once
// 20-Byte Quantized GE8320 Vertex Layouts & Instanced Archetype Builder
#include "core/neon_math.hpp"
#include <GLES3/gl3.h>
#include <android/asset_manager.h>
#include <cstdint>
#include <vector>

namespace taiga {

// Strictly 20 Bytes per Static Vertex (cuts PowerVR TA DRAM bandwidth ~58%!)
struct alignas(4) QuantVertex20 {
    uint16_t pos_ao[4];    // 4x GL_HALF_FLOAT (x, y, z, vertexAO / rim_flag)
    int8_t   norm_rough[4];// 4x GL_BYTE normalized (nx, ny, nz, rough_or_radius)
    uint16_t uv[2];        // 2x GL_UNSIGNED_SHORT (u, v encoded normalized or scaled)
    uint8_t  mat_flags[4]; // [mat_id, bone0, bone1, sss_wet_u8]
};
static_assert(sizeof(QuantVertex20) == 20, "QuantVertex20 must be exactly 20 bytes!");

struct StaticInstancedMesh {
    GLuint vao = 0;
    GLuint vbo = 0;
    GLuint inst_vbo = 0;
    GLuint ibo = 0;
    GLsizei index_count = 0;
    uint32_t tris_per_inst = 0;
    void destroy();
};

struct StaticBatch {
    GLuint vao = 0, vbo = 0, ibo = 0;
    void destroy();
};

struct TerrainSectorMesh {
    GLsizei index_count = 0;
    uint32_t tris = 0;
    int level = 0, sx = 1, sz = 1;
    float max_r = 16.0f;
};

struct HorizonWedgeMesh {
    GLsizei index_count = 0;
    uint32_t tris = 0;
    float dir_x = 0.0f, dir_z = -1.0f;
};

class MeshArchetypeStore {
public:
    void init_gl(AAssetManager* asset_mgr = nullptr);
    void destroy_gl();

    StaticBatch terrain_batch, horizon_batch;
    std::vector<TerrainSectorMesh> terrain_sectors; // 5 clipmap levels x 4 quadrants
    std::vector<HorizonWedgeMesh> horizon_wedges;   // 16 wedges covering full 360 deg

    StaticInstancedMesh trunk_sdf;       // 22-75m analytical SDF trunk + limbs
    StaticInstancedMesh lod0_trunk_3d;   // 0-20m real 3D 6-sided fluted trunk + root buttresses + branches!
    StaticInstancedMesh lod0_core;       // Opaque inner branch/needle core (HSR!)
    StaticInstancedMesh lod0_twig_card;  // 0-20m Sculpted 6-tri Octagon Cutout Cards
    StaticInstancedMesh lod1_crown;      // Smooth omnidirectional conifer cluster (zero 90-deg pops!)
    StaticInstancedMesh shadow_tree; // 78 spray triangles and 8 trunk faces
    StaticInstancedMesh lod2_spire;      // 24-tri distant horizon spire
    StaticInstancedMesh rock_voronoi;    // Voronoi-fractured granite boulder
    StaticInstancedMesh camp_bevel;      // BevelBox timber shelter + metallic dark iron lantern (corner AO!)
    StaticInstancedMesh watchtower_mesh; // Walkable 17.8m wooden Taiga fire lookout watchtower
    StaticInstancedMesh village_mesh;
    GLuint shadow_village_vao = 0;
    StaticInstancedMesh cabin_mesh;      // Walkable Cozy Survival Cabin + Stove + Chimney + Drying Rack/Rug!
    StaticInstancedMesh window_board_mesh; // Late-game Window/Wall Barricade Shuttering (4 cabin slots)
    StaticInstancedMesh marker_mesh;     // Player Trail Markers (Axe Blaze / Cloth / Lantern / Pine-Resin Trap)
    StaticInstancedMesh carcass_mesh;    // Phase 1 Wendigo Uncanny Sign (Upright Stag Carcass Totem)
    StaticInstancedMesh survivor_mesh;   // Co-op Teammates (Parka + Hood + Lantern Pack, 1 instanced draw!)
    StaticInstancedMesh bridge_mesh;     // Arched timber footbridge across winding Taiga river
    StaticInstancedMesh water_disc;      // Pond with shoreDepth vertex attribute
    struct RiverStrip : StaticBatch { GLsizei index_count = 0; uint32_t tris = 0; } river_strip;     // Seamless 576m meandering river ribbon (1 draw call!)
    StaticInstancedMesh contact_decal;   // 8-tri multiplicative foot/crate contact ellipse
    StaticInstancedMesh footprint_decal; // 2-tri world-space snow boot trail quad (up to 256 persistent steps!)
    StaticInstancedMesh weather_shafts;  // 24-tri dynamic sun-locked shafts
    StaticInstancedMesh shotgun_mesh;    // Smooth-cylinder double-barrel shotgun first-person viewmodel

    GLuint grass_vao = 0, grass_vbo = 0, grass_inst_vbo = 0, grass_ibo = 0;
    GLsizei grass_idx_count = 0;

    // Zero-hazard shadow-caster VAOs sharing base VBO/IBO with separate frustum-independent instance buffers!
    GLuint shadow_core_vao = 0, shadow_rock_vao = 0;
    GLuint shadow_tower_vao = 0, shadow_bridge_vao = 0, shadow_cabin_vao = 0;
    GLuint shadow_tree_inst_vbo = 0, shadow_rock_inst_vbo = 0;

    static void upload_inst_data(const StaticInstancedMesh& mesh, const float* float4_data, uint32_t count);
    static void upload_inst_vbo(GLuint inst_vbo, const float* float4_data, uint32_t count);
};

} // namespace taiga
