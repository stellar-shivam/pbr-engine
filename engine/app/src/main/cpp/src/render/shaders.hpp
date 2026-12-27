#pragma once
// Native GLSL ES 3.00 Shaders (Pure Hardware mediump FP16, <= 5 Varyings, <= 3 Taps, 0 q16 Emulation!)

namespace taiga::shaders {

inline constexpr const char* kVS_World = R"(#version 300 es
precision highp float;

layout(location = 0) in vec4 a_pos_ao;      // half_float local xyz, vertexAO / terrain rim flag
layout(location = 1) in vec4 a_norm_rough;  // byte snorm normal/tangent, rough/rad
layout(location = 2) in vec2 a_uv;          // unorm16 [-8..+8] remapped
layout(location = 3) in uvec4 a_mat_flags;  // [matId, bone0, bone1, packedSssWet]
layout(location = 4) in vec4 a_inst;        // [relX, worldY, relZ, dataRamSlot / grassScale]

uniform mat4 u_viewProj;
uniform mat4 u_lightVP;
uniform mat4 u_vmModel;
uniform highp vec4 u_casc0, u_casc1, u_casc2, u_casc3;
uniform highp vec4 u_cascPrev0, u_cascPrev1, u_cascPrev2, u_cascPrev3;
uniform mediump vec4 u_cascSlot;
uniform mediump sampler2DArray u_casc3d;
uniform highp vec3 u_camPos;
uniform highp vec2 u_originXZ;
uniform highp vec2 u_terrainSnap;
uniform highp vec3 u_heightClip;            // minX, minZ, invSpan
uniform mediump vec3 u_sunDir;
uniform mediump vec3 u_sunCol;
uniform mediump vec3 u_skyTopCol;
uniform mediump vec3 u_horizonCol;
uniform highp float u_time;
uniform float u_passMode;                   // 0=Terrain, 1=InstancedWorld, 2=Horizon360, 3=Grass, 4=SkinnedMob, 5=River, 6=VATWildlife
uniform float u_windMul;
uniform float u_moveSpd;
uniform int u_biomeRow;
uniform int u_boneBase;
uniform int u_boneStride;
uniform highp vec4 u_beastPos;              // relX, worldY, relZ, canopyShake
uniform float u_minPixRad;                  // >= 0.65px thickness clamp anti-crawling!
uniform mediump float u_simplePass;
uniform mediump float u_lodScale;
uniform mediump float u_furShell;
uniform vec4 u_stickTuning0; // x=uv_x, y=uv_y, z=width, w=height
uniform vec4 u_stickTuning1; // x=root_ao, y=frost, z=bright, w=collar_min_y
uniform vec4 u_windTuning0;  // x=sway, y=gust, z=flutter, w=jitter
uniform vec4 u_windTuning1;  // x=freq, y=height_base

uniform highp sampler2D u_heightMap;        // Scrolling 256x256 Height & Slope Normals (0 fragment taps!)
uniform highp usampler2D u_dataRam;         // RGBA16UI Instance Params (0 fragment taps!)
uniform mediump sampler2D u_biomeLut;       // 512B Biome Palette Strip (0 fragment taps!)
uniform highp sampler2D u_boneTex;          // RGBA16F mat3x4 skeletal palette (0 fragment taps!)

// STRICT <= 5 VARYINGS (v_uv_mat MUST be highp so Android PowerVR GE8320 never quantizes UVs!)
out mediump vec4 v_norm_ao;
out mediump vec4 v_col_rough;
out highp   vec4 v_uv_mat;
out mediump vec4 v_fog_sh;
out highp   vec4 v_world_tile;

vec3 fetchBiome(int col) {
    return texelFetch(u_biomeLut, ivec2(col, u_biomeRow), 0).rgb;
}

float vsHash2u(ivec2 ij) {
    uint n = uint(ij.x) * 374761393u + uint(ij.y) * 668265263u;
    n = (n ^ (n >> 13u)) * 1274126177u;
    return float(n ^ (n >> 16u)) / 4294967295.0;
}

float vsNoise2(vec2 p) {
    vec2 f0 = floor(p);
    ivec2 i0 = ivec2(f0);
    vec2 u = p - f0;
    u = u * u * (3.0 - 2.0 * u);
    float a = vsHash2u(i0), b = vsHash2u(i0 + ivec2(1, 0));
    float c = vsHash2u(i0 + ivec2(0, 1)), d = vsHash2u(i0 + ivec2(1, 1));
    return mix(mix(a, b, u.x), mix(c, d, u.x), u.y);
}

float vsFbm3(vec2 p) {
    return 0.5 * vsNoise2(p) + 0.25 * vsNoise2(p * 2.03) + 0.125 * vsNoise2(p * 4.12);
}

float evalRiverCenterZ(float x) {
    return -27.5 + 12.5 * sin(x * 0.022 + 0.35) + 5.2 * sin(x * 0.058 - 1.15);
}
float evalRiverSlopeDx(float x) {
    return 0.275 * cos(x * 0.022 + 0.35) + 0.3016 * cos(x * 0.058 - 1.15);
}
float evalRiverHalfWidth(float x) {
    return 6.4 + 1.4 * sin(x * 0.041 + 0.9);
}
float evalRiverPerpDist(vec2 p) {
    float s = evalRiverSlopeDx(p.x);
    return abs(p.y - evalRiverCenterZ(p.x)) * inversesqrt(1.0 + s * s);
}

float evalDistantHeight(vec2 p) {
    float d2 = dot(p, p);
    float clear_blend = exp(-d2 * 0.00028);
    float n_macro = vsFbm3(p * 0.011 + vec2(4.3, -2.7));
    float r_raw = 1.0 - abs(vsFbm3(p * 0.0065 + vec2(-1.9, 5.1)) * 2.0 - 1.0);
    float open_base = -1.5 + n_macro * 14.5 + (r_raw * r_raw) * 11.0;
    float local_slope = clamp((p.y - 12.0) * 0.24 + 9.2, -5.2, 14.5) + (p.y < -52.0 ? (-52.0 - p.y) * 0.115 : 0.0);
    float base_h = mix(open_base, local_slope, clear_blend);
    float dunes = (vsFbm3(p * 0.09) - 0.5) * 2.0;
    float h = base_h + dunes;
    float hw = evalRiverHalfWidth(p.x);
    float er = evalRiverPerpDist(p) / max(1.0, hw);
    if (er < 2.65) {
        float bank = smoothstep(0.0, 1.0, (2.65 - er) / 1.45);
        float bed  = smoothstep(0.0, 1.0, (1.04 - er) / 0.36);
        h = mix(h, 4.64, bank) - bed * 2.02;
    }
    return h;
}

vec4 decTerrainTexel(ivec2 ij) {
    vec4 t = texelFetch(u_heightMap, clamp(ij, ivec2(0), ivec2(255)), 0);
    float hq = (t.r * 255.0 * 256.0 + t.g * 255.0) / 65535.0;
    return vec4(hq * 128.0 - 32.0, t.b * 2.0 - 1.0, t.a * 2.0 - 1.0, 1.0);
}

void sampleTerrainClip(vec2 globXZ, out float outH, out vec3 outN) {
    vec2 p = clamp((globXZ - u_heightClip.xy) * u_heightClip.z * 256.0 - 0.5, vec2(0.0), vec2(255.0));
    vec2 f = fract(p);
    ivec2 i0 = ivec2(floor(p));
    vec4 t00 = decTerrainTexel(i0);
    vec4 t10 = decTerrainTexel(i0 + ivec2(1, 0));
    vec4 t01 = decTerrainTexel(i0 + ivec2(0, 1));
    vec4 t11 = decTerrainTexel(i0 + ivec2(1, 1));
    vec4 m = mix(mix(t00, t10, f.x), mix(t01, t11, f.x), f.y);
    outH = m.x;
    float ny = sqrt(max(0.05, 1.0 - m.y * m.y - m.z * m.z));
    outN = normalize(vec3(m.y, ny, m.z));

    // Beyond 176m clipmap radius, seamlessly switch to unbounded analytic terrain (ZERO outer clamp wall!)
    vec2 clipCenter = u_heightClip.xy + vec2(0.5 / max(1e-6, u_heightClip.z));
    vec2 off = abs(globXZ - clipCenter);
    float edgeT = smoothstep(172.0, 190.0, max(off.x, off.y));
    if (edgeT > 0.001 && u_simplePass < 0.5) {
        float dh = evalDistantHeight(globXZ);
        vec3 dn = vec3(0.0, 1.0, 0.0);
        outH = mix(outH, dh, edgeT);
        outN = normalize(mix(outN, dn, edgeT));
    }
}

vec3 evalSkyScatterColor(vec3 viewDir) {
    float sunDot = max(dot(viewDir, u_sunDir), 0.0);
    float upT = smoothstep(-0.02, 0.42, viewDir.y);
    vec3 baseFog = mix(u_horizonCol, u_skyTopCol, upT);
    float s2 = sunDot * sunDot;
    float s8 = s2 * s2 * s2 * s2;
    float glow = s2 * 0.40 + (s8 * s2) * 0.62 + (s8 * s8 * s8 * s8) * s8 * 0.45;
    return baseFog + vec3(0.42, 0.36, 0.28) * (u_sunCol * glow);
}

void main() {
    vec3 worldPos;
    vec3 worldNorm = a_norm_rough.xyz;
    float vAO = a_pos_ao.w;
    float vRough = a_norm_rough.w;
    float matId = float(a_mat_flags.x);
    float sssWet = (float(a_mat_flags.w) - 128.0) / 127.0;
    vec2 uv = (a_uv - 0.5) * 16.0;
    vec3 baseCol = vec3(0.85, 0.90, 0.98);
    float farOut = 0.0;
    float aboveGround = 0.0;

    if (u_passMode < 0.5) {
        vec2 relXZ = u_terrainSnap + a_pos_ao.xz;
        vec2 globXZ = u_originXZ + relXZ;
        float wy; vec3 wn;
        sampleTerrainClip(globXZ, wy, wn);
        if (a_pos_ao.w > 0.96) {
            float stepM = max(0.25, vRough * 16.0);
            vec2 stepVec = (abs(a_pos_ao.x) > abs(a_pos_ao.z)) ? vec2(0.0, stepM) : vec2(stepM, 0.0);
            float hA, hB; vec3 nA, nB;
            sampleTerrainClip(globXZ - stepVec, hA, nA);
            sampleTerrainClip(globXZ + stepVec, hB, nB);
            wy = 0.5 * (hA + hB);
            wn = normalize(nA + nB);
        }
        worldPos = vec3(relXZ.x, wy, relXZ.y);
        worldNorm = wn;
        // Zero is wet in the material decoder. Steep dry faces must stay positive.
        float slopeSnow = clamp((wn.y - 0.55) * 2.2, 0.01, 1.0);
        float inPond = length(vec2(globXZ.x + 5.2, (globXZ.y - 6.2) * 1.35)) < 4.10 ? 1.0 : 0.0;
        float inRiver = (evalRiverPerpDist(globXZ) < evalRiverHalfWidth(globXZ.x) + 0.35 && wy < 4.36) ? 1.0 : 0.0;
        float inBasin = ((inPond > 0.5 && wy < 7.82) || inRiver > 0.5) ? 1.0 : 0.0;
        // Match GameSimulation::seed_demo_footprints in the clearing. Ease back
        // toward the bridge axis at the end of the track.
        farOut = (-0.8 + sin((25.0 - globXZ.y) * 0.14) * 0.9) * smoothstep(0.0, 10.0, globXZ.y);
        // Reuse the trail varying. Meet the rotated bridge at each bank.
        if (globXZ.y < -6.0) {
            float z = globXZ.y;
            farOut = z < -36.0 ? 4.0 + 3.3*sin((-z-37.0)*0.10)
                : -0.38 * clamp(z+28.0,-9.0,9.0) * smoothstep(6.0,20.0,-z);
        }
        uv = globXZ * 0.42;
        matId = 3.0;
        float basinDepth = (inRiver > 0.5) ? 1.0 - smoothstep(3.85, 4.36, wy) : 1.0 - smoothstep(7.45, 7.84, wy);
        sssWet = inBasin > 0.5 ? -basinDepth : slopeSnow;
        vAO = 0.92; vRough = 0.55;
        baseCol = fetchBiome(3);
    } else if (u_passMode > 6.5) {
        // First-person viewmodel in world space (real sky/sun/forest IBL reflections & campfire glow!)
        worldPos = (u_vmModel * vec4(a_pos_ao.xyz, 1.0)).xyz;
        worldNorm = normalize((u_vmModel * vec4(a_norm_rough.xyz, 0.0)).xyz);
        aboveGround = 1.65;
        if (matId > 10.5 && matId < 11.5) {
            baseCol = (sssWet > 0.5) ? vec3(0.96, 0.74, 0.28)
                    : ((sssWet < -0.1) ? vec3(0.04, 0.04, 0.05) : vec3(0.36, 0.40, 0.46));
        } else {
            baseCol = vec3(0.40, 0.19, 0.09);
        }
    } else if (u_passMode > 5.5) {
        // Zero-Skinning 108-Animal VAT GPU Instancing (u_boneTex swapped to 256x64 RGBA16F VAT!)
        int code = int(a_inst.w + 0.5);
        int yaw_i = code & 255;
        int ph_i  = (code >> 8) & 63;
        int cl_i  = (code >> 14) & 3;
        float yawV = float(yaw_i) * (6.2831853 / 255.0);
        float cV = cos(yawV), sV = sin(yawV);
        float fF = float(ph_i) * 0.25;
        int f0 = int(floor(fF)) & 15;
        int f1 = (f0 + 1) & 15;
        float ft = fF - float(f0);
        int row0 = cl_i * 16 + f0;
        int row1 = cl_i * 16 + f1;
        vec4 p0 = texelFetch(u_boneTex, ivec2(gl_VertexID, row0), 0);
        vec4 p1 = texelFetch(u_boneTex, ivec2(gl_VertexID, row1), 0);
        vec3 lp = mix(p0.xyz, p1.xyz, ft);
        worldPos = a_inst.xyz + vec3(lp.x * cV - lp.z * sV, lp.y, lp.x * sV + lp.z * cV);
        worldNorm = normalize(vec3(a_norm_rough.x * cV - a_norm_rough.z * sV, a_norm_rough.y, a_norm_rough.x * sV + a_norm_rough.z * cV));
        aboveGround = max(0.0, lp.y);
        vAO = clamp(p0.w, 0.45, 1.0);
        baseCol = vec3(0.32, 0.24, 0.18);
    } else if (u_passMode > 4.5) {
        // Endless Winding Taiga River Ribbon (Vertex-Displaced along Exact Carved Channel, 0 Float!)
        highp float globX = u_originXZ.x + u_terrainSnap.x + a_pos_ao.x;
        highp float cz = evalRiverCenterZ(globX);
        highp float dzdx = evalRiverSlopeDx(globX);
        highp float hw = evalRiverHalfWidth(globX);
        vec2 tanXZ = normalize(vec2(1.0, dzdx));
        vec2 perpXZ = vec2(-tanXZ.y, tanXZ.x);
        vec2 relXZ = vec2(u_terrainSnap.x + a_pos_ao.x, cz - u_originXZ.y) + perpXZ * (a_pos_ao.z * hw);
        worldPos = vec3(relXZ.x, 4.20, relXZ.y);
        worldNorm = vec3(0.0, 1.0, 0.0);
        uv = vec2(globX * 0.28 - u_time * 0.46, a_pos_ao.z * 2.2);
        matId = 15.0; vAO = 1.0; vRough = 0.06;
        baseCol = vec3(0.08, 0.24, 0.28);
    } else if (u_passMode > 3.5) {
        // Skinned Creature Rig via Hack 14.2 RGBA16F mat3x4 u_boneTex (supports Caribou & 16-bone Wendigo!)
        int b0 = u_boneBase + gl_InstanceID * u_boneStride + int(a_mat_flags.y);
        vec4 r0 = texelFetch(u_boneTex, ivec2(b0, 0), 0);
        vec4 r1 = texelFetch(u_boneTex, ivec2(b0, 1), 0);
        vec4 r2 = texelFetch(u_boneTex, ivec2(b0, 2), 0);
        worldPos = vec3(dot(r0.xyz, a_pos_ao.xyz) + r0.w,
                        dot(r1.xyz, a_pos_ao.xyz) + r1.w,
                        dot(r2.xyz, a_pos_ao.xyz) + r2.w) - vec3(u_originXZ.x, 0.0, u_originXZ.y);
        worldNorm = normalize(vec3(dot(r0.xyz, a_norm_rough.xyz), dot(r1.xyz, a_norm_rough.xyz), dot(r2.xyz, a_norm_rough.xyz)));
        baseCol = (matId > 5.5 && matId < 6.5) ? vec3(0.10, 0.09, 0.09) : vec3(0.32, 0.24, 0.18);
        aboveGround = (matId > 5.5 && matId < 6.5)
            ? clamp(worldPos.y - (r1.w - 3.00), 0.0, 9.0)
            : max(0.0, worldPos.y - (r1.w - 0.80));
    } else if (u_passMode > 2.5) {
        // Real 3D Gnarled Multi-Stem Winter Bush Clumps (zero twisting flat ribbons, radial anti-aliasing!)
        float dCam = length(a_inst.xyz - u_camPos);
        if (dCam > 34.0) { gl_Position = vec4(2.0, 2.0, 2.0, 1.0); return; }
        float fade = smoothstep(34.0, 26.0, dCam);
        float yawB = a_inst.w * 29.3;
        float c = cos(yawB), s = sin(yawB);
        float scl = a_inst.w * 0.92 * fade;
        float hN = clamp(a_pos_ao.y, 0.0, 1.0);
        float sway = sin(u_time * 1.5 * u_windMul + a_inst.x * 0.5 + yawB) * 0.045 * hN * hN;
        vec2 bDelta = a_inst.xz - u_camPos.xz;
        float bd = length(bDelta);
        vec2 bDir = bDelta / max(bd, 0.01);
        float brushT = smoothstep(1.65, 0.25, bd);
        float brushShake = sin(u_time * 22.0 + a_inst.x * 7.3 + yawB) * (0.14 * clamp(u_moveSpd, 0.15, 1.4) * brushT);
        vec2 colOff = (bDir * (brushT * 0.42) + vec2(-bDir.y, bDir.x) * brushShake) * hN * hN;
        vec3 nRot = normalize(vec3(a_norm_rough.x * c - a_norm_rough.z * s, a_norm_rough.y, a_norm_rough.x * s + a_norm_rough.z * c));
        float antiPix = max(0.0, (dCam - 5.0) * u_minPixRad * 0.48) * fade;
        vec3 lp = vec3((a_pos_ao.x * c - a_pos_ao.z * s) * scl * u_stickTuning0.z + sway + colOff.x,
                       a_pos_ao.y * scl * u_stickTuning0.w * (2.0 + (a_inst.w - 0.50) * 1.33333),
                       (a_pos_ao.x * s + a_pos_ao.z * c) * scl * u_stickTuning0.z + colOff.y) + nRot * antiPix;
        worldPos = a_inst.xyz + lp;
        worldNorm = nRot;
        uv *= u_stickTuning0.xy;
        vAO = clamp(mix(u_stickTuning1.x, 0.96, hN) * a_pos_ao.w * fade, 0.08, 1.0);
        vRough = 0.84; matId = 0.0; sssWet = sssWet * 0.65;
        vec3 stickCol = mix(vec3(0.09, 0.065, 0.05), vec3(0.32, 0.27, 0.23), hN) * u_stickTuning1.z;
        baseCol = mix(stickCol, vec3(0.50, 0.48, 0.46) * u_stickTuning1.z, smoothstep(0.35, 0.90, nRot.y) * hN * u_stickTuning1.y);
        aboveGround = max(u_stickTuning1.w, worldPos.y - a_inst.y + 0.25);
    } else if (u_passMode > 1.5) {
        // 4 Layered Mountain Horizon Rims (295-485m) deeply anchored so flying high never shows a gap!
        vec2 relXZ = u_camPos.xz + a_pos_ao.xz;
        if (vRough < 0.0) {
            // Move the two silhouette rows with the end of the live tree range.
            relXZ += normalize(a_pos_ao.xz) * (u_lodScale - 1.0) * 54.0;
            vec2 root = u_originXZ + relXZ;
            float ground;
            vec3 unusedNormal;
            sampleTerrainClip(root, ground, unusedNormal);
            float land = smoothstep(0.0, 5.0, evalRiverPerpDist(root) - evalRiverHalfWidth(root.x));
            worldPos = vec3(relXZ.x, ground + a_pos_ao.y*land, relXZ.y);
            worldPos.xz += a_norm_rough.xz * uv.x;
            // Derive a sloping branch coordinate before interpolating.
            uv.y = uv.y * 6.5 + fract(a_pos_ao.x * 0.37);
            farOut = smoothstep(30.0, 100.0, u_camPos.y - ground);
        } else {
            vec2 globXZ = u_originXZ + relXZ;
            float gh = evalDistantHeight(globXZ);
            float wy = (a_pos_ao.y < 0.0) ? -80.0 : (gh * 0.35 + a_pos_ao.y);
            // The two inner ridges cross the outer terrain grid. Fade their contrast
            // from above, while preserving the two mountain silhouettes beyond it.
            farOut = smoothstep(28.0, 86.0, u_camPos.y) * (1.0 - smoothstep(0.35, 0.82, vRough));
            worldPos = vec3(relXZ.x, wy, relXZ.y);
        }
    } else {
        uint idx = uint(max(0.0, a_inst.w) + 0.25);
        highp uvec4 ram = texelFetch(u_dataRam, ivec2(int(idx & 255u), int(idx >> 8u)), 0);
        float pH = float(ram.y & 255u) * (1.0 / 6.0);
        float pC = float((ram.z >> 8u) & 255u) * 0.05;
        float pYaw = float(ram.z & 255u) * 0.02464;
        float pSeed = float(ram.x & 255u) * 0.15;
        float fallAng = float(ram.x >> 8u) * (1.70 / 255.0);
        float c = cos(pYaw), s = sin(pYaw);
        float dCam = length(a_inst.xyz - u_camPos);
        float touchTremor = (fallAng < 0.01 && pH < 7.0)
            ? sin(u_time * 18.0 + pSeed) * (0.045 * clamp(u_moveSpd, 0.0, 1.2) * smoothstep(2.4, 0.6, dCam))
            : 0.0;
        vec2 bDelta = a_inst.xz - u_beastPos.xz;
        float bDist = length(bDelta);
        float bWave = (fallAng < 0.01 && u_beastPos.w > 0.05) ? u_beastPos.w * smoothstep(5.8, 0.8, bDist) : 0.0;
        vec2 bPush = (bDist > 0.15) ? (bDelta / bDist) * (0.38 * bWave) : vec2(0.0);
        float bShudder = sin(u_time * 26.0 + pSeed * 2.1) * (0.24 * bWave);

        float lean = (float(ram.y >> 8u) - 128.0) * 0.0012;
        float trunkScale = pH * (pH < 8.0 ? 0.94 : 0.82);
        if (matId > 12.5 && matId < 13.5) {
            // Hack 15.2: Analytical SDF Trunk + *1/12 snorm scale so upper taper never rounds to 0!
            float f = clamp(a_pos_ao.y, 0.0, 1.0), h = a_pos_ao.y * pH;
            float sway = sin(f * 3.6 + pSeed + u_time * 0.7 * u_windMul) * 0.14 * f + lean * h + bShudder * f;
            vec3 ax = normalize(vec3(lean, 1.0, 0.015 * sin(pSeed)));
            vec3 lp = vec3(a_pos_ao.x * trunkScale * 0.65 + sway + bPush.x * f, h - 0.14, a_pos_ao.z * trunkScale * 0.65 + bPush.y * f);
            if (fallAng > 0.005) {
                float cf = cos(fallAng), sf = sin(fallAng);
                lp = vec3(lp.x, lp.y * cf - lp.z * sf, lp.y * sf + lp.z * cf);
                ax = vec3(ax.x, ax.y * cf - ax.z * sf, ax.y * sf + ax.z * cf);
            }
            vec3 bw = a_inst.xyz + vec3(lp.x * c - lp.z * s, lp.y, lp.x * s + lp.z * c);
            vec3 aw = vec3(ax.x * c - ax.z * s, ax.y, ax.x * s + ax.z * c);
            vec3 c2v = normalize(bw - u_camPos);
            vec3 cv = cross(c2v, aw);
            vec3 tR = dot(cv, cv) > 0.0001 ? normalize(cv) : normalize(cross(vec3(0,0,1), aw));
            float base_r = abs(vRough) * (trunkScale * 0.128);
            float clamp_r = max(base_r, dCam * u_minPixRad);
            worldPos = bw + tR * ((uv.x * 2.0 - 1.0) * clamp_r);
            worldNorm = tR; vRough = 0.82;
            float isBirch = step(0.64, fract(pSeed * 1.37));
            baseCol = mix(mix(fetchBiome(0), fetchBiome(1), smoothstep(0.18, 0.80, f)), vec3(0.84, 0.82, 0.80), isBirch);
            uv = vec2(clamp(uv.x, 0.0, 1.0) * 1.2, h * 0.55);
        } else if (abs(matId-2.0) < 0.5 || abs(matId-16.0) < 0.5 || abs(matId-8.0) < 0.5) {
            // Culling uses horizontal distance. Flying up must not collapse a crown.
            float gustWave = max(0.25, 1.0 + u_windTuning0.y * (0.55 * sin(u_time * 0.42 * u_windMul + a_inst.x * 0.08 + a_inst.z * 0.06)
                                                              + 0.45 * sin(u_time * 0.78 * u_windMul - a_inst.x * 0.05 + pSeed * 1.1)));
            float hNorm = clamp(a_pos_ao.y, 0.0, 1.0);
            float sway = sin(a_pos_ao.y * 3.2 + pSeed + u_time * 0.9 * u_windMul) * (u_windTuning0.x * gustWave + touchTremor) * hNorm * hNorm + bShudder * hNorm + lean * (a_pos_ao.y * pH);
            // Outer bough-tip flutter + high-freq leaf jitter (roots stay pinned to animated trunk axis).
            float tipW = smoothstep(0.06, 0.32, length(a_pos_ao.xz)) * (u_windTuning1.y + (1.0 - u_windTuning1.y) * hNorm);
            float wt = u_time * u_windMul * u_windTuning1.x;
            float ph = pSeed * 1.7 + a_pos_ao.x * 11.3 + a_pos_ao.z * 8.7;
            float flt = sin(wt * 3.1 + ph) * (u_windTuning0.z * gustWave * tipW);
            float jit = (sin(wt * 9.7 + ph * 2.3) + 0.6 * cos(wt * 15.3 - ph * 1.9)) * (u_windTuning0.w * gustWave * tipW);
            float dx = flt + jit;
            vec3 lp = vec3(a_pos_ao.x * pC * 11.2 + sway + dx + bPush.x * hNorm,
                           a_pos_ao.y * pH + (flt * 0.38 + jit * 0.65),
                           a_pos_ao.z * pC * 11.2 + dx * 0.58 + bPush.y * hNorm);
            vec3 ln = a_norm_rough.xyz;
            if (fallAng > 0.005) {
                float cf = cos(fallAng), sf = sin(fallAng);
                lp = vec3(lp.x, lp.y * cf - lp.z * sf, lp.y * sf + lp.z * cf);
                ln = vec3(ln.x, ln.y * cf - ln.z * sf, ln.y * sf + ln.z * cf);
            }
            worldPos = a_inst.xyz + vec3(lp.x * c - lp.z * s, lp.y, lp.x * s + lp.z * c);
            worldNorm = normalize(vec3(ln.x * c - ln.z * s, ln.y, ln.x * s + ln.z * c));
            baseCol = fetchBiome(4);
            farOut = length(u_camPos - worldPos);
        } else if (matId > 16.5) {
            // 0-19.5m Real 3D Tapered Fluted Bark Trunk + Root Buttresses + Branches + Fall Tilt
            // Keep the trunk, limb roots and sprays on the same animated axis.
            float f = clamp(a_pos_ao.y, 0.0, 1.0), h = a_pos_ao.y * pH;
            float sway = sin(a_pos_ao.y * 3.2 + pSeed + u_time * 0.9 * u_windMul) * (0.09 + touchTremor) * f * f + bShudder * f + lean * h;
            vec3 lp = vec3(a_pos_ao.x * trunkScale + sway + bPush.x * f, h, a_pos_ao.z * trunkScale + bPush.y * f);
            vec3 ln = a_norm_rough.xyz;
            if (fallAng > 0.005) {
                float cf = cos(fallAng), sf = sin(fallAng);
                lp = vec3(lp.x, lp.y * cf - lp.z * sf, lp.y * sf + lp.z * cf);
                ln = vec3(ln.x, ln.y * cf - ln.z * sf, ln.y * sf + ln.z * cf);
            }
            worldPos = a_inst.xyz + vec3(lp.x * c - lp.z * s, lp.y, lp.x * s + lp.z * c);
            worldNorm = normalize(vec3(ln.x * c - ln.z * s, ln.y, ln.x * s + ln.z * c));
            matId = 0.0; vRough = 0.84;
            float isBirch = step(0.64, fract(pSeed * 1.37));
            baseCol = mix(mix(fetchBiome(0), fetchBiome(1), smoothstep(0.18, 0.80, f)), vec3(0.84, 0.82, 0.80), isBirch);
        } else {
            float scl = pC > 0.05 ? pC : 1.0;
            vec3 lp = a_pos_ao.xyz * scl;
            worldPos = a_inst.xyz + vec3(lp.x * c - lp.z * s, lp.y, lp.x * s + lp.z * c);
            worldNorm = normalize(vec3(a_norm_rough.x * c - a_norm_rough.z * s, a_norm_rough.y, a_norm_rough.x * s + a_norm_rough.z * c));
            if (matId < 1.5) baseCol = fetchBiome(2);
            else if (matId > 7.5 && matId < 8.5) baseCol = fetchBiome(5);
            else if (matId > 8.5 && matId < 9.5) baseCol = fetchBiome(6);
            else if (matId > 10.5 && matId < 11.5) baseCol = fetchBiome(8);
            else if (matId > 13.5 && matId < 14.5) baseCol = vec3(1.0, 0.48, 0.10);
            else if (matId > 14.5) baseCol = vec3(0.08, 0.24, 0.28);
        }
        aboveGround = max(0.0, worldPos.y - a_inst.y);
    }

    vec3 viewDir = normalize(worldPos - u_camPos);
    v_norm_ao = vec4(worldNorm, vAO);
    v_col_rough = vec4(baseCol, vRough);
    // Water has its own albedo and roughness. Interpolate slowly varying light
    // here to leave two reflection samples and one noise sample in the fragment.
    if (matId == 15.0 || u_passMode < 0.5) {
        vec2 pos = worldPos.xz;
        vec2 tile = vec2(0);
        vec4 spec = u_casc0, prev = u_cascPrev0;
        float layer = u_cascSlot.x;
        if (u_passMode < 0.5 || any(greaterThan(abs((pos-spec.xy)*spec.zw-0.5),vec2(0.45)))) {
            tile.x = 0.5; spec = u_casc1; prev = u_cascPrev1; layer = u_cascSlot.y;
            if (any(greaterThan(abs((pos-spec.xy)*spec.zw-0.5),vec2(0.45)))) {
                tile = vec2(0,0.5); spec = u_casc2; prev = u_cascPrev2; layer = u_cascSlot.z;
                if (any(greaterThan(abs((pos-spec.xy)*spec.zw-0.5),vec2(0.45)))) {
                    tile.x = 0.5; spec = u_casc3; prev = u_cascPrev3; layer = u_cascSlot.w;
                }
            }
        }
        vec2 curUV = tile + clamp((pos-spec.xy)*spec.zw*0.5,0.002,0.498);
        v_col_rough = textureLod(u_casc3d,vec3(curUV,layer),0.0);
        if (prev.w < 0.998) {
            vec2 oldUV = tile + clamp((pos-prev.xy)*prev.z*0.5,0.002,0.498);
            v_col_rough = mix(textureLod(u_casc3d,vec3(oldUV,4.0-layer),0.0),v_col_rough,prev.w);
        }
        // Snow UVs are linear world coordinates and terrain roughness is constant.
        // Reuse these components for the coarser grid instead of adding varyings.
        if (u_passMode < 0.5) {
            uv = v_col_rough.rg;
            aboveGround = v_col_rough.a;
            v_col_rough = vec4(baseCol, v_col_rough.b);
        }
    }
    if (u_furShell > 0.01 && (u_passMode > 3.5 && u_passMode < 4.5 || u_passMode > 5.5)) {
        float fm = (matId > 9.5 && matId < 10.5)
            ? smoothstep(-0.35, 0.15, sssWet) * (1.0 - smoothstep(0.72, 0.90, sssWet))
            : ((matId > 5.5 && matId < 6.5) ? (1.0 - smoothstep(0.20, 0.44, clamp(sssWet * 0.5 + 0.5, 0.0, 1.0))) : 0.0);
        float shThick = (matId > 5.5 && matId < 6.5) ? 0.055 : 0.026;
        float droop = (matId > 5.5 && matId < 6.5) ? 0.024 : 0.010;
        worldPos += worldNorm * (u_furShell * shThick * fm);
        worldPos.y -= (u_furShell * u_furShell) * droop * fm;
        v_norm_ao.w *= mix(0.68, 1.0, u_furShell);
    }
    v_uv_mat = vec4(uv, matId, sssWet);
    v_fog_sh = vec4(evalSkyScatterColor(viewDir), farOut);
    v_world_tile = vec4(worldPos, aboveGround);
    gl_Position = u_viewProj * vec4(worldPos, 1.0);
}
)";

// Native GLSL ES 3.00 Opaque HSR World Fragment Shader (<= 3 Taps, Native mediump, Specular AA, POM-Lite, CASCADED_3D, Hero Shadow!)
inline constexpr const char* kFS_World = R"(#version 300 es
uniform highp float u_passMode;
precision mediump float;

in mediump vec4 v_norm_ao;
in mediump vec4 v_col_rough;
in highp   vec4 v_uv_mat;
in mediump vec4 v_fog_sh;
in highp   vec4 v_world_tile;

uniform highp vec3 u_camPos;
uniform highp vec2 u_originXZ;
uniform highp vec2 u_lutPhase;
uniform mediump vec3 u_sunDir;
uniform mediump vec3 u_sunCol;
uniform mediump vec3 u_shSky;
uniform mediump vec3 u_shGround;
uniform mediump vec3 u_shBounce;
uniform mediump float u_furShell;
uniform highp mat4 u_lightVP;
uniform highp vec4 u_casc0, u_casc1, u_casc2, u_casc3;
uniform highp vec4 u_cascPrev0, u_cascPrev1, u_cascPrev2, u_cascPrev3;
uniform mediump vec4 u_cascSlot;
uniform highp vec4 u_reflBounds;
uniform highp mat4 u_reflVP, u_reflPrevVP;
uniform mediump float u_reflMix;
uniform mediump sampler2D u_reflHistory;
uniform mediump float u_reflPlaneY;
uniform mediump float u_reflFade;
uniform highp vec4 u_splashes[4];           // xyz=origin-rel splash center, w=amplitude
uniform highp vec4 u_splashAge;             // per-slot wave age in seconds (0..2.5s)
uniform highp vec4 u_cellLightsPos[4];      // Room/Cell Local Lights (up to 4 dynamic lights!)
uniform mediump vec4 u_cellLightsCol[4];    // (.rgb, mode: >1.5 flashlight spotlight)
uniform int u_cellLightCount;
uniform mediump vec3 u_flashDir;
uniform mediump vec2 u_windOffset;
uniform mediump vec4 u_weatherVec;          // (cloudCover, wetness, fogStart, fogEnd)
uniform mediump vec4 u_coldSnap;            // (frostVignette, snowAccum, lightGlare, frozenRiverAmt)
uniform mediump float u_exposure;
uniform mediump float u_pomOn;
uniform mediump float u_simplePass;
uniform mediump float u_lodScale;
uniform highp float u_time;
uniform mediump vec4 u_aoTuning0; // x=vertex, y=cavity, z=canopy, w=canopy_floor
uniform mediump vec4 u_aoTuning1; // x=bounce, y=decal

// STRICT <= 3 TEXTURE TAPS ON ANY PIXEL PATH!
uniform mediump sampler2DArray u_pbrArray;
uniform mediump sampler2DArray u_casc3d;    // RGB = True 2-bounce colored GI, A = 8-bit SunVis
uniform mediump sampler2D      u_noiseLut;
uniform mediump sampler2D      u_reflMap;
uniform mediump sampler2DShadow u_heroShadow;

layout(location = 0) out mediump vec4 fragColor;

mediump vec4 sampleCasc3D(highp vec2 xz, highp float aboveY, bool doBlend) {
    highp float halfPx = 0.5 / 256.0;
    highp vec2 r0 = (xz - u_casc0.xy) * u_casc0.zw;
    highp vec2 qOff = vec2(0.0);
    highp vec2 curR = r0;
    highp vec4 prevSpec = u_cascPrev0;
    mediump float curBase = u_cascSlot.x;
    mediump float sl = 0.0;
    bool quick0 = (float(aboveY) <= 0.35 && max(abs(r0.x - 0.5), abs(r0.y - 0.5)) < 0.22);
    if (!quick0) {
        // Smooth sub-pixel IGN dithering (zero 0.33m discrete ground grid checker squares!)
        // Anchor cascade transitions to the ground, including the reflected view.
        highp vec2 cell = floor((xz + u_originXZ) * 8.0);
        mediump float worldDith = fract(52.9829189 * fract(dot(cell, vec2(0.06711056, 0.00583715))));
        mediump float dMix = 0.08 + worldDith * 0.84;
        mediump float aY = float(aboveY);
        mediump float rawSlice = (aY <= 0.4) ? 0.0
            : ((aY < 1.8) ? (aY - 0.4) / 1.4
            : ((aY < 4.8) ? 1.0 + (aY - 1.8) / 3.0
            : clamp(2.0 + (aY - 4.8) / 6.0, 2.0, 3.0)));
        mediump float sliceF = (aY < 0.25) ? 0.0 : clamp(rawSlice + (worldDith - 0.5) * 0.55, 0.0, 3.0);
        sl = floor(sliceF + 0.5);
        mediump float w0 = 1.0 - smoothstep(0.44, 0.96, float(max(abs(r0.x - 0.5), abs(r0.y - 0.5))) * 2.0);
        if (!(w0 >= 0.999 || w0 > dMix)) {
            highp vec2 r1 = (xz - u_casc1.xy) * u_casc1.zw;
            mediump float w1 = 1.0 - smoothstep(0.44, 0.96, float(max(abs(r1.x - 0.5), abs(r1.y - 0.5))) * 2.0);
            if (w1 >= 0.999 || w1 > dMix) {
                qOff = vec2(0.5, 0.0); curR = r1; prevSpec = u_cascPrev1; curBase = u_cascSlot.y;
            } else {
                highp vec2 r2 = (xz - u_casc2.xy) * u_casc2.zw;
                mediump float w2 = 1.0 - smoothstep(0.44, 0.96, float(max(abs(r2.x - 0.5), abs(r2.y - 0.5))) * 2.0);
                if (w2 >= 0.999 || w2 > dMix) {
                    qOff = vec2(0.0, 0.5); curR = r2; prevSpec = u_cascPrev2; curBase = u_cascSlot.z;
                } else {
                    qOff = vec2(0.5, 0.5); curR = (xz - u_casc3.xy) * u_casc3.zw; prevSpec = u_cascPrev3; curBase = u_cascSlot.w;
                }
            }
        }
    }
    mediump vec4 curW = textureLod(u_casc3d, vec3(qOff + clamp(curR * 0.5, vec2(halfPx), vec2(0.5 - halfPx)), sl + curBase), 0.0);
    mediump vec4 outW = curW;
    if (doBlend && prevSpec.w < 0.998) {
        highp vec2 pR = (xz - prevSpec.xy) * prevSpec.z;
        mediump vec4 prevW = textureLod(u_casc3d, vec3(qOff + clamp(pR * 0.5, vec2(halfPx), vec2(0.5 - halfPx)), sl + (4.0 - curBase)), 0.0);
        outW = mix(prevW, curW, float(prevSpec.w));
    }
    return outW;
}

mediump vec3 evalSkyForestIBL(mediump vec3 r, mediump float a2) {
    mediump float up = clamp(r.y, -0.2, 1.0);
    mediump vec3 sky = mix(u_shBounce * 1.15, u_shSky * 1.55, smoothstep(-0.15, 0.55, up));
    mediump float sunLobe = max(dot(r, u_sunDir), 0.0);
    return sky + u_sunCol * ((sunLobe * sunLobe) * mix(0.65, 0.06, a2));
}

void main() {
    mediump float matId = float(v_uv_mat.z);
    if (u_furShell > 0.01) {
        mediump float dCamS = length(u_camPos - v_world_tile.xyz);
        mediump float fmF = (matId > 9.5 && matId < 10.5)
            ? smoothstep(-0.35, 0.15, float(v_uv_mat.w)) * (1.0 - smoothstep(0.72, 0.90, float(v_uv_mat.w)))
            : ((matId > 5.5 && matId < 6.5 && float(v_uv_mat.w) < -0.15) ? 1.0 : 0.0);
        if (fmF < 0.04 || dCamS > 14.0) discard;
        // Anti-moiré jittered hair-cone shell texturing
        mediump float density = (matId > 5.5 && matId < 6.5) ? 42.0 : 34.0;
        mediump vec2 fuv = v_uv_mat.xy * density;
        mediump vec2 fid = floor(fuv);
        mediump vec2 localUV = fract(fuv) * 2.0 - 1.0;
        mediump float randH = fract(sin(dot(fid, vec2(127.1, 311.7))) * 43758.5453);
        mediump float randJ = fract(sin(dot(fid, vec2(269.5, 183.3))) * 43758.5453);
        localUV += vec2(randH - 0.5, randJ - 0.5) * 0.45;
        mediump float distFade = 1.0 - smoothstep(8.0, 14.0, dCamS);
        mediump float hairH = mix(0.18, 1.0, randH) * distFade * fmF;
        mediump float coneRad = 1.20 * (1.0 - u_furShell * 0.85);
        if (u_furShell > hairH || length(localUV) > coneRad) discard;
    }
    if (matId >= 11.5 && matId < 12.5) {
        // 4 crisp undulating mountain ridge rims clearly visible inside & above golden/blue horizon fog (early exit!)
        mediump vec3 Vh = normalize(u_camPos - v_world_tile.xyz);
        mediump float stormFog = 1.0 - smoothstep(90.0, 260.0, u_weatherVec.w);
        mediump float bandT = clamp(0.16 + v_col_rough.a * 0.68 + stormFog * 0.42, 0.16, 0.94);
        bandT = mix(bandT, 1.0, v_fog_sh.w);
        mediump float crest = smoothstep(-5.0, 24.0, float(v_world_tile.y)) * v_norm_ao.w;
        mediump vec3 ridgeTone = mix(vec3(0.16, 0.22, 0.34) * (u_shSky * 1.12 + 0.16), u_shSky * 0.78 + u_shBounce * 0.30, crest * 0.55);
        mediump float sunV = max(dot(-Vh, u_sunDir), 0.0);
        ridgeTone += u_sunCol * ((sunV * sunV * sunV) * 0.22 * crest);
        mediump vec3 ridgeAir = u_weatherVec.z < 4.0 ? u_shSky * 0.72 + vec3(0.012,0.020,0.033) : v_fog_sh.rgb;
        if (v_col_rough.a < 0.0) {
            // Use the same exposure and weather as the mountains, with a frosted crown.
            mediump float bough = fract(v_uv_mat.y + abs(v_uv_mat.x)*0.48);
            ridgeTone = (u_shSky * 0.48 + u_sunCol * 0.044) * (0.18 + 0.85*bough*bough);
            mediump float haze = smoothstep(u_weatherVec.z, u_weatherVec.w, length(u_camPos - v_world_tile.xyz));
            mediump float root = 1.0 - smoothstep(0.36, 0.68, v_norm_ao.w);
            bandT = mix(max(-v_col_rough.a, haze * 0.88), 1.0, root * (0.42 + 0.58*v_fog_sh.w));
            if (u_weatherVec.z < 4.0) bandT = max(bandT, haze);
        }
        mediump vec3 rLin = mix(ridgeTone, ridgeAir, bandT) * (u_exposure * 0.78);
        mediump vec3 rTon = (rLin * (2.51 * rLin + 0.03)) / (rLin * (2.43 * rLin + 0.59) + 0.14);
        fragColor = vec4(sqrt(max(rTon, 0.0)), 1.0);
        return;
    }

    // Squared distances beyond 256 m overflow fp16 and reset distance fog.
    highp vec3 camDelta = u_camPos - v_world_tile.xyz;
    highp float invD = inversesqrt(max(dot(camDelta, camDelta), 0.0001));
    mediump vec3 V = camDelta * invD;
    mediump float pixDist = dot(camDelta, V);

    mediump float weight = abs(v_uv_mat.w);
    // Tagged windows and lanterns emit their own light. No material, cascade or PCF lookup.
    if (abs(matId - 14.0) < 0.5) {
        mediump vec3 glassRGB;
        if (weight > 0.60 && weight < 0.70) {
            mediump vec2 paneUV = abs(v_uv_mat.xy - 0.5);
            mediump float edge = max(paneUV.x, paneUV.y);
            mediump float frameFade = 1.0 - smoothstep(42.0, 95.0, pixDist);
            mediump float frame = max(smoothstep(0.422, 0.465, edge),
                                      1.0 - smoothstep(0.011, 0.030, min(paneUV.x, paneUV.y))) * frameFade;
            mediump vec2 offset = v_uv_mat.xy - vec2(0.40, 0.34);
            mediump float glass = max(0.0, 1.0 - dot(offset, offset) * 2.1);
            glassRGB = mix(vec3(0.28, 0.096, 0.025), vec3(1.10, 0.49, 0.195), glass * glass);
            glassRGB = mix(glassRGB, vec3(0.075, 0.052, 0.038), frame) * 1.48;
        } else if (weight > 0.32 && weight < 0.40) {
            mediump vec2 uv = abs(v_uv_mat.xy);
            mediump float frame = smoothstep(0.68, 0.82, max(uv.x, uv.y)) * (1.0 - smoothstep(42.0, 95.0, pixDist));
            // Zero-cost animated torch/lantern flame flicker (dancing yellow-white core + warm orange lick)
            mediump float phase = float(v_world_tile.x) * 3.7 + float(v_world_tile.z) * 5.3;
            mediump float flick = 0.86 + 0.14 * sin(u_time * 11.5 + phase) + 0.08 * sin(u_time * 23.0 + phase * 1.9);
            mediump float sway = sin(u_time * 9.0 + phase) * 0.10 * (v_uv_mat.y + 0.5);
            mediump float core = clamp(1.0 - length(vec2(v_uv_mat.x - sway, v_uv_mat.y + 0.12) * vec2(1.4, 1.0)), 0.0, 1.0);
            mediump vec3 fireRGB = mix(vec3(1.55, 0.52, 0.08), vec3(2.85, 1.85, 0.55), core * core) * flick;
            glassRGB = mix(fireRGB, vec3(0.075, 0.052, 0.038), frame) * 1.32;
        } else {
            glassRGB = vec3(2.85, 0.96, 0.16) * (0.85 + 0.15 * sin(u_time * 9.0 + float(v_world_tile.x) * 5.0));
        }
        mediump float fDist = smoothstep(u_weatherVec.z, u_weatherVec.w, pixDist);
        mediump float nearMist = clamp(pixDist * 0.021 - 0.18, 0.0, 1.0) * clamp(0.42 - float(v_world_tile.y) * 0.023, 0.10, 0.42);
        mediump float fogAmt = mix(nearMist, 1.0, fDist);
        mediump vec3 air = (u_weatherVec.z < 4.0) ? (u_shSky * 0.72 + vec3(0.012, 0.020, 0.033)) : v_fog_sh.rgb;
        mediump vec3 c = mix(glassRGB, air, fogAmt) * (u_exposure * 0.78);
        c = c * (2.51 * c + 0.03) / (c * (2.43 * c + 0.59) + 0.14);
        fragColor = vec4(sqrt(max(c, 0.0)), 1.0);
        return;
    }

    mediump float isWaterMirror = (matId >= 14.5) ? 1.0 : 0.0;
    mediump float ign = fract(52.9829189 * fract(dot(gl_FragCoord.xy, vec2(0.06711056, 0.00583715))));
    mediump vec3 Nm = normalize(v_norm_ao.xyz);

    mediump vec4 pbr = vec4(0.5, 0.2, 0.5, 0.5);
    // One cascade selection for all opaque and water paths. Keep a lookup free
    // for the hero shadow on close surfaces, or the planar map on water.
    bool blendCascades = isWaterMirror < 0.5 && (u_simplePass > 0.5 || pixDist >= 34.0);
    mediump vec4 wmap;
    if (isWaterMirror > 0.5) {
        wmap = v_col_rough;
    } else if (u_passMode < 0.5) {
        // Continuous overlap instead of choosing a different grid per pixel.
        highp vec2 r = (v_world_tile.xz-u_casc0.xy)*u_casc0.zw;
        mediump float edge = max(abs(r.x-0.5), abs(r.y-0.5));
        wmap = vec4(v_uv_mat.xy,v_col_rough.a,v_world_tile.w);
        if (edge < 0.28) {
            mediump vec4 fine = textureLod(u_casc3d,vec3(r*0.5,u_cascSlot.x),0.0);
            wmap = mix(fine,wmap,smoothstep(0.08,0.28,edge));
        }
    } else {
        wmap = sampleCasc3D(v_world_tile.xz, v_world_tile.w, blendCascades);
    }
    mediump vec4 lut = vec4(0.5, 0.5, ign, 0.5);
    mediump float heroVis = 1.0;
    mediump float heroMask = 0.0;
    mediump float reliefVis = 1.0;
    mediump vec3 localReflCol = vec3(0.0);
    mediump float localReflHit = 0.0;

    highp vec2 pUV = (matId > 7.5 && matId < 8.5)
        ? vec2(v_uv_mat.x, clamp(v_uv_mat.y, 0.02, 0.98))
        : ((matId >= 1.8 && matId < 2.5) ? v_uv_mat.xy * 1.85 : v_uv_mat.xy);
    // Rotate the snow tile off the terrain grid. Stretch timber along its grain.
    if (u_passMode < 0.5) pUV = mat2(0.62, 0.24, -0.24, 0.62) * (v_world_tile.xz + u_originXZ);
    else if (matId > 8.5 && matId < 9.5)
        pUV *= (weight > 0.24 && weight < 0.33) ? vec2(0.21, 2.45) : vec2(1.45, 0.28);

    mediump float waterRimIce = 0.0;
    mediump float waveGlint = 0.0;
    mediump float waveH = 0.5;
    mediump float caustic = 0.0;
    if (isWaterMirror > 0.5) {
        // Tap 1: flowing river ripple normals.
        highp vec2 flowUV1 = v_world_tile.xz * 0.21 + vec2(-u_time * 0.14, u_time * 0.045);
        mediump vec4 wn = texture(u_noiseLut, flowUV1);
        waveH = wn.r * 0.46 + wn.g * 0.24 + wn.b * 0.18 + wn.a * 0.12;
        // A narrow moving ridge in the existing ripple field, attenuated by depth.
        caustic = max(0.0, 1.0 - 9.0 * abs(wn.r - wn.g));
        mediump float splashFoam = 0.0;
        for (int si = 0; si < 4; ++si) {
            highp vec4 spw = u_splashes[si];
            if (spw.w > 0.04) {
                mediump float age = clamp(float(si == 0 ? u_splashAge.x : (si == 1 ? u_splashAge.y : (si == 2 ? u_splashAge.z : u_splashAge.w))), 0.0, 2.4);
                mediump float spD = length(v_world_tile.xz - spw.xz);
                mediump float rFront = 0.20 + age * 2.05;
                mediump float pW = 0.30 + age * 0.26;
                mediump float packet = exp(-pow((spD - rFront) / pW, 2.0) * 3.8);
                mediump float centerChurn = exp(-spD * 3.2) * exp(-age * 3.5);
                mediump float amp = clamp(float(spw.w), 0.0, 1.5);
                mediump float crest = cos((spD - rFront) * 17.5) * packet * exp(-age * 0.75);
                waveH += (crest * 0.38 + centerChurn * sin(float(u_time) * 16.0 - spD * 14.0) * 0.22) * amp;
                splashFoam = max(splashFoam, (centerChurn * 0.42 + max(0.0, crest) * 0.18 * (1.0 - age * 0.45)) * min(amp, 1.1));
            }
        }
        if (u_weatherVec.y > 0.25 && pixDist < 22.0) {
            highp vec2 rc = floor(v_world_tile.xz * 2.1);
            highp vec2 rf = fract(v_world_tile.xz * 2.1) - 0.5;
            highp float rh = fract(sin(dot(rc, vec2(127.1, 311.7))) * 43758.5453);
            highp float rt = fract(u_time * 1.85 + rh * 7.0);
            mediump float rr = length(rf - vec2(fract(rh * 13.7) - 0.5, fract(rh * 29.3) - 0.5) * 0.32);
            mediump float rainFade = (1.0 - smoothstep(5.0, 22.0, pixDist)) * clamp((u_weatherVec.y - 0.25) * 1.4, 0.0, 1.0);
            waveH += cos((rr - rt * 0.48) * 32.0) * exp(-pow((rr - rt * 0.48) / 0.11, 2.0)) * (1.0 - rt) * rainFade * 0.20;
        }
        mediump float rippleStr = mix(0.24, 0.06, smoothstep(8.0, 58.0, pixDist));
        Nm = normalize(vec3(-float(dFdx(waveH)) * rippleStr, 1.0, -float(dFdy(waveH)) * rippleStr));
        waterRimIce = max((1.0 - smoothstep(0.015, 0.11, abs(v_uv_mat.w))) * smoothstep(0.32, 0.78, wn.r * 0.65 + wn.g * 0.45), clamp(splashFoam, 0.0, 0.42));
        mediump vec3 glintN = normalize(vec3(Nm.x * 1.4, 1.0, Nm.z * 1.4));
        mediump float ndg = max(dot(normalize(V + u_sunDir), glintN), 0.0);
        mediump float gl2 = ndg * ndg; mediump float gl8 = gl2 * gl2; gl8 = gl8 * gl8;
        waveGlint = (gl8 * gl8 * gl8 * gl8) * wmap.a;

        // Reproject both mirror frames at the same surface point before decoding.
        if (u_reflPlaneY > -500.0) {
            highp vec4 rp = u_reflVP * vec4(v_world_tile.xyz, 1.0);
            if (rp.w > 0.02) {
                highp vec2 baseUV = (rp.xy / rp.w) * 0.5 + 0.5;
                mediump float distScale = mix(0.019, 0.006, smoothstep(8.0, 58.0, pixDist));
                highp vec2 suv = clamp(baseUV + vec2(Nm.x, Nm.z * 1.25) * distScale + (ign - 0.5) * vec2(0.0022, 0.0040), vec2(0.004), vec2(0.996));
                mediump vec3 rSrgb = textureLod(u_reflMap, suv, 0.0).rgb;
                if (u_reflMix < 1.0) {
                    highp vec4 old = u_reflPrevVP * vec4(v_world_tile.xyz, 1.0);
                    highp vec2 oldUV = old.xy / max(old.w,0.02) * 0.5 + 0.5 + (suv-baseUV);
                    highp vec2 margin = min(oldUV, 1.0-oldUV);
                    mediump float valid = smoothstep(0.0,0.045,min(margin.x,margin.y)) * step(0.02,old.w);
                    mediump vec3 history = textureLod(u_reflHistory,oldUV,0.0).rgb;
                    rSrgb = mix(rSrgb,history,(1.0-u_reflMix)*valid);
                }
                rSrgb *= rSrgb; // Decode fast gamma-2.0 back to linear ACES before closed-form inverse!
                // Closed-form inverse ACES recovers pre-tonemap linear HDR brightness without double-crush!
                mediump vec3 acA = max(vec3(0.08), vec3(2.51) - 2.43 * rSrgb);
                mediump vec3 acB = vec3(0.03) - 0.59 * rSrgb;
                mediump vec3 rLin = (-acB + sqrt(max(vec3(0.0), acB * acB + acA * (0.56 * rSrgb)))) / (2.0 * acA);
                localReflCol = rLin / max(0.20, u_exposure * 0.78);
                mediump float edgeFade = smoothstep(0.0, 0.08, float(baseUV.x)) * (1.0 - smoothstep(0.92, 1.0, float(baseUV.x)))
                                       * smoothstep(0.0, 0.10, float(baseUV.y)) * (1.0 - smoothstep(0.90, 1.0, float(baseUV.y)));
                mediump float planeMatch = 1.0 - smoothstep(0.45, 1.85, abs(float(v_world_tile.y) - u_reflPlaneY));
                mediump float pixReflFade = 1.0 - smoothstep(88.0, 138.0, pixDist);
                localReflHit = edgeFade * planeMatch * pixReflFade * u_reflFade;
            }
        } else {
            mediump vec3 rDir = reflect(-V, Nm);
            highp vec3 p1 = v_world_tile.xyz + rDir * 4.0;
            mediump vec4 r1 = textureLod(u_reflMap, (p1.xz - u_reflBounds.xy) * u_reflBounds.zw, 0.0);
            localReflCol = r1.rgb * r1.rgb * (u_shSky * 1.45 + u_sunCol * 0.65);
            localReflHit = clamp((r1.a * 48.0 - 8.0 - v_world_tile.y) * 0.28, 0.0, 1.0);
        }
    } else if (u_simplePass <= 0.5 && pixDist < 34.0) {
        mediump float layerIdx = ((matId >= 12.5 && matId < 13.5) || (matId > 5.5 && matId < 6.5) || (matId > 8.5 && matId < 9.5)) ? 0.0 : clamp(matId, 0.0, 11.0);
        // One packed relief sample leaves two lookups for cascade and hero shadow.
        pbr = texture(u_pbrArray, vec3(pUV, layerIdx));
        if (u_pomOn > 0.5 && (matId < 1.5 || (matId > 2.6 && matId < 3.5) || (matId > 8.5 && matId < 9.5))) {
            mediump float relief = 1.0 - smoothstep(6.0, 12.0, pixDist);
            pbr.ba = clamp((pbr.ba - 0.5) * (1.0 + 0.35 * relief) + 0.5, 0.0, 1.0);
            reliefVis -= relief * max(0.5 - pbr.r, 0.0) * 0.56;
        }
        highp vec4 sc = u_lightVP * vec4(v_world_tile.xyz, 1.0);
        highp vec3 sp = sc.xyz / sc.w * 0.5 + 0.5;
        // Receiver bias calibrated for GL_DEPTH_COMPONENT16 over 96 m depth range.
        sp.z -= 0.00055 + 0.00095 * (1.0 - abs(dot(Nm, u_sunDir)));
        mediump float shRaw = (sp.x > 0.01 && sp.x < 0.99 && sp.y > 0.01 && sp.y < 0.99 && sp.z < 0.99)
            ? texture(u_heroShadow, sp) : 1.0;
        mediump float edgeW = smoothstep(0.01, 0.08, min(min(sp.x, 1.0 - sp.x), min(sp.y, 1.0 - sp.y))) * (1.0 - smoothstep(26.0, 34.0, pixDist));
        heroVis = mix(1.0, shRaw, 0.88);
        heroMask = edgeW;
    } else if (u_simplePass <= 0.5) {
        mediump float wave = 0.5 + 0.28 * sin(float(v_world_tile.x) * 0.085 + float(u_lutPhase.x) * 6.28318) * cos(float(v_world_tile.z) * 0.085 + float(u_lutPhase.y) * 6.28318);
        lut = vec4((pixDist < 52.0) ? mix(0.5, wave, smoothstep(15.0, 24.0, pixDist)) : 0.5);
        if (!(matId > 7.5 && matId < 8.5)) {
            mediump float layerIdx = ((matId >= 12.5 && matId < 13.5) || (matId > 5.5 && matId < 6.5) || (matId > 8.5 && matId < 9.5)) ? 0.0 : clamp(matId, 0.0, 11.0);
            pbr = texture(u_pbrArray, vec3(pUV, layerIdx));
        }
    }

    mediump vec3 N;
    if (matId >= 12.5 && matId < 13.5) {
        mediump float u = clamp(v_uv_mat.x * 2.0 - 1.0, -1.0, 1.0);
        mediump float nz = sqrt(max(1.0 - u * u, 0.001));
        Nm = normalize(Nm * u + V * nz);
        N = normalize(Nm + normalize(v_norm_ao.xyz) * ((pbr.b * 2.0 - 1.0) * 0.95));
    } else if (u_simplePass > 0.5 || pixDist > 52.0 || (matId > 7.5 && matId < 8.5)) {
        N = Nm;
    } else {
        mediump vec3 Ts = normalize(abs(Nm.y) > 0.7 ? cross(Nm, vec3(0,0,1)) : cross(vec3(0,1,0), Nm));
        mediump vec3 Bs = cross(Nm, Ts);
        mediump float nStr = (isWaterMirror > 0.5) ? 0.03 : ((matId > 1.5 && matId < 2.5) ? 1.05 : ((matId > 2.6 && matId < 3.5) ? 0.37 : ((matId > 8.5 && matId < 9.5) ? 0.28 : 0.90)));
        mediump vec2 nxy = (pbr.ba * 2.0 - 1.0) * nStr;
        N = normalize(Nm + Ts * nxy.x + Bs * nxy.y);
    }

    mediump float wetSign = step(0.0, -v_uv_mat.w);
    mediump float isMetal = (matId > 10.5 && matId < 11.5) ? 1.0 : 0.0;
    mediump float isFoliage = ((matId >= 1.8 && matId < 2.5) || (matId >= 7.5 && matId < 8.5)) ? 1.0 : 0.0;
    mediump vec3 localGlow = vec3(0.0);

    mediump vec3 albedo = v_col_rough.rgb * mix(0.88, 1.14, pbr.r);
    if (matId < 0.5) {
        // Multi-species birch bark (chalk white + horizontal lenticels + dark base fissure) & windward clinging snow + soft root snow collar!
        mediump float birchT = smoothstep(0.60, 0.76, v_col_rough.r);
        mediump float barkH = float(v_world_tile.w);
        mediump float lenticel = smoothstep(0.55, 0.88, sin(v_uv_mat.y * 5.2 + sin(v_uv_mat.x * 3.1) * 1.4)) * smoothstep(0.20, 0.82, pbr.r);
        mediump float baseRot = 1.0 - smoothstep(0.18, 1.25, barkH);
        mediump vec3 birchCol = mix(vec3(0.78, 0.77, 0.76) * (0.82 + 0.20 * pbr.r), vec3(0.18, 0.16, 0.15), max(lenticel * 0.65, baseRot * (0.40 + 0.45 * (1.0 - pbr.r))));
        albedo = mix(albedo, birchCol, birchT);
        mediump float snowSide = smoothstep(0.12, 0.72, dot(Nm.xz, vec2(-0.72, 0.48)) + pbr.r * 0.48 - abs(Nm.y) * 0.25);
        mediump float collarSnow = 1.0 - smoothstep(0.04, 0.34, barkH);
        mediump float plaster = clamp(max(snowSide * 0.72 * pbr.r, collarSnow * 0.88), 0.0, 0.90);
        albedo = mix(albedo, vec3(0.84, 0.90, 0.98), plaster);
    } else if (matId > 0.5 && matId < 1.5) {
        // Granite boulder with balanced mossy crevices, pillowy snow-cap, & soft snow-skirt grounding!
        mediump float mossM = clamp((0.42 - pbr.r) * 1.4, 0.0, 0.48) * smoothstep(-0.2, 0.5, Nm.y);
        albedo = mix(albedo, vec3(0.22, 0.29, 0.18), mossM);
        // Only boulders carry a baked cap weight. Keep vertical foundation stones bare.
        mediump float rockCap = smoothstep(0.22, 0.48, weight + (pbr.r - 0.5) * 0.46);
        mediump float skirtSnow = 1.0 - smoothstep(0.035, 0.24, float(v_world_tile.w));
        mediump float cover = max(rockCap, skirtSnow * 0.91);
        albedo = mix(albedo, vec3(0.83, 0.89, 0.97), cover);
        N = normalize(mix(N, Nm + vec3(0.0, 0.36, 0.0), cover));
        // Let snow fill the granite cavities and soften the exposed rock texture.
        pbr.rg = mix(pbr.rg, vec2(0.85, 0.86), cover);
    } else if (matId > 2.6 && matId < 3.5) {
        highp vec2 gXZ = v_world_tile.xz + u_originXZ;
        albedo = v_col_rough.rgb * mix(vec3(0.77, 0.84, 0.94), vec3(1.10, 1.09, 1.06), pbr.r);
        mediump float scree = clamp((0.80 - Nm.y) * 4.5, 0.0, 0.76) * (0.45 + 0.55 * pbr.r);
        albedo = mix(albedo, vec3(0.24, 0.22, 0.28), scree * (1.0 - wetSign * 0.5));
        // Continuous sculpted snow trail & dual compressed boot-rut relief from bridge through clearing!
        mediump float dPath = float(gXZ.x - v_fog_sh.w);
        bool crossLane = false;
        if (gXZ.y < -36.0 && abs(gXZ.x-4.0) < 34.0) {
            mediump float lane = float(gXZ.y + (gXZ.y < -89.0 ? 103.0 : 75.0));
            crossLane = abs(lane) < abs(dPath);
            if (crossLane) dPath = lane;
        }
        if (u_passMode < 0.5 && abs(dPath) < 2.35 && pixDist < 74.0 && wetSign < 0.5 && gXZ.y > -113.0) {
            mediump float fade = smoothstep(0.80, 0.94, Nm.y) * (1.0 - smoothstep(34.0, 74.0, pixDist));
            mediump float x = abs(dPath) + (pbr.r - 0.5) * 0.54;
            if (gXZ.y < -5.0) {
                mediump float worn = (1.0 - smoothstep(0.86,1.83,x)) * fade;
                albedo *= mix(vec3(1.0),vec3(0.63,0.55,0.49) + pbr.r*0.24,worn);
                x *= 0.72;
            }
            mediump float rut = x - (gXZ.y < -5.0 ? 0.53 : 0.16);
            mediump float packedSnow = max(0.0, 1.0 - 10.0 * rut * rut);
            mediump float bank = max(0.0, 1.0 - 4.0 * (x - 0.88) * (x - 0.88));
            mediump float slope = (x - 0.88) * bank * 1.25 - rut * packedSnow * min(x * 9.0, 1.35);
            albedo *= 1.0 + fade * (0.12 * bank - 0.40 * packedSnow);
            mediump float tilt = sign(dPath) * slope * fade;
            N = normalize(N + (crossLane ? vec3(0,0,tilt) : vec3(tilt,0,0)));
        }
    } else if (matId >= 1.8 && matId <= 2.3) {
        mediump vec3 pineDeep = mix(vec3(0.022, 0.056, 0.030), vec3(0.082, 0.165, 0.072), pbr.r * 0.82 + 0.08);
        mediump float topSnow = smoothstep(0.24, 0.66, Nm.y) * smoothstep(0.42, 0.82, v_norm_ao.w * 0.52 + weight * 0.42 + pbr.r * 0.26);
        albedo = mix(pineDeep, vec3(0.88, 0.92, 0.98), topSnow * 0.60);
    } else if (matId >= 7.5 && matId < 8.5) {
        mediump vec3 distPine = mix(vec3(0.024, 0.060, 0.034), vec3(0.080, 0.145, 0.075), pbr.r * 0.7 + weight * 0.3);
        mediump float distSnow = smoothstep(0.28, 0.65, weight) * 0.48;
        albedo = mix(distPine, vec3(0.86, 0.91, 0.97), distSnow);
    } else if (matId > 8.5 && matId < 9.5) {
        // Rugged weathered Nordic rough-sawn pine/spruce timber + stacked log curvature & chinking grooves!
        mediump float grainT = pbr.r;
        mediump vec3 rawWood = mix(vec3(0.131, 0.094, 0.065), vec3(0.259, 0.191, 0.136), grainT);
        mediump float silverAge = smoothstep(0.28, 0.85, Nm.y) * smoothstep(0.24, 0.78, 0.35 + pbr.r * 0.65);
        albedo = mix(rawWood, vec3(0.50, 0.49, 0.46), silverAge * 0.32);
        mediump float dampBase = 1.0 - smoothstep(0.0, 0.90, float(v_world_tile.w));
        albedo *= 1.0 - 0.34 * dampBase;
        mediump float plankDust = smoothstep(0.76, 0.96, Nm.y) * smoothstep(0.45, 0.80, pbr.r) * (1.0 - dampBase);
        albedo = mix(albedo, vec3(0.84, 0.89, 0.96), plankDust * 0.30);
        if (weight > 0.46 && weight < 0.50) {
            mediump vec2 wall = v_uv_mat.xy;
            mediump float course = fract((wall.y+1.19)*3.25);
            mediump float seam = smoothstep(0.34,0.50,abs(course-0.50));
            albedo *= (1.08-0.56*seam) * mix(0.8,1.1,pbr.r);
            mediump vec2 sash = max(abs(vec2((abs(wall.x)-0.29)*7.0,wall.y))-vec2(0.52,0.64),0.0);
            mediump float spill = max(0.0,1.0-dot(sash,sash)*2.6);
            localGlow = albedo * vec3(0.92,0.38,0.12) * (spill * spill);
        }
        if (abs(Nm.y) < 0.35 && float(v_world_tile.w) > 0.26 && float(v_world_tile.w) < 2.85 && weight > 0.24 && weight < 0.33) {
            mediump vec2 wall = v_uv_mat.xy;
            mediump float course = (wall.y + 1.33) * 3.57143;
            mediump float logArc = fract(course) * 2.0 - 1.0;
            mediump float seam = smoothstep(0.81, 0.99, abs(logArc) + (pbr.r - 0.5) * 0.16);
            mediump float tone = fract(floor(course) * 0.618);
            albedo *= vec3(0.95, 1.0, 1.04) * (0.82 + 0.30 * tone);
            N = normalize(N + vec3(0.0, logArc * 0.88, 0.0));
            albedo *= mix(1.0 - 0.22 * logArc * logArc, 0.16, seam);

            // Short-range diffuse spill around the recess and the entry lantern.
            mediump vec2 edge = max(abs(wall) - vec2(0.74, 0.54), 0.0);
            mediump float spill = max(0.0, 1.0 - 4.8 * dot(edge, edge));
            mediump vec2 lamp = wall - vec2(-0.87, 0.09);
            mediump float lampFalloff = max(0.0, 1.0 - dot(lamp, lamp)) * step(0.30, weight);
            localGlow = albedo * (vec3(0.185, 0.190, 0.205) * (0.88 + 0.58 * logArc)
                        + vec3(1.0, 0.45, 0.14) * (0.88 * spill * spill + 1.85 * lampFalloff * lampFalloff));
        }
    } else if (matId > 9.5 && matId < 10.5) {
        // Realistic Caribou / Stag winter coat: silky directional hair strands + soft guard-hair tonal breakup (0 extra taps!)
        mediump float part = float(v_uv_mat.w);
        mediump float furMask = smoothstep(-0.20, 0.18, part) * (1.0 - smoothstep(0.84, 0.96, part));
        mediump float hairF = fract(sin(floor(float(v_uv_mat.x) * 340.0 + float(v_uv_mat.y) * 18.0)) * 43758.5453);
        mediump float hairComb = mix(0.86, 1.14, hairF) * (0.90 + 0.20 * sin(float(v_uv_mat.y) * 95.0 + hairF * 6.28));
        mediump vec3 coatBase = mix(vec3(0.24, 0.18, 0.13), vec3(0.50, 0.41, 0.32), clamp(Nm.y * 0.45 + 0.35, 0.0, 1.0)) * (0.90 + 0.14 * pbr.r) * mix(1.0, hairComb, furMask);
        mediump vec3 darkHoof = vec3(0.08, 0.07, 0.06);
        mediump vec3 ivoryRuff = mix(vec3(0.76, 0.73, 0.67), vec3(0.92, 0.90, 0.85), smoothstep(0.68, 0.96, part));
        albedo = mix(darkHoof, coatBase, smoothstep(-0.45, 0.05, part));
        albedo = mix(albedo, ivoryRuff, smoothstep(0.52, 0.85, part));
        if (pixDist < 36.0 && furMask > 0.05) {
            mediump float furFade = (1.0 - smoothstep(14.0, 36.0, pixDist)) * furMask;
            mediump float furStrand = sin(float(v_uv_mat.x) * 64.0 + sin(float(v_uv_mat.y) * 16.0) * 1.4) * 0.5
                                    + sin(float(v_uv_mat.x) * 128.0 - float(v_uv_mat.y) * 24.0) * 0.35;
            mediump float furClump = sin(float(v_uv_mat.x) * 20.0 + float(v_uv_mat.y) * 10.0) * 0.5 + 0.5;
            mediump vec3 furTang = normalize(cross(abs(N.y) < 0.85 ? vec3(0.0, 1.0, 0.0) : vec3(1.0, 0.0, 0.0), N));
            N = normalize(N + furTang * (furStrand * 0.18 * furFade) + vec3(0.0, (furClump - 0.5) * 0.11 * furFade, 0.0));
            albedo *= (1.0 + (furStrand * 0.07 + (furClump - 0.5) * 0.08) * furFade);
        }
        mediump float isEyeOrNose = 1.0 - smoothstep(-0.85, -0.58, part);
        albedo = mix(albedo, vec3(0.015, 0.015, 0.018), isEyeOrNose);
        mediump float hoofSnow = (1.0 - smoothstep(0.03, 0.24, float(v_world_tile.w))) * smoothstep(0.25, 0.75, pbr.r) * (1.0 - isEyeOrNose);
        albedo = mix(albedo, vec3(0.84, 0.89, 0.96), hoofSnow * 0.58);
        if (u_furShell > 0.01) albedo *= mix(0.76, 1.18, u_furShell);
    } else if (matId > 5.5 && matId < 6.5) {
        // Sinister Wendigo: Matted winter pelt fibers -> necrotic skin -> dried gore -> bleached stag skull/fangs -> glowing pinpoint eyes!
        mediump float part = clamp(float(v_uv_mat.w) * 0.5 + 0.5, 0.0, 1.0);
        mediump float furMask = 1.0 - smoothstep(0.22, 0.48, part);
        mediump float hairF = fract(sin(floor(float(v_uv_mat.x) * 320.0 - float(v_uv_mat.y) * 20.0)) * 43758.5453);
        mediump float hairComb = mix(0.84, 1.18, hairF) * (0.90 + 0.20 * sin(float(v_uv_mat.y) * 90.0 + hairF * 6.28));
        mediump float micro = (0.90 + 0.16 * pbr.r) * mix(1.0, hairComb, furMask);
        mediump vec3 pitchFur = vec3(0.025, 0.022, 0.024) * micro;
        mediump vec3 ashSkin  = vec3(0.145, 0.125, 0.122) * (0.88 + 0.18 * pbr.r);
        mediump vec3 driedRot = vec3(0.240, 0.032, 0.030) * (0.88 + 0.18 * pbr.r);
        mediump vec3 stagBone = vec3(0.730, 0.685, 0.595) * (0.90 + 0.16 * pbr.r);
        albedo = mix(pitchFur, ashSkin, smoothstep(0.14, 0.34, part));
        albedo = mix(albedo, driedRot, smoothstep(0.42, 0.54, part) * (1.0 - smoothstep(0.58, 0.70, part)));
        albedo = mix(albedo, stagBone, smoothstep(0.62, 0.86, part));
        mediump float isBeastEye = smoothstep(0.955, 0.990, part);
        localGlow = isBeastEye * vec3(4.4, 0.42, 0.08) * (0.82 + 0.18 * sin(u_time * 13.0));
        if (u_furShell > 0.01) albedo *= mix(0.72, 1.24, u_furShell);
        albedo = mix(albedo, vec3(1.0, 0.24, 0.06), isBeastEye);
    } else if (isWaterMirror > 0.5) {
        // Dark Reflective Mirror Pond & River Channel with Shoreline Shelf-Ice Meniscus!
        highp vec2 gXZ = v_world_tile.xz + u_originXZ;
        bool isRiver = float(v_world_tile.y) < 5.2;
        mediump float depthM = weight;
        mediump vec3 beerCol = mix(vec3(0.021, 0.039, 0.052), vec3(0.006, 0.012, 0.018), smoothstep(0.04, 0.55, depthM));
        beerCol += vec3(0.026,0.043,0.046) * (caustic * caustic * max(0.0, 1.0 - 3.0 * depthM) * max(u_sunDir.y, 0.0));
        if (isRiver && u_coldSnap.w > 0.15) {
            // River UV.y already contains signed cross-channel position times 2.2.
            mediump float dRel = v_uv_mat.y * (1.0 / 2.2) + (waveH - 0.5) * 0.15;
            mediump float bridgeSafe = smoothstep(5.0, 7.0, abs(float(gXZ.x)));
            mediump float bankShelf = smoothstep(0.56, 0.92, abs(float(dRel))) * bridgeSafe;
            mediump float crack = smoothstep(0.60, 0.90, abs(waveH * 2.0 - 1.0));
            mediump vec3 shelfIce = mix(vec3(0.58, 0.72, 0.82), vec3(0.86, 0.92, 0.98), smoothstep(0.35, 0.82, waveH));
            albedo = mix(beerCol, shelfIce, clamp(bankShelf * (0.65 + 0.35 * waveH) + crack * bankShelf * 0.35, 0.0, 1.0));
            waterRimIce = max(waterRimIce, bankShelf * 0.82);
        } else {
            albedo = mix(beerCol, vec3(0.78, 0.86, 0.94), waterRimIce * 0.68);
        }

    }

    mediump float wetAmount = wetSign * u_weatherVec.y;
    albedo *= mix(1.0, 0.62, wetAmount);
    mediump float matRough = (isFoliage > 0.5) ? 0.86
        : ((isWaterMirror > 0.5) ? ((float(v_world_tile.y) < 5.2 && u_coldSnap.w > 0.15) ? 0.30 : 0.07)
        : ((matId > 8.5 && matId < 9.5) ? clamp(0.84 + (1.0 - pbr.r) * 0.14, 0.82, 0.96)
        : ((matId > 9.5 && matId < 10.5 && float(v_uv_mat.w) < -0.58) ? 0.12
        : mix(u_passMode < 0.5 ? 0.55 : v_col_rough.a, pbr.g, 0.60))));
    matRough = mix(matRough, max(matRough, 0.26), smoothstep(22.0, 75.0, pixDist));
    mediump float specBlend = (u_simplePass < 0.5) ? ((isWaterMirror > 0.5) ? 1.0 : (1.0 - smoothstep(20.0, 34.0, pixDist))) : 0.0;
    // Evaluate lighting after the trail and log courses perturb N.
    mediump vec3 H = normalize(V + u_sunDir);
    mediump float ndl = max(dot(N, u_sunDir), 0.0), ndv = max(dot(N, V), 0.001), ndh = max(dot(N, H), 0.0), vdh = max(dot(V, H), 0.0);
    mediump vec3 directDiff = vec3(0.0);
    mediump vec3 directSpec = vec3(0.0);
    mediump vec3 giDiff = vec3(0.0);
    mediump vec3 giSpec = vec3(0.0);

    mediump float isCreatureMat = ((matId > 9.5 && matId < 10.5) || (matId > 5.5 && matId < 6.5)) ? 1.0 : 0.0;
    mediump float cavAO = (matId > 2.6 && matId < 3.5) ? clamp(0.75 + 0.25 * pbr.r, 0.72, 1.0)
                        : ((matId > 0.5 && matId < 1.5) ? clamp(0.56 + 0.44 * pbr.r, 0.54, 1.0)
                        : ((matId > 8.5 && matId < 9.5) ? clamp(0.64 + 0.36 * pbr.r, 0.62, 1.0)
                        : ((isCreatureMat > 0.5) ? clamp(0.78 + 0.22 * pbr.r, 0.76, 1.0)
                        : clamp(pbr.r * 1.65, mix(0.32, 0.36, isFoliage), 1.0))));
    mediump float rawA = float(wmap.a);
    mediump float crispSun = smoothstep(0.02, 0.98, rawA);
    // Pure uncorrupted 8-bit canopy AO from wmap.b (independent of sun shadows & firelight!)
    mediump float vtxAO = clamp(mix(1.0, v_norm_ao.w, u_aoTuning0.x), 0.08, 1.0);
    mediump float cavScaled = clamp(mix(1.0, cavAO, u_aoTuning0.y), 0.08, 1.0);
    mediump float canopyAO = clamp(mix(1.0, mix(u_aoTuning0.w, 1.0, float(wmap.b)), u_aoTuning0.z), 0.08, 1.0);
    // Ground contact & deep canopy occlusion should fade as geometry rises into open sky.
    mediump float heightOpen = smoothstep(0.4, 5.0, float(v_world_tile.w));
    mediump float treeBaseMask = (isWaterMirror > 0.5) ? 1.0 : mix(canopyAO, 1.0, max(isFoliage * 0.65, heightOpen * 0.65));
    mediump float totalAO = (isWaterMirror > 0.5) ? 1.0 : (vtxAO * cavScaled * treeBaseMask);
    mediump float stormCloud = clamp((u_weatherVec.x - 0.35) / 0.65, 0.0, 1.0);
    mediump float cloudDapple = (u_simplePass > 0.5) ? 1.0 : mix(1.0, smoothstep(0.22, 0.78, lut.r), stormCloud * 0.55);
    mediump float baseShadow = mix(crispSun, heroVis, heroMask);
    mediump float sunVis = baseShadow * cloudDapple * reliefVis * mix(clamp(2.0 * ndl + cavAO - 1.0, 0.0, 1.0), 0.68 + 0.32 * pbr.r, isFoliage);

    mediump float isFurMat = ((matId > 9.5 && matId < 10.5 && float(v_uv_mat.w) < 0.82) || (matId > 5.5 && matId < 6.5 && float(v_uv_mat.w) < -0.15)) ? 1.0 : 0.0;
    mediump float foliOcc = mix(1.0, mix(0.20, 1.0, v_norm_ao.w), isFoliage);
    mediump float furWrap = max(0.0, (dot(N, u_sunDir) + 0.36) / 1.36) * mix(0.65, 1.0, pbr.r);
    mediump float directWrap = mix(mix(ndl, (ndl * 0.62 + 0.24) * foliOcc, isFoliage), furWrap, isFurMat);
    mediump float isSnowMat = (matId > 2.6 && matId < 3.5) ? 1.0 : 0.0;
    mediump float isNight = clamp(1.0 - (u_shSky.r + u_shSky.g + u_shSky.b) * 1.15, 0.0, 1.0);
    mediump float nightCanopy = mix(1.0, 0.28 + 0.72 * crispSun, isNight * 0.75 * (1.0 - heightOpen * 0.55));
    mediump vec3 skyGI = mix(u_shGround, u_shSky, clamp(N.y * 0.5 + 0.5, 0.0, 1.0)) * (totalAO * nightCanopy);
    mediump float groundBounceW = clamp(0.68 - 0.34 * N.y, 0.28, 1.0);
    mediump vec3 bounceCol = vec3(wmap.r, wmap.g, mix(wmap.r, wmap.g, 0.52) * mix(0.95, 1.30, clamp(u_shSky.b / max(0.04, u_shSky.r + u_shSky.g), 0.0, 1.0)) + u_shSky.b * 0.10 * float(wmap.b));
    mediump vec3 bounceGI = bounceCol * (0.58 * u_aoTuning1.x * groundBounceW * totalAO);

    // Restored crisp grazing rims for near + distant trees/bark & soft velvety backlit winter fur scatter for wildlife
    mediump float omndv = 1.0 - ndv;
    mediump float omndv3 = omndv * omndv * omndv;
    mediump vec3 frostRim = vec3(0.0);
    if (u_simplePass < 0.5 && (isFoliage > 0.5 || matId < 0.5 || (matId > 9.5 && matId < 10.5) || (matId > 5.5 && matId < 6.5))) {
        mediump float sunGraz = smoothstep(-0.22, 0.52, dot(u_sunDir, V * -0.40 + N * 0.72));
        mediump float distFade = 1.0 - smoothstep(70.0, 148.0, pixDist);
        mediump float furBack = pow(max(dot(-V, u_sunDir), 0.0), 2.0);
        mediump vec3 rimCol = u_sunCol * ((sunGraz + isFurMat * furBack * 0.55) * (0.28 + 0.72 * crispSun)) + u_shSky * (matId > 5.5 && matId < 6.5 ? 0.65 : 0.34);
        mediump float furGraz = mix(omndv3, omndv * omndv, isFurMat);
        mediump float rimStrength = (isFoliage > 0.5) ? 0.36 : ((matId > 5.5 && matId < 6.5) ? 0.44 : ((matId < 0.5) ? 0.16 : 0.44));
        frostRim = rimStrength * furGraz * max(0.32, v_norm_ao.w) * distFade * rimCol;
    }

    mediump float omndl = 1.0 - ndl;
    mediump vec3 snowSSS = isSnowMat * skyGI * vec3(0.15,0.21,0.27) * (omndl * omndl * specBlend);

    if (specBlend > 0.01) {
        mediump vec3 F = mix(vec3(mix(0.04, 0.02, isWaterMirror)), albedo, isMetal);
        bool wantSpec = (matRough < 0.78 || isWaterMirror > 0.5 || wetAmount > 0.1 || isMetal > 0.5);
        if (isSnowMat > 0.5 && wetAmount < 0.1) {
            // Dry snow has a broad lobe. Keep the expensive environment path for wet surfaces.
            mediump float h2 = ndh * ndh;
            mediump float h8 = h2 * h2; h8 *= h8;
            directSpec = u_sunCol * (0.026 * h8 * sunVis * specBlend);
        } else if (wantSpec) {
            mediump float specAA = min(0.26, dot(dFdx(Nm), dFdx(Nm)) + dot(dFdy(Nm), dFdy(Nm)));
            mediump float rough = clamp(sqrt(matRough * matRough * mix(1.0, 0.14, wetAmount) + specAA), isWaterMirror > 0.5 ? 0.06 : 0.09, 0.96);
            mediump float omv = 1.0 - vdh, omv2 = omv * omv;
            F = F + (vec3(1.0) - F) * (omv2 * omv2 * omv);
            mediump float a = rough * rough, a2 = max(a * a, 0.004);
            highp float denom_hi = (float(ndh) * float(ndh)) * (float(a2) - 1.0) + 1.0;
            mediump float D = a2 / float(max(3.14159 * denom_hi * denom_hi, 0.0005));
            mediump float Vis = 1.0 / (4.0 * max(ndl, ndv) + 0.001);
            directSpec = u_sunCol * (D * Vis * sunVis * directWrap) * F * specBlend;
            if (matId > 5.5 && matId < 6.5 && pixDist < 22.0) {
                // Callisto-style dual-lobe GGX strictly for the Wendigo (broad hide sheen + tight wet glint).
                mediump float aTight = max(a2 * 0.16, 0.0025);
                highp float denom_t = (float(ndh) * float(ndh)) * (float(aTight) - 1.0) + 1.0;
                mediump float Dt = aTight / float(max(3.14159 * denom_t * denom_t, 0.0005));
                directSpec += u_sunCol * (Dt * Vis * sunVis * directWrap * 0.35) * F * specBlend;
            }

            mediump vec3 R = mix(reflect(-V, N), N, a);
            mediump vec3 envSky = evalSkyForestIBL(R, a2) * (totalAO * nightCanopy);
            if (isWaterMirror > 0.5 && localReflHit > 0.01) envSky = mix(envSky, localReflCol, localReflHit * 0.94);
            mediump vec3 waterF = isWaterMirror > 0.5 ? min(F * vec3(0.48, 0.60, 0.73) + 0.015, vec3(0.58)) : F;
            giSpec = (envSky * waterF * (1.0 - rough * 0.35) + (isWaterMirror > 0.5 ? u_sunCol * (waveGlint * 0.92) : vec3(0.0))) * specBlend;
        }
        if (isSnowMat > 0.5 && pixDist < 20.0) {
            highp vec2 spXZ = (v_world_tile.xz + u_originXZ) * 58.0;
            highp vec2 cell = fract(floor(spXZ) * vec2(0.1031, 0.11369));
            mediump vec2 delta = fract(spXZ) - 0.5;
            mediump float spark = fract(52.9829 * fract(dot(cell, vec2(7.13, 3.71))));
            mediump float glint = smoothstep(0.968, 1.0, spark) * max(0.0, 1.0 - dot(delta, delta) * 19.0);
            directSpec += u_sunCol * (glint * 0.38 * ndh * ndh * sunVis * (1.0 - pixDist * 0.05));
        }

        // Burley (Disney) diffuse inside 34m (0 extra taps, uses already-computed ndl/ndv/vdh/matRough).
        mediump float f90 = 0.5 + 2.0 * matRough * vdh * vdh;
        mediump float l1 = 1.0 - ndl, l2 = l1 * l1;
        mediump float v1 = 1.0 - ndv, v2 = v1 * v1;
        mediump float burley = mix(1.0, (1.0 + (f90 - 1.0) * l2 * l2 * l1) * (1.0 + (f90 - 1.0) * v2 * v2 * v1), specBlend);
        mediump vec3 kD = mix(vec3(0.305), (vec3(1.0) - F) * 0.31831, specBlend) * (1.0 - isMetal);
        directDiff = albedo * kD * u_sunCol * (directWrap * burley * sunVis) + frostRim;
        giDiff = albedo * (1.0 - isMetal) * (skyGI + snowSSS + bounceGI);

        // Room/Cell Local Lights (Campfire, Watchtower Lantern, Aimed Flashlight Spotlight + 1-Bounce VPL!)
        for (int i = 0; i < 4; ++i) {
            if (i >= u_cellLightCount) break;
            highp vec3 lp_hi = u_cellLightsPos[i].xyz - v_world_tile.xyz;
            highp float nr2 = dot(lp_hi, lp_hi) * u_cellLightsPos[i].w;
            if (nr2 < 1.0) {
                mediump float att = 1.0 - float(nr2);
                mediump vec3 lp_mp = lp_hi;
                mediump vec3 ldir = normalize(lp_mp);
                mediump float spotW = 1.0;
                if (u_cellLightsCol[i].a > 1.5) {
                    mediump float cone = dot(-ldir, u_flashDir);
                    spotW = (smoothstep(0.76, 0.95, cone) * 1.15 + smoothstep(0.94, 0.992, cone) * 0.45) * max(1.0, u_coldSnap.z);
                }
                localGlow += (albedo * 0.31831 + 0.10 * F * specBlend) * u_cellLightsCol[i].rgb * (att * att * spotW * max(dot(N, ldir), 0.0) * mix(0.28, 1.0, totalAO));
            }
        }
    } else {
        // Seamless diffuse + GI + preserved tree rims beyond 34m!
        directDiff = albedo * (1.0 - isMetal) * 0.305 * u_sunCol * (directWrap * sunVis) + frostRim;
        giDiff = albedo * (1.0 - isMetal) * (skyGI + bounceGI);
    }

    mediump vec3 col = (directDiff + directSpec + giDiff + giSpec + localGlow) * u_exposure;
    mediump float fDist = smoothstep(u_weatherVec.z, u_weatherVec.w, pixDist);
    // Denser air along the river, thinner at the treetops.
    mediump float nearMist = clamp(pixDist * 0.021 - 0.18, 0.0, 1.0) * clamp(0.42 - float(v_world_tile.y) * 0.023, 0.10, 0.42);
    if (u_weatherVec.z < 4.0) {
        // Low fog scatters skylight. Keep the near fire and windows warm.
        mediump vec3 air = u_shSky * 0.72 + vec3(0.012, 0.020, 0.033);
        // Integrate a soft light core along the visible camera segment in fog.
        if (u_cellLightCount > 0 && u_simplePass < 0.5) {
            highp vec3 toFire = u_cellLightsPos[0].xyz - u_camPos;
            mediump float along = clamp(-dot(toFire, V), 0.0, pixDist);
            highp vec3 offset = toFire + V * along;
            mediump float scatter = max(0.0, 1.0 - 0.36 * dot(offset, offset));
            col += u_cellLightsCol[0].rgb * (scatter * (0.024 + 0.054 * scatter) * u_exposure);
        }
        col = mix(col, air * u_exposure, mix(nearMist, 1.0, fDist));
    } else col = mix(col, v_fog_sh.rgb * u_exposure, mix(nearMist, 1.0, fDist));
    col *= 0.78;
    col = (col * (2.51 * col + 0.03)) / (col * (2.43 * col + 0.59) + 0.14);
    col = sqrt(max(col, 0.0));
    mediump float outA = (isWaterMirror > 0.5)
        ? clamp(smoothstep(0.015, 0.10, weight) * (0.84 + (1.0 - ndv) * 0.15 + waterRimIce * 0.25 + fDist), 0.0, 1.0)
        : 1.0;
    fragColor = vec4(max(col + (ign - 0.5) * 0.0055, 0.0), outA);
}
)";

// Dedicated Lightweight Terrain Fragment Shader (Zero Water/Fur/Creature/Bark Register Bloat!)
inline constexpr const char* kFS_Terrain = R"(#version 300 es
precision mediump float;

in mediump vec4 v_norm_ao;
in mediump vec4 v_col_rough;
in highp   vec4 v_uv_mat;
in mediump vec4 v_fog_sh;
in highp   vec4 v_world_tile;

uniform highp vec3 u_camPos;
uniform highp vec2 u_originXZ;
uniform mediump vec3 u_sunDir;
uniform mediump vec3 u_sunCol;
uniform mediump vec3 u_shSky;
uniform mediump vec3 u_shGround;
uniform mediump vec3 u_shBounce;
uniform highp mat4 u_lightVP;
uniform highp vec4 u_casc0;
uniform mediump vec4 u_cascSlot;
uniform highp vec4 u_cellLightsPos[4];
uniform mediump vec4 u_cellLightsCol[4];
uniform int u_cellLightCount;
uniform mediump vec3 u_flashDir;
uniform mediump vec4 u_weatherVec;
uniform mediump vec4 u_coldSnap;
uniform mediump float u_exposure;
uniform mediump float u_pomOn;
uniform mediump float u_simplePass;
uniform mediump vec4 u_aoTuning0; // x=vertex, y=cavity, z=canopy, w=canopy_floor
uniform mediump vec4 u_aoTuning1; // x=bounce, y=decal

uniform mediump sampler2DArray u_pbrArray;
uniform mediump sampler2DArray u_casc3d;
uniform mediump sampler2DShadow u_heroShadow;

layout(location = 0) out mediump vec4 fragColor;

void main() {
    highp vec3 camDelta = u_camPos - v_world_tile.xyz;
    highp float invD = inversesqrt(max(dot(camDelta, camDelta), 0.0001));
    mediump vec3 V = camDelta * invD;
    mediump float pixDist = dot(camDelta, V);

    mediump float weight = abs(v_uv_mat.w);
    mediump float wetSign = step(0.0, -v_uv_mat.w);
    mediump float ign = fract(52.9829189 * fract(dot(gl_FragCoord.xy, vec2(0.06711056, 0.00583715))));
    mediump vec3 Nm = normalize(v_norm_ao.xyz);

    highp vec2 r = (v_world_tile.xz - u_casc0.xy) * u_casc0.zw;
    mediump float edge = max(abs(r.x - 0.5), abs(r.y - 0.5));
    mediump vec4 wmap = vec4(v_uv_mat.xy, v_col_rough.a, v_world_tile.w);
    if (edge < 0.28) {
        mediump vec4 fine = textureLod(u_casc3d, vec3(r * 0.5, u_cascSlot.x), 0.0);
        wmap = mix(fine, wmap, smoothstep(0.08, 0.28, edge));
    }

    mediump vec4 pbr = vec4(0.5, 0.2, 0.5, 0.5);
    mediump float heroVis = 1.0;
    mediump float heroMask = 0.0;
    mediump float reliefVis = 1.0;
    highp vec2 pUV = mat2(0.62, 0.24, -0.24, 0.62) * (v_world_tile.xz + u_originXZ);

    if (u_simplePass <= 0.5) {
        pbr = texture(u_pbrArray, vec3(pUV, 3.0));
        if (pixDist < 34.0) {
            if (u_pomOn > 0.5) {
                mediump float relief = 1.0 - smoothstep(6.0, 12.0, pixDist);
                pbr.ba = clamp((pbr.ba - 0.5) * (1.0 + 0.35 * relief) + 0.5, 0.0, 1.0);
                reliefVis -= relief * max(0.5 - pbr.r, 0.0) * 0.56;
            }
            highp vec4 sc = u_lightVP * vec4(v_world_tile.xyz, 1.0);
            highp vec3 sp = sc.xyz / sc.w * 0.5 + 0.5;
            sp.z -= 0.00055 + 0.00095 * (1.0 - abs(dot(Nm, u_sunDir)));
            mediump float shRaw = (sp.x > 0.01 && sp.x < 0.99 && sp.y > 0.01 && sp.y < 0.99 && sp.z < 0.99)
                ? texture(u_heroShadow, sp) : 1.0;
            mediump float edgeW = smoothstep(0.01, 0.08, min(min(sp.x, 1.0 - sp.x), min(sp.y, 1.0 - sp.y))) * (1.0 - smoothstep(26.0, 34.0, pixDist));
            heroVis = mix(1.0, shRaw, 0.88);
            heroMask = edgeW;
        }
    }

    mediump vec3 N = Nm;
    if (u_simplePass <= 0.5 && pixDist <= 52.0) {
        mediump vec3 Ts = normalize(abs(Nm.y) > 0.7 ? cross(Nm, vec3(0,0,1)) : cross(vec3(0,1,0), Nm));
        mediump vec3 Bs = cross(Nm, Ts);
        mediump vec2 nxy = (pbr.ba * 2.0 - 1.0) * 0.37;
        N = normalize(Nm + Ts * nxy.x + Bs * nxy.y);
    }

    highp vec2 gXZ = v_world_tile.xz + u_originXZ;
    mediump vec3 albedo = v_col_rough.rgb * mix(vec3(0.77, 0.84, 0.94), vec3(1.10, 1.09, 1.06), pbr.r);
    mediump float scree = clamp((0.80 - Nm.y) * 4.5, 0.0, 0.76) * (0.45 + 0.55 * pbr.r);
    albedo = mix(albedo, vec3(0.24, 0.22, 0.28), scree * (1.0 - wetSign * 0.5));

    mediump float dPath = float(gXZ.x - v_fog_sh.w);
    bool crossLane = false;
    if (gXZ.y < -36.0 && abs(gXZ.x - 4.0) < 34.0) {
        mediump float lane = float(gXZ.y + (gXZ.y < -89.0 ? 103.0 : 75.0));
        crossLane = abs(lane) < abs(dPath);
        if (crossLane) dPath = lane;
    }
    if (abs(dPath) < 2.35 && pixDist < 74.0 && wetSign < 0.5 && gXZ.y > -113.0) {
        mediump float fade = smoothstep(0.80, 0.94, Nm.y) * (1.0 - smoothstep(34.0, 74.0, pixDist));
        mediump float x = abs(dPath) + (pbr.r - 0.5) * 0.54;
        if (gXZ.y < -5.0) {
            mediump float worn = (1.0 - smoothstep(0.86, 1.83, x)) * fade;
            albedo *= mix(vec3(1.0), vec3(0.63, 0.55, 0.49) + pbr.r * 0.24, worn);
            x *= 0.72;
        }
        mediump float rut = x - (gXZ.y < -5.0 ? 0.53 : 0.16);
        mediump float packedSnow = max(0.0, 1.0 - 10.0 * rut * rut);
        mediump float bank = max(0.0, 1.0 - 4.0 * (x - 0.88) * (x - 0.88));
        mediump float slope = (x - 0.88) * bank * 1.25 - rut * packedSnow * min(x * 9.0, 1.35);
        albedo *= 1.0 + fade * (0.12 * bank - 0.40 * packedSnow);
        mediump float tilt = sign(dPath) * slope * fade;
        N = normalize(N + (crossLane ? vec3(0,0,tilt) : vec3(tilt,0,0)));
    }

    mediump float wetAmount = wetSign * u_weatherVec.y;
    albedo *= mix(1.0, 0.62, wetAmount);
    mediump float specBlend = (u_simplePass < 0.5) ? (1.0 - smoothstep(20.0, 34.0, pixDist)) : 0.0;

    mediump vec3 H = normalize(V + u_sunDir);
    mediump float ndl = max(dot(N, u_sunDir), 0.0), ndv = max(dot(N, V), 0.001), ndh = max(dot(N, H), 0.0), vdh = max(dot(V, H), 0.0);
    mediump float cavAO = clamp(0.75 + 0.25 * pbr.r, 0.72, 1.0);
    mediump float crispSun = smoothstep(0.02, 0.98, float(wmap.a));
    mediump float vtxAO = clamp(mix(1.0, v_norm_ao.w, u_aoTuning0.x), 0.08, 1.0);
    mediump float cavScaled = clamp(mix(1.0, cavAO, u_aoTuning0.y), 0.08, 1.0);
    mediump float canopyAO = clamp(mix(1.0, mix(u_aoTuning0.w, 1.0, float(wmap.b)), u_aoTuning0.z), 0.08, 1.0);
    mediump float totalAO = vtxAO * cavScaled * canopyAO;
    mediump float baseShadow = mix(crispSun, heroVis, heroMask);
    mediump float sunVis = baseShadow * reliefVis * clamp(2.0 * ndl + cavAO - 1.0, 0.0, 1.0);

    mediump float isNight = clamp(1.0 - (u_shSky.r + u_shSky.g + u_shSky.b) * 1.15, 0.0, 1.0);
    mediump float nightCanopy = mix(1.0, 0.28 + 0.72 * crispSun, isNight * 0.75);
    mediump vec3 skyGI = mix(u_shGround, u_shSky, clamp(N.y * 0.5 + 0.5, 0.0, 1.0)) * (totalAO * nightCanopy);
    mediump float groundBounceW = clamp(0.68 - 0.34 * N.y, 0.28, 1.0);
    mediump vec3 bounceCol = vec3(wmap.r, wmap.g, mix(wmap.r, wmap.g, 0.52) * mix(0.95, 1.30, clamp(u_shSky.b / max(0.04, u_shSky.r + u_shSky.g), 0.0, 1.0)) + u_shSky.b * 0.10 * float(wmap.b));
    mediump vec3 bounceGI = bounceCol * (0.58 * u_aoTuning1.x * groundBounceW * totalAO);
    mediump float omndl = 1.0 - ndl;
    mediump vec3 snowSSS = skyGI * vec3(0.15, 0.21, 0.27) * (omndl * omndl * specBlend);

    mediump vec3 directDiff = vec3(0.0);
    mediump vec3 directSpec = vec3(0.0);
    mediump vec3 giSpec = vec3(0.0);
    mediump vec3 giDiff = albedo * (skyGI + snowSSS + bounceGI);
    mediump vec3 localGlow = vec3(0.0);

    if (specBlend > 0.01) {
        mediump vec3 F = vec3(0.04);
        if (wetAmount < 0.1) {
            mediump float h2 = ndh * ndh;
            mediump float h8 = h2 * h2; h8 *= h8;
            directSpec = u_sunCol * (0.026 * h8 * sunVis * specBlend);
        } else {
            mediump float matRough = mix(0.55, pbr.g, 0.60);
            mediump float rough = clamp(sqrt(matRough * matRough * mix(1.0, 0.14, wetAmount)), 0.09, 0.96);
            mediump float omv = 1.0 - vdh, omv2 = omv * omv;
            F = F + (vec3(1.0) - F) * (omv2 * omv2 * omv);
            mediump float a = rough * rough, a2 = max(a * a, 0.004);
            highp float denom_hi = (float(ndh) * float(ndh)) * (float(a2) - 1.0) + 1.0;
            mediump float D = a2 / float(max(3.14159 * denom_hi * denom_hi, 0.0005));
            mediump float Vis = 1.0 / (4.0 * max(ndl, ndv) + 0.001);
            directSpec = u_sunCol * (D * Vis * sunVis * ndl) * F * specBlend;
            mediump vec3 R = mix(reflect(-V, N), N, a);
            mediump float up = clamp(R.y, -0.2, 1.0);
            mediump vec3 envSky = mix(u_shBounce * 1.15, u_shSky * 1.55, smoothstep(-0.15, 0.55, up))
                                + u_sunCol * (pow(max(dot(R, u_sunDir), 0.0), 2.0) * mix(0.65, 0.06, a2));
            giSpec = envSky * (totalAO * nightCanopy) * F * (1.0 - rough * 0.35) * specBlend;
        }
        if (pixDist < 20.0) {
            highp vec2 spXZ = (v_world_tile.xz + u_originXZ) * 58.0;
            highp vec2 cell = fract(floor(spXZ) * vec2(0.1031, 0.11369));
            mediump vec2 delta = fract(spXZ) - 0.5;
            mediump float spark = fract(52.9829 * fract(dot(cell, vec2(7.13, 3.71))));
            mediump float glint = smoothstep(0.968, 1.0, spark) * max(0.0, 1.0 - dot(delta, delta) * 19.0);
            directSpec += u_sunCol * (glint * 0.38 * ndh * ndh * sunVis * (1.0 - pixDist * 0.05));
        }
        // Burley (Disney) diffuse inside 34m for powdery snow/matte ground grazing falloff.
        mediump float dRough = mix(0.55, pbr.g, 0.60) * mix(1.0, 0.38, wetAmount);
        mediump float f90 = 0.5 + 2.0 * dRough * vdh * vdh;
        mediump float l1 = 1.0 - ndl, l2 = l1 * l1;
        mediump float v1 = 1.0 - ndv, v2 = v1 * v1;
        mediump float burley = mix(1.0, (1.0 + (f90 - 1.0) * l2 * l2 * l1) * (1.0 + (f90 - 1.0) * v2 * v2 * v1), specBlend);
        mediump vec3 kD = mix(vec3(0.305), (vec3(1.0) - F) * 0.31831, specBlend);
        directDiff = albedo * kD * u_sunCol * (ndl * burley * sunVis);

        for (int i = 0; i < 4; ++i) {
            if (i >= u_cellLightCount) break;
            highp vec3 lp_hi = u_cellLightsPos[i].xyz - v_world_tile.xyz;
            highp float nr2 = dot(lp_hi, lp_hi) * u_cellLightsPos[i].w;
            if (nr2 < 1.0) {
                mediump float att = 1.0 - float(nr2);
                mediump vec3 ldir = normalize(vec3(lp_hi));
                mediump float spotW = 1.0;
                if (u_cellLightsCol[i].a > 1.5) {
                    mediump float cone = dot(-ldir, u_flashDir);
                    spotW = (smoothstep(0.76, 0.95, cone) * 1.15 + smoothstep(0.94, 0.992, cone) * 0.45) * max(1.0, u_coldSnap.z);
                }
                localGlow += (albedo * 0.31831 + 0.10 * F * specBlend) * u_cellLightsCol[i].rgb * (att * att * spotW * max(dot(N, ldir), 0.0) * mix(0.28, 1.0, totalAO));
            }
        }
    } else {
        directDiff = albedo * 0.305 * u_sunCol * (ndl * sunVis);
    }

    mediump vec3 col = (directDiff + directSpec + giDiff + giSpec + localGlow) * u_exposure;
    mediump float fDist = smoothstep(u_weatherVec.z, u_weatherVec.w, pixDist);
    mediump float nearMist = clamp(pixDist * 0.021 - 0.18, 0.0, 1.0) * clamp(0.42 - float(v_world_tile.y) * 0.023, 0.10, 0.42);
    if (u_weatherVec.z < 4.0) {
        mediump vec3 air = u_shSky * 0.72 + vec3(0.012, 0.020, 0.033);
        if (u_cellLightCount > 0 && u_simplePass < 0.5) {
            highp vec3 toFire = u_cellLightsPos[0].xyz - u_camPos;
            mediump float along = clamp(-dot(toFire, V), 0.0, pixDist);
            highp vec3 offset = toFire + V * along;
            mediump float scatter = max(0.0, 1.0 - 0.36 * dot(offset, offset));
            col += u_cellLightsCol[0].rgb * (scatter * (0.024 + 0.054 * scatter) * u_exposure);
        }
        col = mix(col, air * u_exposure, mix(nearMist, 1.0, fDist));
    } else {
        col = mix(col, v_fog_sh.rgb * u_exposure, mix(nearMist, 1.0, fDist));
    }
    col *= 0.78;
    col = (col * (2.51 * col + 0.03)) / (col * (2.43 * col + 0.59) + 0.14);
    col = sqrt(max(col, 0.0));
    fragColor = vec4(max(col + (ign - 0.5) * 0.0055, 0.0), 1.0);
}
)";

// Near-Only (0-14m) HSR-Safe Alpha-Discard Scots-Pine Twig Fringe Shader (Strictly 3 Taps!)
inline constexpr const char* kFS_CutoutTwig = R"(#version 300 es
precision mediump float;

in mediump vec4 v_norm_ao;
in mediump vec4 v_col_rough;
in highp   vec4 v_uv_mat;
in mediump vec4 v_fog_sh;
in highp   vec4 v_world_tile;

uniform highp vec3 u_camPos;
uniform mediump vec3 u_sunDir;
uniform mediump vec3 u_sunCol;
uniform mediump vec3 u_shSky;
uniform highp vec4 u_casc0;
uniform mediump float u_cascSlot0;
uniform mediump float u_exposure;
uniform mediump float u_lodScale;
uniform mediump vec2 u_fogRange;
uniform mediump vec4 u_leafTuning0; // x=uv_x, y=uv_y, z=alpha, w=snow
uniform mediump vec4 u_leafTuning1; // x=bright, y=wrap
uniform mediump sampler2D      u_twigCutoutTex; // Tap 1: Frosted Pine Sprig RGB + SDF Alpha!
uniform mediump sampler2DArray u_casc3d;        // Tap 2: CASCADED_3D Colored GI + SunVis
uniform mediump sampler2DArray u_pbrArray;      // Unused (kept <=2 taps!)

layout(location = 0) out mediump vec4 fragColor;

void main() {
    mediump vec4 tw = texture(u_twigCutoutTex, v_uv_mat.xy * u_leafTuning0.xy);
    mediump float dist = v_fog_sh.w;
    mediump float cutoff = mix(u_leafTuning0.z, u_leafTuning0.z * 0.60, smoothstep(6.0, 24.0 * u_lodScale, dist));
    // Only the distant trunk has the low weight tag. Its bark is solid.
    if (abs(v_uv_mat.z - 8.0) < 0.5 && v_uv_mat.w < 0.10)
        tw = vec4(0.25, 0.0, 0.0, 1.0);
    mediump float ign = fract(52.9829189 * fract(dot(gl_FragCoord.xy, vec2(0.06711056, 0.00583715))));
    mediump float lodFade = (abs(v_uv_mat.z - 8.0) < 0.5) ? smoothstep(134.0 * u_lodScale, 152.0 * u_lodScale, dist) : 0.0;
    if (tw.a < cutoff || ign < lodFade) discard;

    highp vec2 r0 = clamp(((v_world_tile.xz - u_casc0.xy) * u_casc0.zw) * 0.5, vec2(0.002), vec2(0.498));
    // Sample height-appropriate 3D light slice instead of hardcoding slice 1 (1.8m) for tall crowns.
    mediump float cSlice = clamp(floor(float(v_world_tile.w) * 0.28 + 0.5), 1.0, 3.0);
    mediump vec4 wmap = textureLod(u_casc3d, vec3(r0, cSlice + u_cascSlot0), 0.0);

    mediump float ao = v_norm_ao.w * (0.38 + 0.62 * tw.r);
    mediump float sun = smoothstep(0.04, 0.96, wmap.a);
    mediump float wrap = max(dot(v_norm_ao.xyz, u_sunDir), 0.0) * u_leafTuning1.y + 0.20;
    mediump float snow = clamp(smoothstep(0.18, 0.61, tw.g) * smoothstep(0.16, 0.68, v_norm_ao.w) * u_leafTuning0.w, 0.0, 1.0);
    mediump vec3 needles = mix(vec3(0.019,0.046,0.038), vec3(0.078,0.135,0.090), tw.r) * u_leafTuning1.x;
    mediump vec3 alb = mix(needles, vec3(0.86,0.91,0.98) * mix(1.0, u_leafTuning1.x, 0.35), snow);
    mediump vec3 indirect = u_shSky * 0.84 + vec3(wmap.rg,wmap.g) * 0.62;
    mediump vec3 col = alb * (indirect * ao + u_sunCol * (0.31831 * wrap * sun * v_norm_ao.w));
    mediump float haze = mix(
        clamp(dist * 0.021 - 0.18, 0.0, 1.0) * clamp(0.42 - float(v_world_tile.y) * 0.023, 0.10, 0.42),
        1.0, smoothstep(u_fogRange.x, u_fogRange.y, dist));
    mediump vec3 air = u_fogRange.x < 4.0 ? u_shSky * 0.72 + vec3(0.012,0.020,0.033) : v_fog_sh.rgb;
    col = mix(col, air, haze) * u_exposure;
    col *= 0.78;
    col = (col * (2.51 * col + 0.03)) / (col * (2.43 * col + 0.59) + 0.14);
    fragColor = vec4(sqrt(max(col, 0.0)), 1.0);
}
)";

// Tight 512x512 Depth-Only Shader (0-18m Hero Dynamic Creatures & Roof Overhangs)
inline constexpr const char* kVS_DepthHero = R"(#version 300 es
precision highp float;
layout(location = 0) in vec4 a_pos_ao;
layout(location = 3) in uvec4 a_mat_flags;
layout(location = 4) in vec4 a_inst;
uniform mat4 u_lightVP;
uniform highp vec2 u_originXZ;
uniform highp usampler2D u_dataRam;
uniform highp sampler2D u_boneTex;
uniform float u_isMob;
uniform int u_boneBase;
uniform int u_boneStride;
void main() {
    vec3 wp;
    if (u_isMob > 0.5) {
        int b0 = u_boneBase + gl_InstanceID * u_boneStride + int(a_mat_flags.y);
        vec4 r0 = texelFetch(u_boneTex, ivec2(b0, 0), 0), r1 = texelFetch(u_boneTex, ivec2(b0, 1), 0), r2 = texelFetch(u_boneTex, ivec2(b0, 2), 0);
        wp = vec3(dot(r0.xyz, a_pos_ao.xyz) + r0.w, dot(r1.xyz, a_pos_ao.xyz) + r1.w, dot(r2.xyz, a_pos_ao.xyz) + r2.w) - vec3(u_originXZ.x, 0.0, u_originXZ.y);
    } else {
        uint idx = uint(max(0.0, a_inst.w));
        uvec4 ram = texelFetch(u_dataRam, ivec2(int(idx & 255u), int(idx >> 8u)), 0);
        float pH = float(ram.y & 255u) * (1.0 / 6.0), pC = float((ram.z >> 8u) & 255u) * 0.05, pY = float(ram.z & 255u) * 0.02464;
        float fallAng = float(ram.x >> 8u) * (1.70 / 255.0);
        float c = cos(pY), s = sin(pY);
        float mf = float(a_mat_flags.x);
        bool is_crown = (abs(mf - 2.0) < 0.5 || abs(mf - 8.0) < 0.5 || abs(mf - 16.0) < 0.5);
        vec3 lp = (mf > 16.5) ? (a_pos_ao.xyz * pH) : (is_crown ? vec3(a_pos_ao.x * pC * 11.2, a_pos_ao.y * pH, a_pos_ao.z * pC * 11.2) : (a_pos_ao.xyz * (pC > 0.05 ? pC : 1.0)));
        if (mf > 16.5) lp.xz *= pH < 8.0 ? 0.94 : 0.82;
        if (mf > 16.5 || is_crown) lp.x += (float(ram.y >> 8u) - 128.0) * 0.0012 * lp.y;
        if (fallAng > 0.005) {
            float cf = cos(fallAng), sf = sin(fallAng);
            lp = vec3(lp.x, lp.y * cf - lp.z * sf, lp.y * sf + lp.z * cf);
        }
        wp = a_inst.xyz + vec3(lp.x * c - lp.z * s, lp.y, lp.x * s + lp.z * c);
    }
    gl_Position = u_lightVP * vec4(wp, 1.0);
}
)";
inline constexpr const char* kFS_DepthEmpty = R"(#version 300 es
precision mediump float;
void main() {}
)";

// 0-Tap Multiplicative Contact Shadow & Terrain-Conforming Snow Boot Footprint Decals
inline constexpr const char* kVS_ContactDecal = R"(#version 300 es
precision highp float;
layout(location = 0) in vec4 a_pos_ao;
layout(location = 4) in vec4 a_inst; // mode0: (relX, y, relZ, rad) | mode1: (relX, relZ, yaw, sign(side)*life)
uniform mat4 u_viewProj;
uniform highp vec3 u_camPos;
uniform highp vec2 u_originXZ;
uniform highp vec3 u_heightClip;
uniform float u_decalMode;
uniform highp sampler2D u_heightMap;
out mediump vec2 v_local;
out mediump vec4 v_info;

float sampleFootTerrainY(vec2 globXZ) {
    vec2 p = clamp((globXZ - u_heightClip.xy) * u_heightClip.z * 256.0 - 0.5, vec2(0.0), vec2(255.0));
    vec2 f = fract(p);
    ivec2 i0 = ivec2(floor(p));
    vec4 t00 = texelFetch(u_heightMap, clamp(i0, ivec2(0), ivec2(255)), 0);
    vec4 t10 = texelFetch(u_heightMap, clamp(i0 + ivec2(1, 0), ivec2(0), ivec2(255)), 0);
    vec4 t01 = texelFetch(u_heightMap, clamp(i0 + ivec2(0, 1), ivec2(0), ivec2(255)), 0);
    vec4 t11 = texelFetch(u_heightMap, clamp(i0 + ivec2(1, 1), ivec2(0), ivec2(255)), 0);
    float h00 = ((t00.r * 255.0 * 256.0 + t00.g * 255.0) / 65535.0) * 128.0 - 32.0;
    float h10 = ((t10.r * 255.0 * 256.0 + t10.g * 255.0) / 65535.0) * 128.0 - 32.0;
    float h01 = ((t01.r * 255.0 * 256.0 + t01.g * 255.0) / 65535.0) * 128.0 - 32.0;
    float h11 = ((t11.r * 255.0 * 256.0 + t11.g * 255.0) / 65535.0) * 128.0 - 32.0;
    return mix(mix(h00, h10, f.x), mix(h01, h11, f.x), f.y);
}

// Match the terrain grid, including the odd edge vertices stitched to the next ring.
float footCorner(vec2 center, vec2 axis, vec2 ij, float outer) {
    vec2 p = center + axis * ij;
    if (max(ij.x, ij.y) == outer && mod(ij.x + ij.y, 2.0) > 0.5) {
        vec2 offset = ij.x == outer ? vec2(0.0, axis.y) : vec2(axis.x, 0.0);
        return 0.5 * (sampleFootTerrainY(p - offset) + sampleFootTerrainY(p + offset));
    }
    return sampleFootTerrainY(p);
}
float footprintSurface(vec2 relXZ) {
    vec2 snap = floor(u_camPos.xz / 16.0) * 16.0;
    vec2 local = relXZ - snap;
    float radius = max(abs(local.x), abs(local.y));
    if (radius >= 48.0) return sampleFootTerrainY(u_originXZ + relXZ);
    float spacing = radius < 16.0 ? 1.0 : 2.0;
    float outer = radius < 16.0 ? 16.0 : 24.0;
    vec2 axis = mix(vec2(-spacing), vec2(spacing), step(vec2(0.0), local));
    vec2 q = abs(local) / spacing;
    vec2 f = fract(q);
    vec2 corner = floor(q);
    float dir = 1.0;
    if (f.x + f.y > 1.0) {
        corner += 1.0;
        f = 1.0 - f;
        dir = -1.0;
    }
    vec2 center = u_originXZ + snap;
    float a = footCorner(center, axis, corner, outer);
    float b = footCorner(center, axis, corner + vec2(dir, 0.0), outer);
    float c = footCorner(center, axis, corner + vec2(0.0, dir), outer);
    return a + f.x * (b - a) + f.y * (c - a);
}

void main() {
    if (u_decalMode > 0.5) {
        v_local = a_pos_ao.xz;
        float isBeast = step(1.5, abs(a_inst.w));
        float yaw = a_inst.z;
        float c = cos(yaw), s = sin(yaw);
        float lx = a_pos_ao.x * mix(0.145, 0.335, isBeast);
        float lz = a_pos_ao.z * mix(0.235, 0.490, isBeast);
        float rx = lx * c - lz * s;
        float rz = lx * s + lz * c;
        vec2 relXZ = a_inst.xy + vec2(rx, rz);
        float wy = footprintSurface(relXZ) + mix(0.024, 0.032, isBeast);
        vec3 wp = vec3(relXZ.x, wy, relXZ.y);
        float side = (a_inst.w >= 0.0 ? 1.0 : -1.0) * (isBeast > 0.5 ? 2.0 : 1.0);
        float life = clamp(abs(a_inst.w) - 2.0 * isBeast, 0.0, 1.0);
        v_info = vec4(yaw, side, life, length(wp - u_camPos));
        gl_Position = u_viewProj * vec4(wp, 1.0);
    } else {
        v_local = a_pos_ao.xz;
        v_info = vec4(0.0);
        vec2 relXZ = a_inst.xz + a_pos_ao.xz * a_inst.w;
        float wy = sampleFootTerrainY(u_originXZ + relXZ) + 0.015;
        vec3 wp = vec3(relXZ.x, wy, relXZ.y);
        gl_Position = u_viewProj * vec4(wp, 1.0);
    }
}
)";
inline constexpr const char* kFS_ContactDecal = R"(#version 300 es
precision mediump float;
in mediump vec2 v_local;
in mediump vec4 v_info;
uniform highp float u_decalMode;
uniform mediump vec3 u_sunDir;
uniform mediump vec3 u_sunCol;
uniform mediump vec3 u_shSky;
uniform mediump float u_decalStrength;
layout(location = 0) out mediump vec4 fragColor;
void main() {
    if (u_decalMode > 0.5) {
        bool isBeast = abs(v_info.y) > 1.5;
        mediump float side = sign(v_info.y);
        mediump vec2 q = v_local;
        q.x -= side * 0.08 * (0.3 - q.y * q.y);
        mediump float mask = 0.0;
        mediump float cavity = 0.0;
        if (isBeast) {
            q.y = -q.y;
            // Jagged 3-pronged Wendigo claw print + sunken heel pad!
            mediump float heel = length(vec2(q.x * 1.4, (q.y + 0.42) * 1.25)) - 0.52;
            mediump float cl0 = length(vec2((q.x + 0.36) * 2.6, (q.y - 0.34 + 0.14 * q.x) * 1.15)) - 0.32;
            mediump float cl1 = length(vec2(q.x * 2.8, (q.y - 0.48) * 1.05)) - 0.32;
            mediump float cl2 = length(vec2((q.x - 0.36) * 2.6, (q.y - 0.34 - 0.14 * q.x) * 1.15)) - 0.32;
            mediump float beastD = min(heel, min(cl0, min(cl1, cl2)));
            mask = smoothstep(0.14, -0.05, beastD);
            cavity = smoothstep(-0.01, -0.28, beastD);
        } else {
            mediump float arch = q.y - 0.14;
            mediump float archW = 0.54 - 0.14 * max(0.0, 1.0 - 5.6 * arch * arch);
            mediump float soleD = length(max(abs(vec2(q.x / archW, q.y)) - vec2(0.42, 0.52), 0.0)) - 0.42;
            mask = 1.0 - smoothstep(-0.12, 0.26, soleD);
            cavity = 1.0 - smoothstep(-0.29, 0.04, soleD);
        }
        if (mask < 0.02) discard;
        mediump float c = cos(v_info.x), s = sin(v_info.x);
        mediump vec2 sunLoc = vec2(u_sunDir.x * c + u_sunDir.z * s, -u_sunDir.x * s + u_sunDir.z * c);
        mediump vec2 gN = normalize(vec2(q.x * 1.5, q.y) + vec2(0.0001));
        mediump float rimSun = clamp(dot(gN, -sunLoc) * 0.65 + 0.35, 0.0, 1.0);
        mediump float tread = 0.97 + 0.22 * sin(q.y * 28.0 + abs(q.x) * 8.0);
        mediump vec3 deepBoot = (u_shSky * (isBeast ? 0.24 : 0.42) + u_sunCol * 0.06) * tread;
        if (isBeast) deepBoot = mix(deepBoot, vec3(0.22, 0.03, 0.03), cavity * 0.45);
        mediump vec3 rimSnow = mix(u_shSky * (isBeast ? 0.58 : 0.72), u_sunCol * 0.38 + u_shSky * 0.55, rimSun);
        // Human prints blend into the existing snow instead of a saturated sun outline.
        if (!isBeast) rimSnow = mix(deepBoot, vec3(0.84, 0.89, 0.96), 0.13 + 0.40 * rimSun);
        mediump vec3 col = mix(rimSnow, deepBoot, cavity);
        mediump float distFade = (1.0 - smoothstep(54.0, 88.0, v_info.w));
        fragColor = vec4(col, mask * v_info.z * distFade * (isBeast ? 0.92 : 0.52));
    } else {
        mediump float r2 = dot(v_local, v_local);
        mediump float sh = mix(0.32, 1.0, smoothstep(0.04, 0.70, r2));
        sh = clamp(mix(1.0, sh, u_decalStrength), 0.05, 1.0);
        fragColor = vec4(sh, sh, sh, 1.0);
    }
}
)";

// Coherent Dual-Scroll Clouds + Sun Disc + Aurora + Stars Sky Pass (GL_EQUAL z = 1.0!)
inline constexpr const char* kVS_Fullscreen = R"(#version 300 es
precision highp float;
out mediump vec2 v_uv;
void main() {
    vec2 p = vec2(float((gl_VertexID & 1) << 2) - 1.0, float((gl_VertexID & 2) << 1) - 1.0);
    v_uv = p * 0.5 + 0.5;
    gl_Position = vec4(p, 1.0, 1.0);
}
)";
inline constexpr const char* kFS_SkyClouds = R"(#version 300 es
precision mediump float;
in mediump vec2 v_uv;
uniform highp mat4 u_invViewProj;
uniform highp vec3 u_camPos;
uniform mediump vec3 u_sunDir;
uniform mediump vec3 u_sunCol;
uniform mediump vec3 u_shSky;
uniform highp vec2 u_windOffset;
uniform mediump float u_cloudCover;
uniform mediump float u_aurora;
uniform mediump float u_exposure;
uniform mediump vec4 u_cloudTuning0; // x=scale, y=shape, z=cover_bias, w=sun_lit
uniform mediump vec4 u_cloudTuning1; // x=contrast, y=warmth, z=shade
uniform mediump sampler2D u_skyLut;
uniform mediump sampler2D u_noiseLut;
layout(location = 0) out mediump vec4 fragColor;

void main() {
    highp vec4 wp = u_invViewProj * vec4(v_uv * 2.0 - 1.0, 1.0, 1.0);
    highp vec3 hDir = normalize(wp.xyz / wp.w - u_camPos);
    highp vec3 hSun = normalize(u_sunDir);
    mediump vec3 dir = hDir;
    mediump float az = atan(dir.x, (-dir.z == 0.0 && dir.x == 0.0) ? 1e-5 : -dir.z) * 0.15915494 + 0.5;
    mediump float elev = clamp((asin(clamp(dir.y, -0.99, 0.99)) / 1.5707963 + 0.06) / 0.65, 0.0, 1.0);

    // Tap 1: Base Rayleigh Atmospheric LUT
    mediump vec3 sky = texture(u_skyLut, vec2(az, elev)).rgb * 3.0;

    // Tap 2 & 3: Curved-Dome Seamless Cloud Layer (billowy 3D-lit day cumulus + zero night wind-wrap snaps!)
    if (dir.y > 0.004) {
        mediump vec2 domeUV = (dir.xz / (dir.y + 0.14)) * u_cloudTuning0.x;
        mediump float n1 = texture(u_noiseLut, fract(domeUV * 0.11 + u_windOffset)).r;
        mediump float n2 = texture(u_noiseLut, fract(domeUV * 0.28 - u_windOffset * 1.4)).a;
        mediump float puffW = clamp(0.36 * u_cloudTuning0.y, 0.08, 0.65);
        mediump float nMix = clamp((n1 * (1.0 - puffW) + n2 * puffW - 0.26) / 0.44, 0.0, 1.0);
        mediump float cThr = clamp(mix(0.66, 0.16, clamp(u_cloudCover + u_cloudTuning0.z, 0.0, 1.0)), 0.05, 0.92);
        mediump float softW = mix(0.16, 0.05, clamp((u_cloudTuning0.y - 0.4) * 0.6, 0.0, 1.0));
        mediump float cDens = smoothstep(cThr - softW, cThr + softW * 0.88, nMix);
        mediump float sunR1 = max(dot(dir, u_sunDir), 0.0);
        mediump float sr2 = sunR1 * sunR1;
        mediump float sunRim = sr2 * sr2 * sunR1;
        mediump float rawCrest = n1 * 0.76 + (1.0 - n2) * 0.24;
        mediump float topCrest = clamp((smoothstep(0.18, 0.84, rawCrest) - 0.5) * u_cloudTuning1.x + 0.5, 0.0, 1.0);
        mediump float edgeGlow = cDens * (1.0 - cDens * 0.70);
        mediump vec3 cloudShade = (u_shSky * 0.64 + vec3(0.10, 0.14, 0.21) * (1.0 - u_aurora * 0.75)) * u_cloudTuning1.z;
        mediump vec3 warmTint = vec3(1.20 * u_cloudTuning1.y, 1.13 * mix(1.0, u_cloudTuning1.y, 0.45), 1.03 / max(0.65, mix(1.0, u_cloudTuning1.y, 0.4)));
        mediump vec3 cloudSun = (warmTint * (1.0 - u_aurora * 0.82) + u_shSky * 0.44) + u_sunCol * ((0.26 + sunRim * 0.65 + edgeGlow * sunRim * 0.45) * u_cloudTuning0.w);
        mediump vec3 cloudLit = mix(cloudShade, cloudSun, topCrest);
        // Strictly highp chord-length comparison guarantees 100% round, non-pulsing Sun & Moon across every GPU!
        highp float sunChord = length(hDir - hSun);
        mediump float sunDisc = smoothstep(0.036, 0.025, float(sunChord)) * (1.0 - cDens);
        sky += u_sunCol * (sunDisc * 3.4);
        if (u_aurora > 0.25) {
            highp vec3 hMoon = normalize(vec3(-hSun.x * 0.82, max(0.32, -hSun.y + 0.42), -hSun.z * 0.82));
            highp float moonChord = length(hDir - hMoon);
            mediump float moonDisc = smoothstep(0.032, 0.023, float(moonChord)) * (1.0 - cDens) * clamp(u_aurora * 1.25, 0.0, 1.0);
            sky += vec3(0.76, 0.84, 0.98) * (moonDisc * 1.75);
        }
        if (u_aurora > 0.5) {
            mediump float curtain = smoothstep(0.60, 0.86, sin(domeUV.x * 1.8 + float(u_windOffset.x) * 6.2831853) * 0.5 + n2);
            sky += vec3(0.08, 0.62, 0.38) * (curtain * (1.0 - cDens) * 0.48);
            sky += smoothstep(0.92, 0.98, n2 * n1) * (1.0 - cDens) * 0.5;
        }
        sky = mix(sky, cloudLit, cDens * smoothstep(0.004, 0.08, dir.y));
    }
    // Retain a cool, dim cloud ceiling when sunlight fades.
    sky = mix(min(sky, u_shSky * 1.15 + vec3(0.021,0.045,0.078)), sky, smoothstep(0.02,0.45,u_sunCol.r));
    sky *= (u_exposure * 0.78);
    sky = (sky * (2.51 * sky + 0.03)) / (sky * (2.43 * sky + 0.59) + 0.14);
    fragColor = vec4(sqrt(max(sky, 0.0)), 1.0);
}
)";

// Unified 1-Draw Procedural Particles: Cold Breath Mist [0..17], Fire [18..81], Chimney [130..153], Water Splashes [82..129], Snow/Rain [154..411]
inline constexpr const char* kVS_Weather = R"(#version 300 es
precision highp float;
uniform mat4 u_viewProj;
uniform highp vec3 u_camPos;
uniform mediump vec3 u_camFwd;
uniform mediump vec3 u_camRight;
uniform highp vec3 u_campPos;
uniform highp vec4 u_splashes[4];
uniform highp vec4 u_splashAge;
uniform mediump vec4 u_camVel;
uniform mediump vec3 u_sunDir;
uniform mediump vec3 u_sunCol;
uniform mediump vec3 u_shSky;
uniform mediump float u_exposure;
uniform highp vec4 u_casc0;
uniform mediump float u_cascSlot0;
uniform mediump sampler2DArray u_casc3d;
uniform float u_time;
uniform float u_partMode; // >0 Snow | <0 Rain
uniform float u_coldAmt;
uniform highp vec4 u_cabinSmoke; // xyz=chimney top rel pos, w=smoke intensity (0..1)
out mediump vec4 v_tint_blend; // rgb=premult color, a=alpha (0=additive glow, >0=vapor mist)
out mediump vec2 v_uv;
float hsh(int i) { uint n = uint(i) * 747796405u + 2891336453u; n = ((n >> ((n >> 28u) + 4u)) ^ n) * 277803737u; return float(n ^ (n >> 22u)) / 4294967295.0; }
void main() {
    int p = gl_VertexID / 6, v = gl_VertexID % 6;
    int triV = (v == 3) ? 2 : ((v == 4) ? 1 : ((v == 5) ? 3 : v));
    float qx = (triV & 1) == 0 ? -1.0 : 1.0;
    float qy = (triV >> 1) == 0 ? 1.0 : -1.0;
    v_uv = vec2(qx, qy);

    if (p < 18) {
        // Exhale vapor stream every 3.2s right in front of the cold winter walker
        float cycle = fract(u_time / 3.2 - float(p) * 0.026);
        float exh = cycle / 0.58;
        if (u_coldAmt < 0.05 || exh > 1.0) { gl_Position = vec4(2.0, 2.0, 2.0, 1.0); v_tint_blend = vec4(0.0); return; }
        vec3 upVec = normalize(cross(u_camRight, u_camFwd));
        float spx = (hsh(p * 11 + 1) - 0.5) * (0.03 + exh * 0.14);
        float spy = (hsh(p * 11 + 2) - 0.5) * (0.02 + exh * 0.08);
        vec3 center = u_camPos + u_camFwd * (0.42 + exh * 0.92 + hsh(p * 11) * 0.14)
                               + u_camRight * (0.03 + spx + sin(u_time * 2.4 + float(p)) * 0.035)
                               + upVec * (-0.23 + exh * 0.20 + spy);
        float alpha = sin(exh * 3.14159265) * (1.0 - exh * 0.35) * 0.095 * u_coldAmt;
        vec3 mistCol = vec3(0.84, 0.90, 0.97);
        v_tint_blend = vec4(mistCol * alpha, alpha);
        vec4 cp = u_viewProj * vec4(center, 1.0);
        float r = (0.058 + exh * 0.14) * max(cp.w * 0.55, 0.35);
        cp.xy += vec2(qx * r * 0.62, qy * r);
        gl_Position = cp;
        return;
    }

    // Reuse the last eight ember slots for a short plume over the fire.
    if ((p >= 74 && p < 82) || (p >= 130 && p < 154)) {
        bool camp = p < 82;
        float strength = camp ? 0.55 : u_cabinSmoke.w;
        vec3 source = camp ? u_campPos + vec3(0,0.28,0) : u_cabinSmoke.xyz;
        float dist = length(source - u_camPos);
        if (strength < 0.04 || dist > (camp ? 38.0 : 96.0)) {
            gl_Position = vec4(2.0,2.0,2.0,1.0);
            v_tint_blend = vec4(0);
            return;
        }
        float seed = hsh(p*13);
        float life = fract(u_time * (camp ? 0.36 : 0.14) + float(p) * (camp ? 0.125 : 1.0/24.0));
        float height = camp ? 2.25 : 7.8;
        float rise = height*life*(1.25 - 0.25*life);
        float gust = u_time*0.87 - life*5.0;
        float bend = rise * (0.10 + 0.56*life + 0.42*abs(u_partMode));
        float curl = sin(gust + 0.36*seed)*rise*0.12;
        vec3 center = source + vec3(bend + curl, rise, 0.36*bend + 0.11*rise*cos(gust));
        float width = (camp ? 0.18 : 0.24) + rise*(0.17 + 0.08*seed);
        float phase = seed*6.283 + life*2.0;
        vec2 q = mat2(cos(phase),sin(phase),-sin(phase),cos(phase)) * vec2(qx, qy*1.32);
        vec3 up = cross(u_camRight,u_camFwd);
        gl_Position = u_viewProj * vec4(center + width*(q.x*u_camRight + q.y*up),1);
        float alpha = (0.28 + 0.12*seed)*strength*smoothstep(0.0,0.07,life)*(1.0-life)*(1.0-life);
        alpha *= smoothstep(0.6,2.0,dist)*(1.0-smoothstep(0.75,1.0,dist/(camp ? 38.0 : 96.0)));
        vec3 tint = vec3(0.32,0.35,0.38) + 0.26*u_shSky + 0.05*u_sunCol;
        if (camp) tint += vec3(0.58,0.23,0.06)*(1.0-life);
        v_tint_blend = vec4(tint * alpha, alpha);
        return;
    }

    if (p < 82) {
        // Campfire rising flame tongues [18..45] & floating hot orange sparks [46..73]
        bool isFlame = (p < 46);
        float life = fract(u_time * (isFlame ? 1.55 : 0.72) + hsh(p * 7 + 3));
        float ang = hsh(p * 7 + 1) * 6.2831853 + sin(u_time * 3.2 + float(p)) * 0.45;
        float rad = (isFlame ? 0.16 : 0.22) * (isFlame ? (1.0 - life * 0.78) : (0.4 + life * 1.4)) * (0.35 + hsh(p * 7 + 2) * 0.75);
        float maxH = isFlame ? 0.48 : 1.95;
        vec3 center = u_campPos + vec3(cos(ang) * rad, 0.08 + life * maxH, sin(ang) * rad);
        float fade = sin(life * 3.14159265);
        vec3 fireCol = isFlame
            ? mix(vec3(1.0, 0.78, 0.24), vec3(1.0, 0.36, 0.04), life) * (fade * 0.48)
            : vec3(1.0, 0.58, 0.14) * (fade * 0.75);
        v_tint_blend = vec4(fireCol, 0.0); // Pure additive fire/spark luminescence!
        vec4 cp = u_viewProj * vec4(center, 1.0);
        float nearFade = smoothstep(0.5, 1.5, cp.w) * smoothstep(42.0, 18.0, cp.w);
        v_tint_blend.rgb *= nearFade;
        float szX = (isFlame ? 0.065 * (1.0 - life * 0.55) : 0.011) * max(cp.w * 0.45, 0.30);
        float szY = (isFlame ? 0.125 * (1.0 - life * 0.45) : 0.018) * max(cp.w * 0.45, 0.30);
        cp.xy += vec2(qx * szX, qy * szY);
        gl_Position = cp;
        return;
    }

    if (p < 130) {
        // 48 Velocity-Stretched Translucent Crown Spray & Droplet Beads (4 emitters x 12 beads!)
        int sp_id = (p - 82) / 12;
        int dr = (p - 82) % 12;
        highp vec4 spw = u_splashes[sp_id];
        float age = (sp_id == 0) ? float(u_splashAge.x) : ((sp_id == 1) ? float(u_splashAge.y) : ((sp_id == 2) ? float(u_splashAge.z) : float(u_splashAge.w)));
        if (spw.w < 0.05) { gl_Position = vec4(2.0, 2.0, 2.0, 1.0); v_tint_blend = vec4(0.0); return; }
        float amp = clamp(float(spw.w), 0.15, 1.5);
        float life = (dr < 6)
            ? clamp(age * (1.25 + hsh(p * 11) * 0.35), 0.0, 1.0)
            : fract(u_time * (2.15 + hsh(p * 13 + 2) * 0.85) + float(dr) * 0.1667);
        if (life >= 0.99) { gl_Position = vec4(2.0, 2.0, 2.0, 1.0); v_tint_blend = vec4(0.0); return; }
        float ang = hsh(p * 17 + 5) * 6.2831853 + float(dr) * 0.5236;
        float radSpd = (0.48 + hsh(p * 19 + 3) * 0.82) * amp;
        float upSpd = (1.75 + hsh(p * 23 + 1) * 1.25) * amp;
        vec3 center = spw.xyz + vec3(cos(ang) * radSpd * life, max(0.02, upSpd * life - 4.4 * life * life + 0.03), sin(ang) * radSpd * life);
        // Zero-fragment-tap Vertex Lighting: sample Cascaded3D shadow & GI once per droplet + sun forward scatter + camp bounce!
        highp vec2 scUV = clamp(((center.xz - u_casc0.xy) * u_casc0.zw) * 0.5, vec2(0.002), vec2(0.498));
        mediump vec4 wm = textureLod(u_casc3d, vec3(scUV, 1.0 + u_cascSlot0), 0.0);
        mediump float sunVis = smoothstep(0.08, 0.92, float(wm.a));
        mediump vec3 viewDir = normalize(u_camPos - center);
        mediump float fwdScatter = pow(max(dot(-viewDir, u_sunDir), 0.0), 3.0) * sunVis;
        mediump float cDist2 = dot(center - u_campPos, center - u_campPos);
        mediump vec3 fireBounce = vec3(1.0, 0.48, 0.14) * clamp(1.0 - cDist2 * 0.015, 0.0, 1.0) * 0.55;
        mediump vec3 litWater = (vec3(0.28, 0.44, 0.50) * (u_shSky * 0.95 + vec3(0.18))
                               + u_sunCol * ((0.50 + fwdScatter * 0.95) * sunVis)
                               + vec3(wm.r, wm.g, mix(wm.r, wm.g, 0.5)) * 0.42
                               + fireBounce) * u_exposure;
        litWater = (litWater * (2.51 * litWater + 0.03)) / (litWater * (2.43 * litWater + 0.59) + 0.14);
        float alpha = sin(life * 3.14159265) * 0.86 * clamp(amp, 0.40, 1.0);
        vec4 cp = u_viewProj * vec4(center, 1.0);
        float nearFade = smoothstep(0.35, 1.2, cp.w) * smoothstep(52.0, 22.0, cp.w);
        v_tint_blend = vec4(litWater, alpha * nearFade + 2.0);
        float szX = (0.011 + (1.0 - life) * 0.011) * amp * max(cp.w * 0.45, 0.35);
        float szY = (0.028 + abs(upSpd - 8.8 * life) * 0.010) * amp * max(cp.w * 0.45, 0.35);
        cp.xy += vec2(qx * szX, qy * szY);
        gl_Position = cp;
        return;
    }


    int sp = p - 154;
    float sx = (hsh(sp * 3) - 0.5) * 24.0, sy0 = hsh(sp * 3 + 1) * 16.0, sz = (hsh(sp * 3 + 2) - 0.5) * 24.0;
    float fallSpd = u_partMode > 0.0 ? 2.8 : 16.0;
    float windDrift = u_partMode > 0.0 ? u_time * 1.9 : 0.0;
    vec3 center = u_camPos + vec3(mod(sx + windDrift + sin(u_time * 1.4 + float(sp)) * 0.6 + 12.0, 24.0) - 12.0,
                                  mod(sy0 - u_time * fallSpd, 16.0) - 5.0,
                                  mod(sz + windDrift * 0.4 + 12.0, 24.0) - 12.0);
    vec3 wPos = center - clamp(u_camVel.xyz * (qy > 0.0 ? 0.010 : 0.0), vec3(-0.03), vec3(0.03));
    vec4 cp = u_viewProj * vec4(wPos, 1.0);
    float nearFade = smoothstep(1.2, 3.0, cp.w);
    float alpha = smoothstep(14.0, 2.2, length(center - u_camPos)) * nearFade * (u_partMode > 0.0 ? 0.90 : 0.65);
    v_tint_blend = vec4(vec3(alpha), -1.0); // Sentinel a < 0 multiplies with u_shSky!
    float szX = (u_partMode > 0.0 ? 0.013 : 0.006) * max(cp.w * 0.42, 0.35);
    float szY = (u_partMode > 0.0 ? 0.028 : 0.22) * max(cp.w * 0.42, 0.35);
    cp.xy += vec2(qx * szX, qy * szY);
    gl_Position = cp;
}
)";
inline constexpr const char* kFS_Weather = R"(#version 300 es
precision mediump float;
in mediump vec4 v_tint_blend;
in mediump vec2 v_uv;
uniform mediump vec3 u_shSky;
uniform mediump vec3 u_sunDir;
uniform mediump vec3 u_sunCol;
uniform mediump vec3 u_camRight;
layout(location = 0) out mediump vec4 fragColor;
void main() {
    mediump float r2 = dot(v_uv, v_uv);
    mediump float soft = clamp(1.0 - r2, 0.0, 1.0);
    mediump float fall = soft * soft;
    if (v_tint_blend.a < -0.5) {
        fragColor = vec4((vec3(0.86, 0.92, 1.0) + u_shSky * 0.7) * (v_tint_blend.r * fall), 0.0);
    } else if (v_tint_blend.a >= 1.5) {
        // Lit directional water splash: broken spray silhouette + dark teal underside + bright sunlit meniscus glint!
        mediump float baseA = clamp(v_tint_blend.a - 2.0, 0.0, 1.0);
        mediump float mistTear = 0.65 + 0.35 * sin(v_uv.x * 7.5 + v_uv.y * 5.2) * cos(v_uv.y * 6.4 - v_uv.x * 3.1);
        mediump float shape = smoothstep(1.0, 0.22, r2 * mix(1.22, 0.85, mistTear)) * mistTear;
        mediump float sunSide = dot(normalize(vec3(v_uv, 0.65)), normalize(vec3(dot(u_sunDir, u_camRight), max(0.15, u_sunDir.y), 0.45)));
        mediump float fresRim = smoothstep(0.10, 0.88, r2) * smoothstep(0.0, 0.80, sunSide);
        mediump float specDrop = pow(max(0.0, sunSide), 6.0) * smoothstep(0.88, 0.14, r2);
        mediump vec3 bodyCol = mix(v_tint_blend.rgb * 0.42, v_tint_blend.rgb * 1.10, clamp(sunSide * 0.5 + 0.5, 0.0, 1.0));
        mediump vec3 glintCol = u_sunCol * (fresRim * 0.48 + specDrop * 0.95);
        mediump float outA = clamp(baseA * shape * 0.78, 0.0, 0.82);
        fragColor = vec4((bodyCol + glintCol) * outA, outA);
    } else {
        fragColor = vec4(v_tint_blend.rgb * fall, v_tint_blend.a * fall);
    }
}
)";

// Organic Volumetric Sun Crepuscular Shafts (tangent-basis noise streaks + 2 CASCADED_3D probes = 3 Taps!)
inline constexpr const char* kVS_SunShafts = R"(#version 300 es
precision highp float;
out mediump vec2 v_uv;
void main() {
    vec2 p = vec2(float((gl_VertexID & 1) << 2) - 1.0, float((gl_VertexID & 2) << 1) - 1.0);
    v_uv = p * 0.5 + 0.5;
    gl_Position = vec4(p, 1.0, 1.0);
}
)";
inline constexpr const char* kFS_SunShafts = R"(#version 300 es
precision mediump float;
in mediump vec2 v_uv;
uniform highp mat4 u_invViewProj;
uniform highp vec3 u_camPos;
uniform mediump vec3 u_sunDir;
uniform mediump vec3 u_sunCol;
uniform highp vec4 u_casc0;
uniform mediump float u_cascSlot0;
uniform mediump float u_exposure;
uniform highp vec2 u_windOffset;
uniform mediump sampler2DArray u_casc3d;
uniform mediump sampler2D u_noiseLut;
layout(location = 0) out mediump vec4 fragColor;
void main() {
    highp vec4 wp = u_invViewProj * vec4(v_uv * 2.0 - 1.0, 1.0, 1.0);
    mediump vec3 ray = normalize(wp.xyz / wp.w - u_camPos);
    mediump float sunAlign = max(dot(ray, u_sunDir), 0.0);
    if (sunAlign < 0.30 || ray.y < -0.06) { fragColor = vec4(0.0); return; }

    mediump vec3 sunR = normalize(cross(vec3(0.0, 1.0, 0.0), u_sunDir));
    mediump vec3 sunU = cross(u_sunDir, sunR);
    mediump vec2 proj = vec2(dot(ray, sunR), dot(ray, sunU));
    mediump float qAng = proj.y / max(abs(proj.x) + abs(proj.y), 0.001);
    mediump float ang = (proj.x >= 0.0 ? qAng : 2.0 - qAng) * 1.5707963;
    mediump float rad = length(proj);

    highp vec3 p1 = u_camPos + ray * 6.0;
    highp vec3 p2 = u_camPos + ray * 14.0;
    highp vec2 r1 = clamp(((p1.xz - u_casc0.xy) * u_casc0.zw) * 0.5, vec2(0.004), vec2(0.496));
    highp vec2 r2 = clamp(((p2.xz - u_casc0.xy) * u_casc0.zw) * 0.5, vec2(0.004), vec2(0.496));
    mediump float sh1 = smoothstep(0.04, 0.96, textureLod(u_casc3d, vec3(r1, 1.0 + u_cascSlot0), 0.0).a);
    mediump float sh2 = smoothstep(0.04, 0.96, textureLod(u_casc3d, vec3(r2, 2.0 + u_cascSlot0), 0.0).a);
    mediump float vis = mix(0.24, 1.0, 0.55 * sh1 + 0.45 * sh2);

    mediump vec4 nl = texture(u_noiseLut, vec2(ang * 0.1591549 + float(u_windOffset.x) * 0.08, rad * 0.35));
    mediump float stream = smoothstep(0.22, 0.86, nl.r * 0.65 + nl.a * 0.35);
    mediump float sa2 = sunAlign * sunAlign;
    mediump float sa4 = sa2 * sa2;
    mediump float halo = (sa4 * sunAlign) * 0.32 + (sa4 * sa4 * sa4 * sa4 * sa2) * 0.42;
    mediump float glow = halo * (0.40 + 0.78 * stream) * vis * smoothstep(-0.04, 0.16, ray.y) * 0.105 * u_exposure;
    fragColor = vec4(u_sunCol * glow, 1.0);
}
)";

// 0-Tap Touch & Key HUD Pills ([FLY] [CUT] [LIT] [SET]) + Crosshair + Expandable Settings Drawer (up to 78 verts!)
inline constexpr const char* kVS_Hud = R"(#version 300 es
precision highp float;
out mediump vec2 v_uv;
out mediump float v_id;
void main() {
    int qid = gl_VertexID / 6;
    int vid = gl_VertexID % 6;
    float ux = (vid == 1 || vid == 2 || vid == 4) ? 1.0 : 0.0;
    float uy = (vid == 2 || vid == 4 || vid == 5) ? 1.0 : 0.0;
    vec4 r = vec4(-0.004, -0.009, 0.004, 0.009);
    if (qid == 0)      r = vec4(-0.88, 0.73, -0.66, 0.91); // Top-Left [FLY]
    else if (qid == 1) r = vec4(-0.62, 0.73, -0.40, 0.91); // Top-Left-2 [CUT]
    else if (qid == 2) r = vec4(-0.36, 0.73, -0.14, 0.91); // Top-Left-3 [LIT]
    else if (qid == 3) r = vec4( 0.62, 0.73,  0.84, 0.91); // Top-Right [SET]
    else if (qid == 4) r = vec4(-0.004, -0.009, 0.004, 0.009); // Crosshair dot
    else if (qid == 5) r = vec4(-0.88,  0.35, -0.04, 0.52);   // Live Stats Overlay Bar (shifted cleanly below status strip)
    else if (qid == 6) r = vec4(-0.10,  0.73,  0.11, 0.91);   // Top [ACT] (Board / Stove / Tea / Haul / Marker)
    else if (qid == 7) r = vec4( 0.14,  0.73,  0.35, 0.91);   // Top [ATK] (Iron / Heated Spear)
    else if (qid == 8) r = vec4( 0.38,  0.73,  0.59, 0.91);   // Top [RAD] (Walkie PTT)
    else if (qid == 9) r = vec4(-0.88,  0.54, -0.04, 0.70);   // Survival Status Strip (Warmth / Dread / Day / Cabin / Armor)
    else if (qid == 10) r = vec4(-1.0, -1.0, 1.0, 1.0);        // Cold-Snap Edge Frost & Walkie Crackle Vignette
    else if (qid == 11) r = vec4( 0.24, -0.90,  0.88, 0.68);  // Settings Drawer Backdrop
    else {
        int row = qid - 12;
        float rTop = 0.65 - float(row) * 0.138;
        r = vec4(0.26, rTop - 0.122, 0.86, rTop);
    }
    v_uv = vec2(ux, uy);
    v_id = float(qid);
    gl_Position = vec4(mix(r.x, r.z, ux), mix(r.y, r.w, uy), 0.0, 1.0);
}
)";
inline constexpr const char* kFS_Hud = R"(#version 300 es
precision mediump float;
in mediump vec2 v_uv;
in mediump float v_id;
uniform mediump float u_isFlying;
uniform mediump float u_pomOn;
uniform mediump float u_flashOn;
uniform mediump float u_menuOpen;
uniform mediump float u_blurLevel;
uniform mediump float u_flashMode;
uniform mediump float u_raysOn;
uniform mediump float u_reflOn;
uniform mediump float u_lodLevel;
uniform mediump float u_showStats;
uniform mediump float u_timeMode;
uniform mediump float u_weatherIdx;
uniform mediump float u_biomeIdx;
uniform mediump float u_statFps;
uniform mediump float u_statTrisK;
uniform mediump float u_statPixelsK;
uniform mediump float u_statDraws;
uniform mediump vec4 u_survHud0; // x=temp(0..1), y=dread(0..1), z=spearHeat(0..1), w=coldSnap(0..1)
uniform mediump vec4 u_survHud1; // x=day(1..12), y=cabinBoards(0..4), z=beastArmor(0..1), w=walkieOn(0/1)+static
uniform mediump float u_haulingOn;
layout(location = 0) out mediump vec4 fragColor;

mediump float sdBox(mediump vec2 p, mediump vec2 b) {
    mediump vec2 d = abs(p) - b;
    return length(max(d, 0.0)) + min(max(d.x, d.y), 0.0);
}
mediump float sdSeg(mediump vec2 p, mediump vec2 a, mediump vec2 b) {
    mediump vec2 pa = p - a, ba = b - a;
    mediump float h = clamp(dot(pa, ba) / max(dot(ba, ba), 0.0001), 0.0, 1.0);
    return length(pa - ba * h);
}
mediump float sdChar14(mediump vec2 p, int m) {
    mediump float d = 1.0;
    if ((m & 1) != 0)    d = min(d, sdSeg(p, vec2(-0.34, 0.56), vec2( 0.34, 0.56)));
    if ((m & 2) != 0)    d = min(d, sdSeg(p, vec2( 0.34, 0.56), vec2( 0.34, 0.00)));
    if ((m & 4) != 0)    d = min(d, sdSeg(p, vec2( 0.34, 0.00), vec2( 0.34,-0.56)));
    if ((m & 8) != 0)    d = min(d, sdSeg(p, vec2(-0.34,-0.56), vec2( 0.34,-0.56)));
    if ((m & 16) != 0)   d = min(d, sdSeg(p, vec2(-0.34, 0.00), vec2(-0.34,-0.56)));
    if ((m & 32) != 0)   d = min(d, sdSeg(p, vec2(-0.34, 0.56), vec2(-0.34, 0.00)));
    if ((m & 64) != 0)   d = min(d, sdSeg(p, vec2(-0.34, 0.00), vec2( 0.00, 0.00)));
    if ((m & 128) != 0)  d = min(d, sdSeg(p, vec2( 0.00, 0.00), vec2( 0.34, 0.00)));
    if ((m & 256) != 0)  d = min(d, sdSeg(p, vec2( 0.00, 0.56), vec2( 0.00, 0.00)));
    if ((m & 512) != 0)  d = min(d, sdSeg(p, vec2( 0.00, 0.00), vec2( 0.00,-0.56)));
    if ((m & 1024) != 0) d = min(d, sdSeg(p, vec2(-0.34, 0.56), vec2( 0.00, 0.00)));
    if ((m & 2048) != 0) d = min(d, sdSeg(p, vec2( 0.34, 0.56), vec2( 0.00, 0.00)));
    if ((m & 4096) != 0) d = min(d, sdSeg(p, vec2(-0.34,-0.56), vec2( 0.00, 0.00)));
    if ((m & 8192) != 0) d = min(d, sdSeg(p, vec2( 0.34,-0.56), vec2( 0.00, 0.00)));
    return d - 0.11;
}
mediump float drawWord4(mediump vec2 uv, mediump vec4 rect, int m0, int m1, int m2, int m3) {
    if (uv.x < rect.x || uv.x > rect.z || uv.y < rect.y || uv.y > rect.w) return 1.0;
    mediump vec2 lu = (uv - rect.xy) / (rect.zw - rect.xy);
    int slot = int(clamp(floor(lu.x * 4.0), 0.0, 3.0));
    int m = (slot == 0) ? m0 : ((slot == 1) ? m1 : ((slot == 2) ? m2 : m3));
    if (m == 0) return 1.0;
    mediump vec2 cp = vec2((fract(lu.x * 4.0) - 0.5) * 1.15, (lu.y - 0.5) * 1.55);
    return sdChar14(cp, m);
}
int digitMask(int d) {
    if (d <= 0) return 63; if (d == 1) return 6;   if (d == 2) return 219; if (d == 3) return 207;
    if (d == 4) return 230; if (d == 5) return 237; if (d == 6) return 253; if (d == 7) return 7;
    if (d == 8) return 255; return 239;
}
mediump float drawNum4(mediump vec2 uv, mediump vec4 rect, int val, int suffixMask) {
    int n = clamp(val, 0, 999);
    int d0 = n / 100;
    int d1 = (n / 10) % 10;
    int d2 = n % 10;
    int m0 = (d0 > 0) ? digitMask(d0) : 0;
    int m1 = (d0 > 0 || d1 > 0) ? digitMask(d1) : 0;
    int m2 = digitMask(d2);
    return drawWord4(uv, rect, m0, m1, m2, suffixMask);
}
void main() {
    if (v_id > 3.5 && v_id < 4.5) {
        mediump float d = length(v_uv - 0.5);
        fragColor = vec4(0.95, 0.98, 1.0, smoothstep(0.48, 0.25, d) * 0.72);
        return;
    }
    if (v_id > 4.5 && v_id < 5.5) {
        if (u_showStats < 0.5) discard;
        mediump vec2 p = (v_uv - 0.5) * vec2(3.8, 1.0);
        mediump float pill = sdBox(p, vec2(1.82, 0.42)) - 0.05;
        if (pill > 0.01) discard;
        mediump float edge = smoothstep(0.015, -0.015, abs(pill) - 0.014);
        // Single-eval glyph dispatch across all 8 fields (prevents 8x sdChar14 register bloat on Mali!)
        mediump vec4 rc = vec4(0.0);
        int g0=0, g1=0, g2=0, g3=0;
        if (v_uv.y >= 0.56 && v_uv.y <= 0.88) {
            if (v_uv.x >= 0.04 && v_uv.x <= 0.22)      { rc = vec4(0.04, 0.56, 0.22, 0.88); g0=113; g1=243; g2=237; }
            else if (v_uv.x >= 0.24 && v_uv.x <= 0.46) { rc = vec4(0.24, 0.56, 0.46, 0.88); int n = clamp(int(u_statFps + 0.5), 0, 999); g0=(n/100>0)?digitMask(n/100):0; g1=(n>=10)?digitMask((n/10)%10):0; g2=digitMask(n%10); }
            else if (v_uv.x >= 0.52 && v_uv.x <= 0.70) { rc = vec4(0.52, 0.56, 0.70, 0.88); g0=783; g1=8435; g2=12342; }
            else if (v_uv.x >= 0.72 && v_uv.x <= 0.96) { rc = vec4(0.72, 0.56, 0.96, 0.88); int n = clamp(int(u_statDraws + 0.5), 0, 999); g0=(n/100>0)?digitMask(n/100):0; g1=(n>=10)?digitMask((n/10)%10):0; g2=digitMask(n%10); }
        } else if (v_uv.y >= 0.12 && v_uv.y <= 0.44) {
            if (v_uv.x >= 0.04 && v_uv.x <= 0.22)      { rc = vec4(0.04, 0.12, 0.22, 0.44); g0=769; g1=8435; g2=777; }
            else if (v_uv.x >= 0.24 && v_uv.x <= 0.48) { rc = vec4(0.24, 0.12, 0.48, 0.44); int n = clamp(int(u_statTrisK + 0.5), 0, 999); g0=(n/100>0)?digitMask(n/100):0; g1=(n>=10)?digitMask((n/10)%10):0; g2=digitMask(n%10); g3=10352; }
            else if (v_uv.x >= 0.52 && v_uv.x <= 0.66) { rc = vec4(0.52, 0.12, 0.66, 0.44); g0=243; g1=15360; }
            else if (v_uv.x >= 0.68 && v_uv.x <= 0.96) { rc = vec4(0.68, 0.12, 0.96, 0.44); int n = clamp(int(u_statPixelsK + 0.5), 0, 999); g0=(n/100>0)?digitMask(n/100):0; g1=(n>=10)?digitMask((n/10)%10):0; g2=digitMask(n%10); g3=10352; }
        }
        mediump float sd = (rc.z > rc.x) ? drawWord4(v_uv, rc, g0, g1, g2, g3) : 1.0;
        mediump float txt = smoothstep(0.04, -0.02, sd);
        mediump vec3 c = mix(vec3(0.04, 0.08, 0.12), vec3(0.32, 0.72, 0.90), edge * 0.80);
        c = mix(c, vec3(0.84, 0.97, 1.0), txt);
        fragColor = vec4(c, 0.86);
        return;
    }
    if (v_id > 5.5 && v_id < 8.5) {
        // Top-Bar Action Pills: qid 6 [ACT], qid 7 [ATK], qid 8 [RAD]
        mediump vec2 p = (v_uv - 0.5) * vec2(2.4, 1.0);
        mediump float pill = length(max(abs(p) - vec2(0.86, 0.22), 0.0)) - 0.22;
        if (pill > 0.02) discard;
        int idI = int(v_id + 0.5);
        bool hi = (idI == 6 && u_haulingOn > 0.5) || (idI == 7 && u_survHud0.z > 0.25) || (idI == 8 && u_survHud1.w > 0.5);
        mediump vec3 bg = (idI == 7 && u_survHud0.z > 0.25) ? vec3(0.46, 0.22, 0.06) : (hi ? vec3(0.12, 0.44, 0.58) : vec3(0.05, 0.08, 0.12));
        mediump vec3 bCol = (idI == 7 && u_survHud0.z > 0.25) ? vec3(1.0, 0.62, 0.20) : (hi ? vec3(0.45, 0.92, 1.0) : vec3(0.55, 0.68, 0.78));
        mediump float border = smoothstep(0.02, -0.02, abs(pill) - 0.018);
        int t0 = (idI == 6) ? 247 : ((idI == 7) ? 247 : 8435);
        int t1 = (idI == 6) ? 57  : ((idI == 7) ? 769 : 247);
        int t2 = (idI == 6) ? 769 : ((idI == 7) ? 10352 : 783); // ACT | ATK | RAD
        mediump float wd = drawWord4(v_uv, vec4(0.18, 0.24, 0.88, 0.76), t0, t1, t2, 0);
        mediump float ink = smoothstep(0.04, -0.02, wd);
        mediump vec3 outCol = mix(bg, bCol, border * 0.85);
        outCol = mix(outCol, hi ? vec3(1.0, 0.96, 0.78) : vec3(0.92, 0.96, 1.0), ink * 0.96);
        fragColor = vec4(outCol, mix(0.68, 0.92, max(border, ink)));
        return;
    }
    if (v_id > 8.5 && v_id < 9.5) {
        // Survival HUD Strip: Temp/Warmth Bar, Dread/Fear Bar, Day Counter, 4 Cabin Board Pips, Frost Armor Bar!
        mediump vec2 p = (v_uv - 0.5) * vec2(3.8, 1.0);
        mediump float pill = sdBox(p, vec2(1.82, 0.42)) - 0.05;
        if (pill > 0.01) discard;
        mediump float edge = smoothstep(0.015, -0.015, abs(pill) - 0.014);
        mediump vec3 c = mix(vec3(0.04, 0.07, 0.11), vec3(0.32, 0.64, 0.84), edge * 0.75);
        if (v_uv.y >= 0.58 && v_uv.y <= 0.84) {
            // Row 1: Warmth (x 0.05..0.44) + Dread (x 0.50..0.88) + Day Number (x 0.89..0.98)
            if (v_uv.x >= 0.05 && v_uv.x <= 0.44) {
                mediump float f = (v_uv.x - 0.05) / 0.39;
                c = (f <= u_survHud0.x) ? mix(vec3(0.20, 0.72, 1.0), vec3(1.0, 0.58, 0.16), u_survHud0.x) : vec3(0.14, 0.19, 0.25);
            } else if (v_uv.x >= 0.50 && v_uv.x <= 0.86) {
                mediump float f = (v_uv.x - 0.50) / 0.36;
                c = (f <= u_survHud0.y) ? mix(vec3(0.45, 0.25, 0.78), vec3(0.96, 0.16, 0.22), u_survHud0.y) : vec3(0.16, 0.13, 0.20);
            }
        } else if (v_uv.y >= 0.16 && v_uv.y <= 0.42) {
            // Row 2: Cabin Window Shields (x 0.05..0.36) + Wendigo Frost Armor (x 0.42..0.78) + Day Readout (x 0.80..0.97)
            if (v_uv.x >= 0.05 && v_uv.x <= 0.36) {
                mediump float sf = (v_uv.x - 0.05) / 0.31;
                int pi = int(floor(sf * 4.0));
                if (fract(sf * 4.0) < 0.76) c = (pi < int(u_survHud1.y + 0.5)) ? vec3(0.88, 0.64, 0.28) : vec3(0.18, 0.20, 0.24);
            } else if (v_uv.x >= 0.42 && v_uv.x <= 0.76) {
                mediump float f = (v_uv.x - 0.42) / 0.34;
                c = (f <= u_survHud1.z) ? vec3(0.64, 0.90, 1.0) : vec3(0.20, 0.10, 0.12);
            }
        }
        mediump float dTxt = drawNum4(v_uv, vec4(0.80, 0.14, 0.98, 0.46), int(u_survHud1.x + 0.5), 0);
        c = mix(c, vec3(0.92, 0.98, 1.0), smoothstep(0.04, -0.02, dTxt));
        fragColor = vec4(c, 0.84);
        return;
    }
    if (v_id > 9.5 && v_id < 10.5) {
        // Cold-Snap Edge Frost & Walkie RF Static Overlay (zero FBO cost!)
        mediump float cs = u_survHud0.w;
        mediump float wk = max(0.0, u_survHud1.w - 1.0);
        if (cs < 0.03 && wk < 0.03) discard;
        mediump vec2 ed = abs(v_uv * 2.0 - 1.0);
        mediump float borderD = max(ed.x, ed.y);
        if (borderD < 0.68 && wk < 0.05) discard;
        mediump float rime = smoothstep(0.68, 1.0, borderD) * cs;
        mediump float cryst = 0.65 + 0.35 * sin(v_uv.x * 95.0 + v_uv.y * 70.0) * cos(v_uv.y * 88.0 - v_uv.x * 52.0);
        mediump float frostA = clamp(rime * cryst * 0.58 + wk * 0.06 * fract(sin(dot(gl_FragCoord.xy, vec2(12.9, 78.2))) * 437.5), 0.0, 0.62);
        mediump vec3 frostCol = mix(vec3(0.62, 0.86, 1.0), vec3(0.92, 0.97, 1.0), cryst);
        fragColor = vec4(frostCol, frostA);
        return;
    }
    if (v_id > 10.5 && v_id < 11.5) {
        // Settings Drawer Backdrop
        mediump vec2 p = (v_uv - 0.5) * vec2(2.0, 1.0);
        mediump float box = sdBox(p, vec2(0.96, 0.47)) - 0.025;
        if (box > 0.01) discard;
        mediump float edge = smoothstep(0.01, -0.01, abs(box) - 0.010);
        mediump vec3 c = mix(vec3(0.04, 0.07, 0.11), vec3(0.42, 0.62, 0.80), edge * 0.85);
        fragColor = vec4(c, 0.84);
        return;
    }
    if (v_id > 11.5) {
        int row = int(v_id + 0.5) - 12;
        mediump vec2 p = (v_uv - 0.5) * vec2(4.2, 1.0);
        mediump float pill = sdBox(p, vec2(2.00, 0.40)) - 0.05;
        if (pill > 0.01) discard;
        // 14-seg glyph constants: 0=63,1=6,2=219,3=143, A=247,B=911,C=57,D=783,E=249,F=113,G=189,H=246,I=777,K=10352,L=56,M=3126,N=9270,O=63,P=243,R=8435,S=237,T=769,U=62,W=12342,X=15360,Y=3584,Z=6153
        int l0=0, l1=0, l2=0, l3=0;
        int r0=0, r1=0, r2=0, r3=0;
        bool hiOn = false;
        int stepsTotal = 0, stepVal = 0;
        if (row == 0) {
            l0=911; l1=56; l2=62; l3=8435; // BLUR
            int bl = int(u_blurLevel + 0.5);
            stepsTotal = 4; stepVal = bl; hiOn = (bl > 0);
            if (bl == 0)      { r0=63; r1=113; r2=113; }
            else if (bl == 1) { r0=56; r1=63; r2=12342; }
            else if (bl == 2) { r0=3126; r1=249; r2=783; }
            else              { r0=246; r1=777; r2=0; }
        } else if (row == 1) {
            l0=56; l1=247; l2=3126; l3=243; // LAMP
            int fm = int(u_flashMode + 0.5);
            stepsTotal = 3; stepVal = (fm == 2 ? 0 : (fm == 0 ? 1 : 2)); hiOn = (fm != 2);
            if (fm == 0)      { r0=247; r1=62; r2=769; r3=63; }
            else if (fm == 1) { r0=63; r1=9270; }
            else              { r0=63; r1=113; r2=113; }
        } else if (row == 2) {
            l0=243; l1=63; l2=3126; l3=0; // POM
            hiOn = (u_pomOn > 0.5);
            if (hiOn) { r0=63; r1=9270; } else { r0=63; r1=113; r2=113; }
        } else if (row == 3) {
            l0=8435; l1=247; l2=3584; l3=237; // RAYS
            hiOn = (u_raysOn > 0.5);
            if (hiOn) { r0=63; r1=9270; } else { r0=63; r1=113; r2=113; }
        } else if (row == 4) {
            l0=8435; l1=249; l2=113; l3=56; // REFL
            hiOn = (u_reflOn > 0.5);
            if (hiOn) { r0=63; r1=9270; } else { r0=63; r1=113; r2=113; }
        } else if (row == 5) {
            l0=56; l1=63; l2=783; l3=0; // LOD
            int ll = int(u_lodLevel + 0.5); hiOn = (ll > 0);
            stepsTotal = 3; stepVal = ll;
            if (ll == 0)      { r0=237; r1=769; r2=783; }         // STD
            else if (ll == 1) { r0=246; r1=777; r2=189; r3=246; } // HIGH
            else              { r0=62;  r1=56;  r2=769; r3=8435;} // ULTR
        } else if (row == 6) {
            l0=769; l1=777; l2=3126; l3=249; // TIME
            int tm = int(u_timeMode + 0.5); hiOn = (tm == 0);
            if (tm == 0)      { r0=247; r1=62; r2=769; r3=63; }
            else if (tm == 1) { r0=9270; r1=63; r2=63; r3=9270; }
            else if (tm == 2) { r0=189; r1=63; r2=56; r3=783; }
            else              { r0=9270; r1=777; r2=769; r3=249; }
        } else if (row == 7) {
            l0=237; l1=10352; l2=3584; l3=0; // SKY
            int wi = int(u_weatherIdx + 0.5); hiOn = (wi == 1 || wi == 4);
            if (wi == 0)      { r0=113; r1=8435; r2=237; r3=769; }
            else if (wi == 1) { r0=57; r1=56; r2=783; }
            else if (wi == 2) { r0=911; r1=56; r2=6153; }
            else if (wi == 3) { r0=8435; r1=247; r2=777; r3=9270; }
            else              { r0=9270; r1=777; r2=769; r3=249; }
        } else if (row == 8) {
            l0=911; l1=777; l2=63; l3=0; // BIO
            int bi = int(u_biomeIdx + 0.5); hiOn = true;
            stepsTotal = 4; stepVal = bi;
            if (bi == 0)      { r0=237; r1=9270; r2=63; r3=12342; } // SNOW
            else if (bi == 1) { r0=769; r1=247; r2=777; r3=189; }   // TAIG
            else if (bi == 2) { r0=113; r1=247; r2=56;  r3=56; }    // FALL
            else              { r0=783; r1=247; r2=8435; r3=10352; } // DARK
        } else if (row == 9) {
            l0=237; l1=769; l2=247; l3=769; // STAT
            hiOn = (u_showStats > 0.5);
            if (hiOn) { r0=63; r1=9270; } else { r0=63; r1=113; r2=113; }
        } else {
            l0=783; l1=247; l2=3584; l3=0; // DAY (Phase Stepper D1 -> D4 -> D7 -> D10)
            int dy = clamp(int(u_survHud1.x + 0.5), 1, 99);
            hiOn = true;
            stepsTotal = 4; stepVal = (dy >= 10) ? 3 : ((dy >= 7) ? 2 : ((dy >= 4) ? 1 : 0));
            r0 = 783; r1 = (dy >= 10) ? digitMask(1) : digitMask(dy); r2 = (dy >= 10) ? digitMask(0) : 0;
        }
        mediump vec3 rowBg = hiOn ? vec3(0.08, 0.19, 0.27) : vec3(0.07, 0.10, 0.14);
        mediump vec3 rowEdge = hiOn ? vec3(0.32, 0.72, 0.90) : vec3(0.30, 0.38, 0.48);
        mediump float edge = smoothstep(0.015, -0.015, abs(pill) - 0.016);
        mediump float wd = (v_uv.x < 0.48)
            ? drawWord4(v_uv, vec4(0.05, 0.26, 0.44, 0.84), l0, l1, l2, l3)
            : drawWord4(v_uv, vec4(0.54, 0.26, 0.94, 0.84), r0, r1, r2, r3);
        mediump float txt = smoothstep(0.04, -0.02, wd);
        mediump vec3 outCol = mix(rowBg, rowEdge, edge * 0.80);
        if (stepsTotal > 0 && v_uv.x > 0.54 && v_uv.x < 0.94 && v_uv.y < 0.18 && v_uv.y > 0.07) {
            mediump float sf = (v_uv.x - 0.54) / 0.40;
            int barI = int(floor(sf * float(stepsTotal)));
            if (fract(sf * float(stepsTotal)) < 0.78) {
                outCol = (barI <= stepVal && (row != 0 || stepVal > 0)) ? vec3(0.36, 0.88, 1.0) : vec3(0.18, 0.25, 0.32);
            }
        }
        mediump vec3 txtCol = hiOn ? vec3(0.98, 0.96, 0.82) : vec3(0.76, 0.82, 0.88);
        outCol = mix(outCol, txtCol, txt);
        fragColor = vec4(outCol, 0.92);
        return;
    }

    mediump vec2 p = (v_uv - 0.5) * vec2(2.4, 1.0);
    mediump float pill = length(max(abs(p) - vec2(0.86, 0.22), 0.0)) - 0.22;
    if (pill > 0.02) discard;

    bool activeFly  = (v_id < 0.5) && (u_isFlying > 0.5);
    bool activeLit  = (v_id > 1.5 && v_id < 2.5) && (u_flashOn > 0.5);
    bool activeSet  = (v_id > 2.5 && v_id < 3.5) && (u_menuOpen > 0.5);
    bool litPill = activeFly || activeLit || activeSet;
    mediump vec3 bg = activeLit ? vec3(0.45, 0.32, 0.07) : (litPill ? vec3(0.12, 0.46, 0.62) : vec3(0.05, 0.08, 0.12));
    mediump vec3 borderCol = activeLit ? vec3(1.0, 0.84, 0.34) : (litPill ? vec3(0.45, 0.92, 1.0) : vec3(0.55, 0.68, 0.78));
    mediump float border = smoothstep(0.02, -0.02, abs(pill) - 0.018);

    mediump vec2 ip = (v_uv - vec2(0.22, 0.50)) * vec2(2.6, 1.0);
    mediump float iconD = 1.0;
    int t0=0, t1=0, t2=0;
    if (v_id < 0.5) {
        mediump float w1 = max(abs(ip.y + abs(ip.x) * 0.85 - 0.12) - 0.065, abs(ip.x) - 0.26);
        mediump float w2 = max(abs(ip.y + 0.14 + abs(ip.x) * 0.75) - 0.058, abs(ip.x) - 0.19);
        iconD = min(w1, w2);
        t0=113; t1=56; t2=3584; // FLY
    } else if (v_id < 1.5) {
        mediump float s = sdSeg(ip, vec2(-0.18,-0.22), vec2(0.16, 0.18)) - 0.042;
        mediump float blade = sdBox(ip - vec2(0.10, 0.12), vec2(0.14, 0.11));
        iconD = min(s, blade);
        t0=57; t1=62; t2=769; // CUT
    } else if (v_id < 2.5) {
        iconD = min(length(ip) - 0.16, sdSeg(ip, vec2(0.12, 0.0), vec2(0.32, 0.14)) - 0.035);
        t0=56; t1=777; t2=769; // LIT
    } else {
        iconD = abs(length(ip) - 0.17) - 0.05;
        t0=237; t1=249; t2=769; // SET
    }
    mediump float wordD = drawWord4(v_uv, vec4(0.36, 0.24, 0.92, 0.76), t0, t1, t2, 0);
    mediump float ink = smoothstep(0.03, -0.02, min(iconD, wordD));
    mediump vec3 fg = litPill ? vec3(0.98, 1.0, 0.78) : vec3(0.92, 0.96, 1.0);
    mediump vec3 outCol = mix(bg, borderCol, border * 0.85);
    outCol = mix(outCol, fg, ink * 0.96);
    fragColor = vec4(outCol, mix(0.68, 0.90, max(border, ink)));
}
)";

// Lightweight 3D Reprojected Motion Blur + Adrenaline Tunnel Vision Around Monster (<= 4 Taps!)
inline constexpr const char* kFS_PostMotion = R"(#version 300 es
precision mediump float;
in mediump vec2 v_uv;
uniform highp mat4 u_reprojMat;
uniform highp vec4 u_beastFocus; // xy=screen focus UV, z=aspect W/H, w=tunnel strength (0..1)
uniform mediump float u_blurScale;
uniform highp float u_time;
uniform mediump sampler2D u_sceneTex;
layout(location = 0) out mediump vec4 fragColor;
void main() {
    mediump float tunnel = clamp(float(u_beastFocus.w), 0.0, 1.0);
    mediump vec2 focusUV = u_beastFocus.xy;
    mediump vec2 fDelta = v_uv - focusUV;
    mediump float fDist = length(vec2(fDelta.x * float(u_beastFocus.z), fDelta.y));
    mediump float pulse = 0.016 * sin(float(u_time) * 6.5) * tunnel;
    mediump float periph = smoothstep(0.24 + pulse, 0.60 + pulse, fDist) * tunnel;

    highp vec2 ndc = v_uv * 2.0 - 1.0;
    highp float ndcZ = mix(0.86, 0.9985, smoothstep(-0.65, 0.14, ndc.y));
    highp vec4 prevClip = u_reprojMat * vec4(ndc, ndcZ, 1.0);
    highp vec2 prevUV = (prevClip.xy / max(0.0001, prevClip.w)) * 0.5 + 0.5;
    highp vec2 vel = (u_blurScale >= 0.05) ? clamp((v_uv - prevUV) * u_blurScale, vec2(-0.018), vec2(0.018)) : vec2(0.0);

    mediump vec2 blurOff = vel * 0.36;
    if (dot(blurOff, blurOff) < 0.0000014 && periph < 0.02) {
        fragColor = vec4(texture(u_sceneTex, v_uv).rgb, 1.0);
        return;
    }

    mediump vec3 c1 = texture(u_sceneTex, v_uv).rgb;
    mediump vec3 col = c1;
    if (periph > 0.01) {
        mediump float rnd = fract(sin(dot(gl_FragCoord.xy, vec2(12.9898, 78.233))) * 43758.5453);
        mediump vec2 rdir = normalize(fDelta + vec2(1e-4));
        mediump vec2 radStep = vec2(rdir.x / max(1.0, float(u_beastFocus.z)), rdir.y) * (periph * 0.0055 * (0.35 + 0.65 * rnd));
        mediump vec3 b0 = texture(u_sceneTex, clamp(v_uv + radStep, vec2(0.001), vec2(0.999))).rgb;
        mediump vec3 b1 = texture(u_sceneTex, clamp(v_uv - radStep, vec2(0.001), vec2(0.999))).rgb;
        col = (c1 + b0 + b1) * 0.33333;
        col.r = mix(col.r, b0.r, periph * 0.16);
        mediump float luma = dot(col, vec3(0.299, 0.587, 0.114));
        col = mix(col, vec3(luma * 0.85, luma * 0.88, luma * 0.96), periph * 0.42);
        col *= 1.0 - periph * 0.36;
    } else {
        mediump vec3 c0 = texture(u_sceneTex, clamp(v_uv - blurOff, vec2(0.001), vec2(0.999))).rgb;
        mediump vec3 c2 = texture(u_sceneTex, clamp(v_uv + blurOff, vec2(0.001), vec2(0.999))).rgb;
        col = c0 * 0.26 + c1 * 0.48 + c2 * 0.26;
    }
    fragColor = vec4(col, 1.0);
}
)";

} // namespace taiga::shaders
