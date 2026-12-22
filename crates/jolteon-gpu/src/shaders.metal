#include <metal_stdlib>
#include <metal_raytracing>
using namespace metal;
using namespace metal::raytracing;

constant float PI = 3.14159265359f;
constant float TAU = 6.28318530718f;
constant float INV_PI = 0.31830988618f;
constant uint INVALID_PRIM = 0xFFFFFFFFu;

#ifdef __METAL_VERSION__
// Metal pipeline specialization constants for `kernel_pathtrace`:
// Apple's Metal compiler dead-code-eliminates inactive feature branches and their live registers
// per scene feature bitmask, cached on disk in `MTLBinaryArchive`.
constant bool FC_HAS_FOG [[function_constant(0)]];
constant bool FC_HAS_BLEND_OR_COLL [[function_constant(1)]];
constant bool FC_HAS_DETAIL_OR_DECALS [[function_constant(2)]];
constant bool FC_HAS_TRANS [[function_constant(3)]];
constant bool FC_HAS_ALPHA_MASK [[function_constant(4)]];
constant bool FC_HAS_AREA_LIGHTS [[function_constant(5)]];
constant bool FC_HAS_LIGHTS [[function_constant(6)]];
constant bool FC_FLAT_ENV [[function_constant(7)]];
constant bool FC_HAS_GUIDE [[function_constant(8)]];
constant bool FC_HAS_SSS [[function_constant(9)]];
constant bool FC_HAS_VOXEL_VOL [[function_constant(10)]];
constant bool FC_HAS_HAIR [[function_constant(11)]];
constant bool FC_HAS_CAUSTICS [[function_constant(12)]];
constant bool FC_HAS_LIGHT_LINK [[function_constant(13)]];
constant bool FC_HAS_LIGHT_GROUPS [[function_constant(14)]];
constant bool FC_HAS_CURVES [[function_constant(15)]];
#else
constant bool FC_HAS_FOG = true;
constant bool FC_HAS_BLEND_OR_COLL = true;
constant bool FC_HAS_DETAIL_OR_DECALS = true;
constant bool FC_HAS_TRANS = true;
constant bool FC_HAS_ALPHA_MASK = true;
constant bool FC_HAS_AREA_LIGHTS = true;
constant bool FC_HAS_LIGHTS = true;
constant bool FC_FLAT_ENV = false;
constant bool FC_HAS_GUIDE = false;
constant bool FC_HAS_SSS = true;
constant bool FC_HAS_VOXEL_VOL = true;
constant bool FC_HAS_HAIR = true;
constant bool FC_HAS_CAUSTICS = true;
constant bool FC_HAS_LIGHT_LINK = true;
constant bool FC_HAS_LIGHT_GROUPS = false;
constant bool FC_HAS_CURVES = true;
#endif

struct Bvh4Node {
    float4 min_x; float4 max_x;
    float4 min_y; float4 max_y;
    float4 min_z; float4 max_z;
    uint4 child;
    uchar octant_perm[8];
    uchar _pad[8];
};

struct Tri4SoA {
    float4 v0x; float4 v0y; float4 v0z;
    float4 v1x; float4 v1y; float4 v1z;
    float4 v2x; float4 v2y; float4 v2z;
    uint4 prim_id;
};

constant uint MASK_OPAQUE_SHADOW = 0x01u;
constant uint MASK_OPAQUE_NOSHADOW = 0x02u;
constant uint MASK_ALPHA_SHADOW = 0x04u;
constant uint MASK_ALPHA_NOSHADOW = 0x08u;
constant uint MASK_TRANS_SHADOW = 0x10u;
constant uint MASK_TRANS_NOSHADOW = 0x20u;
constant uint MASK_FLAG_SHADOW = 0x40u;
constant uint MASK_HAIR = 0x80u;
constant uint MASK_NO_HAIR_VISIBLE = 0x3Fu;
constant uint MASK_ALL_VISIBLE = 0xBFu;
constant uint MASK_ALL_BOUNCE = 0xFFu;
constant uint MASK_ALL_SHADOW = 0xD5u;

struct GpuVertex {
    float4 pos_u;
    uint4 attr;
};

struct GpuInstance {
    float4 xform_r0;
    float4 xform_r1;
    float4 xform_r2;
    float4 nrm_r0;
    float4 nrm_r1;
    float4 nrm_r2;
    uint4 meta;
};

struct GpuMaterial {
    float4 specular_color;
    uint4 shader_range;
    float4 base_color_metal;
    float4 spec_rough_ior_w;
    float4 trans_col_w;
    float4 fuzz_col_w;
    float4 emit_coat_fuzz_r;
    float4 uv_xform;
    int4 tex_ids_a;
    float4 tex_ids_b;
    float4 alpha_uv_rot; // opacity, alpha_cutoff, uv_rotation, dispersion
    float4 det0;         // bevel_radius, grain_kind (0..3), grain_scale, bump_amplitude
    float4 det1;         // smudge_roughness, smudge_scale, edge_wear, wear_radius
    float4 det2;         // wear_color.rgb, wear_roughness
    float4 det3;         // wear_bias.xyz, wear_substrate (0=Auto,1=Metal,2=Dielectric)
    float4 det4;         // cavity_dirt, joint_grime, joint_radius, dust
    float4 det5;         // dust_color.rgb, scratches
    float4 det6;         // scratch_depth, specular_anisotropy, specular_rotation, coat_darkening
    float4 det7;         // collimated_axis.xyz, eyebox_cos
    float4 det8;         // laser_speckle, speckle_scale, triplanar_scale, diff_trans_w
    float4 sss_params;   // sss_radius.xyz (metres), sss_weight (0..1)
};

struct GpuDecal {
    float4 origin_sx; // xyz = world OBB origin, w = size_x
    float4 right_sy;  // xyz = unit world right, w = size_y
    float4 up_halfd;  // xyz = unit world up, w = half_depth
    float4 normal_op; // xyz = unit world normal, w = opacity
    float4 params0;   // thickness, crinkle, peel, scuff
    float4 params1;   // roughness, preset (0=Silkscreen,1=FoilSticker), texture_id, bind_oid (-1=any)
};

struct GpuTexDesc {
    uint offset;
    uint width;
    uint height;
    uint is_srgb;
};

constant float4 path_spectrum[] = { SPECTRAL_BANDS };
constant float2 kc_ess_lut[] = { KC_ESS_ENTRIES };
constant float2 kc_eavg_lut[] = { KC_EAVG_ENTRIES };

inline float2 kc_sample_ess(float cos_t, float rough) {
    float max_i = float(KC_LUT_N - 1u);
    float u = clamp(clamp(cos_t, 0.0f, 1.0f) * float(KC_LUT_N) - 0.5f, 0.0f, max_i);
    float v = clamp(clamp(rough, 0.0f, 1.0f) * float(KC_LUT_N) - 0.5f, 0.0f, max_i);
    uint x0 = min(uint(u), KC_LUT_N - 2u);
    uint y0 = min(uint(v), KC_LUT_N - 2u);
    float tx = u - float(x0);
    float ty = v - float(y0);
    float2 a = mix(kc_ess_lut[y0 * KC_LUT_N + x0], kc_ess_lut[y0 * KC_LUT_N + x0 + 1u], tx);
    float2 b = mix(kc_ess_lut[(y0 + 1u) * KC_LUT_N + x0], kc_ess_lut[(y0 + 1u) * KC_LUT_N + x0 + 1u], tx);
    return mix(a, b, ty);
}

inline float2 kc_sample_eavg(float rough) {
    float max_i = float(KC_LUT_N - 1u);
    float v = clamp(clamp(rough, 0.0f, 1.0f) * float(KC_LUT_N) - 0.5f, 0.0f, max_i);
    uint y0 = min(uint(v), KC_LUT_N - 2u);
    float ty = v - float(y0);
    return mix(kc_eavg_lut[y0], kc_eavg_lut[y0 + 1u], ty);
}

struct GpuLight {
    float4 profile;
    float4 pos_kind;
    float4 dir_power;
    float4 up_sx;
    float4 color_sy;
    float4 extra;
    float4 cdf_info;
    float4 shape; // x = feather (0..0.98), y = spread_rad, z = 0, w = 0
};

struct GpuEnvHeader {
    float4 sh_l2[9];
    uint4 dims;
    uint4 mip_info;
    uint4 _pad;
    float4 vol_sigma;  // rgb = scatter_albedo (0..1), w = extinction density sigma_t (m^-1)
    float4 vol_params; // x = anisotropy g, y = max_distance, z = height_falloff k, w = height_base z0
    float4 vol_emit;   // rgb = volumetric emission radiance/m, w = 0
};

struct GpuFrameParams {
    float4 path_clamp;
    float4 lens; // radius, focus distance, blade count, rotation
    float4 aperture_scale;
    float4 cam_pos_near;
    float4 cam_right_hw;
    float4 cam_up_hh;
    float4 cam_fwd_far;
    float4 shift_jit;
    uint4 dims_spp_bounces;
    uint4 flags_seed;
    uint4 opts;
    float4 prev_pos_taa;
    float4 prev_fwd_still;
    float4 prev_right_hw;
    float4 prev_up_hh;
};

struct GpuNeuralParams {
    uint4 dims;       // in_w, in_h, out_w, out_h
    float4 jit_flags; // jit_x, jit_y, reset_history (0/1), step_or_spp
};

struct SRControllerWeights {
    half4 W1[16][3];
    half4 B1[4];
    half4 W2[4][4];
    half4 B2;
};

struct KPCNWeights {
    half4 W1[24][4];
    half4 B1[6];
    half4 W2[12][6];
    half4 B2[3];
};

constant uint WORLD_HASH_MASK = 65535u;

inline uint world_hash_key(float3 pos, float3 n) {
    int3 q = int3(floor(pos * 8.5f + 0.5f));
    uint oct = (n.x >= 0.0f ? 1u : 0u) | (n.y >= 0.0f ? 2u : 0u) | (n.z >= 0.0f ? 4u : 0u);
    uint h = uint(q.x) * 73856093u ^ uint(q.y) * 19349663u ^ uint(q.z) * 83492791u ^ (oct * 2654435761u);
    h ^= (h >> 16u);
    h *= 0x7feb352du;
    h ^= (h >> 15u);
    return h & WORLD_HASH_MASK;
}

struct GpuPixelOut {
    float4 beauty_alpha;
    float4 albedo_rough;
    float4 normal_depth;
    float4 meta;
};

// ── PCG32 + Hash RNG + Owen-Scrambled ZSobol QMC ─────────────────────────────
inline uint pcg_next(thread uint& state) {
    state = state * 747796405u + 2891336453u;
    uint word = ((state >> ((state >> 28u) + 4u)) ^ state) * 277803737u;
    return (word >> 22u) ^ word;
}

inline float rng_f32(thread uint& state) {
    return float(pcg_next(state) >> 8u) * (1.0f / 16777216.0f);
}

inline float2 rng_f32_2(thread uint& state) {
    float x = rng_f32(state);
    float y = rng_f32(state);
    return float2(x, y);
}

inline uint hash_u32(uint x) {
    x ^= x >> 16u;
    x *= 0x7feb352du;
    x ^= x >> 15u;
    x *= 0x846ca68bu;
    x ^= x >> 16u;
    return x;
}

inline uint laine_karras_perm(uint x, uint seed) {
    x += seed;
    x ^= x * 0x6c50b47cu;
    x ^= x * 0xb82f1e52u;
    x ^= x * 0xc7afe638u;
    x ^= x * 0x8d22f6e6u;
    return x;
}

inline uint owen_scramble(uint x, uint seed) {
    return reverse_bits(laine_karras_perm(reverse_bits(x), seed));
}

inline uint part1by1(uint n) {
    n &= 0x0000ffffu;
    n = (n ^ (n << 8u)) & 0x00ff00ffu;
    n = (n ^ (n << 4u)) & 0x0f0f0f0fu;
    n = (n ^ (n << 2u)) & 0x33333333u;
    n = (n ^ (n << 1u)) & 0x55555555u;
    return n;
}

inline uint morton2d(uint x, uint y) {
    return part1by1(x) | (part1by1(y) << 1u);
}

inline uint sobol_second(uint index) {
    index ^= (index >> 1u) & 0x55555555u;
    index ^= (index >> 2u) & 0x33333333u;
    index ^= (index >> 4u) & 0x0f0f0f0fu;
    index ^= (index >> 8u) & 0x00ff00ffu;
    index ^= index >> 16u;
    return reverse_bits(index);
}

struct ZSobolState {
    uint morton_idx;
    uint dim;
    uint seed;
};

inline ZSobolState zsobol_init(uint px, uint py, uint sample_idx, uint log2_spp, uint seed) {
    ZSobolState zs;
    zs.morton_idx = (morton2d(px, py) << log2_spp) | sample_idx;
    zs.dim = 0u;
    zs.seed = seed;
    return zs;
}

inline float zsobol_next_1d(thread ZSobolState& zs) {
    uint d = zs.dim;
    zs.dim += 1u;
    uint s_idx = owen_scramble(zs.morton_idx, hash_u32(zs.seed ^ (d * 0x9e3779b9u)));
    uint scrambled = owen_scramble(reverse_bits(s_idx), hash_u32(zs.seed ^ ((d + 1u) * 0x85ebca6bu)));
    return float(scrambled >> 8u) * (1.0f / 16777216.0f);
}

inline float2 zsobol_next_2d(thread ZSobolState& zs) {
    uint d = zs.dim;
    zs.dim += 2u;
    uint pair_seed = hash_u32(zs.seed ^ (d * 0x9e3779b9u));
    uint idx = owen_scramble(zs.morton_idx, pair_seed);
    uint x = owen_scramble(reverse_bits(idx), hash_u32(pair_seed ^ 0x517cc1b7u));
    uint y = owen_scramble(sobol_second(idx), hash_u32(pair_seed ^ 0x6c62272eu));
    return float2(float(x >> 8u) * (1.0f / 16777216.0f), float(y >> 8u) * (1.0f / 16777216.0f));
}

inline float2 zsobol_lens_sample(thread ZSobolState& zs, bool has_aperture) {
    if (has_aperture) return zsobol_next_2d(zs);
    zs.dim += 2u;
    return float2(0.0f);
}

inline float3 decode_oct_u32(uint packed) {
    int ix = int(packed << 16u) >> 16;
    int iy = int(packed) >> 16;
    float x = clamp(float(ix) * (1.0f / 32767.0f), -1.0f, 1.0f);
    float y = clamp(float(iy) * (1.0f / 32767.0f), -1.0f, 1.0f);
    float z = 1.0f - abs(x) - abs(y);
    if (z < 0.0f) {
        float ox = (1.0f - abs(y)) * (x >= 0.0f ? 1.0f : -1.0f);
        float oy = (1.0f - abs(x)) * (y >= 0.0f ? 1.0f : -1.0f);
        x = ox;
        y = oy;
    }
    return normalize(float3(x, y, z));
}

inline float3 inst_xform_pos(GpuInstance inst, float3 p) {
    return float3(
        dot(inst.xform_r0.xyz, p) + inst.xform_r0.w,
        dot(inst.xform_r1.xyz, p) + inst.xform_r1.w,
        dot(inst.xform_r2.xyz, p) + inst.xform_r2.w
    );
}

inline float3 inst_xform_dir(GpuInstance inst, float3 v) {
    return float3(dot(inst.xform_r0.xyz, v), dot(inst.xform_r1.xyz, v), dot(inst.xform_r2.xyz, v));
}

inline float3 inst_xform_normal(GpuInstance inst, float3 n) {
    return float3(dot(inst.nrm_r0.xyz, n), dot(inst.nrm_r1.xyz, n), dot(inst.nrm_r2.xyz, n));
}

inline uint resolve_mat_idx(GpuInstance inst, uint prim_id, device const uint* tri_mats) {
    if ((inst.meta.y & 16u) != 0u) {
        uint tri_off = as_type<uint>(inst.nrm_r1.w);
        return tri_mats[tri_off + prim_id] & 0xFFFFu;
    }
    uint ov = as_type<uint>(inst.nrm_r2.w);
    if (ov != 0xFFFFFFFFu) return ov;
    uint tri_off = as_type<uint>(inst.nrm_r1.w);
    return tri_mats[tri_off + prim_id];
}

inline float luma(float3 c) {
    return dot(c, float3(0.2126f, 0.7152f, 0.0722f));
}

inline float3 clamp_path(float3 c, uint bounce, float4 settings) {
    float max_l = bounce == 0u ? settings.x : settings.y;
    if (max_l <= 0.0f) return c;
    float l = settings.z > 0.0f ? dot(abs(c), float3(1.0f/3.0f)) : luma(c);
    return (l > max_l && l > 1e-6f) ? (c * (max_l / l)) : c;
}

inline float srgb_to_lin(float c) {
    return (c <= 0.04045f) ? (c * (1.0f / 12.92f)) : (c * (c * (c * 0.305306011f + 0.682171111f) + 0.012522878f));
}

inline float4 fetch_texel(
    uint base,
    uint w,
    uint x,
    uint y,
    uint is_srgb,
    device const uchar* pixels
) {
    uint o = base + (y * w + x) * 4u;
    float4 c = float4(pixels[o], pixels[o + 1u], pixels[o + 2u], pixels[o + 3u]) * (1.0f / 255.0f);
    if (is_srgb != 0u) {
        c.x = srgb_to_lin(c.x);
        c.y = srgb_to_lin(c.y);
        c.z = srgb_to_lin(c.z);
    }
    return c;
}

inline float4 sample_tex_bilinear(
    int tex_id,
    float2 uv,
    device const GpuTexDesc* descs,
    device const uchar* pixels
) {
    if (tex_id < 0) return float4(1.0f);
    GpuTexDesc d = descs[tex_id];
    if (d.width == 0u || d.height == 0u) return float4(1.0f);
    uint is_srgb = d.is_srgb & 1u;
    uint w = d.width, h = d.height;
    uint base = d.offset;
    float u = uv.x - floor(uv.x);
    float v = uv.y - floor(uv.y);
    float fx = u * float(w) - 0.5f;
    float fy = v * float(h) - 0.5f;
    int x0 = int(floor(fx));
    int y0 = int(floor(fy));
    float tx = fx - float(x0);
    float ty = fy - float(y0);
    uint ix0 = uint(((x0 % int(w)) + int(w)) % int(w));
    uint iy0 = uint(((y0 % int(h)) + int(h)) % int(h));
    uint ix1 = (ix0 + 1u) % w;
    uint iy1 = (iy0 + 1u) % h;

    float4 c00 = fetch_texel(base, w, ix0, iy0, is_srgb, pixels);
    float4 c10 = fetch_texel(base, w, ix1, iy0, is_srgb, pixels);
    float4 c01 = fetch_texel(base, w, ix0, iy1, is_srgb, pixels);
    float4 c11 = fetch_texel(base, w, ix1, iy1, is_srgb, pixels);
    return mix(mix(c00, c10, tx), mix(c01, c11, tx), ty);
}

inline float4 sample_tex_clamped_alpha(
    int tex_id,
    float2 uv,
    device const GpuTexDesc* descs,
    device const uchar* pixels
) {
    if (tex_id < 0 || uv.x < 0.0f || uv.x > 1.0f || uv.y < 0.0f || uv.y > 1.0f) return float4(0.0f);
    GpuTexDesc d = descs[tex_id];
    if (d.width == 0u || d.height == 0u) return float4(0.0f);
    uint is_srgb = d.is_srgb & 1u;
    uint w = d.width, h = d.height;
    uint base = d.offset;
    float fx = clamp(uv.x, 0.0f, 1.0f) * float(w) - 0.5f;
    float fy = clamp(uv.y, 0.0f, 1.0f) * float(h) - 0.5f;
    int x0 = clamp(int(floor(fx)), 0, int(w) - 1);
    int y0 = clamp(int(floor(fy)), 0, int(h) - 1);
    int x1 = min(x0 + 1, int(w) - 1);
    int y1 = min(y0 + 1, int(h) - 1);
    float tx = clamp(fx - float(x0), 0.0f, 1.0f);
    float ty = clamp(fy - float(y0), 0.0f, 1.0f);
    float4 c00 = fetch_texel(base, w, uint(x0), uint(y0), is_srgb, pixels);
    float4 c10 = fetch_texel(base, w, uint(x1), uint(y0), is_srgb, pixels);
    float4 c01 = fetch_texel(base, w, uint(x0), uint(y1), is_srgb, pixels);
    float4 c11 = fetch_texel(base, w, uint(x1), uint(y1), is_srgb, pixels);
    return mix(mix(c00, c10, tx), mix(c01, c11, tx), ty);
}

inline float sample_alpha_clamped(
    int tex_id,
    float2 uv,
    device const GpuTexDesc* descs,
    device const uchar* pixels
) {
    return sample_tex_clamped_alpha(tex_id, uv, descs, pixels).w;
}

inline float4 sample_tex_nearest(
    int tex_id,
    float2 uv,
    device const GpuTexDesc* descs,
    device const uchar* pixels
) {
    if (tex_id < 0) return float4(1.0f);
    GpuTexDesc d = descs[tex_id];
    if (d.width == 0u || d.height == 0u) return float4(1.0f);
    float u = uv.x - floor(uv.x);
    float v = uv.y - floor(uv.y);
    uint ix = min(uint(u * float(d.width)), d.width - 1u);
    uint iy = min(uint(v * float(d.height)), d.height - 1u);
    return fetch_texel(d.offset, d.width, ix, iy, d.is_srgb & 1u, pixels);
}

// ── Metal 3 Native 2-Level Hardware BVH Intersector (`MTLInstanceAccelerationStructure`) ──
struct HitInfo {
    float t;
    float u;
    float v;
    uint inst_id;
    uint prim_id;
};

inline float2 apply_uv_xform(float2 uv, float4 xform, float rot) {
    float u = uv.x * xform.z;
    float v = uv.y * xform.w;
    if (abs(rot) > 1e-6f) {
        float s = sin(rot), c = cos(rot);
        return float2(u * c - v * s + xform.x, u * s + v * c + xform.y);
    }
    return float2(u + xform.x, v + xform.y);
}

inline bool tri_passes_alpha_mask(
    uint inst_id,
    uint prim_id,
    float2 bary,
    device const GpuVertex* verts,
    device const uint* tri_indices,
    device const uint* tri_mats,
    device const GpuInstance* instances,
    device const GpuMaterial* mats,
    device const GpuTexDesc* tex_descs,
    device const uchar* tex_pixels,
    bool is_shadow = false
) {
    GpuInstance inst = instances[inst_id];
    if ((inst.meta.y & 4u) == 0u) return true;
    uint mat_idx = resolve_mat_idx(inst, prim_id, tri_mats);
    GpuMaterial m = mats[mat_idx];
    uint flags = as_type<uint>(m.tex_ids_b.w);
    bool is_mask = (flags & 1024u) != 0u; // LOBE_ALPHA_MASK = 1 << 10
    bool is_blend_shadow = is_shadow && ((flags & 2048u) != 0u) && (m.alpha_uv_rot.x < 0.985f); // LOBE_ALPHA_BLEND = 1 << 11
    if (!is_mask && !is_blend_shadow) return true;
    uint vert_off = as_type<uint>(inst.nrm_r0.w);
    uint tri_off = as_type<uint>(inst.nrm_r1.w);
    uint idx_base = (tri_off + prim_id) * 3u;
    GpuVertex v0 = verts[vert_off + tri_indices[idx_base]];
    GpuVertex v1 = verts[vert_off + tri_indices[idx_base + 1u]];
    GpuVertex v2 = verts[vert_off + tri_indices[idx_base + 2u]];
    float wb = max(1.0f - bary.x - bary.y, 0.0f);
    float2 uv0 = float2(v0.pos_u.w, as_type<float>(v0.attr.y));
    float2 uv1 = float2(v1.pos_u.w, as_type<float>(v1.attr.y));
    float2 uv2 = float2(v2.pos_u.w, as_type<float>(v2.attr.y));
    float2 uv = apply_uv_xform(uv0 * wb + uv1 * bary.x + uv2 * bary.y, m.uv_xform, m.alpha_uv_rot.z);
    float alpha = m.alpha_uv_rot.x;
    if (((v0.attr.w & v1.attr.w & v2.attr.w) & 0xFFFFFFFEu) != 0xFFFFFFFEu) {
        float a0 = float((v0.attr.w >> 1u) & 127u) * (1.0f / 127.0f);
        float a1 = float((v1.attr.w >> 1u) & 127u) * (1.0f / 127.0f);
        float a2 = float((v2.attr.w >> 1u) & 127u) * (1.0f / 127.0f);
        alpha *= (a0 * wb + a1 * bary.x + a2 * bary.y);
    }
    if (m.tex_ids_a.x >= 0) {
        alpha *= sample_tex_bilinear(m.tex_ids_a.x, uv, tex_descs, tex_pixels).w;
    }
    return is_mask ? (alpha >= m.alpha_uv_rot.y) : (alpha >= 0.45f);
}

inline bool hw_closest(
    instance_acceleration_structure accel,
    bool has_alpha_mask,
    device const GpuVertex* verts,
    device const uint* tri_indices,
    device const uint* tri_mats,
    device const GpuInstance* instances,
    device const GpuMaterial* mats,
    device const GpuTexDesc* tex_descs,
    device const uchar* tex_pixels,
    float3 o,
    float3 d,
    float t_min,
    float t_max,
    thread HitInfo& best,
    bool shadow_ray = false,
    uint ray_mask = MASK_ALL_VISIBLE,
    bool allow_curves = false
) {
    ray r;
    r.origin = o;
    r.direction = d;
    r.min_distance = t_min;
    r.max_distance = t_max;

    uint mask = shadow_ray ? (ray_mask & MASK_ALL_SHADOW) : ray_mask;
    int steps = has_alpha_mask ? 8 : 1;
    bool hit_any = false;
    bool hit_front = true;
    if (allow_curves) {
        intersector<triangle_data, curve_data, instancing> inter;
        inter.assume_geometry_type(geometry_type::all);
        inter.force_opacity(forced_opacity::opaque);
        inter.set_triangle_cull_mode(triangle_cull_mode::none);
        for (int s = 0; s < steps; ++s) {
            auto res = inter.intersect(r, accel, mask);
            if (res.type == intersection_type::curve) {
                best.t = res.distance;
                best.u = res.curve_parameter;
                best.v = -1.0f;
                best.inst_id = res.instance_id;
                best.prim_id = res.primitive_id;
                hit_any = true;
                hit_front = true;
                break;
            }
            if (res.type != intersection_type::triangle) {
                break;
            }
            if (!has_alpha_mask || tri_passes_alpha_mask(res.instance_id, res.primitive_id, res.triangle_barycentric_coord, verts, tri_indices, tri_mats, instances, mats, tex_descs, tex_pixels, shadow_ray)) {
                best.t = res.distance;
                best.u = res.triangle_barycentric_coord.x;
                best.v = res.triangle_barycentric_coord.y;
                best.inst_id = res.instance_id;
                best.prim_id = res.primitive_id;
                hit_any = true;
                hit_front = res.triangle_front_facing;
                break;
            }
            r.min_distance = res.distance + 1e-4f;
            if (r.min_distance >= r.max_distance) break;
        }
    } else {
        intersector<triangle_data, instancing> inter;
        inter.assume_geometry_type(geometry_type::triangle);
        inter.force_opacity(forced_opacity::opaque);
        inter.set_triangle_cull_mode(triangle_cull_mode::none);
        for (int s = 0; s < steps; ++s) {
            auto res = inter.intersect(r, accel, mask);
            if (res.type != intersection_type::triangle) {
                break;
            }
            if (!has_alpha_mask || tri_passes_alpha_mask(res.instance_id, res.primitive_id, res.triangle_barycentric_coord, verts, tri_indices, tri_mats, instances, mats, tex_descs, tex_pixels, shadow_ray)) {
                best.t = res.distance;
                best.u = res.triangle_barycentric_coord.x;
                best.v = res.triangle_barycentric_coord.y;
                best.inst_id = res.instance_id;
                best.prim_id = res.primitive_id;
                hit_any = true;
                hit_front = res.triangle_front_facing;
                break;
            }
            r.min_distance = res.distance + 1e-4f;
            if (r.min_distance >= r.max_distance) break;
        }
    }
    if (!hit_any) {
        best.inst_id = INVALID_PRIM;
        best.prim_id = INVALID_PRIM;
        return false;
    }
    if (!shadow_ray && !hit_front && (instances[best.inst_id].meta.w & MASK_HAIR) == 0u) {
        // Break GPU BVH leaf-order ties deterministically at solid-mesh silhouette edges:
        // if a front-facing triangle lies at the same distance (within f32 precision),
        // prefer it over the adjacent back-facing triangle. Open thin sheets with no
        // co-located front face retain their back-facing hit untouched.
        float tie_eps = max(1e-6f, best.t * 1.5e-6f);
        ray rf;
        rf.origin = o;
        rf.direction = d;
        rf.min_distance = max(r.min_distance, best.t - tie_eps);
        rf.max_distance = min(t_max, best.t + tie_eps);
        intersector<triangle_data, instancing> inter_f;
        inter_f.assume_geometry_type(geometry_type::triangle);
        inter_f.force_opacity(forced_opacity::opaque);
        inter_f.set_triangle_cull_mode(triangle_cull_mode::back);
        auto fres = inter_f.intersect(rf, accel, mask);
        if (fres.type == intersection_type::triangle
            && abs(fres.distance - best.t) <= tie_eps
            && (!has_alpha_mask || tri_passes_alpha_mask(fres.instance_id, fres.primitive_id, fres.triangle_barycentric_coord, verts, tri_indices, tri_mats, instances, mats, tex_descs, tex_pixels, shadow_ray)))
        {
            best.t = fres.distance;
            best.u = fres.triangle_barycentric_coord.x;
            best.v = fres.triangle_barycentric_coord.y;
            best.inst_id = fres.instance_id;
            best.prim_id = fres.primitive_id;
        }
    }
    return true;
}

inline bool hw_occluded(
    instance_acceleration_structure accel,
    bool has_alpha_mask,
    device const GpuVertex* verts,
    device const uint* tri_indices,
    device const uint* tri_mats,
    device const GpuInstance* instances,
    device const GpuMaterial* mats,
    device const GpuTexDesc* tex_descs,
    device const uchar* tex_pixels,
    float3 o,
    float3 d,
    float t_min,
    float t_max,
    uint ray_mask = MASK_ALL_SHADOW,
    bool allow_curves = false
) {
    ray r;
    r.origin = o;
    r.direction = d;
    r.min_distance = t_min;
    r.max_distance = t_max;

    if (allow_curves) {
        intersector<triangle_data, curve_data, instancing> inter_c;
        inter_c.assume_geometry_type(geometry_type::all);
        inter_c.force_opacity(forced_opacity::opaque);
        inter_c.set_triangle_cull_mode(triangle_cull_mode::none);
        if (!has_alpha_mask) {
            inter_c.accept_any_intersection(true);
            return inter_c.intersect(r, accel, ray_mask).type != intersection_type::none;
        }
        uint solid_mask = ray_mask & (MASK_OPAQUE_SHADOW | MASK_TRANS_SHADOW | MASK_FLAG_SHADOW | MASK_HAIR);
        if (solid_mask != 0u) {
            inter_c.accept_any_intersection(true);
            if (inter_c.intersect(r, accel, solid_mask).type != intersection_type::none) {
                return true;
            }
        }
        uint alpha_mask = ray_mask & MASK_ALPHA_SHADOW;
        if (alpha_mask == 0u) return false;
        intersector<triangle_data, instancing> inter_a;
        inter_a.assume_geometry_type(geometry_type::triangle);
        inter_a.force_opacity(forced_opacity::opaque);
        inter_a.set_triangle_cull_mode(triangle_cull_mode::none);
        inter_a.accept_any_intersection(false);
        for (int s = 0; s < 8; ++s) {
            auto res = inter_a.intersect(r, accel, alpha_mask);
            if (res.type != intersection_type::triangle) return false;
            if (tri_passes_alpha_mask(res.instance_id, res.primitive_id, res.triangle_barycentric_coord, verts, tri_indices, tri_mats, instances, mats, tex_descs, tex_pixels, true)) {
                return true;
            }
            r.min_distance = res.distance + 1e-4f;
            if (r.min_distance >= r.max_distance) return false;
        }
        return false;
    }

    intersector<triangle_data, instancing> inter;
    inter.assume_geometry_type(geometry_type::triangle);
    inter.force_opacity(forced_opacity::opaque);
    inter.set_triangle_cull_mode(triangle_cull_mode::none);
    if (!has_alpha_mask) {
        inter.accept_any_intersection(true);
        return inter.intersect(r, accel, ray_mask).type != intersection_type::none;
    }
    // Two-stage mask-aware reject: solid blockers terminate on first hit without looping over opaque geometry.
    uint solid_mask = ray_mask & (MASK_OPAQUE_SHADOW | MASK_TRANS_SHADOW | MASK_FLAG_SHADOW | MASK_HAIR);
    if (solid_mask != 0u) {
        inter.accept_any_intersection(true);
        if (inter.intersect(r, accel, solid_mask).type != intersection_type::none) {
            return true;
        }
    }
    uint alpha_mask = ray_mask & MASK_ALPHA_SHADOW;
    if (alpha_mask == 0u) return false;
    inter.accept_any_intersection(false);
    for (int s = 0; s < 8; ++s) {
        auto res = inter.intersect(r, accel, alpha_mask);
        if (res.type != intersection_type::triangle) return false;
        if (tri_passes_alpha_mask(res.instance_id, res.primitive_id, res.triangle_barycentric_coord, verts, tri_indices, tri_mats, instances, mats, tex_descs, tex_pixels, true)) {
            return true;
        }
        r.min_distance = res.distance + 1e-4f;
        if (r.min_distance >= r.max_distance) return false;
    }
    return false;
}

// ── Environment Evaluation & 2D CDF Importance Sampling ──────────────────────
inline float3 sample_env_equirect(
    float u,
    float v,
    uint off,
    uint w,
    uint h,
    device const float4* env_pix
) {
    float fx = u * float(w) - 0.5f;
    float fy = v * float(h) - 0.5f;
    int x0 = int(floor(fx));
    int y0 = clamp(int(floor(fy)), 0, int(h) - 1);
    int y1 = min(y0 + 1, int(h) - 1);
    uint ix0 = uint(((x0 % int(w)) + int(w)) % int(w));
    uint ix1 = (ix0 + 1u) % w;
    float tx = fx - float(x0);
    float ty = clamp(fy - float(y0), 0.0f, 1.0f);
    float3 c0 = mix(env_pix[off + uint(y0) * w + ix0].xyz, env_pix[off + uint(y0) * w + ix1].xyz, tx);
    float3 c1 = mix(env_pix[off + uint(y1) * w + ix0].xyz, env_pix[off + uint(y1) * w + ix1].xyz, tx);
    return mix(c0, c1, ty);
}

inline float3 eval_env_dir(
    float3 dir,
    device const GpuEnvHeader& eh,
    device const float4* env_pix
) {
    uint w = eh.dims.x, h = eh.dims.y;
    if (w == 0u || h == 0u) return float3(0.18f);
    float rot = as_type<float>(eh.dims.w);
    float phi = atan2(dir.y, dir.x) + rot;
    float u = phi * (1.0f / TAU);
    u -= floor(u);
    float v = acos(clamp(dir.z, -1.0f, 1.0f)) * INV_PI;
    return sample_env_equirect(u, v, 0u, w, h, env_pix);
}

inline float3 eval_env_mip(
    float3 dir,
    float roughness,
    device const GpuEnvHeader& eh,
    device const float4* env_pix
) {
    uint num_mips = eh.mip_info.w;
    if (num_mips <= 1u || eh.mip_info.y == 0u || eh.mip_info.z == 0u || roughness <= 1e-4f) {
        return eval_env_dir(dir, eh, env_pix);
    }
    float rot = as_type<float>(eh.dims.w);
    float phi = atan2(dir.y, dir.x) + rot;
    float u = phi * (1.0f / TAU);
    u -= floor(u);
    float v = acos(clamp(dir.z, -1.0f, 1.0f)) * INV_PI;

    float lod = clamp(roughness, 0.0f, 1.0f) * float(num_mips - 1u);
    uint m0 = min(uint(floor(lod)), num_mips - 1u);
    uint m1 = min(m0 + 1u, num_mips - 1u);
    float t = lod - float(m0);

    uint off = eh.mip_info.x;
    uint mw = eh.mip_info.y;
    uint mh = eh.mip_info.z;
    for (uint i = 0u; i < m0; ++i) {
        off += mw * mh;
        mw = max(mw >> 1u, 8u);
        mh = max(mh >> 1u, 4u);
    }
    float3 c0 = (m0 == 0u && eh.dims.x > eh.mip_info.y && roughness < 0.12f)
        ? mix(sample_env_equirect(u, v, 0u, eh.dims.x, eh.dims.y, env_pix),
              sample_env_equirect(u, v, off, mw, mh, env_pix),
              roughness * (1.0f / 0.12f))
        : sample_env_equirect(u, v, off, mw, mh, env_pix);
    if (m1 == m0 || t <= 1e-4f) return c0;
    uint off1 = off + mw * mh;
    uint mw1 = max(mw >> 1u, 8u);
    uint mh1 = max(mh >> 1u, 4u);
    float3 c1 = sample_env_equirect(u, v, off1, mw1, mh1, env_pix);
    return mix(c0, c1, t);
}

inline float3 eval_env_bg(
    float3 dir,
    device const GpuEnvHeader& eh,
    device const float4* env_pix
) {
    float blur = as_type<float>(eh._pad.x);
    float bg_scale = as_type<float>(eh._pad.y);
    float3 c = (blur <= 1e-4f) ? eval_env_dir(dir, eh, env_pix) : eval_env_mip(dir, blur, eh, env_pix);
    return c * bg_scale;
}

inline float3 env_brdf_approx(float3 f0, float roughness, float nov) {
    const float4 c0 = float4(-1.0f, -0.0275f, -0.572f, 0.022f);
    const float4 c1 = float4(1.0f, 0.0425f, 1.04f, -0.04f);
    float4 r = roughness * c0 + c1;
    float a004 = min(r.x * r.x, exp2(-9.28f * nov)) * r.x + r.y;
    float2 ab = float2(-1.04f, 1.04f) * a004 + r.zw;
    return clamp(f0 * ab.x + ab.y, float3(0.0f), float3(1.0f));
}

inline float3 eval_env_sh(float3 n, device const GpuEnvHeader& eh) {
    float x = n.x, y = n.y, z = n.z;
    const float c0 = PI;
    const float c1 = (2.0f * PI) / 3.0f;
    const float c2 = PI * 0.25f;
    float3 c = eh.sh_l2[0].xyz * (0.282095f * c0)
        + eh.sh_l2[1].xyz * (0.488603f * y * c1)
        + eh.sh_l2[2].xyz * (0.488603f * z * c1)
        + eh.sh_l2[3].xyz * (0.488603f * x * c1)
        + eh.sh_l2[4].xyz * (1.092548f * x * y * c2)
        + eh.sh_l2[5].xyz * (1.092548f * y * z * c2)
        + eh.sh_l2[6].xyz * (0.315392f * (3.0f * z * z - 1.0f) * c2)
        + eh.sh_l2[7].xyz * (1.092548f * x * z * c2)
        + eh.sh_l2[8].xyz * (0.546274f * (x * x - y * y) * c2);
    return max(c, float3(0.0f));
}

inline float env_pdf_dir(float3 dir, device const GpuEnvHeader& eh, device const float4* env_pix) {
    float tw = as_type<float>(eh.dims.z);
    if (tw <= 1e-6f) return 1.0f / (4.0f * PI);
    uint w = eh.dims.x, h = eh.dims.y;
    float rot = as_type<float>(eh.dims.w);
    float phi = atan2(dir.y, dir.x) + rot;
    float u = phi * (1.0f / TAU);
    u -= floor(u);
    float theta = acos(clamp(dir.z, -1.0f, 1.0f));
    uint x = min(uint(u * float(w)), w - 1u);
    uint y = min(uint((theta * INV_PI) * float(h)), h - 1u);
    // The CDF weights each texel by luminance times its exact solid angle (`BakedEnv::build`),
    // so the solid-angle density is the texel luminance over the total weight, times `wh / 2π²`.
    float lum = max(luma(env_pix[y * w + x].xyz), 1e-5f);
    return (lum * float(w * h)) / (tw * 2.0f * PI * PI);
}

// Bin of the normalized CDF `cdf[off .. off + n)` holding `u`, with `u`'s position inside the
// bin in `frac`. Takes an offset rather than a pointer so the Vulkan translation can index buffers.
inline uint env_pick_bin(device const float* cdf, uint off, uint n, float u, thread float& frac) {
    uint lo = 0u, hi = n - 1u;
    while (lo < hi) {
        uint mid = (lo + hi) >> 1u;
        if (cdf[off + mid] < u) lo = mid + 1u; else hi = mid;
    }
    float c0 = lo > 0u ? cdf[off + lo - 1u] : 0.0f;
    float width = cdf[off + lo] - c0;
    frac = clamp(width > 0.0f ? (u - c0) / width : 0.5f, 0.0f, 0.999999f);
    return lo;
}

inline void sample_env(
    float2 u_rand,
    device const GpuEnvHeader& eh,
    device const float4* env_pix,
    device const float* row_cdf,
    device const float* cond_cdf,
    thread float3& out_dir,
    thread float3& out_rad,
    thread float& out_pdf
) {
    uint w = eh.dims.x, h = eh.dims.y;
    uint x, y;
    float fx, fy;
    if (eh._pad.w != 0u) {
        // Vose O(1) Alias Table lookup: 1 memory fetch instead of O(log H + log W) binary search.
        uint n = w * h;
        float scaled = clamp(u_rand.x, 0.0f, 0.999999f) * float(n);
        uint col = min(uint(scaled), n - 1u);
        float frac = scaled - float(col);
        float prob = row_cdf[col];
        uint cell;
        if (frac < prob) {
            cell = col;
            fx = clamp(frac / max(prob, 1e-6f), 0.0f, 0.999999f);
        } else {
            cell = min(as_type<uint>(cond_cdf[col]), n - 1u);
            fx = clamp((frac - prob) / max(1.0f - prob, 1e-6f), 0.0f, 0.999999f);
        }
        y = cell / w;
        x = cell - y * w;
        fy = clamp(u_rand.y, 0.0f, 0.999999f);
    } else {
        y = env_pick_bin(row_cdf, 0u, h, u_rand.y, fy);
        uint row_off = y * w;
        x = env_pick_bin(cond_cdf, row_off, w, u_rand.x, fx);
    }
    uint row_off = y * w;
    // A uniform point in the texel's solid angle: uniform in `phi` and in `cos(theta)`.
    float rot = as_type<float>(eh.dims.w);
    float phi = (float(x) + fx) / float(w) * TAU - rot;
    float cos0 = cos(float(y) * PI / float(h));
    float cos1 = cos(float(y + 1u) * PI / float(h));
    float cos_t = clamp(mix(cos0, cos1, fy), -1.0f, 1.0f);
    float sin_t = sqrt(max(1.0f - cos_t * cos_t, 0.0f));
    out_dir = float3(sin_t * cos(phi), sin_t * sin(phi), cos_t);
    // Radiance as BSDF-sampled rays see it, so both MIS strategies estimate the same integral.
    out_rad = eval_env_dir(out_dir, eh, env_pix);
    float tw = max(as_type<float>(eh.dims.z), 1e-6f);
    float lum = max(luma(env_pix[row_off + x].xyz), 1e-5f);
    out_pdf = max((lum * float(w * h)) / (tw * 2.0f * PI * PI), 1e-5f);
}

// ── OpenPBR Surface Resolution & BSDF ────────────────────────────────────────
struct Surface {
    float3 specular_color;
    float3 pos;
    float3 geom_n;
    float3 n;
    float3 tangent;
    float3 bitangent;
    float2 uv;
    float3 base_color;
    float roughness;
    float diffuse_roughness;
    float alpha_x;
    float alpha_y;
    float metalness;
    float ior;
    float spec_w;
    float coat_w;
    float coat_r;
    float coat_darkening;
    float trans_w;
    float diff_trans_w;
    float dispersion;
    float transmission_depth;
    float3 trans_col;
    uint material_flags;
    float fuzz_r;
    float fuzz_w;
    float3 fuzz_col;
    float3 sss_radius;
    float sss_w;
    float sss_aniso;
    bool sss_walk_active;
    float3 emission;
    float baked_ao;
    float micro_ao;
    uint obj_id;
    uint mat_id;
    bool shadow_catcher;
    bool front;
};

inline void make_onb(float3 n, thread float3& t, thread float3& b) {
    float3 up = abs(n.z) < 0.999f ? float3(0.0f, 0.0f, 1.0f) : float3(1.0f, 0.0f, 0.0f);
    t = normalize(cross(up, n));
    b = cross(n, t);
}

inline float lattice_value(uint3 point) {
    uint3 p = point & 255u;
    uint h = p.x | (p.y << 8u) | (p.z << 16u);
    h = (h ^ (h >> 16u)) * 0x7feb352du;
    h = (h ^ (h >> 15u)) * 0x846ca68bu;
    return float((h ^ (h >> 16u)) >> 8u) / 16777216.0f;
}

inline float value_noise(float3 p) {
    float3 cell = floor(p);
    uint3 origin = uint3(cell - floor(cell / 256.0f) * 256.0f);
    float3 t = fract(p);
    t = t * t * (3.0f - 2.0f * t);
    float rows[4];
    for (uint i = 0; i < 4; ++i) {
        uint3 v = origin + uint3(0, i & 1u, i >> 1u);
        rows[i] = mix(lattice_value(v), lattice_value(v + uint3(1, 0, 0)), t.x);
    }
    return mix(mix(rows[0], rows[1], t.y), mix(rows[2], rows[3], t.y), t.z);
}

inline void shade_program(thread Surface& sp, float2 uv, device const uint4* program, uint offset, uint count) {
    float3 reg[SVM_LIMIT];
    for (uint pc = 0; pc < min(count, uint(SVM_LIMIT)); ++pc) {
        uint4 inst = program[offset + pc];
        float3 a = inst.y < pc ? reg[inst.y] : float3(0.0f);
        float3 b = inst.z < pc ? reg[inst.z] : float3(0.0f);
        float3 c = inst.w < pc ? reg[inst.w] : float3(0.0f);
        float3 v = float3(0.0f);
        switch (inst.x) {
            case SVM_CONSTANT: v = as_type<float>(inst.y); break;
            case SVM_POSITION: v = sp.pos; break;
            case SVM_NORMAL: v = sp.n; break;
            case SVM_UV: v = float3(uv, 0.0f); break;
            case SVM_BASE: v = sp.base_color; break;
            case SVM_ROUGH: v = sp.roughness; break;
            case SVM_METALLIC: v = sp.metalness; break;
            case SVM_EMISSION: v = sp.emission; break;
            case SVM_TRANS_COLOR: v = sp.trans_col; break;
            case SVM_SET_TRANS_COLOR: sp.trans_col = saturate(a); v = sp.trans_col; break;
            case SVM_IOR: v = sp.ior; break;
            case SVM_DISPERSION: v = sp.dispersion; break;
            case SVM_COAT: v = sp.coat_w; break;
            case SVM_SET_IOR: sp.ior = clamp(a.x, 1.01f, 3.0f); v = sp.ior; break;
            case SVM_SET_DISPERSION: sp.dispersion = max(a.x, 0.0f); v = sp.dispersion; break;
            case SVM_SET_COAT: sp.coat_w = saturate(a.x); v = sp.coat_w; break;
            case SVM_ADD: v = a + b; break;
            case SVM_SUB: v = a - b; break;
            case SVM_MUL: v = a * b; break;
            case SVM_DIV: v = all(b != 0.0f) ? a / b : float3(0.0f); break;
            case SVM_NEG: v = -a; break;
            case SVM_SIN: v = sin(a); break;
            case SVM_COS: v = cos(a); break;
            case SVM_ABS: v = abs(a); break;
            case SVM_FLOOR: v = floor(a); break;
            case SVM_FRACT: v = fract(a); break;
            case SVM_MIN: v = min(a, b); break;
            case SVM_MAX: v = max(a, b); break;
            case SVM_MIX: v = mix(a, b, c); break;
            case SVM_RGB: v = float3(a.x, b.x, c.x); break;
            case SVM_DOT: v = dot(a, b); break;
            case SVM_LENGTH: v = length(a); break;
            case SVM_X: v = a.x; break;
            case SVM_Y: v = a.y; break;
            case SVM_Z: v = a.z; break;
            case SVM_NOISE: v = value_noise(a); break;
            case SVM_SET_BASE: sp.base_color = saturate(a); v = sp.base_color; break;
            case SVM_SET_ROUGH: sp.roughness = clamp(a.x, 0.015f, 1.0f); v = sp.roughness; break;
            case SVM_SET_METALLIC: sp.metalness = saturate(a.x); v = sp.metalness; break;
            case SVM_SET_EMISSION: sp.emission = max(a, 0.0f); v = sp.emission; break;
        }
        reg[pc] = all(isfinite(v)) ? v : float3(0.0f);
    }
}

inline float4 decode_vertex_color(uint w) {
    float r = float((w >> 8u) & 255u) * (1.0f / 255.0f);
    float g = float((w >> 16u) & 255u) * (1.0f / 255.0f);
    float b = float((w >> 24u) & 255u) * (1.0f / 255.0f);
    float a = float((w >> 1u) & 127u) * (1.0f / 127.0f);
    return float4(r * r, g * g, b * b, a);
}

inline Surface resolve_surface(
    HitInfo hit,
    float3 ray_o,
    float3 ray_d,
    device const GpuVertex* verts,
    device const uint* tri_indices,
    device const uint* tri_mats,
    device const GpuInstance* instances,
    device const GpuMaterial* mats,
    device const GpuTexDesc* tex_descs,
    device const uchar* tex_pixels,
    device const uint4* shader_ops,
    uint bounce = 0u,
    bool allow_curves = false
) {
    GpuInstance inst = instances[hit.inst_id];
    uint vert_off = as_type<uint>(inst.nrm_r0.w);
    uint tri_off = as_type<uint>(inst.nrm_r1.w);
    float3 pos = ray_o + ray_d * hit.t;
    bool is_static = (inst.meta.y & 16u) != 0u;

    // Native Metal 3 hardware flat-ribbon curve fast-path (`allow_curves && hit.v < -0.5f`).
    if (allow_curves && hit.v < -0.5f) {
        uint cp0 = tri_indices[tri_off * 3u + hit.prim_id];
        GpuVertex g0 = verts[vert_off + cp0];
        GpuVertex g1 = verts[vert_off + cp0 + 1u];
        float cu = clamp(hit.u, 0.0f, 1.0f);
        float3 p0_loc = g0.pos_u.xyz;
        float3 p1_loc = g1.pos_u.xyz;
        float r_loc = mix(g0.pos_u.w, g1.pos_u.w, cu);
        float3 c_loc = mix(p0_loc, p1_loc, cu);
        float3 c_w = is_static ? c_loc : inst_xform_pos(inst, c_loc);
        float3 axis_loc = p1_loc - p0_loc;
        float3 axis_w = is_static ? axis_loc : inst_xform_dir(inst, axis_loc);
        float axis_len = length(axis_w);
        float3 tan_seg = (axis_len > 1e-8f) ? (axis_w / axis_len) : float3(0.0f, 0.0f, 1.0f);
        float3 t0_loc = decode_oct_u32(g0.attr.z);
        float3 t1_loc = decode_oct_u32(g1.attr.z);
        float3 t_loc = mix(t0_loc, t1_loc, cu);
        float3 t_w = is_static ? t_loc : inst_xform_dir(inst, t_loc);
        float tl = length(t_w);
        float3 hair_tan = (tl > 1e-6f) ? (t_w / tl) : tan_seg;

        float3 wo = normalize(-ray_d);
        float sin_to = clamp(dot(wo, hair_tan), -0.999f, 0.999f);
        float3 wo_p = wo - hair_tan * sin_to;
        float wpl = length(wo_p);
        float3 u_x;
        if (wpl > 1e-5f) {
            u_x = wo_p / wpl;
        } else {
            float3 t_fb, b_fb;
            make_onb(hair_tan, t_fb, b_fb);
            u_x = t_fb;
        }
        float3 u_y = normalize(cross(hair_tan, u_x));
        float inst_scale = length(float3(inst.xform_r0.x, inst.xform_r1.x, inst.xform_r2.x));
        float r_w = max(r_loc * inst_scale, 1e-6f);
        float3 rel = pos - c_w;
        float h_off = clamp(dot(rel, u_y) / r_w, -0.995f, 0.995f);
        float cos_g = sqrt(max(1.0f - h_off * h_off, 1e-4f));
        // Analytical round-cylinder radial normal reconstructed from flat ribbon hit offset `h_off`!
        float3 gn = normalize(u_x * cos_g + u_y * h_off);
        bool front = true;

        uint mat_idx = resolve_mat_idx(inst, hit.prim_id, tri_mats);
        uint packed_oid = inst.meta.x;
        GpuMaterial m = mats[mat_idx];
        float u_along = mix(as_type<float>(g0.attr.x), as_type<float>(g1.attr.x), cu);
        float seed = as_type<float>(g0.attr.y);
        float2 uv = apply_uv_xform(float2(u_along, seed), m.uv_xform, m.alpha_uv_rot.z);

        Surface sp;
        sp.specular_color = m.specular_color.xyz;
        sp.pos = pos;
        sp.geom_n = gn;
        sp.n = gn;
        sp.tangent = hair_tan;
        float3 b_raw = cross(gn, hair_tan);
        float b_len = length(b_raw);
        sp.bitangent = (b_len > 1e-6f) ? (b_raw / b_len) : u_y;
        sp.uv = uv;
        sp.base_color = m.base_color_metal.xyz;
        if (m.tex_ids_a.x >= 0) {
            sp.base_color *= sample_tex_bilinear(m.tex_ids_a.x, uv, tex_descs, tex_pixels).xyz;
        }
        sp.metalness = m.base_color_metal.w;
        sp.roughness = m.spec_rough_ior_w.x;
        sp.ior = m.spec_rough_ior_w.y;
        sp.spec_w = m.spec_rough_ior_w.z;
        sp.coat_w = m.spec_rough_ior_w.w;
        sp.coat_r = m.emit_coat_fuzz_r.w;
        sp.trans_col = m.trans_col_w.xyz;
        sp.trans_w = m.trans_col_w.w;
        sp.diff_trans_w = clamp(m.det8.w, 0.0f, 1.0f);
        sp.dispersion = m.alpha_uv_rot.w;
        sp.transmission_depth = as_type<float>(m.shader_range.z);
        sp.fuzz_col = m.fuzz_col_w.xyz;
        sp.fuzz_w = m.fuzz_col_w.w;
        sp.fuzz_r = max(0.05f, float(m.shader_range.w & 0xFFFFu) * (1.0f / 65535.0f));
        sp.diffuse_roughness = clamp(float(m.shader_range.w >> 16u) * (1.0f / 65535.0f), 0.0f, 1.0f);
        sp.sss_radius = max(m.sss_params.xyz, float3(0.0f));
        sp.sss_w = clamp(m.sss_params.w, 0.0f, 1.0f);
        sp.sss_aniso = clamp(m.specular_color.w, -0.9f, 0.9f);
        sp.sss_walk_active = false;
        sp.material_flags = as_type<uint>(m.tex_ids_b.w);
        sp.emission = m.emit_coat_fuzz_r.xyz;
        sp.baked_ao = 1.0f;
        sp.micro_ao = 1.0f;
        sp.coat_darkening = m.det6.w;
        sp.obj_id = packed_oid & 0x3FFFFFFFu;
        sp.mat_id = mat_idx + 1u;
        sp.shadow_catcher = (packed_oid & 0x80000000u) != 0u;
        sp.front = front;
        float a_c = max(sp.roughness * sp.roughness, 0.004f);
        sp.alpha_x = a_c;
        sp.alpha_y = a_c;
        return sp;
    }

    uint idx_base = (tri_off + hit.prim_id) * 3u;
    GpuVertex v0 = verts[vert_off + tri_indices[idx_base]];
    GpuVertex v1 = verts[vert_off + tri_indices[idx_base + 1u]];
    GpuVertex v2 = verts[vert_off + tri_indices[idx_base + 2u]];

    float wb = max(1.0f - hit.u - hit.v, 0.0f);
    float3 de1 = v1.pos_u.xyz - v0.pos_u.xyz;
    float3 de2 = v2.pos_u.xyz - v0.pos_u.xyz;
    float3 e1 = is_static ? de1 : inst_xform_dir(inst, de1);
    float3 e2 = is_static ? de2 : inst_xform_dir(inst, de2);
    float l1 = length(e1), l2 = length(e2);
    float3 gc = (l1 > 1e-18f && l2 > 1e-18f) ? cross(e1 / l1, e2 / l2) : float3(0.0f);
    float gl = length(gc);
    float3 gn = (gl > 1e-7f) ? (gc / gl) : float3(0.0f, 0.0f, 1.0f);
    // Static packing has already corrected winding in world space. For
    // live instances a reflection reverses the geometric cross product and
    // the orientation of both tangent frames, but not inverse-transpose normals.
    bool mirrored = !is_static && dot(inst.xform_r0.xyz, cross(inst.xform_r1.xyz, inst.xform_r2.xyz)) < 0.0f;
    if (mirrored) gn = -gn;
    bool front = dot(ray_d, gn) <= 0.0f;
    if (!front) gn = -gn;

    float3 n = gn;
    if ((inst.meta.y & 1u) != 0u) {
        float3 n0 = decode_oct_u32(v0.attr.x);
        float3 n1 = decode_oct_u32(v1.attr.x);
        float3 n2 = decode_oct_u32(v2.attr.x);
        float3 n_loc = n0 * wb + n1 * hit.u + n2 * hit.v;
        float3 n_w = is_static ? n_loc : inst_xform_normal(inst, n_loc);
        float nl = length(n_w);
        if (nl > 1e-6f) {
            n = n_w / nl;
            if (!front) n = -n;
        }
    }
    float2 uv0 = float2(v0.pos_u.w, as_type<float>(v0.attr.y));
    float2 uv1 = float2(v1.pos_u.w, as_type<float>(v1.attr.y));
    float2 uv2 = float2(v2.pos_u.w, as_type<float>(v2.attr.y));
    float2 uv = uv0 * wb + uv1 * hit.u + uv2 * hit.v;

    uint mat_idx;
    uint packed_oid;
    if (is_static) {
        uint pm = tri_mats[tri_off + hit.prim_id];
        mat_idx = pm & 0xFFFFu;
        packed_oid = instances[pm >> 16u].meta.x;
    } else {
        mat_idx = resolve_mat_idx(inst, hit.prim_id, tri_mats);
        packed_oid = inst.meta.x;
    }
    GpuMaterial m = mats[mat_idx];
    uv = apply_uv_xform(uv, m.uv_xform, m.alpha_uv_rot.z);

    Surface sp;
    sp.specular_color = m.specular_color.xyz;
    sp.pos = pos;
    sp.geom_n = gn;
    sp.n = n;
    sp.uv = uv;
    sp.base_color = m.base_color_metal.xyz;
    if (((v0.attr.w & v1.attr.w & v2.attr.w) & 0xFFFFFFFEu) != 0xFFFFFFFEu) {
        float4 c0 = decode_vertex_color(v0.attr.w);
        float4 c1 = decode_vertex_color(v1.attr.w);
        float4 c2 = decode_vertex_color(v2.attr.w);
        float4 vc = c0 * wb + c1 * hit.u + c2 * hit.v;
        sp.base_color *= vc.xyz;
    }
    sp.metalness = m.base_color_metal.w;
    sp.roughness = m.spec_rough_ior_w.x;
    sp.ior = m.spec_rough_ior_w.y;
    sp.spec_w = m.spec_rough_ior_w.z;
    sp.coat_w = m.spec_rough_ior_w.w;
    sp.coat_r = m.emit_coat_fuzz_r.w;
    sp.trans_col = m.trans_col_w.xyz;
    sp.trans_w = m.trans_col_w.w;
    sp.diff_trans_w = clamp(m.det8.w, 0.0f, 1.0f);
    sp.dispersion = m.alpha_uv_rot.w;
    sp.transmission_depth = as_type<float>(m.shader_range.z);
    sp.fuzz_col = m.fuzz_col_w.xyz;
    sp.fuzz_w = m.fuzz_col_w.w;
    sp.fuzz_r = max(0.05f, float(m.shader_range.w & 0xFFFFu) * (1.0f / 65535.0f));
    sp.diffuse_roughness = clamp(float(m.shader_range.w >> 16u) * (1.0f / 65535.0f), 0.0f, 1.0f);
    sp.sss_radius = max(m.sss_params.xyz, float3(0.0f));
    sp.sss_w = clamp(m.sss_params.w, 0.0f, 1.0f);
    sp.sss_aniso = clamp(m.specular_color.w, -0.9f, 0.9f);
    sp.sss_walk_active = false;
    sp.material_flags = as_type<uint>(m.tex_ids_b.w);
    sp.emission = m.emit_coat_fuzz_r.xyz;
    sp.baked_ao = 1.0f;
    sp.micro_ao = 1.0f;
    sp.coat_darkening = m.det6.w;
    sp.obj_id = packed_oid & 0x3FFFFFFFu;
    sp.mat_id = mat_idx + 1u;
    sp.shadow_catcher = (packed_oid & 0x80000000u) != 0u;
    sp.front = front;
    float3 surf_t, surf_b;
    make_onb(sp.n, surf_t, surf_b);
    if ((inst.meta.y & 2u) != 0u) {
        float3 t0 = decode_oct_u32(v0.attr.z);
        float3 t1 = decode_oct_u32(v1.attr.z);
        float3 t2 = decode_oct_u32(v2.attr.z);
        float3 t_loc = t0 * wb + t1 * hit.u + t2 * hit.v;
        float3 tw = is_static ? t_loc : inst_xform_dir(inst, t_loc);
        float twl = length(tw);
        if (twl > 1e-6f) {
            tw /= twl;
            float3 to = tw - sp.n * dot(tw, sp.n);
            float tol = length(to);
            if (tol > 1e-4f) {
                surf_t = to / tol;
                float tsgn = (((v0.attr.w & 1u) != 0u) != mirrored) ? -1.0f : 1.0f;
                surf_b = cross(sp.n, surf_t) * tsgn;
            }
        }
    }
    sp.tangent = surf_t;
    sp.bitangent = surf_b;
    float a_init = max(sp.roughness * sp.roughness, 0.004f);
    sp.alpha_x = a_init;
    sp.alpha_y = a_init;

    bool fast_tex = (bounce >= 2u);
    if (m.tex_ids_a.x >= 0) {
        float4 bc = fast_tex
            ? sample_tex_nearest(m.tex_ids_a.x, uv, tex_descs, tex_pixels)
            : sample_tex_bilinear(m.tex_ids_a.x, uv, tex_descs, tex_pixels);
        sp.base_color *= bc.xyz;
    }
    if (m.tex_ids_a.y >= 0) {
        float4 mr = fast_tex
            ? sample_tex_nearest(m.tex_ids_a.y, uv, tex_descs, tex_pixels)
            : sample_tex_bilinear(m.tex_ids_a.y, uv, tex_descs, tex_pixels);
        sp.roughness = clamp(sp.roughness * mr.y, 0.02f, 1.0f);
        sp.metalness = clamp(sp.metalness * mr.z, 0.0f, 1.0f);
    }
    if (bounce == 0u && m.tex_ids_a.w >= 0) {
        float occ = sample_tex_bilinear(m.tex_ids_a.w, uv, tex_descs, tex_pixels).x;
        sp.baked_ao = mix(1.0f, occ, m.tex_ids_b.z);
    }
    int em_id = int(as_type<uint>(m.tex_ids_b.x));
    if (em_id >= 0) {
        float4 em = fast_tex
            ? sample_tex_nearest(em_id, uv, tex_descs, tex_pixels)
            : sample_tex_bilinear(em_id, uv, tex_descs, tex_pixels);
        sp.emission *= em.xyz;
    }
    if (m.tex_ids_a.z >= 0 && (bounce == 0u || (bounce == 1u && sp.roughness < 0.35f))) {
        float3 tan_w = float3(1.0f, 0.0f, 0.0f);
        float t_sign = 1.0f;
        if ((inst.meta.y & 2u) != 0u) {
            float3 t0 = decode_oct_u32(v0.attr.z);
            float3 t1 = decode_oct_u32(v1.attr.z);
            float3 t2 = decode_oct_u32(v2.attr.z);
            float3 t_loc = t0 * wb + t1 * hit.u + t2 * hit.v;
            tan_w = is_static ? t_loc : inst_xform_dir(inst, t_loc);
            t_sign = (((v0.attr.w & 1u) != 0u) != mirrored) ? -1.0f : 1.0f;
        }
        float twl = length(tan_w);
        if (twl > 1e-12f) {
            tan_w /= twl;
            float3 t_orth = tan_w - n * dot(tan_w, n);
            float tl = length(t_orth);
            if (tl > 1e-4f) {
                float3 T = t_orth / tl;
                float3 B = cross(n, T) * t_sign;
                float3 nm = sample_tex_bilinear(m.tex_ids_a.z, uv, tex_descs, tex_pixels).xyz * 2.0f - 1.0f;
                nm.xy *= m.tex_ids_b.y;
                sp.n = normalize(T * nm.x + B * nm.y + n * max(nm.z, 0.05f));
            }
        }
    }
    if (m.shader_range.y > 0u) shade_program(sp, uv, shader_ops, m.shader_range.x, m.shader_range.y);
    if (as_type<uint>(m.tex_ids_b.w) & 4u) sp.dispersion = 0.0f; // thin-walled surface
    // Clamp shading normal facing view to avoid dark grazing rims on decimated/normal-mapped meshes
    float3 wo = normalize(-ray_d);
    float ndv = dot(sp.n, wo);
    if (ndv < 0.02f) {
        sp.n = normalize(sp.n + wo * (0.04f - ndv));
    }
    float3 t_o = sp.tangent - sp.n * dot(sp.tangent, sp.n);
    float tl_o = length(t_o);
    if (tl_o > 1e-4f) {
        sp.tangent = t_o / tl_o;
        sp.bitangent = normalize(cross(sp.n, sp.tangent));
    } else {
        make_onb(sp.n, sp.tangent, sp.bitangent);
    }
    float aniso = clamp(m.det6.y, -0.98f, 0.98f);
    float a_rot = m.det6.z * TAU;
    if (abs(a_rot) > 1e-4f) {
        float ca = cos(a_rot), sa = sin(a_rot);
        float3 rt = sp.tangent * ca + sp.bitangent * sa;
        float3 rb = sp.bitangent * ca - sp.tangent * sa;
        sp.tangent = normalize(rt);
        sp.bitangent = normalize(rb);
    }
    float a_base = max(sp.roughness * sp.roughness, 0.004f);
    if (abs(aniso) > 1e-3f) {
        float asp = sqrt(max(1.0f - 0.9f * abs(aniso), 0.05f));
        sp.alpha_x = (aniso >= 0.0f) ? max(a_base / asp, 0.002f) : max(a_base * asp, 0.002f);
        sp.alpha_y = (aniso >= 0.0f) ? max(a_base * asp, 0.002f) : max(a_base / asp, 0.002f);
    } else {
        sp.alpha_x = a_base;
        sp.alpha_y = a_base;
    }
    return sp;
}

// ── Procedural Surface Detail, Weathering, Hardware-RT Bevel/Joint & OBB Decals ──
inline uint hash_cell_s(int ix, int iy, int iz, uint seed) {
    uint h = (uint(ix) * 0x9E3779B1u) ^ (uint(iy) * 0x85EBCA77u) ^ (uint(iz) * 0xC2B2AE3Du) ^ seed;
    h ^= h >> 16u;
    h *= 0x7FEB352Du;
    h ^= h >> 15u;
    h *= 0x846CA68Bu;
    return h ^ (h >> 16u);
}

inline float value_noise3_s(float3 p, uint seed) {
    int3 i0 = int3(floor(p));
    float3 f = p - float3(i0);
    float3 u = f * f * (3.0f - 2.0f * f);
    float acc = 0.0f;
    for (int dk = 0; dk <= 1; ++dk) {
        float wz = (dk == 0) ? (1.0f - u.z) : u.z;
        for (int dj = 0; dj <= 1; ++dj) {
            float wy = (dj == 0) ? (1.0f - u.y) : u.y;
            for (int di = 0; di <= 1; ++di) {
                float wx = (di == 0) ? (1.0f - u.x) : u.x;
                float v = float(hash_cell_s(i0.x + di, i0.y + dj, i0.z + dk, seed) >> 8u) * (1.0f / 16777216.0f);
                acc += v * (wx * wy * wz);
            }
        }
    }
    return acc;
}

inline float fbm3_s(float3 p, int oct, uint seed) {
    float sum = 0.0f;
    float amp = 0.5f;
    float norm = 0.0f;
    float3 q = p;
    for (int i = 0; i < oct; ++i) {
        sum += amp * value_noise3_s(q, seed + uint(i) * 0x9E3779B9u);
        norm += amp;
        q = q * 2.03f + float3(17.3f, 31.7f, 11.9f);
        amp *= 0.5f;
    }
    return sum / max(norm, 1e-6f);
}

inline float3 grad_vec3_c2(int ix, int iy, int iz, uint seed) {
    uint h = hash_cell_s(ix, iy, iz, seed);
    float z = float(h & 0xFFFFu) * (2.0f / 65535.0f) - 1.0f;
    float phi = float((h >> 16u) & 0xFFFFu) * (6.28318530718f / 65536.0f);
    float r = sqrt(max(1.0f - z * z, 0.0f));
    return float3(r * cos(phi), r * sin(phi), z);
}

// Continuous C2 quintic 3D gradient (Perlin) noise with exact analytical world gradient.
inline float4 perlin3_grad_c2(float3 p, uint seed) {
    float3 pi = floor(p);
    int3 i0 = int3(pi);
    float3 f = p - pi;

    float3 u  = f * f * f * (f * (f * 6.0f - 15.0f) + 10.0f);
    float3 du = 30.0f * f * f * (f - 1.0f) * (f - 1.0f);

    float3 g000 = grad_vec3_c2(i0.x,     i0.y,     i0.z,     seed);
    float3 g100 = grad_vec3_c2(i0.x + 1, i0.y,     i0.z,     seed);
    float3 g010 = grad_vec3_c2(i0.x,     i0.y + 1, i0.z,     seed);
    float3 g110 = grad_vec3_c2(i0.x + 1, i0.y + 1, i0.z,     seed);
    float3 g001 = grad_vec3_c2(i0.x,     i0.y,     i0.z + 1, seed);
    float3 g101 = grad_vec3_c2(i0.x + 1, i0.y,     i0.z + 1, seed);
    float3 g011 = grad_vec3_c2(i0.x,     i0.y + 1, i0.z + 1, seed);
    float3 g111 = grad_vec3_c2(i0.x + 1, i0.y + 1, i0.z + 1, seed);

    float v000 = dot(g000, f - float3(0.0f, 0.0f, 0.0f));
    float v100 = dot(g100, f - float3(1.0f, 0.0f, 0.0f));
    float v010 = dot(g010, f - float3(0.0f, 1.0f, 0.0f));
    float v110 = dot(g110, f - float3(1.0f, 1.0f, 0.0f));
    float v001 = dot(g001, f - float3(0.0f, 0.0f, 1.0f));
    float v101 = dot(g101, f - float3(1.0f, 0.0f, 1.0f));
    float v011 = dot(g011, f - float3(0.0f, 1.0f, 1.0f));
    float v111 = dot(g111, f - float3(1.0f, 1.0f, 1.0f));

    float k0 = v000;
    float k1 = v100 - v000;
    float k2 = v010 - v000;
    float k3 = v001 - v000;
    float k4 = v000 - v100 - v010 + v110;
    float k5 = v000 - v010 - v001 + v011;
    float k6 = v000 - v100 - v001 + v101;
    float k7 = -v000 + v100 + v010 - v110 + v001 - v101 - v011 + v111;

    float val = k0 + k1 * u.x + k2 * u.y + k3 * u.z
              + k4 * u.x * u.y + k5 * u.y * u.z + k6 * u.z * u.x
              + k7 * u.x * u.y * u.z;

    float3 g_interp = g000
        + (g100 - g000) * u.x
        + (g010 - g000) * u.y
        + (g001 - g000) * u.z
        + (g000 - g100 - g010 + g110) * (u.x * u.y)
        + (g000 - g010 - g001 + g011) * (u.y * u.z)
        + (g000 - g100 - g001 + g101) * (u.z * u.x)
        + (-g000 + g100 + g010 - g110 + g001 - g101 - g011 + g111) * (u.x * u.y * u.z);

    float3 dv_du = float3(
        k1 + k4 * u.y + k6 * u.z + k7 * u.y * u.z,
        k2 + k5 * u.z + k4 * u.x + k7 * u.z * u.x,
        k3 + k6 * u.x + k5 * u.y + k7 * u.x * u.y
    );

    float3 grad = g_interp + du * dv_du;
    return float4(val, grad.x, grad.y, grad.z);
}

// Exact integer-ninths orthonormal 3D octave rotations (zero axis-aligned grid artifacts on flat CAD planes).
inline float3 rot_oct1(float3 p) {
    const float k = 1.0f / 9.0f;
    return float3(
        ( 1.0f * p.x + 4.0f * p.y + 8.0f * p.z) * k,
        ( 4.0f * p.x + 7.0f * p.y - 4.0f * p.z) * k,
        (-8.0f * p.x + 4.0f * p.y - 1.0f * p.z) * k
    );
}
inline float3 rot_oct1_t(float3 g) {
    const float k = 1.0f / 9.0f;
    return float3(
        ( 1.0f * g.x + 4.0f * g.y - 8.0f * g.z) * k,
        ( 4.0f * g.x + 7.0f * g.y + 4.0f * g.z) * k,
        ( 8.0f * g.x - 4.0f * g.y - 1.0f * g.z) * k
    );
}
inline float3 rot_oct2(float3 p) {
    const float k = 1.0f / 9.0f;
    return float3(
        ( 4.0f * p.x + 7.0f * p.y - 4.0f * p.z) * k,
        (-8.0f * p.x + 4.0f * p.y - 1.0f * p.z) * k,
        ( 1.0f * p.x + 4.0f * p.y + 8.0f * p.z) * k
    );
}
inline float3 rot_oct2_t(float3 g) {
    const float k = 1.0f / 9.0f;
    return float3(
        ( 4.0f * g.x - 8.0f * g.y + 1.0f * g.z) * k,
        ( 7.0f * g.x + 4.0f * g.y + 4.0f * g.z) * k,
        (-4.0f * g.x - 1.0f * g.y + 8.0f * g.z) * k
    );
}

inline float nyquist_band_weight(float freq, float eff_px) {
    if (eff_px <= 1e-8f) return 1.0f;
    float lambda = 1.0f / max(freq, 1e-4f);
    float t = clamp((lambda - 2.4f * eff_px) / max(3.2f * eff_px, 1e-8f), 0.0f, 1.0f);
    return t * t * (3.0f - 2.0f * t);
}

// Physically based Nyquist-filtered C2 micro-grain with analytical Toksvig/LEAN unresolved slope variance.
inline float4 eval_pbr_micro_grain_gpu(
    int kind,
    float3 pos,
    float scale,
    float amp,
    float eff_px,
    thread float& out_unres_var
) {
    out_unres_var = 0.0f;
    if (kind == 0 || abs(amp) <= 1e-8f) return float4(0.0f);
    float s = max(scale, 1.0f);
    const float H_NORM = 2.0f;
    float a_norm = amp * H_NORM;

    if (kind == 1) { // CastStipple: tight VDI-24/27 molded-polymer & fine powder-coat micro-pebble
        float f0 = s * 0.42f;
        float f1 = s * 1.08f;
        float f2 = s * 2.10f;
        float w0 = 0.14f, w1 = 0.88f, w2 = 0.40f;
        float ny0 = nyquist_band_weight(f0, eff_px);
        float ny1 = nyquist_band_weight(f1, eff_px);
        float ny2 = nyquist_band_weight(f2, eff_px);

        float v = 0.0f;
        float3 g = float3(0.0f);
        if (ny0 > 1e-4f) {
            float4 n0 = perlin3_grad_c2(pos * f0, 0x1B873593u);
            float c = a_norm * w0 * ny0;
            v += n0.x * c;
            g += n0.yzw * (f0 * c);
        }
        if (ny1 > 1e-4f) {
            float4 n1 = perlin3_grad_c2(rot_oct1(pos * f1) + float3(19.3f, -11.7f, 7.9f), 0xCC9E2D51u);
            // Smooth dome shaping (h = v - 0.42 v^2): rounds pebble tops, softly cups valleys, zero frequency doubling.
            float h1 = n1.x - 0.42f * n1.x * n1.x;
            float dh1 = 1.0f - 0.84f * n1.x;
            float c = a_norm * w1 * ny1;
            v += h1 * c;
            g += rot_oct1_t(n1.yzw) * (dh1 * f1 * c);
        }
        if (ny2 > 1e-4f) {
            float4 n2 = perlin3_grad_c2(rot_oct2(pos * f2) + float3(-7.4f, 13.1f, -5.2f), 0x517CC1B7u);
            float h2 = n2.x - 0.38f * n2.x * n2.x;
            float dh2 = 1.0f - 0.76f * n2.x;
            float c = a_norm * w2 * ny2;
            v += h2 * c;
            g += rot_oct2_t(n2.yzw) * (dh2 * f2 * c);
        }
        float s0 = a_norm * w0 * f0;
        float s1 = a_norm * w1 * f1;
        float s2 = a_norm * w2 * f2;
        float uv = 0.30f * (
            (1.0f - ny0 * ny0) * s0 * s0 +
            (1.0f - ny1 * ny1) * s1 * s1 +
            (1.0f - ny2 * ny2) * s2 * s2
        );
        out_unres_var = min(uv, 0.12f);
        return float4(v, g.x, g.y, g.z);
    } else if (kind == 2) { // BeadBlast: isotropic fine satin anodized micro-grain
        float f0 = s * 0.55f;
        float f1 = s * 1.30f;
        float f2 = s * 2.55f;
        float w0 = 0.16f, w1 = 0.82f, w2 = 0.42f;
        float ny0 = nyquist_band_weight(f0, eff_px);
        float ny1 = nyquist_band_weight(f1, eff_px);
        float ny2 = nyquist_band_weight(f2, eff_px);

        float v = 0.0f;
        float3 g = float3(0.0f);
        if (ny0 > 1e-4f) {
            float4 n0 = perlin3_grad_c2(pos * f0, 0x85EBCA6Bu);
            float c = a_norm * w0 * ny0;
            v += n0.x * c;
            g += n0.yzw * (f0 * c);
        }
        if (ny1 > 1e-4f) {
            float4 n1 = perlin3_grad_c2(rot_oct1(pos * f1) + float3(-8.1f, 23.4f, -14.2f), 0xC2B2AE35u);
            float c = a_norm * w1 * ny1;
            v += n1.x * c;
            g += rot_oct1_t(n1.yzw) * (f1 * c);
        }
        if (ny2 > 1e-4f) {
            float4 n2 = perlin3_grad_c2(rot_oct2(pos * f2) + float3(11.3f, -6.7f, 17.9f), 0x94D049BBu);
            float c = a_norm * w2 * ny2;
            v += n2.x * c;
            g += rot_oct2_t(n2.yzw) * (f2 * c);
        }
        float s0 = a_norm * w0 * f0;
        float s1 = a_norm * w1 * f1;
        float s2 = a_norm * w2 * f2;
        float uv = 0.30f * (
            (1.0f - ny0 * ny0) * s0 * s0 +
            (1.0f - ny1 * ny1) * s1 * s1 +
            (1.0f - ny2 * ny2) * s2 * s2
        );
        out_unres_var = min(uv, 0.10f);
        return float4(v, g.x, g.y, g.z);
    } else { // FoilCrinkle: subtle smooth glossy laminate adhesive wave
        float f0 = s * 0.42f;
        float f1 = s * 0.95f;
        float w0 = 0.42f, w1 = 0.16f;
        float ny0 = nyquist_band_weight(f0, eff_px);
        float ny1 = nyquist_band_weight(f1, eff_px);
        float v = 0.0f;
        float3 g = float3(0.0f);
        if (ny0 > 1e-4f) {
            float4 n0 = perlin3_grad_c2(pos * f0, 0x27D4EB2Du);
            float c = a_norm * w0 * ny0;
            v += n0.x * c;
            g += n0.yzw * (f0 * c);
        }
        if (ny1 > 1e-4f) {
            float4 n1 = perlin3_grad_c2(rot_oct1(pos * f1) + float3(5.4f, -9.2f, 3.7f), 0x165667B1u);
            float c = a_norm * w1 * ny1;
            v += n1.x * c;
            g += rot_oct1_t(n1.yzw) * (f1 * c);
        }
        return float4(v, g.x, g.y, g.z);
    }
}

inline float4 eval_procedural_grain_gpu(int kind, float3 pos, float scale, float amp) {
    float dummy_var = 0.0f;
    return eval_pbr_micro_grain_gpu(kind, pos, scale, amp, 0.0f, dummy_var);
}

inline float4 eval_micro_scratches_gpu(float3 pos, float3 n_macro, float density, float depth) {
    if (density <= 1e-4f) return float4(0.0f);
    float d_clamp = clamp(density, 0.0f, 2.5f);
    float3 grad = float3(0.0f);
    float mask_max = 0.0f;
    float3 t0, b0;
    make_onb(n_macro, t0, b0);
    // 3-layer Merillou handling scratches:
    //   layer 0: long 8-15 mm fine handling hairlines across V-trough, hood & deck
    //   layer 1: medium 3-6 mm pocket/holster scuffs
    //   layer 2: dense fine 1-2.5 mm micro-scratches everywhere
    for (int layer = 0; layer < 3; ++layer) {
        float cell_scale = (layer == 0) ? 72.0f : ((layer == 1) ? 165.0f : 340.0f);
        float half_w = (layer == 0) ? 0.0046f : ((layer == 1) ? 0.0056f : 0.0052f);
        float prob = clamp(((layer == 0) ? 0.085f : ((layer == 1) ? 0.105f : 0.115f)) * d_clamp, 0.0f, 0.28f);
        float l_depth = (layer == 0) ? (depth * 1.15f) : ((layer == 1) ? depth : (depth * 0.65f));
        float l_gain = (layer == 0) ? 0.85f : ((layer == 1) ? 0.95f : 0.65f);
        uint seed = (layer == 0) ? 0x243F6A88u : ((layer == 1) ? 0x6A09E667u : 0xBB67AE85u);
        float3 q = pos * cell_scale;
        int3 i0 = int3(floor(q - 0.5f));
        for (int dk = 0; dk <= 1; ++dk) {
            int kz = i0.z + dk;
            for (int dj = 0; dj <= 1; ++dj) {
                int jy = i0.y + dj;
                for (int di = 0; di <= 1; ++di) {
                    int ix = i0.x + di;
                    uint h = hash_cell_s(ix, jy, kz, seed);
                    float r_spawn = float(h & 0xFFFFu) * (1.0f / 65535.0f);
                    if (r_spawn > prob) continue;
                    uint h2 = hash_cell_s(ix, jy, kz, seed ^ 0x9E3779B9u);
                    float3 c = float3(
                        float(ix) + 0.15f + 0.70f * float((h >> 16u) & 0xFFu) * (1.0f / 255.0f),
                        float(jy) + 0.15f + 0.70f * float((h >> 24u) & 0xFFu) * (1.0f / 255.0f),
                        float(kz) + 0.15f + 0.70f * float(h2 & 0xFFu) * (1.0f / 255.0f)
                    );
                    float ang = float((h2 >> 8u) & 0xFFFu) * (TAU / 4095.0f);
                    float half_len = (layer == 0 ? 0.22f : 0.16f) + 0.32f * float((h2 >> 20u) & 0xFFu) * (1.0f / 255.0f);
                    float sc_var = 0.30f + 0.70f * float((h2 >> 28u) & 0xFu) * (1.0f / 15.0f);
                    float3 dir = normalize(t0 * cos(ang) + b0 * sin(ang));
                    float3 perp = normalize(cross(n_macro, dir));
                    float3 rel = q - c;
                    float along = dot(rel, dir);
                    if (abs(along) >= half_len) continue;
                    float across = dot(rel, perp);
                    float u_w = abs(across) / half_w;
                    if (u_w >= 1.0f) continue;
                    float end_t = 1.0f - abs(along) / half_len;
                    float end_fade = clamp(end_t * 3.5f, 0.0f, 1.0f);
                    float w_prof = (1.0f - u_w * u_w) * end_fade;
                    mask_max = max(mask_max, w_prof * l_gain * sc_var);
                    float slope = ((across >= 0.0f) ? 1.0f : -1.0f) * (l_depth * cell_scale / max(half_w, 1e-4f)) * end_fade * sc_var;
                    grad += perp * slope;
                }
            }
        }
    }
    return float4(clamp(mask_max, 0.0f, 1.0f), grad.x, grad.y, grad.z);
}

// Variance-normalized 3D coherent complex phasor octave (re, im) matching CPU coherent_phasor_octave
inline float2 coherent_phasor_field_gpu(float3 q, uint seed) {
    const float R2 = 0.85f * 0.85f;
    const float INV_R2 = 1.0f / R2;
    int3 i0 = int3(floor(q - 0.5f));
    float re = 0.0f, im = 0.0f, w2 = 0.0f;
    for (int dk = 0; dk <= 1; ++dk) {
        int kz = i0.z + dk;
        for (int dj = 0; dj <= 1; ++dj) {
            int jy = i0.y + dj;
            for (int di = 0; di <= 1; ++di) {
                int ix = i0.x + di;
                uint h = hash_cell_s(ix, jy, kz, seed);
                float jx = (float(h & 0xFFu) * (1.0f / 255.0f) - 0.5f) * 0.72f;
                float jy_f = (float((h >> 8u) & 0xFFu) * (1.0f / 255.0f) - 0.5f) * 0.72f;
                float jz = (float((h >> 16u) & 0xFFu) * (1.0f / 255.0f) - 0.5f) * 0.72f;
                float3 d = q - float3(float(ix) + 0.5f + jx, float(jy) + 0.5f + jy_f, float(kz) + 0.5f + jz);
                float r2 = dot(d, d);
                if (r2 < R2) {
                    float t = 1.0f - r2 * INV_R2;
                    float w = t * t;
                    float phase = float((h >> 24u) & 0xFFu) * (TAU / 256.0f);
                    re += w * cos(phase);
                    im += w * sin(phase);
                    w2 += w * w;
                }
            }
        }
    }
    if (w2 <= 1e-6f) return float2(0.7071f, 0.7071f);
    float inv_s = 1.0f / sqrt(w2);
    return float2(re * inv_s, im * inv_s);
}

// High-contrast coherent Rayleigh interference laser speckle (|0.80 E1 + 0.60 E2|^2 + phase-vortex dark voids)
inline float eval_laser_speckle_gain_gpu(float3 pos, float strength, float scale) {
    float c = clamp(strength, 0.0f, 1.0f);
    if (c <= 1e-4f) return 1.0f;
    float s = max(scale, 50.0f);
    float2 e1 = coherent_phasor_field_gpu(pos * s, 0x51A7E291u);
    float3 p2 = float3(
        pos.x * 0.86f - pos.y * 0.51f,
        pos.x * 0.51f + pos.y * 0.86f,
        pos.z
    ) * (s * 2.13f) + float3(17.3f, -9.7f, 5.1f);
    float2 e2 = coherent_phasor_field_gpu(p2, 0xB74E1C63u);
    float re = 0.80f * e1.x + 0.60f * e2.x;
    float im = 0.80f * e1.y + 0.60f * e2.y;
    float rayleigh_i = re * re + im * im;
    // Deep destructive phase-vortex voids (<0.62 -> 0..0.14) + sparkling constructive laser peaks (1.5..3.8x)
    float shaped;
    if (rayleigh_i < 0.62f) {
        float t = rayleigh_i * (1.0f / 0.62f);
        shaped = (t * t * t) * 0.14f;
    } else {
        shaped = 0.14f + (rayleigh_i - 0.62f) * 1.72f;
    }
    return clamp(mix(1.0f, shaped, c), 0.04f, 3.8f);
}

inline float3 multi_bounce_ao_gpu(float3 albedo, float ao) {
    if (ao >= 0.9999f) return float3(1.0f);
    float aoc = clamp(ao, 0.0f, 1.0f);
    float3 r = clamp(albedo, 0.0f, 0.99f);
    float3 a = 2.0404f * r - 0.3324f;
    float3 b = -4.7951f * r + 0.6417f;
    float3 c = 2.7552f * r + 0.6903f;
    return clamp(((a * aoc + b) * aoc + c) * aoc, float3(0.0f), float3(1.0f));
}

inline float specular_ao_lagarde_gpu(float nov, float ao, float roughness) {
    if (ao >= 0.9999f) return 1.0f;
    float n_v = clamp(nov, 0.001f, 1.0f);
    float aoc = clamp(ao, 0.0f, 1.0f);
    float expo = exp2(-16.0f * clamp(roughness, 0.0f, 1.0f) - 1.0f);
    return clamp(pow(n_v + aoc, expo) - 1.0f + aoc, 0.0f, 1.0f);
}

inline uint resolve_hit_oid_and_normal(
    HitInfo h,
    device const GpuVertex* verts,
    device const uint* tri_indices,
    device const uint* tri_mats,
    device const GpuInstance* instances,
    thread float3& out_n
) {
    GpuInstance inst = instances[h.inst_id];
    uint v_off = as_type<uint>(inst.nrm_r0.w);
    uint t_off = as_type<uint>(inst.nrm_r1.w);
    bool is_static = (inst.meta.y & 16u) != 0u;
    uint i0 = v_off + tri_indices[(t_off + h.prim_id) * 3u + 0u];
    uint i1 = v_off + tri_indices[(t_off + h.prim_id) * 3u + 1u];
    uint i2 = v_off + tri_indices[(t_off + h.prim_id) * 3u + 2u];
    GpuVertex v0 = verts[i0], v1 = verts[i1], v2 = verts[i2];
    float wb = 1.0f - h.u - h.v;
    if ((inst.meta.y & 1u) != 0u) {
        float3 n_loc = decode_oct_u32(v0.attr.x) * wb + decode_oct_u32(v1.attr.x) * h.u + decode_oct_u32(v2.attr.x) * h.v;
        float3 nw = is_static ? n_loc : inst_xform_normal(inst, n_loc);
        float nl = length(nw);
        out_n = (nl > 1e-6f) ? (nw / nl) : float3(0.0f, 0.0f, 1.0f);
    } else {
        float3 de1 = v1.pos_u.xyz - v0.pos_u.xyz;
        float3 de2 = v2.pos_u.xyz - v0.pos_u.xyz;
        float3 e1 = is_static ? de1 : inst_xform_dir(inst, de1);
        float3 e2 = is_static ? de2 : inst_xform_dir(inst, de2);
        float3 gn = cross(e1, e2);
        float gl = length(gn);
        out_n = (gl > 1e-9f) ? (gn / gl) : float3(0.0f, 0.0f, 1.0f);
    }
    uint packed_oid = is_static ? instances[tri_mats[t_off + h.prim_id] >> 16u].meta.x : inst.meta.x;
    return packed_oid & 0x3FFFFFFFu;
}

struct GpuProbeCache {
    bool valid;
    uint obj_id;
    float3 pos;
    float3 gn;
    float3 beveled_n;
    float ray_convexity;
    float concavity;
    float joint_prox;
};

inline void apply_surface_detail_and_decals(
    thread Surface& sp,
    GpuMaterial m,
    float3 ray_d,
    uint bounce,
    float px_footprint,
    thread GpuProbeCache& probe_cache,
    instance_acceleration_structure accel,
    bool has_mask,
    device const GpuVertex* verts,
    device const uint* tri_indices,
    device const uint* tri_mats,
    device const GpuInstance* instances,
    device const GpuMaterial* mats,
    device const GpuTexDesc* tex_descs,
    device const uchar* tex_pixels,
    device const GpuDecal* decals,
    uint num_decals
) {
    float bevel_r = m.det0.x;
    int grain_kind = int(m.det0.y + 0.5f);
    float grain_scale = m.det0.z;
    float bump_amp = m.det0.w;
    float smudge_r = m.det1.x;
    float smudge_s = m.det1.y;
    float edge_wear = m.det1.z;
    float wear_r = m.det1.w;
    float3 wear_col = m.det2.xyz;
    float wear_rough = m.det2.w;
    float3 wear_bias = m.det3.xyz;
    int wear_sub = int(m.det3.w + 0.5f);
    float cavity_dirt = m.det4.x;
    float joint_grime = m.det4.y;
    float joint_r = m.det4.z;
    float dust_w = m.det4.w;
    float3 dust_col = m.det5.xyz;
    float scratches = m.det5.w;
    float scratch_depth = m.det6.x;

    bool is_metal_sub = (wear_sub == 1) || (wear_sub == 0 && m.base_color_metal.w >= 0.30f);
    float chip_mask = 0.0f;
    float foil_cover = 0.0f;
    float decal_cover = 0.0f;
    float concavity_val = 0.0f;
    float joint_prox = 0.0f;
    float dust_sheen = 0.0f;
    float3 gn = sp.geom_n;
    float3 sn = sp.n;

    // 1. Deterministic 8-direction Hardware-RT bevel, curvature & cross-part joint probe with per-pixel register cache (bounce 0)
    // Fixed 8 axes (zero sample-to-sample variance!) -> silky smooth bevels & razor-sharp Phase 2 paint-chipping damage!
    bool needs_probe = (bevel_r > 1e-6f) || (edge_wear > 1e-4f) || (cavity_dirt > 1e-4f) || (joint_grime > 1e-4f) || (dust_w > 1e-4f);
    if (bounce == 0u && needs_probe) {
        float r_wear = (edge_wear > 1e-4f || cavity_dirt > 1e-4f || dust_w > 1e-4f) ? max(wear_r, 0.0004f) : 0.0f;
        float r_macro = max(max(r_wear, joint_r * 0.5f), max(bevel_r, 0.0004f));
        float r_cache2 = (0.65f * r_macro) * (0.65f * r_macro);
        float3 d_pos = sp.pos - probe_cache.pos;
        bool cache_hit = probe_cache.valid
            && (probe_cache.obj_id == sp.obj_id)
            && (dot(gn, probe_cache.gn) > 0.96f)
            && (dot(d_pos, d_pos) <= r_cache2);

        float ray_convexity = 0.0f;
        if (cache_hit) {
            sn = probe_cache.beveled_n;
            ray_convexity = probe_cache.ray_convexity;
            concavity_val = probe_cache.concavity;
            joint_prox = probe_cache.joint_prox;
        } else {
            float3 t_p, b_p;
            make_onb(sn, t_p, b_p);
            float3 bev_n = sn * 2.0f;
            float conv_sum = 0.0f;
            float conv_max = 0.0f;
            float conc_sum = 0.0f;
            float conc_max = 0.0f;

            if (bevel_r > 1e-6f || r_wear > 1e-6f) {
                for (int k = 0; k < 8; ++k) {
                    float ang = float(k) * (PI * 0.25f);
                    float3 dir_t = normalize(t_p * cos(ang) + b_p * sin(ang));
                    bool flat_interior = false;

                    if (r_wear > 1e-6f) {
                        float eps_w = max(0.04f * r_wear, 2e-6f);
                        bool hit_wall = false;
                        HitInfo hw;
                        if (hw_closest(accel, has_mask, verts, tri_indices, tri_mats, instances, mats, tex_descs, tex_pixels, sp.pos + gn * eps_w, dir_t, eps_w * 0.5f, r_wear, hw, false, MASK_NO_HAIR_VISIBLE)) {
                            float3 nh;
                            uint hoid = resolve_hit_oid_and_normal(hw, verts, tri_indices, tri_mats, instances, nh);
                            if (hoid == sp.obj_id) {
                                if (dot(nh, dir_t) > 0.0f) nh = -nh;
                                float crease = clamp(1.0f - dot(nh, sn), 0.0f, 1.0f);
                                if (crease > 0.06f) {
                                    float cw = clamp(1.0f - hw.t / r_wear, 0.0f, 1.0f) * sqrt(crease);
                                    conc_sum += cw;
                                    conc_max = max(conc_max, cw);
                                    hit_wall = true;
                                }
                            }
                        }
                        if (!hit_wall) {
                            float3 o_down = sp.pos + dir_t * r_wear + gn * (0.80f * r_wear);
                            HitInfo hd;
                            if (hw_closest(accel, has_mask, verts, tri_indices, tri_mats, instances, mats, tex_descs, tex_pixels, o_down, -gn, eps_w * 0.5f, 1.75f * r_wear, hd, false, MASK_NO_HAIR_VISIBLE)) {
                                float3 nh;
                                uint hoid = resolve_hit_oid_and_normal(hd, verts, tri_indices, tri_mats, instances, nh);
                                if (hoid == sp.obj_id) {
                                    if (dot(nh, -gn) > 0.0f) nh = -nh;
                                    float div = dot(dir_t, nh - sn);
                                    if (div > 0.22f) {
                                        float cv = clamp((div - 0.14f) * 1.45f, 0.0f, 1.0f);
                                        conv_sum += cv;
                                        conv_max = max(conv_max, cv);
                                    } else if (div < -0.26f) {
                                        float cc = clamp((-div - 0.18f) * 1.40f, 0.0f, 1.0f);
                                        conc_sum += cc;
                                        conc_max = max(conc_max, cc);
                                    } else if (r_wear >= bevel_r && dot(nh, sn) > 0.985f && abs(hd.t - 0.80f * r_wear) < 0.12f * r_wear) {
                                        flat_interior = true;
                                    }
                                } else {
                                    conv_sum += 0.65f;
                                    conv_max = max(conv_max, 0.65f);
                                }
                            } else {
                                float3 o_back = sp.pos + dir_t * r_wear - gn * (0.50f * r_wear);
                                HitInfo hb;
                                if (hw_closest(accel, has_mask, verts, tri_indices, tri_mats, instances, mats, tex_descs, tex_pixels, o_back, -dir_t, eps_w * 0.5f, 1.15f * r_wear, hb, false, MASK_NO_HAIR_VISIBLE)) {
                                    float3 nh;
                                    uint hoid = resolve_hit_oid_and_normal(hb, verts, tri_indices, tri_mats, instances, nh);
                                    if (hoid == sp.obj_id) {
                                        float d_edge = clamp(r_wear - hb.t, 0.0f, r_wear);
                                        float cv = clamp(1.0f - d_edge / r_wear, 0.0f, 1.0f);
                                        conv_sum += cv;
                                        conv_max = max(conv_max, cv);
                                    }
                                }
                            }
                        }
                    }

                    if (bevel_r > 1e-6f && !flat_interior) {
                        float eps_b = max(0.05f * bevel_r, 2e-6f);
                        bool handled_conc = false;
                        HitInfo hc;
                        if (hw_closest(accel, has_mask, verts, tri_indices, tri_mats, instances, mats, tex_descs, tex_pixels, sp.pos + gn * eps_b, dir_t, eps_b * 0.5f, bevel_r, hc, false, MASK_NO_HAIR_VISIBLE)) {
                            float3 nh;
                            uint hoid = resolve_hit_oid_and_normal(hc, verts, tri_indices, tri_mats, instances, nh);
                            if (hoid == sp.obj_id) {
                                if (dot(nh, dir_t) > 0.0f) nh = -nh;
                                if (dot(nh, sn) < 0.985f) {
                                    float w = clamp(1.0f - hc.t / bevel_r, 0.0f, 1.0f);
                                    bev_n += nh * (w * w * 0.85f);
                                    handled_conc = true;
                                }
                            }
                        }
                        if (!handled_conc) {
                            bool cliff = true;
                            float3 o_bd = sp.pos + dir_t * bevel_r + gn * (0.65f * bevel_r);
                            HitInfo hbd;
                            if (hw_closest(accel, has_mask, verts, tri_indices, tri_mats, instances, mats, tex_descs, tex_pixels, o_bd, -gn, eps_b * 0.5f, 1.35f * bevel_r, hbd, false, MASK_NO_HAIR_VISIBLE)) {
                                float3 nh;
                                uint hoid = resolve_hit_oid_and_normal(hbd, verts, tri_indices, tri_mats, instances, nh);
                                if (hoid == sp.obj_id) {
                                    cliff = false;
                                    if (dot(nh, -gn) > 0.0f) nh = -nh;
                                    if (dot(nh, sn) < 0.86f) {
                                        bev_n += nh * 0.35f;
                                    }
                                }
                            }
                            if (cliff) {
                                float3 o_bb = sp.pos + dir_t * bevel_r - gn * (0.45f * bevel_r);
                                HitInfo hbb;
                                if (hw_closest(accel, has_mask, verts, tri_indices, tri_mats, instances, mats, tex_descs, tex_pixels, o_bb, -dir_t, eps_b * 0.5f, 1.15f * bevel_r, hbb, false, MASK_NO_HAIR_VISIBLE)) {
                                    float3 nh;
                                    uint hoid = resolve_hit_oid_and_normal(hbb, verts, tri_indices, tri_mats, instances, nh);
                                    if (hoid == sp.obj_id) {
                                        if (dot(nh, -dir_t) > 0.0f) nh = -nh;
                                        float d_edge = clamp(bevel_r - hbb.t, 0.0f, bevel_r);
                                        float w = clamp(1.0f - d_edge / bevel_r, 0.0f, 1.0f);
                                        bev_n += nh * (w * w * 0.95f);
                                    }
                                }
                            }
                        }
                    }
                }
                if (bevel_r > 1e-6f) {
                    float bnl = length(bev_n);
                    if (bnl > 1e-5f) {
                        float3 cand = bev_n / bnl;
                        if (dot(cand, gn) > 0.03f) sn = cand;
                    }
                }
            }
            // Straight ridges stay at ~0.48-0.55 so multi-scale breakup cuts irregular jagged islands (matching Phase 2!),
            // while 3D corners reach ~0.80-1.0 via conv_sum / 2.3 for richer localized corner chipping.
            ray_convexity = clamp(max(conv_max * 0.58f, conv_sum / 2.3f), 0.0f, 1.0f);
            concavity_val = clamp(max(conc_max * 0.72f, conc_sum / 2.4f), 0.0f, 1.0f);

            if ((joint_grime > 1e-4f || edge_wear > 1e-4f) && joint_r > 1e-5f) {
                float j_max = 0.0f;
                float3 o_j = sp.pos + gn * min(joint_r * 0.16f, 0.0003f);
                for (int k = 0; k < 8; ++k) {
                    float ang = float(k) * (PI * 0.25f) + 0.1963495f;
                    float3 tang = t_p * cos(ang) + b_p * sin(ang);
                    float3 dj = normalize(tang * 0.90f + gn * 0.435f);
                    HitInfo jh;
                    if (hw_closest(accel, has_mask, verts, tri_indices, tri_mats, instances, mats, tex_descs, tex_pixels, o_j, dj, 1e-5f, joint_r, jh, false, MASK_NO_HAIR_VISIBLE)) {
                        float3 hn;
                        uint hoid = resolve_hit_oid_and_normal(jh, verts, tri_indices, tri_mats, instances, hn);
                        if (hoid != sp.obj_id) {
                            float w = max(1.0f - jh.t / joint_r, 0.0f);
                            j_max = max(j_max, w * w);
                        }
                    }
                }
                joint_prox = j_max;
            }

            probe_cache.valid = true;
            probe_cache.obj_id = sp.obj_id;
            probe_cache.pos = sp.pos;
            probe_cache.gn = gn;
            probe_cache.beveled_n = sn;
            probe_cache.ray_convexity = ray_convexity;
            probe_cache.concavity = concavity_val;
            probe_cache.joint_prox = joint_prox;
        }

        // Phase 2 Irregular Jagged Bare-Aluminum Edge Damage (Non-Uniform Organic Chips + Untouched Dark Spans)
        if (edge_wear > 1e-4f && ray_convexity > 0.14f) {
            float exposure = clamp(1.0f - 2.4f * concavity_val, 0.0f, 1.0f)
                           * clamp(1.0f - 2.0f * joint_prox, 0.0f, 1.0f);
            if (exposure > 0.03f) {
                float macro_conv = ray_convexity * exposure;
                if (macro_conv > 0.12f) {
                    float blen = length(wear_bias);
                    float dir_w = 1.0f;
                    if (blen > 1e-4f) {
                        float align = clamp(dot(sn, wear_bias / blen) * 0.5f + 0.5f, 0.0f, 1.0f);
                        float str = clamp(blen, 0.0f, 1.0f);
                        dir_w = (1.0f - 0.36f * str) + (0.52f * str) * pow(align, 1.25f);
                    }
                    // 3-octave jagged paint-chip breakup: 26 mm untouched/worn pockets + 6 mm nicks + 0.5 mm jagged flake edges
                    float n_pocket = fbm3_s(sp.pos * 38.0f, 2, 0x1F83D9ABu);
                    float n_nick = fbm3_s(sp.pos * 170.0f, 3, 0x3C6EF372u);
                    float n_jagged = fbm3_s(sp.pos * 1850.0f, 2, 0xBB67AE85u);
                    float breakup = n_pocket * 0.32f + n_nick * 0.42f + n_jagged * 0.26f;
                    float score = macro_conv * dir_w * (0.48f + 0.56f * edge_wear) + (breakup - 0.54f) * 0.92f;
                    if (is_metal_sub) {
                        if (score > 0.50f) {
                            float t = clamp((score - 0.50f) / 0.038f, 0.0f, 1.0f);
                            chip_mask = t * t * (3.0f - 2.0f * t);
                            float rim = 4.0f * chip_mask * (1.0f - chip_mask);
                            float3 alloy = wear_col;
                            if (max(max(alloy.x, alloy.y), alloy.z) < 0.60f) alloy = max(alloy, float3(0.65f));
                            sp.base_color = mix(sp.base_color * (1.0f - 0.28f * rim), alloy, chip_mask);
                            if (chip_mask > 0.08f) sp.metalness = (chip_mask >= 0.5f) ? 0.98f : 0.95f;
                            sp.roughness += (wear_rough - sp.roughness) * chip_mask;
                            sp.micro_ao *= 1.0f - 0.18f * rim;
                        }
                    } else if (score > 0.50f) {
                        float t = clamp((score - 0.50f) / 0.14f, 0.0f, 1.0f);
                        float sc = t * t * (3.0f - 2.0f * t) * 0.55f;
                        float3 chalk = clamp(sp.base_color + float3(0.032f), 0.0f, 0.30f);
                        sp.base_color = mix(sp.base_color, chalk, sc);
                        sp.metalness = 0.0f;
                        sp.roughness = min(sp.roughness + 0.11f * sc, 0.90f);
                    }
                }
            }
        }

        if (cavity_dirt > 1e-4f && concavity_val > 0.04f) {
            float cav = clamp(concavity_val * cavity_dirt, 0.0f, 0.85f);
            sp.baked_ao *= 1.0f - 0.45f * cav;
            sp.micro_ao *= 1.0f - 0.20f * cav;
            sp.base_color *= 1.0f - 0.28f * cav;
            sp.roughness = min(sp.roughness + 0.22f * cav, 0.95f);
        }

        if (joint_grime > 1e-4f && joint_prox > 0.03f) {
            float n_g = 0.72f + 0.28f * fbm3_s(sp.pos * 880.0f, 2, 0x510E527Fu);
            float grime = clamp(joint_prox * joint_grime * n_g, 0.0f, 0.88f);
            sp.base_color = mix(sp.base_color, float3(0.010f, 0.009f, 0.009f), 0.58f * grime);
            sp.metalness *= 1.0f - 0.72f * grime;
            sp.roughness += (0.66f - sp.roughness) * (0.60f * grime);
            sp.baked_ao *= 1.0f - 0.52f * grime;
            sp.micro_ao *= 1.0f - 0.34f * grime;
        }
    }

    // 2. OBB Multi-Channel Decal Compositor (Silkscreen & FoilSticker with curled-lip relief, peel & scuff)
    if (bounce <= 1u && num_decals > 0u) {
        for (uint di = 0u; di < num_decals; ++di) {
            GpuDecal dc = decals[di];
            int bind_oid = int(floor(dc.params1.w + 0.5f));
            if (bind_oid >= 0 && uint(bind_oid) != sp.obj_id) continue;
            int tex_id = int(floor(dc.params1.z + 0.5f));
            if (tex_id < 0) continue;

            float3 an = dc.normal_op.xyz;
            float facing = dot(gn, an);
            if (facing <= 0.15f) continue;
            float face_fade = clamp((facing - 0.15f) * 4.0f, 0.0f, 1.0f);

            float3 rel = sp.pos - dc.origin_sx.xyz;
            float dz = abs(dot(rel, an));
            float half_d = dc.up_halfd.w;
            if (dz > half_d) continue;
            float z_fade = clamp((half_d - dz) / max(half_d * 0.18f, 1e-5f), 0.0f, 1.0f);

            float sx = max(dc.origin_sx.w, 1e-5f);
            float sy = max(dc.right_sy.w, 1e-5f);
            float3 ar = dc.right_sy.xyz;
            float3 au = dc.up_halfd.xyz;
            float u = 0.5f + dot(rel, ar) / sx;
            float v = 0.5f - dot(rel, au) / sy;
            float op = dc.normal_op.w;
            float thick = dc.params0.x;
            float crinkle = dc.params0.y;
            float peel = dc.params0.z;
            float scuff = dc.params0.w;
            float d_rough = dc.params1.x;
            bool is_foil = (dc.params1.y > 0.5f);

            if (!is_foil) {
                if (u < 0.0f || u > 1.0f || v < 0.0f || v > 1.0f) continue;
                float4 samp = sample_tex_clamped_alpha(tex_id, float2(u, v), tex_descs, tex_pixels);
                float a = samp.w * op * face_fade * z_fade * (1.0f - 0.85f * chip_mask);
                if (scuff > 1e-3f && a > 1e-4f) {
                    float ns = fbm3_s(sp.pos * 460.0f, 3, 0x5BE0CD19u);
                    float rub = clamp((ns - (0.76f - 0.22f * scuff)) * 4.5f, 0.0f, 0.88f);
                    a *= 1.0f - rub;
                }
                if (a > 1e-4f) {
                    decal_cover = max(decal_cover, a);
                    sp.base_color = mix(sp.base_color, samp.xyz, a);
                    sp.metalness *= 1.0f - 0.92f * a;
                    sp.roughness += (d_rough - sp.roughness) * (0.85f * a);
                }
            } else {
                float pad_u = min(0.00045f / sx, 0.12f);
                float pad_v = min(0.00045f / sy, 0.12f);
                if (u < -pad_u || u > 1.0f + pad_u || v < -pad_v || v > 1.0f + pad_v) continue;
                float4 samp = sample_tex_clamped_alpha(tex_id, float2(u, v), tex_descs, tex_pixels);
                if (bounce == 0u) {
                    float du_ao = min(0.00036f / sx, 0.10f);
                    float dv_ao = min(0.00036f / sy, 0.10f);
                    float a_ring = 0.25f * (
                        sample_alpha_clamped(tex_id, float2(u + du_ao, v), tex_descs, tex_pixels)
                      + sample_alpha_clamped(tex_id, float2(u - du_ao, v), tex_descs, tex_pixels)
                      + sample_alpha_clamped(tex_id, float2(u, v + dv_ao), tex_descs, tex_pixels)
                      + sample_alpha_clamped(tex_id, float2(u, v - dv_ao), tex_descs, tex_pixels)
                    );
                    if (samp.w < 0.55f && a_ring > 0.04f) {
                        float undercut = clamp((1.0f - samp.w) * a_ring * 2.1f * face_fade * z_fade, 0.0f, 0.78f);
                        sp.baked_ao *= 1.0f - 0.55f * undercut;
                        sp.micro_ao *= 1.0f - 0.46f * undercut;
                        sp.base_color *= 1.0f - 0.25f * undercut;
                    }
                }
                float a = samp.w * op * face_fade * z_fade;
                if (a > 1e-4f) {
                    float du_l = min(0.00024f / sx, 0.08f);
                    float dv_l = min(0.00024f / sy, 0.08f);
                    float da_dx = (sample_alpha_clamped(tex_id, float2(u + du_l, v), tex_descs, tex_pixels)
                                 - sample_alpha_clamped(tex_id, float2(u - du_l, v), tex_descs, tex_pixels)) / max(2.0f * du_l * sx, 1e-5f);
                    float da_dy = -(sample_alpha_clamped(tex_id, float2(u, v + dv_l), tex_descs, tex_pixels)
                                  - sample_alpha_clamped(tex_id, float2(u, v - dv_l), tex_descs, tex_pixels)) / max(2.0f * dv_l * sy, 1e-5f);
                    float3 grad_in = ar * da_dx + au * da_dy;

                    float peel_mask = 0.0f;
                    float corner_scuff = 0.0f;
                    if (peel > 1e-3f || scuff > 1e-3f) {
                        float r_p = 0.00042f + 0.00055f * max(peel, scuff);
                        float du_p = min(r_p / sx, 0.18f);
                        float dv_p = min(r_p / sy, 0.18f);
                        float a_er = sample_alpha_clamped(tex_id, float2(u + du_p, v), tex_descs, tex_pixels);
                        a_er = min(a_er, sample_alpha_clamped(tex_id, float2(u - du_p, v), tex_descs, tex_pixels));
                        a_er = min(a_er, sample_alpha_clamped(tex_id, float2(u, v + dv_p), tex_descs, tex_pixels));
                        a_er = min(a_er, sample_alpha_clamped(tex_id, float2(u, v - dv_p), tex_descs, tex_pixels));
                        a_er = min(a_er, sample_alpha_clamped(tex_id, float2(u + 0.72f * du_p, v + 0.72f * dv_p), tex_descs, tex_pixels));
                        a_er = min(a_er, sample_alpha_clamped(tex_id, float2(u - 0.72f * du_p, v + 0.72f * dv_p), tex_descs, tex_pixels));
                        a_er = min(a_er, sample_alpha_clamped(tex_id, float2(u + 0.72f * du_p, v - 0.72f * dv_p), tex_descs, tex_pixels));
                        a_er = min(a_er, sample_alpha_clamped(tex_id, float2(u - 0.72f * du_p, v - 0.72f * dv_p), tex_descs, tex_pixels));
                        float rim_band = clamp(samp.w - a_er, 0.0f, 1.0f);
                        float uxc = clamp(abs(2.0f * u - 1.0f), 0.0f, 1.0f);
                        float vyc = clamp(abs(2.0f * v - 1.0f), 0.0f, 1.0f);
                        float corner_w = clamp(uxc * uxc * vyc * vyc, 0.0f, 1.0f);
                        float edge_zone = clamp(rim_band + 0.75f * corner_w, 0.0f, 1.0f);
                        if (edge_zone > 0.04f) {
                            float n_p = 0.68f * fbm3_s(sp.pos * 260.0f, 3, 0xA54FF53Au) + 0.32f * fbm3_s(sp.pos * 1450.0f, 2, 0x3C6EF372u);
                            if (peel > 1e-3f && rim_band > 0.04f) {
                                float ps = rim_band * (0.48f + 0.75f * peel) + (n_p - 0.54f) * 0.72f;
                                if (ps > 0.38f) {
                                    float pt = clamp((ps - 0.38f) / 0.06f, 0.0f, 1.0f);
                                    peel_mask = pt * pt * (3.0f - 2.0f * pt);
                                }
                            }
                            if (scuff > 1e-3f) {
                                float n_s = 0.60f * fbm3_s(sp.pos * 340.0f, 3, 0x5BE0CD19u) + 0.40f * fbm3_s(sp.pos * 1850.0f, 2, 0x1F83D9ABu);
                                float ss = edge_zone * (0.44f + 0.72f * scuff) + (n_s - 0.56f) * 0.70f;
                                if (ss > 0.42f) {
                                    float st = clamp((ss - 0.42f) / 0.08f, 0.0f, 1.0f);
                                    corner_scuff = st * st * (3.0f - 2.0f * st);
                                }
                            }
                        }
                    }
                    if (corner_scuff > 0.10f) {
                        float bite = clamp((corner_scuff - 0.32f) * 1.45f, 0.0f, 0.92f);
                        a *= 1.0f - bite;
                    }
                    if (a <= 1e-4f) continue;

                    foil_cover = max(foil_cover, a);
                    decal_cover = max(decal_cover, a);
                    float3 col = samp.xyz;
                    if (peel_mask > 1e-3f) {
                        col = mix(col, float3(0.70f, 0.72f, 0.75f), peel_mask * 0.78f);
                    }
                    if (corner_scuff > 1e-3f) {
                        col = mix(col, float3(0.72f, 0.74f, 0.77f), corner_scuff * 0.58f);
                    }
                    // Directional diagonal surface abrasion across foil laminate (Ref 2 CAUTION sticker wear)
                    float face_scuff = 0.0f;
                    if (scuff > 1e-3f) {
                        float3 diag_p = float3(
                            (sp.pos.x * 0.76f + sp.pos.y * 0.65f) * 820.0f,
                            (-sp.pos.x * 0.65f + sp.pos.y * 0.76f) * 145.0f,
                            sp.pos.z * 260.0f
                        );
                        float n_ab = fbm3_s(diag_p, 2, 0xA5A55A5Au);
                        float n_patch = fbm3_s(sp.pos * 135.0f, 2, 0x3C6EF372u);
                        face_scuff = clamp((n_ab - 0.56f) * 3.8f, 0.0f, 1.0f) * clamp((n_patch - 0.36f) * 2.4f, 0.0f, 1.0f) * scuff;
                        if (face_scuff > 1e-3f) {
                            col = mix(col, float3(0.74f, 0.76f, 0.79f), face_scuff * 0.52f);
                        }
                    }
                    sp.base_color = mix(sp.base_color, col, a);
                    float f_metal = mix(0.22f, 0.90f, max(peel_mask, max(corner_scuff * 0.72f, face_scuff * 0.80f)));
                    sp.metalness += (f_metal - sp.metalness) * a;
                    float f_rough = mix(d_rough, 0.14f, peel_mask * 0.65f);
                    f_rough = min(f_rough + corner_scuff * 0.15f + face_scuff * 0.12f, 0.55f);
                    sp.roughness += (f_rough - sp.roughness) * a;
                    float coat_w_d = mix(0.92f, 0.22f, max(peel_mask * 0.7f, max(corner_scuff * 0.6f, face_scuff * 0.5f)));
                    sp.coat_w = max(sp.coat_w, coat_w_d * a);
                    sp.coat_r = mix(sp.coat_r, 0.068f, a);
                    sp.coat_darkening = mix(sp.coat_darkening, 0.85f, a);

                    float lip_scale = max(thick, 0.00008f) * (1.25f + 2.4f * peel_mask);
                    float3 g_tot = -grad_in * (lip_scale * a);
                    if (crinkle > 1e-4f) {
                        float4 cg = eval_procedural_grain_gpu(3, sp.pos, 320.0f, crinkle * 0.000085f);
                        g_tot += cg.yzw * a;
                    }
                    float3 g_tan = g_tot - sn * dot(g_tot, sn);
                    float gm = length(g_tan);
                    if (gm > 0.55f) g_tan *= 0.55f / gm;
                    sn = normalize(sn - g_tan);
                }
            }
        }
    }

    // 3. Physically based Nyquist-filtered C2 micro-relief grain + analytical Toksvig/LEAN roughness
    if (bounce == 0u && grain_kind != 0 && abs(bump_amp) > 1e-8f) {
        float damp = clamp((1.0f - 0.82f * chip_mask) * (1.0f - 0.88f * foil_cover) * (1.0f - 0.22f * decal_cover), 0.08f, 1.0f);
        float ndv_g = max(abs(dot(gn, -ray_d)), 0.14f);
        float eff_px = px_footprint / sqrt(ndv_g);
        float unres_var = 0.0f;
        float4 gr = eval_pbr_micro_grain_gpu(grain_kind, sp.pos, grain_scale, bump_amp * damp, eff_px, unres_var);
        float3 gt = gr.yzw - sn * dot(gr.yzw, sn);
        float gm = length(gt);
        // Smooth rational slope compression (~12 deg soft ceiling): crisp tactile finish, zero dark bump craters
        float gm_soft = gm / (1.0f + gm * 4.8f);
        if (gm > 1e-6f) gt *= (gm_soft / gm);
        sn = normalize(sn - gt);
        float tok = clamp(gm_soft * gm_soft * 0.24f + unres_var, 0.0f, 0.14f);
        sp.roughness = clamp(sqrt(sp.roughness * sp.roughness + tok), 0.02f, 1.0f);
    }

    // 4. Two-scale mottled handling oils & matte grime smudges (coupled roughness + subtle tonal oil darkening)
    if (smudge_r > 1e-4f) {
        float sc_sm = max(smudge_s, 1.0f);
        float n_broad = fbm3_s(sp.pos * sc_sm, 3, 0x9E3779B9u);
        float n_oil = fbm3_s(sp.pos * (sc_sm * 2.35f) + float3(7.1f, -4.3f, 2.9f), 2, 0x243F6A88u);
        float mottle = (n_broad * 0.65f + n_oil * 0.35f - 0.5f) * 2.0f;
        float w_sm = (1.0f - 0.78f * foil_cover) * (1.0f - 0.75f * chip_mask);
        // Smooth finger-oil patches (mottle < 0) slightly darken & polish; dry rubbed patches (mottle > 0) lift roughness
        float delta_r = mottle * smudge_r * 1.25f * w_sm;
        sp.roughness = clamp(sp.roughness + delta_r, 0.02f, 1.0f);
        float oil_dark = clamp(-mottle, 0.0f, 1.0f) * min(smudge_r * 1.4f, 0.24f) * w_sm;
        float dry_lift = clamp(mottle, 0.0f, 1.0f) * min(smudge_r * 0.35f, 0.06f) * w_sm;
        sp.base_color = sp.base_color * (1.0f - oil_dark) + float3(0.0045f, 0.0044f, 0.0042f) * dry_lift;
    }

    // 5. Merillou 3-layer crisp handling micro-scratches across housing AND foil decals (uses clean macro normal `gn`)
    if (bounce == 0u && scratches > 1e-4f) {
        float4 sc = eval_micro_scratches_gpu(sp.pos, gn, scratches, scratch_depth);
        if (sc.x > 1e-3f) {
            float3 gt = sc.yzw - sn * dot(sc.yzw, sn);
            float gm = length(gt);
            if (gm > 0.55f) gt *= 0.55f / gm;
            if (foil_cover > 0.35f) {
                // Scratches cutting through printed foil sticker ink expose bright metallic aluminum backing
                float sc_f = sc.x * foil_cover * 0.85f;
                sn = normalize(sn - gt * 0.55f);
                sp.base_color = mix(sp.base_color, float3(0.76f, 0.78f, 0.81f), 0.68f * sc_f);
                sp.metalness = max(sp.metalness, 0.92f * sc_f);
                sp.roughness = mix(sp.roughness, 0.16f, 0.65f * sc_f);
            } else {
                float sc_eff = sc.x * (1.0f - 0.85f * foil_cover);
                sn = normalize(sn - gt * (1.0f - 0.85f * foil_cover));
                if (is_metal_sub) {
                    float3 sc_col = max(wear_col, float3(0.58f)) * 0.52f;
                    sp.base_color = mix(sp.base_color, sc_col, 0.38f * sc_eff);
                    sp.metalness = max(sp.metalness, 0.88f * sc_eff);
                    sp.roughness = mix(sp.roughness, max(wear_rough, 0.15f), 0.75f * sc_eff);
                } else {
                    sp.base_color = mix(sp.base_color, clamp(sp.base_color + float3(0.022f), 0.0f, 0.30f), 0.34f * sc_eff);
                    sp.roughness = min(sp.roughness + 0.09f * sc_eff, 0.92f);
                }
            }
        }
    }

    // 6. Hsu-Wong sheltered-only upward-facing dust (accumulates in crevices/joints, zero washout on open flats)
    if (dust_w > 1e-4f && foil_cover < 0.85f) {
        float up = clamp((sn.z - 0.30f) / 0.70f, 0.0f, 1.0f);
        float shelter = clamp((1.0f - sp.baked_ao) * 0.80f + 1.25f * concavity_val + 0.90f * joint_prox, 0.0f, 1.15f);
        float n_d = fbm3_s(sp.pos * 180.0f, 2, 0x7F4A7C15u);
        float dm = clamp(up * shelter * dust_w * (0.35f + 0.85f * n_d * n_d) * (1.0f - 0.85f * foil_cover) * (1.0f - 0.80f * chip_mask), 0.0f, 0.62f);
        if (dm > 0.02f) {
            sp.base_color = mix(sp.base_color, dust_col, 0.62f * dm);
            sp.metalness *= 1.0f - 0.82f * dm;
            sp.roughness += (0.88f - sp.roughness) * (0.72f * dm);
            dust_sheen = dm;
        }
    }
    if (dust_sheen > 0.02f) {
        sp.fuzz_w = max(sp.fuzz_w, 0.35f * dust_sheen);
        sp.fuzz_col = mix(sp.fuzz_col, dust_col * 1.4f, dust_sheen);
        sp.fuzz_r = max(sp.fuzz_r, 0.65f);
    }

    // Finalize shading normal, view-clamp & anisotropic roughness frame
    float3 wo = normalize(-ray_d);
    float ndv = dot(sn, wo);
    if (ndv < 0.02f) {
        sn = normalize(sn + wo * (0.04f - ndv));
    }
    sp.n = sn;
    float3 t_o = sp.tangent - sp.n * dot(sp.tangent, sp.n);
    float tl_o = length(t_o);
    if (tl_o > 1e-4f) {
        sp.tangent = t_o / tl_o;
        sp.bitangent = normalize(cross(sp.n, sp.tangent));
    } else {
        make_onb(sp.n, sp.tangent, sp.bitangent);
    }
    float aniso = clamp(m.det6.y, -0.98f, 0.98f);
    float a_base = max(sp.roughness * sp.roughness, 0.004f);
    if (abs(aniso) > 1e-3f) {
        float asp = sqrt(max(1.0f - 0.9f * abs(aniso), 0.05f));
        sp.alpha_x = (aniso >= 0.0f) ? max(a_base / asp, 0.002f) : max(a_base * asp, 0.002f);
        sp.alpha_y = (aniso >= 0.0f) ? max(a_base * asp, 0.002f) : max(a_base / asp, 0.002f);
    } else {
        sp.alpha_x = a_base;
        sp.alpha_y = a_base;
    }
}

inline float fresnel_schlick_s(float cos_t, float f0) {
    float om = clamp(1.0f - cos_t, 0.0f, 1.0f);
    float om2 = om * om;
    return f0 + (1.0f - f0) * (om2 * om2 * om);
}

inline float fresnel_dielectric_gpu(float cos_i, float eta_i, float eta_t) {
    float ci = clamp(cos_i, -1.0f, 1.0f);
    float ei = (ci < 0.0f) ? eta_t : eta_i;
    float et = (ci < 0.0f) ? eta_i : eta_t;
    ci = abs(ci);
    float sin_i2 = max(1.0f - ci * ci, 0.0f);
    float e = ei / et;
    float sin_t2 = e * e * sin_i2;
    if (sin_t2 >= 1.0f) return 1.0f;
    float ct = sqrt(max(1.0f - sin_t2, 0.0f));
    float r_parl = (et * ci - ei * ct) / max(et * ci + ei * ct, 1e-6f);
    float r_perp = (ei * ci - et * ct) / max(ei * ci + et * ct, 1e-6f);
    return 0.5f * (r_parl * r_parl + r_perp * r_perp);
}

inline float ggx_d_iso(float3 n, float3 h, float a) {
    float ndh = max(dot(n, h), 0.0f);
    float3 c = cross(n, h);
    float sin2 = dot(c, c);
    float a2 = a * a;
    float d = sin2 + ndh * ndh * a2;
    return a2 / max(PI * d * d, 1e-18f);
}

inline float ggx_lambda_iso(float cos_t, float a) {
    float c = max(abs(cos_t), 1e-6f);
    float tan2 = max(1.0f - c * c, 0.0f) / (c * c);
    return 0.5f * (sqrt(1.0f + a * a * tan2) - 1.0f);
}

inline float ggx_g1_iso(float cos_t, float a) {
    return 1.0f / (1.0f + ggx_lambda_iso(cos_t, a));
}

inline float ggx_g2_iso(float cos_o, float cos_i, float a) {
    return 1.0f / (1.0f + ggx_lambda_iso(cos_o, a) + ggx_lambda_iso(cos_i, a));
}

inline float ggx_d_aniso(Surface sp, float3 h) {
    float ndh = dot(sp.n, h);
    if (ndh <= 0.0f) return 0.0f;
    if (abs(sp.alpha_x - sp.alpha_y) <= 1e-4f) {
        return ggx_d_iso(sp.n, h, sp.alpha_x);
    }
    float hx = dot(h, sp.tangent) / max(sp.alpha_x, 0.002f);
    float hy = dot(h, sp.bitangent) / max(sp.alpha_y, 0.002f);
    float d = hx * hx + hy * hy + ndh * ndh;
    return 1.0f / max(PI * sp.alpha_x * sp.alpha_y * d * d, 1e-18f);
}

inline float ggx_lambda_aniso(Surface sp, float3 v) {
    float ndv = abs(dot(sp.n, v));
    if (ndv <= 1e-6f) return 0.0f;
    if (abs(sp.alpha_x - sp.alpha_y) <= 1e-4f) {
        return ggx_lambda_iso(ndv, sp.alpha_x);
    }
    float vx = dot(v, sp.tangent) * sp.alpha_x;
    float vy = dot(v, sp.bitangent) * sp.alpha_y;
    return 0.5f * (sqrt(1.0f + (vx * vx + vy * vy) / (ndv * ndv)) - 1.0f);
}

inline float ggx_vis_aniso(Surface sp, float3 wo, float3 wi, float ndv, float ndl) {
    if (abs(sp.alpha_x - sp.alpha_y) <= 1e-4f) {
        float a2 = sp.alpha_x * sp.alpha_x;
        float gv = ndl * sqrt(ndv * ndv * (1.0f - a2) + a2);
        float gl = ndv * sqrt(ndl * ndl * (1.0f - a2) + a2);
        return 0.5f / max(gv + gl, 1e-5f);
    }
    float g2 = 1.0f / (1.0f + ggx_lambda_aniso(sp, wo) + ggx_lambda_aniso(sp, wi));
    return g2 / max(4.0f * ndv * ndl, 1e-5f);
}

inline float gpu_trans_pick_prob(Surface sp, float ndv) {
    if (sp.trans_w <= 1e-4f || sp.metalness >= 0.9999f) return 0.0f;
    bool thin_walled = (sp.material_flags & 4u) != 0u;
    float eta_i = (sp.front || thin_walled) ? 1.0f : max(sp.ior, 1.01f);
    float eta_t = (sp.front || thin_walled) ? max(sp.ior, 1.01f) : 1.0f;
    float fr = fresnel_dielectric_gpu(ndv, eta_i, eta_t);
    return clamp((1.0f - sp.metalness) * (1.0f - fr) * sp.trans_w, 0.0f, 0.98f);
}

inline bool eval_rough_transmission_gpu(Surface sp, float3 wo, float3 wi,
                                        thread float3& out_f, thread float& out_pdf) {
    out_f = float3(0.0f);
    out_pdf = 0.0f;
    if (sp.trans_w <= 1e-4f || sp.metalness >= 0.9999f || sp.roughness < 0.04f) return false;
    float ndv = dot(sp.n, wo);
    float ndl = dot(sp.n, wi);
    if (ndv <= 1e-5f || ndl >= -1e-5f) return false;
    float p_trans = gpu_trans_pick_prob(sp, ndv);
    if (p_trans <= 1e-4f) return false;
    float coat_atten = (sp.coat_w > 1e-3f) ? (1.0f - sp.coat_w * fresnel_dielectric_gpu(ndv, 1.0f, 1.5f)) : 1.0f;
    float3 tint = (sp.transmission_depth > 0.0f) ? float3(1.0f) : sp.trans_col;
    float3 scale = tint * (coat_atten * (1.0f - sp.metalness) * sp.trans_w);
    float a = sp.roughness * sp.roughness;
    float abs_ndl = -ndl;
    bool thin_walled = (sp.material_flags & 4u) != 0u;
    if (thin_walled) {
        float3 wi_up = wi - sp.n * (2.0f * ndl);
        float3 h_raw = wo + wi_up;
        float h_len = length(h_raw);
        if (h_len <= 1e-7f) return false;
        float3 h = h_raw / h_len;
        float ndh = dot(sp.n, h);
        float cos_oh = dot(wo, h);
        if (ndh <= 0.0f || cos_oh <= 1e-6f) return false;
        float D = ggx_d_iso(sp.n, h, a);
        float fr = fresnel_dielectric_gpu(cos_oh, 1.0f, max(sp.ior, 1.01f));
        out_f = scale * ((1.0f - fr) * D * ggx_g2_iso(ndv, abs_ndl, a) / max(4.0f * ndv * abs_ndl, 1e-7f));
        out_pdf = p_trans * ggx_g1_iso(ndv, a) * D / max(4.0f * ndv, 1e-7f);
        return true;
    }
    float eta_i = sp.front ? 1.0f : max(sp.ior, 1.01f);
    float eta_t = sp.front ? max(sp.ior, 1.01f) : 1.0f;
    float eta = eta_i / eta_t;
    float3 h_raw = -(wo * eta_i + wi * eta_t);
    float h_len = length(h_raw);
    if (h_len <= 1e-7f) return false;
    float3 h = h_raw / h_len;
    if (dot(sp.n, h) < 0.0f) h = -h;
    float cos_oh = dot(wo, h);
    float cos_ih = dot(wi, h);
    if (cos_oh <= 1e-6f || cos_ih >= -1e-6f) return false;
    float denom = eta * cos_oh + cos_ih;
    if (abs(denom) < 1e-6f) return false;
    float D = ggx_d_iso(sp.n, h, a);
    float jacobian = -cos_ih / (denom * denom);
    float fr = fresnel_dielectric_gpu(cos_oh, eta_i, eta_t);
    out_f = scale * ((1.0f - fr) * D * ggx_g2_iso(ndv, abs_ndl, a) * cos_oh * jacobian / max(ndv * abs_ndl, 1e-7f));
    out_pdf = p_trans * ggx_g1_iso(ndv, a) * D * cos_oh * jacobian / max(ndv, 1e-7f);
    return true;
}

/// Portsmouth, Kutz & Hill (JCGT 2025) Energy-Preserving Oren-Nayar (EON) rough diffuse BRDF.
inline float3 eval_eon_diffuse_gpu(float3 albedo, float roughness, float3 n, float3 wi, float3 wo) {
    float r = clamp(roughness, 0.0f, 1.0f);
    if (r < 1e-4f) return albedo * INV_PI;
    float mu_i = clamp(dot(n, wi), 1e-5f, 1.0f);
    float mu_o = clamp(dot(n, wo), 1e-5f, 1.0f);
    const float C1 = 0.5f - 2.0f / (3.0f * PI);
    const float C2 = 2.0f / 3.0f - 28.0f / (15.0f * PI);
    float af = 1.0f / (1.0f + C1 * r);
    float bf = r * af;
    float s = dot(wi, wo) - mu_i * mu_o;
    float t = (s > 0.0f) ? (1.0f / max(mu_i, mu_o)) : 1.0f;
    float f_ss = INV_PI * af * (1.0f + r * s * t);

    float xi = clamp(1.0f - mu_i, 0.0f, 1.0f);
    float xo = clamp(1.0f - mu_o, 0.0f, 1.0f);
    float gi = xi * (0.0571085289f + xi * (0.491881867f + xi * (-0.332181442f + xi * 0.0714429953f)));
    float go = xo * (0.0571085289f + xo * (0.491881867f + xo * (-0.332181442f + xo * 0.0714429953f)));
    float e_i = af + bf * gi;
    float e_o = af + bf * go;
    float e_avg = af + C2 * bf;

    float ms_num = max(1.0f - e_i, 0.0f) * max(1.0f - e_o, 0.0f);
    float ms_den = max(1.0f - e_avg, 1e-5f);
    float ms_factor = e_avg * INV_PI * (ms_num / ms_den);
    float3 denom = max(float3(1.0f) - albedo * (1.0f - e_avg), float3(1e-4f));
    return albedo * f_ss + (albedo * albedo / denom) * ms_factor;
}

inline void eval_bsdf_pbr_split(Surface sp, float3 wo, float3 wi, thread float3& out_diff, thread float3& out_spec) {
    float ndl = dot(sp.n, wi);
    float ndv = max(dot(sp.n, wo), 0.01f);
    if (ndl < -1e-5f) {
        out_diff = float3(0.0f);
        out_spec = float3(0.0f);
        float tpdf = 0.0f;
        eval_rough_transmission_gpu(sp, wo, wi, out_spec, tpdf);
        if (sp.diff_trans_w > 1e-4f && sp.metalness < 0.9999f) {
            float opaque_w = max(1.0f - sp.trans_w, 0.0f);
            if (opaque_w > 1e-4f) {
                float f0_d = pow((sp.ior - 1.0f) / (sp.ior + 1.0f), 2.0f);
                float2 e_o = kc_sample_ess(ndv, sp.roughness);
                float2 e_i = kc_sample_ess(-ndl, sp.roughness);
                float2 e_a = kc_sample_eavg(sp.roughness);
                float f_avg_d = clamp(f0_d * (20.0f / 21.0f) + (1.0f / 21.0f), 0.0f, 1.0f);
                float f_ms_d = (f_avg_d * f_avg_d * e_a.x) / max(1.0f - f_avg_d * (1.0f - e_a.x), 1e-4f);
                float e_so = clamp(sp.spec_w * (f0_d * e_o.x + (1.0f - f0_d) * e_o.y + (1.0f - e_o.x) * f_ms_d), 0.0f, 0.995f);
                float e_si = clamp(sp.spec_w * (f0_d * e_i.x + (1.0f - f0_d) * e_i.y + (1.0f - e_i.x) * f_ms_d), 0.0f, 0.995f);
                float e_sa = clamp(sp.spec_w * (f0_d * e_a.x + (1.0f - f0_d) * e_a.y + (1.0f - e_a.x) * f_ms_d), 0.0f, 0.995f);
                float t_sub = ((1.0f - e_so) * (1.0f - e_si)) / max(1.0f - e_sa, 1e-4f);
                float coat_t = (sp.coat_w > 1e-3f) ? (1.0f - clamp(sp.coat_w * fresnel_dielectric_gpu(ndv, 1.0f, 1.5f), 0.0f, 0.95f)) : 1.0f;
                out_diff = sp.base_color * ((1.0f - sp.metalness) * opaque_w * sp.diff_trans_w * t_sub * coat_t * INV_PI);
            }
        }
        return;
    }
    if (ndl <= 0.0f) { out_diff = float3(0.0f); out_spec = float3(0.0f); return; }
    float3 h = normalize(wo + wi);
    float ndh = max(dot(sp.n, h), 0.0f);
    float voh = clamp(dot(wo, h), 0.0f, 1.0f);

    float D = ggx_d_aniso(sp, h);
    float vis = ggx_vis_aniso(sp, wo, wi, ndv, ndl);
    float f0_d = pow((sp.ior - 1.0f) / (sp.ior + 1.0f), 2.0f);
    float om = 1.0f - voh;
    float om5 = om * om * om * om * om;
    float f_diel;
    if (sp.trans_w > 1e-4f) {
        bool thin_walled = (sp.material_flags & 4u) != 0u;
        float eta_i = (sp.front || thin_walled) ? 1.0f : max(sp.ior, 1.01f);
        float eta_t = (sp.front || thin_walled) ? max(sp.ior, 1.01f) : 1.0f;
        f_diel = fresnel_dielectric_gpu(voh, eta_i, eta_t);
    } else {
        f_diel = mix(f0_d, 1.0f, om5);
    }
    bool legacy_glossy = (sp.material_flags & (1u << 13)) != 0u;
    float3 metal_f = legacy_glossy ? sp.base_color : mix(sp.base_color, float3(1.0f), om5);
    float3 F = mix(float3(sp.spec_w * f_diel), metal_f, sp.metalness);
    if (sp.material_flags & (1u << 15)) {
        out_diff = sp.base_color * ((1.0f - sp.metalness) * INV_PI);
        out_spec = sp.specular_color * (sp.metalness * D * vis);
        return;
    }

    // Strictly reciprocal Kulla-Conty (2017) multiple-scattering GGX energy compensation
    float2 e_o = kc_sample_ess(ndv, sp.roughness);
    float2 e_i = kc_sample_ess(ndl, sp.roughness);
    float2 e_a = kc_sample_eavg(sp.roughness);
    float f_ms_geom = (e_a.x < 0.9995f)
        ? (max(1.0f - e_o.x, 0.0f) * max(1.0f - e_i.x, 0.0f)) / max(PI * (1.0f - e_a.x), 1e-5f)
        : 0.0f;
    float f_avg_d = clamp(f0_d * (20.0f / 21.0f) + (1.0f / 21.0f), 0.0f, 1.0f);
    float f_ms_d = (f_avg_d * f_avg_d * e_a.x) / max(1.0f - f_avg_d * (1.0f - e_a.x), 1e-4f);
    float3 f_avg_m = clamp(sp.base_color * (20.0f / 21.0f) + (1.0f / 21.0f), 0.0f, 1.0f);
    float3 f_ms_m = (f_avg_m * f_avg_m * e_a.x) / max(float3(1.0f) - f_avg_m * (1.0f - e_a.x), float3(1e-4f));
    float3 spec_ms = legacy_glossy
        ? float3(0.0f)
        : mix(float3(sp.spec_w * f_ms_d), f_ms_m, sp.metalness) * f_ms_geom;

    float spec_ao = specular_ao_lagarde_gpu(ndv, sp.micro_ao, sp.roughness);
    float3 spec = (F * (D * vis) + spec_ms) * spec_ao;

    float3 coat = float3(0.0f);
    float coat_atten = 1.0f;
    float3 coat_darken = float3(1.0f);
    if (sp.coat_w > 1e-3f) {
        float ca = max(sp.coat_r * sp.coat_r, 0.004f);
        float Dc = ggx_d_iso(sp.n, h, ca);
        float visc = 0.5f / max(ndl * (ndv * (1.0f - ca) + ca) + ndv * (ndl * (1.0f - ca) + ca), 1e-5f);
        float Fc = 0.04f + 0.96f * om5;
        float2 ec_o = kc_sample_ess(ndv, sp.coat_r);
        float2 ec_i = kc_sample_ess(ndl, sp.coat_r);
        float2 ec_a = kc_sample_eavg(sp.coat_r);
        float f_avg_c = 0.04f * (20.0f / 21.0f) + (1.0f / 21.0f);
        float f_ms_c = (f_avg_c * f_avg_c * ec_a.x) / max(1.0f - f_avg_c * (1.0f - ec_a.x), 1e-4f);
        float kc_c = (ec_a.x < 0.9995f)
            ? (max(1.0f - ec_o.x, 0.0f) * max(1.0f - ec_i.x, 0.0f)) / max(PI * (1.0f - ec_a.x), 1e-5f)
            : 0.0f;
        coat = float3(sp.coat_w * (Fc * Dc * visc + f_ms_c * kc_c));
        float ec_tot_o = clamp(sp.coat_w * (0.04f * ec_o.x + 0.96f * ec_o.y + (1.0f - ec_o.x) * f_ms_c), 0.0f, 0.995f);
        float ec_tot_i = clamp(sp.coat_w * (0.04f * ec_i.x + 0.96f * ec_i.y + (1.0f - ec_i.x) * f_ms_c), 0.0f, 0.995f);
        coat_atten = 1.0f - max(ec_tot_o, ec_tot_i);
        float3 dark_target = clamp(sp.base_color * 0.65f + 0.12f, 0.08f, 1.0f);
        coat_darken = mix(float3(1.0f), dark_target, clamp(sp.coat_w * sp.coat_darkening * (1.0f - sp.metalness), 0.0f, 1.0f));
    }

    float3 sheen = float3(0.0f);
    if (sp.fuzz_w > 1e-3f && (sp.material_flags & (1u << 14))) {
        float sin2 = max(1.0f - ndh * ndh, 1e-6f);
        float sigma2 = sp.fuzz_r * sp.fuzz_r;
        float velvet_d = exp(-ndh * ndh / (sin2 * sigma2)) / (PI * sigma2 * sin2 * sin2);
        float velvet_g = min(1.0f, 2.0f * ndh * min(ndl, ndv) / max(voh, 1e-5f));
        sheen = sp.fuzz_col * (sp.fuzz_w * velvet_d * velvet_g / max(4.0f * ndl * ndv, 1e-6f));
    } else if (sp.fuzz_w > 1e-3f) {
        float rim = (1.0f - ndv) * (1.0f - ndv);
        sheen = sp.fuzz_col * (sp.fuzz_w * (0.30f + 0.70f * rim) * INV_PI * 0.85f);
    }

    // Reciprocal dielectric specular directional albedo slab transmission into diffuse substrate
    float e_spec_o = clamp(sp.spec_w * (f0_d * e_o.x + (1.0f - f0_d) * e_o.y + (1.0f - e_o.x) * f_ms_d), 0.0f, 0.995f);
    float e_spec_i = clamp(sp.spec_w * (f0_d * e_i.x + (1.0f - f0_d) * e_i.y + (1.0f - e_i.x) * f_ms_d), 0.0f, 0.995f);
    float e_spec_avg = clamp(sp.spec_w * (f0_d * e_a.x + (1.0f - f0_d) * e_a.y + (1.0f - e_a.x) * f_ms_d), 0.0f, 0.995f);
    float3 t_sub = ((1.0f - e_spec_o) * (1.0f - e_spec_i)) / max(float3(1.0f) - sp.base_color * e_spec_avg, float3(1e-4f));
    float sss_sub = (sp.sss_walk_active && sp.front && (sp.material_flags & 4u) == 0u) ? sp.sss_w : 0.0f;
    float3 kd = t_sub * (1.0f - sp.metalness) * (1.0f - sp.trans_w) * (1.0f - sp.diff_trans_w) * (1.0f - sss_sub);
    float3 mb_ao = multi_bounce_ao_gpu(sp.base_color, sp.micro_ao);
    float3 diff = eval_eon_diffuse_gpu(sp.base_color, sp.diffuse_roughness, sp.n, wi, wo) * kd * mb_ao;
    out_diff = diff * coat_atten * coat_darken + sheen;
    out_spec = spec * coat_atten + coat;
}

inline float3 eval_bsdf_pbr(Surface sp, float3 wo, float3 wi) {
    float3 d, s;
    eval_bsdf_pbr_split(sp, wo, wi, d, s);
    return d + s;
}

inline float specular_pick_probability(Surface sp) {
    if (sp.coat_w == 0.0f && sp.spec_w == 0.0f && sp.metalness == 0.0f) return 0.0f;
    if (sp.material_flags & (1u << 15)) return sp.metalness;
    if (sp.trans_w >= 0.999f) return 1.0f;
    return clamp(mix(0.25f, 0.92f, sp.metalness + (1.0f - sp.roughness) * 0.35f), 0.1f, 0.95f);
}

inline float eval_bsdf_pdf_pbr(Surface sp, float3 wo, float3 wi) {
    float ndl = dot(sp.n, wi);
    float p_trans = gpu_trans_pick_prob(sp, max(dot(sp.n, wo), 1e-5f));
    float p_refl = 1.0f - p_trans;
    float p_spec = specular_pick_probability(sp);
    if (ndl < -1e-5f) {
        float3 tf = float3(0.0f);
        float tpdf = 0.0f;
        eval_rough_transmission_gpu(sp, wo, wi, tf, tpdf);
        if (sp.diff_trans_w > 1e-4f && sp.metalness < 0.9999f) {
            tpdf += p_refl * (1.0f - p_spec) * sp.diff_trans_w * (-ndl * INV_PI);
        }
        return tpdf;
    }
    if (ndl <= 0.0f) return 0.0f;
    float3 h = normalize(wo + wi);
    float ndh = max(dot(sp.n, h), 0.0f);
    float voh = max(dot(wo, h), 1e-4f);
    float D = ggx_d_aniso(sp, h);
    float sss_sub = (sp.sss_walk_active && sp.front && (sp.material_flags & 4u) == 0u) ? sp.sss_w : 0.0f;
    float pdf_diff = ndl * INV_PI * (1.0f - sp.diff_trans_w) * (1.0f - sss_sub);
    float pdf_spec = (D * ndh) / max(4.0f * voh, 1e-5f);
    return p_refl * (p_spec * pdf_spec + (1.0f - p_spec) * pdf_diff);
}

inline float power_heuristic(float a, float b) {
    float m = max(a, b);
    if (m <= 0.0f) return 0.0f;
    float ra = a / m;
    float rb = b / m;
    float a2 = ra * ra;
    return a2 / (a2 + rb * rb);
}

// ── Chiang et al. (2016) / Marschner (2003) Physically Based Hair BSDF ──────
inline float hair_wrap_pi(float a) {
    a = fmod(a + PI, TAU);
    if (a < 0.0f) a += TAU;
    return a - PI;
}

// Branchless Abramowitz & Stegun 9.8.1 / 9.8.2 polynomials (< 2e-7 relative error, zero warp divergence).
inline float hair_bessel_i0_small(float ax) {
    float t = ax * (1.0f / 3.75f);
    t *= t;
    return 1.0f + t * (3.5156229f + t * (3.0899424f + t * (1.2067492f
        + t * (0.2659732f + t * (0.0360768f + t * 0.0045813f)))));
}

inline float hair_bessel_i0_asym_poly(float ax) {
    float y = 3.75f / ax;
    return 0.39894228f + y * (0.01328592f + y * (0.00225319f
        + y * (-0.00157565f + y * (0.00916281f + y * (-0.02057706f
        + y * (0.02635537f + y * (-0.01647633f + y * 0.00392377f)))))));
}

inline float hair_bessel_i0(float x) {
    float ax = abs(x);
    if (ax <= 3.75f) return hair_bessel_i0_small(ax);
    return (exp(ax) * rsqrt(ax)) * hair_bessel_i0_asym_poly(ax);
}

inline float hair_log_i0(float x) {
    float ax = abs(x);
    if (ax <= 3.75f) return log(max(hair_bessel_i0_small(ax), 1e-30f));
    return ax - 0.5f * log(ax) + log(max(hair_bessel_i0_asym_poly(ax), 1e-30f));
}

inline float hair_logistic_cdf(float x, float inv_s) {
    return 1.0f / (1.0f + exp(-x * inv_s));
}

inline float hair_sample_trimmed_logistic(float u, float s, float cmin, float cspan) {
    float c = clamp(cmin + clamp(u, 1e-6f, 1.0f - 1e-6f) * cspan, 1e-6f, 1.0f - 1e-6f);
    return clamp(-s * log(1.0f / c - 1.0f), -PI, PI);
}

struct HairFrameGpu {
    float3 u_t;
    float3 u_x;
    float3 u_y;
    float v[4];
    float inv_v[4];
    float mp_const[4];
    float s;
    float inv_s;
    float inv_sk;
    float cmin;
    float cspan;
    float phi_p[3];
    float3 ap[4];
    float ap_pdf[4];
    float sin_to_p[4];
    float cos_to_p[4];
};

inline HairFrameGpu build_hair_frame_gpu(Surface sp, float3 wo) {
    HairFrameGpu hf;
    float tl = length(sp.tangent);
    float3 u_t = (tl > 1e-5f) ? (sp.tangent / tl) : float3(0.0f, 0.0f, 1.0f);
    float3 n_raw = sp.n - u_t * dot(sp.n, u_t);
    float nl = length(n_raw);
    float3 n_c = (nl > 1e-5f) ? (n_raw / nl) : normalize(cross((abs(u_t.z) < 0.9f ? float3(0,0,1) : float3(1,0,0)), u_t));

    float sin_to = clamp(dot(wo, u_t), -0.9999f, 0.9999f);
    float cos_to = sqrt(max(1.0f - sin_to * sin_to, 1e-6f));
    float3 wo_p = wo - u_t * sin_to;
    float wpl = length(wo_p);
    float3 u_x = (wpl > 1e-5f) ? (wo_p / wpl) : n_c;
    float3 u_y = normalize(cross(u_t, u_x));

    float h = clamp(dot(u_x, cross(u_t, n_c)), -0.999f, 0.999f);
    float gamma_o = asin(h);
    float cos_gamma_o = sqrt(max(1.0f - h * h, 1e-6f));

    float eta = clamp(sp.ior, 1.01f, 2.5f);
    float var = clamp(sp.coat_w, 0.0f, 1.0f);
    float u_along = clamp(sp.uv.x, 0.0f, 1.0f);
    float r_seed = fract(sp.uv.y * 13.37f + 0.17f);
    float bm = clamp(sp.roughness * (1.0f + (r_seed - 0.5f) * 0.32f * var) + 0.08f * u_along * u_along * var, 0.05f, 1.0f);
    float bn = clamp(sp.coat_r * (1.0f + (r_seed - 0.5f) * 0.24f * var), 0.05f, 1.0f);
    float alpha = clamp(sp.sss_aniso, -0.22f, 0.22f);

    float bm2 = bm * bm;
    float bm4 = bm2 * bm2;
    float bm8 = bm4 * bm4;
    float bm20 = bm8 * bm8 * bm4;
    float v0s = 0.726f * bm + 0.812f * bm2 + 3.7f * bm20;
    float v0 = max(v0s * v0s, 1e-4f);
    hf.v[0] = v0;
    hf.v[1] = max(0.25f * v0, 1e-4f);
    hf.v[2] = max(4.0f * v0, 1e-4f);
    hf.v[3] = hf.v[2];
    for (int p = 0; p < 4; ++p) {
        float vp = hf.v[p];
        float iv = 1.0f / vp;
        hf.inv_v[p] = iv;
        if (vp <= 0.1f) {
            hf.mp_const[p] = -iv + 0.69314718f + log(0.5f * iv);
        } else {
            hf.mp_const[p] = 1.0f / max(sinh(iv) * 2.0f * vp, 1e-30f);
        }
    }

    float bn2 = bn * bn;
    float bn4 = bn2 * bn2;
    float bn8 = bn4 * bn4;
    float bn22 = bn8 * bn8 * bn4 * bn2;
    hf.s = max(0.62665707f * (0.265f * bn + 1.194f * bn2 + 5.372f * bn22), 1e-4f);
    hf.inv_s = 1.0f / hf.s;
    hf.cmin = hair_logistic_cdf(-PI, hf.inv_s);
    float cmax = hair_logistic_cdf(PI, hf.inv_s);
    hf.cspan = max(cmax - hf.cmin, 1e-6f);
    hf.inv_sk = hf.inv_s / hf.cspan;

    float sin_tt = clamp(sin_to / eta, -0.9999f, 0.9999f);
    float cos_tt = sqrt(max(1.0f - sin_tt * sin_tt, 1e-4f));
    float eta_p = sqrt(max(eta * eta - sin_to * sin_to, 1e-4f)) / max(cos_to, 1e-4f);
    float sin_gt = clamp(h / eta_p, -0.9999f, 0.9999f);
    float cos_gt = sqrt(max(1.0f - sin_gt * sin_gt, 1e-6f));
    float gamma_t = asin(sin_gt);

    hf.phi_p[0] = -2.0f * gamma_o;
    hf.phi_p[1] = 2.0f * gamma_t - 2.0f * gamma_o + PI;
    hf.phi_p[2] = 4.0f * gamma_t - 2.0f * gamma_o + TAU;

    float mel_jitter = 1.0f;
    if (var > 1e-4f) {
        float rt = 1.0f - clamp(u_along / 0.18f, 0.0f, 1.0f);
        float root_tip = (1.16f - 0.36f * u_along) * (1.0f + 0.55f * rt * rt);
        float strand_j = 1.0f + (sp.uv.y - 0.5f) * 1.10f * var;
        mel_jitter = max(strand_j * (1.0f + (root_tip - 1.0f) * var), 0.15f);
    }
    float3 sigma_a = max(sp.sss_radius, float3(0.0f)) * mel_jitter;
    float plen = 2.0f * cos_gt / cos_tt;
    float3 t_col = exp(-sigma_a * plen);

    float f = clamp(fresnel_dielectric_gpu(clamp(cos_to * cos_gamma_o, 0.0f, 1.0f), 1.0f, eta), 0.0f, 0.9999f);
    float omf = 1.0f - f;
    hf.ap[0] = float3(f);
    hf.ap[1] = t_col * (omf * omf);
    hf.ap[2] = hf.ap[1] * t_col * f;
    hf.ap[3] = (hf.ap[2] * f * t_col) / max(float3(1.0f) - t_col * f, float3(1e-4f));

    float wsum = 0.0f;
    for (int p = 0; p < 4; ++p) {
        hf.ap_pdf[p] = max(luma(hf.ap[p]), 1e-6f);
        wsum += hf.ap_pdf[p];
    }
    float inv_wsum = 1.0f / wsum;
    for (int p = 0; p < 4; ++p) hf.ap_pdf[p] *= inv_wsum;

    float angs[3] = { -2.0f * alpha, alpha, 4.0f * alpha };
    for (int p = 0; p < 3; ++p) {
        float sa = sin(angs[p]);
        float ca = cos(angs[p]);
        float st = clamp(sin_to * ca + cos_to * sa, -0.9999f, 0.9999f);
        hf.sin_to_p[p] = st;
        hf.cos_to_p[p] = sqrt(max(1.0f - st * st, 1e-6f));
    }
    hf.sin_to_p[3] = sin_to;
    hf.cos_to_p[3] = cos_to;
    hf.u_t = u_t;
    hf.u_x = u_x;
    hf.u_y = u_y;
    return hf;
}

inline float hair_mp_cached(float cos_ti, float sin_ti, thread const HairFrameGpu& hf, int p) {
    float iv = hf.inv_v[p];
    float a = cos_ti * hf.cos_to_p[p] * iv;
    float b = sin_ti * hf.sin_to_p[p] * iv;
    if (hf.v[p] <= 0.1f) {
        float e = hair_log_i0(a) - b + hf.mp_const[p];
        return (e < -80.0f) ? 0.0f : exp(e);
    }
    return exp(-b) * hair_bessel_i0(a) * hf.mp_const[p];
}

inline float hair_np_cached(float phi, thread const HairFrameGpu& hf, int p) {
    if (p >= 3) return 1.0f / TAU;
    float ax = abs(hair_wrap_pi(phi - hf.phi_p[p]));
    float e = exp(-ax * hf.inv_s);
    float op = 1.0f + e;
    return (e * hf.inv_sk) / (op * op);
}

inline void eval_hair_bsdf_frame_gpu(thread const HairFrameGpu& hf, float3 wi, thread float3& out_s, thread float& out_pdf) {
    float sin_ti = clamp(dot(wi, hf.u_t), -0.9999f, 0.9999f);
    float cos_ti = sqrt(max(1.0f - sin_ti * sin_ti, 1e-6f));
    float3 wi_p = wi - hf.u_t * sin_ti;
    float phi = atan2(dot(wi_p, hf.u_y), dot(wi_p, hf.u_x));

    float3 s_sum = float3(0.0f);
    float p_sum = 0.0f;
    for (int p = 0; p < 4; ++p) {
        float mn = hair_mp_cached(cos_ti, sin_ti, hf, p) * hair_np_cached(phi, hf, p);
        s_sum += hf.ap[p] * mn;
        p_sum += hf.ap_pdf[p] * mn;
    }
    out_s = select(float3(0.0f), max(s_sum, float3(0.0f)), isfinite(s_sum));
    out_pdf = isfinite(p_sum) ? max(p_sum, 0.0f) : 0.0f;
}

inline bool sample_hair_bsdf_frame_gpu(
    thread const HairFrameGpu& hf, float u_lobe, float2 u_m, float u_phi,
    thread float3& out_wi, thread float3& out_w, thread float& out_pdf
) {
    int p_sel = 3;
    float acc = 0.0f;
    for (int p = 0; p < 4; ++p) {
        acc += hf.ap_pdf[p];
        if (u_lobe <= acc) { p_sel = p; break; }
    }
    float vp = hf.v[p_sel];
    float ux = clamp(u_m.x, 1e-6f, 1.0f - 1e-6f);
    float cos_th = clamp(1.0f + vp * log(max(ux + (1.0f - ux) * exp(-2.0f * hf.inv_v[p_sel]), 1e-30f)), -1.0f, 1.0f);
    float sin_th = sqrt(max(1.0f - cos_th * cos_th, 0.0f));
    float sin_ti = clamp(-cos_th * hf.sin_to_p[p_sel] + sin_th * cos(TAU * u_m.y) * hf.cos_to_p[p_sel], -0.9999f, 0.9999f);
    float cos_ti = sqrt(max(1.0f - sin_ti * sin_ti, 1e-6f));
    float dphi = (p_sel < 3) ? hair_sample_trimmed_logistic(u_phi, hf.s, hf.cmin, hf.cspan) : ((2.0f * u_phi - 1.0f) * PI);
    float base_phi = (p_sel < 3) ? hf.phi_p[p_sel] : (hf.phi_p[2] + (hf.phi_p[1] - hf.phi_p[0]));
    float phi = hair_wrap_pi(base_phi + dphi);
    out_wi = normalize(hf.u_t * sin_ti + (hf.u_x * cos(phi) + hf.u_y * sin(phi)) * cos_ti);

    float3 s_sum = float3(0.0f);
    float p_sum = 0.0f;
    for (int p = 0; p < 4; ++p) {
        float mn = hair_mp_cached(cos_ti, sin_ti, hf, p) * hair_np_cached(phi, hf, p);
        s_sum += hf.ap[p] * mn;
        p_sum += hf.ap_pdf[p] * mn;
    }
    if (p_sum <= 1e-7f || !isfinite(p_sum) || !all(isfinite(s_sum))) return false;
    out_w = max(s_sum / p_sum, float3(0.0f));
    out_pdf = p_sum;
    return true;
}

inline float hair_hit_radius_gpu(
    HitInfo hit,
    float3 hair_tan,
    device const GpuVertex* verts,
    device const uint* tri_indices,
    device const GpuInstance* instances
) {
    GpuInstance inst = instances[hit.inst_id];
    uint vert_off = as_type<uint>(inst.nrm_r0.w);
    uint tri_off = as_type<uint>(inst.nrm_r1.w);
    bool is_static = (inst.meta.y & 16u) != 0u;
    if (FC_HAS_CURVES && hit.v < -0.5f) {
        uint cp0 = tri_indices[tri_off * 3u + hit.prim_id];
        float r_loc = mix(verts[vert_off + cp0].pos_u.w, verts[vert_off + cp0 + 1u].pos_u.w, clamp(hit.u, 0.0f, 1.0f));
        float sc = is_static ? 1.0f : length(float3(inst.xform_r0.x, inst.xform_r1.x, inst.xform_r2.x));
        return -max(r_loc * sc, 1e-6f);
    }
    if ((inst.meta.y & 1u) == 0u) return 0.0f;
    uint idx_base = (tri_off + hit.prim_id) * 3u;
    GpuVertex v0 = verts[vert_off + tri_indices[idx_base]];
    GpuVertex v1 = verts[vert_off + tri_indices[idx_base + 1u]];
    GpuVertex v2 = verts[vert_off + tri_indices[idx_base + 2u]];
    float3 de1 = v1.pos_u.xyz - v0.pos_u.xyz;
    float3 de2 = v2.pos_u.xyz - v0.pos_u.xyz;
    float3 e1 = is_static ? de1 : inst_xform_dir(inst, de1);
    float3 e2 = is_static ? de2 : inst_xform_dir(inst, de2);
    float3 n0_w = is_static ? decode_oct_u32(v0.attr.x) : normalize(inst_xform_normal(inst, decode_oct_u32(v0.attr.x)));
    float3 n1_w = is_static ? decode_oct_u32(v1.attr.x) : normalize(inst_xform_normal(inst, decode_oct_u32(v1.attr.x)));
    float3 n2_w = is_static ? decode_oct_u32(v2.attr.x) : normalize(inst_xform_normal(inst, decode_oct_u32(v2.attr.x)));
    float3 d1p = e1 - hair_tan * dot(e1, hair_tan);
    float3 d2p = e2 - hair_tan * dot(e2, hair_tan);
    float3 dn1 = n1_w - n0_w;
    dn1 -= hair_tan * dot(dn1, hair_tan);
    float3 dn2 = n2_w - n0_w;
    dn2 -= hair_tan * dot(dn2, hair_tan);
    float ldn1 = length(dn1);
    float ldn2 = length(dn2);
    float r_est = (ldn1 >= ldn2 && ldn1 > 0.05f)
        ? (length(d1p) / ldn1)
        : ((ldn2 > 0.05f) ? (length(d2p) / ldn2) : 0.0f);
    return (r_est > 1e-6f && r_est < 0.25f) ? r_est : 0.0f;
}

inline float3 hair_exit_origin_gpu(
    instance_acceleration_structure accel,
    device const GpuVertex* verts,
    device const uint* tri_indices,
    device const uint* tri_mats,
    device const GpuInstance* instances,
    device const GpuMaterial* mats,
    float3 pos, float3 geom_n, float3 shad_n, float3 hair_tan, float curve_radius, float3 wi
) {
    if (curve_radius < 0.0f) {
        // Zero-ray analytical exit for Metal 3 flat ribbon hair curves (starts on centerline plane).
        float r_c = -curve_radius;
        float eps = max(r_c * 0.25f, 2e-5f);
        if (dot(geom_n, wi) >= 0.0f) {
            return pos + geom_n * eps;
        }
        return pos + wi * (r_c * 1.15f + eps);
    }
    if (curve_radius > 0.0f) {
        // Zero-ray analytical cylinder exit for hair prism/tube triangles (eliminates 3 BVH rays/bounce!).
        float eps = max(curve_radius * 0.18f, 2e-5f);
        float ndwi_g = dot(geom_n, wi);
        if (ndwi_g >= 0.0f) {
            return pos + geom_n * eps;
        }
        float ndwi = min(ndwi_g, dot(shad_n, wi));
        float dt = dot(hair_tan, wi);
        float sin2_t = max(1.0f - dt * dt, 0.04f);
        float chord = clamp((-2.0f * curve_radius * ndwi) / sin2_t, curve_radius * 0.25f, curve_radius * 5.0f);
        return pos + wi * (chord + eps);
    }
    if (dot(geom_n, wi) >= 0.0f) {
        return pos + geom_n * 2e-4f;
    }
    float3 o_in = pos - geom_n * 2e-5f;
    // Direct single-pass hardware ray against hair instances only (skips 160k+ head/body tris &
    // skips the front-face silhouette tie-break since exiting a hair tube intentionally hits a back face).
    ray r;
    r.origin = o_in;
    r.direction = wi;
    r.min_distance = 1e-6f;
    r.max_distance = 0.25f;
    intersector<triangle_data, instancing> inter;
    inter.assume_geometry_type(geometry_type::triangle);
    inter.force_opacity(forced_opacity::opaque);
    inter.set_triangle_cull_mode(triangle_cull_mode::none);
    auto res = inter.intersect(r, accel, MASK_HAIR | MASK_OPAQUE_NOSHADOW);
    if (res.type == intersection_type::triangle) {
        GpuInstance ei = instances[res.instance_id];
        uint m_idx = resolve_mat_idx(ei, res.primitive_id, tri_mats);
        if ((as_type<uint>(mats[m_idx].tex_ids_b.w) & (1u << 16)) != 0u) {
            uint voff = as_type<uint>(ei.nrm_r0.w);
            uint toff = as_type<uint>(ei.nrm_r1.w);
            uint ib = (toff + res.primitive_id) * 3u;
            bool is_st = (ei.meta.y & 16u) != 0u;
            float3 de1 = verts[voff + tri_indices[ib + 1u]].pos_u.xyz - verts[voff + tri_indices[ib]].pos_u.xyz;
            float3 de2 = verts[voff + tri_indices[ib + 2u]].pos_u.xyz - verts[voff + tri_indices[ib]].pos_u.xyz;
            float3 gn_e = cross(is_st ? de1 : inst_xform_dir(ei, de1), is_st ? de2 : inst_xform_dir(ei, de2));
            bool mir = !is_st && dot(ei.xform_r0.xyz, cross(ei.xform_r1.xyz, ei.xform_r2.xyz)) < 0.0f;
            if (mir) gn_e = -gn_e;
            if (dot(wi, gn_e) > 0.0f) {
                return o_in + wi * (res.distance + 2e-5f);
            }
        }
    }
    return o_in;
}

// ── Manifold Next Event Estimation (MNEE) — 1- & 2-Interface Refractive Caustics ──
struct MneeMat2 {
    float m00, m01, m10, m11;
};

inline float mnee_det(MneeMat2 a) {
    return a.m00 * a.m11 - a.m01 * a.m10;
}

inline bool mnee_inv(MneeMat2 a, thread MneeMat2& out) {
    float d = mnee_det(a);
    if (abs(d) < 1e-12f) return false;
    float r = 1.0f / d;
    out = { a.m11 * r, -a.m01 * r, -a.m10 * r, a.m00 * r };
    return true;
}

inline float2 mnee_mul_v(MneeMat2 a, float2 v) {
    return float2(a.m00 * v.x + a.m01 * v.y, a.m10 * v.x + a.m11 * v.y);
}

inline MneeMat2 mnee_mul(MneeMat2 a, MneeMat2 b) {
    return {
        a.m00 * b.m00 + a.m01 * b.m10, a.m00 * b.m01 + a.m01 * b.m11,
        a.m10 * b.m00 + a.m11 * b.m10, a.m10 * b.m01 + a.m11 * b.m11
    };
}

inline MneeMat2 mnee_sub(MneeMat2 a, MneeMat2 b) {
    return { a.m00 - b.m00, a.m01 - b.m01, a.m10 - b.m10, a.m11 - b.m11 };
}

struct MneeVertex {
    float3 pos;
    float3 n;
    float3 gn;
    float3 s;
    float3 t;
    float3 dn_ds;
    float3 dn_dt;
    float ior;
    float3 trans_col;
    float trans_depth;
    uint obj_id;
};

inline bool mnee_build_vertex_gpu(
    HitInfo h, float3 ray_o, float3 ray_d,
    device const GpuVertex* verts, device const uint* tri_indices,
    device const uint* tri_mats, device const GpuInstance* instances,
    device const GpuMaterial* mats,
    thread MneeVertex& out
) {
    GpuInstance inst = instances[h.inst_id];
    bool is_st = (inst.meta.y & 16u) != 0u;
    uint tri_off = as_type<uint>(inst.nrm_r1.w);
    uint mat_idx;
    uint packed_oid;
    if (is_st) {
        uint pm = tri_mats[tri_off + h.prim_id];
        mat_idx = pm & 0xFFFFu;
        packed_oid = instances[pm >> 16u].meta.x;
    } else {
        mat_idx = resolve_mat_idx(inst, h.prim_id, tri_mats);
        packed_oid = inst.meta.x;
    }
    GpuMaterial m = mats[mat_idx];
    uint flags = as_type<uint>(m.tex_ids_b.w);
    if ((flags & (1u << 17)) == 0u || m.trans_col_w.w <= 0.3f || m.spec_rough_ior_w.x > 0.15f || abs(m.spec_rough_ior_w.y - 1.0f) < 1e-3f) {
        return false;
    }
    uint vert_off = as_type<uint>(inst.nrm_r0.w);
    uint ib = (tri_off + h.prim_id) * 3u;
    GpuVertex v0 = verts[vert_off + tri_indices[ib]];
    GpuVertex v1 = verts[vert_off + tri_indices[ib + 1u]];
    GpuVertex v2 = verts[vert_off + tri_indices[ib + 2u]];

    float3 de1 = v1.pos_u.xyz - v0.pos_u.xyz;
    float3 de2 = v2.pos_u.xyz - v0.pos_u.xyz;
    float3 e1 = is_st ? de1 : inst_xform_dir(inst, de1);
    float3 e2 = is_st ? de2 : inst_xform_dir(inst, de2);
    float3 gc = cross(e1, e2);
    float gl = length(gc);
    float3 gn = (gl > 1e-9f) ? (gc / gl) : float3(0.0f, 0.0f, 1.0f);
    bool mirrored = !is_st && dot(inst.xform_r0.xyz, cross(inst.xform_r1.xyz, inst.xform_r2.xyz)) < 0.0f;
    if (mirrored) gn = -gn;

    float3 n = gn;
    float3 dn_du = float3(0.0f), dn_dv = float3(0.0f);
    if ((inst.meta.y & 1u) != 0u) {
        float3 n0_l = decode_oct_u32(v0.attr.x);
        float3 n1_l = decode_oct_u32(v1.attr.x);
        float3 n2_l = decode_oct_u32(v2.attr.x);
        float3 n0 = normalize(is_st ? n0_l : inst_xform_normal(inst, n0_l));
        float3 n1 = normalize(is_st ? n1_l : inst_xform_normal(inst, n1_l));
        float3 n2 = normalize(is_st ? n2_l : inst_xform_normal(inst, n2_l));
        float3 dn1 = n1 - n0;
        float3 dn2 = n2 - n0;
        float3 n_un = n0 + dn1 * h.u + dn2 * h.v;
        float nl = length(n_un);
        if (nl > 1e-6f) {
            n = n_un / nl;
            dn_du = (dn1 - n * dot(n, dn1)) / nl;
            dn_dv = (dn2 - n * dot(n, dn2)) / nl;
        }
    }
    float3 s, t;
    make_onb(n, s, t);
    MneeMat2 m_st = { dot(s, e1), dot(s, e2), dot(t, e1), dot(t, e2) };
    MneeMat2 inv_m;
    float3 dn_ds = float3(0.0f), dn_dt = float3(0.0f);
    if (mnee_inv(m_st, inv_m)) {
        dn_ds = dn_du * inv_m.m00 + dn_dv * inv_m.m10;
        dn_dt = dn_du * inv_m.m01 + dn_dv * inv_m.m11;
    }
    out.pos = ray_o + ray_d * h.t;
    out.n = n;
    out.gn = gn;
    out.s = s;
    out.t = t;
    out.dn_ds = dn_ds;
    out.dn_dt = dn_dt;
    out.ior = clamp(m.spec_rough_ior_w.y, 1.01f, 2.8f);
    out.trans_col = clamp(m.trans_col_w.xyz, float3(0.01f), float3(1.0f));
    out.trans_depth = as_type<float>(m.shader_range.z);
    out.obj_id = packed_oid & 0x3FFFFFFFu;
    return true;
}

inline bool mnee_eval_vertex_gpu(
    MneeVertex v, float3 prev_pos, float3 next_pos, bool is_dir, float3 dir_l,
    bool has_prev_st, float3 ps, float3 pt,
    bool has_next_st, float3 ns, float3 nt,
    thread float2& out_c, thread MneeMat2& out_a, thread MneeMat2& out_b,
    thread MneeMat2& out_cblk, thread MneeMat2& out_dl,
    thread float& out_etai, thread float& out_etao,
    thread float3& out_wi, thread float3& out_wo, thread float& out_di
) {
    float3 to_p = prev_pos - v.pos;
    float d_i = length(to_p);
    if (d_i < 1e-6f) return false;
    float3 wi = to_p / d_i;

    float3 wo;
    float inv_do;
    if (is_dir) {
        wo = dir_l;
        inv_do = 0.0f;
    } else {
        float3 to_n = next_pos - v.pos;
        float d_o = length(to_n);
        if (d_o < 1e-6f) return false;
        wo = to_n / d_o;
        inv_do = 1.0f / d_o;
    }
    bool wi_out = dot(wi, v.n) > 0.0f;
    float eta_i = wi_out ? 1.0f : v.ior;
    float eta_o = wi_out ? v.ior : 1.0f;

    float3 h_raw = -(wi * eta_i + wo * eta_o);
    float hl = length(h_raw);
    if (hl < 1e-5f) return false;
    float sign_h = (dot(h_raw, v.n) >= 0.0f) ? 1.0f : -1.0f;
    float inv_hl = sign_h / hl;
    float3 h = h_raw * inv_hl;
    float ndh = dot(v.n, h);
    out_c = float2(dot(v.s, h), dot(v.t, h));

    float inv_di = 1.0f / d_i;
    float3 dcs = (v.s - wi * dot(wi, v.s)) * (eta_i * inv_di) + (v.s - wo * dot(wo, v.s)) * (eta_o * inv_do);
    float3 dct = (v.t - wi * dot(wi, v.t)) * (eta_i * inv_di) + (v.t - wo * dot(wo, v.t)) * (eta_o * inv_do);
    float3 dh_ds = (dcs - h * dot(h, dcs)) * inv_hl;
    float3 dh_dt = (dct - h * dot(h, dct)) * inv_hl;
    out_a = {
        dot(v.s, dh_ds) - dot(v.s, v.dn_ds) * ndh,
        dot(v.s, dh_dt) - dot(v.s, v.dn_dt) * ndh,
        dot(v.t, dh_ds) - dot(v.t, v.dn_ds) * ndh,
        dot(v.t, dh_dt) - dot(v.t, v.dn_dt) * ndh
    };
    if (has_next_st) {
        float3 d1 = -(ns - wo * dot(wo, ns)) * (eta_o * inv_do);
        float3 d2 = -(nt - wo * dot(wo, nt)) * (eta_o * inv_do);
        float3 dh1 = (d1 - h * dot(h, d1)) * inv_hl;
        float3 dh2 = (d2 - h * dot(h, d2)) * inv_hl;
        out_b = { dot(v.s, dh1), dot(v.s, dh2), dot(v.t, dh1), dot(v.t, dh2) };
    } else {
        out_b = { 0.0f, 0.0f, 0.0f, 0.0f };
    }
    if (has_prev_st) {
        float3 d1 = -(ps - wi * dot(wi, ps)) * (eta_i * inv_di);
        float3 d2 = -(pt - wi * dot(wi, pt)) * (eta_i * inv_di);
        float3 dh1 = (d1 - h * dot(h, d1)) * inv_hl;
        float3 dh2 = (d2 - h * dot(h, d2)) * inv_hl;
        out_cblk = { dot(v.s, dh1), dot(v.s, dh2), dot(v.t, dh1), dot(v.t, dh2) };
    } else {
        out_cblk = { 0.0f, 0.0f, 0.0f, 0.0f };
    }
    float3 lt, lb;
    make_onb(wo, lt, lb);
    float dls = is_dir ? (-eta_o) : (-eta_o * inv_do);
    float3 dl1 = lt * dls;
    float3 dl2 = lb * dls;
    float3 dhl1 = (dl1 - h * dot(h, dl1)) * inv_hl;
    float3 dhl2 = (dl2 - h * dot(h, dl2)) * inv_hl;
    out_dl = { dot(v.s, dhl1), dot(v.s, dhl2), dot(v.t, dhl1), dot(v.t, dhl2) };

    out_etai = eta_i;
    out_etao = eta_o;
    out_wi = wi;
    out_wo = wo;
    out_di = d_i;
    return true;
}

inline bool mnee_project_gpu(
    instance_acceleration_structure accel,
    device const GpuVertex* verts, device const uint* tri_indices,
    device const uint* tri_mats, device const GpuInstance* instances,
    device const GpuMaterial* mats, device const GpuTexDesc* descs, device const uchar* pixels,
    float3 from_pos, float3 target, uint expected_oid, float3 prev_n,
    thread MneeVertex& out
) {
    float3 delta = target - from_pos;
    float dist = length(delta);
    if (dist < 1e-6f) return false;
    float3 dir = delta / dist;
    float3 o = from_pos + dir * 2e-4f;
    float rem = dist * 2.5f + 0.25f;
    for (uint s = 0u; s < 4u; ++s) {
        HitInfo h;
        if (!hw_closest(accel, false, verts, tri_indices, tri_mats, instances, mats, descs, pixels, o, dir, 1e-5f, rem, h, false, MASK_TRANS_SHADOW)) {
            return false;
        }
        MneeVertex cand;
        if (mnee_build_vertex_gpu(h, o, dir, verts, tri_indices, tri_mats, instances, mats, cand)) {
            if (cand.obj_id == expected_oid && dot(cand.n, prev_n) > 0.15f) {
                out = cand;
                return true;
            }
        }
        o = o + dir * (h.t + 2e-4f);
        rem -= h.t + 2e-4f;
        if (rem <= 1e-4f) break;
    }
    return false;
}

inline void eval_mnee_caustic_gpu(
    instance_acceleration_structure accel,
    device const GpuVertex* verts, device const uint* tri_indices,
    device const uint* tri_mats, device const GpuInstance* instances,
    device const GpuMaterial* mats, device const GpuTexDesc* descs, device const uchar* pixels,
    Surface sp, float3 wo_cam, GpuLight l, float3 seed_wi, float seed_dist, float3 lrad_sampled,
    float l_pick_pdf,
    thread float3& out_diff, thread float3& out_spec
) {
    out_diff = float3(0.0f);
    out_spec = float3(0.0f);
    if (sp.roughness < 0.05f || (sp.material_flags & (1u << 17)) != 0u) return;

    int kind = int(l.pos_kind.w + 0.5f);
    bool is_dir = (kind == 0);
    bool is_area = (kind == 3 || kind == 4 || kind == 5);
    float3 x0 = sp.pos + sp.geom_n * 2e-4f;
    float3 x_l = is_dir ? float3(0.0f) : (x0 + seed_wi * seed_dist);
    float seed_max_t = is_dir ? 1e6f : max(seed_dist - 2e-4f, 1e-4f);

    // Fast hardware reject: MNEE seed chains MUST pass through a transmissive caustic caster.
    // Testing MASK_TRANS_SHADOW alone skips 99%+ of shadowed non-caustic pixels (e.g. skin/cloth/hair
    // in a portrait with refractive eye corneas) without traversing opaque/hair BLASes at all.
    if (!hw_occluded(accel, false, verts, tri_indices, tri_mats, instances, mats, descs, pixels, x0, seed_wi, 1e-4f, seed_max_t, MASK_TRANS_SHADOW)) {
        return;
    }

    // 1. Seed chain discovery along straight line x0 -> light (1 or 2 caustic-caster interfaces)
    MneeVertex v0, v1;
    uint k = 0u;
    {
        float3 o = x0;
        float rem = seed_max_t;
        for (uint step = 0u; step < 4u; ++step) {
            HitInfo h;
            if (!hw_closest(accel, false, verts, tri_indices, tri_mats, instances, mats, descs, pixels, o, seed_wi, 1e-4f, rem, h, true, MASK_ALL_SHADOW, FC_HAS_CURVES)) {
                break;
            }
            MneeVertex mv;
            if (mnee_build_vertex_gpu(h, o, seed_wi, verts, tri_indices, tri_mats, instances, mats, mv)) {
                if (k == 0u) { v0 = mv; k = 1u; }
                else if (k == 1u) { v1 = mv; k = 2u; }
                else return;
                o = mv.pos + seed_wi * 2e-4f;
                rem -= h.t + 2e-4f;
                if (rem <= 1e-4f) break;
            } else {
                return; // opaque blocker before or behind caustic caster
            }
        }
    }
    if (k == 0u) return;

    // 2. Newton-Raphson manifold walk (up to 16 iters with backtracking)
    const float TOL = 1e-4f;
    bool converged = false;
    for (uint iter = 0u; iter < 16u; ++iter) {
        if (k == 1u) {
            float2 c1; MneeMat2 a1, b1, c1b, dl; float ei, eo, d1; float3 wi1, wo1;
            if (!mnee_eval_vertex_gpu(v0, x0, x_l, is_dir, seed_wi, false, float3(0), float3(0), false, float3(0), float3(0), c1, a1, b1, c1b, dl, ei, eo, wi1, wo1, d1)) return;
            float err = length(c1);
            if (err < TOL) { converged = true; break; }
            MneeMat2 inv_a1;
            if (!mnee_inv(a1, inv_a1)) return;
            float2 du1 = mnee_mul_v(inv_a1, -c1);
            float step_cap1 = 0.25f * max(length(v0.pos - x0), 0.001f);
            float du1l = length(du1);
            if (du1l > step_cap1) du1 *= (step_cap1 / du1l);
            bool ok = false;
            float beta = 1.0f;
            for (uint ls = 0u; ls < 6u; ++ls) {
                MneeVertex nv0;
                if (mnee_project_gpu(accel, verts, tri_indices, tri_mats, instances, mats, descs, pixels, x0, v0.pos + v0.s * (du1.x * beta) + v0.t * (du1.y * beta), v0.obj_id, v0.n, nv0)) {
                    float2 nc1; MneeMat2 na, nb, nc, ndl; float nei, neo, nd1; float3 nwi, nwo;
                    if (mnee_eval_vertex_gpu(nv0, x0, x_l, is_dir, seed_wi, false, float3(0), float3(0), false, float3(0), float3(0), nc1, na, nb, nc, ndl, nei, neo, nwi, nwo, nd1)) {
                        float nerr = length(nc1);
                        if (nerr < err * 1.35f || nerr < TOL || iter < 2u) { v0 = nv0; ok = true; break; }
                    }
                }
                beta *= 0.5f;
            }
            if (!ok) return;
        } else {
            float2 c1, c2; MneeMat2 a1, b1, c1b, dl1, a2, b2, c2b, dl2;
            float ei1, eo1, d1, ei2, eo2, d2; float3 wi1, wo1, wi2, wo2;
            if (!mnee_eval_vertex_gpu(v0, x0, v1.pos, false, float3(0), false, float3(0), float3(0), true, v1.s, v1.t, c1, a1, b1, c1b, dl1, ei1, eo1, wi1, wo1, d1)) return;
            if (!mnee_eval_vertex_gpu(v1, v0.pos, x_l, is_dir, seed_wi, true, v0.s, v0.t, false, float3(0), float3(0), c2, a2, b2, c2b, dl2, ei2, eo2, wi2, wo2, d2)) return;
            float err = max(length(c1), length(c2));
            if (err < TOL) { converged = true; break; }
            MneeMat2 inv_a1, inv_s;
            if (!mnee_inv(a1, inv_a1)) return;
            MneeMat2 mt = mnee_mul(c2b, inv_a1);
            if (!mnee_inv(mnee_sub(a2, mnee_mul(mt, b1)), inv_s)) return;
            float2 du2 = mnee_mul_v(inv_s, -c2 + mnee_mul_v(mt, c1));
            float2 du1 = mnee_mul_v(inv_a1, -c1 - mnee_mul_v(b1, du2));
            float step_cap2 = 0.25f * max(max(length(v1.pos - v0.pos), length(v0.pos - x0)), 0.001f);
            float lmax = max(length(du1), length(du2));
            if (lmax > step_cap2) {
                float sc = step_cap2 / lmax;
                du1 *= sc;
                du2 *= sc;
            }
            bool ok = false;
            float beta = 1.0f;
            for (uint ls = 0u; ls < 6u; ++ls) {
                MneeVertex nv0, nv1;
                if (mnee_project_gpu(accel, verts, tri_indices, tri_mats, instances, mats, descs, pixels, x0, v0.pos + v0.s * (du1.x * beta) + v0.t * (du1.y * beta), v0.obj_id, v0.n, nv0) &&
                    mnee_project_gpu(accel, verts, tri_indices, tri_mats, instances, mats, descs, pixels, nv0.pos, v1.pos + v1.s * (du2.x * beta) + v1.t * (du2.y * beta), v1.obj_id, v1.n, nv1))
                {
                    float2 nc1, nc2; MneeMat2 da, db, dc, dd; float de1, de2, dt; float3 dw1, dw2;
                    if (mnee_eval_vertex_gpu(nv0, x0, nv1.pos, false, float3(0), false, float3(0), float3(0), false, float3(0), float3(0), nc1, da, db, dc, dd, de1, de2, dw1, dw2, dt) &&
                        mnee_eval_vertex_gpu(nv1, nv0.pos, x_l, is_dir, seed_wi, false, float3(0), float3(0), false, float3(0), float3(0), nc2, da, db, dc, dd, de1, de2, dw1, dw2, dt))
                    {
                        float nerr = max(length(nc1), length(nc2));
                        if (nerr < err * 1.35f || nerr < TOL || iter < 2u) { v0 = nv0; v1 = nv1; ok = true; break; }
                    }
                }
                beta *= 0.5f;
            }
            if (!ok) return;
        }
    }
    if (!converged) return;

    // 3. Evaluate final solid-angle Jacobian, Fresnel, Beer-Lambert, and bent-path visibility
    float3 wi0, wo_last, last_pos, last_gn, trans_thru;
    float d1, cos1_in, det_ul;
    if (k == 1u) {
        float2 c1; MneeMat2 a1, b1, c1b, dl; float ei, eo; float3 wi1, wo1;
        if (!mnee_eval_vertex_gpu(v0, x0, x_l, is_dir, seed_wi, false, float3(0), float3(0), false, float3(0), float3(0), c1, a1, b1, c1b, dl, ei, eo, wi1, wo1, d1)) return;
        if (length(c1) > TOL * 2.0f || dot(wi1, v0.n) * dot(wo1, v0.n) >= -1e-4f) return;
        MneeMat2 inv_a1;
        if (!mnee_inv(a1, inv_a1)) return;
        det_ul = abs(mnee_det(mnee_mul(inv_a1, dl)));
        float fr = fresnel_dielectric_gpu(clamp(abs(dot(wo1, v0.n)), 0.0f, 1.0f), eo, ei);
        if (fr >= 0.9999f) return;
        float esq = (ei / eo) * (ei / eo);
        trans_thru = v0.trans_col * ((1.0f - fr) * esq);
        if (v0.trans_depth > 1e-4f && ei > 1.01f) {
            trans_thru *= pow(v0.trans_col, float3(d1 / v0.trans_depth));
        }
        wi0 = -wi1;
        cos1_in = abs(dot(wi1, v0.n));
        wo_last = wo1;
        last_pos = v0.pos;
        last_gn = v0.gn;
    } else {
        float2 c1, c2; MneeMat2 a1, b1, c1b, dl1, a2, b2, c2b, dl2;
        float ei1, eo1, ei2, eo2, d12; float3 wi1, wo1, wi2, wo2;
        if (!mnee_eval_vertex_gpu(v0, x0, v1.pos, false, float3(0), false, float3(0), float3(0), true, v1.s, v1.t, c1, a1, b1, c1b, dl1, ei1, eo1, wi1, wo1, d1)) return;
        if (!mnee_eval_vertex_gpu(v1, v0.pos, x_l, is_dir, seed_wi, true, v0.s, v0.t, false, float3(0), float3(0), c2, a2, b2, c2b, dl2, ei2, eo2, wi2, wo2, d12)) return;
        if (max(length(c1), length(c2)) > TOL * 2.0f || dot(wi1, v0.n) * dot(wo1, v0.n) >= -1e-4f || dot(wi2, v1.n) * dot(wo2, v1.n) >= -1e-4f) return;
        MneeMat2 inv_a1, inv_s;
        if (!mnee_inv(a1, inv_a1)) return;
        if (!mnee_inv(mnee_sub(a2, mnee_mul(mnee_mul(c2b, inv_a1), b1)), inv_s)) return;
        det_ul = abs(mnee_det(mnee_mul(mnee_mul(inv_a1, b1), mnee_mul(inv_s, dl2))));
        float fr1 = fresnel_dielectric_gpu(clamp(abs(dot(wo1, v0.n)), 0.0f, 1.0f), eo1, ei1);
        float fr2 = fresnel_dielectric_gpu(clamp(abs(dot(wo2, v1.n)), 0.0f, 1.0f), eo2, ei2);
        if (fr1 >= 0.9999f || fr2 >= 0.9999f) return;
        float esq = ((ei1 / eo1) * (ei2 / eo2));
        esq *= esq;
        trans_thru = float3((1.0f - fr1) * (1.0f - fr2) * esq);
        if (v0.trans_depth > 1e-4f) {
            trans_thru *= pow(v0.trans_col, float3(d12 / v0.trans_depth));
        } else {
            trans_thru *= v0.trans_col;
        }
        wi0 = -wi1;
        cos1_in = abs(dot(wi1, v0.n));
        wo_last = wo2;
        last_pos = v1.pos;
        last_gn = v1.gn;
    }

    float ndl = dot(sp.n, wi0);
    if (ndl <= 1e-5f || !isfinite(det_ul) || det_ul <= 1e-12f) return;

    // 4. Visibility along bent refractive path
    if (d1 > 5e-4f && hw_occluded(accel, false, verts, tri_indices, tri_mats, instances, mats, descs, pixels, x0, wi0, 2e-4f, d1 - 3e-4f, MASK_ALL_SHADOW, FC_HAS_CURVES)) return;
    if (k == 2u) {
        float3 d12v = v1.pos - v0.pos;
        float d12 = length(d12v);
        if (d12 > 5e-4f && hw_occluded(accel, false, verts, tri_indices, tri_mats, instances, mats, descs, pixels, v0.pos + d12v * (2e-4f / d12), d12v / d12, 1e-4f, d12 - 4e-4f, MASK_ALL_SHADOW, FC_HAS_CURVES)) return;
    }
    float3 last_o = last_pos + last_gn * ((dot(wo_last, last_gn) >= 0.0f) ? 2e-4f : -2e-4f);
    float last_d = is_dir ? 1e6f : length(x_l - last_o);
    if (last_d > 5e-4f && hw_occluded(accel, false, verts, tri_indices, tri_mats, instances, mats, descs, pixels, last_o, wo_last, 2e-4f, last_d - 3e-4f, MASK_ALL_SHADOW, FC_HAS_CURVES)) return;

    float3 fd, fs;
    eval_bsdf_pbr_split(sp, wo_cam, wi0, fd, fs);
    float sa_jac = (cos1_in / max(d1 * d1, 1e-8f)) * det_ul;
    const float MAX_GAIN = 30.0f;
    float3 l_term;
    if (is_dir) {
        l_term = l.color_sy.xyz * (min(sa_jac, MAX_GAIN) / max(l_pick_pdf, 1e-6f));
    } else if (is_area) {
        float cos_l = max(dot(-wo_last, l.dir_power.xyz), 0.0f);
        if (cos_l <= 1e-5f) return;
        float area = (kind == 4) ? max(l.color_sy.w, 1e-6f) : max(l.up_sx.w * l.color_sy.w, 1e-6f);
        float d_ref = max(length(x_l - x0), 1e-4f);
        float jac = min(sa_jac, MAX_GAIN / (d_ref * d_ref));
        l_term = lrad_sampled * (area * cos_l * jac / max(l_pick_pdf, 1e-6f));
    } else {
        float spot_att = 1.0f;
        if (kind == 2) {
            float cs = dot(-wo_last, normalize(l.dir_power.xyz));
            float co = cos(l.color_sy.w * 0.5f);
            float ci = cos(l.color_sy.w * 0.5f * (1.0f - clamp(l.extra.x, 0.0f, 0.99f)));
            float t = clamp((cs - co) / max(ci - co, 1e-4f), 0.0f, 1.0f);
            spot_att = t * t;
        }
        if (spot_att <= 1e-5f) return;
        float d_ref = max(length(x_l - x0), 1e-4f);
        float jac = min(sa_jac, MAX_GAIN / (d_ref * d_ref));
        l_term = l.color_sy.xyz * (spot_att * jac / max(l_pick_pdf, 1e-6f));
    }
    float3 factor = trans_thru * l_term * ndl;
    out_diff = select(float3(0.0f), max(fd * factor, float3(0.0f)), isfinite(fd * factor));
    out_spec = select(float3(0.0f), max(fs * factor, float3(0.0f)), isfinite(fs * factor));
}

inline float3 generate_primary_dir(uint2 gid, thread const GpuFrameParams& fp, float2 u_pix, thread float3& out_o) {
    float w = float(fp.dims_spp_bounces.x);
    float h = float(fp.dims_spp_bounces.y);
    float sx = (float(gid.x) + u_pix.x - fp.shift_jit.z) / w;
    float sy = (float(gid.y) + u_pix.y - fp.shift_jit.w) / h;
    float ndc_x = 2.0f * sx - 1.0f + 2.0f * fp.shift_jit.x;
    float ndc_y = 1.0f - 2.0f * sy + 2.0f * fp.shift_jit.y;
    if (fp.opts.z != 0u) {
        float ortho_s = as_type<float>(fp.opts.w);
        float hw = ortho_s * 0.5f;
        float hh = hw * (h / max(w, 1.0f));
        out_o = fp.cam_pos_near.xyz + fp.cam_right_hw.xyz * (ndc_x * hw) + fp.cam_up_hh.xyz * (ndc_y * hh);
        return fp.cam_fwd_far.xyz;
    }
    out_o = fp.cam_pos_near.xyz;
    return normalize(fp.cam_fwd_far.xyz + fp.cam_right_hw.xyz * (ndc_x * fp.cam_right_hw.w) + fp.cam_up_hh.xyz * (ndc_y * fp.cam_up_hh.w));
}

inline float dispersed_ior(float ior, float dispersion, uint channel) {
    return max(1.0f, ior + (float(channel) - 1.0f) * (ior - 1.0f) * 0.025f * dispersion);
}

inline void sample_lens(thread const GpuFrameParams& fp, float2 sample_xy,
                        thread float3& origin, thread float3& dir) {
    float2 disk;
    if (fp.lens.z >= 3.0f) {
        float sector = sample_xy.x * fp.lens.z;
        float step = TAU / fp.lens.z;
        float angle = fp.lens.w + (floor(sector) - 0.5f) * step;
        float2 left = float2(cos(angle), sin(angle));
        float2 right = float2(cos(angle + step), sin(angle + step));
        disk = sqrt(fract(sector)) * mix(left, right, sample_xy.y);
    } else {
        float2 s = 2.0f * sample_xy - 1.0f;
        if (all(s == 0.0f)) return;
        bool horizontal = abs(s.x) > abs(s.y);
        float angle = horizontal ? (PI * 0.25f) * (s.y / s.x)
                                 : PI * 0.5f - (PI * 0.25f) * (s.x / s.y);
        disk = (horizontal ? s.x : s.y) * float2(cos(angle), sin(angle));
    }
    float3 focus = origin + dir * (fp.lens.y / max(dot(dir, fp.cam_fwd_far.xyz), 0.05f));
    origin += fp.lens.x * (fp.cam_right_hw.xyz * disk.x * fp.aperture_scale.x + fp.cam_up_hh.xyz * disk.y);
    dir = normalize(focus - origin);
}

// ── Light Sampling Helper ────────────────────────────────────────────────────
inline float3 area_radiance(GpuLight light, float3 direction,
                            device const GpuTexDesc* descs, device const uchar* pixels) {
    int id = int(light.profile.x);
    if (id < 0) return light.color_sy.xyz;
    float3 n = light.dir_power.xyz;
    float3 axis = abs(n.z) < 0.99f ? float3(0, 0, 1) : float3(1, 0, 0);
    float3 t = normalize(cross(n, axis));
    float u = atan2(dot(direction, cross(n, t)), dot(direction, t)) / TAU;
    float cos_l = saturate(dot(n, direction));
    float half_texel = 0.5f / float(descs[id].height);
    float v = clamp(1.0f - cos_l * cos_l, half_texel, 1.0f - half_texel);
    return sample_tex_bilinear(id, float2(u, v), descs, pixels).xyz * light.profile.y;
}

inline float eval_spread_shaping_gpu(float spread_rad, float cos_l) {
    if (spread_rad >= PI - 1e-4f) return 1.0f;
    float ratio = PI / clamp(spread_rad, 0.08f, PI);
    float p = max((ratio * ratio - 1.0f) * 1.5f, 0.0f);
    return 0.5f * (p + 2.0f) * pow(clamp(cos_l, 0.0f, 1.0f), p);
}

inline float eval_rect_shaping_gpu(GpuLight l, float u_norm, float v_norm, float cos_l) {
    float ang = eval_spread_shaping_gpu(l.shape.y, cos_l);
    float f = clamp(l.shape.x, 0.0f, 0.98f);
    if (f <= 1e-4f) return ang;
    float rx = clamp((1.0f - abs(u_norm)) / f, 0.0f, 1.0f);
    float ry = clamp((1.0f - abs(v_norm)) / f, 0.0f, 1.0f);
    float wx = rx * rx * (3.0f - 2.0f * rx);
    float wy = ry * ry * (3.0f - 2.0f * ry);
    float mean_1d = max(1.0f - 0.5f * f, 0.05f);
    return ang * (wx * wy) / (mean_1d * mean_1d);
}

inline float eval_disk_shaping_gpu(GpuLight l, float r_norm, float cos_l) {
    float ang = eval_spread_shaping_gpu(l.shape.y, cos_l);
    float f = clamp(l.shape.x, 0.0f, 0.98f);
    if (f <= 1e-4f) return ang;
    float rt = clamp((1.0f - clamp(r_norm, 0.0f, 1.0f)) / f, 0.0f, 1.0f);
    float wr = rt * rt * (3.0f - 2.0f * rt);
    float mean_d = max(1.0f - f + 0.3f * f * f, 0.05f);
    return ang * wr / mean_d;
}

inline bool light_illuminates_gpu(GpuLight l, uint obj_id, device const uint2* obj_link_masks) {
    if (!FC_HAS_LIGHT_LINK) return true;
    uint lmask = as_type<uint>(l.shape.z);
    if (lmask == 0xFFFFFFFFu) return true;
    return (lmask & obj_link_masks[obj_id].x) != 0u;
}

// BSDF rays can reach a native area light even when it has no mesh in the BVH.
inline bool intersect_area_lights(device const GpuLight* lights, uint count, float3 o, float3 d,
                                  float t_min, thread float& t_max, thread float3& radiance, thread float& pdf,
                                  device const GpuTexDesc* descs, device const uchar* pixels, bool primary,
                                  uint last_hit_oid, device const uint2* obj_link_masks, thread uint& hit_li) {
    bool found = false;
    hit_li = 0u;
    for (uint i = 0; i < count; ++i) {
        GpuLight l = lights[i];
        if ((primary && !bool(l.profile.z)) || (l.pos_kind.w != 3.0f && l.pos_kind.w != 4.0f)) continue;
        if (FC_HAS_LIGHT_LINK && !primary && last_hit_oid != 0u && !light_illuminates_gpu(l, last_hit_oid, obj_link_masks)) continue;
        float cos_l = -dot(d, l.dir_power.xyz);
        if (cos_l <= 1e-5f) continue;
        float t = dot(o - l.pos_kind.xyz, l.dir_power.xyz) / cos_l;
        if (t <= t_min || t >= t_max) continue;
        float3 v = o + t * d - l.pos_kind.xyz;
        float2 uv = float2(dot(v, l.up_sx.xyz), dot(v, l.extra.xyz));
        float area;
        float shape_mul = 1.0f;
        if (l.pos_kind.w == 3.0f) {
            if (any(abs(uv) > 0.5f * float2(l.up_sx.w, l.color_sy.w))) continue;
            area = l.up_sx.w * l.color_sy.w;
            shape_mul = eval_rect_shaping_gpu(l, uv.x / max(0.5f * l.up_sx.w, 1e-5f), uv.y / max(0.5f * l.color_sy.w, 1e-5f), cos_l);
        } else {
            if (dot(uv, uv) > l.up_sx.w * l.up_sx.w) continue;
            area = l.color_sy.w;
            shape_mul = eval_disk_shaping_gpu(l, length(uv) / max(l.up_sx.w, 1e-5f), cos_l);
        }
        t_max = t;
        radiance = area_radiance(l, -d, descs, pixels) * shape_mul;
        pdf = (t * t * l.cdf_info.x) / max(area * cos_l, 1e-6f);
        hit_li = i;
        found = true;
    }
    return found;
}

inline uint pick_light_cdf(device const GpuLight* lights, uint n_lights, float u) {
    if (n_lights <= 1u) return 0u;
    uint lo = 0u, hi = n_lights - 1u;
    while (lo < hi) {
        uint mid = (lo + hi) >> 1u;
        if (lights[mid].cdf_info.y < u) lo = mid + 1u; else hi = mid;
    }
    return lo;
}

inline float light_proxy_weight(GpuLight l, float3 pos, float3 n) {
    int kind = int(l.pos_kind.w + 0.5f);
    float pick_p = max(l.cdf_info.x, 1e-6f);
    float col_l = max(luma(l.color_sy.xyz), 1e-5f);
    if (kind == 0) {
        float ndl = max(dot(n, normalize(-l.dir_power.xyz)), 0.02f);
        return (col_l * ndl) / pick_p;
    }
    float3 to_l = l.pos_kind.xyz - pos;
    float d2 = max(dot(to_l, to_l), 1e-4f);
    float inv_d = rsqrt(d2);
    float3 dir = to_l * inv_d;
    if (kind <= 2) {
        float ndl = max(dot(n, dir), 0.02f);
        return (col_l * ndl) / ((d2 + l.profile.w) * pick_p);
    }
    float area = (kind == 4) ? max(l.color_sy.w, 1e-4f) : max(l.up_sx.w * l.color_sy.w, 1e-4f);
    float ndl = max(dot(n, dir), 0.08f);
    float cos_l = max(dot(-dir, l.dir_power.xyz), 0.05f);
    return (col_l * area * ndl * cos_l) / ((d2 + area) * pick_p);
}

inline float light_proxy_weight_omni(GpuLight l, float3 pos) {
    int kind = int(l.pos_kind.w + 0.5f);
    float pick_p = max(l.cdf_info.x, 1e-6f);
    float col_l = max(luma(l.color_sy.xyz), 1e-5f);
    if (kind == 0) {
        return col_l / pick_p;
    }
    float3 to_l = l.pos_kind.xyz - pos;
    float d2 = max(dot(to_l, to_l), 1e-4f);
    if (kind <= 2) {
        return col_l / ((d2 + l.profile.w) * pick_p);
    }
    float area = (kind == 4) ? max(l.color_sy.w, 1e-4f) : max(l.up_sx.w * l.color_sy.w, 1e-4f);
    float3 dir = to_l * rsqrt(d2);
    float cos_l = max(dot(-dir, l.dir_power.xyz), 0.05f);
    return (col_l * area * cos_l) / ((d2 + area) * pick_p);
}

// Raw proxy irradiance (without `/ pick_p`) for exact deterministic all-light enumeration (n_lights <= 8).
inline float light_proxy_target(GpuLight l, float3 pos, float3 n, bool omni) {
    int kind = int(l.pos_kind.w + 0.5f);
    float col_l = max(luma(l.color_sy.xyz), 1e-5f);
    if (kind == 0) {
        float ndl = omni ? 1.0f : max(dot(n, normalize(-l.dir_power.xyz)), 0.01f);
        return col_l * ndl;
    }
    float3 to_l = l.pos_kind.xyz - pos;
    float d2 = max(dot(to_l, to_l), 1e-4f);
    float inv_d = rsqrt(d2);
    float3 dir = to_l * inv_d;
    if (kind <= 2) {
        float ndl = omni ? 1.0f : max(dot(n, dir), 0.01f);
        return (col_l * ndl) / (d2 + l.profile.w);
    }
    float area = (kind == 4) ? max(l.color_sy.w, 1e-4f) : max(l.up_sx.w * l.color_sy.w, 1e-4f);
    float ndl = omni ? 1.0f : max(dot(n, dir), 0.015f);
    float cos_l = max(dot(-dir, l.dir_power.xyz), 0.02f);
    return (col_l * area * ndl * cos_l) / (d2 + area);
}

// Unbiased light selector:
// - For n_lights <= 8, deterministically evaluates EVERY light (zero missed lights, zero wasted
//   unlinked picks, exact MIS parity via `ris_mul = (cdf_i * w_sum) / w_i`).
// - For n_lights > 8, falls back to 4-candidate CDF RIS at bounce 0 and CDF otherwise.
inline bool select_light_ris_gpu(
    device const GpuLight* lights,
    uint n_lights,
    uint bounce,
    float3 pos,
    float3 n,
    bool omni,
    uint obj_id,
    device const uint2* obj_link_masks,
    thread uint& rng,
    thread uint& out_li,
    thread float& out_ris_mul
) {
    if (n_lights == 0u) return false;
    if (n_lights <= 8u) {
        uint li = 0u;
        float win_w = 0.0f;
        float w_sum = 0.0f;
        for (uint c = 0u; c < n_lights; ++c) {
            if (!light_illuminates_gpu(lights[c], obj_id, obj_link_masks)) continue;
            float cw = light_proxy_target(lights[c], pos, n, omni);
            w_sum += cw;
            if (w_sum > 0.0f && rng_f32(rng) * w_sum <= cw) {
                li = c;
                win_w = cw;
            }
        }
        if (win_w <= 1e-12f || w_sum <= 1e-12f) return false;
        out_li = li;
        out_ris_mul = (lights[li].cdf_info.x * w_sum) / win_w;
        return true;
    }
    uint li = pick_light_cdf(lights, n_lights, rng_f32(rng));
    float ris_mul = 1.0f;
    if (bounce == 0u) {
        float win_w = light_illuminates_gpu(lights[li], obj_id, obj_link_masks)
            ? (omni ? light_proxy_weight_omni(lights[li], pos) : light_proxy_weight(lights[li], pos, n))
            : 0.0f;
        float w_sum = win_w;
        for (uint c_i = 1u; c_i < 4u; ++c_i) {
            uint cand = pick_light_cdf(lights, n_lights, rng_f32(rng));
            float cw = light_illuminates_gpu(lights[cand], obj_id, obj_link_masks)
                ? (omni ? light_proxy_weight_omni(lights[cand], pos) : light_proxy_weight(lights[cand], pos, n))
                : 0.0f;
            w_sum += cw;
            if (w_sum > 0.0f && rng_f32(rng) * w_sum <= cw) {
                li = cand;
                win_w = cw;
            }
        }
        if (win_w > 1e-9f) {
            ris_mul = (w_sum * 0.25f) / win_w;
        }
    }
    if (!light_illuminates_gpu(lights[li], obj_id, obj_link_masks)) return false;
    out_li = li;
    out_ris_mul = ris_mul;
    return true;
}

inline float3 shadow_transmittance(instance_acceleration_structure accel, uint flags,
                                   device const GpuVertex* verts, device const uint* tri_indices,
                                   device const uint* tri_mats, device const GpuInstance* instances,
                                   device const GpuMaterial* mats,
                                   device const GpuTexDesc* descs, device const uchar* pixels,
                                   float3 o, float3 d, float max_t,
                                   uint shadow_link_mask, device const uint2* obj_link_masks) {
    bool masked = (flags & 2u) != 0u;
    if (FC_HAS_LIGHT_LINK && shadow_link_mask != 0xFFFFFFFFu) {
        float3 transmission = float3(1.0f);
        float min_t = 1e-4f;
        for (uint step = 0u; step < 16u; ++step) {
            HitInfo hit;
            if (!hw_closest(accel, masked, verts, tri_indices, tri_mats, instances, mats, descs, pixels, o, d, min_t, max_t, hit, true, MASK_ALL_SHADOW, FC_HAS_CURVES)) {
                return transmission;
            }
            GpuInstance inst = instances[hit.inst_id];
            bool is_static = (inst.meta.y & 16u) != 0u;
            uint tri_off = as_type<uint>(inst.nrm_r1.w);
            uint packed_oid = is_static ? instances[tri_mats[tri_off + hit.prim_id] >> 16u].meta.x : inst.meta.x;
            uint hit_oid = packed_oid & 0x3FFFFFFFu;
            if ((shadow_link_mask & obj_link_masks[hit_oid].y) == 0u) {
                min_t = hit.t + 2e-4f;
                if (min_t >= max_t) return transmission;
                continue;
            }
            if ((flags & 1u) != 0u && (inst.meta.y & 8u) != 0u) {
                GpuMaterial m = mats[resolve_mat_idx(inst, hit.prim_id, tri_mats)];
                if (m.trans_col_w.w > 0.3f) {
                    if (FC_HAS_CAUSTICS && ((as_type<uint>(m.tex_ids_b.w) & (1u << 17)) != 0u) && m.spec_rough_ior_w.x <= 0.15f) {
                        return float3(0.0f);
                    }
                    transmission *= m.trans_col_w.xyz * (0.88f * m.trans_col_w.w);
                    if (all(transmission < 0.02f)) return float3(0.0f);
                    min_t = hit.t + 2e-4f;
                    if (min_t >= max_t) return transmission;
                    continue;
                }
            }
            return float3(0.0f);
        }
        return float3(0.0f);
    }
    if ((flags & 1u) == 0u) {
        return hw_occluded(accel, masked, verts, tri_indices, tri_mats, instances, mats, descs, pixels, o, d, 1e-4f, max_t, MASK_ALL_SHADOW, FC_HAS_CURVES) ? 0.0f : 1.0f;
    }
    // Stage 1: Fast any-hit reject against pure opaque blockers, hair strands, and camera-invisible flag cards.
    if (hw_occluded(accel, false, verts, tri_indices, tri_mats, instances, mats, descs, pixels, o, d, 1e-4f, max_t, MASK_OPAQUE_SHADOW | MASK_FLAG_SHADOW | MASK_HAIR, FC_HAS_CURVES)) {
        return float3(0.0f);
    }
    // Stage 2: Only traverse transmissive (and alpha-masked) instances if no opaque blocker hit.
    uint rem_mask = MASK_TRANS_SHADOW | (masked ? MASK_ALPHA_SHADOW : 0u);
    float3 transmission = 1.0f;
    float min_t = 1e-4f;
    for (uint step = 0u; step < 8u; ++step) {
        HitInfo hit;
        if (!hw_closest(accel, masked, verts, tri_indices, tri_mats, instances, mats, descs, pixels, o, d, min_t, max_t, hit, true, rem_mask)) return transmission;
        GpuInstance inst = instances[hit.inst_id];
        if ((inst.meta.y & 8u) == 0u) return float3(0.0f);
        GpuMaterial m = mats[resolve_mat_idx(inst, hit.prim_id, tri_mats)];
        if (m.trans_col_w.w <= 0.3f) return float3(0.0f);
        // Smooth refractive caustic casters block straight-line shadows (MNEE resolves the bent path).
        if (FC_HAS_CAUSTICS && ((as_type<uint>(m.tex_ids_b.w) & (1u << 17)) != 0u) && m.spec_rough_ior_w.x <= 0.15f) {
            return float3(0.0f);
        }
        transmission *= m.trans_col_w.xyz * (0.88f * m.trans_col_w.w);
        if (all(transmission < 0.02f)) return float3(0.0f);
        min_t = hit.t + 2e-4f;
        if (min_t >= max_t) return transmission;
    }
    return float3(0.0f);
}

inline bool sample_gpu_light(
    GpuLight l,
    float3 pos,
    float2 u,
    thread float3& wi,
    thread float& dist,
    thread float3& rad,
    thread float& pdf,
    thread bool& is_delta, device const GpuTexDesc* descs, device const uchar* pixels
) {
    int kind = int(l.pos_kind.w + 0.5f);
    if (kind == 0) { // Sun
        float3 to_sun = normalize(-l.dir_power.xyz);
        float ang = l.extra.x * 0.5f;
        float3 t, b;
        make_onb(to_sun, t, b);
        float r = sqrt(u.x) * sin(ang);
        float phi = u.y * TAU;
        wi = normalize(to_sun + t * (r * cos(phi)) + b * (r * sin(phi)));
        dist = 1e6f;
        rad = l.color_sy.xyz;
        pdf = 1.0f;
        is_delta = true;
        return true;
    } else if (kind == 1) { // Point
        float z = 1.0f - 2.0f*u.x;
        float r = sqrt(max(0.0f, 1.0f-z*z));
        float3 offset = l.up_sx.w * float3(r*cos(TAU*u.y), r*sin(TAU*u.y), z);
        float3 to_l = l.pos_kind.xyz + offset - pos;
        float d2 = max(dot(to_l, to_l), 1e-6f);
        dist = sqrt(d2);
        wi = to_l / dist;
        rad = l.color_sy.xyz / (d2 + l.profile.w);
        pdf = 1.0f;
        is_delta = true;
        return true;
    } else if (kind == 2) { // Spot
        float z = 1.0f - 2.0f*u.x;
        float r = sqrt(max(0.0f, 1.0f-z*z));
        float3 offset = l.up_sx.w * float3(r*cos(TAU*u.y), r*sin(TAU*u.y), z);
        float3 to_l = l.pos_kind.xyz + offset - pos;
        float d2 = max(dot(to_l, to_l), 1e-6f);
        dist = sqrt(d2);
        wi = to_l / dist;
        float cs = dot(-wi, normalize(l.dir_power.xyz));
        float co = cos(l.color_sy.w * 0.5f);
        float ci = cos(l.color_sy.w * 0.5f * (1.0f - clamp(l.extra.x, 0.0f, 0.99f)));
        float att = clamp((cs - co) / max(ci - co, 1e-4f), 0.0f, 1.0f);
        if (att <= 0.0f) return false;
        rad = (l.color_sy.xyz / (d2 + l.profile.w)) * (att * att);
        pdf = 1.0f;
        is_delta = true;
        return true;
    } else if (kind == 3 || kind == 5) { // AreaRect or emissive quad
        float3 lr = l.up_sx.xyz;
        float3 lu = l.extra.xyz;
        float3 ln = l.dir_power.xyz;
        float sx = l.up_sx.w, sy = l.color_sy.w;
        float3 lp = l.pos_kind.xyz + lr * ((u.x - 0.5f) * sx) + lu * ((u.y - 0.5f) * sy);
        float3 to_l = lp - pos;
        float d2 = max(dot(to_l, to_l), 1e-6f);
        dist = sqrt(d2);
        wi = to_l / dist;
        float cos_l = dot(-wi, ln);
        if (cos_l <= 1e-5f) return false;
        float area = max(sx * sy, 1e-6f);
        pdf = max(d2 / (area * cos_l), 1e-6f);
        float shape_mul = eval_rect_shaping_gpu(l, 2.0f * u.x - 1.0f, 2.0f * u.y - 1.0f, cos_l);
        rad = area_radiance(l, -wi, descs, pixels) * (shape_mul * d2 / (d2 + l.profile.w));
        is_delta = false;
        return true;
    } else { // AreaDisk
        float3 lr = l.up_sx.xyz;
        float3 lu = l.extra.xyz;
        float3 ln = l.dir_power.xyz;
        float rad_d = l.up_sx.w;
        float r_norm = sqrt(u.x);
        float r = r_norm * rad_d;
        float phi = u.y * TAU;
        float3 lp = l.pos_kind.xyz + lr * (r * cos(phi)) + lu * (r * sin(phi));
        float3 to_l = lp - pos;
        float d2 = max(dot(to_l, to_l), 1e-6f);
        dist = sqrt(d2);
        wi = to_l / dist;
        float cos_l = dot(-wi, ln);
        if (cos_l <= 1e-5f) return false;
        float area = max(l.color_sy.w, 1e-6f);
        pdf = max(d2 / (area * cos_l), 1e-6f);
        float shape_mul = eval_disk_shaping_gpu(l, r_norm, cos_l);
        rad = l.color_sy.xyz * (shape_mul * d2 / (d2 + l.profile.w));
        is_delta = false;
        return true;
    }
}

// ── KERNEL 1: GPU Real-Time Mode (Metal 3 Hardware BVH + Soft Shadows + RTAO + MS-IBL + Exact MVs) ──
inline float2 project_prev_mv(float3 pos, uint2 gid, thread const GpuFrameParams& fp) {
    float w = float(fp.dims_spp_bounces.x);
    float h = float(fp.dims_spp_bounces.y);
    float2 curr_uv = (float2(gid) + 0.5f) / float2(w, h);
    float3 rel = pos - fp.prev_pos_taa.xyz;
    float pz = dot(rel, fp.prev_fwd_still.xyz);
    if (pz <= 1e-4f) return float2(0.0f);
    float ndc_x = dot(rel, fp.prev_right_hw.xyz) / (pz * max(fp.prev_right_hw.w, 1e-5f));
    float ndc_y = dot(rel, fp.prev_up_hh.xyz) / (pz * max(fp.prev_up_hh.w, 1e-5f));
    float2 prev_uv = float2(0.5f * (ndc_x + 1.0f), 0.5f * (1.0f - ndc_y));
    return (prev_uv - curr_uv) * float2(w, h);
}

inline float2 vogel_light_uv(int kind, uint s, uint n, float ign1, float ign2) {
    if (kind == 3 || kind == 5) {
        // R2 quasi-random blue-noise stratification for rectangular area lights
        return fract(float2(ign1, ign2) + float(s) * float2(0.754877666f, 0.569840291f));
    }
    // Golden-angle Vogel disk / Fibonacci sphere for radial lights (sun, point, spot, disk)
    float r_sq = (float(s) + 0.5f) / float(max(n, 1u));
    float phi = fract(ign1 + float(s) * 0.381966011f);
    return float2(r_sq, phi);
}

inline float light_soft_radius(GpuLight l) {
    int kind = int(l.pos_kind.w + 0.5f);
    if (kind == 0) return sin(l.extra.x * 0.5f); // sun half-angle sine
    if (kind == 1 || kind == 2 || kind == 4) return l.up_sx.w; // sphere or disk radius (m)
    return 0.5f * sqrt(l.up_sx.w * l.up_sx.w + l.color_sy.w * l.color_sy.w); // rect half-diagonal (m)
}

// ── World Participating Media (Homogeneous / Exponential Height Fog, Henyey-Greenstein, God Rays) ──
inline float vol_density_at(float z, device const GpuEnvHeader& eh) {
    float d0 = eh.vol_sigma.w;
    float k = eh.vol_params.z;
    if (k <= 1e-5f) return d0;
    float h = max(z - eh.vol_params.w, 0.0f);
    return d0 * exp(-k * h);
}

inline float vol_optical_depth_above(float z_start, float z_end, float len, float d0, float k, float z0) {
    float dz_k = k * (z_end - z_start);
    if (abs(dz_k) < 1e-4f) {
        float zm = 0.5f * (z_start + z_end);
        return d0 * exp(-k * max(zm - z0, 0.0f)) * len;
    }
    float ea = exp(-k * max(z_start - z0, 0.0f));
    float eb = exp(-k * max(z_end - z0, 0.0f));
    return d0 * len * (ea - eb) / dz_k;
}

inline float vol_optical_depth(float3 o, float3 d, float t, device const GpuEnvHeader& eh) {
    float d0 = eh.vol_sigma.w;
    if (d0 <= 1e-6f || t <= 0.0f) return 0.0f;
    float k = eh.vol_params.z;
    if (k <= 1e-5f) return d0 * t;
    float z0 = eh.vol_params.w;
    float za = o.z;
    float zb = o.z + d.z * t;
    if (za <= z0 && zb <= z0) return d0 * t;
    if (za >= z0 && zb >= z0) return vol_optical_depth_above(za, zb, t, d0, k, z0);
    float t_cross = clamp((z0 - za) / d.z, 0.0f, t);
    if (za < z0) {
        return d0 * t_cross + vol_optical_depth_above(z0, zb, t - t_cross, d0, k, z0);
    }
    return vol_optical_depth_above(za, z0, t_cross, d0, k, z0) + d0 * (t - t_cross);
}

inline float vol_invert_above(float z_start, float dz, float target_tau, float max_len, float d0, float k, float z0) {
    float rho_a = d0 * exp(-k * max(z_start - z0, 0.0f));
    if (rho_a <= 1e-9f) return max_len;
    float kd = k * dz;
    if (abs(kd) < 1e-5f) return clamp(target_tau / rho_a, 1e-5f, max_len);
    float arg = max(1.0f - target_tau * kd / rho_a, 1e-7f);
    return clamp(-log(arg) / kd, 1e-5f, max_len);
}

inline bool vol_sample_free_flight(
    float3 o,
    float3 d,
    float t_seg,
    float u,
    device const GpuEnvHeader& eh,
    thread float& t_vol
) {
    float d0 = eh.vol_sigma.w;
    if (d0 <= 1e-6f || t_seg <= 1e-6f) return false;
    float xi = -log(max(1.0f - clamp(u, 0.0f, 0.999999f), 1e-7f));
    float tau_tot = vol_optical_depth(o, d, t_seg, eh);
    if (xi >= tau_tot) return false;
    float k = eh.vol_params.z;
    if (k <= 1e-5f) {
        t_vol = clamp(xi / d0, 1e-5f, t_seg);
        return true;
    }
    float z0 = eh.vol_params.w;
    float za = o.z;
    float zb = o.z + d.z * t_seg;
    float tv;
    if (za <= z0 && zb <= z0) {
        tv = xi / d0;
    } else if (za >= z0 && zb >= z0) {
        tv = vol_invert_above(za, d.z, xi, t_seg, d0, k, z0);
    } else {
        float t_cross = clamp((z0 - za) / d.z, 0.0f, t_seg);
        if (za < z0) {
            float tau1 = d0 * t_cross;
            tv = (xi <= tau1)
                ? (xi / d0)
                : (t_cross + vol_invert_above(z0, d.z, xi - tau1, t_seg - t_cross, d0, k, z0));
        } else {
            float tau1 = vol_optical_depth_above(za, z0, t_cross, d0, k, z0);
            tv = (xi <= tau1)
                ? vol_invert_above(za, d.z, xi, t_cross, d0, k, z0)
                : (t_cross + (xi - tau1) / d0);
        }
    }
    t_vol = clamp(tv, 1e-5f, t_seg);
    return true;
}

inline bool vol_sample_truncated(
    float3 o,
    float3 d,
    float t_seg,
    float u,
    device const GpuEnvHeader& eh,
    thread float& t_vol,
    thread float& out_tr
) {
    float d0 = eh.vol_sigma.w;
    if (d0 <= 1e-6f || t_seg <= 1e-6f) {
        out_tr = 1.0f;
        return false;
    }
    float tau_tot = vol_optical_depth(o, d, t_seg, eh);
    out_tr = exp(-tau_tot);
    float scatter_prob = 1.0f - out_tr;
    if (scatter_prob <= 1e-6f) return false;
    // Sample truncated exponential conditioned on scattering in [0, t_seg]
    float u_eff = clamp(u, 0.0f, 0.999999f) * scatter_prob;
    return vol_sample_free_flight(o, d, t_seg, u_eff, eh, t_vol);
}

inline float vol_eval_hg(float cos_theta, float g) {
    float gc = clamp(g, -0.95f, 0.95f);
    float g2 = gc * gc;
    float denom = max(1.0f + g2 - 2.0f * gc * clamp(cos_theta, -1.0f, 1.0f), 1e-5f);
    return (1.0f - g2) / (4.0f * PI * denom * sqrt(denom));
}

inline float3 vol_sample_hg(float3 ray_d, float g, float2 u) {
    float gc = clamp(g, -0.95f, 0.95f);
    float cos_t;
    if (abs(gc) < 1e-3f) {
        cos_t = 1.0f - 2.0f * u.x;
    } else {
        float s = (1.0f - gc * gc) / max(1.0f - gc + 2.0f * gc * u.x, 1e-5f);
        cos_t = clamp((1.0f + gc * gc - s * s) / (2.0f * gc), -1.0f, 1.0f);
    }
    float sin_t = sqrt(max(1.0f - cos_t * cos_t, 0.0f));
    float phi = TAU * u.y;
    float3 t_b, b_b;
    make_onb(ray_d, t_b, b_b);
    return normalize(t_b * (sin_t * cos(phi)) + b_b * (sin_t * sin(phi)) + ray_d * cos_t);
}

inline float3 vol_raymarch_single_scatter(
    instance_acceleration_structure accel,
    bool has_mask,
    device const GpuVertex* verts,
    device const uint* tri_indices,
    device const uint* tri_mats,
    device const GpuInstance* instances,
    device const GpuMaterial* mats,
    device const GpuTexDesc* tex_descs,
    device const uchar* tex_pixels,
    device const GpuLight* lights,
    uint n_lights,
    device const GpuEnvHeader& eh,
    float3 ray_o,
    float3 ray_d,
    float t_march,
    float ign_jit,
    thread uint& rng,
    thread float& out_tr,
    bool all_lights_det = false,
    bool allow_curves = false
) {
    float max_d = eh.vol_params.y;
    float t_end = min(t_march, max_d);
    if (eh.vol_sigma.w <= 1e-6f || t_end <= 1e-4f) {
        out_tr = 1.0f;
        return float3(0.0f);
    }
    float3 albedo = eh.vol_sigma.xyz;
    float d0 = eh.vol_sigma.w;
    float g = eh.vol_params.x;
    float3 emit_base = eh.vol_emit.xyz;
    float3 env_amb = eval_env_sh(ray_d, eh) * (0.25f * INV_PI);

    const uint N_STEPS = 16u;
    float inv_n = 1.0f / float(N_STEPS);
    float tr = 1.0f;
    float3 inscatter = float3(0.0f);
    bool full_vol = all_lights_det || (n_lights <= 8u);
    uint light_n = full_vol ? n_lights : 8u;
    float prev_t = 0.0f;

    for (uint s = 0u; s < N_STEPS; ++s) {
        // Quadratic-biased step spacing gives dense shafts near camera/windows & smooth far haze
        float u1 = float(s + 1u) * inv_n;
        float next_t = t_end * (u1 * sqrt(u1));
        float dt = next_t - prev_t;
        float t_mid = prev_t + dt * ign_jit;
        prev_t = next_t;
        if (dt <= 1e-5f) continue;

        float3 p = ray_o + ray_d * t_mid;
        float rho = vol_density_at(p.z, eh);
        if (rho <= 1e-7f) continue;

        float step_tau = rho * dt;
        float tr_mid = tr * exp(-0.5f * step_tau);
        float3 l_sum = env_amb;

        for (uint ti = 0u; ti < light_n; ++ti) {
            uint li = full_vol ? ti : pick_light_cdf(lights, n_lights, rng_f32(rng));
            float w_pick = full_vol ? 1.0f : (1.0f / max(float(light_n) * lights[li].cdf_info.x, 1e-5f));
            float3 wi, lrad;
            float ldist, lpdf;
            bool is_d;
            if (sample_gpu_light(lights[li], p, float2(0.5f, 0.5f), wi, ldist, lrad, lpdf, is_d, tex_descs, tex_pixels)) {
                float phase = vol_eval_hg(dot(ray_d, wi), g);
                float3 unocc = lrad * (phase * w_pick / max(lpdf, 1e-5f));
                if (max(max(unocc.x, unocc.y), unocc.z) > 1e-4f) {
                    if (!hw_occluded(accel, has_mask, verts, tri_indices, tri_mats, instances, mats, tex_descs, tex_pixels, p, wi, 1e-3f, ldist - 1e-3f, MASK_ALL_SHADOW, allow_curves)) {
                        float l_tr = exp(-vol_optical_depth(p, wi, min(ldist, max_d), eh));
                        l_sum += unocc * l_tr;
                    }
                }
            }
        }

        float3 emit_local = emit_base * (rho / max(d0, 1e-6f));
        inscatter += tr_mid * (albedo * (rho * l_sum) + emit_local) * dt;
        tr *= exp(-step_tau);
        if (tr < 1e-3f) break;
    }

    out_tr = exp(-vol_optical_depth(ray_o, ray_d, t_end, eh));
    return inscatter;
}

kernel void kernel_realtime(
    instance_acceleration_structure accel [[buffer(0)]],
    device const GpuVertex* verts [[buffer(1)]],
    device const uint* tri_indices [[buffer(2)]],
    device const uint* tri_mats [[buffer(3)]],
    device const GpuInstance* instances [[buffer(4)]],
    device const GpuMaterial* mats [[buffer(5)]],
    device const GpuTexDesc* tex_descs [[buffer(6)]],
    device const uchar* tex_pixels [[buffer(7)]],
    device const GpuLight* lights [[buffer(8)]],
    device const GpuEnvHeader* env_hdr [[buffer(9)]],
    device const float4* env_pix [[buffer(10)]],
    device const GpuFrameParams* fp_ptr [[buffer(11)]],
    device GpuPixelOut* out_buf [[buffer(12)]],
    device float4* history_hdr [[buffer(13)]],
    device float2* mv_buf [[buffer(14)]],
    device const uint4* shader_ops [[buffer(15)]],
    device half4* shadow_vis_out [[buffer(16)]],
    device half4* direct_unocc_out [[buffer(17)]],
    uint2 gid [[thread_position_in_grid]]
) {
    GpuFrameParams fp = *fp_ptr;
    uint w = fp.dims_spp_bounces.x, h = fp.dims_spp_bounces.y;
    if (gid.x >= w || gid.y >= h) return;
    uint idx = gid.y * w + gid.x;

    uint rng = (gid.x * 1973u ^ gid.y * 9277u ^ (fp.flags_seed.w * 26699u + fp.flags_seed.z * 911u)) | 1u;
    float3 ray_o;
    float3 ray_d = generate_primary_dir(gid, fp, float2(0.5f, 0.5f), ray_o);

    // Screen-space Interleaved Gradient Noise (IGN) with temporal frame offset for blue-noise soft shadows, RTAO, and god rays
    float frame_f = float(fp.flags_seed.w & 31u);
    float ign = fract(52.9829189f * fract(0.06711056f * float(gid.x) + 0.00583715f * float(gid.y) + 0.137f * frame_f));
    float ign2 = fract(52.9829189f * fract(0.06711056f * float(gid.x + 17u) + 0.00583715f * float(gid.y + 31u) + 0.293f * frame_f));

    HitInfo hit;
    GpuPixelOut po;
    bool has_mask = (fp.opts.x & 2u) != 0u;
    bool all_lights_det = (fp.opts.x & 8u) != 0u;
    bool low_noise = (fp.opts.x & 16u) != 0u;
    bool has_curves = (fp.opts.x & 64u) != 0u;
    bool vol_all_lights = all_lights_det || low_noise;
    uint n_lights = fp.flags_seed.y;
    // Thin alpha-blended transparent layers (glTF alphaMode=BLEND, LOBE_ALPHA_BLEND = 1 << 11 = 2048u):
    // Composite glossy Fresnel reflection + base tint across up to 4 transparent layers while tracing
    // straight through to the opaque surface behind (e.g., OLED dial face behind sapphire glass).
    float3 blend_accum = float3(0.0f);
    float blend_tr = 1.0f;
    float3 cur_o = ray_o;
    float cur_tmin = fp.cam_pos_near.w;
    float total_t = 0.0f;
    bool hit_opaque = false;
    for (int bl = 0; bl < 5; ++bl) {
        if (!hw_closest(accel, has_mask, verts, tri_indices, tri_mats, instances, mats, tex_descs, tex_pixels, cur_o, ray_d, cur_tmin, fp.cam_fwd_far.w - total_t, hit, false, MASK_ALL_VISIBLE, has_curves)) {
            break;
        }
        uint hmat_idx = resolve_mat_idx(instances[hit.inst_id], hit.prim_id, tri_mats);
        GpuMaterial hm = mats[hmat_idx];
        uint hflags = as_type<uint>(hm.tex_ids_b.w);
        bool is_blend = ((hflags & 2048u) != 0u) && (hm.alpha_uv_rot.x < 0.985f);
        if (!is_blend || bl == 4) {
            hit_opaque = true;
            break;
        }
        Surface bsp = resolve_surface(hit, cur_o, ray_d, verts, tri_indices, tri_mats, instances, mats, tex_descs, tex_pixels, shader_ops, 0u, has_curves);
        float a = clamp(hm.alpha_uv_rot.x, 0.0f, 1.0f);
        float3 bwo = normalize(-ray_d);
        float bnov = clamp(dot(bsp.n, bwo), 0.01f, 1.0f);
        float bf0 = pow((bsp.ior - 1.0f) / (bsp.ior + 1.0f), 2.0f) * bsp.spec_w;
        float3 br_dir = normalize(reflect(-bwo, bsp.n));
        float3 b_spec = eval_env_mip(br_dir, bsp.roughness, *env_hdr, env_pix) * env_brdf_approx(float3(bf0), bsp.roughness, bnov);
        float3 b_diff = eval_env_sh(bsp.n, *env_hdr) * bsp.base_color * INV_PI;
        float diff_w = (a < 0.25f && bsp.metalness < 0.05f) ? (a * a) : a;
        blend_accum += blend_tr * (b_spec + diff_w * b_diff + bsp.emission);
        blend_tr *= (1.0f - a);
        total_t += hit.t;
        cur_o = bsp.pos + ray_d * 2e-4f;
        cur_tmin = 1e-4f;
    }
    if (!hit_opaque) {
        float3 bg = eval_env_bg(ray_d, *env_hdr, env_pix);
        if (env_hdr->vol_sigma.w > 1e-6f) {
            float vol_jit = fract(ign + float(fp.flags_seed.w) * 0.61803399f);
            float vol_tr = 1.0f;
            float3 vol_in = vol_raymarch_single_scatter(
                accel, has_mask, verts, tri_indices, tri_mats, instances, mats, tex_descs, tex_pixels,
                lights, n_lights, *env_hdr, ray_o, ray_d, fp.cam_fwd_far.w, vol_jit, rng, vol_tr, vol_all_lights, has_curves
            );
            bg = bg * vol_tr + vol_in;
        }
        bg = blend_accum + blend_tr * bg;
        // A miss against a clear sky still contributes a subpixel sample.
        float taa_a = fp.prev_pos_taa.w;
        if (taa_a > 0.0f && fp.prev_fwd_still.w > 0.5f) {
            float4 prev = history_hdr[idx];
            float w_c = taa_a / (1.0f + luma(bg));
            float w_h = (1.0f - taa_a) / (1.0f + luma(prev.xyz));
            bg = (bg * w_c + prev.xyz * w_h) / max(w_c + w_h, 1e-6f);
        }
        po.beauty_alpha = float4(bg, fp.opts.y != 0u ? clamp(1.0f - blend_tr, 0.0f, 1.0f) : 1.0f);
        po.albedo_rough = float4(1.0f);
        po.normal_depth = float4(0.0f, 0.0f, 0.0f, 1e30f);
        po.meta = float4(0.0f);
        out_buf[idx] = po;
        history_hdr[idx] = float4(bg, 1e30f);
        mv_buf[idx] = project_prev_mv(ray_o + ray_d * 1000.0f, gid, fp);
        shadow_vis_out[idx] = half4(1.0h, 1.0h, 1.0h, 0.0h);
        direct_unocc_out[idx] = half4(0.0h);
        return;
    }

    Surface sp = resolve_surface(hit, cur_o, ray_d, verts, tri_indices, tri_mats, instances, mats, tex_descs, tex_pixels, shader_ops, 0u, has_curves);
    hit.t += total_t;
    float3 wo = normalize(-ray_d);
    float3 sh_o = sp.pos + sp.geom_n * 2e-4f;

    // Direct lights with IGN Vogel-disk soft shadows + physical contact-hardening blocker distance
    float3 direct_occ = float3(0.0f);
    float3 direct_unocc = float3(0.0f);
    uint sh_spp = clamp(uint(fp.aperture_scale.y + 0.5f), 1u, 16u);
    float inv_sh_spp = 1.0f / float(sh_spp);
    float px_per_m = float(h) / max(2.0f * hit.t * fp.cam_up_hh.w, 1e-4f);
    float penumbra_px = 0.0f;
    float sh_occ_sum = 0.0f;
    float sh_den = 0.0f;
    // Optional offline approximation, confined to a pair of TAA samples
    // at a fixed instant. A disocclusion, changed object, surface normal
    // or depth invalidates reuse. The first sample always traces fresh.
    bool pair_shadows = (fp.opts.x & 32u) != 0u;
    uint prev_blocked = 0u, prev_valid = 0u;
    uint now_blocked = 0u, now_valid = 0u;
    if (pair_shadows && (fp.flags_seed.w & 1u) != 0u && fp.prev_pos_taa.w > 0.f) {
        float4 nd = out_buf[idx].normal_depth;
        if (as_type<uint>(out_buf[idx].meta.y) == sp.obj_id &&
            dot(nd.xyz, sp.n) > 0.97f && abs(nd.w - hit.t) * px_per_m < 3.0f) {
            uint2 masks = uint2(mv_buf[idx]);
            prev_valid = masks.x;
            prev_blocked = masks.y;
        }
    }
    bool full_lights = all_lights_det || low_noise || (n_lights <= 16u);
    uint loop_n = full_lights ? n_lights : 4u;
    for (uint ti = 0u; ti < loop_n; ++ti) {
        uint li = full_lights ? ti : pick_light_cdf(lights, n_lights, rng_f32(rng));
        float weight_mul = full_lights ? 1.0f : (0.25f / max(lights[li].cdf_info.x, 1e-6f));
        GpuLight l = lights[li];
        int lkind = int(l.pos_kind.w + 0.5f);
        float soft_r = light_soft_radius(l);
        // Exact mathematically conservative light pre-cull (zero visual difference, applies to all modes
        // including all_light_shadows=true): skip lights that cannot produce any tap passing
        // `ndl > 1e-4 && max(lrad) * ndl > 1e-3` or spot-cone / emitter front-side checks.
        float max_c = max(max(l.color_sy.x, l.color_sy.y), l.color_sy.z);
        // A weak point or spot light may be bright at a close receiver.
        // Bound its incident radiance below, after inverse-square falloff.
        if (max_c <= 1e-3f && lkind == 0) {
            continue;
        }
        float c_dist = 0.0f;
        float c_d2 = 0.0f;
        float3 c_wi = float3(0.0f);
        float ang_r = 0.0f;
        if (lkind == 0) {
            float3 to_sun = normalize(-l.dir_power.xyz);
            float max_ndl = min(1.0f, dot(sp.n, to_sun) + soft_r);
            if (max_ndl <= 1e-4f || max_c * max_ndl <= 1e-3f) {
                continue;
            }
        } else if (lkind == 1 || lkind == 2) {
            float3 to_c = l.pos_kind.xyz - sp.pos;
            c_d2 = max(dot(to_c, to_c), 1e-6f);
            c_dist = sqrt(c_d2);
            float nd_to_c = dot(sp.n, to_c);
            if (nd_to_c + soft_r <= 1e-4f * max(c_dist - soft_r, 0.0f)) {
                continue;
            }
            float min_dist = max(c_dist - soft_r, 1e-3f);
            float max_ndl = min(1.0f, (nd_to_c + soft_r) / min_dist);
            if ((max_c / (min_dist * min_dist + l.profile.w)) * max_ndl <= 1e-3f) {
                continue;
            }
            c_wi = to_c / c_dist;
            ang_r = soft_r / max(c_dist, 1e-3f);
            if (lkind == 2 && c_dist > soft_r) {
                float cos_lim = cos(min(l.color_sy.w * 0.5f + asin(min(ang_r, 1.0f)) + 1e-4f, PI));
                if (dot(-c_wi, normalize(l.dir_power.xyz)) < cos_lim) {
                    continue;
                }
            }
        } else {
            float3 to_c = l.pos_kind.xyz - sp.pos;
            if (dot(sp.n, to_c) <= -soft_r || dot(-to_c, l.dir_power.xyz) <= -soft_r) {
                continue;
            }
        }

        // Only trace multiple stratified rays when the light actually has finite size (`soft_r > 1e-4`)
        uint l_taps = (soft_r > 1e-4f) ? sh_spp : 1u;
        if (low_noise && !all_lights_det) {
            if (lkind == 0) {
                l_taps = (soft_r > 1e-4f) ? min(sh_spp, 4u) : 1u;
            } else if (lkind == 1 || lkind == 2) {
                float c_peak = (max_c / (c_d2 + l.profile.w)) * max(dot(sp.n, c_wi), ang_r);
                if (c_peak <= 1e-3f) {
                    continue;
                }
                l_taps = (soft_r <= 1e-4f || ang_r < 0.015f || c_peak < 0.05f) ? 1u : min(sh_spp, 4u);
            } else {
                l_taps = (soft_r > 1e-4f) ? min(sh_spp, 4u) : 1u;
            }
        }
        // A large nearby emitter can straddle the receiving surface. A single
        // equatorial sample misses its poles. Spend extra taps only there,
        // fading the transition over a range of apparent angular radii.
        uint near_taps = (fp.opts.x >> 8u) & 31u;
        if (pair_shadows && near_taps > l_taps && ang_r > 0.06f) {
            float blend = smoothstep(0.06f, 0.10f, ang_r);
            if (blend > fract(ign2 + float(li) * 0.754877666f))
                l_taps = near_taps;
        }
        float inv_taps = 1.0f / float(l_taps);
        // Measure exact blocker hit distance for contact hardening on primary soft lights
        bool measure_blocker = (soft_r > 1e-4f) && (n_lights <= 4u || ti < 2u || (low_noise && lkind == 0));
        float l_ign1 = fract(ign + float(ti) * 0.61803399f);
        float l_ign2 = fract(ign2 + float(ti) * 0.32471796f);

        for (uint tap = 0u; tap < l_taps; ++tap) {
            float3 wi, lrad;
            float ldist, lpdf;
            bool is_d;
            float2 u = vogel_light_uv(lkind, tap, l_taps, l_ign1, l_ign2);
            if (sample_gpu_light(l, sp.pos, u, wi, ldist, lrad, lpdf, is_d, tex_descs, tex_pixels)) {
                float ndl = dot(sp.n, wi);
                if (ndl > 1e-4f && max(max(lrad.x, lrad.y), lrad.z) * ndl > 1e-3f) {
                    float3 f = eval_bsdf_pbr(sp, wo, wi);
                    float3 contrib = f * lrad * ((ndl * weight_mul * inv_taps) / max(lpdf, 1e-5f));
                    if (env_hdr->vol_sigma.w > 1e-6f) {
                        contrib *= exp(-vol_optical_depth(sh_o, wi, min(ldist, env_hdr->vol_params.y), *env_hdr));
                    }
                    direct_unocc += contrib;
                    sh_den += inv_taps;
                    bool occ;
                    uint bit = 1u << (li & 31u);
                    // Keep blocker distances, soft multi-tap and higher light IDs exact.
                    bool remember = pair_shadows && !measure_blocker && l_taps == 1u && li < 24u;
                    if (remember && (prev_valid & bit) != 0u) {
                        occ = (prev_blocked & bit) != 0u;
                        if (occ && soft_r > 1e-4f)
                            penumbra_px = max(penumbra_px, clamp(soft_r * 0.25f * px_per_m, 0.0f, 4.0f));
                    } else if (measure_blocker) {
                        HitInfo bhit;
                        occ = hw_closest(accel, has_mask, verts, tri_indices, tri_mats, instances, mats, tex_descs, tex_pixels, sh_o, wi, 1e-4f, ldist - 1e-4f, bhit, true, MASK_ALL_SHADOW, has_curves);
                        if (occ) {
                            float r_world = (lkind == 0)
                                ? (bhit.t * soft_r)
                                : ((bhit.t / max(ldist - bhit.t, 1e-3f)) * soft_r);
                            penumbra_px = max(penumbra_px, clamp(r_world * px_per_m, 0.0f, 10.0f));
                        }
                    } else {
                        occ = hw_occluded(accel, has_mask, verts, tri_indices, tri_mats, instances, mats, tex_descs, tex_pixels, sh_o, wi, 1e-4f, ldist - 1e-4f, MASK_ALL_SHADOW, has_curves);
                        if (occ && soft_r > 1e-4f) {
                            penumbra_px = max(penumbra_px, clamp(soft_r * 0.25f * px_per_m, 0.0f, 4.0f));
                        }
                    }
                    if (remember) {
                        now_valid |= bit;
                        if (occ) now_blocked |= bit;
                    }
                    if (!occ) {
                        direct_occ += contrib;
                    } else {
                        sh_occ_sum += inv_taps;
                    }
                }
            }
        }
    }
    float3 direct = sp.emission + direct_occ;

    // 2-tap (or 4-tap in low-noise preview) hardware-rate Ray-Traced AO (IGN-rotated golden spiral)
    float3 t_b, b_b;
    make_onb(sp.n, t_b, b_b);
    float ao_vis = 0.0f;
    uint ao_taps = low_noise ? 4u : 2u;
    float inv_ao = 1.0f / float(ao_taps);
    for (uint a = 0u; a < ao_taps; ++a) {
        float r1 = clamp((float(a) + 0.5f) * (0.90f * inv_ao), 0.05f, 0.92f);
        float sr = sqrt(r1);
        float phi = (ign + float(a) * inv_ao) * TAU;
        float3 ad = normalize(t_b * (sr * cos(phi)) + b_b * (sr * sin(phi)) + sp.n * sqrt(max(1.0f - r1, 0.0f)));
        if (!hw_occluded(accel, has_mask, verts, tri_indices, tri_mats, instances, mats, tex_descs, tex_pixels, sh_o, ad, 1e-4f, 1.8f, MASK_ALL_SHADOW, has_curves)) {
            ao_vis += inv_ao;
        }
    }
    float ao = mix(0.32f, 1.0f, ao_vis) * sp.baked_ao;
    // Jimenez multi-bounce AO
    float3 a_j = 2.0404f * sp.base_color - 0.3324f;
    float3 b_j = -4.7951f * sp.base_color + 0.6417f;
    float3 c_j = 2.7552f * sp.base_color + 0.6903f;
    float3 mb_ao = clamp(ao * (c_j + ao * (b_j + ao * a_j)), float3(0.25f), float3(1.0f));

    // Split-Sum MS-IBL (Trilinear Prefiltered GGX Specular Mips + Karis BRDF Fit) + Charlie Sheen + Snell Glass
    float nov = clamp(dot(sp.n, wo), 0.01f, 1.0f);
    float3 r_dir = normalize(reflect(-wo, sp.n));
    float f0_d = pow((sp.ior - 1.0f) / (sp.ior + 1.0f), 2.0f) * sp.spec_w;
    float3 f0 = mix(float3(f0_d), sp.base_color, sp.metalness);
    float3 f_spec = env_brdf_approx(f0, sp.roughness, nov);
    float3 env_spec = eval_env_mip(r_dir, sp.roughness, *env_hdr, env_pix);
    float spec_ao = clamp(pow(nov + ao, exp2(-16.0f * sp.roughness - 1.0f)) - 1.0f + ao, 0.25f, 1.0f);
    float3 spec_ibl = env_spec * f_spec * spec_ao;
    float3 diff_ibl = eval_env_sh(sp.n, *env_hdr) * sp.base_color * ((1.0f - f_spec) * (1.0f - sp.metalness) * (1.0f - sp.trans_w) * INV_PI) * mb_ao;
    float3 sheen_ibl = (sp.fuzz_w > 1e-3f)
        ? eval_env_sh(sp.n, *env_hdr) * sp.fuzz_col * (sp.fuzz_w * (0.28f + 0.72f * pow(1.0f - nov, 3.0f)) * INV_PI) * mb_ao
        : float3(0.0f);
    float3 trans_ibl = float3(0.0f);
    if (sp.trans_w > 1e-3f) {
        float eta = 1.0f / max(sp.ior, 1.01f);
        float k = max(1.0f - eta * eta * (1.0f - nov * nov), 0.0f);
        float3 refr_d = normalize(ray_d * eta + sp.n * (eta * nov - sqrt(k)));
        float3 transmitted = eval_env_mip(refr_d, sp.roughness, *env_hdr, env_pix);
        if (sp.dispersion > 0.0f) {
            for (uint ch = 0u; ch < 3u; ch += 2u) {
                float ratio = 1.0f / dispersed_ior(sp.ior, sp.dispersion, ch);
                float root = sqrt(max(1.0f - ratio * ratio * (1.0f - nov * nov), 0.0f));
                float3 dir = normalize(ray_d * ratio + sp.n * (ratio * nov - root));
                transmitted[ch] = eval_env_mip(dir, sp.roughness, *env_hdr, env_pix)[ch];
            }
        }
        trans_ibl = transmitted * sp.trans_col * (sp.trans_w * (1.0f - fresnel_schlick_s(nov, f0_d)) * (1.0f - sp.metalness));
    }

    float3 col = direct + diff_ibl + spec_ibl + sheen_ibl + trans_ibl;

    // Single-scattering shadowed volumetric raymarch & distance haze (zero overhead when density == 0)
    float vol_surf_tr = 1.0f;
    if (env_hdr->vol_sigma.w > 1e-6f) {
        float vol_jit = fract(ign + float(fp.flags_seed.w) * 0.61803399f);
        float3 vol_in = vol_raymarch_single_scatter(
            accel, has_mask, verts, tri_indices, tri_mats, instances, mats, tex_descs, tex_pixels,
            lights, n_lights, *env_hdr, ray_o, ray_d, hit.t, vol_jit, rng, vol_surf_tr, vol_all_lights
        );
        col = col * vol_surf_tr + vol_in;
    }
    col = blend_accum + blend_tr * col;

    // Stationary/running-average GPU TAA blend when taa_alpha > 0
    float taa_a = fp.prev_pos_taa.w;
    float taa_cur_w = 1.0f;
    if (taa_a > 0.0f && fp.prev_fwd_still.w > 0.5f) {
        float4 prev = history_hdr[idx];
        float w_c = taa_a / (1.0f + luma(col));
        float w_h = (1.0f - taa_a) / (1.0f + luma(prev.xyz));
        float denom = max(w_c + w_h, 1e-6f);
        col = (col * w_c + prev.xyz * w_h) / denom;
        taa_cur_w = w_c / denom;
    }
    history_hdr[idx] = float4(col, hit.t);

    po.beauty_alpha = float4(col, 1.0f);
    po.albedo_rough = float4(sp.base_color, sp.roughness);
    po.normal_depth = float4(sp.n, hit.t);
    po.meta = float4(0.0f, as_type<float>(sp.obj_id), 0.0f, sh_den > 0.0f ? (sh_occ_sum / sh_den) : 0.0f);
    out_buf[idx] = po;
    mv_buf[idx] = pair_shadows ? float2(now_valid, now_blocked)
                               : project_prev_mv(sp.pos, gid, fp);

    // Export per-channel RGB shadow visibility + contact-hardening penumbra radius (px) for `kernel_shadow_denoise`
    float3 vis_rgb = float3(
        (direct_unocc.x > 1e-5f) ? clamp(direct_occ.x / direct_unocc.x, 0.0f, 1.0f) : 1.0f,
        (direct_unocc.y > 1e-5f) ? clamp(direct_occ.y / direct_unocc.y, 0.0f, 1.0f) : 1.0f,
        (direct_unocc.z > 1e-5f) ? clamp(direct_occ.z / direct_unocc.z, 0.0f, 1.0f) : 1.0f
    );
    shadow_vis_out[idx] = half4(half3(vis_rgb), half(penumbra_px));
    float has_dir = any(direct_unocc > float3(1e-5f)) ? taa_cur_w : 0.0f;
    direct_unocc_out[idx] = half4(half3(clamp(direct_unocc * vol_surf_tr, 0.0f, 65000.0f)), half(has_dir));
}

// ── KERNEL 1B: Contact-Hardening Penumbra-Adaptive Edge-Stopping Shadow Denoiser (2-pass À-Trous) ──
kernel void kernel_shadow_denoise(
    constant GpuNeuralParams& u [[buffer(0)]],
    device GpuPixelOut* out_buf [[buffer(1)]],
    device const half4* shadow_in [[buffer(2)]],
    device half4* shadow_out [[buffer(3)]],
    device const half4* direct_unocc [[buffer(4)]],
    device const half4* shadow_raw [[buffer(5)]],
    device float4* history_hdr [[buffer(6)]],
    uint2 gid [[thread_position_in_grid]]
) {
    uint w = u.dims.x, h = u.dims.y;
    if (gid.x >= w || gid.y >= h) return;
    uint idx = gid.y * w + gid.x;

    uint step_sz = max(u.dims.z, 1u);
    bool resolve = (u.dims.w != 0u);

    half4 c_sh = shadow_in[idx];
    float4 nd_c = out_buf[idx].normal_depth;
    float z_c = nd_c.w;
    if (z_c >= 1e20f) {
        if (!resolve) shadow_out[idx] = c_sh;
        return;
    }

    float3 n_c = nd_c.xyz;
    uint oid_c = as_type<uint>(out_buf[idx].meta.y);
    float3 vis_c = float3(c_sh.xyz);
    float pen_c = float(c_sh.w);

    // Propagate physical penumbra radius from occluded neighbors into adjacent lit penumbra boundary
    // while keeping tight contact shadows (`pen_q -> 0`) razor-sharp!
    float pen_eff = pen_c;
    if (pen_eff < 0.25f) {
        for (int dy = -1; dy <= 1; ++dy) {
            int ny = clamp(int(gid.y) + dy * int(step_sz), 0, int(h) - 1);
            for (int dx = -1; dx <= 1; ++dx) {
                if (dx == 0 && dy == 0) continue;
                int nx = clamp(int(gid.x) + dx * int(step_sz), 0, int(w) - 1);
                uint q = uint(ny) * w + uint(nx);
                float4 nd_q = out_buf[q].normal_depth;
                if (nd_q.w >= 1e20f) continue;
                if (abs(nd_q.w - z_c) > max(0.025f * z_c, 0.01f)) continue;
                if (dot(n_c, nd_q.xyz) < 0.85f) continue;
                pen_eff = max(pen_eff, float(shadow_in[q].w));
            }
        }
    }

    float3 vis_out = vis_c;
    if (pen_eff >= 0.35f) {
        float inv_2sig2 = 1.0f / max(2.0f * pen_eff * pen_eff, 0.5f);
        float z_tol = max(0.02f * z_c, 0.005f);
        float3 acc = vis_c;
        float w_sum = 1.0f;
        for (int dy = -1; dy <= 1; ++dy) {
            int ny = clamp(int(gid.y) + dy * int(step_sz), 0, int(h) - 1);
            for (int dx = -1; dx <= 1; ++dx) {
                if (dx == 0 && dy == 0) continue;
                int nx = clamp(int(gid.x) + dx * int(step_sz), 0, int(w) - 1);
                uint q = uint(ny) * w + uint(nx);
                float4 nd_q = out_buf[q].normal_depth;
                if (nd_q.w >= 1e20f) continue;
                float dz = abs(nd_q.w - z_c) / z_tol;
                if (dz > 4.0f) continue;
                float nd = max(dot(n_c, nd_q.xyz), 0.0f);
                if (nd < 0.7f) continue;
                float d2 = float((dx * dx + dy * dy) * int(step_sz * step_sz));
                float w_s = exp(-d2 * inv_2sig2);
                float w_z = exp(-dz * dz);
                float w_n = pow(nd, 16.0f);
                float w_o = (as_type<uint>(out_buf[q].meta.y) == oid_c) ? 1.0f : 0.25f;
                float wt = w_s * w_z * w_n * w_o;
                acc += float3(shadow_in[q].xyz) * wt;
                w_sum += wt;
            }
        }
        vis_out = clamp(acc / max(w_sum, 1e-5f), 0.0f, 1.0f);
    }

    if (!resolve) {
        shadow_out[idx] = half4(half3(vis_out), half(pen_eff));
    } else {
        half4 du = direct_unocc[idx];
        float w_taa = float(du.w);
        if (w_taa > 0.0f) {
            float3 raw_vis = float3(shadow_raw[idx].xyz);
            float3 delta = float3(du.xyz) * (vis_out - raw_vis) * w_taa;
            float3 new_col = max(out_buf[idx].beauty_alpha.xyz + delta, float3(0.0f));
            out_buf[idx].beauty_alpha.xyz = new_col;
            history_hdr[idx].xyz = new_col;
        }
    }
}

// ── World-Space Equal-Area Directional Path Guiding (16,384 spatial cells × 16 equal-area spherical bins) ──
constant uint GUIDE_CELLS = 16384u;
constant uint GUIDE_BINS = 16u;

inline uint guide_cell_index(float3 pos, float inv_cell) {
    int3 c = int3(floor(pos * inv_cell));
    uint h = (as_type<uint>(c.x) * 73856093u) ^ (as_type<uint>(c.y) * 19349663u) ^ (as_type<uint>(c.z) * 83492791u);
    return h & (GUIDE_CELLS - 1u);
}

inline uint guide_dir_to_bin(float3 d) {
    float u = fract(atan2(d.y, d.x) * (0.5f * INV_PI));
    float v = clamp(0.5f * (1.0f - clamp(d.z, -1.0f, 1.0f)), 0.0f, 0.999999f);
    uint bx = min(uint(u * 4.0f), 3u);
    uint by = min(uint(v * 4.0f), 3u);
    return (by << 2u) | bx;
}

inline float guide_eval_pdf(device const float* guide_cdf, uint cell, float3 d) {
    uint base = cell * GUIDE_BINS;
    uint bin = guide_dir_to_bin(d);
    float hi = guide_cdf[base + bin];
    float lo = (bin > 0u) ? guide_cdf[base + bin - 1u] : 0.0f;
    float p_bin = max(hi - lo, 0.0f);
    return p_bin * (4.0f * INV_PI);
}

inline float3 guide_sample_dir(
    device const float* guide_cdf,
    uint cell,
    float u_sel,
    float2 u_bin,
    thread float& out_pdf
) {
    uint base = cell * GUIDE_BINS;
    uint bin = 15u;
    for (uint i = 0u; i < 15u; ++i) {
        if (u_sel <= guide_cdf[base + i]) {
            bin = i;
            break;
        }
    }
    float hi = guide_cdf[base + bin];
    float lo = (bin > 0u) ? guide_cdf[base + bin - 1u] : 0.0f;
    out_pdf = max(hi - lo, 0.0f) * (4.0f * INV_PI);
    float u = (float(bin & 3u) + u_bin.x) * 0.25f;
    float v = (float(bin >> 2u) + u_bin.y) * 0.25f;
    float phi = u * TAU;
    float z = clamp(1.0f - 2.0f * v, -1.0f, 1.0f);
    float r = sqrt(max(0.0f, 1.0f - z * z));
    return float3(r * cos(phi), r * sin(phi), z);
}

kernel void kernel_guide_normalize(
    device const uint* guide_accum [[buffer(0)]],
    device float* guide_cdf [[buffer(1)]],
    uint2 gid [[thread_position_in_grid]]
) {
    uint cell = gid.y * 128u + gid.x;
    if (cell >= GUIDE_CELLS) return;
    uint base = cell * GUIDE_BINS;
    float total = 0.0f;
    float vals[16];
    for (uint b = 0u; b < GUIDE_BINS; ++b) {
        float v = float(guide_accum[base + b]);
        vals[b] = v;
        total += v;
    }
    if (total < 16.0f) {
        for (uint b = 0u; b < GUIDE_BINS; ++b) {
            guide_cdf[base + b] = 0.0f;
        }
        return;
    }
    float inv_tot = 1.0f / total;
    float acc = 0.0f;
    for (uint b = 0u; b < GUIDE_BINS; ++b) {
        float p = 0.90f * (vals[b] * inv_tot) + 0.10f * (1.0f / 16.0f);
        acc += p;
        guide_cdf[base + b] = (b == 15u) ? 1.0f : min(acc, 0.999999f);
    }
}

// ── Unbiased 3D Random-Walk Subsurface Scattering (Chiang-Kutz-Burley 2016 + Van de Hulst) ──
inline float sss_effective_weight_gpu(Surface sp) {
    if (sp.front
        && (sp.material_flags & 4u) == 0u
        && sp.metalness < 0.9999f
        && sp.trans_w < 0.9999f
        && sp.sss_w > 1e-4f
        && max(max(sp.sss_radius.x, sp.sss_radius.y), sp.sss_radius.z) > 1e-6f)
    {
        return clamp(sp.sss_w, 0.0f, 1.0f);
    }
    return 0.0f;
}

inline void sss_random_walk_coeffs_gpu(
    float3 albedo,
    float3 radius,
    float anisotropy,
    thread float3& out_sigma_t,
    thread float3& out_sigma_s,
    thread float3& out_alpha
) {
    float g = clamp(anisotropy, -0.9f, 0.9f);
    float inv_1mg = 1.0f / (1.0f - g);
    float3 a = clamp(albedo, float3(0.0f), float3(1.0f));
    float3 s = clamp(4.09712f + 4.20863f * a - sqrt(9.59217f + 41.6808f * a + 17.7126f * a * a), float3(0.0f), float3(1.0f));
    float3 alpha_iso = clamp(float3(1.0f) - s * s, float3(0.0f), float3(1.0f));
    alpha_iso = float3(
        (a.x <= 1e-6f) ? 0.0f : ((a.x >= 0.99999f) ? 1.0f : alpha_iso.x),
        (a.y <= 1e-6f) ? 0.0f : ((a.y >= 0.99999f) ? 1.0f : alpha_iso.y),
        (a.z <= 1e-6f) ? 0.0f : ((a.z >= 0.99999f) ? 1.0f : alpha_iso.z)
    );
    float3 d = max(radius, float3(1e-6f));
    float3 ss = alpha_iso * (inv_1mg / d);
    float3 sa = (float3(1.0f) - alpha_iso) / d;
    float3 st = max(ss + sa, float3(1e-6f));
    out_sigma_t = st;
    out_sigma_s = ss;
    out_alpha = clamp(ss / st, float3(0.0f), float3(1.0f));
}

inline float sss_interface_transmission_gpu(Surface sp, float cos_t) {
    float c = clamp(cos_t, 0.005f, 1.0f);
    float f0_d = pow((sp.ior - 1.0f) / (sp.ior + 1.0f), 2.0f);
    float2 e = kc_sample_ess(c, sp.roughness);
    float2 ea = kc_sample_eavg(sp.roughness);
    float f_avg_d = clamp(f0_d * (20.0f / 21.0f) + (1.0f / 21.0f), 0.0f, 1.0f);
    float f_ms_d = (f_avg_d * f_avg_d * ea.x) / max(1.0f - f_avg_d * (1.0f - ea.x), 1e-4f);
    float e_spec = clamp(sp.spec_w * (f0_d * e.x + (1.0f - f0_d) * e.y + (1.0f - e.x) * f_ms_d), 0.0f, 0.995f);
    float t_coat = 1.0f;
    if (sp.coat_w > 1e-3f) {
        float2 ec = kc_sample_ess(c, sp.coat_r);
        float2 eca = kc_sample_eavg(sp.coat_r);
        float f_avg_c = 0.04f * (20.0f / 21.0f) + (1.0f / 21.0f);
        float f_ms_c = (f_avg_c * f_avg_c * eca.x) / max(1.0f - f_avg_c * (1.0f - eca.x), 1e-4f);
        float e_coat = clamp(sp.coat_w * (0.04f * ec.x + 0.96f * ec.y + (1.0f - ec.x) * f_ms_c), 0.0f, 0.995f);
        t_coat = 1.0f - e_coat;
    }
    return (1.0f - e_spec) * t_coat;
}

inline float3 sss_exit_norm_rgb_gpu(Surface sp) {
    float f0_d = pow((sp.ior - 1.0f) / (sp.ior + 1.0f), 2.0f);
    float2 ea = kc_sample_eavg(sp.roughness);
    float f_avg_d = clamp(f0_d * (20.0f / 21.0f) + (1.0f / 21.0f), 0.0f, 1.0f);
    float f_ms_d = (f_avg_d * f_avg_d * ea.x) / max(1.0f - f_avg_d * (1.0f - ea.x), 1e-4f);
    float e_spec_avg = clamp(sp.spec_w * (f0_d * ea.x + (1.0f - f0_d) * ea.y + (1.0f - ea.x) * f_ms_d), 0.0f, 0.995f);
    float coat_denom = 1.0f;
    if (sp.coat_w > 1e-3f) {
        float2 eca = kc_sample_eavg(sp.coat_r);
        float f_avg_c = 0.04f * (20.0f / 21.0f) + (1.0f / 21.0f);
        float f_ms_c = (f_avg_c * f_avg_c * eca.x) / max(1.0f - f_avg_c * (1.0f - eca.x), 1e-4f);
        float e_coat_avg = clamp(sp.coat_w * (0.04f * eca.x + 0.96f * eca.y + (1.0f - eca.x) * f_ms_c), 0.0f, 0.995f);
        coat_denom = max(1.0f - e_coat_avg, 1e-4f);
    }
    float3 alb = clamp(sp.base_color, float3(0.0f), float3(1.0f));
    return float3(1.0f) / (max(float3(1.0f) - alb * e_spec_avg, float3(1e-4f)) * coat_denom);
}

inline uint gpu_hit_oid(
    HitInfo hit,
    device const uint* tri_mats,
    device const GpuInstance* instances
) {
    GpuInstance hi = instances[hit.inst_id];
    bool is_static = (hi.meta.y & 16u) != 0u;
    uint packed_oid;
    if (is_static) {
        uint tri_off = as_type<uint>(hi.nrm_r1.w);
        uint pm = tri_mats[tri_off + hit.prim_id];
        packed_oid = instances[pm >> 16u].meta.x;
    } else {
        packed_oid = hi.meta.x;
    }
    return packed_oid & 0x3FFFFFFFu;
}

inline bool hw_closest_same_oid(
    instance_acceleration_structure accel,
    bool has_mask,
    device const GpuVertex* verts,
    device const uint* tri_indices,
    device const uint* tri_mats,
    device const GpuInstance* instances,
    device const GpuMaterial* mats,
    device const GpuTexDesc* tex_descs,
    device const uchar* tex_pixels,
    float3 o,
    float3 d,
    float t_min,
    float t_max,
    uint target_oid,
    thread HitInfo& out_hit
) {
    float cur_min = t_min;
    // Direct single-pass intersection masked to MASK_NO_HAIR_VISIBLE: skips all hair strands in
    // hardware and skips the front-face silhouette tie-break (internal SSS rays exit via back faces).
    intersector<triangle_data, instancing> inter;
    inter.assume_geometry_type(geometry_type::triangle);
    inter.force_opacity(forced_opacity::opaque);
    inter.set_triangle_cull_mode(triangle_cull_mode::none);
    for (uint k = 0u; k < 8u; ++k) {
        if (cur_min >= t_max) return false;
        ray r;
        r.origin = o;
        r.direction = d;
        r.min_distance = cur_min;
        r.max_distance = t_max;
        auto res = inter.intersect(r, accel, MASK_NO_HAIR_VISIBLE);
        if (res.type != intersection_type::triangle) {
            return false;
        }
        if (has_mask && !tri_passes_alpha_mask(res.instance_id, res.primitive_id, res.triangle_barycentric_coord, verts, tri_indices, tri_mats, instances, mats, tex_descs, tex_pixels, false)) {
            cur_min = res.distance + 1e-4f;
            continue;
        }
        HitInfo h;
        h.t = res.distance;
        h.u = res.triangle_barycentric_coord.x;
        h.v = res.triangle_barycentric_coord.y;
        h.inst_id = res.instance_id;
        h.prim_id = res.primitive_id;
        if (gpu_hit_oid(h, tri_mats, instances) == target_oid) {
            out_hit = h;
            return true;
        }
        cur_min = h.t + 1e-5f;
    }
    return false;
}

inline bool trace_random_walk_sss_gpu(
    instance_acceleration_structure accel,
    bool has_mask,
    device const GpuVertex* verts,
    device const uint* tri_indices,
    device const uint* tri_mats,
    device const GpuInstance* instances,
    device const GpuMaterial* mats,
    device const GpuTexDesc* tex_descs,
    device const uchar* tex_pixels,
    Surface sp,
    thread uint& rng,
    thread float3& out_pos,
    thread float3& out_gn,
    thread float3& out_n,
    thread float3& out_beta
) {
    float3 sigma_t, sigma_s, alpha;
    sss_random_walk_coeffs_gpu(sp.base_color, sp.sss_radius, sp.sss_aniso, sigma_t, sigma_s, alpha);
    if (max(max(alpha.x, alpha.y), alpha.z) <= 1e-6f) return false;

    float min_r = min(sp.sss_radius.x, min(sp.sss_radius.y, sp.sss_radius.z));
    float eps = clamp(min_r * 0.01f, 1e-5f, 1e-4f);
    float3 p = sp.pos - sp.geom_n * eps;
    float3 in_t, in_b;
    make_onb(-sp.geom_n, in_t, in_b);
    float2 ue = rng_f32_2(rng);
    float r_e = sqrt(ue.x);
    float phi_e = ue.y * TAU;
    float3 d = normalize(in_t * (r_e * cos(phi_e)) + in_b * (r_e * sin(phi_e)) + (-sp.geom_n) * sqrt(max(1.0f - ue.x, 0.0f)));
    float3 beta = float3(1.0f);
    float g = clamp(sp.sss_aniso, -0.9f, 0.9f);

    for (uint step = 0u; step < 256u; ++step) {
        float3 cw = beta * alpha;
        float csum = cw.x + cw.y + cw.z;
        if (csum <= 1e-7f) {
            cw = beta;
            csum = cw.x + cw.y + cw.z;
            if (csum <= 1e-7f) return false;
        }
        float3 p_ch = cw * (1.0f / csum);
        float u_ch = rng_f32(rng);
        float st_sel = (u_ch < p_ch.x) ? sigma_t.x : ((u_ch < p_ch.x + p_ch.y) ? sigma_t.y : sigma_t.z);
        float u_dist = clamp(rng_f32(rng), 0.0f, 0.999999f);
        float t_scatter = -log(max(1.0f - u_dist, 1e-7f)) / max(st_sel, 1e-6f);

        HitInfo hit;
        if (hw_closest_same_oid(accel, has_mask, verts, tri_indices, tri_mats, instances, mats, tex_descs, tex_pixels, p, d, 1e-6f, t_scatter, sp.obj_id, hit)) {
            float3 tr = exp(-sigma_t * hit.t);
            float pdf_exit = max(dot(p_ch, tr), 1e-8f);
            beta *= tr * (1.0f / pdf_exit);
            if (!all(isfinite(beta))) return false;

            out_pos = p + d * hit.t;
            GpuInstance inst = instances[hit.inst_id];
            uint vert_off = as_type<uint>(inst.nrm_r0.w);
            uint tri_off = as_type<uint>(inst.nrm_r1.w);
            uint idx_base = (tri_off + hit.prim_id) * 3u;
            GpuVertex v0 = verts[vert_off + tri_indices[idx_base]];
            GpuVertex v1 = verts[vert_off + tri_indices[idx_base + 1u]];
            GpuVertex v2 = verts[vert_off + tri_indices[idx_base + 2u]];
            float wb = max(1.0f - hit.u - hit.v, 0.0f);
            bool is_static = (inst.meta.y & 16u) != 0u;
            float3 de1 = v1.pos_u.xyz - v0.pos_u.xyz;
            float3 de2 = v2.pos_u.xyz - v0.pos_u.xyz;
            float3 e1 = is_static ? de1 : inst_xform_dir(inst, de1);
            float3 e2 = is_static ? de2 : inst_xform_dir(inst, de2);
            float l1 = length(e1), l2 = length(e2);
            float3 gc = (l1 > 1e-18f && l2 > 1e-18f) ? cross(e1 / l1, e2 / l2) : float3(0.0f);
            float gl = length(gc);
            float3 raw_gn = (gl > 1e-7f) ? (gc / gl) : float3(0.0f, 0.0f, 1.0f);
            bool mirrored = !is_static && dot(inst.xform_r0.xyz, cross(inst.xform_r1.xyz, inst.xform_r2.xyz)) < 0.0f;
            if (mirrored) raw_gn = -raw_gn;
            float3 gn_exit = (dot(d, raw_gn) >= 0.0f) ? raw_gn : -raw_gn;
            float3 n_exit = gn_exit;
            if ((inst.meta.y & 1u) != 0u) {
                float3 n0 = decode_oct_u32(v0.attr.x);
                float3 n1 = decode_oct_u32(v1.attr.x);
                float3 n2 = decode_oct_u32(v2.attr.x);
                float3 n_loc = n0 * wb + n1 * hit.u + n2 * hit.v;
                float3 n_w = is_static ? n_loc : inst_xform_normal(inst, n_loc);
                float nl = length(n_w);
                if (nl > 1e-6f) {
                    n_exit = n_w / nl;
                    if (dot(n_exit, gn_exit) < 0.0f) n_exit = -n_exit;
                }
            }
            out_gn = gn_exit;
            out_n = n_exit;
            out_beta = max(beta, float3(0.0f));
            return true;
        }

        p += d * t_scatter;
        float3 tr = exp(-sigma_t * t_scatter);
        float pdf_sc = max(dot(p_ch, sigma_t * tr), 1e-8f);
        beta *= (sigma_s * tr) * (1.0f / pdf_sc);
        if (!all(isfinite(beta))) return false;

        float max_b = max(max(beta.x, beta.y), beta.z);
        if (step >= 12u && max_b < 0.95f) {
            float p_surv = clamp(max_b, 0.05f, 0.95f);
            if (rng_f32(rng) > p_surv) return false;
            beta *= (1.0f / p_surv);
        }
        d = vol_sample_hg(d, g, rng_f32_2(rng));
    }
    return false;
}

// ── 3D Heterogeneous Voxel Smoke & Blackbody Fire (4x4x4 Macro-DDA + Woodcock / Ratio Tracking) ──
inline bool voxel_intersect_aabb_gpu(
    float3 o, float3 d, float t_min, float t_max,
    float3 bmin, float3 bmax,
    thread float& out_t0, thread float& out_t1
) {
    float t0 = t_min, t1 = t_max;
    for (uint a = 0u; a < 3u; ++a) {
        float dir = (a == 0u) ? d.x : ((a == 1u) ? d.y : d.z);
        float orig = (a == 0u) ? o.x : ((a == 1u) ? o.y : o.z);
        float mn = (a == 0u) ? bmin.x : ((a == 1u) ? bmin.y : bmin.z);
        float mx = (a == 0u) ? bmax.x : ((a == 1u) ? bmax.y : bmax.z);
        if (abs(dir) < 1e-12f) {
            if (orig < mn || orig > mx) return false;
        } else {
            float inv = 1.0f / dir;
            float ta = (mn - orig) * inv;
            float tb = (mx - orig) * inv;
            float lo = min(ta, tb);
            float hi = max(ta, tb);
            t0 = max(t0, lo);
            t1 = min(t1, hi);
            if (t0 >= t1) return false;
        }
    }
    out_t0 = t0;
    out_t1 = t1;
    return true;
}

inline float voxel_read_majorant_gpu(device const float4* vbuf, uint maj_off, uint idx) {
    float4 slot = vbuf[maj_off + (idx >> 2u)];
    uint lane = idx & 3u;
    if (lane == 0u) return slot.x;
    if (lane == 1u) return slot.y;
    if (lane == 2u) return slot.z;
    return slot.w;
}

inline float3 voxel_sample_trilinear_gpu(
    device const float4* vbuf,
    float3 bmin, float3 ext, uint3 dims, uint vox_off,
    float3 p
) {
    float3 u = (p - bmin) / ext;
    if (any(u < float3(0.0f)) || any(u > float3(1.0f))) return float3(0.0f);
    float3 f = clamp(u * float3(dims) - 0.5f, float3(0.0f), float3(dims) - 1.0f);
    uint3 c0 = uint3(f);
    uint3 c1 = min(c0 + uint3(1u), dims - uint3(1u));
    float3 t = f - float3(c0);
    uint nx = dims.x, ny = dims.y;
    float3 v000 = vbuf[vox_off + c0.x + nx * (c0.y + ny * c0.z)].xyz;
    float3 v100 = vbuf[vox_off + c1.x + nx * (c0.y + ny * c0.z)].xyz;
    float3 v010 = vbuf[vox_off + c0.x + nx * (c1.y + ny * c0.z)].xyz;
    float3 v110 = vbuf[vox_off + c1.x + nx * (c1.y + ny * c0.z)].xyz;
    float3 v001 = vbuf[vox_off + c0.x + nx * (c0.y + ny * c1.z)].xyz;
    float3 v101 = vbuf[vox_off + c1.x + nx * (c0.y + ny * c1.z)].xyz;
    float3 v011 = vbuf[vox_off + c0.x + nx * (c1.y + ny * c1.z)].xyz;
    float3 v111 = vbuf[vox_off + c1.x + nx * (c1.y + ny * c1.z)].xyz;
    float3 c00 = mix(v000, v100, t.x);
    float3 c10 = mix(v010, v110, t.x);
    float3 c01 = mix(v001, v101, t.x);
    float3 c11 = mix(v011, v111, t.x);
    float3 c0_ = mix(c00, c10, t.y);
    float3 c1_ = mix(c01, c11, t.y);
    return max(mix(c0_, c1_, t.z), float3(0.0f));
}

inline float3 voxel_planck_blackbody_gpu(float temp_k) {
    if (temp_k < 800.0f) return float3(0.0f);
    float t = clamp(temp_k, 800.0f, 4200.0f);
    float3 x = float3(23586.506f, 26644.016f, 31277.758f) / t;
    float3 denom = max(float3(1.0f) - exp(-x), float3(1e-6f));
    float3 bb = float3(0.7772628f, 1.4292578f, 3.186905f) * exp(float3(16.537666f) - x) / denom;
    float fade = clamp((t - 800.0f) / 150.0f, 0.0f, 1.0f);
    float s = fade * fade * (3.0f - 2.0f * fade);
    return bb * s;
}

inline float3 voxel_eval_emission_gpu(
    float dens, float temp_raw, float flame,
    float density_scale, float albedo_luma, float emit_scale,
    float temp_scale, float ambient_k
) {
    if (emit_scale <= 1e-6f) return float3(0.0f);
    float sigma_a = (dens * density_scale) * (1.0f - clamp(albedo_luma, 0.0f, 1.0f));
    float temp_k = ambient_k + temp_raw * temp_scale;
    float3 emit = voxel_planck_blackbody_gpu(temp_k) * sigma_a;
    if (flame > 1e-4f) {
        float3 core = voxel_planck_blackbody_gpu(max(temp_k, 1650.0f)) * (flame * 0.85f);
        float3 ch_blue = float3(0.18f, 0.42f, 1.0f) * (flame * 0.35f * exp(-2.0f * dens));
        emit += core + ch_blue;
    }
    return emit * emit_scale;
}

inline float voxel_transmittance_gpu(
    device const float4* vbuf,
    float3 o, float3 d, float t_min, float t_max,
    thread uint& rng
) {
    float4 h0 = vbuf[0];
    float4 h1 = vbuf[1];
    if (h1.w <= 1e-6f) return 1.0f;
    float3 bmin = h0.xyz, bmax = h1.xyz;
    float t_enter, t_exit;
    if (!voxel_intersect_aabb_gpu(o, d, t_min, t_max, bmin, bmax, t_enter, t_exit)) return 1.0f;
    float dens_scale = h0.w;
    float4 h3 = vbuf[3], h4 = vbuf[4], h5 = vbuf[5];
    uint3 dims = uint3(as_type<uint>(h3.x), as_type<uint>(h3.y), as_type<uint>(h3.z));
    uint3 mdims = uint3(as_type<uint>(h4.x), as_type<uint>(h4.y), as_type<uint>(h4.z));
    uint maj_off = as_type<uint>(h5.z);
    uint vox_off = as_type<uint>(h5.w);
    float3 ext = max(bmax - bmin, float3(1e-6f));
    float3 cell_sz = ext / float3(mdims);
    float3 p0 = o + d * t_enter;
    int3 c = clamp(int3(floor((p0 - bmin) / ext * float3(mdims))), int3(0), int3(mdims) - int3(1));
    int3 step_v = int3((d.x >= 0.0f) ? 1 : -1, (d.y >= 0.0f) ? 1 : -1, (d.z >= 0.0f) ? 1 : -1);
    float3 td = float3(
        (abs(d.x) > 1e-8f) ? (cell_sz.x / abs(d.x)) : 1e30f,
        (abs(d.y) > 1e-8f) ? (cell_sz.y / abs(d.y)) : 1e30f,
        (abs(d.z) > 1e-8f) ? (cell_sz.z / abs(d.z)) : 1e30f
    );
    float3 tn = float3(
        (abs(d.x) > 1e-8f) ? max((bmin.x + float(c.x + (d.x >= 0.0f ? 1 : 0)) * cell_sz.x - o.x) / d.x, t_enter) : 1e30f,
        (abs(d.y) > 1e-8f) ? max((bmin.y + float(c.y + (d.y >= 0.0f ? 1 : 0)) * cell_sz.y - o.y) / d.y, t_enter) : 1e30f,
        (abs(d.z) > 1e-8f) ? max((bmin.z + float(c.z + (d.z >= 0.0f ? 1 : 0)) * cell_sz.z - o.z) / d.z, t_enter) : 1e30f
    );

    float tr = 1.0f;
    float t_cur = t_enter;
    uint max_dda = (mdims.x + mdims.y + mdims.z) * 2u + 8u;
    for (uint iter = 0u; iter < max_dda; ++iter) {
        float t_cell_end = min(t_exit, min(tn.x, min(tn.y, tn.z)));
        uint mi = uint(c.x) + mdims.x * (uint(c.y) + mdims.y * uint(c.z));
        float maj = voxel_read_majorant_gpu(vbuf, maj_off, mi);
        if (maj > 1e-6f && t_cell_end > t_cur) {
            float t = t_cur;
            for (uint k = 0u; k < 256u; ++k) {
                float dt = -log(max(1.0f - clamp(rng_f32(rng), 0.0f, 0.999999f), 1e-7f)) / maj;
                t += dt;
                if (t >= t_cell_end) break;
                float3 val = voxel_sample_trilinear_gpu(vbuf, bmin, ext, dims, vox_off, o + d * t);
                float sigma_t = val.x * dens_scale;
                tr *= clamp(1.0f - sigma_t / maj, 0.0f, 1.0f);
                if (tr < 1e-3f) return 0.0f;
            }
        }
        t_cur = t_cell_end;
        if (t_cur >= t_exit - 1e-6f) break;
        if (tn.x <= tn.y && tn.x <= tn.z) {
            c.x += step_v.x; tn.x += td.x;
            if (c.x < 0 || c.x >= int(mdims.x)) break;
        } else if (tn.y <= tn.z) {
            c.y += step_v.y; tn.y += td.y;
            if (c.y < 0 || c.y >= int(mdims.y)) break;
        } else {
            c.z += step_v.z; tn.z += td.z;
            if (c.z < 0 || c.z >= int(mdims.z)) break;
        }
    }
    return tr;
}

inline bool voxel_delta_track_gpu(
    device const float4* vbuf,
    float3 o, float3 d, float t_min, float t_max,
    thread uint& rng,
    thread float& out_t_hit,
    thread float3& out_emit
) {
    out_emit = float3(0.0f);
    out_t_hit = t_max;
    float4 h0 = vbuf[0];
    float4 h1 = vbuf[1];
    if (h1.w <= 1e-6f) return false;
    float3 bmin = h0.xyz, bmax = h1.xyz;
    float t_enter, t_exit;
    if (!voxel_intersect_aabb_gpu(o, d, t_min, t_max, bmin, bmax, t_enter, t_exit)) return false;
    float dens_scale = h0.w;
    float4 h2 = vbuf[2], h3 = vbuf[3], h4 = vbuf[4], h5 = vbuf[5];
    float albedo_luma = luma(h2.xyz);
    uint3 dims = uint3(as_type<uint>(h3.x), as_type<uint>(h3.y), as_type<uint>(h3.z));
    float emit_scale = h3.w;
    uint3 mdims = uint3(as_type<uint>(h4.x), as_type<uint>(h4.y), as_type<uint>(h4.z));
    float temp_scale = h4.w;
    float ambient_k = h5.x;
    uint maj_off = as_type<uint>(h5.z);
    uint vox_off = as_type<uint>(h5.w);
    float3 ext = max(bmax - bmin, float3(1e-6f));
    float3 cell_sz = ext / float3(mdims);
    float3 p0 = o + d * t_enter;
    int3 c = clamp(int3(floor((p0 - bmin) / ext * float3(mdims))), int3(0), int3(mdims) - int3(1));
    int3 step_v = int3((d.x >= 0.0f) ? 1 : -1, (d.y >= 0.0f) ? 1 : -1, (d.z >= 0.0f) ? 1 : -1);
    float3 td = float3(
        (abs(d.x) > 1e-8f) ? (cell_sz.x / abs(d.x)) : 1e30f,
        (abs(d.y) > 1e-8f) ? (cell_sz.y / abs(d.y)) : 1e30f,
        (abs(d.z) > 1e-8f) ? (cell_sz.z / abs(d.z)) : 1e30f
    );
    float3 tn = float3(
        (abs(d.x) > 1e-8f) ? max((bmin.x + float(c.x + (d.x >= 0.0f ? 1 : 0)) * cell_sz.x - o.x) / d.x, t_enter) : 1e30f,
        (abs(d.y) > 1e-8f) ? max((bmin.y + float(c.y + (d.y >= 0.0f ? 1 : 0)) * cell_sz.y - o.y) / d.y, t_enter) : 1e30f,
        (abs(d.z) > 1e-8f) ? max((bmin.z + float(c.z + (d.z >= 0.0f ? 1 : 0)) * cell_sz.z - o.z) / d.z, t_enter) : 1e30f
    );

    bool has_emit = (emit_scale > 1e-6f);
    float t_cur = t_enter;
    uint max_dda = (mdims.x + mdims.y + mdims.z) * 2u + 8u;
    for (uint iter = 0u; iter < max_dda; ++iter) {
        float t_cell_end = min(t_exit, min(tn.x, min(tn.y, tn.z)));
        uint mi = uint(c.x) + mdims.x * (uint(c.y) + mdims.y * uint(c.z));
        float maj = voxel_read_majorant_gpu(vbuf, maj_off, mi);
        if (maj > 1e-6f && t_cell_end > t_cur) {
            float t = t_cur;
            for (uint k = 0u; k < 256u; ++k) {
                float dt = -log(max(1.0f - clamp(rng_f32(rng), 0.0f, 0.999999f), 1e-7f)) / maj;
                t += dt;
                if (t >= t_cell_end) break;
                float3 val = voxel_sample_trilinear_gpu(vbuf, bmin, ext, dims, vox_off, o + d * t);
                if (has_emit) {
                    float3 le = voxel_eval_emission_gpu(val.x, val.y, val.z, dens_scale, albedo_luma, emit_scale, temp_scale, ambient_k);
                    out_emit += le * (1.0f / maj);
                }
                float sigma_t = val.x * dens_scale;
                if (sigma_t > 1e-6f && rng_f32(rng) * maj < sigma_t) {
                    out_t_hit = t;
                    return true;
                }
            }
        }
        t_cur = t_cell_end;
        if (t_cur >= t_exit - 1e-6f) break;
        if (tn.x <= tn.y && tn.x <= tn.z) {
            c.x += step_v.x; tn.x += td.x;
            if (c.x < 0 || c.x >= int(mdims.x)) break;
        } else if (tn.y <= tn.z) {
            c.y += step_v.y; tn.y += td.y;
            if (c.y < 0 || c.y >= int(mdims.y)) break;
        } else {
            c.z += step_v.z; tn.z += td.z;
            if (c.z < 0 || c.z >= int(mdims.z)) break;
        }
    }
    return false;
}

// ── KERNEL 2: GPU Cycles-Lite Unbiased Path Tracer (2-Level HW-BVH + ZSobol + Power-CDF/RIS + Adaptive + Hero Dispersion) ──
kernel void kernel_pathtrace(
    instance_acceleration_structure accel [[buffer(0)]],
    device const GpuVertex* verts [[buffer(1)]],
    device const uint* tri_indices [[buffer(2)]],
    device const uint* tri_mats [[buffer(3)]],
    device const GpuInstance* instances [[buffer(4)]],
    device const GpuMaterial* mats [[buffer(5)]],
    device const GpuTexDesc* tex_descs [[buffer(6)]],
    device const uchar* tex_pixels [[buffer(7)]],
    device const GpuLight* lights [[buffer(8)]],
    device const GpuEnvHeader* env_hdr [[buffer(9)]],
    device const float4* env_pix [[buffer(10)]],
    device const float* env_row_cdf [[buffer(11)]],
    device const float* env_cond_cdf [[buffer(12)]],
    device const GpuFrameParams* fp_ptr [[buffer(13)]],
    device GpuPixelOut* out_buf [[buffer(14)]],
    device half4* rr_diff_out [[buffer(15)]],   // rgb = diff_irrad, a = spp
    device half4* rr_spec_out [[buffer(16)]],   // rgb = spec_irrad, a = hit_dist
    device half4* rr_diff_alb [[buffer(17)]],   // rgb = diff_albedo, a = valid (1/0)
    device half4* rr_spec_alb [[buffer(18)]],   // rgb = spec_albedo, a = bypass (1/0)
    device float4* rr_wpos [[buffer(19)]],      // xyz = world hit pos, w = emit_luma_flag
    device half4* rr_emit_out [[buffer(20)]],   // rgb = primary emission, a = 0
    device const uint4* shader_ops [[buffer(21)]],
    device const GpuDecal* decals [[buffer(22)]],
    device atomic_uint* guide_accum [[buffer(23)]],
    device const float* guide_cdf [[buffer(24)]],
    device const float4* voxel_data [[buffer(25)]],
    device const uint2* obj_link_masks [[buffer(26)]],
    device float4* light_group_out [[buffer(27)]],
    uint2 gid [[thread_position_in_grid]]
) {
    GpuFrameParams fp = *fp_ptr;
    uint w = fp.dims_spp_bounces.x, h = fp.dims_spp_bounces.y;
    gid.y += fp.flags_seed.w; // first scanline of this path-tracing dispatch
    if (gid.x >= w || gid.y >= h) return;
    uint idx = gid.y * w + gid.x;

    uint spp = max(fp.dims_spp_bounces.z, 1u);
    uint max_b = fp.dims_spp_bounces.w;
    uint num_decals = fp.flags_seed.x;
    uint n_lights = fp.flags_seed.y;
    float pix_ign = fract(52.9829189f * fract(0.06711056f * float(gid.x) + 0.00583715f * float(gid.y)));
    bool has_mask = FC_HAS_ALPHA_MASK && ((fp.opts.x & 2u) != 0u);
    bool has_area_lights = FC_HAS_AREA_LIGHTS && ((fp.opts.x & 4u) != 0u);
    float adaptive_thr = fp.path_clamp.w;
    uint log2_spp = 0u;
    {
        uint t_spp = 1u;
        while (t_spp < spp && log2_spp < 12u) {
            t_spp <<= 1u;
            log2_spp += 1u;
        }
    }
    uint rng = (gid.x * 1973u ^ gid.y * 9277u ^ (fp.flags_seed.z * 26699u + 911u)) | 1u;
    uint pix_hash = hash_u32(gid.x ^ (gid.y << 16u) ^ fp.flags_seed.z);

    float3 sum_rad = float3(0.0f);
    float3 sum_diff = float3(0.0f);
    float3 sum_spec = float3(0.0f);
    float3 sum_lg[8];
    uint num_lg = FC_HAS_LIGHT_GROUPS ? min(uint(fp.aperture_scale.y + 0.5f), 8u) : 0u;
    if (FC_HAS_LIGHT_GROUPS) {
        for (uint g = 0u; g < 8u; ++g) sum_lg[g] = float3(0.0f);
    }
    float alpha_acc = 0.0f;
    float w_mean = 0.0f, w_m2 = 0.0f;
    bool saw_surface = false;
    uint samples_taken = 0u;

    float3 prim_alb = float3(1.0f);
    float3 prim_diff_a = float3(1.0f);
    float3 prim_spec_a = float3(0.04f);
    float3 prim_emit = float3(0.0f);
    float3 prim_pos = float3(0.0f);
    float3 prim_n = float3(0.0f);
    float prim_z = 1e30f;
    float prim_r = 1.0f;
    float prim_valid = 0.0f;
    float refl_dist_acc = 0.0f;
    float refl_dist_cnt = 0.0f;
    uint prim_oid = 0u;
    uint prim_mid = 0u;
    uint prim_bypass = 0u;
    float sh_hits_f = 0.0f, sh_tests_f = 0.0f;

    uint n_bands = sizeof(path_spectrum) / sizeof(path_spectrum[0]);
    bool use_hero_cv = (spp >= 4u);
    GpuProbeCache probe_cache;
    probe_cache.valid = false;
    probe_cache.obj_id = 0u;
    probe_cache.pos = float3(0.0f);
    probe_cache.gn = float3(0.0f, 0.0f, 1.0f);
    probe_cache.beveled_n = float3(0.0f, 0.0f, 1.0f);
    probe_cache.ray_convexity = 0.0f;
    probe_cache.concavity = 0.0f;
    probe_cache.joint_prox = 0.0f;

    for (uint s = 0u; s < spp; ++s) {
        float2 u_pix = float2(0.5f);
        float2 u_lens = float2(0.0f);
        {
            // Owen-scrambled ZSobol for blue-noise pixel AA + lens bokeh (zero live registers inside bounce loop).
            ZSobolState zs = zsobol_init(gid.x, gid.y, s, log2_spp, fp.flags_seed.z);
            if (spp > 1u) u_pix = zsobol_next_2d(zs);
            u_lens = zsobol_lens_sample(zs, fp.lens.x > 0.0f);
        }
        float3 ray_o;
        float3 ray_d = generate_primary_dir(gid, fp, u_pix, ray_o);
        if (fp.lens.x > 0.0f) {
            sample_lens(fp, u_lens, ray_o, ray_d);
        }
        float3 camera_origin = ray_o, camera_dir = ray_d;
        uint path_seed = rng, next_seed = rng;
        uint pass_limit = 1u;
        uint hero_band = 1u + ((s + pix_hash) % (n_bands - 1u));
        float3 sample_rad = 0.0f, sample_diff = 0.0f, sample_spec = 0.0f;
        float3 sample_lg[8];
        float3 middle_lg[8];
        if (FC_HAS_LIGHT_GROUPS) {
            for (uint g = 0u; g < 8u; ++g) {
                sample_lg[g] = float3(0.0f);
                middle_lg[g] = float3(0.0f);
            }
        }
        float sample_alpha = 1.0f;
        bool sample_hit_surf = false;
        float3 middle_rad = 0, middle_diff = 0, middle_spec = 0;

        // Control-variate hero-wavelength spectral dispersion (unbiased 2-pass for spp>=4, exact for dispersion=0/1e-8).
        for (uint pass = 0u; pass < pass_limit; ++pass) {
            uint band = (pass == 0u) ? 0u : (use_hero_cv ? hero_band : pass);
            rng = path_seed;
            ray_o = camera_origin;
            ray_d = camera_dir;
            float t_min = fp.cam_pos_near.w;
            float t_max = fp.cam_fwd_far.w;

            float3 rad = float3(0.0f);
            float3 s_diff = float3(0.0f);
            float3 s_spec = float3(0.0f);
            float3 lg_rad[8];
            if (FC_HAS_LIGHT_GROUPS) {
                for (uint g = 0u; g < 8u; ++g) lg_rad[g] = float3(0.0f);
            }
            float3 thru = float3(1.0f);
            float last_pdf = 1.0f;
            bool last_delta = true;
            uint last_hit_oid = 0u;
            float guide_param = FC_HAS_GUIDE ? fp.aperture_scale.w : 0.0f;
            bool guide_pilot = FC_HAS_GUIDE && (guide_param > 0.0f);
            bool guide_use = FC_HAS_GUIDE && (guide_param < 0.0f);
            float guide_inv_cell = FC_HAS_GUIDE ? abs(guide_param) : 0.0f;
            bool has_prev_g = false;
            uint prev_g_cell = 0u;
            uint prev_g_bin = 0u;
            float3 prev_g_thru = float3(1.0f);
            bool first_is_spec = false;
            uint caustic_state = 0u;
            float min_r = 0.0f;
            float s_alpha = 1.0f;

            for (uint bounce = 0u; bounce <= max_b; ++bounce) {
                uint ray_mask = (bounce == 0u) ? MASK_ALL_VISIBLE : MASK_ALL_BOUNCE;
                HitInfo hit;
                bool mesh_hit = false;
                if (!FC_HAS_BLEND_OR_COLL) {
                    mesh_hit = hw_closest(accel, has_mask, verts, tri_indices, tri_mats, instances, mats, tex_descs, tex_pixels, ray_o, ray_d, t_min, t_max, hit, false, ray_mask, FC_HAS_CURVES);
                } else {
                for (uint cseg = 0u; cseg < 6u; ++cseg) {
                    mesh_hit = hw_closest(accel, has_mask, verts, tri_indices, tri_mats, instances, mats, tex_descs, tex_pixels, ray_o, ray_d, t_min, t_max, hit, false, ray_mask, FC_HAS_CURVES);
                    if (!mesh_hit) break;
                    GpuInstance c_inst = instances[hit.inst_id];
                    uint c_mid = resolve_mat_idx(c_inst, hit.prim_id, tri_mats);
                    GpuMaterial c_mat = mats[c_mid];
                    uint c_flags = as_type<uint>(c_mat.tex_ids_b.w);
                    bool c_is_blend = ((c_flags & 2048u) != 0u) && (c_mat.alpha_uv_rot.x < 0.985f);
                    if (c_is_blend && cseg < 5u) {
                        Surface bsp = resolve_surface(hit, ray_o, ray_d, verts, tri_indices, tri_mats, instances, mats, tex_descs, tex_pixels, shader_ops, bounce, FC_HAS_CURVES);
                        float a = clamp(c_mat.alpha_uv_rot.x, 0.0f, 1.0f);
                        float3 bwo = normalize(-ray_d);
                        float bnov = clamp(dot(bsp.n, bwo), 0.01f, 1.0f);
                        float bf0 = pow((bsp.ior - 1.0f) / (bsp.ior + 1.0f), 2.0f) * bsp.spec_w;
                        float3 br_dir = normalize(reflect(-bwo, bsp.n));
                        float3 b_spec = eval_env_mip(br_dir, bsp.roughness, *env_hdr, env_pix) * env_brdf_approx(float3(bf0), bsp.roughness, bnov);
                        float3 b_diff = eval_env_sh(bsp.n, *env_hdr) * bsp.base_color * INV_PI;
                        float diff_w = (a < 0.25f && bsp.metalness < 0.05f) ? (a * a) : a;
                        float3 glass_c = clamp_path(thru * (b_spec + diff_w * b_diff + bsp.emission), bounce, fp.path_clamp);
                        rad += glass_c;
                        if (FC_HAS_LIGHT_GROUPS) lg_rad[0] += glass_c;
                        if (bounce == 0u) {
                            if (pass == 0u && s == 0u) prim_emit += glass_c;
                        } else {
                            if (first_is_spec) s_spec += glass_c; else s_diff += glass_c;
                        }
                        thru *= (1.0f - a);
                        ray_o = bsp.pos + ray_d * 2e-4f;
                        t_min = 1e-4f;
                        mesh_hit = false;
                        continue;
                    }
                    float3 c_ax = c_mat.det7.xyz;
                    if (dot(c_ax, c_ax) <= 0.25f) break;
                    // Volume-Bragg collimated holographic optical element: emit inside eyebox, pass straight through.
                    float3 hit_p = ray_o + ray_d * hit.t;
                    float cos_a = dot(-ray_d, c_ax);
                    float eye_cos = c_mat.det7.w;
                    if (cos_a > eye_cos) {
                        float edge = clamp((cos_a - eye_cos) / max(1.0f - eye_cos, 1e-4f), 0.0f, 1.0f);
                        float gain = edge * edge * (3.0f - 2.0f * edge);
                        gain *= eval_laser_speckle_gain_gpu(hit_p, c_mat.det8.x, c_mat.det8.y);
                        float3 em_c = clamp_path(thru * c_mat.emit_coat_fuzz_r.xyz * gain, bounce, fp.path_clamp);
                        rad += em_c;
                        if (FC_HAS_LIGHT_GROUPS) lg_rad[0] += em_c;
                        if (bounce == 0u && max(max(em_c.x, em_c.y), em_c.z) > 1e-4f) {
                            prim_bypass = 1u;
                            if (pass == 0u && s == 0u) prim_emit += em_c;
                        } else if (bounce > 0u) {
                            if (first_is_spec) s_spec += em_c; else s_diff += em_c;
                        }
                    }
                    ray_o = hit_p + ray_d * 1e-4f;
                    t_min = 1e-4f;
                    mesh_hit = false;
                }
                }
                float t_best = mesh_hit ? hit.t : t_max;
                bool area_hit = false;
                float3 area_emission = float3(0.0f);
                float area_pdf = 1.0f;
                uint area_hit_li = 0u;
                if (has_area_lights) {
                    area_hit = intersect_area_lights(lights, n_lights, ray_o, ray_d, t_min,
                                                     t_best, area_emission, area_pdf, tex_descs, tex_pixels, bounce == 0u,
                                                     last_hit_oid, obj_link_masks, area_hit_li);
                }

                // 3D Heterogeneous Voxel Smoke & Blackbody Fire (Woodcock delta tracking + Kirchhoff emission)
                if (FC_HAS_VOXEL_VOL) {
                    float t_vv = t_best;
                    float3 vv_emit = float3(0.0f);
                    bool vv_hit = voxel_delta_track_gpu(voxel_data, ray_o, ray_d, t_min, t_best, rng, t_vv, vv_emit);
                    if (max(max(vv_emit.x, vv_emit.y), vv_emit.z) > 1e-6f) {
                        float3 em_c = clamp_path(thru * vv_emit, bounce, fp.path_clamp);
                        rad += em_c;
                        if (FC_HAS_LIGHT_GROUPS) lg_rad[0] += em_c;
                        if (bounce == 0u) {
                            s_diff += em_c;
                        } else if (first_is_spec) {
                            s_spec += em_c;
                        } else {
                            s_diff += em_c;
                        }
                    }
                    if (vv_hit) {
                        // Preserve strictly deterministic solid-surface AOVs behind semi-transparent
                        // smoke/fire on sample 0 so OIDN cleanAux never sees 1-spp salt-and-pepper
                        // between floor/mesh hits and sky across the volume silhouette.
                        if (pass == 0u && bounce == 0u && s == 0u && mesh_hit && !area_hit) {
                            Surface sp_bg = resolve_surface(hit, ray_o, ray_d, verts, tri_indices, tri_mats, instances, mats, tex_descs, tex_pixels, shader_ops, 0u, FC_HAS_CURVES);
                            prim_alb = sp_bg.base_color;
                            prim_n = sp_bg.n;
                            prim_z = hit.t;
                            prim_r = sp_bg.roughness;
                            prim_pos = sp_bg.pos;
                            prim_valid = 1.0f;
                            prim_oid = sp_bg.obj_id;
                            prim_mid = sp_bg.mat_id;
                            float f0_bg = pow((sp_bg.ior - 1.0f) / (sp_bg.ior + 1.0f), 2.0f) * sp_bg.spec_w;
                            prim_diff_a = max(sp_bg.base_color * ((1.0f - sp_bg.metalness) * (1.0f - sp_bg.trans_w)), float3(0.04f));
                            prim_spec_a = max(mix(float3(f0_bg), sp_bg.base_color, sp_bg.metalness), float3(0.04f));
                        }
                        float3 p_vol = ray_o + ray_d * t_vv;
                        float4 vh2 = voxel_data[2];
                        float3 vv_alb = vh2.xyz;
                        float vv_g = clamp(vh2.w, -0.95f, 0.95f);
                        if (bounce == 0u && pass == 0u) {
                            sample_hit_surf = true;
                        }
                        thru *= vv_alb;
                        uint shadow_flags_v = (bounce >= 2u) ? (fp.opts.x & ~1u) : fp.opts.x;

                        if (FC_HAS_LIGHTS && n_lights > 0u) {
                            uint li = pick_light_cdf(lights, n_lights, rng_f32(rng));
                            float l_pick_pdf = lights[li].cdf_info.x;
                            float3 wi_v, lrad_v;
                            float ldist_v, lpdf_v;
                            bool is_d_v;
                            if (sample_gpu_light(lights[li], p_vol, rng_f32_2(rng), wi_v, ldist_v, lrad_v, lpdf_v, is_d_v, tex_descs, tex_pixels)) {
                                float phase = vol_eval_hg(dot(ray_d, wi_v), vv_g);
                                float p_src = max(lpdf_v * l_pick_pdf, 1e-6f);
                                float3 unocc = thru * lrad_v * (phase / p_src);
                                if (max(max(unocc.x, unocc.y), unocc.z) > 1e-4f) {
                                    float3 tr = shadow_transmittance(accel, shadow_flags_v, verts, tri_indices, tri_mats, instances, mats, tex_descs, tex_pixels, p_vol, wi_v, max(ldist_v - 1e-4f, 1e-4f), as_type<uint>(lights[li].shape.w), obj_link_masks);
                                    if (any(tr > 0.0f)) {
                                        float vv_tr = voxel_transmittance_gpu(voxel_data, p_vol, wi_v, 1e-4f, ldist_v, rng);
                                        if (vv_tr > 1e-4f) {
                                            tr *= vv_tr;
                                            if (FC_HAS_FOG && env_hdr->vol_sigma.w > 1e-6f) {
                                                tr *= exp(-vol_optical_depth(p_vol, wi_v, min(ldist_v, env_hdr->vol_params.y), *env_hdr));
                                            }
                                            float w_mis = is_d_v ? 1.0f : power_heuristic(p_src, phase);
                                            float3 c = clamp_path(unocc * tr * w_mis, bounce, fp.path_clamp);
                                            rad += c;
                                            if (FC_HAS_LIGHT_GROUPS) lg_rad[as_type<uint>(lights[li].cdf_info.w) & 7u] += c;
                                            if (first_is_spec) s_spec += c; else s_diff += c;
                                        }
                                    }
                                }
                            }
                        }

                        if (!FC_FLAT_ENV && as_type<float>(env_hdr->dims.z) > 1e-6f) {
                            float3 wi_e, erad_e;
                            float epdf_e;
                            sample_env(rng_f32_2(rng), *env_hdr, env_pix, env_row_cdf, env_cond_cdf, wi_e, erad_e, epdf_e);
                            float phase = vol_eval_hg(dot(ray_d, wi_e), vv_g);
                            float3 unocc = thru * erad_e * (phase / max(epdf_e, 1e-6f));
                            if (max(max(unocc.x, unocc.y), unocc.z) > 1e-4f) {
                                float3 tr = shadow_transmittance(accel, shadow_flags_v, verts, tri_indices, tri_mats, instances, mats, tex_descs, tex_pixels, p_vol, wi_e, 1e6f, 0xFFFFFFFFu, obj_link_masks);
                                if (any(tr > 0.0f)) {
                                    float vv_tr = voxel_transmittance_gpu(voxel_data, p_vol, wi_e, 1e-4f, 1e6f, rng);
                                    if (vv_tr > 1e-4f) {
                                        tr *= vv_tr;
                                        if (FC_HAS_FOG && env_hdr->vol_sigma.w > 1e-6f) {
                                            tr *= exp(-vol_optical_depth(p_vol, wi_e, env_hdr->vol_params.y, *env_hdr));
                                        }
                                        float w_mis = power_heuristic(epdf_e, phase);
                                        float3 c = clamp_path(unocc * tr * w_mis, bounce, fp.path_clamp);
                                        rad += c;
                                        if (FC_HAS_LIGHT_GROUPS) lg_rad[0] += c;
                                        if (first_is_spec) s_spec += c; else s_diff += c;
                                    }
                                }
                            }
                        }

                        if (bounce == max_b) break;
                        float3 old_d = ray_d;
                        ray_d = vol_sample_hg(old_d, vv_g, rng_f32_2(rng));
                        ray_o = p_vol;
                        t_min = 1e-4f;
                        t_max = 1e6f;
                        last_delta = false;
                        last_hit_oid = 0u;
                        last_pdf = max(vol_eval_hg(dot(old_d, ray_d), vv_g), 1e-5f);
                        min_r = max(min_r, 0.5f);
                        float max_thru = max(max(thru.x, thru.y), thru.z);
                        if (bounce >= 2u || max_thru < 0.95f) {
                            float p_surv = clamp(max_thru, 0.05f, 0.95f);
                            if (rng_f32(rng) > p_surv) break;
                            thru *= (1.0f / p_surv);
                        }
                        continue;
                    }
                }

                // Physically based participating media:
                // - Bounce 0 (camera ray): variance-reduced transmittance split (deterministic T on surface +
                //   truncated-CDF single-scattering NEE weighted by 1 - T on every sample, keeping MetalRR G-buffer 100% intact).
                // - Bounce >= 1: full free-flight volumetric multi-scattering with Henyey-Greenstein phase sampling.
                if (FC_HAS_FOG && env_hdr->vol_sigma.w > 1e-6f) {
                    float vol_max_d = env_hdr->vol_params.y;
                    float t_seg = min(t_best, vol_max_d);
                    float vol_d0 = env_hdr->vol_sigma.w;
                    float vol_g = env_hdr->vol_params.x;
                    if (bounce == 0u) {
                        float t_vol = 0.0f;
                        float tr_seg = 1.0f;
                        if (vol_sample_truncated(ray_o, ray_d, t_seg, rng_f32(rng), *env_hdr, t_vol, tr_seg)) {
                            float scatter_w = 1.0f - tr_seg;
                            float3 p_vol = ray_o + ray_d * t_vol;
                            float3 v_thru = thru * scatter_w;
                            float3 v_em = env_hdr->vol_emit.xyz;
                            if (any(v_em > float3(0.0f))) {
                                float3 em_c = clamp_path(v_thru * (v_em / max(vol_d0, 1e-6f)), 0u, fp.path_clamp);
                                rad += em_c;
                                if (FC_HAS_LIGHT_GROUPS) lg_rad[0] += em_c;
                                s_diff += em_c;
                            }
                            v_thru *= env_hdr->vol_sigma.xyz;

                            if (n_lights > 0u) {
                                uint li = pick_light_cdf(lights, n_lights, rng_f32(rng));
                                float l_pick_pdf = lights[li].cdf_info.x;
                                float3 wi_v, lrad_v;
                                float ldist_v, lpdf_v;
                                bool is_d_v;
                                if (sample_gpu_light(lights[li], p_vol, rng_f32_2(rng), wi_v, ldist_v, lrad_v, lpdf_v, is_d_v, tex_descs, tex_pixels)) {
                                    float phase = vol_eval_hg(dot(ray_d, wi_v), vol_g);
                                    float p_src = max(lpdf_v * l_pick_pdf, 1e-6f);
                                    float3 unocc = v_thru * lrad_v * (phase / p_src);
                                    if (max(max(unocc.x, unocc.y), unocc.z) > 1e-4f) {
                                        float3 tr = shadow_transmittance(accel, fp.opts.x, verts, tri_indices, tri_mats, instances, mats, tex_descs, tex_pixels, p_vol, wi_v, ldist_v - 1e-4f, as_type<uint>(lights[li].shape.w), obj_link_masks);
                                        if (any(tr > 0.0f)) {
                                            tr *= exp(-vol_optical_depth(p_vol, wi_v, min(ldist_v, vol_max_d), *env_hdr));
                                            float3 c = clamp_path(unocc * tr, 0u, fp.path_clamp);
                                            rad += c;
                                            if (FC_HAS_LIGHT_GROUPS) lg_rad[as_type<uint>(lights[li].cdf_info.w) & 7u] += c;
                                            s_diff += c;
                                        }
                                    }
                                }
                            }

                            if (as_type<float>(env_hdr->dims.z) > 1e-6f) {
                                float3 wi_e, erad_e;
                                float epdf_e;
                                sample_env(rng_f32_2(rng), *env_hdr, env_pix, env_row_cdf, env_cond_cdf, wi_e, erad_e, epdf_e);
                                float phase = vol_eval_hg(dot(ray_d, wi_e), vol_g);
                                float3 unocc = v_thru * erad_e * (phase / max(epdf_e, 1e-6f));
                                if (max(max(unocc.x, unocc.y), unocc.z) > 1e-4f) {
                                    float3 tr = shadow_transmittance(accel, fp.opts.x, verts, tri_indices, tri_mats, instances, mats, tex_descs, tex_pixels, p_vol, wi_e, 1e6f, 0xFFFFFFFFu, obj_link_masks);
                                    if (any(tr > 0.0f)) {
                                        tr *= exp(-vol_optical_depth(p_vol, wi_e, vol_max_d, *env_hdr));
                                        float3 c = clamp_path(unocc * tr, 0u, fp.path_clamp);
                                        rad += c;
                                        if (FC_HAS_LIGHT_GROUPS) lg_rad[0] += c;
                                        s_diff += c;
                                    }
                                }
                            }
                        }
                        thru *= tr_seg;
                    } else {
                        float t_vol = 0.0f;
                        if (vol_sample_free_flight(ray_o, ray_d, t_seg, rng_f32(rng), *env_hdr, t_vol)) {
                            float3 p_vol = ray_o + ray_d * t_vol;
                            float3 v_em = env_hdr->vol_emit.xyz;
                            if (any(v_em > float3(0.0f))) {
                                float3 em_c = clamp_path(thru * (v_em / max(vol_d0, 1e-6f)), bounce, fp.path_clamp);
                                rad += em_c;
                                if (FC_HAS_LIGHT_GROUPS) lg_rad[0] += em_c;
                                if (first_is_spec) s_spec += em_c; else s_diff += em_c;
                            }
                            thru *= env_hdr->vol_sigma.xyz;
                            uint shadow_flags_v = (bounce >= 2u) ? (fp.opts.x & ~1u) : fp.opts.x;

                            if (n_lights > 0u) {
                                uint li = pick_light_cdf(lights, n_lights, rng_f32(rng));
                                float l_pick_pdf = lights[li].cdf_info.x;
                                float3 wi_v, lrad_v;
                                float ldist_v, lpdf_v;
                                bool is_d_v;
                                if (sample_gpu_light(lights[li], p_vol, rng_f32_2(rng), wi_v, ldist_v, lrad_v, lpdf_v, is_d_v, tex_descs, tex_pixels)) {
                                    float phase = vol_eval_hg(dot(ray_d, wi_v), vol_g);
                                    float p_src = max(lpdf_v * l_pick_pdf, 1e-6f);
                                    float3 unocc = thru * lrad_v * (phase / p_src);
                                    if (max(max(unocc.x, unocc.y), unocc.z) > 1e-4f) {
                                        float3 tr = shadow_transmittance(accel, shadow_flags_v, verts, tri_indices, tri_mats, instances, mats, tex_descs, tex_pixels, p_vol, wi_v, ldist_v - 1e-4f, as_type<uint>(lights[li].shape.w), obj_link_masks);
                                        if (any(tr > 0.0f)) {
                                            tr *= exp(-vol_optical_depth(p_vol, wi_v, min(ldist_v, vol_max_d), *env_hdr));
                                            float w_mis = is_d_v ? 1.0f : power_heuristic(p_src, phase);
                                            float3 c = clamp_path(unocc * tr * w_mis, bounce, fp.path_clamp);
                                            rad += c;
                                            if (FC_HAS_LIGHT_GROUPS) lg_rad[as_type<uint>(lights[li].cdf_info.w) & 7u] += c;
                                            if (first_is_spec) s_spec += c; else s_diff += c;
                                        }
                                    }
                                }
                            }

                            if (as_type<float>(env_hdr->dims.z) > 1e-6f) {
                                float3 wi_e, erad_e;
                                float epdf_e;
                                sample_env(rng_f32_2(rng), *env_hdr, env_pix, env_row_cdf, env_cond_cdf, wi_e, erad_e, epdf_e);
                                float phase = vol_eval_hg(dot(ray_d, wi_e), vol_g);
                                float3 unocc = thru * erad_e * (phase / max(epdf_e, 1e-6f));
                                if (max(max(unocc.x, unocc.y), unocc.z) > 1e-4f) {
                                    float3 tr = shadow_transmittance(accel, shadow_flags_v, verts, tri_indices, tri_mats, instances, mats, tex_descs, tex_pixels, p_vol, wi_e, 1e6f, 0xFFFFFFFFu, obj_link_masks);
                                    if (any(tr > 0.0f)) {
                                        tr *= exp(-vol_optical_depth(p_vol, wi_e, vol_max_d, *env_hdr));
                                        float w_mis = power_heuristic(epdf_e, phase);
                                        float3 c = clamp_path(unocc * tr * w_mis, bounce, fp.path_clamp);
                                        rad += c;
                                        if (FC_HAS_LIGHT_GROUPS) lg_rad[0] += c;
                                        if (first_is_spec) s_spec += c; else s_diff += c;
                                    }
                                }
                            }

                            if (bounce == max_b) break;
                            float3 old_d = ray_d;
                            ray_d = vol_sample_hg(old_d, vol_g, rng_f32_2(rng));
                            ray_o = p_vol;
                            t_min = 1e-4f;
                            last_delta = false;
                            last_hit_oid = 0u;
                            last_pdf = max(vol_eval_hg(dot(old_d, ray_d), vol_g), 1e-5f);
                            float max_thru = max(max(thru.x, thru.y), thru.z);
                            if (bounce >= 2u || max_thru < 0.95f) {
                                float p_surv = clamp(max_thru, 0.05f, 0.95f);
                                if (rng_f32(rng) > p_surv) break;
                                thru *= (1.0f / p_surv);
                            }
                            continue;
                        }
                    }
                }

                if (area_hit) {
                    if (!(FC_HAS_CAUSTICS && caustic_state == 2u)) {
                        float weight = last_delta ? 1.0f : power_heuristic(last_pdf, area_pdf);
                        float3 c = clamp_path(thru * area_emission * weight, bounce, fp.path_clamp);
                        rad += c;
                        if (FC_HAS_LIGHT_GROUPS) lg_rad[as_type<uint>(lights[area_hit_li].cdf_info.w) & 7u] += c;
                        if (guide_pilot && has_prev_g) {
                            uint add_w = uint(clamp(luma(area_emission) * 64.0f, 0.0f, 65535.0f));
                            if (add_w > 0u) {
                                atomic_fetch_add_explicit(&guide_accum[prev_g_cell * GUIDE_BINS + prev_g_bin], add_w, memory_order_relaxed);
                            }
                        }
                        if (first_is_spec) s_spec += c; else s_diff += c;
                    }
                    break;
                }
                if (!mesh_hit) {
                    float3 er = (bounce == 0u)
                        ? eval_env_bg(ray_d, *env_hdr, env_pix)
                        : eval_env_dir(ray_d, *env_hdr, env_pix);
                    float env_tw = as_type<float>(env_hdr->dims.z);
                    float3 c = (bounce == 0u || last_delta || env_tw <= 1e-6f)
                        ? (thru * er)
                        : (thru * er * power_heuristic(last_pdf, env_pdf_dir(ray_d, *env_hdr, env_pix)));
                    c = clamp_path(c, bounce, fp.path_clamp);
                    rad += c;
                    if (FC_HAS_LIGHT_GROUPS) lg_rad[0] += c;
                    if (guide_pilot && has_prev_g) {
                        uint add_w = uint(clamp(luma(er) * 64.0f, 0.0f, 65535.0f));
                        if (add_w > 0u) {
                            atomic_fetch_add_explicit(&guide_accum[prev_g_cell * GUIDE_BINS + prev_g_bin], add_w, memory_order_relaxed);
                        }
                    }
                    if (bounce > 0u) {
                        if (first_is_spec) s_spec += c; else s_diff += c;
                    }
                    if (bounce == 0u && fp.opts.y != 0u) s_alpha = 0.0f;
                    break;
                }

                if (pass == 0u && bounce == 0u) sample_hit_surf = true;
                Surface sp = resolve_surface(hit, ray_o, ray_d, verts, tri_indices, tri_mats, instances, mats, tex_descs, tex_pixels, shader_ops, bounce, FC_HAS_CURVES);
                if (FC_HAS_DETAIL_OR_DECALS && bounce <= 1u) {
                    GpuInstance s_inst = instances[hit.inst_id];
                    GpuMaterial s_mat = mats[resolve_mat_idx(s_inst, hit.prim_id, tri_mats)];
                    float px_fp = 0.0f;
                    if (bounce == 0u) {
                        px_fp = (fp.opts.z != 0u)
                            ? (as_type<float>(fp.opts.w) / max(float(w), 1.0f))
                            : ((2.0f * hit.t * fp.cam_up_hh.w) / max(float(h), 1.0f));
                    }
                    apply_surface_detail_and_decals(
                        sp, s_mat, ray_d, bounce, px_fp, probe_cache,
                        accel, has_mask, verts, tri_indices, tri_mats, instances, mats,
                        tex_descs, tex_pixels, decals, num_decals
                    );
                }
                if (FC_HAS_TRANS && !sp.front && sp.transmission_depth > 1e-4f && sp.trans_w > 0.01f) {
                    thru *= pow(clamp(sp.trans_col, 0.01f, 1.0f), float3(hit.t / sp.transmission_depth));
                }
                if (FC_HAS_TRANS && sp.dispersion > 0.0f && sp.trans_w > 0.0f) {
                    pass_limit = use_hero_cv ? 2u : n_bands;
                    float offset = path_spectrum[band].x;
                    sp.ior = max(1.0f, sp.ior + (sp.ior - 1.0f) * sp.dispersion * offset);
                }
                if (bounce > 0u && min_r > sp.roughness && (!FC_HAS_CAUSTICS || (sp.material_flags & (1u << 17)) == 0u)) sp.roughness = min_r;
                float3 wo = normalize(-ray_d);
                if (FC_HAS_SSS) {
                    sp.sss_walk_active = (sss_effective_weight_gpu(sp) > 1e-4f);
                }

                if (bounce == 1u && first_is_spec) {
                    refl_dist_acc += min(hit.t, 12.0f);
                    refl_dist_cnt += 1.0f;
                }

                if (pass == 0u && bounce == 0u && s == 0u) {
                    prim_alb = sp.base_color;
                    prim_n = sp.n;
                    prim_z = hit.t;
                    prim_r = sp.roughness;
                    prim_pos = sp.pos;
                    prim_emit += sp.emission;
                    prim_valid = 1.0f;
                    prim_oid = sp.obj_id;
                    prim_mid = sp.mat_id;
                    float f0_d = pow((sp.ior - 1.0f) / (sp.ior + 1.0f), 2.0f) * sp.spec_w;
                    prim_diff_a = max(sp.base_color * ((1.0f - sp.metalness) * (1.0f - sp.trans_w)), float3(0.04f));
                    prim_spec_a = max(mix(float3(f0_d), sp.base_color, sp.metalness), float3(0.04f));
                    prim_bypass = (prim_bypass != 0u || sp.roughness < 0.05f || sp.trans_w > 0.5f || max(max(sp.emission.x, sp.emission.y), sp.emission.z) > 1e-4f) ? 1u : 0u;
                }

                if (max(max(sp.emission.x, sp.emission.y), sp.emission.z) > 0.0f) {
                    float3 em = thru * sp.emission;
                    uint em_lg = 0u;
                    if (bounce > 0u && !last_delta && has_area_lights) {
                        for (uint i = 0u; i < n_lights; ++i) {
                            GpuLight l = lights[i];
                            if (l.pos_kind.w != 5.0f) continue;
                            float3 offset = sp.pos - l.pos_kind.xyz;
                            float cosine = dot(-ray_d, l.dir_power.xyz);
                            if (cosine <= 0.0f || abs(dot(offset, l.dir_power.xyz)) > 0.0002f ||
                                abs(dot(offset, l.up_sx.xyz)) > 0.5f * l.up_sx.w ||
                                abs(dot(offset, l.extra.xyz)) > 0.5f * l.color_sy.w) continue;
                            float pdf = (hit.t * hit.t * l.cdf_info.x) / max(cosine * l.up_sx.w * l.color_sy.w, 1e-6f);
                            em *= power_heuristic(last_pdf, pdf);
                            em_lg = as_type<uint>(l.cdf_info.w) & 7u;
                            break;
                        }
                    }
                    em = clamp_path(em, bounce, fp.path_clamp);
                    rad += em;
                    if (FC_HAS_LIGHT_GROUPS) lg_rad[em_lg] += em;
                    if (bounce > 0u) {
                        if (first_is_spec) s_spec += em; else s_diff += em;
                    }
                }
                if (bounce == max_b && fp.path_clamp.z == 0.0f) {
                    if (guide_pilot && has_prev_g) {
                        uint add_w = uint(clamp(luma(sp.emission) * 64.0f, 0.0f, 65535.0f));
                        if (add_w > 0u) {
                            atomic_fetch_add_explicit(&guide_accum[prev_g_cell * GUIDE_BINS + prev_g_bin], add_w, memory_order_relaxed);
                        }
                    }
                    break;
                }

                float3 sh_o = sp.pos + sp.geom_n * 2e-4f;
                bool is_hair = FC_HAS_HAIR && ((sp.material_flags & (1u << 16)) != 0u);
                uint shadow_flags = (bounce >= 2u) ? (fp.opts.x & ~1u) : fp.opts.x;

                // Isolated hair path: keeps HairFrameGpu registers strictly scoped so non-hair
                // paths (PBR / Glass / Random-Walk SSS) pay zero register-pressure spill.
                if (is_hair) {
                    HairFrameGpu hair_frame = build_hair_frame_gpu(sp, wo);
                    float hair_rad = hair_hit_radius_gpu(hit, sp.tangent, verts, tri_indices, instances);
                    if (FC_HAS_LIGHTS && n_lights > 0u) {
                        uint li = 0u;
                        float ris_mul = 1.0f;
                        if (select_light_ris_gpu(lights, n_lights, bounce, sh_o, sp.n, true, sp.obj_id, obj_link_masks, rng, li, ris_mul)) {
                            float l_pick_pdf = lights[li].cdf_info.x;
                            float3 wi, lrad;
                            float ldist, lpdf;
                            bool is_d;
                            if (sample_gpu_light(lights[li], sh_o, rng_f32_2(rng), wi, ldist, lrad, lpdf, is_d, tex_descs, tex_pixels)) {
                                float3 fs = float3(0.0f);
                                float hair_pdf_l = 0.0f;
                                eval_hair_bsdf_frame_gpu(hair_frame, wi, fs, hair_pdf_l);
                                float p_src = max(lpdf * l_pick_pdf, 1e-6f);
                                float3 scale_l = thru * lrad * (ris_mul / p_src);
                                float3 unocc = fs * scale_l;
                                if (max(max(unocc.x, unocc.y), unocc.z) > 1e-4f) {
                                    sh_tests_f += 1.0f;
                                    float3 sh_o_use = hair_exit_origin_gpu(accel, verts, tri_indices, tri_mats, instances, mats, sp.pos, sp.geom_n, sp.n, sp.tangent, hair_rad, wi);
                                    float sh_max_t = max(ldist - 1e-4f, 1e-4f);
                                    float3 tr = shadow_transmittance(accel, shadow_flags, verts, tri_indices, tri_mats, instances, mats, tex_descs, tex_pixels, sh_o_use, wi, sh_max_t, as_type<uint>(lights[li].shape.w), obj_link_masks);
                                    if (any(tr > 0.0f)) {
                                        if (FC_HAS_VOXEL_VOL) {
                                            tr *= voxel_transmittance_gpu(voxel_data, sh_o_use, wi, 1e-4f, ldist, rng);
                                        }
                                        if (FC_HAS_FOG && env_hdr->vol_sigma.w > 1e-6f) {
                                            tr *= exp(-vol_optical_depth(sh_o_use, wi, min(ldist, env_hdr->vol_params.y), *env_hdr));
                                        }
                                        scale_l *= tr;
                                        float w_mis = is_d ? 1.0f : power_heuristic(p_src, hair_pdf_l);
                                        float3 c = clamp_path(unocc * tr * w_mis, bounce, fp.path_clamp);
                                        rad += c;
                                        if (FC_HAS_LIGHT_GROUPS) lg_rad[as_type<uint>(lights[li].cdf_info.w) & 7u] += c;
                                        if (bounce == 0u) {
                                            s_spec += fs * scale_l * w_mis;
                                        } else if (first_is_spec) {
                                            s_spec += c;
                                        } else {
                                            s_diff += c;
                                        }
                                    } else {
                                        sh_hits_f += 1.0f;
                                    }
                                }
                            }
                        }
                    }
                    if (!FC_FLAT_ENV && as_type<float>(env_hdr->dims.z) > 1e-6f) {
                        float3 wi_e, erad;
                        float epdf;
                        sample_env(rng_f32_2(rng), *env_hdr, env_pix, env_row_cdf, env_cond_cdf, wi_e, erad, epdf);
                        float3 fs = float3(0.0f);
                        float hair_pdf_e = 0.0f;
                        eval_hair_bsdf_frame_gpu(hair_frame, wi_e, fs, hair_pdf_e);
                        float3 scale_e = thru * erad * (1.0f / epdf);
                        float3 unocc = fs * scale_e;
                        if (max(max(unocc.x, unocc.y), unocc.z) > 1e-4f) {
                            float3 sh_o_use = hair_exit_origin_gpu(accel, verts, tri_indices, tri_mats, instances, mats, sp.pos, sp.geom_n, sp.n, sp.tangent, hair_rad, wi_e);
                            float3 tr = shadow_transmittance(accel, shadow_flags, verts, tri_indices, tri_mats, instances, mats, tex_descs, tex_pixels, sh_o_use, wi_e, 1e6f, 0xFFFFFFFFu, obj_link_masks);
                            if (any(tr > 0.0f)) {
                                if (FC_HAS_VOXEL_VOL) {
                                    tr *= voxel_transmittance_gpu(voxel_data, sh_o_use, wi_e, 1e-4f, 1e6f, rng);
                                }
                                if (FC_HAS_FOG && env_hdr->vol_sigma.w > 1e-6f) {
                                    tr *= exp(-vol_optical_depth(sh_o_use, wi_e, env_hdr->vol_params.y, *env_hdr));
                                }
                                scale_e *= tr;
                                float w_mis = power_heuristic(epdf, hair_pdf_e);
                                float3 c = clamp_path(unocc * tr * w_mis, bounce, fp.path_clamp);
                                rad += c;
                                if (FC_HAS_LIGHT_GROUPS) lg_rad[0] += c;
                                if (bounce == 0u) {
                                    s_spec += fs * scale_e * w_mis;
                                } else if (first_is_spec) {
                                    s_spec += c;
                                } else {
                                    s_diff += c;
                                }
                            }
                        }
                    }
                    if (bounce == max_b) break;
                    if (bounce == 0u) first_is_spec = true;
                    float3 wi, hw;
                    float hpdf;
                    float u_lobe_h = rng_f32(rng);
                    float2 u_m_h = rng_f32_2(rng);
                    if (!sample_hair_bsdf_frame_gpu(hair_frame, u_lobe_h, u_m_h, rng_f32(rng), wi, hw, hpdf)) break;
                    thru *= hw;
                    last_delta = false;
                    last_pdf = hpdf;
                    min_r = max(min_r, min(sp.roughness, 0.35f));
                    ray_o = hair_exit_origin_gpu(accel, verts, tri_indices, tri_mats, instances, mats, sp.pos, sp.geom_n, sp.n, sp.tangent, hair_rad, wi);
                    if (bounce >= 1u) {
                        float max_thru = max(max(thru.x, thru.y), thru.z);
                        if (bounce >= 2u || max_thru < 0.95f) {
                            float p_surv = clamp(max_thru, 0.05f, 0.95f);
                            if (rng_f32(rng) > p_surv) break;
                            thru *= (1.0f / p_surv);
                        }
                    }
                    last_hit_oid = sp.obj_id;
                    ray_d = wi;
                    t_min = 1e-4f;
                    t_max = 1e6f;
                    continue;
                }

                bool nee_transmits = FC_HAS_TRANS && (
                    ((sp.trans_w > 1e-4f) && (sp.metalness < 0.9999f) && (sp.roughness >= 0.04f))
                    || ((sp.diff_trans_w > 1e-4f) && (sp.metalness < 0.9999f))
                );
                float3 rad_before_nee = rad;
                uint surf_gcell = 0u;
                bool surf_guide_ok = false;
                if (guide_use && sp.roughness >= 0.25f && sp.diff_trans_w < 0.01f && (!FC_HAS_TRANS || sp.trans_w < 0.01f) && (!FC_HAS_SSS || !sp.sss_walk_active)) {
                    surf_gcell = guide_cell_index(sp.pos, guide_inv_cell);
                    surf_guide_ok = (guide_cdf[surf_gcell * GUIDE_BINS + 15u] > 0.5f);
                }

                // Direct Analytical Light NEE: Exact all-light light-link-aware importance sampling for <= 8 lights
                // (zero missed key/fill lights under bright rim lights, zero wasted unlinked rays at every bounce).
                if (FC_HAS_LIGHTS && n_lights > 0u) {
                    uint li = 0u;
                    float ris_mul = 1.0f;
                    if (select_light_ris_gpu(lights, n_lights, bounce, sh_o, sp.n, nee_transmits, sp.obj_id, obj_link_masks, rng, li, ris_mul)) {
                    float l_pick_pdf = lights[li].cdf_info.x;
                    float3 wi, lrad;
                    float ldist, lpdf;
                    bool is_d;
                    if (sample_gpu_light(lights[li], sh_o, rng_f32_2(rng), wi, ldist, lrad, lpdf, is_d, tex_descs, tex_pixels)) {
                        float ndl = dot(sp.n, wi);
                        if (ndl > 1e-5f || (nee_transmits && ndl < -1e-5f)) {
                            float3 fd = float3(0.0f), fs = float3(0.0f);
                            eval_bsdf_pbr_split(sp, wo, wi, fd, fs);
                            float3 f = fd + fs;
                            float p_src = max(lpdf * l_pick_pdf, 1e-6f);
                            float cos_fac = abs(ndl);
                            float3 scale_l = thru * lrad * ((cos_fac * ris_mul) / p_src);
                            float3 unocc = f * scale_l;
                            if (max(max(unocc.x, unocc.y), unocc.z) > 1e-4f) {
                                sh_tests_f += 1.0f;
                                bool below = (dot(sp.geom_n, wi) < 0.0f);
                                float3 sh_o_use = below ? (sp.pos - sp.geom_n * 2e-4f) : sh_o;
                                uint sh_flags_use = below ? (shadow_flags & ~1u) : shadow_flags;
                                float sh_max_t = max(ldist - (below ? 5e-4f : 1e-4f), 1e-4f);
                                float3 tr = shadow_transmittance(accel, sh_flags_use, verts, tri_indices, tri_mats, instances, mats, tex_descs, tex_pixels, sh_o_use, wi, sh_max_t, as_type<uint>(lights[li].shape.w), obj_link_masks);
                                if (any(tr > 0.0f)) {
                                    if (FC_HAS_VOXEL_VOL) {
                                        tr *= voxel_transmittance_gpu(voxel_data, sh_o_use, wi, 1e-4f, ldist, rng);
                                    }
                                    if (FC_HAS_FOG && env_hdr->vol_sigma.w > 1e-6f) {
                                        tr *= exp(-vol_optical_depth(sh_o_use, wi, min(ldist, env_hdr->vol_params.y), *env_hdr));
                                    }
                                    scale_l *= tr;
                                    float bpdf_l = eval_bsdf_pdf_pbr(sp, wo, wi);
                                    if (surf_guide_ok) {
                                        bpdf_l = 0.5f * bpdf_l + 0.5f * guide_eval_pdf(guide_cdf, surf_gcell, wi);
                                    }
                                    float w_mis = is_d ? 1.0f : power_heuristic(p_src, bpdf_l);
                                    float3 c = unocc * tr * w_mis;
                                    c = clamp_path(c, bounce, fp.path_clamp);
                                    rad += c;
                                    if (FC_HAS_LIGHT_GROUPS) lg_rad[as_type<uint>(lights[li].cdf_info.w) & 7u] += c;
                                    if (bounce == 0u) {
                                        s_diff += fd * scale_l * w_mis;
                                        s_spec += fs * scale_l * w_mis;
                                    } else if (first_is_spec) {
                                        s_spec += c;
                                    } else {
                                        s_diff += c;
                                    }
                                } else {
                                    sh_hits_f += 1.0f;
                                    if (FC_HAS_CAUSTICS) {
                                        float3 mc_d, mc_s;
                                        eval_mnee_caustic_gpu(
                                            accel, verts, tri_indices, tri_mats, instances, mats, tex_descs, tex_pixels,
                                            sp, wo, lights[li], wi, ldist, lrad, l_pick_pdf, mc_d, mc_s
                                        );
                                        float3 mc_tot = thru * (mc_d + mc_s) * ris_mul;
                                        if (max(max(mc_tot.x, mc_tot.y), mc_tot.z) > 1e-6f) {
                                            float3 c = clamp_path(mc_tot, bounce, fp.path_clamp);
                                            rad += c;
                                            if (FC_HAS_LIGHT_GROUPS) lg_rad[as_type<uint>(lights[li].cdf_info.w) & 7u] += c;
                                            if (bounce == 0u) {
                                                s_diff += thru * mc_d * ris_mul;
                                                s_spec += thru * mc_s * ris_mul;
                                            } else if (first_is_spec) {
                                                s_spec += c;
                                            } else {
                                                s_diff += c;
                                            }
                                        }
                                    }
                                }
                            }
                        }
                    }
                    }
                }

                // Environment O(1) Alias / 2D CDF NEE (MIS) — skipped on uniform flat skies
                if (!FC_FLAT_ENV && as_type<float>(env_hdr->dims.z) > 1e-6f) {
                    float3 wi_e, erad;
                    float epdf;
                    sample_env(rng_f32_2(rng), *env_hdr, env_pix, env_row_cdf, env_cond_cdf, wi_e, erad, epdf);
                    float ndl = dot(sp.n, wi_e);
                    if (ndl > 1e-5f || (nee_transmits && ndl < -1e-5f)) {
                        float3 fd = float3(0.0f), fs = float3(0.0f);
                        eval_bsdf_pbr_split(sp, wo, wi_e, fd, fs);
                        float3 f = fd + fs;
                        float cos_fac_e = abs(ndl);
                        float3 scale_e = thru * erad * (cos_fac_e / epdf);
                        float3 unocc = f * scale_e;
                        if (max(max(unocc.x, unocc.y), unocc.z) > 1e-4f) {
                            bool below = (dot(sp.geom_n, wi_e) < 0.0f);
                            float3 sh_o_use = below ? (sp.pos - sp.geom_n * 2e-4f) : sh_o;
                            uint sh_flags_use = below ? (shadow_flags & ~1u) : shadow_flags;
                            float3 tr = shadow_transmittance(accel, sh_flags_use, verts, tri_indices, tri_mats, instances, mats, tex_descs, tex_pixels, sh_o_use, wi_e, 1e6f, 0xFFFFFFFFu, obj_link_masks);
                            if (any(tr > 0.0f)) {
                                if (FC_HAS_VOXEL_VOL) {
                                    tr *= voxel_transmittance_gpu(voxel_data, sh_o_use, wi_e, 1e-4f, 1e6f, rng);
                                }
                                if (FC_HAS_FOG && env_hdr->vol_sigma.w > 1e-6f) {
                                    tr *= exp(-vol_optical_depth(sh_o_use, wi_e, env_hdr->vol_params.y, *env_hdr));
                                }
                                scale_e *= tr;
                                float bpdf_e = eval_bsdf_pdf_pbr(sp, wo, wi_e);
                                if (surf_guide_ok) {
                                    bpdf_e = 0.5f * bpdf_e + 0.5f * guide_eval_pdf(guide_cdf, surf_gcell, wi_e);
                                }
                                float w_mis = power_heuristic(epdf, bpdf_e);
                                float3 c = unocc * tr * w_mis;
                                c = clamp_path(c, bounce, fp.path_clamp);
                                rad += c;
                                if (FC_HAS_LIGHT_GROUPS) lg_rad[0] += c;
                                if (bounce == 0u) {
                                    s_diff += fd * scale_e * w_mis;
                                    s_spec += fs * scale_e * w_mis;
                                } else if (first_is_spec) {
                                    s_spec += c;
                                } else {
                                    s_diff += c;
                                }
                            }
                        }
                    }
                }

                if (guide_pilot && has_prev_g) {
                    float3 inc_here = max((rad - rad_before_nee) / max(prev_g_thru, float3(1e-3f)), float3(0.0f)) + sp.emission;
                    uint add_w = uint(clamp(luma(inc_here) * 64.0f, 0.0f, 65535.0f));
                    if (add_w > 0u) {
                        atomic_fetch_add_explicit(&guide_accum[prev_g_cell * GUIDE_BINS + prev_g_bin], add_w, memory_order_relaxed);
                    }
                }
                if (bounce == max_b) break;

                // Sample next BSDF direction (GGX specular vs cosine diffuse vs glass transmission vs guided mixture)
                float3 t_b, b_b;
                make_onb(sp.n, t_b, b_b);
                float u_lobe = rng_f32(rng);
                float2 u_b = rng_f32_2(rng);
                float ndv_s = max(dot(sp.n, wo), 1e-5f);
                float p_trans = FC_HAS_TRANS ? gpu_trans_pick_prob(sp, ndv_s) : 0.0f;
                float p_spec = (1.0f - p_trans) * specular_pick_probability(sp);
                bool use_guide_here = surf_guide_ok && (p_trans < 0.01f);
                bool picked_guide = use_guide_here && (rng_f32(rng) < 0.5f);

                float3 wi;
                if (picked_guide) {
                    if (bounce == 0u) first_is_spec = false;
                    float gpdf = 0.0f;
                    wi = guide_sample_dir(guide_cdf, surf_gcell, u_lobe, u_b, gpdf);
                    float ndl = dot(sp.n, wi);
                    if (ndl <= 1e-5f) break;
                    float bpdf = eval_bsdf_pdf_pbr(sp, wo, wi);
                    float mix_pdf = max(0.5f * bpdf + 0.5f * gpdf, 1e-5f);
                    float3 f = eval_bsdf_pbr(sp, wo, wi);
                    thru *= f * (ndl / mix_pdf);
                    if (bounce == 0u) thru *= sp.baked_ao;
                    last_delta = false;
                    last_pdf = mix_pdf;
                    min_r = max(min_r, min(sp.roughness, 0.35f));
                    ray_o = sp.pos + sp.geom_n * 2e-4f;
                } else if (FC_HAS_TRANS && u_lobe < p_trans) {
                    if (bounce == 0u) first_is_spec = true;
                    bool thin_walled = (sp.material_flags & 4u) != 0u;
                    float eta_i = (sp.front || thin_walled) ? 1.0f : max(sp.ior, 1.01f);
                    float eta_t = (sp.front || thin_walled) ? max(sp.ior, 1.01f) : 1.0f;
                    float eta = eta_i / eta_t;
                    bool rough_t = sp.roughness >= 0.04f;
                    float3 h = sp.n;
                    if (rough_t) {
                        // Sample the same visible GGX normal distribution as the CPU dielectric.
                        float a = sp.roughness * sp.roughness;
                        float3 v = normalize(float3(dot(wo, t_b) * a, dot(wo, b_b) * a, ndv_s));
                        float z = (1.0f - u_b.y) * (1.0f + v.z) - v.z;
                        float r = sqrt(max(0.0f, 1.0f - z * z));
                        float3 cap = v + float3(r * cos(TAU * u_b.x), r * sin(TAU * u_b.x), z);
                        h = normalize(t_b * (a * cap.x) + b_b * (a * cap.y) + sp.n * max(cap.z, 1e-5f));
                    }
                    float cosi = clamp(dot(wo, h), 0.0f, 1.0f);
                    bool did_tir = false;
                    if (thin_walled) {
                        float3 r_vec = normalize(reflect(-wo, h));
                        float r_nd = dot(sp.n, r_vec);
                        if (r_nd <= 1e-5f) break;
                        wi = r_vec - sp.n * (2.0f * r_nd);
                    } else {
                        float sin2_t = eta * eta * max(1.0f - cosi * cosi, 0.0f);
                        if (sin2_t >= 1.0f) {
                            did_tir = true;
                            wi = normalize(reflect(-wo, h));
                            if (dot(sp.n, wi) <= 1e-5f) break;
                            float coat_atten = (sp.coat_w > 1e-3f) ? (1.0f - sp.coat_w * fresnel_dielectric_gpu(ndv_s, 1.0f, 1.5f)) : 1.0f;
                            float tir_w = min(coat_atten * (1.0f - sp.metalness) * sp.trans_w / max(p_trans, 1e-5f), 4.0f);
                            thru *= tir_w;
                            last_delta = true;
                            last_pdf = 1.0f;
                            ray_o = sp.pos + sp.geom_n * 2e-4f;
                        } else {
                            float cos_t = sqrt(max(1.0f - sin2_t, 0.0f));
                            wi = normalize(h * (eta * cosi - cos_t) - wo * eta);
                        }
                    }
                    if (!did_tir) {
                        float ndl_t = dot(sp.n, wi);
                        if (ndl_t >= -1e-5f) break;
                        if (rough_t) {
                            float3 tf = float3(0.0f);
                            float tpdf = 0.0f;
                            if (!eval_rough_transmission_gpu(sp, wo, wi, tf, tpdf) || tpdf <= 1e-7f) break;
                            float3 w_raw = tf * (-ndl_t / tpdf);
                            thru *= select(float3(0.0f), max(w_raw, float3(0.0f)), isfinite(w_raw));
                            last_delta = false;
                            last_pdf = tpdf;
                            min_r = max(min_r, min(sp.roughness, 0.35f));
                        } else {
                            float fr = fresnel_dielectric_gpu(cosi, eta_i, eta_t);
                            float coat_atten = (sp.coat_w > 1e-3f) ? (1.0f - sp.coat_w * fresnel_dielectric_gpu(ndv_s, 1.0f, 1.5f)) : 1.0f;
                            float3 tint = (sp.transmission_depth > 0.0f) ? float3(1.0f) : sp.trans_col;
                            float trans_num = coat_atten * (1.0f - sp.metalness) * sp.trans_w * (1.0f - fr);
                            thru *= tint * min(trans_num / max(p_trans, 1e-5f), 4.0f);
                            last_delta = true;
                            last_pdf = p_trans;
                        }
                        ray_o = sp.pos - sp.geom_n * 2e-4f;
                    }
                } else if (u_lobe < p_trans + p_spec) {
                    if (bounce == 0u) first_is_spec = true;
                    float3 H;
                    if (abs(sp.alpha_x - sp.alpha_y) <= 1e-4f) {
                        float a = sp.alpha_x;
                        float phi = u_b.x * TAU;
                        float cos_t = sqrt((1.0f - u_b.y) / max(1.0f + (a * a - 1.0f) * u_b.y, 1e-6f));
                        float sin_t = sqrt(max(1.0f - cos_t * cos_t, 0.0f));
                        H = normalize(sp.tangent * (sin_t * cos(phi)) + sp.bitangent * (sin_t * sin(phi)) + sp.n * cos_t);
                    } else {
                        float phi = atan2(sp.alpha_y * sin(u_b.x * TAU), sp.alpha_x * cos(u_b.x * TAU));
                        float cp = cos(phi), sp_i = sin(phi);
                        float denom_a = (cp * cp) / (sp.alpha_x * sp.alpha_x) + (sp_i * sp_i) / (sp.alpha_y * sp.alpha_y);
                        float tan2_t = u_b.y / max((1.0f - u_b.y) * denom_a, 1e-6f);
                        float cos_t = 1.0f / sqrt(1.0f + tan2_t);
                        float sin_t = sqrt(max(1.0f - cos_t * cos_t, 0.0f));
                        H = normalize(sp.tangent * (sin_t * cp) + sp.bitangent * (sin_t * sp_i) + sp.n * cos_t);
                    }
                    wi = normalize(reflect(-wo, H));
                    float ndl = dot(sp.n, wi);
                    if (ndl <= 1e-5f) break;
                    float pdf = eval_bsdf_pdf_pbr(sp, wo, wi);
                    if (use_guide_here) {
                        pdf = 0.5f * pdf + 0.5f * guide_eval_pdf(guide_cdf, surf_gcell, wi);
                    }
                    pdf = max(pdf, 1e-5f);
                    float3 f = eval_bsdf_pbr(sp, wo, wi);
                    thru *= f * (ndl / pdf);
                    last_delta = false;
                    last_pdf = pdf;
                    min_r = max(min_r, min(sp.roughness, 0.35f));
                    ray_o = sp.pos + sp.geom_n * 2e-4f;
                } else {
                    if (bounce == 0u) first_is_spec = false;
                    float r = sqrt(u_b.x);
                    float phi = u_b.y * TAU;
                    float cos_h = sqrt(max(1.0f - u_b.x, 0.0f));
                    float p_diff_lobe = max(1.0f - p_trans - p_spec, 1e-5f);
                    float u_dt = clamp((u_lobe - (p_trans + p_spec)) / p_diff_lobe, 0.0f, 0.999999f);
                    float dt_w = (sp.metalness < 0.9999f) ? sp.diff_trans_w : 0.0f;
                    float sss_sub = (FC_HAS_SSS && sp.sss_walk_active) ? sss_effective_weight_gpu(sp) : 0.0f;
                    bool do_dt = (dt_w > 1e-4f) && (u_dt < dt_w);
                    bool do_sss = FC_HAS_SSS && !do_dt && (sss_sub > 1e-4f) && (u_dt < dt_w + (1.0f - dt_w) * sss_sub);
                    if (do_sss) {
                        float p_sss = max(p_diff_lobe * (1.0f - dt_w) * sss_sub, 1e-6f);
                        float sheen_atten = (sp.fuzz_w > 1e-3f && (sp.material_flags & (1u << 14)) == 0u)
                            ? max(1.0f - min(0.35f * sp.fuzz_w * (1.0f - ndv_s) * (1.0f - ndv_s), 0.6f), 0.0f)
                            : 1.0f;
                        float entry_t = sss_interface_transmission_gpu(sp, ndv_s)
                            * sheen_atten
                            * (1.0f - sp.metalness)
                            * (1.0f - sp.trans_w)
                            * (1.0f - dt_w)
                            * sss_sub;
                        thru *= (entry_t / p_sss);

                        float3 p_exit, gn_exit, n_exit, walk_beta;
                        if (!trace_random_walk_sss_gpu(
                                accel, has_mask, verts, tri_indices, tri_mats, instances, mats,
                                tex_descs, tex_pixels, sp, rng, p_exit, gn_exit, n_exit, walk_beta))
                        {
                            break;
                        }
                        thru *= walk_beta;
                        float3 exit_norm = sss_exit_norm_rgb_gpu(sp);
                        float3 sh_exit = p_exit + gn_exit * 2e-4f;

                        // Direct NEE at subsurface exit point (exact all-light light-link-aware importance sampling)
                        if (FC_HAS_LIGHTS && n_lights > 0u) {
                            uint li = 0u;
                            float ris_mul_s = 1.0f;
                            if (select_light_ris_gpu(lights, n_lights, bounce, sh_exit, n_exit, false, sp.obj_id, obj_link_masks, rng, li, ris_mul_s)) {
                            float l_pick_pdf = lights[li].cdf_info.x;
                            float3 wi_s, lrad_s;
                            float ldist_s, lpdf_s;
                            bool is_d_s;
                            if (sample_gpu_light(lights[li], sh_exit, rng_f32_2(rng), wi_s, ldist_s, lrad_s, lpdf_s, is_d_s, tex_descs, tex_pixels)) {
                                float ndl_s = dot(n_exit, wi_s);
                                if (ndl_s > 1e-5f) {
                                    float p_src = max(lpdf_s * l_pick_pdf, 1e-6f);
                                    float3 f_exit = exit_norm * (sss_interface_transmission_gpu(sp, ndl_s) * INV_PI);
                                    float3 unocc = thru * f_exit * lrad_s * ((ndl_s * ris_mul_s) / p_src);
                                    if (max(max(unocc.x, unocc.y), unocc.z) > 1e-4f) {
                                        sh_tests_f += 1.0f;
                                        float3 tr = shadow_transmittance(accel, shadow_flags, verts, tri_indices, tri_mats, instances, mats, tex_descs, tex_pixels, sh_exit, wi_s, max(ldist_s - 1e-4f, 1e-4f), as_type<uint>(lights[li].shape.w), obj_link_masks);
                                        if (any(tr > 0.0f)) {
                                            if (FC_HAS_FOG && env_hdr->vol_sigma.w > 1e-6f) {
                                                tr *= exp(-vol_optical_depth(sh_exit, wi_s, min(ldist_s, env_hdr->vol_params.y), *env_hdr));
                                            }
                                            float w_mis = is_d_s ? 1.0f : power_heuristic(p_src, ndl_s * INV_PI);
                                            float3 c = clamp_path(unocc * tr * w_mis, bounce, fp.path_clamp);
                                            rad += c;
                                            if (FC_HAS_LIGHT_GROUPS) lg_rad[as_type<uint>(lights[li].cdf_info.w) & 7u] += c;
                                            if (first_is_spec) s_spec += c; else s_diff += c;
                                        } else {
                                            sh_hits_f += 1.0f;
                                        }
                                    }
                                }
                            }
                            }
                        }

                        if (!FC_FLAT_ENV && as_type<float>(env_hdr->dims.z) > 1e-6f) {
                            float3 wi_e, erad_e;
                            float epdf_e;
                            sample_env(rng_f32_2(rng), *env_hdr, env_pix, env_row_cdf, env_cond_cdf, wi_e, erad_e, epdf_e);
                            float ndl_e = dot(n_exit, wi_e);
                            if (ndl_e > 1e-5f) {
                                float3 f_exit = exit_norm * (sss_interface_transmission_gpu(sp, ndl_e) * INV_PI);
                                float3 unocc = thru * f_exit * erad_e * (ndl_e / max(epdf_e, 1e-6f));
                                if (max(max(unocc.x, unocc.y), unocc.z) > 1e-4f) {
                                    float3 tr = shadow_transmittance(accel, shadow_flags, verts, tri_indices, tri_mats, instances, mats, tex_descs, tex_pixels, sh_exit, wi_e, 1e6f, 0xFFFFFFFFu, obj_link_masks);
                                    if (any(tr > 0.0f)) {
                                        if (FC_HAS_FOG && env_hdr->vol_sigma.w > 1e-6f) {
                                            tr *= exp(-vol_optical_depth(sh_exit, wi_e, env_hdr->vol_params.y, *env_hdr));
                                        }
                                        float w_mis = power_heuristic(epdf_e, ndl_e * INV_PI);
                                        float3 c = clamp_path(unocc * tr * w_mis, bounce, fp.path_clamp);
                                        rad += c;
                                        if (FC_HAS_LIGHT_GROUPS) lg_rad[0] += c;
                                        if (first_is_spec) s_spec += c; else s_diff += c;
                                    }
                                }
                            }
                        }

                        float3 ex_t, ex_b;
                        make_onb(n_exit, ex_t, ex_b);
                        float2 u_ex = rng_f32_2(rng);
                        float r_ex = sqrt(u_ex.x);
                        float phi_ex = u_ex.y * TAU;
                        wi = normalize(ex_t * (r_ex * cos(phi_ex)) + ex_b * (r_ex * sin(phi_ex)) + n_exit * sqrt(max(1.0f - u_ex.x, 0.0f)));
                        float ndl_ex = dot(n_exit, wi);
                        if (ndl_ex <= 1e-5f) break;
                        thru *= exit_norm * sss_interface_transmission_gpu(sp, ndl_ex);
                        last_delta = false;
                        last_pdf = max(ndl_ex * INV_PI, 1e-6f);
                        min_r = max(min_r, 0.35f);
                        ray_o = sh_exit;
                    } else {
                        wi = normalize(t_b * (r * cos(phi)) + b_b * (r * sin(phi)) + sp.n * (do_dt ? -cos_h : cos_h));
                        float abs_ndl = do_dt ? (-dot(sp.n, wi)) : dot(sp.n, wi);
                        if (abs_ndl <= 1e-5f) break;
                        float pdf = eval_bsdf_pdf_pbr(sp, wo, wi);
                        if (use_guide_here) {
                            pdf = 0.5f * pdf + 0.5f * guide_eval_pdf(guide_cdf, surf_gcell, wi);
                        }
                        pdf = max(pdf, 1e-5f);
                        float3 f = eval_bsdf_pbr(sp, wo, wi);
                        thru *= f * (abs_ndl / pdf);
                        if (bounce == 0u && !do_dt) thru *= sp.baked_ao;
                        last_delta = false;
                        last_pdf = pdf;
                        min_r = max(min_r, min(sp.roughness, 0.35f));
                        ray_o = do_dt ? (sp.pos - sp.geom_n * 2e-4f) : (sp.pos + sp.geom_n * 2e-4f);
                    }
                }

                if (FC_HAS_CAUSTICS) {
                    bool is_cc = (sp.material_flags & (1u << 17)) != 0u;
                    if (caustic_state == 0u && !last_delta && !is_cc && !is_hair) {
                        caustic_state = 1u;
                    } else if (caustic_state == 1u && is_cc) {
                        caustic_state = 2u;
                    }
                }
                if (guide_pilot) {
                    has_prev_g = true;
                    prev_g_cell = guide_cell_index(sp.pos, guide_inv_cell);
                    prev_g_bin = guide_dir_to_bin(wi);
                    prev_g_thru = max(thru, float3(1e-3f));
                }

                // Unbiased Russian Roulette at bounce >= 1 when throughput drops below 0.95 (keeps mirrors/glass intact)
                if (bounce >= 1u) {
                    float max_thru = max(max(thru.x, thru.y), thru.z);
                    if (bounce >= 2u || max_thru < 0.95f) {
                        float p_surv = clamp(max_thru, 0.05f, 0.95f);
                        if (rng_f32(rng) > p_surv) break;
                        thru *= (1.0f / p_surv);
                    }
                }
                last_hit_oid = sp.obj_id;
                ray_d = wi;
                t_min = 1e-4f;
                t_max = 1e6f;
            }

            rad = select(float3(0.0f), max(rad, float3(0.0f)), isfinite(rad));
            s_diff = select(float3(0.0f), max(s_diff, float3(0.0f)), isfinite(s_diff));
            s_spec = select(float3(0.0f), max(s_spec, float3(0.0f)), isfinite(s_spec));
            if (pass == 0u) {
                middle_rad = sample_rad = rad;
                middle_diff = sample_diff = s_diff;
                middle_spec = sample_spec = s_spec;
                if (FC_HAS_LIGHT_GROUPS) {
                    for (uint g = 0u; g < num_lg; ++g) {
                        float3 gv = select(float3(0.0f), max(lg_rad[g], float3(0.0f)), isfinite(lg_rad[g]));
                        middle_lg[g] = sample_lg[g] = gv;
                    }
                }
                sample_alpha = s_alpha;
                next_seed = rng;
            } else {
                float3 response = path_spectrum[band].yzw * (use_hero_cv ? float(n_bands - 1u) : 1.0f);
                sample_rad += response * (rad - middle_rad);
                sample_diff += response * (s_diff - middle_diff);
                sample_spec += response * (s_spec - middle_spec);
                if (FC_HAS_LIGHT_GROUPS) {
                    for (uint g = 0u; g < num_lg; ++g) {
                        float3 gv = select(float3(0.0f), max(lg_rad[g], float3(0.0f)), isfinite(lg_rad[g]));
                        sample_lg[g] += response * (gv - middle_lg[g]);
                    }
                }
            }
        }
        rng = next_seed;
        sum_rad += sample_rad;
        sum_diff += sample_diff;
        sum_spec += sample_spec;
        if (FC_HAS_LIGHT_GROUPS) {
            for (uint g = 0u; g < num_lg; ++g) {
                sum_lg[g] += max(sample_lg[g], float3(0.0f));
            }
        }
        alpha_acc += sample_alpha;
        saw_surface = saw_surface || sample_hit_surf;
        samples_taken += 1u;

        float lum = luma(sample_rad);
        float delta = lum - w_mean;
        w_mean += delta / float(samples_taken);
        w_m2 += delta * (lum - w_mean);

        // Zero-extra-register adaptive stopping every 8 samples using Welford luminance SE.
        if (adaptive_thr > 0.0f && samples_taken >= 8u && (samples_taken & 7u) == 0u && samples_taken < spp) {
            if (!(saw_surface && w_mean <= 1e-6f)) {
                float se = sqrt(max(w_m2, 0.0f) / float(samples_taken * (samples_taken - 1u)));
                float limit = (samples_taken == 8u && saw_surface) ? (adaptive_thr * 0.25f) : adaptive_thr;
                bool ok = !(samples_taken == 8u && saw_surface && w_m2 <= 0.0f);
                if (ok && (se / max(w_mean, 1e-5f)) < limit) {
                    break;
                }
            }
        }
    }

    float inv_n = 1.0f / float(max(samples_taken, 1u));
    float3 cur_rad = max(sum_rad * inv_n, float3(0.0f));
    float cur_alpha = clamp(alpha_acc * inv_n, 0.0f, 1.0f);
    float cur_var = (samples_taken > 1u) ? (w_m2 / float(samples_taken * (samples_taken - 1u))) : 0.0f;
    float cur_sh = sh_tests_f > 0.0f ? (sh_hits_f / sh_tests_f) : 0.0f;
    float3 d_irr = (prim_valid > 0.5f) ? clamp((sum_diff * inv_n) / prim_diff_a, 0.0f, 24.0f) : float3(0.0f);
    float3 s_irr = (prim_valid > 0.5f) ? clamp((sum_spec * inv_n) / prim_spec_a, 0.0f, 24.0f) : float3(0.0f);
    float avg_rdist = (refl_dist_cnt > 0.5f) ? (refl_dist_acc / refl_dist_cnt) : 2.0f;

    float prev_spp = fp.aperture_scale.z;
    if (prev_spp > 0.0f) {
        // Multi-pass GPU accumulation (e.g. 256+ spp): blend directly in-place on GPU so MetalRR denoises all chunks cleanly.
        float cur_spp = float(max(samples_taken, 1u));
        float tot_spp = prev_spp + cur_spp;
        float w_old = prev_spp / tot_spp;
        float w_new = cur_spp / tot_spp;
        GpuPixelOut old_po = out_buf[idx];
        old_po.beauty_alpha = float4(
            old_po.beauty_alpha.xyz * w_old + cur_rad * w_new,
            old_po.beauty_alpha.w * w_old + cur_alpha * w_new
        );
        old_po.meta.x = old_po.meta.x * w_old + cur_var * w_new;
        old_po.meta.w = old_po.meta.w * w_old + cur_sh * w_new;
        if (prim_bypass != 0u) {
            uint old_bm = as_type<uint>(old_po.meta.z);
            old_po.meta.z = as_type<float>((old_bm & ~1u) | 1u);
        }
        out_buf[idx] = old_po;
        if (FC_HAS_LIGHT_GROUPS) {
            uint n_pix = w * h;
            for (uint g = 0u; g < num_lg; ++g) {
                float3 cur_g = max(sum_lg[g] * inv_n, float3(0.0f));
                float4 old_g = light_group_out[g * n_pix + idx];
                light_group_out[g * n_pix + idx] = float4(old_g.xyz * w_old + cur_g * w_new, 0.0f);
            }
        }

        half4 old_d = rr_diff_out[idx];
        half4 old_s = rr_spec_out[idx];
        rr_diff_out[idx] = half4(half3(float3(old_d.xyz) * w_old + d_irr * w_new), half(min(tot_spp, 24.0f)));
        rr_spec_out[idx] = half4(half3(float3(old_s.xyz) * w_old + s_irr * w_new), half(float(old_s.w) * w_old + avg_rdist * w_new));
        if (prim_bypass != 0u) {
            half4 old_sa = rr_spec_alb[idx];
            rr_spec_alb[idx] = half4(old_sa.xyz, half(1.0h));
        }
    } else {
        GpuPixelOut po;
        po.beauty_alpha = float4(cur_rad, cur_alpha);
        po.albedo_rough = float4(prim_alb, prim_r);
        po.normal_depth = float4(prim_n, prim_z);
        uint packed_bm = (prim_bypass & 1u) | (prim_mid << 1u);
        po.meta = float4(cur_var, as_type<float>(prim_oid), as_type<float>(packed_bm), cur_sh);
        out_buf[idx] = po;
        if (FC_HAS_LIGHT_GROUPS) {
            uint n_pix = w * h;
            for (uint g = 0u; g < num_lg; ++g) {
                light_group_out[g * n_pix + idx] = float4(max(sum_lg[g] * inv_n, float3(0.0f)), 0.0f);
            }
        }

        rr_diff_out[idx] = half4(half3(d_irr), half(min(float(samples_taken), 24.0f)));
        rr_spec_out[idx] = half4(half3(s_irr), half(avg_rdist));
        rr_diff_alb[idx] = half4(half3(prim_diff_a), half(prim_valid));
        rr_spec_alb[idx] = half4(half3(prim_spec_a), half(prim_bypass != 0u ? 1.0f : 0.0f));
        rr_wpos[idx] = float4(prim_pos, prim_valid);
        rr_emit_out[idx] = half4(half3(clamp(prim_emit, 0.0f, 32.0f)), half(0.0h));
    }
}

// ── KERNEL 3: GPU-Native AgX / PBR Neutral / ACES Tonemap + Bilinear Upscale + CAS ──
struct GpuPostParams {
    uint4 dims;       // src_w, src_h, dst_w, dst_h
    float4 tone_opts; // exposure_scale, sharpen, transparent_bg (0/1), tonemap_mode (0=Agx,1=AgxPunchy,2=AgxHC,3=PbrNeutral,4=Aces,5=Std)
};

inline float agx_sig(float val) {
    float x = clamp((log2(max(val, 2e-10f)) + 12.4739312f) / 16.5f, 0.0f, 1.0f);
    const float XP = 0.60606061f;
    const float YP = 0.48943709f;
    float a = (x < XP) ? -1.144175f : 0.904968f;
    float b = (x < XP) ? 35.355953f : -27.964273f;
    float cc = (x < XP) ? -58.337322f : 46.141050f;
    float denom = pow(max(abs(1.0f + a * (x - XP) * sqrt(abs(b + cc * x))), 1e-6f), 1.0f / 1.5f);
    float y = clamp(YP + (-1.45454545f + 2.4f * x) / denom, 0.0f, 1.0f);
    return pow(y, 2.4f);
}

inline float3 filmic_tonemap(float3 c, device const uint* filmic_table) {
    float3 x = clamp((log2(max(c, 1e-10f)) + 12.473931f) * (32.0f / 25.0f), 0.0f, 32.0f);
    float peak = max(max(x.x, x.y), x.z);
    uint row = min(uint(peak), 31u);
    float fy = peak - row;
    for (uint k=0; k<3; ++k) {
        uint col = min(uint(x[k]), 31u);
        float fx = x[k] - col;
        uint i = row * 33 + col;
        float level = fy >= fx
            ? (1-fy)*filmic_table[i] + (fy-fx)*filmic_table[i+33] + fx*filmic_table[i+34]
            : (1-fx)*filmic_table[i] + (fx-fy)*filmic_table[i+1] + fy*filmic_table[i+34];
        float t = clamp(level * (512.0f / (65535.0f * 0.66f)), 0.0f, 512.0f);
        uint j = min(uint(t), 511u);
        float s = mix(float(filmic_table[1089+j]), float(filmic_table[1090+j]), t-j) / 65535.0f;
        c[k] = s <= 0.04045f ? s / 12.92f : pow((s+0.055f) / 1.055f, 2.4f);
    }
    return c;
}

inline float3 gpu_tonemap(float3 c, int mode, device const uint* filmic_table) {
    c = max(c, float3(0.0f));
    if (mode == 6) return filmic_tonemap(c, filmic_table);
    if (mode == 3) { // Khronos PBR Neutral
        float x = min(min(c.x, c.y), c.z);
        float off = (x < 0.08f) ? (x - 6.25f * x * x) : 0.04f;
        c -= off;
        float peak = max(max(c.x, c.y), c.z);
        if (peak < 0.76f) return clamp(c, 0.0f, 1.0f);
        float d = 0.24f;
        float np = 1.0f - (d * d) / (peak + d - 0.76f);
        float g = 1.0f - 1.0f / (0.15f * (peak - np) + 1.0f);
        return clamp(c * ((np / peak) * (1.0f - g)) + np * g, 0.0f, 1.0f);
    }
    if (mode == 4) { // ACESFitted
        float3 a = c * (c + 0.0245786f) - 0.000090537f;
        float3 b = c * (0.983729f * c + 0.4329510f) + 0.238081f;
        return clamp(a / max(b, float3(1e-6f)), 0.0f, 1.0f);
    }
    if (mode == 5) { // Standard
        return clamp(c, 0.0f, 1.0f);
    }
    // EaryChow Blender AgX
    float v0 = 0.544814746f * c.x + 0.373787398f * c.y + 0.081397855f * c.z;
    float v1 = 0.140416948f * c.x + 0.754137555f * c.y + 0.105445497f * c.z;
    float v2 = 0.088810420f * c.x + 0.178871756f * c.y + 0.732317824f * c.z;
    float3 s = float3(agx_sig(v0), agx_sig(v1), agx_sig(v2));
    float3 mapped = clamp(float3(
        1.964887412f * s.x - 0.855988496f * s.y - 0.108898916f * s.z,
       -0.299313365f * s.x + 1.326397965f * s.y - 0.027084600f * s.z,
       -0.164352743f * s.x - 0.238183969f * s.y + 1.402536712f * s.z
    ), 0.0f, 1.0f);
    if (mode == 1) {
        mapped = pow(mapped, float3(1.22f));
        float l2 = luma(mapped);
        mapped = clamp(mix(float3(l2), mapped, 1.25f), 0.0f, 1.0f);
    } else if (mode == 2) {
        mapped = pow(mapped, float3(1.38f));
        float l2 = luma(mapped);
        mapped = clamp(mix(float3(l2), mapped, 1.35f), 0.0f, 1.0f);
    }
    return mapped;
}

inline float3 lin_to_srgb3(float3 c) {
    float3 lo = c * 12.92f;
    float3 hi = 1.055f * pow(max(c, float3(1e-6f)), float3(1.0f / 2.4f)) - 0.055f;
    return select(hi, lo, c <= 0.0031308f);
}

inline float4 fetch_rt_hdr(device const GpuPixelOut* src, uint sw, uint sh, int x, int y) {
    uint cx = uint(clamp(x, 0, int(sw) - 1));
    uint cy = uint(clamp(y, 0, int(sh) - 1));
    return src[cy * sw + cx].beauty_alpha;
}

kernel void kernel_tonemap_cas(
    device const GpuPixelOut* src [[buffer(0)]],
    device const GpuPostParams* pp_ptr [[buffer(1)]],
    device uchar4* dst_rgba [[buffer(2)]],
    device const uint* filmic_table [[buffer(3)]],
    uint2 gid [[thread_position_in_grid]]
) {
    GpuPostParams pp = *pp_ptr;
    uint sw = pp.dims.x, sh = pp.dims.y, dw = pp.dims.z, dh = pp.dims.w;
    if (gid.x >= dw || gid.y >= dh) return;
    float exp_s = pp.tone_opts.x;
    float sharp = pp.tone_opts.y;
    int mode = int(pp.tone_opts.w + 0.5f);

    // Map dst pixel -> src coordinate (bilinear if scaled, exact if 1:1)
    float u = (float(gid.x) + 0.5f) * (float(sw) / float(dw)) - 0.5f;
    float v = (float(gid.y) + 0.5f) * (float(sh) / float(dh)) - 0.5f;
    int sx = int(round(u));
    int sy = int(round(v));

    float4 c4;
    if (sw == dw && sh == dh) {
        c4 = src[gid.y * sw + gid.x].beauty_alpha;
    } else {
        int x0 = int(floor(u)), y0 = int(floor(v));
        float tx = clamp(u - float(x0), 0.0f, 1.0f);
        float ty = clamp(v - float(y0), 0.0f, 1.0f);
        float4 a = mix(fetch_rt_hdr(src, sw, sh, x0, y0), fetch_rt_hdr(src, sw, sh, x0 + 1, y0), tx);
        float4 b = mix(fetch_rt_hdr(src, sw, sh, x0, y0 + 1), fetch_rt_hdr(src, sw, sh, x0 + 1, y0 + 1), tx);
        c4 = mix(a, b, ty);
    }

    float3 col = lin_to_srgb3(gpu_tonemap(c4.xyz * exp_s, mode, filmic_table));

    // Optional Contrast-Adaptive Sharpening (AMD FidelityFX CAS 5-tap in sRGB space)
    if (sharp > 1e-3f) {
        float3 n_c = lin_to_srgb3(gpu_tonemap(fetch_rt_hdr(src, sw, sh, sx, sy - 1).xyz * exp_s, mode, filmic_table));
        float3 s_c = lin_to_srgb3(gpu_tonemap(fetch_rt_hdr(src, sw, sh, sx, sy + 1).xyz * exp_s, mode, filmic_table));
        float3 w_c = lin_to_srgb3(gpu_tonemap(fetch_rt_hdr(src, sw, sh, sx - 1, sy).xyz * exp_s, mode, filmic_table));
        float3 e_c = lin_to_srgb3(gpu_tonemap(fetch_rt_hdr(src, sw, sh, sx + 1, sy).xyz * exp_s, mode, filmic_table));
        float3 mn = min(col, min(min(n_c, s_c), min(w_c, e_c)));
        float3 mx = max(col, max(max(n_c, s_c), max(w_c, e_c)));
        float3 amp = clamp(min(mn, 1.0f - mx) / max(mx, float3(1e-4f)), 0.0f, 1.0f);
        float3 w_cas = sqrt(amp) * (-mix(0.125f, 0.20f, clamp(sharp, 0.0f, 1.0f)));
        col = clamp((col + (n_c + s_c + w_c + e_c) * w_cas) / max(1.0f + 4.0f * w_cas, float3(1e-4f)), 0.0f, 1.0f);
    }

    float a_out = (pp.tone_opts.z > 0.5f) ? clamp(c4.w, 0.0f, 1.0f) : 1.0f;
    float ign = fract(52.9829189f * fract(0.06711056f * float(gid.x) + 0.00583715f * float(gid.y))) - 0.5f;
    float4 q = clamp(float4(col, a_out) * 255.0f + float4(ign, ign, ign, 0.5f), 0.0f, 255.0f);
    dst_rgba[gid.y * dw + gid.x] = uchar4(uchar(q.x), uchar(q.y), uchar(q.z), uchar(q.w));
}

// ── KERNEL 4 & 5: MetalSR v6 Neural Super Resolution (`552 B` trained half4 MLP + Wronski + Jimenez + Hasinoff + Edge Lock) ──
inline half4 sr_silu4(half4 x) {
    return x / (half4(1.0h) + exp(-clamp(x, half4(-8.0h), half4(8.0h))));
}

inline float3 rgb_to_ycocg(float3 c) {
    return float3(
         0.25f * c.r + 0.5f * c.g + 0.25f * c.b,
         0.5f  * c.r              - 0.5f * c.b,
        -0.25f * c.r + 0.5f * c.g - 0.25f * c.b
    );
}

inline float3 ycocg_to_rgb(float3 ycc) {
    float t = ycc.x - ycc.z;
    return float3(t + ycc.y, ycc.x + ycc.z, t - ycc.y);
}

inline float3 karis_fwd(float3 c) { return c / (1.0f + max(luma(c), 0.0f)); }
inline float3 karis_inv(float3 c) { return c / max(1.0f - max(luma(c), 0.0f), 1e-4f); }
inline float3 safe_log_hdr(float3 x) { return log2(1.0f + clamp(x, float3(0.0f), float3(1024.0f))); }

inline float4 sample_h4_bilinear(device const half4* buf, uint w, uint h, float2 uv) {
    float2 p = uv * float2(w, h) - 0.5f;
    int2 i0 = clamp(int2(floor(p)), int2(0), int2(w - 1u, h - 1u));
    int2 i1 = min(i0 + int2(1), int2(w - 1u, h - 1u));
    float2 fr = clamp(p - float2(i0), 0.0f, 1.0f);
    float4 c00 = float4(buf[uint(i0.y) * w + uint(i0.x)]);
    float4 c10 = float4(buf[uint(i0.y) * w + uint(i1.x)]);
    float4 c01 = float4(buf[uint(i1.y) * w + uint(i0.x)]);
    float4 c11 = float4(buf[uint(i1.y) * w + uint(i1.x)]);
    return mix(mix(c00, c10, fr.x), mix(c01, c11, fr.x), fr.y);
}

inline float4 sample_h4_catmull_rom(device const half4* buf, uint w, uint h, float2 uv) {
    float2 sz = float2(w, h);
    float2 sp = uv * sz;
    float2 tc1 = floor(sp - 0.5f) + 0.5f;
    float2 f = sp - tc1;
    float2 f2 = f * f, f3 = f2 * f;
    float2 w0 = f2 - 0.5f * (f3 + f);
    float2 w1 = 1.5f * f3 - 2.5f * f2 + 1.0f;
    float2 w3 = 0.5f * (f3 - f2);
    float2 w2 = 1.0f - w0 - w1 - w3;
    float2 w12 = w1 + w2;
    float2 tc0 = (tc1 - 1.0f) / sz;
    float2 tc3 = (tc1 + 2.0f) / sz;
    float2 tc12 = (tc1 + w2 / max(w12, float2(1e-5f))) / sz;
    float4 r = sample_h4_bilinear(buf, w, h, float2(tc12.x, tc0.y))  * (w12.x * w0.y)
             + sample_h4_bilinear(buf, w, h, float2(tc0.x,  tc12.y)) * (w0.x  * w12.y)
             + sample_h4_bilinear(buf, w, h, float2(tc12.x, tc12.y)) * (w12.x * w12.y)
             + sample_h4_bilinear(buf, w, h, float2(tc3.x,  tc12.y)) * (w3.x  * w12.y)
             + sample_h4_bilinear(buf, w, h, float2(tc12.x, tc3.y))  * (w12.x * w3.y);
    float ws = w12.x * w0.y + w0.x * w12.y + w12.x * w12.y + w3.x * w12.y + w12.x * w3.y;
    return max(r / max(ws, 1e-5f), float4(0.0f));
}

inline float3 sample_po_karis_bilinear(device const GpuPixelOut* buf, uint w, uint h, float2 pos_px) {
    float2 p = pos_px - 0.5f;
    int2 i0 = clamp(int2(floor(p)), int2(0), int2(w - 1u, h - 1u));
    int2 i1 = min(i0 + int2(1), int2(w - 1u, h - 1u));
    float2 fr = clamp(p - float2(i0), 0.0f, 1.0f);
    float3 c00 = karis_fwd(buf[uint(i0.y) * w + uint(i0.x)].beauty_alpha.xyz);
    float3 c10 = karis_fwd(buf[uint(i0.y) * w + uint(i1.x)].beauty_alpha.xyz);
    float3 c01 = karis_fwd(buf[uint(i1.y) * w + uint(i0.x)].beauty_alpha.xyz);
    float3 c11 = karis_fwd(buf[uint(i1.y) * w + uint(i1.x)].beauty_alpha.xyz);
    return mix(mix(c00, c10, fr.x), mix(c01, c11, fr.x), fr.y);
}

kernel void kernel_sr_analysis(
    constant GpuNeuralParams& u [[buffer(0)]],
    constant SRControllerWeights& W [[buffer(1)]],
    device const GpuPixelOut* curr_po [[buffer(2)]],
    device const float2* curr_mv [[buffer(3)]],
    device const half4* prev_hist [[buffer(4)]],
    device const float4* prev_nd [[buffer(5)]],
    device half4* out_ctrl0 [[buffer(6)]],
    device half4* out_ctrl1 [[buffer(7)]],
    device half4* out_ycc_m1 [[buffer(8)]],
    device half4* out_ycc_sig [[buffer(9)]],
    uint2 gid [[thread_position_in_grid]]
) {
    uint iw = u.dims.x, ih = u.dims.y, ow = u.dims.z, oh = u.dims.w;
    if (gid.x >= iw || gid.y >= ih) return;
    uint idx = gid.y * iw + gid.x;
    int2 mx = int2(int(iw) - 1, int(ih) - 1);
    int2 base = int2(gid);
    float2 inSize = float2(iw, ih);
    float2 uv = (float2(gid) + 0.5f) / inSize;

    float tapL[9];
    float3 centerHDR = curr_po[idx].beauty_alpha.xyz;
    float3 centerK = karis_fwd(centerHDR);
    float bestD = 1e30f, worstD = 0.0f;
    int2 bestC = base;
    float3 yccM1 = float3(0.0f), yccM2 = float3(0.0f);
    float yMin = 1e9f, yMax = -1e9f;

    int k = 0;
    for (int dy = -1; dy <= 1; ++dy) {
        for (int dx = -1; dx <= 1; ++dx) {
            int2 p = clamp(base + int2(dx, dy), int2(0), mx);
            GpuPixelOut po = curr_po[uint(p.y) * iw + uint(p.x)];
            float d = min(po.normal_depth.w, 1e6f);
            if (d < bestD) { bestD = d; bestC = p; }
            worstD = max(worstD, d);
            float3 ck = karis_fwd(po.beauty_alpha.xyz);
            tapL[k] = luma(ck);
            float3 yc = rgb_to_ycocg(ck);
            yccM1 += yc; yccM2 += yc * yc;
            yMin = min(yMin, yc.x);
            yMax = max(yMax, yc.x);
            k++;
        }
    }
    yccM1 /= 9.0f;
    float3 yccSig = sqrt(max(yccM2 / 9.0f - yccM1 * yccM1, float3(0.0f)));

    // Wronski 2x2 Luminance Structure Tensor J
    float gx0 = (tapL[2] + 2.0f * tapL[5] + tapL[8]) - (tapL[0] + 2.0f * tapL[3] + tapL[6]);
    float gy0 = (tapL[6] + 2.0f * tapL[7] + tapL[8]) - (tapL[0] + 2.0f * tapL[1] + tapL[2]);
    float gxL = tapL[4] - tapL[3], gxR = tapL[5] - tapL[4];
    float gyT = tapL[4] - tapL[1], gyB = tapL[7] - tapL[4];
    float Jxx = 0.25f * gx0 * gx0 + 0.5f * (gxL * gxL + gxR * gxR);
    float Jyy = 0.25f * gy0 * gy0 + 0.5f * (gyT * gyT + gyB * gyB);
    float Jxy = 0.25f * gx0 * gy0 + 0.25f * ((gxL + gxR) * (gyT + gyB));

    float tr = Jxx + Jyy;
    float disc = sqrt(max((Jxx - Jyy) * (Jxx - Jyy) + 4.0f * Jxy * Jxy, 0.0f));
    float lam1 = 0.5f * (tr + disc);
    float lam2 = max(0.5f * (tr - disc), 0.0f);
    float aniso = clamp((lam1 - lam2) / (lam1 + lam2 + 1e-4f), 0.0f, 1.0f);
    float anisoEff = aniso * smoothstep(0.0015f, 0.035f, lam1);
    float2 eigDir = (disc > 1e-6f)
        ? normalize(float2(2.0f * Jxy, (lam1 - Jxx) * 2.0f + select(1e-7f, -1e-7f, lam1 < Jxx)))
        : float2(1.0f, 0.0f);
    if (abs(Jxy) < 1e-6f) eigDir = (Jxx >= Jyy) ? float2(1.0f, 0.0f) : float2(0.0f, 1.0f);
    if (eigDir.x < 0.0f || (abs(eigDir.x) < 1e-4f && eigDir.y < 0.0f)) eigDir = -eigDir;

    bool isEdge = (worstD - bestD) > max(0.14f * bestD, 0.08f);
    uint bestIdx = uint(bestC.y) * iw + uint(bestC.x);
    float2 mvPx = curr_mv[isEdge ? bestIdx : idx];
    float2 prevUV = uv + mvPx / inSize;
    float dCenter = isEdge ? bestD : min(curr_po[idx].normal_depth.w, 1e6f);
    float3 nCenter = normalize(curr_po[isEdge ? bestIdx : idx].normal_depth.xyz + float3(1e-5f));

    bool valid = (u.jit_flags.z < 0.5f) && all(prevUV >= 0.0f) && all(prevUV <= 1.0f);
    float3 histHDR = centerHDR;
    float histConf = 0.0f, depthDisocc = 2.0f, normDisocc = 1.0f;
    if (valid) {
        float4 h4 = sample_h4_bilinear(prev_hist, ow, oh, prevUV);
        histHDR = h4.rgb;
        histConf = clamp(h4.a, 0.0f, 16.0f);
        int2 pi = clamp(int2(floor(prevUV * inSize)), int2(0), mx);
        float4 pnd = prev_nd[uint(pi.y) * iw + uint(pi.x)];
        float pd = min(pnd.w, 1e6f);
        float3 pn = normalize(pnd.xyz + float3(1e-5f));
        depthDisocc = clamp((abs(dCenter - pd) / max(0.12f * dCenter, 0.05f)) - 0.50f, 0.0f, 4.0f);
        normDisocc = clamp((1.0f - dot(nCenter, pn)) - 0.06f, 0.0f, 2.0f);
    }

    // Exact trained 12 -> 16 -> 4 half4 Neural TSR Controller (`metal_sr_kpcn.bin`, 552 B)
    float3 currLog = safe_log_hdr(centerHDR);
    float3 histLog = safe_log_hdr(histHDR);
    float3 diffLog = abs(currLog - histLog);
    float mvMag = clamp(length(mvPx) / 8.0f, 0.0f, 4.0f);

    half4 x0 = half4(half(luma(currLog)), half(luma(histLog)), half(luma(diffLog)), half(luma(yccSig)));
    half4 x1 = half4(0.55h, 0.50h, half(histConf / 16.0f), half(anisoEff));
    half4 x2 = half4(half(depthDisocc), half(normDisocc), half(mvMag), half(diffLog.r + diffLog.g + diffLog.b));

    half4 h[4];
    for (int g = 0; g < 4; ++g) {
        int r = g * 4;
        half4 acc;
        acc.x = dot(W.W1[r + 0][0], x0) + dot(W.W1[r + 0][1], x1) + dot(W.W1[r + 0][2], x2);
        acc.y = dot(W.W1[r + 1][0], x0) + dot(W.W1[r + 1][1], x1) + dot(W.W1[r + 1][2], x2);
        acc.z = dot(W.W1[r + 2][0], x0) + dot(W.W1[r + 2][1], x1) + dot(W.W1[r + 2][2], x2);
        acc.w = dot(W.W1[r + 3][0], x0) + dot(W.W1[r + 3][1], x1) + dot(W.W1[r + 3][2], x2);
        h[g] = sr_silu4(acc + W.B1[g]);
    }
    half4 out4;
    out4.x = dot(W.W2[0][0], h[0]) + dot(W.W2[0][1], h[1]) + dot(W.W2[0][2], h[2]) + dot(W.W2[0][3], h[3]);
    out4.y = dot(W.W2[1][0], h[0]) + dot(W.W2[1][1], h[1]) + dot(W.W2[1][2], h[2]) + dot(W.W2[1][3], h[3]);
    out4.z = dot(W.W2[2][0], h[0]) + dot(W.W2[2][1], h[1]) + dot(W.W2[2][2], h[2]) + dot(W.W2[2][3], h[3]);
    out4.w = dot(W.W2[3][0], h[0]) + dot(W.W2[3][1], h[1]) + dot(W.W2[3][2], h[2]) + dot(W.W2[3][3], h[3]);
    out4 += W.B2;

    float alphaScale = mix(0.65f, 1.35f, 1.0f / (1.0f + exp(-float(out4.x))));
    float clampGamma = mix(1.20f, 2.40f, 1.0f / (1.0f + exp(-float(out4.y))));
    float hfWienerK = mix(0.35f, 1.25f, 1.0f / (1.0f + exp(-float(out4.z))));

    float disocc = clamp(depthDisocc * 0.65f + normDisocc * 0.90f, 0.0f, 1.0f);
    float lCurr = max(luma(centerK), 0.04f);
    float lHist = max(luma(karis_fwd(histHDR)), 0.04f);
    float relL = abs(lCurr - lHist) / max(lCurr, lHist);
    float reactiveReset = clamp(max(disocc, smoothstep(0.20f, 0.55f, relL) * 0.85f), 0.0f, 1.0f);

    // MetalSR v6 Sub-Pixel Thin-Edge Lock cue
    float2 mvL = curr_mv[uint(base.y) * iw + uint(max(base.x - 1, 0))];
    float2 mvR = curr_mv[uint(base.y) * iw + uint(min(base.x + 1, mx.x))];
    float2 mvT = curr_mv[uint(max(base.y - 1, 0)) * iw + uint(base.x)];
    float2 mvB = curr_mv[uint(min(base.y + 1, mx.y)) * iw + uint(base.x)];
    float mvVar = length(mvL - mvPx) + length(mvR - mvPx) + length(mvT - mvPx) + length(mvB - mvPx);
    float edgeCue = max(smoothstep(0.0020f, 0.028f, lam1), smoothstep(0.032f, 0.13f, yccSig.x));
    float geoSum = depthDisocc + normDisocc;
    float geoLock = (valid && geoSum < 0.25f) ? (1.0f - smoothstep(0.04f, 0.25f, geoSum)) : 0.0f;
    float meanRelL = abs(max(yccM1.x, 0.04f) - lHist) / max(max(yccM1.x, 0.04f), lHist);
    float edgeLock = clamp(edgeCue * geoLock * (1.0f - smoothstep(0.55f, 2.60f, mvVar)) * (1.0f - smoothstep(0.18f, 0.42f, meanRelL)), 0.0f, 1.0f);

    out_ctrl0[idx] = half4(half(eigDir.x), half(eigDir.y), half(anisoEff), half(alphaScale));
    out_ctrl1[idx] = half4(half(clampGamma), half(hfWienerK), half(reactiveReset), half(edgeLock));
    out_ycc_m1[idx] = half4(half(yccM1.x), half(yccM1.y), half(yccM1.z), half(yMin));
    out_ycc_sig[idx] = half4(half(yccSig.x), half(yccSig.y), half(yccSig.z), half(yMax));
}

kernel void kernel_sr_resolve(
    constant GpuNeuralParams& u [[buffer(0)]],
    device const GpuPixelOut* curr_po [[buffer(1)]],
    device const float2* curr_mv [[buffer(2)]],
    device const half4* ctrl0_buf [[buffer(3)]],
    device const half4* ctrl1_buf [[buffer(4)]],
    device const half4* ycc_m1_buf [[buffer(5)]],
    device const half4* ycc_sig_buf [[buffer(6)]],
    device const half4* prev_hist [[buffer(7)]],
    device const float4* prev_nd [[buffer(8)]],
    device half4* out_hist [[buffer(9)]],
    uint2 gid [[thread_position_in_grid]]
) {
    uint iw = u.dims.x, ih = u.dims.y, ow = u.dims.z, oh = u.dims.w;
    if (gid.x >= ow || gid.y >= oh) return;

    float2 outSize = float2(ow, oh);
    float2 inSize = float2(iw, ih);
    float2 scale = outSize / inSize;
    int2 mx = int2(int(iw) - 1, int(ih) - 1);

    float2 uv = (float2(gid) + 0.5f) / outSize;
    float2 unjitPos = uv * inSize - u.jit_flags.xy;
    float2 unjitUV = unjitPos / inSize;
    int2 base = clamp(int2(floor(unjitPos)), int2(0), mx);

    float4 ctrl0 = sample_h4_bilinear(ctrl0_buf, iw, ih, unjitUV);
    float4 ctrl1 = sample_h4_bilinear(ctrl1_buf, iw, ih, unjitUV);
    float4 yccM1Min = sample_h4_bilinear(ycc_m1_buf, iw, ih, unjitUV);
    float4 yccSigMax = sample_h4_bilinear(ycc_sig_buf, iw, ih, unjitUV);

    float2 edgeNormal = ctrl0.xy;
    float enLen = length(edgeNormal);
    edgeNormal = (enLen > 1e-4f) ? (edgeNormal / enLen) : float2(1.0f, 0.0f);
    float2 edgeTangent = float2(-edgeNormal.y, edgeNormal.x);
    float anisoEff = clamp(ctrl0.z, 0.0f, 1.0f);
    float alphaScale = clamp(ctrl0.w, 0.50f, 1.55f);
    float clampGamma = clamp(ctrl1.x, 1.10f, 2.50f);
    float hfWienerK = clamp(ctrl1.y, 0.30f, 1.35f);
    float ctrlReset = clamp(ctrl1.z, 0.0f, 1.0f);
    float edgeLock = clamp(ctrl1.w, 0.0f, 1.0f);

    float3 yccM1 = yccM1Min.xyz;
    float yMin = min(yccM1Min.w, yccM1.x);
    float3 yccSig = max(yccSigMax.xyz, float3(0.0f));
    float yMax = max(yccSigMax.w, yccM1.x);

    // Jimenez 5-Tap Catmull-Rom in Karis-weighted HDR space
    float2 tc1 = floor(unjitPos - 0.5f) + 0.5f;
    float2 f = unjitPos - tc1;
    float2 f2 = f * f, f3 = f2 * f;
    float2 w0 = f2 - 0.5f * (f3 + f);
    float2 w1 = 1.5f * f3 - 2.5f * f2 + 1.0f;
    float2 w3 = 0.5f * (f3 - f2);
    float2 w2 = 1.0f - w0 - w1 - w3;
    float2 w12 = w1 + w2;
    float2 tc0Px = tc1 - 1.0f, tc3Px = tc1 + 2.0f;
    float2 tc12Px = tc1 + w2 / max(w12, float2(1e-5f));

    float3 cN = sample_po_karis_bilinear(curr_po, iw, ih, float2(tc12Px.x, tc0Px.y));
    float3 cW = sample_po_karis_bilinear(curr_po, iw, ih, float2(tc0Px.x,  tc12Px.y));
    float3 cC = sample_po_karis_bilinear(curr_po, iw, ih, float2(tc12Px.x, tc12Px.y));
    float3 cE = sample_po_karis_bilinear(curr_po, iw, ih, float2(tc3Px.x,  tc12Px.y));
    float3 cS = sample_po_karis_bilinear(curr_po, iw, ih, float2(tc12Px.x, tc3Px.y));
    float wN = w12.x * w0.y, wW = w0.x * w12.y, wC = w12.x * w12.y, wE = w3.x * w12.y, wS = w12.x * w3.y;
    float3 crK = (cN * wN + cW * wW + cC * wC + cE * wE + cS * wS) / max(wN + wW + wC + wE + wS, 1e-5f);

    float3 crMin = float3(yMin, yccM1.y - 1.8f * yccSig.y, yccM1.z - 1.8f * yccSig.z);
    float3 crMax = float3(yMax, yccM1.y + 1.8f * yccSig.y, yccM1.z + 1.8f * yccSig.z);
    float3 polyK = max(ycocg_to_rgb(clamp(rgb_to_ycocg(max(crK, float3(0.0f))), crMin, crMax)), float3(0.0f));

    // 3-Tap Wronski Directional Edge-Tangent Refinement
    float2 tangStepPx = edgeTangent * 0.52f;
    float3 cT1 = sample_po_karis_bilinear(curr_po, iw, ih, unjitPos + tangStepPx);
    float3 cT2 = sample_po_karis_bilinear(curr_po, iw, ih, unjitPos - tangStepPx);
    float3 tangK = 0.50f * cC + 0.25f * (cT1 + cT2);
    float tangMix = 0.42f * anisoEff * clamp((scale.x - 0.65f) / 0.85f, 0.38f, 1.0f);
    float3 currSpatialK = mix(polyK, tangK, tangMix);
    float3 currSpatial = karis_inv(currSpatialK);

    // Anisotropic Lorentzian sub-pixel proximity weight
    float2 phaseOff = (unjitPos - (floor(unjitPos) + 0.5f)) * scale;
    float dPerp = dot(phaseOff, edgeNormal);
    float dTang = dot(phaseOff, edgeTangent);
    float anisoDist2 = dPerp * dPerp * 1.45f + dTang * dTang * (1.45f / (1.0f + 0.70f * anisoEff));
    float outHitWeight = 1.0f / (1.0f + 1.85f * anisoDist2);

    // 5-tap foreground depth dilation for crisp silhouette MVs
    float bestD = min(curr_po[uint(base.y) * iw + uint(base.x)].normal_depth.w, 1e6f);
    float worstD = bestD;
    int2 bestC = base;
    const int2 offs[4] = { int2(-1, 0), int2(1, 0), int2(0, -1), int2(0, 1) };
    for (int i = 0; i < 4; ++i) {
        int2 p = clamp(base + offs[i], int2(0), mx);
        float d = min(curr_po[uint(p.y) * iw + uint(p.x)].normal_depth.w, 1e6f);
        if (d < bestD) { bestD = d; bestC = p; }
        worstD = max(worstD, d);
    }
    bool isEdge = (worstD - bestD) > max(0.14f * bestD, 0.08f);
    float2 mvPx = curr_mv[uint(bestC.y) * iw + uint(bestC.x)];
    float2 prevUV = uv + mvPx / inSize;
    float dCenter = isEdge ? bestD : min(curr_po[uint(base.y) * iw + uint(base.x)].normal_depth.w, 1e6f);

    bool valid = (u.jit_flags.z < 0.5f) && all(prevUV >= 0.0f) && all(prevUV <= 1.0f);
    float3 finalHDR = currSpatial;
    float newConf = max(outHitWeight, 0.25f);

    if (valid) {
        float4 h4 = sample_h4_catmull_rom(prev_hist, ow, oh, prevUV);
        float3 histHDR = h4.rgb;
        float histConf = clamp(h4.a, 0.0f, 16.0f);

        int2 pi = clamp(int2(floor(prevUV * inSize)), int2(0), mx);
        float pd = min(prev_nd[uint(pi.y) * iw + uint(pi.x)].w, 1e6f);
        float depthDisocc = clamp((abs(dCenter - pd) / max(0.12f * dCenter, 0.05f)) - 0.50f, 0.0f, 1.0f);

        float3 cYcc = rgb_to_ycocg(currSpatialK);
        float3 hYccRaw = rgb_to_ycocg(karis_fwd(histHDR));
        float lumaCurr = max(cYcc.x, 0.04f), lumaHist = max(hYccRaw.x, 0.04f), lumaMean = max(yccM1.x, 0.04f);
        float relDiff = abs(lumaCurr - lumaHist) / max(lumaCurr, lumaHist);
        float meanRelDiff = abs(lumaMean - lumaHist) / max(lumaMean, lumaHist);

        float preDisocc = max(depthDisocc, ctrlReset * 0.85f);
        float lockW = 0.0f;
        if (edgeLock > 0.15f && preDisocc < 0.25f) {
            float confGain = mix(0.45f, 1.0f, clamp((histConf - 0.5f) / 6.0f, 0.0f, 1.0f));
            lockW = smoothstep(0.15f, 0.65f, edgeLock) * (1.0f - smoothstep(0.05f, 0.25f, preDisocc))
                  * (1.0f - smoothstep(0.15f, 0.32f, meanRelDiff)) * confGain;
        }

        // Livingstone asymmetric Y/CoCg clamp + Hasinoff 2-band Wiener temporal merge
        float effGamma = clampGamma + 0.35f * lockW;
        float3 gammaVec = float3(effGamma, effGamma * 1.25f, effGamma * 1.25f);
        float3 vMin = yccM1 - gammaVec * yccSig;
        float3 vMax = yccM1 + gammaVec * yccSig;
        vMin.x = min(max(vMin.x, yMin), yccM1.x);
        vMax.x = max(min(vMax.x, yMax), yccM1.x);
        float3 hYccClamped = clamp(hYccRaw, vMin, vMax);

        float clampDist = length(hYccRaw - hYccClamped);
        float effRelDiff = mix(relDiff, meanRelDiff, 0.72f * lockW);
        float reactive = clamp(smoothstep(0.16f, 0.50f, effRelDiff) + smoothstep(0.05f, 0.22f, clampDist), 0.0f, 1.0f);
        float resetW = clamp(max(preDisocc, reactive * 0.88f), 0.0f, 1.0f);
        float effConf = histConf * (1.0f - resetW);

        float wSample = max(outHitWeight, max(0.07f, resetW * 0.92f)) * alphaScale;
        newConf = min(effConf + wSample, 14.0f);
        float alphaLow = clamp(wSample / max(newConf, 1e-4f), 0.035f, 0.96f);

        float3 currHF = cYcc - yccM1;
        float3 histHF = hYccClamped - yccM1;
        float hfDiff2 = dot(currHF - histHF, currHF - histHF);
        float wienerHF = clamp(hfDiff2 / (hfDiff2 + max(dot(yccSig, yccSig), 1e-4f) * hfWienerK), 0.0f, 0.75f);
        float alphaHigh = clamp(max(alphaLow, wienerHF * max(outHitWeight, 0.25f)), 0.04f, 0.96f);

        float activeLock = (edgeLock > 0.15f && resetW < 0.25f) ? (lockW * (1.0f - resetW * 4.0f)) : 0.0f;
        float lumaSpike = abs(cYcc.x - yccM1.x) / max(yccSig.x + 0.035f, 0.035f);
        float antiFlick = 1.0f - 0.26f * smoothstep(1.10f, 2.35f, lumaSpike) * (1.0f - resetW);
        alphaLow  = clamp(alphaLow  * (1.0f - 0.45f * activeLock) * antiFlick, 0.022f, 0.96f);
        alphaHigh = clamp(alphaHigh * (1.0f - 0.55f * activeLock) * antiFlick, 0.025f, 0.96f);

        float3 mergedLow = mix(hYccClamped, cYcc, alphaLow);
        float3 mergedHigh = mix(histHF, currHF, alphaHigh);
        float3 mergedYcc = clamp(yccM1 + mix(mergedLow - yccM1, mergedHigh, 0.55f), min(cYcc, hYccClamped), max(cYcc, hYccClamped));
        finalHDR = karis_inv(max(ycocg_to_rgb(mergedYcc), float3(0.0f)));
    }

    out_hist[gid.y * ow + gid.x] = half4(half3(clamp(finalHDR, 0.0f, 32.0f)), half(newConf));
}

kernel void kernel_copy_prev_nd(
    constant GpuNeuralParams& u [[buffer(0)]],
    device const GpuPixelOut* curr_po [[buffer(1)]],
    device float4* prev_nd [[buffer(2)]],
    uint2 gid [[thread_position_in_grid]]
) {
    uint iw = u.dims.x, ih = u.dims.y;
    if (gid.x >= iw || gid.y >= ih) return;
    uint idx = gid.y * iw + gid.x;
    prev_nd[idx] = curr_po[idx].normal_depth;
}

kernel void kernel_tonemap_cas_sr(
    device const half4* src_sr [[buffer(0)]],
    device const GpuPostParams* pp_ptr [[buffer(1)]],
    device uchar4* dst_rgba [[buffer(2)]],
    device const uint* filmic_table [[buffer(3)]],
    uint2 gid [[thread_position_in_grid]]
) {
    GpuPostParams pp = *pp_ptr;
    uint dw = pp.dims.z, dh = pp.dims.w;
    if (gid.x >= dw || gid.y >= dh) return;
    float exp_s = pp.tone_opts.x;
    float sharp = pp.tone_opts.y;
    int mode = int(pp.tone_opts.w + 0.5f);
    int ix = int(gid.x), iy = int(gid.y);
    int mw = int(dw) - 1, mh = int(dh) - 1;

    float3 col = lin_to_srgb3(gpu_tonemap(float3(src_sr[gid.y * dw + gid.x].rgb) * exp_s, mode, filmic_table));
    if (sharp > 1e-3f) {
        float3 n_c = lin_to_srgb3(gpu_tonemap(float3(src_sr[uint(max(iy - 1, 0)) * dw + gid.x].rgb) * exp_s, mode, filmic_table));
        float3 s_c = lin_to_srgb3(gpu_tonemap(float3(src_sr[uint(min(iy + 1, mh)) * dw + gid.x].rgb) * exp_s, mode, filmic_table));
        float3 w_c = lin_to_srgb3(gpu_tonemap(float3(src_sr[gid.y * dw + uint(max(ix - 1, 0))].rgb) * exp_s, mode, filmic_table));
        float3 e_c = lin_to_srgb3(gpu_tonemap(float3(src_sr[gid.y * dw + uint(min(ix + 1, mw))].rgb) * exp_s, mode, filmic_table));
        float3 mn = min(col, min(min(n_c, s_c), min(w_c, e_c)));
        float3 mx = max(col, max(max(n_c, s_c), max(w_c, e_c)));
        float3 amp = clamp(min(mn, 1.0f - mx) / max(mx, float3(1e-4f)), 0.0f, 1.0f);
        float3 w_cas = sqrt(amp) * (-mix(0.125f, 0.20f, clamp(sharp, 0.0f, 1.0f)));
        col = clamp((col + (n_c + s_c + w_c + e_c) * w_cas) / max(1.0f + 4.0f * w_cas, float3(1e-4f)), 0.0f, 1.0f);
    }
    float ign = fract(52.9829189f * fract(0.06711056f * float(gid.x) + 0.00583715f * float(gid.y))) - 0.5f;
    float3 q = clamp(col * 255.0f + ign, 0.0f, 255.0f);
    dst_rgba[gid.y * dw + gid.x] = uchar4(uchar(q.x), uchar(q.y), uchar(q.z), 255u);
}

// ── KERNELS 6–9: MetalRR v7 Ray Reconstruction (`7,080 B` 5-Bank Multi-Scale Diffuse + Specular KPCN + `65,536`-slot SHaRC) ──
inline void eval_kpcn_mlp(
    constant KPCNWeights& W,
    half4 x0, half4 x1, half4 x2, half4 x3,
    thread float outF[12]
) {
    half4 h[6];
    for (int g = 0; g < 6; ++g) {
        int r = g * 4;
        half4 acc;
        acc.x = dot(W.W1[r+0][0], x0) + dot(W.W1[r+0][1], x1) + dot(W.W1[r+0][2], x2) + dot(W.W1[r+0][3], x3);
        acc.y = dot(W.W1[r+1][0], x0) + dot(W.W1[r+1][1], x1) + dot(W.W1[r+1][2], x2) + dot(W.W1[r+1][3], x3);
        acc.z = dot(W.W1[r+2][0], x0) + dot(W.W1[r+2][1], x1) + dot(W.W1[r+2][2], x2) + dot(W.W1[r+2][3], x3);
        acc.w = dot(W.W1[r+3][0], x0) + dot(W.W1[r+3][1], x1) + dot(W.W1[r+3][2], x2) + dot(W.W1[r+3][3], x3);
        h[g] = sr_silu4(acc + W.B1[g]);
    }
    for (int g = 0; g < 3; ++g) {
        int r = g * 4;
        half4 acc;
        acc.x = dot(W.W2[r+0][0], h[0]) + dot(W.W2[r+0][1], h[1]) + dot(W.W2[r+0][2], h[2]) + dot(W.W2[r+0][3], h[3]) + dot(W.W2[r+0][4], h[4]) + dot(W.W2[r+0][5], h[5]);
        acc.y = dot(W.W2[r+1][0], h[0]) + dot(W.W2[r+1][1], h[1]) + dot(W.W2[r+1][2], h[2]) + dot(W.W2[r+1][3], h[3]) + dot(W.W2[r+1][4], h[4]) + dot(W.W2[r+1][5], h[5]);
        acc.z = dot(W.W2[r+2][0], h[0]) + dot(W.W2[r+2][1], h[1]) + dot(W.W2[r+2][2], h[2]) + dot(W.W2[r+2][3], h[3]) + dot(W.W2[r+2][4], h[4]) + dot(W.W2[r+2][5], h[5]);
        acc.w = dot(W.W2[r+3][0], h[0]) + dot(W.W2[r+3][1], h[1]) + dot(W.W2[r+3][2], h[2]) + dot(W.W2[r+3][3], h[3]) + dot(W.W2[r+3][4], h[4]) + dot(W.W2[r+3][5], h[5]);
        acc += W.B2[g];
        outF[r+0] = float(acc.x); outF[r+1] = float(acc.y);
        outF[r+2] = float(acc.z); outF[r+3] = float(acc.w);
    }
}

kernel void kernel_rr_sharc_pre(
    constant GpuNeuralParams& u [[buffer(0)]],
    device half4* world_hash [[buffer(1)]],
    device const GpuPixelOut* curr_po [[buffer(2)]],
    device const half4* in_diff [[buffer(3)]],
    device const half4* in_spec [[buffer(4)]],
    device const float4* wpos [[buffer(5)]],
    device half4* out_diff [[buffer(6)]],
    device half4* out_spec [[buffer(7)]],
    uint2 gid [[thread_position_in_grid]]
) {
    uint w = u.dims.x, h = u.dims.y;
    if (gid.x >= w || gid.y >= h) return;
    uint idx = gid.y * w + gid.x;
    int2 mx = int2(int(w) - 1, int(h) - 1);
    int2 base = int2(gid);

    float4 d0f = float4(in_diff[idx]);
    float4 s0f = float4(in_spec[idx]);
    float3 diffIrr = d0f.rgb;
    float3 specIrr = s0f.rgb;
    float rough = clamp(curr_po[idx].albedo_rough.w, 0.0f, 1.0f);

    float3 dm1 = float3(0.0f), dm2 = float3(0.0f);
    float3 sm1 = float3(0.0f), sm2 = float3(0.0f);
    for (int dy = -1; dy <= 1; ++dy) {
        for (int dx = -1; dx <= 1; ++dx) {
            int2 p = clamp(base + int2(dx, dy), int2(0), mx);
            uint pi = uint(p.y) * w + uint(p.x);
            float3 dv = float3(in_diff[pi].rgb);
            float3 sv = float3(in_spec[pi].rgb);
            dm1 += dv; dm2 += dv * dv;
            sm1 += sv; sm2 += sv * sv;
        }
    }
    dm1 /= 9.0f; sm1 /= 9.0f;
    float3 dsd = sqrt(max(dm2 / 9.0f - dm1 * dm1, float3(0.0f)));
    float3 ssd = sqrt(max(sm2 / 9.0f - sm1 * sm1, float3(0.0f)));

    // 3x3 firefly clamp before KPCN & specular filter
    diffIrr = min(diffIrr, dm1 + 3.2f * dsd + 0.30f);
    float sk = mix(3.2f, 2.0f, smoothstep(0.08f, 0.35f, rough));
    specIrr = min(specIrr, sm1 + sk * ssd + 0.22f);

    // 65,536-slot World-Space 3D Hash Irradiance Cache (`SHaRC`-lite, active in multi-frame temporal mode only)
    float4 wp = wpos[idx];
    if (u.jit_flags.z < 0.5f && wp.w > 0.5f) {
        float3 n0 = normalize(curr_po[idx].normal_depth.xyz + float3(1e-5f));
        uint hIdx = world_hash_key(wp.xyz, n0);
        float4 cached = float4(world_hash[hIdx]);
        float spp = max(d0f.a, 1.0f);
        if (cached.a > 1.5f && spp <= 8.0f) {
            float cw = clamp((cached.a / 12.0f) * (1.0f - spp / 12.0f), 0.0f, 0.45f);
            diffIrr = mix(diffIrr, cached.rgb, cw);
        }
        float nw = min(cached.a + 1.0f, 16.0f);
        float upd = (cached.a < 0.5f) ? 1.0f : (1.0f / nw);
        world_hash[hIdx] = half4(half3(clamp(mix(cached.rgb, diffIrr, upd), 0.0f, 24.0f)), half(nw));
    }

    out_diff[idx] = half4(half3(clamp(diffIrr, 0.0f, 24.0f)), half(d0f.a));
    out_spec[idx] = half4(half3(clamp(specIrr, 0.0f, 24.0f)), half(s0f.a));
}

kernel void kernel_rr_kpcn_diffuse(
    constant GpuNeuralParams& u [[buffer(0)]],
    constant KPCNWeights* W [[buffer(1)]],
    device const GpuPixelOut* curr_po [[buffer(2)]],
    device const half4* in_irrad [[buffer(3)]],
    device half4* out_irrad [[buffer(4)]],
    uint2 gid [[thread_position_in_grid]]
) {
    uint w = u.dims.x, h = u.dims.y;
    if (gid.x >= w || gid.y >= h) return;
    uint idx = gid.y * w + gid.x;

    int stepSize = max(int(u.jit_flags.w + 0.5f), 1);
    int passIdx = (stepSize <= 1) ? 0 : ((stepSize <= 2) ? 1 : 2);
    float4 c0Full = float4(in_irrad[idx]);
    float3 c0 = c0Full.rgb;
    float histN = c0Full.a;
    GpuPixelOut po0 = curr_po[idx];
    float d0 = min(po0.normal_depth.w, 1e6f);
    if (d0 >= 1e5f) {
        out_irrad[idx] = half4(half3(c0), half(histN));
        return;
    }
    float3 n0 = normalize(po0.normal_depth.xyz + float3(1e-5f));
    float rough = clamp(po0.albedo_rough.w, 0.0f, 1.0f);
    float var0 = max(po0.meta.x, 0.0025f);
    uint oid0 = as_type<uint>(po0.meta.y);

    int2 base = int2(gid);
    int2 mx = int2(int(w) - 1, int(h) - 1);
    float3 tapYcc[9];
    float tapGeo[9], tapDLum[9];
    float3 m1Log = float3(0.0f), m2Log = float3(0.0f);

    float3 c0Ycc = rgb_to_ycocg(c0);
    float l0 = c0Ycc.x;

    int k = 0;
    for (int dy = -1; dy <= 1; ++dy) {
        for (int dx = -1; dx <= 1; ++dx) {
            int2 p = clamp(base + int2(dx, dy) * stepSize, int2(0), mx);
            uint pi = uint(p.y) * w + uint(p.x);
            float3 c1 = float3(in_irrad[pi].rgb);
            GpuPixelOut po1 = curr_po[pi];
            float d1 = min(po1.normal_depth.w, 1e6f);
            float3 n1 = normalize(po1.normal_depth.xyz + float3(1e-5f));
            uint oid1 = as_type<uint>(po1.meta.y);

            float3 ycc1 = rgb_to_ycocg(c1);
            float wD = exp(-abs(d0 - d1) / max(0.06f * d0 * float(stepSize), 0.015f));
            float wN = pow(max(dot(n0, n1), 0.0f), 32.0f);
            float wId = (oid0 == oid1) ? 1.0f : 0.15f;

            tapYcc[k] = ycc1;
            tapGeo[k] = (dx == 0 && dy == 0) ? 1.0f : max(wD * wN * wId, 1e-4f);
            tapDLum[k] = (dx == 0 && dy == 0) ? 0.0f : abs(l0 - ycc1.x);
            float3 lv = safe_log_hdr(c1);
            m1Log += lv; m2Log += lv * lv;
            k++;
        }
    }
    m1Log /= 9.0f;
    float3 sdLog = sqrt(max(m2Log / 9.0f - m1Log * m1Log, float3(0.0f)));

    // Per-scale trained 16 -> 24 -> 12 half4 KPCN (banks 0, 1, 2 for step 1, 2, 4)
    float3 lCurr = safe_log_hdr(c0);
    half4 x0 = half4(half(lCurr.r), half(lCurr.g), half(lCurr.b), half(sqrt(var0)));
    half4 x1 = half4(half(min(histN / 24.0f, 16.0f)), half(float(passIdx) * 0.5f), half(m1Log.r), half(m1Log.g));
    half4 x2 = half4(half(m1Log.b), half(sdLog.r), half(sdLog.g), half(sdLog.b));
    half4 x3 = half4(half(rough), 1.0h, half(min(d0 * 0.1f, 100.0f)), half(min(l0, 24.0f)));

    float outF[12];
    eval_kpcn_mlp(W[passIdx], x0, x1, x2, x3, outF);

    float sigmaLum = max(1.85f * sqrt(var0), 0.09f) * exp(clamp(outF[9], -2.0f, 2.5f));
    float sigmaChr = sigmaLum * 2.3f * exp(clamp(outF[10], -1.5f, 2.0f));
    float geoPow = exp(clamp(outF[11], -1.5f, 1.5f));

    float maxLogit = outF[0];
    for (int i = 1; i < 9; ++i) maxLogit = max(maxLogit, outF[i]);

    float lumOut = 0.0f, lumWSum = 0.0f, chrWSum = 0.0f;
    float2 chrOut = float2(0.0f);
    for (int i = 0; i < 9; ++i) {
        float kPred = exp(clamp(outF[i] - maxLogit, -10.0f, 0.0f));
        float wG = (i == 4) ? 1.0f : pow(tapGeo[i], geoPow);
        float wL = (i == 4) ? 1.0f : exp(-tapDLum[i] / sigmaLum);
        float wC = (i == 4) ? 1.0f : exp(-tapDLum[i] / sigmaChr);
        float wl = kPred * wG * wL;
        float wc = kPred * wG * wC;
        lumOut += tapYcc[i].x * wl;  lumWSum += wl;
        chrOut += tapYcc[i].yz * wc; chrWSum += wc;
    }

    float3 filtered = max(ycocg_to_rgb(float3(lumOut / max(lumWSum, 1e-5f), chrOut / max(chrWSum, 1e-5f))), float3(0.0f));
    out_irrad[idx] = half4(half3(clamp(filtered, 0.0f, 24.0f)), half(histN));
}

kernel void kernel_rr_spec_filter(
    constant GpuNeuralParams& u [[buffer(0)]],
    constant KPCNWeights* W [[buffer(1)]],
    device const GpuPixelOut* curr_po [[buffer(2)]],
    device const half4* in_spec [[buffer(3)]],
    device half4* out_spec [[buffer(4)]],
    uint2 gid [[thread_position_in_grid]]
) {
    uint w = u.dims.x, h = u.dims.y;
    if (gid.x >= w || gid.y >= h) return;
    uint idx = gid.y * w + gid.x;

    float4 c0Full = float4(in_spec[idx]);
    float3 c0 = c0Full.rgb;
    float hitDist = c0Full.a;
    GpuPixelOut po0 = curr_po[idx];
    float d0 = min(po0.normal_depth.w, 1e6f);
    float rough = clamp(po0.albedo_rough.w, 0.0f, 1.0f);
    int stepSize = max(int(u.jit_flags.w + 0.5f), 1);
    int passIdx = (stepSize <= 1) ? 3 : 4;

    // Keep mirrors razor-sharp!
    if (d0 >= 1e5f || rough < 0.08f) {
        out_spec[idx] = half4(c0Full);
        return;
    }

    float3 n0 = normalize(po0.normal_depth.xyz + float3(1e-5f));
    float var0 = max(po0.meta.x, 0.002f);
    float physFoot = clamp(rough * rough * (0.45f + 0.55f * min(hitDist, 4.0f)), 0.05f, 1.0f);
    float baseSigmaL = max(1.5f * sqrt(var0) * (0.6f + 1.2f * physFoot), 0.08f);
    float nPow = mix(96.0f, 20.0f, rough);
    float l0 = luma(c0);

    int2 base = int2(gid);
    int2 mx = int2(int(w) - 1, int(h) - 1);
    float3 tapYcc[9];
    float tapGeo[9], tapDLum[9];
    float3 m1Log = float3(0.0f), m2Log = float3(0.0f);

    int k = 0;
    for (int dy = -1; dy <= 1; ++dy) {
        for (int dx = -1; dx <= 1; ++dx) {
            int2 p = clamp(base + int2(dx, dy) * stepSize, int2(0), mx);
            uint pi = uint(p.y) * w + uint(p.x);
            float3 s1 = float3(in_spec[pi].rgb);
            GpuPixelOut po1 = curr_po[pi];
            float d1 = min(po1.normal_depth.w, 1e6f);
            float3 n1 = normalize(po1.normal_depth.xyz + float3(1e-5f));
            float r1 = clamp(po1.albedo_rough.w, 0.0f, 1.0f);
            float wD = exp(-abs(d0 - d1) / max(0.05f * d0 * float(stepSize), 0.015f));
            float wN = pow(max(dot(n0, n1), 0.0f), nPow);
            float wR = exp(-abs(rough - r1) / 0.12f);
            tapYcc[k] = rgb_to_ycocg(s1);
            tapGeo[k] = (dx == 0 && dy == 0) ? 1.0f : max(wD * wN * wR, 1e-4f);
            tapDLum[k] = (dx == 0 && dy == 0) ? 0.0f : abs(l0 - luma(s1));
            float3 lv = safe_log_hdr(s1);
            m1Log += lv; m2Log += lv * lv;
            k++;
        }
    }
    m1Log /= 9.0f;
    float3 sdLog = sqrt(max(m2Log / 9.0f - m1Log * m1Log, float3(0.0f)));

    // Per-scale trained 16 -> 24 -> 12 half4 Specular KPCN (banks 3, 4 for step 1, 2)
    float3 lCurr = safe_log_hdr(c0);
    half4 x0 = half4(half(lCurr.r), half(lCurr.g), half(lCurr.b), half(sqrt(var0)));
    half4 x1 = half4(half(min(hitDist, 8.0f) * 0.125f), half(physFoot), half(m1Log.r), half(m1Log.g));
    half4 x2 = half4(half(m1Log.b), half(sdLog.r), half(sdLog.g), half(sdLog.b));
    half4 x3 = half4(half(rough), half(float(stepSize) * 0.5f), half(min(d0 * 0.1f, 100.0f)), half(min(l0, 24.0f)));

    float outF[12];
    eval_kpcn_mlp(W[passIdx], x0, x1, x2, x3, outF);

    float sigmaL = baseSigmaL * exp(clamp(outF[9], -2.0f, 2.5f));
    float geoPow = exp(clamp(outF[10], -1.5f, 1.5f));
    float sigmaC = sigmaL * exp(clamp(outF[11], -1.5f, 2.5f));

    float maxLogit = outF[0];
    for (int i = 1; i < 9; ++i) maxLogit = max(maxLogit, outF[i]);

    float lumOut = 0.0f, lumWSum = 0.0f, chrWSum = 0.0f;
    float2 chrOut = float2(0.0f);
    for (int i = 0; i < 9; ++i) {
        float kPred = exp(clamp(outF[i] - maxLogit, -10.0f, 0.0f));
        float wG = (i == 4) ? 1.0f : pow(tapGeo[i], geoPow);
        float wL = (i == 4) ? 1.0f : exp(-tapDLum[i] / sigmaL);
        float wC = (i == 4) ? 1.0f : exp(-tapDLum[i] / sigmaC);
        float wl = kPred * wG * wL;
        float wc = kPred * wG * wC;
        lumOut += tapYcc[i].x * wl;  lumWSum += wl;
        chrOut += tapYcc[i].yz * wc; chrWSum += wc;
    }

    float3 filtered = max(ycocg_to_rgb(float3(lumOut / max(lumWSum, 1e-5f), chrOut / max(chrWSum, 1e-5f))), float3(0.0f));
    out_spec[idx] = half4(half3(clamp(filtered, 0.0f, 24.0f)), half(hitDist));
}

kernel void kernel_rr_remod(
    constant GpuNeuralParams& u [[buffer(0)]],
    device const half4* diff_irrad [[buffer(1)]],
    device const half4* spec_irrad [[buffer(2)]],
    device const half4* diff_alb [[buffer(3)]],
    device const half4* spec_alb [[buffer(4)]],
    device const half4* emit_buf [[buffer(5)]],
    device GpuPixelOut* out_buf [[buffer(6)]],
    uint2 gid [[thread_position_in_grid]]
) {
    uint w = u.dims.x, h = u.dims.y;
    if (gid.x >= w || gid.y >= h) return;
    uint idx = gid.y * w + gid.x;

    float4 da = float4(diff_alb[idx]);
    float4 sa = float4(spec_alb[idx]);
    // Sky/background or delta-lobe (pure mirror/glass/emissive) bypasses denoising verbatim!
    if (da.a < 0.5f || sa.a > 0.5f) return;

    float3 dIrr = float3(diff_irrad[idx].rgb);
    float3 sIrr = float3(spec_irrad[idx].rgb);
    float3 em = float3(emit_buf[idx].rgb);
    float3 beauty = max(dIrr * da.rgb + sIrr * sa.rgb + em, float3(0.0f));
    out_buf[idx].beauty_alpha.xyz = beauty;
}
