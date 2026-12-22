//! `#[repr(C)]` Unified-Memory GPU data structures matching `shaders.metal` and `ray_query.slang` byte-for-byte.
//!
//! Uses 2-level BLAS/TLAS instancing with compact indexed vertices (`32 B/vert`) and per-instance
//! transform/material/mask records (`112 B/instance`), eliminating flat world-space triangle duplication.

use jolteon_cpu::env::BakedEnv;
use jolteon_cpu::sampler::parallel_for_chunks;
use jolteon_ir::{
    Camera, CameraProjection, DecalPreset, GrainKind, LightKind, Mat4, RenderConfig, Scene,
    TextureMapping, Vec2, Vec3, WearSubstrate, LOBE_ALPHA_BLEND, LOBE_ALPHA_MASK,
    LOBE_CAUSTIC_CASTER, LOBE_HAIR, LOBE_TRANSMISSION, PI,
};

/// TLAS hardware visibility masks (shared by Metal 3 and Vulkan 1.2).
pub const MASK_OPAQUE_SHADOW: u32 = 0x01;
pub const MASK_OPAQUE_NOSHADOW: u32 = 0x02;
pub const MASK_ALPHA_SHADOW: u32 = 0x04;
pub const MASK_ALPHA_NOSHADOW: u32 = 0x08;
pub const MASK_TRANS_SHADOW: u32 = 0x10;
pub const MASK_TRANS_NOSHADOW: u32 = 0x20;
/// Camera-invisible negative-fill flag cards / shadow blockers (skipped by primary camera rays,
/// visible to shadow rays and indirect bounces).
pub const MASK_FLAG_SHADOW: u32 = 0x40;
/// Opaque shadow-casting hair strands (`LOBE_HAIR`), isolated on bit 7 so internal Random-Walk SSS
/// and bevel/wear rays skip dense hair BLASes in hardware while `hair_exit_origin` skips body geometry.
pub const MASK_HAIR: u32 = 0x80;

/// Compact 32-byte local-space vertex (`pos_u.xyz` is consumed directly by Metal/Vulkan BLAS builders
/// with `vertexStride = 32`, `offset = 0`).
#[repr(C)]
#[derive(Clone, Copy, Debug, Default)]
pub struct GpuVertex {
    /// `xyz = local position`, `w = uv.x`.
    pub pos_u: [f32; 4],
    /// `x = oct_snorm16x2(normal)`, `y = uv.y.to_bits()`, `z = oct_snorm16x2(tangent.xyz)`,
    /// `w = bit0: tangent handedness (0=+1,1=-1) | bits1..7: linear A7 | bits8..31: sqrt-encoded RGB8`.
    pub attr: [u32; 4],
}
const _: () = assert!(std::mem::size_of::<GpuVertex>() == 32);

/// 112-byte per-instance GPU shading & transform record (indexed by `instance_id` on ray hit).
#[repr(C)]
#[derive(Clone, Copy, Debug, Default)]
pub struct GpuInstance {
    /// Object-to-world 3×4 transform rows (`[m00, m01, m02, tx]`, etc.).
    pub xform_r0: [f32; 4],
    pub xform_r1: [f32; 4],
    pub xform_r2: [f32; 4],
    /// Inverse-transpose 3×3 normal matrix rows; `.w` lanes carry `vert_offset`, `tri_offset`, `mat_override`.
    pub nrm_r0: [f32; 4],
    pub nrm_r1: [f32; 4],
    pub nrm_r2: [f32; 4],
    /// `x = packed_oid (oid | no_shadow<<30 | shadow_catcher<<31)`,
    /// `y = flags (bit0=has_normals, bit1=has_tangents, bit2=has_alpha_mask, bit3=has_transmissive)`,
    /// `z = blas_idx`, `w = hw_mask`.
    pub meta: [u32; 4],
}
const _: () = assert!(std::mem::size_of::<GpuInstance>() == 112);

/// Unique mesh slice descriptor for building one BLAS per referenced mesh.
#[derive(Clone, Copy, Debug)]
pub struct BlasMeshDesc {
    pub scene_mesh_idx: usize,
    pub vert_offset: usize,
    pub vert_count: usize,
    pub tri_offset: usize,
    pub tri_count: usize,
    pub opaque: bool,
    /// When `true`, this BLAS uses Metal 3 native hardware round curves (`MTLCurveBasisLinear`,
    /// 2 control points per segment, `pos_u.xyz` = position, `pos_u.w` = radius).
    pub is_curve: bool,
    pub curve_seg_count: usize,
}

/// Per-instance descriptor for building the hardware TLAS.
#[derive(Clone, Copy, Debug)]
pub struct TlasInstanceDesc {
    pub transform: Mat4,
    pub blas_index: u32,
    pub mask: u32,
    pub opaque: bool,
}

/// Per-mesh-slice copy/bake record consumed by `pack_unique_meshes_into`.
#[derive(Clone, Copy, Debug)]
pub struct MeshPackSlice {
    pub scene_mesh_idx: usize,
    /// `Some(oi)` when coalesced into a static world-space BLAS; `None` for local-space instanced BLAS.
    pub static_obj_idx: Option<usize>,
    pub vert_offset: usize,
    pub vert_count: usize,
    pub local_vert_base: u32,
    pub tri_offset: usize,
    pub tri_count: usize,
    pub mat_override: Option<u32>,
    pub oid_slot: u32,
    pub is_curve: bool,
    pub curve_seg_count: usize,
}

/// Precomputed layout plan for zero-copy BLAS/TLAS scene upload.
pub struct InstancedScenePlan {
    pub meshes: Vec<BlasMeshDesc>,
    pub pack_slices: Vec<MeshPackSlice>,
    pub tlas_instances: Vec<TlasInstanceDesc>,
    pub gpu_instances: Vec<GpuInstance>,
    /// Scene object index corresponding 1-to-1 with each TLAS/GPU instance when static coalescing is disabled.
    pub instance_obj_indices: Vec<Option<usize>>,
    pub total_verts: usize,
    pub total_tris: usize,
    pub has_transmissive: bool,
    pub has_alpha_mask: bool,
    pub has_curves: bool,
}

/// 336-byte per-material GPU payload (matches `GpuMaterial` in `shaders.metal`).
#[repr(C)]
#[derive(Clone, Copy, Debug)]
pub struct GpuMaterial {
    pub specular_color: [f32; 4],     // rgb, sss_anisotropy (-0.9..0.9)
    pub shader_range: [u32; 4], // first instruction, count, transmission depth bits, packed u16(fuzz_r) | (u16(diff_r)<<16)
    pub base_color_metal: [f32; 4],   // rgb, metalness
    pub spec_rough_ior_w: [f32; 4],   // roughness, ior, spec_weight, coat_weight
    pub trans_col_w: [f32; 4],        // trans_rgb, trans_weight
    pub fuzz_col_w: [f32; 4],         // fuzz_rgb, fuzz_weight
    pub emit_coat_fuzz_r: [f32; 4],   // emit_rgb * lum, coat_rough
    pub uv_xform: [f32; 4],           // offset.xy, scale.xy
    pub tex_ids_a: [i32; 4],          // base, mr, normal, occ (-1 = none)
    pub tex_ids_b: [f32; 4],          // emissive_id_bits, normal_scale, occ_strength, flags_bits
    pub alpha_uv_rot: [f32; 4],       // opacity, alpha_cutoff, uv_rotation, dispersion
    pub det0: [f32; 4],               // bevel_radius, grain_kind (0..3), grain_scale, bump_amplitude
    pub det1: [f32; 4],               // smudge_roughness, smudge_scale, edge_wear, wear_radius
    pub det2: [f32; 4],               // wear_color.rgb, wear_roughness
    pub det3: [f32; 4],               // wear_bias.xyz, wear_substrate (0=Auto,1=Metal,2=Dielectric)
    pub det4: [f32; 4],               // cavity_dirt, joint_grime, joint_radius, dust
    pub det5: [f32; 4],               // dust_color.rgb, scratches
    pub det6: [f32; 4],               // scratch_depth, specular_anisotropy, specular_rotation, coat_darkening
    pub det7: [f32; 4],               // collimated_axis.xyz, eyebox_cos
    pub det8: [f32; 4],               // laser_speckle, speckle_scale, triplanar_scale, diff_trans_w
    pub sss_params: [f32; 4],         // sss_radius.xyz (metres), sss_weight (0..1)
}
const _: () = assert!(std::mem::size_of::<GpuMaterial>() == 336);

/// 96-byte world-space OBB decal layer payload (matches `GpuDecal` in `shaders.metal`).
#[repr(C)]
#[derive(Clone, Copy, Debug, Default)]
pub struct GpuDecal {
    pub origin_sx: [f32; 4], // xyz = world OBB origin, w = size_x
    pub right_sy: [f32; 4],  // xyz = unit world right, w = size_y
    pub up_halfd: [f32; 4],  // xyz = unit world up, w = half_depth
    pub normal_op: [f32; 4], // xyz = unit world normal, w = opacity
    pub params0: [f32; 4],   // thickness, crinkle, peel, scuff
    pub params1: [f32; 4],   // roughness, preset (0=Silkscreen, 1=FoilSticker), texture_id, bind_oid (-1 = any)
}
const _: () = assert!(std::mem::size_of::<GpuDecal>() == 96);

/// 16-byte descriptor into the flat mipmapped RGBA8 texture heap.
/// `is_srgb` packs `(is_srgb_flag & 1) | (mip_count << 8)`.
#[repr(C)]
#[derive(Clone, Copy, Debug)]
pub struct GpuTexDesc {
    pub offset: u32,
    pub width: u32,
    pub height: u32,
    pub is_srgb: u32,
}
const _: () = assert!(std::mem::size_of::<GpuTexDesc>() == 16);

/// 128-byte GPU light payload (matches `GpuLight` in `shaders.metal`).
#[repr(C)]
#[derive(Clone, Copy, Debug)]
pub struct GpuLight {
    pub profile: [f32; 4],   // angular texture id, radiance scale, camera visibility, falloff smoothing
    pub pos_kind: [f32; 4],  // xyz = pos, w = kind (0=sun, 1=point, 2=spot, 3=area_rect, 4=area_disk, 5=mesh_emitter)
    pub dir_power: [f32; 4], // xyz = dir, w = power/radiance_scale
    pub up_sx: [f32; 4],     // xyz = up/right, w = size_x or radius
    pub color_sy: [f32; 4],  // rgb = color/rad, w = size_y or outer_angle or area
    pub extra: [f32; 4],     // sun/point/spot: [ang/blend, rad, prob, area]; area: [lu.xyz, prob]
    pub cdf_info: [f32; 4],  // x = pick_prob, y = cumulative_cdf, z = power_weight, w = 0
    pub shape: [f32; 4],     // x = feather (0..0.98), y = spread_rad, z = 0, w = 0
}
const _: () = assert!(std::mem::size_of::<GpuLight>() == 128);

/// 240-byte GPU environment + world-volume header (L2 SH9 + dimensions + rotation + spec mips + fog).
#[repr(C)]
#[derive(Clone, Copy, Debug)]
pub struct GpuEnvHeader {
    pub sh_l2: [[f32; 4]; 9], // 144 B
    pub dims: [u32; 4],       // width, height, total_weight_bits, rotation_rad_bits
    pub mip_info: [u32; 4],   // mip0_offset, mip0_w, mip0_h, num_mips
    pub _pad: [u32; 4],       // bg_blur_bits, bg_exposure_scale_bits, 0, 0
    pub vol_sigma: [f32; 4],  // rgb = scatter_albedo (0..1), w = extinction density sigma_t (m^-1)
    pub vol_params: [f32; 4], // x = anisotropy g, y = max_distance, z = height_falloff k, w = height_base z0
    pub vol_emit: [f32; 4],   // rgb = volumetric emission radiance/m, w = 0
}
const _: () = assert!(std::mem::size_of::<GpuEnvHeader>() == 240);

/// 240-byte per-frame uniform block (matches `GpuFrameParams` in `shaders.metal`).
#[repr(C)]
#[derive(Clone, Copy, Debug)]
pub struct GpuFrameParams {
    pub path_clamp: [f32; 4],       // direct, indirect, authored Cycles settings, adaptive_threshold
    pub lens: [f32; 4],             // radius, focus distance, blade count, blade rotation
    pub aperture_scale: [f32; 4],   // horizontal anamorphic scale, padding
    pub cam_pos_near: [f32; 4],
    pub cam_right_hw: [f32; 4],
    pub cam_up_hh: [f32; 4],
    pub cam_fwd_far: [f32; 4],
    pub shift_jit: [f32; 4],        // shift_x, shift_y, jit_px_x, jit_px_y
    pub dims_spp_bounces: [u32; 4], // width, height, spp, max_bounces
    pub flags_seed: [u32; 4],       // root_node/unused, num_lights, seed, frame_idx/row_offset
    pub opts: [u32; 4],             // flags(bit0=trans,bit1=alpha,bit2=area_lights,bit3=all_lights_det,bit4=low_noise_preview), transparent_bg, use_ortho, ortho_scale_bits
    pub prev_pos_taa: [f32; 4],     // prev_cam_pos.xyz, taa_alpha (0 = disabled)
    pub prev_fwd_still: [f32; 4],   // prev_cam_fwd.xyz, is_still (1.0 or 0.0)
    pub prev_right_hw: [f32; 4],    // prev_cam_right.xyz, prev_half_w
    pub prev_up_hh: [f32; 4],       // prev_cam_up.xyz, prev_half_h
}
const _: () = assert!(std::mem::size_of::<GpuFrameParams>() == 240);

/// 32-byte parameter block for `MetalSR` v6 & `MetalRR` v7 passes.
#[repr(C)]
#[derive(Clone, Copy, Debug)]
pub struct GpuNeuralParams {
    pub dims: [u32; 4],      // in_w, in_h, out_w, out_h
    pub jit_flags: [f32; 4], // jit_x, jit_y, reset_history (0/1), step_or_spp
}
const _: () = assert!(std::mem::size_of::<GpuNeuralParams>() == 32);

/// 32-byte post-FX tonemap + CAS parameter block (matches `GpuPostParams` in `shaders.metal`).
#[repr(C)]
#[derive(Clone, Copy, Debug)]
pub struct GpuPostParams {
    pub dims: [u32; 4],      // src_w, src_h, dst_w, dst_h
    pub tone_opts: [f32; 4], // exposure_scale, sharpen, transparent_bg (0/1), tonemap_mode
}
const _: () = assert!(std::mem::size_of::<GpuPostParams>() == 32);

/// 64-byte per-pixel output struct written by compute shaders -> unpacked to `RenderBuffers`.
#[repr(C)]
#[derive(Clone, Copy, Debug, Default)]
pub struct GpuPixelOut {
    pub beauty_alpha: [f32; 4], // rgb beauty, a alpha
    pub albedo_rough: [f32; 4], // rgb albedo, w roughness
    pub normal_depth: [f32; 4], // xyz normal, w depth
    pub meta: [f32; 4],         // x variance, y obj_id_bits, z bypass_bits, w shadow_hit_frac
}
const _: () = assert!(std::mem::size_of::<GpuPixelOut>() == 64);

pub struct PackedNonGeometryArrays {
    pub materials: Vec<GpuMaterial>,
    pub shader_ops: Vec<jolteon_ir::SvmOp>,
    pub tex_descs: Vec<GpuTexDesc>,
    pub tex_pixels: Vec<u8>,
    pub lights: Vec<GpuLight>,
    pub decals: Vec<GpuDecal>,
    pub num_decals: u32,
    pub env_header: GpuEnvHeader,
    pub env_pixels: Vec<[f32; 4]>,
    pub env_row_cdf: Vec<f32>,
    pub env_cond_cdf: Vec<f32>,
    pub has_transmissive: bool,
    pub has_alpha_mask: bool,
    pub has_area_lights: bool,
    pub has_any_trans: bool,
    pub has_blend_or_coll: bool,
    pub has_detail: bool,
    pub has_svm: bool,
    pub is_flat_env: bool,
    pub has_sss: bool,
    pub has_voxel_vol: bool,
    pub has_hair: bool,
    pub has_caustics: bool,
    pub has_light_link: bool,
    pub voxel_data: Vec<[f32; 4]>,
    pub obj_link_masks: Vec<[u32; 2]>,
}

/// Pack per-object `[light_link_bits, shadow_link_bits]` indexed by `obj.id`.
pub fn pack_obj_link_masks(scene: &Scene) -> Vec<[u32; 2]> {
    let max_id = scene.objects.iter().map(|o| o.id as usize).max().unwrap_or(0);
    let mut masks = vec![[1u32, 1u32]; (max_id + 1).max(1)];
    for o in &scene.objects {
        masks[o.id as usize] = [o.light_link_bits, o.shadow_link_bits];
    }
    masks
}

#[inline(always)]
fn oct_encode_snorm16x2(n: Vec3) -> u32 {
    let l1 = n.x.abs() + n.y.abs() + n.z.abs();
    let inv = if l1 > 1e-12 { 1.0 / l1 } else { 0.0 };
    let mut x = n.x * inv;
    let mut y = n.y * inv;
    if n.z < 0.0 {
        let ox = (1.0 - y.abs()).copysign(x);
        let oy = (1.0 - x.abs()).copysign(y);
        x = ox;
        y = oy;
    }
    let ix = (x.clamp(-1.0, 1.0) * 32767.0).round() as i16 as u16;
    let iy = (y.clamp(-1.0, 1.0) * 32767.0).round() as i16 as u16;
    (ix as u32) | ((iy as u32) << 16)
}

/// Build the 2-level BLAS/TLAS instancing plan from `Scene` without duplicating shared meshes,
/// coalescing groups of `>= 4` single-use static objects into unified world-space BLASes to
/// eliminate TLAS overlap and driver per-BLAS build overhead.
pub fn plan_instanced_scene(
    scene: &Scene,
    include_hulls: bool,
    lod_level: u8,
) -> InstancedScenePlan {
    plan_instanced_scene_opts(scene, include_hulls, lod_level, true)
}

/// Build the 2-level BLAS/TLAS instancing plan with optional static-object coalescing.
/// Pass `coalesce_static = false` when object transforms will be updated dynamically via TLAS rebuilds.
pub fn plan_instanced_scene_opts(
    scene: &Scene,
    include_hulls: bool,
    lod_level: u8,
    coalesce_static: bool,
) -> InstancedScenePlan {
    let mat_cap = scene.materials.len().saturating_sub(1) as u32;
    let mat_is_alpha: Vec<bool> = scene
        .materials
        .iter()
        .map(|m| {
            (m.pbr.flags & LOBE_ALPHA_MASK) != 0
                || ((m.pbr.flags & LOBE_ALPHA_BLEND) != 0 && m.pbr.opacity < 0.985)
        })
        .collect();
    let mat_is_trans: Vec<bool> = scene
        .materials
        .iter()
        .map(|m| (m.pbr.flags & LOBE_TRANSMISSION) != 0 && m.pbr.transmission_weight > 0.3)
        .collect();
    let mat_is_collimated: Vec<bool> = scene
        .materials
        .iter()
        .map(|m| m.detail.is_collimated())
        .collect();
    let mat_is_hair: Vec<bool> = scene
        .materials
        .iter()
        .map(|m| (m.pbr.flags & LOBE_HAIR) != 0)
        .collect();

    // 1. Collect visible objects and count per-mesh references to separate shared vs single-use meshes.
    let mut visible_objs: Vec<usize> = Vec::with_capacity(scene.objects.len());
    let mut mesh_ref_count: Vec<u32> = vec![0; scene.meshes.len()];
    for (oi, obj) in scene.objects.iter().enumerate() {
        if !obj.visible || (obj.is_collision_hull && !include_hulls) || obj.lod_level != lod_level {
            continue;
        }
        let Some(mesh) = scene.meshes.get(obj.mesh_idx) else {
            continue;
        };
        if mesh.indices.is_empty() || mesh.positions.is_empty() {
            continue;
        }
        visible_objs.push(oi);
        mesh_ref_count[obj.mesh_idx] += 1;
    }

    // Compute per-mesh intrinsic alpha/transmissive/collimated/pure-hair flags once.
    let mut mesh_flags_cache: Vec<Option<(bool, bool, bool, bool)>> = vec![None; scene.meshes.len()];
    let mut get_mesh_flags = |mesh_idx: usize| -> (bool, bool, bool, bool) {
        if let Some(f) = mesh_flags_cache[mesh_idx] {
            return f;
        }
        let mesh = &scene.meshes[mesh_idx];
        let mut m_alpha = false;
        let mut m_trans = false;
        let mut m_coll = false;
        let mut m_all_hair = true;
        if mesh.tri_materials.is_empty() {
            m_alpha = *mat_is_alpha.first().unwrap_or(&false);
            m_trans = *mat_is_trans.first().unwrap_or(&false);
            m_coll = *mat_is_collimated.first().unwrap_or(&false);
            m_all_hair = *mat_is_hair.first().unwrap_or(&false);
        } else {
            for &mi in &mesh.tri_materials {
                let idx = mi.min(mat_cap) as usize;
                if *mat_is_alpha.get(idx).unwrap_or(&false) {
                    m_alpha = true;
                }
                if *mat_is_trans.get(idx).unwrap_or(&false) {
                    m_trans = true;
                }
                if *mat_is_collimated.get(idx).unwrap_or(&false) {
                    m_coll = true;
                }
                if !*mat_is_hair.get(idx).unwrap_or(&false) {
                    m_all_hair = false;
                }
                if m_alpha && m_trans && m_coll && !m_all_hair {
                    break;
                }
            }
        }
        mesh_flags_cache[mesh_idx] = Some((m_alpha, m_trans, m_coll, m_all_hair));
        (m_alpha, m_trans, m_coll, m_all_hair)
    };

    // 2. Bucket single-use objects by `(mask, has_normals, has_tangents)` to coalesce `>= 4` into static BLASes.
    let can_pack_16 = mat_cap < 65_535 && visible_objs.len() * 2 < 65_535;
    let mut static_buckets: std::collections::BTreeMap<(u32, bool, bool), Vec<usize>> =
        std::collections::BTreeMap::new();
    let mut obj_info: Vec<(usize, bool, bool, u32, bool, bool)> = Vec::with_capacity(visible_objs.len());
    for &oi in &visible_objs {
        let obj = &scene.objects[oi];
        let mesh = &scene.meshes[obj.mesh_idx];
        let (m_alpha, m_trans, m_coll, m_hair) = get_mesh_flags(obj.mesh_idx);
        let (inst_alpha, inst_trans, inst_coll, inst_hair) = if let Some(ov) = obj.material_override {
            let idx = ov.min(mat_cap) as usize;
            (
                *mat_is_alpha.get(idx).unwrap_or(&false),
                *mat_is_trans.get(idx).unwrap_or(&false),
                *mat_is_collimated.get(idx).unwrap_or(&false),
                *mat_is_hair.get(idx).unwrap_or(&false),
            )
        } else {
            (m_alpha, m_trans, m_coll, m_hair)
        };
        let eff_shadow = obj.casts_shadow && !inst_coll;
        let mask = if !obj.visible_camera {
            MASK_FLAG_SHADOW
        } else if inst_hair && !inst_alpha && !inst_trans && eff_shadow {
            MASK_HAIR
        } else {
            match (inst_alpha, inst_trans, eff_shadow) {
                (true, _, true) => MASK_ALPHA_SHADOW,
                (true, _, false) => MASK_ALPHA_NOSHADOW,
                (false, true, true) => MASK_TRANS_SHADOW,
                (false, true, false) => MASK_TRANS_NOSHADOW,
                (false, false, true) => MASK_OPAQUE_SHADOW,
                (false, false, false) => MASK_OPAQUE_NOSHADOW,
            }
        };
        let has_normals = mesh.normals.len() == mesh.positions.len();
        let has_tangents = mesh.tangents.len() == mesh.positions.len();
        let is_hw_curve = cfg!(target_os = "macos")
            && inst_hair
            && !inst_alpha
            && !inst_trans
            && mesh.curves.as_ref().is_some_and(|g| {
                if g.num_strands() == 0 || g.points.len() < 2 {
                    return false;
                }
                match std::env::var("JOLTEON_HW_CURVES").ok().and_then(|v| v.parse::<u32>().ok()) {
                    Some(0) => false,
                    Some(_) => true,
                    // Auto threshold: enable native Metal 3 flat curves on dense grooms (>= 100k segments)
                    // where 4.6x lower VRAM & ~37% faster BVH upload match or beat triangle end-to-end time.
                    None => g.points.len().saturating_sub(g.num_strands()) >= 100_000,
                }
            });
        obj_info.push((oi, inst_alpha, inst_trans, mask, has_normals, has_tangents));
        // Coalesce small/medium single-use static objects (`<= 50k` tris each); leave mega-meshes
        // and native hardware curve grooms as individual BLASes.
        if coalesce_static && !is_hw_curve && can_pack_16 && mesh_ref_count[obj.mesh_idx] == 1 && mesh.indices.len() <= 50_000 {
            static_buckets.entry((mask, has_normals, has_tangents)).or_default().push(oi);
        }
    }

    let mut is_coalesced_obj = vec![false; scene.objects.len()];
    let mut coalesced_groups: Vec<((u32, bool, bool), Vec<usize>)> = Vec::new();
    for (key, objs) in static_buckets {
        if objs.len() >= 4 {
            for &oi in &objs {
                is_coalesced_obj[oi] = true;
            }
            coalesced_groups.push((key, objs));
        }
    }

    let mut meshes: Vec<BlasMeshDesc> = Vec::new();
    let mut pack_slices: Vec<MeshPackSlice> = Vec::new();
    let mut tlas_instances: Vec<TlasInstanceDesc> = Vec::with_capacity(visible_objs.len());
    let mut gpu_instances: Vec<GpuInstance> = Vec::with_capacity(visible_objs.len());
    let mut instance_obj_indices: Vec<Option<usize>> = Vec::with_capacity(visible_objs.len());
    let mut total_verts = 0usize;
    let mut total_tris = 0usize;
    let mut any_alpha = false;
    let mut any_trans = false;
    let mut any_curves = false;

    // 3. Emit normal 2-level instanced BLASes & TLAS instances for non-coalesced objects.
    let mut mesh_to_blas: Vec<Option<usize>> = vec![None; scene.meshes.len()];
    for &(oi, inst_alpha, inst_trans, mask, has_normals, has_tangents) in &obj_info {
        if is_coalesced_obj[oi] {
            continue;
        }
        let obj = &scene.objects[oi];
        let mesh = &scene.meshes[obj.mesh_idx];
        let (m_alpha, _, _, m_hair) = get_mesh_flags(obj.mesh_idx);
        let inst_hair = obj
            .material_override
            .map(|ov| *mat_is_hair.get(ov.min(mat_cap) as usize).unwrap_or(&false))
            .unwrap_or(m_hair);
        let is_hw_curve = cfg!(target_os = "macos")
            && inst_hair
            && !inst_alpha
            && !inst_trans
            && mesh.curves.as_ref().is_some_and(|g| {
                if g.num_strands() == 0 || g.points.len() < 2 {
                    return false;
                }
                match std::env::var("JOLTEON_HW_CURVES").ok().and_then(|v| v.parse::<u32>().ok()) {
                    Some(0) => false,
                    Some(_) => true,
                    // Auto threshold: enable native Metal 3 flat curves on dense grooms (>= 100k segments)
                    // where 4.6x lower VRAM & ~37% faster BVH upload match or beat triangle end-to-end time.
                    None => g.points.len().saturating_sub(g.num_strands()) >= 100_000,
                }
            });

        let blas_idx = if let Some(bi) = mesh_to_blas[obj.mesh_idx] {
            bi
        } else {
            let bi = meshes.len();
            mesh_to_blas[obj.mesh_idx] = Some(bi);
            let vo = total_verts;
            let to = total_tris;
            if is_hw_curve {
                let groom = mesh.curves.as_ref().unwrap();
                let mut seg_count = 0usize;
                for s in 0..groom.num_strands() {
                    let cnt = (groom.strand_starts[s + 1] - groom.strand_starts[s]) as usize;
                    if cnt >= 2 {
                        seg_count += cnt - 1;
                    }
                }
                let cp_count = groom.points.len();
                // Pack 1 u32 control-point index per curve segment inside the shared `tri_indices` buffer
                let tri_slots = (seg_count + 2) / 3;
                meshes.push(BlasMeshDesc {
                    scene_mesh_idx: obj.mesh_idx,
                    vert_offset: vo,
                    vert_count: cp_count,
                    tri_offset: to,
                    tri_count: tri_slots,
                    opaque: true,
                    is_curve: true,
                    curve_seg_count: seg_count,
                });
                pack_slices.push(MeshPackSlice {
                    scene_mesh_idx: obj.mesh_idx,
                    static_obj_idx: None,
                    vert_offset: vo,
                    vert_count: cp_count,
                    local_vert_base: 0,
                    tri_offset: to,
                    tri_count: tri_slots,
                    mat_override: None,
                    oid_slot: 0,
                    is_curve: true,
                    curve_seg_count: seg_count,
                });
                total_verts += cp_count;
                total_tris += tri_slots;
            } else {
                meshes.push(BlasMeshDesc {
                    scene_mesh_idx: obj.mesh_idx,
                    vert_offset: vo,
                    vert_count: mesh.positions.len(),
                    tri_offset: to,
                    tri_count: mesh.indices.len(),
                    opaque: !m_alpha,
                    is_curve: false,
                    curve_seg_count: 0,
                });
                pack_slices.push(MeshPackSlice {
                    scene_mesh_idx: obj.mesh_idx,
                    static_obj_idx: None,
                    vert_offset: vo,
                    vert_count: mesh.positions.len(),
                    local_vert_base: 0,
                    tri_offset: to,
                    tri_count: mesh.indices.len(),
                    mat_override: None,
                    oid_slot: 0,
                    is_curve: false,
                    curve_seg_count: 0,
                });
                total_verts += mesh.positions.len();
                total_tris += mesh.indices.len();
            }
            bi
        };
        let blas_is_curve = meshes[blas_idx].is_curve;
        if inst_alpha && !blas_is_curve {
            meshes[blas_idx].opaque = false;
        }
        any_alpha |= inst_alpha;
        any_trans |= inst_trans;
        any_curves |= blas_is_curve;

        let desc = meshes[blas_idx];
        let m = obj.transform.cols;
        let inv = obj.inv_transform.cols;
        let inst_flags = u32::from(has_normals)
            | (u32::from(has_tangents) << 1)
            | (u32::from(inst_alpha) << 2)
            | (u32::from(inst_trans) << 3)
            | (u32::from(blas_is_curve) << 5);
        let shadow_flag = if obj.casts_shadow { 0 } else { 1u32 << 30 };
        let packed_oid = obj.id | shadow_flag | if obj.is_shadow_catcher { 1u32 << 31 } else { 0 };
        let mat_ov = obj
            .material_override
            .map(|v| v.min(mat_cap))
            .unwrap_or_else(|| {
                if blas_is_curve {
                    mesh.tri_materials.first().copied().unwrap_or(0).min(mat_cap)
                } else {
                    u32::MAX
                }
            });

        tlas_instances.push(TlasInstanceDesc {
            transform: obj.transform,
            blas_index: blas_idx as u32,
            mask,
            opaque: !inst_alpha,
        });
        instance_obj_indices.push(Some(oi));
        gpu_instances.push(GpuInstance {
            xform_r0: [m[0][0], m[1][0], m[2][0], m[3][0]],
            xform_r1: [m[0][1], m[1][1], m[2][1], m[3][1]],
            xform_r2: [m[0][2], m[1][2], m[2][2], m[3][2]],
            nrm_r0: [inv[0][0], inv[0][1], inv[0][2], f32::from_bits(desc.vert_offset as u32)],
            nrm_r1: [inv[1][0], inv[1][1], inv[1][2], f32::from_bits(desc.tri_offset as u32)],
            nrm_r2: [inv[2][0], inv[2][1], inv[2][2], f32::from_bits(mat_ov)],
            meta: [packed_oid, inst_flags, blas_idx as u32, mask],
        });
    }

    // 4. Emit one coalesced static world-space BLAS per bucket (`>= 4` single-use objects).
    // Append per-sub-object `packed_oid` records after `tlas_instances.len()` in `gpu_instances`.
    let tlas_total_final = tlas_instances.len() + coalesced_groups.len();
    let mut extra_oid_records: Vec<GpuInstance> = Vec::new();
    for ((mask, has_normals, has_tangents), objs) in coalesced_groups {
        let inst_alpha = mask == MASK_ALPHA_SHADOW || mask == MASK_ALPHA_NOSHADOW;
        let inst_trans = mask == MASK_TRANS_SHADOW || mask == MASK_TRANS_NOSHADOW;
        any_alpha |= inst_alpha;
        any_trans |= inst_trans;

        let blas_idx = meshes.len();
        let batch_vo = total_verts;
        let batch_to = total_tris;
        let mut batch_vc = 0usize;
        let mut batch_tc = 0usize;
        for &oi in &objs {
            let obj = &scene.objects[oi];
            let mesh = &scene.meshes[obj.mesh_idx];
            let oid_slot = (tlas_total_final + extra_oid_records.len()) as u32;
            let shadow_flag = if obj.casts_shadow { 0 } else { 1u32 << 30 };
            let packed_oid = obj.id | shadow_flag | if obj.is_shadow_catcher { 1u32 << 31 } else { 0 };
            extra_oid_records.push(GpuInstance {
                meta: [packed_oid, 0, 0, mask],
                ..GpuInstance::default()
            });
            pack_slices.push(MeshPackSlice {
                scene_mesh_idx: obj.mesh_idx,
                static_obj_idx: Some(oi),
                vert_offset: batch_vo + batch_vc,
                vert_count: mesh.positions.len(),
                local_vert_base: batch_vc as u32,
                tri_offset: batch_to + batch_tc,
                tri_count: mesh.indices.len(),
                mat_override: obj.material_override.map(|v| v.min(mat_cap)),
                oid_slot,
                is_curve: false,
                curve_seg_count: 0,
            });
            batch_vc += mesh.positions.len();
            batch_tc += mesh.indices.len();
        }
        meshes.push(BlasMeshDesc {
            scene_mesh_idx: usize::MAX,
            vert_offset: batch_vo,
            vert_count: batch_vc,
            tri_offset: batch_to,
            tri_count: batch_tc,
            opaque: !inst_alpha,
            is_curve: false,
            curve_seg_count: 0,
        });
        total_verts += batch_vc;
        total_tris += batch_tc;

        // bit 4 (16u) signals merged static world-space BLAS: tri_mats packs (mat16 | oid_slot16<<16).
        let inst_flags = u32::from(has_normals)
            | (u32::from(has_tangents) << 1)
            | (u32::from(inst_alpha) << 2)
            | (u32::from(inst_trans) << 3)
            | (1u32 << 4);
        tlas_instances.push(TlasInstanceDesc {
            transform: Mat4::IDENTITY,
            blas_index: blas_idx as u32,
            mask,
            opaque: !inst_alpha,
        });
        instance_obj_indices.push(None);
        gpu_instances.push(GpuInstance {
            xform_r0: [1.0, 0.0, 0.0, 0.0],
            xform_r1: [0.0, 1.0, 0.0, 0.0],
            xform_r2: [0.0, 0.0, 1.0, 0.0],
            nrm_r0: [1.0, 0.0, 0.0, f32::from_bits(batch_vo as u32)],
            nrm_r1: [0.0, 1.0, 0.0, f32::from_bits(batch_to as u32)],
            nrm_r2: [0.0, 0.0, 1.0, f32::from_bits(u32::MAX)],
            meta: [0, inst_flags, blas_idx as u32, mask],
        });
    }
    debug_assert_eq!(tlas_instances.len(), tlas_total_final);
    gpu_instances.extend(extra_oid_records);

    InstancedScenePlan {
        meshes,
        pack_slices,
        tlas_instances,
        gpu_instances,
        instance_obj_indices,
        total_verts,
        total_tris,
        has_transmissive: any_trans,
        has_alpha_mask: any_alpha,
        has_curves: any_curves,
    }
}

/// Pack only `scene.lights` into GPU light descriptors for fast in-memory light updates.
pub fn pack_lights_only(scene: &Scene) -> (Vec<GpuLight>, bool) {
    let mut lights = Vec::with_capacity(scene.lights.len().max(1));
    let mut has_area_lights = false;
    let weights: Vec<f32> = scene
        .lights
        .iter()
        .map(|l| {
            let w = match l.kind {
                LightKind::Sun { .. } => l.color.luminance() * l.power * 20.0,
                _ => l.color.luminance() * l.power,
            };
            w.max(1e-4)
        })
        .collect();
    let (_, lg_map) = scene.resolve_light_groups(true);
    let total_w: f32 = weights.iter().sum::<f32>().max(1e-5);
    let mut cdf_acc = 0.0f32;
    let n_lights = scene.lights.len();
    for (li, l) in scene.lights.iter().enumerate() {
        let prob = (weights[li] / total_w).max(1e-6);
        cdf_acc += prob;
        let cdf = if li + 1 == n_lights { 1.0 } else { cdf_acc.min(1.0) };
        let lg_idx = lg_map.get(li).copied().unwrap_or(0) as u32;
        let cdf_info = [prob, cdf, weights[li], f32::from_bits(lg_idx)];
        let ll_bits = f32::from_bits(l.light_link_mask);
        let sl_bits = f32::from_bits(l.shadow_link_mask);
        let rad = l.radiance();
        let (id, scale) = l.angular_profile.map_or((-1.0, 0.0), |(id, scale)| (id as f32, scale));
        let profile = [id, scale, u8::from(l.visible_camera) as f32, l.falloff_smooth];
        let feather = l.feather.clamp(0.0, 0.98);
        match l.kind {
            LightKind::Sun { angular_diameter_rad } => lights.push(GpuLight {
                profile,
                pos_kind: [0.0, 0.0, 0.0, 0.0],
                dir_power: [l.dir.x, l.dir.y, l.dir.z, l.power],
                up_sx: [l.up.x, l.up.y, l.up.z, angular_diameter_rad],
                color_sy: [l.color.x * l.power, l.color.y * l.power, l.color.z * l.power, 0.0],
                extra: [angular_diameter_rad, 0.0, prob, 1.0],
                cdf_info,
                shape: [0.0, PI, ll_bits, sl_bits],
            }),
            LightKind::Point { radius } => lights.push(GpuLight {
                profile,
                pos_kind: [l.pos.x, l.pos.y, l.pos.z, 1.0],
                dir_power: [0.0, 0.0, -1.0, l.power],
                up_sx: [0.0, 0.0, 1.0, radius],
                color_sy: [rad.x, rad.y, rad.z, 0.0],
                extra: [0.0, radius, prob, 1.0],
                cdf_info,
                shape: [0.0, PI, ll_bits, sl_bits],
            }),
            LightKind::Spot { radius, outer_angle_rad, blend } => lights.push(GpuLight {
                profile,
                pos_kind: [l.pos.x, l.pos.y, l.pos.z, 2.0],
                dir_power: [l.dir.x, l.dir.y, l.dir.z, l.power],
                up_sx: [l.up.x, l.up.y, l.up.z, radius],
                color_sy: [rad.x, rad.y, rad.z, outer_angle_rad],
                extra: [blend, radius, prob, 1.0],
                cdf_info,
                shape: [0.0, PI, ll_bits, sl_bits],
            }),
            LightKind::AreaRect { size_x, size_y, spread_rad } => {
                has_area_lights = true;
                let (lr, lu, ln) = l.area_frame();
                lights.push(GpuLight {
                    profile,
                    pos_kind: [l.pos.x, l.pos.y, l.pos.z, if l.mesh_emitter { 5.0 } else { 3.0 }],
                    dir_power: [ln.x, ln.y, ln.z, l.power],
                    up_sx: [lr.x, lr.y, lr.z, size_x],
                    color_sy: [rad.x, rad.y, rad.z, size_y],
                    extra: [lu.x, lu.y, lu.z, prob],
                    cdf_info,
                    shape: [feather, spread_rad, ll_bits, sl_bits],
                });
            }
            LightKind::AreaDisk { radius, spread_rad } => {
                has_area_lights = true;
                let (lr, lu, ln) = l.area_frame();
                lights.push(GpuLight {
                    profile,
                    pos_kind: [l.pos.x, l.pos.y, l.pos.z, 4.0],
                    dir_power: [ln.x, ln.y, ln.z, l.power],
                    up_sx: [lr.x, lr.y, lr.z, radius],
                    color_sy: [rad.x, rad.y, rad.z, PI * radius * radius],
                    extra: [lu.x, lu.y, lu.z, prob],
                    cdf_info,
                    shape: [feather, spread_rad, ll_bits, sl_bits],
                });
            }
        }
    }
    if lights.is_empty() {
        lights.push(GpuLight {
            profile: [-1.0, 0.0, 0.0, 0.0],
            pos_kind: [0.0; 4],
            dir_power: [0.0; 4],
            up_sx: [0.0; 4],
            color_sy: [0.0; 4],
            extra: [0.0; 4],
            cdf_info: [0.0; 4],
            shape: [0.0; 4],
        });
    }
    (lights, has_area_lights)
}

/// Pack only the 240-byte environment + world-volume (`fog`) header for sub-millisecond
/// fog/atmosphere updates without re-uploading HDRI pixel or CDF buffers.
pub fn pack_env_header_only(scene: &Scene, env: &BakedEnv) -> GpuEnvHeader {
    let mut sh_l2 = [[0.0f32; 4]; 9];
    for i in 0..9 {
        sh_l2[i] = [env.sh_l2[i].x, env.sh_l2[i].y, env.sh_l2[i].z, 0.0];
    }
    let skip_env_nee = matches!(scene.env.preset, jolteon_ir::EnvPreset::Solid(_))
        || env.is_flat
        || env.pixels.iter().all(|p| p.luminance() <= 1e-5);
    let env_tw = if skip_env_nee { 0.0f32 } else { env.total_weight };
    let mip0_offset = env.pixels.len() as u32;
    let (mip0_w, mip0_h) = env.spec_mips.first().map_or((0, 0), |m| (m.0 as u32, m.1 as u32));
    let num_mips = env.spec_mips.len() as u32;
    let vol = scene.volume;
    let vol_col = vol.clamped_color();
    let use_alias = u32::from(env.alias_prob.len() == env.width * env.height && !env.alias_prob.is_empty());
    GpuEnvHeader {
        sh_l2,
        dims: [
            env.width as u32,
            env.height as u32,
            env_tw.to_bits(),
            env.rotation_rad.to_bits(),
        ],
        mip_info: [mip0_offset, mip0_w, mip0_h, num_mips],
        _pad: [env.bg_blur.to_bits(), env.bg_exposure_scale.to_bits(), u32::from(skip_env_nee), use_alias],
        vol_sigma: [vol_col.x, vol_col.y, vol_col.z, vol.density.max(0.0)],
        vol_params: [
            vol.clamped_anisotropy(),
            vol.effective_max_distance(),
            vol.height_falloff.max(0.0),
            vol.height_base,
        ],
        vol_emit: [vol.emission.x.max(0.0), vol.emission.y.max(0.0), vol.emission.z.max(0.0), 0.0],
    }
}

/// Pack only environment header/pixels/CDFs for fast in-memory environment switching.
pub fn pack_env_only(
    scene: &Scene,
    env: &BakedEnv,
) -> (GpuEnvHeader, Vec<[f32; 4]>, Vec<f32>, Vec<f32>) {
    let total_mip_px: usize = env.spec_mips.iter().map(|m| m.2.len()).sum();
    let mut env_pixels: Vec<[f32; 4]> = Vec::with_capacity(env.pixels.len() + total_mip_px);
    for c in &env.pixels {
        env_pixels.push([c.x, c.y, c.z, 0.0]);
    }
    for (_, _, mip_pix) in &env.spec_mips {
        for c in mip_pix {
            env_pixels.push([c.x, c.y, c.z, 0.0]);
        }
    }
    let env_header = pack_env_header_only(scene, env);
    let (row_cdf, cond_cdf) = if env_header._pad[3] != 0 {
        let idx_bits: Vec<f32> = env.alias_idx.iter().map(|&i| f32::from_bits(i)).collect();
        (env.alias_prob.clone(), idx_bits)
    } else {
        let rc = if env.row_cdf.is_empty() { vec![0.0] } else { env.row_cdf.clone() };
        let cc = if env.cond_cdf.is_empty() { vec![0.0] } else { env.cond_cdf.clone() };
        (rc, cc)
    };
    (env_header, env_pixels, row_cdf, cond_cdf)
}

#[inline]
fn pack_vertex_color_and_tsign(color: Option<[f32; 4]>, t_sign: u32) -> u32 {
    let s = t_sign & 1;
    let Some(c) = color else {
        return 0xFFFF_FFFE | s;
    };
    let r = (c[0].clamp(0.0, 1.0).sqrt() * 255.0 + 0.5) as u32;
    let g = (c[1].clamp(0.0, 1.0).sqrt() * 255.0 + 0.5) as u32;
    let b = (c[2].clamp(0.0, 1.0).sqrt() * 255.0 + 0.5) as u32;
    let a = (c[3].clamp(0.0, 1.0) * 127.0 + 0.5) as u32;
    s | ((a & 0x7F) << 1) | ((r & 0xFF) << 8) | ((g & 0xFF) << 16) | ((b & 0xFF) << 24)
}

/// A reflection reverses both triangle winding and tangent-frame handedness.
/// Test the affine linear part once per chunk in f64 to handle extreme scales.
fn reverses_orientation(m: Mat4) -> bool {
    let [a, b, c, _] = m.cols.map(|col| col.map(f64::from));
    let det = a[0] * (b[1] * c[2] - b[2] * c[1])
        + a[1] * (b[2] * c[0] - b[0] * c[2])
        + a[2] * (b[0] * c[1] - b[1] * c[0]);
    det < 0.0
}

/// Fill unique local-space (instanced) and baked world-space (coalesced static) `GpuVertex`,
/// `indices`, and `tri_mats` buffers in parallel across CPU cores.
pub fn pack_unique_meshes_into(
    scene: &Scene,
    plan: &InstancedScenePlan,
    verts_out: &mut [GpuVertex],
    indices_out: &mut [u32],
    tri_mats_out: &mut [u32],
) {
    assert!(verts_out.len() >= plan.total_verts);
    assert!(indices_out.len() >= plan.total_tris * 3);
    assert!(tri_mats_out.len() >= plan.total_tris);

    let mat_cap = scene.materials.len().saturating_sub(1) as u32;
    const VERT_CHUNK: usize = 8192;
    struct VertChunk {
        scene_mesh_idx: usize,
        static_obj_idx: Option<usize>,
        src_start: usize,
        count: usize,
        dst_offset: usize,
    }
    let mut v_chunks = Vec::new();
    for s_desc in &plan.pack_slices {
        if s_desc.is_curve {
            // Pack hair curve control points (`pos_u = [x, y, z, radius]`, `attr = [u_along, seed, oct(T), 0]`)
            // and 1 u32 segment start index per linear curve segment.
            let mesh = &scene.meshes[s_desc.scene_mesh_idx];
            let groom = mesh.curves.as_ref().expect("curve slice missing HairGroom");
            let v_dst = &mut verts_out[s_desc.vert_offset..s_desc.vert_offset + s_desc.vert_count];
            let i_dst = &mut indices_out[s_desc.tri_offset * 3..s_desc.tri_offset * 3 + s_desc.tri_count * 3];
            let mut seg_cursor = 0usize;
            for strand_idx in 0..groom.num_strands() {
                let i0 = groom.strand_starts[strand_idx] as usize;
                let i1 = groom.strand_starts[strand_idx + 1] as usize;
                let cnt = i1.saturating_sub(i0);
                if cnt < 2 {
                    continue;
                }
                let seed = groom.strand_seeds.get(strand_idx).copied().unwrap_or(0.5);
                let inv_seg = 1.0 / (cnt - 1) as f32;
                for k in 0..cnt {
                    let gi = i0 + k;
                    let p = groom.points[gi];
                    let r = groom.radii[gi].max(1e-5);
                    let d = if k == 0 {
                        groom.points[gi + 1] - p
                    } else if k + 1 == cnt {
                        p - groom.points[gi - 1]
                    } else {
                        groom.points[gi + 1] - groom.points[gi - 1]
                    };
                    let tan = d.try_normalize().unwrap_or(Vec3::new(0.0, 0.0, -1.0));
                    let u_along = k as f32 * inv_seg;
                    v_dst[gi] = GpuVertex {
                        pos_u: [p.x, p.y, p.z, r],
                        attr: [
                            u_along.to_bits(),
                            seed.to_bits(),
                            oct_encode_snorm16x2(tan),
                            0,
                        ],
                    };
                    if k + 1 < cnt {
                        i_dst[seg_cursor] = gi as u32;
                        seg_cursor += 1;
                    }
                }
            }
            for pad in seg_cursor..i_dst.len() {
                i_dst[pad] = 0;
            }
            continue;
        }
        let mut s = 0usize;
        while s < s_desc.vert_count {
            let c = (s_desc.vert_count - s).min(VERT_CHUNK);
            v_chunks.push(VertChunk {
                scene_mesh_idx: s_desc.scene_mesh_idx,
                static_obj_idx: s_desc.static_obj_idx,
                src_start: s,
                count: c,
                dst_offset: s_desc.vert_offset + s,
            });
            s += c;
        }
    }

    let vp = verts_out.as_mut_ptr() as usize;
    parallel_for_chunks(v_chunks.len(), |ci| {
        let ch = &v_chunks[ci];
        let mesh = &scene.meshes[ch.scene_mesh_idx];
        let has_n = mesh.normals.len() == mesh.positions.len();
        let has_uv = mesh.uvs.len() == mesh.positions.len();
        let has_t = mesh.tangents.len() == mesh.positions.len();
        let has_c = mesh.colors.len() == mesh.positions.len();
        // SAFETY: Chunks partition `[0..plan.total_verts)` disjointly.
        let dst = unsafe {
            std::slice::from_raw_parts_mut((vp as *mut GpuVertex).add(ch.dst_offset), ch.count)
        };
        if let Some(oi) = ch.static_obj_idx {
            let obj = &scene.objects[oi];
            let xform = obj.transform;
            let inv = obj.inv_transform;
            let mirrored = reverses_orientation(xform);
            for k in 0..ch.count {
                let vi = ch.src_start + k;
                let p = xform.transform_point(mesh.positions[vi]);
                let uv = if has_uv { mesh.uvs[vi] } else { Vec2::ZERO };
                let n_oct = if has_n {
                    oct_encode_snorm16x2(Mat4::transform_normal_with_inv(inv, mesh.normals[vi]))
                } else {
                    0
                };
                let (t_oct, t_sign) = if has_t {
                    let tv = mesh.tangents[vi];
                    let wt = xform.transform_vector(Vec3::new(tv[0], tv[1], tv[2])).normalize();
                    (oct_encode_snorm16x2(wt), u32::from((tv[3] < 0.0) ^ mirrored))
                } else {
                    (0, 0)
                };
                let w_packed = pack_vertex_color_and_tsign(if has_c { Some(mesh.colors[vi]) } else { None }, t_sign);
                dst[k] = GpuVertex {
                    pos_u: [p.x, p.y, p.z, uv.x],
                    attr: [n_oct, uv.y.to_bits(), t_oct, w_packed],
                };
            }
        } else {
            for k in 0..ch.count {
                let vi = ch.src_start + k;
                let p = mesh.positions[vi];
                let uv = if has_uv { mesh.uvs[vi] } else { Vec2::ZERO };
                let n_oct = if has_n { oct_encode_snorm16x2(mesh.normals[vi]) } else { 0 };
                let (t_oct, t_sign) = if has_t {
                    let tv = mesh.tangents[vi];
                    (
                        oct_encode_snorm16x2(Vec3::new(tv[0], tv[1], tv[2])),
                        u32::from(tv[3] < 0.0),
                    )
                } else {
                    (0, 0)
                };
                let w_packed = pack_vertex_color_and_tsign(if has_c { Some(mesh.colors[vi]) } else { None }, t_sign);
                dst[k] = GpuVertex {
                    pos_u: [p.x, p.y, p.z, uv.x],
                    attr: [n_oct, uv.y.to_bits(), t_oct, w_packed],
                };
            }
        }
    });

    // Copy indices and per-triangle materials in parallel across fixed-size triangle chunks
    // so large mega-meshes scale across all CPU cores too.
    const TRI_CHUNK: usize = 16_384;
    struct TriChunk {
        slice_idx: usize,
        src_start: usize,
        count: usize,
    }
    let mut t_chunks = Vec::with_capacity(plan.pack_slices.len());
    for (si, s_desc) in plan.pack_slices.iter().enumerate() {
        if s_desc.is_curve {
            continue;
        }
        let mut s = 0usize;
        while s < s_desc.tri_count {
            let c = (s_desc.tri_count - s).min(TRI_CHUNK);
            t_chunks.push(TriChunk { slice_idx: si, src_start: s, count: c });
            s += c;
        }
    }
    let ip = indices_out.as_mut_ptr() as usize;
    let mp = tri_mats_out.as_mut_ptr() as usize;
    parallel_for_chunks(t_chunks.len(), |ci| {
        let ch = &t_chunks[ci];
        let s_desc = &plan.pack_slices[ch.slice_idx];
        let mesh = &scene.meshes[s_desc.scene_mesh_idx];
        let max_v = s_desc.vert_count.saturating_sub(1) as u32;
        let v_base = s_desc.local_vert_base;
        let is_static = s_desc.static_obj_idx.is_some();
        let mirrored = s_desc.static_obj_idx
            .is_some_and(|oi| reverses_orientation(scene.objects[oi].transform));
        let oid_hi = s_desc.oid_slot << 16;
        let dst_tri_off = s_desc.tri_offset + ch.src_start;
        // SAFETY: Chunks partition `[0..plan.total_tris)` disjointly.
        let (idx_dst, mat_dst) = unsafe {
            (
                std::slice::from_raw_parts_mut(
                    (ip as *mut u32).add(dst_tri_off * 3),
                    ch.count * 3,
                ),
                std::slice::from_raw_parts_mut(
                    (mp as *mut u32).add(dst_tri_off),
                    ch.count,
                ),
            )
        };
        let tris = &mesh.indices[ch.src_start..ch.src_start + ch.count];
        for (k, &[a, b, c]) in tris.iter().enumerate() {
            // Match the inverse-transpose normals and preserve corner zero's tangent sign.
            let (b, c) = if mirrored { (c, b) } else { (b, c) };
            idx_dst[k * 3] = v_base + a.min(max_v);
            idx_dst[k * 3 + 1] = v_base + b.min(max_v);
            idx_dst[k * 3 + 2] = v_base + c.min(max_v);
            let ti = ch.src_start + k;
            let mat = s_desc
                .mat_override
                .unwrap_or_else(|| mesh.tri_materials.get(ti).copied().unwrap_or(0).min(mat_cap));
            mat_dst[k] = if is_static { (mat & 0xFFFF) | oid_hi } else { mat };
        }
    });
}

#[test]
fn static_pack_preserves_orientation() {
    use jolteon_ir::{Mesh, SceneObject};

    // Four unique meshes trigger static coalescing. Exercise an off-diagonal
    // reflection, both tangent signs, and a double reflection (positive det).
    let swap_xy = Mat4 {
        cols: [
            [0.0, 2.0, 0.0, 0.0],
            [3.0, 0.0, 0.0, 0.0],
            [0.0, 0.0, 4.0, 0.0],
            [7.0, 2.0, 1.0, 1.0],
        ],
    };
    let cases = [
        (Mat4::IDENTITY, 1.0, false),
        (swap_xy, 1.0, true),
        (Mat4::from_scale(Vec3::new(-2.0, 3.0, 4.0)), -1.0, true),
        (Mat4::from_scale(Vec3::new(-2.0, -3.0, 4.0)), -1.0, false),
    ];
    let mut scene = Scene::default();
    for (xform, sign, _) in cases {
        let mesh = scene.add_mesh(Mesh {
            positions: vec![Vec3::ZERO, Vec3::X, Vec3::Y + Vec3::Z],
            indices: vec![[0, 1, 2]],
            tangents: vec![[1.0, 0.0, 0.0, sign]; 3],
            ..Mesh::default()
        });
        let mut obj = SceneObject::new(mesh as u32 + 1, "triangle", mesh);
        obj.set_transform(xform);
        scene.objects.push(obj);
    }

    for bake in [true, false] {
        let plan = plan_instanced_scene_opts(&scene, false, 0, bake);
        assert_eq!(plan.meshes.len(), if bake { 1 } else { 4 });
        let mut verts = [GpuVertex::default(); 12];
        let mut indices = [0; 12];
        let mut mats = [0; 4];
        pack_unique_meshes_into(&scene, &plan, &mut verts, &mut indices, &mut mats);
        for (i, (_, sign, reflected)) in cases.into_iter().enumerate() {
            let flip = bake && reflected;
            let base = if bake { i as u32 * 3 } else { 0 };
            let corners = if flip { [0, 2, 1] } else { [0, 1, 2] };
            assert_eq!(indices[i * 3..i * 3 + 3], corners.map(|v| v + base));
            let tri = &verts[i * 3..i * 3 + 3];
            let [a, b, c] = corners.map(|v| {
                let [x, y, z, _] = tri[v as usize].pos_u;
                Vec3::new(x, y, z)
            });
            let normal = (b - a).cross(c - a).normalize();
            let tangent = (if flip { c - a } else { b - a }).normalize();
            for v in tri {
                assert_eq!(v.attr[0], oct_encode_snorm16x2(normal));
                assert_eq!(v.attr[2], oct_encode_snorm16x2(tangent));
                assert_eq!(v.attr[3] & 1, u32::from((sign < 0.0) ^ flip));
            }
            assert_eq!(mats[i] >> 16, if bake { i as u32 + 1 } else { 0 });
        }
    }
}

/// Precomputed flat RGBA8 texture heap layout for zero-copy GPU upload.
pub struct TextureHeapPlan {
    pub descs: Vec<GpuTexDesc>,
    pub total_bytes: usize,
}

/// Compute flat RGBA8 texture descriptors and total byte count without copying any pixels.
pub fn plan_texture_heap(scene: &Scene) -> TextureHeapPlan {
    let mut descs = Vec::with_capacity(scene.textures.len().max(1));
    let mut offset = 0usize;
    for tex in &scene.textures {
        let byte_len = if !tex.rgba8.is_empty() {
            tex.rgba8.len()
        } else {
            (tex.width as usize) * (tex.height as usize) * 4
        };
        descs.push(GpuTexDesc {
            offset: offset as u32,
            width: tex.width,
            height: tex.height,
            is_srgb: u32::from(tex.is_srgb),
        });
        offset += byte_len;
    }
    if descs.is_empty() {
        descs.push(GpuTexDesc { offset: 0, width: 1, height: 1, is_srgb: 0 });
    }
    TextureHeapPlan {
        descs,
        total_bytes: offset.max(4),
    }
}

/// Copy all scene textures directly into a pre-sized GPU buffer in parallel (zero intermediate `Vec<u8>`).
pub fn pack_textures_into(scene: &Scene, plan: &TextureHeapPlan, dst: &mut [u8]) {
    assert!(dst.len() >= plan.total_bytes);
    if scene.textures.is_empty() {
        dst[..4].copy_from_slice(&[255, 255, 255, 255]);
        return;
    }
    let dst_ptr = dst.as_mut_ptr() as usize;
    parallel_for_chunks(scene.textures.len(), |ti| {
        let tex = &scene.textures[ti];
        let off = plan.descs[ti].offset as usize;
        let byte_len = if !tex.rgba8.is_empty() {
            tex.rgba8.len()
        } else {
            (tex.width as usize) * (tex.height as usize) * 4
        };
        // SAFETY: Each texture owns a disjoint `[off .. off + byte_len)` slice in `dst`.
        let slice = unsafe { std::slice::from_raw_parts_mut((dst_ptr as *mut u8).add(off), byte_len) };
        if !tex.rgba8.is_empty() {
            slice.copy_from_slice(&tex.rgba8);
        } else if !tex.rgba32f.is_empty() {
            for (out, &v) in slice.iter_mut().zip(tex.rgba32f.iter()) {
                *out = (v.clamp(0.0, 1.0) * 255.0 + 0.5) as u8;
            }
        } else {
            slice.fill(255);
        }
    });
}

/// Pack materials, textures, power-CDF lights, and environment buffers.
pub fn pack_scene_non_geometry_only(
    scene: &Scene,
    env: &BakedEnv,
    plan_has_trans: bool,
    plan_has_alpha: bool,
) -> PackedNonGeometryArrays {
    let tex_plan = plan_texture_heap(scene);
    let mut tex_pixels = vec![0u8; tex_plan.total_bytes];
    pack_textures_into(scene, &tex_plan, &mut tex_pixels);
    let mut packed = pack_scene_metadata_only(scene, env, plan_has_trans, plan_has_alpha);
    packed.tex_descs = tex_plan.descs;
    packed.tex_pixels = tex_pixels;
    packed
}

/// Pack materials, power-CDF lights, and environment buffers without touching texture pixels
/// (pairs with zero-copy `plan_texture_heap` + `pack_textures_into`).
pub fn pack_scene_metadata_only(
    scene: &Scene,
    env: &BakedEnv,
    plan_has_trans: bool,
    plan_has_alpha: bool,
) -> PackedNonGeometryArrays {
    let tex_descs = Vec::new();
    let tex_pixels = Vec::new();

    // 2. Materials
    let mut has_transmissive = plan_has_trans;
    let mut has_alpha_mask = plan_has_alpha;
    let mut has_any_trans = plan_has_trans;
    let mut has_blend_or_coll = false;
    let mut has_detail = false;
    let mut has_svm = false;
    let mut has_sss = false;
    let mut has_hair = false;
    let mut has_caustics = false;
    let mut shader_ops = Vec::new();
    let mut materials = Vec::with_capacity(scene.materials.len().max(1));
    for mat in &scene.materials {
        let p = &mat.pbr;
        if (p.flags & LOBE_HAIR) != 0 {
            has_hair = true;
        }
        if (p.flags & LOBE_CAUSTIC_CASTER) != 0
            && p.transmission_weight > 0.3
            && p.specular_roughness <= 0.15
        {
            has_caustics = true;
        }
        if (p.flags & LOBE_TRANSMISSION) != 0 && p.transmission_weight > 0.3 {
            has_transmissive = true;
        }
        if p.transmission_weight > 1e-4 || p.diffuse_transmission_weight > 1e-4 {
            has_any_trans = true;
        }
        if (p.flags & LOBE_HAIR) == 0
            && p.sss_weight > 1e-4
            && (p.sss_radius[0].max(p.sss_radius[1]).max(p.sss_radius[2])) > 1e-6
        {
            has_sss = true;
        }
        if (p.flags & LOBE_ALPHA_MASK) != 0
            || ((p.flags & LOBE_ALPHA_BLEND) != 0 && p.opacity < 0.985)
        {
            has_alpha_mask = true;
        }
        if ((p.flags & LOBE_ALPHA_BLEND) != 0 && p.opacity < 0.985) || mat.detail.is_collimated() {
            has_blend_or_coll = true;
        }
        if !mat.svm.is_empty() {
            has_svm = true;
        }
        {
            let d = &mat.detail;
            if d.bevel_radius > 1e-6
                || d.grain_kind != GrainKind::None
                || d.smudge_roughness > 1e-4
                || d.edge_wear > 1e-4
                || d.cavity_dirt > 1e-4
                || d.joint_grime > 1e-4
                || d.dust > 1e-4
                || d.scratches > 1e-4
            {
                has_detail = true;
            }
        }
        let mt = &mat.textures;
        let tid = |o: Option<u32>| o.map(|v| v as i32).unwrap_or(-1);
        let offset = shader_ops.len() as u32;
        let count = mat.svm.len().min(jolteon_ir::shader::MAX_OPS);
        shader_ops.extend_from_slice(&mat.svm[..count]);
        let det = &mat.detail;
        let grain_kind = match det.grain_kind {
            GrainKind::None => 0.0,
            GrainKind::CastStipple => 1.0,
            GrainKind::BeadBlast => 2.0,
            GrainKind::FoilCrinkle => 3.0,
        };
        let wear_substrate = match det.wear_substrate {
            WearSubstrate::Auto => 0.0,
            WearSubstrate::Metal => 1.0,
            WearSubstrate::Dielectric => 2.0,
        };
        let triplanar_scale = match mt.mapping {
            TextureMapping::Uv => 0.0,
            TextureMapping::Triplanar { scale } => scale.max(1e-4),
        };
        let coll_ax = Vec3::from_array(det.collimated_axis);
        let coll_len = coll_ax.len();
        let coll_norm = if coll_len > 1e-4 { coll_ax * (1.0 / coll_len) } else { Vec3::ZERO };
        materials.push(GpuMaterial {
            specular_color: [
                p.specular_color[0],
                p.specular_color[1],
                p.specular_color[2],
                p.sss_anisotropy.clamp(-0.9, 0.9),
            ],
            shader_range: [
                offset,
                count as u32,
                p.transmission_depth.to_bits(),
                ((p.fuzz_roughness.clamp(0.0, 1.0) * 65535.0).round() as u32)
                    | (((p.base_diffuse_roughness.clamp(0.0, 1.0) * 65535.0).round() as u32) << 16),
            ],
            base_color_metal: [p.base_color[0], p.base_color[1], p.base_color[2], p.base_metalness],
            spec_rough_ior_w: [
                p.specular_roughness.clamp(0.01, 1.0),
                p.specular_ior,
                p.specular_weight,
                p.coat_weight,
            ],
            trans_col_w: [
                p.transmission_color[0],
                p.transmission_color[1],
                p.transmission_color[2],
                p.transmission_weight,
            ],
            fuzz_col_w: [p.fuzz_color[0], p.fuzz_color[1], p.fuzz_color[2], p.fuzz_weight],
            emit_coat_fuzz_r: [
                p.emission_color[0] * p.emission_luminance,
                p.emission_color[1] * p.emission_luminance,
                p.emission_color[2] * p.emission_luminance,
                p.coat_roughness.clamp(0.01, 1.0),
            ],
            uv_xform: [
                mt.uv_transform.offset[0],
                mt.uv_transform.offset[1],
                mt.uv_transform.scale[0],
                mt.uv_transform.scale[1],
            ],
            tex_ids_a: [
                tid(mt.base_color),
                tid(mt.metallic_roughness),
                tid(mt.normal),
                tid(mt.occlusion),
            ],
            tex_ids_b: [
                f32::from_bits(tid(mt.emissive) as u32),
                mt.normal_scale,
                mt.occlusion_strength,
                f32::from_bits(p.flags),
            ],
            alpha_uv_rot: [p.opacity, p.alpha_cutoff, mt.uv_transform.rotation, p.transmission_dispersion],
            det0: [det.bevel_radius, grain_kind, det.grain_scale, det.bump_amplitude],
            det1: [det.smudge_roughness, det.smudge_scale, det.edge_wear, det.wear_radius],
            det2: [det.wear_color[0], det.wear_color[1], det.wear_color[2], det.wear_roughness],
            det3: [det.wear_bias[0], det.wear_bias[1], det.wear_bias[2], wear_substrate],
            det4: [det.cavity_dirt, det.joint_grime, det.joint_radius, det.dust],
            det5: [det.dust_color[0], det.dust_color[1], det.dust_color[2], det.scratches],
            det6: [det.scratch_depth, p.specular_anisotropy, p.specular_rotation, p.coat_darkening],
            det7: [coll_norm.x, coll_norm.y, coll_norm.z, det.eyebox_cos],
            det8: [det.laser_speckle, det.speckle_scale, triplanar_scale, p.diffuse_transmission_weight.clamp(0.0, 1.0)],
            sss_params: [
                p.sss_radius[0].max(0.0),
                p.sss_radius[1].max(0.0),
                p.sss_radius[2].max(0.0),
                p.sss_weight.clamp(0.0, 1.0),
            ],
        });
    }
    if shader_ops.is_empty() {
        shader_ops.push(jolteon_ir::SvmOp::default());
    }

    // 3. Lights with power-weighted CDF (suns weighted 20x, matching CPU LightSampler)
    let mut lights = Vec::with_capacity(scene.lights.len().max(1));
    let mut has_area_lights = false;
    let weights: Vec<f32> = scene
        .lights
        .iter()
        .map(|l| {
            let w = match l.kind {
                LightKind::Sun { .. } => l.color.luminance() * l.power * 20.0,
                _ => l.color.luminance() * l.power,
            };
            w.max(1e-4)
        })
        .collect();
    let (_, lg_map) = scene.resolve_light_groups(true);
    let total_w: f32 = weights.iter().sum::<f32>().max(1e-5);
    let mut cdf_acc = 0.0f32;
    let n_lights = scene.lights.len();
    for (li, l) in scene.lights.iter().enumerate() {
        let prob = (weights[li] / total_w).max(1e-6);
        cdf_acc += prob;
        let cdf = if li + 1 == n_lights { 1.0 } else { cdf_acc.min(1.0) };
        let lg_idx = lg_map.get(li).copied().unwrap_or(0) as u32;
        let cdf_info = [prob, cdf, weights[li], f32::from_bits(lg_idx)];
        let ll_bits = f32::from_bits(l.light_link_mask);
        let sl_bits = f32::from_bits(l.shadow_link_mask);
        let rad = l.radiance();
        let (id, scale) = l.angular_profile.map_or((-1.0, 0.0), |(id, scale)| (id as f32, scale));
        let profile = [id, scale, u8::from(l.visible_camera) as f32, l.falloff_smooth];
        let feather = l.feather.clamp(0.0, 0.98);
        match l.kind {
            LightKind::Sun { angular_diameter_rad } => lights.push(GpuLight {
                profile,
                pos_kind: [0.0, 0.0, 0.0, 0.0],
                dir_power: [l.dir.x, l.dir.y, l.dir.z, l.power],
                up_sx: [l.up.x, l.up.y, l.up.z, angular_diameter_rad],
                color_sy: [l.color.x * l.power, l.color.y * l.power, l.color.z * l.power, 0.0],
                extra: [angular_diameter_rad, 0.0, prob, 1.0],
                cdf_info,
                shape: [0.0, PI, ll_bits, sl_bits],
            }),
            LightKind::Point { radius } => lights.push(GpuLight {
                profile,
                pos_kind: [l.pos.x, l.pos.y, l.pos.z, 1.0],
                dir_power: [0.0, 0.0, -1.0, l.power],
                up_sx: [0.0, 0.0, 1.0, radius],
                color_sy: [rad.x, rad.y, rad.z, 0.0],
                extra: [0.0, radius, prob, 1.0],
                cdf_info,
                shape: [0.0, PI, ll_bits, sl_bits],
            }),
            LightKind::Spot { radius, outer_angle_rad, blend } => lights.push(GpuLight {
                profile,
                pos_kind: [l.pos.x, l.pos.y, l.pos.z, 2.0],
                dir_power: [l.dir.x, l.dir.y, l.dir.z, l.power],
                up_sx: [l.up.x, l.up.y, l.up.z, radius],
                color_sy: [rad.x, rad.y, rad.z, outer_angle_rad],
                extra: [blend, radius, prob, 1.0],
                cdf_info,
                shape: [0.0, PI, ll_bits, sl_bits],
            }),
            LightKind::AreaRect { size_x, size_y, spread_rad } => {
                has_area_lights = true;
                let (lr, lu, ln) = l.area_frame();
                lights.push(GpuLight {
                    profile,
                    pos_kind: [l.pos.x, l.pos.y, l.pos.z, if l.mesh_emitter { 5.0 } else { 3.0 }],
                    dir_power: [ln.x, ln.y, ln.z, l.power],
                    up_sx: [lr.x, lr.y, lr.z, size_x],
                    color_sy: [rad.x, rad.y, rad.z, size_y],
                    extra: [lu.x, lu.y, lu.z, prob],
                    cdf_info,
                    shape: [feather, spread_rad, ll_bits, sl_bits],
                });
            }
            LightKind::AreaDisk { radius, spread_rad } => {
                has_area_lights = true;
                let (lr, lu, ln) = l.area_frame();
                lights.push(GpuLight {
                    profile,
                    pos_kind: [l.pos.x, l.pos.y, l.pos.z, 4.0],
                    dir_power: [ln.x, ln.y, ln.z, l.power],
                    up_sx: [lr.x, lr.y, lr.z, radius],
                    color_sy: [rad.x, rad.y, rad.z, PI * radius * radius],
                    extra: [lu.x, lu.y, lu.z, prob],
                    cdf_info,
                    shape: [feather, spread_rad, ll_bits, sl_bits],
                });
            }
        }
    }

    // 4. Environment (base HDR + contiguous 5-mip prefiltered specular pyramid; disable redundant 2D CDF NEE for constant/black skies)
    let mut sh_l2 = [[0.0f32; 4]; 9];
    for i in 0..9 {
        sh_l2[i] = [env.sh_l2[i].x, env.sh_l2[i].y, env.sh_l2[i].z, 0.0];
    }
    let skip_env_nee = matches!(scene.env.preset, jolteon_ir::EnvPreset::Solid(_))
        || env.pixels.iter().all(|p| p.luminance() <= 1e-5);
    let env_tw = if skip_env_nee { 0.0f32 } else { env.total_weight };
    let mip0_offset = env.pixels.len() as u32;
    let (mip0_w, mip0_h) = env.spec_mips.first().map_or((0, 0), |m| (m.0 as u32, m.1 as u32));
    let num_mips = env.spec_mips.len() as u32;
    let total_mip_px: usize = env.spec_mips.iter().map(|m| m.2.len()).sum();
    let mut env_pixels: Vec<[f32; 4]> = Vec::with_capacity(env.pixels.len() + total_mip_px);
    for c in &env.pixels {
        env_pixels.push([c.x, c.y, c.z, 0.0]);
    }
    for (_, _, mip_pix) in &env.spec_mips {
        for c in mip_pix {
            env_pixels.push([c.x, c.y, c.z, 0.0]);
        }
    }
    let vol = scene.volume;
    let vol_col = vol.clamped_color();
    let env_header = GpuEnvHeader {
        sh_l2,
        dims: [
            env.width as u32,
            env.height as u32,
            env_tw.to_bits(),
            env.rotation_rad.to_bits(),
        ],
        mip_info: [mip0_offset, mip0_w, mip0_h, num_mips],
        _pad: [env.bg_blur.to_bits(), env.bg_exposure_scale.to_bits(), 0, 0],
        vol_sigma: [vol_col.x, vol_col.y, vol_col.z, vol.density.max(0.0)],
        vol_params: [
            vol.clamped_anisotropy(),
            vol.effective_max_distance(),
            vol.height_falloff.max(0.0),
            vol.height_base,
        ],
        vol_emit: [vol.emission.x.max(0.0), vol.emission.y.max(0.0), vol.emission.z.max(0.0), 0.0],
    };

    // 3b. World-space OBB Decals
    let mut decals: Vec<GpuDecal> = Vec::with_capacity(scene.decals.len().max(1));
    for layer in &scene.decals {
        let Some(anchor) = scene.decal_anchors.get(layer.anchor_idx) else {
            continue;
        };
        if (layer.texture_id as usize) >= scene.textures.len() {
            continue;
        }
        let mut origin = anchor.origin;
        let mut right = anchor.right;
        let mut up = anchor.up;
        let mut normal = anchor.normal;
        let mut sx = anchor.size.x.max(1e-5);
        let mut sy = anchor.size.y.max(1e-5);
        let mut sz = anchor.size.z;
        let bind_oid: i32 = if let Some(boi) = anchor.bind_obj_idx {
            let Some(obj) = scene.objects.get(boi) else {
                continue;
            };
            if anchor.bind_world_from_local.cols != obj.transform.cols {
                let m = obj.transform * anchor.bind_world_from_local.inverse();
                origin = m.transform_point(anchor.origin);
                let rw = m.transform_vector(anchor.right);
                let uw = m.transform_vector(anchor.up);
                let nw = m.transform_vector(anchor.normal);
                let rl = rw.len().max(1e-6);
                let ul = uw.len().max(1e-6);
                let nl = nw.len().max(1e-6);
                right = rw * (1.0 / rl);
                up = uw * (1.0 / ul);
                normal = nw * (1.0 / nl);
                sx *= rl;
                sy *= ul;
                sz *= nl;
            }
            obj.id as i32
        } else if let Some(ref tpart) = anchor.target_part {
            match scene.objects.iter().find(|o| o.name == *tpart) {
                Some(o) => o.id as i32,
                None => continue,
            }
        } else {
            -1
        };
        let min_half = if anchor.bind_obj_idx.is_some() { 0.0032 } else { 1e-4 };
        let half_d = (sz * 0.5).max(min_half);
        let preset_f = match layer.preset {
            DecalPreset::Silkscreen => 0.0,
            DecalPreset::FoilSticker => 1.0,
        };
        decals.push(GpuDecal {
            origin_sx: [origin.x, origin.y, origin.z, sx],
            right_sy: [right.x, right.y, right.z, sy],
            up_halfd: [up.x, up.y, up.z, half_d],
            normal_op: [normal.x, normal.y, normal.z, layer.opacity],
            params0: [layer.thickness_m, layer.crinkle, layer.peel, layer.scuff],
            params1: [layer.roughness, preset_f, layer.texture_id as f32, bind_oid as f32],
        });
    }
    let num_decals = decals.len() as u32;
    if decals.is_empty() {
        decals.push(GpuDecal::default());
    }

    let (env_row_cdf, env_cond_cdf) = if env_header._pad[3] != 0 {
        let idx_bits: Vec<f32> = env.alias_idx.iter().map(|&i| f32::from_bits(i)).collect();
        (env.alias_prob.clone(), idx_bits)
    } else {
        (env.row_cdf.clone(), env.cond_cdf.clone())
    };
    let (has_voxel_vol, voxel_data) = pack_voxel_volume(scene.voxel_volume.as_deref());
    let has_light_link = scene.has_light_linking();
    let obj_link_masks = pack_obj_link_masks(scene);
    let is_flat_env = env_header._pad[2] != 0;
    PackedNonGeometryArrays {
        materials,
        shader_ops,
        tex_descs,
        tex_pixels,
        lights,
        decals,
        num_decals,
        env_header,
        env_pixels,
        env_row_cdf,
        env_cond_cdf,
        has_transmissive,
        has_alpha_mask,
        has_area_lights,
        has_any_trans,
        has_blend_or_coll,
        has_detail,
        has_svm,
        is_flat_env,
        has_sss,
        has_voxel_vol,
        has_hair,
        has_caustics,
        has_light_link,
        voxel_data,
        obj_link_masks,
    }
}

/// Pack an optional `VoxelVolume` into one contiguous `float4` GPU buffer:
/// - `[0]`: `bmin.xyz, density_scale`
/// - `[1]`: `bmax.xyz, global_majorant`
/// - `[2]`: `albedo.xyz, anisotropy`
/// - `[3]`: `bits(nx), bits(ny), bits(nz), emission_scale`
/// - `[4]`: `bits(mx), bits(my), bits(mz), temperature_scale`
/// - `[5]`: `ambient_k, bits(flags), bits(maj_offset), bits(vox_offset)`
/// - `[maj_offset .. vox_offset)`: `macro_majorants` packed 4 floats per `float4`
/// - `[vox_offset .. end)`: dense `[density, temp, flame, 0.0]` per voxel (`x + nx*(y + ny*z)`).
pub fn pack_voxel_volume(vol: Option<&jolteon_ir::VoxelVolume>) -> (bool, Vec<[f32; 4]>) {
    let Some(v) = vol.filter(|vv| vv.is_active()) else {
        return (false, vec![[0.0; 4]; 6]);
    };
    let [nx, ny, nz] = v.dims;
    let [mx, my, mz] = v.macro_dims;
    let maj_len = v.macro_majorants.len();
    let maj_vec4s = maj_len.div_ceil(4);
    let maj_offset = 6u32;
    let vox_offset = maj_offset + maj_vec4s as u32;
    let n_vox = v.density.len();
    let has_temp = !v.temperature.is_empty();
    let has_flame = !v.flame.is_empty();
    let flags = u32::from(has_temp) | (u32::from(has_flame) << 1);

    let mut out = Vec::with_capacity(vox_offset as usize + n_vox);
    out.push([v.bounds_min.x, v.bounds_min.y, v.bounds_min.z, v.density_scale]);
    out.push([v.bounds_max.x, v.bounds_max.y, v.bounds_max.z, v.global_majorant]);
    out.push([v.albedo.x, v.albedo.y, v.albedo.z, v.anisotropy]);
    out.push([
        f32::from_bits(nx),
        f32::from_bits(ny),
        f32::from_bits(nz),
        v.emission_scale,
    ]);
    out.push([
        f32::from_bits(mx),
        f32::from_bits(my),
        f32::from_bits(mz),
        v.temperature_scale,
    ]);
    out.push([
        v.ambient_k,
        f32::from_bits(flags),
        f32::from_bits(maj_offset),
        f32::from_bits(vox_offset),
    ]);

    for chunk in v.macro_majorants.chunks(4) {
        let mut slot = [0.0f32; 4];
        for (i, &m) in chunk.iter().enumerate() {
            slot[i] = m;
        }
        out.push(slot);
    }
    for i in 0..n_vox {
        let d = v.density[i];
        let t = if has_temp { v.temperature[i] } else { 0.0 };
        let f = if has_flame { v.flame[i] } else { 0.0 };
        out.push([d, t, f, 0.0]);
    }
    (true, out)
}

#[allow(clippy::too_many_arguments)]
pub fn build_frame_params(
    cam: &Camera,
    cfg: &RenderConfig,
    root_node: u32,
    num_lights: u32,
    has_transmissive: bool,
    has_alpha_mask: bool,
    has_area_lights: bool,
    frame_idx: u32,
    jit_px: (f32, f32),
    prev_cam: Option<&Camera>,
    taa_alpha: f32,
    is_still: bool,
) -> GpuFrameParams {
    let aspect = cfg.width as f32 / cfg.height.max(1) as f32;
    let (r, u, f) = cam.basis();
    let half_h = (cam.fov_y_deg * 0.5 * PI / 180.0).tan();
    let half_w = half_h * aspect;
    let (use_ortho, ortho_scale) = match cam.projection {
        CameraProjection::Perspective => (0u32, 1.0f32),
        CameraProjection::Orthographic { ortho_scale } => (1u32, ortho_scale),
    };
    let (p_pos, p_r, p_u, p_f, p_hw, p_hh) = if let Some(pc) = prev_cam {
        let (pr, pu, pf) = pc.basis();
        let phh = (pc.fov_y_deg * 0.5 * PI / 180.0).tan();
        let phw = phh * aspect;
        (pc.pos, pr, pu, pf, phw, phh)
    } else {
        (cam.pos, r, u, f, half_w, half_h)
    };
    let adaptive_thr = if cfg.spp >= 16 && cfg.adaptive_threshold > 0.0 {
        cfg.adaptive_threshold
    } else {
        0.0
    };
    let sh_spp = if cfg.shadow_samples > 0 {
        cfg.shadow_samples.clamp(1, 16)
    } else if cfg.engine == jolteon_ir::RenderEngineKind::Fast {
        2
    } else {
        1
    };
    GpuFrameParams {
        path_clamp: [0.0, cfg.indirect_clamp, 0.0, adaptive_thr],
        lens: [cam.aperture_radius(), cam.focus_distance, cam.aperture_blades as f32, cam.aperture_rotation],
        aperture_scale: [1.0 / cam.aperture_ratio.max(0.01), sh_spp as f32, 0.0, 0.0],
        cam_pos_near: [cam.pos.x, cam.pos.y, cam.pos.z, cam.z_near],
        cam_right_hw: [r.x, r.y, r.z, half_w],
        cam_up_hh: [u.x, u.y, u.z, half_h],
        cam_fwd_far: [f.x, f.y, f.z, cam.z_far],
        shift_jit: [cam.shift_x, cam.shift_y, jit_px.0, jit_px.1],
        dims_spp_bounces: [cfg.width, cfg.height, cfg.spp.max(1), cfg.max_bounces],
        flags_seed: [root_node, num_lights, cfg.seed, frame_idx],
        opts: [
            u32::from(has_transmissive)
                | (u32::from(has_alpha_mask) << 1)
                | (u32::from(has_area_lights) << 2)
                | (u32::from(cfg.all_light_shadows) << 3)
                | (u32::from(cfg.low_noise_preview) << 4),
            u32::from(cfg.transparent_bg),
            use_ortho,
            ortho_scale.to_bits(),
        ],
        prev_pos_taa: [p_pos.x, p_pos.y, p_pos.z, taa_alpha],
        prev_fwd_still: [p_f.x, p_f.y, p_f.z, if is_still { 1.0 } else { 0.0 }],
        prev_right_hw: [p_r.x, p_r.y, p_r.z, p_hw],
        prev_up_hh: [p_u.x, p_u.y, p_u.z, p_hh],
    }
}
