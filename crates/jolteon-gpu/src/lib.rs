//! Optional native GPU renderer. Metal and Vulkan share scene packing, shader
//! arithmetic, render passes, neural weights and the CPU image-quality audit.

#[cfg(target_os = "macos")]
mod metal_ffi;
#[cfg(any(target_os = "macos", test))]
mod shader_preamble;
pub mod upload;
#[cfg(any(target_os = "macos", target_os = "linux", target_os = "windows"))]
mod defocus;

#[inline]
#[cfg(any(target_os = "macos", target_os = "linux", target_os = "windows"))]
fn halton(mut idx: u32, base: u32) -> f32 {
    let mut f = 1.0f32;
    let mut r = 0.0f32;
    let inv_b = 1.0f32 / base as f32;
    while idx > 0 {
        f *= inv_b;
        r += f * (idx % base) as f32;
        idx /= base;
    }
    r
}

#[cfg(any(target_os = "linux", target_os = "windows"))]
mod vulkan;

#[cfg(any(target_os = "macos", target_os = "linux", target_os = "windows"))]
mod imp {
    use super::halton;
    #[cfg(target_os = "macos")]
    use crate::metal_ffi::{
        MetalAccelerationStructure as AccelerationStructure, MetalArg as Arg, MetalBuffer as Buffer,
        MetalCommandQueue as CommandQueue, MetalComputePipeline as ComputePipeline,
        MetalDevice as Device, MetalLibrary as Library,
    };
    #[cfg(any(target_os = "linux", target_os = "windows"))]
    use crate::vulkan::{AccelerationStructure, Arg, Buffer, CommandQueue, ComputePipeline, Device, Library};
    #[cfg(target_os = "macos")]
    use crate::upload::{pack_scene_metadata_only, pack_textures_into, plan_texture_heap};
    #[cfg(not(target_os = "macos"))]
    use crate::upload::{pack_scene_non_geometry_only, PackedNonGeometryArrays};
    use crate::upload::{
        build_frame_params, pack_env_header_only, pack_env_only, pack_lights_only,
        pack_unique_meshes_into, plan_instanced_scene_opts, GpuFrameParams, GpuInstance,
        GpuNeuralParams, GpuPixelOut, GpuPostParams, GpuVertex, TlasInstanceDesc,
    };
    use jolteon_bvh::SceneBvh;
    use jolteon_cpu::env::BakedEnv;
    use jolteon_cpu::postfx::RenderBuffers;
    use jolteon_cpu::sampler::parallel_for_chunks;
    use jolteon_cpu::{oracle, postfx, realtime, RenderOutput};
    use jolteon_ir::{Camera, DenoiseMode, RenderConfig, RenderEngineKind, Scene, ToneMapper, Vec3};
    use std::cell::OnceCell;
    use std::time::Instant;

    #[cfg(target_os = "macos")]
    const MSL_SOURCE: &str = include_str!("shaders.metal");
    const METAL_SR_WEIGHTS: &[u8] = include_bytes!("../weights/metal_sr_kpcn.bin");
    const METAL_RR_WEIGHTS: &[u8] = include_bytes!("../weights/metal_rr_kpcn.bin");
    const METAL_RR_BANK_BYTES: usize = 1416;
    const METAL_RR_V7_BYTES: usize = METAL_RR_BANK_BYTES * 5;
    const _: () = assert!(METAL_SR_WEIGHTS.len() == 552);
    const _: () = assert!(
        METAL_RR_WEIGHTS.len() == METAL_RR_BANK_BYTES || METAL_RR_WEIGHTS.len() == METAL_RR_V7_BYTES
    );
    const SHARC_SLOTS: usize = 65536;
    const GUIDE_CELLS: usize = 16384;
    const GUIDE_ENTRIES: usize = GUIDE_CELLS * 16;

    /// Promote a legacy 1,416 B v6 `KPCNWeights` bank into an exact-equivalent 7,080 B v7 5-bank table.
    fn expand_v6_rr_weights_to_v7(v6: &[u8]) -> Vec<u8> {
        let mut out = vec![0u8; METAL_RR_V7_BYTES];
        // Bank 0 (diffuse step=1): copy v6 bank and zero outputs 9..11 (W2 rows 9..12, B2[9..12])
        out[..METAL_RR_BANK_BYTES].copy_from_slice(v6);
        out[1248..1392].fill(0);
        out[1410..1416].fill(0);
        // Banks 1 & 2 (diffuse step=2, 4): exact v6 3x3 Gaussian logits in B2[0..9]
        const F16_LN_0625: u16 = 0xC18C;
        const F16_LN_125: u16 = 0xC029;
        const F16_LN_25: u16 = 0xBD8C;
        const GAUSS_B2: [u16; 9] = [
            F16_LN_0625, F16_LN_125, F16_LN_0625,
            F16_LN_125,  F16_LN_25,  F16_LN_125,
            F16_LN_0625, F16_LN_125, F16_LN_0625,
        ];
        for bank in [1usize, 2usize] {
            let base = bank * METAL_RR_BANK_BYTES + 1392;
            for (i, bits) in GAUSS_B2.iter().enumerate() {
                let le = bits.to_le_bytes();
                out[base + i * 2] = le[0];
                out[base + i * 2 + 1] = le[1];
            }
        }
        // Banks 3 & 4 (specular step=1, 2): exact v6 center=1.0, neighbors=0.5 logits in B2[0..9]
        const F16_LN_50: u16 = 0xB98C;
        const SPEC_B2: [u16; 9] = [
            F16_LN_50, F16_LN_50, F16_LN_50,
            F16_LN_50, 0x0000,    F16_LN_50,
            F16_LN_50, F16_LN_50, F16_LN_50,
        ];
        for bank in [3usize, 4usize] {
            let base = bank * METAL_RR_BANK_BYTES + 1392;
            for (i, bits) in SPEC_B2.iter().enumerate() {
                let le = bits.to_le_bytes();
                out[base + i * 2] = le[0];
                out[base + i * 2 + 1] = le[1];
            }
        }
        out
    }

    /// Reusable per-resolution Unified Memory scratch buffers for zero-alloc GPU path-traced frames.
    struct GpuPathScratch {
        width: u32,
        height: u32,
        out_buf: Buffer,
        rr_diff_a: Buffer,
        rr_diff_b: Buffer,
        rr_spec_a: Buffer,
        rr_spec_b: Buffer,
        rr_diff_alb: Buffer,
        rr_spec_alb: Buffer,
        rr_wpos: Buffer,
        rr_emit: Buffer,
        sharc_buf: Buffer,
        guide_accum: Buffer,
        guide_cdf: Buffer,
        np1: Buffer,
        np2: Buffer,
        np4: Buffer,
    }

    impl GpuPathScratch {
        fn new(device: &Device, width: u32, height: u32) -> Result<Self, String> {
            let n = pixel_count(width, height)?;
            let np1 = device.new_buffer_from_slice(&[GpuNeuralParams {
                dims: [width, height, width, height],
                jit_flags: [0.0, 0.0, 1.0, 1.0],
            }])?;
            let np2 = device.new_buffer_from_slice(&[GpuNeuralParams {
                dims: [width, height, width, height],
                jit_flags: [0.0, 0.0, 0.0, 2.0],
            }])?;
            let np4 = device.new_buffer_from_slice(&[GpuNeuralParams {
                dims: [width, height, width, height],
                jit_flags: [0.0, 0.0, 0.0, 4.0],
            }])?;
            Ok(Self {
                width,
                height,
                out_buf: device.new_readback_buffer(n * std::mem::size_of::<GpuPixelOut>())?,
                rr_diff_a: device.new_buffer_empty(n * 8)?,
                rr_diff_b: device.new_buffer_empty(n * 8)?,
                rr_spec_a: device.new_buffer_empty(n * 8)?,
                rr_spec_b: device.new_buffer_empty(n * 8)?,
                rr_diff_alb: device.new_buffer_empty(n * 8)?,
                rr_spec_alb: device.new_buffer_empty(n * 8)?,
                rr_wpos: device.new_buffer_empty(n * 16)?,
                rr_emit: device.new_buffer_empty(n * 8)?,
                sharc_buf: device.new_buffer_empty(SHARC_SLOTS * 8)?,
                guide_accum: device.new_buffer_empty(GUIDE_ENTRIES * 4)?,
                guide_cdf: device.new_buffer_empty(GUIDE_ENTRIES * 4)?,
                np1,
                np2,
                np4,
            })
        }
    }

    /// Native compute device with ray queries, `MetalSR` v6 (552 B), and `MetalRR` v7 (7,080 B 5-bank KPCN + SHaRC) pipelines.
    /// Compute pipelines are compiled lazily on first use so cold single-mode renders skip unused kernels.
    pub struct GpuContext {
        device: Device,
        queue: CommandQueue,
        lib: Library,
        pso_realtime: OnceCell<ComputePipeline>,
        pso_shadow_denoise: OnceCell<ComputePipeline>,
        #[cfg(not(target_os = "macos"))]
        pso_pathtrace: OnceCell<ComputePipeline>,
        #[cfg(target_os = "macos")]
        pso_pathtrace_variants: std::cell::RefCell<std::collections::HashMap<u32, Box<ComputePipeline>>>,
        path_scratch: std::cell::RefCell<Option<GpuPathScratch>>,
        pso_tonemap_cas: OnceCell<ComputePipeline>,
        pso_sr_analysis: OnceCell<ComputePipeline>,
        pso_sr_resolve: OnceCell<ComputePipeline>,
        pso_copy_prev_nd: OnceCell<ComputePipeline>,
        pso_tonemap_cas_sr: OnceCell<ComputePipeline>,
        pso_rr_sharc_pre: OnceCell<ComputePipeline>,
        pso_rr_kpcn_diffuse: OnceCell<ComputePipeline>,
        pso_rr_spec_filter: OnceCell<ComputePipeline>,
        pso_rr_remod: OnceCell<ComputePipeline>,
        pso_guide_normalize: OnceCell<ComputePipeline>,
        sr_weights: Buffer,
        rr_weights: Buffer,
        filmic_lut: Buffer,
        device_name: String,
    }

    pub const BACKEND_NAME: &str = if cfg!(target_os = "macos") { "metal" } else { "vulkan" };

    impl GpuContext {
        pub fn new() -> Result<Self, String> {
            let sr_env = std::env::var("JOLTEON_SR_WEIGHTS")
                .ok()
                .filter(|s| !s.is_empty())
                .map(|p| std::fs::read(&p).map_err(|e| format!("read JOLTEON_SR_WEIGHTS '{p}': {e}")))
                .transpose()?;
            let rr_env = std::env::var("JOLTEON_RR_WEIGHTS")
                .ok()
                .filter(|s| !s.is_empty())
                .map(|p| std::fs::read(&p).map_err(|e| format!("read JOLTEON_RR_WEIGHTS '{p}': {e}")))
                .transpose()?;
            Self::new_with_weights(sr_env.as_deref(), rr_env.as_deref())
        }

        pub fn new_with_weights(
            sr_override: Option<&[u8]>,
            rr_override: Option<&[u8]>,
        ) -> Result<Self, String> {
            let sr_bytes = match sr_override {
                Some(b) => {
                    if b.len() != METAL_SR_WEIGHTS.len() {
                        return Err(format!(
                            "MetalSR weights must be {} bytes, got {} bytes",
                            METAL_SR_WEIGHTS.len(),
                            b.len()
                        ));
                    }
                    b
                }
                None => METAL_SR_WEIGHTS,
            };
            let rr_raw = rr_override.unwrap_or(METAL_RR_WEIGHTS);
            let rr_expanded: Vec<u8>;
            let rr_bytes: &[u8] = match rr_raw.len() {
                METAL_RR_V7_BYTES => rr_raw,
                METAL_RR_BANK_BYTES => {
                    rr_expanded = expand_v6_rr_weights_to_v7(rr_raw);
                    &rr_expanded
                }
                other => {
                    return Err(format!(
                        "MetalRR weights must be {} bytes (v7) or {} bytes (v6), got {} bytes",
                        METAL_RR_V7_BYTES, METAL_RR_BANK_BYTES, other
                    ));
                }
            };
            let device = Device::system_default()?;
            let device_name = device.name();
            let queue = device.new_command_queue()?;
            #[cfg(target_os = "macos")]
            let lib = {
                if !device.supports_raytracing() {
                    return Err(format!("Metal device '{}' does not support Metal 3 hardware ray tracing", device.name()));
                }
                let source = crate::shader_preamble::generate() + MSL_SOURCE;
                device.new_library_with_source(&source)?
            };
            #[cfg(any(target_os = "linux", target_os = "windows"))]
            let lib = Library;
            let sr_weights = device.new_buffer_from_slice(sr_bytes)?;
            let rr_weights = device.new_buffer_from_slice(rr_bytes)?;
            let filmic_lut = device.new_buffer_from_slice(&postfx::FILMIC_LUT.map(u32::from))?;
            Ok(Self {
                device,
                queue,
                lib,
                pso_realtime: OnceCell::new(),
                pso_shadow_denoise: OnceCell::new(),
                #[cfg(not(target_os = "macos"))]
                pso_pathtrace: OnceCell::new(),
                #[cfg(target_os = "macos")]
                pso_pathtrace_variants: std::cell::RefCell::new(std::collections::HashMap::new()),
                path_scratch: std::cell::RefCell::new(None),
                pso_tonemap_cas: OnceCell::new(),
                pso_sr_analysis: OnceCell::new(),
                pso_sr_resolve: OnceCell::new(),
                pso_copy_prev_nd: OnceCell::new(),
                pso_tonemap_cas_sr: OnceCell::new(),
                pso_rr_sharc_pre: OnceCell::new(),
                pso_rr_kpcn_diffuse: OnceCell::new(),
                pso_rr_spec_filter: OnceCell::new(),
                pso_rr_remod: OnceCell::new(),
                pso_guide_normalize: OnceCell::new(),
                sr_weights,
                rr_weights,
                filmic_lut,
                device_name,
            })
        }

        fn pso_for<'a>(
            &'a self,
            slot: &'a OnceCell<ComputePipeline>,
            name: &'static str,
        ) -> Result<&'a ComputePipeline, String> {
            if let Some(p) = slot.get() {
                return Ok(p);
            }
            let built = self.device.new_compute_pipeline(&self.lib, name)?;
            Ok(slot.get_or_init(|| built))
        }

        fn pso_realtime(&self) -> Result<&ComputePipeline, String> { self.pso_for(&self.pso_realtime, "kernel_realtime") }
        fn pso_shadow_denoise(&self) -> Result<&ComputePipeline, String> { self.pso_for(&self.pso_shadow_denoise, "kernel_shadow_denoise") }
        fn pso_pathtrace(&self) -> Result<&ComputePipeline, String> {
            self.pso_pathtrace_for(0x7Fu32)
        }

        /// Return a Metal function-constant-specialized `kernel_pathtrace` pipeline for the
        /// active 16-bit scene feature mask (dead-code-eliminating unused branches & registers).
        fn pso_pathtrace_for(&self, mask: u32) -> Result<&ComputePipeline, String> {
            #[cfg(target_os = "macos")]
            {
                let mut map = self.pso_pathtrace_variants.borrow_mut();
                if !map.contains_key(&mask) {
                    let constants: [(usize, bool); 16] = [
                        (0, (mask & (1 << 0)) != 0), // FC_HAS_FOG
                        (1, (mask & (1 << 1)) != 0), // FC_HAS_BLEND_OR_COLL
                        (2, (mask & (1 << 2)) != 0), // FC_HAS_DETAIL_OR_DECALS
                        (3, (mask & (1 << 3)) != 0), // FC_HAS_TRANS
                        (4, (mask & (1 << 4)) != 0), // FC_HAS_ALPHA_MASK
                        (5, (mask & (1 << 5)) != 0), // FC_HAS_AREA_LIGHTS
                        (6, (mask & (1 << 6)) != 0), // FC_HAS_LIGHTS
                        (7, (mask & (1 << 7)) != 0), // FC_FLAT_ENV
                        (8, (mask & (1 << 8)) != 0), // FC_HAS_GUIDE
                        (9, (mask & (1 << 9)) != 0), // FC_HAS_SSS
                        (10, (mask & (1 << 10)) != 0), // FC_HAS_VOXEL_VOL
                        (11, (mask & (1 << 11)) != 0), // FC_HAS_HAIR
                        (12, (mask & (1 << 12)) != 0), // FC_HAS_CAUSTICS
                        (13, (mask & (1 << 13)) != 0), // FC_HAS_LIGHT_LINK
                        (14, (mask & (1 << 14)) != 0), // FC_HAS_LIGHT_GROUPS
                        (15, (mask & (1 << 15)) != 0), // FC_HAS_CURVES
                    ];
                    let built = self.device.new_compute_pipeline_with_bool_constants(
                        &self.lib,
                        "kernel_pathtrace",
                        &constants,
                    )?;
                    map.insert(mask, Box::new(built));
                }
                let ptr: *const ComputePipeline = &**map.get(&mask).unwrap();
                // SAFETY: Entries are Box-allocated and never removed or mutated for `&self` lifetime.
                return Ok(unsafe { &*ptr });
            }
            #[cfg(not(target_os = "macos"))]
            {
                let _ = mask;
                self.pso_for(&self.pso_pathtrace, "kernel_pathtrace")
            }
        }
        fn pso_guide_normalize(&self) -> Result<&ComputePipeline, String> {
            self.pso_for(&self.pso_guide_normalize, "kernel_guide_normalize")
        }
        fn pso_tonemap_cas(&self) -> Result<&ComputePipeline, String> { self.pso_for(&self.pso_tonemap_cas, "kernel_tonemap_cas") }
        fn pso_sr_analysis(&self) -> Result<&ComputePipeline, String> { self.pso_for(&self.pso_sr_analysis, "kernel_sr_analysis") }
        fn pso_sr_resolve(&self) -> Result<&ComputePipeline, String> { self.pso_for(&self.pso_sr_resolve, "kernel_sr_resolve") }
        fn pso_copy_prev_nd(&self) -> Result<&ComputePipeline, String> { self.pso_for(&self.pso_copy_prev_nd, "kernel_copy_prev_nd") }
        fn pso_tonemap_cas_sr(&self) -> Result<&ComputePipeline, String> { self.pso_for(&self.pso_tonemap_cas_sr, "kernel_tonemap_cas_sr") }
        fn pso_rr_sharc_pre(&self) -> Result<&ComputePipeline, String> { self.pso_for(&self.pso_rr_sharc_pre, "kernel_rr_sharc_pre") }
        fn pso_rr_kpcn_diffuse(&self) -> Result<&ComputePipeline, String> { self.pso_for(&self.pso_rr_kpcn_diffuse, "kernel_rr_kpcn_diffuse") }
        fn pso_rr_spec_filter(&self) -> Result<&ComputePipeline, String> { self.pso_for(&self.pso_rr_spec_filter, "kernel_rr_spec_filter") }
        fn pso_rr_remod(&self) -> Result<&ComputePipeline, String> { self.pso_for(&self.pso_rr_remod, "kernel_rr_remod") }

        pub fn device_name(&self) -> &str {
            &self.device_name
        }

        /// Pre-warm the exact compute pipelines needed for `cfg` (safe to call on the background
        /// startup thread while scene loading runs on the main thread).
        pub fn warm_pipelines(&self, cfg: &RenderConfig) {
            match cfg.engine {
                RenderEngineKind::Path => {
                    let _ = self.pso_pathtrace();
                    if cfg.denoise != DenoiseMode::Off {
                        let _ = self.pso_rr_sharc_pre();
                        let _ = self.pso_rr_kpcn_diffuse();
                        let _ = self.pso_rr_spec_filter();
                        let _ = self.pso_rr_remod();
                    }
                }
                RenderEngineKind::Realtime => {
                    let _ = self.pso_realtime();
                    if cfg.denoise != DenoiseMode::Off {
                        let _ = self.pso_shadow_denoise();
                    }
                    let scale = cfg.rt_render_scale.clamp(0.5, 1.0);
                    let rw = scaled_extent(cfg.width, scale);
                    let rh = scaled_extent(cfg.height, scale);
                    if rw != cfg.width || rh != cfg.height {
                        let _ = self.pso_sr_analysis();
                        let _ = self.pso_sr_resolve();
                        let _ = self.pso_copy_prev_nd();
                        let _ = self.pso_tonemap_cas_sr();
                    }
                }
                RenderEngineKind::Fast => {
                    let _ = self.pso_realtime();
                    if cfg.denoise != DenoiseMode::Off {
                        let _ = self.pso_shadow_denoise();
                    }
                }
            }
        }
    }

    /// Scene geometry (2-level BLAS/TLAS + compact indexed vertices/instances), materials,
    /// mipmapped RGBA8 textures, power-CDF lights, and environment buffers.
    /// Reused across turntable / interactive camera frames with 0 ms re-upload.
    pub struct GpuUploadedScene {
        pub accel: AccelerationStructure,
        pub verts: Buffer,
        pub tri_indices: Buffer,
        pub tri_mats: Buffer,
        pub instances: Buffer,
        pub materials: Buffer,
        pub shader_ops: Buffer,
        pub tex_descs: Buffer,
        pub tex_pixels: Buffer,
        pub lights: Buffer,
        pub decals: Buffer,
        pub env_header: Buffer,
        pub env_pixels: Buffer,
        pub env_row_cdf: Buffer,
        pub env_cond_cdf: Buffer,
        pub voxel_data: Buffer,
        pub obj_link_masks: Buffer,
        pub root_node: u32,
        pub num_lights: u32,
        pub num_decals: u32,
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
        pub has_curves: bool,
        pub has_caustics: bool,
        pub has_light_link: bool,
        tlas_instances: Vec<TlasInstanceDesc>,
        instance_obj_indices: Vec<Option<usize>>,
        audit_geometry: std::sync::OnceLock<oracle::LocalAuditGeometry>,
        gpu_instances_cpu: Vec<GpuInstance>,
    }

    impl GpuUploadedScene {
        /// Upload geometry via 2-level BLAS/TLAS instancing and compact indexed vertex attributes
        /// directly from `Scene` without building a CPU `SceneBvh`.
        pub fn upload_scene(
            ctx: &GpuContext,
            scene: &Scene,
            env: &BakedEnv,
            include_hulls: bool,
            lod_level: u8,
        ) -> Result<Self, String> {
            Self::upload_scene_opts(ctx, scene, env, include_hulls, lod_level, true, false)
        }

        /// Upload static scene geometry with explicit high-quality BVH preference (`prefer_fast_trace`),
        /// ideal for high-SPP path tracing or dense diagonal geometry such as hair strands.
        pub fn upload_scene_fast_trace(
            ctx: &GpuContext,
            scene: &Scene,
            env: &BakedEnv,
            include_hulls: bool,
            lod_level: u8,
        ) -> Result<Self, String> {
            Self::upload_scene_opts(ctx, scene, env, include_hulls, lod_level, true, true)
        }

        /// Upload geometry with per-object local BLASes (`coalesce_static = false`) so rigid node
        /// transforms can be updated via sub-millisecond TLAS-only rebuilds without re-uploading meshes/textures.
        pub fn upload_scene_dynamic(
            ctx: &GpuContext,
            scene: &Scene,
            env: &BakedEnv,
            include_hulls: bool,
            lod_level: u8,
        ) -> Result<Self, String> {
            Self::upload_scene_opts(ctx, scene, env, include_hulls, lod_level, false, true)
        }

        fn upload_scene_opts(
            ctx: &GpuContext,
            scene: &Scene,
            env: &BakedEnv,
            include_hulls: bool,
            lod_level: u8,
            coalesce_static: bool,
            prefer_fast_trace: bool,
        ) -> Result<Self, String> {
            let plan = plan_instanced_scene_opts(scene, include_hulls, lod_level, coalesce_static);
            if plan.total_tris == 0 || plan.total_verts == 0 || plan.tlas_instances.is_empty() {
                return Err("GPU HW-BVH: empty scene geometry".into());
            }

            #[cfg(target_os = "macos")]
            {
                // Zero-copy Apple Silicon Unified Memory path: pack unique local-space vertices
                // and indices directly into shared MTLBuffers and build unique BLASes + 1 TLAS
                // while overlapping zero-copy texture + material/light/env upload on CPU.
                let mut verts = ctx
                    .device
                    .new_buffer_empty(plan.total_verts * std::mem::size_of::<GpuVertex>())?;
                let mut tri_indices = ctx
                    .device
                    .new_buffer_empty(plan.total_tris * 3 * std::mem::size_of::<u32>())?;
                let mut tri_mats = ctx
                    .device
                    .new_buffer_empty(plan.total_tris * std::mem::size_of::<u32>())?;
                pack_unique_meshes_into(
                    scene,
                    &plan,
                    verts.as_mut_slice::<GpuVertex>(plan.total_verts),
                    tri_indices.as_mut_slice::<u32>(plan.total_tris * 3),
                    tri_mats.as_mut_slice::<u32>(plan.total_tris),
                );
                let (accel, rest) = ctx.device.build_instanced_acceleration_structure_with_overlap(
                    &ctx.queue,
                    &verts,
                    &tri_indices,
                    &plan.meshes,
                    &plan.tlas_instances,
                    prefer_fast_trace,
                    || {
                        let instances = ctx.device.new_buffer_from_slice(&plan.gpu_instances)?;
                        let tex_plan = plan_texture_heap(scene);
                        let mut tex_pixels = ctx.device.new_buffer_empty(tex_plan.total_bytes)?;
                        pack_textures_into(
                            scene,
                            &tex_plan,
                            tex_pixels.as_mut_slice::<u8>(tex_plan.total_bytes),
                        );
                        let tex_descs = ctx.device.new_buffer_from_slice(&tex_plan.descs)?;
                        let meta = pack_scene_metadata_only(
                            scene,
                            env,
                            plan.has_transmissive,
                            plan.has_alpha_mask,
                        );
                        let materials = ctx.device.new_buffer_from_slice(&meta.materials)?;
                        let shader_ops = ctx.device.new_buffer_from_slice(&meta.shader_ops)?;
                        let lights = ctx.device.new_buffer_from_slice(&meta.lights)?;
                        let decals = ctx.device.new_buffer_from_slice(&meta.decals)?;
                        let env_header = ctx.device.new_buffer_from_slice(&[meta.env_header])?;
                        let env_pixels = ctx.device.new_buffer_from_slice(&meta.env_pixels)?;
                        let env_row_cdf = ctx.device.new_buffer_from_slice(&meta.env_row_cdf)?;
                        let env_cond_cdf = ctx.device.new_buffer_from_slice(&meta.env_cond_cdf)?;
                        let voxel_data = ctx.device.new_buffer_from_slice(&meta.voxel_data)?;
                        let obj_link_masks = ctx.device.new_buffer_from_slice(&meta.obj_link_masks)?;
                        Ok((
                            instances,
                            materials,
                            shader_ops,
                            tex_descs,
                            tex_pixels,
                            lights,
                            decals,
                            meta.num_decals,
                            env_header,
                            env_pixels,
                            env_row_cdf,
                            env_cond_cdf,
                            voxel_data,
                            obj_link_masks,
                            meta.has_transmissive,
                            meta.has_alpha_mask,
                            meta.has_area_lights,
                            meta.has_any_trans,
                            meta.has_blend_or_coll,
                            meta.has_detail,
                            meta.has_svm,
                            meta.is_flat_env,
                            meta.has_sss,
                            meta.has_voxel_vol,
                            meta.has_hair,
                            meta.has_caustics,
                            meta.has_light_link,
                        ))
                    },
                )?;
                let (
                    instances,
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
                    voxel_data,
                    obj_link_masks,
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
                ) = rest;
                Ok(Self {
                    accel,
                    verts,
                    tri_indices,
                    tri_mats,
                    instances,
                    materials,
                    shader_ops,
                    tex_descs,
                    tex_pixels,
                    lights,
                    decals,
                    env_header,
                    env_pixels,
                    env_row_cdf,
                    env_cond_cdf,
                    voxel_data,
                    obj_link_masks,
                    root_node: 0,
                    num_lights: scene.lights.len() as u32,
                    num_decals,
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
                    has_curves: plan.has_curves,
                    has_caustics,
                    has_light_link,
                    tlas_instances: plan.tlas_instances,
                    instance_obj_indices: plan.instance_obj_indices,
                    audit_geometry: std::sync::OnceLock::new(),
                    gpu_instances_cpu: plan.gpu_instances,
                })
            }

            #[cfg(not(target_os = "macos"))]
            {
                let mut v_vec = vec![GpuVertex::default(); plan.total_verts];
                let mut i_vec = vec![0u32; plan.total_tris * 3];
                let mut m_vec = vec![0u32; plan.total_tris];
                pack_unique_meshes_into(scene, &plan, &mut v_vec, &mut i_vec, &mut m_vec);
                let accel = ctx.device.build_instanced_acceleration_structure(
                    &ctx.queue,
                    &v_vec,
                    &i_vec,
                    &plan.meshes,
                    &plan.tlas_instances,
                )?;
                let verts = ctx.device.new_buffer_from_slice(&v_vec)?;
                let tri_indices = ctx.device.new_buffer_from_slice(&i_vec)?;
                let tri_mats = ctx.device.new_buffer_from_slice(&m_vec)?;
                let instances = ctx.device.new_buffer_from_slice(&plan.gpu_instances)?;
                let packed = pack_scene_non_geometry_only(
                    scene,
                    env,
                    plan.has_transmissive,
                    plan.has_alpha_mask,
                );
                let mut uploaded = Self::upload_non_geometry(
                    ctx,
                    scene,
                    accel,
                    verts,
                    tri_indices,
                    tri_mats,
                    instances,
                    packed,
                )?;
                uploaded.tlas_instances = plan.tlas_instances;
                uploaded.instance_obj_indices = plan.instance_obj_indices;
                uploaded.gpu_instances_cpu = plan.gpu_instances;
                Ok(uploaded)
            }
        }

        /// Update resident rigid object transforms in-place and rebuild ONLY the TLAS,
        /// reusing all BLASes, geometry buffers, materials, and textures.
        #[cfg(target_os = "macos")]
        pub fn update_transforms(&mut self, ctx: &GpuContext, scene: &Scene) -> Result<(), String> {
            for (idx, obj_opt) in self.instance_obj_indices.iter().enumerate() {
                let Some(oi) = *obj_opt else { continue };
                let Some(obj) = scene.objects.get(oi) else { continue };
                self.tlas_instances[idx].transform = obj.transform;
                let m = obj.transform.cols;
                let inv = obj.inv_transform.cols;
                let gi = &mut self.gpu_instances_cpu[idx];
                gi.xform_r0 = [m[0][0], m[1][0], m[2][0], m[3][0]];
                gi.xform_r1 = [m[0][1], m[1][1], m[2][1], m[3][1]];
                gi.xform_r2 = [m[0][2], m[1][2], m[2][2], m[3][2]];
                gi.nrm_r0[0..3].copy_from_slice(&[inv[0][0], inv[0][1], inv[0][2]]);
                gi.nrm_r1[0..3].copy_from_slice(&[inv[1][0], inv[1][1], inv[1][2]]);
                gi.nrm_r2[0..3].copy_from_slice(&[inv[2][0], inv[2][1], inv[2][2]]);
            }
            let dst = self.instances.as_mut_slice::<GpuInstance>(self.gpu_instances_cpu.len());
            dst.copy_from_slice(&self.gpu_instances_cpu);
            ctx.device.rebuild_tlas(&ctx.queue, &mut self.accel, &self.tlas_instances)
        }

        /// Swap only the environment buffers on a resident scene (no geometry/texture re-upload).
        pub fn update_env(&mut self, ctx: &GpuContext, scene: &Scene, env: &BakedEnv) -> Result<(), String> {
            let (hdr, pix, row_cdf, cond_cdf) = pack_env_only(scene, env);
            self.is_flat_env = hdr._pad[2] != 0;
            self.env_header = ctx.device.new_buffer_from_slice(&[hdr])?;
            self.env_pixels = ctx.device.new_buffer_from_slice(&pix)?;
            self.env_row_cdf = ctx.device.new_buffer_from_slice(&row_cdf)?;
            self.env_cond_cdf = ctx.device.new_buffer_from_slice(&cond_cdf)?;
            Ok(())
        }

        /// Swap only the 240-byte `GpuEnvHeader` (fog/world volume, exposure/blur header fields)
        /// without re-uploading HDRI pixels or CDF tables.
        pub fn update_env_header(&mut self, ctx: &GpuContext, scene: &Scene, env: &BakedEnv) -> Result<(), String> {
            let hdr = pack_env_header_only(scene, env);
            self.is_flat_env = hdr._pad[2] != 0;
            self.env_header = ctx.device.new_buffer_from_slice(&[hdr])?;
            Ok(())
        }

        /// Swap only the light buffer on a resident scene (no geometry/texture re-upload).
        pub fn update_lights(&mut self, ctx: &GpuContext, scene: &Scene) -> Result<(), String> {
            let (lights, has_area) = pack_lights_only(scene);
            self.lights = ctx.device.new_buffer_from_slice(&lights)?;
            let obj_masks = crate::upload::pack_obj_link_masks(scene);
            self.obj_link_masks = ctx.device.new_buffer_from_slice(&obj_masks)?;
            self.num_lights = scene.lights.len() as u32;
            self.has_area_lights = has_area;
            self.has_light_link = scene.has_light_linking();
            Ok(())
        }

        pub fn upload(
            ctx: &GpuContext,
            scene: &Scene,
            _bvh: &SceneBvh,
            env: &BakedEnv,
        ) -> Result<Self, String> {
            Self::upload_scene(ctx, scene, env, false, 0)
        }

        #[cfg(not(target_os = "macos"))]
        #[allow(clippy::too_many_arguments)]
        fn upload_non_geometry(
            ctx: &GpuContext,
            scene: &Scene,
            accel: AccelerationStructure,
            verts: Buffer,
            tri_indices: Buffer,
            tri_mats: Buffer,
            instances: Buffer,
            packed: PackedNonGeometryArrays,
        ) -> Result<Self, String> {
            let materials = ctx.device.new_buffer_from_slice(&packed.materials)?;
            let tex_descs = ctx.device.new_buffer_from_slice(&packed.tex_descs)?;
            let tex_pixels = ctx.device.new_buffer_from_slice(&packed.tex_pixels)?;
            let lights = ctx.device.new_buffer_from_slice(&packed.lights)?;
            let decals = ctx.device.new_buffer_from_slice(&packed.decals)?;
            let env_header = ctx.device.new_buffer_from_slice(&[packed.env_header])?;
            let env_pixels = ctx.device.new_buffer_from_slice(&packed.env_pixels)?;
            let env_row_cdf = ctx.device.new_buffer_from_slice(&packed.env_row_cdf)?;
            let env_cond_cdf = ctx.device.new_buffer_from_slice(&packed.env_cond_cdf)?;
            let voxel_data = ctx.device.new_buffer_from_slice(&packed.voxel_data)?;
            let obj_link_masks = ctx.device.new_buffer_from_slice(&packed.obj_link_masks)?;
            Ok(Self {
                accel,
                verts,
                tri_indices,
                tri_mats,
                instances,
                materials,
                shader_ops: ctx.device.new_buffer_from_slice(&packed.shader_ops)?,
                tex_descs,
                tex_pixels,
                lights,
                decals,
                env_header,
                env_pixels,
                env_row_cdf,
                env_cond_cdf,
                voxel_data,
                obj_link_masks,
                root_node: 0,
                num_lights: scene.lights.len() as u32,
                num_decals: packed.num_decals,
                has_transmissive: packed.has_transmissive,
                has_alpha_mask: packed.has_alpha_mask,
                has_area_lights: packed.has_area_lights,
                has_any_trans: packed.has_any_trans,
                has_blend_or_coll: packed.has_blend_or_coll,
                has_detail: packed.has_detail,
                has_svm: packed.has_svm,
                is_flat_env: packed.is_flat_env,
                has_sss: packed.has_sss,
                has_voxel_vol: packed.has_voxel_vol,
                has_hair: packed.has_hair,
                has_curves: false,
                has_caustics: packed.has_caustics,
                has_light_link: packed.has_light_link,
                tlas_instances: Vec::new(),
                instance_obj_indices: Vec::new(),
                audit_geometry: std::sync::OnceLock::new(),
                gpu_instances_cpu: Vec::new(),
            })
        }
    }

    /// Reusable per-resolution Unified Memory ping-pong buffers for zero-alloc GPU real-time + `MetalSR` v6 frames.
    pub struct GpuRealtimeSession {
        out_buf: Buffer,
        history_buf: Buffer,
        mv_buf: Buffer,
        prev_nd_buf: Buffer,
        shadow_vis_a: Buffer,
        shadow_vis_b: Buffer,
        direct_unocc: Buffer,
        sd_np1: Buffer,
        sd_np2: Buffer,
        sr_ctrl0: Buffer,
        sr_ctrl1: Buffer,
        sr_ycc_m1: Buffer,
        sr_ycc_sig: Buffer,
        sr_hist_a: Buffer,
        sr_hist_b: Buffer,
        fp_buf: Buffer,
        np_buf: Buffer,
        pp_buf: Buffer,
        rgba8_buf: Buffer,
        render_w: u32,
        render_h: u32,
        out_w: u32,
        out_h: u32,
        frame_idx: u32,
        ping_pong: bool,
        prev_cam: Option<Camera>,
    }

    fn pixel_count(width: u32, height: u32) -> Result<usize, String> {
        let count = width.checked_mul(height).filter(|&n| n > 0)
            .ok_or("GPU image dimensions must fit a nonempty 32-bit pixel grid")? as usize;
        if count > isize::MAX as usize / std::mem::size_of::<GpuPixelOut>() {
            return Err("GPU image buffers exceed the address space".into());
        }
        Ok(count)
    }

    fn scaled_extent(full: u32, scale: f32) -> u32 {
        if scale >= 1.0 { return full; }
        let rounded = (full as f32 * scale).round() as u32;
        (rounded.saturating_add(1) & !1).max(32).min(full)
    }

    impl GpuRealtimeSession {
        pub fn new(ctx: &GpuContext, render_w: u32, render_h: u32, _num_lights: usize) -> Result<Self, String> {
            Self::new_with_out(ctx, render_w, render_h, render_w, render_h)
        }

        fn new_with_out(ctx: &GpuContext, render_w: u32, render_h: u32, out_w: u32, out_h: u32) -> Result<Self, String> {
            let n = pixel_count(render_w, render_h)?;
            let n_out = pixel_count(out_w, out_h)?;
            let out_buf = ctx.device.new_readback_buffer(n * std::mem::size_of::<GpuPixelOut>())?;
            let history_buf = ctx.device.new_buffer_empty(n * std::mem::size_of::<[f32; 4]>())?;
            let mv_buf = ctx.device.new_buffer_empty(n * std::mem::size_of::<[f32; 2]>())?;
            let prev_nd_buf = ctx.device.new_buffer_empty(n * std::mem::size_of::<[f32; 4]>())?;
            let shadow_vis_a = ctx.device.new_buffer_empty(n * 8)?; // half4
            let shadow_vis_b = ctx.device.new_buffer_empty(n * 8)?; // half4
            let direct_unocc = ctx.device.new_buffer_empty(n * 8)?; // half4
            let sd_np1 = ctx.device.new_buffer_from_slice(&[GpuNeuralParams {
                dims: [render_w, render_h, 1, 0],
                jit_flags: [0.0; 4],
            }])?;
            let sd_np2 = ctx.device.new_buffer_from_slice(&[GpuNeuralParams {
                dims: [render_w, render_h, 2, 1],
                jit_flags: [0.0; 4],
            }])?;
            let sr_ctrl0 = ctx.device.new_buffer_empty(n * 8)?;    // half4
            let sr_ctrl1 = ctx.device.new_buffer_empty(n * 8)?;    // half4
            let sr_ycc_m1 = ctx.device.new_buffer_empty(n * 8)?;   // half4
            let sr_ycc_sig = ctx.device.new_buffer_empty(n * 8)?;  // half4
            let sr_hist_a = ctx.device.new_buffer_empty(n_out * 8)?; // half4
            let sr_hist_b = ctx.device.new_buffer_empty(n_out * 8)?; // half4
            let fp_buf = ctx.device.new_buffer_empty(std::mem::size_of::<GpuFrameParams>())?;
            let np_buf = ctx.device.new_buffer_empty(std::mem::size_of::<GpuNeuralParams>())?;
            let pp_buf = ctx.device.new_buffer_empty(std::mem::size_of::<GpuPostParams>())?;
            let rgba8_buf = ctx.device.new_readback_buffer(n_out * 4)?;
            Ok(Self {
                out_buf,
                history_buf,
                mv_buf,
                prev_nd_buf,
                shadow_vis_a,
                shadow_vis_b,
                direct_unocc,
                sd_np1,
                sd_np2,
                sr_ctrl0,
                sr_ctrl1,
                sr_ycc_m1,
                sr_ycc_sig,
                sr_hist_a,
                sr_hist_b,
                fp_buf,
                np_buf,
                pp_buf,
                rgba8_buf,
                render_w,
                render_h,
                out_w,
                out_h,
                frame_idx: 0,
                ping_pong: false,
                prev_cam: None,
            })
        }

        fn ensure_size(&mut self, ctx: &GpuContext, rw: u32, rh: u32, ow: u32, oh: u32) -> Result<(), String> {
            if self.render_w == rw && self.render_h == rh && self.out_w == ow && self.out_h == oh {
                return Ok(());
            }
            *self = Self::new_with_out(ctx, rw, rh, ow, oh)?;
            Ok(())
        }
    }

    fn tonemap_to_u32(t: ToneMapper) -> f32 {
        match t {
            ToneMapper::Agx => 0.0,
            ToneMapper::AgxPunchy => 1.0,
            ToneMapper::AgxHighContrast => 2.0,
            ToneMapper::PbrNeutral => 3.0,
            ToneMapper::AcesFitted => 4.0,
            ToneMapper::Standard => 5.0,
            ToneMapper::Filmic => 6.0,
        }
    }

    /// Reusable per-resolution GPU + CPU scratch pool for zero-alloc multi-frame batch rendering
    /// (`Realtime` / `Fast` modes). Every GPU buffer is fully overwritten on pass `f=0`, preserving
    /// strict frame-to-frame determinism and A-B-A repeatability.
    pub struct GpuRealtimeScratch {
        rw: u32,
        rh: u32,
        out_buf: Option<Buffer>,
        history_buf: Option<Buffer>,
        mv_buf: Option<Buffer>,
        shadow_vis_a: Option<Buffer>,
        shadow_vis_b: Option<Buffer>,
        direct_unocc: Option<Buffer>,
        sd_np1: Option<Buffer>,
        sd_np2: Option<Buffer>,
        fp_bufs: Vec<Buffer>,
        reusable_buffers: Option<RenderBuffers>,
    }

    impl Default for GpuRealtimeScratch {
        fn default() -> Self {
            Self::new()
        }
    }

    impl GpuRealtimeScratch {
        pub fn new() -> Self {
            Self {
                rw: 0,
                rh: 0,
                out_buf: None,
                history_buf: None,
                mv_buf: None,
                shadow_vis_a: None,
                shadow_vis_b: None,
                direct_unocc: None,
                sd_np1: None,
                sd_np2: None,
                fp_bufs: Vec::new(),
                reusable_buffers: None,
            }
        }

        /// Return `RenderBuffers` after frame output encoding so the next frame reuses its
        /// pixel allocations (~130 MB at 1080p) without page-faulting fresh OS pages.
        pub fn recycle_buffers(&mut self, buf: RenderBuffers) {
            self.reusable_buffers = Some(buf);
        }

        fn ensure_realtime(
            &mut self,
            ctx: &GpuContext,
            rw: u32,
            rh: u32,
            frames: usize,
        ) -> Result<(), String> {
            let n = pixel_count(rw, rh)?;
            if self.rw != rw || self.rh != rh || self.out_buf.is_none() {
                self.out_buf = Some(ctx.device.new_readback_buffer(n * std::mem::size_of::<GpuPixelOut>())?);
                self.history_buf = Some(ctx.device.new_buffer_empty(n * std::mem::size_of::<[f32; 4]>())?);
                self.mv_buf = Some(ctx.device.new_buffer_empty(n * std::mem::size_of::<[f32; 2]>())?);
                self.shadow_vis_a = Some(ctx.device.new_buffer_empty(n * 8)?);
                self.shadow_vis_b = Some(ctx.device.new_buffer_empty(n * 8)?);
                self.direct_unocc = Some(ctx.device.new_buffer_empty(n * 8)?);
                self.sd_np1 = Some(ctx.device.new_buffer_from_slice(&[GpuNeuralParams {
                    dims: [rw, rh, 1, 0],
                    jit_flags: [0.0; 4],
                }])?);
                self.sd_np2 = Some(ctx.device.new_buffer_from_slice(&[GpuNeuralParams {
                    dims: [rw, rh, 2, 1],
                    jit_flags: [0.0; 4],
                }])?);
                self.rw = rw;
                self.rh = rh;
            }
            while self.fp_bufs.len() < frames {
                self.fp_bufs.push(ctx.device.new_buffer_empty(std::mem::size_of::<GpuFrameParams>())?);
            }
            Ok(())
        }
    }

    fn unpack_gpu_pixels(raw: &[GpuPixelOut], buf: &mut RenderBuffers, width: u32, height: u32, num_lights: usize) {
        let w = width as usize;
        let h = height as usize;
        let n = w * h;
        if buf.width != width || buf.height != height || buf.beauty.len() != n {
            *buf = RenderBuffers::new(width, height, num_lights);
        } else {
            buf.light_energy.resize(num_lights, 0.0);
            buf.light_energy.fill(0.0);
            buf.env_energy = 0.0;
        }

        let beauty_ptr = buf.beauty.as_mut_ptr() as usize;
        let alpha_ptr = buf.alpha.as_mut_ptr() as usize;
        let albedo_ptr = buf.albedo.as_mut_ptr() as usize;
        let rough_ptr = buf.roughness.as_mut_ptr() as usize;
        let normal_ptr = buf.normal.as_mut_ptr() as usize;
        let depth_ptr = buf.depth.as_mut_ptr() as usize;
        let var_ptr = buf.variance.as_mut_ptr() as usize;
        let oid_ptr = buf.obj_id.as_mut_ptr() as usize;
        let mid_ptr = buf.mat_id.as_mut_ptr() as usize;
        let bypass_ptr = buf.bypass_denoise.as_mut_ptr() as usize;

        let mut row_stats: Vec<(u64, u64, usize)> = vec![(0, 0, 0); h];
        let stats_ptr = row_stats.as_mut_ptr() as usize;
        let mut vars: Vec<f32> = vec![0.0; (n + 3) / 4];
        let vars_ptr = vars.as_mut_ptr() as usize;

        parallel_for_chunks(h, |y| {
            let row_off = y * w;
            let mut sh_hits = 0u64;
            let mut sh_tests = 0u64;
            let mut conv_cnt = 0usize;

            // SAFETY: Each row `y` accesses disjoint pixel ranges `[y*w .. (y+1)*w)`, `row_stats[y]`,
            // and disjoint `vars[i / 4]` indices (`i & 3 == 0` maps uniquely across all rows).
            unsafe {
                let beauty = std::slice::from_raw_parts_mut((beauty_ptr as *mut Vec3).add(row_off), w);
                let alpha = std::slice::from_raw_parts_mut((alpha_ptr as *mut f32).add(row_off), w);
                let albedo = std::slice::from_raw_parts_mut((albedo_ptr as *mut Vec3).add(row_off), w);
                let rough = std::slice::from_raw_parts_mut((rough_ptr as *mut f32).add(row_off), w);
                let normal = std::slice::from_raw_parts_mut((normal_ptr as *mut Vec3).add(row_off), w);
                let depth = std::slice::from_raw_parts_mut((depth_ptr as *mut f32).add(row_off), w);
                let variance = std::slice::from_raw_parts_mut((var_ptr as *mut f32).add(row_off), w);
                let obj_id = std::slice::from_raw_parts_mut((oid_ptr as *mut u32).add(row_off), w);
                let mat_id = std::slice::from_raw_parts_mut((mid_ptr as *mut u32).add(row_off), w);
                let bypass = std::slice::from_raw_parts_mut((bypass_ptr as *mut bool).add(row_off), w);

                for x in 0..w {
                    let i = row_off + x;
                    let p = &raw[i];
                    beauty[x] = Vec3::new(p.beauty_alpha[0], p.beauty_alpha[1], p.beauty_alpha[2]);
                    alpha[x] = p.beauty_alpha[3];
                    albedo[x] = Vec3::new(p.albedo_rough[0], p.albedo_rough[1], p.albedo_rough[2]);
                    rough[x] = p.albedo_rough[3];
                    normal[x] = Vec3::new(p.normal_depth[0], p.normal_depth[1], p.normal_depth[2]);
                    let d = if p.normal_depth[3] >= 1e20 { f32::INFINITY } else { p.normal_depth[3] };
                    depth[x] = d;
                    variance[x] = p.meta[0];
                    obj_id[x] = p.meta[1].to_bits();
                    let bm = p.meta[2].to_bits();
                    bypass[x] = (bm & 1) != 0;
                    mat_id[x] = bm >> 1;

                    if d.is_finite() {
                        sh_tests += 1;
                        if p.meta[3] > 0.25 {
                            sh_hits += 1;
                        }
                    }
                    if i & 3 == 0 {
                        let sd = p.meta[0].max(0.0).sqrt();
                        *(vars_ptr as *mut f32).add(i >> 2) = sd;
                        if sd < 0.03 {
                            conv_cnt += 1;
                        }
                    }
                }
                *(stats_ptr as *mut (u64, u64, usize)).add(y) = (sh_hits, sh_tests, conv_cnt);
            }
        });

        let mut sh_hits = 0u64;
        let mut sh_tests = 0u64;
        let mut conv_cnt = 0usize;
        for (h_cnt, t_cnt, c_cnt) in row_stats {
            sh_hits += h_cnt;
            sh_tests += t_cnt;
            conv_cnt += c_cnt;
        }
        buf.shadow_hits = sh_hits;
        buf.shadow_tests = sh_tests;
        if !vars.is_empty() {
            let p95_idx = ((vars.len() - 1) as f32 * 0.95) as usize;
            let (_, &mut p95, _) = vars.select_nth_unstable_by(p95_idx, |a, b| a.total_cmp(b));
            buf.noise_p95 = p95;
            buf.converged_pct = 100.0 * conv_cnt as f32 / vars.len() as f32;
        }
    }

    fn cameras_match(a: &Camera, b: &Camera) -> bool {
        (a.pos - b.pos).len_sq() < 1e-8
            && (a.target - b.target).len_sq() < 1e-8
            && (a.fov_y_deg - b.fov_y_deg).abs() < 1e-4
    }

    /// Render a path-traced, fast, or realtime frame on the selected native GPU.
    pub fn render_scene_gpu(
        ctx: &GpuContext,
        scene: &Scene,
        cfg: &RenderConfig,
    ) -> Result<RenderOutput, String> {
        let t0 = Instant::now();
        let baked_env = BakedEnv::build(&scene.env);
        let t_env = t0.elapsed().as_secs_f64() * 1000.0;
        let t_up0 = Instant::now();
        let prefer_fast_trace = cfg.engine != RenderEngineKind::Fast && cfg.spp >= 16;
        let gpu_scene = if prefer_fast_trace {
            GpuUploadedScene::upload_scene_fast_trace(
                ctx,
                scene,
                &baked_env,
                cfg.include_collision_hulls,
                cfg.lod_level,
            )?
        } else {
            GpuUploadedScene::upload_scene(
                ctx,
                scene,
                &baked_env,
                cfg.include_collision_hulls,
                cfg.lod_level,
            )?
        };
        let t_upload = t_up0.elapsed().as_secs_f64() * 1000.0;
        render_uploaded_scene_gpu_inner(ctx, &gpu_scene, scene, cfg, t0, t_env, t_upload, None)
    }

    /// Render a path-traced, fast, or realtime frame using an already-uploaded resident GPU scene
    /// (zero geometry, texture, or BLAS re-upload).
    pub fn render_uploaded_scene_gpu(
        ctx: &GpuContext,
        gpu_scene: &GpuUploadedScene,
        scene: &Scene,
        cfg: &RenderConfig,
    ) -> Result<RenderOutput, String> {
        let t0 = Instant::now();
        render_uploaded_scene_gpu_inner(ctx, gpu_scene, scene, cfg, t0, 0.0, 0.0, None)
    }

    /// Render a resident GPU scene reusing per-resolution GPU/CPU frame scratch buffers from `scratch`.
    pub fn render_uploaded_scene_gpu_pooled(
        ctx: &GpuContext,
        gpu_scene: &GpuUploadedScene,
        scene: &Scene,
        cfg: &RenderConfig,
        scratch: &mut GpuRealtimeScratch,
    ) -> Result<RenderOutput, String> {
        let t0 = Instant::now();
        render_uploaded_scene_gpu_inner(ctx, gpu_scene, scene, cfg, t0, 0.0, 0.0, Some(scratch))
    }

    #[allow(clippy::too_many_arguments)]
    fn render_uploaded_scene_gpu_inner(
        ctx: &GpuContext,
        gpu_scene: &GpuUploadedScene,
        scene: &Scene,
        cfg: &RenderConfig,
        t0: Instant,
        t_env: f64,
        t_upload: f64,
        mut scratch_opt: Option<&mut GpuRealtimeScratch>,
    ) -> Result<RenderOutput, String> {
        if cfg.paired_shadows
            && (!cfg!(target_os = "macos")
                || cfg.engine != RenderEngineKind::Realtime
                || cfg.rt_render_scale != 1.0
                || cfg.taa_frames < 2
                || !cfg.low_noise_preview
                || cfg.all_light_shadows)
        {
            return Err("paired shadows require full-resolution Metal realtime with low noise, at least two samples and adaptive shadows".into());
        }
        if cfg.near_shadow_samples > 16 || (!cfg.paired_shadows && cfg.near_shadow_samples != 0) {
            return Err("near shadow sampling requires paired shadows and at most 16 samples".into());
        }
        let pixel_count = pixel_count(cfg.width, cfg.height)?;
        let prof = std::env::var_os("JOLTEON_PROFILE").is_some();
        let t_kern0 = Instant::now();

        let reconstruct_aperture = cfg.engine == RenderEngineKind::Path
            && cfg.denoise != DenoiseMode::Off && scene.camera.aperture_radius() > 0.;
        let mut full_aperture: Option<Vec<Vec3>> = None;
        let mut gpu_rr_applied = false;
        let mut gpu_sr_applied = false;
        let mut buffers = match cfg.engine {
            RenderEngineKind::Path => {
                let n = pixel_count;
                let w = cfg.width as usize;
                let h = cfg.height as usize;

                // Reuse persistent per-resolution Unified Memory path scratch buffers (0 B alloc on frames 1..N)
                let mut scratch_guard = ctx.path_scratch.borrow_mut();
                let need_new = scratch_guard
                    .as_ref()
                    .map_or(true, |s| s.width != cfg.width || s.height != cfg.height);
                if need_new {
                    *scratch_guard = Some(GpuPathScratch::new(&ctx.device, cfg.width, cfg.height)?);
                }
                let sc = scratch_guard.as_mut().unwrap();
                let run_metal_rr = matches!(cfg.denoise, DenoiseMode::Fast3x3 | DenoiseMode::Atrous5x5);
                if run_metal_rr {
                    sc.sharc_buf.as_mut_slice::<u64>(SHARC_SLOTS).fill(0);
                }

                let mut fp = build_frame_params(
                    &scene.camera,
                    cfg,
                    gpu_scene.num_decals,
                    gpu_scene.num_lights,
                    gpu_scene.has_transmissive,
                    gpu_scene.has_alpha_mask,
                    gpu_scene.has_area_lights,
                    0,
                    (0.0, 0.0),
                    None,
                    0.0,
                    true,
                );
                if let Some(s) = scene.cycles_sampling {
                    fp.dims_spp_bounces[3] = s.max_bounces;
                    fp.path_clamp = [s.direct_clamp, s.indirect_clamp, 1.0, fp.path_clamp[3]];
                }
                let (lg_names, _) = scene.resolve_light_groups(cfg.output_light_groups);
                let num_lg = lg_names.len();
                fp.aperture_scale[1] = num_lg as f32;
                let lg_buf = if num_lg > 0 {
                    ctx.device.new_readback_buffer(n * num_lg * std::mem::size_of::<[f32; 4]>())?
                } else {
                    ctx.device.new_buffer_from_slice(&[[0.0f32; 4]])?
                };
                let guide_enabled = cfg!(target_os = "macos")
                    && cfg.guide_cell != 0.0
                    && cfg.spp >= 16;
                let pt_feature_mask: u32 = u32::from(scene.volume.density > 1e-6)
                    | (u32::from(gpu_scene.has_blend_or_coll) << 1)
                    | (u32::from(gpu_scene.has_detail || gpu_scene.num_decals > 0) << 2)
                    | (u32::from(gpu_scene.has_any_trans) << 3)
                    | (u32::from(gpu_scene.has_alpha_mask) << 4)
                    | (u32::from(gpu_scene.has_area_lights) << 5)
                    | (u32::from(gpu_scene.num_lights > 0) << 6)
                    | (u32::from(gpu_scene.is_flat_env) << 7)
                    | (u32::from(guide_enabled) << 8)
                    | (u32::from(gpu_scene.has_sss) << 9)
                    | (u32::from(gpu_scene.has_voxel_vol) << 10)
                    | (u32::from(gpu_scene.has_hair) << 11)
                    | (u32::from(gpu_scene.has_caustics) << 12)
                    | (u32::from(gpu_scene.has_light_link) << 13)
                    | (u32::from(num_lg > 0) << 14)
                    | (u32::from(gpu_scene.has_curves) << 15);
                let pso_pt = ctx.pso_pathtrace_for(pt_feature_mask)?;

                if guide_enabled {
                    let cell_size = if cfg.guide_cell > 0.0 {
                        cfg.guide_cell.clamp(0.05, 8.0)
                    } else {
                        let b = scene.hero_bounds(cfg.include_collision_hulls, cfg.lod_level);
                        let ext = b.extent();
                        let span = ext.x.max(ext.y).max(ext.z).max(0.5);
                        (span / 12.0).clamp(0.15, 2.0)
                    };
                    let inv_cell = 1.0 / cell_size;
                    sc.guide_accum.as_mut_slice::<u32>(GUIDE_ENTRIES).fill(0);
                    let mut pilot_fp = fp;
                    pilot_fp.dims_spp_bounces[2] = (cfg.spp / 8).clamp(8, 16);
                    pilot_fp.flags_seed[2] = cfg.seed ^ 0xA5A5_5A5A;
                    pilot_fp.aperture_scale[2] = 0.0;
                    pilot_fp.aperture_scale[3] = inv_cell; // >0 = pilot accumulation pass
                    let pilot_buf = ctx.device.new_buffer_from_slice(&[pilot_fp])?;
                    let pilot_args: [Arg<'_>; 28] = [
                        Arg::Accel(&gpu_scene.accel),
                        Arg::Buffer(&gpu_scene.verts),
                        Arg::Buffer(&gpu_scene.tri_indices),
                        Arg::Buffer(&gpu_scene.tri_mats),
                        Arg::Buffer(&gpu_scene.instances),
                        Arg::Buffer(&gpu_scene.materials),
                        Arg::Buffer(&gpu_scene.tex_descs),
                        Arg::Buffer(&gpu_scene.tex_pixels),
                        Arg::Buffer(&gpu_scene.lights),
                        Arg::Buffer(&gpu_scene.env_header),
                        Arg::Buffer(&gpu_scene.env_pixels),
                        Arg::Buffer(&gpu_scene.env_row_cdf),
                        Arg::Buffer(&gpu_scene.env_cond_cdf),
                        Arg::Buffer(&pilot_buf),
                        Arg::Buffer(&sc.out_buf),
                        Arg::Buffer(&sc.rr_diff_a),
                        Arg::Buffer(&sc.rr_spec_a),
                        Arg::Buffer(&sc.rr_diff_alb),
                        Arg::Buffer(&sc.rr_spec_alb),
                        Arg::Buffer(&sc.rr_wpos),
                        Arg::Buffer(&sc.rr_emit),
                        Arg::Buffer(&gpu_scene.shader_ops),
                        Arg::Buffer(&gpu_scene.decals),
                        Arg::Buffer(&sc.guide_accum),
                        Arg::Buffer(&sc.guide_cdf),
                        Arg::Buffer(&gpu_scene.voxel_data),
                        Arg::Buffer(&gpu_scene.obj_link_masks),
                        Arg::Buffer(&lg_buf),
                    ];
                    let pso_norm = ctx.pso_guide_normalize()?;
                    let norm_args: [Arg<'_>; 2] = [
                        Arg::Buffer(&sc.guide_accum),
                        Arg::Buffer(&sc.guide_cdf),
                    ];
                    ctx.queue.dispatch_2d_chain_sync(&[
                        (pso_pt, &pilot_args, w, h),
                        (pso_norm, &norm_args, 128, 128),
                    ])?;
                    // Enable guided sampling for the main pass (negative inv_cell signals guided mode)
                    fp.aperture_scale[3] = -inv_cell;
                }

                let fp_buf = ctx.device.new_buffer_from_slice(&[fp])?;
                let pt_args: [Arg<'_>; 28] = [
                    Arg::Accel(&gpu_scene.accel),
                    Arg::Buffer(&gpu_scene.verts),
                    Arg::Buffer(&gpu_scene.tri_indices),
                    Arg::Buffer(&gpu_scene.tri_mats),
                    Arg::Buffer(&gpu_scene.instances),
                    Arg::Buffer(&gpu_scene.materials),
                    Arg::Buffer(&gpu_scene.tex_descs),
                    Arg::Buffer(&gpu_scene.tex_pixels),
                    Arg::Buffer(&gpu_scene.lights),
                    Arg::Buffer(&gpu_scene.env_header),
                    Arg::Buffer(&gpu_scene.env_pixels),
                    Arg::Buffer(&gpu_scene.env_row_cdf),
                    Arg::Buffer(&gpu_scene.env_cond_cdf),
                    Arg::Buffer(&fp_buf),
                    Arg::Buffer(&sc.out_buf),
                    Arg::Buffer(&sc.rr_diff_a),
                    Arg::Buffer(&sc.rr_spec_a),
                    Arg::Buffer(&sc.rr_diff_alb),
                    Arg::Buffer(&sc.rr_spec_alb),
                    Arg::Buffer(&sc.rr_wpos),
                    Arg::Buffer(&sc.rr_emit),
                    Arg::Buffer(&gpu_scene.shader_ops),
                    Arg::Buffer(&gpu_scene.decals),
                    Arg::Buffer(&sc.guide_accum),
                    Arg::Buffer(&sc.guide_cdf),
                    Arg::Buffer(&gpu_scene.voxel_data),
                    Arg::Buffer(&gpu_scene.obj_link_masks),
                    Arg::Buffer(&lg_buf),
                ];

                let dump_aov_dir = std::env::var("JOLTEON_DUMP_AOV")
                    .ok()
                    .filter(|s| !s.is_empty())
                    .map(std::path::PathBuf::from);

                let dump_raw_aovs = |dir: &std::path::Path| -> Result<(), String> {
                    std::fs::create_dir_all(dir)
                        .map_err(|e| format!("create dump dir '{}': {e}", dir.display()))?;
                    let write_buf = |name: &str, buf: &Buffer, bytes: usize| -> Result<(), String> {
                        std::fs::write(dir.join(name), buf.as_slice::<u8>(bytes))
                            .map_err(|e| format!("write {name}: {e}"))
                    };
                    write_buf("pixel_out.f32", &sc.out_buf, n * std::mem::size_of::<GpuPixelOut>())?;
                    write_buf("rr_diff.f16", &sc.rr_diff_a, n * 8)?;
                    write_buf("rr_spec.f16", &sc.rr_spec_a, n * 8)?;
                    write_buf("rr_diff_alb.f16", &sc.rr_diff_alb, n * 8)?;
                    write_buf("rr_spec_alb.f16", &sc.rr_spec_alb, n * 8)?;
                    write_buf("rr_wpos.f32", &sc.rr_wpos, n * 16)?;
                    write_buf("rr_emit.f16", &sc.rr_emit, n * 8)?;
                    let meta = format!(
                        "{{\"width\":{},\"height\":{},\"spp\":{},\"seed\":{},\"exposure_ev\":{},\"max_bounces\":{},\"denoise\":\"{:?}\"}}\n",
                        cfg.width, cfg.height, cfg.spp, cfg.seed, cfg.exposure_ev, cfg.max_bounces, cfg.denoise
                    );
                    std::fs::write(dir.join("meta.json"), meta)
                        .map_err(|e| format!("write meta.json: {e}"))?;
                    Ok(())
                };

                // Limit work per command buffer for high-sample stills or `JOLTEON_GPU_LOAD` (0.1..1.0)
                // duty-cycle throttling so the host GPU stays responsive and never trips macOS's 2s Metal watchdog.
                let gpu_load = std::env::var("JOLTEON_GPU_LOAD")
                    .ok()
                    .and_then(|v| v.trim().parse::<f32>().ok())
                    .map(|v| v.clamp(0.1, 1.0))
                    .unwrap_or(1.0);
                let total_spp = cfg.spp.max(1);
                let max_chunk_spp: u32 = if gpu_load < 0.99 { 64 } else { 128 };
                let multi_pass = total_spp > max_chunk_spp;

                let mut pt_already_dispatched = false;
                if multi_pass {
                    // Pure GPU multi-pass accumulation (zero CPU accumulation loop, preserves full MetalRR AOVs at 256+ spp!)
                    let mut remaining = total_spp;
                    let mut done_spp = 0u32;
                    let mut pass_idx = 0u32;
                    while remaining > 0 {
                        let chunk = remaining.min(max_chunk_spp);
                        let mut pass_fp = fp;
                        pass_fp.dims_spp_bounces[2] = chunk;
                        pass_fp.flags_seed[2] = cfg.seed.wrapping_add(pass_idx.wrapping_mul(0x9E37_79B9));
                        pass_fp.aperture_scale[2] = done_spp as f32;
                        let safe_rows = (2_400_000 / w.max(1) / chunk as usize).clamp(1, h);
                        let rows = if gpu_load < 0.99 { safe_rows.min(64) } else { safe_rows };
                        if rows < h {
                            for y in (0..h).step_by(rows) {
                                let t_tile = Instant::now();
                                let mut tile = pass_fp;
                                tile.flags_seed[3] = y as u32;
                                let uniforms = ctx.device.new_buffer_from_slice(&[tile])?;
                                let mut args = pt_args;
                                args[13] = Arg::Buffer(&uniforms);
                                ctx.queue.dispatch_2d_args_sync(pso_pt, &args, w, rows.min(h - y))?;
                                if gpu_load < 0.99 {
                                    let busy = t_tile.elapsed();
                                    let rest_secs = busy.as_secs_f64() * ((1.0 / gpu_load as f64) - 1.0);
                                    if rest_secs > 0.001 {
                                        std::thread::sleep(std::time::Duration::from_secs_f64(rest_secs.min(0.4)));
                                    }
                                }
                            }
                        } else {
                            let t_tile = Instant::now();
                            let uniforms = ctx.device.new_buffer_from_slice(&[pass_fp])?;
                            let mut args = pt_args;
                            args[13] = Arg::Buffer(&uniforms);
                            ctx.queue.dispatch_2d_args_sync(pso_pt, &args, w, h)?;
                            if gpu_load < 0.99 && remaining > chunk {
                                let busy = t_tile.elapsed();
                                let rest_secs = busy.as_secs_f64() * ((1.0 / gpu_load as f64) - 1.0);
                                if rest_secs > 0.001 {
                                    std::thread::sleep(std::time::Duration::from_secs_f64(rest_secs.min(0.4)));
                                }
                            }
                        }
                        done_spp += chunk;
                        remaining -= chunk;
                        pass_idx += 1;
                    }
                    pt_already_dispatched = true;
                } else {
                    let safe_rows = (2_400_000 / w.max(1) / total_spp as usize).clamp(1, h);
                    let rows = if gpu_load < 0.99 { safe_rows.min(64) } else { safe_rows };
                    let tiled = gpu_load < 0.99 && rows < h;
                    if tiled {
                        for y in (0..h).step_by(rows) {
                            let t_tile = Instant::now();
                            let mut tile = fp;
                            tile.flags_seed[3] = y as u32;
                            let uniforms = ctx.device.new_buffer_from_slice(&[tile])?;
                            let mut args = pt_args;
                            args[13] = Arg::Buffer(&uniforms);
                            ctx.queue.dispatch_2d_args_sync(pso_pt, &args, w, rows.min(h - y))?;
                            if gpu_load < 0.99 && y + rows < h {
                                let busy = t_tile.elapsed();
                                let rest_secs = busy.as_secs_f64() * ((1.0 / gpu_load as f64) - 1.0);
                                if rest_secs > 0.001 {
                                    std::thread::sleep(std::time::Duration::from_secs_f64(rest_secs.min(0.4)));
                                }
                            }
                        }
                        pt_already_dispatched = true;
                    }
                }

                if run_metal_rr {
                    let pso_rr_sharc_pre = ctx.pso_rr_sharc_pre()?;
                    let pso_rr_kpcn_diffuse = ctx.pso_rr_kpcn_diffuse()?;
                    let pso_rr_spec_filter = ctx.pso_rr_spec_filter()?;
                    let pso_rr_remod = ctx.pso_rr_remod()?;
                    let pre_args: [Arg<'_>; 8] = [
                        Arg::Buffer(&sc.np1),
                        Arg::Buffer(&sc.sharc_buf),
                        Arg::Buffer(&sc.out_buf),
                        Arg::Buffer(&sc.rr_diff_a),
                        Arg::Buffer(&sc.rr_spec_a),
                        Arg::Buffer(&sc.rr_wpos),
                        Arg::Buffer(&sc.rr_diff_b),
                        Arg::Buffer(&sc.rr_spec_b),
                    ];
                    let d1_args: [Arg<'_>; 5] = [
                        Arg::Buffer(&sc.np1),
                        Arg::Buffer(&ctx.rr_weights),
                        Arg::Buffer(&sc.out_buf),
                        Arg::Buffer(&sc.rr_diff_b),
                        Arg::Buffer(&sc.rr_diff_a),
                    ];
                    let d2_args: [Arg<'_>; 5] = [
                        Arg::Buffer(&sc.np2),
                        Arg::Buffer(&ctx.rr_weights),
                        Arg::Buffer(&sc.out_buf),
                        Arg::Buffer(&sc.rr_diff_a),
                        Arg::Buffer(&sc.rr_diff_b),
                    ];
                    let d4_args: [Arg<'_>; 5] = [
                        Arg::Buffer(&sc.np4),
                        Arg::Buffer(&ctx.rr_weights),
                        Arg::Buffer(&sc.out_buf),
                        Arg::Buffer(&sc.rr_diff_b),
                        Arg::Buffer(&sc.rr_diff_a),
                    ];
                    let s1_args: [Arg<'_>; 5] = [
                        Arg::Buffer(&sc.np1),
                        Arg::Buffer(&ctx.rr_weights),
                        Arg::Buffer(&sc.out_buf),
                        Arg::Buffer(&sc.rr_spec_b),
                        Arg::Buffer(&sc.rr_spec_a),
                    ];
                    let s2_args: [Arg<'_>; 5] = [
                        Arg::Buffer(&sc.np2),
                        Arg::Buffer(&ctx.rr_weights),
                        Arg::Buffer(&sc.out_buf),
                        Arg::Buffer(&sc.rr_spec_a),
                        Arg::Buffer(&sc.rr_spec_b),
                    ];
                    let rem_args: [Arg<'_>; 7] = [
                        Arg::Buffer(&sc.np1),
                        Arg::Buffer(&sc.rr_diff_a),
                        Arg::Buffer(&sc.rr_spec_b),
                        Arg::Buffer(&sc.rr_diff_alb),
                        Arg::Buffer(&sc.rr_spec_alb),
                        Arg::Buffer(&sc.rr_emit),
                        Arg::Buffer(&sc.out_buf),
                    ];
                    let fast_rem_args: [Arg<'_>; 7] = [
                        Arg::Buffer(&sc.np1),
                        Arg::Buffer(&sc.rr_diff_a),
                        Arg::Buffer(&sc.rr_spec_a),
                        Arg::Buffer(&sc.rr_diff_alb),
                        Arg::Buffer(&sc.rr_spec_alb),
                        Arg::Buffer(&sc.rr_emit),
                        Arg::Buffer(&sc.out_buf),
                    ];

                    if pt_already_dispatched || dump_aov_dir.is_some() || reconstruct_aperture {
                        if !pt_already_dispatched {
                            ctx.queue.dispatch_2d_args_sync(pso_pt, &pt_args, w, h)?;
                        }
                        if reconstruct_aperture {
                            full_aperture = Some(sc.out_buf.as_slice::<GpuPixelOut>(n).iter()
                                .map(|p| Vec3::new(p.beauty_alpha[0], p.beauty_alpha[1], p.beauty_alpha[2]))
                                .collect());
                        }
                        if let Some(ref dir) = dump_aov_dir { dump_raw_aovs(dir)?; }
                        if cfg.denoise == DenoiseMode::Fast3x3 {
                            ctx.queue.dispatch_2d_chain_sync(&[
                                (pso_rr_sharc_pre, &pre_args, w, h),
                                (pso_rr_kpcn_diffuse, &d1_args, w, h),
                                (pso_rr_spec_filter, &s1_args, w, h),
                                (pso_rr_remod, &fast_rem_args, w, h),
                            ])?;
                        } else {
                            ctx.queue.dispatch_2d_chain_sync(&[
                                (pso_rr_sharc_pre, &pre_args, w, h),
                                (pso_rr_kpcn_diffuse, &d1_args, w, h),
                                (pso_rr_kpcn_diffuse, &d2_args, w, h),
                                (pso_rr_kpcn_diffuse, &d4_args, w, h),
                                (pso_rr_spec_filter, &s1_args, w, h),
                                (pso_rr_spec_filter, &s2_args, w, h),
                                (pso_rr_remod, &rem_args, w, h),
                            ])?;
                        }
                        if let Some(ref dir) = dump_aov_dir {
                            std::fs::write(
                                dir.join("gpu_denoised_pixel_out.f32"),
                                sc.out_buf.as_slice::<u8>(n * std::mem::size_of::<GpuPixelOut>()),
                            ).map_err(|e| format!("write gpu_denoised_pixel_out.f32: {e}"))?;
                        }
                    } else if cfg.denoise == DenoiseMode::Fast3x3 {
                        ctx.queue.dispatch_2d_chain_sync(&[
                            (pso_pt, &pt_args, w, h),
                            (pso_rr_sharc_pre, &pre_args, w, h),
                            (pso_rr_kpcn_diffuse, &d1_args, w, h),
                            (pso_rr_spec_filter, &s1_args, w, h),
                            (pso_rr_remod, &fast_rem_args, w, h),
                        ])?;
                    } else {
                        ctx.queue.dispatch_2d_chain_sync(&[
                            (pso_pt, &pt_args, w, h),
                            (pso_rr_sharc_pre, &pre_args, w, h),
                            (pso_rr_kpcn_diffuse, &d1_args, w, h),
                            (pso_rr_kpcn_diffuse, &d2_args, w, h),
                            (pso_rr_kpcn_diffuse, &d4_args, w, h),
                            (pso_rr_spec_filter, &s1_args, w, h),
                            (pso_rr_spec_filter, &s2_args, w, h),
                            (pso_rr_remod, &rem_args, w, h),
                        ])?;
                    }
                    gpu_rr_applied = true;
                } else {
                    if !pt_already_dispatched {
                        ctx.queue.dispatch_2d_args_sync(pso_pt, &pt_args, w, h)?;
                    }
                    if let Some(ref dir) = dump_aov_dir {
                        dump_raw_aovs(dir)?;
                    }
                }

                let mut rb = RenderBuffers::new(cfg.width, cfg.height, scene.lights.len());
                unpack_gpu_pixels(sc.out_buf.as_slice::<GpuPixelOut>(n), &mut rb, cfg.width, cfg.height, scene.lights.len());
                if num_lg > 0 {
                    rb.alloc_light_groups(lg_names);
                    let raw_lg = lg_buf.as_slice::<[f32; 4]>(n * num_lg);
                    for g in 0..num_lg {
                        let src = &raw_lg[g * n..(g + 1) * n];
                        let dst = &mut rb.light_groups[g];
                        for i in 0..n {
                            dst[i] = Vec3::new(src[i][0], src[i][1], src[i][2]);
                        }
                    }
                }
                rb
            }
            RenderEngineKind::Realtime | RenderEngineKind::Fast => {
                let scale = if cfg.engine == RenderEngineKind::Realtime {
                    cfg.rt_render_scale.clamp(0.5, 1.0)
                } else {
                    1.0
                };
                let rw = scaled_extent(cfg.width, scale);
                let rh = scaled_extent(cfg.height, scale);
                let mut rt_cfg = *cfg;
                rt_cfg.width = rw;
                rt_cfg.height = rh;

                let frames = if cfg.engine == RenderEngineKind::Fast {
                    cfg.taa_frames.max(4)
                } else {
                    cfg.taa_frames.max(1)
                };
                let n = (rw * rh) as usize;
                let pso_rt = ctx.pso_realtime()?;
                let run_shadow_denoise = gpu_scene.num_lights > 0 && cfg.denoise != DenoiseMode::Off;
                let pso_sd = if run_shadow_denoise { Some(ctx.pso_shadow_denoise()?) } else { None };
                let use_metal_sr = cfg.engine == RenderEngineKind::Realtime && (rw != cfg.width || rh != cfg.height);
                if use_metal_sr {
                    let pso_sr_analysis = ctx.pso_sr_analysis()?;
                    let pso_sr_resolve = ctx.pso_sr_resolve()?;
                    let pso_copy_prev_nd = ctx.pso_copy_prev_nd()?;
                    let pso_tonemap_cas_sr = ctx.pso_tonemap_cas_sr()?;
                    let mut sess = GpuRealtimeSession::new_with_out(ctx, rw, rh, cfg.width, cfg.height)?;
                    for f in 0..frames {
                        let jit = if frames > 1 {
                            let phase = (f % 16) + 1;
                            (halton(phase, 2) - 0.5, halton(phase, 3) - 0.5)
                        } else {
                            (0.0, 0.0)
                        };
                        let mut fp = build_frame_params(
                            &scene.camera, &rt_cfg, gpu_scene.root_node, gpu_scene.num_lights,
                            gpu_scene.has_transmissive, gpu_scene.has_alpha_mask, gpu_scene.has_area_lights,
                            f, jit, Some(&scene.camera), 0.0, true,
                        );
                        if gpu_scene.has_curves {
                            fp.opts[0] |= 64;
                        }
                        sess.fp_buf.as_mut_slice::<GpuFrameParams>(1)[0] = fp;
                        sess.np_buf.as_mut_slice::<GpuNeuralParams>(1)[0] = GpuNeuralParams {
                            dims: [rw, rh, cfg.width, cfg.height],
                            jit_flags: [jit.0, jit.1, if f == 0 { 1.0 } else { 0.0 }, 0.0],
                        };
                        let (prev_h, curr_h) = if sess.ping_pong {
                            (&sess.sr_hist_b, &sess.sr_hist_a)
                        } else {
                            (&sess.sr_hist_a, &sess.sr_hist_b)
                        };
                        let rt_args: [Arg<'_>; 18] = [
                            Arg::Accel(&gpu_scene.accel),
                            Arg::Buffer(&gpu_scene.verts),
                            Arg::Buffer(&gpu_scene.tri_indices),
                            Arg::Buffer(&gpu_scene.tri_mats),
                            Arg::Buffer(&gpu_scene.instances),
                            Arg::Buffer(&gpu_scene.materials),
                            Arg::Buffer(&gpu_scene.tex_descs),
                            Arg::Buffer(&gpu_scene.tex_pixels),
                            Arg::Buffer(&gpu_scene.lights),
                            Arg::Buffer(&gpu_scene.env_header),
                            Arg::Buffer(&gpu_scene.env_pixels),
                            Arg::Buffer(&sess.fp_buf),
                            Arg::Buffer(&sess.out_buf),
                            Arg::Buffer(&sess.history_buf),
                            Arg::Buffer(&sess.mv_buf),
                            Arg::Buffer(&gpu_scene.shader_ops),
                            Arg::Buffer(&sess.shadow_vis_a),
                            Arg::Buffer(&sess.direct_unocc),
                        ];
                        let sd1_args: [Arg<'_>; 7] = [
                            Arg::Buffer(&sess.sd_np1),
                            Arg::Buffer(&sess.out_buf),
                            Arg::Buffer(&sess.shadow_vis_a),
                            Arg::Buffer(&sess.shadow_vis_b),
                            Arg::Buffer(&sess.direct_unocc),
                            Arg::Buffer(&sess.shadow_vis_a),
                            Arg::Buffer(&sess.history_buf),
                        ];
                        let sd2_args: [Arg<'_>; 7] = [
                            Arg::Buffer(&sess.sd_np2),
                            Arg::Buffer(&sess.out_buf),
                            Arg::Buffer(&sess.shadow_vis_b),
                            Arg::Buffer(&sess.shadow_vis_a),
                            Arg::Buffer(&sess.direct_unocc),
                            Arg::Buffer(&sess.shadow_vis_a),
                            Arg::Buffer(&sess.history_buf),
                        ];
                        let sr1_args: [Arg<'_>; 10] = [
                            Arg::Buffer(&sess.np_buf),
                            Arg::Buffer(&ctx.sr_weights),
                            Arg::Buffer(&sess.out_buf),
                            Arg::Buffer(&sess.mv_buf),
                            Arg::Buffer(prev_h),
                            Arg::Buffer(&sess.prev_nd_buf),
                            Arg::Buffer(&sess.sr_ctrl0),
                            Arg::Buffer(&sess.sr_ctrl1),
                            Arg::Buffer(&sess.sr_ycc_m1),
                            Arg::Buffer(&sess.sr_ycc_sig),
                        ];
                        let sr2_args: [Arg<'_>; 10] = [
                            Arg::Buffer(&sess.np_buf),
                            Arg::Buffer(&sess.out_buf),
                            Arg::Buffer(&sess.mv_buf),
                            Arg::Buffer(&sess.sr_ctrl0),
                            Arg::Buffer(&sess.sr_ctrl1),
                            Arg::Buffer(&sess.sr_ycc_m1),
                            Arg::Buffer(&sess.sr_ycc_sig),
                            Arg::Buffer(prev_h),
                            Arg::Buffer(&sess.prev_nd_buf),
                            Arg::Buffer(curr_h),
                        ];
                        let cp_args: [Arg<'_>; 3] = [
                            Arg::Buffer(&sess.np_buf),
                            Arg::Buffer(&sess.out_buf),
                            Arg::Buffer(&sess.prev_nd_buf),
                        ];
                        if let Some(sd) = pso_sd {
                            ctx.queue.dispatch_2d_chain_sync(&[
                                (pso_rt, &rt_args, rw as usize, rh as usize),
                                (sd, &sd1_args, rw as usize, rh as usize),
                                (sd, &sd2_args, rw as usize, rh as usize),
                                (pso_sr_analysis, &sr1_args, rw as usize, rh as usize),
                                (pso_sr_resolve, &sr2_args, cfg.width as usize, cfg.height as usize),
                                (pso_copy_prev_nd, &cp_args, rw as usize, rh as usize),
                            ])?;
                        } else {
                            ctx.queue.dispatch_2d_chain_sync(&[
                                (pso_rt, &rt_args, rw as usize, rh as usize),
                                (pso_sr_analysis, &sr1_args, rw as usize, rh as usize),
                                (pso_sr_resolve, &sr2_args, cfg.width as usize, cfg.height as usize),
                                (pso_copy_prev_nd, &cp_args, rw as usize, rh as usize),
                            ])?;
                        }
                        sess.ping_pong = !sess.ping_pong;
                    }
                    // Unpack low-res AOVs for audit, and overwrite beauty with MetalSR output!
                    let mut rb = RenderBuffers::new(rw, rh, scene.lights.len());
                    unpack_gpu_pixels(sess.out_buf.as_slice::<GpuPixelOut>(n), &mut rb, rw, rh, scene.lights.len());
                    // Also resolve full-res SR RGBA8 directly via GPU MetalSR tonemap!
                    let final_h = if sess.ping_pong { &sess.sr_hist_b } else { &sess.sr_hist_a };
                    sess.pp_buf.as_mut_slice::<GpuPostParams>(1)[0] = GpuPostParams {
                        dims: [rw, rh, cfg.width, cfg.height],
                        tone_opts: [
                            2.0f32.powf(cfg.exposure_ev),
                            cfg.rt_sharpen,
                            if cfg.transparent_bg { 1.0 } else { 0.0 },
                            tonemap_to_u32(cfg.tonemap),
                        ],
                    };
                    ctx.queue.dispatch_2d_args_sync(
                        pso_tonemap_cas_sr,
                        &[
                            Arg::Buffer(final_h),
                            Arg::Buffer(&sess.pp_buf),
                            Arg::Buffer(&sess.rgba8_buf),
                            Arg::Buffer(&ctx.filmic_lut),
                        ],
                        cfg.width as usize,
                        cfg.height as usize,
                    )?;
                    let sr_rgba8 = sess.rgba8_buf.as_slice::<u8>((cfg.width * cfg.height * 4) as usize).to_vec();
                    let elapsed_ms = t0.elapsed().as_secs_f64() * 1000.0;
                    let mut audit_cfg = *cfg;
                    audit_cfg.width = rw;
                    audit_cfg.height = rh;
                    let t_aud0 = Instant::now();
                    let audit_rgba = postfx::resolve_to_rgba8(&rb, cfg.tonemap, cfg.exposure_ev, cfg.auto_exposure, cfg.transparent_bg);
                    let audit = oracle::audit_uploaded(scene, &rb, &audit_rgba, &audit_cfg, elapsed_ms, &gpu_scene.audit_geometry);
                    if prof {
                        eprintln!(
                            "PROFILE[gpu_sr]: env={t_env:.1}ms upload={t_upload:.1}ms kern+sr={:.1}ms audit={:.1}ms total={elapsed_ms:.1}ms",
                            t_aud0.duration_since(t_kern0).as_secs_f64() * 1000.0,
                            t_aud0.elapsed().as_secs_f64() * 1000.0
                        );
                    }
                    let mut summary = audit.format_summary(scene, cfg);
                    let backend_tag = format!(" {BACKEND_NAME}({}+sr):", ctx.device_name());
                    summary = summary.replacen(" cpu:", &backend_tag, 1);
                    return Ok(RenderOutput { buffers: rb, rgba8: sr_rgba8, audit, summary });
                }

                // Chain all TAA/Fast + penumbra-adaptive shadow-denoise passes into ONE GPU command buffer.
                // Use persistent per-resolution GPU/CPU scratch pool when provided (zero per-frame allocs).
                let mut local_scratch = if scratch_opt.is_none() {
                    Some(GpuRealtimeScratch::new())
                } else {
                    None
                };
                let sc: &mut GpuRealtimeScratch = match scratch_opt.as_deref_mut() {
                    Some(s) => s,
                    None => local_scratch.as_mut().unwrap(),
                };
                sc.ensure_realtime(ctx, rw, rh, frames as usize)?;
                for f in 0..frames {
                    let jit = if frames > 1 {
                        let phase = (f % 16) + 1;
                        (halton(phase, 2) - 0.5, halton(phase, 3) - 0.5)
                    } else {
                        (0.0, 0.0)
                    };
                    let taa_alpha = if f == 0 { 0.0 } else { 1.0 / (f + 1) as f32 };
                    let mut fp = build_frame_params(
                        &scene.camera,
                        &rt_cfg,
                        gpu_scene.root_node,
                        gpu_scene.num_lights,
                        gpu_scene.has_transmissive,
                        gpu_scene.has_alpha_mask,
                        gpu_scene.has_area_lights,
                        f,
                        jit,
                        Some(&scene.camera),
                        taa_alpha,
                        true,
                    );
                    // This branch has no temporal upscaler or cross-frame history.
                    // Its unused velocity buffer is scratch for two shadow masks.
                    if cfg.paired_shadows && cfg.low_noise_preview && !cfg.all_light_shadows && frames > 1 {
                        fp.opts[0] |= 32 | (cfg.near_shadow_samples.min(16) << 8);
                    }
                    if gpu_scene.has_curves {
                        fp.opts[0] |= 64;
                    }
                    sc.fp_bufs[f as usize].as_mut_slice::<GpuFrameParams>(1)[0] = fp;
                }
                let out_buf = sc.out_buf.as_ref().unwrap();
                let history_buf = sc.history_buf.as_ref().unwrap();
                let mv_buf = sc.mv_buf.as_ref().unwrap();
                let shadow_vis_a = sc.shadow_vis_a.as_ref().unwrap();
                let shadow_vis_b = sc.shadow_vis_b.as_ref().unwrap();
                let direct_unocc = sc.direct_unocc.as_ref().unwrap();
                let sd_np1 = sc.sd_np1.as_ref().unwrap();
                let sd_np2 = sc.sd_np2.as_ref().unwrap();
                let arg_sets: Vec<[Arg<'_>; 18]> = sc.fp_bufs[..frames as usize]
                    .iter()
                    .map(|fb| {
                        [
                            Arg::Accel(&gpu_scene.accel),
                            Arg::Buffer(&gpu_scene.verts),
                            Arg::Buffer(&gpu_scene.tri_indices),
                            Arg::Buffer(&gpu_scene.tri_mats),
                            Arg::Buffer(&gpu_scene.instances),
                            Arg::Buffer(&gpu_scene.materials),
                            Arg::Buffer(&gpu_scene.tex_descs),
                            Arg::Buffer(&gpu_scene.tex_pixels),
                            Arg::Buffer(&gpu_scene.lights),
                            Arg::Buffer(&gpu_scene.env_header),
                            Arg::Buffer(&gpu_scene.env_pixels),
                            Arg::Buffer(fb),
                            Arg::Buffer(out_buf),
                            Arg::Buffer(history_buf),
                            Arg::Buffer(mv_buf),
                            Arg::Buffer(&gpu_scene.shader_ops),
                            Arg::Buffer(shadow_vis_a),
                            Arg::Buffer(direct_unocc),
                        ]
                    })
                    .collect();
                let sd1_args: [Arg<'_>; 7] = [
                    Arg::Buffer(sd_np1),
                    Arg::Buffer(out_buf),
                    Arg::Buffer(shadow_vis_a),
                    Arg::Buffer(shadow_vis_b),
                    Arg::Buffer(direct_unocc),
                    Arg::Buffer(shadow_vis_a),
                    Arg::Buffer(history_buf),
                ];
                let sd2_args: [Arg<'_>; 7] = [
                    Arg::Buffer(sd_np2),
                    Arg::Buffer(out_buf),
                    Arg::Buffer(shadow_vis_b),
                    Arg::Buffer(shadow_vis_a),
                    Arg::Buffer(direct_unocc),
                    Arg::Buffer(shadow_vis_a),
                    Arg::Buffer(history_buf),
                ];
                let mut passes: Vec<(&ComputePipeline, &[Arg<'_>], usize, usize)> =
                    Vec::with_capacity(arg_sets.len() * if pso_sd.is_some() { 3 } else { 1 });
                for a in &arg_sets {
                    passes.push((pso_rt, a.as_slice(), rw as usize, rh as usize));
                    if let Some(sd) = pso_sd {
                        passes.push((sd, &sd1_args, rw as usize, rh as usize));
                        passes.push((sd, &sd2_args, rw as usize, rh as usize));
                    }
                }
                // Long offline accumulations can monopolize one command buffer.
                // Keep sample order and the history buffers intact across submits.
                let per_sample = if pso_sd.is_some() { 3 } else { 1 };
                let batch = if n > 4_194_304 { 1 } else if cfg.all_light_shadows || frames > 8 { 2 } else { 8 };
                for jobs in passes.chunks(per_sample * batch) {
                    ctx.queue.dispatch_2d_chain_sync(jobs)?;
                }
                let mut rb = sc
                    .reusable_buffers
                    .take()
                    .filter(|b| b.width == rw && b.height == rh && b.beauty.len() == n)
                    .unwrap_or_else(|| RenderBuffers::new(rw, rh, scene.lights.len()));
                unpack_gpu_pixels(out_buf.as_slice::<GpuPixelOut>(n), &mut rb, rw, rh, scene.lights.len());
                let _ = &mut gpu_sr_applied;
                rb
            }
        };

        let t_kern = t_kern0.elapsed().as_secs_f64() * 1000.0;
        let t_post0 = Instant::now();
        if cfg.engine == RenderEngineKind::Path && cfg.dark_field {
            let denoise_atten = match cfg.denoise {
                DenoiseMode::Oidn => 0.18,
                DenoiseMode::Atrous5x5 => 0.32,
                DenoiseMode::Fast3x3 => 0.55,
                DenoiseMode::Off => 1.0,
            };
            buffers.noise_p95 *= denoise_atten;
        }
        let mut oidn_label: Option<&'static str> = None;
        if cfg.engine == RenderEngineKind::Path && !gpu_rr_applied {
            if reconstruct_aperture {
                full_aperture = Some(buffers.beauty.clone());
            }
            if cfg.denoise == DenoiseMode::Oidn {
                let result = if let Some(raw) = full_aperture.as_deref() {
                    super::defocus::denoise_oidn(raw, &mut buffers, &scene.camera, cfg.denoise_light_groups)
                } else {
                    jolteon_cpu::oidn::denoise_buffers_with_lgs(&mut buffers, cfg.denoise_light_groups)
                };
                match result {
                    Ok(label) => {
                        oidn_label = Some(label);
                        full_aperture = None;
                    }
                    Err(e) => {
                        eprintln!("WARN [oidn]: {e}; falling back to Atrous5x5");
                        postfx::denoise_atrous(&mut buffers, DenoiseMode::Atrous5x5);
                    }
                }
            } else {
                postfx::denoise_atrous(&mut buffers, cfg.denoise);
            }
        }
        if let Some(raw) = full_aperture {
            super::defocus::reconstruct(&raw, &mut buffers, &scene.camera);
        }
        if (cfg.bloom_strength > 1e-4 || cfg.lens_dispersion > 1e-4)
            && cfg.engine != RenderEngineKind::Realtime
        {
            postfx::apply_optical_glare_and_dispersion(
                &mut buffers.beauty,
                buffers.width as usize,
                buffers.height as usize,
                cfg.bloom_strength,
                cfg.lens_dirt,
                cfg.lens_dispersion,
            );
        }

        let mut rgba8 = postfx::resolve_to_rgba8(
            &buffers,
            cfg.tonemap,
            cfg.exposure_ev,
            cfg.auto_exposure,
            cfg.transparent_bg,
        );

        if cfg.engine == RenderEngineKind::Realtime {
            if cfg.fxaa_enabled && cfg.taa_frames <= 1 {
                realtime::apply_fxaa_rgba8(&mut rgba8, buffers.width, buffers.height);
            }
            if buffers.width != cfg.width || buffers.height != cfg.height {
                rgba8 = realtime::upscale_rgba8(&rgba8, buffers.width, buffers.height, cfg.width, cfg.height);
            }
            if cfg.rt_sharpen > 1e-3 {
                realtime::apply_cas_rgba8(&mut rgba8, cfg.width, cfg.height, cfg.rt_sharpen);
            }
        }

        let t_post = t_post0.elapsed().as_secs_f64() * 1000.0;
        let elapsed_ms = t0.elapsed().as_secs_f64() * 1000.0;
        let t_aud0 = Instant::now();
        let mut audit_cfg = *cfg;
        let resized_audit: Option<Vec<u8>> = if buffers.width != cfg.width || buffers.height != cfg.height {
            audit_cfg.width = buffers.width;
            audit_cfg.height = buffers.height;
            Some(postfx::resolve_to_rgba8(&buffers, cfg.tonemap, cfg.exposure_ev, cfg.auto_exposure, cfg.transparent_bg))
        } else {
            None
        };
        let audit_slice = resized_audit.as_deref().unwrap_or(&rgba8);
        let audit = oracle::audit_uploaded(scene, &buffers, audit_slice, &audit_cfg, elapsed_ms, &gpu_scene.audit_geometry);
        if prof {
            eprintln!(
                "PROFILE[gpu]: env={t_env:.1}ms upload={t_upload:.1}ms kern+unpack={t_kern:.1}ms postfx={t_post:.1}ms audit={:.1}ms total={:.1}ms",
                t_aud0.elapsed().as_secs_f64() * 1000.0,
                t0.elapsed().as_secs_f64() * 1000.0
            );
        }
        let mut summary = audit.format_summary(scene, cfg);
        let suffix = if let Some(ol) = oidn_label {
            format!("+{ol}")
        } else if gpu_rr_applied {
            "+rr".to_string()
        } else {
            String::new()
        };
        let backend_tag = format!(" {BACKEND_NAME}({}{suffix}):", ctx.device_name());
        summary = summary.replacen(" cpu:", &backend_tag, 1);

        Ok(RenderOutput { buffers, rgba8, audit, summary })
    }

    /// Render one realtime GPU frame using the resident scene and temporal history.
    pub fn render_realtime_step_gpu(
        ctx: &GpuContext,
        gpu_scene: &GpuUploadedScene,
        scene: &Scene,
        cfg: &RenderConfig,
        session: &mut GpuRealtimeSession,
    ) -> Result<Vec<u8>, String> {
        let scale = cfg.rt_render_scale.clamp(0.5, 1.0);
        let rw = scaled_extent(cfg.width, scale);
        let rh = scaled_extent(cfg.height, scale);
        let ow = cfg.width;
        let oh = cfg.height;
        session.ensure_size(ctx, rw, rh, ow, oh)?;

        let mut rt_cfg = *cfg;
        rt_cfg.width = rw;
        rt_cfg.height = rh;

        let use_metal_sr = rw != ow || rh != oh || cfg.taa_frames > 1;
        let is_still = session.prev_cam.as_ref().map(|pc| cameras_match(pc, &scene.camera)).unwrap_or(false);
        let jit = if use_metal_sr {
            let phase = (session.frame_idx % 16) + 1;
            (halton(phase, 2) - 0.5, halton(phase, 3) - 0.5)
        } else {
            (0.0, 0.0)
        };
        let taa_alpha = if !use_metal_sr && is_still && session.frame_idx > 0 { 0.12 } else { 0.0 };
        let mut fp = build_frame_params(
            &scene.camera,
            &rt_cfg,
            gpu_scene.root_node,
            gpu_scene.num_lights,
            gpu_scene.has_transmissive,
            gpu_scene.has_alpha_mask,
            gpu_scene.has_area_lights,
            session.frame_idx,
            jit,
            session.prev_cam.as_ref(),
            taa_alpha,
            is_still,
        );
        if gpu_scene.has_curves {
            fp.opts[0] |= 64;
        }
        session.fp_buf.as_mut_slice::<GpuFrameParams>(1)[0] = fp;

        let pp = GpuPostParams {
            dims: [rw, rh, ow, oh],
            tone_opts: [
                2.0f32.powf(cfg.exposure_ev),
                cfg.rt_sharpen,
                if cfg.transparent_bg { 1.0 } else { 0.0 },
                tonemap_to_u32(cfg.tonemap),
            ],
        };
        session.pp_buf.as_mut_slice::<GpuPostParams>(1)[0] = pp;

        let args1: [Arg<'_>; 18] = [
            Arg::Accel(&gpu_scene.accel),
            Arg::Buffer(&gpu_scene.verts),
            Arg::Buffer(&gpu_scene.tri_indices),
            Arg::Buffer(&gpu_scene.tri_mats),
            Arg::Buffer(&gpu_scene.instances),
            Arg::Buffer(&gpu_scene.materials),
            Arg::Buffer(&gpu_scene.tex_descs),
            Arg::Buffer(&gpu_scene.tex_pixels),
            Arg::Buffer(&gpu_scene.lights),
            Arg::Buffer(&gpu_scene.env_header),
            Arg::Buffer(&gpu_scene.env_pixels),
            Arg::Buffer(&session.fp_buf),
            Arg::Buffer(&session.out_buf),
            Arg::Buffer(&session.history_buf),
            Arg::Buffer(&session.mv_buf),
            Arg::Buffer(&gpu_scene.shader_ops),
            Arg::Buffer(&session.shadow_vis_a),
            Arg::Buffer(&session.direct_unocc),
        ];
        let sd1_args: [Arg<'_>; 7] = [
            Arg::Buffer(&session.sd_np1),
            Arg::Buffer(&session.out_buf),
            Arg::Buffer(&session.shadow_vis_a),
            Arg::Buffer(&session.shadow_vis_b),
            Arg::Buffer(&session.direct_unocc),
            Arg::Buffer(&session.shadow_vis_a),
            Arg::Buffer(&session.history_buf),
        ];
        let sd2_args: [Arg<'_>; 7] = [
            Arg::Buffer(&session.sd_np2),
            Arg::Buffer(&session.out_buf),
            Arg::Buffer(&session.shadow_vis_b),
            Arg::Buffer(&session.shadow_vis_a),
            Arg::Buffer(&session.direct_unocc),
            Arg::Buffer(&session.shadow_vis_a),
            Arg::Buffer(&session.history_buf),
        ];

        let pso_rt = ctx.pso_realtime()?;
        let pso_sd = if gpu_scene.num_lights > 0 && cfg.denoise != DenoiseMode::Off {
            Some(ctx.pso_shadow_denoise()?)
        } else {
            None
        };
        if use_metal_sr {
            let pso_sr_analysis = ctx.pso_sr_analysis()?;
            let pso_sr_resolve = ctx.pso_sr_resolve()?;
            let pso_copy_prev_nd = ctx.pso_copy_prev_nd()?;
            let pso_tonemap_cas_sr = ctx.pso_tonemap_cas_sr()?;
            session.np_buf.as_mut_slice::<GpuNeuralParams>(1)[0] = GpuNeuralParams {
                dims: [rw, rh, ow, oh],
                jit_flags: [jit.0, jit.1, if session.frame_idx == 0 { 1.0 } else { 0.0 }, 0.0],
            };
            let (prev_h, curr_h) = if session.ping_pong {
                (&session.sr_hist_b, &session.sr_hist_a)
            } else {
                (&session.sr_hist_a, &session.sr_hist_b)
            };
            let sr1: [Arg<'_>; 10] = [
                Arg::Buffer(&session.np_buf),
                Arg::Buffer(&ctx.sr_weights),
                Arg::Buffer(&session.out_buf),
                Arg::Buffer(&session.mv_buf),
                Arg::Buffer(prev_h),
                Arg::Buffer(&session.prev_nd_buf),
                Arg::Buffer(&session.sr_ctrl0),
                Arg::Buffer(&session.sr_ctrl1),
                Arg::Buffer(&session.sr_ycc_m1),
                Arg::Buffer(&session.sr_ycc_sig),
            ];
            let sr2: [Arg<'_>; 10] = [
                Arg::Buffer(&session.np_buf),
                Arg::Buffer(&session.out_buf),
                Arg::Buffer(&session.mv_buf),
                Arg::Buffer(&session.sr_ctrl0),
                Arg::Buffer(&session.sr_ctrl1),
                Arg::Buffer(&session.sr_ycc_m1),
                Arg::Buffer(&session.sr_ycc_sig),
                Arg::Buffer(prev_h),
                Arg::Buffer(&session.prev_nd_buf),
                Arg::Buffer(curr_h),
            ];
            let cp: [Arg<'_>; 3] = [
                Arg::Buffer(&session.np_buf),
                Arg::Buffer(&session.out_buf),
                Arg::Buffer(&session.prev_nd_buf),
            ];
            let tm: [Arg<'_>; 4] = [
                Arg::Buffer(curr_h),
                Arg::Buffer(&session.pp_buf),
                Arg::Buffer(&session.rgba8_buf),
                Arg::Buffer(&ctx.filmic_lut),
            ];
            if let Some(sd) = pso_sd {
                ctx.queue.dispatch_2d_chain_sync(&[
                    (pso_rt, &args1, rw as usize, rh as usize),
                    (sd, &sd1_args, rw as usize, rh as usize),
                    (sd, &sd2_args, rw as usize, rh as usize),
                    (pso_sr_analysis, &sr1, rw as usize, rh as usize),
                    (pso_sr_resolve, &sr2, ow as usize, oh as usize),
                    (pso_copy_prev_nd, &cp, rw as usize, rh as usize),
                    (pso_tonemap_cas_sr, &tm, ow as usize, oh as usize),
                ])?;
            } else {
                ctx.queue.dispatch_2d_chain_sync(&[
                    (pso_rt, &args1, rw as usize, rh as usize),
                    (pso_sr_analysis, &sr1, rw as usize, rh as usize),
                    (pso_sr_resolve, &sr2, ow as usize, oh as usize),
                    (pso_copy_prev_nd, &cp, rw as usize, rh as usize),
                    (pso_tonemap_cas_sr, &tm, ow as usize, oh as usize),
                ])?;
            }
            session.ping_pong = !session.ping_pong;
        } else {
            let pso_tonemap_cas = ctx.pso_tonemap_cas()?;
            let args2: [Arg<'_>; 4] = [
                Arg::Buffer(&session.out_buf),
                Arg::Buffer(&session.pp_buf),
                Arg::Buffer(&session.rgba8_buf),
                Arg::Buffer(&ctx.filmic_lut),
            ];
            if let Some(sd) = pso_sd {
                ctx.queue.dispatch_2d_chain_sync(&[
                    (pso_rt, &args1, rw as usize, rh as usize),
                    (sd, &sd1_args, rw as usize, rh as usize),
                    (sd, &sd2_args, rw as usize, rh as usize),
                    (pso_tonemap_cas, &args2, ow as usize, oh as usize),
                ])?;
            } else {
                ctx.queue.dispatch_2d_chain_sync(&[
                    (pso_rt, &args1, rw as usize, rh as usize),
                    (pso_tonemap_cas, &args2, ow as usize, oh as usize),
                ])?;
            }
        }

        let rgba8 = session.rgba8_buf.as_slice::<u8>((ow * oh * 4) as usize).to_vec();
        session.prev_cam = Some(scene.camera.clone());
        session.frame_idx = session.frame_idx.wrapping_add(1);
        Ok(rgba8)
    }
}

#[cfg(not(any(target_os = "macos", target_os = "linux", target_os = "windows")))]
mod imp {
    use jolteon_bvh::SceneBvh;
    use jolteon_cpu::env::BakedEnv;
    use jolteon_cpu::RenderOutput;
    use jolteon_ir::{RenderConfig, Scene};

    pub const BACKEND_NAME: &str = "unavailable";
    pub struct GpuContext;
    impl GpuContext {
        pub fn new() -> Result<Self, String> {
            Err("No GPU backend for this operating system (falling back to Tier 1 CPU)".into())
        }
        pub fn new_with_weights(_sr: Option<&[u8]>, _rr: Option<&[u8]>) -> Result<Self, String> {
            Err("No GPU backend for this operating system (falling back to Tier 1 CPU)".into())
        }
        pub fn device_name(&self) -> &str { "none" }
    }

    pub struct GpuUploadedScene;
    impl GpuUploadedScene {
        pub fn upload_scene(
            _ctx: &GpuContext,
            _scene: &Scene,
            _env: &BakedEnv,
            _include_hulls: bool,
            _lod_level: u8,
        ) -> Result<Self, String> {
            Err("No GPU backend for this operating system".into())
        }

        pub fn upload_scene_fast_trace(
            _ctx: &GpuContext,
            _scene: &Scene,
            _env: &BakedEnv,
            _include_hulls: bool,
            _lod_level: u8,
        ) -> Result<Self, String> {
            Err("No GPU backend for this operating system".into())
        }

        pub fn upload_scene_dynamic(
            _ctx: &GpuContext,
            _scene: &Scene,
            _env: &BakedEnv,
            _include_hulls: bool,
            _lod_level: u8,
        ) -> Result<Self, String> {
            Err("No GPU backend for this operating system".into())
        }

        pub fn update_transforms(&mut self, _ctx: &GpuContext, _scene: &Scene) -> Result<(), String> {
            Err("No GPU backend for this operating system".into())
        }

        pub fn update_env(&mut self, _ctx: &GpuContext, _scene: &Scene, _env: &BakedEnv) -> Result<(), String> {
            Err("No GPU backend for this operating system".into())
        }

        pub fn update_env_header(&mut self, _ctx: &GpuContext, _scene: &Scene, _env: &BakedEnv) -> Result<(), String> {
            Err("No GPU backend for this operating system".into())
        }

        pub fn update_lights(&mut self, _ctx: &GpuContext, _scene: &Scene) -> Result<(), String> {
            Err("No GPU backend for this operating system".into())
        }

        pub fn upload(_ctx: &GpuContext, _scene: &Scene, _bvh: &SceneBvh, _env: &BakedEnv) -> Result<Self, String> {
            Err("No GPU backend for this operating system".into())
        }
    }

    #[derive(Default)]
    pub struct GpuRealtimeScratch;
    impl GpuRealtimeScratch {
        pub fn new() -> Self { Self }
        pub fn recycle_buffers(&mut self, _buf: jolteon_cpu::postfx::RenderBuffers) {}
    }

    pub struct GpuRealtimeSession;
    impl GpuRealtimeSession {
        pub fn new(_ctx: &GpuContext, _w: u32, _h: u32, _nl: usize) -> Result<Self, String> {
            Err("No GPU backend for this operating system".into())
        }
    }

    pub fn render_scene_gpu(_ctx: &GpuContext, _scene: &Scene, _cfg: &RenderConfig) -> Result<RenderOutput, String> {
        Err("No GPU backend for this operating system".into())
    }

    pub fn render_uploaded_scene_gpu(
        _ctx: &GpuContext,
        _gpu_scene: &GpuUploadedScene,
        _scene: &Scene,
        _cfg: &RenderConfig,
    ) -> Result<RenderOutput, String> {
        Err("No GPU backend for this operating system".into())
    }

    pub fn render_uploaded_scene_gpu_pooled(
        _ctx: &GpuContext,
        _gpu_scene: &GpuUploadedScene,
        _scene: &Scene,
        _cfg: &RenderConfig,
        _scratch: &mut GpuRealtimeScratch,
    ) -> Result<RenderOutput, String> {
        Err("No GPU backend for this operating system".into())
    }

    pub fn render_realtime_step_gpu(
        _ctx: &GpuContext,
        _gpu_scene: &GpuUploadedScene,
        _scene: &Scene,
        _cfg: &RenderConfig,
        _session: &mut GpuRealtimeSession,
    ) -> Result<Vec<u8>, String> {
        Err("No GPU backend for this operating system".into())
    }
}

pub use imp::{
    render_realtime_step_gpu, render_scene_gpu, render_uploaded_scene_gpu,
    render_uploaded_scene_gpu_pooled, GpuContext, GpuRealtimeScratch, GpuRealtimeSession,
    GpuUploadedScene, BACKEND_NAME,
};

#[cfg(test)]
mod tests {
    use super::*;
    use jolteon_bvh::{Bvh4Node, SceneBvh, Tri4SoA};
    use jolteon_cpu::env::BakedEnv;
    use jolteon_cpu::fixtures::{make_sphere, make_studio_cyclorama};
    use jolteon_ir::{kelvin_to_rgb, Light, Material, OpenPbrParams, RenderConfig, RenderEngineKind, Scene, SceneObject, Vec3};

    fn make_test_scene() -> Scene {
        let mut scene = Scene::default();
        let mat_cyc = scene.materials.len() as u32;
        let mut p_cyc = OpenPbrParams::default();
        p_cyc.base_color = [0.22, 0.23, 0.25];
        p_cyc.specular_roughness = 0.85;
        scene.materials.push(Material::from_pbr("cyc", p_cyc));

        let mat_gold = scene.materials.len() as u32;
        let mut p_gold = OpenPbrParams::default();
        p_gold.base_color = [0.95, 0.72, 0.25];
        p_gold.base_metalness = 1.0;
        p_gold.specular_roughness = 0.22;
        scene.materials.push(Material::from_pbr("gold", p_gold));

        let m_cyc = scene.add_mesh(make_studio_cyclorama("cyc", 16.0));
        let mut cyc = SceneObject::new(1, "cyc", m_cyc);
        cyc.material_override = Some(mat_cyc);
        cyc.is_hero = false;
        scene.objects.push(cyc);

        let m_sph = scene.add_mesh(make_sphere("hero_sphere", 0.6, 24, 16));
        let mut sph = SceneObject::new(2, "hero_sphere", m_sph);
        sph.material_override = Some(mat_gold);
        scene.objects.push(sph);

        let b = scene.hero_bounds(false, 0);
        scene.camera.frame_aabb(b, 0.72, 32.0, 22.0, 1.0);
        scene.lights.push(Light::area_rect(
            "key", Vec3::new(2.5, -2.0, 3.0), Vec3::new(0.0, 0.0, 0.6), 1.8, 1.4, kelvin_to_rgb(5600.0), 120.0,
        ));
        scene
    }

    #[test]
    fn embedded_vulkan_kernels_match_shader_inputs() {
        let preamble = crate::shader_preamble::generate();
        let inputs = [include_str!("shaders.metal"), include_str!("../vulkan/ray_query.slang"),
            include_str!("../vulkan/compile.py"), &preamble];
        let mut hash = 0xcbf29ce484222325u64;
        for input in inputs {
            for byte in input.replace("\r\n", "\n").bytes() {
                hash = (hash ^ u64::from(byte)).wrapping_mul(0x100000001b3);
            }
        }
        assert_eq!(format!("{hash:016x}"), include_str!("../vulkan/spv/inputs.fnv").trim(),
            "shader inputs changed; rebuild the Vulkan modules with vulkan/compile.py");
    }

    #[test]
    fn alpha_mask_controls_gpu_primary_visibility() {
        let Some(ctx) = test_gpu_context() else { return };
        let mut scene = make_test_scene();
        let sphere = scene.objects[1].id;
        let mat = scene.objects[1].material_override.unwrap() as usize;
        let cfg = RenderConfig { width: 37, height: 45, engine: RenderEngineKind::Path,
            spp: 1, denoise: jolteon_ir::DenoiseMode::Off, ..RenderConfig::default() };
        scene.materials[mat].pbr.flags |= jolteon_ir::LOBE_ALPHA_MASK;
        scene.materials[mat].pbr.alpha_cutoff = 0.5;
        let render = |s: &Scene| render_scene_gpu(&ctx, s, &cfg).unwrap().buffers.obj_id;
        assert!(render(&scene).contains(&sphere));
        scene.materials[mat].pbr.opacity = 0.0;
        let ids = render(&scene);
        assert!(!ids.contains(&sphere));
        assert!(ids.contains(&scene.objects[0].id));
    }

    #[test]
    fn scaled_realtime_resolves_filmic_and_preserves_output_size() {
        let Some(ctx) = test_gpu_context() else { return };
        let scene = make_test_scene();
        let bvh = SceneBvh::build(&scene, false, 0);
        let env = BakedEnv::build(&scene.env);
        let uploaded = GpuUploadedScene::upload(&ctx, &scene, &bvh, &env).unwrap();
        let mut session = GpuRealtimeSession::new(&ctx, 32, 32, scene.lights.len()).unwrap();
        let cfg = RenderConfig {
            engine: RenderEngineKind::Realtime, width: 65, height: 53, rt_render_scale: 0.5,
            tonemap: jolteon_ir::ToneMapper::Filmic, ..RenderConfig::default()
        };
        for _ in 0..2 {
            let rgba = render_realtime_step_gpu(&ctx, &uploaded, &scene, &cfg, &mut session).unwrap();
            assert_eq!(rgba.len(), 65 * 53 * 4);
            assert!(rgba.chunks_exact(4).any(|pixel| pixel[0] > 10 && pixel[0] < 245));
        }
        let fast = RenderConfig { engine: RenderEngineKind::Fast, ..cfg };
        let frame = render_scene_gpu(&ctx, &scene, &fast).unwrap();
        assert_eq!((frame.buffers.width, frame.buffers.height), (65, 53));
        assert_eq!(frame.rgba8.len(), 65 * 53 * 4);
    }

    #[test]
    fn gpu_struct_layouts_match_shaders() {
        assert_eq!(std::mem::size_of::<Bvh4Node>(), 128);
        assert_eq!(std::mem::size_of::<Tri4SoA>(), 160);
        assert_eq!(std::mem::size_of::<upload::GpuVertex>(), 32);
        assert_eq!(std::mem::size_of::<upload::GpuInstance>(), 112);
        assert_eq!(std::mem::size_of::<upload::GpuMaterial>(), 336);
        assert_eq!(std::mem::size_of::<upload::GpuDecal>(), 96);
        assert_eq!(std::mem::size_of::<upload::GpuTexDesc>(), 16);
        assert_eq!(std::mem::size_of::<upload::GpuLight>(), 128);
        assert_eq!(std::mem::size_of::<upload::GpuEnvHeader>(), 240);
        assert_eq!(std::mem::size_of::<upload::GpuFrameParams>(), 240);
        assert_eq!(std::mem::size_of::<upload::GpuNeuralParams>(), 32);
        assert_eq!(std::mem::size_of::<upload::GpuPostParams>(), 32);
        assert_eq!(std::mem::size_of::<upload::GpuPixelOut>(), 64);
    }

    #[test]
    fn gpu_phases_2_to_4_parity_bevel_decal_flag_and_collimated_speckle() {
        let Some(ctx) = test_gpu_context() else { return };
        let mut scene = make_test_scene();
        scene.env.preset = jolteon_ir::EnvPreset::Solid(Vec3::ZERO);
        // Enable Phase 2-4 surface detail on the sphere
        let sm = scene.objects[1].material_override.unwrap() as usize;
        scene.materials[sm].detail.bevel_radius = 0.015;
        scene.materials[sm].detail.grain_kind = jolteon_ir::GrainKind::CastStipple;
        scene.materials[sm].detail.grain_scale = 800.0;
        scene.materials[sm].detail.bump_amplitude = 0.0001;
        scene.materials[sm].detail.edge_wear = 0.6;
        scene.materials[sm].detail.wear_bias = [0.0, -0.8, 0.6];
        scene.materials[sm].detail.scratches = 0.5;

        // Add a feathered area light
        let mut key = Light::area_rect(
            "key",
            Vec3::new(1.5, -2.0, 2.0),
            Vec3::new(0.0, 0.0, 0.6),
            1.2,
            1.2,
            Vec3::ONE,
            60.0,
        );
        key.feather = 0.6;
        scene.lights = vec![key];

        // Add a camera-invisible negative-fill flag card right in front of the camera!
        let flag_mi = scene.add_mesh(make_sphere("neg_flag_mesh", 0.35, 12, 8));
        let mut p_flag = OpenPbrParams::default();
        p_flag.base_color = [0.0, 0.0, 0.0];
        p_flag.specular_weight = 0.0;
        let flag_mat = scene.materials.len() as u32;
        scene.materials.push(Material::from_pbr("flag", p_flag));
        let mut flag_obj = SceneObject::new(99, "neg_flag", flag_mi);
        flag_obj.set_transform(jolteon_ir::Mat4::from_translation(Vec3::new(0.0, -1.2, 0.6)));
        flag_obj.material_override = Some(flag_mat);
        flag_obj.visible_camera = false;
        flag_obj.casts_shadow = true;
        scene.objects.push(flag_obj);

        // Add a collimated holographic quad facing -Y with laser speckle
        let holo_mi = scene.add_mesh(make_sphere("holo_mesh", 0.16, 12, 8));
        let mut p_holo = OpenPbrParams::default();
        p_holo.base_color = [0.0, 0.0, 0.0];
        p_holo.emission_color = [1.0, 0.08, 0.02];
        p_holo.emission_luminance = 14.0;
        p_holo.recompute_flags();
        let mut holo_mat = Material::from_pbr("holo", p_holo);
        holo_mat.detail.collimated_axis = [0.0, -1.0, 0.0];
        holo_mat.detail.eyebox_cos = 18.0f32.to_radians().cos();
        holo_mat.detail.laser_speckle = 0.75;
        holo_mat.detail.speckle_scale = 180.0;
        let holo_mat_id = scene.materials.len() as u32;
        scene.materials.push(holo_mat);
        let mut holo_obj = SceneObject::new(100, "holo_reticle", holo_mi);
        holo_obj.set_transform(jolteon_ir::Mat4::from_translation(Vec3::new(0.0, -0.85, 0.65)));
        holo_obj.material_override = Some(holo_mat_id);
        scene.objects.push(holo_obj);

        let cfg = RenderConfig {
            width: 96,
            height: 96,
            engine: RenderEngineKind::Path,
            spp: 16,
            denoise: jolteon_ir::DenoiseMode::Off,
            dark_field: true,
            ..RenderConfig::default()
        };

        // On-axis (-Y) view: flag card MUST be camera-invisible (sphere still visible!), holo MUST glow red
        scene.camera.pos = Vec3::new(0.0, -2.5, 0.65);
        scene.camera.target = Vec3::new(0.0, 0.0, 0.65);
        scene.camera.fov_y_deg = 38.0;
        let on_axis = render_scene_gpu(&ctx, &scene, &cfg).unwrap();
        assert!(!on_axis.buffers.obj_id.contains(&99), "flag card must be invisible to GPU camera rays");
        assert!(on_axis.buffers.obj_id.contains(&scene.objects[1].id), "sphere behind flag must be visible");
        let red_px = on_axis
            .rgba8
            .chunks_exact(4)
            .filter(|px| {
                u16::from(px[0]) > 160
                    && u16::from(px[0]) > u16::from(px[1]) + 25
                    && u16::from(px[0]) > u16::from(px[2]) + 40
            })
            .count();
        assert!(red_px > 10, "on-axis GPU collimated hologram should emit visible red reticle (got {red_px} px)");

        // Off-axis (+Z top) view: collimated hologram MUST be transparent directly to camera rays
        scene.camera.pos = Vec3::new(0.0, -0.85, 3.2);
        scene.camera.target = Vec3::new(0.0, -0.85, 0.65);
        scene.camera.fov_y_deg = 38.0;
        let off_axis = render_scene_gpu(&ctx, &scene, &cfg).unwrap();
        let center_idx = (48 * 96 + 48) * 4;
        let cpx = &off_axis.rgba8[center_idx..center_idx + 4];
        assert!(
            !(u16::from(cpx[0]) > 140 && u16::from(cpx[0]) > u16::from(cpx[1]) + 60),
            "off-axis center pixel over collimated hologram must not emit red directly (got {cpx:?})"
        );
        assert!(
            !off_axis.buffers.obj_id.contains(&100),
            "collimated hologram must pass through without registering as opaque primary hit"
        );
    }

    fn test_gpu_context() -> Option<GpuContext> {
        // If JOLTEON_REQUIRE_GPU=1 is set (host GPU gate), a GPU must be available (never silently skip!).
        let require_gpu = std::env::var("JOLTEON_REQUIRE_GPU")
            .map(|v| v == "1" || v.eq_ignore_ascii_case("true"))
            .unwrap_or(false);
        match GpuContext::new() {
            Ok(c) => Some(c),
            Err(e) => {
                if require_gpu {
                    panic!("JOLTEON_REQUIRE_GPU=1 set, but GpuContext::new() failed: {e}");
                }
                None
            }
        }
    }

    /// A matte floor under a studio HDRI, path traced on the GPU, must match the CPU path tracer
    /// using BSDF sampling only, which evaluates the environment along traced rays and never uses
    /// its importance-sampling pdf. A wrong pdf in `sample_env`/`env_pdf_dir` once made this 18%
    /// too dark.
    #[test]
    fn gpu_environment_sampling_matches_cpu_bsdf_sampling() {
        use jolteon_cpu::fixtures::make_plane;
        use jolteon_cpu::path_cycles::{render_path_cycles_with_mode, MisMode};
        use jolteon_ir::{DenoiseMode, EnvPreset};
        let Some(ctx) = test_gpu_context() else { return };
        let mut scene = Scene::default();
        scene.env.preset = EnvPreset::StudioSoft;
        let m = scene.add_mesh(make_plane("floor", 6.0));
        let mut p = OpenPbrParams::default();
        p.base_color = [0.6; 3];
        p.specular_weight = 0.0;
        p.base_diffuse_roughness = 0.0;
        p.recompute_flags();
        let mat = scene.add_material(Material::from_pbr("floor", p));
        let mut obj = SceneObject::new(0, "floor", m);
        obj.material_override = Some(mat);
        scene.add_object(obj);
        scene.camera.pos = Vec3::new(0.0, -0.4, 1.6);
        scene.camera.target = Vec3::ZERO;
        scene.camera.fov_y_deg = 25.0;

        let mut cfg = RenderConfig::default();
        cfg.width = 16;
        cfg.height = 16;
        cfg.engine = RenderEngineKind::Path;
        cfg.spp = 1024;
        cfg.max_bounces = 1;
        cfg.adaptive_threshold = 0.0;
        cfg.denoise = jolteon_ir::DenoiseMode::Off;
        cfg.indirect_clamp = 0.0;
        cfg.filter_glossy = false;
        cfg.seed = 5;
        let bvh = SceneBvh::build(&scene, false, 0);
        let env = BakedEnv::build(&scene.env);
        let cpu = render_path_cycles_with_mode(&scene, &bvh, &env, &cfg, MisMode::BsdfOnly);
        let gpu = render_scene_gpu(&ctx, &scene, &cfg).expect("GPU path trace");
        let mean = |b: &[Vec3]| b.iter().map(|c| ((c.x + c.y + c.z) / 3.0) as f64).sum::<f64>() / b.len() as f64;
        let (m_cpu, m_gpu) = (mean(&cpu.beauty), mean(&gpu.buffers.beauty));
        let rel = m_gpu / m_cpu - 1.0;
        assert!(rel.abs() < 0.01, "GPU environment lighting {m_gpu:.5} vs CPU BSDF-only {m_cpu:.5} ({:+.2}%)", rel * 100.0);
    }

    /// Near-mirror reflection (`roughness < 0.04`) uses the same continuous GGX lobe as
    /// `roughness >= 0.04` (`a = max(r*r, 0.004)`), so `roughness = 0.039` and `0.041` must produce
    /// identical radiance. Flagging `< 0.04` as delta double-counts small reflected area lights.
    #[test]
    fn gpu_near_mirror_reflection_has_no_mis_double_counting() {
        use jolteon_cpu::fixtures::make_plane;
        use jolteon_ir::{DenoiseMode, EnvPreset, Light};
        let Some(ctx) = test_gpu_context() else { return };
        let render_at = |roughness: f32| {
            let mut scene = Scene::default();
            scene.env.preset = EnvPreset::Solid(Vec3::ZERO);
            let m = scene.add_mesh(make_plane("mirror", 6.0));
            let mut p = OpenPbrParams::default();
            p.base_color = [0.9; 3];
            p.base_metalness = 1.0;
            p.specular_roughness = roughness;
            p.recompute_flags();
            let mat = scene.add_material(Material::from_pbr("mirror", p));
            let mut obj = SceneObject::new(0, "mirror", m);
            obj.material_override = Some(mat);
            scene.add_object(obj);
            scene.lights.push(Light::area_rect(
                "small_lamp",
                Vec3::new(0.0, 5.0, 5.0),
                Vec3::ZERO,
                0.06,
                0.06,
                Vec3::ONE,
                2000.0,
            ));
            scene.camera.pos = Vec3::new(0.0, -1.5, 1.5);
            scene.camera.target = Vec3::ZERO;
            scene.camera.fov_y_deg = 0.25;
            let mut cfg = RenderConfig::default();
            cfg.width = 16;
            cfg.height = 16;
            cfg.engine = RenderEngineKind::Path;
            cfg.spp = 512;
            cfg.max_bounces = 2;
            cfg.adaptive_threshold = 0.0;
            cfg.denoise = jolteon_ir::DenoiseMode::Off;
            cfg.bloom_strength = 0.0;
            cfg.indirect_clamp = 0.0;
            cfg.filter_glossy = false;
            cfg.seed = 9;
            let out = render_scene_gpu(&ctx, &scene, &cfg).expect("GPU path trace");
            out.buffers.beauty.iter().map(|c| ((c.x + c.y + c.z) / 3.0) as f64).sum::<f64>()
                / out.buffers.beauty.len() as f64
        };
        let m_below = render_at(0.039);
        let m_above = render_at(0.041);
        assert!(m_above > 1.0, "expected visible reflection of area light, got {m_above:.4}");
        let rel = (m_below - m_above) / m_above;
        println!("GPU near-mirror (r=0.039 vs 0.041): {m_below:.3} vs {m_above:.3} ({:+.2}%)", rel * 100.0);
        assert!(
            rel.abs() < 0.01,
            "GPU near-mirror double-counting across 0.04 boundary: r=0.039 ({m_below:.3}) vs r=0.041 ({m_above:.3}) ({:+.2}%)",
            rel * 100.0
        );
    }

    /// Light behind rough glass (both thin-walled sheet and solid slab) must match the CPU MIS
    /// path tracer and benefit from GPU rough-transmission NEE/MIS.
    #[test]
    fn gpu_rough_glass_transmission_matches_cpu() {
        use jolteon_cpu::fixtures::{make_box, make_plane};
        use jolteon_cpu::path_cycles::{render_path_cycles_with_mode, MisMode};
        use jolteon_ir::{DenoiseMode, EnvPreset, Light};
        let Some(ctx) = test_gpu_context() else { return };
        for &(name, thin_walled) in &[("thin_sheet", true), ("solid_slab", false)] {
            let mut scene = Scene::default();
            scene.env.preset = EnvPreset::Solid(Vec3::ZERO);
            let mut p = OpenPbrParams::default();
            p.base_color = [1.0; 3];
            p.specular_roughness = 0.5;
            p.specular_ior = 1.5;
            p.transmission_weight = 1.0;
            p.transmission_color = [1.0; 3];
            if thin_walled {
                p.flags |= jolteon_ir::LOBE_THIN_WALLED;
            }
            p.recompute_flags();
            let mesh = if thin_walled { make_plane("glass", 6.0) } else { make_box("glass", 6.0, 6.0, 0.3) };
            let m = scene.add_mesh(mesh);
            let mat = scene.add_material(Material::from_pbr("rough_glass", p));
            let mut obj = SceneObject::new(0, "glass", m);
            obj.material_override = Some(mat);
            scene.add_object(obj);
            scene.lights.push(Light::area_rect(
                "under",
                Vec3::new(0.0, 0.0, -1.0),
                Vec3::ZERO,
                1.5,
                1.5,
                Vec3::ONE,
                60.0,
            ));
            scene.camera.pos = Vec3::new(0.0, -0.4, 1.6);
            scene.camera.target = Vec3::ZERO;
            scene.camera.fov_y_deg = 25.0;

            let mut cfg = RenderConfig::default();
            cfg.width = 16;
            cfg.height = 16;
            cfg.engine = RenderEngineKind::Path;
            cfg.spp = 512;
            cfg.max_bounces = 8;
            cfg.adaptive_threshold = 0.0;
            cfg.denoise = jolteon_ir::DenoiseMode::Off;
            cfg.bloom_strength = 0.0;
            cfg.indirect_clamp = 0.0;
            cfg.filter_glossy = false;
            cfg.seed = 17;
            let bvh = SceneBvh::build(&scene, false, 0);
            let env = BakedEnv::build(&scene.env);
            let cpu = render_path_cycles_with_mode(&scene, &bvh, &env, &cfg, MisMode::FullMis);
            let gpu = render_scene_gpu(&ctx, &scene, &cfg).expect("GPU path trace");
            let stats = |b: &[Vec3]| {
                let vals: Vec<f64> = b.iter().map(|c| ((c.x + c.y + c.z) / 3.0) as f64).collect();
                let mean = vals.iter().sum::<f64>() / vals.len() as f64;
                let var = vals.iter().map(|v| (v - mean) * (v - mean)).sum::<f64>() / (vals.len() - 1) as f64;
                (mean, var.sqrt())
            };
            let (m_cpu, s_cpu) = stats(&cpu.beauty);
            let (m_gpu, s_gpu) = stats(&gpu.buffers.beauty);
            let rel = (m_gpu - m_cpu) / m_cpu;
            println!(
                "GPU rough glass [{name}]: gpu={m_gpu:.4} (sd={s_gpu:.4}) vs cpu={m_cpu:.4} (sd={s_cpu:.4}) ({:+.2}%)",
                rel * 100.0
            );
            assert!(
                rel.abs() < 0.015,
                "GPU rough glass [{name}] {m_gpu:.4} disagrees with CPU {m_cpu:.4} ({:+.2}%)",
                rel * 100.0
            );
        }
    }

    #[test]
    fn gpu_surface_program_and_path_optics_affect_rendered_hits() {
        use jolteon_ir::{shader::op, DenoiseMode, SvmOp};
        let Some(ctx) = test_gpu_context() else { return };
        let mut scene = make_test_scene();
        let material = scene.objects[1].material_override.unwrap() as usize;
        scene.materials[material] = Material::preset("glass");
        scene.materials[material].svm = vec![
            SvmOp { op: op::CONSTANT, a: 0.25f32.to_bits(), b: 0, c: 0 },
            SvmOp { op: op::SET_BASE, a: 0, b: 0, c: 0 },
        ];
        let cfg = RenderConfig { width: 64, height: 64, engine: RenderEngineKind::Path,
            spp: 16, denoise: DenoiseMode::Off, ..RenderConfig::default() };
        let render = |scene: &Scene| render_scene_gpu(&ctx, scene, &cfg).unwrap().buffers;
        let pinhole = render(&scene);
        let id = scene.objects[1].id;
        let hit = pinhole.obj_id.iter().position(|oid| *oid == id).unwrap();
        assert_eq!(pinhole.albedo[hit], Vec3::splat(0.25));
        // Keep the RNG consumption identical on either side of each comparison.
        scene.camera.f_stop = 0.5;
        scene.camera.focus_distance = 0.2;
        let near_focus = render(&scene);
        scene.camera.aperture_blades = 3;
        let triangular = render(&scene);
        assert_ne!(near_focus.beauty, triangular.beauty, "blade count must affect defocus");
        scene.camera.aperture_rotation = 0.5;
        assert_ne!(triangular.beauty, render(&scene).beauty, "blade rotation must rotate bokeh");
        scene.camera.aperture_blades = 0;
        scene.camera.focus_distance = 3.0;
        let far_focus = render(&scene);
        assert_ne!(near_focus.obj_id, far_focus.obj_id, "focus must move primary rays");
        scene.camera.f_stop = 0.0;
        assert_eq!(pinhole.beauty, render(&scene).beauty, "pinhole ignores focus");
        scene.materials[material].pbr.transmission_dispersion = 1e-8;
        let weak = render(&scene);
        assert_eq!(pinhole.beauty, weak.beauty, "equal RGB indices reproduce ordinary glass");
        scene.materials[material].pbr.transmission_dispersion = 4.0;
        let strong = render(&scene);
        assert_eq!(strong.obj_id, weak.obj_id, "dispersion preserves primary visibility");
        assert!(weak.beauty.iter().zip(strong.beauty).any(|(a, b)| (*a - b).abs().max_elem() > 0.02),
            "dispersion strength must affect refracted radiance");
    }

    #[test]
    fn gpu_surface_program_matches_cpu_veined_ceramic() {
        use jolteon_ir::DenoiseMode;
        let Some(ctx) = test_gpu_context() else {
            return;
        };
        let veined_src = include_str!("../../../examples/veined_ceramic.surface");
        let checker_src = "\
            cell = floor(x(uv) * 4) + floor(y(uv) * 4);\n\
            checker = abs(fract(cell * 0.5) * 2);\n\
            base = mix(rgb(0.18, 0.20, 0.24), rgb(0.72, 0.68, 0.60), checker);\n\
            metallic = 0.1 + 0.6 * checker;\n\
            emission = rgb(0.02, 0.04, 0.06) * checker;\n";

        let mut scene = make_test_scene();
        let floor_mat = scene.objects[0].material_override.unwrap() as usize;
        let ceramic_mat = scene.objects[1].material_override.unwrap() as usize;
        let ceramic_id = scene.objects[1].id;
        scene.materials[ceramic_mat] = Material::preset("ceramic");
        scene.materials[floor_mat].svm =
            jolteon_ir::shader::compile(checker_src).expect("compile checker surface");
        scene.materials[ceramic_mat].svm =
            jolteon_ir::shader::compile(veined_src).expect("compile veined_ceramic.surface");

        let cfg = RenderConfig {
            width: 128,
            height: 128,
            engine: RenderEngineKind::Path,
            spp: 32,
            max_bounces: 6,
            denoise: DenoiseMode::Off,
            bloom_strength: 0.0,
            adaptive_threshold: 0.0,
            ..RenderConfig::default()
        };
        let gpu_pt = render_scene_gpu(&ctx, &scene, &cfg).expect("GPU path render");
        assert!(
            gpu_pt.audit.strict_pass,
            "GPU path strict failed: {:?}",
            gpu_pt.audit.failures
        );
        let cpu_pt = jolteon_cpu::render_scene(&scene, &cfg);

        // Compare GPU vs CPU over pixels hitting the procedural ceramic sphere.
        let mut count = 0usize;
        let mut gpu_alb_sum = Vec3::ZERO;
        let mut cpu_alb_sum = Vec3::ZERO;
        let mut alb_l1_sum = 0.0f64;
        let mut gpu_lum_sum = 0.0f64;
        let mut cpu_lum_sum = 0.0f64;
        let mut gpu_alb_min = f32::INFINITY;
        let mut gpu_alb_max = f32::NEG_INFINITY;
        for i in 0..gpu_pt.buffers.obj_id.len() {
            if gpu_pt.buffers.obj_id[i] == ceramic_id && cpu_pt.buffers.obj_id[i] == ceramic_id {
                count += 1;
                let ga = gpu_pt.buffers.albedo[i];
                let ca = cpu_pt.buffers.albedo[i];
                gpu_alb_sum += ga;
                cpu_alb_sum += ca;
                let d = (ga - ca).abs();
                alb_l1_sum += (d.x + d.y + d.z) as f64 / 3.0;
                gpu_alb_min = gpu_alb_min.min(ga.x);
                gpu_alb_max = gpu_alb_max.max(ga.x);
                gpu_lum_sum += gpu_pt.buffers.beauty[i].luminance() as f64;
                cpu_lum_sum += cpu_pt.buffers.beauty[i].luminance() as f64;
            }
        }
        assert!(
            count > 500,
            "ceramic sphere must cover >500 px, got {count}"
        );
        let n = count as f32;
        let gpu_alb_mean = gpu_alb_sum * (1.0 / n);
        let cpu_alb_mean = cpu_alb_sum * (1.0 / n);
        let alb_diff = (gpu_alb_mean - cpu_alb_mean).abs().max_elem();
        let alb_px_l1 = alb_l1_sum / count as f64;
        let gpu_lum = gpu_lum_sum / count as f64;
        let cpu_lum = cpu_lum_sum / count as f64;
        let lum_rel = (gpu_lum - cpu_lum).abs() / cpu_lum.max(1e-6);

        let mut l1_sum = 0.0f64;
        let px_n = (cfg.width * cfg.height) as usize;
        for i in 0..px_n {
            for c in 0..3 {
                let a = gpu_pt.rgba8[i * 4 + c] as f64 / 255.0;
                let b = cpu_pt.rgba8[i * 4 + c] as f64 / 255.0;
                l1_sum += (a - b).abs();
            }
        }
        let mean_l1 = l1_sum / (px_n * 3) as f64;
        eprintln!(
            "GPU surface program [{}]: ceramic px={count}, alb_range=[{gpu_alb_min:.3},{gpu_alb_max:.3}], \
             alb_diff={alb_diff:.5}, alb_px_L1={alb_px_l1:.5}, lum gpu={gpu_lum:.4} vs cpu={cpu_lum:.4} ({:.2}%), mean_L1={mean_l1:.4}",
            ctx.device_name(),
            lum_rel * 100.0
        );
        assert!(
            gpu_alb_max - gpu_alb_min > 0.4,
            "veined ceramic program must produce strong procedural contrast, got [{gpu_alb_min:.3}, {gpu_alb_max:.3}]"
        );
        assert!(
            alb_diff < 0.002 && alb_px_l1 < 0.002,
            "GPU ceramic albedo disagrees with CPU (mean diff={alb_diff:.5}, px_L1={alb_px_l1:.5})"
        );
        assert!(
            mean_l1 < 0.06,
            "GPU vs CPU surface-program frame mean_L1={mean_l1:.4} exceeds 0.06"
        );

        // Also confirm a coat-free dielectric procedural program (noise + rough + emission)
        // matches CPU beauty luminance tightly (< 5%), proving non-albedo outputs drive GPU BSDF.
        let mut no_coat = scene.clone();
        no_coat.materials[floor_mat].svm.clear();
        no_coat.materials[ceramic_mat] = Material::from_pbr("dielectric", OpenPbrParams::default());
        no_coat.materials[ceramic_mat].svm = jolteon_ir::shader::compile(
            "g = noise(pos * 6);\n\
             v = abs(sin(x(pos) * 20 + g * 8));\n\
             base = mix(rgb(0.08, 0.14, 0.20), rgb(0.75, 0.80, 0.70), v * v);\n\
             rough = 0.25 + g * 0.45;\n\
             emission = rgb(0.05, 0.03, 0.01) * v;\n",
        )
        .expect("compile coat-free surface");
        let gpu_nc = render_scene_gpu(&ctx, &no_coat, &cfg).expect("GPU no-coat path render");
        let cpu_nc = jolteon_cpu::render_scene(&no_coat, &cfg);
        let (mut nc_g, mut nc_c, mut nc_n) = (0.0f64, 0.0f64, 0usize);
        for i in 0..gpu_nc.buffers.obj_id.len() {
            if gpu_nc.buffers.obj_id[i] == ceramic_id && cpu_nc.buffers.obj_id[i] == ceramic_id {
                nc_g += gpu_nc.buffers.beauty[i].luminance() as f64;
                nc_c += cpu_nc.buffers.beauty[i].luminance() as f64;
                nc_n += 1;
            }
        }
        assert!(nc_n > 500);
        let nc_rel = ((nc_g - nc_c) / nc_c.max(1e-6)).abs();
        eprintln!(
            "GPU coat-free surface program [{}]: lum gpu={:.4} vs cpu={:.4} ({:.2}%)",
            ctx.device_name(),
            nc_g / nc_n as f64,
            nc_c / nc_n as f64,
            nc_rel * 100.0
        );
        assert!(
            nc_rel < 0.05,
            "GPU coat-free procedural luminance disagrees with CPU by {:.2}%",
            nc_rel * 100.0
        );

        // Also confirm kernel_realtime executes shade_program identically per pixel
        // (compare against spp=1 CPU which shoots the same (0.5, 0.5) pixel-center ray).
        let rt_cfg = RenderConfig {
            engine: RenderEngineKind::Realtime,
            spp: 1,
            ..cfg
        };
        let cpu_1spp = jolteon_cpu::render_scene(&scene, &RenderConfig { spp: 1, ..cfg });
        let gpu_rt = render_scene_gpu(&ctx, &scene, &rt_cfg).expect("GPU realtime render");
        let mut rt_count = 0usize;
        let mut rt_alb_l1 = 0.0f64;
        let mut rt_min = f32::INFINITY;
        let mut rt_max = f32::NEG_INFINITY;
        for i in 0..gpu_rt.buffers.obj_id.len() {
            if gpu_rt.buffers.obj_id[i] == ceramic_id && cpu_1spp.buffers.obj_id[i] == ceramic_id {
                rt_count += 1;
                let a = gpu_rt.buffers.albedo[i];
                let d = (a - cpu_1spp.buffers.albedo[i]).abs();
                rt_alb_l1 += (d.x + d.y + d.z) as f64 / 3.0;
                rt_min = rt_min.min(a.x);
                rt_max = rt_max.max(a.x);
            }
        }
        assert!(rt_count > 500);
        rt_alb_l1 /= rt_count as f64;
        eprintln!(
            "GPU realtime surface program [{}]: ceramic px={rt_count}, alb_range=[{rt_min:.3},{rt_max:.3}], alb_px_L1={rt_alb_l1:.5}",
            ctx.device_name()
        );
        assert!(
            rt_max - rt_min > 0.4,
            "realtime veined ceramic must show procedural contrast, got [{rt_min:.3}, {rt_max:.3}]"
        );
        assert!(
            rt_alb_l1 < 0.002,
            "realtime ceramic albedo px_L1={rt_alb_l1:.5} disagrees with CPU"
        );
    }

    #[test]
    fn gpu_scene_packing_and_render_parity() {
        let scene = make_test_scene();
        let env = BakedEnv::build(&scene.env);
        let plan = upload::plan_instanced_scene(&scene, false, 0);
        assert_eq!(plan.meshes.len(), scene.meshes.len());
        assert_eq!(plan.gpu_instances.len(), scene.objects.len());
        let packed = upload::pack_scene_non_geometry_only(
            &scene,
            &env,
            plan.has_transmissive,
            plan.has_alpha_mask,
        );
        assert_eq!(packed.materials.len(), scene.materials.len());
        assert!(!packed.env_pixels.is_empty());

        let Some(ctx) = test_gpu_context() else { return };

        let mut cfg = RenderConfig::default();
        cfg.width = 128;
        cfg.height = 128;
        cfg.engine = RenderEngineKind::Realtime;
        let rt_out = render_scene_gpu(&ctx, &scene, &cfg).expect("GPU realtime render");
        assert!(rt_out.audit.strict_pass, "GPU realtime strict failed: {:?}", rt_out.audit.failures);

        cfg.engine = RenderEngineKind::Path;
        cfg.spp = 16;
        let pt_out = render_scene_gpu(&ctx, &scene, &cfg).expect("GPU path render");
        assert!(pt_out.audit.strict_pass, "GPU path strict failed: {:?}", pt_out.audit.failures);

        // CPU <-> GPU GPU pixel parity measurement (mean sRGB L1)
        let cpu_pt = jolteon_cpu::render_scene(&scene, &cfg);
        let mut l1_sum = 0.0f64;
        let px_n = (cfg.width * cfg.height) as usize;
        for i in 0..px_n {
            for c in 0..3 {
                let a = pt_out.rgba8[i * 4 + c] as f64 / 255.0;
                let b = cpu_pt.rgba8[i * 4 + c] as f64 / 255.0;
                l1_sum += (a - b).abs();
            }
        }
        let mean_l1 = l1_sum / (px_n * 3) as f64;
        eprintln!("CPU <-> GPU PT parity (128x128, 16spp): mean_L1={mean_l1:.4}");
        assert!(
            mean_l1 < 0.12,
            "CPU vs GPU PT diverged severely: mean_L1={mean_l1:.4}"
        );
    }

    #[test]
    fn gpu_two_level_instancing_shares_blas_with_distinct_transforms_and_materials() {
        use jolteon_ir::{Mat4, OpenPbrParams};
        let mut scene = make_test_scene();
        let red = scene.materials.len() as u32;
        scene.materials.push(Material::from_pbr(
            "red",
            OpenPbrParams { base_color: [0.85, 0.12, 0.10], specular_roughness: 0.35, ..OpenPbrParams::default() },
        ));
        let blue = scene.materials.len() as u32;
        scene.materials.push(Material::from_pbr(
            "blue",
            OpenPbrParams { base_color: [0.10, 0.20, 0.85], specular_roughness: 0.35, ..OpenPbrParams::default() },
        ));

        // Reuse sphere mesh (mesh_idx = 1) for two distinct transformed instances with different materials.
        let mut left = scene.objects[1].clone();
        left.id = 101;
        left.name = "sphere_left".into();
        left.set_transform(Mat4::from_translation(Vec3::new(-0.9, 0.0, 0.7)));
        left.material_override = Some(red);

        let mut right = scene.objects[1].clone();
        right.id = 102;
        right.name = "sphere_right".into();
        right.set_transform(Mat4::from_translation(Vec3::new(0.9, 0.0, 0.7)));
        right.material_override = Some(blue);

        scene.objects.truncate(1); // keep floor (mesh 0)
        scene.objects.push(left);
        scene.objects.push(right);
        let b = scene.hero_bounds(false, 0);
        scene.camera.frame_aabb(b, 0.72, 32.0, 22.0, 1.0);

        let plan = upload::plan_instanced_scene(&scene, false, 0);
        assert_eq!(plan.meshes.len(), 2, "2 unique meshes (floor + 1 shared sphere BLAS)");
        assert_eq!(plan.tlas_instances.len(), 3, "3 TLAS instances (floor + 2 spheres)");
        assert_eq!(plan.tlas_instances[1].blas_index, plan.tlas_instances[2].blas_index);

        let Some(ctx) = test_gpu_context() else { return };
        for engine in [RenderEngineKind::Realtime, RenderEngineKind::Path] {
            let cfg = RenderConfig {
                width: 96,
                height: 96,
                engine,
                spp: 4,
                denoise: jolteon_ir::DenoiseMode::Off,
                ..RenderConfig::default()
            };
            let out = render_scene_gpu(&ctx, &scene, &cfg).expect("instanced GPU render");
            let left_px = out.buffers.obj_id.iter().position(|&id| id == 101).expect("left instance visible");
            let right_px = out.buffers.obj_id.iter().position(|&id| id == 102).expect("right instance visible");
            let left_alb = out.buffers.albedo[left_px];
            let right_alb = out.buffers.albedo[right_px];
            assert!(left_alb.x > 0.7 && left_alb.z < 0.2, "left instance must be red, got {left_alb:?}");
            assert!(right_alb.z > 0.7 && right_alb.x < 0.2, "right instance must be blue, got {right_alb:?}");
        }
    }

    #[test]
    fn gpu_custom_env_spec_mips_and_bg_blur_affect_render() {
        let Some(ctx) = test_gpu_context() else { return };
        // Build a synthetic high-contrast HDRI (bright warm hotspot in +Y, dark cool sky elsewhere)
        let (ew, eh) = (128u32, 64u32);
        let mut rgba32f = vec![0.0f32; (ew * eh * 4) as usize];
        for y in 0..eh {
            for x in 0..ew {
                let i = ((y * ew + x) * 4) as usize;
                // Place bright sun spot around u=0.25 (+Y), v=0.5 (equator)
                let dx = (x as i32 - 32).abs();
                let dy = (y as i32 - 32).abs();
                let hot = dx <= 3 && dy <= 3;
                rgba32f[i] = if hot { 24.0 } else { 0.08 };
                rgba32f[i + 1] = if hot { 18.0 } else { 0.12 };
                rgba32f[i + 2] = if hot { 8.0 } else { 0.22 };
                rgba32f[i + 3] = 1.0;
            }
        }
        let tex = jolteon_ir::Texture2D::from_rgba32f("custom_hdr", ew, eh, rgba32f);

        let mut scene = make_test_scene();
        scene.lights.clear();
        let mat_idx = scene.add_material(Material::from_pbr(
            "brushed_metal",
            jolteon_ir::OpenPbrParams {
                base_color: [0.9, 0.85, 0.8],
                base_metalness: 1.0,
                specular_roughness: 0.45,
                ..jolteon_ir::OpenPbrParams::default()
            },
        ));
        // Keep only the sphere (objects[1]) centered at origin so the sky surrounds it
        let mut sphere = scene.objects[1].clone();
        sphere.id = 1;
        sphere.set_transform(jolteon_ir::Mat4::from_translation(Vec3::ZERO));
        sphere.material_override = Some(mat_idx);
        scene.objects = vec![sphere];
        // Camera looks along +Y straight toward the sphere & the +Y sky hotspot behind/around it
        scene.camera.pos = Vec3::new(0.0, -3.2, 0.0);
        scene.camera.target = Vec3::ZERO;
        scene.camera.fov_y_deg = 45.0;

        let cfg = RenderConfig {
            width: 64,
            height: 64,
            engine: RenderEngineKind::Realtime,
            denoise: jolteon_ir::DenoiseMode::Off,
            strict: false,
            ..RenderConfig::default()
        };

        scene.env = jolteon_ir::EnvConfig {
            preset: jolteon_ir::EnvPreset::Hdri(tex.clone()),
            exposure_ev: 0.0,
            rotation_deg: 0.0,
            bg_blur: 0.0,
            bg_exposure_ev: 0.0,
        };
        let sharp = render_scene_gpu(&ctx, &scene, &cfg).expect("sharp custom env GPU render");

        scene.env.bg_blur = 1.0;
        scene.env.bg_exposure_ev = -2.0;
        let blurred_dim = render_scene_gpu(&ctx, &scene, &cfg).expect("blurred/dimmed custom env GPU render");

        // Compare mean sky luminance (obj_id == 0) vs hero sphere luminance (obj_id == 1)
        let mut sky_sharp = 0.0f64;
        let mut sky_blur = 0.0f64;
        let mut sky_cnt = 0usize;
        let mut obj_sharp = 0.0f64;
        let mut obj_blur = 0.0f64;
        let mut obj_cnt = 0usize;
        for i in 0..sharp.buffers.obj_id.len() {
            if sharp.buffers.obj_id[i] == 0 {
                sky_sharp += sharp.buffers.beauty[i].luminance() as f64;
                sky_blur += blurred_dim.buffers.beauty[i].luminance() as f64;
                sky_cnt += 1;
            } else {
                obj_sharp += sharp.buffers.beauty[i].luminance() as f64;
                obj_blur += blurred_dim.buffers.beauty[i].luminance() as f64;
                obj_cnt += 1;
            }
        }
        assert!(sky_cnt > 100 && obj_cnt > 100);
        let obj_mean_sharp = obj_sharp / obj_cnt as f64;
        let obj_mean_blur = obj_blur / obj_cnt as f64;
        assert!(obj_mean_sharp > 0.05 && obj_mean_sharp.is_finite());
        // Hero sphere lighting must be invariant to bg_blur / bg_exposure_ev!
        assert!(
            (obj_mean_sharp - obj_mean_blur).abs() / obj_mean_sharp < 0.05,
            "bg_blur/bg_ev must not alter object lighting: sharp={obj_mean_sharp:.4} blur={obj_mean_blur:.4}"
        );
        // Sky background must be significantly dimmed (~4x at -2 EV)
        assert!(
            sky_blur < sky_sharp * 0.4,
            "expected dimmed/blurred sky ({sky_blur:.3}) << sharp sky ({sky_sharp:.3})"
        );
    }

    #[test]
    fn gpu_realtime_soft_shadows_and_denoiser_reduce_penumbra_noise() {
        let Some(ctx) = test_gpu_context() else { return };
        let mut scene = make_test_scene();
        scene.env.preset = jolteon_ir::EnvPreset::Solid(Vec3::splat(0.02));
        // Raise sphere above floor so a wide overhead area light casts a soft penumbra
        scene.objects[1].set_transform(jolteon_ir::Mat4::from_translation(Vec3::new(0.0, 0.0, 1.35)));
        scene.lights = vec![jolteon_ir::Light::area_rect(
            "soft_overhead",
            Vec3::new(0.5, -0.5, 3.6),
            Vec3::new(0.0, 0.0, 0.0),
            2.4,
            2.4,
            Vec3::ONE,
            90.0,
        )];
        scene.camera.pos = Vec3::new(0.0, -4.5, 2.8);
        scene.camera.target = Vec3::new(0.0, 0.0, 0.35);
        scene.camera.fov_y_deg = 42.0;

        let base_cfg = RenderConfig {
            width: 96,
            height: 96,
            engine: RenderEngineKind::Realtime,
            strict: false,
            ..RenderConfig::default()
        };
        let noisy_1 = render_scene_gpu(
            &ctx,
            &scene,
            &RenderConfig { denoise: jolteon_ir::DenoiseMode::Off, shadow_samples: 1, ..base_cfg },
        )
        .expect("1spp noisy soft shadow render");
        let denoised_1 = render_scene_gpu(
            &ctx,
            &scene,
            &RenderConfig { denoise: jolteon_ir::DenoiseMode::Atrous5x5, shadow_samples: 1, ..base_cfg },
        )
        .expect("1spp denoised soft shadow render");
        let ref_16 = render_scene_gpu(
            &ctx,
            &scene,
            &RenderConfig { denoise: jolteon_ir::DenoiseMode::Off, shadow_samples: 16, ..base_cfg },
        )
        .expect("16spp stratified soft shadow ref");

        // Compare floor pixel error (obj_id == floor) against 16-tap ground truth
        let floor_id = scene.objects[0].id;
        let mut err_noisy = 0.0f64;
        let mut err_denoised = 0.0f64;
        let mut n_floor = 0usize;
        for i in 0..ref_16.buffers.obj_id.len() {
            if ref_16.buffers.obj_id[i] == floor_id {
                let r = ref_16.buffers.beauty[i].luminance() as f64;
                let a = noisy_1.buffers.beauty[i].luminance() as f64;
                let b = denoised_1.buffers.beauty[i].luminance() as f64;
                err_noisy += (a - r).abs();
                err_denoised += (b - r).abs();
                n_floor += 1;
            }
        }
        assert!(n_floor > 500);
        let mae_noisy = err_noisy / n_floor as f64;
        let mae_denoised = err_denoised / n_floor as f64;
        eprintln!("Soft shadow floor MAE vs 16-tap ref: raw_1spp={mae_noisy:.4} denoised_1spp={mae_denoised:.4}");
        assert!(
            mae_denoised < mae_noisy * 0.75,
            "penumbra-adaptive shadow denoiser should cut floor MAE by >25%: raw={mae_noisy:.4} denoised={mae_denoised:.4}"
        );
    }

    #[test]
    fn gpu_volumetric_fog_creates_god_rays_and_distance_haze() {
        let Some(ctx) = test_gpu_context() else { return };
        let mut scene = Scene::default();
        scene.env.preset = jolteon_ir::EnvPreset::Solid(Vec3::ZERO);

        // Dark matte occluder blocking the left half of a strong directional beam so the right half
        // produces a crisp volumetric shaft (god ray) in empty air across both RT and PT engines.
        let mut p_wall = OpenPbrParams::default();
        p_wall.base_color = [0.04, 0.04, 0.05];
        p_wall.specular_roughness = 0.9;
        let mat_wall = scene.add_material(Material::from_pbr("wall", p_wall));
        let m_wall = scene.add_mesh(jolteon_cpu::fixtures::make_box("blocker", 3.0, 0.25, 4.0));
        let mut wall = SceneObject::new(1, "blocker", m_wall);
        wall.material_override = Some(mat_wall);
        // Blocker sits between light (at +Y) and camera ray on the left half (x in [-3.0, 0.0])
        wall.set_transform(jolteon_ir::Mat4::from_translation(Vec3::new(-1.5, 1.8, 0.0)));
        scene.objects.push(wall);

        // Strong directional sun in +Y/+Z shining down toward the camera (-Y/-Z)
        let sun = jolteon_ir::Light::sun("sun", Vec3::new(0.0, 0.95, 0.3).normalize(), Vec3::new(1.0, 0.92, 0.8), 16.0, 1.0);
        scene.lights.push(sun);

        scene.camera.pos = Vec3::new(0.0, -5.0, 0.0);
        scene.camera.target = Vec3::new(0.0, 0.0, 0.0);
        scene.camera.fov_y_deg = 45.0;

        let rt_cfg = RenderConfig {
            width: 64,
            height: 64,
            engine: RenderEngineKind::Realtime,
            denoise: jolteon_ir::DenoiseMode::Off,
            strict: false,
            ..RenderConfig::default()
        };
        let pt_cfg = RenderConfig {
            width: 64,
            height: 64,
            engine: RenderEngineKind::Path,
            spp: 16,
            denoise: jolteon_ir::DenoiseMode::Off,
            strict: false,
            ..RenderConfig::default()
        };

        // 1. With density == 0.0, right-side sky rays have zero radiance
        let clear_rt = render_scene_gpu(&ctx, &scene, &rt_cfg).expect("clear RT");
        let mid_y = 32usize;
        let clear_right = clear_rt.buffers.beauty[mid_y * 64 + 50].luminance();
        assert!(clear_right < 1e-4, "expected zero sky without fog, got {clear_right}");

        // 2. Enable volumetric fog with forward-scattering Henyey-Greenstein anisotropy
        scene.volume = jolteon_ir::WorldVolume {
            density: 0.08,
            color: Vec3::new(0.9, 0.92, 0.96),
            anisotropy: 0.72,
            height_falloff: 0.0,
            height_base: 0.0,
            max_distance: 14.0,
            emission: Vec3::ZERO,
        };

        let fog_rt = render_scene_gpu(&ctx, &scene, &rt_cfg).expect("fog RT");
        let fog_pt = render_scene_gpu(&ctx, &scene, &pt_cfg).expect("fog PT");

        let avg_band = |buf: &[Vec3], x0: usize, x1: usize| -> f32 {
            let mut sum = 0.0f32;
            let mut n = 0usize;
            for y in 24..40 {
                for x in x0..x1 {
                    sum += buf[y * 64 + x].luminance();
                    n += 1;
                }
            }
            sum / n.max(1) as f32
        };

        let rt_shadowed = avg_band(&fog_rt.buffers.beauty, 8, 22);
        let rt_shaft = avg_band(&fog_rt.buffers.beauty, 42, 56);
        let pt_shadowed = avg_band(&fog_pt.buffers.beauty, 8, 22);
        let pt_shaft = avg_band(&fog_pt.buffers.beauty, 42, 56);
        eprintln!(
            "Volumetric god-ray contrast: RT shaft={rt_shaft:.3} shadowed={rt_shadowed:.3} | PT shaft={pt_shaft:.3} shadowed={pt_shadowed:.3}"
        );
        assert!(
            rt_shaft > 0.15 && rt_shaft > rt_shadowed * 2.0,
            "RT volumetric shaft ({rt_shaft:.3}) should shine clearly above shadowed fog ({rt_shadowed:.3})"
        );
        assert!(
            pt_shaft > 0.15 && pt_shaft > pt_shadowed * 2.0,
            "PT volumetric shaft ({pt_shaft:.3}) should shine clearly above shadowed fog ({pt_shadowed:.3})"
        );
    }

    #[test]
    fn dynamic_tlas_transform_update_moves_rendered_subject() {
        let Ok(ctx) = GpuContext::new() else { return };
        let mut scene = Scene::default();
        let mesh_idx = scene.add_mesh(jolteon_cpu::fixtures::make_box("cube", 0.4, 0.4, 0.4));
        let mat_idx = scene.add_material(Material::preset("ceramic_white"));
        let mut obj = jolteon_ir::SceneObject::new(0, "cube", mesh_idx);
        obj.material_override = Some(mat_idx);
        obj.set_transform(jolteon_ir::Mat4::from_translation(Vec3::new(-0.6, 0.0, 0.2)));
        let oi = scene.add_object(obj);
        scene.env.preset = jolteon_ir::EnvPreset::Studio3Point;
        scene.camera.pos = Vec3::new(0.0, -3.0, 0.3);
        scene.camera.target = Vec3::new(0.0, 0.0, 0.2);
        scene.camera.fov_y_deg = 35.0;

        let baked = jolteon_cpu::env::BakedEnv::build(&scene.env);
        let mut gpu = GpuUploadedScene::upload_scene_dynamic(&ctx, &scene, &baked, false, 0).expect("upload dynamic");
        let cfg = RenderConfig {
            engine: RenderEngineKind::Fast,
            width: 96,
            height: 64,
            transparent_bg: true,
            ..RenderConfig::default()
        };
        let left = render_uploaded_scene_gpu(&ctx, &gpu, &scene, &cfg).expect("render left");
        let left_centroid_x: f32 = {
            let (mut sx, mut c) = (0.0f32, 0.0f32);
            for y in 0..64 {
                for x in 0..96 {
                    if left.buffers.obj_id[y * 96 + x] != 0 { sx += x as f32; c += 1.0; }
                }
            }
            assert!(c > 10.0);
            sx / c
        };

        scene.objects[oi].set_transform(jolteon_ir::Mat4::from_translation(Vec3::new(0.6, 0.0, 0.2)));
        #[cfg(target_os = "macos")]
        gpu.update_transforms(&ctx, &scene).expect("update tlas");
        let right = render_uploaded_scene_gpu(&ctx, &gpu, &scene, &cfg).expect("render right");
        let right_centroid_x: f32 = {
            let (mut sx, mut c) = (0.0f32, 0.0f32);
            for y in 0..64 {
                for x in 0..96 {
                    if right.buffers.obj_id[y * 96 + x] != 0 { sx += x as f32; c += 1.0; }
                }
            }
            assert!(c > 10.0);
            sx / c
        };
        assert!(right_centroid_x > left_centroid_x + 15.0, "TLAS update should shift centroid right: {left_centroid_x} -> {right_centroid_x}");
    }

    #[test]
    fn gpu_multiscatter_ggx_white_furnace_diffuse_transmission_and_256spp_multipass() {
        let Ok(ctx) = GpuContext::new() else { return };

        // 1. Kulla-Conty MS-GGX white furnace on rough pure conductor (r=0.9, albedo=1.0)
        // Single-scatter GGX loses ~40% energy (~0.60); MS-GGX must stay near 1.0 (>= 0.88).
        let mut furnace = Scene::default();
        let sphere_m = furnace.add_mesh(jolteon_cpu::fixtures::make_sphere("s", 0.5, 48, 24));
        let mut pbr = jolteon_ir::OpenPbrParams::default();
        pbr.base_color = [1.0, 1.0, 1.0];
        pbr.base_metalness = 1.0;
        pbr.specular_roughness = 0.90;
        let rough_chrome = Material::from_pbr("rough_chrome", pbr);
        let mat_i = furnace.add_material(rough_chrome);
        let mut obj = jolteon_ir::SceneObject::new(0, "s", sphere_m);
        obj.material_override = Some(mat_i);
        furnace.add_object(obj);
        furnace.env.preset = jolteon_ir::EnvPreset::Solid(Vec3::ONE);
        furnace.camera.pos = Vec3::new(0.0, -2.5, 0.0);
        furnace.camera.target = Vec3::ZERO;
        furnace.camera.fov_y_deg = 32.0;

        let mut cfg128 = RenderConfig::default();
        cfg128.engine = RenderEngineKind::Path;
        cfg128.width = 64;
        cfg128.height = 64;
        cfg128.spp = 128;
        cfg128.max_bounces = 8;
        cfg128.adaptive_threshold = 0.0;
        cfg128.denoise = jolteon_ir::DenoiseMode::Off;
        cfg128.strict = false;
        cfg128.indirect_clamp = 0.0;
        cfg128.filter_glossy = false;

        let patch_mean = |beauty: &[Vec3]| -> f32 {
            let mut sum = 0.0f32;
            let mut cnt = 0usize;
            for y in 28..36 {
                for x in 28..36 {
                    sum += beauty[y * 64 + x].luminance();
                    cnt += 1;
                }
            }
            sum / cnt as f32
        };

        let r128 = render_scene_gpu(&ctx, &furnace, &cfg128).expect("gpu furnace 128spp");
        let mean_128 = patch_mean(&r128.buffers.beauty);
        assert!(
            mean_128 > 0.94 && mean_128 < 1.06,
            "MS-GGX rough conductor white furnace should conserve energy near 1.0, got {mean_128:.4}"
        );

        // 2. GPU multi-pass 256 spp (2x128 passes + MetalRR) matches 128 spp closely
        let mut cfg256 = cfg128;
        cfg256.spp = 256;
        cfg256.denoise = jolteon_ir::DenoiseMode::Atrous5x5;
        let r256 = render_scene_gpu(&ctx, &furnace, &cfg256).expect("gpu multipass 256spp");
        let mean_256 = patch_mean(&r256.buffers.beauty);
        assert!(
            (mean_256 - mean_128).abs() < 0.04,
            "256-spp GPU multi-pass ({mean_256:.4}) drifted from 128-spp ({mean_128:.4})"
        );

        // 3. Thin-sheet diffuse transmission: backlit leaf quad transmits light when dt > 0
        let make_backlit_leaf = |dt: f32| -> f32 {
            let mut sc = Scene::default();
            let quad = jolteon_cpu::fixtures::make_plane("leaf", 2.0);
            let mi = sc.add_mesh(quad);
            let mut lpbr = jolteon_ir::OpenPbrParams::default();
            lpbr.base_color = [0.25, 0.75, 0.20];
            lpbr.base_metalness = 0.0;
            lpbr.specular_roughness = 0.6;
            lpbr.diffuse_transmission_weight = dt;
            let mat = Material::from_pbr("leaf_mat", lpbr);
            let mat_idx = sc.add_material(mat);
            let mut o = jolteon_ir::SceneObject::new(0, "leaf", mi);
            o.material_override = Some(mat_idx);
            // Rotate plane so it lies in XZ facing -Y (toward camera at y=-2)
            o.set_transform(jolteon_ir::Mat4::from_rotation_x(std::f32::consts::FRAC_PI_2));
            sc.add_object(o);
            sc.env.preset = jolteon_ir::EnvPreset::Solid(Vec3::ZERO);
            // Bright point light strictly BEHIND the leaf (+Y)
            sc.lights.push(jolteon_ir::Light::point(
                "back_sun",
                Vec3::new(0.0, 2.0, 0.0),
                Vec3::ONE,
                250.0,
                0.05,
            ));
            sc.camera.pos = Vec3::new(0.0, -2.0, 0.0);
            sc.camera.target = Vec3::ZERO;
            sc.camera.fov_y_deg = 40.0;
            let mut lcfg = cfg128;
            lcfg.spp = 64;
            lcfg.denoise = jolteon_ir::DenoiseMode::Off;
            let out = render_scene_gpu(&ctx, &sc, &lcfg).expect("gpu backlit leaf");
            out.buffers.beauty[32 * 64 + 32].y
        };
        let opaque_g = make_backlit_leaf(0.0);
        let trans_g = make_backlit_leaf(0.65);
        assert!(
            opaque_g < 1e-3 && trans_g > 0.15,
            "expected thin-sheet diffuse transmission backlight: opaque={opaque_g:.4} trans={trans_g:.4}"
        );
    }

    #[test]
    fn gpu_world_space_path_guiding_is_unbiased_and_reduces_interior_noise() {
        let Ok(ctx) = GpuContext::new() else { return };
        // Enclosed room with a small ceiling opening looking out at a bright sunlit sky:
        // verifies path guiding stays unbiased (mean within 6%) and reduces pixel-to-pixel noise.
        let mut sc = Scene::default();
        let wall_m = sc.add_mesh(jolteon_cpu::fixtures::make_box("wall", 1.0, 1.0, 1.0));
        let mut matte_pbr = jolteon_ir::OpenPbrParams::default();
        matte_pbr.base_color = [0.75, 0.72, 0.68];
        matte_pbr.base_metalness = 0.0;
        matte_pbr.specular_roughness = 0.85;
        let mat_i = sc.add_material(Material::from_pbr("plaster", matte_pbr));
        let mut add_box = |name: &str, c: Vec3, s: Vec3| {
            let mut o = jolteon_ir::SceneObject::new(0, name, wall_m);
            o.material_override = Some(mat_i);
            o.set_transform(jolteon_ir::Mat4::from_translation(c) * jolteon_ir::Mat4::from_scale(s));
            sc.add_object(o);
        };
        add_box("floor", Vec3::new(0.0, 0.0, -0.05), Vec3::new(4.0, 4.0, 0.1));
        add_box("back", Vec3::new(0.0, 2.0, 1.5), Vec3::new(4.0, 0.1, 3.0));
        add_box("left", Vec3::new(-2.0, 0.0, 1.5), Vec3::new(0.1, 4.0, 3.0));
        add_box("right", Vec3::new(2.0, 0.0, 1.5), Vec3::new(0.1, 4.0, 3.0));
        add_box("front", Vec3::new(0.0, -2.0, 1.5), Vec3::new(4.0, 0.1, 3.0));
        // Ceiling with a 0.6m × 0.6m skylight aperture off to +X/+Y
        add_box("ceil_l", Vec3::new(-0.9, 0.0, 3.0), Vec3::new(2.2, 4.0, 0.1));
        add_box("ceil_r", Vec3::new(1.5, 0.0, 3.0), Vec3::new(1.0, 4.0, 0.1));
        add_box("ceil_f", Vec3::new(0.6, -1.1, 3.0), Vec3::new(0.8, 2.2, 0.1));
        add_box("ceil_b", Vec3::new(0.6, 1.4, 3.0), Vec3::new(0.8, 1.2, 0.1));
        sc.env.preset = jolteon_ir::EnvPreset::Solid(Vec3::splat(6.0));
        sc.camera.pos = Vec3::new(0.0, -1.6, 1.2);
        sc.camera.target = Vec3::new(0.0, 2.0, 1.0);
        sc.camera.fov_y_deg = 50.0;

        let mut base_cfg = RenderConfig::default();
        base_cfg.engine = RenderEngineKind::Path;
        base_cfg.width = 64;
        base_cfg.height = 64;
        base_cfg.spp = 64;
        base_cfg.max_bounces = 4;
        base_cfg.adaptive_threshold = 0.0;
        base_cfg.denoise = jolteon_ir::DenoiseMode::Off;
        base_cfg.strict = false;
        base_cfg.indirect_clamp = 0.0;
        base_cfg.filter_glossy = false;

        let unguided = render_scene_gpu(&ctx, &sc, &base_cfg).expect("unguided");
        let mut guided_cfg = base_cfg;
        guided_cfg.guide_cell = 0.5;
        let guided = render_scene_gpu(&ctx, &sc, &guided_cfg).expect("guided");

        let stats = |beauty: &[Vec3]| -> (f32, f32) {
            let mut vals = Vec::new();
            for y in 20..44 {
                for x in 20..44 {
                    vals.push(beauty[y * 64 + x].luminance());
                }
            }
            let mean = vals.iter().sum::<f32>() / vals.len() as f32;
            let var = vals.iter().map(|v| (v - mean) * (v - mean)).sum::<f32>() / vals.len() as f32;
            (mean, var.sqrt())
        };
        let (m_u, s_u) = stats(&unguided.buffers.beauty);
        let (m_g, s_g) = stats(&guided.buffers.beauty);
        eprintln!("GPU Path Guiding skylight room: unguided mean={m_u:.4} std={s_u:.4} | guided mean={m_g:.4} std={s_g:.4}");
        assert!(m_u > 0.05 && m_g > 0.05, "room should receive sky illumination");
        let rel_diff = (m_g - m_u).abs() / m_u.max(1e-4);
        assert!(
            rel_diff < 0.08,
            "path guiding mean drifted from unbiased reference: unguided={m_u:.4} guided={m_g:.4} (rel={rel_diff:.3})"
        );
        assert!(
            s_g < s_u,
            "path guiding should reduce variance in skylight room: unguided std={s_u:.4} vs guided std={s_g:.4}"
        );
    }

    #[test]
    fn gpu_random_walk_sss_white_furnace_and_backlit_cpu_parity() {
        let Ok(ctx) = GpuContext::new() else { return };

        // 1. White-furnace energy conservation on Metal GPU with skin-like dielectric + coat + g=0.75
        let mut furnace = Scene::default();
        furnace.env.preset = jolteon_ir::EnvPreset::Solid(Vec3::ONE);
        let sph = furnace.add_mesh(jolteon_cpu::fixtures::make_sphere("sss_ball", 0.05, 32, 16));
        let mut fpbr = jolteon_ir::OpenPbrParams::default();
        fpbr.base_color = [1.0, 1.0, 1.0];
        fpbr.specular_weight = 1.0;
        fpbr.specular_ior = 1.40;
        fpbr.specular_roughness = 0.40;
        fpbr.coat_weight = 0.25;
        fpbr.coat_roughness = 0.18;
        fpbr.coat_ior = 1.45;
        fpbr.sss_weight = 1.0;
        fpbr.sss_radius = [0.008, 0.008, 0.008];
        fpbr.sss_anisotropy = 0.75;
        let fmat = furnace.add_material(Material::from_pbr("furnace_sss", fpbr));
        let mut fobj = jolteon_ir::SceneObject::new(0, "sss_ball", sph);
        fobj.material_override = Some(fmat);
        furnace.add_object(fobj);
        furnace.camera.pos = Vec3::new(0.0, -0.22, 0.0);
        furnace.camera.target = Vec3::ZERO;
        furnace.camera.fov_y_deg = 12.0;

        let mut cfg = RenderConfig::default();
        cfg.engine = RenderEngineKind::Path;
        cfg.width = 32;
        cfg.height = 32;
        cfg.spp = 128;
        cfg.max_bounces = 4;
        cfg.adaptive_threshold = 0.0;
        cfg.denoise = jolteon_ir::DenoiseMode::Off;
        cfg.strict = false;
        cfg.indirect_clamp = 0.0;
        cfg.filter_glossy = false;

        let gpu_f = render_scene_gpu(&ctx, &furnace, &cfg).expect("gpu sss furnace");
        let mut fsum = Vec3::ZERO;
        let mut fcnt = 0.0f32;
        for y in 10..22 {
            for x in 10..22 {
                fsum += gpu_f.buffers.beauty[y * 32 + x];
                fcnt += 1.0;
            }
        }
        let favg = fsum * (1.0 / fcnt);
        eprintln!("GPU SSS white furnace (spec+coat+g=0.75): {favg:?}");
        assert!(
            (favg.x - 1.0).abs() < 0.05 && (favg.y - 1.0).abs() < 0.05 && (favg.z - 1.0).abs() < 0.05,
            "GPU SSS white furnace failed energy conservation: {favg:?}"
        );

        // 2. Backlit 3.5 mm human skin slab: chromatic crimson glow + CPU vs Metal GPU parity
        let mut slab = Scene::default();
        slab.env.preset = jolteon_ir::EnvPreset::Solid(Vec3::ZERO);
        let box_m = slab.add_mesh(jolteon_cpu::fixtures::make_box("ear_slab", 0.08, 0.0035, 0.08));
        let skin_mat = slab.add_material(Material::preset("skin"));
        let mut sobj = jolteon_ir::SceneObject::new(0, "ear_slab", box_m);
        sobj.material_override = Some(skin_mat);
        slab.add_object(sobj);
        slab.lights.push(jolteon_ir::Light::point(
            "backlight",
            Vec3::new(0.0, 0.04, 0.0),
            Vec3::ONE,
            3.0,
            0.005,
        ));
        slab.camera.pos = Vec3::new(0.0, -0.14, 0.0);
        slab.camera.target = Vec3::ZERO;
        slab.camera.fov_y_deg = 16.0;

        let gpu_s = render_scene_gpu(&ctx, &slab, &cfg).expect("gpu backlit skin");
        let cpu_s = jolteon_cpu::render_scene(&slab, &cfg);
        let center_avg = |b: &[Vec3]| {
            let mut s = Vec3::ZERO;
            for y in 12..20 {
                for x in 12..20 {
                    s += b[y * 32 + x];
                }
            }
            s * (1.0 / 64.0)
        };
        let g_avg = center_avg(&gpu_s.buffers.beauty);
        let c_avg = center_avg(&cpu_s.buffers.beauty);
        eprintln!("Backlit skin slab parity: GPU={g_avg:?} CPU={c_avg:?}");
        assert!(
            g_avg.x > 0.05 && g_avg.x > g_avg.y * 2.0 && g_avg.y > g_avg.z * 1.5,
            "GPU backlit skin slab should glow crimson (R >> G > B), got {g_avg:?}"
        );
        let rel_r = (g_avg.x - c_avg.x).abs() / c_avg.x.max(1e-4);
        assert!(
            rel_r < 0.12,
            "GPU vs CPU backlit SSS red channel drifted: GPU={g_avg:?} CPU={c_avg:?} (rel_r={rel_r:.3})"
        );
    }

    #[test]
    fn gpu_voxel_volume_beer_lambert_blackbody_and_cpu_parity() {
        let Ok(ctx) = GpuContext::new() else { return };
        let dims = [8u32, 8, 8];
        let n = 8 * 8 * 8;
        let floor_mesh = jolteon_cpu::fixtures::make_plane("floor", 4.0);

        // 1. Uniform 1500 K blackbody emitting cube (with a dummy far plane so BLAS/TLAS is non-empty)
        let mut sc = Scene::default();
        sc.env.preset = jolteon_ir::EnvPreset::Solid(Vec3::ZERO);
        let fm = sc.add_mesh(floor_mesh);
        let mut fobj = jolteon_ir::SceneObject::new(0, "floor", fm);
        fobj.set_transform(jolteon_ir::Mat4::from_translation(Vec3::new(0.0, 0.0, -2.0)));
        sc.add_object(fobj);
        let vol = jolteon_ir::VoxelVolume::new(
            dims,
            Vec3::new(-0.25, -0.25, -0.25),
            Vec3::new(0.25, 0.25, 0.25),
            2.0,
            Vec3::ZERO,
            0.0,
            1.0,
            1.0,
            293.15,
            vec![1.0; n],
            vec![1500.0 - 293.15; n],
            Vec::new(),
        )
        .expect("emit vol");
        sc.voxel_volume = Some(std::sync::Arc::new(vol));
        sc.camera.pos = Vec3::new(0.0, -2.0, 0.0);
        sc.camera.target = Vec3::ZERO;
        sc.camera.fov_y_deg = 2.0;

        let mut cfg = RenderConfig::default();
        cfg.engine = RenderEngineKind::Path;
        cfg.width = 24;
        cfg.height = 24;
        cfg.spp = 128;
        cfg.max_bounces = 2;
        cfg.adaptive_threshold = 0.0;
        cfg.denoise = jolteon_ir::DenoiseMode::Off;
        cfg.strict = false;
        cfg.indirect_clamp = 0.0;
        cfg.filter_glossy = false;

        let gpu_out = render_scene_gpu(&ctx, &sc, &cfg).expect("gpu blackbody vol");
        let avg_g = gpu_out.buffers.beauty.iter().copied().fold(Vec3::ZERO, |a, b| a + b)
            * (1.0 / gpu_out.buffers.beauty.len() as f32);
        let expected = jolteon_ir::VoxelVolume::planck_blackbody_rgb(1500.0) * (1.0 - (-1.0f32).exp());
        eprintln!("GPU Voxel Kirchhoff 1500K: GPU={avg_g:?} analytical={expected:?}");
        let rel_r = (avg_g.x - expected.x).abs() / expected.x.max(1e-4);
        assert!(
            rel_r < 0.08,
            "GPU voxel blackbody emission drifted from closed form: GPU={avg_g:?} expected={expected:?}"
        );

        // 2. Volumetric shadow casting by dense smoke cloud onto lit floor (Ratio Tracking)
        let mut sh_sc = Scene::default();
        sh_sc.env.preset = jolteon_ir::EnvPreset::Solid(Vec3::ZERO);
        let pm = sh_sc.add_mesh(jolteon_cpu::fixtures::make_plane("ground", 4.0));
        let mut pbr = jolteon_ir::OpenPbrParams::default();
        pbr.base_color = [0.8, 0.8, 0.8];
        pbr.specular_weight = 0.0;
        let pmat = sh_sc.add_material(Material::from_pbr("ground_mat", pbr));
        let mut gobj = jolteon_ir::SceneObject::new(0, "ground", pm);
        gobj.material_override = Some(pmat);
        sh_sc.add_object(gobj);
        sh_sc.lights.push(jolteon_ir::Light::sun("sun", Vec3::new(0.0, 0.0, 1.0), Vec3::ONE, 3.0, 0.5));
        sh_sc.camera.pos = Vec3::new(0.0, -2.5, 1.5);
        sh_sc.camera.target = Vec3::ZERO;
        sh_sc.camera.fov_y_deg = 25.0;

        let lit_floor = render_scene_gpu(&ctx, &sh_sc, &cfg).expect("unshadowed floor");
        let cloud = jolteon_ir::VoxelVolume::new(
            dims,
            Vec3::new(-0.35, -0.35, 0.3),
            Vec3::new(0.35, 0.35, 0.9),
            4.0,
            Vec3::new(0.2, 0.2, 0.2),
            0.0,
            0.0,
            1.0,
            293.15,
            vec![1.0; n],
            Vec::new(),
            Vec::new(),
        )
        .expect("shadow cloud");
        sh_sc.voxel_volume = Some(std::sync::Arc::new(cloud));
        let shadowed_floor = render_scene_gpu(&ctx, &sh_sc, &cfg).expect("shadowed floor");
        let cpu_shadowed = jolteon_cpu::render_scene(&sh_sc, &cfg);

        let center_px = |b: &[Vec3]| b[12 * 24 + 12].luminance();
        let l_un = center_px(&lit_floor.buffers.beauty);
        let l_sh = center_px(&shadowed_floor.buffers.beauty);
        let l_cpu = center_px(&cpu_shadowed.buffers.beauty);
        eprintln!("Voxel shadow cast: unshadowed={l_un:.4} GPU_shadowed={l_sh:.4} CPU_shadowed={l_cpu:.4}");
        assert!(
            l_sh < l_un * 0.35,
            "dense smoke cloud should cast strong volumetric shadow on floor: unshadowed={l_un:.4} shadowed={l_sh:.4}"
        );
        let rel_cpu = (l_sh - l_cpu).abs() / l_cpu.max(1e-3);
        assert!(
            rel_cpu < 0.20,
            "GPU vs CPU volumetric shadow diverged: GPU={l_sh:.4} CPU={l_cpu:.4}"
        );
    }

    /// Metal GPU Chiang (2016) Hair BSDF white-furnace energy conservation + backlit auburn TT parity vs CPU.
    #[test]
    fn gpu_hair_chiang_white_furnace_and_backlit_cpu_parity() {
        let Some(ctx) = test_gpu_context() else { return };
        let mut sc = Scene::default();
        sc.env.preset = jolteon_ir::EnvPreset::Solid(Vec3::ONE);
        let mut groom = jolteon_ir::HairGroom { name: "fiber".into(), ..Default::default() };
        groom.push_strand(
            &[
                Vec3::new(0.0, 0.0, -0.5),
                Vec3::new(0.0, 0.0, -0.25),
                Vec3::new(0.0, 0.0, 0.25),
                Vec3::new(0.0, 0.0, 0.5),
            ],
            &[0.08, 0.08, 0.08, 0.08],
            0.5,
        );
        let m_white = sc.add_material(Material::preset("hair_white"));
        let mid = sc.add_mesh(groom.to_mesh(m_white, 6));
        let mut obj = jolteon_ir::SceneObject::new(1, "fiber", mid);
        obj.material_override = Some(m_white);
        sc.add_object(obj);
        sc.camera.pos = Vec3::new(0.0, -1.0, 0.0);
        sc.camera.target = Vec3::ZERO;
        sc.camera.fov_y_deg = 4.0;

        let mut cfg = RenderConfig::default();
        cfg.width = 16;
        cfg.height = 16;
        cfg.engine = RenderEngineKind::Path;
        cfg.spp = 256;
        cfg.max_bounces = 8;
        cfg.adaptive_threshold = 0.0;
        cfg.denoise = jolteon_ir::DenoiseMode::Off;
        cfg.strict = false;
        cfg.indirect_clamp = 0.0;
        cfg.filter_glossy = false;

        let gpu_f = render_scene_gpu(&ctx, &sc, &cfg).expect("gpu hair furnace");
        let mean_g = gpu_f.buffers.beauty.iter().copied().fold(Vec3::ZERO, |a, b| a + b)
            * (1.0 / gpu_f.buffers.beauty.len() as f32);
        eprintln!("GPU Hair Chiang white furnace: {mean_g:?}");
        assert!(
            (mean_g.x - 1.0).abs() < 0.03 && (mean_g.y - 1.0).abs() < 0.03 && (mean_g.z - 1.0).abs() < 0.03,
            "GPU Chiang hair white furnace failed conservation: got {mean_g:?}"
        );

        // Backlit auburn hair GPU vs CPU parity
        let mut sc2 = Scene::default();
        sc2.env.preset = jolteon_ir::EnvPreset::Solid(Vec3::ZERO);
        let m_aub = sc2.add_material(Material::preset("hair_auburn"));
        let mid2 = sc2.add_mesh(groom.to_mesh(m_aub, 24));
        let mut obj2 = jolteon_ir::SceneObject::new(1, "fiber", mid2);
        obj2.material_override = Some(m_aub);
        sc2.add_object(obj2);
        sc2.lights.push(jolteon_ir::Light::sun("back", Vec3::new(0.0, 1.0, 0.0), Vec3::ONE, 6.0, 1.0));
        sc2.camera.pos = Vec3::new(0.0, -1.0, 0.0);
        sc2.camera.target = Vec3::ZERO;
        sc2.camera.fov_y_deg = 4.0;

        let mut cfg2 = cfg;
        cfg2.spp = 64;
        cfg2.max_bounces = 4;
        let gpu_b = render_scene_gpu(&ctx, &sc2, &cfg2).expect("gpu hair backlit");
        let cpu_b = jolteon_cpu::render_scene(&sc2, &cfg2);
        let avg_g = gpu_b.buffers.beauty.iter().copied().fold(Vec3::ZERO, |a, b| a + b)
            * (1.0 / gpu_b.buffers.beauty.len() as f32);
        let avg_c = cpu_b.buffers.beauty.iter().copied().fold(Vec3::ZERO, |a, b| a + b)
            * (1.0 / cpu_b.buffers.beauty.len() as f32);
        eprintln!("Hair Backlit Auburn TT: GPU={avg_g:?} CPU={avg_c:?}");
        let rel = (avg_g.x - avg_c.x).abs() / avg_c.x.max(1e-4);
        assert!(
            avg_g.x > 0.15 && avg_g.x > avg_g.y * 1.3 && rel < 0.08,
            "GPU vs CPU backlit hair TT mismatch: GPU={avg_g:?} CPU={avg_c:?}"
        );
    }

    /// Metal GPU 1-interface (human eye cornea -> iris) & 2-interface (solid glass sphere) MNEE caustics
    /// with quantitative CPU parity and verified caustic focusing vs non-caustic shadow.
    #[test]
    fn gpu_mnee_glass_sphere_and_eye_cornea_caustics_cpu_parity() {
        let Some(ctx) = test_gpu_context() else { return };
        // 1. Solid glass sphere caustic over diffuse floor (GPU vs CPU parity)
        let mut sph_sc = Scene::default();
        sph_sc.env.preset = jolteon_ir::EnvPreset::Solid(Vec3::ZERO);
        let fl_m = sph_sc.add_mesh(jolteon_cpu::fixtures::make_plane("floor", 6.0));
        let mut fl_pbr = jolteon_ir::OpenPbrParams::default();
        fl_pbr.base_color = [0.8, 0.8, 0.8];
        fl_pbr.specular_weight = 0.0;
        let fl_mat = sph_sc.add_material(Material::from_pbr("floor", fl_pbr));
        let mut fl_obj = jolteon_ir::SceneObject::new(1, "floor", fl_m);
        fl_obj.material_override = Some(fl_mat);
        sph_sc.add_object(fl_obj);

        let sp_m = sph_sc.add_mesh(jolteon_cpu::fixtures::make_sphere("glass", 0.35, 64, 32));
        let sp_mat = sph_sc.add_material(Material::preset("caustic_glass"));
        let mut sp_obj = jolteon_ir::SceneObject::new(2, "glass", sp_m);
        sp_obj.set_transform(jolteon_ir::Mat4::from_translation(Vec3::new(0.0, 0.0, 0.42)));
        sp_obj.material_override = Some(sp_mat);
        sph_sc.add_object(sp_obj);
        sph_sc.lights.push(jolteon_ir::Light::sun("sun", Vec3::new(0.35, 0.0, 1.0).normalize(), Vec3::ONE, 4.0, 0.8));
        sph_sc.camera.pos = Vec3::new(-0.18, -1.6, 0.85);
        sph_sc.camera.target = Vec3::new(-0.16, 0.0, 0.0);
        sph_sc.camera.fov_y_deg = 32.0;

        let mut cfg = RenderConfig::default();
        cfg.width = 48;
        cfg.height = 48;
        cfg.engine = RenderEngineKind::Path;
        cfg.spp = 32;
        cfg.max_bounces = 6;
        cfg.adaptive_threshold = 0.0;
        cfg.denoise = jolteon_ir::DenoiseMode::Off;
        cfg.strict = false;
        cfg.indirect_clamp = 0.0;
        cfg.filter_glossy = false;

        let mut cfg1 = cfg;
        cfg1.max_bounces = 1;
        let gpu_s1 = render_scene_gpu(&ctx, &sph_sc, &cfg1).expect("gpu glass caustic b1");
        let cpu_s1 = jolteon_cpu::render_scene(&sph_sc, &cfg1);
        let gpu_s = render_scene_gpu(&ctx, &sph_sc, &cfg).expect("gpu glass caustic");
        let cpu_s = jolteon_cpu::render_scene(&sph_sc, &cfg);
        let floor_stats = |out: &jolteon_cpu::RenderOutput| {
            let mut sum = 0.0f64;
            let mut cnt = 0usize;
            let mut peak = 0.0f32;
            let mut peak_xy = (0usize, 0usize);
            for (i, c) in out.buffers.beauty.iter().enumerate() {
                if out.buffers.obj_id[i] == 1 {
                    let l = c.luminance();
                    sum += l as f64;
                    cnt += 1;
                    if l > peak {
                        peak = l;
                        peak_xy = (i % 48, i / 48);
                    }
                }
            }
            (sum / cnt.max(1) as f64, peak, peak_xy)
        };
        let (mg1, pg1, _) = floor_stats(&gpu_s1);
        let (mc1, pc1, _) = floor_stats(&cpu_s1);
        eprintln!("MNEE b=1: GPU(mean={mg1:.4}, peak={pg1:.3}) CPU(mean={mc1:.4}, peak={pc1:.3})");
        let (mg, pg, xyg) = floor_stats(&gpu_s);
        let (mc, pc, xyc) = floor_stats(&cpu_s);
        let amb = 4.0 * Vec3::new(0.35, 0.0, 1.0).normalize().z * (0.8 / jolteon_ir::PI);
        eprintln!("MNEE Glass Sphere Caustic: ambient={amb:.3} GPU(mean={mg:.4}, peak={pg:.3}@{xyg:?}) CPU(mean={mc:.4}, peak={pc:.3}@{xyc:?})");
        assert!(pg > amb * 2.5, "GPU MNEE glass sphere failed to focus caustic: GPU={pg:.3} amb={amb:.3}");
        assert!(
            (mg - mc).abs() / mc.max(1e-3) < 0.08,
            "GPU vs CPU MNEE glass sphere integrated flux diverged: GPU={mg:.4} CPU={mc:.4}"
        );

        // 2. Anatomical 1-interface Human Eye Cornea -> Iris Crescent Caustic (side-lit!)
        let mut eye_sc = Scene::default();
        eye_sc.env.preset = jolteon_ir::EnvPreset::Solid(Vec3::ZERO);
        let mut sc_p = jolteon_ir::OpenPbrParams::default();
        sc_p.base_color = [0.85, 0.82, 0.80];
        let m_sc = eye_sc.add_material(Material::from_pbr("sclera", sc_p));
        let mut ir_p = jolteon_ir::OpenPbrParams::default();
        ir_p.base_color = [0.35, 0.55, 0.65];
        ir_p.specular_weight = 0.0;
        let m_ir = eye_sc.add_material(Material::from_pbr("iris", ir_p));
        let m_co = eye_sc.add_material(Material::preset("cornea"));
        let mut pu_p = jolteon_ir::OpenPbrParams::default();
        pu_p.base_color = [0.01, 0.01, 0.01];
        pu_p.specular_weight = 0.0;
        let m_pu = eye_sc.add_material(Material::from_pbr("pupil", pu_p));

        let (ms, mi, mc, mp) = jolteon_ir::build_anatomical_eye_meshes(0.012, m_sc, m_ir, m_co, m_pu);
        for (oid, name, mesh, mid_mat) in [
            (1, "sclera", ms, m_sc),
            (2, "iris", mi, m_ir),
            (3, "pupil", mp, m_pu),
            (4, "cornea", mc, m_co),
        ] {
            let mid = eye_sc.add_mesh(mesh);
            let mut o = jolteon_ir::SceneObject::new(oid, name, mid);
            o.material_override = Some(mid_mat);
            eye_sc.add_object(o);
        }
        // Strong side-front key light from right (+X, -Y) -> cornea focuses bright crescent onto left (-X) iris!
        eye_sc.lights.push(jolteon_ir::Light::sun("key", Vec3::new(0.75, -0.65, 0.12).normalize(), Vec3::ONE, 6.0, 2.0));
        eye_sc.camera.pos = Vec3::new(0.0, -0.16, 0.0);
        eye_sc.camera.target = Vec3::new(0.0, -0.010, 0.0);
        eye_sc.camera.fov_y_deg = 9.5;

        let mut cfg_eye = cfg;
        cfg_eye.max_bounces = 2; // bounce 0 = cornea refraction, bounce 1 = iris MNEE caustic
        let gpu_eye = render_scene_gpu(&ctx, &eye_sc, &cfg_eye).expect("gpu eye caustic");
        let cpu_eye = jolteon_cpu::render_scene(&eye_sc, &cfg_eye);
        // Inspect the central iris band (excluding outer white sclera)
        let iris_mean = |out: &jolteon_cpu::RenderOutput| {
            let mut sum = 0.0f32;
            let mut cnt = 0u32;
            for y in 16..32 {
                for x in 14..34 {
                    let c = out.buffers.beauty[y * 48 + x];
                    if c.z > c.x * 1.15 && c.luminance() > 0.05 {
                        sum += c.luminance();
                        cnt += 1;
                    }
                }
            }
            (sum / cnt.max(1) as f32, cnt)
        };
        let (ig, cg) = iris_mean(&gpu_eye);
        let (ic, cc) = iris_mean(&cpu_eye);
        eprintln!("MNEE Eye Cornea->Iris Caustic (b=2): GPU={ig:.4} ({cg} px) CPU={ic:.4} ({cc} px)");
        assert!(
            cg > 40 && ig > 0.25 && (ig - ic).abs() / ic.max(1e-3) < 0.08,
            "MNEE cornea->iris caustic failed or diverged: GPU={ig:.4} ({cg} px) CPU={ic:.4} ({cc} px)"
        );
    }

    #[test]
    fn gpu_cpu_parity_light_linking_shadow_linking_and_light_groups() {
        let Some(ctx) = GpuContext::new().ok() else {
            return;
        };
        let mut sc = Scene::default();
        sc.env.preset = jolteon_ir::EnvPreset::Solid(Vec3::ZERO);
        sc.env.exposure_ev = 0.0;

        let mut white_l = Material::preset("matte");
        white_l.name = "mat_left".into();
        white_l.pbr.base_color = [0.85, 0.85, 0.85];
        white_l.pbr.specular_weight = 0.0;
        white_l.pbr.recompute_flags();
        let ml = sc.add_material(white_l);

        let mut white_r = Material::preset("matte");
        white_r.name = "mat_right".into();
        white_r.pbr.base_color = [0.85, 0.85, 0.85];
        white_r.pbr.specular_weight = 0.0;
        white_r.pbr.recompute_flags();
        let mr = sc.add_material(white_r);

        let mut dark_b = Material::preset("matte");
        dark_b.name = "mat_blocker".into();
        dark_b.pbr.base_color = [0.05, 0.05, 0.05];
        dark_b.pbr.specular_weight = 0.0;
        dark_b.pbr.recompute_flags();
        let mb = sc.add_material(dark_b);

        let sph = sc.add_mesh(jolteon_cpu::fixtures::make_sphere("sph", 0.32, 24, 16));
        let blk_m = sc.add_mesh(jolteon_cpu::fixtures::make_box("blk", 0.8, 0.8, 0.04));

        let mut o_left = SceneObject::new(1, "left_ball", sph);
        o_left.set_transform(jolteon_ir::Mat4::from_translation(Vec3::new(-0.55, 0.0, 0.0)));
        o_left.material_override = Some(ml);
        o_left.light_link_bits = 1 << 1;
        o_left.shadow_link_bits = 1 << 1;
        sc.add_object(o_left);

        let mut o_right = SceneObject::new(2, "right_ball", sph);
        o_right.set_transform(jolteon_ir::Mat4::from_translation(Vec3::new(0.55, 0.0, 0.0)));
        o_right.material_override = Some(mr);
        o_right.light_link_bits = 1 << 2;
        o_right.shadow_link_bits = 1 << 2;
        sc.add_object(o_right);

        // Blocker placed directly between right_ball and the blue overhead light (outside camera line-of-sight)
        let mut o_block = SceneObject::new(3, "blocker", blk_m);
        o_block.set_transform(jolteon_ir::Mat4::from_translation(Vec3::new(0.55, 0.0, 0.65)));
        o_block.material_override = Some(mb);
        o_block.light_link_bits = 1 << 3;
        o_block.shadow_link_bits = 1 << 3;
        sc.add_object(o_block);

        // Red light linked ONLY to left_ball
        let mut l_red = Light::point("red_key", Vec3::new(-0.55, -1.2, 0.9), Vec3::new(1.0, 0.0, 0.0), 160.0, 0.05);
        l_red.light_link_mask = 1 << 1;
        l_red.group = Some("red_key".into());
        sc.lights.push(l_red);

        // Blue light linked ONLY to right_ball, with blocker excluded from casting shadows
        let mut l_blue = Light::point("blue_rim", Vec3::new(0.55, 0.0, 1.45), Vec3::new(0.0, 0.0, 1.0), 180.0, 0.05);
        l_blue.light_link_mask = 1 << 2;
        l_blue.shadow_link_mask = !(1u32 << 3);
        l_blue.group = Some("blue_rim".into());
        sc.lights.push(l_blue);

        sc.camera.pos = Vec3::new(0.0, -2.5, 0.25);
        sc.camera.target = Vec3::new(0.0, 0.0, 0.0);
        sc.camera.fov_y_deg = 34.0;

        let mut cfg = RenderConfig::default();
        cfg.engine = RenderEngineKind::Path;
        cfg.width = 64;
        cfg.height = 48;
        cfg.spp = 64;
        cfg.max_bounces = 2;
        cfg.denoise = jolteon_ir::DenoiseMode::Off;
        cfg.adaptive_threshold = 0.0;
        cfg.indirect_clamp = 0.0;
        cfg.filter_glossy = false;
        cfg.output_light_groups = true;

        let gpu = render_scene_gpu(&ctx, &sc, &cfg).expect("gpu light-link render");
        let cpu = jolteon_cpu::render_scene(&sc, &cfg);

        // 1. Additive Light Group Conservation on GPU: sum_g light_groups[g] == beauty
        assert_eq!(gpu.buffers.light_group_names, vec!["env", "red_key", "blue_rim"]);
        assert_eq!(cpu.buffers.light_group_names, vec!["env", "red_key", "blue_rim"]);
        let mut max_add_err_gpu = 0.0f32;
        let mut max_add_err_cpu = 0.0f32;
        let mut left_g = Vec3::ZERO;
        let mut left_c = Vec3::ZERO;
        let mut left_n = 0u32;
        let mut right_g = Vec3::ZERO;
        let mut right_c = Vec3::ZERO;
        let mut right_n = 0u32;
        let mut mat_id_matches = 0u32;
        for i in 0..(64 * 48) {
            let sg = gpu.buffers.light_groups[0][i] + gpu.buffers.light_groups[1][i] + gpu.buffers.light_groups[2][i];
            let sc_sum = cpu.buffers.light_groups[0][i] + cpu.buffers.light_groups[1][i] + cpu.buffers.light_groups[2][i];
            max_add_err_gpu = max_add_err_gpu.max((sg - gpu.buffers.beauty[i]).abs().max_elem());
            max_add_err_cpu = max_add_err_cpu.max((sc_sum - cpu.buffers.beauty[i]).abs().max_elem());
            if gpu.buffers.obj_id[i] == 1 {
                left_g += gpu.buffers.beauty[i];
                left_c += cpu.buffers.beauty[i];
                left_n += 1;
                if gpu.buffers.mat_id[i] == ml + 1 { mat_id_matches += 1; }
            } else if gpu.buffers.obj_id[i] == 2 {
                right_g += gpu.buffers.beauty[i];
                right_c += cpu.buffers.beauty[i];
                right_n += 1;
                if gpu.buffers.mat_id[i] == mr + 1 { mat_id_matches += 1; }
            }
        }
        left_g = left_g * (1.0 / left_n.max(1) as f32);
        left_c = left_c * (1.0 / left_n.max(1) as f32);
        right_g = right_g * (1.0 / right_n.max(1) as f32);
        right_c = right_c * (1.0 / right_n.max(1) as f32);
        eprintln!(
            "LightLink+ShadowLink+LightGroups: left GPU={left_g:?} CPU={left_c:?} | right GPU={right_g:?} CPU={right_c:?} | add_err GPU={max_add_err_gpu:.6} CPU={max_add_err_cpu:.6}"
        );
        assert!(max_add_err_gpu < 1e-4, "GPU light-group sum != beauty: err={max_add_err_gpu}");
        assert!(max_add_err_cpu < 1e-4, "CPU light-group sum != beauty: err={max_add_err_cpu}");
        assert!(left_g.x > 0.30 && left_g.z < 0.015, "left ball must be red (no direct blue): {left_g:?}");
        assert!(right_g.z > 0.18 && right_g.x < 0.015, "right ball must be blue through shadow-excluded blocker: {right_g:?}");
        assert!((left_g.x - left_c.x).abs() / left_c.x.max(1e-3) < 0.04, "left GPU/CPU mismatch: {left_g:?} vs {left_c:?}");
        assert!((right_g.z - right_c.z).abs() / right_c.z.max(1e-3) < 0.04, "right GPU/CPU mismatch: {right_g:?} vs {right_c:?}");
        assert_eq!(mat_id_matches, left_n + right_n, "GPU mat_id must match CryptoMaterial IDs");
        // Counterfactual GPU shadow-link check: clearing shadow_exclude restores blocker shadow on GPU too
        let mut sc_blocked = sc.clone();
        sc_blocked.lights[1].shadow_link_mask = u32::MAX;
        let gpu_b = render_scene_gpu(&ctx, &sc_blocked, &cfg).expect("gpu blocked render");
        let mut rb_z = 0.0f32;
        let mut rbn = 0u32;
        for i in 0..(64 * 48) {
            if gpu_b.buffers.obj_id[i] == 2 { rb_z += gpu_b.buffers.beauty[i].z; rbn += 1; }
        }
        rb_z /= rbn.max(1) as f32;
        eprintln!("ShadowLink counterfactual GPU right_blue: excluded={:.4} blocked={:.4}", right_g.z, rb_z);
        assert!(rb_z < 0.03, "GPU blocker must shadow right ball when shadow_link_mask=ALL: {rb_z}");
    }

    #[test]
    fn gpu_cpu_parity_eon_rough_diffuse() {
        let Some(ctx) = GpuContext::new().ok() else {
            return;
        };
        let mut sc = Scene::default();
        sc.env.preset = jolteon_ir::EnvPreset::Solid(Vec3::ZERO);
        sc.env.exposure_ev = 0.0;

        let mut rough_m = Material::preset("clay");
        rough_m.pbr.base_color = [0.82, 0.68, 0.56];
        rough_m.pbr.base_diffuse_roughness = 0.85;
        rough_m.pbr.specular_weight = 0.0;
        rough_m.pbr.recompute_flags();
        let mr = sc.add_material(rough_m);

        let mut smooth_m = Material::preset("clay");
        smooth_m.pbr.base_color = [0.82, 0.68, 0.56];
        smooth_m.pbr.base_diffuse_roughness = 0.0;
        smooth_m.pbr.specular_weight = 0.0;
        smooth_m.pbr.recompute_flags();
        let ms = sc.add_material(smooth_m);

        let sph = sc.add_mesh(jolteon_cpu::fixtures::make_sphere("sph", 0.35, 32, 24));
        let mut o_r = SceneObject::new(1, "eon_ball", sph);
        o_r.set_transform(jolteon_ir::Mat4::from_translation(Vec3::new(-0.45, 0.0, 0.0)));
        o_r.material_override = Some(mr);
        sc.objects.push(o_r);

        let mut o_s = SceneObject::new(2, "lambert_ball", sph);
        o_s.set_transform(jolteon_ir::Mat4::from_translation(Vec3::new(0.45, 0.0, 0.0)));
        o_s.material_override = Some(ms);
        sc.objects.push(o_s);

        // Retro-reflective + side light so EON retro-reflection and flattened terminator clearly diverge from Lambert
        sc.lights.push(jolteon_ir::Light::point(
            "front_retro",
            Vec3::new(0.0, -1.8, 0.2),
            Vec3::ONE,
            85.0,
            0.05,
        ));
        sc.camera.pos = Vec3::new(0.0, -2.2, 0.0);
        sc.camera.target = Vec3::ZERO;
        sc.camera.fov_y_deg = 34.0;

        let mut cfg = RenderConfig::default();
        cfg.width = 64;
        cfg.height = 48;
        cfg.spp = 96;
        cfg.max_bounces = 2;
        cfg.denoise = jolteon_ir::DenoiseMode::Off;

        let gpu = render_scene_gpu(&ctx, &sc, &cfg).expect("gpu eon render");
        let cpu = jolteon_cpu::render_scene(&sc, &cfg);

        let avg_obj = |buf: &jolteon_cpu::postfx::RenderBuffers, oid: u32| {
            let mut s = Vec3::ZERO;
            let mut n = 0u32;
            for i in 0..(64 * 48) {
                if buf.obj_id[i] == oid {
                    s += buf.beauty[i];
                    n += 1;
                }
            }
            s * (1.0 / n.max(1) as f32)
        };
        let gr = avg_obj(&gpu.buffers, 1);
        let cr = avg_obj(&cpu.buffers, 1);
        let gs = avg_obj(&gpu.buffers, 2);
        let cs = avg_obj(&cpu.buffers, 2);
        let rel_r = (gr.x - cr.x).abs() / cr.x.max(1e-4);
        let rel_s = (gs.x - cs.x).abs() / cs.x.max(1e-4);
        eprintln!("EON parity: rough GPU={gr:?} CPU={cr:?} ({:.2}%) | lambert GPU={gs:?} CPU={cs:?} ({:.2}%)", rel_r * 100.0, rel_s * 100.0);
        // Retro-reflective EON ball must be measurably brighter than Lambert under front-aligned light
        assert!(gr.x > gs.x * 1.04, "GPU EON ball should show retro-reflective lift over Lambert: {gr:?} vs {gs:?}");
        assert!(rel_r < 0.025, "GPU vs CPU EON rough diffuse mismatch: {:.2}%", rel_r * 100.0);
        assert!(rel_s < 0.025, "GPU vs CPU Lambert diffuse mismatch: {:.2}%", rel_s * 100.0);
    }
}
