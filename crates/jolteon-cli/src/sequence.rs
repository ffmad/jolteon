//! Pure-Rust photoreal movie & sequence engine (`jolteon sequence <job.json> --out <dir>`).
//!
//! Keeps the GPU/CPU device, compiled specialized pipelines, HDR environment alias tables,
//! resident BLAS/TLAS geometry, and unified-memory scratch buffers live across the entire
//! sequence while applying clean-room sequence accelerations:
//! 1. Exact camera + rig pose hold reuse (0 ms GPU work on identical consecutive frames).
//! 2. Fixed-eye rectilinear supersampled pan reprojection (one high-res wide-FOV trace for
//!    pure-rotation camera runs, followed by parallel 2×2 supersampled linear reprojection).
//! 3. Multi-threaded depth + normal + object-ID + perceptual-color-bounded temporal
//!    stabilization across a bounded sliding window (O(1) memory, zero ghosting, automatically
//!    bypassed across rig pose changes or when `--independent-frames` is active).
//! 4. Resident TLAS-only rigid animation pose updates (`GlbRig::apply_pose` + `update_transforms`).
//! 5. Async background PNG / FFmpeg MP4 writer overlapped with GPU tracing.

use super::BackendPref;
use jolteon_bvh::SceneBvh;
use jolteon_cpu::encode::{encode_openexr, encode_png_rgba};
use jolteon_cpu::env::{is_env_image_path, load_env_image, BakedEnv};
use jolteon_cpu::loaders::{load_glb_file_with_rig, load_scene_path, parse_json, GlbRig, JVal};
use jolteon_cpu::postfx::{self, RenderBuffers};
use jolteon_cpu::realtime::TemporalHistory;
use jolteon_cpu::sampler::parallel_for_chunks;
use jolteon_cpu::{render_scene_with_cache, RenderOutput};
use jolteon_ir::{
    kelvin_to_rgb, Camera, DenoiseMode, EnvPreset, Light, LightKind, RenderConfig,
    RenderEngineKind, Scene, ToneMapper, Vec3, PI,
};
use std::collections::{HashSet, VecDeque};
use std::fs;
use std::io::Write;
use std::path::{Path, PathBuf};
use std::process::{Command, ExitCode, Stdio};
use std::sync::mpsc;
use std::time::Instant;

const PAN_MIN_RUN: usize = 8;
const PAN_MAX_PIXELS: u64 = 4_194_304;
const TEMPORAL_RADIUS: usize = 3;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum CoordSpace {
    ZUp,
    GltfYUp,
}

impl CoordSpace {
    #[inline]
    fn to_zup(self, v: Vec3) -> Vec3 {
        match self {
            Self::ZUp => v,
            // Exact match to `Mat4::yup_to_zup()`: (x, y, z)_gltf -> (x, -z, y)_zup
            Self::GltfYUp => Vec3::new(v.x, -v.z, v.y),
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum EaseKind {
    Linear,
    Smoothstep,
    Hold,
}

#[derive(Clone, Debug)]
struct CameraKey {
    frame: usize,
    pos: Vec3,
    target: Vec3,
    up: Option<Vec3>,
    fov_deg: f32,
    roll_deg: f32,
    ease: EaseKind,
    rig_clip: Option<String>,
    rig_time: Option<f64>,
}

#[derive(Clone, Debug)]
struct FramePose {
    frame: usize,
    cam: Camera,
    rig_clip: Option<String>,
    rig_time: Option<f64>,
}

impl FramePose {
    fn same_rig(&self, other: &Self) -> bool {
        if self.rig_clip != other.rig_clip {
            return false;
        }
        match (self.rig_time, other.rig_time) {
            (None, None) => true,
            (Some(a), Some(b)) => (a - b).abs() < 1e-6,
            _ => false,
        }
    }

    fn same_state(&self, other: &Self) -> bool {
        self.same_rig(other)
            && (self.cam.pos - other.cam.pos).len() < 1e-5
            && (self.cam.target - other.cam.target).len() < 1e-5
            && (self.cam.up - other.cam.up).len() < 1e-5
            && (self.cam.fov_y_deg - other.cam.fov_y_deg).abs() < 1e-4
            && (self.cam.f_stop - other.cam.f_stop).abs() < 1e-4
            && (self.cam.focus_distance - other.cam.focus_distance).abs() < 1e-4
    }
}

#[derive(Clone, Debug)]
struct PanPlan {
    start: usize,
    end: usize, // exclusive
    super_cam: Camera,
    super_w: u32,
    super_h: u32,
    super_half_w: f32,
    super_half_h: f32,
    super_right: Vec3,
    super_up: Vec3,
    super_fwd: Vec3,
}

#[derive(Clone)]
struct CachedFrame {
    frame: usize,
    pose: FramePose,
    buffers: RenderBuffers,
    /// Pre-tonemapped RGBA8 when frame bypassed temporal stabilization (e.g. hold / pan / independent / cached).
    direct_rgba8: Option<Vec<u8>>,
    /// True if this frame is eligible for temporal stabilization (traced moving camera, static rig).
    temporal_eligible: bool,
    qa: FrameQa,
    cache_key: Option<String>,
    from_cache: bool,
}

struct EncodedFrame {
    frame: usize,
    rgba8: Vec<u8>,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum PreferMode {
    Default,
    Speed,
    Quality,
}

#[derive(Clone, Copy, Debug, Default)]
struct FrameQa {
    coverage_pct: f32,
    edge_clipped: bool,
    empty: bool,
    z_min_m: f32,
}

struct SequenceOpts {
    out_dir: Option<PathBuf>,
    backend: BackendPref,
    mode: Option<RenderEngineKind>,
    res: Option<(u32, u32)>,
    spp: Option<u32>,
    bounces: Option<u32>,
    fps: Option<u32>,
    tone: Option<ToneMapper>,
    denoise: Option<DenoiseMode>,
    ev: Option<f32>,
    env: Option<String>,
    env_rot: Option<f32>,
    env_ev: Option<f32>,
    guide_cell: Option<f32>,
    prefer: PreferMode,
    dry_run: bool,
    frame_cache: Option<PathBuf>,
    video: Option<String>,
    no_video: bool,
    save_frames: Option<bool>,
    independent_frames: bool,
    no_hold_reuse: bool,
    no_pan_reuse: bool,
    no_temporal: bool,
    exr_frames: HashSet<usize>,
    exr_first: bool,
    start_frame: Option<usize>,
    end_frame: Option<usize>,
    seed: u32,
}

impl Default for SequenceOpts {
    fn default() -> Self {
        Self {
            out_dir: None,
            backend: BackendPref::default_for_build(),
            mode: None,
            res: None,
            spp: None,
            bounces: None,
            fps: None,
            tone: None,
            denoise: None,
            ev: None,
            env: None,
            env_rot: None,
            env_ev: None,
            guide_cell: None,
            prefer: PreferMode::Default,
            dry_run: false,
            frame_cache: None,
            video: None,
            no_video: false,
            save_frames: None,
            independent_frames: false,
            no_hold_reuse: false,
            no_pan_reuse: false,
            no_temporal: false,
            exr_frames: HashSet::new(),
            exr_first: false,
            start_frame: None,
            end_frame: None,
            seed: 42,
        }
    }
}

pub(super) fn run(args: &[String]) -> ExitCode {
    if args.is_empty() || matches!(args[0].as_str(), "-h" | "--help") {
        print_sequence_usage();
        return ExitCode::SUCCESS;
    }
    let job_path = PathBuf::from(&args[0]);
    let mut opts = SequenceOpts::default();

    let mut i = 1;
    while i < args.len() {
        match args[i].as_str() {
            "--out" | "-o" if i + 1 < args.len() => {
                i += 1;
                opts.out_dir = Some(PathBuf::from(&args[i]));
            }
            "--backend" if i + 1 < args.len() => {
                i += 1;
                match BackendPref::parse(&args[i]) {
                    Ok(b) => opts.backend = b,
                    Err(e) => {
                        eprintln!("ERR [sequence]: {e}");
                        return ExitCode::from(2);
                    }
                }
            }
            "--mode" | "--engine" if i + 1 < args.len() => {
                i += 1;
                opts.mode = Some(match args[i].to_ascii_lowercase().as_str() {
                    "pt" | "path" | "cycles" => RenderEngineKind::Path,
                    "realtime" | "rt" | "live" => RenderEngineKind::Realtime,
                    _ => RenderEngineKind::Fast,
                });
            }
            "--res" if i + 1 < args.len() => {
                i += 1;
                if let Some((w, h)) = args[i].split_once('x').or_else(|| args[i].split_once('X')) {
                    if let (Ok(w), Ok(h)) = (w.parse(), h.parse()) {
                        opts.res = Some((w, h));
                    }
                }
            }
            "--spp" if i + 1 < args.len() => {
                i += 1;
                if let Ok(v) = args[i].parse() {
                    opts.spp = Some(v);
                }
            }
            "--bounces" | "--max-bounces" if i + 1 < args.len() => {
                i += 1;
                if let Ok(v) = args[i].parse() {
                    opts.bounces = Some(v);
                }
            }
            "--fps" if i + 1 < args.len() => {
                i += 1;
                if let Ok(v) = args[i].parse() {
                    opts.fps = Some(v);
                }
            }
            "--tone" if i + 1 < args.len() => {
                i += 1;
                opts.tone = ToneMapper::from_str_opt(&args[i]);
            }
            "--denoise" if i + 1 < args.len() => {
                i += 1;
                opts.denoise = Some(match args[i].to_ascii_lowercase().as_str() {
                    "off" => DenoiseMode::Off,
                    "fast" => DenoiseMode::Fast3x3,
                    "oidn" | "hq" => DenoiseMode::Oidn,
                    _ => DenoiseMode::Atrous5x5,
                });
            }
            "--guide" => {
                opts.guide_cell = Some(-1.0);
            }
            "--guide-cell" if i + 1 < args.len() => {
                i += 1;
                if let Ok(v) = args[i].parse::<f32>() {
                    opts.guide_cell = Some(v.max(0.0));
                }
            }
            "--prefer" if i + 1 < args.len() => {
                i += 1;
                opts.prefer = match args[i].to_ascii_lowercase().as_str() {
                    "speed" | "draft" | "fast" => PreferMode::Speed,
                    "quality" | "hero" | "final" => PreferMode::Quality,
                    _ => PreferMode::Default,
                };
            }
            "--dry-run" => {
                opts.dry_run = true;
            }
            "--frame-cache" if i + 1 < args.len() => {
                i += 1;
                opts.frame_cache = Some(PathBuf::from(&args[i]));
            }
            "--ev" if i + 1 < args.len() => {
                i += 1;
                opts.ev = args[i].parse().ok();
            }
            "--env" if i + 1 < args.len() => {
                i += 1;
                opts.env = Some(args[i].clone());
            }
            "--env-rot" if i + 1 < args.len() => {
                i += 1;
                opts.env_rot = args[i].parse().ok();
            }
            "--env-ev" if i + 1 < args.len() => {
                i += 1;
                opts.env_ev = args[i].parse().ok();
            }
            "--video" if i + 1 < args.len() => {
                i += 1;
                opts.video = Some(args[i].clone());
            }
            "--no-video" => opts.no_video = true,
            "--save-frames" => opts.save_frames = Some(true),
            "--no-save-frames" => opts.save_frames = Some(false),
            "--independent-frames" => opts.independent_frames = true,
            "--no-hold-reuse" => opts.no_hold_reuse = true,
            "--no-pan-reuse" => opts.no_pan_reuse = true,
            "--no-temporal" => opts.no_temporal = true,
            "--exr-first" => opts.exr_first = true,
            "--exr-frames" if i + 1 < args.len() => {
                i += 1;
                for tok in args[i].split(',') {
                    if let Ok(idx) = tok.trim().parse::<usize>() {
                        opts.exr_frames.insert(idx);
                    }
                }
            }
            "--start-frame" if i + 1 < args.len() => {
                i += 1;
                opts.start_frame = args[i].parse().ok();
            }
            "--end-frame" if i + 1 < args.len() => {
                i += 1;
                opts.end_frame = args[i].parse().ok();
            }
            "--seed" if i + 1 < args.len() => {
                i += 1;
                if let Ok(v) = args[i].parse() {
                    opts.seed = v;
                }
            }
            _ => {}
        }
        i += 1;
    }

    match run_sequence(&job_path, &opts) {
        Ok(()) => ExitCode::SUCCESS,
        Err(e) => {
            eprintln!("ERR [sequence]: {e}");
            ExitCode::from(1)
        }
    }
}

fn print_sequence_usage() {
    println!(
        r#"Usage: jolteon sequence <job.json> --out <dir> [options]

Photoreal sequence & movie renderer with resident Metal 3 / CPU acceleration:
  --out DIR               Output directory (default: <job>_out)
  --backend auto|cpu|gpu  Compute backend (default: auto)
  --mode pt|fast|realtime Engine mode (default: pt)
  --res WxH               Override output resolution
  --spp N                 Override samples per pixel
  --bounces N             Override max path bounces
  --fps N                 Override frame rate (default: 24)
  --tone NAME             Override tone mapper (agx, agx_punchy, pbr_neutral, aces, filmic, standard)
  --denoise atrous|fast|oidn|off Override denoiser (oidn = AOV-guided Intel OIDN)
  --guide                 Enable auto world-space GPU path guiding
  --guide-cell FLOAT      Explicit world-space path guiding cell width in meters
  --prefer speed|quality  Preset (speed: 32 spp MetalRR; quality: 256 spp AOV-OIDN + interior guide)
  --dry-run               Validate job, inspect geometry/cache/OIDN, print JSON recommendations without rendering
  --frame-cache DIR       Content-hashed per-frame cache directory for instant incremental re-renders
  --ev FLOAT              Override camera exposure EV
  --env auto|PRESET|FILE  Override environment (auto detects product studio vs. outdoor sky+haze)
  --env-rot DEG           Override environment azimuth rotation
  --env-ev FLOAT          Override environment EV offset
  --video FILE.mp4        Write H.264 MP4 via ffmpeg (default: <out>/sequence.mp4 if ffmpeg is present)
  --no-video              Skip MP4 encoding
  --save-frames           Also write PNG frames into <out>/frames/frame_XXXX.png
  --exr-first             Write linear multi-AOV OpenEXR for frame 0
  --exr-frames 0,24,...   Write linear multi-AOV OpenEXR for specific frame indices
  --independent-frames    Disable hold reuse, pan supersampling, and temporal stabilization
  --no-hold-reuse         Disable exact hold-frame reuse
  --no-pan-reuse          Disable fixed-eye supersampled pan reprojection
  --no-temporal           Disable depth+normal+color temporal stabilization
  --start-frame N         Optional inclusive start frame
  --end-frame N           Optional inclusive end frame
  --seed N                Base RNG seed (default: 42)"#
    );
}

fn resolve_rel_path(base_dir: &Path, raw: &str) -> PathBuf {
    let p = Path::new(raw);
    if p.is_absolute() {
        p.to_path_buf()
    } else {
        base_dir.join(p)
    }
}

fn apply_auto_env_and_haze(scene: &mut Scene, cfg: &RenderConfig, fog_explicit: bool) -> &'static str {
    let b = scene.hero_bounds(cfg.include_collision_hulls, cfg.lod_level);
    let ext = b.extent();
    let span = ext.x.max(ext.y);
    let height = ext.z;
    if !b.is_valid() || span < 2.5 {
        scene.env.preset = EnvPreset::StudioSoft;
        if !fog_explicit {
            scene.volume.density = 0.0;
        }
        "studio_auto"
    } else if span >= 10.0 && span >= 2.0 * height.max(0.1) {
        scene.env.preset = EnvPreset::ClearDaySky;
        if !fog_explicit {
            scene.volume.density = -(0.02f32.ln()) / (40.0 * span).max(1000.0);
            scene.volume.color = Vec3::new(0.90, 0.93, 0.98);
            scene.volume.anisotropy = 0.65;
            scene.volume.height_falloff = 0.02;
            scene.volume.height_base = b.min.z;
            scene.volume.max_distance = (span * 3.0).max(80.0);
        }
        "outdoor_auto"
    } else {
        scene.env.preset = EnvPreset::ArchOvercast;
        if !fog_explicit {
            scene.volume.density = 0.0;
        }
        "interior_auto"
    }
}

struct Hash128 {
    a: u64,
    b: u64,
}

impl Hash128 {
    fn new() -> Self {
        Self {
            a: 0xcbf2_9ce4_8422_2325,
            b: 0x9e37_79b9_7f4a_7c15,
        }
    }

    #[inline]
    fn update(&mut self, bytes: &[u8]) {
        for &byte in bytes {
            self.a ^= byte as u64;
            self.a = self.a.wrapping_mul(0x0000_0100_0000_01B3);
            self.b = self.b.rotate_left(7) ^ (byte as u64).wrapping_mul(0x94d0_49bb_1331_11eb);
            self.b = self.b.wrapping_mul(0xbf58_476d_1ce4_e5b9);
        }
    }

    #[inline]
    fn f32(&mut self, v: f32) {
        self.update(&v.to_bits().to_le_bytes());
    }

    #[inline]
    fn vec3(&mut self, v: Vec3) {
        self.f32(v.x);
        self.f32(v.y);
        self.f32(v.z);
    }

    fn finish(self) -> [u64; 2] {
        [self.a, self.b]
    }

    fn finish_hex(self) -> String {
        format!("{:016x}{:016x}", self.a, self.b)
    }
}

fn hash_file_content_128(path: &Path) -> [u64; 2] {
    let mut h = Hash128::new();
    h.update(b"FILE128:");
    match fs::read(path) {
        Ok(bytes) => {
            h.update(&(bytes.len() as u64).to_le_bytes());
            h.update(&bytes);
        }
        Err(_) => {
            h.update(b"UNREADABLE:");
            h.update(path.to_string_lossy().as_bytes());
        }
    }
    h.finish()
}

fn hash_scene_look_128(scene: &Scene, env_sig: &str) -> [u64; 2] {
    let mut h = Hash128::new();
    h.update(b"LOOK2:");
    h.update(&(env_sig.len() as u64).to_le_bytes());
    h.update(env_sig.as_bytes());
    h.f32(scene.env.rotation_deg);
    h.f32(scene.env.exposure_ev);
    h.f32(scene.env.bg_exposure_ev);
    h.f32(scene.env.bg_blur);
    match &scene.env.preset {
        EnvPreset::StudioSoft => h.update(&[1]),
        EnvPreset::Studio3Point => h.update(&[2]),
        EnvPreset::ProductDarkRim => h.update(&[3]),
        EnvPreset::ArchOvercast => h.update(&[4]),
        EnvPreset::ClearDaySky => h.update(&[5]),
        EnvPreset::GoldenHourSky => h.update(&[6]),
        EnvPreset::PhysicalSky {
            sun_elevation_deg,
            sun_azimuth_deg,
            air_density,
            dust_density,
            ozone_density,
            altitude_m,
        } => {
            h.update(&[7]);
            for v in [
                *sun_elevation_deg,
                *sun_azimuth_deg,
                *air_density,
                *dust_density,
                *ozone_density,
                *altitude_m,
            ] {
                h.f32(v);
            }
        }
        EnvPreset::Solid(c) => {
            h.update(&[8]);
            h.vec3(*c);
        }
        EnvPreset::Hdri(tex) => {
            h.update(&[9]);
            h.update(&tex.width.to_le_bytes());
            h.update(&tex.height.to_le_bytes());
            h.update(&[u8::from(tex.is_srgb)]);
            h.update(&(tex.rgba8.len() as u64).to_le_bytes());
            h.update(&tex.rgba8);
            h.update(&(tex.rgba32f.len() as u64).to_le_bytes());
            for &v in tex.rgba32f.iter() {
                h.f32(v);
            }
        }
    }
    // Full volumetric fog / participating medium state
    h.update(b"VOL:");
    h.f32(scene.volume.density);
    h.vec3(scene.volume.color);
    h.f32(scene.volume.anisotropy);
    h.f32(scene.volume.height_falloff);
    h.f32(scene.volume.height_base);
    h.f32(scene.volume.max_distance);
    h.vec3(scene.volume.emission);

    // Every explicit light in the scene
    h.update(b"LIGHTS:");
    h.update(&(scene.lights.len() as u64).to_le_bytes());
    for l in &scene.lights {
        h.update(&[u8::from(l.mesh_emitter), u8::from(l.visible_camera)]);
        match l.kind {
            LightKind::AreaRect {
                size_x,
                size_y,
                spread_rad,
            } => {
                h.update(&[1]);
                h.f32(size_x);
                h.f32(size_y);
                h.f32(spread_rad);
            }
            LightKind::AreaDisk { radius, spread_rad } => {
                h.update(&[2]);
                h.f32(radius);
                h.f32(spread_rad);
            }
            LightKind::Sun {
                angular_diameter_rad,
            } => {
                h.update(&[3]);
                h.f32(angular_diameter_rad);
            }
            LightKind::Point { radius } => {
                h.update(&[4]);
                h.f32(radius);
            }
            LightKind::Spot {
                radius,
                outer_angle_rad,
                blend,
            } => {
                h.update(&[5]);
                h.f32(radius);
                h.f32(outer_angle_rad);
                h.f32(blend);
            }
        }
        h.vec3(l.pos);
        h.vec3(l.dir);
        h.vec3(l.up);
        h.vec3(l.color);
        h.f32(l.power);
        h.f32(l.falloff_smooth);
        h.f32(l.feather);
        if let Some((tid, scale)) = l.angular_profile {
            h.update(&[1]);
            h.update(&tid.to_le_bytes());
            h.f32(scale);
        } else {
            h.update(&[0]);
        }
    }
    h.finish()
}

fn hash_pose(h: &mut Hash128, p: &FramePose) {
    for v in [
        p.cam.pos.x, p.cam.pos.y, p.cam.pos.z,
        p.cam.target.x, p.cam.target.y, p.cam.target.z,
        p.cam.up.x, p.cam.up.y, p.cam.up.z,
        p.cam.fov_y_deg, p.cam.f_stop, p.cam.focus_distance,
    ] {
        h.f32(v);
    }
    if let Some(ref clip) = p.rig_clip {
        h.update(&[1]);
        h.update(&(clip.len() as u64).to_le_bytes());
        h.update(clip.as_bytes());
    } else {
        h.update(&[0]);
    }
    if let Some(t) = p.rig_time {
        h.update(&[1]);
        h.update(&((t * 1e6).round() as i64).to_le_bytes());
    } else {
        h.update(&[0]);
    }
}

#[allow(clippy::too_many_arguments)]
fn compute_frame_cache_key(
    model_hash: [u64; 2],
    scene_look_hash: [u64; 2],
    backend_label: &str,
    cfg: &RenderConfig,
    poses: &[FramePose],
    idx: usize,
    allow_temporal: bool,
    pan_group: Option<(usize, usize, u32, u32)>,
    hold_source_frame: Option<usize>,
) -> String {
    let mut h = Hash128::new();
    h.update(b"JFC2");
    h.update(&model_hash[0].to_le_bytes());
    h.update(&model_hash[1].to_le_bytes());
    h.update(&scene_look_hash[0].to_le_bytes());
    h.update(&scene_look_hash[1].to_le_bytes());
    h.update(&(backend_label.len() as u64).to_le_bytes());
    h.update(backend_label.as_bytes());
    h.update(&cfg.width.to_le_bytes());
    h.update(&cfg.height.to_le_bytes());
    h.update(&cfg.spp.to_le_bytes());
    h.update(&cfg.max_bounces.to_le_bytes());
    h.update(&[
        cfg.engine as u8,
        cfg.tonemap as u8,
        cfg.denoise as u8,
        u8::from(cfg.auto_exposure),
        u8::from(cfg.transparent_bg),
        u8::from(cfg.include_collision_hulls),
        cfg.lod_level,
    ]);
    h.f32(cfg.exposure_ev);
    h.f32(cfg.guide_cell);
    h.f32(cfg.indirect_clamp);
    h.f32(cfg.bloom_strength);
    h.f32(cfg.lens_dirt);
    h.f32(cfg.lens_dispersion);
    // Hash base seed, target frame index, AND the actual source frame/effective ZSobol seed
    // (binding hold-reuse copies to their origin frame so a `--no-hold-reuse` run can never
    // alias a cached held copy as an independently sampled frame).
    let source_frame = hold_source_frame.unwrap_or(poses[idx].frame);
    let effective_seed = cfg
        .seed
        .wrapping_add((source_frame as u32).wrapping_mul(2654435761));
    h.update(&cfg.seed.to_le_bytes());
    h.update(&effective_seed.to_le_bytes());
    h.update(&(poses[idx].frame as u64).to_le_bytes());
    match hold_source_frame {
        Some(src) => {
            h.update(&[1]);
            h.update(&(src as u64).to_le_bytes());
        }
        None => {
            h.update(&[0]);
        }
    }
    h.update(&[u8::from(allow_temporal)]);
    if let Some((ps, pe, sw, sh)) = pan_group {
        h.update(&[1]);
        h.update(&(ps as u64).to_le_bytes());
        h.update(&(pe as u64).to_le_bytes());
        h.update(&sw.to_le_bytes());
        h.update(&sh.to_le_bytes());
        h.update(&(poses[ps].frame as u64).to_le_bytes());
    } else {
        h.update(&[0]);
    }
    hash_pose(&mut h, &poses[idx]);
    if allow_temporal {
        let lo = idx.saturating_sub(TEMPORAL_RADIUS);
        let hi = (idx + TEMPORAL_RADIUS).min(poses.len() - 1);
        for k in lo..=hi {
            if k != idx {
                h.update(&((k as i64 - idx as i64).to_le_bytes()));
                hash_pose(&mut h, &poses[k]);
            }
        }
    }
    h.finish_hex()
}

fn is_valid_frame_cache(dir: &Path, key: &str, w: u32, h: u32) -> bool {
    use std::io::Read;
    let p = dir.join(format!("{key}.jfc"));
    let Ok(meta) = fs::metadata(&p) else {
        return false;
    };
    let expected_len = 26u64.saturating_add((w as u64) * (h as u64) * 4);
    if !meta.is_file() || meta.len() != expected_len {
        return false;
    }
    let Ok(mut f) = fs::File::open(&p) else {
        return false;
    };
    let mut hdr = [0u8; 12];
    if f.read_exact(&mut hdr).is_err() || &hdr[0..4] != b"JFC2" {
        return false;
    }
    let cw = u32::from_le_bytes([hdr[4], hdr[5], hdr[6], hdr[7]]);
    let ch = u32::from_le_bytes([hdr[8], hdr[9], hdr[10], hdr[11]]);
    cw == w && ch == h
}

/// Decide which frames may skip tracing via RGBA8 `.jfc` cache hits.
///
/// Guarantees:
/// 1. Any frame requesting linear OpenEXR output (`exr_frames`) never skips via RGBA8 cache.
/// 2. Any frame in a hold run whose downstream held frame requests OpenEXR never skips via
///    RGBA8 cache, so the hold chain preserves real `W x H` linear AOV buffers (matching cold
///    renders bit-for-bit instead of cloning 1x1 cached placeholders).
/// 3. When temporal stabilization is active, any frame within `TEMPORAL_RADIUS` of a same-rig
///    frame that must trace never skips via RGBA8 cache.
fn compute_skip_via_cache(
    poses: &[FramePose],
    cache_hits: &[bool],
    hold_source_for_frame: &[Option<usize>],
    exr_frames: &HashSet<usize>,
    allow_hold: bool,
    allow_temporal: bool,
) -> Vec<bool> {
    let n = poses.len();
    let mut must_trace_linear = vec![false; n];
    for k in 0..n {
        if !cache_hits[k] || exr_frames.contains(&poses[k].frame) {
            must_trace_linear[k] = true;
            continue;
        }
        if allow_hold {
            let root_k = hold_source_for_frame[k].unwrap_or(poses[k].frame);
            let downstream_hold_needs_exr = ((k + 1)..n).any(|j| {
                hold_source_for_frame[j] == Some(root_k) && exr_frames.contains(&poses[j].frame)
            });
            if downstream_hold_needs_exr {
                must_trace_linear[k] = true;
            }
        }
    }

    let mut skip = vec![false; n];
    for k in 0..n {
        if must_trace_linear[k] {
            continue;
        }
        if !allow_temporal {
            skip[k] = true;
            continue;
        }
        let lo = k.saturating_sub(TEMPORAL_RADIUS);
        let hi = (k + TEMPORAL_RADIUS).min(n - 1);
        let neighbor_needs_me = (lo..=hi)
            .any(|j| j != k && must_trace_linear[j] && poses[j].same_rig(&poses[k]));
        skip[k] = !neighbor_needs_me;
    }
    skip
}

fn read_frame_cache(dir: &Path, key: &str, w: u32, h: u32) -> Option<(Vec<u8>, FrameQa)> {
    let p = dir.join(format!("{key}.jfc"));
    let bytes = fs::read(p).ok()?;
    let expected_rgba = (w as usize) * (h as usize) * 4;
    if bytes.len() != 26 + expected_rgba || &bytes[0..4] != b"JFC2" {
        return None;
    }
    let cw = u32::from_le_bytes(bytes[4..8].try_into().ok()?);
    let ch = u32::from_le_bytes(bytes[8..12].try_into().ok()?);
    if cw != w || ch != h {
        return None;
    }
    let coverage_pct = f32::from_le_bytes(bytes[12..16].try_into().ok()?);
    let edge_clipped = bytes[16] != 0;
    let empty = bytes[17] != 0;
    let z_min_m = f32::from_le_bytes(bytes[18..22].try_into().ok()?);
    let rgba8 = bytes[26..].to_vec();
    Some((
        rgba8,
        FrameQa {
            coverage_pct,
            edge_clipped,
            empty,
            z_min_m,
        },
    ))
}

fn write_frame_cache(dir: &Path, key: &str, w: u32, h: u32, rgba8: &[u8], qa: FrameQa) {
    let mut buf = Vec::with_capacity(26 + rgba8.len());
    buf.extend_from_slice(b"JFC2");
    buf.extend_from_slice(&w.to_le_bytes());
    buf.extend_from_slice(&h.to_le_bytes());
    buf.extend_from_slice(&qa.coverage_pct.to_le_bytes());
    buf.push(u8::from(qa.edge_clipped));
    buf.push(u8::from(qa.empty));
    buf.extend_from_slice(&qa.z_min_m.to_le_bytes());
    buf.extend_from_slice(&0u32.to_le_bytes());
    buf.extend_from_slice(rgba8);
    let tmp = dir.join(format!(".{key}.tmp"));
    let dst = dir.join(format!("{key}.jfc"));
    if fs::write(&tmp, &buf).is_ok() {
        let _ = fs::rename(&tmp, &dst);
    }
}

fn measure_frame_qa(buf: &RenderBuffers, z_min_m: f32) -> FrameQa {
    let w = buf.width as usize;
    let h = buf.height as usize;
    let total = (w * h).max(1);
    let mut hero_px = 0usize;
    let mut edge_clipped = false;
    for y in 0..h {
        let row = y * w;
        let on_y_edge = y == 0 || y + 1 == h;
        for x in 0..w {
            if buf.obj_id[row + x] != 0 {
                hero_px += 1;
                if !edge_clipped && (on_y_edge || x == 0 || x + 1 == w) {
                    edge_clipped = true;
                }
            }
        }
    }
    FrameQa {
        coverage_pct: (hero_px as f32 * 100.0) / total as f32,
        edge_clipped,
        empty: hero_px == 0,
        z_min_m,
    }
}

fn apply_env_spec(scene: &mut Scene, env_spec: &str, base_dir: &Path) -> Result<(), String> {
    if env_spec.is_empty() {
        return Ok(());
    }
    scene.env.preset = match env_spec {
        "studio_soft" => EnvPreset::StudioSoft,
        "studio_3point" => EnvPreset::Studio3Point,
        "product_dark_rim" => EnvPreset::ProductDarkRim,
        "arch_overcast" => EnvPreset::ArchOvercast,
        "clear_day_sky" => EnvPreset::ClearDaySky,
        "golden_hour_sky" => EnvPreset::GoldenHourSky,
        "sky" => EnvPreset::PhysicalSky {
            sun_elevation_deg: 38.0,
            sun_azimuth_deg: 40.0,
            air_density: 1.0,
            dust_density: 1.0,
            ozone_density: 1.0,
            altitude_m: 0.0,
        },
        other if is_env_image_path(other) => {
            let full = resolve_rel_path(base_dir, other);
            let bytes = fs::read(&full)
                .map_err(|e| format!("read env '{}': {e}", full.display()))?;
            let tex = load_env_image(&full.to_string_lossy(), &bytes)?;
            EnvPreset::Hdri(tex)
        }
        other => return Err(format!("unknown environment preset or file '{other}'")),
    };
    Ok(())
}

fn parse_lights(val: &JVal, coord: CoordSpace, scene: &mut Scene) -> Result<(), String> {
    let Some(arr) = val.as_arr() else {
        return Err("lights must be an array".into());
    };
    for (idx, lv) in arr.iter().enumerate() {
        let kind = lv.get("kind").and_then(JVal::as_str).unwrap_or("sun");
        let name = lv
            .get("name")
            .and_then(JVal::as_str)
            .map(str::to_string)
            .unwrap_or_else(|| format!("seq_light_{idx}"));
        let color = if let Some(k) = lv.get("kelvin").and_then(JVal::as_f32) {
            kelvin_to_rgb(k)
        } else if let Some(rgb) = lv.get("color").and_then(JVal::as_vec3) {
            Vec3::from_array(rgb)
        } else {
            Vec3::ONE
        };
        let power = lv.get("power").and_then(JVal::as_f32).unwrap_or(5.0);
        match kind {
            "sun" => {
                let dir_to_sun = lv
                    .get("dir_to_sun")
                    .and_then(JVal::as_vec3)
                    .map(|v| coord.to_zup(Vec3::from_array(v)))
                    .or_else(|| {
                        lv.get("dir")
                            .and_then(JVal::as_vec3)
                            .map(|v| -coord.to_zup(Vec3::from_array(v)))
                    })
                    .unwrap_or_else(|| Vec3::new(0.4, -0.5, 0.7).normalize());
                let angle_deg = lv.get("angle_deg").and_then(JVal::as_f32).unwrap_or(0.53);
                scene
                    .lights
                    .push(Light::sun(name, dir_to_sun, color, power, angle_deg));
            }
            "point" => {
                let pos = lv
                    .get("pos")
                    .and_then(JVal::as_vec3)
                    .map(|v| coord.to_zup(Vec3::from_array(v)))
                    .ok_or("point light missing pos")?;
                let radius = lv.get("radius").and_then(JVal::as_f32).unwrap_or(0.05);
                scene
                    .lights
                    .push(Light::point(name, pos, color, power, radius));
            }
            "area_rect" | "area" => {
                let pos = lv
                    .get("pos")
                    .and_then(JVal::as_vec3)
                    .map(|v| coord.to_zup(Vec3::from_array(v)))
                    .ok_or("area light missing pos")?;
                let target = lv
                    .get("target")
                    .and_then(JVal::as_vec3)
                    .map(|v| coord.to_zup(Vec3::from_array(v)))
                    .unwrap_or(Vec3::ZERO);
                let sx = lv.get("size_x").and_then(JVal::as_f32).unwrap_or(1.0);
                let sy = lv.get("size_y").and_then(JVal::as_f32).unwrap_or(1.0);
                scene
                    .lights
                    .push(Light::area_rect(name, pos, target, sx, sy, color, power));
            }
            "spot" => {
                let pos = lv
                    .get("pos")
                    .and_then(JVal::as_vec3)
                    .map(|v| coord.to_zup(Vec3::from_array(v)))
                    .ok_or("spot light missing pos")?;
                let dir = if let Some(t) = lv.get("target").and_then(JVal::as_vec3) {
                    (coord.to_zup(Vec3::from_array(t)) - pos).normalize()
                } else if let Some(d) = lv.get("dir").and_then(JVal::as_vec3) {
                    coord.to_zup(Vec3::from_array(d)).normalize()
                } else {
                    Vec3::new(0.0, 0.0, -1.0)
                };
                let outer_deg = lv.get("outer_deg").and_then(JVal::as_f32).unwrap_or(45.0);
                let blend = lv.get("blend").and_then(JVal::as_f32).unwrap_or(0.25);
                let radius = lv.get("radius").and_then(JVal::as_f32).unwrap_or(0.05);
                scene.lights.push(Light::spot(
                    name,
                    pos,
                    dir,
                    color,
                    power,
                    outer_deg * PI / 180.0,
                    blend,
                    radius,
                ));
            }
            other => return Err(format!("unsupported light kind '{other}'")),
        }
    }
    Ok(())
}

fn lens_mm_to_fov_y_deg(lens_mm: f32, aspect: f32) -> f32 {
    let fov_x = 2.0 * (18.0 / lens_mm.max(1.0)).atan();
    let fov_y = 2.0 * ((fov_x * 0.5).tan() / aspect.max(0.01)).atan();
    fov_y * (180.0 / PI)
}

fn parse_camera_keys(
    root: &JVal,
    coord: CoordSpace,
    aspect: f32,
    default_fov: f32,
) -> Result<(Vec<CameraKey>, usize), String> {
    let default_clip = root
        .get("rig_clip")
        .and_then(JVal::as_str)
        .map(str::to_string);
    let mut keys: Vec<CameraKey> = Vec::new();

    if let Some(arr) = root.get("camera_keys").and_then(JVal::as_arr) {
        for (idx, kv) in arr.iter().enumerate() {
            let frame = kv.get("frame").and_then(JVal::as_usize).unwrap_or(idx);
            let pos = kv
                .get("pos")
                .or_else(|| kv.get("eye"))
                .and_then(JVal::as_vec3)
                .map(|v| coord.to_zup(Vec3::from_array(v)))
                .ok_or_else(|| format!("camera_keys[{idx}] missing pos"))?;
            let target = kv
                .get("target")
                .or_else(|| kv.get("look_at"))
                .and_then(JVal::as_vec3)
                .map(|v| coord.to_zup(Vec3::from_array(v)))
                .ok_or_else(|| format!("camera_keys[{idx}] missing target"))?;
            let up = kv
                .get("up")
                .and_then(JVal::as_vec3)
                .map(|v| coord.to_zup(Vec3::from_array(v)).normalize());
            let fov_deg = if let Some(f) = kv.get("fov_deg").or_else(|| kv.get("fov")).and_then(JVal::as_f32) {
                f
            } else if let Some(mm) = kv.get("lens_mm").and_then(JVal::as_f32) {
                lens_mm_to_fov_y_deg(mm, aspect)
            } else {
                default_fov
            };
            let roll_deg = kv.get("roll_deg").and_then(JVal::as_f32).unwrap_or(0.0);
            let ease = match kv.get("ease").and_then(JVal::as_str).unwrap_or("linear") {
                "smoothstep" | "smooth" | "ease" => EaseKind::Smoothstep,
                "hold" | "step" => EaseKind::Hold,
                _ => EaseKind::Linear,
            };
            let rig_clip = kv
                .get("rig_clip")
                .and_then(JVal::as_str)
                .map(str::to_string)
                .or_else(|| default_clip.clone());
            let rig_time = kv.get("rig_time").and_then(|v| match v {
                JVal::Num(n) => Some(*n),
                _ => None,
            });
            keys.push(CameraKey {
                frame,
                pos,
                target,
                up,
                fov_deg: fov_deg.clamp(2.0, 150.0),
                roll_deg,
                ease,
                rig_clip,
                rig_time,
            });
        }
    } else if let Some(cam) = root.get("camera") {
        let pos = cam
            .get("pos")
            .or_else(|| cam.get("eye"))
            .and_then(JVal::as_vec3)
            .map(|v| coord.to_zup(Vec3::from_array(v)))
            .ok_or("camera missing pos")?;
        let target = cam
            .get("target")
            .or_else(|| cam.get("look_at"))
            .and_then(JVal::as_vec3)
            .map(|v| coord.to_zup(Vec3::from_array(v)))
            .ok_or("camera missing target")?;
        let up = cam
            .get("up")
            .and_then(JVal::as_vec3)
            .map(|v| coord.to_zup(Vec3::from_array(v)).normalize());
        let fov_deg = cam
            .get("fov_deg")
            .or_else(|| cam.get("fov"))
            .and_then(JVal::as_f32)
            .unwrap_or(default_fov);
        let roll_deg = cam.get("roll_deg").and_then(JVal::as_f32).unwrap_or(0.0);
        keys.push(CameraKey {
            frame: 0,
            pos,
            target,
            up,
            fov_deg: fov_deg.clamp(2.0, 150.0),
            roll_deg,
            ease: EaseKind::Linear,
            rig_clip: default_clip,
            rig_time: None,
        });
    } else {
        return Err("job JSON must specify `camera_keys` or `camera`".into());
    }

    if keys.is_empty() {
        return Err("camera_keys cannot be empty".into());
    }
    keys.sort_by_key(|k| k.frame);
    let max_key_frame = keys.last().map(|k| k.frame).unwrap_or(0);
    let total_frames = root
        .get("frames")
        .and_then(JVal::as_usize)
        .unwrap_or(max_key_frame + 1)
        .max(1);
    Ok((keys, total_frames))
}

fn build_camera_from_params(
    base_cam: &Camera,
    pos: Vec3,
    target: Vec3,
    up_opt: Option<Vec3>,
    fov_deg: f32,
    roll_deg: f32,
) -> Camera {
    let mut cam = base_cam.clone();
    cam.pos = pos;
    cam.target = target;
    cam.fov_y_deg = fov_deg;
    let base_up = up_opt.unwrap_or(Vec3::Z);
    if roll_deg.abs() > 1e-4 {
        cam.up = base_up;
        let (r, u, _f) = cam.basis();
        let rad = roll_deg * PI / 180.0;
        cam.up = (u * rad.cos() + r * rad.sin()).normalize();
    } else {
        cam.up = base_up;
    }
    cam
}

fn evaluate_poses(
    keys: &[CameraKey],
    total_frames: usize,
    fps: f64,
    base_cam: &Camera,
    default_rig_clip: Option<&str>,
    rig_fps: f64,
) -> Vec<FramePose> {
    let mut poses = Vec::with_capacity(total_frames);
    let mut ki = 0usize;
    for f in 0..total_frames {
        while ki + 1 < keys.len() && keys[ki + 1].frame <= f {
            ki += 1;
        }
        let k0 = &keys[ki];
        let (pos, target, up, fov, roll, rig_clip, rig_time) =
            if f <= k0.frame || ki + 1 >= keys.len() {
                let rt = k0.rig_time.or_else(|| {
                    if k0.rig_clip.is_some() || default_rig_clip.is_some() {
                        Some(f as f64 / rig_fps.max(1.0))
                    } else {
                        None
                    }
                });
                (
                    k0.pos,
                    k0.target,
                    k0.up,
                    k0.fov_deg,
                    k0.roll_deg,
                    k0.rig_clip.clone(),
                    rt,
                )
            } else {
                let k1 = &keys[ki + 1];
                let span = (k1.frame - k0.frame).max(1) as f32;
                let u_raw = ((f - k0.frame) as f32 / span).clamp(0.0, 1.0);
                let u = match k0.ease {
                    EaseKind::Linear => u_raw,
                    EaseKind::Smoothstep => u_raw * u_raw * (3.0 - 2.0 * u_raw),
                    EaseKind::Hold => 0.0,
                };
                let pos = k0.pos + (k1.pos - k0.pos) * u;
                let target = k0.target + (k1.target - k0.target) * u;
                let up = match (k0.up, k1.up) {
                    (Some(a), Some(b)) => Some((a + (b - a) * u).normalize()),
                    (Some(a), None) => Some(a),
                    (None, Some(b)) => Some(b),
                    (None, None) => None,
                };
                let fov = k0.fov_deg + (k1.fov_deg - k0.fov_deg) * u;
                let roll = k0.roll_deg + (k1.roll_deg - k0.roll_deg) * u;
                let rig_clip = k0.rig_clip.clone().or_else(|| k1.rig_clip.clone());
                let rig_time = match (k0.rig_time, k1.rig_time) {
                    (Some(t0), Some(t1)) if k0.rig_clip == k1.rig_clip => {
                        Some(t0 + (t1 - t0) * (u as f64))
                    }
                    (Some(t0), _) => Some(t0),
                    (None, _) if rig_clip.is_some() => Some(f as f64 / rig_fps.max(1.0)),
                    _ => None,
                };
                (pos, target, up, fov, roll, rig_clip, rig_time)
            };
        let final_clip = rig_clip.or_else(|| default_rig_clip.map(str::to_string));
        let final_time = if final_clip.is_some() {
            Some(rig_time.unwrap_or(f as f64 / fps.max(1.0)))
        } else {
            None
        };
        let cam = build_camera_from_params(base_cam, pos, target, up, fov, roll);
        poses.push(FramePose {
            frame: f,
            cam,
            rig_clip: final_clip,
            rig_time: final_time,
        });
    }
    poses
}

/// Detect contiguous fixed-eye pure-rotation camera runs that can be traced once as a
/// rectilinear supersampled wide-FOV frame and cleanly reprojected across the run.
fn detect_pan_plans(poses: &[FramePose], out_w: u32, out_h: u32) -> Vec<PanPlan> {
    let mut plans = Vec::new();
    let n = poses.len();
    let aspect = out_w as f32 / out_h.max(1) as f32;
    let mut i = 0usize;

    while i < n {
        // Find maximal contiguous run with identical eye pos, pinhole lens, and identical rig pose.
        let mut j = i + 1;
        while j < n
            && (poses[j].cam.pos - poses[i].cam.pos).len() < 1e-5
            && poses[j].cam.f_stop <= 0.01
            && poses[i].cam.f_stop <= 0.01
            && poses[j].same_rig(&poses[i])
        {
            j += 1;
        }
        let run_len = j - i;
        if run_len >= PAN_MIN_RUN {
            // Require at least 3 distinct orientations (pure holds are handled by zero-cost hold reuse).
            let mut distinct = 1usize;
            for k in (i + 1)..j {
                if !poses[k].same_state(&poses[k - 1]) {
                    distinct += 1;
                }
            }
            if distinct >= 3 {
                if let Some(plan) = try_build_pan_plan(&poses[i..j], i, out_w, out_h, aspect) {
                    plans.push(plan);
                }
            }
        }
        i = j;
    }
    plans
}

fn try_build_pan_plan(
    run: &[FramePose],
    start_idx: usize,
    out_w: u32,
    out_h: u32,
    aspect: f32,
) -> Option<PanPlan> {
    let mut sum_fwd = Vec3::ZERO;
    let mut sum_up = Vec3::ZERO;
    let mut min_d_theta = f32::INFINITY;

    for p in run {
        let (_r, u, f) = p.cam.basis();
        sum_fwd += f;
        sum_up += u;
        let half_h = (p.cam.fov_y_deg * 0.5 * PI / 180.0).tan();
        let d_theta = (2.0 * half_h) / out_h.max(1) as f32;
        min_d_theta = min_d_theta.min(d_theta);
    }
    if sum_fwd.len() < 1e-4 {
        return None;
    }
    let center_fwd = sum_fwd.normalize();
    let up_ref = if sum_up.len() > 1e-4 {
        sum_up.normalize()
    } else {
        Vec3::Z
    };
    let up_safe = if center_fwd.dot(up_ref).abs() > 0.999 {
        Vec3::Y
    } else {
        up_ref
    };
    let center_right = center_fwd.cross(up_safe).normalize();
    let center_up = center_right.cross(center_fwd).normalize();

    let mut max_tx = 0.0f32;
    let mut max_ty = 0.0f32;
    for p in run {
        let (r, u, f) = p.cam.basis();
        let half_h = (p.cam.fov_y_deg * 0.5 * PI / 180.0).tan();
        let half_w = half_h * aspect;
        for sx in [-1.0f32, 1.0] {
            for sy in [-1.0f32, 1.0] {
                let dir = (f + r * (sx * half_w) + u * (sy * half_h)).normalize();
                let dz = dir.dot(center_fwd);
                if dz <= 0.30 {
                    return None;
                }
                let tx = (dir.dot(center_right) / dz).abs();
                let ty = (dir.dot(center_up) / dz).abs();
                max_tx = max_tx.max(tx);
                max_ty = max_ty.max(ty);
            }
        }
    }
    // Keep rectilinear projection well below extreme edge stretching (~106 deg H, ~98 deg V max).
    if max_tx > 1.35 || max_ty > 1.15 {
        return None;
    }

    let super_half_w = max_tx * 1.02;
    let super_half_h = max_ty * 1.02;
    let mut super_w = ((2.0 * super_half_w / min_d_theta) * 1.15).ceil() as u32;
    let mut super_h = ((2.0 * super_half_h / min_d_theta) * 1.15).ceil() as u32;
    super_w = (super_w.max(out_w) + 1) & !1;
    super_h = (super_h.max(out_h) + 1) & !1;

    let raw_px = (super_w as u64) * (super_h as u64);
    let mut density_ratio = 1.15f32;
    if raw_px > PAN_MAX_PIXELS {
        let scale = (PAN_MAX_PIXELS as f64 / raw_px as f64).sqrt() as f32;
        density_ratio *= scale;
        super_w = (((super_w as f32 * scale).floor() as u32) & !1).max(64);
        super_h = (((super_h as f32 * scale).floor() as u32) & !1).max(64);
    }
    if density_ratio < 0.92 {
        return None;
    }
    let super_px = (super_w as u64) * (super_h as u64);
    let normal_px = (run.len() as u64) * (out_w as u64) * (out_h as u64);
    if super_px * 100 >= normal_px * 55 {
        return None;
    }

    let mut super_cam = run[0].cam.clone();
    super_cam.target = super_cam.pos + center_fwd;
    super_cam.up = center_up;
    // Camera uses aspect = super_w / super_h; adjust half_w so actual aspect matches exact span.
    let super_aspect = super_w as f32 / super_h.max(1) as f32;
    let needed_half_h = super_half_h.max(super_half_w / super_aspect);
    let actual_half_w = needed_half_h * super_aspect;
    super_cam.fov_y_deg = 2.0 * needed_half_h.atan() * (180.0 / PI);

    Some(PanPlan {
        start: start_idx,
        end: start_idx + run.len(),
        super_cam,
        super_w,
        super_h,
        super_half_w: actual_half_w,
        super_half_h: needed_half_h,
        super_right: center_right,
        super_up: center_up,
        super_fwd: center_fwd,
    })
}

/// Reproject one output frame from a fixed-eye wide-FOV supersampled linear buffer using
/// 2×2 stratified bilinear linear-HDR filtering across CPU threads.
fn reproject_pan_frame(
    plan: &PanPlan,
    super_buf: &RenderBuffers,
    target_cam: &Camera,
    out_w: u32,
    out_h: u32,
) -> RenderBuffers {
    let n = (out_w * out_h) as usize;
    let mut out = RenderBuffers::new(out_w, out_h, 0);
    let (r, u, f) = target_cam.basis();
    let aspect = out_w as f32 / out_h.max(1) as f32;
    let half_h = (target_cam.fov_y_deg * 0.5 * PI / 180.0).tan();
    let half_w = half_h * aspect;
    let sw = plan.super_w as usize;
    let sh = plan.super_h as usize;
    let sw_f = plan.super_w as f32;
    let sh_f = plan.super_h as f32;
    let ow = out_w as usize;
    let oh = out_h as usize;
    let inv_ow = 1.0 / ow as f32;
    let inv_oh = 1.0 / oh as f32;

    let beauty_ptr = out.beauty.as_mut_ptr() as usize;
    let alpha_ptr = out.alpha.as_mut_ptr() as usize;
    let depth_ptr = out.depth.as_mut_ptr() as usize;
    let normal_ptr = out.normal.as_mut_ptr() as usize;
    let oid_ptr = out.obj_id.as_mut_ptr() as usize;

    const SUB: [(f32, f32); 4] = [(0.25, 0.25), (0.75, 0.25), (0.25, 0.75), (0.75, 0.75)];

    parallel_for_chunks(oh, |py| {
        let row_off = py * ow;
        // SAFETY: each thread owns distinct row `py`.
        let beauty_row = unsafe { std::slice::from_raw_parts_mut((beauty_ptr as *mut Vec3).add(row_off), ow) };
        let alpha_row = unsafe { std::slice::from_raw_parts_mut((alpha_ptr as *mut f32).add(row_off), ow) };
        let depth_row = unsafe { std::slice::from_raw_parts_mut((depth_ptr as *mut f32).add(row_off), ow) };
        let normal_row = unsafe { std::slice::from_raw_parts_mut((normal_ptr as *mut Vec3).add(row_off), ow) };
        let oid_row = unsafe { std::slice::from_raw_parts_mut((oid_ptr as *mut u32).add(row_off), ow) };

        for px in 0..ow {
            let mut c_acc = Vec3::ZERO;
            let mut a_acc = 0.0f32;
            for &(ox, oy) in &SUB {
                let sx = (px as f32 + ox) * inv_ow;
                let sy = (py as f32 + oy) * inv_oh;
                let ndc_x = 2.0 * sx - 1.0;
                let ndc_y = 1.0 - 2.0 * sy;
                let d = (f + r * (ndc_x * half_w) + u * (ndc_y * half_h)).normalize();
                let dz = d.dot(plan.super_fwd).max(1e-4);
                let px_s = 0.5 * (d.dot(plan.super_right) / (dz * plan.super_half_w) + 1.0) * sw_f - 0.5;
                let py_s = 0.5 * (1.0 - d.dot(plan.super_up) / (dz * plan.super_half_h)) * sh_f - 0.5;
                let (c, a) = sample_bilinear_beauty_alpha(super_buf, sw, sh, px_s, py_s);
                c_acc += c;
                a_acc += a;
            }
            beauty_row[px] = c_acc * 0.25;
            alpha_row[px] = a_acc * 0.25;

            // Center ray G-buffer nearest sample for downstream EXR / boundary continuity
            let sx = (px as f32 + 0.5) * inv_ow;
            let sy = (py as f32 + 0.5) * inv_oh;
            let ndc_x = 2.0 * sx - 1.0;
            let ndc_y = 1.0 - 2.0 * sy;
            let d = (f + r * (ndc_x * half_w) + u * (ndc_y * half_h)).normalize();
            let dz = d.dot(plan.super_fwd).max(1e-4);
            let ix = ((0.5 * (d.dot(plan.super_right) / (dz * plan.super_half_w) + 1.0) * sw_f)
                .floor() as isize)
                .clamp(0, sw as isize - 1) as usize;
            let iy = ((0.5 * (1.0 - d.dot(plan.super_up) / (dz * plan.super_half_h)) * sh_f)
                .floor() as isize)
                .clamp(0, sh as isize - 1) as usize;
            let sidx = iy * sw + ix;
            depth_row[px] = super_buf.depth[sidx];
            normal_row[px] = super_buf.normal[sidx];
            oid_row[px] = super_buf.obj_id[sidx];
        }
    });

    debug_assert_eq!(out.beauty.len(), n);
    out
}

#[inline(always)]
fn sample_bilinear_beauty_alpha(buf: &RenderBuffers, w: usize, h: usize, fx: f32, fy: f32) -> (Vec3, f32) {
    let cx = fx.clamp(0.0, (w - 1) as f32);
    let cy = fy.clamp(0.0, (h - 1) as f32);
    let x0 = cx.floor() as usize;
    let y0 = cy.floor() as usize;
    let x1 = (x0 + 1).min(w - 1);
    let y1 = (y0 + 1).min(h - 1);
    let tx = cx - x0 as f32;
    let ty = cy - y0 as f32;
    let i00 = y0 * w + x0;
    let i10 = y0 * w + x1;
    let i01 = y1 * w + x0;
    let i11 = y1 * w + x1;
    let w00 = (1.0 - tx) * (1.0 - ty);
    let w10 = tx * (1.0 - ty);
    let w01 = (1.0 - tx) * ty;
    let w11 = tx * ty;
    let c = buf.beauty[i00] * w00 + buf.beauty[i10] * w10 + buf.beauty[i01] * w01 + buf.beauty[i11] * w11;
    let a = buf.alpha[i00] * w00 + buf.alpha[i10] * w10 + buf.alpha[i01] * w01 + buf.alpha[i11] * w11;
    (c, a)
}

#[inline(always)]
fn compress_rgb(c: Vec3) -> Vec3 {
    let x = c.x.max(0.0);
    let y = c.y.max(0.0);
    let z = c.z.max(0.0);
    Vec3::new(x / (1.0 + x), y / (1.0 + y), z / (1.0 + z))
}

/// Multi-threaded depth + normal + object-ID + color-bounded temporal stabilizer for path-traced
/// camera motion across a sliding window of neighboring frames.
fn temporal_stabilize_frame(center: &CachedFrame, window: &VecDeque<CachedFrame>) -> Vec<Vec3> {
    let w = center.buffers.width as usize;
    let h = center.buffers.height as usize;
    let n = w * h;
    if !center.temporal_eligible || window.len() <= 1 {
        return center.buffers.beauty.clone();
    }

    // Collect valid neighbor references (same rig pose, different frame index, within TEMPORAL_RADIUS).
    struct Neighbor<'a> {
        dt: f32,
        buf: &'a RenderBuffers,
        pos: Vec3,
        right: Vec3,
        up: Vec3,
        fwd: Vec3,
        half_w: f32,
        half_h: f32,
        z_near: f32,
    }
    let aspect = w as f32 / h.max(1) as f32;
    let mut neighbors: Vec<Neighbor<'_>> = Vec::new();
    for cand in window {
        if cand.frame == center.frame {
            continue;
        }
        if cand.from_cache
            || cand.buffers.width != center.buffers.width
            || cand.buffers.height != center.buffers.height
        {
            continue;
        }
        let dt = cand.frame.abs_diff(center.frame);
        if dt == 0 || dt > TEMPORAL_RADIUS {
            continue;
        }
        if !cand.pose.same_rig(&center.pose) {
            continue;
        }
        let (r, u, f) = cand.pose.cam.basis();
        let hh = (cand.pose.cam.fov_y_deg * 0.5 * PI / 180.0).tan();
        let hw = hh * aspect;
        neighbors.push(Neighbor {
            dt: dt as f32,
            buf: &cand.buffers,
            pos: cand.pose.cam.pos,
            right: r,
            up: u,
            fwd: f,
            half_w: hw,
            half_h: hh,
            z_near: cand.pose.cam.z_near,
        });
    }
    if neighbors.is_empty() {
        return center.buffers.beauty.clone();
    }

    let (cr, cu, cf) = center.pose.cam.basis();
    let chh = (center.pose.cam.fov_y_deg * 0.5 * PI / 180.0).tan();
    let chw = chh * aspect;
    let cpos = center.pose.cam.pos;
    let inv_w = 1.0 / w as f32;
    let inv_h = 1.0 / h as f32;
    let wf = w as f32;
    let hf = h as f32;
    let cbuf = &center.buffers;

    let mut out = vec![Vec3::ZERO; n];
    let out_ptr = out.as_mut_ptr() as usize;

    parallel_for_chunks(h, |py| {
        let row_off = py * w;
        // SAFETY: each row `py` is written exclusively by one worker.
        let out_row = unsafe { std::slice::from_raw_parts_mut((out_ptr as *mut Vec3).add(row_off), w) };
        let sy = (py as f32 + 0.5) * inv_h;
        let ndc_y = 1.0 - 2.0 * sy;

        for px in 0..w {
            let idx = row_off + px;
            let c0 = cbuf.beauty[idx];
            let d0 = cbuf.depth[idx];
            let n0 = cbuf.normal[idx];
            let oid0 = cbuf.obj_id[idx];

            // Skip temporal blend on background sky or delta bypass pixels (crisp reflections/glass/stars)
            if !d0.is_finite() || d0 <= 1e-4 || cbuf.bypass_denoise[idx] {
                out_row[px] = c0;
                continue;
            }

            // 3x3 silhouette / object-edge guard: detect sharp geometric discontinuities
            let mut is_silhouette = false;
            let y_lo = py.saturating_sub(1);
            let y_hi = (py + 1).min(h - 1);
            let x_lo = px.saturating_sub(1);
            let x_hi = (px + 1).min(w - 1);
            for ny in y_lo..=y_hi {
                let nr = ny * w;
                for nx in x_lo..=x_hi {
                    let ni = nr + nx;
                    if cbuf.obj_id[ni] != oid0 {
                        is_silhouette = true;
                        break;
                    }
                    let dn = cbuf.depth[ni];
                    if !dn.is_finite() || (dn - d0).abs() > 0.04 * d0 {
                        is_silhouette = true;
                        break;
                    }
                }
                if is_silhouette {
                    break;
                }
            }

            let sx = (px as f32 + 0.5) * inv_w;
            let ndc_x = 2.0 * sx - 1.0;
            let ray_d = (cf + cr * (ndc_x * chw) + cu * (ndc_y * chh)).normalize();
            let world_p = cpos + ray_d * d0;
            let c0_comp = compress_rgb(c0);

            let mut acc = c0;
            let mut w_sum = 1.0f32;
            let max_col_diff = if is_silhouette { 0.06f32 } else { 0.12f32 };
            let sigma_col = if is_silhouette { 0.025f32 } else { 0.05f32 };
            let sil_scale = if is_silhouette { 0.35f32 } else { 1.0f32 };

            for nb in &neighbors {
                let rel = world_p - nb.pos;
                let z = rel.dot(nb.fwd);
                if z <= nb.z_near {
                    continue;
                }
                let x = rel.dot(nb.right);
                let y = rel.dot(nb.up);
                let u_ndc = x / (z * nb.half_w);
                let v_ndc = y / (z * nb.half_h);
                let ux = 0.5 * (u_ndc + 1.0) * wf - 0.5;
                let uy = 0.5 * (1.0 - v_ndc) * hf - 0.5;
                if ux < 0.5 || ux >= wf - 1.5 || uy < 0.5 || uy >= hf - 1.5 {
                    continue;
                }

                let ix = (ux + 0.5) as usize;
                let iy = (uy + 0.5) as usize;
                let nidx = iy * w + ix;
                if nb.buf.obj_id[nidx] != oid0 {
                    continue;
                }
                let expected_t = rel.len();
                let dj = nb.buf.depth[nidx];
                if !dj.is_finite() || (expected_t - dj).abs() > 0.025 * expected_t.max(0.05) {
                    continue;
                }
                let ndot = n0.dot(nb.buf.normal[nidx]);
                if ndot < 0.90 {
                    continue;
                }

                // Guard the 2x2 bilinear footprint in neighbor frame so color fetch never straddles an edge
                let bx0 = ux.floor() as usize;
                let by0 = uy.floor() as usize;
                let mut foot_ok = true;
                for dy in 0..=1 {
                    let row_b = (by0 + dy) * w;
                    for dx in 0..=1 {
                        let bi = row_b + bx0 + dx;
                        if nb.buf.obj_id[bi] != oid0 {
                            foot_ok = false;
                            break;
                        }
                        let db = nb.buf.depth[bi];
                        if !db.is_finite() || (db - dj).abs() > 0.03 * dj.max(0.05) {
                            foot_ok = false;
                            break;
                        }
                    }
                    if !foot_ok {
                        break;
                    }
                }

                let cj = if foot_ok {
                    sample_bilinear_beauty_alpha(nb.buf, w, h, ux, uy).0
                } else {
                    nb.buf.beauty[nidx]
                };
                let cj_comp = compress_rgb(cj);
                let diff = (cj_comp.x - c0_comp.x)
                    .abs()
                    .max((cj_comp.y - c0_comp.y).abs())
                    .max((cj_comp.z - c0_comp.z).abs());
                if diff > max_col_diff {
                    continue;
                }

                let wt = (-0.5 * (nb.dt / 2.0) * (nb.dt / 2.0)).exp();
                let wc = (-0.5 * (diff / sigma_col) * (diff / sigma_col)).exp();
                let wn = ((ndot - 0.90) / 0.10).clamp(0.0, 1.0);
                let weight = wt * wc * wn * sil_scale;
                acc += cj * weight;
                w_sum += weight;
            }
            out_row[px] = acc * (1.0 / w_sum);
        }
    });

    out
}

fn run_sequence(job_path: &Path, opts: &SequenceOpts) -> Result<(), String> {
    let t_total = Instant::now();
    let t_prep = Instant::now();

    let job_src = fs::read_to_string(job_path)
        .map_err(|e| format!("read job '{}': {e}", job_path.display()))?;
    let root = parse_json(&job_src)?;
    let base_dir = job_path.parent().unwrap_or_else(|| Path::new("."));

    let out_dir = opts.out_dir.clone().unwrap_or_else(|| {
        let stem = job_path
            .file_stem()
            .and_then(|s| s.to_str())
            .unwrap_or("sequence");
        PathBuf::from(format!("{stem}_out"))
    });
    if !opts.dry_run {
        fs::create_dir_all(&out_dir)
            .map_err(|e| format!("create out dir '{}': {e}", out_dir.display()))?;
    }

    let coord = match root
        .get("coord_space")
        .and_then(JVal::as_str)
        .unwrap_or("z_up")
        .to_ascii_lowercase()
        .as_str()
    {
        "gltf_y_up" | "y_up" | "gltf" => CoordSpace::GltfYUp,
        _ => CoordSpace::ZUp,
    };

    let model_raw = root
        .get("model")
        .and_then(JVal::as_str)
        .ok_or("job JSON missing `model` path")?;
    let model_path = resolve_rel_path(base_dir, model_raw);
    let alias = model_path
        .file_stem()
        .and_then(|s| s.to_str())
        .unwrap_or("hero");

    let mut scene = Scene::default();
    let rig: Option<GlbRig> = if model_path
        .extension()
        .and_then(|s| s.to_str())
        .map(|s| s.eq_ignore_ascii_case("glb"))
        .unwrap_or(false)
    {
        let (_objs, glb_rig) = load_glb_file_with_rig(&mut scene, &model_path, alias)?;
        Some(glb_rig)
    } else {
        load_scene_path(&mut scene, &model_path, alias)?;
        None
    };

    let mut cfg = RenderConfig::default();
    cfg.strict = false;
    cfg.bloom_strength = root.get("bloom").and_then(JVal::as_f32).unwrap_or(0.0);
    cfg.width = opts
        .res
        .map(|(w, _)| w)
        .or_else(|| root.get("width").and_then(JVal::as_usize).map(|v| v as u32))
        .unwrap_or(960);
    cfg.height = opts
        .res
        .map(|(_, h)| h)
        .or_else(|| root.get("height").and_then(JVal::as_usize).map(|v| v as u32))
        .unwrap_or(540);

    // Resolve --prefer preset defaults (explicit CLI flags always override)
    let prefer_mode = if opts.prefer != PreferMode::Default {
        opts.prefer
    } else {
        match root
            .get("prefer")
            .and_then(JVal::as_str)
            .unwrap_or("")
            .to_ascii_lowercase()
            .as_str()
        {
            "speed" | "draft" | "fast" => PreferMode::Speed,
            "quality" | "hero" | "final" => PreferMode::Quality,
            _ => PreferMode::Default,
        }
    };
    let bounds_initial = scene.hero_bounds(cfg.include_collision_hulls, cfg.lod_level);
    let scene_span_m = if bounds_initial.is_valid() {
        let e = bounds_initial.extent();
        e.x.max(e.y)
    } else {
        1.0
    };
    let oidn_avail = jolteon_cpu::oidn::is_available();

    let default_spp = match prefer_mode {
        PreferMode::Speed => 32,
        PreferMode::Quality => 256,
        PreferMode::Default => 128,
    };
    let default_bounces = match prefer_mode {
        PreferMode::Speed => 4,
        PreferMode::Quality => 8,
        PreferMode::Default => 6,
    };
    let default_denoise = match prefer_mode {
        PreferMode::Quality if oidn_avail => DenoiseMode::Oidn,
        _ => DenoiseMode::Atrous5x5,
    };

    cfg.spp = opts
        .spp
        .or_else(|| {
            if prefer_mode != PreferMode::Default {
                Some(default_spp)
            } else {
                root.get("spp").and_then(JVal::as_usize).map(|v| v as u32)
            }
        })
        .unwrap_or(default_spp);
    cfg.max_bounces = opts
        .bounces
        .or_else(|| {
            if prefer_mode != PreferMode::Default {
                Some(default_bounces)
            } else {
                root.get("max_bounces").and_then(JVal::as_usize).map(|v| v as u32)
            }
        })
        .unwrap_or(default_bounces);
    cfg.engine = opts.mode.unwrap_or_else(|| {
        match root
            .get("engine")
            .or_else(|| root.get("mode"))
            .and_then(JVal::as_str)
            .unwrap_or("pt")
            .to_ascii_lowercase()
            .as_str()
        {
            "fast" => RenderEngineKind::Fast,
            "realtime" | "rt" => RenderEngineKind::Realtime,
            _ => RenderEngineKind::Path,
        }
    });
    cfg.tonemap = opts
        .tone
        .or_else(|| {
            root.get("tone")
                .and_then(JVal::as_str)
                .and_then(ToneMapper::from_str_opt)
        })
        .unwrap_or(ToneMapper::Agx);
    cfg.denoise = opts.denoise.unwrap_or_else(|| {
        if prefer_mode != PreferMode::Default {
            default_denoise
        } else {
            match root
                .get("denoise")
                .and_then(JVal::as_str)
                .unwrap_or("atrous")
                .to_ascii_lowercase()
                .as_str()
            {
                "off" => DenoiseMode::Off,
                "fast" => DenoiseMode::Fast3x3,
                "oidn" | "hq" => DenoiseMode::Oidn,
                _ => DenoiseMode::Atrous5x5,
            }
        }
    });
    cfg.guide_cell = opts
        .guide_cell
        .or_else(|| root.get("guide_cell").and_then(JVal::as_f32))
        .or_else(|| {
            if root.get("guide").and_then(JVal::as_bool) == Some(true) {
                Some(-1.0)
            } else if prefer_mode == PreferMode::Quality && scene_span_m >= 2.5 {
                Some(-1.0)
            } else {
                None
            }
        })
        .unwrap_or(0.0);
    cfg.exposure_ev = opts
        .ev
        .or_else(|| root.get("ev").and_then(JVal::as_f32))
        .unwrap_or(0.0);
    cfg.seed = opts.seed;
    if let Some(ic) = root.get("indirect_clamp").and_then(JVal::as_f32) {
        cfg.indirect_clamp = ic;
    }

    let fps = opts
        .fps
        .or_else(|| root.get("fps").and_then(JVal::as_usize).map(|v| v as u32))
        .unwrap_or(24)
        .max(1);
    let rig_fps = root
        .get("rig_fps")
        .and_then(JVal::as_f32)
        .map(|v| v as f64)
        .unwrap_or(fps as f64);

    // Environment & fog (supports `--env auto` / `"env": "auto"` scale-aware studio vs outdoor sky+haze)
    let env_spec = opts
        .env
        .as_deref()
        .or_else(|| root.get("env").and_then(JVal::as_str))
        .unwrap_or("");
    let fog_explicit = root.get("fog").is_some();
    let auto_env_mode = if env_spec.eq_ignore_ascii_case("auto") {
        Some(apply_auto_env_and_haze(&mut scene, &cfg, fog_explicit))
    } else {
        apply_env_spec(&mut scene, env_spec, base_dir)?;
        None
    };
    if let Some(v) = opts.env_rot.or_else(|| root.get("env_rot").and_then(JVal::as_f32)) {
        scene.env.rotation_deg = v;
    }
    if let Some(v) = opts.env_ev.or_else(|| root.get("env_ev").and_then(JVal::as_f32)) {
        scene.env.exposure_ev = v;
    }
    if let Some(v) = root.get("fog").and_then(JVal::as_f32) {
        scene.volume.density = v.max(0.0);
    }
    if let Some(c) = root.get("fog_color").and_then(JVal::as_vec3) {
        scene.volume.color = Vec3::from_array(c);
    }
    if let Some(v) = root.get("fog_aniso").and_then(JVal::as_f32) {
        scene.volume.anisotropy = v.clamp(-0.95, 0.95);
    }
    if let Some(v) = root.get("fog_height").and_then(JVal::as_f32) {
        scene.volume.height_falloff = v.max(0.0);
    }
    if let Some(v) = root.get("fog_base").and_then(JVal::as_f32) {
        scene.volume.height_base = v;
    }
    if let Some(v) = root.get("fog_dist").and_then(JVal::as_f32) {
        scene.volume.max_distance = v.max(0.0);
    }

    if let Some(lights_val) = root.get("lights") {
        parse_lights(lights_val, coord, &mut scene)?;
    }

    let auto_lights = root.get("auto_lights").and_then(JVal::as_bool).unwrap_or(false);
    if auto_lights && scene.lights.is_empty() {
        let b = scene.hero_bounds(cfg.include_collision_hulls, cfg.lod_level);
        if b.is_valid() {
            let c = b.center();
            let dist = (b.extent().len() * 2.6).max(3.5);
            let key_pos = c + Vec3::new(0.62, -0.52, 0.58).normalize() * dist;
            let rim_pos = c + Vec3::new(-0.55, 0.72, 0.42).normalize() * dist;
            scene.lights.push(Light::area_rect(
                "key_area",
                key_pos,
                c,
                dist * 0.45,
                dist * 0.32,
                kelvin_to_rgb(5600.0),
                dist * dist * 16.0,
            ));
            scene.lights.push(Light::area_rect(
                "rim_area",
                rim_pos,
                c,
                dist * 0.30,
                dist * 0.55,
                kelvin_to_rgb(7400.0),
                dist * dist * 10.0,
            ));
        }
    }

    let aspect = cfg.width as f32 / cfg.height.max(1) as f32;
    let default_fov = root
        .get("fov_deg")
        .and_then(JVal::as_f32)
        .unwrap_or(scene.camera.fov_y_deg);
    let (keys, total_frames) = parse_camera_keys(&root, coord, aspect, default_fov)?;
    let default_rig_clip = root.get("rig_clip").and_then(JVal::as_str);
    let all_poses = evaluate_poses(
        &keys,
        total_frames,
        fps as f64,
        &scene.camera,
        default_rig_clip,
        rig_fps,
    );

    let start_f = opts.start_frame.unwrap_or(0).min(all_poses.len().saturating_sub(1));
    let end_f = opts
        .end_frame
        .unwrap_or(all_poses.len().saturating_sub(1))
        .min(all_poses.len().saturating_sub(1));
    if end_f < start_f {
        return Err(format!("invalid frame range {start_f}..={end_f}"));
    }
    let poses: Vec<FramePose> = all_poses[start_f..=end_f].to_vec();
    let has_rig_motion = poses.iter().any(|p| p.rig_clip.is_some());

    // Decide enabled optimizations
    let allow_hold = !opts.independent_frames && !opts.no_hold_reuse;
    let allow_pan = !opts.independent_frames && !opts.no_pan_reuse;
    let allow_temporal = !opts.independent_frames
        && !opts.no_temporal
        && cfg.engine == RenderEngineKind::Path
        && cfg.denoise != DenoiseMode::Off;

    let pan_plans = if allow_pan {
        detect_pan_plans(&poses, cfg.width, cfg.height)
    } else {
        Vec::new()
    };

    // Determine EXR frame set BEFORE cache planning (RGBA8 `.jfc` cache must NEVER satisfy linear EXR).
    let mut exr_frames = opts.exr_frames.clone();
    if opts.exr_first {
        if let Some(first) = poses.first() {
            exr_frames.insert(first.frame);
        }
    }

    let has_deformers = rig.as_ref().is_some_and(|r| r.has_deformers());
    let mut pan_group_for_frame: Vec<Option<(usize, usize, u32, u32)>> = vec![None; poses.len()];
    for p in &pan_plans {
        for slot in &mut pan_group_for_frame[p.start..p.end] {
            *slot = Some((p.start, p.end, p.super_w, p.super_h));
        }
    }

    // Content-hashed frame cache signatures (128-bit model bytes + full lights/volume/HDRI state)
    let model_hash = hash_file_content_128(&model_path);
    let env_sig = auto_env_mode.unwrap_or(env_spec);
    let scene_look_hash = hash_scene_look_128(&scene, env_sig);
    let cache_dir = opts.frame_cache.clone().or_else(|| {
        root.get("frame_cache")
            .and_then(JVal::as_str)
            .map(|s| resolve_rel_path(base_dir, s))
    });
    if let Some(ref cdir) = cache_dir {
        if !opts.dry_run {
            let _ = fs::create_dir_all(cdir);
        }
    }
    let mut hold_source_for_frame: Vec<Option<usize>> = vec![None; poses.len()];
    if allow_hold {
        for k in 1..poses.len() {
            if pan_group_for_frame[k].is_none()
                && pan_group_for_frame[k - 1].is_none()
                && poses[k].same_state(&poses[k - 1])
            {
                hold_source_for_frame[k] =
                    hold_source_for_frame[k - 1].or(Some(poses[k - 1].frame));
            }
        }
    }

    let build_cache_plan = |b_label: &str| -> (Vec<String>, Vec<String>, Vec<bool>) {
        let keys: Vec<String> = (0..poses.len())
            .map(|k| {
                compute_frame_cache_key(
                    model_hash,
                    scene_look_hash,
                    b_label,
                    &cfg,
                    &poses,
                    k,
                    allow_temporal,
                    pan_group_for_frame[k],
                    hold_source_for_frame[k],
                )
            })
            .collect();
        let traced_keys: Vec<String> = (0..poses.len())
            .map(|k| {
                if hold_source_for_frame[k].is_none() {
                    keys[k].clone()
                } else {
                    compute_frame_cache_key(
                        model_hash,
                        scene_look_hash,
                        b_label,
                        &cfg,
                        &poses,
                        k,
                        allow_temporal,
                        pan_group_for_frame[k],
                        None,
                    )
                }
            })
            .collect();
        let hits: Vec<bool> = match cache_dir {
            Some(ref cdir) => keys
                .iter()
                .enumerate()
                .map(|(k, key)| {
                    // Never serve an RGBA8 `.jfc` cache hit when linear multi-AOV OpenEXR is required,
                    // and validate magic + header dimensions + exact byte size so corrupt files
                    // never starve temporal neighbors of linear buffers.
                    !exr_frames.contains(&poses[k].frame)
                        && is_valid_frame_cache(cdir, key, cfg.width, cfg.height)
                })
                .collect(),
            None => vec![false; poses.len()],
        };
        (keys, traced_keys, hits)
    };

    // --dry-run: emit structured preflight plan + actionable recommendations without rendering
    if opts.dry_run {
        #[cfg(feature = "gpu")]
        let dry_backend = if opts.backend == BackendPref::Cpu {
            "cpu"
        } else {
            jolteon_gpu::BACKEND_NAME
        };
        #[cfg(not(feature = "gpu"))]
        let dry_backend = "cpu";
        let (_dry_keys, _dry_traced, dry_hits) = build_cache_plan(dry_backend);
        let cached_hit_count = dry_hits.iter().filter(|&&b| b).count();
        let total_tris: usize = scene.meshes.iter().map(|m| m.indices.len()).sum();
        let pan_frames: usize = pan_plans.iter().map(|p| p.end - p.start).sum();
        let mut est_holds = 0usize;
        if allow_hold {
            let mut in_pan = vec![false; poses.len()];
            for p in &pan_plans {
                for k in p.start..p.end {
                    in_pan[k] = true;
                }
            }
            for k in 1..poses.len() {
                if !in_pan[k] && poses[k].same_state(&poses[k - 1]) {
                    est_holds += 1;
                }
            }
        }
        let est_traced = poses
            .len()
            .saturating_sub(pan_frames)
            .saturating_sub(est_holds)
            .saturating_sub(cached_hit_count)
            + pan_plans.len();
        let mut recs: Vec<String> = Vec::new();
        if scene_span_m >= 2.5 && cfg.guide_cell == 0.0 && cfg.engine == RenderEngineKind::Path {
            recs.push(format!(
                "Scene span is {scene_span_m:.1}m: add --guide (or --prefer quality) to reduce interior bounce noise"
            ));
        }
        if cfg.denoise == DenoiseMode::Oidn && !oidn_avail {
            recs.push("OIDN runtime library not found; render will fall back to MetalRR Atrous5x5".into());
        }
        if has_rig_motion {
            if has_deformers {
                recs.push("Deforming rig (skin/morph) detected: Metal BLAS+TLAS rebuilds enabled on moving rig frames".into());
            } else {
                recs.push("Animated rig detected: resident Metal TLAS updates enabled; temporal/pan reuse bypassed on moving rig frames".into());
            }
        }
        if cached_hit_count > 0 {
            recs.push(format!("{cached_hit_count}/{} frames hit --frame-cache and will be reused without GPU tracing", poses.len()));
        }
        if recs.is_empty() {
            recs.push("Ready for single-pass resident Metal 3 sequence render".into());
        }
        let recs_json: Vec<String> = recs
            .iter()
            .map(|r| format!("\"{}\"", r.replace('\"', "\\\"")))
            .collect();
        let denoise_str = format!("{:?}", cfg.denoise).to_ascii_lowercase();
        let prefer_str = format!("{prefer_mode:?}").to_ascii_lowercase();
        println!(
            "{{\n  \"dry_run\": true,\n  \"model\": \"{}\",\n  \"triangles\": {total_tris},\n  \"materials\": {},\n  \"scene_span_m\": {scene_span_m:.3},\n  \"has_rig_motion\": {has_rig_motion},\n  \"has_deformers\": {has_deformers},\n  \"width\": {},\n  \"height\": {},\n  \"fps\": {fps},\n  \"frames\": {},\n  \"spp\": {},\n  \"max_bounces\": {},\n  \"denoise\": \"{denoise_str}\",\n  \"oidn_available\": {oidn_avail},\n  \"guide_enabled\": {},\n  \"prefer\": \"{prefer_str}\",\n  \"auto_env\": \"{}\",\n  \"estimated_traces\": {est_traced},\n  \"pan_plans\": {},\n  \"pan_frames\": {pan_frames},\n  \"estimated_holds\": {est_holds},\n  \"cached_hits\": {cached_hit_count},\n  \"recommendations\": [{}]\n}}",
            model_path.display(),
            scene.materials.len(),
            cfg.width,
            cfg.height,
            poses.len(),
            cfg.spp,
            cfg.max_bounces,
            cfg.guide_cell != 0.0,
            auto_env_mode.unwrap_or("explicit"),
            pan_plans.len(),
            recs_json.join(", "),
        );
        return Ok(());
    }

    // Video & PNG output setup
    let video_path: Option<PathBuf> = if opts.no_video {
        None
    } else if let Some(ref v) = opts.video {
        if v.eq_ignore_ascii_case("none") {
            None
        } else {
            Some(PathBuf::from(v))
        }
    } else if let Some(v) = root.get("video").and_then(JVal::as_str) {
        if v.eq_ignore_ascii_case("none") || v.is_empty() {
            None
        } else {
            Some(out_dir.join(v))
        }
    } else {
        Some(out_dir.join("sequence.mp4"))
    };
    let save_frames = opts.save_frames.unwrap_or(video_path.is_none());
    let frames_dir = out_dir.join("frames");
    if save_frames {
        fs::create_dir_all(&frames_dir)
            .map_err(|e| format!("create frames dir: {e}"))?;
    }

    // Build resident baked env + backend (Metal GPU or CPU BVH)
    let baked_env = BakedEnv::build(&scene.env);

    #[cfg(feature = "gpu")]
    let mut gpu_state: Option<(jolteon_gpu::GpuContext, jolteon_gpu::GpuUploadedScene)> = None;
    #[allow(unused_mut)]
    let mut backend_label = "cpu".to_string();
    #[allow(unused_mut)]
    let mut device_name = "cpu".to_string();

    let mut initial_rig: Option<(String, f64)> = None;
    #[cfg(feature = "gpu")]
    if opts.backend != BackendPref::Cpu {
        match jolteon_gpu::GpuContext::new() {
            Ok(ctx) => {
                ctx.warm_pipelines(&cfg);
                // Apply initial rig pose before upload if animated
                if let (Some(ref r), Some(first)) = (&rig, poses.first()) {
                    if let (Some(ref clip), Some(t)) = (&first.rig_clip, first.rig_time) {
                        r.apply_pose(&mut scene, Some((clip.as_str(), t)))?;
                        initial_rig = Some((clip.clone(), t));
                    }
                }
                let upload_res = if has_rig_motion {
                    jolteon_gpu::GpuUploadedScene::upload_scene_dynamic(
                        &ctx,
                        &scene,
                        &baked_env,
                        cfg.include_collision_hulls,
                        cfg.lod_level,
                    )
                } else {
                    jolteon_gpu::GpuUploadedScene::upload_scene(
                        &ctx,
                        &scene,
                        &baked_env,
                        cfg.include_collision_hulls,
                        cfg.lod_level,
                    )
                };
                match upload_res {
                    Ok(uploaded) => {
                        backend_label = jolteon_gpu::BACKEND_NAME.to_string();
                        device_name = ctx.device_name().to_string();
                        gpu_state = Some((ctx, uploaded));
                    }
                    Err(e) if opts.backend == BackendPref::Auto => {
                        eprintln!("WARN [sequence]: GPU upload failed ({e}); falling back to CPU");
                    }
                    Err(e) => return Err(e),
                }
            }
            Err(e) if opts.backend == BackendPref::Auto => {
                eprintln!("WARN [sequence]: GPU init failed ({e}); falling back to CPU");
            }
            Err(e) => return Err(e),
        }
    }

    let mut cpu_bvh: Option<SceneBvh> = None;
    let mut cpu_hist = TemporalHistory::new();
    let using_gpu = {
        #[cfg(feature = "gpu")]
        {
            gpu_state.is_some()
        }
        #[cfg(not(feature = "gpu"))]
        {
            false
        }
    };
    if !using_gpu {
        if let (Some(ref r), Some(first)) = (&rig, poses.first()) {
            if let (Some(ref clip), Some(t)) = (&first.rig_clip, first.rig_time) {
                r.apply_pose(&mut scene, Some((clip.as_str(), t)))?;
                initial_rig = Some((clip.clone(), t));
            }
        }
        cpu_bvh = Some(SceneBvh::build(
            &scene,
            cfg.include_collision_hulls,
            cfg.lod_level,
        ));
    }

    // Build cache keys & skip plan AFTER resolving the actual backend (`metal` vs `cpu`)
    // so GPU fallback never aliases Metal cache entries with CPU renders, and EXR frames
    // (including held frames whose source must supply real linear buffers) never read
    // RGBA8 cache hits or starve temporal neighbors of linear buffers.
    let (cache_keys, traced_cache_keys, cache_hits) = build_cache_plan(&backend_label);
    let skip_via_cache = if cache_dir.is_some() {
        compute_skip_via_cache(
            &poses,
            &cache_hits,
            &hold_source_for_frame,
            &exr_frames,
            allow_hold,
            allow_temporal,
        )
    } else {
        vec![false; poses.len()]
    };

    let prepare_s = t_prep.elapsed().as_secs_f64();

    // Spawn async background PNG / FFmpeg encoder thread
    let (enc_tx, enc_rx) = mpsc::sync_channel::<EncodedFrame>(8);
    let enc_w = cfg.width;
    let enc_h = cfg.height;
    let enc_frames_dir = frames_dir.clone();
    let enc_video_path = video_path.clone();
    let encoder_thread = std::thread::spawn(move || -> Result<(bool, f64), String> {
        let t_enc_work = Instant::now();
        let mut ffmpeg_child = if let Some(ref vp) = enc_video_path {
            if let Some(parent) = vp.parent() {
                let _ = fs::create_dir_all(parent);
            }
            match Command::new("ffmpeg")
                .args([
                    "-y",
                    "-loglevel",
                    "error",
                    "-f",
                    "rawvideo",
                    "-pix_fmt",
                    "rgba",
                    "-s",
                    &format!("{enc_w}x{enc_h}"),
                    "-r",
                    &fps.to_string(),
                    "-i",
                    "-",
                    "-c:v",
                    "libx264",
                    "-pix_fmt",
                    "yuv420p",
                    "-crf",
                    "17",
                    "-preset",
                    "fast",
                    "-movflags",
                    "+faststart",
                ])
                .arg(vp)
                .stdin(Stdio::piped())
                .stderr(Stdio::inherit())
                .spawn()
            {
                Ok(child) => Some(child),
                Err(e) => {
                    eprintln!("WARN [sequence]: ffmpeg unavailable ({e}); skipping MP4 output");
                    None
                }
            }
        } else {
            None
        };

        let mut wrote_video = false;
        while let Ok(item) = enc_rx.recv() {
            if save_frames {
                let png = encode_png_rgba(enc_w, enc_h, &item.rgba8);
                let path = enc_frames_dir.join(format!("frame_{:04}.png", item.frame));
                fs::write(&path, png)
                    .map_err(|e| format!("write '{}': {e}", path.display()))?;
            }
            if let Some(ref mut child) = ffmpeg_child {
                if let Some(ref mut stdin) = child.stdin {
                    stdin
                        .write_all(&item.rgba8)
                        .map_err(|e| format!("ffmpeg write frame {}: {e}", item.frame))?;
                    wrote_video = true;
                }
            }
        }

        if let Some(mut child) = ffmpeg_child {
            drop(child.stdin.take());
            let status = child
                .wait()
                .map_err(|e| format!("ffmpeg wait: {e}"))?;
            if !status.success() {
                return Err(format!("ffmpeg exited with {status}"));
            }
        }
        Ok((wrote_video, t_enc_work.elapsed().as_secs_f64()))
    });

    // Helper closure to trace one frame using the resident GPU or CPU backend.
    let mut last_rig: Option<(String, f64)> = initial_rig;
    let mut trace_s = 0.0f64;
    let mut temporal_s = 0.0f64;
    let mut pan_reproj_s = 0.0f64;
    let mut traced_frames = 0usize;
    let mut held_frames = 0usize;
    let mut cached_frames = 0usize;
    let mut pan_super_traces = 0usize;
    let mut pan_reprojected_frames = 0usize;
    let mut frame_qas: Vec<(usize, FrameQa)> = Vec::with_capacity(poses.len());

    let mut apply_rig_if_needed = |scene: &mut Scene,
                                   pose: &FramePose,
                                   #[cfg(feature = "gpu")] gpu_state: &mut Option<(
        jolteon_gpu::GpuContext,
        jolteon_gpu::GpuUploadedScene,
    )>,
                                   cpu_bvh: &mut Option<SceneBvh>|
     -> Result<(), String> {
        let desired = match (&pose.rig_clip, pose.rig_time) {
            (Some(c), Some(t)) => Some((c.clone(), t)),
            _ => None,
        };
        let changed = match (&last_rig, &desired) {
            (None, None) => false,
            (Some((c0, t0)), Some((c1, t1))) => c0 != c1 || (t0 - t1).abs() > 1e-6,
            _ => true,
        };
        if changed {
            if let Some(ref r) = rig {
                let arg = desired.as_ref().map(|(c, t)| (c.as_str(), *t));
                r.apply_pose(scene, arg)?;
                #[cfg(feature = "gpu")]
                if let Some((ref ctx, ref mut uploaded)) = gpu_state {
                    if r.has_deformers() {
                        *uploaded = jolteon_gpu::GpuUploadedScene::upload_scene_dynamic(
                            ctx,
                            scene,
                            &baked_env,
                            cfg.include_collision_hulls,
                            cfg.lod_level,
                        )?;
                    } else {
                        uploaded.update_transforms(ctx, scene)?;
                    }
                }
                if cpu_bvh.is_some() {
                    *cpu_bvh = Some(SceneBvh::build(
                        scene,
                        cfg.include_collision_hulls,
                        cfg.lod_level,
                    ));
                }
            }
            last_rig = desired;
        }
        Ok(())
    };

    let render_one = |scene: &Scene,
                      rcfg: &RenderConfig,
                      #[cfg(feature = "gpu")] gpu_state: &Option<(
        jolteon_gpu::GpuContext,
        jolteon_gpu::GpuUploadedScene,
    )>,
                      cpu_bvh: &Option<SceneBvh>,
                      cpu_hist: &mut TemporalHistory|
     -> Result<RenderOutput, String> {
        #[cfg(feature = "gpu")]
        if let Some((ref ctx, ref uploaded)) = gpu_state {
            return jolteon_gpu::render_uploaded_scene_gpu(ctx, uploaded, scene, rcfg);
        }
        let bvh = cpu_bvh
            .as_ref()
            .ok_or("CPU BVH not initialized")?;
        Ok(render_scene_with_cache(scene, bvh, &baked_env, rcfg, cpu_hist))
    };

    // Sliding window for temporal stabilization & streaming emission
    let mut window: VecDeque<CachedFrame> = VecDeque::with_capacity(TEMPORAL_RADIUS * 2 + 2);
    let mut emit_cursor = 0usize; // index in `poses` of next frame to finalize & emit

    let finalize_and_emit = |item: &CachedFrame,
                             window: &VecDeque<CachedFrame>,
                             scene: &Scene,
                             temporal_s: &mut f64,
                             frame_qas: &mut Vec<(usize, FrameQa)>|
     -> Result<(), String> {
        frame_qas.push((item.frame, item.qa));
        if item.from_cache && !exr_frames.contains(&item.frame) {
            if let Some(ref direct) = item.direct_rgba8 {
                enc_tx
                    .send(EncodedFrame {
                        frame: item.frame,
                        rgba8: direct.clone(),
                    })
                    .map_err(|e| format!("encoder channel closed: {e}"))?;
                return Ok(());
            }
        }
        let mut out_buf = item.buffers.clone();
        let rgba8 = if item.temporal_eligible && allow_temporal && window.len() > 1 {
            let t0 = Instant::now();
            out_buf.beauty = temporal_stabilize_frame(item, window);
            if cfg.bloom_strength > 1e-4 || cfg.lens_dispersion > 1e-4 {
                postfx::apply_optical_glare_and_dispersion(
                    &mut out_buf.beauty,
                    out_buf.width as usize,
                    out_buf.height as usize,
                    cfg.bloom_strength,
                    cfg.lens_dirt,
                    cfg.lens_dispersion,
                );
            }
            let rgba = postfx::resolve_to_rgba8(
                &out_buf,
                cfg.tonemap,
                cfg.exposure_ev,
                cfg.auto_exposure,
                cfg.transparent_bg,
            );
            *temporal_s += t0.elapsed().as_secs_f64();
            rgba
        } else if let Some(ref direct) = item.direct_rgba8 {
            direct.clone()
        } else {
            if cfg.bloom_strength > 1e-4 || cfg.lens_dispersion > 1e-4 {
                postfx::apply_optical_glare_and_dispersion(
                    &mut out_buf.beauty,
                    out_buf.width as usize,
                    out_buf.height as usize,
                    cfg.bloom_strength,
                    cfg.lens_dirt,
                    cfg.lens_dispersion,
                );
            }
            postfx::resolve_to_rgba8(
                &out_buf,
                cfg.tonemap,
                cfg.exposure_ev,
                cfg.auto_exposure,
                cfg.transparent_bg,
            )
        };

        if let (Some(ref cdir), Some(ref ckey)) = (&cache_dir, &item.cache_key) {
            write_frame_cache(cdir, ckey, cfg.width, cfg.height, &rgba8, item.qa);
        }

        if exr_frames.contains(&item.frame) {
            if out_buf.width != cfg.width || out_buf.height != cfg.height {
                return Err(format!(
                    "frame {} EXR output requires {}x{} linear buffers, got {}x{}",
                    item.frame, cfg.width, cfg.height, out_buf.width, out_buf.height
                ));
            }
            let exr = encode_openexr(&out_buf, scene);
            let exr_path = out_dir.join(format!("frame_{:04}.exr", item.frame));
            fs::write(&exr_path, exr)
                .map_err(|e| format!("write '{}': {e}", exr_path.display()))?;
        }

        enc_tx
            .send(EncodedFrame {
                frame: item.frame,
                rgba8,
            })
            .map_err(|e| format!("encoder channel closed: {e}"))?;
        Ok(())
    };

    // Map pan plan start index -> plan index
    let mut pan_by_start: Vec<Option<usize>> = vec![None; poses.len()];
    for (pi, plan) in pan_plans.iter().enumerate() {
        pan_by_start[plan.start] = Some(pi);
    }

    let mut idx = 0usize;
    let mut prev_traced: Option<CachedFrame> = None;

    while idx < poses.len() {
        if let Some(pi) = pan_by_start[idx] {
            let plan = &pan_plans[pi];
            // If every frame in this pan run is already cached, serve directly from cache in 0 ms!
            let all_pan_cached = (plan.start..plan.end).all(|k| skip_via_cache[k]);
            if all_pan_cached {
                if let Some(ref cdir) = cache_dir {
                    let mut all_ok = true;
                    let mut loaded = Vec::with_capacity(plan.end - plan.start);
                    for k in plan.start..plan.end {
                        if let Some((rgba8, qa)) = read_frame_cache(cdir, &cache_keys[k], cfg.width, cfg.height) {
                            loaded.push((k, rgba8, qa));
                        } else {
                            all_ok = false;
                            break;
                        }
                    }
                    if all_ok {
                        for (k, rgba8, qa) in loaded {
                            cached_frames += 1;
                            let cf = CachedFrame {
                                frame: poses[k].frame,
                                pose: poses[k].clone(),
                                buffers: RenderBuffers::new(1, 1, 0),
                                direct_rgba8: Some(rgba8),
                                temporal_eligible: false,
                                qa,
                                cache_key: Some(cache_keys[k].clone()),
                                from_cache: true,
                            };
                            prev_traced = Some(cf.clone());
                            window.push_back(cf);
                            while emit_cursor + TEMPORAL_RADIUS < k + 1 {
                                let win_pos = window
                                    .iter()
                                    .position(|c| c.frame == poses[emit_cursor].frame)
                                    .unwrap();
                                let target = window[win_pos].clone();
                                finalize_and_emit(&target, &window, &scene, &mut temporal_s, &mut frame_qas)?;
                                emit_cursor += 1;
                                while let Some(front) = window.front() {
                                    if front.frame + TEMPORAL_RADIUS < poses.get(emit_cursor).map(|p| p.frame).unwrap_or(usize::MAX) {
                                        window.pop_front();
                                    } else {
                                        break;
                                    }
                                }
                            }
                        }
                        idx = plan.end;
                        continue;
                    }
                }
            }
            // Trace ONE supersampled wide-FOV frame for the entire fixed-eye pan run.
            apply_rig_if_needed(
                &mut scene,
                &poses[plan.start],
                #[cfg(feature = "gpu")]
                &mut gpu_state,
                &mut cpu_bvh,
            )?;
            let pan_z_min = {
                let b = scene.hero_bounds(cfg.include_collision_hulls, cfg.lod_level);
                if b.is_valid() { b.min.z } else { 0.0 }
            };
            scene.camera = plan.super_cam.clone();
            let mut super_cfg = cfg;
            super_cfg.width = plan.super_w;
            super_cfg.height = plan.super_h;
            super_cfg.bloom_strength = 0.0;
            super_cfg.seed = cfg.seed.wrapping_add(poses[plan.start].frame as u32);

            let t0 = Instant::now();
            let super_out = render_one(
                &scene,
                &super_cfg,
                #[cfg(feature = "gpu")]
                &gpu_state,
                &cpu_bvh,
                &mut cpu_hist,
            )?;
            trace_s += t0.elapsed().as_secs_f64();
            pan_super_traces += 1;

            for k in plan.start..plan.end {
                let t_rp = Instant::now();
                let mut rep_buf = reproject_pan_frame(
                    plan,
                    &super_out.buffers,
                    &poses[k].cam,
                    cfg.width,
                    cfg.height,
                );
                if cfg.bloom_strength > 1e-4 || cfg.lens_dispersion > 1e-4 {
                    postfx::apply_optical_glare_and_dispersion(
                        &mut rep_buf.beauty,
                        cfg.width as usize,
                        cfg.height as usize,
                        cfg.bloom_strength,
                        cfg.lens_dirt,
                        cfg.lens_dispersion,
                    );
                }
                let rgba8 = postfx::resolve_to_rgba8(
                    &rep_buf,
                    cfg.tonemap,
                    cfg.exposure_ev,
                    cfg.auto_exposure,
                    cfg.transparent_bg,
                );
                let qa = measure_frame_qa(&rep_buf, pan_z_min);
                pan_reproj_s += t_rp.elapsed().as_secs_f64();
                pan_reprojected_frames += 1;

                let cf = CachedFrame {
                    frame: poses[k].frame,
                    pose: poses[k].clone(),
                    buffers: rep_buf,
                    direct_rgba8: Some(rgba8),
                    temporal_eligible: false,
                    qa,
                    cache_key: Some(cache_keys[k].clone()),
                    from_cache: false,
                };
                prev_traced = Some(cf.clone());
                window.push_back(cf);

                while emit_cursor + TEMPORAL_RADIUS < k + 1 {
                    let win_pos = window
                        .iter()
                        .position(|c| c.frame == poses[emit_cursor].frame)
                        .unwrap();
                    let target = window[win_pos].clone();
                    finalize_and_emit(&target, &window, &scene, &mut temporal_s, &mut frame_qas)?;
                    emit_cursor += 1;
                    while let Some(front) = window.front() {
                        if front.frame + TEMPORAL_RADIUS < poses.get(emit_cursor).map(|p| p.frame).unwrap_or(usize::MAX) {
                            window.pop_front();
                        } else {
                            break;
                        }
                    }
                }
            }
            idx = plan.end;
            continue;
        }

        let pose = &poses[idx];
        let cache_hit_payload = if skip_via_cache[idx] {
            cache_dir
                .as_deref()
                .and_then(|cdir| read_frame_cache(cdir, &cache_keys[idx], cfg.width, cfg.height))
        } else {
            None
        };
        let needs_linear_buffers = exr_frames.contains(&pose.frame);
        let can_hold = allow_hold
            && hold_source_for_frame[idx].is_some()
            && cache_hit_payload.is_none()
            && prev_traced
                .as_ref()
                .map(|p| {
                    p.pose.same_state(pose)
                        && if needs_linear_buffers {
                            !p.from_cache
                                && p.buffers.width == cfg.width
                                && p.buffers.height == cfg.height
                        } else {
                            !p.from_cache || (!allow_temporal && p.direct_rgba8.is_some())
                        }
                })
                .unwrap_or(false);

        let cf = if let Some((rgba8, qa)) = cache_hit_payload {
            cached_frames += 1;
            CachedFrame {
                frame: pose.frame,
                pose: pose.clone(),
                buffers: RenderBuffers::new(1, 1, 0),
                direct_rgba8: Some(rgba8),
                temporal_eligible: false,
                qa,
                cache_key: Some(cache_keys[idx].clone()),
                from_cache: true,
            }
        } else if can_hold {
            held_frames += 1;
            let mut dup = prev_traced.as_ref().unwrap().clone();
            dup.frame = pose.frame;
            dup.pose = pose.clone();
            dup.temporal_eligible = false;
            // Store held copy ONLY under its origin-bound hold key, never under an independent-traced key.
            dup.cache_key = Some(cache_keys[idx].clone());
            dup.from_cache = false;
            dup
        } else {
            apply_rig_if_needed(
                &mut scene,
                pose,
                #[cfg(feature = "gpu")]
                &mut gpu_state,
                &mut cpu_bvh,
            )?;
            let cur_z_min = {
                let b = scene.hero_bounds(cfg.include_collision_hulls, cfg.lod_level);
                if b.is_valid() { b.min.z } else { 0.0 }
            };
            scene.camera = pose.cam.clone();
            let mut fcfg = cfg;
            // Distinct ZSobol seed per frame so temporal stabilization averages uncorrelated noise
            fcfg.seed = cfg.seed.wrapping_add((pose.frame as u32).wrapping_mul(2654435761));
            if allow_temporal {
                // Defer bloom until after temporal stabilization so temporal weights operate on clean radiance
                fcfg.bloom_strength = 0.0;
            }
            let t0 = Instant::now();
            let out = render_one(
                &scene,
                &fcfg,
                #[cfg(feature = "gpu")]
                &gpu_state,
                &cpu_bvh,
                &mut cpu_hist,
            )?;
            trace_s += t0.elapsed().as_secs_f64();
            traced_frames += 1;

            // Check if this frame has a moving camera and static rig relative to neighbors
            let moving_cam = prev_traced
                .as_ref()
                .map(|p| !p.pose.same_state(pose) && p.pose.same_rig(pose))
                .unwrap_or(false)
                || poses
                    .get(idx + 1)
                    .map(|n| !n.same_state(pose) && n.same_rig(pose))
                    .unwrap_or(false);
            let eligible = allow_temporal && moving_cam;
            let qa = measure_frame_qa(&out.buffers, cur_z_min);

            let direct = if eligible { None } else { Some(out.rgba8) };
            CachedFrame {
                frame: pose.frame,
                pose: pose.clone(),
                buffers: out.buffers,
                direct_rgba8: direct,
                temporal_eligible: eligible,
                qa,
                // Always write independently traced frames under their independent traced key.
                cache_key: Some(traced_cache_keys[idx].clone()),
                from_cache: false,
            }
        };

        prev_traced = Some(cf.clone());
        window.push_back(cf);

        while emit_cursor + TEMPORAL_RADIUS < idx + 1 {
            let win_pos = window
                .iter()
                .position(|c| c.frame == poses[emit_cursor].frame)
                .unwrap();
            let target = window[win_pos].clone();
            finalize_and_emit(&target, &window, &scene, &mut temporal_s, &mut frame_qas)?;
            emit_cursor += 1;
            while let Some(front) = window.front() {
                if front.frame + TEMPORAL_RADIUS < poses.get(emit_cursor).map(|p| p.frame).unwrap_or(usize::MAX) {
                    window.pop_front();
                } else {
                    break;
                }
            }
        }
        idx += 1;
    }

    // Flush remaining frames in the temporal tail window
    while emit_cursor < poses.len() {
        let win_pos = window
            .iter()
            .position(|c| c.frame == poses[emit_cursor].frame)
            .unwrap();
        let target = window[win_pos].clone();
        finalize_and_emit(&target, &window, &scene, &mut temporal_s, &mut frame_qas)?;
        emit_cursor += 1;
        while let Some(front) = window.front() {
            if front.frame + TEMPORAL_RADIUS < poses.get(emit_cursor).map(|p| p.frame).unwrap_or(usize::MAX) {
                window.pop_front();
            } else {
                break;
            }
        }
    }

    drop(enc_tx);
    let t_enc_join = Instant::now();
    let (wrote_video, enc_thread_s) = encoder_thread
        .join()
        .map_err(|_| "encoder thread panicked".to_string())??;
    let encode_wait_s = t_enc_join.elapsed().as_secs_f64();
    let total_s = t_total.elapsed().as_secs_f64();

    // Summarize sequence framing & grounding QA
    let mut min_cov = f32::INFINITY;
    let mut max_cov = 0.0f32;
    let mut clipped_frames: Vec<usize> = Vec::new();
    let mut empty_frames: Vec<usize> = Vec::new();
    let z_min_start = frame_qas.first().map(|(_, q)| q.z_min_m).unwrap_or(0.0);
    let mut z_min_lo = f32::INFINITY;
    let mut z_min_hi = f32::NEG_INFINITY;
    for &(fi, q) in &frame_qas {
        min_cov = min_cov.min(q.coverage_pct);
        max_cov = max_cov.max(q.coverage_pct);
        if q.edge_clipped {
            clipped_frames.push(fi);
        }
        if q.empty {
            empty_frames.push(fi);
        }
        z_min_lo = z_min_lo.min(q.z_min_m);
        z_min_hi = z_min_hi.max(q.z_min_m);
    }
    if !min_cov.is_finite() { min_cov = 0.0; }
    if !z_min_lo.is_finite() { z_min_lo = 0.0; z_min_hi = 0.0; }
    let ground_drift_m = (z_min_hi - z_min_lo).max(0.0);
    let fmt_u_list = |xs: &[usize]| -> String {
        let cap = xs.len().min(16);
        xs[..cap].iter().map(usize::to_string).collect::<Vec<_>>().join(", ")
    };
    let denoise_str = format!("{:?}", cfg.denoise).to_ascii_lowercase();
    let guide_on = cfg.guide_cell != 0.0;

    let timelog = format!(
        "{{\n  \"backend\": \"{backend_label}\",\n  \"device\": \"{device_name}\",\n  \"width\": {},\n  \"height\": {},\n  \"spp\": {},\n  \"max_bounces\": {},\n  \"denoise\": \"{denoise_str}\",\n  \"guide_enabled\": {guide_on},\n  \"fps\": {fps},\n  \"frames\": {},\n  \"traced_frames\": {traced_frames},\n  \"held_frames\": {held_frames},\n  \"cached_frames\": {cached_frames},\n  \"pan_super_traces\": {pan_super_traces},\n  \"pan_reprojected_frames\": {pan_reprojected_frames},\n  \"independent_frames\": {},\n  \"temporal_enabled\": {allow_temporal},\n  \"prepare_s\": {prepare_s:.4},\n  \"trace_s\": {trace_s:.4},\n  \"pan_reproj_s\": {pan_reproj_s:.4},\n  \"temporal_s\": {temporal_s:.4},\n  \"encode_wait_s\": {encode_wait_s:.4},\n  \"encode_thread_s\": {enc_thread_s:.4},\n  \"total_s\": {total_s:.4},\n  \"ms_per_frame\": {:.2},\n  \"wrote_video\": {wrote_video},\n  \"qa\": {{\n    \"min_coverage_pct\": {min_cov:.2},\n    \"max_coverage_pct\": {max_cov:.2},\n    \"clipped_count\": {},\n    \"clipped_frames\": [{}],\n    \"empty_count\": {},\n    \"empty_frames\": [{}],\n    \"z_min_start_m\": {z_min_start:.5},\n    \"z_min_min_m\": {z_min_lo:.5},\n    \"z_min_max_m\": {z_min_hi:.5},\n    \"ground_drift_m\": {ground_drift_m:.5}\n  }}\n}}\n",
        cfg.width,
        cfg.height,
        cfg.spp,
        cfg.max_bounces,
        poses.len(),
        opts.independent_frames,
        (total_s * 1000.0) / poses.len().max(1) as f64,
        clipped_frames.len(),
        fmt_u_list(&clipped_frames),
        empty_frames.len(),
        fmt_u_list(&empty_frames),
    );
    fs::write(out_dir.join("timelog.json"), &timelog)
        .map_err(|e| format!("write timelog.json: {e}"))?;

    println!(
        "SEQUENCE {}x{} spp={} denoise={denoise_str} guide={guide_on} frames={} (traced={} held={} cached={} pan_super={} pan_reproj={}) backend={}({}) prep={prepare_s:.2}s trace={trace_s:.2}s reproj={pan_reproj_s:.2}s temporal={temporal_s:.2}s total={total_s:.2}s ({:.1} ms/f) qa[cov={min_cov:.1}..{max_cov:.1}% clip={} drift={ground_drift_m:.4}m]",
        cfg.width,
        cfg.height,
        cfg.spp,
        poses.len(),
        traced_frames,
        held_frames,
        cached_frames,
        pan_super_traces,
        pan_reprojected_frames,
        backend_label,
        device_name,
        (total_s * 1000.0) / poses.len().max(1) as f64,
        clipped_frames.len(),
    );
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn gltf_yup_conversion_matches_mat4_yup_to_zup() {
        let v = Vec3::new(1.5, 2.25, -4.0);
        let converted = CoordSpace::GltfYUp.to_zup(v);
        let by_mat = jolteon_ir::Mat4::yup_to_zup().transform_point(v);
        assert!((converted - by_mat).len() < 1e-6);
    }

    #[test]
    fn pan_plan_detects_fixed_eye_rotation_and_skips_translation() {
        let base = Camera::default();
        // 16f fixed-eye pan across 30 degrees + 16f dolly forward
        let keys = vec![
            CameraKey {
                frame: 0,
                pos: Vec3::new(0.0, -5.0, 1.7),
                target: Vec3::new(-1.5, 0.0, 1.7),
                up: None,
                fov_deg: 45.0,
                roll_deg: 0.0,
                ease: EaseKind::Linear,
                rig_clip: None,
                rig_time: None,
            },
            CameraKey {
                frame: 15,
                pos: Vec3::new(0.0, -5.0, 1.7),
                target: Vec3::new(1.5, 0.0, 1.7),
                up: None,
                fov_deg: 45.0,
                roll_deg: 0.0,
                ease: EaseKind::Linear,
                rig_clip: None,
                rig_time: None,
            },
            CameraKey {
                frame: 31,
                pos: Vec3::new(0.0, -2.0, 1.7),
                target: Vec3::new(1.5, 3.0, 1.7),
                up: None,
                fov_deg: 45.0,
                roll_deg: 0.0,
                ease: EaseKind::Linear,
                rig_clip: None,
                rig_time: None,
            },
        ];
        let poses = evaluate_poses(&keys, 32, 24.0, &base, None, 24.0);
        let plans = detect_pan_plans(&poses, 640, 360);
        assert_eq!(plans.len(), 1);
        assert_eq!(plans[0].start, 0);
        assert_eq!(plans[0].end, 16);
        assert!(plans[0].super_w >= 640);
        assert!((plans[0].super_w as u64 * plans[0].super_h as u64) <= PAN_MAX_PIXELS);
    }

    #[test]
    fn temporal_stabilizer_averages_matching_surface_and_rejects_disocclusion() {
        let w = 16u32;
        let h = 16u32;
        let make_frame = |frame: usize, pos_x: f32, val: Vec3, oid: u32, depth: f32| -> CachedFrame {
            let mut cam = Camera::default();
            cam.pos = Vec3::new(pos_x, -4.0, 0.0);
            cam.target = Vec3::new(0.0, 0.0, 0.0);
            cam.up = Vec3::Z;
            cam.fov_y_deg = 45.0;
            let mut buf = RenderBuffers::new(w, h, 0);
            let (r, u, f) = cam.basis();
            let hh = (cam.fov_y_deg * 0.5 * PI / 180.0).tan();
            let hw = hh * (w as f32 / h as f32);
            for py in 0..h as usize {
                for px in 0..w as usize {
                    let idx = py * w as usize + px;
                    let ndc_x = 2.0 * ((px as f32 + 0.5) / w as f32) - 1.0;
                    let ndc_y = 1.0 - 2.0 * ((py as f32 + 0.5) / h as f32);
                    let rd = (f + r * (ndc_x * hw) + u * (ndc_y * hh)).normalize();
                    // Plane y = 0 -> hit t = (0 - cam.pos.y) / rd.y
                    let plane_t = if depth > 0.0 { depth } else { (0.0 - cam.pos.y) / rd.y.max(1e-4) };
                    buf.beauty[idx] = val;
                    buf.depth[idx] = plane_t;
                    buf.normal[idx] = Vec3::new(0.0, -1.0, 0.0);
                    buf.obj_id[idx] = oid;
                }
            }
            CachedFrame {
                frame,
                pose: FramePose {
                    frame,
                    cam,
                    rig_clip: None,
                    rig_time: None,
                },
                buffers: buf,
                direct_rgba8: None,
                temporal_eligible: true,
                qa: FrameQa::default(),
                cache_key: None,
                from_cache: false,
            }
        };

        // Matching surface across small camera shift: should blend cleanly toward neighbor mean
        let f0 = make_frame(0, -0.05, Vec3::splat(0.55), 1, -1.0);
        let f1 = make_frame(1, 0.00, Vec3::splat(0.45), 1, -1.0);
        let f2 = make_frame(2, 0.05, Vec3::splat(0.55), 1, -1.0);
        let mut win = VecDeque::new();
        win.push_back(f0);
        win.push_back(f1.clone());
        win.push_back(f2);
        let filtered = temporal_stabilize_frame(&f1, &win);
        let center_px = filtered[(8 * w + 8) as usize].x;
        assert!(
            center_px > 0.49 && center_px < 0.54,
            "expected temporal blend toward 0.52, got {center_px}"
        );

        // Disoccluded different object ID in neighbor: must reject and keep center exact (0.45)
        let bad0 = make_frame(0, -0.05, Vec3::splat(0.95), 2, -1.0);
        let bad2 = make_frame(2, 0.05, Vec3::splat(0.95), 2, -1.0);
        let mut bad_win = VecDeque::new();
        bad_win.push_back(bad0);
        bad_win.push_back(f1.clone());
        bad_win.push_back(bad2);
        let rejected = temporal_stabilize_frame(&f1, &bad_win);
        assert!(
            (rejected[(8 * w + 8) as usize].x - 0.45).abs() < 1e-5,
            "expected strict rejection across object ID mismatch, got {}",
            rejected[(8 * w + 8) as usize].x
        );
    }

    #[test]
    fn default_rig_clip_populates_rig_time_without_panicking() {
        let base = Camera::default();
        let keys = vec![CameraKey {
            frame: 0,
            pos: Vec3::new(0.0, -3.0, 1.0),
            target: Vec3::ZERO,
            up: None,
            fov_deg: 40.0,
            roll_deg: 0.0,
            ease: EaseKind::Linear,
            rig_clip: None,
            rig_time: None,
        }];
        let poses = evaluate_poses(&keys, 4, 24.0, &base, Some("open_close"), 24.0);
        assert_eq!(poses.len(), 4);
        assert_eq!(poses[2].rig_clip.as_deref(), Some("open_close"));
        assert!((poses[2].rig_time.unwrap() - (2.0 / 24.0)).abs() < 1e-6);
    }

    #[test]
    fn frame_cache_and_framing_qa_roundtrip_accurately() {
        let mut buf = RenderBuffers::new(8, 8, 0);
        // Interior 4x4 hero (not clipped) -> 16/64 = 25% coverage
        for y in 2..6 {
            for x in 2..6 {
                buf.obj_id[y * 8 + x] = 1;
            }
        }
        let qa_ok = measure_frame_qa(&buf, 0.002);
        assert!((qa_ok.coverage_pct - 25.0).abs() < 1e-4);
        assert!(!qa_ok.edge_clipped && !qa_ok.empty);

        // Touch top border -> edge_clipped must flip true
        buf.obj_id[0 * 8 + 4] = 1;
        let qa_clip = measure_frame_qa(&buf, 0.005);
        assert!(qa_clip.edge_clipped);

        let dir = std::env::temp_dir().join(format!("jolteon_jfc_test_{}", std::process::id()));
        let _ = fs::create_dir_all(&dir);
        let rgba: Vec<u8> = (0..(8 * 8 * 4)).map(|i| (i & 255) as u8).collect();
        write_frame_cache(&dir, "deadbeef01234567", 8, 8, &rgba, qa_clip);
        let (loaded, lqa) = read_frame_cache(&dir, "deadbeef01234567", 8, 8).expect("cache hit");
        assert_eq!(loaded, rgba);
        assert!(lqa.edge_clipped);
        assert!((lqa.z_min_m - 0.005).abs() < 1e-6);
        let _ = fs::remove_dir_all(&dir);
    }

    #[test]
    fn frame_cache_key_invalidates_on_same_size_edit_lights_fog_hdri_backend_and_pan() {
        let dir = std::env::temp_dir().join(format!("jolteon_jfc2_soundness_{}", std::process::id()));
        let _ = fs::create_dir_all(&dir);
        let model_p = dir.join("m.glb");
        fs::write(&model_p, b"SAME_LENGTH_MODEL_V1").unwrap();
        let h_m1 = hash_file_content_128(&model_p);
        // Same byte length, written inside the exact same filesystem second!
        fs::write(&model_p, b"SAME_LENGTH_MODEL_V2").unwrap();
        let h_m2 = hash_file_content_128(&model_p);
        assert_ne!(h_m1, h_m2, "same-size same-second model edit must change content hash");

        let mut scene = Scene::default();
        scene.lights.push(Light::sun("s", Vec3::new(0.4, -0.5, 0.7).normalize(), Vec3::ONE, 5.0, 0.53));
        let cfg = RenderConfig::default();
        let pose = FramePose {
            frame: 0,
            cam: Camera::default(),
            rig_clip: None,
            rig_time: None,
        };
        let poses = vec![pose];

        let l_base = hash_scene_look_128(&scene, "studio_soft");
        let k_base = compute_frame_cache_key(h_m1, l_base, "metal", &cfg, &poses, 0, false, None, None);

        // 1. Light power change must invalidate
        let mut s_light = scene.clone();
        s_light.lights[0].power = 12.0;
        let k_light = compute_frame_cache_key(
            h_m1,
            hash_scene_look_128(&s_light, "studio_soft"),
            "metal",
            &cfg,
            &poses,
            0,
            false,
            None,
            None,
        );
        assert_ne!(k_base, k_light, "light power change must invalidate cache key");

        // 2. Fog color / anisotropy / height_falloff / height_base / max_distance must invalidate
        let mut s_fog = scene.clone();
        s_fog.volume.color = Vec3::new(0.4, 0.5, 0.6);
        let k_fog_col = compute_frame_cache_key(h_m1, hash_scene_look_128(&s_fog, "studio_soft"), "metal", &cfg, &poses, 0, false, None, None);
        assert_ne!(k_base, k_fog_col, "fog_color change must invalidate cache key");
        s_fog.volume.anisotropy = 0.2;
        let k_fog_aniso = compute_frame_cache_key(h_m1, hash_scene_look_128(&s_fog, "studio_soft"), "metal", &cfg, &poses, 0, false, None, None);
        assert_ne!(k_fog_col, k_fog_aniso, "fog_aniso change must invalidate cache key");
        s_fog.volume.height_falloff = 0.15;
        let k_fog_h = compute_frame_cache_key(h_m1, hash_scene_look_128(&s_fog, "studio_soft"), "metal", &cfg, &poses, 0, false, None, None);
        assert_ne!(k_fog_aniso, k_fog_h, "fog_height change must invalidate cache key");

        // 3. HDRI pixel replacement under identical path/name must invalidate
        let mut s_hdri1 = scene.clone();
        s_hdri1.env.preset = EnvPreset::Hdri(jolteon_ir::Texture2D::from_rgba8(
            "env.hdr", 2, 2, vec![10, 20, 30, 255, 10, 20, 30, 255, 10, 20, 30, 255, 10, 20, 30, 255], false,
        ));
        let mut s_hdri2 = scene.clone();
        s_hdri2.env.preset = EnvPreset::Hdri(jolteon_ir::Texture2D::from_rgba8(
            "env.hdr", 2, 2, vec![99, 20, 30, 255, 10, 20, 30, 255, 10, 20, 30, 255, 10, 20, 30, 255], false,
        ));
        let k_h1 = compute_frame_cache_key(h_m1, hash_scene_look_128(&s_hdri1, "env.hdr"), "metal", &cfg, &poses, 0, false, None, None);
        let k_h2 = compute_frame_cache_key(h_m1, hash_scene_look_128(&s_hdri2, "env.hdr"), "metal", &cfg, &poses, 0, false, None, None);
        assert_ne!(k_h1, k_h2, "replaced HDRI contents must invalidate cache key");

        // 4. Backend switch, pan-group membership, hold-reuse source binding, and distinct frame-index seed must invalidate
        let k_cpu = compute_frame_cache_key(h_m1, l_base, "cpu", &cfg, &poses, 0, false, None, None);
        assert_ne!(k_base, k_cpu, "backend switch must invalidate cache key");
        let k_pan = compute_frame_cache_key(h_m1, l_base, "metal", &cfg, &poses, 0, false, Some((0, 8, 1280, 720)), None);
        assert_ne!(k_base, k_pan, "pan-group membership must invalidate cache key");

        let mut pose_f1 = poses[0].clone();
        pose_f1.frame = 1;
        let pair_poses = vec![poses[0].clone(), pose_f1];
        let k_f1_indep = compute_frame_cache_key(h_m1, l_base, "metal", &cfg, &pair_poses, 1, false, None, None);
        let k_f1_held = compute_frame_cache_key(h_m1, l_base, "metal", &cfg, &pair_poses, 1, false, None, Some(0));
        assert_ne!(k_f1_indep, k_f1_held, "held copy key must never alias independently traced frame key");
        assert_ne!(k_base, k_f1_indep, "distinct frame index effective ZSobol seed must invalidate cache key");

        // Corrupt / wrong-resolution cache files must be rejected by `is_valid_frame_cache`
        let bad_key = "corrupt_jfc_entry";
        fs::write(dir.join(format!("{bad_key}.jfc")), b"NOT_A_VALID_JFC").unwrap();
        assert!(!is_valid_frame_cache(&dir, bad_key, 8, 8));
        let ok_rgba = vec![42u8; 8 * 8 * 4];
        write_frame_cache(&dir, "valid_8x8", 8, 8, &ok_rgba, FrameQa::default());
        assert!(is_valid_frame_cache(&dir, "valid_8x8", 8, 8));
        assert!(!is_valid_frame_cache(&dir, "valid_8x8", 16, 16));

        // 5. Temporal stabilizer must ignore cached 1x1 placeholder neighbors without panicking
        let mut center_buf = RenderBuffers::new(8, 8, 0);
        for p in &mut center_buf.beauty { *p = Vec3::splat(0.5); }
        for p in &mut center_buf.depth { *p = 2.0; }
        for p in &mut center_buf.normal { *p = Vec3::new(0.0, -1.0, 0.0); }
        for p in &mut center_buf.obj_id { *p = 1; }
        let c_frame = CachedFrame {
            frame: 1,
            pose: poses[0].clone(),
            buffers: center_buf,
            direct_rgba8: None,
            temporal_eligible: true,
            qa: FrameQa::default(),
            cache_key: None,
            from_cache: false,
        };
        let cached_placeholder = CachedFrame {
            frame: 0,
            pose: poses[0].clone(),
            buffers: RenderBuffers::new(1, 1, 0),
            direct_rgba8: Some(vec![0u8; 8 * 8 * 4]),
            temporal_eligible: false,
            qa: FrameQa::default(),
            cache_key: None,
            from_cache: true,
        };
        let mut win = VecDeque::new();
        win.push_back(cached_placeholder);
        win.push_back(c_frame.clone());
        let stab = temporal_stabilize_frame(&c_frame, &win);
        assert!((stab[36].x - 0.5).abs() < 1e-6);

        // 6. Warm hold [A, A] and [A, A, A] with --exr-frames on a held frame must force
        //    real linear buffers across the hold chain (never cloning 1x1 cached placeholders).
        let mut p0 = poses[0].clone();
        p0.frame = 0;
        let mut p1 = poses[0].clone();
        p1.frame = 1;
        let mut p2 = poses[0].clone();
        p2.frame = 2;
        let hold2 = vec![p0.clone(), p1.clone()];
        let hs2 = vec![None, Some(0)];
        let hits2 = vec![true, false];
        let mut exr1 = HashSet::new();
        exr1.insert(1usize);
        let skip2 = compute_skip_via_cache(&hold2, &hits2, &hs2, &exr1, true, false);
        assert_eq!(skip2, vec![false, false], "f0 must trace linear buffers for held EXR f1");

        let hold3 = vec![p0, p1, p2];
        let hs3 = vec![None, Some(0), Some(0)];
        let hits3 = vec![true, true, false];
        let mut exr2 = HashSet::new();
        exr2.insert(2usize);
        let skip3 = compute_skip_via_cache(&hold3, &hits3, &hs3, &exr2, true, false);
        assert_eq!(skip3, vec![false, false, false], "f0..f1 must preserve linear buffers for held EXR f2");

        let _ = fs::remove_dir_all(&dir);
    }
}
