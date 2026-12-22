//! Persistent single-process batch evaluator (`jolteon batch-worker`).
//! Keeps the Metal/CPU device, compiled pipelines, environment caches, and loaded GLB
//! (meshes, textures, BLASes, rigid animation rig) resident across cameras and poses.
//! Evaluates rigid node animations in memory with sub-millisecond TLAS-only updates,
//! eliminating per-view process spawns and intermediate pose GLB churn.
mod cinematic;
use super::{BackendPref, FrameRenderer};
use jolteon_cpu::basis::{
    prepare_basis_config, render_light_basis_with, write_light_basis_outputs,
};
use jolteon_cpu::encode::{encode_png_gray16, encode_png_gray8, encode_png_rgba};
use jolteon_cpu::env::BakedEnv;
use jolteon_cpu::fixtures::make_studio_cyclorama;
use jolteon_cpu::loaders::{
    load_glb_file_with_rig, parse_json, ActorOverride, GlbRig, JVal, PivotOverride,
};
use jolteon_cpu::{realtime, render_scene, render_scene_with_cache, RenderOutput};
use jolteon_bvh::SceneBvh;
use jolteon_ir::{
    kelvin_to_rgb, Aabb, DenoiseMode, EnvConfig, EnvPreset, Light, LightKind, Mat4, Material,
    OpenPbrParams, RenderConfig, RenderEngineKind, Scene, SceneObject, ToneMapper, Vec3,
    WorldVolume, PI,
};
use std::collections::{BTreeMap, HashMap, HashSet};
use std::fs;
use std::io::{self, BufRead, Write};
use std::path::Path;
use std::process::ExitCode;
use std::sync::Arc;
use std::time::Instant;

pub(super) const VERSION_STAMP: &str =
    concat!("jolteon ", env!("CARGO_PKG_VERSION"), " (batch-v1,basis-v1,shot-v1)");

const SHA256_K: [u32; 64] = [
    0x428a2f98, 0x71374491, 0xb5c0fbcf, 0xe9b5dba5, 0x3956c25b, 0x59f111f1, 0x923f82a4, 0xab1c5ed5,
    0xd807aa98, 0x12835b01, 0x243185be, 0x550c7dc3, 0x72be5d74, 0x80deb1fe, 0x9bdc06a7, 0xc19bf174,
    0xe49b69c1, 0xefbe4786, 0x0fc19dc6, 0x240ca1cc, 0x2de92c6f, 0x4a7484aa, 0x5cb0a9dc, 0x76f988da,
    0x983e5152, 0xa831c66d, 0xb00327c8, 0xbf597fc7, 0xc6e00bf3, 0xd5a79147, 0x06ca6351, 0x14292967,
    0x27b70a85, 0x2e1b2138, 0x4d2c6dfc, 0x53380d13, 0x650a7354, 0x766a0abb, 0x81c2c92e, 0x92722c85,
    0xa2bfe8a1, 0xa81a664b, 0xc24b8b70, 0xc76c51a3, 0xd192e819, 0xd6990624, 0xf40e3585, 0x106aa070,
    0x19a4c116, 0x1e376c08, 0x2748774c, 0x34b0bcb5, 0x391c0cb3, 0x4ed8aa4a, 0x5b9cca4f, 0x682e6ff3,
    0x748f82ee, 0x78a5636f, 0x84c87814, 0x8cc70208, 0x90befffa, 0xa4506ceb, 0xbef9a3f7, 0xc67178f2,
];

const SHA256_IV: [u32; 8] = [
    0x6a09e667, 0xbb67ae85, 0x3c6ef372, 0xa54ff53a,
    0x510e527f, 0x9b05688c, 0x1f83d9ab, 0x5be0cd19,
];

/// Pure-Rust FIPS 180-4 SHA-256 (zero external deps), accelerated on little-endian AArch64 with
/// stable ARMv8 hardware SHA2 instructions and exact portable scalar fallback elsewhere.
fn sha256_bytes(data: &[u8]) -> [u8; 32] {
    #[cfg(all(target_arch = "aarch64", target_endian = "little"))]
    {
        if std::arch::is_aarch64_feature_detected!("sha2") {
            // SAFETY: Runtime feature check confirmed ARMv8 SHA2 instructions are available.
            return unsafe { sha256_bytes_aarch64(data) };
        }
    }
    sha256_bytes_scalar(data)
}

#[cfg(all(target_arch = "aarch64", target_endian = "little"))]
#[target_feature(enable = "sha2")]
unsafe fn sha256_bytes_aarch64(data: &[u8]) -> [u8; 32] {
    use std::arch::aarch64::{
        vaddq_u32, vld1q_u32, vld1q_u8, vreinterpretq_u32_u8, vrev32q_u8, vsha256h2q_u32,
        vsha256hq_u32, vsha256su0q_u32, vsha256su1q_u32, vst1q_u32,
    };

    let mut abcd = vld1q_u32(SHA256_IV.as_ptr());
    let mut efgh = vld1q_u32(SHA256_IV.as_ptr().add(4));
    let k_ptr = SHA256_K.as_ptr();

    macro_rules! compress_block {
        ($ptr:expr) => {{
            let bp: *const u8 = $ptr;
            let mut m0 = vreinterpretq_u32_u8(vrev32q_u8(vld1q_u8(bp)));
            let mut m1 = vreinterpretq_u32_u8(vrev32q_u8(vld1q_u8(bp.add(16))));
            let mut m2 = vreinterpretq_u32_u8(vrev32q_u8(vld1q_u8(bp.add(32))));
            let mut m3 = vreinterpretq_u32_u8(vrev32q_u8(vld1q_u8(bp.add(48))));

            let abcd_orig = abcd;
            let efgh_orig = efgh;

            macro_rules! round4 {
                ($m:expr, $k:expr) => {{
                    let t = vaddq_u32($m, vld1q_u32(k_ptr.add($k)));
                    let abcd_prev = abcd;
                    abcd = vsha256hq_u32(abcd, efgh, t);
                    efgh = vsha256h2q_u32(efgh, abcd_prev, t);
                }};
            }
            macro_rules! sched4 {
                ($a:expr, $b:expr, $c:expr, $d:expr) => {{
                    $a = vsha256su1q_u32(vsha256su0q_u32($a, $b), $c, $d);
                }};
            }

            round4!(m0, 0);  sched4!(m0, m1, m2, m3);
            round4!(m1, 4);  sched4!(m1, m2, m3, m0);
            round4!(m2, 8);  sched4!(m2, m3, m0, m1);
            round4!(m3, 12); sched4!(m3, m0, m1, m2);
            round4!(m0, 16); sched4!(m0, m1, m2, m3);
            round4!(m1, 20); sched4!(m1, m2, m3, m0);
            round4!(m2, 24); sched4!(m2, m3, m0, m1);
            round4!(m3, 28); sched4!(m3, m0, m1, m2);
            round4!(m0, 32); sched4!(m0, m1, m2, m3);
            round4!(m1, 36); sched4!(m1, m2, m3, m0);
            round4!(m2, 40); sched4!(m2, m3, m0, m1);
            round4!(m3, 44); sched4!(m3, m0, m1, m2);
            round4!(m0, 48);
            round4!(m1, 52);
            round4!(m2, 56);
            round4!(m3, 60);

            abcd = vaddq_u32(abcd, abcd_orig);
            efgh = vaddq_u32(efgh, efgh_orig);
        }};
    }

    let chunks = data.chunks_exact(64);
    let rem = chunks.remainder();
    for ch in chunks {
        compress_block!(ch.as_ptr());
    }

    let bit_len = (data.len() as u64).wrapping_mul(8);
    let mut tail = [0u8; 128];
    tail[..rem.len()].copy_from_slice(rem);
    tail[rem.len()] = 0x80;
    let total_tail = if rem.len() + 1 + 8 <= 64 { 64 } else { 128 };
    tail[total_tail - 8..total_tail].copy_from_slice(&bit_len.to_be_bytes());
    compress_block!(tail.as_ptr());
    if total_tail == 128 {
        compress_block!(tail.as_ptr().add(64));
    }

    let mut h = [0u32; 8];
    vst1q_u32(h.as_mut_ptr(), abcd);
    vst1q_u32(h.as_mut_ptr().add(4), efgh);
    let mut out = [0u8; 32];
    for (i, word) in h.iter().enumerate() {
        out[i * 4..i * 4 + 4].copy_from_slice(&word.to_be_bytes());
    }
    out
}

fn sha256_bytes_scalar(data: &[u8]) -> [u8; 32] {
    let mut h = SHA256_IV;
    let bit_len = (data.len() as u64).wrapping_mul(8);
    let mut chunks = data.chunks_exact(64);
    let mut process = |block: &[u8; 64]| {
        let mut w = [0u32; 64];
        for i in 0..16 {
            w[i] = u32::from_be_bytes([block[i * 4], block[i * 4 + 1], block[i * 4 + 2], block[i * 4 + 3]]);
        }
        for i in 16..64 {
            let s0 = w[i - 15].rotate_right(7) ^ w[i - 15].rotate_right(18) ^ (w[i - 15] >> 3);
            let s1 = w[i - 2].rotate_right(17) ^ w[i - 2].rotate_right(19) ^ (w[i - 2] >> 10);
            w[i] = w[i - 16].wrapping_add(s0).wrapping_add(w[i - 7]).wrapping_add(s1);
        }
        let [mut a, mut b, mut c, mut d, mut e, mut f, mut g, mut hh] = h;
        for i in 0..64 {
            let s1 = e.rotate_right(6) ^ e.rotate_right(11) ^ e.rotate_right(25);
            let ch = (e & f) ^ ((!e) & g);
            let t1 = hh.wrapping_add(s1).wrapping_add(ch).wrapping_add(SHA256_K[i]).wrapping_add(w[i]);
            let s0 = a.rotate_right(2) ^ a.rotate_right(13) ^ a.rotate_right(22);
            let maj = (a & b) ^ (a & c) ^ (b & c);
            let t2 = s0.wrapping_add(maj);
            hh = g; g = f; f = e; e = d.wrapping_add(t1);
            d = c; c = b; b = a; a = t1.wrapping_add(t2);
        }
        h[0] = h[0].wrapping_add(a); h[1] = h[1].wrapping_add(b);
        h[2] = h[2].wrapping_add(c); h[3] = h[3].wrapping_add(d);
        h[4] = h[4].wrapping_add(e); h[5] = h[5].wrapping_add(f);
        h[6] = h[6].wrapping_add(g); h[7] = h[7].wrapping_add(hh);
    };
    for ch in &mut chunks {
        let block: &[u8; 64] = ch.try_into().unwrap();
        process(block);
    }
    let rem = chunks.remainder();
    let mut tail = [0u8; 128];
    tail[..rem.len()].copy_from_slice(rem);
    tail[rem.len()] = 0x80;
    let total_tail = if rem.len() + 1 + 8 <= 64 { 64 } else { 128 };
    tail[total_tail - 8..total_tail].copy_from_slice(&bit_len.to_be_bytes());
    let b0: &[u8; 64] = tail[0..64].try_into().unwrap();
    process(b0);
    if total_tail == 128 {
        let b1: &[u8; 64] = tail[64..128].try_into().unwrap();
        process(b1);
    }
    let mut out = [0u8; 32];
    for (i, word) in h.iter().enumerate() {
        out[i * 4..i * 4 + 4].copy_from_slice(&word.to_be_bytes());
    }
    out
}

#[cfg(test)]
mod sha256_tests {
    use super::*;

    #[test]
    fn sha256_matches_fips_vectors_and_boundary_lengths() {
        let vectors: &[(&[u8], &str)] = &[
            (b"", "e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855"),
            (b"abc", "ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad"),
            (
                b"abcdbcdecdefdefgefghfghighijhijkijkljklmklmnlmnomnopnopq",
                "248d6a61d20638b8e5c026930c3e6039a33ce45964ff2167f6ecedd419db06c1",
            ),
            (
                b"abcdefghbcdefghicdefghijdefghijkefghijklfghijklmghijklmnhijklmnoijklmnopjklmnopqklmnopqrlmnopqrsmnopqrstnopqrstu",
                "cf5b16a778af8380036ce59e7b0492370b249b11e8f07a51afac45037afee9d1",
            ),
        ];
        for &(msg, expected) in vectors {
            assert_eq!(hex_lower(&sha256_bytes_scalar(msg)), expected);
            assert_eq!(hex_lower(&sha256_bytes(msg)), expected);
        }
        // Million 'a' FIPS 180-4 long message vector
        let million_a = vec![b'a'; 1_000_000];
        let million_expected = "cdc76e5c9914fb9281a1c7e284d73e67f1809a48a497200e046d39ccc7112cd0";
        assert_eq!(hex_lower(&sha256_bytes_scalar(&million_a)), million_expected);
        assert_eq!(hex_lower(&sha256_bytes(&million_a)), million_expected);

        // Counterexample padding boundaries (55/56/57, 63/64/65, 119/120/121, 127/128/129) + unaligned slices
        let buf: Vec<u8> = (0..1024usize).map(|i| ((i.wrapping_mul(131) ^ (i >> 3)) & 0xFF) as u8).collect();
        for len in [0usize, 1, 2, 3, 54, 55, 56, 57, 63, 64, 65, 118, 119, 120, 121, 127, 128, 129, 191, 192, 193, 511, 512, 1000] {
            for off in [0usize, 1, 3, 7] {
                if off + len <= buf.len() {
                    let s = &buf[off..off + len];
                    assert_eq!(
                        sha256_bytes(s),
                        sha256_bytes_scalar(s),
                        "mismatch at off={off} len={len}"
                    );
                }
            }
        }
    }
}

fn hex_lower(bytes: &[u8]) -> String {
    const HEX: &[u8; 16] = b"0123456789abcdef";
    let mut s = String::with_capacity(bytes.len() * 2);
    for &b in bytes {
        s.push(HEX[(b >> 4) as usize] as char);
        s.push(HEX[(b & 0x0F) as usize] as char);
    }
    s
}

/// Compute `(renderer_fingerprint, binary_sha256)` for the running `jolteon` binary.
fn compute_renderer_fingerprint(backend_name: &str) -> (String, Option<String>) {
    if let Ok(exe) = std::env::current_exe() {
        if let Ok(bytes) = fs::read(&exe) {
            let full = hex_lower(&sha256_bytes(&bytes));
            let fp = format!("sha256:{}", &full[..16]);
            return (fp, Some(full));
        }
    }
    let fallback_src = format!("{VERSION_STAMP}|{backend_name}");
    let full = hex_lower(&sha256_bytes(fallback_src.as_bytes()));
    (format!("meta:{}", &full[..16]), None)
}

#[derive(Clone, Debug, PartialEq, Eq, Hash)]
struct EnvKey {
    preset: String,
    ev_bits: u32,
    bg_ev_bits: u32,
    rot_bits: u32,
    bg_blur_bits: u32,
}

#[derive(Clone, Debug, PartialEq, Eq)]
struct PoseKey {
    clip: String,
    secs_bits: u64,
}

#[derive(Clone, Debug, PartialEq, Eq)]
struct StudioKey {
    size_bits: u32,
    ground_bits: [u32; 3],
    rough_bits: u32,
    rot_bits: u32,
}

#[derive(Clone, Debug, PartialEq, Eq)]
struct VolumeKey {
    density_bits: u32,
    color_bits: [u32; 3],
    aniso_bits: u32,
    height_bits: u32,
    base_bits: u32,
    dist_bits: u32,
    emit_bits: [u32; 3],
}

impl VolumeKey {
    fn from_volume(v: &WorldVolume) -> Self {
        Self {
            density_bits: v.density.to_bits(),
            color_bits: [v.color.x.to_bits(), v.color.y.to_bits(), v.color.z.to_bits()],
            aniso_bits: v.anisotropy.to_bits(),
            height_bits: v.height_falloff.to_bits(),
            base_bits: v.height_base.to_bits(),
            dist_bits: v.max_distance.to_bits(),
            emit_bits: [v.emission.x.to_bits(), v.emission.y.to_bits(), v.emission.z.to_bits()],
        }
    }
}

#[derive(Clone, Debug, PartialEq, Eq)]
struct PivotKey {
    t: Option<[u32; 3]>,
    r: Option<[u32; 4]>,
    s: Option<[u32; 3]>,
}

#[derive(Clone, Debug, PartialEq, Eq)]
struct ActorKey {
    t: Option<[u32; 3]>,
    r: Option<[u32; 4]>,
    s: Option<[u32; 3]>,
    pivots: BTreeMap<String, PivotKey>,
}

type ActorStateKey = BTreeMap<String, ActorKey>;

#[derive(Clone, Debug, PartialEq, Eq)]
struct SunKey {
    id: String,
    dir_bits: [u32; 3],
    col_bits: [u32; 3],
    power_bits: u32,
    angle_bits: u32,
}

#[derive(Clone, Debug, PartialEq, Eq)]
struct LightStateKey {
    mounted_xforms: Vec<[[u32; 4]; 4]>,
    sun: Option<SunKey>,
    weights: BTreeMap<String, u32>,
}

struct MountedLayer {
    #[allow(dead_code)]
    id: String,
    rig: GlbRig,
    #[allow(dead_code)]
    is_static: bool,
    last_actor_state: ActorStateKey,
    cur_node_worlds: Vec<Mat4>,
}

struct MountedLight {
    layer_idx: usize,
    node_idx: usize,
    id: String,
    name: String,
    mount_actor: Option<String>,
    rest_light: Light,
}

struct MountedState {
    up_is_yup: bool,
    layers: Vec<MountedLayer>,
    actor_layer: BTreeMap<String, usize>,
    actor_rest_world: BTreeMap<String, Mat4>,
    actor_cur_world: BTreeMap<String, Mat4>,
    actor_oids: HashMap<String, HashSet<u32>>,
    lights: Vec<MountedLight>,
    default_env: EnvConfig,
    default_env_cache_key: String,
    current_actor_state: ActorStateKey,
    current_light_state: Option<LightStateKey>,
    gpu_vol: Option<VolumeKey>,
}

struct LoadedModel {
    scene: Scene,
    rig: GlbRig,
    subject_objs: Vec<usize>,
    subject_oids: HashSet<u32>,
    current_pose: Option<PoseKey>,
    mounted: Option<MountedState>,
    #[cfg(feature = "gpu")]
    gpu_fast: Option<jolteon_gpu::GpuUploadedScene>,
    #[cfg(feature = "gpu")]
    gpu_fast_env: Option<EnvKey>,
    studio_scene: Option<Scene>,
    studio_key: Option<StudioKey>,
    studio_pose: Option<PoseKey>,
    #[cfg(feature = "gpu")]
    gpu_studio: Option<jolteon_gpu::GpuUploadedScene>,
    #[cfg(feature = "gpu")]
    gpu_studio_env: Option<EnvKey>,
}

struct WorkerState {
    exposure: Option<cinematic::Shutter>,
    renderer: FrameRenderer,
    renderer_fingerprint: String,
    env_cache: HashMap<EnvKey, Arc<BakedEnv>>,
    model: Option<LoadedModel>,
    #[cfg(feature = "gpu")]
    gpu_scratch: jolteon_gpu::GpuRealtimeScratch,
}

pub(super) fn run(args: &[String]) -> ExitCode {
    let mut backend = BackendPref::default_for_build();
    let mut it = args.iter();
    while let Some(arg) = it.next() {
        match arg.as_str() {
            "--backend" => match it
                .next()
                .ok_or_else(|| "missing backend".to_string())
                .and_then(|s| BackendPref::parse(s))
            {
                Ok(v) => backend = v,
                Err(e) => {
                    eprintln!("ERR [batch-worker]: {e}");
                    return ExitCode::from(2);
                }
            },
            other => {
                eprintln!("ERR [batch-worker]: unknown option '{other}'");
                return ExitCode::from(2);
            }
        }
    }

    let renderer = match FrameRenderer::open(backend) {
        Ok(r) => r,
        Err(e) => {
            eprintln!("ERR [batch-worker]: {e}");
            return ExitCode::FAILURE;
        }
    };
    #[cfg(feature = "gpu")]
    {
        let mut fast_cfg = RenderConfig::default();
        fast_cfg.engine = RenderEngineKind::Fast;
        renderer.warm_for(&fast_cfg);
    }

    let backend_name = match &renderer {
        FrameRenderer::Cpu => "cpu",
        #[cfg(feature = "gpu")]
        FrameRenderer::Gpu { .. } => jolteon_gpu::BACKEND_NAME,
    };

    let (renderer_fp, binary_sha256) = compute_renderer_fingerprint(backend_name);
    let mut state = WorkerState {
        exposure: None,
        renderer,
        renderer_fingerprint: renderer_fp.clone(),
        env_cache: HashMap::new(),
        model: None,
        #[cfg(feature = "gpu")]
        gpu_scratch: jolteon_gpu::GpuRealtimeScratch::new(),
    };

    let stdin = io::stdin();
    let stdout = io::stdout();
    let mut out = stdout.lock();
    let banner = if let Some(ref sha) = binary_sha256 {
        format!(
            "{{\"ready\":true,\"cinematic_lens_v1\":true,\"shutter_v1\":true,\"focus_depth_v1\":true,\"paired_shadows_v1\":{},\"near_shadow_samples_v1\":{},\"version\":\"{}\",\"backend\":\"{}\",\"renderer_fingerprint\":\"{}\",\"binary_sha256\":\"{}\"}}",
            backend_name == "metal",
            backend_name == "metal",
            json_escape(VERSION_STAMP),
            json_escape(backend_name),
            json_escape(&renderer_fp),
            json_escape(sha),
        )
    } else {
        format!(
            "{{\"ready\":true,\"cinematic_lens_v1\":true,\"shutter_v1\":true,\"focus_depth_v1\":true,\"paired_shadows_v1\":{},\"near_shadow_samples_v1\":{},\"version\":\"{}\",\"backend\":\"{}\",\"renderer_fingerprint\":\"{}\"}}",
            backend_name == "metal",
            backend_name == "metal",
            json_escape(VERSION_STAMP),
            json_escape(backend_name),
            json_escape(&renderer_fp),
        )
    };
    if writeln!(out, "{banner}").and_then(|_| out.flush()).is_err() {
        return ExitCode::FAILURE;
    }

    for line in stdin.lock().lines() {
        let line = match line {
            Ok(l) => l,
            Err(e) => {
                eprintln!("ERR [batch-worker]: stdin read: {e}");
                return ExitCode::FAILURE;
            }
        };
        let trimmed = line.trim();
        if trimmed.is_empty() {
            continue;
        }
        let resp = match state.handle_line(trimmed) {
            Ok(json) => json,
            Err(err) => format!("{{\"ok\":false,\"error\":\"{}\"}}", json_escape(&err)),
        };
        if writeln!(out, "{resp}").and_then(|_| out.flush()).is_err() {
            return ExitCode::FAILURE;
        }
    }
    ExitCode::SUCCESS
}

/// Resolve a batch-worker `env` string into an `EnvPreset` and canonical cache key.
/// Rejects unknown preset names and unreadable/corrupt image files instead of falling back silently.
fn resolve_env_preset(env_name: &str) -> Result<(EnvPreset, String), String> {
    let trimmed = env_name.trim();
    if trimmed.is_empty() {
        return Err("env: empty environment preset or path".to_string());
    }
    let lower = trimmed.to_ascii_lowercase();
    match lower.as_str() {
        "studio_soft" => Ok((EnvPreset::StudioSoft, lower)),
        "studio_3point" => Ok((EnvPreset::Studio3Point, lower)),
        "product_dark_rim" => Ok((EnvPreset::ProductDarkRim, lower)),
        "arch_overcast" => Ok((EnvPreset::ArchOvercast, lower)),
        "clear_day_sky" => Ok((EnvPreset::ClearDaySky, lower)),
        "golden_hour_sky" => Ok((EnvPreset::GoldenHourSky, lower)),
        "sky" | "physical_sky" => Ok((
            EnvPreset::PhysicalSky {
                sun_elevation_deg: 38.0,
                sun_azimuth_deg: 35.0,
                air_density: 1.0,
                dust_density: 1.0,
                ozone_density: 1.0,
                altitude_m: 0.0,
            },
            "sky".to_string(),
        )),
        _ if jolteon_cpu::env::is_env_image_path(&lower) || Path::new(trimmed).exists() => {
            let p = Path::new(trimmed);
            let bytes = fs::read(p).map_err(|e| format!("env: read '{trimmed}': {e}"))?;
            let tex = jolteon_cpu::env::load_env_image(trimmed, &bytes)
                .map_err(|e| format!("env: decode '{trimmed}': {e}"))?;
            let key = fs::canonicalize(p)
                .unwrap_or_else(|_| p.to_path_buf())
                .to_string_lossy()
                .into_owned();
            // A mounted lighting edit can replace HDR data in place.
            let digest = hex_lower(&sha256_bytes(&bytes));
            Ok((EnvPreset::Hdri(tex), format!("hdri:{key}:{digest}")))
        }
        _ => Err(format!(
            "env: unknown preset or unreadable image path '{trimmed}' (expected studio_soft, studio_3point, product_dark_rim, arch_overcast, clear_day_sky, golden_hour_sky, sky, or an existing .hdr/.exr/.png/.jpg file)"
        )),
    }
}

impl WorkerState {
    fn get_or_build_env(&mut self, settings: &EnvConfig, cache_key: &str) -> (EnvKey, Arc<BakedEnv>) {
        let key = EnvKey {
            preset: cache_key.to_string(),
            ev_bits: settings.exposure_ev.to_bits(),
            bg_ev_bits: settings.bg_exposure_ev.to_bits(),
            rot_bits: settings.rotation_deg.to_bits(),
            bg_blur_bits: settings.bg_blur.to_bits(),
        };
        // Rotating an HDRI over long timelines creates a unique cache key
        // per pose. Bound the working set even for a persistent preview.
        if !self.env_cache.contains_key(&key) {
            let large = |k: &EnvKey| k.preset.starts_with("hdri:");
            if large(&key) && self.env_cache.keys().filter(|k| large(k)).count() >= 2 {
                self.env_cache.retain(|k, _| !large(k));
            }
            if self.env_cache.len() >= 16 {
                self.env_cache.clear();
            }
        }
        let baked = self
            .env_cache
            .entry(key.clone())
            .or_insert_with(|| Arc::new(BakedEnv::build(settings)))
            .clone();
        (key, baked)
    }

    fn handle_line(&mut self, line: &str) -> Result<String, String> {
        // Only a successfully accumulated sample may deposit the next
        // shutter state. Parse errors and intervening commands discard it.
        let previous = self.exposure.take();
        let req = parse_json(line)?;
        let cmd = req
            .get("cmd")
            .and_then(JVal::as_str)
            .ok_or("missing 'cmd' field")?;
        match cmd {
            "load" => self.cmd_load(&req),
            "mount" => self.cmd_mount(&req),
            "render" if self.model.as_ref().is_some_and(|m| m.mounted.is_some()) => {
                self.cmd_render_mounted(&req, previous)
            }
            "render" => self.cmd_render(&req),
            "render_basis" => self.cmd_render_basis(&req),
            "ping" => Ok("{\"ok\":true}".to_string()),
            other => Err(format!("unknown command '{other}'")),
        }
    }

    fn cmd_mount(&mut self, req: &JVal) -> Result<String, String> {
        let t0 = Instant::now();
        let up_str = req.get("up").and_then(JVal::as_str).unwrap_or("+Y");
        let up_is_yup = match up_str.trim().to_ascii_uppercase().as_str() {
            "+Y" | "Y" | "YUP" | "Y-UP" => true,
            "+Z" | "Z" | "ZUP" | "Z-UP" => false,
            other => return Err(format!("mount: unsupported 'up' axis '{other}' (expected '+Y' or '+Z')")),
        };
        let layers_arr = req
            .get("layers")
            .and_then(JVal::as_arr)
            .filter(|a| !a.is_empty())
            .ok_or("mount: missing or empty 'layers' array")?;
        let keep_imported_lights = req
            .get("keep_imported_lights")
            .and_then(JVal::as_bool)
            .unwrap_or(true);

        let (default_env, default_env_cache_key) = match req.get("env") {
            Some(v) if !matches!(v, JVal::Null) => parse_env_spec(v, 0.0, 0.0)?,
            _ => {
                let (preset, key) = resolve_env_preset("studio_soft")?;
                let mut ec = EnvConfig::default();
                ec.preset = preset;
                (ec, key)
            }
        };

        let mut scene = Scene::default();
        let mut subject_objs = Vec::new();
        let mut mounted_layers = Vec::with_capacity(layers_arr.len());
        let mut seen_layer_ids = HashSet::new();
        let mut actor_layer: BTreeMap<String, usize> = BTreeMap::new();
        let mut actor_rest_world: BTreeMap<String, Mat4> = BTreeMap::new();
        let mut actor_cur_world: BTreeMap<String, Mat4> = BTreeMap::new();
        let mut actor_oids: HashMap<String, HashSet<u32>> = HashMap::new();
        let mut mounted_lights: Vec<MountedLight> = Vec::new();

        for (li, lj) in layers_arr.iter().enumerate() {
            let lid = lj
                .get("id")
                .and_then(JVal::as_str)
                .map(str::trim)
                .filter(|s| !s.is_empty())
                .ok_or_else(|| format!("mount: layers[{li}] missing non-empty 'id'"))?
                .to_string();
            if !seen_layer_ids.insert(lid.clone()) {
                return Err(format!("mount: duplicate layer id '{lid}'"));
            }
            let model_path = lj
                .get("model")
                .and_then(JVal::as_str)
                .filter(|s| !s.trim().is_empty())
                .ok_or_else(|| format!("mount: layer '{lid}' missing 'model' path"))?;
            let is_static = lj.get("static").and_then(JVal::as_bool).unwrap_or(false);

            let (objs, rig) = load_glb_file_with_rig(&mut scene, Path::new(model_path), &lid)
                .map_err(|e| format!("mount: layer '{lid}' ({model_path}): {e}"))?;
            subject_objs.extend_from_slice(&objs);

            for aid in rig.actor_ids() {
                if actor_layer.contains_key(aid) {
                    return Err(format!("mount: duplicate actor id '{aid}' across layers"));
                }
                actor_layer.insert(aid.to_string(), li);
                if let Some(rw) = rig.actor_rest_world(aid) {
                    actor_rest_world.insert(aid.to_string(), rw);
                    actor_cur_world.insert(aid.to_string(), rw);
                }
                let oids: HashSet<u32> = rig
                    .actor_scene_objs(aid)
                    .iter()
                    .filter_map(|&oi| scene.objects.get(oi).map(|o| o.id))
                    .collect();
                actor_oids.insert(aid.to_string(), oids);
            }

            if keep_imported_lights {
                for rl in rig.lights() {
                    mounted_lights.push(MountedLight {
                        layer_idx: li,
                        node_idx: rl.node_idx,
                        id: rl.id.clone(),
                        name: rl.name.clone(),
                        mount_actor: rl.mount.clone(),
                        rest_light: rl.rest_light.clone(),
                    });
                }
            }

            let cur_node_worlds = (0..)
                .map_while(|ni| rig.node_rest_world(ni))
                .collect::<Vec<_>>();
            mounted_layers.push(MountedLayer {
                id: lid,
                rig,
                is_static,
                last_actor_state: BTreeMap::new(),
                cur_node_worlds,
            });
        }

        // Apply explicit light_mounts overrides from mount request (strict validation).
        if let Some(lm_val) = req.get("light_mounts") {
            match lm_val {
                JVal::Obj(map) => {
                    for (light_key, actor_val) in map {
                        let target_actor = match actor_val {
                            JVal::Null => None,
                            JVal::Str(aid) => {
                                if !actor_layer.contains_key(aid) {
                                    return Err(format!(
                                        "mount: light_mounts['{light_key}'] references unknown actor '{aid}'"
                                    ));
                                }
                                Some(aid.clone())
                            }
                            _ => {
                                return Err(format!(
                                    "mount: light_mounts['{light_key}'] must be actor id string or null"
                                ));
                            }
                        };
                        let mut matched = false;
                        for ml in &mut mounted_lights {
                            if ml.id == *light_key || ml.name == *light_key {
                                ml.mount_actor = target_actor.clone();
                                matched = true;
                            }
                        }
                        if !matched {
                            return Err(format!(
                                "mount: light_mounts references unknown light '{light_key}'"
                            ));
                        }
                    }
                }
                JVal::Null => {}
                _ => return Err("mount: 'light_mounts' must be an object".into()),
            }
        }

        // Normalize initial scene lights, env, and volume.
        scene.lights.clear();
        for ml in &mounted_lights {
            scene.lights.push(ml.rest_light.clone());
        }
        scene.env = default_env.clone();
        scene.volume = WorldVolume::default();

        let subject_oids: HashSet<u32> = subject_objs
            .iter()
            .filter_map(|&oi| scene.objects.get(oi).map(|o| o.id))
            .collect();

        let load_ms = t0.elapsed().as_secs_f64() * 1000.0;
        let t_up = Instant::now();

        let (env_key, baked_env) = self.get_or_build_env(&default_env, &default_env_cache_key);
        let init_vol_key = VolumeKey::from_volume(&scene.volume);
        let init_light_key = LightStateKey {
            mounted_xforms: mounted_lights.iter().map(|_| mat4_to_bits(Mat4::IDENTITY)).collect(),
            sun: None,
            weights: BTreeMap::new(),
        };

        #[cfg(feature = "gpu")]
        let (gpu_fast, gpu_fast_env, gpu_vol) = match &self.renderer {
            FrameRenderer::Cpu => (None, None, None),
            FrameRenderer::Gpu { context, preference } => {
                let mut rt_cfg = RenderConfig::default();
                rt_cfg.engine = RenderEngineKind::Realtime;
                context.warm_pipelines(&rt_cfg);
                match jolteon_gpu::GpuUploadedScene::upload_scene_dynamic(
                    context,
                    &scene,
                    &baked_env,
                    false,
                    0,
                ) {
                    Ok(u) => (Some(u), Some(env_key), Some(init_vol_key)),
                    Err(e) if *preference == BackendPref::Auto => {
                        eprintln!("WARN [batch-worker]: GPU mount upload failed ({e}); using CPU");
                        (None, None, None)
                    }
                    Err(e) => return Err(e),
                }
            }
        };
        #[cfg(not(feature = "gpu"))]
        let gpu_vol: Option<VolumeKey> = {
            let _ = (&env_key, &baked_env);
            Some(init_vol_key)
        };

        let upload_ms = t_up.elapsed().as_secs_f64() * 1000.0;
        let obj_count = subject_objs.len();
        let light_count = mounted_lights.len();

        let actors_json: Vec<String> = actor_layer
            .keys()
            .map(|a| format!("\"{}\"", json_escape(a)))
            .collect();
        let mut pivots_entries = Vec::new();
        for (aid, &li) in &actor_layer {
            let pnames: Vec<String> = mounted_layers[li]
                .rig
                .actor_pivot_names(aid)
                .into_iter()
                .filter(|n| n.starts_with("pivot_"))
                .map(|p| format!("\"{}\"", json_escape(p)))
                .collect();
            if !pnames.is_empty() {
                pivots_entries.push(format!("\"{}\":[{}]", json_escape(aid), pnames.join(",")));
            }
        }
        let light_ids_json: Vec<String> = mounted_lights
            .iter()
            .map(|ml| format!("\"{}\"", json_escape(&ml.id)))
            .collect();

        self.model = Some(LoadedModel {
            scene,
            rig: GlbRig::default(),
            subject_objs,
            subject_oids,
            current_pose: None,
            mounted: Some(MountedState {
                up_is_yup,
                layers: mounted_layers,
                actor_layer,
                actor_rest_world,
                actor_cur_world,
                actor_oids,
                lights: mounted_lights,
                default_env,
                default_env_cache_key,
                current_actor_state: BTreeMap::new(),
                current_light_state: Some(init_light_key),
                gpu_vol,
            }),
            #[cfg(feature = "gpu")]
            gpu_fast,
            #[cfg(feature = "gpu")]
            gpu_fast_env,
            studio_scene: None,
            studio_key: None,
            studio_pose: None,
            #[cfg(feature = "gpu")]
            gpu_studio: None,
            #[cfg(feature = "gpu")]
            gpu_studio_env: None,
        });

        Ok(format!(
            "{{\"ok\":true,\"load_ms\":{load_ms:.3},\"upload_ms\":{upload_ms:.3},\"objects\":{obj_count},\"lights\":{light_count},\"up\":\"{}\",\"actors\":[{}],\"pivots\":{{{}}},\"light_ids\":[{}],\"renderer_fingerprint\":\"{}\"}}",
            if up_is_yup { "+Y" } else { "+Z" },
            actors_json.join(","),
            pivots_entries.join(","),
            light_ids_json.join(","),
            json_escape(&self.renderer_fingerprint),
        ))
    }

    fn cmd_load(&mut self, req: &JVal) -> Result<String, String> {
        let t0 = Instant::now();
        let model_path = req
            .get("model")
            .and_then(JVal::as_str)
            .ok_or("load: missing 'model' path")?;
        let mut scene = Scene::default();
        let (subject_objs, rig) = load_glb_file_with_rig(&mut scene, Path::new(model_path), "study")?;
        let subject_oids: HashSet<u32> = subject_objs
            .iter()
            .filter_map(|&oi| scene.objects.get(oi).map(|o| o.id))
            .collect();
        let clips_json: Vec<String> = rig
            .clip_names()
            .into_iter()
            .map(|c| format!("\"{}\"", json_escape(c)))
            .collect();
        let obj_count = subject_objs.len();
        self.model = Some(LoadedModel {
            scene,
            rig,
            subject_objs,
            subject_oids,
            current_pose: None,
            mounted: None,
            #[cfg(feature = "gpu")]
            gpu_fast: None,
            #[cfg(feature = "gpu")]
            gpu_fast_env: None,
            studio_scene: None,
            studio_key: None,
            studio_pose: None,
            #[cfg(feature = "gpu")]
            gpu_studio: None,
            #[cfg(feature = "gpu")]
            gpu_studio_env: None,
        });
        let load_ms = t0.elapsed().as_secs_f64() * 1000.0;
        Ok(format!(
            "{{\"ok\":true,\"load_ms\":{load_ms:.3},\"objects\":{obj_count},\"clips\":[{}]}}",
            clips_json.join(",")
        ))
    }

    fn cmd_render(&mut self, req: &JVal) -> Result<String, String> {
        if req.get("paired_shadows").and_then(JVal::as_bool) == Some(true)
            || req.get("near_shadow_samples").is_some()
        {
            return Err("render: paired shadows require a mounted shot".into());
        }
        let t0 = Instant::now();
        let out_path = req
            .get("out")
            .and_then(JVal::as_str)
            .ok_or("render: missing 'out' path")?;
        let mask_out = req.get("mask_out").and_then(JVal::as_str);
        let sheet = req.get("sheet").and_then(JVal::as_str);
        let eye_opt = req.get("eye").and_then(JVal::as_vec3);
        let target_opt = req.get("target").and_then(JVal::as_vec3);
        let az_opt = req.get("az").and_then(JVal::as_f32);
        let el_opt = req.get("el").and_then(JVal::as_f32);
        let fill = req.get("fill").and_then(JVal::as_f32).unwrap_or(0.78);
        let orbit_mode = sheet.is_some() || (eye_opt.is_none() && (az_opt.is_some() || el_opt.is_some()));
        let (eye, target) = if orbit_mode {
            ([0.0f32; 3], [0.0f32; 3])
        } else {
            (
                eye_opt.ok_or("render: missing 'eye' (or 'az'/'el'/'sheet')")?,
                target_opt.ok_or("render: missing 'target' (or 'az'/'el'/'sheet')")?,
            )
        };
        let fov = req.get("fov").and_then(JVal::as_f32).unwrap_or(45.0);
        let size_arr = req
            .get("size")
            .and_then(JVal::as_arr)
            .filter(|a| a.len() >= 2)
            .ok_or("render: missing 'size'")?;
        let width = size_arr[0].as_usize().ok_or("render: invalid width")? as u32;
        let height = size_arr[1].as_usize().ok_or("render: invalid height")? as u32;
        let ev = req.get("ev").and_then(JVal::as_f32).unwrap_or(0.0);
        let strict = req.get("strict").and_then(JVal::as_bool).unwrap_or(true);
        let pose: Option<(String, f64)> = match req.get("pose") {
            Some(JVal::Arr(arr)) if arr.len() >= 2 => {
                let clip = arr[0].as_str().ok_or("render: pose[0] must be clip name")?;
                let secs = match &arr[1] {
                    JVal::Num(n) => *n,
                    _ => return Err("render: pose[1] must be seconds".into()),
                };
                Some((clip.to_string(), secs))
            }
            Some(JVal::Null) | None => None,
            _ => return Err("render: invalid 'pose' field".into()),
        };
        let pose_key = pose.as_ref().map(|(c, s)| PoseKey {
            clip: c.clone(),
            secs_bits: s.to_bits(),
        });

        let studio = req.get("studio").filter(|v| !matches!(v, JVal::Null));
        let mut cfg = RenderConfig::default();
        cfg.width = width;
        cfg.height = height;
        cfg.exposure_ev = 0.0;
        cfg.auto_exposure = req.get("auto_ev").and_then(JVal::as_bool).unwrap_or(false);
        cfg.strict = strict;
        if let Some(tone) = req.get("tone").and_then(JVal::as_str).and_then(ToneMapper::from_str_opt) {
            cfg.tonemap = tone;
        } else if orbit_mode {
            cfg.tonemap = ToneMapper::Agx;
        } else {
            cfg.tonemap = ToneMapper::AgxPunchy;
        }
        if let Some(den) = req.get("denoise").and_then(JVal::as_str) {
            cfg.denoise = match den {
                "off" => DenoiseMode::Off,
                "fast" => DenoiseMode::Fast3x3,
                "oidn" | "hq" => DenoiseMode::Oidn,
                _ => DenoiseMode::Atrous5x5,
            };
        }

        let (output, subject_oids) = if let Some(st) = studio {
            cfg.engine = RenderEngineKind::Path;
            cfg.spp = st.get("spp").and_then(JVal::as_usize).unwrap_or(128) as u32;
            cfg.bloom_strength = st.get("bloom").and_then(JVal::as_f32).unwrap_or(0.0);
            cfg.transparent_bg = false;

            let m = self.model.as_mut().ok_or("render: no model loaded")?;
            let mut base_b = Aabb::EMPTY;
            for &oi in &m.subject_objs {
                base_b.grow_aabb(m.scene.object_bounds(oi));
            }
            let auto_stage_size = if base_b.is_valid() {
                (base_b.extent().len() * 8.0).clamp(1.2, 8.0)
            } else {
                4.0
            };
            let stage_size = st.get("size").and_then(JVal::as_f32).unwrap_or(auto_stage_size);
            let ground = st.get("ground").and_then(JVal::as_vec3).unwrap_or([0.16, 0.175, 0.20]);
            let rough = st.get("roughness").and_then(JVal::as_f32).unwrap_or(0.82);
            let rot = st.get("rotation").and_then(JVal::as_f32).unwrap_or(az_opt.unwrap_or(0.0));
            let skey = StudioKey {
                size_bits: stage_size.to_bits(),
                ground_bits: [ground[0].to_bits(), ground[1].to_bits(), ground[2].to_bits()],
                rough_bits: rough.to_bits(),
                rot_bits: rot.to_bits(),
            };

            let env_name = st.get("env").and_then(JVal::as_str).unwrap_or("studio_soft");
            let (env_preset, env_cache_key) = resolve_env_preset(env_name)?;
            let mut env_settings = EnvConfig::default();
            env_settings.preset = env_preset;
            env_settings.exposure_ev = st.get("env_ev").and_then(JVal::as_f32).unwrap_or(ev - 0.5);
            env_settings.bg_exposure_ev = st.get("bg_ev").and_then(JVal::as_f32).unwrap_or(-2.5);
            let (_env_key, _baked_env) = self.get_or_build_env(&env_settings, &env_cache_key);

            let m = self.model.as_mut().ok_or("render: no model loaded")?;
            let rebuild_studio = m.studio_scene.is_none() || m.studio_key.as_ref() != Some(&skey);
            if rebuild_studio {
                let mut sc = m.scene.clone();
                let mut pbr = OpenPbrParams::default();
                pbr.base_color = ground;
                pbr.specular_roughness = rough;
                pbr.specular_weight = 0.18;
                let mat_id = sc.add_material(Material::from_pbr("studio_cyc", pbr));
                let mid = sc.add_mesh(make_studio_cyclorama("stage", stage_size));
                let mut obj = SceneObject::new(0, "stage", mid);
                obj.material_override = Some(mat_id);
                obj.is_hero = false;
                obj.set_transform(Mat4::from_euler_deg(0.0, 0.0, rot));
                sc.add_object(obj);
                m.studio_scene = Some(sc);
                m.studio_key = Some(skey);
                m.studio_pose = m.current_pose.clone();
                #[cfg(feature = "gpu")]
                {
                    m.gpu_studio = None;
                    m.gpu_studio_env = None;
                }
            }

            let sc = m.studio_scene.as_mut().unwrap();
            let pose_changed = m.studio_pose != pose_key;
            if pose_changed {
                let pose_ref = pose.as_ref().map(|(c, s)| (c.as_str(), *s));
                m.rig.apply_pose(sc, pose_ref)?;
                m.studio_pose = pose_key.clone();
                if m.rig.has_deformers() {
                    #[cfg(feature = "gpu")]
                    {
                        m.gpu_studio = None;
                        m.gpu_studio_env = None;
                    }
                }
            }

            // Compute posed subject bounds and aim all studio area lights identically to DSL `aim(subject, ...)`.
            let mut target_b = Aabb::EMPTY;
            for &oi in &m.subject_objs {
                target_b.grow_aabb(sc.object_bounds(oi));
            }
            let center = if target_b.is_valid() { target_b.center() } else { Vec3::ZERO };
            let ext_len = if target_b.is_valid() { target_b.extent().len().max(0.05) } else { 0.25 };
            sc.lights.clear();
            if let Some(lights_arr) = st.get("lights").and_then(JVal::as_arr) {
                for (li, lj) in lights_arr.iter().enumerate() {
                    let sz = lj.get("size").and_then(JVal::as_arr).map(|a| {
                        [
                            a.first().and_then(JVal::as_f32).unwrap_or(1.0),
                            a.get(1).and_then(JVal::as_f32).unwrap_or(1.0),
                        ]
                    }).unwrap_or([1.0, 1.0]);
                    let power = lj.get("power").and_then(JVal::as_f32).unwrap_or(50.0);
                    let temp = lj.get("temp").and_then(JVal::as_f32).unwrap_or(5600.0);
                    let pos_init = lj.get("pos").and_then(JVal::as_vec3).map(Vec3::from_array).unwrap_or(Vec3::new(0.0, 0.0, 1.0));
                    let az = lj.get("az").and_then(JVal::as_f32).unwrap_or(38.0) * (PI / 180.0);
                    let el = lj.get("el").and_then(JVal::as_f32).unwrap_or(42.0) * (PI / 180.0);
                    let dist = lj.get("dist").and_then(JVal::as_f32).unwrap_or((ext_len * 2.2).max(0.6));
                    let mut light = Light::area_rect(
                        format!("light{li}"),
                        pos_init,
                        Vec3::new(0.0, 0.0, 0.5),
                        sz[0],
                        sz[1],
                        kelvin_to_rgb(temp),
                        power,
                    );
                    let offset = Vec3::new(az.sin() * el.cos(), -az.cos() * el.cos(), el.sin()) * dist;
                    light.pos = center + offset;
                    light.dir = (center - light.pos).normalize();
                    sc.lights.push(light);
                }
            } else {
                // Proportional broad 3-point softbox rig scaled to subject size:
                // silky specular gradients, visible surface detail, grounded contact shadow, zero fireflies.
                let cam_az = az_opt.unwrap_or(32.0);
                let dist = (ext_len * 2.8).max(0.55);
                let presets: [(&str, f32, f32, f32, f32, f32, f32); 3] = [
                    ("key_softbox", cam_az + 38.0, 48.0, dist * 0.85, dist * 0.65, 5700.0, dist * dist * 8.5),
                    ("fill_softbox", cam_az - 66.0, 30.0, dist * 1.05, dist * 0.78, 6600.0, dist * dist * 4.4),
                    ("rim_softbox", cam_az + 148.0, 38.0, dist * 0.72, dist * 0.36, 6200.0, dist * dist * 5.2),
                ];
                for (name, laz_deg, lel_deg, sw, sh, temp, power) in presets {
                    let laz = laz_deg * (PI / 180.0);
                    let lel = lel_deg * (PI / 180.0);
                    let offset = Vec3::new(laz.sin() * lel.cos(), -laz.cos() * lel.cos(), lel.sin()) * dist;
                    let lpos = center + offset;
                    let mut light = Light::area_rect(
                        name.to_string(),
                        lpos,
                        center,
                        sw,
                        sh,
                        kelvin_to_rgb(temp),
                        power,
                    );
                    light.dir = (center - lpos).normalize();
                    sc.lights.push(light);
                }
            }

            sc.env = env_settings;
            if orbit_mode {
                let aspect = width as f32 / height.max(1) as f32;
                let az = az_opt.unwrap_or(32.0);
                let el = el_opt.unwrap_or(20.0);
                sc.camera.fov_y_deg = fov;
                sc.camera.frame_aabb(target_b, fill, az, el, aspect);
            } else {
                sc.camera.pos = Vec3::from_array(eye);
                sc.camera.target = Vec3::from_array(target);
                sc.camera.up = Vec3::Z;
                sc.camera.fov_y_deg = fov;
            }

            let out_img: RenderOutput = match &self.renderer {
                FrameRenderer::Cpu => render_scene(sc, &cfg),
                #[cfg(feature = "gpu")]
                FrameRenderer::Gpu { context, preference } => {
                    if m.gpu_studio.is_none() {
                        match jolteon_gpu::GpuUploadedScene::upload_scene_dynamic(
                            context,
                            sc,
                            &_baked_env,
                            cfg.include_collision_hulls,
                            cfg.lod_level,
                        ) {
                            Ok(u) => {
                                m.gpu_studio = Some(u);
                                m.gpu_studio_env = Some(_env_key.clone());
                            }
                            Err(e) if *preference == BackendPref::Auto => {
                                eprintln!("WARN [batch-worker]: GPU studio upload failed ({e}); using CPU");
                                return finish_output(render_scene(sc, &cfg), &m.subject_oids, out_path, mask_out, t0);
                            }
                            Err(e) => return Err(e),
                        }
                    } else {
                        let gpu = m.gpu_studio.as_mut().unwrap();
                        if pose_changed {
                            #[cfg(target_os = "macos")]
                            gpu.update_transforms(context, sc)?;
                        }
                        if m.gpu_studio_env.as_ref() != Some(&_env_key) {
                            gpu.update_env(context, sc, &_baked_env)?;
                            m.gpu_studio_env = Some(_env_key.clone());
                        }
                        gpu.update_lights(context, sc)?;
                    }
                    jolteon_gpu::render_uploaded_scene_gpu(
                        context,
                        m.gpu_studio.as_ref().unwrap(),
                        sc,
                        &cfg,
                    )?
                }
            };
            (out_img, m.subject_oids.clone())
        } else {
            cfg.engine = match req.get("engine").and_then(JVal::as_str).unwrap_or("fast") {
                "pt" | "path" => RenderEngineKind::Path,
                "realtime" | "rt" => RenderEngineKind::Realtime,
                _ => RenderEngineKind::Fast,
            };
            cfg.ssilvb_enabled = req.get("ssilvb").and_then(JVal::as_bool).unwrap_or(orbit_mode && cfg.engine == RenderEngineKind::Fast);
            cfg.ssr_enabled = req.get("ssr").and_then(JVal::as_bool).unwrap_or(false);
            cfg.transparent_bg = req.get("transparent").and_then(JVal::as_bool).unwrap_or(!orbit_mode);
            cfg.bloom_strength = req.get("bloom").and_then(JVal::as_f32).unwrap_or(0.0);
            if let Some(spp) = req.get("spp").and_then(JVal::as_usize) {
                cfg.spp = spp as u32;
            }
            let auto_lights = req.get("auto_lights").and_then(JVal::as_bool).unwrap_or(orbit_mode);

            let env_name = req
                .get("env")
                .and_then(JVal::as_str)
                .unwrap_or(if orbit_mode { "studio_soft" } else { "studio_3point" });
            let bg_ev = req
                .get("bg_ev")
                .and_then(JVal::as_f32)
                .unwrap_or(if orbit_mode { 0.0 } else { -3.0 });
            let (preset, env_cache_key) = resolve_env_preset(env_name)?;
            let mut env_settings = EnvConfig::default();
            env_settings.preset = preset;
            env_settings.exposure_ev = ev;
            env_settings.bg_exposure_ev = bg_ev;
            if let Some(rot) = req.get("env_rot").and_then(JVal::as_f32) {
                env_settings.rotation_deg = rot;
            }
            if let Some(blur) = req.get("bg_blur").and_then(JVal::as_f32) {
                env_settings.bg_blur = blur.clamp(0.0, 1.0);
            }
            let (_env_key, _baked_env) = self.get_or_build_env(&env_settings, &env_cache_key);

            let m = self.model.as_mut().ok_or("render: no model loaded")?;
            let pose_changed = m.current_pose != pose_key;
            if pose_changed {
                let pose_ref = pose.as_ref().map(|(c, s)| (c.as_str(), *s));
                m.rig.apply_pose(&mut m.scene, pose_ref)?;
                m.current_pose = pose_key;
                if m.rig.has_deformers() {
                    #[cfg(feature = "gpu")]
                    {
                        m.gpu_fast = None;
                        m.gpu_fast_env = None;
                    }
                }
            }
            m.scene.env = env_settings;
            let b = m.scene.hero_bounds(cfg.include_collision_hulls, cfg.lod_level);
            if auto_lights && b.is_valid() {
                let c = b.center();
                let dist = (b.extent().len() * 2.6).max(3.5);
                let key_pos = c + Vec3::new(0.62, -0.52, 0.58).normalize() * dist;
                let rim_pos = c + Vec3::new(-0.55, 0.72, 0.42).normalize() * dist;
                m.scene.lights.clear();
                m.scene.lights.push(Light::area_rect(
                    "key_area", key_pos, c, dist * 0.45, dist * 0.32, kelvin_to_rgb(5600.0), dist * dist * 16.0,
                ));
                m.scene.lights.push(Light::area_rect(
                    "rim_area", rim_pos, c, dist * 0.30, dist * 0.55, kelvin_to_rgb(7400.0), dist * dist * 10.0,
                ));
            } else if !auto_lights {
                m.scene.lights.clear();
            }

            if orbit_mode {
                let aspect = width as f32 / height.max(1) as f32;
                let az = az_opt.unwrap_or(32.0);
                let el = el_opt.unwrap_or(20.0);
                m.scene.camera.fov_y_deg = fov;
                m.scene.camera.frame_aabb(b, fill, az, el, aspect);
            } else {
                m.scene.camera.pos = Vec3::from_array(eye);
                m.scene.camera.target = Vec3::from_array(target);
                m.scene.camera.up = Vec3::Z;
                m.scene.camera.fov_y_deg = fov;
            }

            // Ensure resident GPU scene is uploaded and synced for both single views and contact sheets.
            #[cfg(feature = "gpu")]
            if let FrameRenderer::Gpu { context, preference } = &self.renderer {
                if m.gpu_fast.is_none() {
                    match jolteon_gpu::GpuUploadedScene::upload_scene_dynamic(
                        context,
                        &m.scene,
                        &_baked_env,
                        cfg.include_collision_hulls,
                        cfg.lod_level,
                    ) {
                        Ok(u) => {
                            m.gpu_fast = Some(u);
                            m.gpu_fast_env = Some(_env_key.clone());
                        }
                        Err(e) if *preference == BackendPref::Auto => {
                            eprintln!("WARN [batch-worker]: GPU upload failed ({e}); using CPU");
                        }
                        Err(e) => return Err(e),
                    }
                } else {
                    let gpu = m.gpu_fast.as_mut().unwrap();
                    if pose_changed {
                        #[cfg(target_os = "macos")]
                        gpu.update_transforms(context, &m.scene)?;
                    }
                    if m.gpu_fast_env.as_ref() != Some(&_env_key) {
                        gpu.update_env(context, &m.scene, &_baked_env)?;
                        m.gpu_fast_env = Some(_env_key.clone());
                    }
                    gpu.update_lights(context, &m.scene)?;
                }
            }

            let out_img: RenderOutput = match &self.renderer {
                FrameRenderer::Cpu => render_scene(&m.scene, &cfg),
                #[cfg(feature = "gpu")]
                FrameRenderer::Gpu { context, .. } => {
                    if let Some(gpu) = m.gpu_fast.as_ref() {
                        jolteon_gpu::render_uploaded_scene_gpu(context, gpu, &m.scene, &cfg)?
                    } else {
                        render_scene(&m.scene, &cfg)
                    }
                }
            };

            if let Some(kind) = sheet {
                let png = match &self.renderer {
                    #[cfg(feature = "gpu")]
                    FrameRenderer::Gpu { context, .. } if m.gpu_fast.is_some() => {
                        let gpu = m.gpu_fast.as_ref().unwrap();
                        jolteon_cpu::render_contact_sheet_with(&m.scene, &cfg, kind, |view, tile| {
                            jolteon_gpu::render_uploaded_scene_gpu(context, gpu, view, tile)
                                .map(|img| img.rgba8)
                        })?
                    }
                    _ => jolteon_cpu::render_contact_sheet(&m.scene, &cfg, kind)?,
                };
                fs::write(out_path, &png).map_err(|e| format!("write '{out_path}': {e}"))?;
                let strict_pass = out_img.audit.strict_pass;
                let render_ms = t0.elapsed().as_secs_f64() * 1000.0;
                return Ok(format!(
                    "{{\"ok\":true,\"strict_pass\":{strict_pass},\"render_ms\":{render_ms:.3},\"summary\":\"{}\"}}",
                    json_escape(&out_img.summary)
                ));
            }

            (out_img, m.subject_oids.clone())
        };

        finish_output(output, &subject_oids, out_path, mask_out, t0)
    }

    fn cmd_render_basis(&mut self, req: &JVal) -> Result<String, String> {
        let t0 = Instant::now();
        let out_dir = req
            .get("out_dir")
            .and_then(JVal::as_str)
            .ok_or("render_basis: missing 'out_dir' path")?;

        let eye_opt = req.get("eye").and_then(JVal::as_vec3);
        let target_opt = req.get("target").and_then(JVal::as_vec3);
        let az_opt = req.get("az").and_then(JVal::as_f32);
        let el_opt = req.get("el").and_then(JVal::as_f32);
        let fill = req.get("fill").and_then(JVal::as_f32).unwrap_or(0.72);
        let orbit_mode = eye_opt.is_none();
        let fov = req.get("fov").and_then(JVal::as_f32).unwrap_or(45.0);

        let (width, height) = if let Some(size_arr) = req.get("size").and_then(JVal::as_arr).filter(|a| a.len() >= 2) {
            (
                size_arr[0].as_usize().ok_or("render_basis: invalid width")? as u32,
                size_arr[1].as_usize().ok_or("render_basis: invalid height")? as u32,
            )
        } else {
            (512, 512)
        };
        let ev = req.get("ev").and_then(JVal::as_f32).unwrap_or(0.0);
        let bg_ev = req.get("bg_ev").and_then(JVal::as_f32).unwrap_or(0.0);
        let pose: Option<(String, f64)> = match req.get("pose") {
            Some(JVal::Arr(arr)) if arr.len() >= 2 => {
                let clip = arr[0].as_str().ok_or("render_basis: pose[0] must be clip name")?;
                let secs = match &arr[1] {
                    JVal::Num(n) => *n,
                    _ => return Err("render_basis: pose[1] must be seconds".into()),
                };
                Some((clip.to_string(), secs))
            }
            Some(JVal::Null) | None => None,
            _ => return Err("render_basis: invalid 'pose' field".into()),
        };
        let pose_key = pose.as_ref().map(|(c, s)| PoseKey {
            clip: c.clone(),
            secs_bits: s.to_bits(),
        });

        let mut cfg = RenderConfig::default();
        cfg.width = width;
        cfg.height = height;
        cfg.exposure_ev = req.get("cam_ev").and_then(JVal::as_f32).unwrap_or(0.0);
        cfg.transparent_bg = req.get("transparent").and_then(JVal::as_bool).unwrap_or(false);
        cfg.engine = match req.get("engine").and_then(JVal::as_str).unwrap_or("realtime") {
            "pt" | "path" => RenderEngineKind::Path,
            _ => RenderEngineKind::Realtime,
        };
        if let Some(spp) = req.get("spp").and_then(JVal::as_usize) {
            cfg.spp = spp as u32;
        }
        if let Some(sh) = req.get("shadow_samples").and_then(JVal::as_usize) {
            cfg.shadow_samples = (sh as u32).clamp(1, 16);
        }
        if let Some(tone) = req.get("tone").and_then(JVal::as_str).and_then(ToneMapper::from_str_opt) {
            cfg.tonemap = tone;
        }
        let basis_cfg = prepare_basis_config(&cfg);

        let env_name = req.get("env").and_then(JVal::as_str).unwrap_or("studio_soft");
        let (preset, _env_cache_key) = resolve_env_preset(env_name)?;
        let mut env_settings = EnvConfig::default();
        env_settings.preset = preset;
        env_settings.exposure_ev = ev;
        env_settings.bg_exposure_ev = bg_ev;
        if let Some(rot) = req.get("env_rot").and_then(JVal::as_f32) {
            env_settings.rotation_deg = rot;
        }
        if let Some(blur) = req.get("bg_blur").and_then(JVal::as_f32) {
            env_settings.bg_blur = blur.clamp(0.0, 1.0);
        }

        let m = self.model.as_mut().ok_or("render_basis: no model loaded")?;
        let pose_changed = m.current_pose != pose_key;
        if pose_changed {
            let pose_ref = pose.as_ref().map(|(c, s)| (c.as_str(), *s));
            m.rig.apply_pose(&mut m.scene, pose_ref)?;
            m.current_pose = pose_key;
            if m.rig.has_deformers() {
                #[cfg(feature = "gpu")]
                {
                    m.gpu_fast = None;
                    m.gpu_fast_env = None;
                }
            }
        }
        m.scene.env = env_settings;

        let b = m.scene.hero_bounds(basis_cfg.include_collision_hulls, basis_cfg.lod_level);
        if orbit_mode {
            let aspect = width as f32 / height.max(1) as f32;
            let az = az_opt.unwrap_or(32.0);
            let el = el_opt.unwrap_or(22.0);
            m.scene.camera.fov_y_deg = fov;
            m.scene.camera.frame_aabb(b, fill, az, el, aspect);
        } else {
            let eye = eye_opt.ok_or("render_basis: missing 'eye'")?;
            let target = target_opt.ok_or("render_basis: missing 'target'")?;
            m.scene.camera.pos = Vec3::from_array(eye);
            m.scene.camera.target = Vec3::from_array(target);
            m.scene.camera.up = Vec3::Z;
            m.scene.camera.fov_y_deg = fov;
        }

        // Optional explicit basis lights; if omitted, `render_light_basis_with` builds default 3-point basis.
        m.scene.lights.clear();
        if let Some(lights_arr) = req.get("lights").and_then(JVal::as_arr) {
            let center = if b.is_valid() { b.center() } else { m.scene.camera.target };
            for (li, lj) in lights_arr.iter().enumerate() {
                let name = lj.get("id").or_else(|| lj.get("name")).and_then(JVal::as_str).unwrap_or("");
                let id = if name.is_empty() { format!("light{li}") } else { name.to_string() };
                let sz = lj.get("size").and_then(JVal::as_arr).map(|a| {
                    [
                        a.first().and_then(JVal::as_f32).unwrap_or(1.0),
                        a.get(1).and_then(JVal::as_f32).unwrap_or(1.0),
                    ]
                }).unwrap_or([1.0, 1.0]);
                let power = lj.get("power").and_then(JVal::as_f32).unwrap_or(50.0);
                let color = if let Some(c) = lj.get("color").and_then(JVal::as_vec3) {
                    Vec3::from_array(c)
                } else if let Some(temp) = lj.get("temp").and_then(JVal::as_f32) {
                    kelvin_to_rgb(temp)
                } else {
                    Vec3::ONE
                };
                let pos = if let Some(p) = lj.get("pos").and_then(JVal::as_vec3) {
                    Vec3::from_array(p)
                } else {
                    let az = lj.get("az").and_then(JVal::as_f32).unwrap_or(38.0) * (PI / 180.0);
                    let el = lj.get("el").and_then(JVal::as_f32).unwrap_or(42.0) * (PI / 180.0);
                    let dist = lj.get("dist").and_then(JVal::as_f32).unwrap_or((b.extent().len() * 2.6).max(3.5));
                    center + Vec3::new(az.sin() * el.cos(), -az.cos() * el.cos(), el.sin()) * dist
                };
                m.scene.lights.push(Light::area_rect(id, pos, center, sz[0], sz[1], color, power));
            }
        }

        let subject_oids = m.subject_oids.clone();
        let base_scene = m.scene.clone();
        #[cfg(feature = "gpu")]
        let use_gpu = matches!(self.renderer, FrameRenderer::Gpu { .. });
        #[cfg(not(feature = "gpu"))]
        let use_gpu = false;

        let basis = if use_gpu {
            #[cfg(feature = "gpu")]
            {
                let FrameRenderer::Gpu { context, preference } = &self.renderer else { unreachable!() };
                context.warm_pipelines(&basis_cfg);
                if pose_changed {
                    if let Some(gpu) = m.gpu_fast.as_mut() {
                        #[cfg(target_os = "macos")]
                        gpu.update_transforms(context, &base_scene)?;
                    }
                }
                let gpu_res = render_light_basis_with(
                    &base_scene,
                    &basis_cfg,
                    Some(&subject_oids),
                    |pass_scene, pass_env, pass_cfg, mats_dirty| {
                        if m.gpu_fast.is_none() || mats_dirty {
                            m.gpu_fast = Some(jolteon_gpu::GpuUploadedScene::upload_scene_dynamic(
                                context,
                                pass_scene,
                                pass_env,
                                pass_cfg.include_collision_hulls,
                                pass_cfg.lod_level,
                            )?);
                            m.gpu_fast_env = None;
                        } else if let Some(gpu) = m.gpu_fast.as_mut() {
                            gpu.update_env(context, pass_scene, pass_env)?;
                            gpu.update_lights(context, pass_scene)?;
                            m.gpu_fast_env = None;
                        }
                        jolteon_gpu::render_uploaded_scene_gpu(
                            context,
                            m.gpu_fast.as_ref().unwrap(),
                            pass_scene,
                            pass_cfg,
                        )
                    },
                );
                match gpu_res {
                    Ok(res) => res,
                    Err(e) if *preference == BackendPref::Auto => {
                        eprintln!("WARN [batch-worker]: GPU render_basis failed ({e}); using CPU");
                        let bvh = SceneBvh::build(&base_scene, basis_cfg.include_collision_hulls, basis_cfg.lod_level);
                        render_light_basis_with(&base_scene, &basis_cfg, Some(&subject_oids), |ps, pe, pc, _| {
                            let mut hist = realtime::TemporalHistory::new();
                            Ok(render_scene_with_cache(ps, &bvh, pe, pc, &mut hist))
                        })?
                    }
                    Err(e) => return Err(e),
                }
            }
            #[cfg(not(feature = "gpu"))]
            {
                unreachable!()
            }
        } else {
            let bvh = SceneBvh::build(&base_scene, basis_cfg.include_collision_hulls, basis_cfg.lod_level);
            render_light_basis_with(&base_scene, &basis_cfg, Some(&subject_oids), |ps, pe, pc, _| {
                let mut hist = realtime::TemporalHistory::new();
                Ok(render_scene_with_cache(ps, &bvh, pe, pc, &mut hist))
            })?
        };

        let manifest_path = write_light_basis_outputs(Path::new(out_dir), &basis, &base_scene)?;
        let render_ms = t0.elapsed().as_secs_f64() * 1000.0;
        let strict = req.get("strict").and_then(JVal::as_bool).unwrap_or(true);
        if strict && !basis.valid {
            let err = basis
                .validation_error
                .as_deref()
                .unwrap_or("basis linearity check failed");
            return Ok(format!(
                "{{\"ok\":false,\"valid\":false,\"error\":\"{}\",\"manifest\":\"{}\",\"passes\":{},\"linear_scale\":{:.6},\"linearity_check_max_err\":{:.8},\"linearity_check_rmse\":{:.8},\"png16_roundtrip_max_err\":{:.8},\"render_ms\":{render_ms:.3}}}",
                json_escape(err),
                json_escape(&manifest_path.to_string_lossy()),
                basis.passes.len(),
                basis.linear_scale,
                basis.linearity_check_max_err,
                basis.linearity_check_rmse,
                basis.png16_roundtrip_max_err,
            ));
        }
        Ok(format!(
            "{{\"ok\":true,\"valid\":{},\"manifest\":\"{}\",\"passes\":{},\"linear_scale\":{:.6},\"linearity_check_max_err\":{:.8},\"linearity_check_rmse\":{:.8},\"png16_roundtrip_max_err\":{:.8},\"render_ms\":{render_ms:.3}}}",
            basis.valid,
            json_escape(&manifest_path.to_string_lossy()),
            basis.passes.len(),
            basis.linear_scale,
            basis.linearity_check_max_err,
            basis.linearity_check_rmse,
            basis.png16_roundtrip_max_err,
        ))
    }

    fn cmd_render_mounted(
        &mut self, req: &JVal, previous: Option<cinematic::Shutter>,
    ) -> Result<String, String> {
        let t0 = Instant::now();
        let out_path = req
            .get("out")
            .and_then(JVal::as_str)
            .filter(|s| !s.trim().is_empty())
            .ok_or("render: missing 'out' path")?;
        let mask_out = req.get("mask_out").and_then(JVal::as_str);
        let depth_out = req.get("depth_out").and_then(JVal::as_str);
        let frame_idx = req.get("frame").and_then(JVal::as_usize);

        let size_arr = req
            .get("size")
            .and_then(JVal::as_arr)
            .filter(|a| a.len() >= 2)
            .ok_or("render: missing 'size'")?;
        let width = size_arr[0].as_usize().ok_or("render: invalid width")? as u32;
        let height = size_arr[1].as_usize().ok_or("render: invalid height")? as u32;
        if width == 0 || height == 0 || width > 4096 || height > 4096 {
            return Err(format!("render: invalid size [{width}, {height}] (expected 1..=4096)"));
        }

        let eye_raw = parse_vec3_strict(
            req.get("eye").ok_or("render: missing 'eye'")?,
            "render.eye",
        )?;
        let target_raw = parse_vec3_strict(
            req.get("target").ok_or("render: missing 'target'")?,
            "render.target",
        )?;
        let up_raw = match req.get("up_vec").or_else(|| req.get("camera_up")) {
            Some(v) if !matches!(v, JVal::Null) => Some(parse_vec3_strict(v, "render.up_vec")?),
            _ => None,
        };
        let focus_depth_out = req.get("focus_depth_out")
            .map(|v| v.as_str().filter(|p| !p.is_empty()).ok_or("render: invalid focus_depth_out"))
            .transpose()?;
        if focus_depth_out.is_some_and(|p| p == out_path || Some(p) == depth_out || Some(p) == mask_out) {
            return Err("render: focus_depth_out must be a distinct path".into());
        }

        let strict = req.get("strict").and_then(JVal::as_bool).unwrap_or(true);
        let mut cfg = RenderConfig::default();
        cfg.width = width;
        cfg.height = height;
        cfg.engine = match req.get("engine").and_then(JVal::as_str).unwrap_or("realtime") {
            "pt" | "path" => RenderEngineKind::Path,
            "fast" | "eevee" => RenderEngineKind::Fast,
            "realtime" | "rt" => RenderEngineKind::Realtime,
            other => {
                return Err(format!(
                    "render: unknown engine '{other}' (expected realtime, fast, or path)"
                ));
            }
        };
        if let Some(taa) = req.get("taa").and_then(JVal::as_usize) {
            cfg.taa_frames = (taa as u32).clamp(1, 32);
        }
        if let Some(ss) = req.get("shadow_samples").and_then(JVal::as_usize) {
            cfg.shadow_samples = (ss as u32).clamp(1, 16);
        }
        if let Some(spp) = req.get("spp").and_then(JVal::as_usize) {
            cfg.spp = (spp as u32).clamp(1, 4096);
        }
        if let Some(bounces) = req.get("bounces").and_then(JVal::as_usize) {
            cfg.max_bounces = (bounces as u32).clamp(1, 16);
        }
        if let Some(seed) = req.get("seed").and_then(JVal::as_usize) {
            cfg.seed = seed as u32;
        }
        if let Some(adaptive) = req.get("adaptive") {
            cfg.adaptive_threshold = adaptive.as_f32().filter(|a| (0.0..=1.0).contains(a))
                .ok_or("render: adaptive must be in [0, 1]")?;
        }
        if let Some(csm) = req.get("csm").and_then(JVal::as_usize) {
            cfg.csm_cascades = (csm as u32).clamp(1, 4);
        }
        if let Some(sc) = req.get("rt_scale").and_then(JVal::as_f32) {
            cfg.rt_render_scale = sc.clamp(0.5, 1.0);
        }
        if let Some(sh) = req.get("sharpen").and_then(JVal::as_f32) {
            cfg.rt_sharpen = sh.clamp(0.0, 1.0);
        }
        if let Some(fxaa) = req.get("fxaa").and_then(JVal::as_bool) {
            cfg.fxaa_enabled = fxaa;
        }
        cfg.exposure_ev = req
            .get("cam_ev")
            .or_else(|| req.get("exposure_ev"))
            .and_then(JVal::as_f32)
            .unwrap_or(0.0);
        cfg.auto_exposure = req.get("auto_ev").and_then(JVal::as_bool).unwrap_or(false);
        cfg.bloom_strength = req.get("bloom").and_then(JVal::as_f32).unwrap_or(0.0);
        cfg.ssilvb_enabled = req.get("ssilvb").and_then(JVal::as_bool).unwrap_or(true);
        cfg.ssr_enabled = req.get("ssr").and_then(JVal::as_bool).unwrap_or(false);
        cfg.transparent_bg = req.get("transparent").and_then(JVal::as_bool).unwrap_or(false);
        cfg.allow_crop = req.get("allow_crop").and_then(JVal::as_bool).unwrap_or(false);
        cfg.dark_field = req.get("dark_field").and_then(JVal::as_bool).unwrap_or(false);
        cfg.low_noise_preview = req
            .get("low_noise")
            .or_else(|| req.get("preview_denoise"))
            .and_then(JVal::as_bool)
            .unwrap_or(false);
        cfg.all_light_shadows = req
            .get("all_light_shadows")
            .and_then(JVal::as_bool)
            .unwrap_or(false);
        if let Some(value) = req.get("paired_shadows") {
            cfg.paired_shadows = value.as_bool().ok_or("render: paired_shadows must be a boolean")?;
            if cfg.paired_shadows && (matches!(self.renderer, FrameRenderer::Cpu)
                || !cfg!(target_os = "macos") || cfg.engine != RenderEngineKind::Realtime
                || !cfg.low_noise_preview || cfg.all_light_shadows || cfg.taa_frames < 2
                || cfg.rt_render_scale != 1.0)
            {
                return Err("render: paired_shadows needs Metal realtime, full resolution, taa >= 2, low_noise and no all_light_shadows".into());
            }
        }
        if let Some(value) = req.get("near_shadow_samples") {
            match value {
                JVal::Num(n) if cfg.paired_shadows && (1.0..=16.0).contains(n) && n.fract() == 0.0 => {
                    cfg.near_shadow_samples = *n as u32;
                }
                _ => return Err("render: near_shadow_samples requires paired_shadows and an integer from 1 to 16".into()),
            }
        }
        cfg.strict = strict;
        cfg.tonemap = req
            .get("tone")
            .and_then(JVal::as_str)
            .and_then(ToneMapper::from_str_opt)
            .unwrap_or(ToneMapper::Agx);
        if let Some(den) = req.get("denoise").and_then(JVal::as_str) {
            cfg.denoise = match den {
                "off" | "none" => DenoiseMode::Off,
                "fast" | "3x3" => DenoiseMode::Fast3x3,
                "oidn" | "hq" => DenoiseMode::Oidn,
                _ => DenoiseMode::Atrous5x5,
            };
        }

        // Parse optional sun, fog, light_weights, and env override before borrowing self.model.
        let up_is_yup = self
            .model
            .as_ref()
            .and_then(|m| m.mounted.as_ref())
            .ok_or("render: no mounted scene")?
            .up_is_yup;

        let convert = |v| {
            let p = Vec3::from_array(v);
            if up_is_yup { Mat4::yup_to_zup().transform_vector(p) } else { p }
        };
        let camera = cinematic::camera(req, convert(eye_raw), convert(target_raw), up_raw.map(convert))?;
        let exposure = cinematic::Shutter::start(previous, req, &cfg, out_path)?;

        let sun_spec = match req.get("sun") {
            Some(v) if !matches!(v, JVal::Null) => Some(parse_sun_spec(v, up_is_yup)?),
            _ => None,
        };
        let vol_spec = match req.get("fog").or_else(|| req.get("volume")) {
            Some(v) if !matches!(v, JVal::Null) => parse_fog_spec(v)?,
            _ => WorldVolume::default(),
        };
        let vol_key = VolumeKey::from_volume(&vol_spec);

        let (env_settings, env_cache_key) = match req.get("env") {
            Some(v) if !matches!(v, JVal::Null) => parse_env_spec(v, 0.0, 0.0)?,
            _ => {
                let ms = self.model.as_ref().unwrap().mounted.as_ref().unwrap();
                let mut ec = ms.default_env.clone();
                if let Some(ev) = req.get("env_ev").and_then(JVal::as_f32) {
                    ec.exposure_ev = ev;
                }
                if let Some(bg_ev) = req.get("bg_ev").and_then(JVal::as_f32) {
                    ec.bg_exposure_ev = bg_ev;
                }
                if let Some(rot) = req.get("env_rot").and_then(JVal::as_f32) {
                    ec.rotation_deg = rot;
                }
                if let Some(blur) = req.get("bg_blur").and_then(JVal::as_f32) {
                    ec.bg_blur = blur.clamp(0.0, 1.0);
                }
                (ec, ms.default_env_cache_key.clone())
            }
        };
        let (env_key, baked_env) = self.get_or_build_env(&env_settings, &env_cache_key);

        // Parse and strictly validate actors & pivots against mounted scene registry.
        let mut parsed_overrides: BTreeMap<String, ActorOverride> = BTreeMap::new();
        let mut actor_state_key: ActorStateKey = BTreeMap::new();
        {
            let ms = self.model.as_ref().unwrap().mounted.as_ref().unwrap();
            if let Some(actors_val) = req.get("actors") {
                match actors_val {
                    JVal::Obj(map) => {
                        for (aid, aval) in map {
                            let Some(&li) = ms.actor_layer.get(aid) else {
                                let avail: Vec<&str> =
                                    ms.actor_layer.keys().map(String::as_str).collect();
                                return Err(format!(
                                    "render: unknown actor '{aid}' (mounted actors: [{}])",
                                    avail.join(", ")
                                ));
                            };
                            let JVal::Obj(_) = aval else {
                                return Err(format!(
                                    "render: actors['{aid}'] must be a JSON object"
                                ));
                            };
                            let t = match aval.get("translation") {
                                Some(v) if !matches!(v, JVal::Null) => {
                                    Some(parse_vec3_strict(v, &format!("actors.{aid}.translation"))?)
                                }
                                _ => None,
                            };
                            let r = match aval.get("rotation") {
                                Some(v) if !matches!(v, JVal::Null) => {
                                    Some(parse_quat_strict(v, &format!("actors.{aid}.rotation"))?)
                                }
                                _ => None,
                            };
                            let s = match aval.get("scale") {
                                Some(v) if !matches!(v, JVal::Null) => {
                                    Some(parse_scale_strict(v, &format!("actors.{aid}.scale"))?)
                                }
                                _ => None,
                            };
                            let mut pivots = BTreeMap::new();
                            let mut pivot_keys = BTreeMap::new();
                            if let Some(pval) = aval.get("pivots") {
                                match pval {
                                    JVal::Obj(pmap) => {
                                        for (pname, pv) in pmap {
                                            if !ms.layers[li].rig.has_actor_pivot(aid, pname) {
                                                let avail = ms.layers[li].rig.actor_pivot_names(aid);
                                                return Err(format!(
                                                    "render: unknown pivot '{pname}' on actor '{aid}' (available: [{}])",
                                                    avail.join(", ")
                                                ));
                                            }
                                            let JVal::Obj(_) = pv else {
                                                return Err(format!(
                                                    "render: actors.{aid}.pivots['{pname}'] must be a JSON object"
                                                ));
                                            };
                                            let pt = match pv.get("translation") {
                                                Some(v) if !matches!(v, JVal::Null) => Some(
                                                    parse_vec3_strict(
                                                        v,
                                                        &format!("actors.{aid}.pivots.{pname}.translation"),
                                                    )?,
                                                ),
                                                _ => None,
                                            };
                                            let pr = match pv.get("rotation") {
                                                Some(v) if !matches!(v, JVal::Null) => Some(
                                                    parse_quat_strict(
                                                        v,
                                                        &format!("actors.{aid}.pivots.{pname}.rotation"),
                                                    )?,
                                                ),
                                                _ => None,
                                            };
                                            let ps = match pv.get("scale") {
                                                Some(v) if !matches!(v, JVal::Null) => Some(
                                                    parse_scale_strict(
                                                        v,
                                                        &format!("actors.{aid}.pivots.{pname}.scale"),
                                                    )?,
                                                ),
                                                _ => None,
                                            };
                                            pivot_keys.insert(
                                                pname.clone(),
                                                PivotKey {
                                                    t: pt.map(|a| [a[0].to_bits(), a[1].to_bits(), a[2].to_bits()]),
                                                    r: pr.map(|a| [a[0].to_bits(), a[1].to_bits(), a[2].to_bits(), a[3].to_bits()]),
                                                    s: ps.map(|a| [a[0].to_bits(), a[1].to_bits(), a[2].to_bits()]),
                                                },
                                            );
                                            pivots.insert(
                                                pname.clone(),
                                                PivotOverride {
                                                    translation: pt,
                                                    rotation: pr,
                                                    scale: ps,
                                                },
                                            );
                                        }
                                    }
                                    JVal::Null => {}
                                    _ => {
                                        return Err(format!(
                                            "render: actors['{aid}'].pivots must be an object"
                                        ));
                                    }
                                }
                            }
                            actor_state_key.insert(
                                aid.clone(),
                                ActorKey {
                                    t: t.map(|a| [a[0].to_bits(), a[1].to_bits(), a[2].to_bits()]),
                                    r: r.map(|a| [a[0].to_bits(), a[1].to_bits(), a[2].to_bits(), a[3].to_bits()]),
                                    s: s.map(|a| [a[0].to_bits(), a[1].to_bits(), a[2].to_bits()]),
                                    pivots: pivot_keys,
                                },
                            );
                            parsed_overrides.insert(
                                aid.clone(),
                                ActorOverride {
                                    translation: t,
                                    rotation: r,
                                    scale: s,
                                    pivots,
                                },
                            );
                        }
                    }
                    JVal::Null => {}
                    _ => return Err("render: 'actors' must be a JSON object".into()),
                }
            }
        }

        // Parse and strictly validate optional light_weights.
        let mut light_weights: BTreeMap<String, f32> = BTreeMap::new();
        let mut light_weight_bits: BTreeMap<String, u32> = BTreeMap::new();
        {
            let ms = self.model.as_ref().unwrap().mounted.as_ref().unwrap();
            if let Some(lw_val) = req.get("light_weights") {
                match lw_val {
                    JVal::Obj(map) => {
                        let sun_id = sun_spec.as_ref().map(|(l, _)| l.name.as_str());
                        for (lid, wv) in map {
                            let w = wv
                                .as_f32()
                                .filter(|v| v.is_finite() && *v >= 0.0)
                                .ok_or_else(|| {
                                    format!("render: light_weights['{lid}'] must be a non-negative finite number")
                                })?;
                            let known = sun_id == Some(lid.as_str())
                                || ms.lights.iter().any(|ml| ml.id == *lid || ml.name == *lid);
                            if !known {
                                return Err(format!("render: unknown light '{lid}' in light_weights"));
                            }
                            light_weights.insert(lid.clone(), w);
                            light_weight_bits.insert(lid.clone(), w.to_bits());
                        }
                    }
                    JVal::Null => {}
                    _ => return Err("render: 'light_weights' must be a JSON object".into()),
                }
            }
        }

        // Optional mask_actors selection for mask_out.
        let mask_oids: HashSet<u32> = {
            let m = self.model.as_ref().unwrap();
            let ms = m.mounted.as_ref().unwrap();
            match req.get("mask_actors") {
                Some(JVal::Arr(arr)) => {
                    let mut set = HashSet::new();
                    for av in arr {
                        let aid = av
                            .as_str()
                            .ok_or("render: mask_actors entries must be actor id strings")?;
                        let oids = ms
                            .actor_oids
                            .get(aid)
                            .ok_or_else(|| format!("render: unknown actor '{aid}' in mask_actors"))?;
                        set.extend(oids.iter().copied());
                    }
                    set
                }
                Some(JVal::Null) | None => m.subject_oids.clone(),
                _ => return Err("render: 'mask_actors' must be an array of actor ids".into()),
            }
        };

        let m = self.model.as_mut().unwrap();
        let ms = m.mounted.as_mut().unwrap();

        // 1. Surgical actor & pivot transform update (only touch layers whose actors changed).
        let actors_changed = actor_state_key != ms.current_actor_state;
        if actors_changed {
            for (li, layer) in ms.layers.iter_mut().enumerate() {
                let mut layer_key: ActorStateKey = BTreeMap::new();
                let mut layer_ov: BTreeMap<String, ActorOverride> = BTreeMap::new();
                for (aid, &ali) in &ms.actor_layer {
                    if ali == li {
                        if let Some(ak) = actor_state_key.get(aid) {
                            layer_key.insert(aid.clone(), ak.clone());
                        }
                        if let Some(ov) = parsed_overrides.get(aid) {
                            layer_ov.insert(aid.clone(), ov.clone());
                        }
                    }
                }
                if layer_key == layer.last_actor_state {
                    continue;
                }
                let (actor_worlds, node_worlds) =
                    layer.rig.apply_actor_overrides(&mut m.scene, ms.up_is_yup, &layer_ov)?;
                for (aid, wm) in actor_worlds {
                    ms.actor_cur_world.insert(aid, wm);
                }
                layer.cur_node_worlds = node_worlds;
                layer.last_actor_state = layer_key;
            }
            ms.current_actor_state = actor_state_key;
        }

        // 2. Compute per-light rigid delta transforms from neutral rest pose and check dirty key.
        let mut light_deltas: Vec<Mat4> = Vec::with_capacity(ms.lights.len());
        let mut light_xform_bits: Vec<[[u32; 4]; 4]> = Vec::with_capacity(ms.lights.len());
        for ml in &ms.lights {
            let delta = if let Some(ref aid) = ml.mount_actor {
                if let (Some(&cur), Some(&rest)) =
                    (ms.actor_cur_world.get(aid), ms.actor_rest_world.get(aid))
                {
                    if cur == rest {
                        Mat4::IDENTITY
                    } else {
                        cur * rest.inverse()
                    }
                } else {
                    Mat4::IDENTITY
                }
            } else if let (Some(cur), Some(rest)) = (
                ms.layers
                    .get(ml.layer_idx)
                    .and_then(|l| l.cur_node_worlds.get(ml.node_idx).copied()),
                ms.layers
                    .get(ml.layer_idx)
                    .and_then(|l| l.rig.node_rest_world(ml.node_idx)),
            ) {
                if cur == rest {
                    Mat4::IDENTITY
                } else {
                    cur * rest.inverse()
                }
            } else {
                Mat4::IDENTITY
            };
            light_xform_bits.push(mat4_to_bits(delta));
            light_deltas.push(delta);
        }

        let new_light_state = LightStateKey {
            mounted_xforms: light_xform_bits,
            sun: sun_spec.as_ref().map(|(_, sk)| sk.clone()),
            weights: light_weight_bits,
        };
        let lights_changed = ms.current_light_state.as_ref() != Some(&new_light_state);
        if lights_changed {
            m.scene.lights.clear();
            for (ml, delta) in ms.lights.iter().zip(light_deltas.into_iter()) {
                let mut l = if delta == Mat4::IDENTITY {
                    ml.rest_light.clone()
                } else {
                    transform_light(&ml.rest_light, delta)
                };
                if let Some(&w) = light_weights
                    .get(&ml.id)
                    .or_else(|| light_weights.get(&ml.name))
                {
                    l.power *= w;
                }
                m.scene.lights.push(l);
            }
            if let Some((mut sun_light, _)) = sun_spec {
                if let Some(&w) = light_weights.get(&sun_light.name) {
                    sun_light.power *= w;
                }
                m.scene.lights.push(sun_light);
            }
            ms.current_light_state = Some(new_light_state);
        }

        // 3. Camera, env, and fog state on Scene.
        m.scene.camera = camera;
        m.scene.env = env_settings;
        m.scene.volume = vol_spec;

        // 4. Surgical GPU updates: ZERO uploads on camera-only changes!
        let mut tlas_updated = false;
        let mut lights_updated = false;
        let mut env_updated = false;
        let mut env_header_updated = false;
        #[cfg(feature = "gpu")]
        let mut geometry_uploaded = false;
        #[cfg(not(feature = "gpu"))]
        let geometry_uploaded = false;

        #[cfg(feature = "gpu")]
        if let FrameRenderer::Gpu { context, preference } = &self.renderer {
            // Dynamic mount supports rigid per-instance TLAS updates on
            // Metal. Other GPU backends must rebuild instead of silently
            // rendering stale transforms. Mounted actors are rigid overrides.
            if actors_changed && !cfg!(target_os = "macos") {
                m.gpu_fast = None;
                m.gpu_fast_env = None;
            }
            if m.gpu_fast.is_none() {
                match jolteon_gpu::GpuUploadedScene::upload_scene_dynamic(
                    context,
                    &m.scene,
                    &baked_env,
                    cfg.include_collision_hulls,
                    cfg.lod_level,
                ) {
                    Ok(u) => {
                        m.gpu_fast = Some(u);
                        m.gpu_fast_env = Some(env_key.clone());
                        ms.gpu_vol = Some(vol_key.clone());
                        geometry_uploaded = true;
                        tlas_updated = true;
                        lights_updated = true;
                        env_updated = true;
                    }
                    Err(e) if *preference == BackendPref::Auto && !cfg.paired_shadows => {
                        eprintln!("WARN [batch-worker]: GPU upload failed ({e}); using CPU");
                    }
                    Err(e) => return Err(e),
                }
            } else {
                let gpu = m.gpu_fast.as_mut().unwrap();
                if actors_changed {
                    #[cfg(target_os = "macos")]
                    gpu.update_transforms(context, &m.scene)?;
                    tlas_updated = true;
                }
                if lights_changed {
                    gpu.update_lights(context, &m.scene)?;
                    lights_updated = true;
                }
                if m.gpu_fast_env.as_ref() != Some(&env_key) {
                    // Lighting EV is baked into the pixels. Rotation, visible
                    // background EV/blur, SH and fog are header-only changes.
                    if m.gpu_fast_env.as_ref().is_some_and(|k| {
                        k.preset == env_key.preset && k.ev_bits == env_key.ev_bits
                    }) {
                        gpu.update_env_header(context, &m.scene, &baked_env)?;
                        env_header_updated = true;
                    } else {
                        gpu.update_env(context, &m.scene, &baked_env)?;
                        env_updated = true;
                    }
                    m.gpu_fast_env = Some(env_key.clone());
                    ms.gpu_vol = Some(vol_key.clone());
                } else if ms.gpu_vol.as_ref() != Some(&vol_key) {
                    gpu.update_env_header(context, &m.scene, &baked_env)?;
                    ms.gpu_vol = Some(vol_key.clone());
                    env_header_updated = true;
                }
            }
        }
        #[cfg(not(feature = "gpu"))]
        {
            let _ = (&env_key, &baked_env);
            tlas_updated = actors_changed;
            lights_updated = lights_changed;
            if ms.gpu_vol.as_ref() != Some(&vol_key) {
                ms.gpu_vol = Some(vol_key.clone());
                env_header_updated = true;
            }
        }

        let active_lights = m.scene.lights.len();
        #[cfg(feature = "gpu")]
        let actual_backend = if m.gpu_fast.is_some() { jolteon_gpu::BACKEND_NAME } else { "cpu" };
        #[cfg(not(feature = "gpu"))]
        let actual_backend = "cpu";
        let gpu_resident = actual_backend != "cpu";
        let (engine, spp) = match cfg.engine {
            RenderEngineKind::Path => ("pt", cfg.spp),
            RenderEngineKind::Realtime => ("realtime", cfg.taa_frames),
            RenderEngineKind::Fast => ("fast", if gpu_resident { cfg.taa_frames.max(4) } else { 1 }),
        };
        let mut out_img: RenderOutput = match &self.renderer {
            FrameRenderer::Cpu => render_scene(&m.scene, &cfg),
            #[cfg(feature = "gpu")]
            FrameRenderer::Gpu { context, .. } => {
                if let Some(gpu) = m.gpu_fast.as_ref() {
                    jolteon_gpu::render_uploaded_scene_gpu_pooled(
                        context,
                        gpu,
                        &m.scene,
                        &cfg,
                        &mut self.gpu_scratch,
                    )?
                } else {
                    render_scene(&m.scene, &cfg)
                }
            }
        };

        let frame_part = frame_idx.map(|f| format!(r#""frame":{f},"#)).unwrap_or_default();
        let shutter_part = exposure.as_ref().map(cinematic::Shutter::info).unwrap_or_default();
        let lens_active = cfg.engine == RenderEngineKind::Path && camera.aperture_radius() > 0.;
        let frame_part = format!(
            r#"{frame_part}{shutter_part}"engine":"{engine}","actual_backend":"{actual_backend}","spp":{spp},"gpu_resident":{gpu_resident},"geometry_uploaded":{geometry_uploaded},"lens_active":{lens_active},"focus":{},"fstop":{},"#,
            camera.focus_distance, camera.f_stop
        );
        if let Some(mut shutter) = exposure {
            if strict && !out_img.audit.strict_pass {
                return Err(format!("strict shutter sample check failed: {}", out_img.summary));
            }
            match shutter.integrate(&mut out_img.buffers, &cfg, out_img.audit.strict_pass)? {
                None => {
                    let render_ms = t0.elapsed().as_secs_f64() * 1000.0;
                    let strict_pass = shutter.first_failure.is_none();
                    self.exposure = Some(shutter);
                    #[cfg(feature = "gpu")]
                    self.gpu_scratch.recycle_buffers(out_img.buffers);
                    return Ok(format!(
                        r#"{{"ok":true,"accumulating":true,{frame_part}"strict_pass":{strict_pass},"render_ms":{render_ms:.3},"tlas_updated":{tlas_updated},"lights_updated":{lights_updated},"env_updated":{env_updated},"env_header_updated":{env_header_updated},"lights":{active_lights}}}"#
                    ));
                }
                Some(image) => {
                    out_img.rgba8 = image;
                    out_img.audit = jolteon_cpu::oracle::audit_render_no_bvh(
                        &m.scene, &out_img.buffers, &out_img.rgba8, &cfg, t0.elapsed().as_secs_f64() * 1000.0,
                    );
                    if let Some(i) = shutter.first_failure {
                        out_img.audit.strict_pass = false;
                        out_img.audit.failures.push(format!("shutter sample {i} failed audit"));
                    }
                    out_img.summary = out_img.audit.format_summary(&m.scene, &cfg)
                        .replacen(" cpu:", &format!(" {actual_backend}(shutter):"), 1);
                }
            }
        }
        if let Some(p) = focus_depth_out {
            cinematic::write_focus_depth(p, &out_img.buffers, &cfg, &m.scene.camera, gpu_resident)?;
        }
        let w = cfg.width;
        let h = cfg.height;
        let rgba_slice = &out_img.rgba8;
        let obj_ids = &out_img.buffers.obj_id;
        let depths = &out_img.buffers.depth;
        let bw = out_img.buffers.width;
        let bh = out_img.buffers.height;

        let (color_res, mask_res, depth_res): (Result<String, String>, Result<(), String>, Result<(), String>) =
            std::thread::scope(|s| {
                let color_job = s.spawn(move || -> Result<String, String> {
                    let png = encode_png_rgba(w, h, rgba_slice);
                    let png_sha = hex_lower(&sha256_bytes(&png));
                    if let Some(parent) = Path::new(out_path).parent() {
                        if !parent.as_os_str().is_empty() {
                            fs::create_dir_all(parent)
                                .map_err(|e| format!("create dir '{}': {e}", parent.display()))?;
                        }
                    }
                    fs::write(out_path, &png).map_err(|e| format!("write '{out_path}': {e}"))?;
                    Ok(png_sha)
                });

                let mask_job = mask_out.map(|mp| {
                    let mask_oids_ref = &mask_oids;
                    s.spawn(move || -> Result<(), String> {
                        if let Some(parent) = Path::new(mp).parent() {
                            if !parent.as_os_str().is_empty() {
                                fs::create_dir_all(parent)
                                    .map_err(|e| format!("create dir '{}': {e}", parent.display()))?;
                            }
                        }
                        let max_oid = mask_oids_ref.iter().copied().max().unwrap_or(0) as usize;
                        let dense_lut: Option<Vec<u8>> = (max_oid <= 65_536).then(|| {
                            let mut lut = vec![0u8; max_oid + 1];
                            for &id in mask_oids_ref {
                                lut[id as usize] = 255;
                            }
                            lut
                        });
                        let mut mask = vec![0u8; (w * h) as usize];
                        if bw == w && bh == h {
                            if let Some(ref lut) = dense_lut {
                                let lim = lut.len();
                                for (dst, &oid) in mask.iter_mut().zip(obj_ids.iter()) {
                                    let i = oid as usize;
                                    if i != 0 && i < lim {
                                        *dst = lut[i];
                                    }
                                }
                            } else {
                                for (dst, &oid) in mask.iter_mut().zip(obj_ids.iter()) {
                                    if oid != 0 && mask_oids_ref.contains(&oid) {
                                        *dst = 255;
                                    }
                                }
                            }
                        } else {
                            for y in 0..h {
                                let sy = ((y as u64 * bh as u64) / h.max(1) as u64)
                                    .min(bh.saturating_sub(1) as u64) as usize;
                                for x in 0..w {
                                    let sx = ((x as u64 * bw as u64) / w.max(1) as u64)
                                        .min(bw.saturating_sub(1) as u64) as usize;
                                    let oid = obj_ids[sy * bw as usize + sx];
                                    let hit = if let Some(ref lut) = dense_lut {
                                        let i = oid as usize;
                                        i != 0 && i < lut.len() && lut[i] != 0
                                    } else {
                                        oid != 0 && mask_oids_ref.contains(&oid)
                                    };
                                    if hit {
                                        mask[(y * w + x) as usize] = 255;
                                    }
                                }
                            }
                        }
                        let mask_png = encode_png_gray8(w, h, &mask);
                        fs::write(mp, &mask_png).map_err(|e| format!("write mask '{mp}': {e}"))
                    })
                });

                let depth_job = depth_out.map(|dp| {
                    s.spawn(move || -> Result<(), String> {
                        if let Some(parent) = Path::new(dp).parent() {
                            if !parent.as_os_str().is_empty() {
                                fs::create_dir_all(parent)
                                    .map_err(|e| format!("create dir '{}': {e}", parent.display()))?;
                            }
                        }
                        let mut depth16 = vec![0u16; (w * h) as usize];
                        let encode_cm = |d: f32| -> u16 {
                            if !d.is_finite() || d <= 0.0 {
                                0
                            } else {
                                (d * 100.0).round().clamp(1.0, 65535.0) as u16
                            }
                        };
                        if bw == w && bh == h {
                            for (dst, &d) in depth16.iter_mut().zip(depths.iter()) {
                                *dst = encode_cm(d);
                            }
                        } else {
                            for y in 0..h {
                                let sy = ((y as u64 * bh as u64) / h.max(1) as u64)
                                    .min(bh.saturating_sub(1) as u64) as usize;
                                for x in 0..w {
                                    let sx = ((x as u64 * bw as u64) / w.max(1) as u64)
                                        .min(bw.saturating_sub(1) as u64) as usize;
                                    depth16[(y * w + x) as usize] = encode_cm(depths[sy * bw as usize + sx]);
                                }
                            }
                        }
                        let depth_png = encode_png_gray16(w, h, &depth16);
                        fs::write(dp, &depth_png).map_err(|e| format!("write depth '{dp}': {e}"))
                    })
                });

                let cr = color_job.join().unwrap_or_else(|_| Err("color PNG worker panicked".into()));
                let mr = match mask_job {
                    Some(j) => j.join().unwrap_or_else(|_| Err("mask PNG worker panicked".into())),
                    None => Ok(()),
                };
                let dr = match depth_job {
                    Some(j) => j.join().unwrap_or_else(|_| Err("depth PNG worker panicked".into())),
                    None => Ok(()),
                };
                (cr, mr, dr)
            });

        let png_sha = color_res?;
        mask_res?;
        depth_res?;

        let strict_pass = out_img.audit.strict_pass;
        let summary = out_img.summary;
        #[cfg(feature = "gpu")]
        self.gpu_scratch.recycle_buffers(out_img.buffers);
        let render_ms = t0.elapsed().as_secs_f64() * 1000.0;
        if strict && !strict_pass {
            return Ok(format!(
                "{{\"ok\":false,\"strict_pass\":false,\"error\":\"strict render check failed\",{frame_part}\"render_ms\":{render_ms:.3},\"tlas_updated\":{tlas_updated},\"lights_updated\":{lights_updated},\"env_updated\":{env_updated},\"env_header_updated\":{env_header_updated},\"lights\":{active_lights},\"png_sha256\":\"{png_sha}\",\"summary\":\"{}\"}}",
                json_escape(&summary)
            ));
        }

        Ok(format!(
            "{{\"ok\":true,\"strict_pass\":{strict_pass},{frame_part}\"render_ms\":{render_ms:.3},\"tlas_updated\":{tlas_updated},\"lights_updated\":{lights_updated},\"env_updated\":{env_updated},\"env_header_updated\":{env_header_updated},\"lights\":{active_lights},\"png_sha256\":\"{png_sha}\",\"summary\":\"{}\"}}",
            json_escape(&summary)
        ))
    }
}

fn mat4_to_bits(m: Mat4) -> [[u32; 4]; 4] {
    let mut out = [[0u32; 4]; 4];
    for c in 0..4 {
        for r in 0..4 {
            out[c][r] = m.cols[c][r].to_bits();
        }
    }
    out
}

fn parse_vec3_strict(v: &JVal, ctx: &str) -> Result<[f32; 3], String> {
    let arr = v
        .as_arr()
        .filter(|a| a.len() == 3)
        .ok_or_else(|| format!("{ctx}: expected [x, y, z] array of 3 numbers"))?;
    let mut out = [0.0f32; 3];
    for i in 0..3 {
        let n = arr[i]
            .as_f32()
            .filter(|f| f.is_finite())
            .ok_or_else(|| format!("{ctx}[{i}]: expected finite number"))?;
        out[i] = n;
    }
    Ok(out)
}

fn parse_quat_strict(v: &JVal, ctx: &str) -> Result<[f32; 4], String> {
    let arr = v
        .as_arr()
        .filter(|a| a.len() == 4)
        .ok_or_else(|| format!("{ctx}: expected [x, y, z, w] XYZW quaternion"))?;
    let mut q = [0.0f32; 4];
    for i in 0..4 {
        let n = arr[i]
            .as_f32()
            .filter(|f| f.is_finite())
            .ok_or_else(|| format!("{ctx}[{i}]: expected finite number"))?;
        q[i] = n;
    }
    let len = (q[0] * q[0] + q[1] * q[1] + q[2] * q[2] + q[3] * q[3]).sqrt();
    if len <= 1e-12 {
        return Err(format!("{ctx}: zero-length quaternion"));
    }
    Ok([q[0] / len, q[1] / len, q[2] / len, q[3] / len])
}

fn parse_scale_strict(v: &JVal, ctx: &str) -> Result<[f32; 3], String> {
    if let Some(s) = v.as_f32() {
        if !s.is_finite() {
            return Err(format!("{ctx}: non-finite scalar scale"));
        }
        return Ok([s, s, s]);
    }
    parse_vec3_strict(v, ctx)
}

fn parse_env_spec(
    v: &JVal,
    default_ev: f32,
    default_bg_ev: f32,
) -> Result<(EnvConfig, String), String> {
    match v {
        JVal::Str(s) => {
            let (preset, key) = resolve_env_preset(s)?;
            let mut ec = EnvConfig::default();
            ec.preset = preset;
            ec.exposure_ev = default_ev;
            ec.bg_exposure_ev = default_bg_ev;
            Ok((ec, key))
        }
        JVal::Obj(_) => {
            let src = v
                .get("source")
                .or_else(|| v.get("path"))
                .or_else(|| v.get("preset"))
                .and_then(JVal::as_str)
                .ok_or("env: object missing 'source' string")?;
            let (preset, key) = resolve_env_preset(src)?;
            let mut ec = EnvConfig::default();
            ec.preset = preset;
            ec.exposure_ev = v.get("ev").and_then(JVal::as_f32).unwrap_or(default_ev);
            ec.bg_exposure_ev = v
                .get("bg_ev")
                .and_then(JVal::as_f32)
                .unwrap_or(default_bg_ev);
            ec.rotation_deg = v
                .get("rot")
                .or_else(|| v.get("env_rot"))
                .and_then(JVal::as_f32)
                .unwrap_or(0.0);
            ec.bg_blur = v
                .get("blur")
                .or_else(|| v.get("bg_blur"))
                .and_then(JVal::as_f32)
                .unwrap_or(0.0)
                .clamp(0.0, 1.0);
            Ok((ec, key))
        }
        _ => Err("env: expected preset/path string or {source, ev?, bg_ev?, rot?, blur?} object".into()),
    }
}

fn parse_sun_spec(v: &JVal, up_is_yup: bool) -> Result<(Light, SunKey), String> {
    let JVal::Obj(_) = v else {
        return Err("sun: expected JSON object".into());
    };
    let id = v
        .get("id")
        .or_else(|| v.get("name"))
        .and_then(JVal::as_str)
        .unwrap_or("sun")
        .to_string();
    let dir_to_sun = if let Some(dv) = v.get("dir") {
        let raw = Vec3::from_array(parse_vec3_strict(dv, "sun.dir")?);
        let conv = if up_is_yup {
            Mat4::yup_to_zup().transform_vector(raw)
        } else {
            raw
        };
        if conv.len_sq() <= 1e-12 {
            return Err("sun.dir: zero-length direction".into());
        }
        conv.normalize()
    } else {
        let az = v.get("az").and_then(JVal::as_f32).unwrap_or(35.0) * (PI / 180.0);
        let el = v.get("el").and_then(JVal::as_f32).unwrap_or(42.0) * (PI / 180.0);
        Vec3::new(az.sin() * el.cos(), -az.cos() * el.cos(), el.sin()).normalize()
    };
    let col = if let Some(cv) = v.get("color") {
        Vec3::from_array(parse_vec3_strict(cv, "sun.color")?)
    } else if let Some(temp) = v.get("temp").and_then(JVal::as_f32) {
        kelvin_to_rgb(temp)
    } else {
        Vec3::ONE
    };
    let power = v
        .get("power")
        .and_then(JVal::as_f32)
        .filter(|f| f.is_finite() && *f >= 0.0)
        .unwrap_or(4.5);
    let angle = v
        .get("angle")
        .and_then(JVal::as_f32)
        .filter(|f| f.is_finite() && *f > 0.0)
        .unwrap_or(0.53);
    let light = Light::sun(id.clone(), dir_to_sun, col, power, angle);
    let key = SunKey {
        id,
        dir_bits: [
            dir_to_sun.x.to_bits(),
            dir_to_sun.y.to_bits(),
            dir_to_sun.z.to_bits(),
        ],
        col_bits: [col.x.to_bits(), col.y.to_bits(), col.z.to_bits()],
        power_bits: power.to_bits(),
        angle_bits: angle.to_bits(),
    };
    Ok((light, key))
}

fn parse_fog_spec(v: &JVal) -> Result<WorldVolume, String> {
    let JVal::Obj(_) = v else {
        return Err("fog: expected JSON object".into());
    };
    let mut vol = WorldVolume::default();
    if let Some(d) = v.get("density").and_then(JVal::as_f32) {
        vol.density = d.max(0.0);
    }
    if let Some(cv) = v.get("color") {
        vol.color = Vec3::from_array(parse_vec3_strict(cv, "fog.color")?).clamp(0.0, 1.0);
    }
    if let Some(g) = v
        .get("aniso")
        .or_else(|| v.get("anisotropy"))
        .and_then(JVal::as_f32)
    {
        vol.anisotropy = g.clamp(-0.95, 0.95);
    }
    if let Some(h) = v
        .get("height")
        .or_else(|| v.get("height_falloff"))
        .and_then(JVal::as_f32)
    {
        vol.height_falloff = h.max(0.0);
    }
    if let Some(b) = v
        .get("base")
        .or_else(|| v.get("height_base"))
        .and_then(JVal::as_f32)
    {
        vol.height_base = b;
    }
    if let Some(dist) = v
        .get("dist")
        .or_else(|| v.get("max_dist"))
        .or_else(|| v.get("max_distance"))
        .and_then(JVal::as_f32)
    {
        vol.max_distance = dist.max(0.0);
    }
    if let Some(ev) = v.get("emission") {
        vol.emission = Vec3::from_array(parse_vec3_strict(ev, "fog.emission")?).max(Vec3::ZERO);
    }
    Ok(vol)
}

fn transform_light(rest: &Light, delta: Mat4) -> Light {
    let mut l = rest.clone();
    if !matches!(l.kind, LightKind::Sun { .. }) {
        l.pos = delta.transform_point(rest.pos);
    }
    let d = delta.transform_vector(rest.dir);
    if d.len_sq() > 1e-12 {
        l.dir = d.normalize();
    }
    let u = delta.transform_vector(rest.up);
    if u.len_sq() > 1e-12 {
        l.up = u.normalize();
    }
    l
}

fn finish_output(
    output: RenderOutput,
    subject_oids: &HashSet<u32>,
    out_path: &str,
    mask_out: Option<&str>,
    t0: Instant,
) -> Result<String, String> {
        let w = output.buffers.width;
        let h = output.buffers.height;
        let png = encode_png_rgba(w, h, &output.rgba8);
        fs::write(out_path, &png).map_err(|e| format!("write '{out_path}': {e}"))?;
        if let Some(mp) = mask_out {
            let mut mask = vec![0u8; (w * h) as usize];
            for (dst, &oid) in mask.iter_mut().zip(output.buffers.obj_id.iter()) {
                if oid != 0 && subject_oids.contains(&oid) {
                    *dst = 255;
                }
            }
            let mask_png = encode_png_gray8(w, h, &mask);
            fs::write(mp, &mask_png).map_err(|e| format!("write mask '{mp}': {e}"))?;
        }
        let strict_pass = output.audit.strict_pass;
        let render_ms = t0.elapsed().as_secs_f64() * 1000.0;
        Ok(format!(
            "{{\"ok\":true,\"strict_pass\":{strict_pass},\"render_ms\":{render_ms:.3},\"summary\":\"{}\"}}",
            json_escape(&output.summary)
        ))
}

fn json_escape(s: &str) -> String {
    let mut out = String::with_capacity(s.len());
    for ch in s.chars() {
        match ch {
            '"' => out.push_str("\\\""),
            '\\' => out.push_str("\\\\"),
            '\n' => out.push_str("\\n"),
            '\r' => out.push_str("\\r"),
            '\t' => out.push_str("\\t"),
            c if (c as u32) < 0x20 => out.push(' '),
            c => out.push(c),
        }
    }
    out
}
