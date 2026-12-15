//! Radiometrically linear isolated light-basis rendering (`jolteon.light_basis.v1`).
//!
//! Renders one isolated linear radiance pass per light source (`key`, `fill`, `rim`, or authored
//! scene lights) plus the environment dome (`env`) and optional self-emission (`emissive`),
//! verifying exact radiometric additivity (`sum_i pass_i_linear == combined_linear_render`)
//! before writing OpenEXR 2.0, scaled 16-bit linear RGB PNGs, tonemapped preview PNGs, a
//! foreground silhouette mask, and `light_basis.json`.

use crate::encode::{
    encode_linear_beauty_png16, encode_openexr, encode_png_gray8, encode_png_rgba,
};
use crate::env::BakedEnv;
use crate::{realtime, render_scene_with_cache, RenderOutput};
use jolteon_bvh::SceneBvh;
use jolteon_ir::{
    DenoiseMode, EnvConfig, EnvPreset, Light, LightKind, RenderConfig, RenderEngineKind, Scene,
    Vec3,
};
use std::collections::HashSet;
use std::fmt::Write as _;
use std::fs;
use std::path::{Path, PathBuf};

pub const LIGHT_BASIS_SCHEMA_VERSION: &str = "jolteon.light_basis.v1";
/// Maximum per-channel linear additivity error tolerated for deterministic basis passes.
pub const LIGHT_BASIS_LINEARITY_TOLERANCE: f32 = 0.002;

#[derive(Clone, Debug)]
pub struct BasisPassEntry {
    pub id: String,
    pub kind: String,
    pub exr: String,
    pub linear_png16: String,
    pub preview_png: String,
    pub unit_intensity: f32,
    pub color_linear: [f32; 3],
    pub direction: Option<[f32; 3]>,
    pub position: Option<[f32; 3]>,
    pub linear_scale: f32,
    pub fg_peak_linear: f32,
    pub fg_clipped_pixels: usize,
}

#[derive(Clone, Debug)]
pub struct BasisPassResult {
    pub meta: BasisPassEntry,
    pub output: RenderOutput,
}

#[derive(Clone, Debug)]
pub struct LightBasisOutput {
    pub width: u32,
    pub height: u32,
    pub linear_scale: f32,
    pub fg_peak_linear: f32,
    pub combined_fg_clipped_pixels: usize,
    pub pass_fg_clipped_pixels: usize,
    pub passes: Vec<BasisPassResult>,
    pub combined: RenderOutput,
    pub foreground_mask: Vec<u8>,
    pub linearity_check_max_err: f32,
    pub linearity_check_rmse: f32,
    pub png16_roundtrip_max_err: f32,
    pub linearity_checked: bool,
    pub linearity_tolerance: f32,
    pub valid: bool,
    pub validation_error: Option<String>,
    pub manifest_json: String,
}

/// Sanitize a `RenderConfig` for radiometrically linear, strictly additive basis rendering.
///
/// Forces single-frame linear evaluation without Karis TAA luma weighting, nonlinear shadow
/// denoising, bloom, lens dispersion, or auto-exposure. In `Fast`/`Realtime` modes, routes to
/// deterministic single-frame `Realtime` with `all_light_shadows = true` so every isolated light
/// casts exact soft shadows with identical sample phase across both CPU and Metal GPU backends.
pub fn prepare_basis_config(cfg: &RenderConfig) -> RenderConfig {
    let mut out = *cfg;
    out.denoise = DenoiseMode::Off;
    out.bloom_strength = 0.0;
    out.lens_dirt = 0.0;
    out.lens_dispersion = 0.0;
    out.auto_exposure = false;
    out.strict = false;
    match cfg.engine {
        RenderEngineKind::Path => {
            out.indirect_clamp = 0.0;
            out.filter_glossy = false;
            out.spp = cfg.spp.max(16);
        }
        RenderEngineKind::Fast | RenderEngineKind::Realtime => {
            out.engine = RenderEngineKind::Realtime;
            out.taa_frames = 1;
            out.rt_render_scale = 1.0;
            out.fxaa_enabled = false;
            out.rt_sharpen = 0.0;
            out.ssilvb_enabled = false;
            out.ssr_enabled = false;
            out.shadow_samples = if cfg.shadow_samples == 0 {
                16
            } else {
                cfg.shadow_samples.clamp(1, 16)
            };
            out.all_light_shadows = true;
        }
    }
    out
}

/// Construct a camera-relative, equal-irradiance, neutral-white 3-point studio light basis
/// (`key`, `fill`, `rim`) framed around the scene's hero bounds.
pub fn build_default_studio_basis_lights(
    scene: &Scene,
    include_collision_hulls: bool,
    lod_level: u8,
) -> Vec<Light> {
    let b = scene.hero_bounds(include_collision_hulls, lod_level);
    let center = if b.is_valid() { b.center() } else { scene.camera.target };
    let dist = if b.is_valid() { (b.extent().len() * 2.6).max(3.5) } else { 4.0 };

    let to_eye = (scene.camera.pos - center)
        .try_normalize()
        .unwrap_or(Vec3::new(0.0, -1.0, 0.0));
    let world_up = scene.camera.up.try_normalize().unwrap_or(Vec3::Z);
    let cam_right = world_up
        .cross(to_eye)
        .try_normalize()
        .or_else(|| Vec3::X.cross(to_eye).try_normalize())
        .unwrap_or(Vec3::X);
    let cam_up = to_eye.cross(cam_right).normalize();

    // Equal unit irradiance at hero center (`E ~ power / (pi * dist^2)` -> mid-grey ~0.5 linear).
    let unit_power = dist * dist * 12.0;
    let white = Vec3::ONE;

    let key_dir = (cam_right * 0.50 + cam_up * 0.55 + to_eye * 0.67).normalize();
    let fill_dir = (-cam_right * 0.68 + cam_up * 0.25 + to_eye * 0.69).normalize();
    let rim_dir = (-cam_right * 0.52 + cam_up * 0.74 - to_eye * 0.42).normalize();

    vec![
        Light::area_rect(
            "key",
            center + key_dir * dist,
            center,
            dist * 0.36,
            dist * 0.28,
            white,
            unit_power,
        ),
        Light::area_rect(
            "fill",
            center + fill_dir * dist,
            center,
            dist * 0.52,
            dist * 0.38,
            white,
            unit_power,
        ),
        Light::area_rect(
            "rim",
            center + rim_dir * dist,
            center,
            dist * 0.24,
            dist * 0.44,
            white,
            unit_power,
        ),
    ]
}

fn sanitize_pass_id(raw: &str, fallback_idx: usize, used: &mut HashSet<String>) -> String {
    let mut base = String::new();
    for ch in raw.chars() {
        if ch.is_ascii_alphanumeric() {
            base.push(ch.to_ascii_lowercase());
        } else if (ch == '_' || ch == '-' || ch == ' ') && !base.ends_with('_') && !base.is_empty() {
            base.push('_');
        }
    }
    while base.ends_with('_') {
        base.pop();
    }
    if base.is_empty() {
        base = format!("light{fallback_idx}");
    }
    if used.insert(base.clone()) {
        return base;
    }
    let mut n = 2usize;
    loop {
        let cand = format!("{base}_{n}");
        if used.insert(cand.clone()) {
            return cand;
        }
        n += 1;
    }
}

fn light_kind_label(kind: LightKind) -> &'static str {
    match kind {
        LightKind::AreaRect { .. } | LightKind::AreaDisk { .. } => "area_light",
        LightKind::Sun { .. } => "sun",
        LightKind::Point { .. } => "point",
        LightKind::Spot { .. } => "spot",
    }
}

fn light_direction_toward_source(light: &Light, target: Vec3) -> [f32; 3] {
    let d = match light.kind {
        LightKind::Sun { .. } => (-light.dir).try_normalize().unwrap_or(Vec3::Z),
        _ => (light.pos - target)
            .try_normalize()
            .or_else(|| (-light.dir).try_normalize())
            .unwrap_or(Vec3::Z),
    };
    [d.x, d.y, d.z]
}

fn has_active_emission(scene: &Scene) -> bool {
    scene
        .materials
        .iter()
        .any(|m| m.pbr.emission_luminance > 1e-6)
        || scene.volume.emission.max_elem() > 1e-6
}

const MAX_PNG16_LINEAR_SCALE: f32 = 65536.0;

/// Compute `(linear_scale, fg_peak_linear, fg_clipped_pixels)` for a single linear radiance buffer.
/// Chooses the smallest power-of-two scale in `[0.25 ..= 65536.0]` that fits the foreground peak
/// without clipping (preserving dim-pass 16-bit quantization while preventing highlight saturation).
fn choose_buffer_linear_scale(beauty: &[Vec3], mask: &[u8]) -> (f32, f32, usize) {
    let mut fg_peak = 0.0f32;
    let mut all_peak = 0.0f32;
    for (i, c) in beauty.iter().enumerate() {
        let m = c.x.max(c.y).max(c.z);
        if !m.is_finite() {
            continue;
        }
        all_peak = all_peak.max(m);
        if mask.get(i).copied().unwrap_or(0) != 0 {
            fg_peak = fg_peak.max(m);
        }
    }
    let peak = if fg_peak > 1e-6 {
        fg_peak
    } else if all_peak > 1e-6 {
        all_peak
    } else {
        1.0
    };
    let mut scale = 0.25f32;
    while peak > scale * 0.95 && scale < MAX_PNG16_LINEAR_SCALE {
        scale *= 2.0;
    }
    let mut fg_clipped = 0usize;
    for (i, c) in beauty.iter().enumerate() {
        if mask.get(i).copied().unwrap_or(0) != 0 {
            let m = c.x.max(c.y).max(c.z);
            if !m.is_finite() || m > scale {
                fg_clipped += 1;
            }
        }
    }
    (scale, fg_peak, fg_clipped)
}

/// Render all isolated unit-light basis passes plus a combined verification pass using a
/// caller-supplied renderer callback (shared by CPU and GPU backends).
///
/// The `materials_dirty` argument is `true` only when material emission was toggled (non-emissive
/// scenes keep `materials_dirty = false` across all passes so resident GPU scenes only update
/// light & environment buffers).
pub fn render_light_basis_with(
    base_scene: &Scene,
    cfg: &RenderConfig,
    subject_oids: Option<&HashSet<u32>>,
    mut render_pass: impl FnMut(&Scene, &BakedEnv, &RenderConfig, bool) -> Result<RenderOutput, String>,
) -> Result<LightBasisOutput, String> {
    let basis_cfg = prepare_basis_config(cfg);
    let b = base_scene.hero_bounds(basis_cfg.include_collision_hulls, basis_cfg.lod_level);
    let target_center = if b.is_valid() { b.center() } else { base_scene.camera.target };

    let basis_lights = if base_scene.lights.is_empty() {
        build_default_studio_basis_lights(
            base_scene,
            basis_cfg.include_collision_hulls,
            basis_cfg.lod_level,
        )
    } else {
        base_scene.lights.clone()
    };

    let active_env_cfg = base_scene.env.clone();
    let active_env = BakedEnv::build(&active_env_cfg);
    let env_active = active_env.pixels.iter().any(|p| p.max_elem() > 1e-6);

    let zero_env_cfg = EnvConfig {
        preset: EnvPreset::Solid(Vec3::ZERO),
        exposure_ev: 0.0,
        rotation_deg: 0.0,
        bg_blur: 0.0,
        bg_exposure_ev: 0.0,
    };
    let zero_env = BakedEnv::build(&zero_env_cfg);

    let has_emissive = has_active_emission(base_scene);
    let mut work_scene = base_scene.clone();
    work_scene.lights = basis_lights.clone();

    let saved_emissions: Vec<f32> = work_scene
        .materials
        .iter()
        .map(|m| m.pbr.emission_luminance)
        .collect();
    let saved_vol_emission = work_scene.volume.emission;

    let set_emission_enabled = |sc: &mut Scene, enabled: bool| {
        if !has_emissive {
            return;
        }
        for (m, &orig) in sc.materials.iter_mut().zip(saved_emissions.iter()) {
            m.pbr.emission_luminance = if enabled { orig } else { 0.0 };
        }
        sc.volume.emission = if enabled { saved_vol_emission } else { Vec3::ZERO };
    };

    let mut used_ids = HashSet::new();
    let mut passes = Vec::with_capacity(basis_lights.len() + 2);

    // 1. Isolated per-light passes (keep all light slots at identical indices, zero inactive power).
    set_emission_enabled(&mut work_scene, false);
    work_scene.env = zero_env_cfg.clone();
    for (idx, light) in basis_lights.iter().enumerate() {
        for (j, dst) in work_scene.lights.iter_mut().enumerate() {
            if j == idx {
                *dst = light.clone();
            } else {
                dst.power = 0.0;
                dst.color = Vec3::ZERO;
            }
        }
        let materials_dirty = has_emissive && idx == 0;
        let out = render_pass(&work_scene, &zero_env, &basis_cfg, materials_dirty)?;
        let id = sanitize_pass_id(&light.name, idx, &mut used_ids);
        let dir = light_direction_toward_source(light, target_center);
        let pos = match light.kind {
            LightKind::Sun { .. } => None,
            _ => Some([light.pos.x, light.pos.y, light.pos.z]),
        };
        passes.push(BasisPassResult {
            meta: BasisPassEntry {
                exr: format!("basis_{id}.exr"),
                linear_png16: format!("basis_{id}_lin16.png"),
                preview_png: format!("basis_{id}.png"),
                id,
                kind: light_kind_label(light.kind).to_string(),
                unit_intensity: 1.0,
                color_linear: [light.color.x, light.color.y, light.color.z],
                direction: Some(dir),
                position: pos,
                linear_scale: 1.0,
                fg_peak_linear: 0.0,
                fg_clipped_pixels: 0,
            },
            output: out,
        });
    }

    // 2. Isolated environment dome pass (all direct lights zeroed).
    if env_active {
        for dst in &mut work_scene.lights {
            dst.power = 0.0;
            dst.color = Vec3::ZERO;
        }
        work_scene.env = active_env_cfg.clone();
        let out = render_pass(&work_scene, &active_env, &basis_cfg, false)?;
        let id = sanitize_pass_id("env", passes.len(), &mut used_ids);
        passes.push(BasisPassResult {
            meta: BasisPassEntry {
                exr: format!("basis_{id}.exr"),
                linear_png16: format!("basis_{id}_lin16.png"),
                preview_png: format!("basis_{id}.png"),
                id,
                kind: "env_dome".to_string(),
                unit_intensity: 1.0,
                color_linear: [1.0, 1.0, 1.0],
                direction: None,
                position: None,
                linear_scale: 1.0,
                fg_peak_linear: 0.0,
                fg_clipped_pixels: 0,
            },
            output: out,
        });
    }

    // 3. Optional isolated self-emission pass when emissive materials exist.
    if has_emissive {
        set_emission_enabled(&mut work_scene, true);
        for dst in &mut work_scene.lights {
            dst.power = 0.0;
            dst.color = Vec3::ZERO;
        }
        work_scene.env = zero_env_cfg.clone();
        let out = render_pass(&work_scene, &zero_env, &basis_cfg, true)?;
        let id = sanitize_pass_id("emissive", passes.len(), &mut used_ids);
        passes.push(BasisPassResult {
            meta: BasisPassEntry {
                exr: format!("basis_{id}.exr"),
                linear_png16: format!("basis_{id}_lin16.png"),
                preview_png: format!("basis_{id}.png"),
                id,
                kind: "emissive".to_string(),
                unit_intensity: 1.0,
                color_linear: [1.0, 1.0, 1.0],
                direction: None,
                position: None,
                linear_scale: 1.0,
                fg_peak_linear: 0.0,
                fg_clipped_pixels: 0,
            },
            output: out,
        });
    }

    // 4. Combined reference pass for exact radiometric additivity verification.
    set_emission_enabled(&mut work_scene, true);
    work_scene.lights = basis_lights;
    work_scene.env = active_env_cfg;
    let combined = render_pass(&work_scene, &active_env, &basis_cfg, false)?;

    let width = combined.buffers.width;
    let height = combined.buffers.height;
    let n = (width * height) as usize;

    // Validate finite non-negative linear radiance and check exact radiometric additivity.
    let mut max_err = 0.0f32;
    let mut sq_err_sum = 0.0f64;
    let mut non_finite = 0usize;
    for i in 0..n {
        let mut sum = Vec3::ZERO;
        for p in &passes {
            let c = p.output.buffers.beauty[i];
            if !(c.x.is_finite() && c.y.is_finite() && c.z.is_finite()) {
                non_finite += 1;
            } else {
                sum += c;
            }
        }
        let target = combined.buffers.beauty[i];
        if !(target.x.is_finite() && target.y.is_finite() && target.z.is_finite()) {
            non_finite += 1;
            continue;
        }
        let dr = (sum.x - target.x).abs();
        let dg = (sum.y - target.y).abs();
        let db = (sum.z - target.z).abs();
        max_err = max_err.max(dr.max(dg).max(db));
        sq_err_sum += (dr as f64) * (dr as f64) + (dg as f64) * (dg as f64) + (db as f64) * (db as f64);
    }
    if non_finite > 0 {
        return Err(format!(
            "render_light_basis: detected {non_finite} non-finite linear radiance samples"
        ));
    }
    let rmse = (sq_err_sum / ((n * 3).max(1) as f64)).sqrt() as f32;

    let mut foreground_mask = vec![0u8; n];
    for (dst, &oid) in foreground_mask.iter_mut().zip(combined.buffers.obj_id.iter()) {
        if oid != 0 && subject_oids.map_or(true, |set| set.contains(&oid)) {
            *dst = 255;
        }
    }

    let (linear_scale, fg_peak_linear, combined_fg_clipped_pixels) =
        choose_buffer_linear_scale(&combined.buffers.beauty, &foreground_mask);
    let mut pass_fg_clipped_pixels = 0usize;
    for p in &mut passes {
        let (ps, pp, pc) = choose_buffer_linear_scale(&p.output.buffers.beauty, &foreground_mask);
        p.meta.linear_scale = ps;
        p.meta.fg_peak_linear = pp;
        p.meta.fg_clipped_pixels = pc;
        pass_fg_clipped_pixels += pc;
    }

    // Measure unclamped PNG16 roundtrip error across foreground pixels using each pass's own scale.
    let mut png16_max_err = 0.0f32;
    for i in 0..n {
        if foreground_mask[i] == 0 {
            continue;
        }
        let mut sum_q = Vec3::ZERO;
        for p in &passes {
            let ps = p.meta.linear_scale;
            let inv_ps = 1.0 / ps;
            let c = p.output.buffers.beauty[i];
            let qr = ((c.x.max(0.0) * inv_ps).clamp(0.0, 1.0) * 65535.0 + 0.5) as u16;
            let qg = ((c.y.max(0.0) * inv_ps).clamp(0.0, 1.0) * 65535.0 + 0.5) as u16;
            let qb = ((c.z.max(0.0) * inv_ps).clamp(0.0, 1.0) * 65535.0 + 0.5) as u16;
            sum_q += Vec3::new(
                qr as f32 * (ps / 65535.0),
                qg as f32 * (ps / 65535.0),
                qb as f32 * (ps / 65535.0),
            );
        }
        let t = combined.buffers.beauty[i];
        let e = (sum_q.x - t.x)
            .abs()
            .max((sum_q.y - t.y).abs())
            .max((sum_q.z - t.z).abs());
        png16_max_err = png16_max_err.max(e);
    }

    let linearity_checked = basis_cfg.engine != RenderEngineKind::Path;
    let linearity_tolerance = LIGHT_BASIS_LINEARITY_TOLERANCE;
    let validation_error = if !max_err.is_finite() || !rmse.is_finite() || !png16_max_err.is_finite() {
        Some("non-finite linearity metric detected".to_string())
    } else if linearity_checked && max_err > linearity_tolerance {
        Some(format!(
            "linearity check failed (max_err={max_err:.6} > tolerance={linearity_tolerance:.6})"
        ))
    } else {
        None
    };
    let valid = validation_error.is_none();

    let manifest_json = format_manifest_json(
        width,
        height,
        linear_scale,
        fg_peak_linear,
        combined_fg_clipped_pixels,
        pass_fg_clipped_pixels,
        &passes,
        max_err,
        rmse,
        png16_max_err,
        linearity_checked,
        linearity_tolerance,
        valid,
        validation_error.as_deref(),
    );

    Ok(LightBasisOutput {
        width,
        height,
        linear_scale,
        fg_peak_linear,
        combined_fg_clipped_pixels,
        pass_fg_clipped_pixels,
        passes,
        combined,
        foreground_mask,
        linearity_check_max_err: max_err,
        linearity_check_rmse: rmse,
        png16_roundtrip_max_err: png16_max_err,
        linearity_checked,
        linearity_tolerance,
        valid,
        validation_error,
        manifest_json,
    })
}

/// CPU convenience entry point: builds `SceneBvh` once and renders all basis passes.
pub fn render_light_basis(scene: &Scene, cfg: &RenderConfig) -> Result<LightBasisOutput, String> {
    let basis_cfg = prepare_basis_config(cfg);
    let bvh = SceneBvh::build(scene, basis_cfg.include_collision_hulls, basis_cfg.lod_level);
    render_light_basis_with(scene, &basis_cfg, None, |pass_scene, pass_env, pass_cfg, _| {
        let mut hist = realtime::TemporalHistory::new();
        Ok(render_scene_with_cache(
            pass_scene,
            &bvh,
            pass_env,
            pass_cfg,
            &mut hist,
        ))
    })
}

/// Write `light_basis.json`, per-pass `.exr`, scaled 16-bit linear RGB PNGs, tonemapped preview
/// PNGs, `basis_mask.png`, and combined reference renders into `out_dir`.
pub fn write_light_basis_outputs(
    out_dir: &Path,
    basis: &LightBasisOutput,
    scene: &Scene,
) -> Result<PathBuf, String> {
    fs::create_dir_all(out_dir)
        .map_err(|e| format!("create basis dir '{}': {e}", out_dir.display()))?;

    for pass in &basis.passes {
        let exr = encode_openexr(&pass.output.buffers, scene);
        fs::write(out_dir.join(&pass.meta.exr), exr)
            .map_err(|e| format!("write '{}': {e}", pass.meta.exr))?;

        let lin16 = encode_linear_beauty_png16(&pass.output.buffers, pass.meta.linear_scale);
        fs::write(out_dir.join(&pass.meta.linear_png16), lin16)
            .map_err(|e| format!("write '{}': {e}", pass.meta.linear_png16))?;

        let prev = encode_png_rgba(basis.width, basis.height, &pass.output.rgba8);
        fs::write(out_dir.join(&pass.meta.preview_png), prev)
            .map_err(|e| format!("write '{}': {e}", pass.meta.preview_png))?;
    }

    let mask_png = encode_png_gray8(basis.width, basis.height, &basis.foreground_mask);
    fs::write(out_dir.join("basis_mask.png"), mask_png)
        .map_err(|e| format!("write 'basis_mask.png': {e}"))?;

    let combined_prev = encode_png_rgba(basis.width, basis.height, &basis.combined.rgba8);
    fs::write(out_dir.join("basis_combined.png"), combined_prev)
        .map_err(|e| format!("write 'basis_combined.png': {e}"))?;

    let combined_lin16 = encode_linear_beauty_png16(&basis.combined.buffers, basis.linear_scale);
    fs::write(out_dir.join("basis_combined_lin16.png"), combined_lin16)
        .map_err(|e| format!("write 'basis_combined_lin16.png': {e}"))?;

    let manifest_path = out_dir.join("light_basis.json");
    fs::write(&manifest_path, &basis.manifest_json)
        .map_err(|e| format!("write '{}': {e}", manifest_path.display()))?;
    Ok(manifest_path)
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

fn format_manifest_json(
    width: u32,
    height: u32,
    linear_scale: f32,
    fg_peak_linear: f32,
    combined_fg_clipped_pixels: usize,
    pass_fg_clipped_pixels: usize,
    passes: &[BasisPassResult],
    linearity_check_max_err: f32,
    linearity_check_rmse: f32,
    png16_roundtrip_max_err: f32,
    linearity_checked: bool,
    linearity_tolerance: f32,
    valid: bool,
    validation_error: Option<&str>,
) -> String {
    let mut s = String::with_capacity(1024);
    let _ = writeln!(s, "{{");
    let _ = writeln!(s, "  \"schema_version\": \"{LIGHT_BASIS_SCHEMA_VERSION}\",");
    let _ = writeln!(s, "  \"valid\": {valid},");
    let _ = writeln!(s, "  \"linearity_checked\": {linearity_checked},");
    let _ = writeln!(s, "  \"linearity_tolerance\": {linearity_tolerance:.6},");
    if let Some(err) = validation_error {
        let _ = writeln!(s, "  \"validation_error\": \"{}\",", json_escape(err));
    }
    let _ = writeln!(s, "  \"width\": {width},");
    let _ = writeln!(s, "  \"height\": {height},");
    let _ = writeln!(s, "  \"linear_radiance\": true,");
    let _ = writeln!(s, "  \"linear_scale\": {linear_scale:.6},");
    let _ = writeln!(s, "  \"per_pass_linear_scale\": true,");
    let _ = writeln!(s, "  \"fg_peak_linear\": {fg_peak_linear:.6},");
    let _ = writeln!(s, "  \"combined_fg_clipped_pixels\": {combined_fg_clipped_pixels},");
    let _ = writeln!(s, "  \"pass_fg_clipped_pixels\": {pass_fg_clipped_pixels},");
    let _ = writeln!(s, "  \"passes\": [");
    for (i, p) in passes.iter().enumerate() {
        let m = &p.meta;
        let comma = if i + 1 < passes.len() { "," } else { "" };
        let _ = write!(
            s,
            "    {{ \"id\": \"{}\", \"kind\": \"{}\", \"exr\": \"{}\", \"linear_png16\": \"{}\", \"preview_png\": \"{}\", \"linear_scale\": {:.6}, \"fg_peak_linear\": {:.6}, \"fg_clipped_pixels\": {}, \"unit_intensity\": {:.6}, \"color_linear\": [{:.6}, {:.6}, {:.6}]",
            json_escape(&m.id),
            json_escape(&m.kind),
            json_escape(&m.exr),
            json_escape(&m.linear_png16),
            json_escape(&m.preview_png),
            m.linear_scale,
            m.fg_peak_linear,
            m.fg_clipped_pixels,
            m.unit_intensity,
            m.color_linear[0],
            m.color_linear[1],
            m.color_linear[2],
        );
        if let Some(d) = m.direction {
            let _ = write!(s, ", \"direction\": [{:.6}, {:.6}, {:.6}]", d[0], d[1], d[2]);
        }
        if let Some(pos) = m.position {
            let _ = write!(s, ", \"position\": [{:.6}, {:.6}, {:.6}]", pos[0], pos[1], pos[2]);
        }
        let _ = writeln!(s, " }}{comma}");
    }
    let _ = writeln!(s, "  ],");
    let _ = writeln!(s, "  \"foreground_mask_png\": \"basis_mask.png\",");
    let _ = writeln!(s, "  \"combined_preview_png\": \"basis_combined.png\",");
    let _ = writeln!(s, "  \"combined_linear_png16\": \"basis_combined_lin16.png\",");
    let _ = writeln!(s, "  \"linearity_check_max_err\": {linearity_check_max_err:.8},");
    let _ = writeln!(s, "  \"linearity_check_rmse\": {linearity_check_rmse:.8},");
    let _ = writeln!(s, "  \"png16_roundtrip_max_err\": {png16_roundtrip_max_err:.8}");
    let _ = writeln!(s, "}}");
    s
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::encode::{decode_png_rgb16, decode_png_rgba};
    use crate::fixtures::{make_box, make_plane, make_sphere};
    use crate::loaders::{parse_json, JVal};
    use jolteon_ir::{Mat4, Material, OpenPbrParams, SceneObject};

    fn test_pbr_scene(with_emissive: bool) -> Scene {
        let mut s = Scene::default();
        s.env.preset = EnvPreset::StudioSoft;

        let mut matte = OpenPbrParams::default();
        matte.base_color = [0.65, 0.52, 0.42];
        matte.specular_roughness = 0.55;
        let m_matte = s.add_material(Material::from_pbr("matte", matte));

        let mut metal = OpenPbrParams::default();
        metal.base_color = [0.85, 0.78, 0.65];
        metal.base_metalness = 0.92;
        metal.specular_roughness = 0.22;
        let m_metal = s.add_material(Material::from_pbr("metal", metal));

        let mut floor_p = OpenPbrParams::default();
        floor_p.base_color = [0.35, 0.37, 0.40];
        floor_p.specular_roughness = 0.7;
        let m_floor = s.add_material(Material::from_pbr("floor", floor_p));

        let mid_sphere = s.add_mesh(make_sphere("sphere", 0.45, 24, 16));
        let mut o_sphere = SceneObject::new(0, "sphere", mid_sphere);
        o_sphere.material_override = Some(m_metal);
        o_sphere.set_transform(Mat4::from_translation(Vec3::new(-0.35, 0.0, 0.45)));
        s.add_object(o_sphere);

        let mid_box = s.add_mesh(make_box("box", 0.6, 0.6, 0.8));
        let mut o_box = SceneObject::new(0, "box", mid_box);
        o_box.material_override = Some(m_matte);
        o_box.set_transform(Mat4::from_translation(Vec3::new(0.42, 0.15, 0.40)));
        s.add_object(o_box);

        if with_emissive {
            let mut em = OpenPbrParams::default();
            em.base_color = [0.1, 0.1, 0.1];
            em.emission_color = [0.2, 0.9, 1.0];
            em.emission_luminance = 2.5;
            let m_em = s.add_material(Material::from_pbr("led", em));
            let mid_led = s.add_mesh(make_sphere("led", 0.18, 16, 12));
            let mut o_led = SceneObject::new(0, "led", mid_led);
            o_led.material_override = Some(m_em);
            o_led.set_transform(Mat4::from_translation(Vec3::new(0.05, -0.45, 0.25)));
            s.add_object(o_led);
        }

        let mid_floor = s.add_mesh(make_plane("floor", 4.0));
        let mut o_floor = SceneObject::new(0, "floor", mid_floor);
        o_floor.material_override = Some(m_floor);
        o_floor.is_hero = false;
        s.add_object(o_floor);

        let b = s.hero_bounds(false, 0);
        s.camera.frame_aabb(b, 0.72, 32.0, 22.0, 1.0);
        s
    }

    #[test]
    fn cpu_light_basis_is_strictly_additive_and_roundtrips_png16() {
        let scene = test_pbr_scene(false);
        let mut cfg = RenderConfig::default();
        cfg.width = 96;
        cfg.height = 96;
        cfg.shadow_samples = 4;

        let basis = render_light_basis(&scene, &cfg).expect("render_light_basis must succeed");
        let ids: Vec<&str> = basis.passes.iter().map(|p| p.meta.id.as_str()).collect();
        assert_eq!(ids, vec!["key", "fill", "rim", "env"]);
        let kinds: Vec<&str> = basis.passes.iter().map(|p| p.meta.kind.as_str()).collect();
        assert_eq!(kinds, vec!["area_light", "area_light", "area_light", "env_dome"]);

        // Strict floating-point radiometric additivity (`sum_i pass_i == combined`).
        assert!(
            basis.linearity_check_max_err < 1e-4,
            "expected near-zero radiometric additivity error, got max_err={}",
            basis.linearity_check_max_err
        );
        assert!(
            basis.png16_roundtrip_max_err < 1e-3,
            "expected tiny 16-bit PNG quantization error, got {}",
            basis.png16_roundtrip_max_err
        );

        // Every basis pass must contribute non-trivial foreground energy.
        for p in &basis.passes {
            let fg_energy: f64 = p
                .output
                .buffers
                .beauty
                .iter()
                .zip(basis.foreground_mask.iter())
                .filter(|(_, &m)| m != 0)
                .map(|(c, _)| (c.x + c.y + c.z) as f64)
                .sum();
            assert!(fg_energy > 1.0, "pass '{}' has near-zero foreground energy ({fg_energy})", p.meta.id);
        }

        // Write files and verify manifest schema + EXR magic + PNG16 linear sum roundtrip.
        let tmp = std::env::temp_dir().join(format!("jolteon_basis_test_{}", std::process::id()));
        let _ = fs::remove_dir_all(&tmp);
        let manifest_path = write_light_basis_outputs(&tmp, &basis, &scene).expect("write outputs");
        let manifest_text = fs::read_to_string(&manifest_path).expect("read manifest");
        let parsed = parse_json(&manifest_text).expect("valid manifest JSON");
        assert_eq!(
            parsed.get("schema_version").and_then(JVal::as_str),
            Some(LIGHT_BASIS_SCHEMA_VERSION)
        );
        assert_eq!(parsed.get("linear_radiance").and_then(JVal::as_bool), Some(true));
        let scale = parsed.get("linear_scale").and_then(JVal::as_f32).unwrap();
        assert!(scale > 0.0 && scale.is_finite());
        assert_eq!(parsed.get("per_pass_linear_scale").and_then(JVal::as_bool), Some(true));
        assert_eq!(parsed.get("combined_fg_clipped_pixels").and_then(JVal::as_usize), Some(0));
        assert_eq!(parsed.get("pass_fg_clipped_pixels").and_then(JVal::as_usize), Some(0));
        let passes_arr = parsed.get("passes").and_then(JVal::as_arr).unwrap();
        assert_eq!(passes_arr.len(), 4);

        let n = (basis.width * basis.height) as usize;
        let mut sum_rgb = vec![[0.0f32; 3]; n];
        for p in passes_arr {
            let exr_name = p.get("exr").and_then(JVal::as_str).unwrap();
            let lin16_name = p.get("linear_png16").and_then(JVal::as_str).unwrap();
            let prev_name = p.get("preview_png").and_then(JVal::as_str).unwrap();
            let p_scale = p.get("linear_scale").and_then(JVal::as_f32).unwrap();
            assert!(p_scale > 0.0 && p_scale.is_finite());
            assert_eq!(p.get("fg_clipped_pixels").and_then(JVal::as_usize), Some(0));

            let exr_bytes = fs::read(tmp.join(exr_name)).unwrap();
            assert_eq!(&exr_bytes[..4], &[0x76, 0x2f, 0x31, 0x01], "valid OpenEXR magic");

            let (pw, ph, _) = decode_png_rgba(&fs::read(tmp.join(prev_name)).unwrap()).unwrap();
            assert_eq!((pw, ph), (96, 96));

            let (lw, lh, rgb16) = decode_png_rgb16(&fs::read(tmp.join(lin16_name)).unwrap()).unwrap();
            assert_eq!((lw, lh), (96, 96));
            for i in 0..n {
                sum_rgb[i][0] += rgb16[i * 3] as f32 * (p_scale / 65535.0);
                sum_rgb[i][1] += rgb16[i * 3 + 1] as f32 * (p_scale / 65535.0);
                sum_rgb[i][2] += rgb16[i * 3 + 2] as f32 * (p_scale / 65535.0);
            }
        }

        let (_, _, comb16) =
            decode_png_rgb16(&fs::read(tmp.join("basis_combined_lin16.png")).unwrap()).unwrap();
        let mut max_png_diff = 0.0f32;
        for i in 0..n {
            if basis.foreground_mask[i] == 0 {
                continue;
            }
            for c in 0..3 {
                let target = comb16[i * 3 + c] as f32 * (scale / 65535.0);
                max_png_diff = max_png_diff.max((sum_rgb[i][c] - target).abs());
            }
        }
        assert!(
            max_png_diff < 1e-3,
            "sum of decoded linear_png16 passes must match combined_lin16 (diff={max_png_diff})"
        );
        let _ = fs::remove_dir_all(&tmp);
    }

    #[test]
    fn cpu_light_basis_emissive_scene_separates_emission_additively() {
        let scene = test_pbr_scene(true);
        let mut cfg = RenderConfig::default();
        cfg.width = 64;
        cfg.height = 64;
        cfg.shadow_samples = 4;

        let basis = render_light_basis(&scene, &cfg).expect("emissive basis must succeed");
        let ids: Vec<&str> = basis.passes.iter().map(|p| p.meta.id.as_str()).collect();
        assert_eq!(ids, vec!["key", "fill", "rim", "env", "emissive"]);
        assert!(
            basis.linearity_check_max_err < 1e-4,
            "emissive basis additivity error too high: {}",
            basis.linearity_check_max_err
        );
    }

    #[test]
    fn cpu_light_basis_linear_combination_matches_reweighted_and_tinted_scene() {
        let scene = test_pbr_scene(false);
        let mut cfg = RenderConfig::default();
        cfg.width = 64;
        cfg.height = 64;
        cfg.shadow_samples = 4;

        let basis = render_light_basis(&scene, &cfg).expect("basis render");

        // Arbitrary RGB-tinted light weights + scaled env exposure (core `unrender` relighting equation).
        let w_key = Vec3::new(1.65, 1.05, 0.55);
        let w_fill = Vec3::new(0.25, 0.40, 0.70);
        let w_rim = Vec3::new(0.85, 0.85, 1.15);
        let w_env = 0.55f32;

        let mut target_scene = scene.clone();
        let mut lights = build_default_studio_basis_lights(&scene, false, 0);
        lights[0].color = w_key;
        lights[1].color = w_fill;
        lights[2].color = w_rim;
        target_scene.lights = lights;
        target_scene.env.exposure_ev = w_env.log2();

        let basis_cfg = prepare_basis_config(&cfg);
        let target_out = crate::render_scene(&target_scene, &basis_cfg);

        let n = (basis.width * basis.height) as usize;
        let mut max_err = 0.0f32;
        for i in 0..n {
            let synth = basis.passes[0].output.buffers.beauty[i] * w_key
                + basis.passes[1].output.buffers.beauty[i] * w_fill
                + basis.passes[2].output.buffers.beauty[i] * w_rim
                + basis.passes[3].output.buffers.beauty[i] * w_env;
            let gt = target_out.buffers.beauty[i];
            let err = (synth.x - gt.x).abs().max((synth.y - gt.y).abs()).max((synth.z - gt.z).abs());
            max_err = max_err.max(err);
        }
        assert!(
            max_err < 1e-3,
            "weighted RGB linear combination of basis passes must match directly rendered re-lit scene (max_err={max_err})"
        );
    }
}
