//! Cycles-Lite Path Tracer (`<2 MB` CPU / `<1 MB` WASM):
//! - `16×16` Morton-ordered tile megakernel over `BVH4`+WiVe+Woop `Tri4SoA`
//! - `ZSobol` + Burley (2020) hash-based Owen scrambling and table-free Sobol coordinates
//! - Many-light importance sampling (O(1) CDF / Local RIS `M=4`) + HDRI 2D CDF + MIS (Veach beta=2)
//! - Adaptive sampling with interleaved means and RGB standard error, plus luminance variance for denoising
//! - Indirect radiance clamping (`10.0`), Filter Glossy, Russian Roulette (`min_bounces = 3`),
//!   Transparent Architectural Glass shadow approx, Cycles X Shadow Catcher ratio estimator, thin-lens DoF

use crate::bsdf::{
    eval_bsdf, eval_bsdf_pdf, intersect_closest_alpha, passes_alpha_mask, sample_bsdf,
    sss_exit_norm_rgb, sss_interface_transmission, PrimaryProbeCache, SurfacePoint,
};
use crate::env::BakedEnv;
use crate::hair_bsdf::{eval_hair_bsdf, eval_hair_bsdf_pdf, sample_hair_bsdf};
use crate::postfx::{FocusReport, RenderBuffers};
use crate::sampler::{concentric_disk, morton2d, parallel_for_chunks, sample_cosine_hemisphere, ZSobolSampler};
use jolteon_bvh::SceneBvh;
use jolteon_ir::{
    sss_random_walk_coefficients, Camera, CameraProjection, FocusSpec, Light, LightKind, Onb, Ray,
    RenderConfig, Scene, Vec2, Vec3, INV_PI, LOBE_ALPHA_MASK, LOBE_CAUSTIC_CASTER, LOBE_EMISSION,
    LOBE_HAIR, LOBE_TRANSMISSION, PI, TAU,
};

/// Compute ray start origin from a 3-sided hair micro-cylinder: for front-hemisphere scattering
/// offset outward along `geom_n`; for `TT`/`TRT` back-hemisphere transmission step cleanly past
/// the single interior back-face exit wall of the same fiber so it never self-occludes.
#[inline]
fn hair_exit_origin(scene: &Scene, bvh: &SceneBvh, pos: Vec3, geom_n: Vec3, wi: Vec3) -> Vec3 {
    if geom_n.dot(wi) >= 0.0 {
        return pos + geom_n * 2e-4;
    }
    let o_in = pos - geom_n * 2e-5;
    let r_exit = Ray::new(o_in, wi, 1e-6, 0.025);
    if let Some(h) = bvh.intersect_closest(&r_exit) {
        let tri = &bvh.tris[h.tri_idx as usize];
        let mat = &scene.materials[tri.mat_idx as usize];
        if (mat.pbr.flags & LOBE_HAIR) != 0 && wi.dot(tri.geom_normal()) > 0.0 {
            return r_exit.at(h.t) + wi * 2e-5;
        }
    }
    o_in
}

const PT_TILE: usize = 16;

/// Online moments of the camera samples for one pixel. The RGB moment also
/// catches chromatic variation between samples with the same luminance.
#[derive(Default)]
struct PixelSamples {
    count: u32,
    mean: Vec3,
    even_sum: Vec3,
    rgb_m2: f32,
    luminance_m2: f32,
    saw_surface: bool,
}

impl PixelSamples {
    fn add(&mut self, radiance: Vec3, hit_surface: bool) {
        self.saw_surface |= hit_surface;
        if self.count & 1 == 0 {
            self.even_sum += radiance;
        }
        self.count += 1;
        let delta = radiance - self.mean;
        self.mean += delta / self.count as f32;
        let residual = radiance - self.mean;
        self.rgb_m2 += delta.dot(residual);
        self.luminance_m2 += delta.luminance() * residual.luminance();
    }

    fn variance_of_mean(&self, m2: f32) -> f32 {
        if self.count < 2 {
            return 0.0;
        }
        let n = self.count as f32;
        m2.max(0.0) / (n * (n - 1.0))
    }

    fn relative_error(&self) -> Option<f32> {
        // A black surface history can mean every path missed the light.
        // Background misses and constant illuminated surfaces can converge.
        if self.count < 2 || (self.saw_surface && self.mean.max_elem() == 0.0) {
            return None;
        }
        let even_mean = self.even_sum / self.count.div_ceil(2) as f32;
        let diff = (self.mean - even_mean).abs();
        // The two interleaved means can agree by chance on a noisy pixel.
        // Bound the sum of channel standard errors by sqrt(3 * sum(variance)).
        let sampling_error = (3.0 * self.variance_of_mean(self.rgb_m2)).sqrt();
        // An absolute offset here can make a shadow pass while its error is
        // still large relative to its signal.
        let signal = (self.mean.x + self.mean.y + self.mean.z).max(f32::MIN_POSITIVE);
        Some(sampling_error.max(diff.x + diff.y + diff.z) / signal)
    }

    fn can_stop(&self, threshold: f32, first_checkpoint: u32) -> bool {
        if threshold <= 0.0 || self.count < first_checkpoint || self.count & 7 != 0 {
            return false;
        }
        // A flat surface history can hide an unsampled light. On the first
        // batch require observed variation and a tighter error bound.
        let limit = if self.count == 8 && self.saw_surface {
            if self.rgb_m2 <= 0.0 {
                return false;
            }
            threshold * 0.25
        } else {
            threshold
        };
        self.relative_error().is_some_and(|error| error < limit)
    }
}

/// Direct-lighting sampling strategy selector (FullMis in production; NeeOnly/BsdfOnly for Veach MIS verification).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum MisMode {
    FullMis,
    NeeOnly,
    BsdfOnly,
}

#[inline(always)]
fn power_heuristic(pdf_a: f32, pdf_b: f32) -> f32 {
    let m = pdf_a.max(pdf_b);
    if m <= 0.0 {
        return 0.0;
    }
    let ra = pdf_a / m;
    let rb = pdf_b / m;
    let a2 = ra * ra;
    a2 / (a2 + rb * rb)
}

/// Light table for fast direct light sampling (CDF + Local RIS M=4 for many lights).
struct LightSampler {
    cdf: Vec<f32>,
    total_power: f32,
}

impl LightSampler {
    fn build(lights: &[Light]) -> Self {
        let mut cdf = Vec::with_capacity(lights.len());
        let mut acc = 0.0f32;
        for l in lights {
            let p = match l.kind {
                LightKind::Sun { .. } => l.color.luminance() * l.power * 20.0,
                _ => l.color.luminance() * l.power,
            }.max(1e-4);
            acc += p;
            cdf.push(acc);
        }
        if acc > 0.0 {
            let inv = 1.0 / acc;
            for v in &mut cdf { *v *= inv; }
            if let Some(last) = cdf.last_mut() { *last = 1.0; }
        }
        Self { cdf, total_power: acc }
    }

    fn pick(&self, u: f32) -> (usize, f32) {
        if self.cdf.is_empty() { return (0, 0.0); }
        let idx = self.cdf.partition_point(|&v| v < u).min(self.cdf.len() - 1);
        (idx, self.prob(idx))
    }

    #[inline(always)]
    fn prob(&self, idx: usize) -> f32 {
        if idx >= self.cdf.len() { return 0.0; }
        let prev = if idx == 0 { 0.0 } else { self.cdf[idx - 1] };
        (self.cdf[idx] - prev).max(1e-6)
    }
}

/// Exact analytical ray intersection against AreaRect and AreaDisk lights (front-emitting side only).
/// Returns `(light_idx, t, radiance, solid_angle_pdf)` for the closest hit strictly before `max_t`.
pub(crate) fn intersect_area_lights(scene: &Scene, ray: &Ray, max_t: f32, primary: bool) -> Option<(usize, f32, Vec3, f32)> {
    let mut best: Option<(usize, f32, Vec3, f32)> = None;
    let mut best_t = max_t;
    for (li, light) in scene.lights.iter().enumerate() {
        if primary && !light.visible_camera { continue; }
        match light.kind {
            LightKind::AreaRect { size_x, size_y, spread_rad } => {
                let (lr, lu, ln) = light.area_frame();
                let denom = ray.dir.dot(ln);
                // Emitting side faces +ln, so an incoming ray hits the front when ray.dir . ln < 0
                let cos_l = -denom;
                if cos_l <= 1e-5 { continue; }
                let t = (light.pos - ray.origin).dot(ln) / denom;
                if t <= ray.t_min || t >= best_t + (if light.mesh_emitter { 1e-5 * best_t.min(100.0) } else { 0.0 }) { continue; }
                let p = ray.at(t) - light.pos;
                let u = p.dot(lr);
                let v = p.dot(lu);
                let hx = (0.5 * size_x).max(1e-6);
                let hy = (0.5 * size_y).max(1e-6);
                if u.abs() <= hx && v.abs() <= hy {
                    let area = (size_x * size_y).max(1e-6);
                    let pdf_sa = (t * t) / (area * cos_l);
                    let shape = light.eval_rect_shaping(spread_rad, u / hx, v / hy, cos_l);
                    best_t = t;
                    best = Some((li, t, light.emitted_radiance(-ray.dir, &scene.textures) * shape, pdf_sa.max(1e-6)));
                }
            }
            LightKind::AreaDisk { radius, spread_rad } => {
                let (lr, lu, ln) = light.area_frame();
                let denom = ray.dir.dot(ln);
                let cos_l = -denom;
                if cos_l <= 1e-5 { continue; }
                let t = (light.pos - ray.origin).dot(ln) / denom;
                if t <= ray.t_min || t >= best_t { continue; }
                let p = ray.at(t) - light.pos;
                let u = p.dot(lr);
                let v = p.dot(lu);
                let r2 = u * u + v * v;
                if r2 <= radius * radius {
                    let area = (PI * radius * radius).max(1e-6);
                    let pdf_sa = (t * t) / (area * cos_l);
                    let shape = light.eval_disk_shaping(spread_rad, r2.sqrt() / radius.max(1e-6), cos_l);
                    best_t = t;
                    best = Some((li, t, light.radiance() * shape, pdf_sa.max(1e-6)));
                }
            }
            _ => {}
        }
    }
    best
}

pub(crate) struct LightSample {
    pub(crate) wi: Vec3,
    pub(crate) dist: f32,
    pub(crate) radiance: Vec3,
    pub(crate) pdf: f32,
    is_delta: bool,
}

pub(crate) fn sample_single_light(light: &Light, textures: &[jolteon_ir::Texture2D], pos: Vec3, u: Vec2) -> Option<LightSample> {
    match light.kind {
        LightKind::Sun { angular_diameter_rad } => {
            let dir = (-light.dir).normalize();
            let r_cone = (angular_diameter_rad * 0.5).sin().max(1e-4);
            let d_disk = concentric_disk(u) * r_cone;
            let onb = jolteon_ir::Onb::from_normal(dir);
            let wi = (dir + onb.t * d_disk.x + onb.b * d_disk.y).normalize();
            Some(LightSample {
                wi,
                dist: 1e6,
                radiance: light.color * light.power,
                pdf: 1.0,
                is_delta: true,
            })
        }
        LightKind::Point { radius } => {
            let mut lp = light.pos;
            if radius > 1e-4 {
                lp += crate::sampler::sample_uniform_sphere(u) * radius;
            }
            let to_l = lp - pos;
            let dist2 = to_l.len_sq().max(1e-6);
            let dist = dist2.sqrt();
            Some(LightSample {
                wi: to_l * (1.0 / dist),
                dist,
                radiance: light.radiance() / (dist2 + light.falloff_smooth),
                pdf: 1.0,
                is_delta: true,
            })
        }
        LightKind::Spot { radius, outer_angle_rad, blend } => {
            let mut lp = light.pos;
            if radius > 1e-4 {
                lp += crate::sampler::sample_uniform_sphere(u) * radius;
            }
            let to_l = lp - pos;
            let dist2 = to_l.len_sq().max(1e-6);
            let dist = dist2.sqrt();
            let wi = to_l * (1.0 / dist);
            let cos_s = (-wi).dot(light.dir.normalize());
            let cos_o = (outer_angle_rad * 0.5).cos();
            let cos_i = (outer_angle_rad * 0.5 * (1.0 - blend.clamp(0.0, 0.99))).cos();
            let falloff = ((cos_s - cos_o) / (cos_i - cos_o).max(1e-4)).clamp(0.0, 1.0);
            if falloff <= 0.0 { return None; }
            Some(LightSample {
                wi,
                dist,
                radiance: (light.radiance() / (dist2 + light.falloff_smooth)) * (falloff * falloff),
                pdf: 1.0,
                is_delta: true,
            })
        }
        LightKind::AreaRect { size_x, size_y, spread_rad } => {
            let (lr, lu, ln) = light.area_frame();
            let u_norm = 2.0 * u.x - 1.0;
            let v_norm = 2.0 * u.y - 1.0;
            let lp = light.pos + lr * (0.5 * u_norm * size_x) + lu * (0.5 * v_norm * size_y);
            let to_l = lp - pos;
            let dist2 = to_l.len_sq().max(1e-6);
            let dist = dist2.sqrt();
            let wi = to_l * (1.0 / dist);
            let cos_l = (-wi).dot(ln);
            if cos_l <= 1e-5 { return None; }
            let shape = light.eval_rect_shaping(spread_rad, u_norm, v_norm, cos_l);
            if shape <= 1e-6 { return None; }
            let area = (size_x * size_y).max(1e-6);
            let pdf = dist2 / (area * cos_l);
            Some(LightSample {
                wi,
                dist,
                radiance: light.emitted_radiance(-wi, textures) * (shape * dist2 / (dist2 + light.falloff_smooth)),
                pdf: pdf.max(1e-6),
                is_delta: false,
            })
        }
        LightKind::AreaDisk { radius, spread_rad } => {
            let (lr, lu, ln) = light.area_frame();
            let unit_d = concentric_disk(u);
            let d = unit_d * radius;
            let lp = light.pos + lr * d.x + lu * d.y;
            let to_l = lp - pos;
            let dist2 = to_l.len_sq().max(1e-6);
            let dist = dist2.sqrt();
            let wi = to_l * (1.0 / dist);
            let cos_l = (-wi).dot(ln);
            if cos_l <= 1e-5 { return None; }
            let shape = light.eval_disk_shaping(spread_rad, unit_d.len(), cos_l);
            if shape <= 1e-6 { return None; }
            let area = (PI * radius * radius).max(1e-6);
            let pdf = dist2 / (area * cos_l);
            Some(LightSample {
                wi,
                dist,
                radiance: light.radiance() * (shape * dist2 / (dist2 + light.falloff_smooth)),
                pdf: pdf.max(1e-6),
                is_delta: false,
            })
        }
    }
}

#[inline(always)]
fn ray_intersects_aabb(origin: Vec3, dir: Vec3, max_t: f32, aabb: jolteon_ir::Aabb) -> bool {
    if !aabb.is_valid() {
        return false;
    }
    let inv_x = if dir.x.abs() > 1e-12 { 1.0 / dir.x } else { 1e12_f32.copysign(dir.x) };
    let inv_y = if dir.y.abs() > 1e-12 { 1.0 / dir.y } else { 1e12_f32.copysign(dir.y) };
    let inv_z = if dir.z.abs() > 1e-12 { 1.0 / dir.z } else { 1e12_f32.copysign(dir.z) };
    let tx0 = (aabb.min.x - origin.x) * inv_x;
    let tx1 = (aabb.max.x - origin.x) * inv_x;
    let ty0 = (aabb.min.y - origin.y) * inv_y;
    let ty1 = (aabb.max.y - origin.y) * inv_y;
    let tz0 = (aabb.min.z - origin.z) * inv_z;
    let tz1 = (aabb.max.z - origin.z) * inv_z;
    let enter = tx0.min(tx1).max(ty0.min(ty1)).max(tz0.min(tz1)).max(1e-4);
    let exit = tx0.max(tx1).min(ty0.max(ty1)).min(tz0.max(tz1)).min(max_t);
    enter <= exit
}

fn compute_shadow_passthrough_aabb(scene: &Scene) -> jolteon_ir::Aabb {
    let mut b = jolteon_ir::Aabb::EMPTY;
    for (oi, obj) in scene.objects.iter().enumerate() {
        if !obj.visible {
            continue;
        }
        let is_collimated = obj
            .material_override
            .and_then(|mid| scene.materials.get(mid as usize))
            .is_some_and(|m| m.detail.is_collimated())
            || scene.meshes.get(obj.mesh_idx).is_some_and(|mesh| {
                mesh.tri_materials.iter().any(|&mid| {
                    scene.materials.get(mid as usize).is_some_and(|m| m.detail.is_collimated())
                })
            });
        if !obj.casts_shadow
            || is_collimated
            || scene.lights.iter().any(|l| {
                l.shadow_link_mask != u32::MAX && (l.shadow_link_mask & obj.shadow_link_bits) == 0
            })
        {
            b.grow_aabb(scene.object_bounds(oi));
        }
    }
    if b.is_valid() {
        b.min -= Vec3::splat(2e-4);
        b.max += Vec3::splat(2e-4);
    }
    b
}

/// Fast shadow transmittance: uses instant early-exit `intersect_occluded` when scene has no glass/alpha-mask
/// (or when the shadow ray misses the tight `passthrough_aabb` of collimated / non-shadow-casting objects);
/// steps cleanly through `LOBE_ALPHA_MASK` cutouts, collimated holograms, and transmissive glass attenuation.
#[inline]
pub(crate) fn trace_shadow_transmittance(
    scene: &Scene,
    bvh: &SceneBvh,
    has_transmissive: bool,
    has_alpha_mask: bool,
    probe: Option<&FocusProbe>,
    origin: Vec3,
    dir: Vec3,
    max_t: f32,
) -> Vec3 {
    trace_shadow_transmittance_aabb(
        scene,
        bvh,
        has_transmissive,
        has_alpha_mask,
        compute_shadow_passthrough_aabb(scene),
        probe,
        origin,
        dir,
        max_t,
        u32::MAX,
    )
}

#[inline]
#[allow(clippy::too_many_arguments)]
fn trace_shadow_transmittance_aabb(
    scene: &Scene,
    bvh: &SceneBvh,
    has_transmissive: bool,
    has_real_alpha_mask: bool,
    passthrough_aabb: jolteon_ir::Aabb,
    probe: Option<&FocusProbe>,
    origin: Vec3,
    dir: Vec3,
    max_t: f32,
    shadow_link_mask: u32,
) -> Vec3 {
    if !has_transmissive
        && !has_real_alpha_mask
        && shadow_link_mask == u32::MAX
        && !ray_intersects_aabb(origin, dir, max_t - 1e-4, passthrough_aabb)
    {
        let ray = Ray::new(origin, dir, 1e-4, max_t - 1e-4);
        let occluded = bvh.intersect_occluded(&ray);
        if occluded {
            // Only the probe asks which triangle blocked the light; the result is unchanged.
            if let Some(p) = probe.filter(|p| !p.lit.get()) {
                if let Some(h) = bvh.intersect_closest(&ray) {
                    p.note(h.tri_idx, 1);
                }
            }
        }
        return if occluded { Vec3::ZERO } else { Vec3::ONE };
    }
    let mut o = origin;
    let mut rem = max_t;
    let mut trans = Vec3::ONE;
    for _ in 0..8 {
        let ray = Ray::new(o, dir, 1e-4, rem - 1e-4);
        let Some(hit) = bvh.intersect_closest(&ray) else {
            return trans;
        };
        if let Some(p) = probe {
            p.note(hit.tri_idx, 1);
        }
        let tri = &bvh.tris[hit.tri_idx as usize];
        let obj = &scene.objects[tri.obj_idx as usize];
        let mat = &scene.materials[tri.mat_idx as usize];
        if !obj.casts_shadow
            || (shadow_link_mask != u32::MAX && (shadow_link_mask & obj.shadow_link_bits) == 0)
            || mat.detail.is_collimated()
            || (has_real_alpha_mask && !passes_alpha_mask(scene, tri, hit.u, hit.v))
        {
            o = ray.at(hit.t) + dir * 2e-4;
            rem -= hit.t + 2e-4;
            if rem <= 1e-4 { return trans; }
            continue;
        }
        if has_transmissive && (mat.pbr.flags & LOBE_TRANSMISSION) != 0 && mat.pbr.transmission_weight > 0.3 {
            // Smooth refractive caustic casters block straight-line shadows (MNEE resolves the exact bent path)
            if (mat.pbr.flags & LOBE_CAUSTIC_CASTER) != 0 && mat.pbr.specular_roughness <= 0.15 {
                return Vec3::ZERO;
            }
            let atten = Vec3::from_array(mat.pbr.transmission_color) * (0.88 * mat.pbr.transmission_weight);
            trans *= atten;
            if trans.max_elem() < 0.02 { return Vec3::ZERO; }
            o = ray.at(hit.t) + dir * 2e-4;
            rem -= hit.t + 2e-4;
            if rem <= 1e-4 { return trans; }
        } else {
            return Vec3::ZERO;
        }
    }
    Vec3::ZERO
}

/// Generate camera ray with sub-pixel jitter and optional Shirley-Chiu thin-lens DoF.
fn generate_camera_ray(
    cam: &Camera,
    px: u32,
    py: u32,
    w: u32,
    h: u32,
    u_pix: Vec2,
    u_lens: Vec2,
    r: Vec3,
    u: Vec3,
    f: Vec3,
    half_w: f32,
    half_h: f32,
) -> Ray {
    let aspect = w as f32 / h.max(1) as f32;
    let sx = (px as f32 + u_pix.x) / w as f32;
    let sy = (py as f32 + u_pix.y) / h as f32;
    let ndc_x = 2.0 * sx - 1.0 + 2.0 * cam.shift_x;
    let ndc_y = 1.0 - 2.0 * sy + 2.0 * cam.shift_y;

    match cam.projection {
        CameraProjection::Orthographic { ortho_scale } => {
            let hw = ortho_scale * 0.5;
            let hh = hw / aspect.max(0.01);
            let origin = cam.pos + r * (ndc_x * hw) + u * (ndc_y * hh);
            Ray::new(origin, f, cam.z_near, cam.z_far)
        }
        CameraProjection::Perspective => {
            let mut dir = (f + r * (ndc_x * half_w) + u * (ndc_y * half_h)).normalize();
            let mut origin = cam.pos;
            let aperture_r = cam.aperture_radius();
            if aperture_r > 0.0 {
                let mut disk = if cam.aperture_blades >= 3 {
                    // Choose an equal-area triangle, then sample its interior uniformly.
                    let blades = cam.aperture_blades as f32;
                    let sector = u_lens.x * blades;
                    let step = std::f32::consts::TAU / blades;
                    let angle = cam.aperture_rotation + (sector.floor() - 0.5) * step;
                    let vertex = |a: f32| Vec2::new(a.cos(), a.sin());
                    (vertex(angle) * (1.0 - u_lens.y) + vertex(angle + step) * u_lens.y)
                        * sector.fract().sqrt()
                } else {
                    concentric_disk(u_lens)
                } * aperture_r;
                disk.x /= cam.aperture_ratio.max(0.01);
                let focus_t = cam.focus_distance / dir.dot(f).max(0.05);
                let focus_pt = origin + dir * focus_t;
                origin += r * disk.x + u * disk.y;
                dir = (focus_pt - origin).normalize();
            }
            Ray::new(origin, dir, cam.z_near, cam.z_far)
        }
    }
}

/// Render using Cycles-Lite Path Tracing Mode (`BVH4`+WiVe+Woop + `ZSobol` + Light Tree + MIS + Adaptive).
pub fn render_path_cycles(scene: &Scene, bvh: &SceneBvh, env: &BakedEnv, cfg: &RenderConfig) -> RenderBuffers {
    render_path_cycles_with_mode(scene, bvh, env, cfg, MisMode::FullMis)
}

/// Path-traced radiance along arbitrary rays, sharing the renderer's light sampling and BSDFs.
/// Used by the `incident()` meter to gather bounce light at a receptor.
pub struct RadianceProbe<'a> {
    scene: &'a Scene,
    bvh: &'a SceneBvh,
    env: &'a BakedEnv,
    cfg: &'a RenderConfig,
    light_sampler: LightSampler,
    has_transmissive: bool,
    has_alpha_mask: bool,
    passthrough_aabb: jolteon_ir::Aabb,
}

impl<'a> RadianceProbe<'a> {
    pub fn new(scene: &'a Scene, bvh: &'a SceneBvh, env: &'a BakedEnv, cfg: &'a RenderConfig) -> Self {
        let has_transmissive = scene
            .materials
            .iter()
            .any(|m| (m.pbr.flags & LOBE_TRANSMISSION) != 0 && m.pbr.transmission_weight > 0.3);
        let has_alpha_mask = scene
            .materials
            .iter()
            .any(|m| (m.pbr.flags & LOBE_ALPHA_MASK) != 0);
        let passthrough_aabb = compute_shadow_passthrough_aabb(scene);
        Self { scene, bvh, env, cfg, light_sampler: LightSampler::build(&scene.lights), has_transmissive, has_alpha_mask, passthrough_aabb }
    }

    pub fn has_transmissive(&self) -> bool { self.has_transmissive }
    pub fn has_alpha_mask(&self) -> bool { self.has_alpha_mask || self.passthrough_aabb.is_valid() }

    /// Radiance arriving back along `ray` (sample `index` of a `2^log2_n` sequence).
    pub fn radiance(&self, ray: Ray, index: u32, log2_n: u32) -> Vec3 {
        let mut sampler = ZSobolSampler::new(0, 0, index, log2_n.min(12), self.cfg.seed);
        let mut l_energy = vec![0.0f64; self.scene.lights.len()];
        let (mut e_energy, mut sh_hits, mut sh_tests) = (0.0f64, 0u64, 0u64);
        let mut lg_unused = [Vec3::ZERO; jolteon_ir::MAX_LIGHT_GROUPS];
        let (rad, _, _) = trace_path(
            self.scene, self.bvh, self.env, &self.light_sampler, self.has_transmissive, self.has_alpha_mask, self.passthrough_aabb,
            ray, &mut sampler, self.cfg, MisMode::FullMis, &mut l_energy, &mut e_energy, &mut sh_hits, &mut sh_tests, None, 0.0, None, &[], &mut lg_unused,
        );
        if rad.is_finite() { rad.max(Vec3::ZERO) } else { Vec3::ZERO }
    }
}

/// Render Cycles-Lite Path Tracing with explicit MIS strategy (used by Veach MIS verification suite).
pub fn render_path_cycles_with_mode(
    scene: &Scene,
    bvh: &SceneBvh,
    env: &BakedEnv,
    cfg: &RenderConfig,
    mis_mode: MisMode,
) -> RenderBuffers {
    if let Some(spec) = scene.focus.as_ref().filter(|f| f.context_spp < cfg.spp.max(1)) {
        return render_path_cycles_focused(scene, bvh, env, cfg, mis_mode, spec);
    }
    let w = cfg.width as usize;
    let h = cfg.height as usize;
    let aspect = w as f32 / h.max(1) as f32;
    let mut buf = RenderBuffers::new(cfg.width, cfg.height, scene.lights.len());
    let (cam_r, cam_u, cam_f) = scene.camera.basis();
    let half_h = (scene.camera.fov_y_deg * 0.5 * PI / 180.0).tan();
    let half_w = half_h * aspect;

    let spp = cfg.spp.max(1);
    let log2_spp = (spp.next_power_of_two().trailing_zeros()).min(12);
    let has_aperture = scene.camera.aperture_radius() > 0.0;
    // Samples across the lens can still discover an occluder after a flat first batch.
    let first_checkpoint = if has_aperture { 16 } else { 8 };
    let light_sampler = LightSampler::build(&scene.lights);
    let has_transmissive = scene
        .materials
        .iter()
        .any(|m| (m.pbr.flags & LOBE_TRANSMISSION) != 0 && m.pbr.transmission_weight > 0.3);
    let has_alpha_mask = scene
        .materials
        .iter()
        .any(|m| (m.pbr.flags & LOBE_ALPHA_MASK) != 0);
    let passthrough_aabb = compute_shadow_passthrough_aabb(scene);
    let (lg_names, lg_map) = scene.resolve_light_groups(cfg.output_light_groups);
    let num_lg = lg_names.len();
    if num_lg > 0 {
        buf.alloc_light_groups(lg_names);
    }

    // Morton-ordered 16×16 tiles for L1 cache coherence
    let tx_cnt = (w + PT_TILE - 1) / PT_TILE;
    let ty_cnt = (h + PT_TILE - 1) / PT_TILE;
    let mut tile_coords: Vec<(usize, usize)> = Vec::with_capacity(tx_cnt * ty_cnt);
    for ty in 0..ty_cnt {
        for tx in 0..tx_cnt {
            tile_coords.push((tx, ty));
        }
    }
    tile_coords.sort_by_key(|&(tx, ty)| morton2d(tx as u32, ty as u32));

    use std::sync::Mutex;
    use crate::sampler::PixelPlane;
    let albedo_plane = PixelPlane::new(&mut buf.albedo);
    let alpha_plane = PixelPlane::new(&mut buf.alpha);
    let beauty_plane = PixelPlane::new(&mut buf.beauty);
    let bypass_denoise_plane = PixelPlane::new(&mut buf.bypass_denoise);
    let depth_plane = PixelPlane::new(&mut buf.depth);
    let normal_plane = PixelPlane::new(&mut buf.normal);
    let obj_id_plane = PixelPlane::new(&mut buf.obj_id);
    let mat_id_plane = PixelPlane::new(&mut buf.mat_id);
    let roughness_plane = PixelPlane::new(&mut buf.roughness);
    let variance_plane = PixelPlane::new(&mut buf.variance);
    let lg_planes: Vec<PixelPlane<Vec3>> = buf
        .light_groups
        .iter_mut()
        .map(|g| PixelPlane::new(g))
        .collect();
    let tile_stats = Mutex::new(Vec::<(Vec<f64>, f64, u64, u64, Vec<f32>, u64)>::new());

    parallel_for_chunks(tile_coords.len(), |ti| {
        let (tx, ty) = tile_coords[ti];
        let x0 = tx * PT_TILE;
        let y0 = ty * PT_TILE;
        let x1 = (x0 + PT_TILE).min(w);
        let y1 = (y0 + PT_TILE).min(h);

        let mut l_energy = vec![0.0f64; scene.lights.len()];
        let mut e_energy = 0.0f64;
        let mut sh_hits = 0u64;
        let mut sh_tests = 0u64;
        let mut tile_errs = Vec::with_capacity((x1 - x0) * (y1 - y0));
        let mut tile_conv = 0u64;

        for py in y0..y1 {
            // SAFETY: Tile bounds assign disjoint row segments to workers until this pass joins.
            let start = py * w + x0;
            let len = x1 - x0;
            let albedo = unsafe { albedo_plane.span(start, len) };
            let alpha = unsafe { alpha_plane.span(start, len) };
            let beauty = unsafe { beauty_plane.span(start, len) };
            let bypass_denoise = unsafe { bypass_denoise_plane.span(start, len) };
            let depth = unsafe { depth_plane.span(start, len) };
            let normal = unsafe { normal_plane.span(start, len) };
            let obj_id = unsafe { obj_id_plane.span(start, len) };
            let mat_id = unsafe { mat_id_plane.span(start, len) };
            let roughness = unsafe { roughness_plane.span(start, len) };
            let variance = unsafe { variance_plane.span(start, len) };
            for px in x0..x1 {
                let column = px - x0;
                let mut samples = PixelSamples::default();
                let mut alpha_acc = 0.0f32;
                let mut lg_sum = [Vec3::ZERO; jolteon_ir::MAX_LIGHT_GROUPS];
                let mut probe_cache = PrimaryProbeCache::default();
                let ign_base = (52.982_918_9_f32
                    * (0.067_110_56_f32 * px as f32 + 0.005_837_15_f32 * py as f32).fract())
                .fract();

                for s in 0..spp {
                    let mut sampler = ZSobolSampler::new(px as u32, py as u32, s, log2_spp, cfg.seed);
                    let u_pix = if spp == 1 { Vec2::new(0.5, 0.5) } else { sampler.next_2d() };
                    let u_lens = sampler.lens_sample(has_aperture);
                    let ray = generate_camera_ray(
                        &scene.camera, px as u32, py as u32, cfg.width, cfg.height,
                        u_pix, u_lens, cam_r, cam_u, cam_f, half_w, half_h,
                    );
                    let probe_phi = TAU * (ign_base + s as f32 * 0.618_033_99_f32).fract();

                    let mut lg_sample = [Vec3::ZERO; jolteon_ir::MAX_LIGHT_GROUPS];
                    let (rad, alpha, primary_info) = trace_path(
                        scene, bvh, env, &light_sampler, has_transmissive, has_alpha_mask, passthrough_aabb, ray, &mut sampler, cfg, mis_mode,
                        &mut l_energy, &mut e_energy, &mut sh_hits, &mut sh_tests, Some(&mut probe_cache), probe_phi, None, &lg_map, &mut lg_sample,
                    );

                    if s == 0 {
                        if let Some((alb, nrm, dep, oid, mid, rgh, bypass)) = primary_info {
                            albedo[column] = alb;
                            normal[column] = nrm;
                            depth[column] = dep;
                            obj_id[column] = oid;
                            mat_id[column] = mid;
                            roughness[column] = rgh;
                            bypass_denoise[column] = bypass;
                        }
                    }

                    let clean_rad = if rad.is_finite() { rad.max(Vec3::ZERO) } else { Vec3::ZERO };
                    samples.add(clean_rad, primary_info.is_some());
                    if num_lg > 0 {
                        for g in 0..num_lg {
                            let v = lg_sample[g];
                            if v.is_finite() {
                                lg_sum[g] += v.max(Vec3::ZERO);
                            }
                        }
                    }
                    alpha_acc += alpha;
                    if samples.can_stop(cfg.adaptive_threshold, first_checkpoint) {
                        break;
                    }
                }

                beauty[column] = samples.mean;
                if num_lg > 0 {
                    let inv_n = 1.0 / samples.count.max(1) as f32;
                    for (g, plane) in lg_planes.iter().enumerate() {
                        let span = unsafe { plane.span(start, len) };
                        span[column] = lg_sum[g] * inv_n;
                    }
                }
                alpha[column] = (alpha_acc / samples.count as f32).clamp(0.0, 1.0);
                variance[column] = samples.variance_of_mean(samples.luminance_m2);
                let pixel_err = samples.relative_error();
                if cfg.adaptive_threshold <= 0.0 || pixel_err.is_some_and(|error| error < cfg.adaptive_threshold) {
                    tile_conv += 1;
                }
                let report_err = if cfg.dark_field && samples.count >= 2 {
                    let even_mean = samples.even_sum / samples.count.div_ceil(2) as f32;
                    let diff = (samples.mean - even_mean).abs();
                    let se = (3.0 * samples.variance_of_mean(samples.rgb_m2)).sqrt();
                    let sig = (samples.mean.x + samples.mean.y + samples.mean.z).max(0.045);
                    let denoise_atten = match cfg.denoise {
                        jolteon_ir::DenoiseMode::Oidn => 0.18,
                        jolteon_ir::DenoiseMode::Atrous5x5 => 0.32,
                        jolteon_ir::DenoiseMode::Fast3x3 => 0.55,
                        jolteon_ir::DenoiseMode::Off => 1.0,
                    };
                    (se.max(diff.x + diff.y + diff.z) / sig) * denoise_atten
                } else {
                    pixel_err.unwrap_or(1.0)
                };
                tile_errs.push(report_err);
            }
        }
        tile_stats.lock().unwrap().push((l_energy, e_energy, sh_hits, sh_tests, tile_errs, tile_conv));
    });

    let mut all_errs = Vec::with_capacity(w * h);
    let mut total_conv = 0u64;
    for (le, ee, sh, st, errs, conv) in tile_stats.into_inner().unwrap() {
        for (a, b) in buf.light_energy.iter_mut().zip(le) { *a += b as f32; }
        buf.env_energy += ee as f32;
        buf.shadow_hits += sh;
        buf.shadow_tests += st;
        all_errs.extend_from_slice(&errs);
        total_conv += conv;
    }
    if !all_errs.is_empty() {
        all_errs.sort_by(|a, b| a.partial_cmp(b).unwrap_or(std::cmp::Ordering::Equal));
        buf.noise_p95 = all_errs[((all_errs.len() - 1) as f32 * 0.95) as usize];
        buf.converged_pct = 100.0 * (total_conv as f32 / all_errs.len() as f32);
    }

    buf
}

/// Records whether a path touched a focus triangle. Tracing reads the mask but never changes a
/// sample because of it, so a probed sample is bit-identical to an unprobed one.
///
/// `seen` is set when the camera ray hits the focus; `lit` when the first bounce hits it or it
/// blocks a direct-light shadow ray (reflections, colour bleeding and cast shadows). Deeper bounces
/// are ignored: they rarely change what a critic sees, and they would flag scattered pixels.
pub(crate) struct FocusProbe<'a> {
    mask: &'a [bool],
    seen: std::cell::Cell<bool>,
    lit: std::cell::Cell<bool>,
}

impl FocusProbe<'_> {
    #[inline(always)]
    fn hits(&self, tri_idx: u32) -> bool {
        self.mask.get(tri_idx as usize).copied().unwrap_or(false)
    }

    #[inline(always)]
    fn note(&self, tri_idx: u32, bounce: u32) {
        if self.hits(tri_idx) {
            if bounce == 0 { self.seen.set(true) } else { self.lit.set(true) }
        }
    }

    #[inline(always)]
    fn done(&self) -> bool {
        self.seen.get() && self.lit.get()
    }
}

/// Per-BVH-triangle focus mask for `spec`.
pub fn build_focus_mask(scene: &Scene, bvh: &SceneBvh, spec: &FocusSpec) -> Vec<bool> {
    bvh.tris
        .iter()
        .map(|t| {
            let obj = &scene.objects[t.obj_idx as usize];
            spec.selects(&obj.name, &scene.meshes[obj.mesh_idx], t.local_tri_idx as usize)
        })
        .collect()
}

#[derive(Default)]
struct FocusPixel {
    samples: PixelSamples,
    alpha_acc: f32,
    stopped: bool,
    seen: bool,
    lit: bool,
}

/// Question-focused Cycles-Lite path tracing.
///
/// Every pixel takes samples `0..context_spp` with a [`FocusProbe`]. Pixels that saw the focus are
/// dilated by `spec.dilate` (silhouette edges); pixels it lit or shadowed are added as they are.
/// Only those pixels continue with samples `context_spp..spp`. Samples are seeded by (pixel,
/// sample index, seed, total spp), so focus pixels match a uniform `spp` render bit for bit (before
/// denoising) and the rest hold the first `context_spp` samples of the same sequence.
fn render_path_cycles_focused(
    scene: &Scene,
    bvh: &SceneBvh,
    env: &BakedEnv,
    cfg: &RenderConfig,
    mis_mode: MisMode,
    spec: &FocusSpec,
) -> RenderBuffers {
    use std::sync::Mutex;
    let w = cfg.width as usize;
    let h = cfg.height as usize;
    let n = w * h;
    let aspect = w as f32 / h.max(1) as f32;
    let mut buf = RenderBuffers::new(cfg.width, cfg.height, scene.lights.len());
    let (cam_r, cam_u, cam_f) = scene.camera.basis();
    let half_h = (scene.camera.fov_y_deg * 0.5 * PI / 180.0).tan();
    let half_w = half_h * aspect;

    let spp = cfg.spp.max(1);
    let context_spp = spec.context_spp.clamp(1, spp);
    let log2_spp = (spp.next_power_of_two().trailing_zeros()).min(12);
    let has_aperture = scene.camera.aperture_radius() > 0.0;
    let first_checkpoint = if has_aperture { 16 } else { 8 };
    let light_sampler = LightSampler::build(&scene.lights);
    let has_transmissive = scene
        .materials
        .iter()
        .any(|m| (m.pbr.flags & LOBE_TRANSMISSION) != 0 && m.pbr.transmission_weight > 0.3);
    let has_alpha_mask = scene
        .materials
        .iter()
        .any(|m| (m.pbr.flags & LOBE_ALPHA_MASK) != 0);
    let passthrough_aabb = compute_shadow_passthrough_aabb(scene);
    let mask = build_focus_mask(scene, bvh, spec);
    let focus_tris = mask.iter().filter(|&&m| m).count() as u32;

    let mut pixels: Vec<FocusPixel> = (0..n).map(|_| FocusPixel::default()).collect();
    let px_ptr = pixels.as_mut_ptr() as usize;
    let albedo_ptr = buf.albedo.as_mut_ptr() as usize;
    let normal_ptr = buf.normal.as_mut_ptr() as usize;
    let depth_ptr = buf.depth.as_mut_ptr() as usize;
    let obj_ptr = buf.obj_id.as_mut_ptr() as usize;
    let mat_ptr = buf.mat_id.as_mut_ptr() as usize;
    let rough_ptr = buf.roughness.as_mut_ptr() as usize;
    let bypass_ptr = buf.bypass_denoise.as_mut_ptr() as usize;
    let stats = Mutex::new((vec![0.0f64; scene.lights.len()], 0.0f64, 0u64, 0u64));

    // Run samples `range` for pixel `i`; the probe is only passed while it can still learn something.
    let run = |i: usize, range: std::ops::Range<u32>, probing: bool, l_e: &mut [f64], e_e: &mut f64, sh_h: &mut u64, sh_t: &mut u64| {
        // SAFETY: every pixel index is visited by exactly one worker per pass.
        let px_state = unsafe { &mut *(px_ptr as *mut FocusPixel).add(i) };
        let (px, py) = (i % w, i / w);
        let probe = FocusProbe { mask: &mask, seen: std::cell::Cell::new(false), lit: std::cell::Cell::new(false) };
        let mut probe_cache = PrimaryProbeCache::default();
        let ign_base = (52.982_918_9_f32
            * (0.067_110_56_f32 * px as f32 + 0.005_837_15_f32 * py as f32).fract())
        .fract();
        for s in range {
            let mut sampler = ZSobolSampler::new(px as u32, py as u32, s, log2_spp, cfg.seed);
            let u_pix = if spp == 1 { Vec2::new(0.5, 0.5) } else { sampler.next_2d() };
            let u_lens = sampler.lens_sample(has_aperture);
            let ray = generate_camera_ray(
                &scene.camera, px as u32, py as u32, cfg.width, cfg.height,
                u_pix, u_lens, cam_r, cam_u, cam_f, half_w, half_h,
            );
            let probe_phi = TAU * (ign_base + s as f32 * 0.618_033_99_f32).fract();
            let probe_ref = (probing && !probe.done()).then_some(&probe);
            let mut lg_unused = [Vec3::ZERO; jolteon_ir::MAX_LIGHT_GROUPS];
            let (rad, alpha, primary_info) = trace_path(
                scene, bvh, env, &light_sampler, has_transmissive, has_alpha_mask, passthrough_aabb, ray, &mut sampler, cfg, mis_mode,
                l_e, e_e, sh_h, sh_t, Some(&mut probe_cache), probe_phi, probe_ref, &[], &mut lg_unused,
            );
            if s == 0 {
                if let Some((alb, nrm, dep, oid, mid, rgh, bypass)) = primary_info {
                    // SAFETY: as above, pixel `i` belongs to this worker.
                    unsafe {
                        *(albedo_ptr as *mut Vec3).add(i) = alb;
                        *(normal_ptr as *mut Vec3).add(i) = nrm;
                        *(depth_ptr as *mut f32).add(i) = dep;
                        *(obj_ptr as *mut u32).add(i) = oid;
                        *(mat_ptr as *mut u32).add(i) = mid;
                        *(rough_ptr as *mut f32).add(i) = rgh;
                        *(bypass_ptr as *mut bool).add(i) = bypass;
                    }
                }
            }
            let clean_rad = if rad.is_finite() { rad.max(Vec3::ZERO) } else { Vec3::ZERO };
            px_state.samples.add(clean_rad, primary_info.is_some());
            px_state.alpha_acc += alpha;
            if px_state.samples.can_stop(cfg.adaptive_threshold, first_checkpoint) {
                px_state.stopped = true;
                break;
            }
        }
        px_state.seen |= probe.seen.get();
        px_state.lit |= probe.lit.get();
    };

    // Pass 1: context samples everywhere, with the probe.
    const ROWS_PER_JOB: usize = 1;
    parallel_for_chunks(h.div_ceil(ROWS_PER_JOB), |job| {
        let (mut l_e, mut e_e, mut sh_h, mut sh_t) = (vec![0.0f64; scene.lights.len()], 0.0f64, 0u64, 0u64);
        for py in job * ROWS_PER_JOB..((job + 1) * ROWS_PER_JOB).min(h) {
            for px in 0..w {
                run(py * w + px, 0..context_spp, true, &mut l_e, &mut e_e, &mut sh_h, &mut sh_t);
            }
        }
        let mut st = stats.lock().unwrap();
        for (a, b) in st.0.iter_mut().zip(&l_e) { *a += b; }
        st.1 += e_e; st.2 += sh_h; st.3 += sh_t;
    });

    // Grow the pixels that saw the focus by `dilate` (square neighbourhood, separable), to catch
    // silhouette edges the context samples missed; then add the pixels it lights or shadows.
    let touched: Vec<bool> = pixels.iter().map(|p| p.seen).collect();
    let touched_pixels = pixels.iter().filter(|p| p.seen || p.lit).count() as u32;
    let r = spec.dilate as usize;
    let mut row_grown = touched.clone();
    if r > 0 {
        for y in 0..h {
            for x in 0..w {
                if touched[y * w + x] {
                    for xx in x.saturating_sub(r)..=(x + r).min(w - 1) { row_grown[y * w + xx] = true; }
                }
            }
        }
    }
    let mut grown = row_grown.clone();
    if r > 0 {
        for y in 0..h {
            for x in 0..w {
                if row_grown[y * w + x] {
                    for yy in y.saturating_sub(r)..=(y + r).min(h - 1) { grown[yy * w + x] = true; }
                }
            }
        }
    }
    for (g, p) in grown.iter_mut().zip(&pixels) {
        *g |= p.lit;
    }
    buf.focus_mask = pixels
        .iter()
        .zip(&grown)
        .map(|(p, &g)| {
            let mut m = 0;
            if p.seen { m |= crate::postfx::FOCUS_SEEN; }
            if p.lit { m |= crate::postfx::FOCUS_LIT; }
            if g && m == 0 { m |= crate::postfx::FOCUS_GROWN; }
            m
        })
        .collect();
    let focus_list: Vec<usize> = (0..n).filter(|&i| grown[i] && !pixels[i].stopped).collect();

    // Pass 2: the remaining samples, only where the focus was seen.
    parallel_for_chunks(focus_list.len().div_ceil(64), |job| {
        let (mut l_e, mut e_e, mut sh_h, mut sh_t) = (vec![0.0f64; scene.lights.len()], 0.0f64, 0u64, 0u64);
        for &i in &focus_list[job * 64..((job + 1) * 64).min(focus_list.len())] {
            run(i, context_spp..spp, false, &mut l_e, &mut e_e, &mut sh_h, &mut sh_t);
        }
        let mut st = stats.lock().unwrap();
        for (a, b) in st.0.iter_mut().zip(&l_e) { *a += b; }
        st.1 += e_e; st.2 += sh_h; st.3 += sh_t;
    });

    let (le, ee, sh, stt) = stats.into_inner().unwrap();
    for (a, b) in buf.light_energy.iter_mut().zip(le) { *a += b as f32; }
    buf.env_energy += ee as f32;
    buf.shadow_hits += sh;
    buf.shadow_tests += stt;

    let mut errs = Vec::with_capacity(n);
    let mut conv = 0u64;
    let mut samples_taken = 0u64;
    for (i, p) in pixels.iter().enumerate() {
        buf.beauty[i] = p.samples.mean;
        buf.alpha[i] = (p.alpha_acc / p.samples.count.max(1) as f32).clamp(0.0, 1.0);
        buf.variance[i] = p.samples.variance_of_mean(p.samples.luminance_m2);
        samples_taken += p.samples.count as u64;
        let err = p.samples.relative_error();
        if cfg.adaptive_threshold <= 0.0 || err.is_some_and(|e| e < cfg.adaptive_threshold) {
            conv += 1;
        }
        errs.push(err.unwrap_or(1.0));
    }
    if !errs.is_empty() {
        errs.sort_by(|a, b| a.partial_cmp(b).unwrap_or(std::cmp::Ordering::Equal));
        buf.noise_p95 = errs[((errs.len() - 1) as f32 * 0.95) as usize];
        buf.converged_pct = 100.0 * (conv as f32 / errs.len() as f32);
    }
    buf.focus = Some(FocusReport {
        focus_tris,
        touched_pixels,
        focus_pixels: grown.iter().filter(|&&g| g).count() as u32,
        total_pixels: n as u32,
        samples: samples_taken,
        uniform_samples: n as u64 * spp as u64,
    });
    buf
}

/// Render a horizontal scanline band `[y0..y1)` of Cycles-Lite Path Tracing directly into compact band buffers
/// for constant-memory (`<32 MB`) 4K/8K streaming renders.
#[allow(clippy::too_many_arguments)]
pub(crate) fn render_path_cycles_band(
    scene: &Scene,
    bvh: &SceneBvh,
    env: &BakedEnv,
    cfg: &RenderConfig,
    y0: usize,
    y1: usize,
    band_beauty: &mut [Vec3],
    band_alpha: &mut [f32],
    band_obj_id: &mut [u32],
    light_energy: &mut [f64],
    env_energy: &mut f64,
    shadow_hits: &mut u64,
    shadow_tests: &mut u64,
    conv_count: &mut u64,
) {
    let w = cfg.width as usize;
    let h = cfg.height as usize;
    let band_h = y1 - y0;
    let aspect = w as f32 / h.max(1) as f32;
    let (cam_r, cam_u, cam_f) = scene.camera.basis();
    let half_h = (scene.camera.fov_y_deg * 0.5 * PI / 180.0).tan();
    let half_w = half_h * aspect;
    let spp = cfg.spp.max(1);
    let log2_spp = (spp.next_power_of_two().trailing_zeros()).min(12);
    let has_aperture = scene.camera.aperture_radius() > 0.0;
    // Samples across the lens can still discover an occluder after a flat first batch.
    let first_checkpoint = if has_aperture { 16 } else { 8 };
    let light_sampler = LightSampler::build(&scene.lights);
    let has_transmissive = scene
        .materials
        .iter()
        .any(|m| (m.pbr.flags & LOBE_TRANSMISSION) != 0 && m.pbr.transmission_weight > 0.3);
    let has_alpha_mask = scene
        .materials
        .iter()
        .any(|m| (m.pbr.flags & LOBE_ALPHA_MASK) != 0);
    let passthrough_aabb = compute_shadow_passthrough_aabb(scene);

    use std::sync::Mutex;
    let b_ptr = band_beauty.as_mut_ptr() as usize;
    let a_ptr = band_alpha.as_mut_ptr() as usize;
    let o_ptr = band_obj_id.as_mut_ptr() as usize;
    let stats = Mutex::new(Vec::<(Vec<f64>, f64, u64, u64, u64)>::new());

    parallel_for_chunks(band_h, |dy| {
        let py = y0 + dy;
        let row_off = dy * w;
        let b_row = unsafe { std::slice::from_raw_parts_mut((b_ptr as *mut Vec3).add(row_off), w) };
        let a_row = unsafe { std::slice::from_raw_parts_mut((a_ptr as *mut f32).add(row_off), w) };
        let o_row = unsafe { std::slice::from_raw_parts_mut((o_ptr as *mut u32).add(row_off), w) };
        let mut l_e = vec![0.0f64; scene.lights.len()];
        let mut e_e = 0.0f64;
        let mut sh_h = 0u64;
        let mut sh_t = 0u64;
        let mut row_conv = 0u64;

        for px in 0..w {
            let mut samples = PixelSamples::default();
            let mut alpha_acc = 0.0f32;
            let mut oid = 0u32;
            let mut probe_cache = PrimaryProbeCache::default();
            let ign_base = (52.982_918_9_f32
                * (0.067_110_56_f32 * px as f32 + 0.005_837_15_f32 * py as f32).fract())
            .fract();

            for s in 0..spp {
                let mut sampler = ZSobolSampler::new(px as u32, py as u32, s, log2_spp, cfg.seed);
                let u_pix = if spp == 1 { Vec2::new(0.5, 0.5) } else { sampler.next_2d() };
                let u_lens = sampler.lens_sample(has_aperture);
                let ray = generate_camera_ray(
                    &scene.camera, px as u32, py as u32, cfg.width, cfg.height,
                    u_pix, u_lens, cam_r, cam_u, cam_f, half_w, half_h,
                );
                let probe_phi = TAU * (ign_base + s as f32 * 0.618_033_99_f32).fract();
                let mut lg_unused = [Vec3::ZERO; jolteon_ir::MAX_LIGHT_GROUPS];
                let (rad, alpha, primary_info) = trace_path(
                    scene, bvh, env, &light_sampler, has_transmissive, has_alpha_mask, passthrough_aabb, ray, &mut sampler, cfg, MisMode::FullMis,
                    &mut l_e, &mut e_e, &mut sh_h, &mut sh_t, Some(&mut probe_cache), probe_phi, None, &[], &mut lg_unused,
                );
                if s == 0 {
                    if let Some((_, _, _, id, _, _, _)) = primary_info {
                        oid = id;
                    }
                }
                let clean_rad = if rad.is_finite() { rad.max(Vec3::ZERO) } else { Vec3::ZERO };
                samples.add(clean_rad, primary_info.is_some());
                alpha_acc += alpha;
                if samples.can_stop(cfg.adaptive_threshold, first_checkpoint) {
                    break;
                }
            }
            b_row[px] = samples.mean;
            a_row[px] = (alpha_acc / samples.count as f32).clamp(0.0, 1.0);
            o_row[px] = oid;
            if cfg.adaptive_threshold <= 0.0 || samples.relative_error().is_some_and(|error| error < cfg.adaptive_threshold) {
                row_conv += 1;
            }
        }
        stats.lock().unwrap().push((l_e, e_e, sh_h, sh_t, row_conv));
    });

    for (le, ee, sh, st, cv) in stats.into_inner().unwrap() {
        for (a, b) in light_energy.iter_mut().zip(le) { *a += b; }
        *env_energy += ee;
        *shadow_hits += sh;
        *shadow_tests += st;
        *conv_count += cv;
    }
}

#[allow(clippy::too_many_arguments)]
fn trace_path(
    scene: &Scene,
    bvh: &SceneBvh,
    env: &BakedEnv,
    light_sampler: &LightSampler,
    has_transmissive: bool,
    has_alpha_mask: bool,
    passthrough_aabb: jolteon_ir::Aabb,
    ray: Ray,
    sampler: &mut ZSobolSampler,
    cfg: &RenderConfig,
    mis_mode: MisMode,
    l_energy: &mut [f64],
    e_energy: &mut f64,
    sh_hits: &mut u64,
    sh_tests: &mut u64,
    mut probe_cache: Option<&mut PrimaryProbeCache>,
    probe_phi: f32,
    probe: Option<&FocusProbe>,
    lg_map: &[u8],
    lg_out: &mut [Vec3; jolteon_ir::MAX_LIGHT_GROUPS],
) -> (Vec3, f32, Option<(Vec3, Vec3, f32, u32, u32, f32, bool)>) {
    let start = *sampler;
    let mut dispersive_hit = false;
    let mut base_lg = [Vec3::ZERO; jolteon_ir::MAX_LIGHT_GROUPS];
    let (base, alpha, primary) = trace_path_band(
        scene, bvh, env, light_sampler, has_transmissive, has_alpha_mask, passthrough_aabb,
        ray, sampler, cfg, mis_mode, l_energy, e_energy, sh_hits, sh_tests, 0, &mut dispersive_hit,
        probe_cache.as_deref_mut(), probe_phi, probe, lg_map, &mut base_lg,
    );
    let mut rgb = base;
    if !lg_map.is_empty() {
        *lg_out = base_lg;
    }
    if dispersive_hit {
        for (band, &(_, response)) in jolteon_ir::PATH_SPECTRAL_BANDS.iter().enumerate().skip(1) {
            let mut replay = start;
            let mut band_lg = [Vec3::ZERO; jolteon_ir::MAX_LIGHT_GROUPS];
            let radiance = trace_path_band(
                scene, bvh, env, light_sampler, has_transmissive, has_alpha_mask, passthrough_aabb,
                ray, &mut replay, cfg, mis_mode, l_energy, e_energy, sh_hits, sh_tests, band,
                &mut dispersive_hit, probe_cache.as_deref_mut(), probe_phi, probe, lg_map, &mut band_lg,
            ).0;
            rgb += (radiance - base) * response;
            if !lg_map.is_empty() {
                for g in 0..jolteon_ir::MAX_LIGHT_GROUPS {
                    lg_out[g] += (band_lg[g] - base_lg[g]) * response;
                }
            }
        }
    }
    (rgb, alpha, primary)
}

#[allow(clippy::too_many_arguments)]
fn trace_path_band(
    scene: &Scene,
    bvh: &SceneBvh,
    env: &BakedEnv,
    light_sampler: &LightSampler,
    has_transmissive: bool,
    has_alpha_mask: bool,
    passthrough_aabb: jolteon_ir::Aabb,
    mut ray: Ray,
    sampler: &mut ZSobolSampler,
    cfg: &RenderConfig,
    mis_mode: MisMode,
    l_energy: &mut [f64],
    e_energy: &mut f64,
    sh_hits: &mut u64,
    sh_tests: &mut u64,
    band: usize,
    dispersive_hit: &mut bool,
    mut probe_cache: Option<&mut PrimaryProbeCache>,
    probe_phi: f32,
    probe: Option<&FocusProbe>,
    lg_map: &[u8],
    lg_acc: &mut [Vec3; jolteon_ir::MAX_LIGHT_GROUPS],
) -> (Vec3, f32, Option<(Vec3, Vec3, f32, u32, u32, f32, bool)>) {
    let mut radiance = Vec3::ZERO;
    let lg_on = !lg_map.is_empty();
    let lg_idx = |li: usize| -> usize { lg_map.get(li).copied().unwrap_or(0) as usize };
    let mut throughput = Vec3::ONE;
    let mut primary_info = None;
    let mut last_bsdf_pdf = 1.0f32;
    let mut last_was_delta = true;
    let mut last_hit_obj: Option<usize> = None;
    let mut min_rough_clamp = 0.0f32; // Filter Glossy to prevent specular-on-diffuse fireflies
    let m_cand: usize = if scene.lights.len() > 8 { 4 } else { 1 };
    let clamp_indirect = |c: Vec3, bounce: u32| -> Vec3 {
        if let Some(settings) = scene.cycles_sampling {
            settings.clamp(c, bounce)
        } else if bounce > 0 && cfg.indirect_clamp > 0.0 {
            clamp_luminance(c, cfg.indirect_clamp)
        } else {
            c
        }
    };

    let max_bounces = scene.cycles_sampling.map_or(cfg.max_bounces, |s| s.max_bounces);
    let vol_active = scene.volume.is_active();
    let vol_max_d = scene.volume.effective_max_distance();
    let vol_g = scene.volume.clamped_anisotropy();
    let vol_albedo = scene.volume.clamped_color();
    let voxel_vol = scene.voxel_volume.as_deref().filter(|v| v.is_active());
    let has_caustics = scene.materials.iter().any(|m| {
        (m.pbr.flags & LOBE_CAUSTIC_CASTER) != 0
            && m.pbr.transmission_weight > 0.3
            && m.pbr.specular_roughness <= 0.15
    });
    let mut caustic_state = 0u8; // 0 = camera/spec, 1 = hit diffuse receiver, 2 = after caustic caster
    'bounces: for bounce in 0..=max_bounces {
        // Trace one segment; a ray that crosses an analytic area light, camera-hidden studio flag,
        // or collimated Volume-Bragg hologram restarts past it within the same bounce.
        let mut seg_steps = 0u32;
        let mesh_hit = 'segment: loop {
            let mesh_hit = intersect_closest_alpha(scene, bvh, &ray, has_alpha_mask);
            let max_t = mesh_hit.as_ref().map(|h| h.t).unwrap_or(ray.t_max);

            // Intersect analytical AreaRect/AreaDisk lights on secondary BSDF rays so MIS is exact & lossless.
            let area_hit = if !scene.lights.is_empty() {
                intersect_area_lights(scene, &ray, max_t, bounce == 0)
            } else {
                None
            };
            let best_t = area_hit.map(|(_, lt, _, _)| lt).unwrap_or(max_t);

            // Heterogeneous 3D voxel smoke & blackbody fire volume (4x4x4 macro-DDA + Woodcock delta tracking)
            if let Some(vv) = voxel_vol {
                let (vv_hit, vv_emit) = voxel_delta_track_cpu(vv, ray.origin, ray.dir, ray.t_min, best_t, sampler);
                if vv_emit.max_elem() > 1e-6 {
                    let em_c = clamp_indirect(throughput * vv_emit, bounce);
                    radiance += em_c;
                    if lg_on { lg_acc[0] += em_c; }
                }
                if let Some(t_vv) = vv_hit {
                    // Preserve deterministic solid-surface AOV behind semi-transparent smoke/fire
                    // so OIDN cleanAux sees noise-free albedo/normal buffers across the plume.
                    if bounce == 0 && primary_info.is_none() && area_hit.is_none() {
                        if let Some(ref h_bg) = mesh_hit {
                            let tri_bg = &bvh.tris[h_bg.tri_idx as usize];
                            let pos_bg = ray.at(h_bg.t);
                            let (in_bg, uv_bg, tan_bg) = tri_bg.interp_shading(scene, h_bg.u, h_bg.v);
                            let gn_bg = tri_bg.geom_normal();
                            let fr_bg = ray.dir.dot(gn_bg) <= 0.0;
                            let mat_bg = &scene.materials[tri_bg.mat_idx as usize];
                            let vc_bg = tri_bg.interp_color(scene, h_bg.u, h_bg.v);
                            let mut sp_bg = SurfacePoint::resolve_with_bvh_cached_colored(
                                scene, bvh, tri_bg.obj_idx, 0, mat_bg, pos_bg, gn_bg, in_bg, tan_bg, uv_bg, vc_bg, fr_bg,
                                None, probe_phi,
                            );
                            sp_bg.clamp_view_normal((-ray.dir).normalize());
                            let oid_bg = scene.objects[tri_bg.obj_idx as usize].id;
                            primary_info = Some((sp_bg.base_color, sp_bg.shading_n, h_bg.t, oid_bg, tri_bg.mat_idx + 1, sp_bg.roughness, false));
                        }
                    }
                    let p_vol = ray.at(t_vv);
                    throughput *= vv.albedo;
                    let vv_g = vv.anisotropy.clamp(-0.95, 0.95);

                    // Direct NEE inside heterogeneous smoke/fire (with ratio-tracking self-shadowing)
                    if mis_mode != MisMode::BsdfOnly && !scene.lights.is_empty() && light_sampler.total_power > 0.0 {
                        let (li, l_prob) = light_sampler.pick(sampler.next_1d());
                        let u_l = sampler.next_2d();
                        if let Some(ls) = sample_single_light(&scene.lights[li], &scene.textures, p_vol, u_l) {
                            let phase = jolteon_ir::WorldVolume::eval_hg(ray.dir.dot(ls.wi), vv_g);
                            let p_src = (ls.pdf * l_prob).max(1e-8);
                            let unocc = throughput * ls.radiance * (phase / p_src);
                            if unocc.max_elem() > 1e-6 {
                                let tr = trace_shadow_transmittance_aabb(scene, bvh, has_transmissive, has_alpha_mask, passthrough_aabb, probe.filter(|_| bounce == 0), p_vol, ls.wi, ls.dist, scene.lights[li].shadow_link_mask);
                                if tr.max_elem() > 1e-4 {
                                    let vv_tr = voxel_transmittance_cpu(vv, p_vol, ls.wi, 1e-4, ls.dist, sampler);
                                    if vv_tr > 1e-4 {
                                        let v_tr = if vol_active {
                                            (-scene.volume.optical_depth(p_vol, ls.wi, ls.dist.min(vol_max_d))).exp()
                                        } else {
                                            1.0
                                        };
                                        let w_mis = if ls.is_delta || mis_mode == MisMode::NeeOnly {
                                            1.0
                                        } else {
                                            power_heuristic(p_src, phase)
                                        };
                                        let c = clamp_indirect(unocc * tr * (vv_tr * v_tr * w_mis), bounce);
                                        radiance += c;
                                        if lg_on { lg_acc[lg_idx(li)] += c; }
                                        if band == 0 { l_energy[li] += c.luminance() as f64; }
                                    }
                                }
                            }
                        }
                    }

                    if mis_mode != MisMode::BsdfOnly && env.total_weight > 0.0 {
                        let (wi_e, env_rad, env_pdf) = env.sample(sampler.next_2d());
                        let phase = jolteon_ir::WorldVolume::eval_hg(ray.dir.dot(wi_e), vv_g);
                        let unocc = throughput * env_rad * (phase / env_pdf.max(1e-8));
                        if unocc.max_elem() > 1e-6 {
                            let tr = trace_shadow_transmittance_aabb(scene, bvh, has_transmissive, has_alpha_mask, passthrough_aabb, probe.filter(|_| bounce == 0), p_vol, wi_e, 1e6, u32::MAX);
                            if tr.max_elem() > 1e-4 {
                                let vv_tr = voxel_transmittance_cpu(vv, p_vol, wi_e, 1e-4, 1e6, sampler);
                                if vv_tr > 1e-4 {
                                    let v_tr = if vol_active {
                                        (-scene.volume.optical_depth(p_vol, wi_e, vol_max_d)).exp()
                                    } else {
                                        1.0
                                    };
                                    let w_mis = if mis_mode == MisMode::NeeOnly {
                                        1.0
                                    } else {
                                        power_heuristic(env_pdf, phase)
                                    };
                                    let c = clamp_indirect(unocc * tr * (vv_tr * v_tr * w_mis), bounce);
                                    radiance += c;
                                    if lg_on { lg_acc[0] += c; }
                                    if band == 0 { *e_energy += c.luminance() as f64; }
                                }
                            }
                        }
                    }

                    if bounce == max_bounces { break 'bounces; }
                    let old_d = ray.dir;
                    let wi_v = jolteon_ir::WorldVolume::sample_hg(old_d, vv_g, sampler.next_2d());
                    last_bsdf_pdf = jolteon_ir::WorldVolume::eval_hg(old_d.dot(wi_v), vv_g).max(1e-5);
                    last_was_delta = false;
                    last_hit_obj = None;
                    min_rough_clamp = min_rough_clamp.max(0.5);
                    if bounce >= 2 || throughput.max_elem() < 0.95 {
                        let p_survive = throughput.max_elem().clamp(0.05, 0.95);
                        if sampler.next_1d() > p_survive { break 'bounces; }
                        throughput *= 1.0 / p_survive;
                    }
                    ray = Ray::new(p_vol, wi_v, 1e-4, 1e6);
                    continue 'bounces;
                }
            }

            // Physically based world participating media:
            // - Bounce 0: variance-reduced transmittance split (deterministic T on surface + truncated single-scatter NEE)
            // - Bounce >= 1: full free-flight volumetric multi-scattering with Henyey-Greenstein phase sampling
            if vol_active {
                let t_seg = best_t.min(vol_max_d);
                if bounce == 0 {
                    let tau_tot = scene.volume.optical_depth(ray.origin, ray.dir, t_seg);
                    let tr_seg = (-tau_tot).exp();
                    let scatter_w = 1.0 - tr_seg;
                    if scatter_w > 1e-6 {
                        let u_eff = sampler.next_1d() * scatter_w;
                        if let Some(t_vol) = scene.volume.sample_free_flight(ray.origin, ray.dir, t_seg, u_eff) {
                            let p_vol = ray.at(t_vol);
                            let mut v_thru = throughput * scatter_w;
                            if scene.volume.emission.max_elem() > 0.0 {
                                let em = clamp_indirect(v_thru * (scene.volume.emission / scene.volume.density.max(1e-6)), 0);
                                radiance += em;
                                if lg_on { lg_acc[0] += em; }
                            }
                            v_thru *= vol_albedo;

                            if mis_mode != MisMode::BsdfOnly && !scene.lights.is_empty() && light_sampler.total_power > 0.0 {
                                let (li, l_prob) = light_sampler.pick(sampler.next_1d());
                                let u_l = sampler.next_2d();
                                if let Some(ls) = sample_single_light(&scene.lights[li], &scene.textures, p_vol, u_l) {
                                    let phase = jolteon_ir::WorldVolume::eval_hg(ray.dir.dot(ls.wi), vol_g);
                                    let p_src = (ls.pdf * l_prob).max(1e-8);
                                    let unocc = v_thru * ls.radiance * (phase / p_src);
                                    if unocc.max_elem() > 1e-6 {
                                        let tr = trace_shadow_transmittance_aabb(scene, bvh, has_transmissive, has_alpha_mask, passthrough_aabb, probe.filter(|_| bounce == 0), p_vol, ls.wi, ls.dist, scene.lights[li].shadow_link_mask);
                                        if tr.max_elem() > 1e-4 {
                                            let v_tr = (-scene.volume.optical_depth(p_vol, ls.wi, ls.dist.min(vol_max_d))).exp();
                                            let c = clamp_indirect(unocc * tr * v_tr, 0);
                                            radiance += c;
                                            if lg_on { lg_acc[lg_idx(li)] += c; }
                                            if band == 0 { l_energy[li] += c.luminance() as f64; }
                                        }
                                    }
                                }
                            }

                            if mis_mode != MisMode::BsdfOnly && env.total_weight > 0.0 {
                                let (wi_e, env_rad, env_pdf) = env.sample(sampler.next_2d());
                                let phase = jolteon_ir::WorldVolume::eval_hg(ray.dir.dot(wi_e), vol_g);
                                let unocc = v_thru * env_rad * (phase / env_pdf.max(1e-8));
                                if unocc.max_elem() > 1e-6 {
                                    let tr = trace_shadow_transmittance_aabb(scene, bvh, has_transmissive, has_alpha_mask, passthrough_aabb, probe.filter(|_| bounce == 0), p_vol, wi_e, 1e6, u32::MAX);
                                    if tr.max_elem() > 1e-4 {
                                        let v_tr = (-scene.volume.optical_depth(p_vol, wi_e, vol_max_d)).exp();
                                        let c = clamp_indirect(unocc * tr * v_tr, 0);
                                        radiance += c;
                                        if lg_on { lg_acc[0] += c; }
                                        if band == 0 { *e_energy += c.luminance() as f64; }
                                    }
                                }
                            }
                        }
                    }
                    throughput *= tr_seg;
                } else if let Some(t_vol) = scene.volume.sample_free_flight(ray.origin, ray.dir, t_seg, sampler.next_1d()) {
                    let p_vol = ray.at(t_vol);
                    if scene.volume.emission.max_elem() > 0.0 {
                        let em = clamp_indirect(throughput * (scene.volume.emission / scene.volume.density.max(1e-6)), bounce);
                        radiance += em;
                        if lg_on { lg_acc[0] += em; }
                    }
                    throughput *= vol_albedo;

                    // Volumetric NEE: analytical lights
                    if mis_mode != MisMode::BsdfOnly && !scene.lights.is_empty() && light_sampler.total_power > 0.0 {
                        let (li, l_prob) = light_sampler.pick(sampler.next_1d());
                        let u_l = sampler.next_2d();
                        if let Some(ls) = sample_single_light(&scene.lights[li], &scene.textures, p_vol, u_l) {
                            let phase = jolteon_ir::WorldVolume::eval_hg(ray.dir.dot(ls.wi), vol_g);
                            let p_src = (ls.pdf * l_prob).max(1e-8);
                            let unocc = throughput * ls.radiance * (phase / p_src);
                            if unocc.max_elem() > 1e-6 {
                                let tr = trace_shadow_transmittance_aabb(scene, bvh, has_transmissive, has_alpha_mask, passthrough_aabb, probe.filter(|_| bounce == 0), p_vol, ls.wi, ls.dist, scene.lights[li].shadow_link_mask);
                                if tr.max_elem() > 1e-4 {
                                    let v_tr = (-scene.volume.optical_depth(p_vol, ls.wi, ls.dist.min(vol_max_d))).exp();
                                    let w_mis = if ls.is_delta || mis_mode == MisMode::NeeOnly {
                                        1.0
                                    } else {
                                        power_heuristic(p_src, phase)
                                    };
                                    let c = clamp_indirect(unocc * tr * (v_tr * w_mis), bounce);
                                    radiance += c;
                                    if lg_on { lg_acc[lg_idx(li)] += c; }
                                    if band == 0 { l_energy[li] += c.luminance() as f64; }
                                }
                            }
                        }
                    }

                    // Volumetric NEE: environment 2D CDF
                    if mis_mode != MisMode::BsdfOnly && env.total_weight > 0.0 {
                        let (wi_e, env_rad, env_pdf) = env.sample(sampler.next_2d());
                        let phase = jolteon_ir::WorldVolume::eval_hg(ray.dir.dot(wi_e), vol_g);
                        let unocc = throughput * env_rad * (phase / env_pdf.max(1e-8));
                        if unocc.max_elem() > 1e-6 {
                            let tr = trace_shadow_transmittance_aabb(scene, bvh, has_transmissive, has_alpha_mask, passthrough_aabb, probe.filter(|_| bounce == 0), p_vol, wi_e, 1e6, u32::MAX);
                            if tr.max_elem() > 1e-4 {
                                let v_tr = (-scene.volume.optical_depth(p_vol, wi_e, vol_max_d)).exp();
                                let w_mis = if mis_mode == MisMode::NeeOnly {
                                    1.0
                                } else {
                                    power_heuristic(env_pdf, phase)
                                };
                                let c = clamp_indirect(unocc * tr * (v_tr * w_mis), bounce);
                                radiance += c;
                                if lg_on { lg_acc[0] += c; }
                                if band == 0 { *e_energy += c.luminance() as f64; }
                            }
                        }
                    }

                    if bounce == max_bounces { break 'bounces; }
                    let old_d = ray.dir;
                    let wi_v = jolteon_ir::WorldVolume::sample_hg(old_d, vol_g, sampler.next_2d());
                    last_bsdf_pdf = jolteon_ir::WorldVolume::eval_hg(old_d.dot(wi_v), vol_g).max(1e-5);
                    last_was_delta = false;
                    last_hit_obj = None;
                    if bounce >= 2 {
                        let p_survive = throughput.max_elem().clamp(0.05, 0.95);
                        if sampler.next_1d() > p_survive { break 'bounces; }
                        throughput *= 1.0 / p_survive;
                    }
                    ray = Ray::new(p_vol, wi_v, 1e-4, 1e6);
                    continue 'bounces;
                }
            }

            if let Some((li, lt, l_rad, l_pdf_sa)) = area_hit {
                let w_mis = match mis_mode {
                    MisMode::NeeOnly => if last_was_delta { 1.0 } else { 0.0 },
                    MisMode::BsdfOnly => 1.0,
                    MisMode::FullMis => {
                        if last_was_delta {
                            1.0
                        } else {
                            let p_light = l_pdf_sa * light_sampler.prob(li) * (m_cand as f32);
                            power_heuristic(last_bsdf_pdf, p_light)
                        }
                    }
                };
                let linked_ok = bounce == 0
                    || last_hit_obj.is_none_or(|prev_oi| scene.light_illuminates_obj(li, prev_oi));
                if linked_ok && w_mis > 0.0 && !(has_caustics && mis_mode != MisMode::BsdfOnly && caustic_state == 2) {
                    let contrib = throughput * l_rad * w_mis;
                    let clamped = clamp_indirect(contrib, bounce);
                    radiance += clamped;
                    if lg_on { lg_acc[lg_idx(li)] += clamped; }
                    if band == 0 { l_energy[li] += clamped.luminance() as f64; }
                }
                // Analytic lights are transparent, as for shadow rays and in Cycles X: the path goes
                // on past the light within the same bounce. A mesh-backed light ends the path, since
                // its mesh is the surface the ray would hit next.
                if scene.lights[li].mesh_emitter {
                    return (radiance, 1.0, primary_info);
                }
                ray = Ray::new(ray.at(lt), ray.dir, 1e-4, (ray.t_max - lt).max(2e-4));
                continue 'segment;
            }
            if let Some(ref hit) = mesh_hit {
                if seg_steps < 24 {
                    let tri = &bvh.tris[hit.tri_idx as usize];
                    let obj = &scene.objects[tri.obj_idx as usize];
                    if bounce == 0 && !obj.visible_camera {
                        seg_steps += 1;
                        ray = Ray::new(ray.at(hit.t) + ray.dir * 1.5e-4, ray.dir, 5e-5, (ray.t_max - hit.t).max(2e-4));
                        continue 'segment;
                    }
                    let mat = &scene.materials[tri.mat_idx as usize];
                    if mat.detail.is_collimated() {
                        seg_steps += 1;
                        let pos = ray.at(hit.t);
                        if let Some(axis) = Vec3::from_array(mat.detail.collimated_axis).try_normalize() {
                            let gn = tri.geom_normal();
                            if gn.dot(axis) > 0.35 && ray.dir.dot(gn) < 0.0 {
                                let wo = (-ray.dir).normalize();
                                let gain = mat.detail.eval_laser_speckle_gain(pos, wo);
                                if gain > 1e-5 {
                                    let base_em = Vec3::from_array(mat.pbr.emission_color) * mat.pbr.emission_luminance;
                                    let em = clamp_indirect(throughput * (base_em * gain), bounce);
                                    radiance += em;
                                    if lg_on { lg_acc[0] += em; }
                                    if bounce == 0 && primary_info.is_none() && gain > 0.06 {
                                        primary_info = Some((
                                            Vec3::from_array(mat.pbr.emission_color).clamp(0.0, 1.0),
                                            axis,
                                            hit.t,
                                            obj.id,
                                            tri.mat_idx + 1,
                                            0.0,
                                            true,
                                        ));
                                    }
                                }
                            }
                        }
                        ray = Ray::new(pos + ray.dir * 1.5e-4, ray.dir, 5e-5, (ray.t_max - hit.t).max(2e-4));
                        continue 'segment;
                    }
                }
            }
            break mesh_hit;
        };


        let Some(hit) = mesh_hit else {
            let env_rad = if bounce == 0 { env.eval_background(ray.dir) } else { env.eval_dir(ray.dir) };
            let w_mis = if bounce == 0 || last_was_delta {
                1.0
            } else {
                match mis_mode {
                    MisMode::NeeOnly => 0.0,
                    MisMode::BsdfOnly => 1.0,
                    MisMode::FullMis => {
                        let env_pdf = env.pdf_dir(ray.dir);
                        power_heuristic(last_bsdf_pdf, env_pdf)
                    }
                }
            };
            if w_mis > 0.0 {
                let contrib = throughput * env_rad * w_mis;
                let clamped = clamp_indirect(contrib, bounce);
                radiance += clamped;
                if lg_on { lg_acc[0] += clamped; }
                if band == 0 { *e_energy += clamped.luminance() as f64; }
            }
            let alpha = if bounce == 0 && cfg.transparent_bg { 0.0 } else { 1.0 };
            return (radiance, alpha, primary_info);
        };

        if let Some(p) = probe.filter(|_| bounce <= 1) {
            p.note(hit.tri_idx, bounce);
        }
        let tri = &bvh.tris[hit.tri_idx as usize];
        let pos = ray.at(hit.t);
        let (interp_n, uv, tan) = tri.interp_shading(scene, hit.u, hit.v);
        let geom_n = tri.geom_normal();
        let front = ray.dir.dot(geom_n) <= 0.0;
        let mat = &scene.materials[tri.mat_idx as usize];
        let vcol = tri.interp_color(scene, hit.u, hit.v);
        let mut sp = SurfacePoint::resolve_with_bvh_cached_colored(
            scene, bvh, tri.obj_idx, bounce, mat, pos, geom_n, interp_n, tan, uv, vcol, front,
            if bounce == 0 { probe_cache.as_deref_mut() } else { None },
            probe_phi,
        );

        // Apply Beer-Lambert absorption when exiting a volumetric transmissive solid
        if !front && sp.transmission_depth > 1e-4 && sp.transmission_weight > 0.01 {
            let t_col = sp.transmission_color.clamp(0.01, 1.0);
            let sigma_a = Vec3::new(-t_col.x.ln(), -t_col.y.ln(), -t_col.z.ln()) / sp.transmission_depth;
            throughput *= (-(sigma_a * hit.t)).exp();
        }

        if sp.dispersion > 0.0 && sp.transmission_weight > 0.0 {
            *dispersive_hit = true;
            sp.ior = (sp.ior + (sp.ior - 1.0) * sp.dispersion * jolteon_ir::PATH_SPECTRAL_BANDS[band].0).max(1.0);
        }

        // Optional Filter Glossy on secondary bounces (never roughen smooth caustic casters)
        if cfg.filter_glossy && bounce > 0 && min_rough_clamp > sp.roughness && (sp.flags & LOBE_CAUSTIC_CASTER) == 0 {
            sp.roughness = min_rough_clamp;
            let a = sp.roughness * sp.roughness;
            sp.alpha_x = sp.alpha_x.max(a);
            sp.alpha_y = sp.alpha_y.max(a);
        }

        let wo = (-ray.dir).normalize();
        sp.clamp_view_normal(wo);
        sp.sss_walk_active = sp.effective_sss_weight() > 1e-4;

        if bounce == 0 {
            let oid = scene.objects[tri.obj_idx as usize].id;
            let bypass = sp.roughness < 0.05 || sp.transmission_weight > 0.5 || (sp.flags & LOBE_EMISSION) != 0;
            primary_info = Some((sp.base_color, sp.shading_n, hit.t, oid, tri.mat_idx + 1, sp.roughness, bypass));

            // Cycles X Shadow Catcher ratio estimator on primary hit
            if tri.is_shadow_catcher(scene) {
                let mut l_unocc = Vec3::ZERO;
                let mut l_occ = Vec3::ZERO;
                if !scene.lights.is_empty() {
                    let (li, l_prob) = light_sampler.pick(sampler.next_1d());
                    let u_l = sampler.next_2d();
                    if scene.light_illuminates_obj(li, tri.obj_idx as usize) {
                        if let Some(ls) = sample_single_light(&scene.lights[li], &scene.textures, pos, u_l) {
                            let ndl = sp.shading_n.dot(ls.wi).max(0.0);
                            if ndl > 0.0 {
                                let c = ls.radiance * (ndl / (ls.pdf * l_prob));
                                l_unocc += c;
                                let tr = trace_shadow_transmittance_aabb(scene, bvh, has_transmissive, has_alpha_mask, passthrough_aabb, probe.filter(|_| bounce == 0), pos + sp.geom_n * 1e-4, ls.wi, ls.dist, scene.lights[li].shadow_link_mask);
                                l_occ += c * tr;
                            }
                        }
                    }
                }
                let (ed, er, ep) = env.sample(sampler.next_2d());
                let ndl_e = sp.shading_n.dot(ed).max(0.0);
                if ndl_e > 0.0 {
                    let c = er * (ndl_e / ep);
                    l_unocc += c;
                    let tr = trace_shadow_transmittance_aabb(scene, bvh, has_transmissive, has_alpha_mask, passthrough_aabb, probe.filter(|_| bounce == 0), pos + sp.geom_n * 1e-4, ed, 1e6, u32::MAX);
                    l_occ += c * tr;
                }
                let ratio = (l_occ.luminance() / l_unocc.luminance().max(1e-5)).clamp(0.0, 1.0);
                if cfg.transparent_bg {
                    return (Vec3::ZERO, 1.0 - ratio, primary_info);
                } else {
                    let bg = env.eval_background(ray.dir) * ratio;
                    if lg_on { lg_acc[0] += bg; }
                    return (bg, 1.0, primary_info);
                }
            }
        }

        // Surface emission (including optional coherent laser-speckle diffraction modulation)
        if sp.emission.max_elem() > 0.0 {
            let em_gain = if mat.detail.laser_speckle > 1e-4 {
                if bounce == 0 {
                    if let Some((_, _, _, _, _, _, ref mut bypass)) = primary_info {
                        *bypass = true;
                    }
                }
                mat.detail.eval_laser_speckle_gain(pos, wo)
            } else {
                1.0
            };
            let em = clamp_indirect(throughput * (sp.emission * em_gain), bounce);
            radiance += em;
            if lg_on { lg_acc[0] += em; }
        }

        if bounce == max_bounces && scene.cycles_sampling.is_none() { break; }

        let shadow_origin = pos + sp.geom_n * 2e-4;
        let is_hair = (sp.flags & LOBE_HAIR) != 0;
        // Rough transmission has an `eval_bsdf` value below the surface, so NEE also samples lights
        // behind it. Those shadow rays start on the far side and treat glass as opaque: a ray that
        // crosses another glass surface is a path the BSDF sampler would also refract there.
        let nee_transmits = ((sp.flags & LOBE_TRANSMISSION) != 0
            && sp.transmission_weight > 1e-4
            && sp.roughness >= crate::bsdf::ROUGH_TRANSMISSION_MIN)
            || (sp.diffuse_transmission_weight > 1e-4 && sp.metalness < 0.9999);
        let nee_ok = |ndl: f32| is_hair || ndl > 1e-5 || (nee_transmits && ndl < -1e-5);
        let nee_shadow = |wi: Vec3| -> (Vec3, bool) {
            if is_hair {
                (hair_exit_origin(scene, bvh, pos, sp.geom_n, wi), has_transmissive)
            } else if sp.geom_n.dot(wi) < 0.0 {
                (pos - sp.geom_n * 2e-4, false)
            } else {
                (shadow_origin, has_transmissive)
            }
        };

        // Next Event Estimation (NEE): Direct Analytical Lights (with Local RIS M=4 for many lights)
        if mis_mode != MisMode::BsdfOnly && !scene.lights.is_empty() && light_sampler.total_power > 0.0 {
            let mut chosen: Option<(usize, LightSample, Vec3, f32)> = None;
            let mut w_sum = 0.0f32;
            let mut chosen_p_hat = 0.0f32;

            for _ in 0..m_cand {
                let (li, l_prob) = light_sampler.pick(sampler.next_1d());
                let u_l = sampler.next_2d();
                if !scene.light_illuminates_obj(li, tri.obj_idx as usize) {
                    continue;
                }
                if let Some(ls) = sample_single_light(&scene.lights[li], &scene.textures, shadow_origin, u_l) {
                    let ndl = sp.shading_n.dot(ls.wi);
                    if nee_ok(ndl) {
                        let f = if is_hair { eval_hair_bsdf(&sp, wo, ls.wi) } else { eval_bsdf(&sp, wo, ls.wi) };
                        let cos_fac = if is_hair { 1.0 } else { ndl.abs() };
                        let p_hat = (f * ls.radiance * cos_fac).luminance();
                        let p_src = ls.pdf * l_prob;
                        let w_ris = if p_src > 1e-8 { p_hat / p_src } else { 0.0 };
                        w_sum += w_ris;
                        if w_sum > 0.0 && (m_cand == 1 || sampler.next_1d() * w_sum <= w_ris) {
                            chosen = Some((li, ls, f, p_src));
                            chosen_p_hat = p_hat;
                        }
                    }
                }
            }

            if let Some((li, ls, f, p_src)) = chosen {
                let cos_fac = if is_hair { 1.0 } else { sp.shading_n.dot(ls.wi).abs() };
                let inv_eff_pdf = if m_cand == 1 {
                    1.0 / p_src
                } else if chosen_p_hat > 1e-8 {
                    w_sum / (m_cand as f32 * chosen_p_hat)
                } else {
                    0.0
                };
                let direct_micro = if bounce == 0 && !is_hair { sp.micro_ao } else { 1.0 };
                let unocc = throughput * f * ls.radiance * (cos_fac * inv_eff_pdf * direct_micro);
                if unocc.max_elem() > 1e-6 {
                    *sh_tests += 1;
                    let (sh_origin, sh_glass) = nee_shadow(ls.wi);
                    let tr = trace_shadow_transmittance_aabb(scene, bvh, sh_glass, has_alpha_mask, passthrough_aabb, probe.filter(|_| bounce == 0), sh_origin, ls.wi, ls.dist, scene.lights[li].shadow_link_mask);
                    if tr.max_elem() > 1e-4 {
                        let vv_tr = voxel_vol.map_or(1.0, |vv| voxel_transmittance_cpu(vv, sh_origin, ls.wi, 1e-4, ls.dist, sampler));
                        let v_tr = if vol_active {
                            (-scene.volume.optical_depth(sh_origin, ls.wi, ls.dist.min(vol_max_d))).exp()
                        } else {
                            1.0
                        };
                        let w_mis = if ls.is_delta || mis_mode == MisMode::NeeOnly {
                            1.0
                        } else {
                            let bpdf = if is_hair { eval_hair_bsdf_pdf(&sp, wo, ls.wi) } else { eval_bsdf_pdf(&sp, wo, ls.wi) };
                            power_heuristic(p_src * (m_cand as f32), bpdf)
                        };
                        let c = unocc * tr * (vv_tr * v_tr * w_mis);
                        let clamped = clamp_indirect(c, bounce);
                        radiance += clamped;
                        if lg_on { lg_acc[lg_idx(li)] += clamped; }
                        if band == 0 { l_energy[li] += clamped.luminance() as f64; }
                    } else {
                        *sh_hits += 1;
                        // Unbiased 1- or 2-interface MNEE refractive caustic (eye cornea -> iris, glass sphere/lens)
                        if has_caustics && !is_hair {
                            let light = &scene.lights[li];
                            let (l_pos_dir, is_dir, l_area_or_i, l_rad_raw, l_norm, is_area) = match light.kind {
                                LightKind::Sun { .. } => {
                                    (ls.wi, true, 1.0, light.color * light.power, Vec3::Z, false)
                                }
                                LightKind::Point { .. } | LightKind::Spot { .. } => {
                                    (shadow_origin + ls.wi * ls.dist, false, 1.0, light.radiance(), Vec3::Z, false)
                                }
                                LightKind::AreaRect { size_x, size_y, .. } => {
                                    let (_, _, ln) = light.area_frame();
                                    (shadow_origin + ls.wi * ls.dist, false, (size_x * size_y).max(1e-6), ls.radiance, ln, true)
                                }
                                LightKind::AreaDisk { radius, .. } => {
                                    let (_, _, ln) = light.area_frame();
                                    (shadow_origin + ls.wi * ls.dist, false, (PI * radius * radius).max(1e-6), ls.radiance, ln, true)
                                }
                            };
                            let l_prob = light_sampler.prob(li);
                            let mc = crate::mnee::eval_mnee_caustic_cpu(
                                scene, bvh, &sp, wo, light, l_pos_dir, is_dir, l_prob,
                                l_area_or_i, l_rad_raw, l_norm, is_area,
                            );
                            if mc.max_elem() > 1e-6 {
                                let clamped = clamp_indirect(throughput * mc * direct_micro, bounce);
                                radiance += clamped;
                                if lg_on { lg_acc[lg_idx(li)] += clamped; }
                                if band == 0 { l_energy[li] += clamped.luminance() as f64; }
                            }
                        }
                    }
                }
            }
        }

        // Next Event Estimation (NEE): Environment HDRI / Physical Sky (MIS with BSDF)
        if mis_mode != MisMode::BsdfOnly && env.total_weight > 0.0 {
            let (wi_e, env_rad, env_pdf) = env.sample(sampler.next_2d());
            let ndl = sp.shading_n.dot(wi_e);
            if nee_ok(ndl) {
                let f = if is_hair { eval_hair_bsdf(&sp, wo, wi_e) } else { eval_bsdf(&sp, wo, wi_e) };
                let cos_fac = if is_hair { 1.0 } else { ndl.abs() };
                let direct_micro = if bounce == 0 && !is_hair { sp.micro_ao } else { 1.0 };
                let unocc = throughput * f * env_rad * (cos_fac * direct_micro / env_pdf);
                if unocc.max_elem() > 1e-6 {
                    let (sh_origin, sh_glass) = nee_shadow(wi_e);
                    let tr = trace_shadow_transmittance_aabb(scene, bvh, sh_glass, has_alpha_mask, passthrough_aabb, probe.filter(|_| bounce == 0), sh_origin, wi_e, 1e6, u32::MAX);
                    if tr.max_elem() > 1e-4 {
                        let vv_tr = voxel_vol.map_or(1.0, |vv| voxel_transmittance_cpu(vv, sh_origin, wi_e, 1e-4, 1e6, sampler));
                        let v_tr = if vol_active {
                            (-scene.volume.optical_depth(sh_origin, wi_e, vol_max_d)).exp()
                        } else {
                            1.0
                        };
                        let w_mis = if mis_mode == MisMode::NeeOnly {
                            1.0
                        } else {
                            let bsdf_pdf = if is_hair { eval_hair_bsdf_pdf(&sp, wo, wi_e) } else { eval_bsdf_pdf(&sp, wo, wi_e) };
                            power_heuristic(env_pdf, bsdf_pdf)
                        };
                        let c = unocc * tr * (vv_tr * v_tr * w_mis);
                        let clamped = clamp_indirect(c, bounce);
                        radiance += clamped;
                        if lg_on { lg_acc[0] += clamped; }
                        if band == 0 { *e_energy += clamped.luminance() as f64; }
                    }
                }
            }
        }

        if bounce == max_bounces { break; }

        // Sample next BSDF direction
        let u_lobe = sampler.next_1d();
        let u_bsdf = sampler.next_2d();
        let Some(bs) = (if is_hair {
            sample_hair_bsdf(&sp, wo, u_lobe, u_bsdf, sampler.next_1d())
        } else {
            sample_bsdf(&sp, wo, u_lobe, u_bsdf, front)
        }) else { break };

        if bs.is_sss {
            throughput *= bs.weight;
            let Some((p_exit, gn_exit, n_exit, walk_beta)) =
                trace_random_walk_sss(scene, bvh, tri.obj_idx, &sp, sampler)
            else {
                break;
            };
            throughput *= walk_beta;
            let exit_norm = sss_exit_norm_rgb(&sp);
            let sh_exit = p_exit + gn_exit * 2e-4;

            // Direct NEE at subsurface exit point (enables 1-bounce backlit ears, lips, nostrils, and cheek bleed)
            if mis_mode != MisMode::BsdfOnly && !scene.lights.is_empty() && light_sampler.total_power > 0.0 {
                let (li, l_prob) = light_sampler.pick(sampler.next_1d());
                let u_l = sampler.next_2d();
                if scene.light_illuminates_obj(li, tri.obj_idx as usize) {
                    if let Some(ls) = sample_single_light(&scene.lights[li], &scene.textures, sh_exit, u_l) {
                        let ndl = n_exit.dot(ls.wi);
                        if ndl > 1e-5 {
                            let p_src = (ls.pdf * l_prob).max(1e-8);
                            let t_out = sss_interface_transmission(&sp, ndl);
                            let f_exit = exit_norm * (t_out * INV_PI);
                            let unocc = throughput * f_exit * ls.radiance * (ndl / p_src);
                            if unocc.max_elem() > 1e-6 {
                                *sh_tests += 1;
                                let tr = trace_shadow_transmittance_aabb(
                                    scene, bvh, has_transmissive, has_alpha_mask, passthrough_aabb,
                                    probe.filter(|_| bounce == 0), sh_exit, ls.wi, ls.dist, scene.lights[li].shadow_link_mask,
                                );
                                if tr.max_elem() > 1e-4 {
                                    let v_tr = if vol_active {
                                        (-scene.volume.optical_depth(sh_exit, ls.wi, ls.dist.min(vol_max_d))).exp()
                                    } else {
                                        1.0
                                    };
                                    let w_mis = if ls.is_delta || mis_mode == MisMode::NeeOnly {
                                        1.0
                                    } else {
                                        power_heuristic(p_src, ndl * INV_PI)
                                    };
                                    let c = clamp_indirect(unocc * tr * (v_tr * w_mis), bounce);
                                    radiance += c;
                                    if lg_on { lg_acc[lg_idx(li)] += c; }
                                    if band == 0 { l_energy[li] += c.luminance() as f64; }
                                } else {
                                    *sh_hits += 1;
                                }
                            }
                        }
                    }
                }
            }

            if mis_mode != MisMode::BsdfOnly && env.total_weight > 0.0 {
                let (wi_e, env_rad, env_pdf) = env.sample(sampler.next_2d());
                let ndl = n_exit.dot(wi_e);
                if ndl > 1e-5 {
                    let t_out = sss_interface_transmission(&sp, ndl);
                    let f_exit = exit_norm * (t_out * INV_PI);
                    let unocc = throughput * f_exit * env_rad * (ndl / env_pdf.max(1e-8));
                    if unocc.max_elem() > 1e-6 {
                        let tr = trace_shadow_transmittance_aabb(
                            scene, bvh, has_transmissive, has_alpha_mask, passthrough_aabb,
                            probe.filter(|_| bounce == 0), sh_exit, wi_e, 1e6, u32::MAX,
                        );
                        if tr.max_elem() > 1e-4 {
                            let v_tr = if vol_active {
                                (-scene.volume.optical_depth(sh_exit, wi_e, vol_max_d)).exp()
                            } else {
                                1.0
                            };
                            let w_mis = if mis_mode == MisMode::NeeOnly {
                                1.0
                            } else {
                                power_heuristic(env_pdf, ndl * INV_PI)
                            };
                            let c = clamp_indirect(unocc * tr * (v_tr * w_mis), bounce);
                            radiance += c;
                            if lg_on { lg_acc[0] += c; }
                            if band == 0 { *e_energy += c.luminance() as f64; }
                        }
                    }
                }
            }

            let exit_onb = Onb::from_normal(n_exit);
            let d_loc = sample_cosine_hemisphere(sampler.next_2d());
            let wi_exit = exit_onb.to_world(d_loc);
            let ndl_exit = n_exit.dot(wi_exit);
            if ndl_exit <= 1e-5 { break; }
            throughput *= exit_norm * sss_interface_transmission(&sp, ndl_exit);
            last_bsdf_pdf = (ndl_exit * INV_PI).max(1e-6);
            last_was_delta = false;
            last_hit_obj = Some(tri.obj_idx as usize);
            min_rough_clamp = min_rough_clamp.max(0.35);

            if bounce >= 2 {
                let p_survive = throughput.max_elem().clamp(0.05, 0.95);
                if sampler.next_1d() > p_survive { break; }
                throughput *= 1.0 / p_survive;
            }
            ray = Ray::new(sh_exit, wi_exit, 1e-4, 1e6);
            continue 'bounces;
        }

        // Apply Jimenez (2016) multi-bounce colored AO + Lagarde (2014) specular occlusion on primary bounce
        if bounce == 0 && !bs.is_delta && sp.baked_ao < 0.9999 {
            let nov = sp.shading_n.dot(wo).clamp(0.01, 1.0);
            let spec_ao = jolteon_ir::specular_ao_lagarde(nov, sp.baked_ao, sp.roughness);
            let spec_share = sp.metalness.max(0.25 * (1.0 - sp.roughness));
            throughput *= sp.ao_tint.lerp(Vec3::splat(spec_ao), spec_share);
        }

        throughput *= bs.weight;
        last_bsdf_pdf = bs.pdf;
        last_was_delta = bs.is_delta;
        last_hit_obj = Some(tri.obj_idx as usize);
        if has_caustics {
            if caustic_state == 0 && !bs.is_delta && (sp.flags & LOBE_CAUSTIC_CASTER) == 0 && !is_hair {
                caustic_state = 1;
            } else if caustic_state == 1 && (sp.flags & LOBE_CAUSTIC_CASTER) != 0 {
                caustic_state = 2;
            }
        }
        if !bs.is_delta {
            min_rough_clamp = min_rough_clamp.max(sp.roughness.min(0.35));
        }

        // Unbiased Russian Roulette after min_bounces = 2 (matches Cycles default)
        if bounce >= 2 {
            let p_survive = throughput.max_elem().clamp(0.05, 0.95);
            if sampler.next_1d() > p_survive { break; }
            throughput *= 1.0 / p_survive;
        }

        let next_origin = if is_hair {
            hair_exit_origin(scene, bvh, pos, sp.geom_n, bs.wi)
        } else if bs.is_transmission {
            pos - sp.geom_n * 2e-4
        } else {
            pos + sp.geom_n * 2e-4
        };
        ray = Ray::new(next_origin, bs.wi, 1e-4, 1e6);
    }

    let _ = TAU;
    (radiance, 1.0, primary_info)
}

#[inline(always)]
fn clamp_luminance(c: Vec3, max_lum: f32) -> Vec3 {
    let l = c.luminance();
    if l > max_lum && l > 1e-6 { c * (max_lum / l) } else { c }
}

/// Trace a closest hit strictly against `target_obj_idx`, skipping intervening objects.
fn intersect_same_object_cpu(
    bvh: &SceneBvh,
    origin: Vec3,
    dir: Vec3,
    mut t_min: f32,
    t_max: f32,
    target_obj_idx: u32,
) -> Option<jolteon_bvh::SceneHit> {
    for _ in 0..8 {
        if t_min >= t_max {
            return None;
        }
        let r = Ray::new(origin, dir, t_min, t_max);
        let hit = bvh.intersect_closest(&r)?;
        if bvh.tris[hit.tri_idx as usize].obj_idx == target_obj_idx {
            return Some(hit);
        }
        t_min = hit.t + 1e-5;
    }
    None
}

/// Unbiased 3D Random-Walk Subsurface Scattering (Chiang, Kutz & Burley 2016 + Van de Hulst similarity).
/// Traces inside `entry_obj_idx` with spectral channel MIS across RGB extinction coefficients and
/// Henyey-Greenstein phase scattering until exiting the mesh boundary.
fn trace_random_walk_sss(
    scene: &Scene,
    bvh: &SceneBvh,
    entry_obj_idx: u32,
    sp: &SurfacePoint,
    sampler: &mut ZSobolSampler,
) -> Option<(Vec3, Vec3, Vec3, Vec3)> {
    let (sigma_t, sigma_s, alpha) =
        sss_random_walk_coefficients(sp.base_color, sp.sss_radius, sp.sss_anisotropy);
    if alpha.max_elem() <= 1e-6 {
        return None;
    }
    let min_r = sp.sss_radius.x.min(sp.sss_radius.y).min(sp.sss_radius.z);
    let eps = (min_r * 0.01).clamp(1e-5, 1e-4);
    let mut p = sp.pos - sp.geom_n * eps;
    let in_onb = Onb::from_normal(-sp.geom_n);
    let mut d = in_onb.to_world(sample_cosine_hemisphere(sampler.next_2d()));
    let mut beta = Vec3::ONE;
    let g = sp.sss_anisotropy.clamp(-0.9, 0.9);
    let st_arr = sigma_t.to_array();

    const MAX_SSS_STEPS: u32 = 256;
    for step in 0..MAX_SSS_STEPS {
        // Spectral channel MIS weights proportional to throughput * single-scatter albedo.
        let mut cw = beta * alpha;
        let mut csum = cw.x + cw.y + cw.z;
        if csum <= 1e-7 {
            cw = beta;
            csum = cw.x + cw.y + cw.z;
            if csum <= 1e-7 {
                return None;
            }
        }
        let p_ch = cw * (1.0 / csum);
        let u_ch = sampler.next_1d();
        let ch = if u_ch < p_ch.x {
            0usize
        } else if u_ch < p_ch.x + p_ch.y {
            1usize
        } else {
            2usize
        };
        let u_dist = sampler.next_1d().clamp(0.0, 0.999999);
        let t_scatter = -(1.0 - u_dist).max(1e-7).ln() / st_arr[ch].max(1e-6);

        if let Some(hit) = intersect_same_object_cpu(bvh, p, d, 1e-6, t_scatter, entry_obj_idx) {
            let tr = Vec3::new(
                (-sigma_t.x * hit.t).exp(),
                (-sigma_t.y * hit.t).exp(),
                (-sigma_t.z * hit.t).exp(),
            );
            let pdf_exit = p_ch.dot(tr).max(1e-8);
            beta *= tr * (1.0 / pdf_exit);
            if !beta.is_finite() {
                return None;
            }
            let p_exit = p + d * hit.t;
            let tri = &bvh.tris[hit.tri_idx as usize];
            let raw_gn = tri.geom_normal();
            let gn_exit = if d.dot(raw_gn) >= 0.0 { raw_gn } else { -raw_gn };
            let (interp_n, _, _) = tri.interp_shading(scene, hit.u, hit.v);
            let n_exit = if interp_n.dot(gn_exit) >= 0.0 { interp_n } else { -interp_n };
            return Some((p_exit, gn_exit, n_exit, beta.max(Vec3::ZERO)));
        }

        // Internal scattering event inside the volume.
        p += d * t_scatter;
        let tr = Vec3::new(
            (-sigma_t.x * t_scatter).exp(),
            (-sigma_t.y * t_scatter).exp(),
            (-sigma_t.z * t_scatter).exp(),
        );
        let pdf_sc = p_ch.dot(sigma_t * tr).max(1e-8);
        beta *= (sigma_s * tr) * (1.0 / pdf_sc);
        if !beta.is_finite() {
            return None;
        }

        // Unbiased Russian Roulette only when throughput actually attenuates (preserves lossless white furnace).
        let max_b = beta.max_elem();
        if step >= 12 && max_b < 0.95 {
            let p_surv = max_b.clamp(0.05, 0.95);
            if sampler.next_1d() > p_surv {
                return None;
            }
            beta *= 1.0 / p_surv;
        }
        d = jolteon_ir::WorldVolume::sample_hg(d, g, sampler.next_2d());
    }
    None
}

/// Unbiased Ratio-Tracking shadow transmittance through a 3D heterogeneous `VoxelVolume`
/// using `4x4x4` macro-cell DDA empty-space skipping.
fn voxel_transmittance_cpu(
    vv: &jolteon_ir::VoxelVolume,
    o: Vec3,
    d: Vec3,
    t_min: f32,
    t_max: f32,
    sampler: &mut ZSobolSampler,
) -> f32 {
    let Some((t_enter, t_exit)) = vv.intersect_aabb(o, d, t_min, t_max) else {
        return 1.0;
    };
    let [mx, my, mz] = vv.macro_dims;
    let ext = (vv.bounds_max - vv.bounds_min).max(Vec3::splat(1e-6));
    let cell_sz = Vec3::new(ext.x / mx as f32, ext.y / my as f32, ext.z / mz as f32);
    let p0 = o + d * t_enter;
    let mut cx = (((p0.x - vv.bounds_min.x) / ext.x * mx as f32).floor() as i32).clamp(0, mx as i32 - 1);
    let mut cy = (((p0.y - vv.bounds_min.y) / ext.y * my as f32).floor() as i32).clamp(0, my as i32 - 1);
    let mut cz = (((p0.z - vv.bounds_min.z) / ext.z * mz as f32).floor() as i32).clamp(0, mz as i32 - 1);
    let step_x = if d.x >= 0.0 { 1 } else { -1 };
    let step_y = if d.y >= 0.0 { 1 } else { -1 };
    let step_z = if d.z >= 0.0 { 1 } else { -1 };
    let td_x = if d.x.abs() > 1e-8 { cell_sz.x / d.x.abs() } else { 1e30 };
    let td_y = if d.y.abs() > 1e-8 { cell_sz.y / d.y.abs() } else { 1e30 };
    let td_z = if d.z.abs() > 1e-8 { cell_sz.z / d.z.abs() } else { 1e30 };
    let mut tn_x = if d.x.abs() > 1e-8 {
        ((vv.bounds_min.x + (cx + if d.x >= 0.0 { 1 } else { 0 }) as f32 * cell_sz.x - o.x) / d.x).max(t_enter)
    } else {
        1e30
    };
    let mut tn_y = if d.y.abs() > 1e-8 {
        ((vv.bounds_min.y + (cy + if d.y >= 0.0 { 1 } else { 0 }) as f32 * cell_sz.y - o.y) / d.y).max(t_enter)
    } else {
        1e30
    };
    let mut tn_z = if d.z.abs() > 1e-8 {
        ((vv.bounds_min.z + (cz + if d.z >= 0.0 { 1 } else { 0 }) as f32 * cell_sz.z - o.z) / d.z).max(t_enter)
    } else {
        1e30
    };

    let mut tr = 1.0f32;
    let mut t_cur = t_enter;
    let max_dda = (mx + my + mz) * 2 + 8;
    for _ in 0..max_dda {
        let t_cell_end = t_exit.min(tn_x.min(tn_y.min(tn_z)));
        let maj = vv.macro_majorants[(cx as u32 + mx * (cy as u32 + my * cz as u32)) as usize];
        if maj > 1e-6 && t_cell_end > t_cur {
            let mut t = t_cur;
            for _ in 0..256 {
                let u = sampler.next_1d().clamp(0.0, 0.999_999);
                let dt = -(1.0 - u).max(1e-7).ln() / maj;
                t += dt;
                if t >= t_cell_end {
                    break;
                }
                let (dens, _, _) = vv.sample_trilinear(o + d * t);
                let sigma_t = dens * vv.density_scale;
                tr *= (1.0 - sigma_t / maj).clamp(0.0, 1.0);
                if tr < 1e-3 {
                    return 0.0;
                }
            }
        }
        t_cur = t_cell_end;
        if t_cur >= t_exit - 1e-6 {
            break;
        }
        if tn_x <= tn_y && tn_x <= tn_z {
            cx += step_x;
            tn_x += td_x;
            if cx < 0 || cx >= mx as i32 { break; }
        } else if tn_y <= tn_z {
            cy += step_y;
            tn_y += td_y;
            if cy < 0 || cy >= my as i32 { break; }
        } else {
            cz += step_z;
            tn_z += td_z;
            if cz < 0 || cz >= mz as i32 { break; }
        }
    }
    tr
}

/// Unbiased Woodcock Delta Tracking + Null-Collision Kirchhoff Blackbody Emission over `[t_min, t_max]`.
/// Returns `(Some(t_scatter) if real collision occurred, unbiased integrated volumetric emission)`.
fn voxel_delta_track_cpu(
    vv: &jolteon_ir::VoxelVolume,
    o: Vec3,
    d: Vec3,
    t_min: f32,
    t_max: f32,
    sampler: &mut ZSobolSampler,
) -> (Option<f32>, Vec3) {
    let Some((t_enter, t_exit)) = vv.intersect_aabb(o, d, t_min, t_max) else {
        return (None, Vec3::ZERO);
    };
    let [mx, my, mz] = vv.macro_dims;
    let ext = (vv.bounds_max - vv.bounds_min).max(Vec3::splat(1e-6));
    let cell_sz = Vec3::new(ext.x / mx as f32, ext.y / my as f32, ext.z / mz as f32);
    let p0 = o + d * t_enter;
    let mut cx = (((p0.x - vv.bounds_min.x) / ext.x * mx as f32).floor() as i32).clamp(0, mx as i32 - 1);
    let mut cy = (((p0.y - vv.bounds_min.y) / ext.y * my as f32).floor() as i32).clamp(0, my as i32 - 1);
    let mut cz = (((p0.z - vv.bounds_min.z) / ext.z * mz as f32).floor() as i32).clamp(0, mz as i32 - 1);
    let step_x = if d.x >= 0.0 { 1 } else { -1 };
    let step_y = if d.y >= 0.0 { 1 } else { -1 };
    let step_z = if d.z >= 0.0 { 1 } else { -1 };
    let td_x = if d.x.abs() > 1e-8 { cell_sz.x / d.x.abs() } else { 1e30 };
    let td_y = if d.y.abs() > 1e-8 { cell_sz.y / d.y.abs() } else { 1e30 };
    let td_z = if d.z.abs() > 1e-8 { cell_sz.z / d.z.abs() } else { 1e30 };
    let mut tn_x = if d.x.abs() > 1e-8 {
        ((vv.bounds_min.x + (cx + if d.x >= 0.0 { 1 } else { 0 }) as f32 * cell_sz.x - o.x) / d.x).max(t_enter)
    } else {
        1e30
    };
    let mut tn_y = if d.y.abs() > 1e-8 {
        ((vv.bounds_min.y + (cy + if d.y >= 0.0 { 1 } else { 0 }) as f32 * cell_sz.y - o.y) / d.y).max(t_enter)
    } else {
        1e30
    };
    let mut tn_z = if d.z.abs() > 1e-8 {
        ((vv.bounds_min.z + (cz + if d.z >= 0.0 { 1 } else { 0 }) as f32 * cell_sz.z - o.z) / d.z).max(t_enter)
    } else {
        1e30
    };

    let has_emit = vv.emission_scale > 1e-6;
    let mut emit_acc = Vec3::ZERO;
    let mut t_cur = t_enter;
    let max_dda = (mx + my + mz) * 2 + 8;
    for _ in 0..max_dda {
        let t_cell_end = t_exit.min(tn_x.min(tn_y.min(tn_z)));
        let maj = vv.macro_majorants[(cx as u32 + mx * (cy as u32 + my * cz as u32)) as usize];
        if maj > 1e-6 && t_cell_end > t_cur {
            let mut t = t_cur;
            for _ in 0..256 {
                let u = sampler.next_1d().clamp(0.0, 0.999_999);
                let dt = -(1.0 - u).max(1e-7).ln() / maj;
                t += dt;
                if t >= t_cell_end {
                    break;
                }
                let (dens, temp_raw, flm) = vv.sample_trilinear(o + d * t);
                if has_emit {
                    let le = vv.eval_emission(dens, temp_raw, flm);
                    emit_acc += le * (1.0 / maj);
                }
                let sigma_t = dens * vv.density_scale;
                if sigma_t > 1e-6 && sampler.next_1d() * maj < sigma_t {
                    return (Some(t), emit_acc);
                }
            }
        }
        t_cur = t_cell_end;
        if t_cur >= t_exit - 1e-6 {
            break;
        }
        if tn_x <= tn_y && tn_x <= tn_z {
            cx += step_x;
            tn_x += td_x;
            if cx < 0 || cx >= mx as i32 { break; }
        } else if tn_y <= tn_z {
            cy += step_y;
            tn_y += td_y;
            if cy < 0 || cy >= my as i32 { break; }
        } else {
            cz += step_z;
            tn_z += td_z;
            if cz < 0 || cz >= mz as i32 { break; }
        }
    }
    (None, emit_acc)
}

#[cfg(test)]
mod lens_tests {
    use super::*;

    #[test]
    fn triangular_aperture_rotates_and_stretches_the_ray_origin() {
        let mut camera = Camera {
            pos: Vec3::ZERO,
            f_stop: 1.0,
            focus_distance: 3.0,
            aperture_blades: 3,
            ..Camera::default()
        };
        let ray = |cam: &Camera| {
            generate_camera_ray(
                cam, 0, 0, 1, 1, Vec2::new(0.5, 0.5), Vec2::new(0.25, 0.5),
                Vec3::X, Vec3::Y, Vec3::Z, 0.5, 0.5,
            )
        };
        // The midpoint of the first triangle's outer edge lies on the x axis,
        // at its apothem (half the circumradius). The radial CDF is quadratic.
        let expected = camera.aperture_radius() * 0.5 * 0.75_f32.sqrt();
        let first = ray(&camera);
        assert!((first.origin - Vec3::X * expected).len() < 1e-6);
        camera.aperture_rotation = std::f32::consts::FRAC_PI_2;
        assert!((ray(&camera).origin - Vec3::Y * expected).len() < 1e-6);
        camera.aperture_rotation = 0.0;
        camera.aperture_ratio = 2.0;
        let stretched = ray(&camera);
        assert!((stretched.origin.x - 0.5 * expected).abs() < 1e-6);
        let focus = stretched.at(camera.focus_distance / stretched.dir.z);
        assert!((focus - Vec3::Z * camera.focus_distance).len() < 1e-6);
    }
}

#[cfg(test)]
mod adaptive_tests {
    use super::*;

    #[test]
    fn matching_half_means_do_not_hide_chromatic_variance() {
        let mut samples = PixelSamples::default();
        let red = Vec3::new(1.0, 0.0, 0.0);
        let green = Vec3::new(0.0, red.luminance() / Vec3::Y.luminance(), 0.0);
        for _ in 0..4 {
            for c in [red, red, green, green] {
                samples.add(c, true);
            }
        }
        assert!((samples.mean - samples.even_sum / 8.0).len() < 1e-6);
        assert!(samples.variance_of_mean(samples.luminance_m2) < 1e-10);
        assert!(!samples.can_stop(0.02, 8));
    }

    #[test]
    fn identical_surface_samples_do_not_rule_out_rare_light_paths() {
        let mut samples = PixelSamples::default();
        for _ in 0..32 {
            samples.add(Vec3::ZERO, true);
        }
        assert!(!samples.can_stop(0.02, 8));
        assert!(samples.relative_error().is_none());
        samples.add(Vec3::ONE, true);
        assert!(samples.mean.max_elem() > 0.0);
    }

    #[test]
    fn dimming_a_noisy_surface_does_not_mark_it_as_converged() {
        for scale in [1.0, 0.00001] {
            let mut samples = PixelSamples::default();
            for _ in 0..4 {
                for value in [0.0, 0.0, scale, scale] {
                    samples.add(Vec3::splat(value), true);
                }
            }
            assert!(!samples.can_stop(0.02, 8));
        }
    }

    #[test]
    fn first_surface_batch_requires_a_tighter_error_bound() {
        for (variation, can_stop) in [(0.0, false), (0.001, true), (0.04, false)] {
            let mut samples = PixelSamples::default();
            for i in 0..8 {
                samples.add(Vec3::splat(1.0 + (i % 2) as f32 * variation), true);
            }
            assert_eq!(samples.can_stop(0.02, 8), can_stop);
        }
    }

    #[test]
    fn background_can_converge_before_surface_histories() {
        let mut samples = PixelSamples::default();
        for i in 1..=16 {
            samples.add(Vec3::ONE, false);
            assert_eq!(samples.can_stop(0.02, 8), i == 8 || i == 16);
            assert_eq!(samples.can_stop(0.02, 16), i == 16);
        }
        assert!(!samples.can_stop(0.0, 8));

        let mut mixed = PixelSamples::default();
        for i in 0..8 {
            mixed.add(Vec3::ONE, i == 3);
        }
        assert!(!mixed.can_stop(0.02, 8));
        let mut noisy = PixelSamples::default();
        for i in 0..8 {
            noisy.add(Vec3::splat((i % 2) as f32), false);
        }
        assert!(!noisy.can_stop(0.02, 8));
    }
}
