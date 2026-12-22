//! Zero-ML Denoising, Color Management & Physical Post-FX:
//! - Firefly 3×3 cross-bilateral luminance median clamp
//! - Still-Frame Welford-Variance Edge-Avoiding À-Trous (`SVGF-Still`) + albedo demod + part-ID guard
//! - Dual Kawase Bloom with Karis firefly-free Mip 0→1 average
//! - Exact LUT-free EaryChow Blender AgX (+ Punchy / High Contrast), Khronos PBR Neutral, ACESFitted
//! - 256-bin log2 Auto-Exposure + 1-LSB triangular blue-noise dithering

use crate::sampler::{interleaved_gradient_noise, parallel_for_chunks};
use jolteon_ir::{linear_to_srgb, DenoiseMode, ToneMapper, Vec3};
use std::sync::OnceLock;

/// 4096-entry runtime-computed `linear [0,1] -> sRGB f32` LUT (0 KB binary, eliminates 3 `powf` per pixel).
#[inline(always)]
pub(crate) fn fast_linear_to_srgb(c: f32) -> f32 {
    static LUT: OnceLock<[f32; 4097]> = OnceLock::new();
    let tbl = LUT.get_or_init(|| {
        let mut a = [0.0f32; 4097];
        for i in 0..=4096 {
            a[i] = linear_to_srgb(i as f32 * (1.0 / 4096.0));
        }
        a
    });
    let idx = (c.clamp(0.0, 1.0) * 4096.0 + 0.5) as usize;
    tbl[idx.min(4096)]
}

/// Full framebuffer AOV payload produced by both Fast (EEVEE-Lite) and Path (Cycles-Lite) modes.
#[derive(Clone, Debug)]
pub struct RenderBuffers {
    pub width: u32,
    pub height: u32,
    /// Scene-referred linear Rec.709 RGB beauty radiance.
    pub beauty: Vec<Vec3>,
    /// Optional alpha channel (`1.0` opaque, `<1.0` transparent bg / shadow catcher).
    pub alpha: Vec<f32>,
    /// First-hit surface albedo (for À-Trous demodulation & AOV export).
    pub albedo: Vec<Vec3>,
    /// First-hit world normal.
    pub normal: Vec<Vec3>,
    /// First-hit linear camera depth (`f32::INFINITY` for background).
    pub depth: Vec<f32>,
    /// Per-pixel luminance sample variance (Welford `M2 / (N*(N-1))`).
    pub variance: Vec<f32>,
    /// First-hit object ID (`0` = background, `obj.id` = mesh object).
    pub obj_id: Vec<u32>,
    /// First-hit material ID (`0` = background, `mat_idx + 1` = material index, for `CryptoMaterial00`).
    pub mat_id: Vec<u32>,
    /// First-hit roughness (used for À-Trous delta-lobe bypass & SSR).
    pub roughness: Vec<f32>,
    /// Delta-bounce bypass mask (`true` = pure mirror/glass/emissive).
    pub bypass_denoise: Vec<bool>,
    /// Optional additive linear RGB Light Group AOVs (`sum_g light_groups[g][px] == beauty[px]`).
    /// Empty unless `RenderConfig::output_light_groups` or any `Light::group` is set.
    pub light_group_names: Vec<String>,
    pub light_groups: Vec<Vec<Vec3>>,
    /// Adaptive sampling convergence stats.
    pub noise_p95: f32,
    pub converged_pct: f32,
    /// Per-light direct energy contribution (for ~95-token `inspect()` summary).
    pub light_energy: Vec<f32>,
    pub env_energy: f32,
    pub shadow_hits: u64,
    pub shadow_tests: u64,
    /// Set when a question-focused path trace (`focus(...)`) produced this buffer.
    pub focus: Option<FocusReport>,
    /// Per-pixel focus flags from a focused path trace (empty otherwise): `FOCUS_SEEN` when the
    /// camera saw the focus, `FOCUS_LIT` when it lit or shadowed the pixel, `FOCUS_GROWN` when
    /// dilation added it. Any non-zero pixel received the full `spp`.
    pub focus_mask: Vec<u8>,
}

pub const FOCUS_SEEN: u8 = 1;
pub const FOCUS_LIT: u8 = 2;
pub const FOCUS_GROWN: u8 = 4;

/// Where a focused path trace spent its samples.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct FocusReport {
    /// Triangles selected by the focus.
    pub focus_tris: u32,
    /// Pixels whose first `context_spp` paths touched a focus triangle, before dilation.
    pub touched_pixels: u32,
    /// Pixels that received the full `spp` (after dilation).
    pub focus_pixels: u32,
    pub total_pixels: u32,
    /// Camera samples actually traced.
    pub samples: u64,
    /// Camera samples a uniform render at the same `spp` would trace without early stopping.
    pub uniform_samples: u64,
}

impl RenderBuffers {
    pub fn new(width: u32, height: u32, num_lights: usize) -> Self {
        let n = (width * height) as usize;
        Self {
            width,
            height,
            beauty: vec![Vec3::ZERO; n],
            alpha: vec![1.0; n],
            albedo: vec![Vec3::ONE; n],
            normal: vec![Vec3::ZERO; n],
            depth: vec![f32::INFINITY; n],
            variance: vec![0.0; n],
            obj_id: vec![0; n],
            mat_id: vec![0; n],
            roughness: vec![1.0; n],
            bypass_denoise: vec![false; n],
            light_group_names: Vec::new(),
            light_groups: Vec::new(),
            noise_p95: 0.0,
            converged_pct: 100.0,
            light_energy: vec![0.0; num_lights],
            env_energy: 0.0,
            shadow_hits: 0,
            shadow_tests: 0,
            focus: None,
            focus_mask: Vec::new(),
        }
    }

    /// Lean framebuffer allocation for Real-Time mode (skips unused path-tracer `variance` & `bypass_denoise`).
    pub fn new_realtime(width: u32, height: u32, num_lights: usize) -> Self {
        let n = (width * height) as usize;
        Self {
            width,
            height,
            beauty: vec![Vec3::ZERO; n],
            alpha: vec![1.0; n],
            albedo: vec![Vec3::ONE; n],
            normal: vec![Vec3::ZERO; n],
            depth: vec![f32::INFINITY; n],
            variance: Vec::new(),
            obj_id: vec![0; n],
            mat_id: vec![0; n],
            roughness: vec![1.0; n],
            bypass_denoise: Vec::new(),
            light_group_names: Vec::new(),
            light_groups: Vec::new(),
            noise_p95: 0.0,
            converged_pct: 100.0,
            light_energy: vec![0.0; num_lights],
            env_energy: 0.0,
            shadow_hits: 0,
            shadow_tests: 0,
            focus: None,
            focus_mask: Vec::new(),
        }
    }

    /// Reuse existing allocations across real-time frames with zero heap alloc/page-fault overhead.
    pub fn reset_for_realtime(&mut self, width: u32, height: u32, num_lights: usize) {
        let n = (width * height) as usize;
        if self.width != width || self.height != height || self.beauty.len() != n {
            *self = Self::new_realtime(width, height, num_lights);
            return;
        }
        self.light_energy.resize(num_lights, 0.0);
        self.light_energy.fill(0.0);
        self.env_energy = 0.0;
        self.shadow_hits = 0;
        self.shadow_tests = 0;
        self.noise_p95 = 0.0;
        self.converged_pct = 100.0;
    }

    /// Allocate additive per-group linear RGB AOV layers (`names.len()` buffers of `width * height`).
    pub fn alloc_light_groups(&mut self, names: Vec<String>) {
        let n = (self.width * self.height) as usize;
        self.light_groups = names.iter().map(|_| vec![Vec3::ZERO; n]).collect();
        self.light_group_names = names;
    }
}

/// Apply pre-denoise firefly suppression + Still-Frame Welford À-Trous wavelet denoiser.
pub fn denoise_atrous(buf: &mut RenderBuffers, mode: DenoiseMode) {
    if mode == DenoiseMode::Off { return; }
    let w = buf.width as usize;
    let h = buf.height as usize;
    let n = w * h;
    if n == 0 { return; }

    // Focus guard: after a focused path trace, a full-spp focus pixel only gathers from other
    // focus pixels, so the noisy context samples around it cannot drag it down. Context pixels
    // may still gather from focus pixels. Without a focus mask this never blocks anything.
    let focus = std::mem::take(&mut buf.focus_mask);
    let guarded = focus.len() == n;
    let blocked = |p: usize, q: usize| guarded && focus[p] != 0 && focus[q] == 0;

    // 1. Pre-denoise 3×3 cross-bilateral firefly luminance clamp (also catches dark/glossy speckles)
    let mut clamped = buf.beauty.clone();
    for y in 0..h {
        for x in 0..w {
            let idx = y * w + x;
            if buf.obj_id[idx] == 0 { continue; }
            let mut lums = [0.0f32; 9];
            let mut cnt = 0usize;
            for dy in -1i32..=1 {
                let ny = (y as i32 + dy).clamp(0, h as i32 - 1) as usize;
                for dx in -1i32..=1 {
                    let nx = (x as i32 + dx).clamp(0, w as i32 - 1) as usize;
                    let ni = ny * w + nx;
                    if buf.obj_id[ni] == buf.obj_id[idx] && !blocked(idx, ni) {
                        lums[cnt] = buf.beauty[ni].luminance();
                        cnt += 1;
                    }
                }
            }
            if cnt >= 5 {
                lums[..cnt].sort_by(|a, b| a.partial_cmp(b).unwrap_or(std::cmp::Ordering::Equal));
                let med = lums[cnt / 2].max(0.03);
                let cur = buf.beauty[idx].luminance();
                let limit = med * 2.5;
                if cur > limit && cur > 1e-5 {
                    clamped[idx] = buf.beauty[idx] * (limit / cur);
                }
            }
        }
    }

    // 2. Albedo demodulation (preserves razor-sharp textures & materials)
    let mut ping = vec![Vec3::ZERO; n];
    let mut pong = vec![Vec3::ZERO; n];
    let mut var_ping = buf.variance.clone();
    let mut var_pong = vec![0.0f32; n];
    for i in 0..n {
        if buf.bypass_denoise[i] || buf.obj_id[i] == 0 {
            ping[i] = clamped[i];
        } else {
            let alb = buf.albedo[i].max(Vec3::splat(0.03));
            ping[i] = clamped[i].div_elem(alb);
        }
    }

    let (passes, is_3x3) = match mode {
        DenoiseMode::Fast3x3 => (4usize, true),
        DenoiseMode::Atrous5x5 | DenoiseMode::Oidn => (5usize, false),
        DenoiseMode::Off => (0, true),
    };

    const H5: [f32; 5] = [1.0 / 16.0, 1.0 / 4.0, 3.0 / 8.0, 1.0 / 4.0, 1.0 / 16.0];
    const H3: [f32; 3] = [0.25, 0.5, 0.25];
    const SIGMA_Z: f32 = 1.0;
    const SIGMA_N: f32 = 96.0;
    const SIGMA_L: f32 = 4.0;

    for pass in 0..passes {
        let step = 1i32 << pass;
        for y in 0..h {
            for x in 0..w {
                let idx = y * w + x;
                if buf.bypass_denoise[idx] || buf.obj_id[idx] == 0 {
                    pong[idx] = ping[idx];
                    var_pong[idx] = var_ping[idx];
                    continue;
                }
                let cp = ping[idx];
                let lp = cp.luminance();
                let np = buf.normal[idx];
                let zp = buf.depth[idx];
                let id_p = buf.obj_id[idx];

                // 3×3 Gaussian pre-filtered variance estimate
                let mut v_est = 0.0f32;
                let mut v_w = 0.0f32;
                for dy in -1i32..=1 {
                    let ny = (y as i32 + dy).clamp(0, h as i32 - 1) as usize;
                    for dx in -1i32..=1 {
                        let nx = (x as i32 + dx).clamp(0, w as i32 - 1) as usize;
                        let ni = ny * w + nx;
                        if buf.obj_id[ni] == id_p && !blocked(idx, ni) {
                            let kw = H3[(dx + 1) as usize] * H3[(dy + 1) as usize];
                            v_est += var_ping[ni] * kw;
                            v_w += kw;
                        }
                    }
                }
                let sigma_lum = (SIGMA_L * (v_est / v_w.max(1e-6)).max(1e-4).sqrt() + 0.06).max(0.08);
                // Plane-aware screen-space depth gradient so grazing floors denoise smoothly while keeping silhouettes crisp
                let dz_dx = if x + 1 < w && buf.obj_id[idx + 1] == id_p { (buf.depth[idx + 1] - zp).abs() } else { 0.0 };
                let dz_dy = if y + 1 < h && buf.obj_id[idx + w] == id_p { (buf.depth[idx + w] - zp).abs() } else { 0.0 };
                let z_grad = dz_dx.max(dz_dy).max(zp * 0.015).max(1e-3);

                let mut sum_c = Vec3::ZERO;
                let mut sum_v = 0.0f32;
                let mut sum_w = 0.0f32;

                let rad = if is_3x3 { 1i32 } else { 2i32 };
                for ky in -rad..=rad {
                    let ny = y as i32 + ky * step;
                    if ny < 0 || ny >= h as i32 { continue; }
                    let hy = if is_3x3 { H3[(ky + 1) as usize] } else { H5[(ky + 2) as usize] };
                    for kx in -rad..=rad {
                        let nx = x as i32 + kx * step;
                        if nx < 0 || nx >= w as i32 { continue; }
                        let ni = ny as usize * w + nx as usize;
                        // CAD/Forma part-ID guard: zero color bleed across parts!
                        if buf.obj_id[ni] != id_p || buf.bypass_denoise[ni] || blocked(idx, ni) { continue; }

                        let hx = if is_3x3 { H3[(kx + 1) as usize] } else { H5[(kx + 2) as usize] };
                        let cq = ping[ni];
                        let n_dot = np.dot(buf.normal[ni]).max(0.0);
                        let w_n = n_dot.powf(SIGMA_N);
                        let dist = ((kx * kx + ky * ky) as f32).sqrt() * step as f32;
                        let w_z = (-(zp - buf.depth[ni]).abs() / (SIGMA_Z * z_grad * dist + 1e-4)).exp();
                        let w_l = (-(lp - cq.luminance()).abs() / sigma_lum).exp();
                        let w_tot = hx * hy * w_n * w_z * w_l;

                        sum_c += cq * w_tot;
                        sum_v += var_ping[ni] * w_tot * w_tot;
                        sum_w += w_tot;
                    }
                }

                if sum_w > 1e-6 {
                    pong[idx] = sum_c / sum_w;
                    var_pong[idx] = sum_v / (sum_w * sum_w);
                } else {
                    pong[idx] = cp;
                    var_pong[idx] = var_ping[idx];
                }
            }
        }
        core::mem::swap(&mut ping, &mut pong);
        core::mem::swap(&mut var_ping, &mut var_pong);
    }

    // 3. Albedo remodulation
    for i in 0..n {
        if buf.bypass_denoise[i] || buf.obj_id[i] == 0 {
            buf.beauty[i] = ping[i];
        } else {
            let alb = buf.albedo[i].max(Vec3::splat(0.03));
            buf.beauty[i] = ping[i] * alb;
        }
    }
    buf.focus_mask = focus;
}

/// Sub-texel clamped bilinear RGB fetch at normalized UV `(u, v)` in `[0, 1]^2`.
#[inline(always)]
fn sample_bloom_bilinear(buf: &[Vec3], bw: usize, bh: usize, u: f32, v: f32) -> Vec3 {
    let fx = (u * bw as f32 - 0.5).clamp(0.0, (bw - 1) as f32);
    let fy = (v * bh as f32 - 0.5).clamp(0.0, (bh - 1) as f32);
    let x0 = (fx.floor() as usize).min(bw - 1);
    let y0 = (fy.floor() as usize).min(bh - 1);
    let x1 = (x0 + 1).min(bw - 1);
    let y1 = (y0 + 1).min(bh - 1);
    let tx = fx - x0 as f32;
    let ty = fy - y0 as f32;
    let c00 = buf[y0 * bw + x0];
    let c10 = buf[y0 * bw + x1];
    let c01 = buf[y1 * bw + x0];
    let c11 = buf[y1 * bw + x1];
    let c0 = c00 + (c10 - c00) * tx;
    let c1 = c01 + (c11 - c01) * tx;
    c0 + (c1 - c0) * ty
}

#[inline]
fn hash_u32_2d(ix: i32, iy: i32, seed: u32) -> u32 {
    let mut h = (ix as u32).wrapping_mul(0x9E37_79B1)
        ^ (iy as u32).wrapping_mul(0x85EB_CA77)
        ^ seed;
    h ^= h >> 16;
    h = h.wrapping_mul(0x7FEB_352D);
    h ^= h >> 15;
    h = h.wrapping_mul(0x846C_A68B);
    h ^ (h >> 16)
}

#[inline]
fn value_noise_2d(x: f32, y: f32, seed: u32) -> f32 {
    let i0 = x.floor() as i32;
    let j0 = y.floor() as i32;
    let fx = x - i0 as f32;
    let fy = y - j0 as f32;
    let ux = fx * fx * fx * (fx * (fx * 6.0 - 15.0) + 10.0);
    let uy = fy * fy * fy * (fy * (fy * 6.0 - 15.0) + 10.0);
    let h = |dx: i32, dy: i32| (hash_u32_2d(i0 + dx, j0 + dy, seed) & 0xFFFF) as f32 * (1.0 / 65535.0);
    let c0 = h(0, 0) + (h(1, 0) - h(0, 0)) * ux;
    let c1 = h(0, 1) + (h(1, 1) - h(0, 1)) * ux;
    c0 + (c1 - c0) * uy
}

/// Procedural optical lens-dirt & combiner-glass micro-dust mask:
/// combines soft lens-wipe haze, defocused bokeh condensation/oil rings, and tiny sunlit dust specks.
#[inline]
fn eval_lens_dirt_mask(u: f32, v: f32) -> f32 {
    // 1. Soft defocused optical coating smudge + subtle diagonal cloth-wipe streak
    let haze = 0.60 * value_noise_2d(u * 5.2 + 1.3, v * 5.2 - 0.7, 0x3141_5926)
        + 0.40 * value_noise_2d(u * 11.4 - 2.1, v * 11.4 + 3.4, 0x2718_2818);
    let diag = value_noise_2d((u * 0.85 + v * 0.52) * 3.8, (-u * 0.52 + v * 0.85) * 18.0, 0x1618_0339);
    let film = ((haze - 0.34).max(0.0) * 1.15 + (diag - 0.55).max(0.0) * 0.55).min(0.85);

    // 2. Defocused circular bokeh spots with subtle Airy outer rim (two physical dust/droplet scales)
    let bokeh_layer = |grid: f32, prob: f32, r_min: f32, r_max: f32, ring_boost: f32, seed: u32| -> f32 {
        let gx = u * grid;
        let gy = v * grid;
        let i0 = gx.floor() as i32;
        let j0 = gy.floor() as i32;
        let mut acc = 0.0f32;
        for dj in -1..=1 {
            for di in -1..=1 {
                let cx = i0 + di;
                let cy = j0 + dj;
                let h0 = hash_u32_2d(cx, cy, seed);
                if (h0 & 0xFFFF) as f32 * (1.0 / 65535.0) > prob {
                    continue;
                }
                let h1 = hash_u32_2d(cx, cy, seed ^ 0x9E37_79B9);
                let px = cx as f32 + 0.15 + 0.70 * ((h0 >> 16) & 0xFF) as f32 * (1.0 / 255.0);
                let py = cy as f32 + 0.15 + 0.70 * ((h0 >> 24) & 0xFF) as f32 * (1.0 / 255.0);
                let rad = r_min + (r_max - r_min) * (h1 & 0xFF) as f32 * (1.0 / 255.0);
                let inten = 0.38 + 0.62 * ((h1 >> 8) & 0xFF) as f32 * (1.0 / 255.0);
                let dx = gx - px;
                let dy = gy - py;
                let d = (dx * dx + dy * dy).sqrt() / rad.max(1e-4);
                if d < 1.0 {
                    let edge = ((1.0 - d) / 0.24).clamp(0.0, 1.0);
                    let soft_disc = edge * edge * (3.0 - 2.0 * edge);
                    let rim_t = ((d - 0.58) / 0.30).clamp(0.0, 1.0);
                    let airy = 1.0 + ring_boost * rim_t * rim_t * (1.0 - 0.4 * rim_t);
                    acc += soft_disc * airy * inten;
                }
            }
        }
        acc
    };

    let b_med = bokeh_layer(11.0, 0.34, 0.22, 0.58, 0.55, 0x517C_C1B7);
    let b_fine = bokeh_layer(24.0, 0.30, 0.14, 0.42, 0.35, 0x85EB_CA6B);
    let specks = bokeh_layer(54.0, 0.22, 0.08, 0.22, 0.0, 0xC2B2_AE35);

    (film * 0.45 + b_med * 0.62 + b_fine * 0.52 + specks * 0.68).clamp(0.0, 2.2)
}

/// Jimenez (SIGGRAPH 2014) 13-tap bilinear downsample + `3×3` (`[1,2,1; 2,4,2; 1,2,1]/16`) bilinear
/// tent upsample physical bloom with Karis firefly suppression on Mip 0→1.
pub fn apply_dual_kawase_bloom(beauty: &mut [Vec3], w: usize, h: usize, strength: f32) {
    apply_optical_glare_and_dispersion(beauty, w, h, strength, 0.0, 0.0);
}

/// Physical multi-scale optical glare with optional combiner-lens dirt scattering (`lens_dirt`)
/// and spectral optical dispersion (`lens_dispersion`: radial RGB glare shift + quadratic lateral lens CA).
pub fn apply_optical_glare_and_dispersion(
    beauty: &mut [Vec3],
    w: usize,
    h: usize,
    strength: f32,
    lens_dirt: f32,
    lens_dispersion: f32,
) {
    if (strength <= 1e-4 && lens_dispersion <= 1e-4) || w < 16 || h < 16 {
        return;
    }

    let disp = lens_dispersion.clamp(0.0, 1.5);
    let dirt = lens_dirt.clamp(0.0, 1.5);

    // 1. Subtle physical quadratic lateral chromatic aberration on the primary linear HDR frame
    // (0.0 px shift at optical axis center, delicate ~0.4-1.4 px R/B fringe toward hood edges & rails).
    if disp > 1e-4 {
        let src = beauty.to_vec();
        let ca_k = 0.0028 * disp;
        for y in 0..h {
            let v = (y as f32 + 0.5) / h as f32;
            let dv = v - 0.5;
            for x in 0..w {
                let u = (x as f32 + 0.5) / w as f32;
                let du = u - 0.5;
                let r2 = du * du + dv * dv;
                let sh = ca_k * r2;
                if sh > 1e-5 {
                    let cr = sample_bloom_bilinear(&src, w, h, u + du * sh, v + dv * sh).x;
                    let cg = src[y * w + x].y;
                    let cb = sample_bloom_bilinear(&src, w, h, u - du * sh, v - dv * sh).z;
                    beauty[y * w + x] = Vec3::new(cr, cg, cb);
                }
            }
        }
    }

    if strength <= 1e-4 {
        return;
    }

    let mut bright0 = vec![Vec3::ZERO; w * h];
    for (i, &raw) in beauty.iter().enumerate() {
        let c = raw.max(Vec3::ZERO);
        let lum = c.luminance();
        if lum > 0.72 {
            let excess = lum - 0.72;
            let soft = (excess * excess) / (excess + 0.30);
            bright0[i] = c * (soft / lum.max(1e-5));
        }
    }

    let downsample_13tap =
        |src: &[Vec3], sw: usize, sh: usize, dw: usize, dh: usize, karis: bool| -> Vec<Vec3> {
            let mut dst = vec![Vec3::ZERO; dw * dh];
            let du = 1.0 / sw as f32;
            let dv = 1.0 / sh as f32;
            for y in 0..dh {
                let v = (y as f32 + 0.5) / dh as f32;
                for x in 0..dw {
                    let u = (x as f32 + 0.5) / dw as f32;
                    let a = sample_bloom_bilinear(src, sw, sh, u - 2.0 * du, v - 2.0 * dv);
                    let b = sample_bloom_bilinear(src, sw, sh, u, v - 2.0 * dv);
                    let c = sample_bloom_bilinear(src, sw, sh, u + 2.0 * du, v - 2.0 * dv);
                    let d = sample_bloom_bilinear(src, sw, sh, u - du, v - dv);
                    let e = sample_bloom_bilinear(src, sw, sh, u + du, v - dv);
                    let f = sample_bloom_bilinear(src, sw, sh, u - 2.0 * du, v);
                    let g = sample_bloom_bilinear(src, sw, sh, u, v);
                    let h_tap = sample_bloom_bilinear(src, sw, sh, u + 2.0 * du, v);
                    let i_tap = sample_bloom_bilinear(src, sw, sh, u - du, v + dv);
                    let j = sample_bloom_bilinear(src, sw, sh, u + du, v + dv);
                    let k = sample_bloom_bilinear(src, sw, sh, u - 2.0 * du, v + 2.0 * dv);
                    let l = sample_bloom_bilinear(src, sw, sh, u, v + 2.0 * dv);
                    let m = sample_bloom_bilinear(src, sw, sh, u + 2.0 * du, v + 2.0 * dv);

                    dst[y * dw + x] = if karis {
                        let g0 = (d + e + i_tap + j) * 0.25;
                        let g1 = (a + b + g + f) * 0.25;
                        let g2 = (b + c + h_tap + g) * 0.25;
                        let g3 = (f + g + l + k) * 0.25;
                        let g4 = (g + h_tap + m + l) * 0.25;
                        let kw = |v: Vec3| 1.0 / (1.0 + v.luminance());
                        let (w0, w1, w2, w3, w4) = (
                            kw(g0) * 0.5,
                            kw(g1) * 0.125,
                            kw(g2) * 0.125,
                            kw(g3) * 0.125,
                            kw(g4) * 0.125,
                        );
                        let wsum = (w0 + w1 + w2 + w3 + w4).max(1e-6);
                        (g0 * w0 + g1 * w1 + g2 * w2 + g3 * w3 + g4 * w4) * (1.0 / wsum)
                    } else {
                        (d + e + i_tap + j) * (0.5 * 0.25)
                            + (a + c + k + m) * (0.125 * 0.25)
                            + (b + f + h_tap + l) * (0.25 * 0.25)
                            + g * 0.125
                    };
                }
            }
            dst
        };

    let mut mips: Vec<(usize, usize, Vec<Vec3>)> = Vec::with_capacity(6);
    let (mut cw, mut ch) = ((w / 2).max(2), (h / 2).max(2));
    let mip1 = downsample_13tap(&bright0, w, h, cw, ch, true);
    drop(bright0);
    mips.push((cw, ch, mip1));

    for _ in 0..5 {
        if cw <= 4 || ch <= 4 {
            break;
        }
        let nw = (cw / 2).max(2);
        let nh = (ch / 2).max(2);
        let next = {
            let prev = &mips.last().expect("mip1 pushed").2;
            downsample_13tap(prev, cw, ch, nw, nh, false)
        };
        mips.push((nw, nh, next));
        cw = nw;
        ch = nh;
    }

    let tent_upsample_sample =
        |src: &[Vec3], sw: usize, sh: usize, u: f32, v: f32, radius: f32| -> Vec3 {
            let du = radius / sw as f32;
            let dv = radius / sh as f32;
            let s00 = sample_bloom_bilinear(src, sw, sh, u - du, v - dv);
            let s10 = sample_bloom_bilinear(src, sw, sh, u, v - dv);
            let s20 = sample_bloom_bilinear(src, sw, sh, u + du, v - dv);
            let s01 = sample_bloom_bilinear(src, sw, sh, u - du, v);
            let s11 = sample_bloom_bilinear(src, sw, sh, u, v);
            let s21 = sample_bloom_bilinear(src, sw, sh, u + du, v);
            let s02 = sample_bloom_bilinear(src, sw, sh, u - du, v + dv);
            let s12 = sample_bloom_bilinear(src, sw, sh, u, v + dv);
            let s22 = sample_bloom_bilinear(src, sw, sh, u + du, v + dv);
            ((s00 + s20 + s02 + s22) + (s10 + s01 + s21 + s12) * 2.0 + s11 * 4.0) * (1.0 / 16.0)
        };

    // Keep copies of wide optical-veil mips (level 2 & 3) before tent accumulation so lens dirt
    // catches broad forward Mie scattering across the combiner lens without hard edges.
    let wide_veil = if dirt > 1e-4 && mips.len() >= 4 {
        Some((mips[2].clone(), mips[3].clone()))
    } else {
        None
    };

    for level in (1..mips.len()).rev() {
        let (sw, sh, src) = mips[level].clone();
        let (dw, dh, ref mut dst) = mips[level - 1];
        for y in 0..dh {
            let v = (y as f32 + 0.5) / dh as f32;
            for x in 0..dw {
                let u = (x as f32 + 0.5) / dw as f32;
                let up = tent_upsample_sample(&src, sw, sh, u, v, 1.0);
                dst[y * dw + x] = dst[y * dw + x] * 0.52 + up * 0.68;
            }
        }
    }

    let (bw, bh, ref bloom1) = mips[0];
    let s = strength.clamp(0.0, 0.8) * 0.55;
    let disp_glare = 0.016 * disp;
    for y in 0..h {
        let v = (y as f32 + 0.5) / h as f32;
        let dv = v - 0.5;
        for x in 0..w {
            let u = (x as f32 + 0.5) / w as f32;
            let du = u - 0.5;
            let glow = if disp > 1e-4 {
                // Spectral optical glare dispersion: red expands outward, blue contracts slightly inward
                let ur = 0.5 + du * (1.0 - disp_glare);
                let vr = 0.5 + dv * (1.0 - disp_glare);
                let ub = 0.5 + du * (1.0 + disp_glare);
                let vb = 0.5 + dv * (1.0 + disp_glare);
                let gr = tent_upsample_sample(bloom1, bw, bh, ur, vr, 1.0);
                let gg = tent_upsample_sample(bloom1, bw, bh, u, v, 1.0);
                let gb = tent_upsample_sample(bloom1, bw, bh, ub, vb, 1.0);
                Vec3::new(gr.x * 1.04, gg.y, gb.z * 1.06 + gg.x * (0.035 * disp))
            } else {
                tent_upsample_sample(bloom1, bw, bh, u, v, 1.0)
            };

            let mut total_glare = glow * s;
            if let Some(((w2, h2, ref m2), (w3, h3, ref m3))) = wide_veil {
                let veil = tent_upsample_sample(m2, w2, h2, u, v, 1.2) * 0.58
                    + tent_upsample_sample(m3, w3, h3, u, v, 1.4) * 0.42;
                let veil_luma = veil.x.max(veil.y).max(veil.z);
                if veil_luma > 1e-4 {
                    let d_mask = eval_lens_dirt_mask(u, v);
                    let dirt_col = if disp > 1e-4 {
                        // Subtle chromatic diffraction tint on defocused lens-dust bokeh spots
                        let d_r = eval_lens_dirt_mask(u + du * 0.012 * disp, v + dv * 0.012 * disp);
                        let d_b = eval_lens_dirt_mask(u - du * 0.012 * disp, v - dv * 0.012 * disp);
                        Vec3::new(
                            veil.x * (0.55 * d_mask + 0.45 * d_r),
                            veil.y * d_mask,
                            (veil.z + veil.x * 0.08 * disp) * (0.55 * d_mask + 0.45 * d_b),
                        )
                    } else {
                        veil * d_mask
                    };
                    total_glare += dirt_col * (dirt * s * 2.15);
                }
            }

            beauty[y * w + x] += total_glare;
        }
    }
}

/// 256-bin log2 luminance histogram auto-exposure (trims bottom 10% and top 5%).
pub fn compute_auto_exposure_scale(beauty: &[Vec3]) -> f32 {
    let mut hist = [0u32; 256];
    let mut count = 0u32;
    const MIN_EV: f32 = -10.0;
    const RANGE_EV: f32 = 16.0;
    for c in beauty {
        let l = c.luminance();
        if l.is_finite() && l > 1e-6 {
            let bin = (((l.log2() - MIN_EV) / RANGE_EV) * 255.0).clamp(0.0, 255.0) as usize;
            hist[bin] += 1;
            count += 1;
        }
    }
    if count == 0 { return 1.0; }
    let lo_cut = (count as f32 * 0.10) as u32;
    let hi_cut = (count as f32 * 0.95) as u32;
    let mut acc = 0u32;
    let mut sum_log = 0.0f64;
    let mut kept = 0u64;
    for (bin, &c) in hist.iter().enumerate() {
        let start = acc;
        let end = acc + c;
        acc = end;
        let k_lo = start.max(lo_cut);
        let k_hi = end.min(hi_cut);
        if k_hi > k_lo {
            let n = (k_hi - k_lo) as u64;
            let ev = MIN_EV + (bin as f32 + 0.5) / 256.0 * RANGE_EV;
            sum_log += ev as f64 * n as f64;
            kept += n;
        }
    }
    if kept == 0 { return 1.0; }
    let avg_l = 2.0f32.powf((sum_log / kept as f64) as f32);
    (0.18 / avg_l.max(1e-4)).clamp(0.05, 32.0)
}

/// Khronos PBR Neutral (2024 Spec) — exact 1:1 base color reproduction in `[0.08, 0.8]`.
#[inline]
pub fn tonemap_pbr_neutral(c: Vec3) -> Vec3 {
    const START: f32 = 0.76;
    const DESAT: f32 = 0.15;
    let c = c.max(Vec3::ZERO);
    let x = c.min_elem();
    let offset = if x < 0.08 { x - 6.25 * x * x } else { 0.04 };
    let c = c - Vec3::splat(offset);
    let peak = c.max_elem();
    if peak < START { return c.clamp(0.0, 1.0); }
    let d = 1.0 - START;
    let new_peak = 1.0 - d * d / (peak + d - START);
    let scale = new_peak / peak;
    let g = 1.0 - 1.0 / (DESAT * (peak - new_peak) + 1.0);
    (c * (scale * (1.0 - g)) + Vec3::splat(new_peak * g)).clamp(0.0, 1.0)
}

/// 257-entry runtime-built LUT for the EaryChow AgX sigmoid curve (0 KB binary, eliminates 6× powf/px!).
#[inline(always)]
fn agx_sigmoid_lut(x: f32) -> f32 {
    static LUT: std::sync::OnceLock<[f32; 257]> = std::sync::OnceLock::new();
    let tbl = LUT.get_or_init(|| {
        const XP: f32 = 0.60606061;
        const YP: f32 = 0.48943709;
        const D: f32 = -1.45454545;
        const E: f32 = 2.4;
        let mut a = [0.0f32; 257];
        for i in 0..=256 {
            let t = i as f32 * (1.0 / 256.0);
            let (ca, cb, cc) = if t < XP {
                (-1.144175_f32, 35.355953_f32, -58.337322_f32)
            } else {
                (0.904968_f32, -27.964273_f32, 46.141050_f32)
            };
            let denom = (1.0 + ca * (t - XP) * (cb + cc * t).abs().sqrt()).abs().max(1e-6).powf(1.0 / 1.5);
            let y = (YP + (D + E * t) / denom).clamp(0.0, 1.0);
            // Quantize to 1/65536 so arm64/x86_64/wasm32 produce bit-identical AgX output
            a[i] = (y.powf(2.4) * 65536.0).round() * (1.0 / 65536.0);
        }
        a
    });
    let f = x * 256.0;
    let i0 = (f as usize).min(255);
    let frac = f - i0 as f32;
    tbl[i0] + (tbl[i0 + 1] - tbl[i0]) * frac
}

/// EaryChow Blender-Exact Analytical AgX (2025, 0 KB LUT) + optional Punchy / High Contrast look.
#[inline]
pub fn tonemap_agx(c: Vec3, look: ToneMapper) -> Vec3 {
    const M_IN: [[f32; 3]; 3] = [
        [0.544814746, 0.373787398, 0.081397855],
        [0.140416948, 0.754137555, 0.105445497],
        [0.088810420, 0.178871756, 0.732317824],
    ];
    const M_OUT: [[f32; 3]; 3] = [
        [ 1.964887412, -0.855988496, -0.108898916],
        [-0.299313365,  1.326397965, -0.027084600],
        [-0.164352743, -0.238183969,  1.402536712],
    ];
    let c = c.max(Vec3::ZERO);
    let v = [
        M_IN[0][0] * c.x + M_IN[0][1] * c.y + M_IN[0][2] * c.z,
        M_IN[1][0] * c.x + M_IN[1][1] * c.y + M_IN[1][2] * c.z,
        M_IN[2][0] * c.x + M_IN[2][1] * c.y + M_IN[2][2] * c.z,
    ];
    let sigmoid = |val: f32| -> f32 {
        let x = ((val.max(2e-10).log2() + 12.4739312) * (1.0 / 16.5)).clamp(0.0, 1.0);
        agx_sigmoid_lut(x)
    };
    let s = [sigmoid(v[0]), sigmoid(v[1]), sigmoid(v[2])];
    let mut out = Vec3::new(
        M_OUT[0][0] * s[0] + M_OUT[0][1] * s[1] + M_OUT[0][2] * s[2],
        M_OUT[1][0] * s[0] + M_OUT[1][1] * s[1] + M_OUT[1][2] * s[2],
        M_OUT[2][0] * s[0] + M_OUT[2][1] * s[1] + M_OUT[2][2] * s[2],
    ).clamp(0.0, 1.0);

    // Optional Blender AgX CDL looks
    match look {
        ToneMapper::AgxPunchy => {
            let l = out.luminance();
            out = Vec3::new(out.x.powf(1.22), out.y.powf(1.22), out.z.powf(1.22));
            let l2 = out.luminance();
            out = Vec3::splat(l2).lerp(out, 1.25).clamp(0.0, 1.0);
            let _ = l;
        }
        ToneMapper::AgxHighContrast => {
            out = Vec3::new(out.x.powf(1.38), out.y.powf(1.38), out.z.powf(1.38));
            let l2 = out.luminance();
            out = Vec3::splat(l2).lerp(out, 1.35).clamp(0.0, 1.0);
        }
        _ => {}
    }
    out
}

/// Stephen Hill's `ACESFitted` analytical tone mapper (~25 FLOPs/px, 0 KB LUT).
#[inline]
pub fn tonemap_aces_fitted(c: Vec3) -> Vec3 {
    let c = c.max(Vec3::ZERO);
    let v = Vec3::new(
        0.59719 * c.x + 0.35458 * c.y + 0.04823 * c.z,
        0.07600 * c.x + 0.90834 * c.y + 0.01566 * c.z,
        0.02840 * c.x + 0.13383 * c.y + 0.83777 * c.z,
    );
    let rrt = |x: f32| (x * (x + 0.0245786) - 0.000090537) / (x * (0.983729 * x + 0.4329510) + 0.238081);
    let a = Vec3::new(rrt(v.x), rrt(v.y), rrt(v.z));
    Vec3::new(
        1.60475 * a.x - 0.53108 * a.y - 0.07367 * a.z,
        -0.10208 * a.x + 1.10813 * a.y - 0.00605 * a.z,
        -0.00327 * a.x - 0.07276 * a.y + 1.07602 * a.z,
    ).clamp(0.0, 1.0)
}

#[inline]
pub fn apply_tonemap(c: Vec3, tm: ToneMapper) -> Vec3 {
    match tm {
        ToneMapper::Agx | ToneMapper::AgxPunchy | ToneMapper::AgxHighContrast => tonemap_agx(c, tm),
        ToneMapper::PbrNeutral => tonemap_pbr_neutral(c),
        ToneMapper::AcesFitted => tonemap_aces_fitted(c),
        ToneMapper::Filmic => tonemap_filmic(c),
        ToneMapper::Standard => c.clamp(0.0, 1.0),
    }
}

include!("filmic_lut.rs");

/// Neutral Filmic in Blender's log2 allocation. Its symmetric desaturation cube
/// depends only on the channel and the brightest channel. The two triangles in
/// each grid cell reproduce the cube's tetrahedral interpolation.
fn tonemap_filmic(c: Vec3) -> Vec3 {
    let log = |v: f32| ((v.max(1e-10).log2() + 12.473_931) * (32.0 / 25.0)).clamp(0.0, 32.0);
    let peak = log(c.max_elem());
    let row = (peak as usize).min(31);
    let fy = peak - row as f32;
    let channel = |v| {
        let x = log(v);
        let col = (x as usize).min(31);
        let fx = x - col as f32;
        let i = row * 33 + col;
        let at = |n: usize| FILMIC_LUT[n] as f32;
        let level = if fy >= fx {
            (1.0 - fy) * at(i) + (fy - fx) * at(i + 33) + fx * at(i + 34)
        } else {
            (1.0 - fx) * at(i) + (fx - fy) * at(i + 1) + fy * at(i + 34)
        };
        let t = (level * (512.0 / (65535.0 * 0.66))).clamp(0.0, 512.0);
        let j = (t as usize).min(511);
        let a = at(1089 + j);
        jolteon_ir::srgb_to_linear((a + (at(1090 + j) - a) * (t - j as f32)) / 65535.0)
    };
    Vec3::new(channel(c.x), channel(c.y), channel(c.z))
}

/// Convert scene-referred linear HDR buffer to display-referred 8-bit sRGB RGBA with 1-LSB dithering (parallel rows).
pub fn resolve_to_rgba8(
    buf: &RenderBuffers,
    tm: ToneMapper,
    exposure_ev: f32,
    auto_exposure: bool,
    transparent_bg: bool,
) -> Vec<u8> {
    let w = buf.width as usize;
    let h = buf.height as usize;
    let exp_scale = if auto_exposure {
        compute_auto_exposure_scale(&buf.beauty) * 2.0f32.powf(exposure_ev)
    } else {
        2.0f32.powf(exposure_ev)
    };
    let mut out = vec![0u8; w * h * 4];
    let out_ptr = out.as_mut_ptr() as usize;
    let beauty = &buf.beauty;
    let alpha = &buf.alpha;
    let obj_id = &buf.obj_id;

    parallel_for_chunks(h, |y| {
        let row = unsafe { std::slice::from_raw_parts_mut((out_ptr as *mut u8).add(y * w * 4), w * 4) };
        for x in 0..w {
            let idx = y * w + x;
            let raw = beauty[idx];
            let lin = if raw.is_finite() { raw * exp_scale } else { Vec3::ZERO };
            let mapped = apply_tonemap(lin, tm);
            let d1 = interleaved_gradient_noise(x as u32, y as u32);
            let d2 = interleaved_gradient_noise(x as u32 + 17, y as u32 + 31);
            let tpdf = (d1 - d2) * (1.0 / 255.0);
            let sr = fast_linear_to_srgb(mapped.x);
            let sg = fast_linear_to_srgb(mapped.y);
            let sb = fast_linear_to_srgb(mapped.z);
            let r = (sr + tpdf * (sr * 255.0).clamp(0.0, 1.0)).clamp(0.0, 1.0);
            let g = (sg + tpdf * (sg * 255.0).clamp(0.0, 1.0)).clamp(0.0, 1.0);
            let b = (sb + tpdf * (sb * 255.0).clamp(0.0, 1.0)).clamp(0.0, 1.0);
            let a = if transparent_bg && obj_id[idx] == 0 {
                0.0
            } else {
                alpha[idx].clamp(0.0, 1.0)
            };
            let o = x * 4;
            row[o] = (r * 255.0 + 0.5) as u8;
            row[o + 1] = (g * 255.0 + 0.5) as u8;
            row[o + 2] = (b * 255.0 + 0.5) as u8;
            row[o + 3] = (a * 255.0 + 0.5) as u8;
        }
    });
    out
}

/// Zero-allocation parallel linear-HDR slice tonemapper + sRGB RGBA8 resolver (for `relight_openexr`).
pub fn resolve_linear_to_rgba8(
    width: u32,
    height: u32,
    beauty: &[Vec3],
    alpha: &[f32],
    tm: ToneMapper,
    exposure_ev: f32,
    transparent_bg: bool,
) -> Vec<u8> {
    let w = width as usize;
    let h = height as usize;
    let exp_scale = 2.0f32.powf(exposure_ev);
    let mut out = vec![0u8; w * h * 4];
    let out_ptr = out.as_mut_ptr() as usize;

    parallel_for_chunks(h, |y| {
        let row = unsafe { std::slice::from_raw_parts_mut((out_ptr as *mut u8).add(y * w * 4), w * 4) };
        for x in 0..w {
            let idx = y * w + x;
            let raw = beauty[idx];
            let lin = if raw.is_finite() { raw * exp_scale } else { Vec3::ZERO };
            let mapped = apply_tonemap(lin, tm);
            let d1 = interleaved_gradient_noise(x as u32, y as u32);
            let d2 = interleaved_gradient_noise(x as u32 + 17, y as u32 + 31);
            let tpdf = (d1 - d2) * (1.0 / 255.0);
            let sr = fast_linear_to_srgb(mapped.x);
            let sg = fast_linear_to_srgb(mapped.y);
            let sb = fast_linear_to_srgb(mapped.z);
            let r = (sr + tpdf * (sr * 255.0).clamp(0.0, 1.0)).clamp(0.0, 1.0);
            let g = (sg + tpdf * (sg * 255.0).clamp(0.0, 1.0)).clamp(0.0, 1.0);
            let b = (sb + tpdf * (sb * 255.0).clamp(0.0, 1.0)).clamp(0.0, 1.0);
            let a = if transparent_bg {
                alpha[idx].clamp(0.0, 1.0)
            } else {
                1.0
            };
            let o = x * 4;
            row[o] = (r * 255.0 + 0.5) as u8;
            row[o + 1] = (g * 255.0 + 0.5) as u8;
            row[o + 2] = (b * 255.0 + 0.5) as u8;
            row[o + 3] = (a * 255.0 + 0.5) as u8;
        }
    });
    out
}
