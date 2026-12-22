//! A first-hit guide is a poor predictor of radiance when the aperture
//! covers more than a pixel. A human sees the integrated light, but the
//! diffuse/specular reconstruction otherwise remodulates it using whichever
//! surface was hit by sample 0. That creates grain shaped like geometry that
//! changes every frame, even at very high sample counts.
//!
//! In defocus only, use the full-aperture radiance estimate and its sampling
//! variance. Never average across time or warp a previous frame.

use jolteon_cpu::postfx::RenderBuffers;
use jolteon_ir::{Camera, Vec3};

fn aperture_weight(buf: &RenderBuffers, cam: &Camera) -> Vec<f32> {
    let (w, h) = (buf.width as usize, buf.height as usize);
    let tan = (0.5 * cam.fov_y_deg.to_radians()).tan();
    let aperture = cam.aperture_radius();
    if aperture <= 0. || tan <= 0. || w == 0 || h == 0 {
        return vec![0.; w * h];
    }

    // Thin-lens circle of confusion radius in output pixels. The depth AOV
    // stores a distance along a ray, while the focus plane is perpendicular
    // to the viewing direction. Convert near the pixel centre.
    let px = aperture * h as f32 / (2. * tan);
    let focal_diopters = 1. / cam.focus_distance;
    let mut confidence = Vec::with_capacity(w * h);
    let scale = tan / h as f32;
    let x0 = (1. + (2. * cam.shift_x - 1.) * w as f32) * scale;
    let y0 = (-1. + (1. + 2. * cam.shift_y) * h as f32) * scale;
    for y in 0..h {
        let v = y0 - 2. * y as f32 * scale;
        for x in 0..w {
            let u = x0 + 2. * x as f32 * scale;
            let distance = buf.depth[y * w + x];
            let diopters = if distance > 0. {
                (1. + u * u + v * v).sqrt() / distance
            } else {
                0.
            };
            let radius = (diopters - focal_diopters).abs() * px;
            let t = ((radius - 0.5) / 1.5).clamp(0., 1.);
            confidence.push(t * t * (3. - 2. * t));
        }
    }

    confidence
}

// One bright sample is not a bokeh disc. Reduce isolated MC outliers only
// when both the sampling uncertainty and the surrounding pixels agree.
// Retain exposure, hue, coherent highlights and contiguous emissive features.
fn suppress_spikes(raw: &[Vec3], variance: &[f32], cleaned: &mut [Vec3], w: usize, h: usize) {
    for (i, out) in cleaned.iter_mut().enumerate() {
        let y = i / w;
        let x = i % w;
        let l = raw[i].luminance();
        if variance[i] < 0.08 * l * l || l < 1e-6 {
            continue;
        }
        let mut peak = 0.0_f32;
        for v in y.saturating_sub(1)..=(y + 1).min(h - 1) {
            for u in x.saturating_sub(1)..=(x + 1).min(w - 1) {
                let j = v * w + u;
                if i != j {
                    peak = peak.max(raw[j].luminance());
                }
            }
        }
        let cap = peak * 1.6 + 0.01;
        if l > cap {
            *out = raw[i] * (cap / l);
        }
    }
}

/// OIDN consumes clean AOVs. Attenuate the *influence* of the single
/// random first surface in defocus, leaving full-aperture beauty untouched.
/// Smooth the blend across pixels so mixed silhouettes remain continuous.
/// Restore all original geometric AOVs for downstream masks, EXR and picking.
pub(crate) fn denoise_oidn(
    raw: &[Vec3],
    buf: &mut RenderBuffers,
    cam: &Camera,
    denoise_lgs: bool,
) -> Result<&'static str, String> {
    let (w, h) = (buf.width as usize, buf.height as usize);
    suppress_spikes(raw, &buf.variance, &mut buf.beauty, w, h);
    let mut weights = aperture_weight(buf, cam);
    let mut temp = vec![0.; weights.len()];
    for step in [1, w] {
        for (i, v) in temp.iter_mut().enumerate() {
            let x = if step == 1 { i % w } else { i / w };
            let size = if step == 1 { w } else { h };
            *v = weights[i] * 0.3125;
            for (j, fac) in [(1, 0.234375), (2, 0.09375), (3, 0.015625)] {
                *v +=
                    fac * (weights[i - j.min(x) * step] + weights[i + j.min(size - 1 - x) * step]);
            }
        }
        std::mem::swap(&mut weights, &mut temp);
    }
    let albedo = buf.albedo.clone();
    let normal = buf.normal.clone();
    let depth = buf.depth.clone();
    for (i, weight) in weights.into_iter().enumerate() {
        // Even a single blurred foreground obstruction (e.g. grass over
        // an in-focus face) corrupts first-hit guides. At 1/24 weighted
        // coverage, let OIDN recover detail from integrated light alone.
        let t = (weight * 24.).min(1.);
        if t == 0. {
            continue;
        }
        if !buf.depth[i].is_finite() {
            buf.depth[i] = 1e30;
        }
        buf.albedo[i] = albedo[i] * (1. - t) + Vec3::splat(0.5 * t);
        buf.normal[i] = normal[i] * (1. - t) + Vec3::Z * t;
    }
    let result = jolteon_cpu::oidn::denoise_buffers_with_lgs(buf, denoise_lgs);
    buf.albedo = albedo;
    buf.normal = normal;
    buf.depth = depth;
    if result.is_err() {
        buf.beauty.copy_from_slice(raw);
    }
    result
}

pub(crate) fn reconstruct(raw: &[Vec3], buf: &mut RenderBuffers, cam: &Camera) {
    let (w, h) = (buf.width as usize, buf.height as usize);
    if w == 0 || h == 0 {
        return;
    }
    let confidence = aperture_weight(buf, cam);
    let mut clean = raw.to_vec();
    suppress_spikes(raw, &buf.variance, &mut clean, w, h);
    let raw = clean.as_slice();
    let mut pass = vec![Vec3::ZERO; raw.len()];

    // One-pixel Gaussian neighbourhood. Smooth the *selection* of externally
    // reconstructed vs integrated radiance across mixed aperture footprints.
    // Use Welford's variance of the sample mean to remove MC noise while
    // retaining colour transitions, specular edges and bright bokeh.
    let smooth = |step: usize, prev: &[Vec3], destination: &mut [Vec3]| {
        std::thread::scope(|scope| {
            let threads = std::thread::available_parallelism()
                .map_or(1, usize::from)
                .min(12);
            let rows = h.div_ceil(threads).max(8);
            let variance = &buf.variance;
            let confidence = &confidence;
            for (chunk, dst) in destination.chunks_mut(rows * w).enumerate() {
                scope.spawn(move || {
                    for (within, result) in dst.iter_mut().enumerate() {
                        let i = chunk * rows * w + within;
                        let x = i % w;
                        let y = i / w;
                        let center = prev[i];
                        let mut confidence_sum = 0.;
                        let mut spatial_sum = 0.;
                        let mut sum = Vec3::ZERO;
                        let mut weight = 0.;
                        for v in ((if y >= step { y - step } else { y })..=(y + step).min(h - 1))
                            .step_by(step)
                        {
                            for u in ((if x >= step { x - step } else { x })
                                ..=(x + step).min(w - 1))
                                .step_by(step)
                            {
                                let j = v * w + u;
                                let spatial =
                                    (if x == u { 2. } else { 1. }) * (if y == v { 2. } else { 1. });
                                spatial_sum += spatial;
                                confidence_sum += spatial * confidence[j];
                                let d = (prev[j] - center).len_sq();
                                let signal = (center.len_sq() + prev[j].len_sq()) * 0.002;
                                let noise = 18. / (step * step) as f32
                                    * (variance[i] + variance[j]).max(0.);
                                let total = signal + noise + 1e-8;
                                let ww = spatial * total / (total + d);
                                weight += ww;
                                sum += prev[j] * ww;
                            }
                        }
                        let t = if step == 1 {
                            1.
                        } else {
                            (confidence_sum * 1.5 / spatial_sum).min(1.)
                        };
                        if t > 0. && weight > 0. {
                            *result = *result * (1. - t) + sum * (t / weight);
                        }
                    }
                });
            }
        });
    };
    smooth(1, raw, &mut pass);
    smooth(2, &pass, &mut buf.beauty);
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn fireflies_require_isolation_and_noise() {
        let mut raw = vec![Vec3::splat(0.1); 25];
        for i in [0, 6, 12, 24] {
            raw[i] = Vec3::splat(8.);
        }
        let mut filtered = raw.clone();
        suppress_spikes(&raw, &[0.; 25], &mut filtered, 5, 5);
        assert_eq!(filtered, raw);
        suppress_spikes(&raw, &[64.; 25], &mut filtered, 5, 5);
        assert!(filtered[24].x < 0.2);
        assert_eq!(filtered[12].x, 8.);
    }

    #[test]
    fn lens_filter_keeps_real_first_hits_for_depth_and_exr() {
        let mut buf = RenderBuffers::new(80, 64, 0);
        buf.beauty.fill(Vec3::splat(0.15));
        buf.albedo.fill(Vec3::splat(0.25));
        buf.normal.fill(Vec3::Y);
        buf.depth.fill(0.15);
        buf.depth[5] = f32::INFINITY;
        let before = buf.clone();
        let camera = Camera {
            fov_y_deg: 30.,
            focus_distance: 1.,
            f_stop: 1.6,
            ..Camera::default()
        };
        let result = denoise_oidn(&before.beauty, &mut buf, &camera, false);
        if jolteon_cpu::oidn::is_available() {
            assert!(result.is_ok());
        }
        assert_eq!(buf.depth, before.depth);
        assert_eq!(buf.albedo, before.albedo);
        assert_eq!(buf.normal, before.normal);
        assert!(buf.beauty.iter().all(|v| v.is_finite()));
    }

    #[test]
    fn selective_lens_reconstruction_keeps_coherent_subject_and_hdr() {
        let mut b = RenderBuffers::new(5, 5, 0);
        b.depth.fill(0.5);
        b.beauty.fill(Vec3::splat(0.2));
        let raw = vec![Vec3::splat(1.7); 25];
        let mut c = Camera {
            fov_y_deg: 8.,
            focus_distance: 0.5,
            ..Camera::default()
        };
        reconstruct(&raw, &mut b, &c);
        assert_eq!(b.beauty[12].x, 0.2); // pinhole
        c.f_stop = 1.;
        reconstruct(&raw, &mut b, &c);
        assert_eq!(b.beauty[12].x, 0.2); // in focus
        b.depth.fill(0.1);
        reconstruct(&raw, &mut b, &c);
        assert!(b.beauty.iter().all(|v| (v.x - 1.7).abs() < 1e-5)); // integrated HDR, incl. corners
    }
}
