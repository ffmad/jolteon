//! Physically based Chiang, Bitterli, Tappan & Burley (EGSR 2016) / Marschner (2003) Hair BSDF.
//!
//! Models cylindrical keratin fibers with 4 analytical scattering lobes:
//! - `p = 0` (`R`): primary specular reflection off tilted cuticle scales (shifted toward root by `-2*alpha`)
//! - `p = 1` (`TT`): single-transmission through fiber interior (rich melanin-tinted backlit glow)
//! - `p = 2` (`TRT`): internal reflection + transmission (warm colored secondary specular sheen shifted toward tip by `+4*alpha`)
//! - `p = 3` (`TRRT+`): geometric-series remainder of all higher internal reflections (exact 100% energy conservation at `sigma_a = 0`)
//!
//! Uses spherical solid-angle normalization (`int_{S^2} S(wo, wi) dwi = 1` at `sigma_a = 0`) with NO
//! extra `|dot(n, wi)|` cosine factor, eliminating grazing singularities and ensuring exact MIS.

use crate::bsdf::{fresnel_dielectric, BsdfSample, SurfacePoint};
use jolteon_ir::{Vec2, Vec3, PI, TAU};

const P_MAX: usize = 3; // lobes 0=R, 1=TT, 2=TRT, 3=TRRT+

#[inline(always)]
fn wrap_pi(mut a: f32) -> f32 {
    while a > PI {
        a -= TAU;
    }
    while a < -PI {
        a += TAU;
    }
    a
}

/// Modified Bessel function of the first kind `I_0(x)` (exact 10-term series for `x <= 12`).
#[inline(always)]
fn bessel_i0(x: f32) -> f32 {
    let mut val = 1.0f32;
    let mut term = 1.0f32;
    let x2_4 = 0.25 * x * x;
    for k in 1..=10 {
        let kf = k as f32;
        term *= x2_4 / (kf * kf);
        val += term;
        if term < val * 1e-7 {
            break;
        }
    }
    val
}

/// Overflow-free `ln(I_0(x))` across all `x >= 0` (exact series <= 12, asymptotic > 12).
#[inline(always)]
fn log_bessel_i0(x: f32) -> f32 {
    let ax = x.abs();
    if ax > 12.0 {
        ax + 0.5 * (-TAU.ln() + (1.0 / ax).ln() + 1.0 / (8.0 * ax))
    } else {
        bessel_i0(ax).max(1e-30).ln()
    }
}

/// Chiang (2016) Eq. (4) longitudinal scattering function `M_p`, normalized over `d(sin_theta_i)`.
#[inline(always)]
fn hair_mp(cos_ti: f32, cos_to: f32, sin_ti: f32, sin_to: f32, v: f32) -> f32 {
    let v = v.max(1e-4);
    let a = cos_ti * cos_to / v;
    let b = sin_ti * sin_to / v;
    if v <= 0.1 {
        let e = log_bessel_i0(a) - b - (1.0 / v) + 0.693_147_2 + (1.0 / (2.0 * v)).ln();
        if e < -80.0 { 0.0 } else { e.exp() }
    } else {
        let denom = (1.0 / v).sinh() * 2.0 * v;
        ((-b).exp() * bessel_i0(a)) / denom.max(1e-30)
    }
}

#[inline(always)]
fn logistic(x: f32, s: f32) -> f32 {
    let ax = x.abs();
    let e = (-ax / s).exp();
    e / (s * (1.0 + e) * (1.0 + e))
}

#[inline(always)]
fn logistic_cdf(x: f32, s: f32) -> f32 {
    1.0 / (1.0 + (-x / s).exp())
}

#[inline(always)]
fn trimmed_logistic(x: f32, s: f32) -> f32 {
    let k = (logistic_cdf(PI, s) - logistic_cdf(-PI, s)).max(1e-6);
    logistic(x, s) / k
}

#[inline(always)]
fn sample_trimmed_logistic(u: f32, s: f32) -> f32 {
    let c_min = logistic_cdf(-PI, s);
    let c_max = logistic_cdf(PI, s);
    let c = (c_min + u.clamp(1e-6, 1.0 - 1e-6) * (c_max - c_min)).clamp(1e-6, 1.0 - 1e-6);
    (-s * (1.0 / c - 1.0).ln()).clamp(-PI, PI)
}

#[inline(always)]
fn hair_phi_p(p: usize, gamma_o: f32, gamma_t: f32) -> f32 {
    2.0 * (p as f32) * gamma_t - 2.0 * gamma_o + (p as f32) * PI
}

#[inline(always)]
fn hair_np(phi: f32, p: usize, s: f32, gamma_o: f32, gamma_t: f32) -> f32 {
    if p >= P_MAX {
        return 1.0 / TAU;
    }
    let dphi = wrap_pi(phi - hair_phi_p(p, gamma_o, gamma_t));
    trimmed_logistic(dphi, s)
}

struct HairFrame {
    u_t: Vec3,
    u_x: Vec3,
    u_y: Vec3,
    gamma_o: f32,
    gamma_t: f32,
    v: [f32; P_MAX + 1],
    s: f32,
    ap: [Vec3; P_MAX + 1],
    ap_pdf: [f32; P_MAX + 1],
    sin_to_p: [f32; P_MAX + 1],
    cos_to_p: [f32; P_MAX + 1],
}

#[inline]
fn build_hair_frame(sp: &SurfacePoint, wo_w: Vec3) -> HairFrame {
    // Fiber tangent runs root -> tip along `sp.onb.t`; smooth radial normal is `sp.shading_n`.
    let u_t = sp.onb.t.try_normalize().unwrap_or(Vec3::Z);
    let n_c = (sp.shading_n - u_t * sp.shading_n.dot(u_t))
        .try_normalize()
        .unwrap_or_else(|| {
            let up = if u_t.z.abs() < 0.9 { Vec3::Z } else { Vec3::X };
            up.cross(u_t).normalize()
        });

    let sin_to = wo_w.dot(u_t).clamp(-0.9999, 0.9999);
    let cos_to = (1.0 - sin_to * sin_to).max(1e-6).sqrt();
    let wo_p_raw = wo_w - u_t * sin_to;
    let u_x = wo_p_raw.try_normalize().unwrap_or(n_c);
    let u_y = u_t.cross(u_x).normalize();

    // Exact cylindrical impact parameter h = sin(gamma_o) in [-1, 1] from smooth radial normal
    let h = u_x.dot(u_t.cross(n_c)).clamp(-0.999, 0.999);
    let gamma_o = h.asin();
    let cos_gamma_o = (1.0 - h * h).max(1e-6).sqrt();

    let eta = sp.ior.clamp(1.01, 2.5);
    let var = sp.coat_weight.clamp(0.0, 1.0);
    let u_along = sp.uv.x.clamp(0.0, 1.0);
    let r_seed = (sp.uv.y * 13.37 + 0.17).fract();
    // Per-strand cuticle roughness jitter + subtle tip fraying (0 when var == 0 for white furnace)
    let bm = (sp.roughness * (1.0 + (r_seed - 0.5) * 0.32 * var)
        + 0.08 * u_along * u_along * var)
        .clamp(0.05, 1.0);
    let bn = (sp.coat_roughness * (1.0 + (r_seed - 0.5) * 0.24 * var)).clamp(0.05, 1.0);
    let alpha = sp.sss_anisotropy.clamp(-0.22, 0.22); // cuticle tilt in radians

    // Longitudinal variances v[0..3] (Chiang 2016 Eq. 7)
    let bm2 = bm * bm;
    let bm20 = bm2.powi(10);
    let v0_sqrt = 0.726 * bm + 0.812 * bm2 + 3.7 * bm20;
    let v0 = (v0_sqrt * v0_sqrt).max(1e-4);
    let v = [v0, 0.25 * v0, 4.0 * v0, 4.0 * v0];

    // Azimuthal logistic scale s (Chiang 2016 Eq. 8)
    let bn2 = bn * bn;
    let bn22 = bn2.powi(11);
    let s = (0.626_657_07 * (0.265 * bn + 1.194 * bn2 + 5.372 * bn22)).max(1e-4);

    // Bravais modified index & interior transmission factor T
    let sin_theta_t = (sin_to / eta).clamp(-0.9999, 0.9999);
    let cos_theta_t = (1.0 - sin_theta_t * sin_theta_t).max(1e-4).sqrt();
    let eta_p = (eta * eta - sin_to * sin_to).max(1e-4).sqrt() / cos_to.max(1e-4);
    let sin_gamma_t = (h / eta_p).clamp(-0.9999, 0.9999);
    let cos_gamma_t = (1.0 - sin_gamma_t * sin_gamma_t).max(1e-6).sqrt();
    let gamma_t = sin_gamma_t.asin();

    // Per-strand melanin variation + root-to-tip photobleaching + soft scalp-root absorption depth.
    // Modulates `sigma_a` purely so `sigma_a == 0` (white furnace) remains 100% energy-conserving.
    let mel_jitter = if var > 1e-4 {
        let root_t = (1.0 - (u_along / 0.18).clamp(0.0, 1.0)).powi(2);
        let root_tip = (1.16 - 0.36 * u_along) * (1.0 + 0.55 * root_t);
        let strand_j = 1.0 + (sp.uv.y - 0.5) * 1.10 * var;
        (strand_j * (1.0 + (root_tip - 1.0) * var)).max(0.15)
    } else {
        1.0
    };
    let sigma_a = sp.sss_radius.max(Vec3::ZERO) * mel_jitter;
    let path_len = 2.0 * cos_gamma_t / cos_theta_t;
    let t_col = Vec3::new(
        (-sigma_a.x * path_len).exp(),
        (-sigma_a.y * path_len).exp(),
        (-sigma_a.z * path_len).exp(),
    );

    // Exact Fresnel + geometric-series lobe attenuations A_p (sums to 1.0 when sigma_a = 0!)
    let cos_inc = (cos_to * cos_gamma_o).clamp(0.0, 1.0);
    let f = fresnel_dielectric(cos_inc, 1.0, eta).clamp(0.0, 0.9999);
    let omf = 1.0 - f;
    let a0 = Vec3::splat(f);
    let a1 = t_col * (omf * omf);
    let a2 = a1 * t_col * f;
    let a3 = Vec3::new(
        (a2.x * f * t_col.x) / (1.0 - t_col.x * f).max(1e-4),
        (a2.y * f * t_col.y) / (1.0 - t_col.y * f).max(1e-4),
        (a2.z * f * t_col.z) / (1.0 - t_col.z * f).max(1e-4),
    );
    let ap = [a0, a1, a2, a3];

    let mut w = [
        a0.luminance().max(1e-6),
        a1.luminance().max(1e-6),
        a2.luminance().max(1e-6),
        a3.luminance().max(1e-6),
    ];
    let w_sum = w[0] + w[1] + w[2] + w[3];
    for wi in &mut w {
        *wi /= w_sum;
    }

    // Cuticle scale tilt shifts for R (-2a), TT (+a), TRT (+4a), TRRT (0)
    let shift = |ang: f32| -> (f32, f32) {
        let (sa, ca) = ang.sin_cos();
        let st = (sin_to * ca + cos_to * sa).clamp(-0.9999, 0.9999);
        let ct = (1.0 - st * st).max(1e-6).sqrt();
        (st, ct)
    };
    let (s0, c0) = shift(-2.0 * alpha);
    let (s1, c1) = shift(alpha);
    let (s2, c2) = shift(4.0 * alpha);
    let sin_to_p = [s0, s1, s2, sin_to];
    let cos_to_p = [c0, c1, c2, cos_to];

    HairFrame {
        u_t,
        u_x,
        u_y,
        gamma_o,
        gamma_t,
        v,
        s,
        ap,
        ap_pdf: w,
        sin_to_p,
        cos_to_p,
    }
}

/// Evaluate spherical hair scattering function `S(wo, wi)` (integrated directly over `dwi`, no `|ndl|`).
pub fn eval_hair_bsdf(sp: &SurfacePoint, wo_w: Vec3, wi_w: Vec3) -> Vec3 {
    let hf = build_hair_frame(sp, wo_w);
    let sin_ti = wi_w.dot(hf.u_t).clamp(-0.9999, 0.9999);
    let cos_ti = (1.0 - sin_ti * sin_ti).max(1e-6).sqrt();
    let wi_p = wi_w - hf.u_t * sin_ti;
    let phi = wi_p.dot(hf.u_y).atan2(wi_p.dot(hf.u_x));

    let mut sum = Vec3::ZERO;
    for p in 0..=P_MAX {
        let mp = hair_mp(cos_ti, hf.cos_to_p[p], sin_ti, hf.sin_to_p[p], hf.v[p]);
        let np = hair_np(phi, p, hf.s, hf.gamma_o, hf.gamma_t);
        sum += hf.ap[p] * (mp * np);
    }
    if sum.is_finite() { sum.max(Vec3::ZERO) } else { Vec3::ZERO }
}

/// Evaluate hair solid-angle sampling PDF `p(wi | wo)` matching `sample_hair_bsdf`.
pub fn eval_hair_bsdf_pdf(sp: &SurfacePoint, wo_w: Vec3, wi_w: Vec3) -> f32 {
    let hf = build_hair_frame(sp, wo_w);
    let sin_ti = wi_w.dot(hf.u_t).clamp(-0.9999, 0.9999);
    let cos_ti = (1.0 - sin_ti * sin_ti).max(1e-6).sqrt();
    let wi_p = wi_w - hf.u_t * sin_ti;
    let phi = wi_p.dot(hf.u_y).atan2(wi_p.dot(hf.u_x));

    let mut pdf = 0.0f32;
    for p in 0..=P_MAX {
        let mp = hair_mp(cos_ti, hf.cos_to_p[p], sin_ti, hf.sin_to_p[p], hf.v[p]);
        let np = hair_np(phi, p, hf.s, hf.gamma_o, hf.gamma_t);
        pdf += hf.ap_pdf[p] * mp * np;
    }
    if pdf.is_finite() { pdf.max(0.0) } else { 0.0 }
}

/// Exact analytical Chiang (2016) importance sampling across R, TT, TRT, TRRT lobes.
pub fn sample_hair_bsdf(sp: &SurfacePoint, wo_w: Vec3, u_lobe: f32, u: Vec2, u_phi: f32) -> Option<BsdfSample> {
    let hf = build_hair_frame(sp, wo_w);
    // 1. Pick lobe p according to ap_pdf
    let mut p_sel = P_MAX;
    let mut acc = 0.0f32;
    for p in 0..=P_MAX {
        acc += hf.ap_pdf[p];
        if u_lobe <= acc {
            p_sel = p;
            break;
        }
    }

    // 2. Sample longitudinal sin(theta_i) from exact M_p inverse CDF (Chiang 2016 Section 4.1)
    let vp = hf.v[p_sel];
    let ux = u.x.clamp(1e-6, 1.0 - 1e-6);
    let e_m2v = (-2.0 / vp).exp();
    let cos_theta = (1.0 + vp * (ux + (1.0 - ux) * e_m2v).max(1e-30).ln()).clamp(-1.0, 1.0);
    let sin_theta = (1.0 - cos_theta * cos_theta).max(0.0).sqrt();
    let cos_phi_m = (TAU * u.y).cos();
    let sin_ti = (-cos_theta * hf.sin_to_p[p_sel] + sin_theta * cos_phi_m * hf.cos_to_p[p_sel])
        .clamp(-0.9999, 0.9999);
    let cos_ti = (1.0 - sin_ti * sin_ti).max(1e-6).sqrt();

    // 3. Sample azimuthal phi from exact trimmed-logistic inverse CDF (or uniform for TRRT)
    let dphi = if p_sel < P_MAX {
        sample_trimmed_logistic(u_phi, hf.s)
    } else {
        (2.0 * u_phi - 1.0) * PI
    };
    let phi = wrap_pi(hair_phi_p(p_sel, hf.gamma_o, hf.gamma_t) + dphi);

    // 4. Construct world-space direction `wi`
    let (s_phi, c_phi) = phi.sin_cos();
    let wi = (hf.u_t * sin_ti + (hf.u_x * c_phi + hf.u_y * s_phi) * cos_ti).normalize();

    // 5. Evaluate full mixture `S` and `pdf` for exact MIS weight
    let mut s_val = Vec3::ZERO;
    let mut pdf = 0.0f32;
    for p in 0..=P_MAX {
        let mp = hair_mp(cos_ti, hf.cos_to_p[p], sin_ti, hf.sin_to_p[p], hf.v[p]);
        let np = hair_np(phi, p, hf.s, hf.gamma_o, hf.gamma_t);
        let mn = mp * np;
        s_val += hf.ap[p] * mn;
        pdf += hf.ap_pdf[p] * mn;
    }
    if pdf <= 1e-7 || !pdf.is_finite() || !s_val.is_finite() {
        return None;
    }
    let weight = (s_val / pdf).max(Vec3::ZERO);
    let is_transmission = sp.geom_n.dot(wi) < 0.0;
    Some(BsdfSample {
        wi,
        weight,
        pdf,
        is_delta: false,
        is_transmission,
        is_sss: false,
    })
}
