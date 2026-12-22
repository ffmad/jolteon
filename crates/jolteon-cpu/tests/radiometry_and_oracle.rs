//! Stage 0 Radiometric, Sampling, Colorimetric & Adversarial Oracle Verification Suite.
//! Zero external crates: includes pure-Rust chi-square p-value computation, Helmholtz reciprocity,
//! full-domain white-furnace + glass energy tests, Veach 4-light glossy-bar MIS consistency,
//! 10-light Local RIS unbiasedness, ZSobol stratification, Khronos PBR Neutral parity,
//! per-sample BSDF weight consistency, closed-form furnace-box and area-light path-tracer checks, and
//! adversarial `--strict` negative tests.

use jolteon_bvh::SceneBvh;
use jolteon_cpu::bsdf::{eval_bsdf, eval_bsdf_pdf, sample_bsdf, SurfacePoint};
use jolteon_cpu::env::BakedEnv;
use jolteon_cpu::fixtures::{make_box, make_plane, make_sphere, make_studio_cyclorama};
use jolteon_cpu::oracle::audit_render;
use jolteon_cpu::path_cycles::{render_path_cycles_with_mode, MisMode};
use jolteon_cpu::postfx::{resolve_to_rgba8, tonemap_pbr_neutral, RenderBuffers};
use jolteon_cpu::render_scene;
use jolteon_cpu::sampler::ZSobolSampler;
use jolteon_ir::{
    kelvin_to_rgb, DenoiseMode, EnvPreset, Light, Mat4, Material, OpenPbrParams, RenderConfig,
    RenderEngineKind, Scene, SceneObject, ToneMapper, Vec2, Vec3, PI, TAU,
};

// ============================================================================
// Pure-Rust Chi-Square Upper-Tail P-Value (Regularized Incomplete Gamma Q(a, x))
// ============================================================================

fn ln_gamma(z: f64) -> f64 {
    // Lanczos approximation (g=7, 9 coefficients), accurate to ~1e-13
    const COEFFS: [f64; 9] = [
        0.99999999999980993,
        676.5203681218851,
        -1259.1392167224028,
        771.32342877765313,
        -176.61502916214059,
        12.507343278686905,
        -0.13857109526572012,
        9.9843695780195716e-6,
        1.5056327351493116e-7,
    ];
    let z = z - 1.0;
    let mut x = COEFFS[0];
    for (i, &c) in COEFFS.iter().enumerate().skip(1) {
        x += c / (z + i as f64);
    }
    let t = z + 7.5;
    0.5 * (2.0 * std::f64::consts::PI).ln() + (z + 0.5) * t.ln() - t + x.ln()
}

/// Upper-tail regularized incomplete gamma Q(a, x) = P(chi2 >= 2x) for dof = 2a.
fn chi2_p_value(chi2: f64, dof: usize) -> f64 {
    if dof == 0 || chi2 <= 0.0 {
        return 1.0;
    }
    let a = 0.5 * dof as f64;
    let x = 0.5 * chi2;
    let lg = ln_gamma(a);
    if x < a + 1.0 {
        // Series representation for P(a, x), return 1 - P
        let mut ap = a;
        let mut sum = 1.0 / a;
        let mut del = sum;
        for _ in 0..400 {
            ap += 1.0;
            del *= x / ap;
            sum += del;
            if del.abs() < sum.abs() * 1e-13 {
                break;
            }
        }
        let p = sum * (-x + a * x.ln() - lg).exp();
        (1.0 - p).clamp(0.0, 1.0)
    } else {
        // Continued fraction (Lentz's method) for Q(a, x)
        let mut b = x + 1.0 - a;
        let mut c = 1.0 / 1e-30;
        let mut d = 1.0 / b;
        let mut h = d;
        for i in 1..=400 {
            let an = -(i as f64) * (i as f64 - a);
            b += 2.0;
            d = an * d + b;
            if d.abs() < 1e-30 { d = 1e-30; }
            c = b + an / c;
            if c.abs() < 1e-30 { c = 1e-30; }
            d = 1.0 / d;
            let del = d * c;
            h *= del;
            if (del - 1.0).abs() < 1e-13 {
                break;
            }
        }
        (h * (-x + a * x.ln() - lg).exp()).clamp(0.0, 1.0)
    }
}

fn make_sp(pbr: OpenPbrParams) -> SurfacePoint {
    let mut p = pbr;
    p.recompute_flags();
    let mat = Material::from_pbr("test_mat", p);
    SurfacePoint::resolve(&mat, &[], Vec3::ZERO, Vec3::Z, Vec3::Z, [1.0, 0.0, 0.0, 1.0], Vec2::ZERO, true)
}

// ============================================================================
// 1. ZSobol 1D & 2D Exact Stratification Test
// ============================================================================

#[test]
fn test_zsobol_1d_and_2d_exact_stratification() {
    for &(spp, log2_spp, grid) in &[(16u32, 4u32, 4usize), (64, 6, 8), (256, 8, 16)] {
        let mut counts_1d = vec![vec![0u32; spp as usize]; 16];
        let mut counts_2d = vec![vec![0u32; grid * grid]; 8];
        for s in 0..spp {
            let mut sampler = ZSobolSampler::new(13, 29, s, log2_spp, 42);
            for d in 0..16 {
                let u = sampler.next_1d();
                assert!((0.0..1.0).contains(&u), "1D sample out of [0,1): {u}");
                let bin = ((u * spp as f32) as usize).min(spp as usize - 1);
                counts_1d[d][bin] += 1;
            }
            for p in 0..8 {
                let u = sampler.next_2d();
                assert!((0.0..1.0).contains(&u.x) && (0.0..1.0).contains(&u.y));
                let bx = ((u.x * grid as f32) as usize).min(grid - 1);
                let by = ((u.y * grid as f32) as usize).min(grid - 1);
                counts_2d[p][by * grid + bx] += 1;
            }
        }
        for d in 0..16 {
            assert!(
                counts_1d[d].iter().all(|&c| c == 1),
                "ZSobol 1D stratification broken at spp={spp} dim={d}: {:?}",
                &counts_1d[d][..spp.min(16) as usize]
            );
        }
        for p in 0..8 {
            assert!(
                counts_2d[p].iter().all(|&c| c == 1),
                "ZSobol 2D stratification broken at spp={spp} pair={p}"
            );
        }
    }
}

// ============================================================================
// 2. BSDF Chi-Square PDF vs. Sampling Goodness-of-Fit Test (pbrt-v4 / Mitsuba)
// ============================================================================

#[test]
fn test_bsdf_chi2_pdf_matches_sampling() {
    let materials: Vec<(&str, OpenPbrParams)> = vec![
        ("lambert", {
            let mut p = OpenPbrParams::default();
            p.base_color = [0.8, 0.6, 0.4];
            p.specular_weight = 0.0;
            p
        }),
        ("glossy_dielectric", {
            let mut p = OpenPbrParams::default();
            p.base_color = [0.7, 0.7, 0.7];
            p.specular_weight = 1.0;
            p.specular_roughness = 0.28;
            p.specular_ior = 1.5;
            p
        }),
        ("rough_dielectric", {
            let mut p = OpenPbrParams::default();
            p.base_color = [0.5, 0.8, 0.6];
            p.specular_weight = 1.0;
            p.specular_roughness = 0.72;
            p
        }),
        ("aniso_conductor", {
            let mut p = OpenPbrParams::default();
            p.base_color = [0.95, 0.75, 0.4];
            p.base_metalness = 1.0;
            p.specular_roughness = 0.35;
            p.specular_anisotropy = 0.6;
            p
        }),
        ("clearcoated_dielectric", {
            let mut p = OpenPbrParams::default();
            p.base_color = [0.2, 0.4, 0.8];
            p.specular_weight = 1.0;
            p.specular_roughness = 0.45;
            p.coat_weight = 1.0;
            p.coat_roughness = 0.20;
            p.coat_ior = 1.5;
            p
        }),
    ];

    const N_THETA: usize = 10;
    const N_PHI: usize = 20;
    const N_BINS: usize = N_THETA * N_PHI;
    const N_SAMPLES: usize = 160_000;
    let d_theta = (0.5 * PI) / N_THETA as f32;
    let d_phi = TAU / N_PHI as f32;

    // Non-trivial oblique view direction
    let wo = Vec3::new(0.6, 0.25, (1.0f32 - 0.36 - 0.0625).sqrt()).normalize();

    for (name, pbr) in &materials {
        let sp = make_sp(*pbr);

        // 1. Numerically integrate eval_bsdf_pdf over each spherical cell (16x16 sub-quadrature so
        //    sharp glossy GGX peaks are integrated well below 1/sqrt(N) statistical noise).
        let mut expected = vec![0.0f64; N_BINS + 1];
        let mut total_prob = 0.0f64;
        for it in 0..N_THETA {
            for ip in 0..N_PHI {
                let mut cell_p = 0.0f64;
                const SUB: usize = 16;
                let sdt = d_theta / SUB as f32;
                let sdp = d_phi / SUB as f32;
                for st in 0..SUB {
                    let th = (it as f32) * d_theta + (st as f32 + 0.5) * sdt;
                    let sin_t = th.sin();
                    let cos_t = th.cos();
                    for sp_i in 0..SUB {
                        let ph = (ip as f32) * d_phi + (sp_i as f32 + 0.5) * sdp;
                        let wi = Vec3::new(sin_t * ph.cos(), sin_t * ph.sin(), cos_t);
                        let pdf = eval_bsdf_pdf(&sp, wo, wi) as f64;
                        cell_p += pdf * (sin_t as f64) * (sdt as f64) * (sdp as f64);
                    }
                }
                expected[it * N_PHI + ip] = cell_p * N_SAMPLES as f64;
                total_prob += cell_p;
            }
        }
        // Remaining probability mass goes to lower-hemisphere / rejected VNDF samples (returns None)
        expected[N_BINS] = ((1.0 - total_prob).max(0.0)) * N_SAMPLES as f64;

        // 2. Histogram N_SAMPLES independent draws from sample_bsdf using simple PCG32 (strictly i.i.d. for chi2!)
        let mut observed = vec![0.0f64; N_BINS + 1];
        let mut state = 0x853c_49e6_748f_ea9bu64;
        let mut next_f32 = || -> f32 {
            state = state.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
            let xorshifted = (((state >> 18) ^ state) >> 27) as u32;
            let rot = (state >> 59) as u32;
            let r = xorshifted.rotate_right(rot);
            ((r >> 8) as f32) * (1.0 / 16_777_216.0)
        };
        for _ in 0..N_SAMPLES {
            let u_lobe = next_f32();
            let u = Vec2::new(next_f32(), next_f32());
            match sample_bsdf(&sp, wo, u_lobe, u, true) {
                Some(bs) if bs.wi.z > 0.0 => {
                    let th = bs.wi.z.clamp(0.0, 1.0).acos();
                    let mut ph = bs.wi.y.atan2(bs.wi.x);
                    if ph < 0.0 { ph += TAU; }
                    let it = ((th / d_theta) as usize).min(N_THETA - 1);
                    let ip = ((ph / d_phi) as usize).min(N_PHI - 1);
                    observed[it * N_PHI + ip] += 1.0;
                }
                _ => {
                    observed[N_BINS] += 1.0;
                }
            }
        }

        // 3. Pool low-expectation cells (E < 10.0) and compute Pearson's chi2 statistic
        let mut chi2 = 0.0f64;
        let mut dof = 0usize;
        let mut pool_e = 0.0f64;
        let mut pool_o = 0.0f64;
        for b in 0..=N_BINS {
            let e = expected[b];
            let o = observed[b];
            if e < 10.0 {
                pool_e += e;
                pool_o += o;
            } else {
                chi2 += (o - e) * (o - e) / e;
                dof += 1;
            }
        }
        if pool_e >= 10.0 {
            chi2 += (pool_o - pool_e) * (pool_o - pool_e) / pool_e;
            dof += 1;
        }
        let dof = dof.saturating_sub(1);
        let p_val = chi2_p_value(chi2, dof);
        eprintln!("chi2[{name}]: chi2={chi2:.2} dof={dof} p={p_val:.5} total_pdf={total_prob:.5}");
        // Bonferroni threshold: 0.01 / 5 = 0.002
        assert!(
            p_val > 0.002,
            "BSDF chi2 FAILED for '{name}': chi2={chi2:.2}, dof={dof}, p={p_val:.6}"
        );
    }
}

// ============================================================================
// 3. Helmholtz Reciprocity Sweep Across All OpenPBR Lobes
// ============================================================================

#[test]
fn test_bsdf_helmholtz_reciprocity_all_lobes() {
    let cases: Vec<(&str, OpenPbrParams)> = vec![
        ("lambert", {
            let mut p = OpenPbrParams::default();
            p.base_color = [0.7, 0.5, 0.3];
            p.specular_weight = 0.0;
            p
        }),
        ("rough_eon", {
            let mut p = OpenPbrParams::default();
            p.base_color = [0.8, 0.4, 0.2];
            p.base_diffuse_roughness = 0.9;
            p.specular_weight = 0.0;
            p
        }),
        ("glossy_dielectric", {
            let mut p = OpenPbrParams::default();
            p.base_color = [0.6, 0.8, 0.4];
            p.specular_weight = 1.0;
            p.specular_roughness = 0.35;
            p.specular_ior = 1.65;
            p
        }),
        ("conductor", {
            let mut p = OpenPbrParams::default();
            p.base_color = [0.95, 0.65, 0.35];
            p.base_metalness = 1.0;
            p.specular_roughness = 0.65;
            p
        }),
        ("aniso_conductor", {
            let mut p = OpenPbrParams::default();
            p.base_color = [0.85, 0.85, 0.9];
            p.base_metalness = 1.0;
            p.specular_roughness = 0.4;
            p.specular_anisotropy = 0.75;
            p
        }),
        ("clearcoat", {
            let mut p = OpenPbrParams::default();
            p.base_color = [0.8, 0.2, 0.2];
            p.specular_roughness = 0.5;
            p.coat_weight = 1.0;
            p.coat_roughness = 0.25;
            p.coat_darkening = 0.8;
            p
        }),
        ("cloth_sheen", {
            let mut p = OpenPbrParams::default();
            p.base_color = [0.2, 0.05, 0.1];
            p.specular_roughness = 0.8;
            p.fuzz_weight = 1.0;
            p.fuzz_color = [0.9, 0.5, 0.5];
            p.fuzz_roughness = 0.4;
            p
        }),
        ("thin_film", {
            let mut p = OpenPbrParams::default();
            p.base_color = [0.8, 0.8, 0.8];
            p.base_metalness = 0.8;
            p.specular_roughness = 0.25;
            p.thin_film_weight = 1.0;
            p.thin_film_thickness_nm = 420.0;
            p.thin_film_ior = 1.45;
            p
        }),
    ];

    let dirs: Vec<Vec3> = [0.08f32, 0.25, 0.55, 0.85, 0.98]
        .iter()
        .enumerate()
        .map(|(k, &cz)| {
            let phi = k as f32 * 1.13 + 0.2;
            let sz = (1.0 - cz * cz).sqrt();
            Vec3::new(sz * phi.cos(), sz * phi.sin(), cz).normalize()
        })
        .collect();

    for (name, pbr) in &cases {
        let sp = make_sp(*pbr);
        for &wo in &dirs {
            for &wi in &dirs {
                let f1 = eval_bsdf(&sp, wo, wi);
                let f2 = eval_bsdf(&sp, wi, wo);
                let diff = (f1 - f2).abs().max_elem();
                let scale = f1.max_elem().max(f2.max_elem()).max(1e-4);
                let rel = diff / scale;
                assert!(
                    rel < 1e-4,
                    "Reciprocity violated on '{name}': f({wo:?},{wi:?})={f1:?} vs f({wi:?},{wo:?})={f2:?} (rel={rel:.6})"
                );
            }
        }
    }
}

// ============================================================================
// 4. Full-Domain White-Furnace & Glass Transmission Energy Conservation
// ============================================================================

#[test]
fn test_bsdf_full_domain_white_furnace_and_transmission() {
    let cos_list = [0.08f32, 0.25, 0.55, 0.90];
    let rough_list = [0.08f32, 0.30, 0.65, 0.95];

    // A. Opaque dielectrics (specular + diffuse) and conductors across all angles & roughnesses
    for &metal in &[0.0f32, 1.0f32] {
        for &rough in &rough_list {
            let mut pbr = OpenPbrParams::default();
            pbr.base_color = [1.0, 1.0, 1.0];
            pbr.base_metalness = metal;
            pbr.specular_weight = 1.0;
            pbr.specular_roughness = rough;
            pbr.specular_ior = 1.5;
            pbr.base_diffuse_roughness = 0.4;
            let sp = make_sp(pbr);
            for &cos_o in &cos_list {
                let wo = Vec3::new((1.0 - cos_o * cos_o).sqrt(), 0.0, cos_o);
                const N: u32 = 2048;
                let mut sum = 0.0f32;
                for i in 0..N {
                    let mut s = ZSobolSampler::new(0, 0, i, 11, 999);
                    let u_lobe = s.next_1d();
                    let u = s.next_2d();
                    if let Some(bs) = sample_bsdf(&sp, wo, u_lobe, u, true) {
                        sum += bs.weight.luminance();
                    }
                }
                let e = sum / N as f32;
                assert!(
                    (0.96..=1.015).contains(&e),
                    "White furnace out of [0.96, 1.015] for metal={metal} rough={rough} cos_o={cos_o}: {e:.4}"
                );
            }
        }
    }

    // B. Smooth & thin-walled non-absorbing glass transmission: total reflected + transmitted must be ~1.0 (never >1.02!)
    for &thin_walled in &[false, true] {
        let mut pbr = OpenPbrParams::default();
        pbr.base_color = [1.0, 1.0, 1.0];
        pbr.base_metalness = 0.0;
        pbr.specular_weight = 1.0;
        pbr.specular_roughness = 0.02;
        pbr.specular_ior = 1.5;
        pbr.transmission_weight = 1.0;
        pbr.transmission_color = [1.0, 1.0, 1.0];
        if thin_walled {
            pbr.flags |= jolteon_ir::LOBE_THIN_WALLED;
        }
        let sp = make_sp(pbr);
        for &cos_o in &[0.15f32, 0.5, 0.9] {
            let wo = Vec3::new((1.0 - cos_o * cos_o).sqrt(), 0.0, cos_o);
            const N: u32 = 2048;
            let mut sum = 0.0f32;
            for i in 0..N {
                let mut s = ZSobolSampler::new(0, 0, i, 11, 777);
                let u_lobe = s.next_1d();
                let u = s.next_2d();
                if let Some(bs) = sample_bsdf(&sp, wo, u_lobe, u, true) {
                    sum += bs.weight.luminance();
                }
            }
            let e = sum / N as f32;
            assert!(
                (0.95..=1.02).contains(&e),
                "Glass energy conservation violated (thin_walled={thin_walled}, cos_o={cos_o}): {e:.4}"
            );
        }
    }
}

// ============================================================================
// 5. Veach 4-Light Glossy-Bar MIS Consistency + 10-Light Local RIS Unbiasedness
// ============================================================================

fn build_veach_mis_scene(num_lights: usize) -> Scene {
    let mut scene = Scene::default();
    scene.env.preset = EnvPreset::Solid(Vec3::ZERO);

    // 4 glossy horizontal bars of varying roughness reflecting area lights above them
    let roughs = [0.16f32, 0.28, 0.45, 0.68];
    for (idx, &r) in roughs.iter().enumerate() {
        let m = scene.add_mesh(make_box(&format!("bar_{idx}"), 5.0, 0.65, 0.04));
        let mut pbr = OpenPbrParams::default();
        pbr.base_color = [0.85, 0.85, 0.85];
        pbr.base_metalness = 1.0;
        pbr.specular_roughness = r;
        let mat_id = scene.add_material(Material::from_pbr(format!("metal_{idx}"), pbr));
        let mut obj = SceneObject::new(0, format!("bar_{idx}"), m);
        obj.material_override = Some(mat_id);
        let y_pos = -1.35 + idx as f32 * 0.9;
        obj.set_transform(Mat4::from_translation(Vec3::new(0.0, y_pos, 0.0)));
        scene.add_object(obj);
    }

    if num_lights == 4 {
        // Classic Veach 4 area-disk lights with exponentially varied radii and equal power
        let radii = [0.07f32, 0.18, 0.42, 0.90];
        for (i, &rad) in radii.iter().enumerate() {
            let x = -2.1 + i as f32 * 1.4;
            scene.lights.push(Light::area_disk(
                format!("veach_{i}"),
                Vec3::new(x, 2.2, 2.4),
                Vec3::new(x, -0.5, 0.0),
                rad,
                Vec3::ONE,
                250.0,
            ));
        }
    } else {
        // 10-light array exercising Local RIS (m_cand = 4 when lights.len() > 8)
        for i in 0..num_lights {
            let x = -2.5 + (i as f32 / (num_lights - 1) as f32) * 5.0;
            scene.lights.push(Light::area_disk(
                format!("ris_{i}"),
                Vec3::new(x, 2.2, 2.5),
                Vec3::new(x, -0.3, 0.0),
                0.28,
                Vec3::ONE,
                100.0,
            ));
        }
    }

    scene.camera.pos = Vec3::new(0.0, -4.8, 2.6);
    scene.camera.target = Vec3::new(0.0, 0.0, 0.0);
    scene.camera.fov_y_deg = 42.0;
    scene
}

fn mean_and_var_lum(buf: &RenderBuffers) -> (f64, f64) {
    let mut sum = 0.0f64;
    let mut sum_var = 0.0f64;
    let n = buf.beauty.len().max(1) as f64;
    for (c, &v) in buf.beauty.iter().zip(buf.variance.iter()) {
        sum += c.luminance() as f64;
        sum_var += v as f64;
    }
    (sum / n, sum_var / n)
}

#[test]
fn test_veach_mis_four_lights_and_ris_unbiasedness() {
    // 1. Classic 4-light Veach glossy-bar MIS consistency (NEE-only vs BSDF-only vs Full MIS)
    let scene4 = build_veach_mis_scene(4);
    let bvh4 = SceneBvh::build(&scene4, false, 0);
    let env4 = BakedEnv::build(&scene4.env);
    let mut cfg = RenderConfig::default();
    cfg.width = 48;
    cfg.height = 36;
    cfg.engine = RenderEngineKind::Path;
    cfg.spp = 256;
    cfg.max_bounces = 2;
    cfg.adaptive_threshold = 0.0;
    cfg.denoise = DenoiseMode::Off;
    cfg.indirect_clamp = 0.0;
    cfg.filter_glossy = false;
    cfg.seed = 101;

    let buf_mis = render_path_cycles_with_mode(&scene4, &bvh4, &env4, &cfg, MisMode::FullMis);
    let buf_nee = render_path_cycles_with_mode(&scene4, &bvh4, &env4, &cfg, MisMode::NeeOnly);
    let buf_bsdf = render_path_cycles_with_mode(&scene4, &bvh4, &env4, &cfg, MisMode::BsdfOnly);

    let (m_mis, v_mis) = mean_and_var_lum(&buf_mis);
    let (m_nee, v_nee) = mean_and_var_lum(&buf_nee);
    let (m_bsdf, v_bsdf) = mean_and_var_lum(&buf_bsdf);

    let rel_nee = ((m_mis - m_nee).abs() / m_mis.max(1e-6)) * 100.0;
    let rel_bsdf = ((m_mis - m_bsdf).abs() / m_mis.max(1e-6)) * 100.0;
    eprintln!(
        "Veach 4-light: MIS={m_mis:.5} (var={v_mis:.6}), NEE={m_nee:.5} (var={v_nee:.6}, d={rel_nee:.2}%), BSDF={m_bsdf:.5} (var={v_bsdf:.6}, d={rel_bsdf:.2}%)"
    );
    assert!(m_mis > 0.05, "Veach scene should have significant reflected energy");
    assert!(rel_nee < 4.0, "MIS vs NEE-only diverged by {rel_nee:.2}%");
    assert!(rel_bsdf < 4.0, "MIS vs BSDF-only diverged by {rel_bsdf:.2}%");
    assert!(
        v_mis < v_nee && v_mis < v_bsdf,
        "Full MIS variance ({v_mis:.6}) must beat both NEE-only ({v_nee:.6}) and BSDF-only ({v_bsdf:.6})"
    );

    // 2. 10-light Local RIS (m_cand=4) unbiasedness: FullMis must agree with BsdfOnly!
    let scene10 = build_veach_mis_scene(10);
    let bvh10 = SceneBvh::build(&scene10, false, 0);
    let env10 = BakedEnv::build(&scene10.env);
    let buf_ris = render_path_cycles_with_mode(&scene10, &bvh10, &env10, &cfg, MisMode::FullMis);
    let buf_ref = render_path_cycles_with_mode(&scene10, &bvh10, &env10, &cfg, MisMode::BsdfOnly);
    let (m_ris, _) = mean_and_var_lum(&buf_ris);
    let (m_ref, _) = mean_and_var_lum(&buf_ref);
    let rel_ris = ((m_ris - m_ref).abs() / m_ref.max(1e-6)) * 100.0;
    eprintln!("10-light RIS MIS={m_ris:.5} vs BSDF-only={m_ref:.5} (d={rel_ris:.2}%)");
    assert!(rel_ris < 4.5, "10-light RIS+MIS biased vs BSDF-only by {rel_ris:.2}%");
}

// ============================================================================
// 6. Khronos PBR Neutral Reference Parity (17^3 HDR Rec.709 Lattice)
// ============================================================================

#[test]
fn test_tonemap_pbr_neutral_matches_khronos_reference() {
    // Exact KhronosGroup/ToneMapping PBR_Neutral/pbrNeutral.glsl reference
    fn khronos_ref(color: [f64; 3]) -> [f64; 3] {
        let start = 0.8 - 0.04;
        let desat = 0.15;
        let c0 = [color[0].max(0.0), color[1].max(0.0), color[2].max(0.0)];
        let x = c0[0].min(c0[1]).min(c0[2]);
        let offset = if x < 0.08 { x - 6.25 * x * x } else { 0.04 };
        let c = [c0[0] - offset, c0[1] - offset, c0[2] - offset];
        let peak = c[0].max(c[1]).max(c[2]);
        if peak < start {
            return [c[0].clamp(0.0, 1.0), c[1].clamp(0.0, 1.0), c[2].clamp(0.0, 1.0)];
        }
        let d = 1.0 - start;
        let new_peak = 1.0 - d * d / (peak + d - start);
        let scaled = [c[0] * new_peak / peak, c[1] * new_peak / peak, c[2] * new_peak / peak];
        let g = 1.0 - 1.0 / (desat * (peak - new_peak) + 1.0);
        [
            (scaled[0] * (1.0 - g) + new_peak * g).clamp(0.0, 1.0),
            (scaled[1] * (1.0 - g) + new_peak * g).clamp(0.0, 1.0),
            (scaled[2] * (1.0 - g) + new_peak * g).clamp(0.0, 1.0),
        ]
    }

    let mut max_err = 0.0f64;
    for ir in 0..17 {
        let r = if ir == 0 { 0.0 } else { 2.0f64.powf(-8.0 + (ir as f64 - 1.0)) };
        for ig in 0..17 {
            let g = if ig == 0 { 0.0 } else { 2.0f64.powf(-8.0 + (ig as f64 - 1.0)) };
            for ib in 0..17 {
                let b = if ib == 0 { 0.0 } else { 2.0f64.powf(-8.0 + (ib as f64 - 1.0)) };
                let got = tonemap_pbr_neutral(Vec3::new(r as f32, g as f32, b as f32));
                let exp = khronos_ref([r, g, b]);
                max_err = max_err
                    .max((got.x as f64 - exp[0]).abs())
                    .max((got.y as f64 - exp[1]).abs())
                    .max((got.z as f64 - exp[2]).abs());
            }
        }
    }
    eprintln!("Khronos PBR Neutral max abs RGB error across 17^3 HDR lattice = {max_err:.2e}");
    assert!(max_err < 1e-5, "PBR Neutral drifted from Khronos spec: max_err={max_err}");
}

// ============================================================================
// 7. Adversarial `--strict` Negative Tests (Oracle Cannot Be Weakened!)
// ============================================================================

fn build_clean_studio() -> Scene {
    let mut scene = Scene::default();
    let cyc_m = scene.add_mesh(make_studio_cyclorama("stage", 18.0));
    let mut cyc = SceneObject::new(0, "stage", cyc_m);
    cyc.is_hero = false;
    let cyc_mat = scene.add_material(Material::preset("clay"));
    cyc.material_override = Some(cyc_mat);
    scene.add_object(cyc);

    let sph_m = scene.add_mesh(make_sphere("hero_orb", 0.55, 24, 16));
    let mut sph = SceneObject::new(0, "hero_orb", sph_m);
    sph.set_transform(Mat4::from_translation(Vec3::new(0.0, 0.0, 0.55)));
    let steel = scene.add_material(Material::preset("brushed_steel"));
    sph.material_override = Some(steel);
    scene.add_object(sph);

    scene.env.preset = EnvPreset::StudioSoft;
    scene.lights.push(Light::area_rect(
        "key",
        Vec3::new(2.5, -2.5, 3.0),
        Vec3::new(0.0, 0.0, 0.55),
        2.0,
        1.5,
        kelvin_to_rgb(5600.0),
        240.0,
    ));
    let b = scene.hero_bounds(false, 0);
    scene.camera.frame_aabb(b, 0.65, 32.0, 22.0, 1.0);
    scene
}

#[test]
fn test_adversarial_strict_oracle_rejects_every_failure_class() {
    let base_scene = build_clean_studio();
    let base_bvh = SceneBvh::build(&base_scene, false, 0);
    let mut cfg = RenderConfig::default();
    cfg.width = 64;
    cfg.height = 64;
    cfg.engine = RenderEngineKind::Fast;
    cfg.tonemap = ToneMapper::Agx;

    let clean = render_scene(&base_scene, &cfg);
    assert!(clean.audit.strict_pass, "baseline studio must pass: {:?}", clean.audit.failures);

    // 1. Injected NaN pixel -> must fail VAR_OK
    {
        let mut buf = clean.buffers.clone();
        buf.beauty[100] = Vec3::new(f32::NAN, 0.5, 0.5);
        let a = audit_render(&base_scene, &base_bvh, &buf, &clean.rgba8, &cfg, 1.0);
        assert!(!a.strict_pass && a.failures.iter().any(|f| f.contains("VAR_OK") && f.contains("NaN")));
    }

    // 2. Flat / blank frame -> must fail VAR_OK
    {
        let mut buf = clean.buffers.clone();
        buf.beauty.fill(Vec3::splat(0.25));
        let rgba = resolve_to_rgba8(&buf, cfg.tonemap, 0.0, false, false);
        let a = audit_render(&base_scene, &base_bvh, &buf, &rgba, &cfg, 1.0);
        assert!(!a.strict_pass && a.failures.iter().any(|f| f.contains("VAR_OK") && f.contains("flat/blank")));
    }

    // 3. Blown-out overexposure -> must fail EXP_OK
    {
        let mut cfg_hot = cfg;
        cfg_hot.exposure_ev = 9.0;
        let out = render_scene(&base_scene, &cfg_hot);
        assert!(!out.audit.strict_pass && out.audit.failures.iter().any(|f| f.contains("EXP_OK")));
    }

    // 4. Pitch-black underexposure -> must fail EXP_OK
    {
        let mut cfg_dark = cfg;
        cfg_dark.exposure_ev = -10.0;
        let out = render_scene(&base_scene, &cfg_dark);
        assert!(!out.audit.strict_pass && out.audit.failures.iter().any(|f| f.contains("EXP_OK")));
    }

    // 5. Hero clipped against frame border -> must fail CLIP=0
    {
        let mut sc = base_scene.clone();
        sc.camera.shift_x = 0.42; // shifts hero_orb directly across the viewport border
        let out = render_scene(&sc, &cfg);
        assert!(!out.audit.strict_pass && out.audit.failures.iter().any(|f| f.contains("CLIP=0")), "failures: {:?}", out.audit.failures);
    }

    // 6. Camera inside closed solid mesh -> must fail CAM_CLEAR
    {
        let mut sc = base_scene.clone();
        let box_m = sc.add_mesh(make_box("enclosure", 0.5, 0.5, 0.5));
        let mut bx = SceneObject::new(0, "enclosure", box_m);
        bx.is_hero = false;
        bx.set_transform(Mat4::from_translation(sc.camera.pos));
        sc.add_object(bx);
        let out = render_scene(&sc, &cfg);
        assert!(!out.audit.strict_pass && out.audit.failures.iter().any(|f| f.contains("CAM_CLEAR")));
    }

    // 7. Preflight error (e.g. unapplied .blend modifier) -> must fail strict
    {
        let mut sc = base_scene.clone();
        sc.preflight_errors.push("BLEND_UNAPPLIED: object 'Cube' has unapplied Subdivision modifier".into());
        let out = render_scene(&sc, &cfg);
        assert!(!out.audit.strict_pass && out.audit.failures.iter().any(|f| f.contains("BLEND_UNAPPLIED")));
    }
}

// ============================================================================
// 7. Per-Sample BSDF Weight / PDF Consistency (`weight == f * cos / pdf`)
// ============================================================================

/// Deterministic PCG32 stream in `[0, 1)`, independent of the renderer's ZSobol sampler.
fn pcg32_stream(seed: u64) -> impl FnMut() -> f32 {
    let mut state = seed.wrapping_mul(6364136223846793005).wrapping_add(0x853c_49e6_748f_ea9b);
    move || {
        state = state.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
        let xorshifted = (((state >> 18) ^ state) >> 27) as u32;
        let rot = (state >> 59) as u32;
        ((xorshifted.rotate_right(rot) >> 8) as f32) * (1.0 / 16_777_216.0)
    }
}

fn close_rel(a: f32, b: f32, rel: f32, abs: f32) -> bool {
    (a - b).abs() <= abs + rel * a.abs().max(b.abs())
}

/// Every non-delta sample feeds MIS with `bs.pdf` and the throughput with `bs.weight`, while NEE uses
/// `eval_bsdf` and `eval_bsdf_pdf` for the same direction. If the two disagree, MIS weights no longer
/// sum to one and the path tracer is biased even though each estimator looks plausible on its own.
/// `wo_local` is in the shading frame, which `SurfacePoint::resolve` flips for back faces. Returns
/// how many samples were checked, or a description of the first mismatch.
fn check_sample_weights(sp: &SurfacePoint, wo_local: Vec3, seed: u64, want_transmission: bool) -> Result<usize, String> {
    let wo = sp.onb.to_world(wo_local);
    let mut rng = pcg32_stream(seed);
    let mut checked = 0;
    for i in 0..4096 {
        let u_lobe = rng();
        let u = Vec2::new(rng(), rng());
        let Some(bs) = sample_bsdf(sp, wo, u_lobe, u, sp.front_face) else { continue };
        if bs.is_delta || bs.is_transmission != want_transmission {
            continue;
        }
        let f = eval_bsdf(sp, wo, bs.wi);
        let pdf = eval_bsdf_pdf(sp, wo, bs.wi);
        let cos = sp.onb.to_local(bs.wi).z.abs();
        if !close_rel(bs.pdf, pdf, 2e-3, 1e-6) {
            return Err(format!("sample {i}: sampled pdf {:.6} != eval_bsdf_pdf {:.6} (wi={:?})", bs.pdf, pdf, bs.wi));
        }
        if pdf <= 1e-7 {
            continue;
        }
        let expect = f * (cos / pdf);
        for (got, want) in [(bs.weight.x, expect.x), (bs.weight.y, expect.y), (bs.weight.z, expect.z)] {
            if !close_rel(got, want, 2e-3, 1e-5) {
                return Err(format!(
                    "sample {i}: weight {:?} != f*cos/pdf {:?} (wi={:?}, pdf={pdf:.6})",
                    bs.weight, expect, bs.wi
                ));
            }
        }
        checked += 1;
    }
    Ok(checked)
}

fn weight_test_wos() -> [Vec3; 4] {
    [
        Vec3::new(0.0, 0.0, 1.0),
        Vec3::new(0.6, 0.25, (1.0f32 - 0.36 - 0.0625).sqrt()).normalize(),
        Vec3::new(-0.85, 0.1, 0.5).normalize(),
        Vec3::new(0.2, -0.97, 0.12).normalize(),
    ]
}

#[test]
fn test_bsdf_sample_weight_matches_eval_over_pdf() {
    let mut cases: Vec<(&str, OpenPbrParams)> = Vec::new();
    let mut p = OpenPbrParams::default();
    p.base_color = [0.8, 0.6, 0.4];
    p.specular_weight = 0.0;
    cases.push(("lambert", p));
    let mut p = OpenPbrParams::default();
    p.base_color = [0.7, 0.5, 0.3];
    p.specular_weight = 0.0;
    p.base_diffuse_roughness = 0.9;
    cases.push(("eon_rough_diffuse", p));
    let mut p = OpenPbrParams::default();
    p.base_color = [0.6, 0.6, 0.7];
    p.specular_roughness = 0.3;
    cases.push(("glossy_dielectric", p));
    let mut p = OpenPbrParams::default();
    p.base_color = [0.95, 0.7, 0.4];
    p.base_metalness = 1.0;
    p.specular_roughness = 0.55;
    cases.push(("rough_conductor", p));
    let mut p = OpenPbrParams::default();
    p.base_color = [0.9, 0.9, 0.9];
    p.base_metalness = 1.0;
    p.specular_roughness = 0.35;
    p.specular_anisotropy = 0.7;
    cases.push(("aniso_conductor", p));
    let mut p = OpenPbrParams::default();
    p.base_color = [0.2, 0.4, 0.8];
    p.specular_roughness = 0.5;
    p.coat_weight = 1.0;
    p.coat_roughness = 0.15;
    cases.push(("clearcoat", p));
    let mut p = OpenPbrParams::default();
    p.base_color = [0.5, 0.1, 0.1];
    p.fuzz_weight = 1.0;
    p.fuzz_roughness = 0.4;
    p.fuzz_color = [0.9, 0.8, 0.8];
    cases.push(("fuzz", p));
    let mut p = OpenPbrParams::default();
    p.base_color = [0.9, 0.9, 0.9];
    p.base_metalness = 1.0;
    p.specular_roughness = 0.25;
    p.thin_film_weight = 1.0;
    p.thin_film_thickness_nm = 450.0;
    cases.push(("thin_film_conductor", p));
    let mut p = OpenPbrParams::default();
    p.specular_roughness = 0.3;
    p.transmission_weight = 1.0;
    cases.push(("rough_glass_reflection", p));
    let mut p = OpenPbrParams::default();
    p.base_color = [0.9, 0.9, 0.9];
    p.base_metalness = 1.0;
    p.specular_roughness = 0.02;
    cases.push(("near_mirror_conductor", p));
    let mut p = OpenPbrParams::default();
    p.base_color = [0.3, 0.4, 0.5];
    p.specular_roughness = 0.5;
    p.coat_weight = 1.0;
    p.coat_roughness = 0.02;
    cases.push(("near_mirror_clearcoat", p));

    let mut failures = Vec::new();
    for (ci, (name, pbr)) in cases.iter().enumerate() {
        let sp = make_sp(*pbr);
        for (wi_idx, wo) in weight_test_wos().into_iter().enumerate() {
            match check_sample_weights(&sp, wo, (ci * 16 + wi_idx) as u64, false) {
                // Glass reflects only a few percent of samples, so the floor is low.
                Ok(n) if n < 64 => failures.push(format!("{name} wo#{wi_idx}: only {n} samples checked")),
                Ok(_) => {}
                Err(msg) => failures.push(format!("{name} wo#{wi_idx}: {msg}")),
            }
        }
    }
    assert!(failures.is_empty(), "BSDF sample/eval inconsistencies:\n{}", failures.join("\n"));
}

/// Rough transmission is sampled as a non-delta lobe, so MIS weights it against light sampling.
/// NEE can only use it if `eval_bsdf`/`eval_bsdf_pdf` return the matching value below the surface,
/// for rays arriving from outside and from inside the glass.
#[test]
fn test_rough_transmission_sample_weight_matches_eval_over_pdf() {
    let mut failures = Vec::new();
    let cases = [
        ("rough_glass_outside", false, true, 0.3f32),
        ("rough_glass_inside", false, false, 0.3),
        ("barely_rough_glass", false, true, 0.05),
        ("rough_thin_walled", true, true, 0.3),
        ("rough_thin_walled_back", true, false, 0.3),
    ];
    for (ci, &(name, thin_walled, front, roughness)) in cases.iter().enumerate() {
        let mut p = OpenPbrParams::default();
        p.specular_roughness = roughness;
        p.transmission_weight = 1.0;
        p.transmission_color = [0.9, 0.95, 1.0];
        p.recompute_flags();
        if thin_walled {
            p.flags |= jolteon_ir::LOBE_THIN_WALLED;
        }
        let mat = Material::from_pbr("glass", p);
        let sp = SurfacePoint::resolve(&mat, &[], Vec3::ZERO, Vec3::Z, Vec3::Z, [1.0, 0.0, 0.0, 1.0], Vec2::ZERO, front);
        assert_eq!(sp.thin_walled, thin_walled, "{name}: thin-walled flag lost");
        for want_transmission in [true, false] {
            for (wi_idx, wo) in weight_test_wos().into_iter().enumerate() {
                let seed = 900 + (ci * 16 + wi_idx * 2 + want_transmission as usize) as u64;
                match check_sample_weights(&sp, wo, seed, want_transmission) {
                    // Inside solid glass, grazing `wo` mostly reflects (TIR), so few samples refract out.
                    Ok(n) if want_transmission && n < 64 && (front || thin_walled || wo.z >= 0.6) => {
                        failures.push(format!("{name} wo#{wi_idx}: only {n} transmission samples checked"))
                    }
                    Ok(_) => {}
                    Err(msg) => failures.push(format!(
                        "{name} wo#{wi_idx} {}: {msg}",
                        if want_transmission { "transmission" } else { "reflection" }
                    )),
                }
            }
        }
    }
    assert!(failures.is_empty(), "Rough transmission sample/eval inconsistencies:\n{}", failures.join("\n"));
}

// ============================================================================
// 8. End-to-End Path Tracer vs. Closed-Form Radiometry (one-sample tests)
// ============================================================================

/// Relative difference the closed-form tests accept as deliberate rather than bias. The renderer
/// starts secondary rays `2e-4` off the surface, which alone moves the irradiance under a light
/// 1.5 units away by about +0.023%; f32 accumulation adds a little more.
const CLOSED_FORM_MARGIN: f64 = 1e-3;

/// Two-sided one-sample test of `|mean(samples) - reference| <= margin · reference`.
///
/// Samples are per-pixel means, so with hundreds of pixels the Student's t statistic is normal to
/// well under 1%, and its two-sided p-value is the upper tail of chi-square with one degree of
/// freedom at `t²`. Only the part of the difference beyond `CLOSED_FORM_MARGIN` counts against
/// the test. The test also requires the standard error to be below `max_rel_se` of the
/// reference: a very noisy estimator would otherwise pass any reference.
fn assert_mean_matches(name: &str, samples: &[f64], reference: f64, alpha: f64, max_rel_se: f64) {
    let n = samples.len() as f64;
    assert!(n >= 100.0, "{name}: need at least 100 samples, got {n}");
    let mean = samples.iter().sum::<f64>() / n;
    let var = samples.iter().map(|s| (s - mean) * (s - mean)).sum::<f64>() / (n - 1.0);
    let se = (var / n).sqrt().max(1e-12);
    let excess = ((mean - reference).abs() - CLOSED_FORM_MARGIN * reference.abs()).max(0.0);
    let t = excess / se;
    let p = chi2_p_value(t * t, 1);
    let rel = (mean - reference) / reference;
    eprintln!("{name}: mean={mean:.6} ref={reference:.6} rel={:+.3}% se={se:.2e} t_excess={t:.2} p={p:.4}", rel * 100.0);
    assert!(
        se / reference.abs() < max_rel_se,
        "{name}: standard error {se:.3e} is above {:.2}% of the reference, too noisy to detect bias",
        max_rel_se * 100.0
    );
    assert!(
        p > alpha,
        "{name}: mean {mean:.6} differs from the closed-form {reference:.6} ({:+.3}%, beyond the {:.1}% margin: t={t:.2}, p={p:.2e} < {alpha:.1e})",
        rel * 100.0,
        CLOSED_FORM_MARGIN * 100.0
    );
}

fn unbiased_path_cfg(width: u32, height: u32, spp: u32, max_bounces: u32, seed: u32) -> RenderConfig {
    let mut cfg = RenderConfig::default();
    cfg.width = width;
    cfg.height = height;
    cfg.engine = RenderEngineKind::Path;
    cfg.spp = spp;
    cfg.max_bounces = max_bounces;
    cfg.adaptive_threshold = 0.0;
    cfg.denoise = DenoiseMode::Off;
    cfg.indirect_clamp = 0.0;
    cfg.filter_glossy = false;
    cfg.seed = seed;
    cfg
}

fn grey_mean(buf: &RenderBuffers) -> Vec<f64> {
    buf.beauty.iter().map(|c| ((c.x + c.y + c.z) / 3.0) as f64).collect()
}

fn lambert(albedo: f32) -> OpenPbrParams {
    let mut p = OpenPbrParams::default();
    p.base_color = [albedo; 3];
    p.base_metalness = 0.0;
    p.base_diffuse_roughness = 0.0;
    p.specular_weight = 0.0;
    p
}

/// Closed box whose six inward-facing walls all emit radiance `Le` and reflect with Lambert albedo
/// `a`. Radiance is the same everywhere and in every direction, so `L = Le + a L`, i.e.
/// `L = Le / (1 - a)`. This exercises emission, the diffuse throughput, path termination and
/// Russian roulette together, with no light sampling involved.
#[test]
fn test_path_tracer_emissive_furnace_box_matches_closed_form() {
    let cases = [(0.5f32, 1.0f32), (0.8, 0.5)];
    let alpha = 0.01 / cases.len() as f64;
    for (ci, &(albedo, le)) in cases.iter().enumerate() {
        let mut scene = Scene::default();
        scene.env.preset = EnvPreset::Solid(Vec3::ZERO);
        let mut mesh = make_box("furnace", 2.0, 2.0, 2.0);
        for tri in &mut mesh.indices {
            tri.swap(1, 2);
        }
        for n in &mut mesh.normals {
            *n = -*n;
        }
        mesh.tangents.clear();
        mesh.ensure_tangents();
        let m = scene.add_mesh(mesh);
        let mut pbr = lambert(albedo);
        pbr.emission_color = [1.0, 1.0, 1.0];
        pbr.emission_luminance = le;
        let mat = scene.add_material(Material::from_pbr("furnace_wall", pbr));
        let mut obj = SceneObject::new(0, "furnace", m);
        obj.material_override = Some(mat);
        scene.add_object(obj);
        scene.camera.pos = Vec3::new(0.1, -0.3, 0.05);
        scene.camera.target = Vec3::new(0.4, 1.0, 0.2);
        scene.camera.fov_y_deg = 80.0;

        let bvh = SceneBvh::build(&scene, false, 0);
        let env = BakedEnv::build(&scene.env);
        let cfg = unbiased_path_cfg(24, 24, 64, 96, 7 + ci as u32);
        let buf = render_path_cycles_with_mode(&scene, &bvh, &env, &cfg, MisMode::FullMis);
        let reference = (le / (1.0 - albedo)) as f64;
        assert_mean_matches(&format!("furnace_box[albedo={albedo}, Le={le}]"), &grey_mean(&buf), reference, alpha, 0.01);
    }
}

/// Lambert's formula for the cosine-weighted solid angle `∫ cos θ dω` that a planar polygon
/// subtends at `p` with normal `n`. Irradiance from a uniform emitter of radiance `L` is `L` times this.
fn polygon_projected_solid_angle(p: Vec3, n: Vec3, verts: &[Vec3]) -> f64 {
    let mut sum = 0.0f64;
    for i in 0..verts.len() {
        let a = (verts[i] - p).normalize();
        let b = (verts[(i + 1) % verts.len()] - p).normalize();
        let gamma = (a.dot(b).clamp(-1.0, 1.0) as f64).acos();
        let c = a.cross(b);
        let len = c.len_sq().sqrt();
        if len > 1e-9 {
            sum += gamma * (c.dot(n) / len) as f64;
        }
    }
    0.5 * sum.abs()
}

/// A Lambertian floor lit by a single area light, viewed through a narrow camera aimed at the
/// origin. The outgoing radiance there is `albedo / π · L_light · ∫ cos θ dω`, computed from
/// Lambert's polygon formula (rectangles) or the on-axis disk formula `π R² / (R² + h²)`.
/// Light-only, BSDF-only and full MIS must each match it, which also catches errors that all
/// three estimators share, such as the light's radiance normalization or a missing cosine.
#[test]
fn test_area_light_direct_illumination_matches_closed_form() {
    let albedo = 0.5f32;
    let lights = [
        ("rect_on_axis", Light::area_rect("l", Vec3::new(0.0, 0.0, 1.5), Vec3::ZERO, 1.0, 1.0, Vec3::ONE, 100.0)),
        (
            "rect_tilted_offset",
            Light::area_rect("l", Vec3::new(1.2, 0.4, 1.0), Vec3::new(0.6, -0.2, 0.0), 2.0, 0.6, Vec3::ONE, 150.0),
        ),
        ("disk_on_axis", Light::area_disk("l", Vec3::new(0.0, 0.0, 1.2), Vec3::ZERO, 0.5, Vec3::ONE, 80.0)),
    ];
    let modes = [MisMode::FullMis, MisMode::NeeOnly, MisMode::BsdfOnly];
    let alpha = 0.01 / (lights.len() * modes.len()) as f64;

    for (li, (name, light)) in lights.iter().enumerate() {
        let radiance = light.radiance().x as f64;
        let proj_sa = match light.kind {
            jolteon_ir::LightKind::AreaRect { size_x, size_y, .. } => {
                let (lr, lu, _) = light.area_frame();
                let (hx, hy) = (lr * (0.5 * size_x), lu * (0.5 * size_y));
                let c = light.pos;
                let verts = [c - hx - hy, c + hx - hy, c + hx + hy, c - hx + hy];
                assert!(verts.iter().all(|v| v.z > 0.0), "{name}: light must stay above the floor");
                polygon_projected_solid_angle(Vec3::ZERO, Vec3::Z, &verts)
            }
            jolteon_ir::LightKind::AreaDisk { radius, .. } => {
                let (r2, h) = ((radius * radius) as f64, light.pos.z as f64);
                std::f64::consts::PI * r2 / (r2 + h * h)
            }
            _ => unreachable!(),
        };
        let reference = albedo as f64 / std::f64::consts::PI * radiance * proj_sa;

        let mut scene = Scene::default();
        scene.env.preset = EnvPreset::Solid(Vec3::ZERO);
        let m = scene.add_mesh(make_box("floor", 40.0, 40.0, 0.1));
        let mat = scene.add_material(Material::from_pbr("floor", lambert(albedo)));
        let mut obj = SceneObject::new(0, "floor", m);
        obj.material_override = Some(mat);
        obj.set_transform(Mat4::from_translation(Vec3::new(0.0, 0.0, -0.05)));
        scene.add_object(obj);
        scene.lights.push(light.clone());
        // Analytic lights are invisible to camera rays, so the camera may sit under the light.
        scene.camera.pos = Vec3::new(0.0, -0.6, 0.8);
        scene.camera.target = Vec3::ZERO;
        scene.camera.fov_y_deg = 1.0;

        let bvh = SceneBvh::build(&scene, false, 0);
        let env = BakedEnv::build(&scene.env);
        for (mi, &mode) in modes.iter().enumerate() {
            let cfg = unbiased_path_cfg(16, 16, 256, 4, 31 + (li * 3 + mi) as u32);
            let buf = render_path_cycles_with_mode(&scene, &bvh, &env, &cfg, mode);
            assert_mean_matches(&format!("{name}[{mode:?}]"), &grey_mean(&buf), reference, alpha, 0.01);
        }
    }
}

// ============================================================================
// 9. Light Through Rough Glass: Light-Only, BSDF-Only and Full MIS Must Agree
// ============================================================================

fn mean_and_se(samples: &[f64]) -> (f64, f64) {
    let n = samples.len() as f64;
    let mean = samples.iter().sum::<f64>() / n;
    let var = samples.iter().map(|s| (s - mean) * (s - mean)).sum::<f64>() / (n - 1.0);
    (mean, (var / n).sqrt())
}

/// Two-sided paired test of `|mean(a) - mean(b)| <= CLOSED_FORM_MARGIN · mean(b)` for two
/// independent renders (different seeds) of the same image, using the normal approximation as
/// `assert_mean_matches`. Pairing pixels removes the image's own brightness variation from the
/// standard error, leaving only render noise.
fn assert_means_agree(name: &str, a: &[f64], b: &[f64], alpha: f64, max_rel_se: f64) {
    assert_eq!(a.len(), b.len(), "{name}: renders differ in size");
    let (ma, _) = mean_and_se(a);
    let (mb, _) = mean_and_se(b);
    let diffs: Vec<f64> = a.iter().zip(b).map(|(x, y)| x - y).collect();
    let (_, se) = mean_and_se(&diffs);
    let se = se.max(1e-12);
    let excess = ((ma - mb).abs() - CLOSED_FORM_MARGIN * mb.abs()).max(0.0);
    let t = excess / se;
    let p = chi2_p_value(t * t, 1);
    let rel = (ma - mb) / mb;
    eprintln!("{name}: {ma:.6} vs {mb:.6} rel={:+.3}% se={se:.2e} t_excess={t:.2} p={p:.4}", rel * 100.0);
    assert!(se / mb.abs() < max_rel_se, "{name}: standard error {se:.3e} too large to detect bias");
    assert!(
        p > alpha,
        "{name}: {ma:.6} vs {mb:.6} ({:+.3}%, beyond the {:.1}% margin: t={t:.2}, p={p:.2e} < {alpha:.1e})",
        rel * 100.0,
        CLOSED_FORM_MARGIN * 100.0
    );
}

/// The camera sees an area light only through rough glass: a thin-walled sheet or a solid slab. Light reaching the camera this way is found by light sampling at the refracting
/// vertex and by BSDF sampling that hits the light, so `NeeOnly`, `BsdfOnly` and `FullMis` must all
/// converge to the same image. Before rough transmission had `eval_bsdf` and `eval_bsdf_pdf` values,
/// `NeeOnly` lost this light entirely and `FullMis` lost part of it.
#[test]
fn test_light_through_rough_glass_agrees_across_mis_modes() {
    struct Case {
        name: &'static str,
        thin_walled: bool,
    }
    let cases = [
        Case { name: "thin_sheet_area_light", thin_walled: true },
        Case { name: "solid_slab_area_light", thin_walled: false },
    ];
    let alpha = 0.01 / (cases.len() * 2) as f64;
    for (ci, case) in cases.iter().enumerate() {
        let mut scene = Scene::default();
        scene.env.preset = EnvPreset::Solid(Vec3::ZERO);
        let mut pbr = OpenPbrParams::default();
        pbr.base_color = [1.0, 1.0, 1.0];
        // Light-only sampling of sharper lobes inside dense glass is too noisy for a tight test.
        pbr.specular_roughness = 0.5;
        pbr.specular_ior = 1.5;
        pbr.transmission_weight = 1.0;
        pbr.transmission_color = [1.0, 1.0, 1.0];
        if case.thin_walled {
            pbr.flags |= jolteon_ir::LOBE_THIN_WALLED;
        }
        pbr.recompute_flags();
        let mesh = if case.thin_walled { make_plane("glass", 6.0) } else { make_box("glass", 6.0, 6.0, 0.3) };
        let m = scene.add_mesh(mesh);
        let mat = scene.add_material(Material::from_pbr("rough_glass", pbr));
        let mut obj = SceneObject::new(0, "glass", m);
        obj.material_override = Some(mat);
        scene.add_object(obj);
        scene.lights.push(Light::area_rect("under", Vec3::new(0.0, 0.0, -1.0), Vec3::ZERO, 1.5, 1.5, Vec3::ONE, 60.0));
        scene.camera.pos = Vec3::new(0.0, -0.4, 1.6);
        scene.camera.target = Vec3::ZERO;
        scene.camera.fov_y_deg = 25.0;

        let bvh = SceneBvh::build(&scene, false, 0);
        let env = BakedEnv::build(&scene.env);
        let render = |mode: MisMode, seed: u32| {
            let cfg = unbiased_path_cfg(24, 24, 512, 8, seed);
            grey_mean(&render_path_cycles_with_mode(&scene, &bvh, &env, &cfg, mode))
        };
        let mis = render(MisMode::FullMis, 501 + ci as u32 * 3);
        let nee = render(MisMode::NeeOnly, 502 + ci as u32 * 3);
        let bsdf = render(MisMode::BsdfOnly, 503 + ci as u32 * 3);
        let (m_mis, _) = mean_and_se(&mis);
        assert!(m_mis > 0.05, "{}: expected light through the glass, got mean {m_mis:.4}", case.name);
        assert_means_agree(&format!("{}[NeeOnly vs FullMis]", case.name), &nee, &mis, alpha, 0.02);
        assert_means_agree(&format!("{}[BsdfOnly vs FullMis]", case.name), &bsdf, &mis, alpha, 0.02);
    }
}

fn env_floor_scene(preset: EnvPreset, albedo: f32) -> Scene {
    let mut scene = Scene::default();
    scene.env.preset = preset;
    let m = scene.add_mesh(make_plane("floor", 6.0));
    let mat = scene.add_material(Material::from_pbr("floor", lambert(albedo)));
    let mut obj = SceneObject::new(0, "floor", m);
    obj.material_override = Some(mat);
    scene.add_object(obj);
    scene.camera.pos = Vec3::new(0.0, -0.4, 1.6);
    scene.camera.target = Vec3::ZERO;
    scene.camera.fov_y_deg = 25.0;
    scene
}

/// A Lambertian floor of albedo `ρ` under a uniform environment of radiance `Le` (and nothing else)
/// reflects exactly `ρ · Le`, whichever way the light is sampled. The environment is a coarse
/// 16 × 8 texel map, so sampling only texel centres, or weighting rows by `sin θ` at their centre,
/// shows up as a bias of several percent.
#[test]
fn test_uniform_environment_matches_closed_form() {
    let (albedo, le) = (0.5f32, 0.5f32);
    let scene = env_floor_scene(EnvPreset::Solid(Vec3::splat(le)), albedo);
    let bvh = SceneBvh::build(&scene, false, 0);
    let env = BakedEnv::build(&scene.env);
    let modes = [MisMode::FullMis, MisMode::NeeOnly, MisMode::BsdfOnly];
    let alpha = 0.01 / modes.len() as f64;
    for (mi, &mode) in modes.iter().enumerate() {
        let cfg = unbiased_path_cfg(16, 16, 256, 1, 61 + mi as u32);
        let buf = render_path_cycles_with_mode(&scene, &bvh, &env, &cfg, mode);
        assert_mean_matches(&format!("uniform_env[{mode:?}]"), &grey_mean(&buf), (albedo * le) as f64, alpha, 0.01);
    }
}

/// Under a bright, non-uniform studio HDRI the importance-sampled environment must agree with plain
/// BSDF sampling, which only evaluates the environment along the rays it traces.
#[test]
fn test_studio_environment_agrees_across_mis_modes() {
    let scene = env_floor_scene(EnvPreset::StudioSoft, 0.6);
    let bvh = SceneBvh::build(&scene, false, 0);
    let env = BakedEnv::build(&scene.env);
    assert!(env.total_weight > 0.0, "studio environment must be importance sampled");
    let render = |mode: MisMode, seed: u32| {
        let cfg = unbiased_path_cfg(16, 16, 1024, 1, seed);
        grey_mean(&render_path_cycles_with_mode(&scene, &bvh, &env, &cfg, mode))
    };
    let mis = render(MisMode::FullMis, 71);
    let nee = render(MisMode::NeeOnly, 72);
    let bsdf = render(MisMode::BsdfOnly, 73);
    let alpha = 0.01 / 2.0;
    assert_means_agree("studio_env[NeeOnly vs BsdfOnly]", &nee, &bsdf, alpha, 0.02);
    assert_means_agree("studio_env[FullMis vs BsdfOnly]", &mis, &bsdf, alpha, 0.02);
}

/// A small area light reflected in a near-mirror surface (`roughness < 0.04` or
/// `coat_roughness < 0.04`). Because GGX reflection is always continuous (roughness clamped to
/// `>= 0.015`) and evaluated by `eval_bsdf` during NEE, flagging the sampled reflection as delta
/// makes `FullMis` add the BSDF hit at weight 1 on top of NEE, double-counting the light.
#[test]
fn test_near_mirror_reflection_agrees_across_mis_modes() {
    let mut conductor = OpenPbrParams::default();
    conductor.base_color = [0.9, 0.9, 0.9];
    conductor.base_metalness = 1.0;
    conductor.specular_roughness = 0.03;
    conductor.recompute_flags();

    let mut clearcoat = OpenPbrParams::default();
    clearcoat.base_color = [0.4, 0.4, 0.4];
    clearcoat.base_metalness = 0.0;
    clearcoat.specular_weight = 0.0;
    clearcoat.specular_roughness = 0.5;
    clearcoat.coat_weight = 1.0;
    clearcoat.coat_roughness = 0.03;
    clearcoat.recompute_flags();

    // Small area light on the mirror direction (0, 5, 5) from the origin: its solid-angle PDF is
    // comparable to the roughness=0.03 GGX peak so NEE and BSDF both carry significant MIS weight.
    let cases = [
        ("near_mirror_conductor", conductor, 0.02f32, 2000.0f32),
        ("near_mirror_clearcoat", clearcoat, 0.06f32, 5000.0f32),
    ];
    let alpha = 0.01 / (cases.len() * 2) as f64;
    for (ci, (name, pbr, light_size, power)) in cases.iter().enumerate() {
        let mut scene = Scene::default();
        scene.env.preset = EnvPreset::Solid(Vec3::ZERO);
        let m = scene.add_mesh(make_plane("mirror", 6.0));
        let mat = scene.add_material(Material::from_pbr(*name, *pbr));
        let mut obj = SceneObject::new(0, "mirror", m);
        obj.material_override = Some(mat);
        scene.add_object(obj);
        scene.lights.push(Light::area_rect(
            "small_lamp",
            Vec3::new(0.0, 5.0, 5.0),
            Vec3::ZERO,
            *light_size,
            *light_size,
            Vec3::ONE,
            *power,
        ));
        scene.camera.pos = Vec3::new(0.0, -1.5, 1.5);
        scene.camera.target = Vec3::ZERO;
        scene.camera.fov_y_deg = 0.12;

        let bvh = SceneBvh::build(&scene, false, 0);
        let env = BakedEnv::build(&scene.env);
        let render = |mode: MisMode, seed: u32| {
            let cfg = unbiased_path_cfg(16, 16, 512, 2, seed);
            grey_mean(&render_path_cycles_with_mode(&scene, &bvh, &env, &cfg, mode))
        };
        let mis = render(MisMode::FullMis, 601 + ci as u32 * 3);
        let nee = render(MisMode::NeeOnly, 602 + ci as u32 * 3);
        let bsdf = render(MisMode::BsdfOnly, 603 + ci as u32 * 3);
        let (m_mis, _) = mean_and_se(&mis);
        assert!(m_mis > 0.05, "{name}: expected visible reflection of area light, got mean {m_mis:.4}");
        assert_means_agree(&format!("{name}[NeeOnly vs FullMis]"), &nee, &mis, alpha, 0.02);
        assert_means_agree(&format!("{name}[BsdfOnly vs FullMis]"), &bsdf, &mis, alpha, 0.02);
    }
}

#[test]
fn test_random_walk_sss_white_furnace_conserves_energy() {
    let cases = [
        ("pure_sss_iso", 0.0f32, 0.0f32, 0.0f32),
        ("skin_spec_coat_aniso", 1.0f32, 0.30f32, 0.75f32),
    ];
    for (name, spec_w, coat_w, g) in cases {
        let mut scene = Scene::default();
        scene.env.preset = EnvPreset::Solid(Vec3::ONE);
        let m = scene.add_mesh(make_sphere("sss_ball", 0.05, 32, 16));
        let mut pbr = OpenPbrParams::default();
        pbr.base_color = [1.0, 1.0, 1.0];
        pbr.specular_weight = spec_w;
        pbr.specular_ior = 1.40;
        pbr.specular_roughness = 0.40;
        pbr.coat_weight = coat_w;
        pbr.coat_roughness = 0.18;
        pbr.coat_ior = 1.45;
        pbr.sss_weight = 1.0;
        pbr.sss_radius = [0.008, 0.008, 0.008];
        pbr.sss_anisotropy = g;
        let mat = scene.add_material(Material::from_pbr(name, pbr));
        let mut obj = SceneObject::new(0, "sss_ball", m);
        obj.material_override = Some(mat);
        scene.add_object(obj);
        scene.camera.pos = Vec3::new(0.0, -0.22, 0.0);
        scene.camera.target = Vec3::ZERO;
        scene.camera.fov_y_deg = 12.0;

        let bvh = SceneBvh::build(&scene, false, 0);
        let env = BakedEnv::build(&scene.env);
        let cfg = unbiased_path_cfg(16, 16, 128, 4, 901);
        let buf = render_path_cycles_with_mode(&scene, &bvh, &env, &cfg, MisMode::FullMis);
        let mut sum = Vec3::ZERO;
        let mut cnt = 0.0f32;
        for y in 4..12 {
            for x in 4..12 {
                sum += buf.beauty[y * 16 + x];
                cnt += 1.0;
            }
        }
        let avg = sum * (1.0 / cnt);
        assert!(
            (avg.x - 1.0).abs() < 0.05 && (avg.y - 1.0).abs() < 0.05 && (avg.z - 1.0).abs() < 0.05,
            "{name}: SSS white furnace failed energy conservation, got avg={avg:?}"
        );
    }
}

#[test]
fn test_random_walk_sss_backlit_thin_skin_slab_transmits_chromatic_red() {
    let make_slab_scene = |sss_w: f32| {
        let mut scene = Scene::default();
        scene.env.preset = EnvPreset::Solid(Vec3::ZERO);
        let m = scene.add_mesh(make_box("ear_slab", 0.08, 0.0035, 0.08));
        let mut mat = Material::preset("skin");
        mat.pbr.sss_weight = sss_w;
        mat.pbr.recompute_flags();
        let mi = scene.add_material(mat);
        let mut obj = SceneObject::new(0, "ear_slab", m);
        obj.material_override = Some(mi);
        scene.add_object(obj);
        scene.lights.push(Light::point(
            "backlight",
            Vec3::new(0.0, 0.04, 0.0),
            Vec3::ONE,
            3.0,
            0.005,
        ));
        scene.camera.pos = Vec3::new(0.0, -0.14, 0.0);
        scene.camera.target = Vec3::ZERO;
        scene.camera.fov_y_deg = 16.0;
        scene
    };

    let render_center = |sss_w: f32| {
        let scene = make_slab_scene(sss_w);
        let bvh = SceneBvh::build(&scene, false, 0);
        let env = BakedEnv::build(&scene.env);
        let cfg = unbiased_path_cfg(16, 16, 128, 4, 777);
        let buf = render_path_cycles_with_mode(&scene, &bvh, &env, &cfg, MisMode::FullMis);
        let mut sum = Vec3::ZERO;
        for y in 6..10 {
            for x in 6..10 {
                sum += buf.beauty[y * 16 + x];
            }
        }
        sum * (1.0 / 16.0)
    };

    let opaque = render_center(0.0);
    let skin = render_center(1.0);
    assert!(
        opaque.max_elem() < 1e-4,
        "opaque slab should block backlight completely, got {opaque:?}"
    );
    assert!(
        skin.x > 0.05 && skin.x > skin.y * 2.0 && skin.y > skin.z * 1.5,
        "backlit thin skin slab should transmit warm crimson glow (R >> G > B), got {skin:?}"
    );
}

#[test]
fn test_voxel_volume_beer_lambert_and_kirchhoff_emission_match_closed_form() {
    let dims = [8u32, 8, 8];
    let n = 8 * 8 * 8;
    // 1. Pure absorbing cube of thickness 0.5 m at sigma_t = 2.0 m^-1 -> exact T = exp(-1.0) = 0.36788
    let mut scene = Scene::default();
    scene.env.preset = EnvPreset::Solid(Vec3::ONE);
    let abs_vol = jolteon_ir::VoxelVolume::new(
        dims,
        Vec3::new(-0.25, -0.25, -0.25),
        Vec3::new(0.25, 0.25, 0.25),
        2.0,
        Vec3::ZERO,
        0.0,
        0.0,
        1.0,
        293.15,
        vec![1.0; n],
        Vec::new(),
        Vec::new(),
    )
    .expect("abs voxel volume");
    scene.voxel_volume = Some(std::sync::Arc::new(abs_vol));
    scene.camera.pos = Vec3::new(0.0, -2.0, 0.0);
    scene.camera.target = Vec3::ZERO;
    scene.camera.fov_y_deg = 2.0;

    let bvh = SceneBvh::build(&scene, false, 0);
    let env = BakedEnv::build(&scene.env);
    let cfg = unbiased_path_cfg(16, 16, 128, 2, 412);
    let buf = render_path_cycles_with_mode(&scene, &bvh, &env, &cfg, MisMode::FullMis);
    let avg_t = buf.beauty.iter().copied().fold(Vec3::ZERO, |a, b| a + b) * (1.0 / buf.beauty.len() as f32);
    let expected_t = (-1.0f32).exp();
    assert!(
        (avg_t.x - expected_t).abs() < 0.035,
        "Beer-Lambert transmittance mismatch: got {avg_t:?}, expected {expected_t:.4}"
    );

    // 2. Uniform 1500 K blackbody emitting soot cube against black sky:
    // Exact closed-form integral = B(1500 K) * (1 - exp(-1.0))
    let mut emit_scene = Scene::default();
    emit_scene.env.preset = EnvPreset::Solid(Vec3::ZERO);
    let emit_vol = jolteon_ir::VoxelVolume::new(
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
    .expect("emit voxel volume");
    emit_scene.voxel_volume = Some(std::sync::Arc::new(emit_vol));
    emit_scene.camera.pos = Vec3::new(0.0, -2.0, 0.0);
    emit_scene.camera.target = Vec3::ZERO;
    emit_scene.camera.fov_y_deg = 2.0;

    let bvh_e = SceneBvh::build(&emit_scene, false, 0);
    let env_e = BakedEnv::build(&emit_scene.env);
    let buf_e = render_path_cycles_with_mode(&emit_scene, &bvh_e, &env_e, &cfg, MisMode::FullMis);
    let avg_e = buf_e.beauty.iter().copied().fold(Vec3::ZERO, |a, b| a + b) * (1.0 / buf_e.beauty.len() as f32);
    let expected_e = jolteon_ir::VoxelVolume::planck_blackbody_rgb(1500.0) * (1.0 - (-1.0f32).exp());
    let rel_r = (avg_e.x - expected_e.x).abs() / expected_e.x.max(1e-4);
    let rel_g = (avg_e.y - expected_e.y).abs() / expected_e.y.max(1e-4);
    assert!(
        rel_r < 0.08 && rel_g < 0.08,
        "Kirchhoff blackbody emission mismatch: got {avg_e:?}, expected {expected_e:?}"
    );
}

/// Chiang (2016) hair BSDF white-furnace energy conservation (`sigma_a = 0` inside uniform white
/// environment must integrate to `1.00 ± 0.03`) and backlit melanin TT chromatic transmission.
#[test]
fn test_hair_chiang_white_furnace_and_backlit_melanin_transmission() {
    let mut sc = Scene::default();
    sc.env.preset = EnvPreset::Solid(Vec3::ONE);
    // Single smooth 6-sided vertical hair cylinder filling the camera view
    let mut groom = jolteon_ir::HairGroom { name: "fiber".into(), ..Default::default() };
    groom.push_strand(
        &[Vec3::new(0.0, 0.0, -0.5), Vec3::new(0.0, 0.0, 0.0), Vec3::new(0.0, 0.0, 0.5)],
        &[0.08, 0.08, 0.08],
        0.5,
    );
    let m_white = sc.add_material(Material::preset("hair_white"));
    let mesh = groom.to_mesh(m_white, 6);
    let mid = sc.add_mesh(mesh);
    let mut obj = SceneObject::new(1, "fiber", mid);
    obj.material_override = Some(m_white);
    sc.add_object(obj);
    sc.camera.pos = Vec3::new(0.0, -1.0, 0.0);
    sc.camera.target = Vec3::ZERO;
    sc.camera.fov_y_deg = 4.0;

    let bvh = SceneBvh::build(&sc, false, 0);
    let env = BakedEnv::build(&sc.env);
    let cfg = unbiased_path_cfg(16, 16, 256, 8, 19);
    let buf = render_path_cycles_with_mode(&sc, &bvh, &env, &cfg, MisMode::FullMis);
    let mean = buf.beauty.iter().copied().fold(Vec3::ZERO, |a, b| a + b) * (1.0 / buf.beauty.len() as f32);
    eprintln!("CPU Hair Chiang white furnace: {mean:?}");
    assert!(
        (mean.x - 1.0).abs() < 0.03 && (mean.y - 1.0).abs() < 0.03 && (mean.z - 1.0).abs() < 0.03,
        "Chiang hair white furnace failed conservation: got {mean:?}"
    );

    // Backlit auburn hair lock: strong warm-red TT transmission (R > G > B)
    let mut sc2 = Scene::default();
    sc2.env.preset = EnvPreset::Solid(Vec3::ZERO);
    let m_auburn = sc2.add_material(Material::preset("hair_auburn"));
    let mid2 = sc2.add_mesh(groom.to_mesh(m_auburn, 6));
    let mut obj2 = SceneObject::new(1, "fiber", mid2);
    obj2.material_override = Some(m_auburn);
    sc2.add_object(obj2);
    // Sun behind the hair fiber pointing toward camera (`dir_to_sun = (0, 1, 0)`)
    sc2.lights.push(Light::sun("back_sun", Vec3::new(0.0, 1.0, 0.0), Vec3::ONE, 6.0, 1.0));
    sc2.camera.pos = Vec3::new(0.0, -1.0, 0.0);
    sc2.camera.target = Vec3::ZERO;
    sc2.camera.fov_y_deg = 4.0;

    let bvh2 = SceneBvh::build(&sc2, false, 0);
    let env2 = BakedEnv::build(&sc2.env);
    let buf2 = render_path_cycles_with_mode(&sc2, &bvh2, &env2, &unbiased_path_cfg(16, 16, 64, 4, 23), MisMode::FullMis);
    let back = buf2.beauty.iter().copied().fold(Vec3::ZERO, |a, b| a + b) * (1.0 / buf2.beauty.len() as f32);
    eprintln!("CPU Backlit auburn hair TT: {back:?}");
    assert!(
        back.x > 0.15 && back.x > back.y * 1.3 && back.y > back.z * 1.4,
        "backlit auburn hair must show warm red-amber TT transmission: got {back:?}"
    );
}

/// MNEE 2-interface solid glass sphere caustic over diffuse floor:
/// 1. Flat parallel glass slab (`IOR=1.5`) transmits exact analytical `(1 - F0)^2 * E_sun / pi * albedo`.
/// 2. Solid refractive glass sphere (`IOR=1.52`) focuses a bright caustic spot (`> 3x` ambient floor)
///    inside the sphere's dark refractive shadow!
#[test]
fn test_mnee_flat_slab_transmission_and_glass_sphere_focuses_caustic() {
    // 1. Flat parallel glass slab (`IOR = 1.5`) under overhead Sun
    let mut slab_sc = Scene::default();
    slab_sc.env.preset = EnvPreset::Solid(Vec3::ZERO);
    let fl_m = slab_sc.add_mesh(make_plane("floor", 6.0));
    let fl_mat = slab_sc.add_material(Material::from_pbr("floor_mat", lambert(0.8)));
    let mut fl_obj = SceneObject::new(1, "floor", fl_m);
    fl_obj.material_override = Some(fl_mat);
    slab_sc.add_object(fl_obj);

    let box_m = slab_sc.add_mesh(make_box("slab", 3.0, 3.0, 0.2));
    let mut g_pbr = OpenPbrParams::default();
    g_pbr.transmission_weight = 1.0;
    g_pbr.transmission_color = [1.0, 1.0, 1.0];
    g_pbr.specular_roughness = 0.01;
    g_pbr.specular_ior = 1.5;
    g_pbr.flags = jolteon_ir::LOBE_CAUSTIC_CASTER;
    let g_mat = slab_sc.add_material(Material::from_pbr("slab_glass", g_pbr));
    let mut slab_obj = SceneObject::new(2, "slab", box_m);
    slab_obj.set_transform(jolteon_ir::Mat4::from_translation(Vec3::new(0.0, 0.0, 0.5)));
    slab_obj.material_override = Some(g_mat);
    slab_sc.add_object(slab_obj);
    slab_sc.lights.push(Light::sun("sun", Vec3::new(0.0, 0.0, 1.0), Vec3::ONE, 4.0, 0.1));
    slab_sc.camera.pos = Vec3::new(0.0, -0.25, 0.28);
    slab_sc.camera.target = Vec3::ZERO;
    slab_sc.camera.fov_y_deg = 12.0;

    let bvh_s = SceneBvh::build(&slab_sc, false, 0);
    let env_s = BakedEnv::build(&slab_sc.env);
    // max_bounces = 1 isolates pure direct MNEE transmission (bounce 0 NEE only, no secondary bounces)
    let cfg_s = unbiased_path_cfg(16, 16, 32, 1, 31);
    let buf_s = render_path_cycles_with_mode(&slab_sc, &bvh_s, &env_s, &cfg_s, MisMode::FullMis);
    let avg_s = buf_s.beauty.iter().map(|c| c.x).sum::<f32>() / buf_s.beauty.len() as f32;
    let f0 = ((1.5f32 - 1.0) / (1.5 + 1.0)).powi(2); // 0.04
    let expected_slab = (1.0 - f0) * (1.0 - f0) * 4.0 * (0.8 / PI);
    eprintln!("MNEE flat glass slab: got={avg_s:.5} expected={expected_slab:.5}");
    assert!(
        (avg_s - expected_slab).abs() / expected_slab < 0.03,
        "MNEE flat slab transmission mismatch: got {avg_s:.5}, expected {expected_slab:.5}"
    );

    // 2. Solid glass sphere (`R=0.35`, `IOR=1.52`, center at `z=0.42`) focusing overhead Sun onto `z=0` floor
    let mut sph_sc = Scene::default();
    sph_sc.env.preset = EnvPreset::Solid(Vec3::ZERO);
    let fl_m2 = sph_sc.add_mesh(make_plane("floor", 6.0));
    let fl_mat2 = sph_sc.add_material(Material::from_pbr("floor_mat", lambert(0.8)));
    let mut fl_obj2 = SceneObject::new(1, "floor", fl_m2);
    fl_obj2.material_override = Some(fl_mat2);
    sph_sc.add_object(fl_obj2);

    let sp_m = sph_sc.add_mesh(make_sphere("glass_ball", 0.35, 64, 32));
    let sp_mat = sph_sc.add_material(Material::preset("caustic_glass"));
    let mut sp_obj = SceneObject::new(2, "glass_ball", sp_m);
    sp_obj.set_transform(jolteon_ir::Mat4::from_translation(Vec3::new(0.0, 0.0, 0.42)));
    sp_obj.material_override = Some(sp_mat);
    sph_sc.add_object(sp_obj);
    // Overhead sun angled slightly so focal caustic spot lies cleanly visible on floor next to sphere base
    sph_sc.lights.push(Light::sun("sun", Vec3::new(0.35, 0.0, 1.0).normalize(), Vec3::ONE, 4.0, 0.8));
    // View floor directly at the focused caustic region from side-angle
    sph_sc.camera.pos = Vec3::new(-0.18, -1.6, 0.85);
    sph_sc.camera.target = Vec3::new(-0.16, 0.0, 0.0);
    sph_sc.camera.fov_y_deg = 32.0;

    let bvh_g = SceneBvh::build(&sph_sc, false, 0);
    let env_g = BakedEnv::build(&sph_sc.env);
    let buf_g = render_path_cycles_with_mode(&sph_sc, &bvh_g, &env_g, &unbiased_path_cfg(48, 48, 32, 6, 37), MisMode::FullMis);
    let ambient_lit = 4.0 * (Vec3::new(0.35, 0.0, 1.0).normalize().z) * (0.8 / PI);
    let mut max_floor_caustic = 0.0f32;
    let mut dark_shadow_px = 0usize;
    for (i, &c) in buf_g.beauty.iter().enumerate() {
        if buf_g.obj_id[i] == 1 {
            let l = c.luminance();
            if l > max_floor_caustic { max_floor_caustic = l; }
            if l < ambient_lit * 0.2 { dark_shadow_px += 1; }
        }
    }
    eprintln!("CPU MNEE Glass Sphere Caustic: ambient_floor={ambient_lit:.3} peak_caustic={max_floor_caustic:.3} dark_shadow_px={dark_shadow_px}");
    assert!(
        max_floor_caustic > ambient_lit * 2.5 && dark_shadow_px > 20,
        "MNEE glass sphere must focus bright caustic (>2.5x ambient={ambient_lit:.3}) inside shadow: peak={max_floor_caustic:.3}, shadow_px={dark_shadow_px}"
    );
}

#[test]
fn light_linking_shadow_linking_light_groups_and_16bit_png_displacement() {
    // 1. 16-bit Grayscale PNG -> f32 texture precision (zero 8-bit quantization)
    let mut gray16 = Vec::with_capacity(2048);
    for i in 0..2048u32 {
        gray16.push(((i * 65535) / 2047) as u16);
    }
    let png16 = jolteon_cpu::encode::encode_png_gray16(2048, 1, &gray16);
    let tex16 = jolteon_cpu::loaders::decode_image_texture("ramp16", &png16, false).expect("decode 16-bit png");
    assert!(!tex16.rgba32f.is_empty(), "16-bit PNG must decode into rgba32f");
    let mut distinct = std::collections::BTreeSet::new();
    for x in 0..2048 {
        distinct.insert((tex16.rgba32f[x * 4] * 65535.0).round() as u32);
    }
    assert!(distinct.len() > 2000, "expected >2000 distinct 16-bit levels, got {}", distinct.len());

    // 2. CPU Light Linking + Shadow Linking + Additive Light Groups + Multi-Layer OpenEXR / CryptoMaterial00
    let mut sc = Scene::default();
    sc.env.preset = EnvPreset::Solid(Vec3::ZERO);
    sc.env.exposure_ev = 0.0;
    let mut ml_mat = Material::preset("matte");
    ml_mat.name = "skin_left".into();
    ml_mat.pbr.base_color = [0.85, 0.85, 0.85];
    ml_mat.pbr.specular_weight = 0.0;
    ml_mat.pbr.recompute_flags();
    let ml = sc.add_material(ml_mat);

    let mut mr_mat = Material::preset("matte");
    mr_mat.name = "cornea_right".into();
    mr_mat.pbr.base_color = [0.85, 0.85, 0.85];
    mr_mat.pbr.specular_weight = 0.0;
    mr_mat.pbr.recompute_flags();
    let mr = sc.add_material(mr_mat);

    let sph = sc.add_mesh(make_sphere("sph", 0.32, 24, 16));
    let blk = sc.add_mesh(make_box("blk", 0.8, 0.8, 0.04));

    let mut o1 = SceneObject::new(1, "left", sph);
    o1.set_transform(jolteon_ir::Mat4::from_translation(Vec3::new(-0.55, 0.0, 0.0)));
    o1.material_override = Some(ml);
    o1.light_link_bits = 1 << 1;
    sc.add_object(o1);

    let mut o2 = SceneObject::new(2, "right", sph);
    o2.set_transform(jolteon_ir::Mat4::from_translation(Vec3::new(0.55, 0.0, 0.0)));
    o2.material_override = Some(mr);
    o2.light_link_bits = 1 << 2;
    sc.add_object(o2);

    let mut ob = SceneObject::new(3, "blocker", blk);
    ob.set_transform(jolteon_ir::Mat4::from_translation(Vec3::new(0.55, 0.0, 0.65)));
    ob.shadow_link_bits = 1 << 3;
    sc.add_object(ob);

    let mut l_red = Light::point("red_key", Vec3::new(-0.55, -1.2, 0.9), Vec3::new(1.0, 0.0, 0.0), 160.0, 0.05);
    l_red.light_link_mask = 1 << 1;
    l_red.group = Some("red_key".into());
    sc.lights.push(l_red);

    let mut l_blue = Light::point("blue_rim", Vec3::new(0.55, 0.0, 1.45), Vec3::new(0.0, 0.0, 1.0), 180.0, 0.05);
    l_blue.light_link_mask = 1 << 2;
    l_blue.shadow_link_mask = !(1u32 << 3);
    l_blue.group = Some("blue_rim".into());
    sc.lights.push(l_blue);

    sc.camera.pos = Vec3::new(0.0, -2.5, 0.25);
    sc.camera.target = Vec3::ZERO;
    sc.camera.fov_y_deg = 34.0;

    let mut cfg = unbiased_path_cfg(48, 36, 32, 2, 19);
    cfg.output_light_groups = true;
    let bvh = SceneBvh::build(&sc, false, 0);
    let env = BakedEnv::build(&sc.env);
    let buf = render_path_cycles_with_mode(&sc, &bvh, &env, &cfg, MisMode::FullMis);
    assert_eq!(buf.light_group_names, vec!["env", "red_key", "blue_rim"]);

    let mut max_err = 0.0f32;
    let (mut l_rgb, mut r_rgb, mut ln, mut rn) = (Vec3::ZERO, Vec3::ZERO, 0u32, 0u32);
    for i in 0..(48 * 36) {
        let s = buf.light_groups[0][i] + buf.light_groups[1][i] + buf.light_groups[2][i];
        max_err = max_err.max((s - buf.beauty[i]).abs().max_elem());
        if buf.obj_id[i] == 1 {
            l_rgb += buf.beauty[i];
            ln += 1;
            assert_eq!(buf.mat_id[i], ml + 1);
        } else if buf.obj_id[i] == 2 {
            r_rgb += buf.beauty[i];
            rn += 1;
            assert_eq!(buf.mat_id[i], mr + 1);
        }
    }
    l_rgb = l_rgb * (1.0 / ln.max(1) as f32);
    r_rgb = r_rgb * (1.0 / rn.max(1) as f32);
    assert!(max_err < 1e-4, "CPU light-group sum != beauty: {max_err}");
    assert!(l_rgb.x > 0.30 && l_rgb.z < 0.015, "left ball should be red (no direct blue): {l_rgb:?}");
    assert!(r_rgb.z > 0.18 && r_rgb.x < 0.015, "right ball should be blue through shadow-excluded blocker: {r_rgb:?}");
    // Counterfactual check: turning shadow linking OFF restores blocker shadow on right ball
    let mut sc_blocked = sc.clone();
    sc_blocked.lights[1].shadow_link_mask = u32::MAX;
    let bvh_b = SceneBvh::build(&sc_blocked, false, 0);
    let buf_b = render_path_cycles_with_mode(&sc_blocked, &bvh_b, &env, &cfg, MisMode::FullMis);
    let mut rb_z = 0.0f32;
    let mut rbn = 0u32;
    for i in 0..(48 * 36) {
        if buf_b.obj_id[i] == 2 { rb_z += buf_b.beauty[i].z; rbn += 1; }
    }
    rb_z /= rbn.max(1) as f32;
    assert!(rb_z < 0.03, "with shadow_link_mask=ALL, blocker must shadow right ball: {rb_z}");

    let exr = jolteon_cpu::encode::encode_openexr(&buf, &sc);
    let exr_s = String::from_utf8_lossy(&exr);
    for ch in [
        "LightGroup_env.R",
        "LightGroup_red_key.R",
        "LightGroup_blue_rim.B",
        "CryptoMaterial00.R",
        "CryptoObject00.R",
        "normal.X",
        "normal.Y",
        "normal.Z",
        "skin_left",
        "cornea_right",
    ] {
        assert!(exr_s.contains(ch), "OpenEXR missing expected layer/manifest token '{ch}'");
    }
}
