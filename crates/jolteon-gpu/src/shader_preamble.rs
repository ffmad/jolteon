//! Constants shared by runtime Metal compilation and offline SPIR-V compilation.

const KC_N: usize = 16;

fn ggx_lambda_iso_f64(cos_t: f64, alpha: f64) -> f64 {
    let c = cos_t.abs().max(1e-6);
    let tan2 = (1.0 - c * c).max(0.0) / (c * c);
    0.5 * ((1.0 + alpha * alpha * tan2).sqrt() - 1.0)
}

/// Precompute a deterministic 16x16 Kulla-Conty GGX directional-albedo table `(E_ss, E_ss5)`
/// and 16-entry hemispherical average table `(E_avg, E_f5_avg)` using Dupuy-Benyoub (2023)
/// bounded spherical-cap VNDF sampling with a Hammersley low-discrepancy sequence.
fn generate_kulla_conty_tables() -> (String, String) {
    let mut ess_entries = Vec::with_capacity(KC_N * KC_N);
    let mut eavg_entries = Vec::with_capacity(KC_N);

    for ir in 0..KC_N {
        let r = ((ir as f64 + 0.5) / KC_N as f64).max(0.015);
        let alpha = r * r;
        let mut avg_acc = 0.0f64;
        let mut avg5_acc = 0.0f64;
        let mut w_acc = 0.0f64;

        for ic in 0..KC_N {
            let nov = ((ic as f64 + 0.5) / KC_N as f64).clamp(0.005, 1.0);
            let wo_x = (1.0 - nov * nov).max(0.0).sqrt();
            let wo_z = nov;
            let mut sum = 0.0f64;
            let mut sum5 = 0.0f64;
            const SAMPLES: u32 = 128;
            for i in 0..SAMPLES {
                let u1 = (i as f64 + 0.5) / SAMPLES as f64;
                let u2 = (i.reverse_bits() as f64) * 2.328_306_436_538_696_3e-10;
                // Dupuy-Benyoub spherical cap VNDF in local frame (wo_y = 0)
                let vx = wo_x * alpha;
                let vz = wo_z.max(1e-5);
                let vlen = (vx * vx + vz * vz).sqrt();
                let (vx, vz) = (vx / vlen, vz / vlen);
                let phi = std::f64::consts::TAU * u1;
                let z = (1.0 - u2) * (1.0 + vz) - vz;
                let sin_t = (1.0 - z * z).max(0.0).sqrt();
                let hx_s = sin_t * phi.cos() + vx;
                let hy_s = sin_t * phi.sin();
                let hz_s = z + vz;
                let hx = hx_s * alpha;
                let hy = hy_s * alpha;
                let hz = hz_s.max(1e-5);
                let hlen = (hx * hx + hy * hy + hz * hz).sqrt();
                let (hx, _hy, hz) = (hx / hlen, hy / hlen, hz / hlen);
                let voh = (wo_x * hx + wo_z * hz).clamp(0.0, 1.0);
                let wi_z = 2.0 * voh * hz - wo_z;
                if wi_z > 0.0 {
                    let lo = ggx_lambda_iso_f64(wo_z, alpha);
                    let li = ggx_lambda_iso_f64(wi_z, alpha);
                    let g2_over_g1 = (1.0 + lo) / (1.0 + lo + li);
                    let om = (1.0 - voh).max(0.0);
                    let om5 = om * om * om * om * om;
                    sum += g2_over_g1;
                    sum5 += g2_over_g1 * om5;
                }
            }
            let q = |v: f64| (v * 4096.0).round() / 4096.0;
            let e = q((sum / SAMPLES as f64).clamp(0.02, 1.0));
            let e5 = q((sum5 / SAMPLES as f64).clamp(0.0, e));
            ess_entries.push(format!("float2({e:.6}f, {e5:.6}f)"));
            avg_acc += e * nov;
            avg5_acc += e5 * nov;
            w_acc += nov;
        }
        let q = |v: f64| (v * 4096.0).round() / 4096.0;
        let ea = q((avg_acc / w_acc).clamp(0.02, 1.0));
        let e5a = q((avg5_acc / w_acc).clamp(0.0, ea));
        eavg_entries.push(format!("float2({ea:.6}f, {e5a:.6}f)"));
    }

    (ess_entries.join(", "), eavg_entries.join(", "))
}

pub fn generate() -> String {
    let bands = jolteon_ir::PATH_SPECTRAL_BANDS
        .iter()
        .map(|(offset, rgb)| {
            format!(
                "float4({offset:.8}, {:.8}, {:.8}, {:.8})",
                rgb.x, rgb.y, rgb.z
            )
        })
        .collect::<Vec<_>>()
        .join(", ");
    let (kc_ess, kc_eavg) = generate_kulla_conty_tables();
    format!(
        "{}\n#define SVM_LIMIT {}\n#define SPECTRAL_BANDS {bands}\n#define KC_LUT_N {KC_N}u\n#define KC_ESS_ENTRIES {kc_ess}\n#define KC_EAVG_ENTRIES {kc_eavg}\n",
        jolteon_ir::shader::METAL_DEFINES,
        jolteon_ir::shader::MAX_OPS
    )
}
