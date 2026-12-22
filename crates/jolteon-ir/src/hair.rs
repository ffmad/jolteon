//! Native 3D Hair Strand Groom IR, Cem Yuksel `.hair` binary codec, procedural portrait/scalp
//! groomer, and parallel-transport micro-fiber cylinder builder for Chiang (2016) hair shading.
//!
//! Each strand compiles into a watertight 3-sided (or 4-sided) smooth-normal micro-fiber tube
//! whose vertex `tangent` stores the exact unit root-to-tip fiber direction `T`, whose smooth
//! radial `normal` encodes the exact cross-fiber offset `h = sin(gamma_o)` from any view/light
//! angle, and whose `uv = [u_along, strand_seed]` carries root-to-tip parameter & per-strand hash.

use crate::{Mat4, Mesh, Vec2, Vec3, PI, TAU};

/// Native 3D hair strand curve set (polylines with per-vertex fiber radius in Z-up meters).
#[derive(Clone, Debug, Default)]
pub struct HairGroom {
    pub name: String,
    /// Concatenated control points across all strands.
    pub points: Vec<Vec3>,
    /// Per-vertex strand radius in meters (same length as `points`).
    pub radii: Vec<f32>,
    /// Prefix-sum start indices into `points` (`strand_starts.len() == num_strands + 1`).
    pub strand_starts: Vec<u32>,
    /// Deterministic `[0, 1]` hash per strand for subtle melanin/color/frizz variation.
    pub strand_seeds: Vec<f32>,
}

/// Configuration for procedural scalp/head/sphere hair groom generation.
#[derive(Clone, Copy, Debug)]
pub struct HairGroomConfig {
    pub num_strands: usize,
    pub segments_per_strand: usize,
    pub num_clumps: usize,
    pub length: f32,
    pub root_radius: f32,
    pub tip_radius: f32,
    pub wave_amp: f32,
    pub wave_freq: f32,
    pub clump_strength: f32,
    pub frizz: f32,
    pub gravity: f32,
    pub part_x: f32,
    pub seed: u32,
}

impl Default for HairGroomConfig {
    fn default() -> Self {
        Self {
            num_strands: 10_000,
            segments_per_strand: 10,
            num_clumps: 72,
            length: 0.22,
            root_radius: 0.00075,
            tip_radius: 0.00018,
            wave_amp: 0.0085,
            wave_freq: 2.2,
            clump_strength: 0.62,
            frizz: 0.0022,
            gravity: 0.85,
            part_x: 0.02,
            seed: 1,
        }
    }
}

#[inline(always)]
fn hash_u32(mut x: u32) -> u32 {
    x ^= x >> 16;
    x = x.wrapping_mul(0x7FEB_352D);
    x ^= x >> 15;
    x = x.wrapping_mul(0x846C_A68B);
    x ^ (x >> 16)
}

#[inline(always)]
fn hash_f01(a: u32, b: u32) -> f32 {
    let h = hash_u32(a.wrapping_mul(0x9E37_79B9) ^ b.wrapping_mul(0x85EB_CA6B));
    (h as f32) * (1.0 / 4_294_967_296.0)
}

impl HairGroom {
    pub fn num_strands(&self) -> usize {
        self.strand_starts.len().saturating_sub(1)
    }

    pub fn push_strand(&mut self, pts: &[Vec3], radii: &[f32], seed: f32) {
        if pts.len() < 2 || pts.len() != radii.len() {
            return;
        }
        if self.strand_starts.is_empty() {
            self.strand_starts.push(0);
        }
        self.points.extend_from_slice(pts);
        self.radii.extend_from_slice(radii);
        self.strand_starts.push(self.points.len() as u32);
        self.strand_seeds.push(seed.clamp(0.0, 1.0));
    }

    /// Encode into Cem Yuksel's standard binary `.hair` format (`128 B` header + segments + points + thickness).
    pub fn to_yuksel_hair(&self) -> Vec<u8> {
        let n_strands = self.num_strands() as u32;
        let n_pts = self.points.len() as u32;
        // bit 0 = segments array, bit 1 = points array, bit 2 = thickness array
        let flags: u32 = 0x1 | 0x2 | 0x4;
        let mut out = Vec::with_capacity(
            128 + n_strands as usize * 2 + n_pts as usize * 16,
        );
        out.extend_from_slice(b"HAIR");
        out.extend_from_slice(&n_strands.to_le_bytes());
        out.extend_from_slice(&n_pts.to_le_bytes());
        out.extend_from_slice(&flags.to_le_bytes());
        out.extend_from_slice(&0u32.to_le_bytes()); // d_segments
        out.extend_from_slice(&0.0006f32.to_le_bytes()); // d_thickness (diameter)
        out.extend_from_slice(&0.0f32.to_le_bytes()); // d_transparency
        out.extend_from_slice(&0.5f32.to_le_bytes()); // d_color r
        out.extend_from_slice(&0.35f32.to_le_bytes()); // d_color g
        out.extend_from_slice(&0.22f32.to_le_bytes()); // d_color b
        let mut info = [0u8; 88];
        let tag = b"jolteon-ir HairGroom";
        info[..tag.len()].copy_from_slice(tag);
        out.extend_from_slice(&info);
        debug_assert_eq!(out.len(), 128);

        for s in 0..self.num_strands() {
            let cnt = self.strand_starts[s + 1] - self.strand_starts[s];
            let segs = cnt.saturating_sub(1).min(u16::MAX as u32) as u16;
            out.extend_from_slice(&segs.to_le_bytes());
        }
        for &p in &self.points {
            out.extend_from_slice(&p.x.to_le_bytes());
            out.extend_from_slice(&p.y.to_le_bytes());
            out.extend_from_slice(&p.z.to_le_bytes());
        }
        for &r in &self.radii {
            // Yuksel .hair stores diameter (thickness = 2 * radius)
            out.extend_from_slice(&(r * 2.0).to_le_bytes());
        }
        out
    }

    /// Decode Cem Yuksel's binary `.hair` format into a `HairGroom`.
    pub fn from_yuksel_hair(bytes: &[u8], name: impl Into<String>, default_radius: f32) -> Result<Self, String> {
        if bytes.len() < 128 || &bytes[0..4] != b"HAIR" {
            return Err("hair: invalid .hair file (missing 128-byte HAIR header)".into());
        }
        let rd_u32 = |o: usize| u32::from_le_bytes(bytes[o..o + 4].try_into().unwrap());
        let rd_f32 = |o: usize| f32::from_le_bytes(bytes[o..o + 4].try_into().unwrap());
        let n_strands = rd_u32(4) as usize;
        let n_pts = rd_u32(8) as usize;
        let flags = rd_u32(12);
        let d_segments = rd_u32(16) as usize;
        let d_thickness = rd_f32(20);
        if (flags & 0x2) == 0 {
            return Err("hair: .hair file has no points array".into());
        }
        let mut cursor = 128usize;
        let mut strand_starts = Vec::with_capacity(n_strands + 1);
        strand_starts.push(0u32);
        if (flags & 0x1) != 0 {
            let seg_bytes = n_strands.checked_mul(2).ok_or("hair: strand overflow")?;
            if cursor + seg_bytes > bytes.len() {
                return Err("hair: truncated segments array".into());
            }
            let mut acc = 0usize;
            for i in 0..n_strands {
                let segs = u16::from_le_bytes(bytes[cursor + i * 2..cursor + i * 2 + 2].try_into().unwrap()) as usize;
                acc += segs + 1;
                strand_starts.push(acc as u32);
            }
            cursor += seg_bytes;
        } else {
            let mut acc = 0usize;
            for _ in 0..n_strands {
                acc += d_segments + 1;
                strand_starts.push(acc as u32);
            }
        }
        let expected_pts = *strand_starts.last().unwrap_or(&0) as usize;
        if expected_pts != n_pts {
            return Err(format!("hair: point count mismatch (header {n_pts}, summed {expected_pts})"));
        }
        let pt_bytes = n_pts.checked_mul(12).ok_or("hair: point overflow")?;
        if cursor + pt_bytes > bytes.len() {
            return Err("hair: truncated points array".into());
        }
        let mut points = Vec::with_capacity(n_pts);
        for i in 0..n_pts {
            let o = cursor + i * 12;
            points.push(Vec3::new(rd_f32(o), rd_f32(o + 4), rd_f32(o + 8)));
        }
        cursor += pt_bytes;

        let fallback_r = if d_thickness > 1e-6 { d_thickness * 0.5 } else { default_radius.max(1e-5) };
        let radii = if (flags & 0x4) != 0 {
            let th_bytes = n_pts.checked_mul(4).ok_or("hair: thickness overflow")?;
            if cursor + th_bytes > bytes.len() {
                return Err("hair: truncated thickness array".into());
            }
            let mut out_r = Vec::with_capacity(n_pts);
            for i in 0..n_pts {
                out_r.push((rd_f32(cursor + i * 4) * 0.5).max(1e-5));
            }
            out_r
        } else {
            vec![fallback_r; n_pts]
        };
        let strand_seeds = (0..n_strands).map(|s| hash_f01(s as u32, 0x51F1_5EED)).collect();
        Ok(Self {
            name: name.into(),
            points,
            radii,
            strand_starts,
            strand_seeds,
        })
    }

    /// Generate a dense parallel vertical hair swatch / lock (for radiometric & material QA).
    pub fn swatch_lock(
        name: impl Into<String>,
        center: Vec3,
        width: f32,
        depth: f32,
        height: f32,
        num_strands: usize,
        segments: usize,
        radius: f32,
        wave_amp: f32,
        seed: u32,
    ) -> Self {
        let mut g = Self { name: name.into(), ..Default::default() };
        let segs = segments.max(2);
        let mut pts = Vec::with_capacity(segs + 1);
        let mut rads = Vec::with_capacity(segs + 1);
        for s in 0..num_strands {
            let u0 = hash_f01(s as u32, seed ^ 11) - 0.5;
            let u1 = hash_f01(s as u32, seed ^ 29) - 0.5;
            let phase = hash_f01(s as u32, seed ^ 47) * TAU;
            let sx = center.x + u0 * width;
            let sy = center.y + u1 * depth;
            pts.clear();
            rads.clear();
            for k in 0..=segs {
                let t = k as f32 / segs as f32;
                let w = wave_amp * t * (t * TAU * 1.5 + phase * 0.25).sin();
                let x = sx + w * 0.35;
                let y = sy + w;
                let z = center.z + height * (0.5 - t);
                pts.push(Vec3::new(x, y, z));
                rads.push(radius * (1.0 - 0.65 * t * t));
            }
            g.push_strand(&pts, &rads, hash_f01(s as u32, seed ^ 97));
        }
        g
    }

    /// Generate a realistic clumped, parted, wavy 3D hair groom draped over an ellipsoidal scalp/head
    /// centered at `center` with semi-axes `(rx, ry, rz)` (`-Y` = front face, `+Z` = crown).
    pub fn from_head_ellipsoid(
        name: impl Into<String>,
        center: Vec3,
        radii_xyz: Vec3,
        cfg: &HairGroomConfig,
    ) -> Self {
        let mut g = Self { name: name.into(), ..Default::default() };
        let segs = cfg.segments_per_strand.max(3);
        let rx = radii_xyz.x.max(0.02);
        let ry = radii_xyz.y.max(0.02);
        let rz = radii_xyz.z.max(0.02);

        // Natural curved & organically feathered forehead hairline:
        // Soft central peak, rounded upper-forehead arch tapering smoothly into temples with natural
        // multi-frequency irregular scallop so the hairline never reads as a horizontal ruler cut.
        let hairline_z = |x_n: f32, seed_val: f32| -> f32 {
            let ax = x_n.abs();
            let widows_peak = -0.048 * (-(ax / 0.13).powi(2)).exp();
            let temple_arch = 0.085 * (-((ax - 0.36) / 0.22).powi(2)).exp();
            let side_sweep = -0.52 * (ax * ax);
            let scallop = 0.032 * (x_n * 17.0 + seed_val * 2.1).sin()
                + 0.020 * (x_n * 41.0 - seed_val * 3.7).cos()
                + 0.038 * (seed_val - 0.5);
            0.55 + widows_peak + temple_arch + side_sweep + scallop
        };

        // Helper: sample a scalp root position & outward normal avoiding face front (`y < 0, z < hairline`).
        let sample_scalp = |idx: u32, salt: u32| -> Option<(Vec3, Vec3)> {
            for attempt in 0..20u32 {
                let u = hash_f01(idx.wrapping_mul(17) + attempt, cfg.seed ^ salt);
                let v = hash_f01(idx.wrapping_mul(31) + attempt, cfg.seed ^ salt.wrapping_mul(3));
                let z_n = -0.44 + 1.44 * u;
                let phi = v * TAU;
                let r_xy = (1.0 - z_n * z_n).max(0.0).sqrt();
                let x_n = r_xy * phi.cos();
                let y_n = r_xy * phi.sin();
                let edge_noise = hash_f01(idx.wrapping_mul(47) + attempt, cfg.seed ^ 0x4123);
                let front_cut = hairline_z(x_n, edge_noise);
                // Front face is -Y: feathered scalloped forehead hairline wrapping softly down temples
                if y_n < -0.06 && z_n < front_cut {
                    continue;
                }
                // Ear/cheek cutout on sides (preserves natural temple/sideburn lock in front of ear)
                if y_n < 0.16 && z_n < 0.02 && x_n.abs() > 0.76 {
                    continue;
                }
                // Lower back nape boundary
                if z_n < -0.36 + 0.18 * (x_n * x_n) {
                    continue;
                }
                let local = Vec3::new(x_n * rx, y_n * ry, z_n * rz);
                let n = Vec3::new(x_n / rx, y_n / ry, z_n / rz).normalize();
                return Some((center + local + n * 0.0005, n));
            }
            None
        };

        // Helper: enforce convex head ellipsoid + jaw/neck/shoulder clearance + open front face window
        // (keeps eyes, brows, nose, and mouth 100% free of stray hair strands!).
        let push_outside_body = |mut np: Vec3, side: f32| -> Vec3 {
            // Smooth front-face corridor shield below hairline: routes stray/flyaway strands smoothly
            // around the outer orbital/cheekbone edge instead of draping across the eyes/nose!
            let f_rel = np - center;
            if f_rel.y < -ry * 0.04 && f_rel.z < rz * 0.44 {
                // Smooth tapered face oval: gently narrower at upper temples so hair flows down smoothly
                // without horizontal temple tufts, and cleanly clears cheekbones below the eyes.
                let z_norm = ((f_rel.z + rz * 0.06) / (rz * 0.54)).clamp(-1.0, 1.0);
                let temple_taper = ((f_rel.z - rz * 0.10) / (rz * 0.34)).clamp(0.0, 1.0);
                let face_w = rx * (0.96 - 0.10 * z_norm * z_norm - 0.10 * temple_taper);
                let push_s = if side != 0.0 {
                    side
                } else if f_rel.x >= cfg.part_x {
                    1.0
                } else {
                    -1.0
                };
                if f_rel.x.abs() < face_w {
                    let frac = (1.0 - f_rel.x.abs() / face_w).clamp(0.0, 1.0);
                    np.x = center.x + push_s * (face_w + rx * 0.04 * frac);
                    // Sweep gently back onto the cheekbone/temple perimeter so strands don't float out front
                    let target_y = center.y - ry * (0.28 - 0.18 * frac);
                    if np.y < target_y {
                        np.y = np.y + (target_y - np.y) * 0.72;
                    }
                }
            }
            let d_ell = np - center;
            let ex = d_ell.x / (rx + 0.0030);
            let ey = d_ell.y / (ry + 0.0030);
            let ez = d_ell.z / (rz + 0.0030);
            let e2 = ex * ex + ey * ey + ez * ez;
            if e2 < 1.0 && e2 > 1e-6 {
                np = center + d_ell * (1.0 / e2.sqrt());
            }
            // Wider anatomical neck + lower-jaw cylinder clearance from below cheekbones down to collar
            if np.z < center.z - rz * 0.30 {
                let drop = ((center.z - rz * 0.30) - np.z).max(0.0);
                // Neck flares gently outward into shoulders below ~11cm under head center
                let neck_c = Vec2::new(center.x, center.y + ry * 0.06);
                let neck_r = rx * (0.72 + (drop * 1.45).min(0.45));
                let dx = np.x - neck_c.x;
                let dy = np.y - neck_c.y;
                let nr = (dx * dx + dy * dy).sqrt();
                if nr < neck_r && nr > 1e-5 {
                    np.x = neck_c.x + dx * (neck_r / nr);
                    np.y = neck_c.y + dy * (neck_r / nr);
                }
            }
            np
        };

        // Trace one strand from `(root, n)` with natural parting, silky crown curve, face-framing drape, and waves.
        let build_strand_curve = |root: Vec3, n_root: Vec3, len_scale: f32, wave_phase: f32, frizz_seed: u32| -> Vec<Vec3> {
            let mut pts = Vec::with_capacity(segs + 1);
            let total_len = (cfg.length * len_scale).max(0.015);
            let rel0 = root - center;
            // Parting side: soft organic jitter around `part_x` avoids a synthetic bald part wedge
            let part_jit = (hash_f01(frizz_seed, 53) - 0.5) * 0.010;
            let side = if rel0.x >= cfg.part_x + part_jit { 1.0f32 } else { -1.0f32 };
            let dist_from_part = ((rel0.x - cfg.part_x).abs() / rx).clamp(0.0, 1.0);
            let crown_lift = (1.0 - dist_from_part * 0.65).max(0.20) * (rel0.z / rz).clamp(0.0, 1.0);
            let root_front = (-rel0.y / ry).clamp(0.0, 1.0);
            // Cancel forward `-Y` launch on forehead roots so parted hair sweeps cleanly over temples,
            // never falling forward over eyes/nose!
            let n_tangential = Vec3::new(
                n_root.x,
                if n_root.y < 0.0 { n_root.y * (1.0 - 0.92 * root_front) } else { n_root.y },
                n_root.z.max(0.0),
            );
            let mut p = root;
            let mut dir = (n_tangential * (0.34 + 0.18 * crown_lift)
                + Vec3::new(
                    side * (0.62 + 0.65 * root_front),
                    0.22 + 0.65 * root_front,
                    -0.14 + 0.16 * root_front,
                ))
            .normalize();
            pts.push(p);

            let mut prev_s = 0.0f32;
            for k in 1..=segs {
                let t = k as f32 / segs as f32;
                // Progressive step sizing (`t^1.32`): denser micro-steps over the curved crown/part
                // eliminate polygonal kinks while preserving full drape length at the ends.
                let s_cur = t.powf(1.32);
                let step = (s_cur - prev_s) * total_len;
                prev_s = s_cur;

                // Strong face-corridor parting sweep: guides forehead & temple strands smoothly around
                // the outer orbital/cheekbone rim so the eyes, brows, nose, and lips stay 100% open.
                let rel = p - center;
                let front_clear = if rel.y < -ry * 0.02 {
                    let frontness = ((-rel.y / ry) - 0.02).clamp(0.0, 1.0);
                    let x_center = (1.0 - (rel.x.abs() / (rx * 1.02))).clamp(0.0, 1.0);
                    let z_face = 1.0 - ((rel.z - rz * 0.72) / (rz * 0.35)).clamp(0.0, 1.0);
                    Vec3::new(
                        side * (0.65 + 1.15 * x_center) * frontness * (0.4 + 0.6 * z_face),
                        (0.45 + 0.85 * x_center) * frontness * (0.4 + 0.6 * z_face),
                        0.0,
                    )
                } else {
                    Vec3::ZERO
                };
                // Subtle natural inward curl below jawline so ends softly frame cheeks/shoulders
                let jaw_curl = if t > 0.55 {
                    let curl_w = ((t - 0.55) / 0.45).powf(1.2) * 0.12;
                    Vec3::new(-side * curl_w, 0.04 * curl_w, 0.0)
                } else {
                    Vec3::ZERO
                };
                let wave_t = t * TAU * cfg.wave_freq + wave_phase;
                let wave = Vec3::new(
                    wave_t.sin() * cfg.wave_amp * (0.18 + 0.82 * t),
                    (wave_t * 0.85 + 1.1).cos() * cfg.wave_amp * 0.65 * (0.18 + 0.82 * t),
                    0.0,
                );
                let jx = (hash_f01(frizz_seed + k as u32, 101) - 0.5) * 2.0 * cfg.frizz;
                let jy = (hash_f01(frizz_seed + k as u32, 211) - 0.5) * 2.0 * cfg.frizz;
                let jz = (hash_f01(frizz_seed + k as u32, 307) - 0.5) * cfg.frizz;
                let desired = dir * 0.66
                    + Vec3::new(0.0, 0.0, -cfg.gravity * (0.28 + 1.32 * t))
                    + front_clear * (0.72 * (1.0 - 0.55 * t))
                    + jaw_curl
                    + (wave + Vec3::new(jx, jy, jz)) * (1.0 / step.max(4e-3)) * 0.12;
                dir = desired.try_normalize().unwrap_or(Vec3::new(0.0, 0.0, -1.0));
                let mut next_p = p + dir * step;
                let pushed = push_outside_body(next_p, side);
                if (pushed - next_p).len_sq() > 1e-10 {
                    next_p = pushed;
                    dir = (next_p - p).try_normalize().unwrap_or(dir);
                }
                p = next_p;
                pts.push(p);
            }
            pts
        };

        // 1. Build guide clumps
        let n_clumps = cfg.num_clumps.max(1);
        let mut clump_roots = Vec::with_capacity(n_clumps);
        let mut clump_curves = Vec::with_capacity(n_clumps);
        let mut clump_phases = Vec::with_capacity(n_clumps);
        for c in 0..n_clumps {
            if let Some((r, n)) = sample_scalp(c as u32, 0xC10B_0001) {
                let rel_r = r - center;
                // Natural layered length variation (softer shorter layers framing face, fuller length at back)
                let front_layer = if rel_r.y < 0.0 { 0.84 + 0.16 * (1.0 + rel_r.y / ry).clamp(0.0, 1.0) } else { 1.0 };
                let len_s = front_layer * (0.86 + 0.30 * hash_f01(c as u32, cfg.seed ^ 71));
                let ph = hash_f01(c as u32, cfg.seed ^ 137) * TAU;
                let curve = build_strand_curve(r, n, len_s, ph, (c as u32).wrapping_mul(997));
                clump_roots.push(r);
                clump_curves.push(curve);
                clump_phases.push(ph);
            }
        }
        if clump_roots.is_empty() {
            return g;
        }

        // 2. Populate child strands (~88% main + wispy flyaways, ~12% feathered forehead/temple baby hairs)
        let n_baby = ((cfg.num_strands as f32) * 0.11).round() as usize;
        let n_main = cfg.num_strands.saturating_sub(n_baby);
        let mut rads_main = Vec::with_capacity(segs + 1);
        let mut rads_fly = Vec::with_capacity(segs + 1);
        for k in 0..=segs {
            let t = k as f32 / segs as f32;
            let r_k = cfg.root_radius + (cfg.tip_radius - cfg.root_radius) * t.powf(1.35);
            rads_main.push(r_k);
            rads_fly.push(r_k * 0.56);
        }

        for s in 0..n_main {
            let Some((root, n)) = sample_scalp(s as u32, 0x57AA_0003) else {
                continue;
            };
            let root_right = (root.x - center.x) >= cfg.part_x;
            let mut best_c = 0usize;
            let mut best_d2 = f32::INFINITY;
            for (ci, &cr) in clump_roots.iter().enumerate() {
                let cr_right = (cr.x - center.x) >= cfg.part_x;
                let side_penalty = if cr_right == root_right { 0.0 } else { 1.0 };
                let d2 = (cr - root).len_sq() + side_penalty;
                if d2 < best_d2 {
                    best_d2 = d2;
                    best_c = ci;
                }
            }
            let rel_r = root - center;
            let in_front_center = rel_r.y < -ry * 0.25 && rel_r.x.abs() < rx * 0.55;
            let is_flyaway = !in_front_center && hash_f01(s as u32, cfg.seed ^ 9091) < 0.08;
            let front_layer = if rel_r.y < 0.0 { 0.82 + 0.18 * (1.0 + rel_r.y / ry).clamp(0.0, 1.0) } else { 1.0 };
            let len_s = front_layer * (0.76 + 0.42 * hash_f01(s as u32, cfg.seed ^ 313));
            let ph = clump_phases[best_c] + (hash_f01(s as u32, cfg.seed ^ 617) - 0.5) * 0.90;
            let mut pts = build_strand_curve(root, n, len_s, ph, (s as u32).wrapping_mul(1319));
            let guide = &clump_curves[best_c];
            let clump_w = if is_flyaway { cfg.clump_strength * 0.16 } else { cfg.clump_strength };
            let root_off = root - guide[0];
            let strand_side = if root_right { 1.0f32 } else { -1.0f32 };
            for k in 1..=segs {
                let t = k as f32 / segs as f32;
                let pull = clump_w * (0.14 + 0.86 * t.powf(0.85));
                let target = guide[k] + root_off * (1.0 - pull * 0.80);
                // Re-enforce head ellipsoid, neck clearance, AND open front face window after clump lerp!
                pts[k] = push_outside_body(pts[k].lerp(target, pull), strand_side);
            }
            let r_use = if is_flyaway { &rads_fly } else { &rads_main };
            g.push_strand(&pts, r_use, hash_f01(s as u32, cfg.seed ^ 0xBEEF));
        }

        // 3. Feathered fine baby-hair transition zone along forehead hairline & temples
        let baby_segs = (segs / 2).clamp(3, 5);
        for b in 0..n_baby {
            let id = (b as u32).wrapping_add(0xBA81_0000);
            let ux = hash_f01(id, cfg.seed ^ 0x1111) * 2.0 - 1.0; // -1..+1 across forehead/temples
            let x_n = (ux * 0.88).clamp(-0.88, 0.88);
            let edge_n = hash_f01(id, cfg.seed ^ 0x2222);
            let z_band = (hash_f01(id, cfg.seed ^ 0x3333) - 0.48) * 0.11;
            let z_n = (hairline_z(x_n, edge_n) + z_band).clamp(0.14, 0.90);
            let y2 = (1.0 - x_n * x_n - z_n * z_n).max(0.01);
            let y_n = -y2.sqrt();
            let local = Vec3::new(x_n * rx, y_n * ry, z_n * rz);
            let n_root = Vec3::new(x_n / rx, y_n / ry, z_n / rz).normalize();
            let root = center + local + n_root * 0.0008;

            let side = if local.x >= cfg.part_x { 1.0f32 } else { -1.0f32 };
            // Delicate short 9-22 mm wispy baby hairs lifting softly off the forehead and sweeping to temples
            let baby_len = (cfg.length * (0.036 + 0.052 * hash_f01(id, cfg.seed ^ 0x4444))).clamp(0.009, 0.022);
            let step = baby_len / baby_segs as f32;
            let rad_scale = 0.34 + 0.18 * hash_f01(id, cfg.seed ^ 0x5555);
            let mut p = root;
            let mut dir = (n_root * 0.20
                + Vec3::new(
                    side * (0.86 + 0.22 * hash_f01(id, cfg.seed ^ 0x6666)),
                    0.46,
                    0.06 - 0.24 * x_n.abs(),
                ))
            .normalize();
            let mut pts = Vec::with_capacity(baby_segs + 1);
            let mut rads = Vec::with_capacity(baby_segs + 1);
            pts.push(p);
            rads.push(cfg.root_radius * rad_scale);
            for k in 1..=baby_segs {
                let t = k as f32 / baby_segs as f32;
                let curl = Vec3::new(
                    side * 0.78 + (t * PI + edge_n * TAU).sin() * 0.12,
                    0.52,
                    -0.18 * (0.2 + 0.8 * t),
                );
                dir = (dir * 0.62 + curl * 0.38).try_normalize().unwrap_or(dir);
                p = push_outside_body(p + dir * step, side);
                pts.push(p);
                let r_k = (cfg.root_radius + (cfg.tip_radius - cfg.root_radius) * t.powf(1.2)) * rad_scale;
                rads.push(r_k.max(0.000035));
            }
            g.push_strand(&pts, &rads, hash_f01(id, cfg.seed ^ 0x7777));
        }
        g
    }

    /// Compile all strands into a smooth-normal micro-cylinder triangle `Mesh` with exact root-to-tip
    /// unit fiber tangents (`Mesh::tangents`), radial outward normals (`Mesh::normals`), and
    /// `uv = [u_along, strand_seed]`.
    pub fn to_mesh(&self, mat_idx: u32, sides: u32) -> Mesh {
        let sides = sides.clamp(3, 6) as usize;
        let n_strands = self.num_strands();
        let total_pts = self.points.len();
        let mut mesh = Mesh {
            name: self.name.clone(),
            ..Default::default()
        };
        if n_strands == 0 || total_pts < 2 {
            return mesh;
        }
        // Upper-bound preallocation
        let est_verts = total_pts * sides;
        let est_tris = total_pts * sides * 2;
        mesh.positions.reserve(est_verts);
        mesh.normals.reserve(est_verts);
        mesh.uvs.reserve(est_verts);
        mesh.tangents.reserve(est_verts);
        mesh.indices.reserve(est_tris);
        mesh.tri_materials.reserve(est_tris);

        let mut ring_cos = [0.0f32; 6];
        let mut ring_sin = [0.0f32; 6];
        for j in 0..sides {
            let a = (j as f32 / sides as f32) * TAU;
            ring_cos[j] = a.cos();
            ring_sin[j] = a.sin();
        }

        for s in 0..n_strands {
            let i0 = self.strand_starts[s] as usize;
            let i1 = self.strand_starts[s + 1] as usize;
            let count = i1.saturating_sub(i0);
            if count < 2 {
                continue;
            }
            let seed = self.strand_seeds.get(s).copied().unwrap_or(0.5);
            let pts = &self.points[i0..i1];
            let rads = &self.radii[i0..i1];

            // Compute smooth unit tangents along polyline
            let mut tangents = Vec::with_capacity(count);
            for k in 0..count {
                let d = if k == 0 {
                    pts[1] - pts[0]
                } else if k + 1 == count {
                    pts[k] - pts[k - 1]
                } else {
                    pts[k + 1] - pts[k - 1]
                };
                let t = d.try_normalize().unwrap_or(Vec3::new(0.0, 0.0, -1.0));
                tangents.push(t);
            }

            // Parallel-transport (Bishop) normal frame along the strand so tubes never twist/pinch
            let t0 = tangents[0];
            let ref_up = if t0.z.abs() < 0.9 { Vec3::Z } else { Vec3::X };
            let mut n_frame = ref_up.cross(t0).normalize();
            let mut b_frame = t0.cross(n_frame).normalize();
            // Rotate initial ring by deterministic per-strand angle so 3-sided edges never align into Moire bands
            let phi0 = seed * TAU;
            let (sp, cp) = phi0.sin_cos();
            let n_rot = (n_frame * cp + b_frame * sp).normalize();
            b_frame = t0.cross(n_rot).normalize();
            n_frame = n_rot;

            let base_vert = mesh.positions.len() as u32;
            let ring_count = count - 1; // last point is a single watertight tip apex
            for k in 0..ring_count {
                let tk = tangents[k];
                if k > 0 {
                    // Parallel transport frame from tangents[k-1] to tk
                    n_frame = (n_frame - tk * n_frame.dot(tk))
                        .try_normalize()
                        .unwrap_or_else(|| {
                            let up = if tk.z.abs() < 0.9 { Vec3::Z } else { Vec3::X };
                            up.cross(tk).normalize()
                        });
                    b_frame = tk.cross(n_frame).normalize();
                }
                let r = rads[k].max(1e-5);
                let u_along = k as f32 / (count - 1) as f32;
                let pk = pts[k];
                for j in 0..sides {
                    let radial = (n_frame * ring_cos[j] + b_frame * ring_sin[j]).normalize();
                    mesh.positions.push(pk + radial * r);
                    mesh.normals.push(radial);
                    mesh.uvs.push(Vec2::new(u_along, seed));
                    mesh.tangents.push([tk.x, tk.y, tk.z, 1.0]);
                }
            }
            // Tip apex vertex
            let tip_vert = mesh.positions.len() as u32;
            let t_tip = tangents[count - 1];
            let n_tip = (n_frame - t_tip * n_frame.dot(t_tip))
                .try_normalize()
                .unwrap_or_else(|| {
                    let up = if t_tip.z.abs() < 0.9 { Vec3::Z } else { Vec3::X };
                    up.cross(t_tip).normalize()
                });
            mesh.positions.push(pts[count - 1]);
            mesh.normals.push(n_tip);
            mesh.uvs.push(Vec2::new(1.0, seed));
            mesh.tangents.push([t_tip.x, t_tip.y, t_tip.z, 1.0]);

            // Emit side quads (2 tris each) between rings
            for k in 0..ring_count.saturating_sub(1) {
                let r0 = base_vert + (k * sides) as u32;
                let r1 = base_vert + ((k + 1) * sides) as u32;
                for j in 0..sides {
                    let jn = (j + 1) % sides;
                    let a = r0 + j as u32;
                    let b = r0 + jn as u32;
                    let c = r1 + j as u32;
                    let d = r1 + jn as u32;
                    mesh.indices.push([a, b, d]);
                    mesh.tri_materials.push(mat_idx);
                    mesh.indices.push([a, d, c]);
                    mesh.tri_materials.push(mat_idx);
                }
            }
            // Emit watertight tip cone cap
            let r_last = base_vert + ((ring_count - 1) * sides) as u32;
            for j in 0..sides {
                let jn = (j + 1) % sides;
                mesh.indices.push([r_last + j as u32, r_last + jn as u32, tip_vert]);
                mesh.tri_materials.push(mat_idx);
            }
        }
        mesh.recompute_bounds();
        mesh.curves = Some(self.clone());
        mesh
    }

    /// Snap every strand's root point cleanly onto the closest surface triangle of `mesh`
    /// (transformed by `xform`), and push any interior control points outside the surface by
    /// `keep_outside` meters so eyebrows, eyelashes, and scalp hairs never float or sink into skin.
    pub fn snap_to_surface(&mut self, mesh: &Mesh, xform: Mat4, root_offset: f32, keep_outside: f32) {
        if self.points.is_empty() || mesh.indices.is_empty() {
            return;
        }
        // Compute groom AABB + margin to pre-filter head triangles (typically ~200-500 tris!)
        let mut gmin = Vec3::splat(1e30);
        let mut gmax = Vec3::splat(-1e30);
        for &p in &self.points {
            gmin = gmin.min(p);
            gmax = gmax.max(p);
        }
        let pad = Vec3::splat(0.035);
        gmin = gmin - pad;
        gmax = gmax + pad;

        let mut tris: Vec<(Vec3, Vec3, Vec3, Vec3)> = Vec::new();
        let cell_sz = 0.014f32;
        let inv_cell = 1.0 / cell_sz;
        let cell_of = |p: Vec3| -> (i32, i32, i32) {
            (
                (p.x * inv_cell).floor() as i32,
                (p.y * inv_cell).floor() as i32,
                (p.z * inv_cell).floor() as i32,
            )
        };
        let mut grid: std::collections::HashMap<(i32, i32, i32), Vec<u32>> =
            std::collections::HashMap::new();

        for tri in &mesh.indices {
            let a = xform.transform_point(mesh.positions[tri[0] as usize]);
            let b = xform.transform_point(mesh.positions[tri[1] as usize]);
            let c = xform.transform_point(mesh.positions[tri[2] as usize]);
            let tmin = a.min(b).min(c);
            let tmax = a.max(b).max(c);
            if tmax.x < gmin.x || tmin.x > gmax.x || tmax.y < gmin.y || tmin.y > gmax.y || tmax.z < gmin.z || tmin.z > gmax.z {
                continue;
            }
            let fnrm = (b - a).cross(c - a).try_normalize().unwrap_or(Vec3::Z);
            let tid = tris.len() as u32;
            tris.push((a, b, c, fnrm));
            let c0 = cell_of(tmin);
            let c1 = cell_of(tmax);
            for cz in c0.2..=c1.2 {
                for cy in c0.1..=c1.1 {
                    for cx in c0.0..=c1.0 {
                        grid.entry((cx, cy, cz)).or_default().push(tid);
                    }
                }
            }
        }
        if tris.is_empty() {
            return;
        }

        let closest_on_tri = |p: Vec3, a: Vec3, b: Vec3, c: Vec3| -> Vec3 {
            let ab = b - a;
            let ac = c - a;
            let ap = p - a;
            let d1 = ab.dot(ap);
            let d2 = ac.dot(ap);
            if d1 <= 0.0 && d2 <= 0.0 {
                return a;
            }
            let bp = p - b;
            let d3 = ab.dot(bp);
            let d4 = ac.dot(bp);
            if d3 >= 0.0 && d4 <= d3 {
                return b;
            }
            let vc = d1 * d4 - d3 * d2;
            if vc <= 0.0 && d1 >= 0.0 && d3 <= 0.0 {
                let v = d1 / (d1 - d3).max(1e-12);
                return a + ab * v;
            }
            let cp = p - c;
            let d5 = ab.dot(cp);
            let d6 = ac.dot(cp);
            if d6 >= 0.0 && d5 <= d6 {
                return c;
            }
            let vb = d5 * d2 - d1 * d6;
            if vb <= 0.0 && d2 >= 0.0 && d6 <= 0.0 {
                let w = d2 / (d2 - d6).max(1e-12);
                return a + ac * w;
            }
            let va = d3 * d6 - d5 * d4;
            if va <= 0.0 && (d4 - d3) >= 0.0 && (d5 - d6) >= 0.0 {
                let w = (d4 - d3) / ((d4 - d3) + (d5 - d6)).max(1e-12);
                return b + (c - b) * w;
            }
            let denom = 1.0 / (va + vb + vc).max(1e-12);
            let v = vb * denom;
            let w = vc * denom;
            a + ab * v + ac * w
        };

        let n_strands = self.num_strands();
        let starts = &self.strand_starts;
        let grid_ref = &grid;
        let tris_ref = &tris;
        // Parallel strand-to-surface projection & head/neck clearance push-out (runs in <8ms for 18k strands)
        let n_threads = std::thread::available_parallelism()
            .map(|t| t.get())
            .unwrap_or(4)
            .clamp(1, 16);
        let strands_per = (n_strands + n_threads - 1) / n_threads;
        if n_strands > 0 {
            let mut strand_pts: Vec<&mut [Vec3]> = Vec::with_capacity(n_strands);
            let mut rest = self.points.as_mut_slice();
            let mut prev_end = 0usize;
            for s in 0..n_strands {
                let a = starts[s] as usize;
                let b = starts[s + 1] as usize;
                let skip = a.saturating_sub(prev_end);
                let (_, after_skip) = rest.split_at_mut(skip);
                let len = b.saturating_sub(a);
                let (seg, tail) = after_skip.split_at_mut(len);
                strand_pts.push(seg);
                rest = tail;
                prev_end = b;
            }
            std::thread::scope(|scope| {
                for chunk in strand_pts.chunks_mut(strands_per.max(1)) {
                    scope.spawn(move || {
                        let nearest = |p: Vec3, radius_cells: i32| -> (Vec3, Vec3, f32) {
                            let mut best_d2 = 1e30f32;
                            let mut best_q = p;
                            let mut best_n = Vec3::Z;
                            let (cx0, cy0, cz0) = (
                                (p.x * inv_cell).floor() as i32,
                                (p.y * inv_cell).floor() as i32,
                                (p.z * inv_cell).floor() as i32,
                            );
                            for dz in -radius_cells..=radius_cells {
                                for dy in -radius_cells..=radius_cells {
                                    for dx in -radius_cells..=radius_cells {
                                        if let Some(bucket) = grid_ref.get(&(cx0 + dx, cy0 + dy, cz0 + dz)) {
                                            for &tid in bucket {
                                                let (a, b, c, fnrm) = tris_ref[tid as usize];
                                                let q = closest_on_tri(p, a, b, c);
                                                let d2 = (p - q).len_sq();
                                                if d2 < best_d2 {
                                                    best_d2 = d2;
                                                    best_q = q;
                                                    best_n = fnrm;
                                                }
                                            }
                                        }
                                    }
                                }
                            }
                            (best_q, best_n, best_d2.sqrt())
                        };
                        for pts in chunk.iter_mut() {
                            if pts.is_empty() {
                                continue;
                            }
                            let (q0, n0, d0) = nearest(pts[0], 3);
                            if d0 < 0.048 {
                                let delta = (q0 + n0 * root_offset) - pts[0];
                                for p in pts.iter_mut() {
                                    *p = *p + delta;
                                }
                            }
                            if keep_outside > 0.0 {
                                for p in pts.iter_mut().skip(1) {
                                    let (q, n, d) = nearest(*p, 2);
                                    let signed = (*p - q).dot(n);
                                    if d < 0.028 && signed < keep_outside {
                                        *p = q + n * keep_outside;
                                    }
                                }
                            }
                        }
                    });
                }
            });
        }
    }

    /// Generate anatomical arched human eyebrows (left + right) from eye center landmarks.
    /// Face forward axis is derived automatically as `(left_eye - right_eye).cross(Vec3::Z)`.
    pub fn eyebrows(
        name: impl Into<String>,
        left_eye: Vec3,
        right_eye: Vec3,
        eye_r: f32,
        strands_per_brow: usize,
        seed: u32,
    ) -> Self {
        let mut g = Self { name: name.into(), ..Default::default() };
        let r = eye_r.max(0.008);
        let side_l = (left_eye - right_eye).try_normalize().unwrap_or(Vec3::X);
        let up = Vec3::Z;
        let fwd = side_l.cross(up).try_normalize().unwrap_or(Vec3::new(0.0, -1.0, 0.0));
        let count = strands_per_brow.clamp(32, 3000);
        let segs = 4usize;

        for (side_idx, &(eye_c, sgn)) in [(left_eye, 1.0f32), (right_eye, -1.0f32)].iter().enumerate() {
            let outward = side_l * sgn;
            for i in 0..count {
                let id = (side_idx as u32) * 100_000 + i as u32 + seed.wrapping_mul(7919);
                let u_t = (i as f32 + hash_f01(id, 1)) / count as f32;
                // Softly feathered sparse medial head, fullest body at mid-arch, delicate tapered lateral tail
                let t = u_t.powf(0.92);
                // Bell-shaped vertical scatter (sum of 2 uniforms) concentrates density in brow spine with soft fuzzy borders
                let v_bell = (hash_f01(id, 2) + hash_f01(id, 9)) - 1.0; // -1..+1 triangular/Gaussian-like

                // Lateral span from inner glabella (-1.18*r) cleanly out past lateral orbital rim (+2.10*r)
                let lat = r * (-1.18 + 3.28 * t);
                // Natural supraorbital bone arch (slightly lower & wider than stylized high bar)
                let arch = r * (1.04 + 0.32 * (1.0 - ((t - 0.64) / 0.64).powi(2)).max(0.0) - 0.28 * (t - 0.66).max(0.0));
                // Graduated medial feathering & tail taper
                let med_fade = (t / 0.16).clamp(0.35, 1.0);
                let tail_fade = (1.0 - ((t - 0.62).max(0.0) / 0.42)).clamp(0.24, 1.0);
                let half_h = r * (0.42 * med_fade * tail_fade).max(0.085);
                let z_off = arch + v_bell * half_h;
                // Wrap smoothly back along supraorbital forehead curvature toward temple
                let y_off = r * (1.16 - 0.64 * t * t);

                let root = eye_c + outward * lat + up * z_off + fwd * y_off;

                // Anatomical brow hair flow:
                // - Medial head sweeps upward and gently outward
                // - Upper border hairs angle slightly downward toward spine; lower border hairs angle upward into spine
                // - Outer tail sweeps smoothly laterally and downward
                let ang_up = if t < 0.24 {
                    0.86 - 2.4 * t - 0.18 * v_bell
                } else {
                    0.22 * (0.58 - t) - 0.40 * v_bell
                };
                let ang_out = 0.62 + 0.44 * t;
                let ang_fwd = 0.08 - 0.42 * t;
                let dir = (outward * ang_out + up * ang_up + fwd * ang_fwd
                    + Vec3::new(
                        (hash_f01(id, 3) - 0.5) * 0.16,
                        (hash_f01(id, 4) - 0.5) * 0.08,
                        (hash_f01(id, 5) - 0.5) * 0.15,
                    ))
                    .normalize();

                // Border & medial hairs are slightly shorter and finer for photoreal soft skin transition
                let border_scale = 1.0 - 0.28 * v_bell.abs();
                let len = r
                    * (0.48 + 0.26 * (1.0 - (t - 0.42).abs()) + 0.16 * (hash_f01(id, 6) - 0.5))
                    * border_scale
                    * (0.74 + 0.26 * med_fade);
                let root_rad = 0.000112 * (0.80 + 0.36 * hash_f01(id, 7)) * (0.72 + 0.28 * border_scale);
                let tip_rad = 0.000024;

                let mut pts = Vec::with_capacity(segs + 1);
                let mut rads = Vec::with_capacity(segs + 1);
                for k in 0..=segs {
                    let s = k as f32 / segs as f32;
                    let p = root + dir * (len * s) - fwd * (len * 0.18 * s * s);
                    pts.push(p);
                    rads.push(root_rad * (1.0 - s) + tip_rad * s);
                }
                g.push_strand(&pts, &rads, hash_f01(id, 8));
            }
        }
        g
    }

    /// Generate anatomical curved upper and lower human eyelashes around left + right eye landmarks.
    pub fn eyelashes(
        name: impl Into<String>,
        left_eye: Vec3,
        right_eye: Vec3,
        eye_r: f32,
        strands_per_eye: usize,
        seed: u32,
    ) -> Self {
        let mut g = Self { name: name.into(), ..Default::default() };
        let r = eye_r.max(0.008);
        let side_l = (left_eye - right_eye).try_normalize().unwrap_or(Vec3::X);
        let up = Vec3::Z;
        let fwd = side_l.cross(up).try_normalize().unwrap_or(Vec3::new(0.0, -1.0, 0.0));
        let n_upper = (strands_per_eye.clamp(24, 600) * 72) / 100;
        let n_lower = strands_per_eye.clamp(24, 600) - n_upper;
        let segs = 5usize;

        for (side_idx, &(eye_c, sgn)) in [(left_eye, 1.0f32), (right_eye, -1.0f32)].iter().enumerate() {
            let outward = side_l * sgn;
            // Upper eyelid fringe: 2-row staggered fine micro-tufts, delicate tapered shafts, graceful upward J/C-curl
            for i in 0..n_upper {
                let id = (side_idx as u32) * 50_000 + i as u32 + seed.wrapping_mul(3571);
                let clump_id = i / 5;
                let clump_t = (clump_id as f32 + 0.5) / ((n_upper / 5).max(1) as f32);
                let t = (i as f32 + 0.5 + (hash_f01(id, 1) - 0.5) * 0.80) / n_upper as f32;
                let lat = r * (-0.84 + 1.72 * t);
                let arc = (t * PI).sin().max(0.0);
                let row_jit = (hash_f01(id, 9) - 0.5) * 0.035;
                let z_off = r * (0.04 + 0.35 * arc.powf(0.84) + row_jit);
                let y_off = (r * r - (lat * 0.85).powi(2) - z_off * z_off).max(0.0).sqrt() + 0.0007;
                let root = eye_c + outward * lat + up * z_off + fwd * y_off;

                // Subtle organic convergence into 5-lash micro-tufts
                let clump_pull = (clump_t - t) * 1.45;
                let fan_out = (t - 0.30) * 0.56 + clump_pull;
                // Natural human lash length profile: shorter medially, longest at outer third (t ~ 0.72)
                let outer_peak = 0.65 + 0.55 * (-((t - 0.70) / 0.42).powi(2)).exp();
                let len = r * (0.42 * outer_peak + 0.24 * arc.powf(0.45)) * (0.78 + 0.40 * hash_f01(id, 2));
                // True fine human eyelash caliber (~74 um root tapering to ~16 um wispy tip)
                let r0 = 0.000074;
                let r1 = 0.000016;
                let mut pts = Vec::with_capacity(segs + 1);
                let mut rads = Vec::with_capacity(segs + 1);
                for k in 0..=segs {
                    let s = k as f32 / segs as f32;
                    let d = (fwd * (1.0 - 0.48 * s * s) + up * (-0.22 + 1.32 * s * s) + outward * (fan_out + 0.20 * s)).normalize();
                    let prev = if k == 0 { root } else { pts[k - 1] };
                    let p = if k == 0 { root } else { prev + d * (len / segs as f32) };
                    pts.push(p);
                    rads.push(r0 * (1.0 - s).powf(0.85) + r1 * s);
                }
                g.push_strand(&pts, &rads, hash_f01(id, 3));
            }
            // Lower eyelid fringe: delicate, fine, sparser downward curl tucked along lower lid edge
            for i in 0..n_lower {
                let id = (side_idx as u32) * 50_000 + 25_000 + i as u32 + seed.wrapping_mul(3571);
                let t = (i as f32 + 0.5 + (hash_f01(id, 1) - 0.5) * 0.80) / n_lower as f32;
                let lat = r * (-0.70 + 1.48 * t);
                let arc = (t * PI).sin().max(0.0);
                let z_off = -r * (0.09 + 0.23 * arc.powf(0.9));
                let y_off = (r * r - (lat * 0.85).powi(2) - z_off * z_off).max(0.0).sqrt() + 0.0006;
                let root = eye_c + outward * lat + up * z_off + fwd * y_off;

                let fan_out = (t - 0.42) * 0.46 + (hash_f01(id, 4) - 0.5) * 0.20;
                let len = r * (0.22 + 0.15 * arc) * (0.75 + 0.42 * hash_f01(id, 2));
                let r0 = 0.000042;
                let r1 = 0.000010;
                let mut pts = Vec::with_capacity(segs + 1);
                let mut rads = Vec::with_capacity(segs + 1);
                for k in 0..=segs {
                    let s = k as f32 / segs as f32;
                    let d = (fwd * (1.0 - 0.40 * s) - up * (0.28 + 0.62 * s) + outward * fan_out).normalize();
                    let prev = if k == 0 { root } else { pts[k - 1] };
                    let p = if k == 0 { root } else { prev + d * (len / segs as f32) };
                    pts.push(p);
                    rads.push(r0 * (1.0 - s) + r1 * s);
                }
                g.push_strand(&pts, &rads, hash_f01(id, 3));
            }
        }
        g
    }
}

/// Build an anatomical multi-part human eye (sclera, concave fibrous iris disc, dark pupil,
/// and outer refractive cornea dome with `IOR=1.376`) ready for MNEE cornea→iris caustics.
/// Eye looks toward `-Y`, centered at `Vec3::ZERO`, eyeball radius `eye_r` (default `0.012 m`).
pub fn build_anatomical_eye_meshes(
    eye_r: f32,
    sclera_mat: u32,
    iris_mat: u32,
    cornea_mat: u32,
    pupil_mat: u32,
) -> (Mesh, Mesh, Mesh, Mesh) {
    build_anatomical_eye_meshes_ex(eye_r, 0.34, sclera_mat, iris_mat, cornea_mat, pupil_mat)
}

/// Extended anatomical human eye builder with configurable pupil aperture ratio (`0.18..0.60`).
pub fn build_anatomical_eye_meshes_ex(
    eye_r: f32,
    pupil_ratio: f32,
    sclera_mat: u32,
    iris_mat: u32,
    cornea_mat: u32,
    pupil_mat: u32,
) -> (Mesh, Mesh, Mesh, Mesh) {
    let r = eye_r.max(0.005);
    // Cornea bulge protrudes forward (-Y) with tighter curvature radius (0.65*r) matching real human eye (~7.8mm vs 12mm sclera)
    let limbus_sin = 0.48f32; // iris radius ~5.8mm on 12mm eyeball
    let limbus_y = -r * (1.0 - limbus_sin * limbus_sin).sqrt();
    let limbus_rad = r * limbus_sin;

    // 1. Sclera shell (back hemisphere + front up to limbus)
    let mut sclera = Mesh { name: "eye_sclera".into(), ..Default::default() };
    let lat_s = 28usize;
    let lon_s = 48usize;
    let theta_start = limbus_sin.asin(); // polar angle from -Y axis
    for i in 0..=lat_s {
        let v = i as f32 / lat_s as f32;
        let th = theta_start + v * (PI - theta_start);
        let (st, ct) = th.sin_cos();
        for j in 0..=lon_s {
            let u = j as f32 / lon_s as f32;
            let ph = u * TAU;
            let (sp, cp) = ph.sin_cos();
            let dir = Vec3::new(st * cp, -ct, st * sp);
            sclera.positions.push(dir * r);
            sclera.normals.push(dir);
            sclera.uvs.push(Vec2::new(u, v));
        }
    }
    for i in 0..lat_s {
        for j in 0..lon_s {
            let a = (i * (lon_s + 1) + j) as u32;
            let b = a + 1;
            let c = a + (lon_s + 1) as u32;
            let d = c + 1;
            sclera.indices.push([a, c, b]);
            sclera.tri_materials.push(sclera_mat);
            sclera.indices.push([b, c, d]);
            sclera.tri_materials.push(sclera_mat);
        }
    }
    sclera.ensure_tangents();
    sclera.recompute_bounds();

    // 2. Concave Iris disc recessed slightly behind limbus (so cornea dome creates anterior chamber!)
    let mut iris = Mesh { name: "eye_iris".into(), ..Default::default() };
    let rings_i = 16usize;
    let segs_i = 64usize;
    let pupil_r = limbus_rad * pupil_ratio.clamp(0.18, 0.62);
    for i in 0..=rings_i {
        let v = i as f32 / rings_i as f32; // 0 = pupil edge, 1 = limbus
        let rad = pupil_r + (limbus_rad * 1.035 - pupil_r) * v;
        // Subtle anatomical dish concavity + raised collarette ring at v=0.35
        let collarette = (-((v - 0.35) / 0.14).powi(2)).exp() * (r * 0.018);
        let y = limbus_y + r * 0.065 * (1.0 - v * v) - collarette;
        for j in 0..=segs_i {
            let u = j as f32 / segs_i as f32;
            let ph = u * TAU;
            let (sp, cp) = ph.sin_cos();
            // Radial fibrous micro-ridge height in iris stroma
            let fiber = ((ph * 38.0).sin() * 0.5 + (ph * 71.0 + v * 4.0).sin() * 0.35) * (r * 0.004) * (1.0 - (v - 0.5).abs());
            iris.positions.push(Vec3::new(rad * cp, y - fiber, rad * sp));
            // Outward normal points toward -Y (front of eye), tilted slightly inward for dish
            let tilt = -0.10 * v;
            let n = Vec3::new(tilt * cp, -1.0, tilt * sp).normalize();
            iris.normals.push(n);
            // Polar UV: u = radial [0..1] (for collarette/stroma shading), v = angle [0..1]
            iris.uvs.push(Vec2::new(0.5 + 0.5 * v * cp, 0.5 + 0.5 * v * sp));
        }
    }
    for i in 0..rings_i {
        for j in 0..segs_i {
            let a = (i * (segs_i + 1) + j) as u32;
            let b = a + 1;
            let c = a + (segs_i + 1) as u32;
            let d = c + 1;
            // Winding produces outward geom_n toward -Y matching iris.normals
            iris.indices.push([a, c, b]);
            iris.tri_materials.push(iris_mat);
            iris.indices.push([b, c, d]);
            iris.tri_materials.push(iris_mat);
        }
    }
    iris.ensure_tangents();
    iris.recompute_bounds();

    // 3. Dark pupil backing disc slightly behind inner iris rim
    let mut pupil = Mesh { name: "eye_pupil".into(), ..Default::default() };
    let y_pupil = limbus_y + r * 0.075;
    pupil.positions.push(Vec3::new(0.0, y_pupil, 0.0));
    pupil.normals.push(Vec3::new(0.0, -1.0, 0.0));
    pupil.uvs.push(Vec2::new(0.5, 0.5));
    for j in 0..=segs_i {
        let ph = (j as f32 / segs_i as f32) * TAU;
        let (sp, cp) = ph.sin_cos();
        pupil.positions.push(Vec3::new(pupil_r * 1.04 * cp, y_pupil, pupil_r * 1.04 * sp));
        pupil.normals.push(Vec3::new(0.0, -1.0, 0.0));
        pupil.uvs.push(Vec2::new(0.5 + 0.5 * cp, 0.5 + 0.5 * sp));
    }
    for j in 0..segs_i {
        pupil.indices.push([0, (j + 2) as u32, (j + 1) as u32]);
        pupil.tri_materials.push(pupil_mat);
    }
    pupil.ensure_tangents();
    pupil.recompute_bounds();

    // 4. Smooth Refractive Cornea Dome (tighter anterior curvature R_c = 0.65*r joining limbus cleanly!)
    let mut cornea = Mesh { name: "eye_cornea".into(), ..Default::default() };
    let rc = r * 0.65;
    let th_max = (limbus_rad / rc).min(0.98).asin();
    let cy = limbus_y + rc * th_max.cos();
    let lat_c = 24usize;
    let lon_c = 64usize;
    for i in 0..=lat_c {
        let v = i as f32 / lat_c as f32;
        let th = v * th_max;
        let (st, ct) = th.sin_cos();
        for j in 0..=lon_c {
            let u = j as f32 / lon_c as f32;
            let ph = u * TAU;
            let (sp, cp) = ph.sin_cos();
            let n = Vec3::new(st * cp, -ct, st * sp).normalize();
            let pos = Vec3::new(rc * st * cp, cy - rc * ct, rc * st * sp);
            cornea.positions.push(pos);
            cornea.normals.push(n);
            cornea.uvs.push(Vec2::new(u, v));
        }
    }
    for i in 0..lat_c {
        for j in 0..lon_c {
            let a = (i * (lon_c + 1) + j) as u32;
            let b = a + 1;
            let c = a + (lon_c + 1) as u32;
            let d = c + 1;
            cornea.indices.push([a, c, b]);
            cornea.tri_materials.push(cornea_mat);
            cornea.indices.push([b, c, d]);
            cornea.tri_materials.push(cornea_mat);
        }
    }
    cornea.ensure_tangents();
    cornea.recompute_bounds();

    (sclera, iris, cornea, pupil)
}

/// Build anatomical peri-ocular adnexa meshes in the un-rotated eye-socket frame (`-Y` = front, `+Z` = up,
/// `medial_sgn` = `-1.0` for character's left eye where nose is at `-X`, `+1.0` for right eye where nose is at `+X`):
/// 1. **Lacrimal Caruncle + Plica Semilunaris**: moist pink mucosal mound filling the medial inner eye corner
///    so no hollow dark socket void shows between the sclera and medial canthus.
/// 2. **Wet Tear Meniscus**: smooth curved optical waterline ribbon hugging the lower eyelid-to-sclera junction
///    that catches realistic studio specular waterline glints.
pub fn build_eye_adnexa_meshes(
    eye_r: f32,
    medial_sgn: f32,
    caruncle_mat: u32,
    meniscus_mat: u32,
) -> (Mesh, Mesh) {
    let r = eye_r.max(0.005);
    let ms = if medial_sgn >= 0.0 { 1.0f32 } else { -1.0f32 };

    // 1. Lacrimal Caruncle + Plica Semilunaris: tucked organically inside the medial canthus socket
    //    (behind the eyelid inner corner so it seals the dark medial void without poking out like a bead!)
    let mut caruncle = Mesh { name: "eye_caruncle".into(), ..Default::default() };
    let cx = ms * r * 0.96;
    let cy = -r * 0.44;
    let cz = -r * 0.06;
    let rx = r * 0.32;
    let ry = r * 0.24;
    let rz = r * 0.21;
    let lat_k = 14usize;
    let lon_k = 20usize;
    for i in 0..=lat_k {
        let v = i as f32 / lat_k as f32;
        let th = v * PI;
        let (st, ct) = th.sin_cos();
        for j in 0..=lon_k {
            let u = j as f32 / lon_k as f32;
            let ph = u * TAU;
            let (sp, cp) = ph.sin_cos();
            let dir = Vec3::new(st * cp, st * sp, ct);
            // Flatten & taper laterally into thin plica semilunaris hugging the sclera smoothly
            let lateral_t = (-dir.x * ms).clamp(0.0, 1.0);
            let taper = 1.0 - 0.42 * lateral_t;
            let bump = 1.0 + 0.04 * (ph * 3.0 + th * 2.0).sin();
            let lx = dir.x * rx * bump;
            let ly = dir.y * ry * taper;
            let lz = dir.z * rz * taper;
            let mut p = Vec3::new(cx + lx, cy + ly, cz + lz);
            // Hug outer sclera surface softly without bulging forward into the visible sclera
            let r_sq = p.x * p.x + p.y * p.y + p.z * p.z;
            let min_r = r * 0.93;
            if r_sq < min_r * min_r && r_sq > 1e-8 {
                p = p * (min_r / r_sq.sqrt());
            }
            let n = Vec3::new(dir.x / rx, dir.y / ry, dir.z / rz).normalize();
            caruncle.positions.push(p);
            caruncle.normals.push(n);
            caruncle.uvs.push(Vec2::new(u, v));
        }
    }
    for i in 0..lat_k {
        for j in 0..lon_k {
            let a = (i * (lon_k + 1) + j) as u32;
            let b = a + 1;
            let c = a + (lon_k + 1) as u32;
            let d = c + 1;
            caruncle.indices.push([a, c, b]);
            caruncle.tri_materials.push(caruncle_mat);
            caruncle.indices.push([b, c, d]);
            caruncle.tri_materials.push(caruncle_mat);
        }
    }
    caruncle.ensure_tangents();
    caruncle.recompute_bounds();

    // 2. Wet Tear Meniscus Waterline Ribbon tucked snugly along the lower eyelid rim (below the iris!)
    let mut meniscus = Mesh { name: "eye_tear_meniscus".into(), ..Default::default() };
    let segs_u = 32usize;
    let segs_v = 8usize;
    let tube_r = r * 0.022; // ~0.26mm delicate optical tear waterline
    let mut spine = Vec::with_capacity(segs_u + 1);
    for i in 0..=segs_u {
        let t = i as f32 / segs_u as f32;
        // Sweep from medial canthus (t=0) low along the lower lid rim to lateral canthus (t=1)
        let x = ms * r * (0.76 - 1.50 * t);
        let arc = (t * PI).sin().max(0.0);
        let z = -r * (0.28 + 0.14 * arc.powf(0.85));
        let y_surf = -(r * r - x * x - z * z).max(0.0001).sqrt();
        spine.push(Vec3::new(x, y_surf - tube_r * 0.35, z));
    }
    for i in 0..=segs_u {
        let t = i as f32 / segs_u as f32;
        let tan = if i == 0 {
            (spine[1] - spine[0]).try_normalize().unwrap_or(Vec3::X)
        } else if i == segs_u {
            (spine[segs_u] - spine[segs_u - 1]).try_normalize().unwrap_or(Vec3::X)
        } else {
            (spine[i + 1] - spine[i - 1]).try_normalize().unwrap_or(Vec3::X)
        };
        let out_n = spine[i].try_normalize().unwrap_or(Vec3::new(0.0, -1.0, 0.0));
        let binorm = tan.cross(out_n).try_normalize().unwrap_or(Vec3::Z);
        let norm_o = binorm.cross(tan).try_normalize().unwrap_or(out_n);
        // Taper smoothly to zero at both inner and outer canthi
        let end_taper = (t * PI).sin().powf(0.45).max(0.12);
        let rad_i = tube_r * end_taper;
        for j in 0..=segs_v {
            let v = j as f32 / segs_v as f32;
            let ph = v * TAU;
            let (sp, cp) = ph.sin_cos();
            let radial = (norm_o * cp + binorm * sp).normalize();
            meniscus.positions.push(spine[i] + radial * rad_i);
            meniscus.normals.push(radial);
            meniscus.uvs.push(Vec2::new(t, v));
        }
    }
    for i in 0..segs_u {
        for j in 0..segs_v {
            let a = (i * (segs_v + 1) + j) as u32;
            let b = a + 1;
            let c = a + (segs_v + 1) as u32;
            let d = c + 1;
            meniscus.indices.push([a, b, c]);
            meniscus.tri_materials.push(meniscus_mat);
            meniscus.indices.push([b, d, c]);
            meniscus.tri_materials.push(meniscus_mat);
        }
    }
    meniscus.ensure_tangents();
    meniscus.recompute_bounds();

    (caruncle, meniscus)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{hair_color_to_sigma_a, hair_melanin_sigma_a, hair_sigma_a_to_preview_albedo};

    #[test]
    fn yuksel_hair_roundtrip_and_mesh_tangents_orthonormal() {
        let g = HairGroom::swatch_lock(
            "swatch",
            Vec3::ZERO,
            0.04,
            0.01,
            0.12,
            32,
            6,
            0.0005,
            0.004,
            7,
        );
        let bytes = g.to_yuksel_hair();
        let g2 = HairGroom::from_yuksel_hair(&bytes, "swatch2", 0.0005).unwrap();
        assert_eq!(g2.num_strands(), 32);
        assert_eq!(g2.points.len(), g.points.len());
        for (a, b) in g.points.iter().zip(g2.points.iter()) {
            assert!((*a - *b).len() < 1e-6);
        }
        let mesh = g2.to_mesh(0, 3);
        assert!(!mesh.indices.is_empty());
        assert_eq!(mesh.positions.len(), mesh.normals.len());
        assert_eq!(mesh.positions.len(), mesh.tangents.len());
        // Verify fiber normals and tangents are unit length and perpendicular on shaft vertices
        for i in 0..mesh.positions.len() {
            let n = mesh.normals[i];
            let t = Vec3::new(mesh.tangents[i][0], mesh.tangents[i][1], mesh.tangents[i][2]);
            assert!((n.len() - 1.0).abs() < 1e-4);
            assert!((t.len() - 1.0).abs() < 1e-4);
            assert!(n.dot(t).abs() < 1e-3, "normal must be orthogonal to fiber tangent");
        }
    }

    #[test]
    fn melanin_sigma_a_monotonic_and_white_furnace_zero() {
        let sa_white = hair_melanin_sigma_a(0.0, 0.0, Vec3::ONE, 0.3);
        assert!(sa_white.max_elem() < 1e-6);
        let sa_blonde = hair_melanin_sigma_a(0.25, 0.3, Vec3::ONE, 0.3);
        let sa_brunette = hair_melanin_sigma_a(0.75, 0.3, Vec3::ONE, 0.3);
        let sa_black = hair_melanin_sigma_a(0.95, 0.1, Vec3::ONE, 0.3);
        assert!(sa_blonde.y < sa_brunette.y && sa_brunette.y < sa_black.y);
        let c = Vec3::new(0.45, 0.25, 0.12);
        let roundtrip = hair_sigma_a_to_preview_albedo(hair_color_to_sigma_a(c, 0.3), 0.3);
        assert!((roundtrip - c).len() < 1e-3);
    }
}
