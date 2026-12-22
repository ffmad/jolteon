//! Native 3D Hair Strand Groom IR, Cem Yuksel `.hair` binary codec, procedural portrait/scalp
//! groomer, and parallel-transport micro-fiber cylinder builder for Chiang (2016) hair shading.
//!
//! Each strand compiles into a watertight 3-sided (or 4-sided) smooth-normal micro-fiber tube
//! whose vertex `tangent` stores the exact unit root-to-tip fiber direction `T`, whose smooth
//! radial `normal` encodes the exact cross-fiber offset `h = sin(gamma_o)` from any view/light
//! angle, and whose `uv = [u_along, strand_seed]` carries root-to-tip parameter & per-strand hash.

use crate::{Mesh, Vec2, Vec3, PI, TAU};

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

        // Helper: sample a scalp root position & outward normal avoiding face front (`y < 0, z < hairline`).
        let sample_scalp = |idx: u32, salt: u32| -> Option<(Vec3, Vec3)> {
            // Rejection-free stratified upper/back head cap
            for attempt in 0..16u32 {
                let u = hash_f01(idx.wrapping_mul(17) + attempt, cfg.seed ^ salt);
                let v = hash_f01(idx.wrapping_mul(31) + attempt, cfg.seed ^ salt.wrapping_mul(3));
                // z_n in [-0.45, 1.0] (back nape goes lower, front hairline stops above forehead)
                let z_n = -0.42 + 1.42 * u;
                let phi = v * TAU;
                let r_xy = (1.0 - z_n * z_n).max(0.0).sqrt();
                let x_n = r_xy * phi.cos();
                let y_n = r_xy * phi.sin();
                // Front face is -Y: hairline curves down slightly at temples, higher across center forehead
                let front_cut = 0.48 - 0.12 * (x_n * x_n);
                if y_n < -0.10 && z_n < front_cut {
                    continue;
                }
                // Ear/cheek cutout on sides
                if y_n < 0.20 && z_n < 0.08 && x_n.abs() > 0.72 {
                    continue;
                }
                // Lower back nape boundary
                if z_n < -0.34 + 0.18 * (x_n * x_n) {
                    continue;
                }
                let local = Vec3::new(x_n * rx, y_n * ry, z_n * rz);
                let n = Vec3::new(x_n / rx, y_n / ry, z_n / rz).normalize();
                return Some((center + local + n * 0.0005, n));
            }
            None
        };

        // Trace one strand from `(root, n)` with natural parting, gravity drape, scalp collision push-out, and waves.
        let build_strand_curve = |root: Vec3, n_root: Vec3, len_scale: f32, wave_phase: f32, frizz_seed: u32| -> Vec<Vec3> {
            let mut pts = Vec::with_capacity(segs + 1);
            let total_len = (cfg.length * len_scale).max(0.015);
            let step = total_len / segs as f32;
            let rel0 = root - center;
            // Parting side: strands left/right of `part_x` sweep smoothly away from the part line
            let side = if rel0.x >= cfg.part_x { 1.0f32 } else { -1.0f32 };
            let mut p = root;
            // Initial lift off scalp + lateral sweep away from part line
            let mut dir = (n_root * 0.42 + Vec3::new(side * 0.55, 0.22, -0.30)).normalize();
            pts.push(p);

            for k in 1..=segs {
                let t = k as f32 / segs as f32;
                // Gravity bends strand downward; gentle backward sweep keeps face clear
                let rel = p - center;
                let front_clear = if rel.y < 0.0 {
                    Vec3::new(side * 0.45, 0.35, 0.0)
                } else {
                    Vec3::ZERO
                };
                let wave_t = t * TAU * cfg.wave_freq + wave_phase;
                let wave = Vec3::new(
                    wave_t.sin() * cfg.wave_amp * (0.2 + 0.8 * t),
                    (wave_t * 0.85 + 1.1).cos() * cfg.wave_amp * 0.65 * (0.2 + 0.8 * t),
                    0.0,
                );
                let jx = (hash_f01(frizz_seed + k as u32, 101) - 0.5) * 2.0 * cfg.frizz;
                let jy = (hash_f01(frizz_seed + k as u32, 211) - 0.5) * 2.0 * cfg.frizz;
                let jz = (hash_f01(frizz_seed + k as u32, 307) - 0.5) * cfg.frizz;
                let desired = dir * 0.72
                    + Vec3::new(0.0, 0.0, -cfg.gravity * (0.35 + 1.15 * t))
                    + front_clear * (0.35 * (1.0 - t))
                    + (wave + Vec3::new(jx, jy, jz)) * (1.0 / step.max(1e-3)) * 0.14;
                dir = desired.try_normalize().unwrap_or(Vec3::new(0.0, 0.0, -1.0));
                let mut next_p = p + dir * step;

                // Soft ellipsoid head + neck collision push-out so strands drape around skull/jaw naturally
                let d_ell = next_p - center;
                let ex = d_ell.x / (rx + 0.0025);
                let ey = d_ell.y / (ry + 0.0025);
                let ez = d_ell.z / (rz + 0.0025);
                let e2 = ex * ex + ey * ey + ez * ez;
                if e2 < 1.0 && e2 > 1e-6 {
                    let inv_e = 1.0 / e2.sqrt();
                    next_p = center + d_ell * inv_e;
                    dir = (next_p - p).try_normalize().unwrap_or(dir);
                }
                // Neck cylinder below chin
                if next_p.z < center.z - rz * 0.55 {
                    let neck_c = Vec2::new(center.x, center.y + ry * 0.14);
                    let neck_r = rx * 0.56;
                    let dx = next_p.x - neck_c.x;
                    let dy = next_p.y - neck_c.y;
                    let nr = (dx * dx + dy * dy).sqrt();
                    if nr < neck_r && nr > 1e-5 {
                        next_p.x = neck_c.x + dx * (neck_r / nr);
                        next_p.y = neck_c.y + dy * (neck_r / nr);
                    }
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
                let len_s = 0.88 + 0.26 * hash_f01(c as u32, cfg.seed ^ 71);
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

        // 2. Populate child strands attracted smoothly to nearest clump guide + flyaways
        let mut rads = Vec::with_capacity(segs + 1);
        for k in 0..=segs {
            let t = k as f32 / segs as f32;
            rads.push(cfg.root_radius + (cfg.tip_radius - cfg.root_radius) * t.powf(1.4));
        }

        for s in 0..cfg.num_strands {
            let Some((root, n)) = sample_scalp(s as u32, 0x57AA_0003) else {
                continue;
            };
            // Find nearest clump root on the same parting side so parting never pulls strands across the crown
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
            let is_flyaway = hash_f01(s as u32, cfg.seed ^ 9091) < 0.07;
            let len_s = 0.80 + 0.36 * hash_f01(s as u32, cfg.seed ^ 313);
            let ph = clump_phases[best_c] + (hash_f01(s as u32, cfg.seed ^ 617) - 0.5) * 0.85;
            let mut pts = build_strand_curve(root, n, len_s, ph, (s as u32).wrapping_mul(1319));
            let guide = &clump_curves[best_c];
            let clump_w = if is_flyaway { cfg.clump_strength * 0.18 } else { cfg.clump_strength };
            let root_off = root - guide[0];
            for k in 1..=segs {
                let t = k as f32 / segs as f32;
                // Clump pull peaks mid-to-tip so roots fill scalp densely while tips form crisp tapered locks
                let pull = clump_w * (0.15 + 0.85 * t.powf(0.85));
                let target = guide[k] + root_off * (1.0 - pull * 0.82);
                let mut np = pts[k].lerp(target, pull);
                // Re-enforce convex scalp clearance so chord lerping over the crown never dips under the skull
                let d_ell = np - center;
                let ex = d_ell.x / (rx + 0.0025);
                let ey = d_ell.y / (ry + 0.0025);
                let ez = d_ell.z / (rz + 0.0025);
                let e2 = ex * ex + ey * ey + ez * ez;
                if e2 < 1.0 && e2 > 1e-6 {
                    np = center + d_ell * (1.0 / e2.sqrt());
                }
                pts[k] = np;
            }
            g.push_strand(&pts, &rads, hash_f01(s as u32, cfg.seed ^ 0xBEEF));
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
        mesh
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
    let pupil_r = limbus_rad * 0.34;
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
