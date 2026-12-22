//! Pure-Rust Photoreal Human Portrait Texture & Facial Look-Dev Generators:
//! - Multi-scale 32-bit float (`rgba32f`) human skin pores & Langer-line micro-furrow height + tangent normal + roughness maps
//! - Landmark-driven anatomical facial skin map baker (melanin/hemoglobin mottle, cheek/nose/ear warmth,
//!   rosy moist lips, T-zone sebum roughness, orbital shadow, zone-modulated pore depth + zero eyelid poke-through mask)
//! - Anatomically vascularized sclera texture + fibrous Fuchs-crypt / collarette / limbal-ring iris texture

use crate::{linear_to_srgb, Mat4, Mesh, Texture2D, Vec3, TAU};

#[inline(always)]
fn hash_u32(mut x: u32) -> u32 {
    x ^= x >> 16;
    x = x.wrapping_mul(0x7FEB_352D);
    x ^= x >> 15;
    x = x.wrapping_mul(0x846C_A68B);
    x ^ (x >> 16)
}

#[inline(always)]
fn hash2_f01(ix: i32, iy: i32, seed: u32) -> (f32, f32) {
    let h1 = hash_u32(
        (ix as u32).wrapping_mul(0x9E37_79B9)
            ^ (iy as u32).wrapping_mul(0x85EB_CA6B)
            ^ seed.wrapping_mul(0xC2B2_AE35),
    );
    let h2 = hash_u32(h1 ^ 0x27D4_EB2D);
    (
        (h1 as f32) * (1.0 / 4_294_967_296.0),
        (h2 as f32) * (1.0 / 4_294_967_296.0),
    )
}

#[inline(always)]
fn hash3_f01(ix: i32, iy: i32, iz: i32, seed: u32) -> f32 {
    let h = hash_u32(
        (ix as u32).wrapping_mul(0x9E37_79B9)
            ^ (iy as u32).wrapping_mul(0x85EB_CA6B)
            ^ (iz as u32).wrapping_mul(0xC2B2_AE35)
            ^ seed,
    );
    (h as f32) * (1.0 / 4_294_967_296.0)
}

#[inline]
fn smoothstep(e0: f32, e1: f32, x: f32) -> f32 {
    let t = ((x - e0) / (e1 - e0)).clamp(0.0, 1.0);
    t * t * (3.0 - 2.0 * t)
}

#[inline]
fn value_noise3(p: Vec3, seed: u32) -> f32 {
    let fx = p.x.floor();
    let fy = p.y.floor();
    let fz = p.z.floor();
    let ix = fx as i32;
    let iy = fy as i32;
    let iz = fz as i32;
    let tx = p.x - fx;
    let ty = p.y - fy;
    let tz = p.z - fz;
    let ux = tx * tx * (3.0 - 2.0 * tx);
    let uy = ty * ty * (3.0 - 2.0 * ty);
    let uz = tz * tz * (3.0 - 2.0 * tz);

    let c000 = hash3_f01(ix, iy, iz, seed);
    let c100 = hash3_f01(ix + 1, iy, iz, seed);
    let c010 = hash3_f01(ix, iy + 1, iz, seed);
    let c110 = hash3_f01(ix + 1, iy + 1, iz, seed);
    let c001 = hash3_f01(ix, iy, iz + 1, seed);
    let c101 = hash3_f01(ix + 1, iy, iz + 1, seed);
    let c011 = hash3_f01(ix, iy + 1, iz + 1, seed);
    let c111 = hash3_f01(ix + 1, iy + 1, iz + 1, seed);

    let x00 = c000 + (c100 - c000) * ux;
    let x10 = c010 + (c110 - c010) * ux;
    let x01 = c001 + (c101 - c001) * ux;
    let x11 = c011 + (c111 - c011) * ux;
    let y0 = x00 + (x10 - x00) * uy;
    let y1 = x01 + (x11 - x01) * uy;
    y0 + (y1 - y0) * uz
}

#[inline]
fn fbm3(mut p: Vec3, octaves: u32, seed: u32) -> f32 {
    let mut sum = 0.0f32;
    let mut amp = 0.5f32;
    let mut norm = 0.0f32;
    for o in 0..octaves {
        sum += amp * value_noise3(p, seed.wrapping_add(o * 97));
        norm += amp;
        p = p * 2.03 + Vec3::new(13.7, -7.3, 5.1);
        amp *= 0.5;
    }
    sum / norm.max(1e-5)
}

/// Periodic Worley cellular distance `(f1, f2)` over an integer period `period` for seamless tiling.
#[inline]
fn worley_periodic(u: f32, v: f32, period: i32, seed: u32) -> (f32, f32) {
    let x = u * period as f32;
    let y = v * period as f32;
    let ix = x.floor() as i32;
    let iy = y.floor() as i32;
    let fx = x - ix as f32;
    let fy = y - iy as f32;
    let mut f1 = 1e9f32;
    let mut f2 = 1e9f32;
    for dy in -1..=1 {
        for dx in -1..=1 {
            let cx = (ix + dx).rem_euclid(period);
            let cy = (iy + dy).rem_euclid(period);
            let (jx, jy) = hash2_f01(cx, cy, seed);
            let rx = dx as f32 + jx - fx;
            let ry = dy as f32 + jy - fy;
            let d = (rx * rx + ry * ry).sqrt();
            if d < f1 {
                f2 = f1;
                f1 = d;
            } else if d < f2 {
                f2 = d;
            }
        }
    }
    (f1, f2)
}

/// Evaluate multi-scale sub-millimeter organic skin micro-relief height in `[0, 1]` (midlevel `0.5`)
/// at seamless UV `(u, v)`: combines fine dermal pores (`f1`), crossed polygonal Langer-line skin
/// tension micro-furrows (`f2 - f1`), and ultra-fine epidermal cellular grain.
#[inline]
fn skin_micro_height(u: f32, v: f32, pore_period: i32, groove_period: i32, wrinkle_amp: f32, seed: u32) -> f32 {
    // 1. Primary dermal pores (tight sub-mm circular dimples with subtle raised collar)
    let (p1, p2) = worley_periodic(u, v, pore_period, seed);
    let pore_dimple = (1.0 - smoothstep(0.0, 0.22, p1)).powf(1.65);
    let pore_rim = smoothstep(0.18, 0.28, p1) * (1.0 - smoothstep(0.28, 0.40, p1)) * 0.04;
    let cell_crease = 1.0 - smoothstep(0.0, 0.11, p2 - p1);

    // 2. Secondary micro-skin diamond Langer-line network (diagonal crossed tension furrows)
    let u_rot = u * 0.866 + v * 0.5;
    let v_rot = v * 0.866 - u * 0.5;
    let (g1, g2) = worley_periodic(u_rot, v_rot, groove_period, seed ^ 0x51A7);
    let micro_furrow = 1.0 - smoothstep(0.0, 0.095, g2 - g1);

    // 3. Tertiary fine epidermal cellular grain (breaks up waxy specular highlights!)
    let grain_p = ((groove_period as f32 * 1.65).round() as i32).max(groove_period + 8);
    let (m1, m2) = worley_periodic(u, v, grain_p, seed ^ 0xA3C9);
    let micro_cell = smoothstep(0.05, 0.34, m1) * 0.09 - (1.0 - smoothstep(0.0, 0.09, m2 - m1)) * 0.05;

    // 4. Fine dermal pillow between Langer grooves + subtle horizontal micro-wrinkle wave
    let pillow = smoothstep(0.04, 0.34, g1) * 0.10;
    let w_wave = ((v * TAU * 10.0 + (u * TAU * 3.0).sin() * 0.45).sin() * 0.5 + 0.5) * wrinkle_amp;

    (0.53 + pillow + pore_rim + micro_cell - 0.30 * pore_dimple - 0.12 * cell_crease - 0.13 * micro_furrow - 0.06 * w_wave).clamp(0.0, 1.0)
}

/// Generate a seamless tileable human skin pore & micro-furrow texture triplet:
/// `(height_rgba32f, tangent_normal_rgba8, metallic_roughness_rgba8)`.
pub fn generate_skin_pore_maps(
    size: u32,
    pore_density: f32,
    wrinkle_strength: f32,
    seed: u32,
) -> (Texture2D, Texture2D, Texture2D) {
    let n = size.clamp(64, 2048);
    let pore_p = (24.0 * pore_density.clamp(0.25, 4.0)).round() as i32;
    let groove_p = (42.0 * pore_density.clamp(0.25, 4.0)).round() as i32;
    let w_amp = wrinkle_strength.clamp(0.0, 1.0);

    let mut heights = vec![0.5f32; (n * n) as usize];
    for y in 0..n {
        let v = (y as f32 + 0.5) / n as f32;
        for x in 0..n {
            let u = (x as f32 + 0.5) / n as f32;
            heights[(y * n + x) as usize] = skin_micro_height(u, v, pore_p, groove_p, w_amp, seed);
        }
    }

    let mut h_f32 = vec![0.0f32; (n * n * 4) as usize];
    let mut nrm_u8 = vec![0u8; (n * n * 4) as usize];
    let mut mr_u8 = vec![0u8; (n * n * 4) as usize];
    let slope_scale = 2.6 * (n as f32 / 512.0).clamp(0.75, 2.5);

    for y in 0..n {
        let ym = (y + n - 1) % n;
        let yp = (y + 1) % n;
        for x in 0..n {
            let xm = (x + n - 1) % n;
            let xp = (x + 1) % n;
            let idx = (y * n + x) as usize;
            let h = heights[idx];
            let dx = (heights[(y * n + xp) as usize] - heights[(y * n + xm) as usize]) * slope_scale;
            let dy = (heights[(yp * n + x) as usize] - heights[(ym * n + x) as usize]) * slope_scale;
            let nrm = Vec3::new(-dx, -dy, 1.0).normalize();
            let o = idx * 4;
            h_f32[o] = h;
            h_f32[o + 1] = h;
            h_f32[o + 2] = h;
            h_f32[o + 3] = 1.0;

            nrm_u8[o] = ((nrm.x * 0.5 + 0.5) * 255.0).round().clamp(0.0, 255.0) as u8;
            nrm_u8[o + 1] = ((nrm.y * 0.5 + 0.5) * 255.0).round().clamp(0.0, 255.0) as u8;
            nrm_u8[o + 2] = ((nrm.z * 0.5 + 0.5) * 255.0).round().clamp(0.0, 255.0) as u8;
            nrm_u8[o + 3] = 255;

            // Cavity pores are slightly rougher & micro-ridges slightly glossier (glTF G=rough, B=metal)
            let cavity = (0.55 - h).clamp(0.0, 0.55) / 0.55;
            let rough = (0.38 + 0.22 * cavity).clamp(0.20, 0.72);
            mr_u8[o] = 255;
            mr_u8[o + 1] = (rough * 255.0).round().clamp(0.0, 255.0) as u8;
            mr_u8[o + 2] = 0;
            mr_u8[o + 3] = 255;
        }
    }

    (
        Texture2D::from_rgba32f("skin_pore_height", n, n, h_f32),
        Texture2D::from_rgba8("skin_pore_normal", n, n, nrm_u8, false),
        Texture2D::from_rgba8("skin_pore_mr", n, n, mr_u8, false),
    )
}

/// Generate a high-detail fibrous human iris stroma texture (`sRGB RGBA8`):
/// organic radial collagen fibers, jagged collarette ring, Fuchs crypts, contraction furrows,
/// central heterochromia warmth, and dark scleral limbal ring.
pub fn generate_iris_texture(
    size: u32,
    iris_col: [f32; 3],
    inner_col: [f32; 3],
    seed: u32,
) -> Texture2D {
    generate_iris_maps(size, iris_col, inner_col, seed).0
}

/// Generate a paired fibrous 3D human iris stroma `(albedo_srgb, tangent_normal_linear)` map set:
/// organic radial collagen trabeculae, raised jagged collarette ridge, recessed Fuchs crypts,
/// concentric contraction furrows, central heterochromia warmth, and softly feathered limbal ring.
pub fn generate_iris_maps(
    size: u32,
    iris_col: [f32; 3],
    inner_col: [f32; 3],
    seed: u32,
) -> (Texture2D, Texture2D) {
    let n = size.clamp(128, 1024);
    let mut px = vec![0u8; (n * n * 4) as usize];
    let mut height = vec![0.5f32; (n * n) as usize];
    let s_off = (seed as f32) * 1.37;
    for py in 0..n {
        let dy = (py as f32 + 0.5) / n as f32 * 2.0 - 1.0;
        for px_i in 0..n {
            let dx = (px_i as f32 + 0.5) / n as f32 * 2.0 - 1.0;
            let rad = (dx * dx + dy * dy).sqrt().clamp(0.0, 1.0);
            let ang = dy.atan2(dx);
            // Multi-scale organic radial collagen trabeculae with subtle wave distortion
            let warp = (ang * 7.0 + s_off).sin() * 0.085
                + (ang * 17.0 - s_off * 0.7).cos() * 0.045
                + (rad * 6.0 + ang * 3.0).sin() * 0.03;
            let f1 = (ang * 28.0 + warp * 15.0 + rad * 5.0).sin();
            let f2 = (ang * 67.0 - rad * 11.5 + s_off + warp * 8.0).sin();
            let f3 = (ang * 139.0 + rad * 19.0 - s_off * 1.3).sin();
            let f4 = (ang * 211.0 - rad * 26.0).sin();
            let fiber_relief = 0.42 * f1 + 0.28 * f2 + 0.18 * f3 + 0.10 * f4;
            let fibers = (0.58 + 0.26 * f1 + 0.15 * f2 + 0.09 * f3 + 0.05 * f4).clamp(0.14, 1.28);

            // Jagged raised collarette ridge around rad ~0.34
            let coll_r = 0.34 + 0.048 * (ang * 11.0 + s_off).sin() + 0.022 * (ang * 23.0).cos();
            let coll = (-((rad - coll_r) / 0.12).powi(2)).exp();
            let inner_zone = 1.0 - smoothstep(coll_r - 0.05, coll_r + 0.18, rad);

            // Deep organic Fuchs crypt pockets right outside the collarette
            let c_noise = fbm3(
                Vec3::new((ang.cos() * 5.5) + rad * 4.5, (ang.sin() * 5.5) - rad * 4.5, s_off),
                3,
                seed ^ 0x99,
            );
            let crypt_mask = smoothstep(0.55, 0.76, c_noise)
                * smoothstep(0.20, 0.38, rad)
                * (1.0 - smoothstep(0.68, 0.86, rad));
            let crypt_atten = 1.0 - 0.58 * crypt_mask;

            // Subtle concentric contraction furrows in outer iris stroma
            let furrow_wave = ((rad * 42.0 + warp * 2.5).sin() * 0.5 + 0.5) * smoothstep(0.54, 0.84, rad);
            let furrow = 1.0 - 0.16 * furrow_wave;

            // Soft organic limbal ring feathering at outer edge + subtle pupil ruff shadow
            let limbus_noise = 0.025 * (ang * 19.0 + s_off).sin();
            let limbus = 1.0 - smoothstep(0.74 + limbus_noise, 0.99, rad).powf(1.38) * 0.84;
            let pupil_rim = 0.68 + 0.32 * smoothstep(0.0, 0.14, rad);

            // 3D iris stroma micro-height for tangent-space normal map (catches refracted MNEE caustics!)
            let active_r = smoothstep(0.04, 0.15, rad) * (1.0 - smoothstep(0.84, 0.98, rad));
            let h_val = 0.5
                + active_r * (0.22 * fiber_relief + 0.24 * coll - 0.32 * crypt_mask - 0.08 * furrow_wave);
            height[(py * n + px_i) as usize] = h_val.clamp(0.0, 1.0);

            let off = ((py * n + px_i) * 4) as usize;
            for c in 0..3 {
                let heterochromia = (0.62 * coll + 0.48 * inner_zone).clamp(0.0, 0.88);
                let base_c = iris_col[c] * (1.0 - heterochromia) + inner_col[c] * heterochromia;
                let lin = (base_c * fibers * crypt_atten * furrow * limbus * pupil_rim).clamp(0.0, 1.0);
                px[off + c] = (linear_to_srgb(lin) * 255.0).round().clamp(0.0, 255.0) as u8;
            }
            px[off + 3] = 255;
        }
    }

    // Derive crisp OpenGL tangent-space normal map for 3D iris collagen stroma
    let mut nrm_px = vec![0u8; (n * n * 4) as usize];
    let slope = 2.8 * (n as f32 / 512.0).clamp(0.75, 2.0);
    for py in 0..n {
        let ym = py.saturating_sub(1);
        let yp = (py + 1).min(n - 1);
        for px_i in 0..n {
            let xm = px_i.saturating_sub(1);
            let xp = (px_i + 1).min(n - 1);
            let gx = (height[(py * n + xp) as usize] - height[(py * n + xm) as usize]) * slope;
            let gy = (height[(yp * n + px_i) as usize] - height[(ym * n + px_i) as usize]) * slope;
            let nrm = Vec3::new(-gx, -gy, 1.0).normalize();
            let off = ((py * n + px_i) * 4) as usize;
            nrm_px[off] = ((nrm.x * 0.5 + 0.5) * 255.0).round().clamp(0.0, 255.0) as u8;
            nrm_px[off + 1] = ((nrm.y * 0.5 + 0.5) * 255.0).round().clamp(0.0, 255.0) as u8;
            nrm_px[off + 2] = ((nrm.z * 0.5 + 0.5) * 255.0).round().clamp(0.0, 255.0) as u8;
            nrm_px[off + 3] = 255;
        }
    }
    (
        Texture2D::from_rgba8("eye_iris_tex", n, n, px, true),
        Texture2D::from_rgba8("eye_iris_normal", n, n, nrm_px, false),
    )
}

/// Generate a realistic off-white human sclera texture (`sRGB RGBA8`):
/// subtle blue-grey translucent transition right around the corneal limbus (`v ~ 0`),
/// clean warm ivory mid-sclera, and fine organic pinkish capillary warmth near outer corners (`v > 0.22`).
pub fn generate_sclera_texture(size: u32, vein_strength: f32, seed: u32) -> Texture2D {
    let n = size.clamp(128, 1024);
    let vs = vein_strength.clamp(0.0, 1.5);
    let mut px = vec![0u8; (n * n * 4) as usize];
    for py in 0..n {
        // Sclera UV v=0 is at the corneal limbus, v=1 is the back pole
        let v = (py as f32 + 0.5) / n as f32;
        for px_i in 0..n {
            let u = (px_i as f32 + 0.5) / n as f32;
            let ang = u * TAU;
            // Warm ivory base
            let mut col = Vec3::new(0.87, 0.84, 0.81);
            // Subtle cool translucent shadow right at limbus border
            let limbus_halo = 1.0 - smoothstep(0.0, 0.075, v);
            col = col.lerp(Vec3::new(0.56, 0.59, 0.62), limbus_halo * 0.42);

            // Peripheral redness strongest horizontally (medial & lateral canthi: cos^2(ang) ~ 1)
            let horiz_corner = ang.cos().abs().powf(1.8);
            let corner_band = smoothstep(0.09, 0.34, v) * (1.0 - smoothstep(0.55, 0.85, v));
            let mottle = fbm3(Vec3::new(ang.cos() * 4.5, ang.sin() * 4.5, v * 9.0), 3, seed ^ 0x33);
            let blush = corner_band * (0.28 + 0.72 * horiz_corner) * (0.65 + 0.35 * mottle) * vs;

            // Delicate branching capillary threads
            let v_warp = fbm3(Vec3::new(ang.cos() * 8.0, ang.sin() * 8.0, v * 14.0), 3, seed ^ 0x77);
            let vein_ridge = 1.0 - smoothstep(0.0, 0.055, (v_warp - 0.5).abs());
            let vein = vein_ridge * corner_band * (0.35 + 0.65 * horiz_corner) * 0.42 * vs;

            col = col.lerp(Vec3::new(0.78, 0.46, 0.42), (blush * 0.38).clamp(0.0, 0.55));
            col = col.lerp(Vec3::new(0.68, 0.24, 0.22), vein.clamp(0.0, 0.5));
            // Subtle upper-eyelid ambient shadow gradient on superior sclera (ang.sin() > 0 = +Z up)
            let upper_lid_ao = smoothstep(0.12, 0.88, ang.sin()) * (1.0 - smoothstep(0.18, 0.58, v));
            col = col * (1.0 - 0.22 * upper_lid_ao);

            let off = ((py * n + px_i) * 4) as usize;
            px[off] = (linear_to_srgb(col.x.clamp(0.0, 1.0)) * 255.0).round() as u8;
            px[off + 1] = (linear_to_srgb(col.y.clamp(0.0, 1.0)) * 255.0).round() as u8;
            px[off + 2] = (linear_to_srgb(col.z.clamp(0.0, 1.0)) * 255.0).round() as u8;
            px[off + 3] = 255;
        }
    }
    Texture2D::from_rgba8("eye_sclera_tex", n, n, px, true)
}

/// Output bundle from `bake_facial_skin_maps`.
pub struct FacialSkinMaps {
    pub albedo: Texture2D,
    pub metallic_roughness: Texture2D,
    pub normal: Texture2D,
    pub height_f32: Texture2D,
}

/// Landmark-driven anatomical human facial skin texture baker (pure Rust, runs in ~30-90 ms).
///
/// Rasterizes `mesh` in its `TEXCOORD_0` atlas using world-space eye landmarks `(left_eye, right_eye)`
/// so scale-invariant IPD coordinates drive:
/// - Natural dermal melanin & hemoglobin mottle + subtle freckling
/// - Malar cheek, nose bridge/tip, ear, and brow hemoglobin warmth
/// - Soft rosy moist lips (with lower specular roughness)
/// - Subtle orbital eye-socket & nostril depth shading
/// - T-zone sebum roughness variation + multi-zone micro-pore normal & 32-bit float height
///   (automatically attenuating pore displacement to `0` on eyelid rims to prevent eyeball poke-through).
pub fn bake_facial_skin_maps(
    mesh: &Mesh,
    xform: Mat4,
    left_eye: Vec3,
    right_eye: Vec3,
    base_skin: [f32; 3],
    lip_tint: [f32; 3],
    size: u32,
    pore_tile: f32,
    seed: u32,
) -> Result<FacialSkinMaps, String> {
    if mesh.uvs.len() != mesh.positions.len() || mesh.indices.is_empty() {
        return Err(format!("bake_facial_skin_maps: mesh '{}' requires UVs and triangles", mesh.name));
    }
    let n = size.clamp(256, 2048);
    let nf = n as f32;

    // Anatomical head basis scaled by inter-pupillary distance (IPD ~ 0.061m)
    let eye_mid = (left_eye + right_eye) * 0.5;
    let eye_vec = left_eye - right_eye;
    let ipd = eye_vec.len().max(0.04);
    let side_l = eye_vec * (1.0 / ipd);
    let up = Vec3::Z;
    let fwd = side_l.cross(up).try_normalize().unwrap_or(Vec3::new(0.0, -1.0, 0.0));

    // Rasterize world-space 3D position + world normal into UV grid
    let total = (n * n) as usize;
    let mut pos_map = vec![Vec3::ZERO; total];
    let mut nrm_map = vec![Vec3::Z; total];
    let mut cov = vec![0u8; total];

    let world_pos: Vec<Vec3> = mesh.positions.iter().map(|&p| xform.transform_point(p)).collect();
    let origin_w = xform.transform_point(Vec3::ZERO);
    let world_nrm: Vec<Vec3> = if mesh.normals.len() == mesh.positions.len() {
        mesh.normals
            .iter()
            .map(|&vn| (xform.transform_point(vn) - origin_w).try_normalize().unwrap_or(Vec3::Z))
            .collect()
    } else {
        vec![Vec3::Z; mesh.positions.len()]
    };

    for tri in &mesh.indices {
        let (i0, i1, i2) = (tri[0] as usize, tri[1] as usize, tri[2] as usize);
        if i0 >= world_pos.len() || i1 >= world_pos.len() || i2 >= world_pos.len() {
            continue;
        }
        let uv0 = mesh.uvs[i0];
        let uv1 = mesh.uvs[i1];
        let uv2 = mesh.uvs[i2];
        let x0 = uv0.x * nf;
        let y0 = uv0.y * nf;
        let x1 = uv1.x * nf;
        let y1 = uv1.y * nf;
        let x2 = uv2.x * nf;
        let y2 = uv2.y * nf;
        let area = (x1 - x0) * (y2 - y0) - (x2 - x0) * (y1 - y0);
        if area.abs() < 1e-6 {
            continue;
        }
        let inv_a = 1.0 / area;
        let min_x = x0.min(x1).min(x2).floor().max(0.0) as u32;
        let max_x = x0.max(x1).max(x2).ceil().min(nf - 1.0) as u32;
        let min_y = y0.min(y1).min(y2).floor().max(0.0) as u32;
        let max_y = y0.max(y1).max(y2).ceil().min(nf - 1.0) as u32;
        let (p0, p1, p2) = (world_pos[i0], world_pos[i1], world_pos[i2]);
        let (n0, n1, n2) = (world_nrm[i0], world_nrm[i1], world_nrm[i2]);
        for py in min_y..=max_y {
            let cy = py as f32 + 0.5;
            for px in min_x..=max_x {
                let cx = px as f32 + 0.5;
                let w0 = ((x1 - cx) * (y2 - cy) - (x2 - cx) * (y1 - cy)) * inv_a;
                let w1 = ((x2 - cx) * (y0 - cy) - (x0 - cx) * (y2 - cy)) * inv_a;
                let w2 = 1.0 - w0 - w1;
                if w0 >= -1e-4 && w1 >= -1e-4 && w2 >= -1e-4 {
                    let idx = (py * n + px) as usize;
                    pos_map[idx] = p0 * w0 + p1 * w1 + p2 * w2;
                    nrm_map[idx] = (n0 * w0 + n1 * w1 + n2 * w2).try_normalize().unwrap_or(Vec3::Z);
                    cov[idx] = 1;
                }
            }
        }
    }

    // Build reusable high-frequency sub-millimeter skin pore + Langer-line height tile (512x512 seamless)
    let n_threads = std::thread::available_parallelism()
        .map(|t| t.get())
        .unwrap_or(4)
        .clamp(1, 16);
    let tile_n = 512u32;
    let mut pore_tile_h = vec![0.5f32; (tile_n * tile_n) as usize];
    {
        let tile_rows_per = (tile_n as usize + n_threads - 1) / n_threads;
        std::thread::scope(|scope| {
            for (ci, chunk) in pore_tile_h.chunks_mut(tile_rows_per * tile_n as usize).enumerate() {
                let y0 = ci * tile_rows_per;
                scope.spawn(move || {
                    let rows = chunk.len() / tile_n as usize;
                    for dy in 0..rows {
                        let ty = (y0 + dy) as u32;
                        let tv = (ty as f32 + 0.5) / tile_n as f32;
                        let row_off = dy * tile_n as usize;
                        for tx in 0..tile_n {
                            let tu = (tx as f32 + 0.5) / tile_n as f32;
                            chunk[row_off + tx as usize] =
                                skin_micro_height(tu, tv, 26, 48, 0.20, seed ^ 0x4242);
                        }
                    }
                });
            }
        });
    }
    let pore_tile_ref = &pore_tile_h;
    let sample_pore = |u: f32, v: f32| -> f32 {
        let su = (u * pore_tile).rem_euclid(1.0) * tile_n as f32;
        let sv = (v * pore_tile).rem_euclid(1.0) * tile_n as f32;
        let x0 = (su.floor() as u32) % tile_n;
        let y0 = (sv.floor() as u32) % tile_n;
        let x1 = (x0 + 1) % tile_n;
        let y1 = (y0 + 1) % tile_n;
        let fx = su - su.floor();
        let fy = sv - sv.floor();
        let h00 = pore_tile_ref[(y0 * tile_n + x0) as usize];
        let h10 = pore_tile_ref[(y0 * tile_n + x1) as usize];
        let h01 = pore_tile_ref[(y1 * tile_n + x0) as usize];
        let h11 = pore_tile_ref[(y1 * tile_n + x1) as usize];
        (h00 + (h10 - h00) * fx) * (1.0 - fy) + (h01 + (h11 - h01) * fx) * fy
    };

    let base_v = Vec3::from_array(base_skin);
    let lip_v = Vec3::from_array(lip_tint);
    let blush_v = Vec3::new(
        (base_skin[0] * 1.05).min(0.95),
        base_skin[1] * 0.72,
        base_skin[2] * 0.68,
    );
    let cool_orbit_v = Vec3::new(
        base_skin[0] * 0.72,
        base_skin[1] * 0.68,
        base_skin[2] * 0.78,
    );
    let brow_tint_v = Vec3::new(
        base_skin[0] * 0.80,
        base_skin[1] * 0.74,
        base_skin[2] * 0.70,
    );

    let mut albedo_px = vec![0u8; total * 4];
    let mut mr_px = vec![0u8; total * 4];
    let mut height_scalar = vec![0.5f32; total];
    let mut disp_height_scalar = vec![0.5f32; total];

    let rows_per = (n as usize + n_threads - 1) / n_threads;
    let nu = n as usize;
    {
        let cov_ref = &cov;
        let pos_ref = &pos_map;
        let nrm_ref = &nrm_map;
        let sample_pore_ref = &sample_pore;
        std::thread::scope(|scope| {
            let alb_chunks = albedo_px.chunks_mut(rows_per * nu * 4);
            let mr_chunks = mr_px.chunks_mut(rows_per * nu * 4);
            let h_chunks = height_scalar.chunks_mut(rows_per * nu);
            let dh_chunks = disp_height_scalar.chunks_mut(rows_per * nu);
            for (ci, (((alb_c, mr_c), h_c), dh_c)) in
                alb_chunks.zip(mr_chunks).zip(h_chunks).zip(dh_chunks).enumerate()
            {
                let y_start = ci * rows_per;
                scope.spawn(move || {
                    let local_rows = h_c.len() / nu;
                    for dy in 0..local_rows {
                        let py = (y_start + dy) as u32;
                        let v = (py as f32 + 0.5) / nf;
                        let local_row = dy * nu;
                        let global_row = (y_start + dy) * nu;
                        for px in 0..n {
                            let u = (px as f32 + 0.5) / nf;
                            let lidx = local_row + px as usize;
                            let gidx = global_row + px as usize;
                            let mut col = base_v;
                            let mut rough = 0.48f32;
                            let mut pore_h = 0.5f32;
                            let mut disp_h = 0.5f32;

                            if cov_ref[gidx] != 0 {
                                let wp = pos_ref[gidx];
                                let wn = nrm_ref[gidx];
                                let rel = wp - eye_mid;
                                let lx = rel.dot(side_l) / ipd;
                                let ly = rel.dot(fwd) / ipd;
                                let lz = rel.dot(up) / ipd;

                                // 1. Subtle 3D dermal melanin/hemoglobin mottle + micro-freckling
                                let mottle_macro = fbm3(wp * 16.0, 3, seed) - 0.5;
                                let mottle_med = fbm3(wp * 55.0, 3, seed ^ 0x1337) - 0.5;
                                let mottle_fine = fbm3(wp * 145.0, 2, seed ^ 0xBEEF) - 0.5;
                                col = Vec3::new(
                                    (col.x * (1.0 + 0.08 * mottle_macro + 0.05 * mottle_med + 0.03 * mottle_fine)).clamp(0.02, 0.98),
                                    (col.y * (1.0 + 0.11 * mottle_macro - 0.04 * mottle_med + 0.03 * mottle_fine)).clamp(0.02, 0.98),
                                    (col.z * (1.0 + 0.10 * mottle_macro - 0.06 * mottle_med + 0.02 * mottle_fine)).clamp(0.02, 0.98),
                                );

                                // 2. Anatomical facial zones (all scaled by IPD)
                                let front_mask = smoothstep(-0.35, 0.15, ly);

                                // Cheekbone / malar blush
                                let cheek_d = (((lx.abs() - 0.62) / 0.34).powi(2) + ((lz + 0.36) / 0.28).powi(2)).sqrt();
                                let cheek_blush = (1.0 - smoothstep(0.2, 1.0, cheek_d)) * front_mask;

                                // Nose tip & bridge warmth + T-zone oiliness
                                let nose_tip_d = ((lx / 0.24).powi(2) + ((lz + 0.44) / 0.18).powi(2)).sqrt();
                                let nose_tip = (1.0 - smoothstep(0.15, 1.0, nose_tip_d)) * smoothstep(0.28, 0.62, ly);
                                let nose_bridge_d = ((lx / 0.14).powi(2) + ((lz + 0.16) / 0.30).powi(2)).sqrt();
                                let nose_bridge = (1.0 - smoothstep(0.2, 1.0, nose_bridge_d)) * smoothstep(0.15, 0.45, ly);

                                // Ear capillary warmth
                                let ear_mask = smoothstep(1.08, 1.25, lx.abs())
                                    * (1.0 - smoothstep(0.35, 0.62, (lz + 0.18).abs()))
                                    * (1.0 - smoothstep(0.45, 0.95, (ly + 0.95).abs()));

                                // Lips (upper + lower vermilion contour with Cupid's bow modulation!)
                                let bow = 0.035 * (1.0 - (lx / 0.12).powi(2)).max(0.0) * smoothstep(-1.02, -0.92, lz);
                                let lip_x = lx / 0.39;
                                let lip_z = (lz + 1.00 - bow) / (0.145 * (1.0 - 0.52 * (lip_x * lip_x).min(1.0)));
                                let lip_d = (lip_x * lip_x + lip_z * lip_z).sqrt();
                                let lip_mask = (1.0 - smoothstep(0.62, 1.04, lip_d)) * smoothstep(0.05, 0.35, ly);
                                // Lip parting crease darker line
                                let lip_crease = (1.0 - smoothstep(0.0, 0.042, (lz + 1.01).abs()))
                                    * (1.0 - smoothstep(0.26, 0.40, lx.abs()))
                                    * smoothstep(0.05, 0.30, ly);

                                // Eye sockets / eyelid crease / tear trough
                                let d_le = ((lx - 0.50).powi(2) + (lz * 1.35).powi(2)).sqrt();
                                let d_re = ((lx + 0.50).powi(2) + (lz * 1.35).powi(2)).sqrt();
                                let d_eye = d_le.min(d_re);
                                let orbit_shadow = (1.0 - smoothstep(0.14, 0.35, d_eye)) * smoothstep(-0.12, 0.18, ly);
                                // Tight eyelid rim mask (zero out geometric displacement near eyelids so cornea never clips!)
                                let eyelid_safe_mask = smoothstep(0.19, 0.34, d_eye);

                                // Subtle brow-ridge warmth / under-brow depth
                                let brow_d = (((lx.abs() - 0.50) / 0.36).powi(2) + ((lz - 0.26) / 0.11).powi(2)).sqrt();
                                let brow_shade = (1.0 - smoothstep(0.25, 1.0, brow_d)) * front_mask;

                                // Nostril cavities (downward-facing normal under nose base)
                                let nostril_mask = (1.0 - smoothstep(0.08, 0.22, lx.abs()))
                                    * (1.0 - smoothstep(0.0, 0.13, (lz + 0.55).abs()))
                                    * smoothstep(0.15, 0.48, ly)
                                    * smoothstep(-0.15, -0.68, wn.dot(up));

                                // Forehead T-zone sheen
                                let forehead_t = (1.0 - smoothstep(0.15, 0.72, ((lx / 0.58).powi(2) + ((lz - 0.58) / 0.34).powi(2)).sqrt()))
                                    * front_mask;

                                // Subtle nasolabial fold & lower-lip/chin cleft warmth + depth
                                let naso_line = (lx.abs() - (0.24 + 0.24 * (-(lz + 0.42)).clamp(0.0, 0.72))).abs();
                                let naso_mask = (1.0 - smoothstep(0.02, 0.14, naso_line))
                                    * smoothstep(-1.05, -0.82, lz)
                                    * (1.0 - smoothstep(-0.48, -0.34, lz))
                                    * front_mask;
                                let chin_warmth = (1.0 - smoothstep(0.10, 0.42, ((lx / 0.34).powi(2) + ((lz + 1.38) / 0.22).powi(2)).sqrt()))
                                    * front_mask;

                                // Apply anatomical color blends (balanced capillary warmth; avoid painted nose blob)
                                col = col.lerp(
                                    blush_v,
                                    (0.28 * cheek_blush + 0.18 * nose_tip + 0.10 * nose_bridge + 0.22 * ear_mask + 0.12 * chin_warmth)
                                        .clamp(0.0, 0.44),
                                );
                                col = col.lerp(cool_orbit_v, (0.30 * orbit_shadow + 0.10 * naso_mask).clamp(0.0, 0.38));
                                col = col.lerp(brow_tint_v, (0.18 * brow_shade).clamp(0.0, 0.22));
                                col = col.lerp(lip_v, (0.82 * lip_mask).clamp(0.0, 0.86));
                                col = col * (1.0 - 0.44 * lip_crease - 0.56 * nostril_mask - 0.06 * naso_mask);

                                // 3. Multi-zone sub-mm skin pores, fine under-eye/forehead lines, and crisp vertical lip pleats
                                let raw_pore = sample_pore_ref(u, v);
                                // Natural sub-millimeter skin pores (stronger on nose/malar cheeks, velvety on forehead/jaw)
                                let pore_zone_amp = (0.42 + 0.48 * nose_tip + 0.32 * cheek_blush + 0.18 * forehead_t + 0.14 * chin_warmth)
                                    * (1.0 - 0.78 * lip_mask)
                                    * (0.25 + 0.75 * eyelid_safe_mask);
                                let lip_pleat_a = ((lx * 155.0 + mottle_med * 4.0).sin() * 0.5 + 0.5).powf(2.2);
                                let lip_pleat_b = ((lx * 290.0 - mottle_fine * 5.0).sin() * 0.5 + 0.5).powf(1.8);
                                let lip_lines = (0.055 * lip_pleat_a + 0.025 * lip_pleat_b) * lip_mask;
                                let forehead_lines = ((lz * 58.0 + mottle_macro * 2.2).sin() * 0.5 + 0.5) * 0.032 * forehead_t;
                                pore_h = (0.5 + (raw_pore - 0.5) * pore_zone_amp - lip_lines - forehead_lines).clamp(0.0, 1.0);
                                // Geometric displacement height zeroes out smoothly near eyelids and lips
                                let disp_mask = eyelid_safe_mask * (1.0 - lip_mask) * smoothstep(-1.7, -1.2, lz);
                                disp_h = 0.5 + (pore_h - 0.5) * disp_mask;

                                // Subtle pore-cavity micro-occlusion (skip lips so vermilion stays plump) & organic freckles
                                let pore_ao = 1.0 - (0.52 - pore_h).clamp(0.0, 0.35) * 0.10 * (1.0 - lip_mask);
                                let freckle_n = fbm3(wp * 240.0, 2, seed ^ 0xF1E4);
                                let freckle = smoothstep(0.74, 0.86, freckle_n) * (cheek_blush + nose_bridge) * 0.12;
                                col = col * (pore_ao * (1.0 - freckle));

                                // 4. Zone-calibrated epidermal roughness (velvety matte cheeks/jaw 0.52, satin forehead 0.42,
                                //    pore-broken T-zone/nose 0.34..0.44 avoiding waxy blobs, moist satin lips 0.26..0.32)
                                let t_oil = (0.88 * nose_tip + 0.65 * nose_bridge + 0.46 * forehead_t + 0.24 * cheek_blush + 0.32 * chin_warmth).clamp(0.0, 1.0);
                                let pore_rough_breakup = ((0.52 - raw_pore) * 0.32 + mottle_fine * 0.08) * (1.0 - lip_mask);
                                rough = (0.53 - 0.15 * t_oil - 0.24 * lip_mask + pore_rough_breakup).clamp(0.24, 0.66);
                            }

                            let lo = lidx * 4;
                            alb_c[lo] = (linear_to_srgb(col.x.clamp(0.0, 1.0)) * 255.0).round() as u8;
                            alb_c[lo + 1] = (linear_to_srgb(col.y.clamp(0.0, 1.0)) * 255.0).round() as u8;
                            alb_c[lo + 2] = (linear_to_srgb(col.z.clamp(0.0, 1.0)) * 255.0).round() as u8;
                            alb_c[lo + 3] = 255;

                            mr_c[lo] = 255;
                            mr_c[lo + 1] = (rough * 255.0).round().clamp(0.0, 255.0) as u8;
                            mr_c[lo + 2] = 0;
                            mr_c[lo + 3] = 255;

                            h_c[lidx] = pore_h;
                            dh_c[lidx] = disp_h;
                        }
                    }
                });
            }
        });
    }

    // 4-pixel UV island margin dilation (parallel double-buffered, bit-exact with serial dilation)
    let mut next_cov = vec![0u8; total];
    let mut next_alb = vec![0u8; total * 4];
    let mut next_mr = vec![0u8; total * 4];
    let mut next_h = vec![0.0f32; total];
    let mut next_dh = vec![0.0f32; total];
    for _pass in 0..4 {
        let prev_cov = &cov;
        let prev_alb = &albedo_px;
        let prev_mr = &mr_px;
        let prev_h = &height_scalar;
        let prev_dh = &disp_height_scalar;
        std::thread::scope(|scope| {
            let c_chunks = next_cov.chunks_mut(rows_per * nu);
            let a_chunks = next_alb.chunks_mut(rows_per * nu * 4);
            let m_chunks = next_mr.chunks_mut(rows_per * nu * 4);
            let h_chunks = next_h.chunks_mut(rows_per * nu);
            let dh_chunks = next_dh.chunks_mut(rows_per * nu);
            for (ci, ((((nc, na), nm), nh), ndh)) in
                c_chunks.zip(a_chunks).zip(m_chunks).zip(h_chunks).zip(dh_chunks).enumerate()
            {
                let y_start = ci * rows_per;
                scope.spawn(move || {
                    let local_rows = nc.len() / nu;
                    for dy in 0..local_rows {
                        let py = (y_start + dy) as i32;
                        let lrow = dy * nu;
                        let grow = (y_start + dy) * nu;
                        for px in 0..n as i32 {
                            let lidx = lrow + px as usize;
                            let gidx = grow + px as usize;
                            let lo = lidx * 4;
                            let go = gidx * 4;
                            if prev_cov[gidx] != 0 {
                                nc[lidx] = prev_cov[gidx];
                                na[lo..lo + 4].copy_from_slice(&prev_alb[go..go + 4]);
                                nm[lo..lo + 4].copy_from_slice(&prev_mr[go..go + 4]);
                                nh[lidx] = prev_h[gidx];
                                ndh[lidx] = prev_dh[gidx];
                                continue;
                            }
                            let mut cnt = 0u32;
                            let mut ar = 0u32;
                            let mut ag = 0u32;
                            let mut ab = 0u32;
                            let mut mr_g = 0u32;
                            let mut hs = 0.0f32;
                            let mut dhs = 0.0f32;
                            for (dx, ddy) in [(-1i32, 0), (1, 0), (0, -1), (0, 1)] {
                                let nx = px + dx;
                                let ny = py + ddy;
                                if nx >= 0 && nx < n as i32 && ny >= 0 && ny < n as i32 {
                                    let ni = (ny as u32 * n + nx as u32) as usize;
                                    if prev_cov[ni] != 0 {
                                        let no = ni * 4;
                                        ar += prev_alb[no] as u32;
                                        ag += prev_alb[no + 1] as u32;
                                        ab += prev_alb[no + 2] as u32;
                                        mr_g += prev_mr[no + 1] as u32;
                                        hs += prev_h[ni];
                                        dhs += prev_dh[ni];
                                        cnt += 1;
                                    }
                                }
                            }
                            if cnt > 0 {
                                na[lo] = (ar / cnt) as u8;
                                na[lo + 1] = (ag / cnt) as u8;
                                na[lo + 2] = (ab / cnt) as u8;
                                na[lo + 3] = 255;
                                nm[lo] = 255;
                                nm[lo + 1] = (mr_g / cnt) as u8;
                                nm[lo + 2] = 0;
                                nm[lo + 3] = 255;
                                nh[lidx] = hs / cnt as f32;
                                ndh[lidx] = dhs / cnt as f32;
                                nc[lidx] = 1;
                            } else {
                                nc[lidx] = 0;
                                na[lo..lo + 4].copy_from_slice(&prev_alb[go..go + 4]);
                                nm[lo..lo + 4].copy_from_slice(&prev_mr[go..go + 4]);
                                nh[lidx] = prev_h[gidx];
                                ndh[lidx] = prev_dh[gidx];
                            }
                        }
                    }
                });
            }
        });
        std::mem::swap(&mut cov, &mut next_cov);
        std::mem::swap(&mut albedo_px, &mut next_alb);
        std::mem::swap(&mut mr_px, &mut next_mr);
        std::mem::swap(&mut height_scalar, &mut next_h);
        std::mem::swap(&mut disp_height_scalar, &mut next_dh);
    }

    // Derive crisp tangent-space OpenGL normal map & float32 displacement map in parallel
    let mut nrm_px = vec![0u8; total * 4];
    let mut h_f32 = vec![0.0f32; total * 4];
    let slope = 1.60 * (nf / 1024.0).clamp(0.85, 2.0);
    {
        let h_ref = &height_scalar;
        let dh_ref = &disp_height_scalar;
        std::thread::scope(|scope| {
            let n_chunks = nrm_px.chunks_mut(rows_per * nu * 4);
            let f_chunks = h_f32.chunks_mut(rows_per * nu * 4);
            for (ci, (nc, fc)) in n_chunks.zip(f_chunks).enumerate() {
                let y_start = ci * rows_per;
                scope.spawn(move || {
                    let local_rows = nc.len() / (nu * 4);
                    for dy in 0..local_rows {
                        let py = (y_start + dy) as u32;
                        let ym = py.saturating_sub(1);
                        let yp = (py + 1).min(n - 1);
                        let lrow = dy * nu;
                        for px in 0..n {
                            let xm = px.saturating_sub(1);
                            let xp = (px + 1).min(n - 1);
                            let gidx = (py * n + px) as usize;
                            let dx = (h_ref[(py * n + xp) as usize] - h_ref[(py * n + xm) as usize]) * slope;
                            let dy_v = (h_ref[(yp * n + px) as usize] - h_ref[(ym * n + px) as usize]) * slope;
                            let nrm = Vec3::new(-dx, -dy_v, 1.0).normalize();
                            let lo = (lrow + px as usize) * 4;
                            nc[lo] = ((nrm.x * 0.5 + 0.5) * 255.0).round().clamp(0.0, 255.0) as u8;
                            nc[lo + 1] = ((nrm.y * 0.5 + 0.5) * 255.0).round().clamp(0.0, 255.0) as u8;
                            nc[lo + 2] = ((nrm.z * 0.5 + 0.5) * 255.0).round().clamp(0.0, 255.0) as u8;
                            nc[lo + 3] = 255;

                            let dh = dh_ref[gidx];
                            fc[lo] = dh;
                            fc[lo + 1] = dh;
                            fc[lo + 2] = dh;
                            fc[lo + 3] = 1.0;
                        }
                    }
                });
            }
        });
    }

    Ok(FacialSkinMaps {
        albedo: Texture2D::from_rgba8("facial_skin_albedo", n, n, albedo_px, true),
        metallic_roughness: Texture2D::from_rgba8("facial_skin_mr", n, n, mr_px, false),
        normal: Texture2D::from_rgba8("facial_skin_pore_normal", n, n, nrm_px, false),
        height_f32: Texture2D::from_rgba32f("facial_skin_pore_height", n, n, h_f32),
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn skin_pore_maps_preserve_float32_precision_and_unit_normals() {
        let (h, nrm, mr) = generate_skin_pore_maps(128, 1.0, 0.3, 42);
        assert_eq!(h.width, 128);
        assert!(!h.rgba32f.is_empty());
        let mut hmin = 1e9f32;
        let mut hmax = -1e9f32;
        for px in h.rgba32f.chunks_exact(4) {
            hmin = hmin.min(px[0]);
            hmax = hmax.max(px[0]);
        }
        assert!(hmax - hmin > 0.25, "skin pore height range too flat: {hmin}..{hmax}");
        assert_eq!(nrm.rgba8.len(), 128 * 128 * 4);
        assert_eq!(mr.rgba8.len(), 128 * 128 * 4);
        let (iris, iris_nrm) = generate_iris_maps(128, [0.16, 0.36, 0.44], [0.62, 0.38, 0.12], 7);
        let sclera = generate_sclera_texture(128, 0.4, 7);
        assert_eq!(iris.rgba8.len(), 128 * 128 * 4);
        assert_eq!(iris_nrm.rgba8.len(), 128 * 128 * 4);
        assert!(!iris_nrm.is_srgb);
        // Verify iris stroma normal map encodes real 3D fiber relief (non-flat XY, positive Z)
        let mut max_xy = 0.0f32;
        for px in iris_nrm.rgba8.chunks_exact(4) {
            let nx = px[0] as f32 / 255.0 * 2.0 - 1.0;
            let ny = px[1] as f32 / 255.0 * 2.0 - 1.0;
            let nz = px[2] as f32 / 255.0 * 2.0 - 1.0;
            assert!(nz > 0.15, "iris normal Z must point outward: {nz}");
            max_xy = max_xy.max(nx.abs().max(ny.abs()));
        }
        assert!(max_xy > 0.12, "iris normal map must capture radial stroma relief: max_xy={max_xy}");
        assert_eq!(sclera.rgba8.len(), 128 * 128 * 4);

        let (car, men) = crate::build_eye_adnexa_meshes(0.012, -1.0, 0, 1);
        assert!(!car.indices.is_empty() && car.normals.len() == car.positions.len());
        assert!(!men.indices.is_empty() && men.normals.len() == men.positions.len());
        // Caruncle must sit medially (-X for left eye) and forward (-Y)
        assert!(car.bounds.center().x < -0.006 && car.bounds.center().y < -0.004);
    }

    #[test]
    fn displace_crack_free_capped_max_tris_has_zero_t_junctions() {
        // Build a closed unit cube (12 tris) and force a tight `max_tris = 24` cap mid-refinement:
        // every geometric edge MUST be shared by exactly 2 triangles (0 open T-junction edges!).
        let mut m = Mesh { name: "cube".into(), ..Default::default() };
        let corners = [
            Vec3::new(-1.0, -1.0, -1.0), Vec3::new(1.0, -1.0, -1.0),
            Vec3::new(1.0,  1.0, -1.0), Vec3::new(-1.0,  1.0, -1.0),
            Vec3::new(-1.0, -1.0,  1.0), Vec3::new(1.0, -1.0,  1.0),
            Vec3::new(1.0,  1.0,  1.0), Vec3::new(-1.0,  1.0,  1.0),
        ];
        m.positions.extend_from_slice(&corners);
        m.indices = vec![
            [0, 2, 1], [0, 3, 2], [4, 5, 6], [4, 6, 7],
            [0, 1, 5], [0, 5, 4], [2, 3, 7], [2, 7, 6],
            [0, 4, 7], [0, 7, 3], [1, 2, 6], [1, 6, 5],
        ];
        m.tri_materials = vec![0; m.indices.len()];
        m.ensure_normals();
        m.ensure_uvs();
        let spec = crate::DisplaceSpec {
            max_edge_m: 0.25,
            max_tris: 24,
            world_from_local: Mat4::IDENTITY,
            detail: crate::SurfaceDetail::default(),
            height_tex: None,
            tex_amplitude_m: 0.0,
            mapping: crate::TextureMapping::Uv,
            uv_transform: crate::UvTransform::default(),
            midlevel: 0.5,
            smooth_subdiv: true,
            vector_space: false,
        };
        m.displace_crack_free(&spec);
        assert!(m.indices.len() > 12, "cube should refine under max_tris cap");
        let quant = |p: Vec3| -> [i64; 3] {
            [(p.x as f64 * 1e6).round() as i64, (p.y as f64 * 1e6).round() as i64, (p.z as f64 * 1e6).round() as i64]
        };
        let mut edge_counts: std::collections::HashMap<([i64; 3], [i64; 3]), u32> = std::collections::HashMap::new();
        for &[a, b, c] in &m.indices {
            for (u, v) in [(a, b), (b, c), (c, a)] {
                let ku = quant(m.positions[u as usize]);
                let kv = quant(m.positions[v as usize]);
                let key = if ku <= kv { (ku, kv) } else { (kv, ku) };
                *edge_counts.entry(key).or_insert(0) += 1;
            }
        }
        let open_edges = edge_counts.values().filter(|&&c| c != 2).count();
        assert_eq!(open_edges, 0, "capped displace_crack_free must produce 0 T-junction open edges");
    }
}
