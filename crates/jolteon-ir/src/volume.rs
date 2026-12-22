//! 3D Heterogeneous Voxel Participating Media (`VoxelVolume`) for smoke, clouds, steam, and blackbody fire.
//!
//! Zero external dependencies: includes trilinear field sampling, `4×4×4` macro-cell majorant
//! acceleration (with 1-voxel trilinear halo + emission sampling floor), exact Kirchhoff/Planck
//! thermal blackbody radiation, compact `.jvol` binary serialization, and procedural smoke/fire plumes.

use crate::math::{Vec3, PI};

const JVOL_MAGIC: &[u8; 4] = b"JVOL";
const JVOL_VERSION: u32 = 1;

/// Macro-cell side length in voxels for 3D DDA empty-space skipping and tight local majorants.
pub const VOXEL_MACRO_SIZE: u32 = 4;

/// 3D heterogeneous voxel volume in right-handed Z-up meters (density, temperature, flame).
#[derive(Clone, Debug)]
pub struct VoxelVolume {
    /// Grid resolution `[nx, ny, nz]`.
    pub dims: [u32; 3],
    /// World-space AABB minimum in Z-up meters.
    pub bounds_min: Vec3,
    /// World-space AABB maximum in Z-up meters.
    pub bounds_max: Vec3,
    /// Extinction multiplier `sigma_t` in `m^-1` per unit voxel density.
    pub density_scale: f32,
    /// Linear RGB single-scattering albedo (`sigma_s = albedo * sigma_t`).
    pub albedo: Vec3,
    /// Henyey-Greenstein phase anisotropy `g` in `-0.95..=0.95`.
    pub anisotropy: f32,
    /// Kirchhoff thermal blackbody + flame emission multiplier (`0.0` = pure smoke).
    pub emission_scale: f32,
    /// Kelvin per unit voxel `temperature` value (default `1.0` for excess Kelvin above `ambient_k`).
    pub temperature_scale: f32,
    /// Ambient baseline temperature in Kelvin (default `293.15 K`).
    pub ambient_k: f32,
    /// Dense `x + nx * (y + ny * z)` smoke/soot density field (`>= 0`).
    pub density: Vec<f32>,
    /// Optional dense excess temperature field (`>= 0`; empty = zero).
    pub temperature: Vec<f32>,
    /// Optional dense combustion reaction-front flame field (`>= 0`; empty = zero).
    pub flame: Vec<f32>,
    /// Coarse `4×4×4` macro-cell dimensions `[mx, my, mz]`.
    pub macro_dims: [u32; 3],
    /// Local strict extinction/emission majorant per macro-cell (`mx * my * mz`).
    pub macro_majorants: Vec<f32>,
    /// Global maximum majorant across the grid.
    pub global_majorant: f32,
}

impl VoxelVolume {
    /// Create a new `VoxelVolume` and compute its `4×4×4` macro-cell majorant acceleration grid.
    #[allow(clippy::too_many_arguments)]
    pub fn new(
        dims: [u32; 3],
        bounds_min: Vec3,
        bounds_max: Vec3,
        density_scale: f32,
        albedo: Vec3,
        anisotropy: f32,
        emission_scale: f32,
        temperature_scale: f32,
        ambient_k: f32,
        density: Vec<f32>,
        temperature: Vec<f32>,
        flame: Vec<f32>,
    ) -> Result<Self, String> {
        let count = (dims[0] as usize)
            .checked_mul(dims[1] as usize)
            .and_then(|v| v.checked_mul(dims[2] as usize))
            .ok_or_else(|| "VoxelVolume dimensions overflow".to_string())?;
        if count == 0 {
            return Err("VoxelVolume dimensions must all be >= 1".to_string());
        }
        if density.len() != count {
            return Err(format!(
                "VoxelVolume density len {} != dims product {}",
                density.len(),
                count
            ));
        }
        if !temperature.is_empty() && temperature.len() != count {
            return Err(format!(
                "VoxelVolume temperature len {} != dims product {}",
                temperature.len(),
                count
            ));
        }
        if !flame.is_empty() && flame.len() != count {
            return Err(format!(
                "VoxelVolume flame len {} != dims product {}",
                flame.len(),
                count
            ));
        }
        let mut vol = Self {
            dims,
            bounds_min,
            bounds_max,
            density_scale: density_scale.max(0.0),
            albedo: albedo.clamp(0.0, 1.0),
            anisotropy: anisotropy.clamp(-0.95, 0.95),
            emission_scale: emission_scale.max(0.0),
            temperature_scale: temperature_scale.max(0.0),
            ambient_k: ambient_k.max(1.0),
            density,
            temperature,
            flame,
            macro_dims: [1, 1, 1],
            macro_majorants: Vec::new(),
            global_majorant: 0.0,
        };
        vol.rebuild_majorants();
        Ok(vol)
    }

    #[inline]
    pub fn is_active(&self) -> bool {
        self.global_majorant > 1e-6
            && self.bounds_max.x > self.bounds_min.x
            && self.bounds_max.y > self.bounds_min.y
            && self.bounds_max.z > self.bounds_min.z
    }

    #[inline]
    pub fn voxel_index(&self, x: u32, y: u32, z: u32) -> usize {
        (x as usize) + (self.dims[0] as usize) * ((y as usize) + (self.dims[1] as usize) * (z as usize))
    }

    /// Recompute `4×4×4` macro-cell majorants with a `±1` voxel trilinear interpolation halo
    /// and a minimum sampling rate in hot/emissive cells so pure non-extincting flames never skip.
    pub fn rebuild_majorants(&mut self) {
        let [nx, ny, nz] = self.dims;
        let mx = nx.div_ceil(VOXEL_MACRO_SIZE).max(1);
        let my = ny.div_ceil(VOXEL_MACRO_SIZE).max(1);
        let mz = nz.div_ceil(VOXEL_MACRO_SIZE).max(1);
        self.macro_dims = [mx, my, mz];
        let ext = (self.bounds_max - self.bounds_min).max(Vec3::splat(1e-5));
        let vox_min = (ext.x / nx as f32)
            .min(ext.y / ny as f32)
            .min(ext.z / nz as f32)
            .max(1e-4);
        // Ensures at least ~2 Poisson samples across an emissive 4-voxel macro-cell even when soot=0.
        let emit_maj_floor = (0.6 / vox_min).clamp(1.0, 32.0);
        let has_emit = self.emission_scale > 1e-6;
        let has_temp = !self.temperature.is_empty();
        let has_flame = !self.flame.is_empty();

        let mut majs = vec![0.0f32; (mx * my * mz) as usize];
        let mut gmax = 0.0f32;
        for cz in 0..mz {
            let z0 = (cz * VOXEL_MACRO_SIZE).saturating_sub(1);
            let z1 = ((cz + 1) * VOXEL_MACRO_SIZE + 1).min(nz);
            for cy in 0..my {
                let y0 = (cy * VOXEL_MACRO_SIZE).saturating_sub(1);
                let y1 = ((cy + 1) * VOXEL_MACRO_SIZE + 1).min(ny);
                for cx in 0..mx {
                    let x0 = (cx * VOXEL_MACRO_SIZE).saturating_sub(1);
                    let x1 = ((cx + 1) * VOXEL_MACRO_SIZE + 1).min(nx);
                    let mut max_d = 0.0f32;
                    let mut cell_emits = false;
                    for z in z0..z1 {
                        for y in y0..y1 {
                            let row = (y as usize + ny as usize * z as usize) * nx as usize;
                            for x in x0..x1 {
                                let idx = row + x as usize;
                                let d = self.density[idx];
                                if d > max_d {
                                    max_d = d;
                                }
                                if has_emit && !cell_emits {
                                    let t_ok = has_temp
                                        && (self.ambient_k + self.temperature[idx] * self.temperature_scale > 780.0);
                                    let f_ok = has_flame && self.flame[idx] > 1e-4;
                                    if t_ok || f_ok {
                                        cell_emits = true;
                                    }
                                }
                            }
                        }
                    }
                    let mut maj = max_d * self.density_scale;
                    if cell_emits && maj < emit_maj_floor {
                        maj = emit_maj_floor;
                    }
                    // Tiny headroom protects against f32 trilinear rounding exceeding the majorant.
                    if maj > 0.0 {
                        maj *= 1.001;
                    }
                    let mi = (cx + mx * (cy + my * cz)) as usize;
                    majs[mi] = maj;
                    if maj > gmax {
                        gmax = maj;
                    }
                }
            }
        }
        self.macro_majorants = majs;
        self.global_majorant = gmax;
    }

    /// Slab ray-AABB intersection clipped to `[t_min, t_max]`.
    #[inline]
    pub fn intersect_aabb(&self, o: Vec3, d: Vec3, t_min: f32, t_max: f32) -> Option<(f32, f32)> {
        let mut t0 = t_min;
        let mut t1 = t_max;
        let oa = o.to_array();
        let da = d.to_array();
        let mn = self.bounds_min.to_array();
        let mx = self.bounds_max.to_array();
        for axis in 0..3 {
            let dir = da[axis];
            if dir.abs() < 1e-12 {
                if oa[axis] < mn[axis] || oa[axis] > mx[axis] {
                    return None;
                }
            } else {
                let inv = 1.0 / dir;
                let mut a = (mn[axis] - oa[axis]) * inv;
                let mut b = (mx[axis] - oa[axis]) * inv;
                if a > b {
                    std::mem::swap(&mut a, &mut b);
                }
                t0 = t0.max(a);
                t1 = t1.min(b);
                if t0 >= t1 {
                    return None;
                }
            }
        }
        Some((t0, t1))
    }

    /// Trilinear lookup of `(density, temperature_raw, flame)` at world point `p`.
    #[inline]
    pub fn sample_trilinear(&self, p: Vec3) -> (f32, f32, f32) {
        let ext = self.bounds_max - self.bounds_min;
        let u = (p.x - self.bounds_min.x) / ext.x;
        let v = (p.y - self.bounds_min.y) / ext.y;
        let w = (p.z - self.bounds_min.z) / ext.z;
        if !(0.0..=1.0).contains(&u) || !(0.0..=1.0).contains(&v) || !(0.0..=1.0).contains(&w) {
            return (0.0, 0.0, 0.0);
        }
        let [nx, ny, nz] = self.dims;
        let fx = (u * nx as f32 - 0.5).clamp(0.0, (nx - 1) as f32);
        let fy = (v * ny as f32 - 0.5).clamp(0.0, (ny - 1) as f32);
        let fz = (w * nz as f32 - 0.5).clamp(0.0, (nz - 1) as f32);
        let x0 = fx as u32;
        let y0 = fy as u32;
        let z0 = fz as u32;
        let x1 = (x0 + 1).min(nx - 1);
        let y1 = (y0 + 1).min(ny - 1);
        let z1 = (z0 + 1).min(nz - 1);
        let tx = fx - x0 as f32;
        let ty = fy - y0 as f32;
        let tz = fz - z0 as f32;

        let i000 = self.voxel_index(x0, y0, z0);
        let i100 = self.voxel_index(x1, y0, z0);
        let i010 = self.voxel_index(x0, y1, z0);
        let i110 = self.voxel_index(x1, y1, z0);
        let i001 = self.voxel_index(x0, y0, z1);
        let i101 = self.voxel_index(x1, y0, z1);
        let i011 = self.voxel_index(x0, y1, z1);
        let i111 = self.voxel_index(x1, y1, z1);

        let lerp3 = |arr: &[f32]| -> f32 {
            let c00 = arr[i000] + (arr[i100] - arr[i000]) * tx;
            let c10 = arr[i010] + (arr[i110] - arr[i010]) * tx;
            let c01 = arr[i001] + (arr[i101] - arr[i001]) * tx;
            let c11 = arr[i011] + (arr[i111] - arr[i011]) * tx;
            let c0 = c00 + (c10 - c00) * ty;
            let c1 = c01 + (c11 - c01) * ty;
            (c0 + (c1 - c0) * tz).max(0.0)
        };
        let d = lerp3(&self.density);
        let t = if self.temperature.is_empty() { 0.0 } else { lerp3(&self.temperature) };
        let f = if self.flame.is_empty() { 0.0 } else { lerp3(&self.flame) };
        (d, t, f)
    }

    /// Overflow-free Planck blackbody RGB spectral radiance normalized to 1.0 at `580 nm`, `1500 K`.
    /// Evaluated at CIE-aligned primaries `(610 nm, 540 nm, 460 nm)` using `c2 = hc / k_B`.
    #[inline]
    pub fn planck_blackbody_rgb(temp_k: f32) -> Vec3 {
        if temp_k < 800.0 {
            return Vec3::ZERO;
        }
        let t = temp_k.clamp(800.0, 4200.0);
        // Reference exponent x_ref = c2 / (0.580e-6 * 1500.0) = 16.537666
        const X_REF: f32 = 16.537_666;
        // (lambda_ref / lambda)^5 for R=610nm, G=540nm, B=460nm
        const POW5: [f32; 3] = [0.777_262_8, 1.429_257_8, 3.186_905];
        // c2 / lambda in Kelvin
        const C2_LAM: [f32; 3] = [23_586.506, 26_644.016, 31_277.758];
        let mut out = [0.0f32; 3];
        for c in 0..3 {
            let x = C2_LAM[c] / t;
            let denom = (1.0 - (-x).exp()).max(1e-6);
            out[c] = POW5[c] * (X_REF - x).exp() / denom;
        }
        // Smooth physical fade-in between 800 K and 950 K so cool edges have zero hard step.
        let fade = ((t - 800.0) / 150.0).clamp(0.0, 1.0);
        let s = fade * fade * (3.0 - 2.0 * fade);
        Vec3::from_array(out) * s
    }

    /// Evaluate Kirchhoff thermal soot emission + reaction-front combustion glow (`radiance / m`).
    #[inline]
    pub fn eval_emission(&self, density: f32, temp_raw: f32, flame: f32) -> Vec3 {
        if self.emission_scale <= 1e-6 {
            return Vec3::ZERO;
        }
        let sigma_t = density * self.density_scale;
        let sigma_a = sigma_t * (1.0 - self.albedo.luminance().clamp(0.0, 1.0));
        let temp_k = self.ambient_k + temp_raw * self.temperature_scale;
        let mut emit = Self::planck_blackbody_rgb(temp_k) * sigma_a;
        if flame > 1e-4 {
            let flame_t = temp_k.max(1650.0);
            let core = Self::planck_blackbody_rgb(flame_t) * (flame * 0.85);
            // Lean-blue CH* premixed combustion glow where soot is thin.
            let ch_blue = Vec3::new(0.18, 0.42, 1.0) * (flame * 0.35 * (-2.0 * density).exp());
            emit += core + ch_blue;
        }
        emit * self.emission_scale
    }

    /// Serialize to compact little-endian `.jvol` binary format (zero external deps).
    pub fn to_jvol_bytes(&self) -> Vec<u8> {
        let has_temp = !self.temperature.is_empty();
        let has_flame = !self.flame.is_empty();
        let flags = u32::from(has_temp) | (u32::from(has_flame) << 1);
        let n_vox = self.density.len();
        let total = 76
            + n_vox * 4
            + if has_temp { n_vox * 4 } else { 0 }
            + if has_flame { n_vox * 4 } else { 0 };
        let mut out = Vec::with_capacity(total);
        out.extend_from_slice(JVOL_MAGIC);
        out.extend_from_slice(&JVOL_VERSION.to_le_bytes());
        out.extend_from_slice(&flags.to_le_bytes());
        for d in self.dims {
            out.extend_from_slice(&d.to_le_bytes());
        }
        for v in [
            self.bounds_min.x, self.bounds_min.y, self.bounds_min.z,
            self.bounds_max.x, self.bounds_max.y, self.bounds_max.z,
            self.density_scale,
            self.albedo.x, self.albedo.y, self.albedo.z,
            self.anisotropy,
            self.emission_scale,
            self.temperature_scale,
            self.ambient_k,
        ] {
            out.extend_from_slice(&v.to_le_bytes());
        }
        for &v in &self.density {
            out.extend_from_slice(&v.to_le_bytes());
        }
        if has_temp {
            for &v in &self.temperature {
                out.extend_from_slice(&v.to_le_bytes());
            }
        }
        if has_flame {
            for &v in &self.flame {
                out.extend_from_slice(&v.to_le_bytes());
            }
        }
        out
    }

    /// Deserialize from compact `.jvol` binary format.
    pub fn from_jvol_bytes(data: &[u8]) -> Result<Self, String> {
        if data.len() < 80 || &data[0..4] != JVOL_MAGIC {
            return Err("invalid .jvol header magic".to_string());
        }
        let rd_u32 = |off: usize| u32::from_le_bytes(data[off..off + 4].try_into().unwrap());
        let rd_f32 = |off: usize| f32::from_le_bytes(data[off..off + 4].try_into().unwrap());
        let ver = rd_u32(4);
        if ver != JVOL_VERSION {
            return Err(format!("unsupported .jvol version {ver}"));
        }
        let flags = rd_u32(8);
        let dims = [rd_u32(12), rd_u32(16), rd_u32(20)];
        let bounds_min = Vec3::new(rd_f32(24), rd_f32(28), rd_f32(32));
        let bounds_max = Vec3::new(rd_f32(36), rd_f32(40), rd_f32(44));
        let density_scale = rd_f32(48);
        let albedo = Vec3::new(rd_f32(52), rd_f32(56), rd_f32(60));
        let anisotropy = rd_f32(64);
        let emission_scale = rd_f32(68);
        let temperature_scale = rd_f32(72);
        let ambient_k = rd_f32(76);

        let n_vox = (dims[0] as usize)
            .checked_mul(dims[1] as usize)
            .and_then(|v| v.checked_mul(dims[2] as usize))
            .ok_or_else(|| "invalid .jvol dims".to_string())?;
        let has_temp = (flags & 1) != 0;
        let has_flame = (flags & 2) != 0;
        let needed = 80
            + n_vox * 4 * (1 + usize::from(has_temp) + usize::from(has_flame));
        if data.len() < needed {
            return Err(format!("truncated .jvol payload: {} < {}", data.len(), needed));
        }
        let mut cursor = 80usize;
        let mut read_arr = |len: usize| -> Vec<f32> {
            let mut v = Vec::with_capacity(len);
            for _ in 0..len {
                v.push(f32::from_le_bytes(data[cursor..cursor + 4].try_into().unwrap()));
                cursor += 4;
            }
            v
        };
        let density = read_arr(n_vox);
        let temperature = if has_temp { read_arr(n_vox) } else { Vec::new() };
        let flame = if has_flame { read_arr(n_vox) } else { Vec::new() };
        Self::new(
            dims,
            bounds_min,
            bounds_max,
            density_scale,
            albedo,
            anisotropy,
            emission_scale,
            temperature_scale,
            ambient_k,
            density,
            temperature,
            flame,
        )
    }

    /// Generate a turbulent billowing procedural fire + soot smoke plume (zero external dependencies).
    /// `center_base` is the bottom-center ignition point in Z-up meters, `size` is `(sx, sy, sz)`.
    pub fn procedural_fire_plume(
        center_base: Vec3,
        size: Vec3,
        res: u32,
        seed: u32,
        with_fire: bool,
    ) -> Self {
        let nx = res.clamp(16, 128);
        let ny = nx;
        let nz = ((res as f32 * (size.z / size.x.max(1e-3))).round() as u32).clamp(16, 160);
        let bmin = Vec3::new(center_base.x - 0.5 * size.x, center_base.y - 0.5 * size.y, center_base.z);
        let bmax = Vec3::new(center_base.x + 0.5 * size.x, center_base.y + 0.5 * size.y, center_base.z + size.z);
        let n_vox = (nx * ny * nz) as usize;
        let mut density = vec![0.0f32; n_vox];
        let mut temperature = if with_fire { vec![0.0f32; n_vox] } else { Vec::new() };
        let mut flame = if with_fire { vec![0.0f32; n_vox] } else { Vec::new() };

        let hash3 = |ix: i32, iy: i32, iz: i32, s: u32| -> f32 {
            let mut h = (ix as u32).wrapping_mul(374_761_393)
                ^ (iy as u32).wrapping_mul(668_265_263)
                ^ (iz as u32).wrapping_mul(2_147_483_647)
                ^ s.wrapping_mul(1_274_126_177);
            h = (h ^ (h >> 13)).wrapping_mul(1_274_126_177);
            ((h ^ (h >> 16)) & 0x00FF_FFFF) as f32 * (1.0 / 16_777_216.0)
        };
        let vnoise = |p: Vec3, s: u32| -> f32 {
            let fx = p.x.floor();
            let fy = p.y.floor();
            let fz = p.z.floor();
            let ix = fx as i32;
            let iy = fy as i32;
            let iz = fz as i32;
            let mut tx = p.x - fx;
            let mut ty = p.y - fy;
            let mut tz = p.z - fz;
            tx = tx * tx * (3.0 - 2.0 * tx);
            ty = ty * ty * (3.0 - 2.0 * ty);
            tz = tz * tz * (3.0 - 2.0 * tz);
            let c000 = hash3(ix, iy, iz, s);
            let c100 = hash3(ix + 1, iy, iz, s);
            let c010 = hash3(ix, iy + 1, iz, s);
            let c110 = hash3(ix + 1, iy + 1, iz, s);
            let c001 = hash3(ix, iy, iz + 1, s);
            let c101 = hash3(ix + 1, iy, iz + 1, s);
            let c011 = hash3(ix, iy + 1, iz + 1, s);
            let c111 = hash3(ix + 1, iy + 1, iz + 1, s);
            let c00 = c000 + (c100 - c000) * tx;
            let c10 = c010 + (c110 - c010) * tx;
            let c01 = c001 + (c101 - c001) * tx;
            let c11 = c011 + (c111 - c011) * tx;
            let c0 = c00 + (c10 - c00) * ty;
            let c1 = c01 + (c11 - c01) * ty;
            c0 + (c1 - c0) * tz
        };
        let fbm = |mut p: Vec3, s: u32| -> f32 {
            let mut sum = 0.0f32;
            let mut amp = 0.5f32;
            for o in 0..4u32 {
                sum += amp * vnoise(p, s.wrapping_add(o * 97));
                p = p * 2.03 + Vec3::new(3.7, -2.1, 5.3);
                amp *= 0.5;
            }
            sum
        };

        for z in 0..nz {
            let h = (z as f32 + 0.5) / nz as f32; // 0 at base, 1 at top
            let top_fade = ((1.0 - h) / 0.22).clamp(0.0, 1.0);
            let base_fade = (h / 0.08).clamp(0.0, 1.0);
            for y in 0..ny {
                let ny_c = ((y as f32 + 0.5) / ny as f32) * 2.0 - 1.0;
                for x in 0..nx {
                    let nx_c = ((x as f32 + 0.5) / nx as f32) * 2.0 - 1.0;
                    // Buoyant helical vortex drift + domain-warped turbulent billowing
                    let swirl_a = h * PI * 2.4 + seed as f32 * 0.37;
                    let drift = Vec3::new(swirl_a.cos() * 0.14 * h, swirl_a.sin() * 0.14 * h, 0.0);
                    let q = Vec3::new(nx_c, ny_c, h * 2.6) - drift;
                    let warp = Vec3::new(
                        fbm(q * 2.2, seed ^ 0x11) - 0.5,
                        fbm(q * 2.2 + Vec3::new(5.2, 1.3, 2.7), seed ^ 0x22) - 0.5,
                        fbm(q * 2.2 + Vec3::new(-2.8, 4.1, 1.9), seed ^ 0x33) - 0.5,
                    ) * (0.42 + 0.55 * h);
                    let p_w = q + warp;
                    let radial = (p_w.x * p_w.x + p_w.y * p_w.y).sqrt();
                    // Rising plume widens with height (`0.22 -> 0.58`)
                    let radius_at_h = 0.20 + 0.38 * h.powf(0.75);
                    let billow = fbm(p_w * 3.8 + Vec3::new(0.0, 0.0, -h * 1.4), seed ^ 0x44);
                    let shape = (1.0 - radial / radius_at_h) + (billow - 0.46) * 0.85;
                    let idx = (x + nx * (y + ny * z)) as usize;
                    if shape > 0.0 {
                        let d_env = (shape * 2.4).clamp(0.0, 2.5) * top_fade * base_fade;
                        // Soot accumulates above ignition core
                        let soot_ramp = if with_fire { (0.28 + 0.95 * h.powf(0.6)).min(1.2) } else { 1.0 };
                        density[idx] = d_env * soot_ramp;
                        if with_fire {
                            // Intense hot flame core in lower 55% with flickering tongues up to 75%
                            let flame_h = (1.0 - h / (0.48 + 0.28 * billow)).clamp(0.0, 1.0);
                            let core_r = (1.0 - radial / (radius_at_h * 0.72)).clamp(0.0, 1.0);
                            let temp_norm = (flame_h * flame_h * (0.45 + 0.95 * core_r) * (0.65 + 0.7 * billow)).clamp(0.0, 1.0);
                            temperature[idx] = temp_norm * 2450.0;
                            let flm = ((temp_norm - 0.36) * 2.2).clamp(0.0, 1.0) * (1.0 - h * 1.35).clamp(0.0, 1.0);
                            flame[idx] = flm;
                        }
                    }
                }
            }
        }

        let (density_scale, albedo, aniso, emit_scale) = if with_fire {
            (4.8, Vec3::new(0.46, 0.46, 0.48), 0.34, 0.85)
        } else {
            (3.6, Vec3::new(0.82, 0.84, 0.87), 0.42, 0.0)
        };
        Self::new(
            [nx, ny, nz],
            bmin,
            bmax,
            density_scale,
            albedo,
            aniso,
            emit_scale,
            1.0,
            293.15,
            density,
            temperature,
            flame,
        )
        .expect("procedural plume dims valid")
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn jvol_roundtrip_and_blackbody_monotonic() {
        let vol = VoxelVolume::procedural_fire_plume(Vec3::ZERO, Vec3::new(1.0, 1.0, 1.6), 16, 7, true);
        assert!(vol.is_active());
        assert!(vol.global_majorant > 1.0);
        let bytes = vol.to_jvol_bytes();
        let back = VoxelVolume::from_jvol_bytes(&bytes).expect("decode jvol");
        assert_eq!(back.dims, vol.dims);
        assert_eq!(back.density.len(), vol.density.len());
        assert_eq!(back.temperature.len(), vol.temperature.len());
        assert_eq!(back.flame.len(), vol.flame.len());
        assert!((back.global_majorant - vol.global_majorant).abs() < 1e-4);

        let b0 = VoxelVolume::planck_blackbody_rgb(600.0);
        let b1 = VoxelVolume::planck_blackbody_rgb(1300.0);
        let b2 = VoxelVolume::planck_blackbody_rgb(2400.0);
        assert_eq!(b0, Vec3::ZERO);
        assert!(b1.x > b1.y && b1.y > b1.z && b1.x > 0.05);
        assert!(b2.luminance() > b1.luminance() * 10.0);
    }
}
