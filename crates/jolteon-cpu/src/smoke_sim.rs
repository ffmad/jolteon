//! Pure-Rust, zero-dependency 3D Eulerian Navier-Stokes smoke & combustion fire simulator.
//!
//! Runs multi-threaded across CPU cores using:
//! - Boussinesq thermal buoyancy + soot gravity
//! - 3D vorticity confinement + curl-noise turbulence
//! - Red-Black SOR incompressible pressure projection (closed floor, open sides/top)
//! - Extremum-clamped MacCormack (2nd-order) advection to preserve crisp flame wisps & rolling billows
//! - Fuel combustion (`fuel -> heat + soot + CH* reaction-front flame`) outputting a `VoxelVolume`.

use crate::sampler::parallel_for_chunks;
use jolteon_ir::{Vec3, VoxelVolume};

/// Configuration for the pure-Rust 3D smoke & fire simulator.
#[derive(Clone, Copy, Debug)]
pub struct SmokeSimConfig {
    /// Bottom-center emitter anchor in Z-up meters.
    pub center_base: Vec3,
    /// Domain extent `(sx, sy, sz)` in meters.
    pub size: Vec3,
    /// Horizontal voxel resolution `nx = ny = res` (`nz` scaled by aspect `sz / sx`).
    pub res: u32,
    /// Number of simulation steps to advance.
    pub steps: u32,
    /// Time step in seconds per tick (default `0.025`).
    pub dt: f32,
    /// Enable fuel combustion + blackbody fire emission (`false` = smoke only).
    pub with_fire: bool,
    /// Extinction multiplier `sigma_t` per unit density.
    pub density_scale: f32,
    /// Thermal emission multiplier (`0.0` for smoke-only).
    pub emission_scale: f32,
    /// Single-scattering RGB albedo.
    pub albedo: Vec3,
    /// Henyey-Greenstein phase anisotropy `g`.
    pub anisotropy: f32,
    /// Vorticity confinement strength (default `4.5`).
    pub vorticity: f32,
    /// Deterministic RNG/turbulence seed.
    pub seed: u32,
}

impl Default for SmokeSimConfig {
    fn default() -> Self {
        Self {
            center_base: Vec3::ZERO,
            size: Vec3::new(1.28, 1.28, 1.92),
            res: 48,
            steps: 44,
            dt: 0.024,
            with_fire: true,
            density_scale: 3.2,
            emission_scale: 0.9,
            albedo: Vec3::new(0.46, 0.46, 0.48),
            anisotropy: 0.34,
            vorticity: 4.5,
            seed: 1,
        }
    }
}

#[inline(always)]
fn idx3(x: usize, y: usize, z: usize, nx: usize, ny: usize) -> usize {
    x + nx * (y + ny * z)
}

#[inline(always)]
fn sample_grid(src: &[f32], fx: f32, fy: f32, fz: f32, nx: usize, ny: usize, nz: usize) -> f32 {
    let cx = fx.clamp(0.0, (nx - 1) as f32);
    let cy = fy.clamp(0.0, (ny - 1) as f32);
    let cz = fz.clamp(0.0, (nz - 1) as f32);
    let x0 = cx as usize;
    let y0 = cy as usize;
    let z0 = cz as usize;
    let x1 = (x0 + 1).min(nx - 1);
    let y1 = (y0 + 1).min(ny - 1);
    let z1 = (z0 + 1).min(nz - 1);
    let tx = cx - x0 as f32;
    let ty = cy - y0 as f32;
    let tz = cz - z0 as f32;
    let c000 = src[idx3(x0, y0, z0, nx, ny)];
    let c100 = src[idx3(x1, y0, z0, nx, ny)];
    let c010 = src[idx3(x0, y1, z0, nx, ny)];
    let c110 = src[idx3(x1, y1, z0, nx, ny)];
    let c001 = src[idx3(x0, y0, z1, nx, ny)];
    let c101 = src[idx3(x1, y0, z1, nx, ny)];
    let c011 = src[idx3(x0, y1, z1, nx, ny)];
    let c111 = src[idx3(x1, y1, z1, nx, ny)];
    let c00 = c000 + (c100 - c000) * tx;
    let c10 = c010 + (c110 - c010) * tx;
    let c01 = c001 + (c101 - c001) * tx;
    let c11 = c011 + (c111 - c011) * tx;
    let c0 = c00 + (c10 - c00) * ty;
    let c1 = c01 + (c11 - c01) * ty;
    c0 + (c1 - c0) * tz
}

#[inline(always)]
fn sample_grid_minmax(
    src: &[f32],
    fx: f32,
    fy: f32,
    fz: f32,
    nx: usize,
    ny: usize,
    nz: usize,
) -> (f32, f32, f32) {
    let cx = fx.clamp(0.0, (nx - 1) as f32);
    let cy = fy.clamp(0.0, (ny - 1) as f32);
    let cz = fz.clamp(0.0, (nz - 1) as f32);
    let x0 = cx as usize;
    let y0 = cy as usize;
    let z0 = cz as usize;
    let x1 = (x0 + 1).min(nx - 1);
    let y1 = (y0 + 1).min(ny - 1);
    let z1 = (z0 + 1).min(nz - 1);
    let tx = cx - x0 as f32;
    let ty = cy - y0 as f32;
    let tz = cz - z0 as f32;
    let v = [
        src[idx3(x0, y0, z0, nx, ny)],
        src[idx3(x1, y0, z0, nx, ny)],
        src[idx3(x0, y1, z0, nx, ny)],
        src[idx3(x1, y1, z0, nx, ny)],
        src[idx3(x0, y0, z1, nx, ny)],
        src[idx3(x1, y0, z1, nx, ny)],
        src[idx3(x0, y1, z1, nx, ny)],
        src[idx3(x1, y1, z1, nx, ny)],
    ];
    let mut vmin = v[0];
    let mut vmax = v[0];
    for &val in &v[1..] {
        if val < vmin { vmin = val; }
        if val > vmax { vmax = val; }
    }
    let c00 = v[0] + (v[1] - v[0]) * tx;
    let c10 = v[2] + (v[3] - v[2]) * tx;
    let c01 = v[4] + (v[5] - v[4]) * tx;
    let c11 = v[6] + (v[7] - v[6]) * tx;
    let c0 = c00 + (c10 - c00) * ty;
    let c1 = c01 + (c11 - c01) * ty;
    (c0 + (c1 - c0) * tz, vmin, vmax)
}

#[inline(always)]
fn hash_noise3(x: f32, y: f32, z: f32, seed: u32) -> f32 {
    let fx = x.floor();
    let fy = y.floor();
    let fz = z.floor();
    let ix = fx as i32;
    let iy = fy as i32;
    let iz = fz as i32;
    let mut tx = x - fx;
    let mut ty = y - fy;
    let mut tz = z - fz;
    tx = tx * tx * (3.0 - 2.0 * tx);
    ty = ty * ty * (3.0 - 2.0 * ty);
    tz = tz * tz * (3.0 - 2.0 * tz);
    let h = |a: i32, b: i32, c: i32| -> f32 {
        let mut v = (a as u32).wrapping_mul(374_761_393)
            ^ (b as u32).wrapping_mul(668_265_263)
            ^ (c as u32).wrapping_mul(2_147_483_647)
            ^ seed.wrapping_mul(1_274_126_177);
        v = (v ^ (v >> 13)).wrapping_mul(1_274_126_177);
        (((v ^ (v >> 16)) & 0xFFFF) as f32) * (2.0 / 65535.0) - 1.0
    };
    let c000 = h(ix, iy, iz);
    let c100 = h(ix + 1, iy, iz);
    let c010 = h(ix, iy + 1, iz);
    let c110 = h(ix + 1, iy + 1, iz);
    let c001 = h(ix, iy, iz + 1);
    let c101 = h(ix + 1, iy, iz + 1);
    let c011 = h(ix, iy + 1, iz + 1);
    let c111 = h(ix + 1, iy + 1, iz + 1);
    let c00 = c000 + (c100 - c000) * tx;
    let c10 = c010 + (c110 - c010) * tx;
    let c01 = c001 + (c101 - c001) * tx;
    let c11 = c011 + (c111 - c011) * tx;
    let c0 = c00 + (c10 - c00) * ty;
    let c1 = c01 + (c11 - c01) * ty;
    c0 + (c1 - c0) * tz
}

/// MacCormack (2nd-order) advection with Selle et al. (2008) local donor extrema clamping.
#[allow(clippy::too_many_arguments)]
fn advect_maccormack(
    src: &[f32],
    phi_hat: &mut [f32],
    dst: &mut [f32],
    vx: &[f32],
    vy: &[f32],
    vz: &[f32],
    nx: usize,
    ny: usize,
    nz: usize,
    dt_inv_h: f32,
    clamp_nonneg: bool,
) {
    let slice_len = nx * ny;
    // Pass 1: forward semi-Lagrangian prediction phi_hat
    let hat_ptr = phi_hat.as_mut_ptr() as usize;
    parallel_for_chunks(nz, |z| {
        let out_z = unsafe { std::slice::from_raw_parts_mut((hat_ptr as *mut f32).add(z * slice_len), slice_len) };
        for y in 0..ny {
            for x in 0..nx {
                let i = idx3(x, y, z, nx, ny);
                let bx = x as f32 - vx[i] * dt_inv_h;
                let by = y as f32 - vy[i] * dt_inv_h;
                let bz = z as f32 - vz[i] * dt_inv_h;
                out_z[y * nx + x] = sample_grid(src, bx, by, bz, nx, ny, nz);
            }
        }
    });
    // Pass 2: reverse error correction + donor-cell extremum revert
    let dst_ptr = dst.as_mut_ptr() as usize;
    parallel_for_chunks(nz, |z| {
        let out_z = unsafe { std::slice::from_raw_parts_mut((dst_ptr as *mut f32).add(z * slice_len), slice_len) };
        for y in 0..ny {
            for x in 0..nx {
                let i = idx3(x, y, z, nx, ny);
                let bx = x as f32 - vx[i] * dt_inv_h;
                let by = y as f32 - vy[i] * dt_inv_h;
                let bz = z as f32 - vz[i] * dt_inv_h;
                let (semi, vmin, vmax) = sample_grid_minmax(src, bx, by, bz, nx, ny, nz);
                let fx = x as f32 + vx[i] * dt_inv_h;
                let fy = y as f32 + vy[i] * dt_inv_h;
                let fz = z as f32 + vz[i] * dt_inv_h;
                let rev = sample_grid(phi_hat, fx, fy, fz, nx, ny, nz);
                let mut val = phi_hat[i] + 0.5 * (src[i] - rev);
                if val < vmin || val > vmax || !val.is_finite() {
                    val = semi;
                }
                if clamp_nonneg && val < 0.0 {
                    val = 0.0;
                }
                out_z[y * nx + x] = val;
            }
        }
    });
}

/// Run a multi-threaded 3D Eulerian Navier-Stokes + combustion simulation and return a `VoxelVolume`.
pub fn simulate_smoke_or_fire(cfg: SmokeSimConfig) -> VoxelVolume {
    let nx = cfg.res.clamp(16, 128) as usize;
    let ny = nx;
    let nz = ((cfg.res as f32 * (cfg.size.z / cfg.size.x.max(1e-3))).round() as usize).clamp(16, 160);
    let n = nx * ny * nz;
    let slice_len = nx * ny;
    let h = cfg.size.x / nx as f32;
    let inv_h = 1.0 / h.max(1e-4);
    let dt = cfg.dt.clamp(0.002, 0.08);
    let dt_inv_h = dt * inv_h;

    let mut dens = vec![0.0f32; n];
    let mut temp = vec![0.0f32; n];
    let mut fuel = vec![0.0f32; n];
    let mut flame = vec![0.0f32; n];
    let mut vx = vec![0.0f32; n];
    let mut vy = vec![0.0f32; n];
    let mut vz = vec![0.0f32; n];

    let mut tmp_a = vec![0.0f32; n];
    let mut tmp_b = vec![0.0f32; n];
    let mut div = vec![0.0f32; n];
    let mut press = vec![0.0f32; n];
    let mut wx = vec![0.0f32; n];
    let mut wy = vec![0.0f32; n];
    let mut wz = vec![0.0f32; n];
    let mut wmag = vec![0.0f32; n];

    let cx_src = (nx as f32) * 0.5;
    let cy_src = (ny as f32) * 0.5;
    let cz_src = (nz as f32) * 0.08;
    let r_src = (nx as f32) * 0.21;
    let cooling_decay = (-1.65 * dt).exp();
    let diss_decay = (-0.08 * dt).exp();

    for step in 0..cfg.steps {
        let t_sim = step as f32 * dt;
        // 1. Source injection + combustion reaction + thermal cooling
        let emit_z_max = ((cz_src + r_src * 1.4).ceil() as usize).min(nz);
        for z in 0..emit_z_max {
            for y in 0..ny {
                for x in 0..nx {
                    let dx = (x as f32 + 0.5 - cx_src) / r_src;
                    let dy = (y as f32 + 0.5 - cy_src) / r_src;
                    let dz = (z as f32 + 0.5 - cz_src) / (r_src * 0.85);
                    let r2 = dx * dx + dy * dy + dz * dz;
                    if r2 < 1.0 {
                        let w = (1.0 - r2).powi(2);
                        let i = idx3(x, y, z, nx, ny);
                        let n_p = hash_noise3(x as f32 * 0.25 + t_sim * 2.3, y as f32 * 0.25, z as f32 * 0.25 - t_sim * 3.1, cfg.seed ^ 0x51);
                        let jitter = (0.75 + 0.35 * n_p).clamp(0.25, 1.35);
                        if cfg.with_fire {
                            dens[i] = dens[i].max(0.85 * w * jitter);
                            temp[i] = temp[i].max(1980.0 * w * jitter);
                            fuel[i] = fuel[i].max(1.45 * w * jitter);
                        } else {
                            dens[i] = dens[i].max(1.65 * w * jitter);
                            temp[i] = temp[i].max(480.0 * w * jitter);
                        }
                        let swirl = t_sim * 3.4 + cfg.seed as f32;
                        vz[i] = vz[i].max((1.85 + 0.50 * n_p) * w);
                        vx[i] += (swirl.cos() * 0.55 + 0.65 * n_p) * w * dt * 9.0;
                        vy[i] += (swirl.sin() * 0.55 - 0.55 * n_p) * w * dt * 9.0;
                    }
                }
            }
        }

        // Combustion + cooling + buoyancy + curl turbulence
        let dens_ptr = dens.as_mut_ptr() as usize;
        let temp_ptr = temp.as_mut_ptr() as usize;
        let fuel_ptr = fuel.as_mut_ptr() as usize;
        let flame_ptr = flame.as_mut_ptr() as usize;
        let vx_ptr = vx.as_mut_ptr() as usize;
        let vy_ptr = vy.as_mut_ptr() as usize;
        let vz_ptr = vz.as_mut_ptr() as usize;
        parallel_for_chunks(nz, |z| {
            let d_z = unsafe { std::slice::from_raw_parts_mut((dens_ptr as *mut f32).add(z * slice_len), slice_len) };
            let t_z = unsafe { std::slice::from_raw_parts_mut((temp_ptr as *mut f32).add(z * slice_len), slice_len) };
            let f_z = unsafe { std::slice::from_raw_parts_mut((fuel_ptr as *mut f32).add(z * slice_len), slice_len) };
            let fl_z = unsafe { std::slice::from_raw_parts_mut((flame_ptr as *mut f32).add(z * slice_len), slice_len) };
            let vx_z = unsafe { std::slice::from_raw_parts_mut((vx_ptr as *mut f32).add(z * slice_len), slice_len) };
            let vy_z = unsafe { std::slice::from_raw_parts_mut((vy_ptr as *mut f32).add(z * slice_len), slice_len) };
            let vz_z = unsafe { std::slice::from_raw_parts_mut((vz_ptr as *mut f32).add(z * slice_len), slice_len) };
            for y in 0..ny {
                for x in 0..nx {
                    let k = y * nx + x;
                    t_z[k] *= cooling_decay;
                    d_z[k] *= diss_decay;
                    if cfg.with_fire && f_z[k] > 1e-4 && t_z[k] > 300.0 {
                        let burn_s = ((t_z[k] - 300.0) / 300.0).clamp(0.0, 1.0);
                        let burned = (f_z[k]).min(4.0 * burn_s * dt);
                        f_z[k] -= burned;
                        d_z[k] += burned * 0.78;
                        t_z[k] = (t_z[k] + burned * 1250.0).min(2750.0);
                        fl_z[k] = (burned / (dt * 3.5)).clamp(0.0, 1.2);
                    } else {
                        fl_z[k] *= (-6.5 * dt).exp();
                    }
                    // Boussinesq buoyancy (+Z) + soot weight
                    let buoy = 0.0028 * t_z[k] - 0.25 * d_z[k];
                    vz_z[k] += buoy * dt;
                    // Material-gated 3D curl-like swirling turbulence
                    if d_z[k] > 0.015 || t_z[k] > 120.0 {
                        let px = x as f32 * 0.16;
                        let py = y as f32 * 0.16;
                        let pz = z as f32 * 0.16 - t_sim * 1.2;
                        let tx = hash_noise3(px, py, pz, cfg.seed ^ 0x101);
                        let ty = hash_noise3(px + 11.3, py - 4.7, pz, cfg.seed ^ 0x202);
                        let tz = hash_noise3(px - 7.1, py + 9.2, pz, cfg.seed ^ 0x303);
                        let amp = 2.45 * dt * (d_z[k].min(1.0) * 0.75 + 0.25);
                        vx_z[k] += tx * amp;
                        vy_z[k] += ty * amp;
                        vz_z[k] += tz * amp * 0.5;
                    }
                    // Floor no-penetration & open-top soft damping
                    if z == 0 {
                        vz_z[k] = vz_z[k].max(0.0);
                    }
                }
            }
        });

        // 2. Vorticity confinement (restores crisp rolling Kelvin-Helmholtz eddies)
        if cfg.vorticity > 1e-3 {
            let wx_ptr = wx.as_mut_ptr() as usize;
            let wy_ptr = wy.as_mut_ptr() as usize;
            let wz_ptr = wz.as_mut_ptr() as usize;
            let wm_ptr = wmag.as_mut_ptr() as usize;
            let half_inv_h = 0.5 * inv_h;
            parallel_for_chunks(nz, |z| {
                let wx_z = unsafe { std::slice::from_raw_parts_mut((wx_ptr as *mut f32).add(z * slice_len), slice_len) };
                let wy_z = unsafe { std::slice::from_raw_parts_mut((wy_ptr as *mut f32).add(z * slice_len), slice_len) };
                let wz_z = unsafe { std::slice::from_raw_parts_mut((wz_ptr as *mut f32).add(z * slice_len), slice_len) };
                let wm_z = unsafe { std::slice::from_raw_parts_mut((wm_ptr as *mut f32).add(z * slice_len), slice_len) };
                let zm = z.saturating_sub(1);
                let zp = (z + 1).min(nz - 1);
                for y in 0..ny {
                    let ym = y.saturating_sub(1);
                    let yp = (y + 1).min(ny - 1);
                    for x in 0..nx {
                        let xm = x.saturating_sub(1);
                        let xp = (x + 1).min(nx - 1);
                        let k = y * nx + x;
                        let ox = (vz[idx3(x, yp, z, nx, ny)] - vz[idx3(x, ym, z, nx, ny)]
                            - (vy[idx3(x, y, zp, nx, ny)] - vy[idx3(x, y, zm, nx, ny)]))
                            * half_inv_h;
                        let oy = (vx[idx3(x, y, zp, nx, ny)] - vx[idx3(x, y, zm, nx, ny)]
                            - (vz[idx3(xp, y, z, nx, ny)] - vz[idx3(xm, y, z, nx, ny)]))
                            * half_inv_h;
                        let oz = (vy[idx3(xp, y, z, nx, ny)] - vy[idx3(xm, y, z, nx, ny)]
                            - (vx[idx3(x, yp, z, nx, ny)] - vx[idx3(x, ym, z, nx, ny)]))
                            * half_inv_h;
                        wx_z[k] = ox;
                        wy_z[k] = oy;
                        wz_z[k] = oz;
                        wm_z[k] = (ox * ox + oy * oy + oz * oz).sqrt();
                    }
                }
            });
            let eps_h_dt = cfg.vorticity * h * dt;
            let vx_p = vx.as_mut_ptr() as usize;
            let vy_p = vy.as_mut_ptr() as usize;
            let vz_p = vz.as_mut_ptr() as usize;
            parallel_for_chunks(nz, |z| {
                let vx_z = unsafe { std::slice::from_raw_parts_mut((vx_p as *mut f32).add(z * slice_len), slice_len) };
                let vy_z = unsafe { std::slice::from_raw_parts_mut((vy_p as *mut f32).add(z * slice_len), slice_len) };
                let vz_z = unsafe { std::slice::from_raw_parts_mut((vz_p as *mut f32).add(z * slice_len), slice_len) };
                let zm = z.saturating_sub(1);
                let zp = (z + 1).min(nz - 1);
                for y in 0..ny {
                    let ym = y.saturating_sub(1);
                    let yp = (y + 1).min(ny - 1);
                    for x in 0..nx {
                        let xm = x.saturating_sub(1);
                        let xp = (x + 1).min(nx - 1);
                        let i = idx3(x, y, z, nx, ny);
                        let gx = wmag[idx3(xp, y, z, nx, ny)] - wmag[idx3(xm, y, z, nx, ny)];
                        let gy = wmag[idx3(x, yp, z, nx, ny)] - wmag[idx3(x, ym, z, nx, ny)];
                        let gz = wmag[idx3(x, y, zp, nx, ny)] - wmag[idx3(x, y, zm, nx, ny)];
                        let gl = (gx * gx + gy * gy + gz * gz).sqrt();
                        if gl > 1e-5 {
                            let nx_v = gx / gl;
                            let ny_v = gy / gl;
                            let nz_v = gz / gl;
                            let k = y * nx + x;
                            vx_z[k] += eps_h_dt * (ny_v * wz[i] - nz_v * wy[i]);
                            vy_z[k] += eps_h_dt * (nz_v * wx[i] - nx_v * wz[i]);
                            vz_z[k] += eps_h_dt * (nx_v * wy[i] - ny_v * wx[i]);
                        }
                    }
                }
            });
        }

        // 3. Incompressible Pressure Projection (divergence + 16 Red-Black SOR sweeps)
        let div_ptr = div.as_mut_ptr() as usize;
        parallel_for_chunks(nz, |z| {
            let d_z = unsafe { std::slice::from_raw_parts_mut((div_ptr as *mut f32).add(z * slice_len), slice_len) };
            let zm = z.saturating_sub(1);
            let zp = (z + 1).min(nz - 1);
            for y in 0..ny {
                let ym = y.saturating_sub(1);
                let yp = (y + 1).min(ny - 1);
                for x in 0..nx {
                    let xm = x.saturating_sub(1);
                    let xp = (x + 1).min(nx - 1);
                    let dvx = vx[idx3(xp, y, z, nx, ny)] - vx[idx3(xm, y, z, nx, ny)];
                    let dvy = vy[idx3(x, yp, z, nx, ny)] - vy[idx3(x, ym, z, nx, ny)];
                    let dvz = vz[idx3(x, y, zp, nx, ny)] - vz[idx3(x, y, zm, nx, ny)];
                    d_z[y * nx + x] = -0.5 * h * (dvx + dvy + dvz);
                }
            }
        });
        // Warm-start pressure with gentle decay for fast convergence
        for p in &mut press {
            *p *= 0.85;
        }
        let omega = 1.45f32;
        for _ in 0..16 {
            for parity in 0..2 {
                let p_ptr = press.as_mut_ptr() as usize;
                parallel_for_chunks(nz, |z| {
                    let zm = z.saturating_sub(1);
                    let zp = (z + 1).min(nz - 1);
                    let p_all = unsafe { std::slice::from_raw_parts(p_ptr as *const f32, n) };
                    let p_z = unsafe { std::slice::from_raw_parts_mut((p_ptr as *mut f32).add(z * slice_len), slice_len) };
                    for y in 0..ny {
                        let ym = y.saturating_sub(1);
                        let yp = (y + 1).min(ny - 1);
                        let x_start = (y + z + parity) & 1;
                        let mut x = x_start;
                        while x < nx {
                            // Open boundary (Dirichlet p=0) on sides and top; Neumann on z=0 floor
                            if x == 0 || x + 1 == nx || y == 0 || y + 1 == ny || z + 1 == nz {
                                p_z[y * nx + x] = 0.0;
                            } else {
                                let sum = p_all[idx3(x - 1, y, z, nx, ny)]
                                    + p_all[idx3(x + 1, y, z, nx, ny)]
                                    + p_all[idx3(x, ym, z, nx, ny)]
                                    + p_all[idx3(x, yp, z, nx, ny)]
                                    + p_all[idx3(x, y, zm, nx, ny)]
                                    + p_all[idx3(x, y, zp, nx, ny)];
                                let target = (div[idx3(x, y, z, nx, ny)] + sum) * (1.0 / 6.0);
                                let old = p_z[y * nx + x];
                                p_z[y * nx + x] = old + omega * (target - old);
                            }
                            x += 2;
                        }
                    }
                });
            }
        }
        let half_inv_h = 0.5 * inv_h;
        let vx_p = vx.as_mut_ptr() as usize;
        let vy_p = vy.as_mut_ptr() as usize;
        let vz_p = vz.as_mut_ptr() as usize;
        parallel_for_chunks(nz, |z| {
            let vx_z = unsafe { std::slice::from_raw_parts_mut((vx_p as *mut f32).add(z * slice_len), slice_len) };
            let vy_z = unsafe { std::slice::from_raw_parts_mut((vy_p as *mut f32).add(z * slice_len), slice_len) };
            let vz_z = unsafe { std::slice::from_raw_parts_mut((vz_p as *mut f32).add(z * slice_len), slice_len) };
            let zm = z.saturating_sub(1);
            let zp = (z + 1).min(nz - 1);
            for y in 0..ny {
                let ym = y.saturating_sub(1);
                let yp = (y + 1).min(ny - 1);
                for x in 0..nx {
                    let xm = x.saturating_sub(1);
                    let xp = (x + 1).min(nx - 1);
                    let k = y * nx + x;
                    vx_z[k] -= (press[idx3(xp, y, z, nx, ny)] - press[idx3(xm, y, z, nx, ny)]) * half_inv_h;
                    vy_z[k] -= (press[idx3(x, yp, z, nx, ny)] - press[idx3(x, ym, z, nx, ny)]) * half_inv_h;
                    vz_z[k] -= (press[idx3(x, y, zp, nx, ny)] - press[idx3(x, y, zm, nx, ny)]) * half_inv_h;
                    if z == 0 && vz_z[k] < 0.0 {
                        vz_z[k] = 0.0;
                    }
                }
            }
        });

        // 4. Extremum-clamped MacCormack Advection (scalars first, then self-advect velocity)
        advect_maccormack(&dens, &mut tmp_a, &mut tmp_b, &vx, &vy, &vz, nx, ny, nz, dt_inv_h, true);
        std::mem::swap(&mut dens, &mut tmp_b);
        advect_maccormack(&temp, &mut tmp_a, &mut tmp_b, &vx, &vy, &vz, nx, ny, nz, dt_inv_h, true);
        std::mem::swap(&mut temp, &mut tmp_b);
        if cfg.with_fire {
            advect_maccormack(&fuel, &mut tmp_a, &mut tmp_b, &vx, &vy, &vz, nx, ny, nz, dt_inv_h, true);
            std::mem::swap(&mut fuel, &mut tmp_b);
            advect_maccormack(&flame, &mut tmp_a, &mut tmp_b, &vx, &vy, &vz, nx, ny, nz, dt_inv_h, true);
            std::mem::swap(&mut flame, &mut tmp_b);
        }
        // Velocity self-advection into scratch buffers (using unmutated velocity snapshot)
        let vx_old = vx.clone();
        let vy_old = vy.clone();
        let vz_old = vz.clone();
        advect_maccormack(&vx_old, &mut tmp_a, &mut vx, &vx_old, &vy_old, &vz_old, nx, ny, nz, dt_inv_h, false);
        advect_maccormack(&vy_old, &mut tmp_a, &mut vy, &vx_old, &vy_old, &vz_old, nx, ny, nz, dt_inv_h, false);
        advect_maccormack(&vz_old, &mut tmp_a, &mut vz, &vx_old, &vy_old, &vz_old, nx, ny, nz, dt_inv_h, false);
    }

    // Soft feather at the outer 2-cell border so smoke never clips sharply against domain walls.
    for z in 0..nz {
        let wz_f = ((nz - 1 - z) as f32 / 3.0).clamp(0.0, 1.0);
        for y in 0..ny {
            let wy_f = (y.min(ny - 1 - y) as f32 / 2.0).clamp(0.0, 1.0);
            for x in 0..nx {
                let wx_f = (x.min(nx - 1 - x) as f32 / 2.0).clamp(0.0, 1.0);
                let edge = wx_f * wy_f * wz_f;
                if edge < 1.0 {
                    let i = idx3(x, y, z, nx, ny);
                    dens[i] *= edge;
                    temp[i] *= edge;
                    flame[i] *= edge;
                }
            }
        }
    }

    let bmin = Vec3::new(
        cfg.center_base.x - 0.5 * cfg.size.x,
        cfg.center_base.y - 0.5 * cfg.size.y,
        cfg.center_base.z,
    );
    let bmax = Vec3::new(
        cfg.center_base.x + 0.5 * cfg.size.x,
        cfg.center_base.y + 0.5 * cfg.size.y,
        cfg.center_base.z + cfg.size.z,
    );
    let (temperature, flame_out, emit_scale) = if cfg.with_fire {
        (temp, flame, cfg.emission_scale)
    } else {
        (Vec::new(), Vec::new(), 0.0)
    };
    VoxelVolume::new(
        [nx as u32, ny as u32, nz as u32],
        bmin,
        bmax,
        cfg.density_scale,
        cfg.albedo,
        cfg.anisotropy,
        emit_scale,
        1.0,
        293.15,
        dens,
        temperature,
        flame_out,
    )
    .expect("smoke_sim dims valid")
}
