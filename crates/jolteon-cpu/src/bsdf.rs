//! Unified OpenPBR Surface v1.1.2 / Blender 5.x Principled BSDF v2 evaluation & importance sampling.
//! Includes:
//! - EON (Portsmouth, Kutz & Hill, JCGT 2025) energy-preserving rough diffuse (0 KB LUT)
//! - Anisotropic MS-GGX + Dupuy-Benyoub (2023) spherical-cap VNDF + Turquin (2019) energy compensation
//! - F82-Tint conductor Fresnel (Hoffman 2019)
//! - Dielectric transmission + Beer-Lambert absorption + thin-walled mode
//! - Clearcoat + OpenPBR coat darkening
//! - Zeltner-style grazing cloth sheen
//! - Belcour & Barla (SIGGRAPH 2017) analytical thin-film iridescence (0 KB LUT)
//! - Runtime white-furnace invariant checker (`FURNACE_OK`)

use jolteon_bvh::{SceneBvh, SceneHit, WorldTri};
use jolteon_ir::{
    eval_foil_crinkle_grad, eval_merillou_scratches, eval_value_fbm3, multi_bounce_ao, DecalPreset,
    Material, Onb, OpenPbrParams, Ray, Scene, Texture2D, TextureMapping, Vec2, Vec3, Vec4,
    WearSubstrate, INV_PI, LOBE_ALPHA_MASK, LOBE_COAT, LOBE_EMISSION, LOBE_FUZZ, LOBE_METAL,
    LOBE_THIN_FILM, LOBE_THIN_WALLED, LOBE_TRANSMISSION, LOBE_HAIR, PI, TAU,
};

/// Returns `true` if the hit point on `tri` passes glTF `alphaMode: MASK` (or if the material is opaque).
#[inline(always)]
pub fn passes_alpha_mask(scene: &Scene, tri: &WorldTri, u: f32, v: f32) -> bool {
    let mat = &scene.materials[tri.mat_idx as usize];
    if (mat.pbr.flags & LOBE_ALPHA_MASK) == 0 {
        return true;
    }
    let uv = tri.interp_uv(scene, u, v);
    let uv_x = mat.textures.uv_transform.apply([uv.x, uv.y]);
    let mut alpha = mat.pbr.opacity * tri.interp_color(scene, u, v)[3];
    if let Some(ti) = mat.textures.base_color {
        if let Some(tex) = scene.textures.get(ti as usize) {
            alpha *= tex.sample_alpha_nearest(uv_x[0], uv_x[1]);
        }
    }
    alpha >= mat.pbr.alpha_cutoff
}

/// Closest-hit BVH4 intersection supporting `LOBE_ALPHA_MASK` cutout stepping (zero overhead when `!has_alpha_mask`).
#[inline]
pub fn intersect_closest_alpha(
    scene: &Scene,
    bvh: &SceneBvh,
    ray: &Ray,
    has_alpha_mask: bool,
) -> Option<SceneHit> {
    if !has_alpha_mask {
        return bvh.intersect_closest(ray);
    }
    let mut r = *ray;
    for _ in 0..8 {
        let hit = bvh.intersect_closest(&r)?;
        let tri = &bvh.tris[hit.tri_idx as usize];
        if passes_alpha_mask(scene, tri, hit.u, hit.v) {
            return Some(hit);
        }
        r.t_min = hit.t + 1e-4;
        if r.t_min >= r.t_max {
            return None;
        }
    }
    None
}
use std::sync::OnceLock;

/// Resolved per-shading-point material state (after texture sampling & normal mapping).
#[derive(Clone, Copy, Debug)]
pub struct SurfacePoint {
    pub pos: Vec3,
    pub geom_n: Vec3,
    pub shading_n: Vec3,
    pub onb: Onb,
    pub uv: Vec2,
    pub base_color: Vec3,
    pub metalness: f32,
    pub diffuse_roughness: f32,
    pub roughness: f32,
    pub alpha_x: f32,
    pub alpha_y: f32,
    pub ior: f32,
    pub specular_color: Vec3,
    pub specular_weight: f32,
    pub transmission_weight: f32,
    pub diffuse_transmission_weight: f32,
    pub transmission_color: Vec3,
    pub transmission_depth: f32,
    pub dispersion: f32,
    pub thin_walled: bool,
    pub coat_weight: f32,
    pub coat_roughness: f32,
    pub coat_ior: f32,
    pub coat_color: Vec3,
    pub coat_darkening: f32,
    pub fuzz_weight: f32,
    pub fuzz_color: Vec3,
    pub fuzz_roughness: f32,
    pub thin_film_weight: f32,
    pub thin_film_thickness_nm: f32,
    pub thin_film_ior: f32,
    pub sss_weight: f32,
    pub sss_radius: Vec3,
    pub sss_anisotropy: f32,
    /// Enabled only inside unbiased path tracing (`path_cycles`); scales surface diffuse by
    /// `(1 - effective_sss_weight)` so the remaining share enters the 3D random walk without double-counting.
    pub sss_walk_active: bool,
    pub emission: Vec3,
    pub baked_ao: f32,
    pub ao_tint: Vec3,
    pub micro_ao: f32,
    pub opacity: f32,
    pub flags: u32,
    /// `true` when the ray arrived on the side the geometric normal faces. Sets the refraction
    /// direction (`1 → ior` or `ior → 1`) and the lobe selection weights.
    pub front_face: bool,
}

#[inline]
fn sample_tex_mapped(
    tex: &Texture2D,
    mapping: TextureMapping,
    uv_x: Vec2,
    pos: Vec3,
    geom_n: Vec3,
    fast_rt: bool,
) -> Vec4 {
    let samp = |u: f32, v: f32| -> Vec4 {
        if fast_rt {
            tex.sample_nearest(u, v)
        } else {
            tex.sample_bilinear(u, v)
        }
    };
    match mapping {
        TextureMapping::Uv => samp(uv_x.x, uv_x.y),
        TextureMapping::Triplanar { scale } => {
            let s = scale.max(1e-4);
            let ax = geom_n.x.abs();
            let ay = geom_n.y.abs();
            let az = geom_n.z.abs();
            let wx = (ax * ax) * (ax * ax);
            let wy = (ay * ay) * (ay * ay);
            let wz = (az * az) * (az * az);
            let inv_sum = 1.0 / (wx + wy + wz).max(1e-6);
            let (wx, wy, wz) = (wx * inv_sum, wy * inv_sum, wz * inv_sum);
            let (mut rx, mut ry, mut rz, mut rw) = (0.0f32, 0.0f32, 0.0f32, 0.0f32);
            if wx > 1e-3 {
                let c = samp(pos.y * s, pos.z * s);
                rx += c.x * wx;
                ry += c.y * wx;
                rz += c.z * wx;
                rw += c.w * wx;
            }
            if wy > 1e-3 {
                let c = samp(pos.x * s, pos.z * s);
                rx += c.x * wy;
                ry += c.y * wy;
                rz += c.z * wy;
                rw += c.w * wy;
            }
            if wz > 1e-3 {
                let c = samp(pos.x * s, pos.y * s);
                rx += c.x * wz;
                ry += c.y * wz;
                rz += c.z * wz;
                rw += c.w * wz;
            }
            Vec4::new(rx, ry, rz, rw)
        }
    }
}

#[inline]
fn sample_normal_mapped(
    tex: &Texture2D,
    normal_scale: f32,
    mapping: TextureMapping,
    uv_x: Vec2,
    pos: Vec3,
    geom_n: Vec3,
    n: Vec3,
    tangent: [f32; 4],
    fast_rt: bool,
) -> Vec3 {
    let samp = |u: f32, v: f32| -> Vec4 {
        if fast_rt {
            tex.sample_nearest(u, v)
        } else {
            tex.sample_bilinear(u, v)
        }
    };
    let mapped = match mapping {
        TextureMapping::Uv => {
            let s = samp(uv_x.x, uv_x.y);
            let nx = (s.x * 2.0 - 1.0) * normal_scale;
            let ny = (s.y * 2.0 - 1.0) * normal_scale;
            let nz = (s.z * 2.0 - 1.0).max(0.05);
            let t_raw = Vec3::new(tangent[0], tangent[1], tangent[2]);
            let t = (t_raw - n * n.dot(t_raw))
                .try_normalize()
                .unwrap_or_else(|| Onb::from_normal(n).t);
            let b = n.cross(t) * tangent[3];
            (t * nx + b * ny + n * nz).normalize()
        }
        TextureMapping::Triplanar { scale } => {
            let sc = scale.max(1e-4);
            let ax = geom_n.x.abs();
            let ay = geom_n.y.abs();
            let az = geom_n.z.abs();
            let wx = (ax * ax) * (ax * ax);
            let wy = (ay * ay) * (ay * ay);
            let wz = (az * az) * (az * az);
            let inv_sum = 1.0 / (wx + wy + wz).max(1e-6);
            let (wx, wy, wz) = (wx * inv_sum, wy * inv_sum, wz * inv_sum);
            let mut delta = Vec3::ZERO;
            if wx > 1e-3 {
                let s = samp(pos.y * sc, pos.z * sc);
                let nx = (s.x * 2.0 - 1.0) * normal_scale;
                let ny = (s.y * 2.0 - 1.0) * normal_scale;
                delta += Vec3::new(0.0, nx * geom_n.x.signum(), ny) * wx;
            }
            if wy > 1e-3 {
                let s = samp(pos.x * sc, pos.z * sc);
                let nx = (s.x * 2.0 - 1.0) * normal_scale;
                let ny = (s.y * 2.0 - 1.0) * normal_scale;
                delta += Vec3::new(-nx * geom_n.y.signum(), 0.0, ny) * wy;
            }
            if wz > 1e-3 {
                let s = samp(pos.x * sc, pos.y * sc);
                let nx = (s.x * 2.0 - 1.0) * normal_scale;
                let ny = (s.y * 2.0 - 1.0) * normal_scale;
                delta += Vec3::new(nx * geom_n.z.signum(), ny, 0.0) * wz;
            }
            let d_ortho = delta - n * n.dot(delta);
            (n + d_ortho).normalize()
        }
    };
    if mapped.dot(geom_n) > 0.02 {
        mapped
    } else {
        n
    }
}

#[inline]
fn hit_outward_normal(scene: &Scene, tri: &WorldTri, u: f32, v: f32, ray_dir: Vec3) -> Vec3 {
    let gn = tri.geom_normal();
    let (sn, _) = tri.interp_normal_uv(scene, u, v);
    let n = sn.try_normalize().unwrap_or(gn);
    if ray_dir.dot(gn) <= 0.0 {
        n
    } else {
        -n
    }
}

/// Per-pixel stack-local cache for deterministic macro curvature & cross-part joint probes.
/// Computes the exact 8-direction BVH probe once on `s == 0` (zero variance on `edge_wear`,
/// `cavity_dirt`, `joint_grime`, `dust`), skips bevel rays on flat interior faces, and uses
/// a 2-direction golden-ratio rotated bevel probe on beveled ridges for sub-pixel anti-aliasing.
#[derive(Clone, Copy, Debug, Default)]
pub struct PrimaryProbeCache {
    pub valid: bool,
    pub obj_idx: u32,
    pub pos: Vec3,
    pub gn: Vec3,
    pub ray_convexity: f32,
    pub concavity: f32,
    pub joint_prox: f32,
    pub flat_bevel: bool,
}

/// Fast 2-direction golden-ratio rotated stochastic bevel normal probe (`4×` fewer BVH rays than 8-dir,
/// isotropic across samples with zero 8-axis directional banding and full sub-pixel anti-aliasing).
#[inline]
fn probe_bevel_2dir_rotated(
    scene: &Scene,
    bvh: &SceneBvh,
    obj_idx: u32,
    pos: Vec3,
    gn: Vec3,
    sn: Vec3,
    r_bevel: f32,
    phi: f32,
) -> Vec3 {
    if r_bevel <= 1e-6 {
        return sn;
    }
    let onb = Onb::from_normal(sn);
    let (sp, cp) = phi.sin_cos();
    let d0 = (onb.t * cp + onb.b * sp).normalize();
    let dirs = [d0, -d0];
    // Base weight `0.5 = 2.0 * (2 / 8)` matches the exact expected normal blend of 8-direction probing.
    let mut bev_n = sn * 0.5;
    let eps = (0.05 * r_bevel).max(2e-6);

    for dir_t in dirs {
        let r_conc = Ray::new(pos + gn * eps, dir_t, eps * 0.5, r_bevel);
        let mut handled_concave = false;
        if let Some(h) = bvh.intersect_closest(&r_conc) {
            let ht = &bvh.tris[h.tri_idx as usize];
            if ht.obj_idx == obj_idx {
                let nh = hit_outward_normal(scene, ht, h.u, h.v, dir_t);
                if nh.dot(sn) < 0.985 {
                    let w = (1.0 - h.t / r_bevel).clamp(0.0, 1.0);
                    bev_n += nh * (w * w * 0.85);
                    handled_concave = true;
                }
            }
        }
        if !handled_concave {
            let r_down = Ray::new(
                pos + dir_t * r_bevel + gn * (0.65 * r_bevel),
                -gn,
                eps * 0.5,
                1.35 * r_bevel,
            );
            let mut cliff = true;
            if let Some(h) = bvh.intersect_closest(&r_down) {
                let ht = &bvh.tris[h.tri_idx as usize];
                if ht.obj_idx == obj_idx {
                    cliff = false;
                    let nh = hit_outward_normal(scene, ht, h.u, h.v, -gn);
                    if nh.dot(sn) < 0.86 {
                        bev_n += nh * 0.35;
                    }
                }
            }
            if cliff {
                let r_back = Ray::new(
                    pos + dir_t * r_bevel - gn * (0.45 * r_bevel),
                    -dir_t,
                    eps * 0.5,
                    1.15 * r_bevel,
                );
                if let Some(h) = bvh.intersect_closest(&r_back) {
                    let ht = &bvh.tris[h.tri_idx as usize];
                    if ht.obj_idx == obj_idx {
                        let nh = hit_outward_normal(scene, ht, h.u, h.v, -dir_t);
                        let d_edge = (r_bevel - h.t).clamp(0.0, r_bevel);
                        let w = (1.0 - d_edge / r_bevel).clamp(0.0, 1.0);
                        bev_n += nh * (w * w * 0.95);
                    }
                }
            }
        }
    }

    let cand = bev_n.try_normalize().unwrap_or(sn);
    if cand.dot(gn) > 0.03 { cand } else { sn }
}

fn probe_bevel_and_curvature(
    scene: &Scene,
    bvh: &SceneBvh,
    obj_idx: u32,
    pos: Vec3,
    gn: Vec3,
    sn: Vec3,
    r_bevel: f32,
    r_wear: f32,
) -> (Vec3, f32, f32) {
    const DIRS_2D: [(f32, f32); 8] = [
        (1.0, 0.0),
        (0.707_106_77, 0.707_106_77),
        (0.0, 1.0),
        (-0.707_106_77, 0.707_106_77),
        (-1.0, 0.0),
        (-0.707_106_77, -0.707_106_77),
        (0.0, -1.0),
        (0.707_106_77, -0.707_106_77),
    ];

    let onb = Onb::from_normal(sn);
    let mut bev_n = sn * 2.0;
    let mut conv_sum = 0.0f32;
    let mut conc_sum = 0.0f32;

    for &(dx, dy) in &DIRS_2D {
        let dir_t = (onb.t * dx + onb.b * dy).normalize();
        let mut flat_interior = false;

        if r_wear > 1e-6 {
            let eps = (0.04 * r_wear).max(2e-6);
            let r_conc = Ray::new(pos + gn * eps, dir_t, eps * 0.5, r_wear);
            let mut hit_wall = false;
            if let Some(h) = bvh.intersect_closest(&r_conc) {
                let ht = &bvh.tris[h.tri_idx as usize];
                if ht.obj_idx == obj_idx {
                    let nh = hit_outward_normal(scene, ht, h.u, h.v, dir_t);
                    let crease = (1.0 - nh.dot(sn)).clamp(0.0, 1.0);
                    if crease > 0.06 {
                        conc_sum += (1.0 - h.t / r_wear).clamp(0.0, 1.0) * crease.sqrt();
                        hit_wall = true;
                    }
                }
            }
            if !hit_wall {
                let r_down = Ray::new(
                    pos + dir_t * r_wear + gn * (0.80 * r_wear),
                    -gn,
                    eps * 0.5,
                    1.75 * r_wear,
                );
                if let Some(h) = bvh.intersect_closest(&r_down) {
                    let ht = &bvh.tris[h.tri_idx as usize];
                    if ht.obj_idx == obj_idx {
                        let nh = hit_outward_normal(scene, ht, h.u, h.v, -gn);
                        let div = dir_t.dot(nh - sn);
                        if div > 0.34 {
                            conv_sum += ((div - 0.25) * 1.35).clamp(0.0, 1.0);
                        } else if div < -0.34 {
                            conc_sum += ((-div - 0.25) * 1.35).clamp(0.0, 1.0);
                        } else if r_wear >= r_bevel
                            && nh.dot(sn) > 0.985
                            && (h.t - 0.80 * r_wear).abs() < 0.12 * r_wear
                        {
                            flat_interior = true;
                        }
                    } else {
                        conv_sum += 0.65;
                    }
                } else {
                    let r_back = Ray::new(
                        pos + dir_t * r_wear - gn * (0.50 * r_wear),
                        -dir_t,
                        eps * 0.5,
                        1.15 * r_wear,
                    );
                    if let Some(h) = bvh.intersect_closest(&r_back) {
                        let ht = &bvh.tris[h.tri_idx as usize];
                        if ht.obj_idx == obj_idx {
                            let d_edge = (r_wear - h.t).clamp(0.0, r_wear);
                            conv_sum += (1.0 - d_edge / r_wear).clamp(0.0, 1.0);
                        }
                    }
                }
            }
        }

        if r_bevel > 1e-6 && !flat_interior {
            let eps = (0.05 * r_bevel).max(2e-6);
            let r_conc = Ray::new(pos + gn * eps, dir_t, eps * 0.5, r_bevel);
            let mut handled_concave = false;
            if let Some(h) = bvh.intersect_closest(&r_conc) {
                let ht = &bvh.tris[h.tri_idx as usize];
                if ht.obj_idx == obj_idx {
                    let nh = hit_outward_normal(scene, ht, h.u, h.v, dir_t);
                    if nh.dot(sn) < 0.985 {
                        let w = (1.0 - h.t / r_bevel).clamp(0.0, 1.0);
                        bev_n += nh * (w * w * 0.85);
                        handled_concave = true;
                    }
                }
            }
            if !handled_concave {
                let r_down = Ray::new(
                    pos + dir_t * r_bevel + gn * (0.65 * r_bevel),
                    -gn,
                    eps * 0.5,
                    1.35 * r_bevel,
                );
                let mut cliff = true;
                if let Some(h) = bvh.intersect_closest(&r_down) {
                    let ht = &bvh.tris[h.tri_idx as usize];
                    if ht.obj_idx == obj_idx {
                        cliff = false;
                        let nh = hit_outward_normal(scene, ht, h.u, h.v, -gn);
                        if nh.dot(sn) < 0.86 {
                            bev_n += nh * 0.35;
                        }
                    }
                }
                if cliff {
                    let r_back = Ray::new(
                        pos + dir_t * r_bevel - gn * (0.45 * r_bevel),
                        -dir_t,
                        eps * 0.5,
                        1.15 * r_bevel,
                    );
                    if let Some(h) = bvh.intersect_closest(&r_back) {
                        let ht = &bvh.tris[h.tri_idx as usize];
                        if ht.obj_idx == obj_idx {
                            let nh = hit_outward_normal(scene, ht, h.u, h.v, -dir_t);
                            let d_edge = (r_bevel - h.t).clamp(0.0, r_bevel);
                            let w = (1.0 - d_edge / r_bevel).clamp(0.0, 1.0);
                            bev_n += nh * (w * w * 0.95);
                        }
                    }
                }
            }
        }
    }

    let out_n = if r_bevel > 1e-6 {
        let cand = bev_n.try_normalize().unwrap_or(sn);
        if cand.dot(gn) > 0.03 {
            cand
        } else {
            sn
        }
    } else {
        sn
    };
    (
        out_n,
        (conv_sum * 0.25).clamp(0.0, 1.0),
        (conc_sum * 0.25).clamp(0.0, 1.0),
    )
}

impl SurfacePoint {
    /// Sample the RGB environment at the three Snell directions for a dispersive preview.
    pub fn refracted_environment(&self, incident: Vec3, sample: impl Fn(Vec3) -> Vec3) -> Vec3 {
        let cos_i = -self.shading_n.dot(incident).clamp(-1.0, 0.0);
        let refract = |ior: f32| {
            let eta = 1.0 / ior;
            let k = (1.0 - eta * eta * (1.0 - cos_i * cos_i)).max(0.0);
            (incident * eta + self.shading_n * (eta * cos_i - k.sqrt())).normalize()
        };
        if self.dispersion <= 0.0 { return sample(refract(self.ior)); }
        Vec3::from_array(std::array::from_fn(|i| {
            let ior = jolteon_ir::dispersed_ior(self.ior, self.dispersion, i);
            sample(refract(ior)).axis(i)
        }))
    }

    /// Resolve material textures (including Hullyeah's `normalTexture`, `occlusionTexture`, ORM, `baseColorTexture`).
    pub fn resolve(
        mat: &Material,
        textures: &[Texture2D],
        pos: Vec3,
        geom_n: Vec3,
        interp_n: Vec3,
        tangent: [f32; 4],
        uv: Vec2,
        front_face: bool,
    ) -> Self {
        Self::resolve_colored(mat, textures, pos, geom_n, interp_n, tangent, uv, [1.0; 4], front_face)
    }

    #[allow(clippy::too_many_arguments)]
    #[inline]
    pub fn resolve_colored(
        mat: &Material,
        textures: &[Texture2D],
        pos: Vec3,
        geom_n: Vec3,
        interp_n: Vec3,
        tangent: [f32; 4],
        uv: Vec2,
        vertex_color: [f32; 4],
        front_face: bool,
    ) -> Self {
        Self::resolve_mode(
            None, 0, 0, mat, textures, pos, geom_n, interp_n, tangent, uv, vertex_color, front_face, false, None, 0.0,
        )
    }

    #[allow(clippy::too_many_arguments)]
    #[inline]
    pub fn resolve_with_bvh(
        scene: &Scene,
        bvh: &SceneBvh,
        obj_idx: u32,
        bounce: u32,
        mat: &Material,
        pos: Vec3,
        geom_n: Vec3,
        interp_n: Vec3,
        tangent: [f32; 4],
        uv: Vec2,
        front_face: bool,
    ) -> Self {
        Self::resolve_with_bvh_colored(
            scene, bvh, obj_idx, bounce, mat, pos, geom_n, interp_n, tangent, uv, [1.0; 4], front_face,
        )
    }

    #[allow(clippy::too_many_arguments)]
    #[inline]
    pub fn resolve_with_bvh_colored(
        scene: &Scene,
        bvh: &SceneBvh,
        obj_idx: u32,
        bounce: u32,
        mat: &Material,
        pos: Vec3,
        geom_n: Vec3,
        interp_n: Vec3,
        tangent: [f32; 4],
        uv: Vec2,
        vertex_color: [f32; 4],
        front_face: bool,
    ) -> Self {
        Self::resolve_mode(
            Some((scene, bvh)),
            obj_idx,
            bounce,
            mat,
            &scene.textures,
            pos,
            geom_n,
            interp_n,
            tangent,
            uv,
            vertex_color,
            front_face,
            false,
            None,
            0.0,
        )
    }

    /// Cached & stochastic-bevel BVH resolve for multi-spp path tracing (~5x faster on displaced CAD meshes).
    #[allow(clippy::too_many_arguments)]
    #[inline]
    pub fn resolve_with_bvh_cached(
        scene: &Scene,
        bvh: &SceneBvh,
        obj_idx: u32,
        bounce: u32,
        mat: &Material,
        pos: Vec3,
        geom_n: Vec3,
        interp_n: Vec3,
        tangent: [f32; 4],
        uv: Vec2,
        front_face: bool,
        probe_cache: Option<&mut PrimaryProbeCache>,
        probe_phi: f32,
    ) -> Self {
        Self::resolve_with_bvh_cached_colored(
            scene, bvh, obj_idx, bounce, mat, pos, geom_n, interp_n, tangent, uv, [1.0; 4], front_face, probe_cache, probe_phi,
        )
    }

    #[allow(clippy::too_many_arguments)]
    #[inline]
    pub fn resolve_with_bvh_cached_colored(
        scene: &Scene,
        bvh: &SceneBvh,
        obj_idx: u32,
        bounce: u32,
        mat: &Material,
        pos: Vec3,
        geom_n: Vec3,
        interp_n: Vec3,
        tangent: [f32; 4],
        uv: Vec2,
        vertex_color: [f32; 4],
        front_face: bool,
        probe_cache: Option<&mut PrimaryProbeCache>,
        probe_phi: f32,
    ) -> Self {
        Self::resolve_mode(
            Some((scene, bvh)),
            obj_idx,
            bounce,
            mat,
            &scene.textures,
            pos,
            geom_n,
            interp_n,
            tangent,
            uv,
            vertex_color,
            front_face,
            false,
            probe_cache,
            probe_phi,
        )
    }

    /// Lean Real-Time resolve: bilinear base color, single-texel nearest auxiliary maps, no unused ONB/aniso sqrt.
    #[inline]
    pub fn resolve_realtime(
        mat: &Material,
        textures: &[Texture2D],
        pos: Vec3,
        geom_n: Vec3,
        interp_n: Vec3,
        tangent: [f32; 4],
        uv: Vec2,
        front_face: bool,
    ) -> Self {
        Self::resolve_realtime_colored(mat, textures, pos, geom_n, interp_n, tangent, uv, [1.0; 4], front_face)
    }

    #[allow(clippy::too_many_arguments)]
    #[inline]
    pub fn resolve_realtime_colored(
        mat: &Material,
        textures: &[Texture2D],
        pos: Vec3,
        geom_n: Vec3,
        interp_n: Vec3,
        tangent: [f32; 4],
        uv: Vec2,
        vertex_color: [f32; 4],
        front_face: bool,
    ) -> Self {
        Self::resolve_mode(
            None, 0, 0, mat, textures, pos, geom_n, interp_n, tangent, uv, vertex_color, front_face, true, None, 0.0,
        )
    }

    #[allow(clippy::too_many_arguments)]
    #[inline]
    fn resolve_mode(
        bvh_ctx: Option<(&Scene, &SceneBvh)>,
        obj_idx: u32,
        bounce: u32,
        mat: &Material,
        textures: &[Texture2D],
        pos: Vec3,
        geom_n: Vec3,
        interp_n: Vec3,
        tangent: [f32; 4],
        uv: Vec2,
        vertex_color: [f32; 4],
        front_face: bool,
        fast_rt: bool,
        mut probe_cache: Option<&mut PrimaryProbeCache>,
        probe_phi: f32,
    ) -> Self {
        let p: &OpenPbrParams = &mat.pbr;
        let mapping = mat.textures.mapping;
        let uv_arr = mat.textures.uv_transform.apply([uv.x, uv.y]);
        let uv_x = Vec2::new(uv_arr[0], uv_arr[1]);

        let mut base_color = Vec3::from_array(p.base_color)
            * p.base_weight
            * Vec3::new(vertex_color[0], vertex_color[1], vertex_color[2]);
        let mut opacity = p.opacity * vertex_color[3];
        if let Some(ti) = mat.textures.base_color {
            if let Some(tex) = textures.get(ti as usize) {
                let s = sample_tex_mapped(tex, mapping, uv_x, pos, geom_n, fast_rt);
                base_color *= s.xyz();
                opacity *= s.w;
            }
        }

        let mut metalness = p.base_metalness;
        let mut roughness = p.specular_roughness;
        let mut baked_ao = 1.0f32;
        if let Some(ti) = mat.textures.metallic_roughness {
            if let Some(tex) = textures.get(ti as usize) {
                let s = sample_tex_mapped(tex, mapping, uv_x, pos, geom_n, fast_rt);
                roughness *= s.y;
                metalness *= s.z;
            }
        }
        if let Some(ti) = mat.textures.occlusion {
            if let Some(tex) = textures.get(ti as usize) {
                let s = sample_tex_mapped(tex, mapping, uv_x, pos, geom_n, fast_rt);
                let strength = mat.textures.occlusion_strength.clamp(0.0, 1.0);
                baked_ao = 1.0 + strength * (s.x - 1.0);
            }
        }

        let mut emission = if (p.flags & LOBE_EMISSION) != 0 {
            Vec3::from_array(p.emission_color) * p.emission_luminance
        } else {
            Vec3::ZERO
        };
        if let Some(ti) = mat.textures.emissive {
            if let Some(tex) = textures.get(ti as usize) {
                let s = sample_tex_mapped(tex, mapping, uv_x, pos, geom_n, fast_rt);
                emission = if emission.max_elem() > 0.0 {
                    emission * s.xyz()
                } else {
                    s.xyz() * p.emission_luminance.max(1.0)
                };
            }
        }

        let mut n = interp_n.normalize();
        if let Some(ti) = mat.textures.normal {
            if let Some(tex) = textures.get(ti as usize) {
                n = sample_normal_mapped(
                    tex,
                    mat.textures.normal_scale,
                    mapping,
                    uv_x,
                    pos,
                    geom_n,
                    n,
                    tangent,
                    fast_rt,
                );
            }
        }

        let (gn, mut sn) = if front_face {
            (geom_n, n)
        } else {
            (-geom_n, -n)
        };

        let det = &mat.detail;
        let mut chip_mask = 0.0f32;
        let mut foil_cover = 0.0f32;
        let mut decal_cover = 0.0f32;
        let mut micro_ao = 1.0f32;
        let mut concavity_val = 0.0f32;
        let mut joint_prox = 0.0f32;
        let mut dust_sheen = 0.0f32;
        let mut coat_override: Option<(f32, f32)> = None;
        let is_metal_sub = match det.wear_substrate {
            WearSubstrate::Metal => true,
            WearSubstrate::Dielectric => false,
            WearSubstrate::Auto => p.base_metalness >= 0.30,
        };

        if !fast_rt {
            if det.needs_bvh_probe() && bounce == 0 {
                if let Some((scene, bvh)) = bvh_ctx {
                    let r_wear =
                        if det.edge_wear > 1e-4 || det.cavity_dirt > 1e-4 || det.dust > 1e-4 {
                            det.wear_radius
                        } else {
                            0.0
                        };
                    let r_macro = r_wear.max(det.joint_radius * 0.5).max(det.bevel_radius).max(0.0004);
                    let r_cache2 = (0.42 * r_macro) * (0.42 * r_macro);
                    let cache_hit = probe_cache.as_deref().is_some_and(|c| {
                        c.valid
                            && c.obj_idx == obj_idx
                            && gn.dot(c.gn) > 0.96
                            && (pos - c.pos).len_sq() <= r_cache2
                    });

                    let (beveled_n, ray_convexity, concavity) = if cache_hit {
                        let c = *probe_cache.as_deref().unwrap();
                        joint_prox = c.joint_prox;
                        let bn = if c.flat_bevel {
                            sn
                        } else {
                            probe_bevel_2dir_rotated(
                                scene, bvh, obj_idx, pos, gn, sn, det.bevel_radius, probe_phi,
                            )
                        };
                        (bn, c.ray_convexity, c.concavity)
                    } else {
                        let (bn, rc, cc) = probe_bevel_and_curvature(
                            scene,
                            bvh,
                            obj_idx,
                            pos,
                            gn,
                            sn,
                            det.bevel_radius,
                            r_wear,
                        );
                        if det.joint_grime > 1e-4 || det.edge_wear > 1e-4 {
                            joint_prox =
                                bvh.query_cross_part_joint(obj_idx, pos, gn, bn, det.joint_radius);
                        }
                        if let Some(c) = probe_cache.as_deref_mut() {
                            *c = PrimaryProbeCache {
                                valid: true,
                                obj_idx,
                                pos,
                                gn,
                                ray_convexity: rc,
                                concavity: cc,
                                joint_prox,
                                flat_bevel: bn.dot(sn) > 0.9998 && rc < 0.01 && cc < 0.01,
                            };
                        }
                        (bn, rc, cc)
                    };
                    sn = beveled_n;
                    concavity_val = concavity;

                    // #1 + #4: Phase 2 Crisp Bistable Bare-Aluminum Edge Damage + Exterior Exposure & Directional Hotspots
                    if det.edge_wear > 1e-4 && ray_convexity > 0.14 {
                        let exposure = (1.0 - 2.4 * concavity).clamp(0.0, 1.0)
                            * (1.0 - 2.0 * joint_prox).clamp(0.0, 1.0);
                        if exposure > 0.03 {
                            let seg_wear =
                                bvh.query_convex_edge_wear(obj_idx, pos, det.wear_radius);
                            let macro_conv = if !bvh.edge_nodes.is_empty() {
                                seg_wear.max(ray_convexity * 0.55) * exposure
                            } else {
                                ray_convexity * exposure
                            };
                            if macro_conv > 0.12 {
                                let bias_v = Vec3::from_array(det.wear_bias);
                                let bias_len = bias_v.len();
                                let dir_weight = if bias_len > 1e-4 {
                                    let align = (sn.dot(bias_v * (1.0 / bias_len)) * 0.5 + 0.5).clamp(0.0, 1.0);
                                    let strength = bias_len.clamp(0.0, 1.0);
                                    (1.0 - 0.32 * strength) + (0.48 * strength) * align.powf(1.2)
                                } else {
                                    1.0
                                };
                                // 3-octave jagged paint-chip breakup: 26 mm untouched/worn pockets + 6 mm nicks + 0.5 mm jagged flake edges
                                let n_pocket = eval_value_fbm3(pos * 38.0, 2, 0x1F83_D9AB);
                                let n_nick = eval_value_fbm3(pos * 170.0, 3, 0x3C6E_F372);
                                let n_jagged = eval_value_fbm3(pos * 1850.0, 2, 0xBB67_AE85);
                                let breakup = n_pocket * 0.32 + n_nick * 0.42 + n_jagged * 0.26;
                                let score = macro_conv * dir_weight * (0.48 + 0.56 * det.edge_wear)
                                    + (breakup - 0.54) * 0.92;
                                if is_metal_sub {
                                    if score > 0.50 {
                                        let t = ((score - 0.50) / 0.038).clamp(0.0, 1.0);
                                        chip_mask = t * t * (3.0 - 2.0 * t);
                                        let rim = 4.0 * chip_mask * (1.0 - chip_mask);
                                        let mut alloy = Vec3::from_array(det.wear_color);
                                        if alloy.max_elem() < 0.60 {
                                            alloy = alloy.max(Vec3::splat(0.65));
                                        }
                                        base_color =
                                            (base_color * (1.0 - 0.28 * rim)).lerp(alloy, chip_mask);
                                        if chip_mask > 0.08 {
                                            metalness = if chip_mask >= 0.5 { 0.98 } else { 0.95 };
                                        }
                                        roughness += (det.wear_roughness - roughness) * chip_mask;
                                        micro_ao *= 1.0 - 0.18 * rim;
                                    }
                                } else if score > 0.50 {
                                    let t = ((score - 0.50) / 0.14).clamp(0.0, 1.0);
                                    let scuff = t * t * (3.0 - 2.0 * t) * 0.55;
                                    let chalk = (base_color + Vec3::splat(0.032)).clamp(0.0, 0.30);
                                    base_color = base_color.lerp(chalk, scuff);
                                    metalness = 0.0;
                                    roughness = (roughness + 0.11 * scuff).min(0.90);
                                }
                            }
                        }
                    }

                    if det.cavity_dirt > 1e-4 && concavity > 0.04 {
                        let cav = (concavity * det.cavity_dirt).clamp(0.0, 0.85);
                        baked_ao *= 1.0 - 0.45 * cav;
                        micro_ao *= 1.0 - 0.20 * cav;
                        base_color *= 1.0 - 0.28 * cav;
                        roughness = (roughness + 0.22 * cav).min(0.95);
                    }

                    if det.joint_grime > 1e-4 && joint_prox > 0.03 {
                        let n_grime = 0.72 + 0.28 * eval_value_fbm3(pos * 880.0, 2, 0x510E_527F);
                        let grime = (joint_prox * det.joint_grime * n_grime).clamp(0.0, 0.88);
                        let oil_col = Vec3::new(0.010, 0.009, 0.009);
                        base_color = base_color.lerp(oil_col, 0.58 * grime);
                        metalness *= 1.0 - 0.72 * grime;
                        roughness += (0.66 - roughness) * (0.60 * grime);
                        baked_ao *= 1.0 - 0.52 * grime;
                        micro_ao *= 1.0 - 0.34 * grime;
                    }
                }
            }

            // OBB Multi-Channel Decal Compositor (`Silkscreen` & `FoilSticker` with curled-lip relief #5)
            if bounce <= 1 {
                if let Some((scene, _)) = bvh_ctx {
                    for layer in &scene.decals {
                        let Some(anchor) = scene.decal_anchors.get(layer.anchor_idx) else {
                            continue;
                        };
                        if let Some(boi) = anchor.bind_obj_idx {
                            if boi != obj_idx as usize {
                                continue;
                            }
                        } else if let Some(ref tpart) = anchor.target_part {
                            if scene
                                .objects
                                .get(obj_idx as usize)
                                .is_none_or(|o| o.name != *tpart)
                            {
                                continue;
                            }
                        }
                        let Some(tex) = textures.get(layer.texture_id as usize) else {
                            continue;
                        };

                        let (p_anc, gn_anc) = if let Some(boi) = anchor.bind_obj_idx {
                            let obj = &scene.objects[boi];
                            if anchor.bind_world_from_local.cols != obj.transform.cols {
                                let m = anchor.bind_world_from_local * obj.inv_transform;
                                (
                                    m.transform_point(pos),
                                    m.transform_vector(gn).try_normalize().unwrap_or(gn),
                                )
                            } else {
                                (pos, gn)
                            }
                        } else {
                            (pos, gn)
                        };

                        let facing = gn_anc.dot(anchor.normal);
                        if facing <= 0.15 {
                            continue;
                        }
                        let face_fade = ((facing - 0.15) * 4.0).clamp(0.0, 1.0);

                        let rel = p_anc - anchor.origin;
                        let dz = rel.dot(anchor.normal).abs();
                        let min_half = if anchor.bind_obj_idx.is_some() {
                            0.0032
                        } else {
                            1e-4
                        };
                        let half_d = (anchor.size.z * 0.5).max(min_half);
                        if dz > half_d {
                            continue;
                        }
                        let z_fade = ((half_d - dz) / (half_d * 0.18).max(1e-5)).clamp(0.0, 1.0);

                        let sx = anchor.size.x.max(1e-5);
                        let sy = anchor.size.y.max(1e-5);
                        let u = 0.5 + rel.dot(anchor.right) / sx;
                        let v = 0.5 - rel.dot(anchor.up) / sy;

                        match layer.preset {
                            DecalPreset::Silkscreen => {
                                if !(0.0..=1.0).contains(&u) || !(0.0..=1.0).contains(&v) {
                                    continue;
                                }
                                let samp = tex.sample_bilinear_clamped_alpha(u, v);
                                let mut a = samp.w
                                    * layer.opacity
                                    * face_fade
                                    * z_fade
                                    * (1.0 - 0.85 * chip_mask);
                                if layer.scuff > 1e-3 && a > 1e-4 {
                                    let ns = eval_value_fbm3(pos * 460.0, 3, 0x5BE0_CD19);
                                    let rub = ((ns - (0.76 - 0.22 * layer.scuff)) * 4.5).clamp(0.0, 0.88);
                                    a *= 1.0 - rub;
                                }
                                if a > 1e-4 {
                                    decal_cover = decal_cover.max(a);
                                    base_color = base_color.lerp(samp.xyz(), a);
                                    metalness *= 1.0 - 0.92 * a;
                                    roughness += (layer.roughness - roughness) * (0.85 * a);
                                }
                            }
                            DecalPreset::FoilSticker => {
                                let pad_u = (0.00045 / sx).min(0.12);
                                let pad_v = (0.00045 / sy).min(0.12);
                                if u < -pad_u
                                    || u > 1.0 + pad_u
                                    || v < -pad_v
                                    || v > 1.0 + pad_v
                                {
                                    continue;
                                }
                                let samp = tex.sample_bilinear_clamped_alpha(u, v);

                                if bounce == 0 {
                                    let du_ao = (0.00036 / sx).min(0.10);
                                    let dv_ao = (0.00036 / sy).min(0.10);
                                    let a_ring = 0.25
                                        * (tex.sample_alpha_clamped(u + du_ao, v)
                                            + tex.sample_alpha_clamped(u - du_ao, v)
                                            + tex.sample_alpha_clamped(u, v + dv_ao)
                                            + tex.sample_alpha_clamped(u, v - dv_ao));
                                    if samp.w < 0.55 && a_ring > 0.04 {
                                        let undercut = ((1.0 - samp.w)
                                            * a_ring
                                            * 2.1
                                            * face_fade
                                            * z_fade)
                                            .clamp(0.0, 0.78);
                                        baked_ao *= 1.0 - 0.55 * undercut;
                                        micro_ao *= 1.0 - 0.46 * undercut;
                                        base_color *= 1.0 - 0.25 * undercut;
                                    }
                                }

                                let mut a = samp.w * layer.opacity * face_fade * z_fade;
                                if a > 1e-4 {
                                    let du_l = (0.00024 / sx).min(0.08);
                                    let dv_l = (0.00024 / sy).min(0.08);
                                    let a_px = tex.sample_alpha_clamped(u + du_l, v);
                                    let a_mx = tex.sample_alpha_clamped(u - du_l, v);
                                    let a_py = tex.sample_alpha_clamped(u, v + dv_l);
                                    let a_my = tex.sample_alpha_clamped(u, v - dv_l);
                                    let da_dx = (a_px - a_mx) / (2.0 * du_l * sx).max(1e-5);
                                    let da_dy = -(a_py - a_my) / (2.0 * dv_l * sy).max(1e-5);
                                    let grad_inward = anchor.right * da_dx + anchor.up * da_dy;

                                    let mut peel_mask = 0.0f32;
                                    let mut corner_scuff = 0.0f32;
                                    if layer.peel > 1e-3 || layer.scuff > 1e-3 {
                                        let r_peel_m = 0.00042 + 0.00055 * layer.peel.max(layer.scuff);
                                        let du_p = (r_peel_m / sx).min(0.18);
                                        let dv_p = (r_peel_m / sy).min(0.18);
                                        let a_erode = tex
                                            .sample_alpha_clamped(u + du_p, v)
                                            .min(tex.sample_alpha_clamped(u - du_p, v))
                                            .min(tex.sample_alpha_clamped(u, v + dv_p))
                                            .min(tex.sample_alpha_clamped(u, v - dv_p))
                                            .min(tex.sample_alpha_clamped(
                                                u + 0.72 * du_p,
                                                v + 0.72 * dv_p,
                                            ))
                                            .min(tex.sample_alpha_clamped(
                                                u - 0.72 * du_p,
                                                v + 0.72 * dv_p,
                                            ))
                                            .min(tex.sample_alpha_clamped(
                                                u + 0.72 * du_p,
                                                v - 0.72 * dv_p,
                                            ))
                                            .min(tex.sample_alpha_clamped(
                                                u - 0.72 * du_p,
                                                v - 0.72 * dv_p,
                                            ));
                                        let rim_band = (samp.w - a_erode).clamp(0.0, 1.0);
                                        let ux_c = (2.0 * u - 1.0).abs().clamp(0.0, 1.0);
                                        let vy_c = (2.0 * v - 1.0).abs().clamp(0.0, 1.0);
                                        let corner_w = (ux_c * ux_c * vy_c * vy_c).clamp(0.0, 1.0);
                                        let edge_zone = (rim_band + 0.75 * corner_w).clamp(0.0, 1.0);
                                        if edge_zone > 0.04 {
                                            let np1 = eval_value_fbm3(pos * 260.0, 3, 0xA54F_F53A);
                                            let np2 = eval_value_fbm3(pos * 1450.0, 2, 0x3C6E_F372);
                                            let n_peel = np1 * 0.68 + np2 * 0.32;
                                            if layer.peel > 1e-3 && rim_band > 0.04 {
                                                let p_score = rim_band * (0.48 + 0.75 * layer.peel)
                                                    + (n_peel - 0.54) * 0.72;
                                                if p_score > 0.38 {
                                                    let pt = ((p_score - 0.38) / 0.06).clamp(0.0, 1.0);
                                                    peel_mask = pt * pt * (3.0 - 2.0 * pt);
                                                }
                                            }
                                            if layer.scuff > 1e-3 {
                                                let ns1 = eval_value_fbm3(pos * 340.0, 3, 0x5BE0_CD19);
                                                let ns2 = eval_value_fbm3(pos * 1680.0, 2, 0x1F83_D9AB);
                                                let n_sc = ns1 * 0.62 + ns2 * 0.38;
                                                let s_score = edge_zone * (0.42 + 0.72 * layer.scuff)
                                                    + (n_sc - 0.52) * 0.78;
                                                if s_score > 0.48 {
                                                    let st = ((s_score - 0.48) / 0.08).clamp(0.0, 1.0);
                                                    corner_scuff = st * st * (3.0 - 2.0 * st);
                                                    // Outer chipped vinyl tears away to expose bare housing/adhesive
                                                    if s_score > 0.68 {
                                                        let et = ((s_score - 0.68) / 0.07).clamp(0.0, 1.0);
                                                        a *= 1.0 - 0.92 * (et * et * (3.0 - 2.0 * et));
                                                    }
                                                }
                                            }
                                        }
                                    }

                                    if a > 1e-4 {
                                        foil_cover = foil_cover.max(a);
                                        decal_cover = decal_cover.max(a);
                                        peel_mask = peel_mask.max(corner_scuff * 0.85);

                                        if bounce == 0 {
                                            let step_slope = grad_inward
                                                * (layer.thickness_m * (2.6 + 1.8 * peel_mask));
                                            let crinkle_grad = if layer.crinkle > 1e-3 {
                                                eval_foil_crinkle_grad(pos, 0.000_018 * layer.crinkle)
                                            } else {
                                                Vec3::ZERO
                                            };
                                            let total_grad = step_slope + crinkle_grad;
                                            let grad_t = total_grad - sn * sn.dot(total_grad);
                                            if let Some(pn) = (sn - grad_t * a).try_normalize() {
                                                if pn.dot(gn) > 0.04 {
                                                    sn = pn;
                                                }
                                            }
                                        }

                                        let foil_col = Vec3::new(0.76, 0.79, 0.84);
                                        let sticker_col = samp.xyz().lerp(foil_col, peel_mask);
                                        let sticker_met = 0.02 + (0.96 - 0.02) * peel_mask;
                                        let sticker_rgh =
                                            layer.roughness + (0.18 - layer.roughness) * peel_mask;
                                        let sticker_coat = 0.96 * (1.0 - 0.82 * peel_mask);

                                        base_color = base_color.lerp(sticker_col, a);
                                        metalness += (sticker_met - metalness) * a;
                                        roughness += (sticker_rgh - roughness) * a;
                                        let prev_cw = coat_override.map_or(p.coat_weight, |(cw, _)| cw);
                                        coat_override =
                                            Some((prev_cw + (sticker_coat - prev_cw) * a, 0.068));
                                    }
                                }
                            }
                        }
                    }
                }
            }

            if det.has_procedural_grain() {
                let (_h, grad) = det.eval_grain_height_and_grad(pos);
                let grain_atten = (1.0 - 0.75 * chip_mask) * (1.0 - 0.88 * foil_cover);
                let mut grad_t = (grad - sn * sn.dot(grad)) * grain_atten;
                let gm = grad_t.len();
                let gm_soft = gm / (1.0 + gm * 4.8);
                if gm > 1e-6 {
                    grad_t *= gm_soft / gm;
                }
                if let Some(perturbed) = (sn - grad_t).try_normalize() {
                    if perturbed.dot(gn) > 0.03 {
                        sn = perturbed;
                    }
                }
                let tok = (gm_soft * gm_soft * 0.24).min(0.14);
                roughness = (roughness * roughness + tok).sqrt().clamp(0.02, 1.0);
                if bounce > 0 {
                    let slope_sigma = det.bump_amplitude * det.grain_scale * 0.42 * grain_atten;
                    let var = (slope_sigma * slope_sigma).min(0.06);
                    roughness = (roughness * roughness + var).sqrt().clamp(0.02, 1.0);
                }
            }

            if det.smudge_roughness > 1e-4 {
                let sc_sm = det.smudge_scale.max(1.0);
                let n_broad = eval_value_fbm3(pos * sc_sm, 3, 0x6A09_E667);
                let n_oil = eval_value_fbm3(
                    pos * (sc_sm * 2.35) + Vec3::new(7.1, -4.3, 2.9),
                    2,
                    0x243F_6A88,
                );
                let mottle = (n_broad * 0.65 + n_oil * 0.35 - 0.5) * 2.0;
                let w_sm = (1.0 - 0.78 * foil_cover) * (1.0 - 0.75 * chip_mask);
                roughness =
                    (roughness + mottle * det.smudge_roughness * 1.25 * w_sm).clamp(0.02, 1.0);
                let oil_dark = (-mottle).clamp(0.0, 1.0)
                    * (det.smudge_roughness * 1.4).min(0.24)
                    * w_sm;
                let dry_lift = mottle.clamp(0.0, 1.0)
                    * (det.smudge_roughness * 0.35).min(0.06)
                    * w_sm;
                base_color =
                    base_color * (1.0 - oil_dark) + Vec3::new(0.0045, 0.0044, 0.0042) * dry_lift;
                if let Some((cw, cr)) = coat_override {
                    coat_override = Some((cw, (cr + mottle * 0.045).clamp(0.03, 0.35)));
                }
            }

            // #3a: Mérillou dual-scale V-groove + ploughed-burr hairline micro-scratches
            if bounce == 0 && det.scratches > 1e-4 {
                let (scr_grad, scr_cut, scr_burr) =
                    eval_merillou_scratches(pos, sn, det.scratches, det.scratch_depth);
                if scr_cut > 1e-4 || scr_burr > 1e-4 {
                    let gt = scr_grad - sn * sn.dot(scr_grad);
                    if let Some(pn) = (sn - gt).try_normalize() {
                        if pn.dot(gn) > 0.04 {
                            sn = pn;
                        }
                    }
                    if is_metal_sub && foil_cover < 0.5 {
                        let score_m = (scr_cut * 0.12).clamp(0.0, 0.18);
                        let alloy = Vec3::from_array(det.wear_color);
                        base_color = base_color.lerp(alloy, score_m);
                        metalness = (metalness + 0.35 * score_m).min(0.95);
                        roughness = (roughness - 0.07 * scr_burr).clamp(0.05, 1.0);
                    } else {
                        let scuff = (scr_cut * 0.10).clamp(0.0, 0.16);
                        let pale = (base_color + Vec3::splat(0.025)).min(Vec3::splat(0.45));
                        base_color = base_color.lerp(pale, scuff);
                        roughness = (roughness + 0.06 * scuff).min(0.92);
                    }
                    micro_ao *= 1.0 - 0.18 * scr_cut;
                }
            }

            // #3b: Hsu-Wong sheltered upward-facing settled matte dust
            if det.dust > 1e-4 {
                let cos_up = sn.z.max(0.0);
                if cos_up > 0.14 {
                    let ut = ((cos_up - 0.14) / 0.56).clamp(0.0, 1.0);
                    let upward = ut * ut * (3.0 - 2.0 * ut);
                    let n_dust = 0.25 + 0.75 * eval_value_fbm3(pos * 135.0, 3, 0x9B05_688C);
                    let shelter = ((1.0 - baked_ao).max(0.0) * 0.90
                        + concavity_val * 1.35
                        + joint_prox * 0.85)
                        .clamp(0.0, 1.0);
                    let wipe = (1.0 - 0.85 * chip_mask) * (1.0 - 0.82 * decal_cover);
                    let dust_m = (det.dust * upward * shelter * n_dust * wipe).clamp(0.0, 0.72);
                    if dust_m > 1e-3 {
                        let d_col = Vec3::from_array(det.dust_color);
                        base_color = base_color.lerp(d_col, 0.58 * dust_m);
                        roughness += (0.88 - roughness) * (0.70 * dust_m);
                        metalness *= 1.0 - 0.65 * dust_m;
                        if let Some((cw, cr)) = coat_override {
                            coat_override = Some((cw * (1.0 - 0.55 * dust_m), cr));
                        }
                        dust_sheen = dust_m;
                    }
                }
            }
        }

        let mut flags = p.flags;
        let mut trans_color = Vec3::from_array(p.transmission_color);
        let mut ior = p.specular_ior;
        let mut dispersion = p.transmission_dispersion;
        let (mut coat, coat_rough_val) =
            coat_override.unwrap_or((p.coat_weight, p.coat_roughness));
        if dust_sheen > 1e-3 && coat_override.is_none() {
            coat *= 1.0 - 0.55 * dust_sheen;
        }
        let mut fuzz_w = p.fuzz_weight;
        let mut fuzz_col = Vec3::from_array(p.fuzz_color);
        let mut fuzz_rgh = p.fuzz_roughness;
        if dust_sheen > 1e-3 {
            fuzz_w = fuzz_w.max(0.32 * dust_sheen);
            if p.fuzz_weight <= 1e-4 {
                fuzz_col = (Vec3::from_array(det.dust_color) * 1.35).clamp(0.0, 1.0);
                fuzz_rgh = 0.72;
            }
            flags |= LOBE_FUZZ;
        }
        if !mat.svm.is_empty() {
            let mut surface = jolteon_ir::shader::ShaderSurface {
                base: base_color,
                rough: roughness,
                metallic: metalness,
                emission,
                trans_color,
                ior,
                dispersion,
                coat,
            };
            surface.shade(&mat.svm, pos, sn, uv_x);
            base_color = surface.base;
            roughness = surface.rough;
            metalness = surface.metallic;
            emission = surface.emission;
            trans_color = surface.trans_color;
            ior = surface.ior;
            dispersion = surface.dispersion;
            coat = surface.coat;
            flags &= !(LOBE_METAL | LOBE_EMISSION | LOBE_COAT);
            if emission.max_elem() > 1e-5 {
                flags |= LOBE_EMISSION;
            }
        }
        let onb = if fast_rt {
            Onb {
                t: Vec3::X,
                b: Vec3::Y,
                n: sn,
            }
        } else {
            let mut o = Onb::from_normal(sn);
            if p.specular_anisotropy.abs() > 1e-3 || (flags & LOBE_HAIR) != 0 {
                let t_raw = Vec3::new(tangent[0], tangent[1], tangent[2]);
                let t0 = (t_raw - sn * sn.dot(t_raw)).try_normalize().unwrap_or(o.t);
                let b0 = sn.cross(t0).normalize();
                let rot = if (flags & LOBE_HAIR) != 0 { 0.0 } else { p.specular_rotation * TAU };
                let (sr, cr) = rot.sin_cos();
                o.t = (t0 * cr + b0 * sr).normalize();
                o.b = sn.cross(o.t).normalize();
            }
            o
        };

        if coat > 1e-4 && (flags & LOBE_HAIR) == 0 {
            flags |= LOBE_COAT;
            if !fast_rt && coat_rough_val > 1e-3 {
                let r2 = roughness * roughness;
                let cr2 = coat_rough_val * coat_rough_val;
                roughness = (r2 * r2 + 0.18 * coat.clamp(0.0, 1.0) * cr2 * cr2)
                    .sqrt()
                    .sqrt();
            }
        } else {
            flags &= !LOBE_COAT;
        }
        if metalness > 1e-4 {
            flags |= LOBE_METAL;
        } else {
            flags &= !LOBE_METAL;
        }

        let r_clamped = roughness.clamp(0.015, 1.0);
        let (alpha_x, alpha_y) = if fast_rt {
            let a = r_clamped * r_clamped;
            (a, a)
        } else {
            let alpha = r_clamped * r_clamped;
            let aspect = (1.0 - 0.9 * p.specular_anisotropy.clamp(-0.99, 0.99)).sqrt();
            (
                (alpha / aspect).clamp(0.0004, 1.0),
                (alpha * aspect).clamp(0.0004, 1.0),
            )
        };

        let base_clamped = base_color.clamp(0.0, 1.0);
        let baked_ao_clamped = baked_ao.clamp(0.05, 1.0);
        let ao_tint = multi_bounce_ao(base_clamped, baked_ao_clamped);

        Self {
            pos,
            geom_n: gn,
            shading_n: sn,
            onb,
            uv: uv_x,
            base_color: base_clamped,
            metalness: metalness.clamp(0.0, 1.0),
            diffuse_roughness: p.base_diffuse_roughness.clamp(0.0, 1.0),
            roughness: r_clamped,
            alpha_x,
            alpha_y,
            ior: ior.clamp(1.01, 3.0),
            specular_color: Vec3::from_array(p.specular_color).clamp(0.0, 1.0),
            specular_weight: p.specular_weight.clamp(0.0, 1.0),
            transmission_weight: p.transmission_weight.clamp(0.0, 1.0),
            diffuse_transmission_weight: p.diffuse_transmission_weight.clamp(0.0, 1.0),
            transmission_color: trans_color.clamp(0.0, 1.0),
            transmission_depth: p.transmission_depth.max(0.0),
            thin_walled: (p.flags & LOBE_THIN_WALLED) != 0,
            dispersion: if p.flags & LOBE_THIN_WALLED == 0 {
                dispersion.max(0.0)
            } else {
                0.0
            },
            coat_weight: coat.clamp(0.0, 1.0),
            coat_roughness: coat_rough_val.clamp(0.015, 1.0),
            coat_ior: p.coat_ior.clamp(1.01, 2.5),
            coat_color: Vec3::from_array(p.coat_color).clamp(0.0, 1.0),
            coat_darkening: if foil_cover > 0.25 {
                p.coat_darkening.max(0.85 * foil_cover).clamp(0.0, 1.0)
            } else {
                p.coat_darkening.clamp(0.0, 1.0)
            },
            fuzz_weight: fuzz_w.clamp(0.0, 1.0),
            fuzz_color: fuzz_col.clamp(0.0, 1.0),
            fuzz_roughness: fuzz_rgh.clamp(0.05, 1.0),
            thin_film_weight: p.thin_film_weight.clamp(0.0, 1.0),
            thin_film_thickness_nm: p.thin_film_thickness_nm.max(0.0),
            thin_film_ior: p.thin_film_ior.clamp(1.01, 3.0),
            sss_weight: p.sss_weight.clamp(0.0, 1.0),
            sss_radius: Vec3::from_array(p.sss_radius).max(Vec3::ZERO),
            sss_anisotropy: p.sss_anisotropy.clamp(-0.9, 0.9),
            sss_walk_active: false,
            emission,
            baked_ao: baked_ao_clamped,
            ao_tint,
            micro_ao: micro_ao.clamp(0.08, 1.0),
            opacity: opacity.clamp(0.0, 1.0),
            flags,
            front_face,
        }
    }

    /// Cycles-style `ensure_valid_reflection` / grazing smooth-normal guard:
    /// prevents interpolated or normal-mapped `shading_n` from pointing away from `wo` on
    /// front-facing hits (eliminates black silhouette fringes on decimated smooth meshes).
    #[inline]
    pub fn clamp_view_normal(&mut self, wo: Vec3) {
        if (self.flags & LOBE_HAIR) != 0 {
            return;
        }
        let nov = self.shading_n.dot(wo);
        if nov < 0.05 {
            // Blend toward geometric normal + small view nudge so shading_n stays safely front-facing
            let target = (self.geom_n + wo * 0.2).normalize();
            let t = ((0.05 - nov) / (target.dot(wo) - nov).max(0.05)).clamp(0.0, 1.0);
            self.shading_n = self.shading_n.lerp(target, t).normalize();
            let prev_t = self.onb.t;
            let mut onb = Onb::from_normal(self.shading_n);
            if let Some(t_ortho) = (prev_t - self.shading_n * self.shading_n.dot(prev_t)).try_normalize() {
                onb.t = t_ortho;
                onb.b = self.shading_n.cross(t_ortho).normalize();
            }
            self.onb = onb;
        }
    }

    /// Effective random-walk subsurface scattering weight `[0, 1]` at this shading point.
    #[inline]
    pub fn effective_sss_weight(&self) -> f32 {
        if self.front_face
            && !self.thin_walled
            && self.metalness < 0.9999
            && self.transmission_weight < 0.9999
            && self.sss_weight > 1e-4
            && self.sss_radius.max_elem() > 1e-6
        {
            self.sss_weight.clamp(0.0, 1.0)
        } else {
            0.0
        }
    }
}

/// Dielectric specular + clearcoat interface transmission `(1 - E_spec(cos_t)) * (1 - E_coat(cos_t))`
/// used at random-walk SSS entry and exit (matches OpenPBR / Kulla-Conty directional albedo LUT).
#[inline]
pub fn sss_interface_transmission(sp: &SurfacePoint, cos_t: f32) -> f32 {
    let c = cos_t.clamp(0.005, 1.0);
    let f0_d = ((sp.ior - 1.0) / (sp.ior + 1.0)).powi(2);
    let ess = ggx_ess(c, sp.roughness);
    let ess5 = ggx_ess_f5(c, sp.roughness);
    let e_avg = ggx_e_avg(sp.roughness);
    let f_avg_d = (f0_d * (20.0 / 21.0) + (1.0 / 21.0)).clamp(0.0, 1.0);
    let f_ms_d = (f_avg_d * f_avg_d * e_avg) / (1.0 - f_avg_d * (1.0 - e_avg)).max(1e-4);
    let e_spec = (sp.specular_weight * (f0_d * ess + (1.0 - f0_d) * ess5 + (1.0 - ess) * f_ms_d))
        .clamp(0.0, 0.995);
    let t_spec = 1.0 - e_spec;
    let t_coat = if (sp.flags & LOBE_COAT) != 0 && sp.coat_weight > 1e-4 {
        let f0_c = ((sp.coat_ior - 1.0) / (sp.coat_ior + 1.0)).powi(2);
        let ess_c = ggx_ess(c, sp.coat_roughness);
        let ess5_c = ggx_ess_f5(c, sp.coat_roughness);
        let e_cavg = ggx_e_avg(sp.coat_roughness);
        let f_avg_c = (f0_c * (20.0 / 21.0) + (1.0 / 21.0)).clamp(0.0, 1.0);
        let f_ms_c = (f_avg_c * f_avg_c * e_cavg) / (1.0 - f_avg_c * (1.0 - e_cavg)).max(1e-4);
        let e_coat = (sp.coat_weight * (f0_c * ess_c + (1.0 - f0_c) * ess5_c + (1.0 - ess_c) * f_ms_c))
            .clamp(0.0, 0.995);
        1.0 - e_coat
    } else {
        1.0
    };
    t_spec * t_coat
}

/// Reciprocal exit normalization `coat_tint / ((1 - A * E_spec_avg) * (1 - E_coat_avg))`
/// ensuring exact continuity with opaque diffuse and white-furnace conservation (`= 1.000`).
#[inline]
pub fn sss_exit_norm_rgb(sp: &SurfacePoint) -> Vec3 {
    let f0_d = ((sp.ior - 1.0) / (sp.ior + 1.0)).powi(2);
    let e_avg = ggx_e_avg(sp.roughness);
    let e5_avg = ggx_e_f5_avg(sp.roughness);
    let f_avg_d = (f0_d * (20.0 / 21.0) + (1.0 / 21.0)).clamp(0.0, 1.0);
    let f_ms_d = (f_avg_d * f_avg_d * e_avg) / (1.0 - f_avg_d * (1.0 - e_avg)).max(1e-4);
    let e_spec_avg = (sp.specular_weight * (f0_d * e_avg + (1.0 - f0_d) * e5_avg + (1.0 - e_avg) * f_ms_d))
        .clamp(0.0, 0.995);
    let (coat_denom, coat_tint) = if (sp.flags & LOBE_COAT) != 0 && sp.coat_weight > 1e-4 {
        let f0_c = ((sp.coat_ior - 1.0) / (sp.coat_ior + 1.0)).powi(2);
        let e_cavg = ggx_e_avg(sp.coat_roughness);
        let e5_cavg = ggx_e_f5_avg(sp.coat_roughness);
        let f_avg_c = (f0_c * (20.0 / 21.0) + (1.0 / 21.0)).clamp(0.0, 1.0);
        let f_ms_c = (f_avg_c * f_avg_c * e_cavg) / (1.0 - f_avg_c * (1.0 - e_cavg)).max(1e-4);
        let e_coat_avg = (sp.coat_weight * (f0_c * e_cavg + (1.0 - f0_c) * e5_cavg + (1.0 - e_cavg) * f_ms_c))
            .clamp(0.0, 0.995);
        ((1.0 - e_coat_avg).max(1e-4), Vec3::ONE.lerp(sp.coat_color, sp.coat_weight))
    } else {
        (1.0, Vec3::ONE)
    };
    let alb = sp.base_color.clamp(0.0, 1.0);
    Vec3::new(
        coat_tint.x / ((1.0 - alb.x * e_spec_avg).max(1e-4) * coat_denom),
        coat_tint.y / ((1.0 - alb.y * e_spec_avg).max(1e-4) * coat_denom),
        coat_tint.z / ((1.0 - alb.z * e_spec_avg).max(1e-4) * coat_denom),
    )
}

/// 32×32 runtime-generated GGX directional albedo `E_ss(cos_theta, roughness)`,
/// Schlick-5th-power split-sum integral `E_ss5(cos_theta, roughness)`, and their hemispherical
/// averages `E_avg(roughness)` / `E_5avg(roughness)` (<0.3 ms once at init across cores, 0 KB binary!).
const LUT_N: usize = 32;

struct EssLut {
    ess: Box<[f32; LUT_N * LUT_N]>,
    ess_f5: Box<[f32; LUT_N * LUT_N]>,
    e_avg: [f32; LUT_N],
    e_f5_avg: [f32; LUT_N],
}

static ESS_LUT: OnceLock<EssLut> = OnceLock::new();

fn ess_lut() -> &'static EssLut {
    ESS_LUT.get_or_init(|| {
        let mut ess = Box::new([1.0f32; LUT_N * LUT_N]);
        let mut ess_f5 = Box::new([0.0f32; LUT_N * LUT_N]);
        let mut e_avg = [1.0f32; LUT_N];
        let mut e_f5_avg = [0.0f32; LUT_N];
        let ess_ptr = ess.as_mut_ptr() as usize;
        let ess5_ptr = ess_f5.as_mut_ptr() as usize;
        let eavg_ptr = e_avg.as_mut_ptr() as usize;
        let ef5avg_ptr = e_f5_avg.as_mut_ptr() as usize;

        crate::sampler::parallel_for_chunks(LUT_N, |ir| {
            let r = ((ir as f32 + 0.5) / LUT_N as f32).max(0.015);
            let alpha = r * r;
            let mut avg_acc = 0.0f32;
            let mut avg5_acc = 0.0f32;
            let mut w_acc = 0.0f32;
            let ess_row = unsafe { std::slice::from_raw_parts_mut((ess_ptr as *mut f32).add(ir * LUT_N), LUT_N) };
            let ess5_row = unsafe { std::slice::from_raw_parts_mut((ess5_ptr as *mut f32).add(ir * LUT_N), LUT_N) };
            for ic in 0..LUT_N {
                let nov = ((ic as f32 + 0.5) / LUT_N as f32).clamp(0.005, 1.0);
                let wo = Vec3::new((1.0 - nov * nov).max(0.0).sqrt(), 0.0, nov);
                let mut sum = 0.0f32;
                let mut sum5 = 0.0f32;
                const N: u32 = 64;
                for i in 0..N {
                    let u1 = (i as f32 + 0.5) / N as f32;
                    let u2 = (i.reverse_bits() as f32) * 2.328_306_4e-10;
                    let h = sample_ggx_vndf(wo, alpha, alpha, Vec2::new(u1, u2));
                    let wi = (-wo).reflect(h);
                    if wi.z > 0.0 {
                        let g = ggx_g2_over_g1(wo, wi, alpha, alpha);
                        let om = (1.0 - wo.dot(h).clamp(0.0, 1.0)).max(0.0);
                        let om5 = om * om * om * om * om;
                        sum += g;
                        sum5 += g * om5;
                    }
                }
                // Quantize to 1/4096 so arm64/x86_64/wasm32 libm sin_cos ULP differences yield bit-identical LUTs
                let q = |v: f32| (v * 4096.0).round() * (1.0 / 4096.0);
                let e = q((sum / N as f32).clamp(0.02, 1.0));
                let e5 = q((sum5 / N as f32).clamp(0.0, e));
                ess_row[ic] = e;
                ess5_row[ic] = e5;
                // Midpoint quadrature of 2 * \int_0^1 E(mu) mu dmu
                avg_acc += e * nov;
                avg5_acc += e5 * nov;
                w_acc += nov;
            }
            let q = |v: f32| (v * 4096.0).round() * (1.0 / 4096.0);
            let ea = q((avg_acc / w_acc).clamp(0.02, 1.0));
            let e5a = q((avg5_acc / w_acc).clamp(0.0, ea));
            unsafe {
                *(eavg_ptr as *mut f32).add(ir) = ea;
                *(ef5avg_ptr as *mut f32).add(ir) = e5a;
            }
        });
        EssLut { ess, ess_f5, e_avg, e_f5_avg }
    })
}

#[inline]
fn sample_lut_2d(d: &[f32; LUT_N * LUT_N], cos_theta: f32, roughness: f32) -> f32 {
    let max_idx = (LUT_N - 1) as f32;
    let u = (cos_theta.clamp(0.0, 1.0) * LUT_N as f32 - 0.5).clamp(0.0, max_idx);
    let v = (roughness.clamp(0.0, 1.0) * LUT_N as f32 - 0.5).clamp(0.0, max_idx);
    let x0 = (u as usize).min(LUT_N - 2);
    let y0 = (v as usize).min(LUT_N - 2);
    let tx = u - x0 as f32;
    let ty = v - y0 as f32;
    let a = d[y0 * LUT_N + x0] * (1.0 - tx) + d[y0 * LUT_N + x0 + 1] * tx;
    let b = d[(y0 + 1) * LUT_N + x0] * (1.0 - tx) + d[(y0 + 1) * LUT_N + x0 + 1] * tx;
    a * (1.0 - ty) + b * ty
}

#[inline]
fn sample_lut_1d(d: &[f32; LUT_N], roughness: f32) -> f32 {
    let max_idx = (LUT_N - 1) as f32;
    let v = (roughness.clamp(0.0, 1.0) * LUT_N as f32 - 0.5).clamp(0.0, max_idx);
    let y0 = (v as usize).min(LUT_N - 2);
    let ty = v - y0 as f32;
    d[y0] * (1.0 - ty) + d[y0 + 1] * ty
}

pub fn ggx_ess(cos_theta: f32, roughness: f32) -> f32 {
    sample_lut_2d(&ess_lut().ess, cos_theta, roughness)
}

pub fn ggx_ess_f5(cos_theta: f32, roughness: f32) -> f32 {
    sample_lut_2d(&ess_lut().ess_f5, cos_theta, roughness)
}

pub fn ggx_e_avg(roughness: f32) -> f32 {
    sample_lut_1d(&ess_lut().e_avg, roughness)
}

pub fn ggx_e_f5_avg(roughness: f32) -> f32 {
    sample_lut_1d(&ess_lut().e_f5_avg, roughness)
}

/// Exact dielectric Fresnel reflectance (unpolarized).
#[inline(always)]
pub fn fresnel_dielectric(mut cos_i: f32, eta_i: f32, eta_t: f32) -> f32 {
    cos_i = cos_i.clamp(-1.0, 1.0);
    let (ei, et, ci) = if cos_i < 0.0 { (eta_t, eta_i, -cos_i) } else { (eta_i, eta_t, cos_i) };
    let sin_i2 = (1.0 - ci * ci).max(0.0);
    let eta = ei / et;
    let sin_t2 = eta * eta * sin_i2;
    if sin_t2 >= 1.0 { return 1.0; }
    let ct = (1.0 - sin_t2).max(0.0).sqrt();
    let r_parl = (et * ci - ei * ct) / (et * ci + ei * ct);
    let r_perp = (ei * ci - et * ct) / (ei * ci + et * ct);
    0.5 * (r_parl * r_parl + r_perp * r_perp)
}

/// Hoffman (2019) / OpenPBR F82-Tint conductor Fresnel (`F0 = base_color`, `F82 = specular_color`).
#[inline(always)]
pub fn fresnel_f82_tint(cos_theta: f32, f0: Vec3, f82_tint: Vec3) -> Vec3 {
    const MU_BAR: f32 = 1.0 / 7.0;
    let mu = cos_theta.clamp(0.0, 1.0);
    let om = 1.0 - mu;
    let om5 = om * om * om * om * om;
    let schlick = f0 + (Vec3::ONE - f0) * om5;
    let om_bar = 1.0 - MU_BAR;
    let om_bar5 = om_bar * om_bar * om_bar * om_bar * om_bar;
    let schlick_bar = f0 + (Vec3::ONE - f0) * om_bar5;
    let b = (schlick_bar * (Vec3::ONE - f82_tint)) * (1.0 / (MU_BAR * om_bar5 * om_bar));
    (schlick - b * (mu * om5 * om)).clamp(0.0, 1.0)
}

/// Belcour & Barla (SIGGRAPH 2017) analytical thin-film iridescence reflectance modulation (0 KB LUT).
pub fn eval_thin_film_iridescence(cos_theta: f32, thickness_nm: f32, film_ior: f32, base_f0: Vec3) -> Vec3 {
    let sin_t2 = (1.0 - cos_theta * cos_theta).max(0.0) / (film_ior * film_ior);
    let cos_t = (1.0 - sin_t2).max(0.0).sqrt();
    let opd = 2.0 * film_ior * thickness_nm * cos_t; // optical path difference in nm
    // 3 CIE-aligned sensitivity wavelengths (R=610nm, G=540nm, B=460nm)
    let r12 = ((1.0 - film_ior) / (1.0 + film_ior)).powi(2);
    let mut out = [0.0f32; 3];
    let lambdas = [610.0f32, 540.0, 460.0];
    let f0_a = base_f0.to_array();
    for c in 0..3 {
        let phase = TAU * opd / lambdas[c] + PI;
        let r23 = f0_a[c].clamp(0.01, 0.99);
        let r123 = (r12 * r23).sqrt();
        let num = r12 + r23 + 2.0 * r123 * phase.cos();
        let den = 1.0 + r12 * r23 + 2.0 * r123 * phase.cos();
        out[c] = (num / den.max(1e-5)).clamp(0.0, 1.0);
    }
    Vec3::from_array(out)
}

/// Portsmouth, Kutz & Hill (JCGT 2025) Energy-Preserving Oren-Nayar (EON) rough diffuse BRDF.
/// Strictly reciprocal and passes white-furnace test with 0 KB LUTs.
#[inline]
pub fn eval_eon_diffuse(albedo: Vec3, roughness: f32, wi: Vec3, wo: Vec3) -> Vec3 {
    let r = roughness.clamp(0.0, 1.0);
    if r < 1e-4 {
        return albedo * INV_PI;
    }
    let mu_i = wi.z.clamp(1e-5, 1.0);
    let mu_o = wo.z.clamp(1e-5, 1.0);
    const C1: f32 = 0.5 - 2.0 / (3.0 * PI);
    const C2: f32 = 2.0 / 3.0 - 28.0 / (15.0 * PI);
    let af = 1.0 / (1.0 + C1 * r);
    let bf = r * af;

    // dot(wi, wo) - mu_i * mu_o == wi.x * wo.x + wi.y * wo.y
    let s = wi.x * wo.x + wi.y * wo.y;
    let t = if s > 0.0 { 1.0 / mu_i.max(mu_o) } else { 1.0 };
    let f_ss = INV_PI * af * (1.0 + r * s * t);

    let g_fn = |mu: f32| {
        let g1 = 0.0571085289;
        let g2 = 0.491881867;
        let g3 = -0.332181442;
        let g4 = 0.0714429953;
        let x = (1.0 - mu).clamp(0.0, 1.0);
        x * (g1 + x * (g2 + x * (g3 + x * g4)))
    };
    let e_i = af + bf * g_fn(mu_i);
    let e_o = af + bf * g_fn(mu_o);
    let e_avg = af + C2 * bf;

    let ms_num = (1.0 - e_i).max(0.0) * (1.0 - e_o).max(0.0);
    let ms_den = (1.0 - e_avg).max(1e-5);
    let ms_factor = e_avg * INV_PI * (ms_num / ms_den);

    let denom_r = (1.0 - albedo.x * (1.0 - e_avg)).max(1e-4);
    let denom_g = (1.0 - albedo.y * (1.0 - e_avg)).max(1e-4);
    let denom_b = (1.0 - albedo.z * (1.0 - e_avg)).max(1e-4);
    Vec3::new(
        albedo.x * f_ss + (albedo.x * albedo.x / denom_r) * ms_factor,
        albedo.y * f_ss + (albedo.y * albedo.y / denom_g) * ms_factor,
        albedo.z * f_ss + (albedo.z * albedo.z / denom_b) * ms_factor,
    )
}

#[inline(always)]
pub fn ggx_d(h: Vec3, ax: f32, ay: f32) -> f32 {
    let e = (h.x * h.x) / (ax * ax) + (h.y * h.y) / (ay * ay) + h.z * h.z;
    1.0 / (PI * ax * ay * e * e).max(1e-12)
}

#[inline(always)]
pub fn ggx_lambda(w: Vec3, ax: f32, ay: f32) -> f32 {
    let az = w.z.abs().max(1e-6);
    let t2 = (w.x * ax * w.x * ax + w.y * ay * w.y * ay) / (az * az);
    0.5 * ((1.0 + t2).sqrt() - 1.0)
}

#[inline(always)]
pub fn ggx_g1(w: Vec3, ax: f32, ay: f32) -> f32 {
    1.0 / (1.0 + ggx_lambda(w, ax, ay))
}

#[inline(always)]
pub fn ggx_g2(wo: Vec3, wi: Vec3, ax: f32, ay: f32) -> f32 {
    1.0 / (1.0 + ggx_lambda(wo, ax, ay) + ggx_lambda(wi, ax, ay))
}

#[inline(always)]
pub fn ggx_g2_over_g1(wo: Vec3, wi: Vec3, ax: f32, ay: f32) -> f32 {
    let lo = ggx_lambda(wo, ax, ay);
    let li = ggx_lambda(wi, ax, ay);
    (1.0 + lo) / (1.0 + lo + li)
}

/// Dupuy & Benyoub (2023) Bounded Spherical-Cap GGX VNDF sampling in local Z-up space.
pub fn sample_ggx_vndf(wo: Vec3, ax: f32, ay: f32, u: Vec2) -> Vec3 {
    let v = Vec3::new(wo.x * ax, wo.y * ay, wo.z.max(1e-5)).normalize();
    let phi = TAU * u.x;
    let z = (1.0 - u.y) * (1.0 + v.z) - v.z;
    let sin_t = (1.0 - z * z).max(0.0).sqrt();
    let c = Vec3::new(sin_t * phi.cos(), sin_t * phi.sin(), z);
    let h_std = c + v;
    Vec3::new(h_std.x * ax, h_std.y * ay, h_std.z.max(1e-5)).normalize()
}

/// Evaluate complete OpenPBR v1.1.2 BRDF `f(wo, wi)` in world space (returns `f`, NOT multiplied by cos_theta).
///
/// For `wi` on the far side of the surface it returns the rough transmission BTDF (zero for
/// smooth glass, which `sample_bsdf` reports as a delta lobe).
pub fn eval_bsdf(sp: &SurfacePoint, wo_w: Vec3, wi_w: Vec3) -> Vec3 {
    let wo = sp.onb.to_local(wo_w);
    let wi = sp.onb.to_local(wi_w);
    if wo.z > 1e-5 && wi.z < -1e-5 {
        let mut out = eval_rough_transmission(sp, wo, wi).map_or(Vec3::ZERO, |t| t.f);
        let dt = sp.diffuse_transmission_weight;
        let opaque_w = 1.0 - sp.transmission_weight;
        if dt > 1e-4 && sp.metalness < 0.9999 && opaque_w > 1e-4 {
            let f0_d = ((sp.ior - 1.0) / (sp.ior + 1.0)).powi(2);
            let ess_o = ggx_ess(wo.z, sp.roughness);
            let ess5_o = ggx_ess_f5(wo.z, sp.roughness);
            let e_avg = ggx_e_avg(sp.roughness);
            let f_avg_d = (f0_d * (20.0 / 21.0) + (1.0 / 21.0)).clamp(0.0, 1.0);
            let f_ms_d = (f_avg_d * f_avg_d * e_avg) / (1.0 - f_avg_d * (1.0 - e_avg)).max(1e-4);
            let e_spec_o = (sp.specular_weight * (f0_d * ess_o + (1.0 - f0_d) * ess5_o + (1.0 - ess_o) * f_ms_d)).clamp(0.0, 0.995);
            let ess_i = ggx_ess(-wi.z, sp.roughness);
            let ess5_i = ggx_ess_f5(-wi.z, sp.roughness);
            let e5_avg = ggx_e_f5_avg(sp.roughness);
            let e_spec_i = (sp.specular_weight * (f0_d * ess_i + (1.0 - f0_d) * ess5_i + (1.0 - ess_i) * f_ms_d)).clamp(0.0, 0.995);
            let e_spec_avg = (sp.specular_weight * (f0_d * e_avg + (1.0 - f0_d) * e5_avg + (1.0 - e_avg) * f_ms_d)).clamp(0.0, 0.995);
            let t_sub = ((1.0 - e_spec_o) * (1.0 - e_spec_i)) / (1.0 - e_spec_avg).max(1e-4);
            let coat_t = if (sp.flags & LOBE_COAT) != 0 && sp.coat_weight > 1e-4 {
                1.0 - (sp.coat_weight * fresnel_dielectric(wo.z, 1.0, sp.coat_ior)).clamp(0.0, 0.95)
            } else {
                1.0
            };
            out += sp.base_color * ((1.0 - sp.metalness) * opaque_w * dt * t_sub * coat_t * INV_PI);
        }
        return out;
    }
    if wo.z <= 1e-5 || wi.z <= 1e-5 {
        return Vec3::ZERO;
    }

    let h = (wo + wi).normalize();
    let vo_h = wo.dot(h).clamp(1e-5, 1.0);
    let d_ggx = ggx_d(h, sp.alpha_x, sp.alpha_y);
    let g2 = ggx_g2(wo, wi, sp.alpha_x, sp.alpha_y);
    let denom = (4.0 * wo.z * wi.z).max(1e-6);

    // Strictly reciprocal Kulla-Conty (2017) multiple-scattering GGX kernel
    let ess_o = ggx_ess(wo.z, sp.roughness);
    let ess_i = ggx_ess(wi.z, sp.roughness);
    let e_avg = ggx_e_avg(sp.roughness);
    let kc_denom = (PI * (1.0 - e_avg)).max(1e-5);
    let f_ms_geom = if e_avg < 0.9995 {
        ((1.0 - ess_o).max(0.0) * (1.0 - ess_i).max(0.0)) / kc_denom
    } else {
        0.0
    };

    // 1. Metallic conductor lobe (F82-Tint + strictly reciprocal Kulla-Conty MS-GGX + optional Thin-Film)
    let mut f_metal = Vec3::ZERO;
    if (sp.flags & LOBE_METAL) != 0 || sp.metalness > 1e-4 {
        let mut fm = fresnel_f82_tint(vo_h, sp.base_color, sp.specular_color);
        if (sp.flags & LOBE_THIN_FILM) != 0 && sp.thin_film_weight > 1e-4 {
            let irid = eval_thin_film_iridescence(vo_h, sp.thin_film_thickness_nm, sp.thin_film_ior, sp.base_color);
            fm = fm.lerp(irid, sp.thin_film_weight);
        }
        // Hemispherical average conductor Fresnel (exact for Schlick; matches white F0=1 -> F_avg=1)
        let f_avg = (sp.base_color * (20.0 / 21.0) + Vec3::splat(1.0 / 21.0)).clamp(0.0, 1.0);
        let f_ms_col = Vec3::new(
            (f_avg.x * f_avg.x * e_avg) / (1.0 - f_avg.x * (1.0 - e_avg)).max(1e-4),
            (f_avg.y * f_avg.y * e_avg) / (1.0 - f_avg.y * (1.0 - e_avg)).max(1e-4),
            (f_avg.z * f_avg.z * e_avg) / (1.0 - f_avg.z * (1.0 - e_avg)).max(1e-4),
        );
        f_metal = if sp.flags & jolteon_ir::LOBE_MIXED_GLOSSY != 0 {
            sp.specular_color * (d_ggx * g2 / denom)
        } else if sp.flags & jolteon_ir::LOBE_GLOSSY_TINT != 0 {
            sp.base_color * (d_ggx * g2 / denom)
        } else {
            fm * (d_ggx * g2 / denom) + f_ms_col * f_ms_geom
        };
    }

    // 2. Dielectric base (glossy specular + Kulla-Conty MS + reciprocal energy-conserving EON diffuse slab)
    let mut f_diel_spec = Vec3::ZERO;
    let mut f_diel_diff = Vec3::ZERO;
    if sp.metalness < 0.9999 {
        let f0_d = ((sp.ior - 1.0) / (sp.ior + 1.0)).powi(2);
        let om_vh = (1.0 - vo_h).clamp(0.0, 1.0);
        let om_vh5 = om_vh * om_vh * om_vh * om_vh * om_vh;
        // For opaque dielectrics, Schlick matches the exact (E_ss, E_ss5) split-sum energy LUT to <0.001;
        // for transmissive dielectrics (glass), use exact unpolarized Fresnel so R + T === 1.000 identically.
        let f_diel_h = if sp.transmission_weight > 1e-4 {
            fresnel_dielectric(vo_h, 1.0, sp.ior)
        } else {
            f0_d + (1.0 - f0_d) * om_vh5
        };
        let mut f_spec = Vec3::splat(f_diel_h) * sp.specular_weight * sp.specular_color;
        if (sp.flags & LOBE_THIN_FILM) != 0 && sp.thin_film_weight > 1e-4 {
            let irid = eval_thin_film_iridescence(vo_h, sp.thin_film_thickness_nm, sp.thin_film_ior, Vec3::splat(f0_d));
            f_spec = f_spec.lerp(irid * sp.specular_weight, sp.thin_film_weight);
        }
        // Exact hemispherical average of Schlick Fresnel: (20/21)*F0 + (1/21)
        let f_avg_d = (f0_d * (20.0 / 21.0) + (1.0 / 21.0)).clamp(0.0, 1.0);
        let f_ms_d = (f_avg_d * f_avg_d * e_avg) / (1.0 - f_avg_d * (1.0 - e_avg)).max(1e-4);
        f_diel_spec = f_spec * (d_ggx * g2 / denom)
            + sp.specular_color * (sp.specular_weight * f_ms_d * f_ms_geom);

        let opaque_w = 1.0 - sp.transmission_weight;
        if opaque_w > 1e-4 {
            // Exact reciprocal dielectric specular directional albedo via split-sum LUT
            let ess5_o = ggx_ess_f5(wo.z, sp.roughness);
            let ess5_i = ggx_ess_f5(wi.z, sp.roughness);
            let e5_avg = ggx_e_f5_avg(sp.roughness);
            let e_spec_o = (sp.specular_weight * (f0_d * ess_o + (1.0 - f0_d) * ess5_o + (1.0 - ess_o) * f_ms_d)).clamp(0.0, 0.995);
            let e_spec_i = (sp.specular_weight * (f0_d * ess_i + (1.0 - f0_d) * ess5_i + (1.0 - ess_i) * f_ms_d)).clamp(0.0, 0.995);
            let e_spec_avg = (sp.specular_weight * (f0_d * e_avg + (1.0 - f0_d) * e5_avg + (1.0 - e_avg) * f_ms_d)).clamp(0.0, 0.995);
            let num = (1.0 - e_spec_o) * (1.0 - e_spec_i);
            let t_sub = Vec3::new(
                num / (1.0 - sp.base_color.x * e_spec_avg).max(1e-4),
                num / (1.0 - sp.base_color.y * e_spec_avg).max(1e-4),
                num / (1.0 - sp.base_color.z * e_spec_avg).max(1e-4),
            );
            let sss_sub = if sp.sss_walk_active { sp.effective_sss_weight() } else { 0.0 };
            f_diel_diff = eval_eon_diffuse(sp.base_color, sp.diffuse_roughness, wi, wo)
                * t_sub
                * (opaque_w * (1.0 - sp.diffuse_transmission_weight) * (1.0 - sss_sub));
        }
    }

    let mut f_spec_total = f_diel_spec * (1.0 - sp.metalness) + f_metal * sp.metalness;
    let mut f_diff_total = f_diel_diff * (1.0 - sp.metalness);

    // 3. Clearcoat layer + strictly reciprocal Kulla-Conty MS + OpenPBR coat darkening
    if (sp.flags & LOBE_COAT) != 0 && sp.coat_weight > 1e-4 {
        let ca = sp.coat_roughness * sp.coat_roughness;
        let dc = ggx_d(h, ca, ca);
        let gc = ggx_g2(wo, wi, ca, ca);
        let f0_c = ((sp.coat_ior - 1.0) / (sp.coat_ior + 1.0)).powi(2);
        let om_vh = (1.0 - vo_h).clamp(0.0, 1.0);
        let om_vh5 = om_vh * om_vh * om_vh * om_vh * om_vh;
        let fc = (f0_c + (1.0 - f0_c) * om_vh5) * sp.coat_weight;
        let ess_co = ggx_ess(wo.z, sp.coat_roughness);
        let ess_ci = ggx_ess(wi.z, sp.coat_roughness);
        let ess5_co = ggx_ess_f5(wo.z, sp.coat_roughness);
        let ess5_ci = ggx_ess_f5(wi.z, sp.coat_roughness);
        let e_cavg = ggx_e_avg(sp.coat_roughness);
        let e5_cavg = ggx_e_f5_avg(sp.coat_roughness);
        let f_avg_c = (f0_c * (20.0 / 21.0) + (1.0 / 21.0)).clamp(0.0, 1.0);
        let f_ms_c = (f_avg_c * f_avg_c * e_cavg) / (1.0 - f_avg_c * (1.0 - e_cavg)).max(1e-4);
        let kc_c = if e_cavg < 0.9995 {
            ((1.0 - ess_co).max(0.0) * (1.0 - ess_ci).max(0.0)) / (PI * (1.0 - e_cavg)).max(1e-5)
        } else {
            0.0
        };
        let coat_lobe = Vec3::splat(fc * dc * gc / denom + sp.coat_weight * f_ms_c * kc_c);
        let e_coat_o = (sp.coat_weight * (f0_c * ess_co + (1.0 - f0_c) * ess5_co + (1.0 - ess_co) * f_ms_c)).clamp(0.0, 0.995);
        let e_coat_i = (sp.coat_weight * (f0_c * ess_ci + (1.0 - f0_c) * ess5_ci + (1.0 - ess_ci) * f_ms_c)).clamp(0.0, 0.995);
        let e_coat_avg = (sp.coat_weight * (f0_c * e_cavg + (1.0 - f0_c) * e5_cavg + (1.0 - e_cavg) * f_ms_c)).clamp(0.0, 0.995);
        // Specular substrate uses symmetric `1 - max(E_o, E_i)` (exact at mirror peak, strictly <= 1);
        // Diffuse substrate uses exact reciprocal slab factor `(1 - E_o)(1 - E_i) / (1 - E_avg)`.
        let coat_trans_spec = 1.0 - e_coat_o.max(e_coat_i);
        let coat_trans_diff = (1.0 - e_coat_o) * (1.0 - e_coat_i) / (1.0 - e_coat_avg).max(1e-4);
        let coat_tint = Vec3::ONE.lerp(sp.coat_color, sp.coat_weight);
        // #5: ASWF OpenPBR v1.1.2 §6.3 per-channel RGB internal TIR coat darkening (`deltaDark`)
        let kr = 1.0 - (1.0 - fresnel_dielectric(0.5, 1.0, sp.coat_ior)) / (sp.coat_ior * sp.coat_ior);
        let alb = sp.base_color.clamp(0.0, 1.0);
        let dark_rgb = Vec3::new(
            (1.0 - kr) / (1.0 - alb.x * kr).max(1e-4),
            (1.0 - kr) / (1.0 - alb.y * kr).max(1e-4),
            (1.0 - kr) / (1.0 - alb.z * kr).max(1e-4),
        );
        let dark_w = sp.coat_darkening * sp.coat_weight;
        let dark_diff = Vec3::ONE + (dark_rgb - Vec3::ONE) * dark_w;
        let dark_spec = Vec3::ONE + (dark_rgb - Vec3::ONE) * (dark_w * (1.0 - 0.65 * sp.metalness));
        f_spec_total = f_spec_total * coat_tint * dark_spec * coat_trans_spec + coat_lobe;
        f_diff_total = f_diff_total * coat_tint * dark_diff * coat_trans_diff;
    }

    let mut f_base = f_spec_total + f_diff_total;

    // 4. Cloth / Dust Sheen (strictly reciprocal Zeltner/OpenPBR albedo-scaled grazing Charlie lobe)
    if (sp.flags & LOBE_FUZZ) != 0 && sp.fuzz_weight > 1e-4 {
        if sp.flags & jolteon_ir::LOBE_ASHIKHMIN_VELVET != 0 {
            // Ashikhmin's inverted Gaussian microfacet distribution.
            let sin2 = (1.0 - h.z * h.z).max(1e-6);
            let sigma2 = sp.fuzz_roughness.powi(2);
            let d = (-h.z * h.z / (sin2 * sigma2)).exp() / (PI * sigma2 * sin2 * sin2);
            let g = (2.0 * h.z * wi.z.min(wo.z) / vo_h).min(1.0);
            return f_base + sp.fuzz_color * (sp.fuzz_weight * d * g / denom);
        }
        let inv_r = 1.0 / sp.fuzz_roughness.clamp(0.05, 1.0);
        let sin2h = (1.0 - h.z * h.z).max(1e-5);
        let d_sheen = (2.0 + inv_r) * sin2h.powf(0.5 * inv_r) / TAU;
        let vis_sheen = 1.0 / (4.0 * (wo.z + wi.z - wo.z * wi.z)).max(0.05);
        let sheen_e_o = (0.35 * sp.fuzz_weight * (1.0 - wo.z).powi(2)).min(0.6);
        let sheen_e_i = (0.35 * sp.fuzz_weight * (1.0 - wi.z).powi(2)).min(0.6);
        let sheen_scale = (1.0 - sheen_e_o.max(sheen_e_i)).max(0.0);
        f_base = f_base * sheen_scale + sp.fuzz_color * (sp.fuzz_weight * d_sheen * vis_sheen);
    }

    f_base
}

#[derive(Clone, Copy, Debug)]
pub struct BsdfSample {
    pub wi: Vec3,
    /// `f(wo, wi) * |cos_theta| / pdf` (throughput multiplier).
    pub weight: Vec3,
    pub pdf: f32,
    pub is_delta: bool,
    pub is_transmission: bool,
    /// `true` when the random-walk subsurface scattering lobe was selected; `weight` is the
    /// unbiased entry transmission multiplier into the subsurface volume.
    pub is_sss: bool,
}

/// Evaluate BSDF PDF for MIS with Direct Light / HDRI sampling.
pub fn eval_bsdf_pdf(sp: &SurfacePoint, wo_w: Vec3, wi_w: Vec3) -> f32 {
    let wo = sp.onb.to_local(wo_w);
    let wi = sp.onb.to_local(wi_w);
    if wo.z > 1e-5 && wi.z < -1e-5 {
        let mut pdf = eval_rough_transmission(sp, wo, wi).map_or(0.0, |t| t.pdf);
        if sp.diffuse_transmission_weight > 1e-4 && sp.metalness < 0.9999 {
            let (_, _, w_diff, _) = lobe_weights(sp, wo.z, sp.front_face);
            pdf += w_diff * sp.diffuse_transmission_weight * (-wi.z * INV_PI);
        }
        return pdf;
    }
    if wo.z <= 1e-5 || wi.z <= 1e-5 { return 0.0; }

    let (w_coat, w_spec, w_diff, _w_trans) = lobe_weights(sp, wo.z, sp.front_face);
    let h = (wo + wi).normalize();

    let pdf_spec = ggx_d(h, sp.alpha_x, sp.alpha_y) * ggx_g1(wo, sp.alpha_x, sp.alpha_y) / (4.0 * wo.z).max(1e-6);
    let sss_sub = if sp.sss_walk_active { sp.effective_sss_weight() } else { 0.0 };
    let pdf_diff = wi.z * INV_PI * (1.0 - sp.diffuse_transmission_weight) * (1.0 - sss_sub);
    let mut pdf = w_spec * pdf_spec + w_diff * pdf_diff;
    if w_coat > 1e-4 {
        let ca = sp.coat_roughness * sp.coat_roughness;
        let pdf_coat = ggx_d(h, ca, ca) * ggx_g1(wo, ca, ca) / (4.0 * wo.z).max(1e-6);
        pdf += w_coat * pdf_coat;
    }
    pdf.max(1e-8)
}

/// Below this roughness, transmission is sampled as a delta lobe and has no `eval_bsdf` value.
pub(crate) const ROUGH_TRANSMISSION_MIN: f32 = 0.04;

/// Rough transmission value for one direction pair: the BTDF `f` and the full mixture pdf
/// (lobe-selection probability × solid-angle density), so `f · |cos θi| / pdf` equals the weight
/// `sample_bsdf` returns for the same sample.
struct TransmissionEval {
    f: Vec3,
    pdf: f32,
}

/// `(1 - coat) · (1 - metal) · transmission_weight · tint`: the factor every transmitted sample
/// carries, shared by `sample_bsdf` and `eval_rough_transmission`.
#[inline]
fn transmission_scale(sp: &SurfacePoint, w_coat: f32) -> Vec3 {
    let tint = if sp.transmission_depth > 0.0 { Vec3::ONE } else { sp.transmission_color };
    tint * ((1.0 - w_coat) * (1.0 - sp.metalness) * sp.transmission_weight)
}

/// Relative IOR pair for refraction from the side `wo` is on. A thin-walled sheet has air on both
/// sides, so it always enters from air and never totally internally reflects.
#[inline]
fn refraction_etas(sp: &SurfacePoint) -> (f32, f32) {
    if sp.front_face || sp.thin_walled { (1.0, sp.ior) } else { (sp.ior, 1.0) }
}

/// Rough transmission in the local frame, `wo.z > 0 > wi.z`.
///
/// Solid glass uses the Walter et al. (2007) microfacet BTDF with visible-normal sampling, so the
/// sample weight is `(1 - F) · G2 / G1`. Like the sampler, it omits the `1/η²` radiance scaling.
/// Thin-walled glass transmits the microfacet reflection mirrored through the surface plane, so a
/// sheet blurs like a reflection of the same roughness and returns `-wo` when smooth.
fn eval_rough_transmission(sp: &SurfacePoint, wo: Vec3, wi: Vec3) -> Option<TransmissionEval> {
    if (sp.flags & LOBE_TRANSMISSION) == 0 || sp.roughness < ROUGH_TRANSMISSION_MIN {
        return None;
    }
    let (w_coat, _, _, w_trans) = lobe_weights(sp, wo.z, sp.front_face);
    if w_trans <= 1e-4 {
        return None;
    }
    let scale = transmission_scale(sp, w_coat);
    let (ax, ay) = (sp.alpha_x, sp.alpha_y);
    let wi_up = Vec3::new(wi.x, wi.y, -wi.z);
    if sp.thin_walled {
        let h = (wo + wi_up).normalize();
        let cos_oh = wo.dot(h);
        if h.z <= 0.0 || cos_oh <= 1e-6 {
            return None;
        }
        let d = ggx_d(h, ax, ay);
        let fresnel = fresnel_dielectric(cos_oh, 1.0, sp.ior);
        let f = scale * ((1.0 - fresnel) * d * ggx_g2(wo, wi_up, ax, ay) / (4.0 * wo.z * wi_up.z).max(1e-7));
        let pdf = w_trans * ggx_g1(wo, ax, ay) * d / (4.0 * wo.z).max(1e-7);
        return Some(TransmissionEval { f, pdf });
    }
    let (eta_i, eta_t) = refraction_etas(sp);
    let eta = eta_i / eta_t;
    // Generalized half vector, oriented to the `wo` side.
    let mut h = (wo * eta_i + wi * eta_t).normalize() * -1.0;
    if h.z < 0.0 {
        h = -h;
    }
    let cos_oh = wo.dot(h);
    let cos_ih = wi.dot(h);
    if cos_oh <= 1e-6 || cos_ih >= -1e-6 {
        return None;
    }
    let denom = eta * cos_oh + cos_ih;
    if denom.abs() < 1e-6 {
        return None;
    }
    let d = ggx_d(h, ax, ay);
    let jacobian = -cos_ih / (denom * denom);
    let fresnel = fresnel_dielectric(cos_oh, eta_i, eta_t);
    let f = scale * ((1.0 - fresnel) * d * ggx_g2(wo, wi_up, ax, ay) * cos_oh * jacobian / (wo.z * wi_up.z).max(1e-7));
    let pdf = w_trans * ggx_g1(wo, ax, ay) * d * cos_oh * jacobian / wo.z;
    Some(TransmissionEval { f, pdf })
}

#[inline]
fn lobe_weights(sp: &SurfacePoint, nov: f32, front_face: bool) -> (f32, f32, f32, f32) {
    let f_coat = if (sp.flags & LOBE_COAT) != 0 {
        (fresnel_dielectric(nov, 1.0, sp.coat_ior) * sp.coat_weight).clamp(0.0, 0.5)
    } else {
        0.0
    };
    let rem = 1.0 - f_coat;
    let (eta_i, eta_t) = if front_face || sp.thin_walled { (1.0, sp.ior) } else { (sp.ior, 1.0) };
    let f_diel = fresnel_dielectric(nov, eta_i, eta_t) * sp.specular_weight;
    let w_metal = sp.metalness;
    let w_diel = 1.0 - w_metal;
    // Include diffuse sampling weight for rough conductors so Kulla-Conty MS-GGX lobe has well-behaved PDF
    let ms_diff_frac = if w_metal > 0.01 && sp.roughness > 0.25 {
        (1.0 - ggx_ess(nov, sp.roughness)).clamp(0.0, 0.5) * w_metal
    } else {
        0.0
    };
    let w_spec = rem * ((w_metal - ms_diff_frac) + w_diel * f_diel);
    let w_trans = if (sp.flags & LOBE_TRANSMISSION) != 0 {
        rem * w_diel * (1.0 - f_diel) * sp.transmission_weight
    } else {
        0.0
    };
    let w_diff = (rem - w_spec - w_trans).max(0.0);
    let sum = (f_coat + w_spec + w_diff + w_trans).max(1e-6);
    (f_coat / sum, w_spec / sum, w_diff / sum, w_trans / sum)
}

/// Importance-sample OpenPBR v1.1.2 BSDF (Clearcoat, Anisotropic VNDF GGX, EON Diffuse, Dielectric Transmission).
pub fn sample_bsdf(sp: &SurfacePoint, wo_w: Vec3, u_lobe: f32, u: Vec2, front_face: bool) -> Option<BsdfSample> {
    let wo = sp.onb.to_local(wo_w);
    if wo.z <= 1e-5 { return None; }

    let (w_coat, w_spec, w_diff, w_trans) = lobe_weights(sp, wo.z, front_face);

    // 1. Transmission (refraction / thin-walled glass)
    if u_lobe >= w_coat + w_spec + w_diff && w_trans > 1e-4 {
        let (eta_i, eta_t) = refraction_etas(sp);
        let eta = eta_i / eta_t;
        let rough = sp.roughness >= ROUGH_TRANSMISSION_MIN;
        let h = if rough { sample_ggx_vndf(wo, sp.alpha_x, sp.alpha_y, u) } else { Vec3::Z };
        let cos_i = wo.dot(h).clamp(0.0, 1.0);
        let wi_local = if sp.thin_walled {
            // Microfacet reflection mirrored through the sheet (`-wo` when smooth).
            let r = (-wo).reflect(h).normalize();
            if r.z <= 1e-5 { return None; }
            Vec3::new(r.x, r.y, -r.z)
        } else {
            let sin2_t = eta * eta * (1.0 - cos_i * cos_i).max(0.0);
            if sin2_t >= 1.0 {
                // Total internal reflection
                let r_local = (-wo).reflect(h).normalize();
                let tir_w = ((1.0 - w_coat) * (1.0 - sp.metalness) * sp.transmission_weight / w_trans.max(1e-5)).min(4.0);
                return Some(BsdfSample {
                    wi: sp.onb.to_world(r_local),
                    weight: Vec3::splat(tir_w),
                    pdf: 1.0,
                    is_delta: true,
                    is_transmission: false,
                    is_sss: false,
                });
            }
            let cos_t = (1.0 - sin2_t).sqrt();
            (h * (eta * cos_i - cos_t) - wo * eta).normalize()
        };
        if wi_local.z >= -1e-5 { return None; }

        if rough {
            // Weight and pdf come from the same evaluation NEE uses, so MIS stays consistent.
            let t = eval_rough_transmission(sp, wo, wi_local)?;
            if t.pdf <= 1e-7 { return None; }
            let weight = t.f * (-wi_local.z / t.pdf);
            if !weight.is_finite() { return None; }
            return Some(BsdfSample {
                wi: sp.onb.to_world(wi_local),
                weight: weight.max(Vec3::ZERO),
                pdf: t.pdf,
                is_delta: false,
                is_transmission: true,
                is_sss: false,
            });
        }

        let f_micro = fresnel_dielectric(cos_i, eta_i, eta_t);
        let tint = if sp.transmission_depth > 0.0 { Vec3::ONE } else { sp.transmission_color };
        let trans_num = (1.0 - w_coat) * (1.0 - sp.metalness) * sp.transmission_weight * (1.0 - f_micro);
        return Some(BsdfSample {
            wi: sp.onb.to_world(wi_local),
            weight: tint * (trans_num / w_trans.max(1e-5)).min(4.0),
            pdf: w_trans,
            is_delta: true,
            is_transmission: true,
            is_sss: false,
        });
    }

    // Reflection always uses continuous GGX VNDF (`roughness >= 0.015`, `alpha >= 0.0004`) with a
    // matching `eval_bsdf` / `eval_bsdf_pdf`, so it is never a delta lobe; flagging it delta would
    // make MIS double-count lights already evaluated by NEE.
    let (wi_local, is_diff_trans) = if u_lobe < w_coat {
        let ca = sp.coat_roughness * sp.coat_roughness;
        let h = sample_ggx_vndf(wo, ca, ca, u);
        ((-wo).reflect(h).normalize(), false)
    } else if u_lobe < w_coat + w_spec {
        let h = sample_ggx_vndf(wo, sp.alpha_x, sp.alpha_y, u);
        ((-wo).reflect(h).normalize(), false)
    } else {
        let diff_u = if w_diff > 1e-6 {
            ((u_lobe - (w_coat + w_spec)) / w_diff).clamp(0.0, 0.999999)
        } else {
            0.0
        };
        let d = crate::sampler::sample_cosine_hemisphere(u);
        let sss_sub = if sp.sss_walk_active { sp.effective_sss_weight() } else { 0.0 };
        let dt_w = if sp.metalness < 0.9999 { sp.diffuse_transmission_weight } else { 0.0 };
        if dt_w > 1e-4 && diff_u < dt_w {
            (Vec3::new(d.x, d.y, -d.z), true)
        } else if sss_sub > 1e-4 && diff_u < dt_w + (1.0 - dt_w) * sss_sub {
            let p_sss = (w_diff * (1.0 - dt_w) * sss_sub).max(1e-6);
            let sheen_atten = if (sp.flags & LOBE_FUZZ) != 0
                && sp.fuzz_weight > 1e-4
                && (sp.flags & jolteon_ir::LOBE_ASHIKHMIN_VELVET) == 0
            {
                (1.0 - (0.35 * sp.fuzz_weight * (1.0 - wo.z).powi(2)).min(0.6)).max(0.0)
            } else {
                1.0
            };
            let entry_t = sss_interface_transmission(sp, wo.z)
                * sheen_atten
                * (1.0 - sp.metalness)
                * (1.0 - sp.transmission_weight)
                * (1.0 - dt_w)
                * sss_sub;
            return Some(BsdfSample {
                wi: -sp.geom_n,
                weight: Vec3::splat((entry_t / p_sss).max(0.0)),
                pdf: p_sss,
                is_delta: false,
                is_transmission: true,
                is_sss: true,
            });
        } else {
            (d, false)
        }
    };

    let cos_wi = if is_diff_trans { -wi_local.z } else { wi_local.z };
    if cos_wi <= 1e-5 { return None; }
    let wi_w = sp.onb.to_world(wi_local);
    let f = eval_bsdf(sp, wo_w, wi_w);
    let pdf = eval_bsdf_pdf(sp, wo_w, wi_w);
    if pdf <= 1e-7 { return None; }

    let w_raw = f * (cos_wi / pdf);
    if !w_raw.is_finite() { return None; }

    Some(BsdfSample {
        wi: wi_w,
        weight: w_raw.max(Vec3::ZERO),
        pdf,
        is_delta: false,
        is_transmission: is_diff_trans,
        is_sss: false,
    })
}

/// Invariant #7 (`FURNACE_OK`): White-furnace directional albedo test on non-absorbing materials
/// across diffuse, rough EON diffuse, glossy dielectric (specular+diffuse), smooth/rough conductors,
/// and clearcoat from grazing (`cos_o=0.15`) to normal incidence (`cos_o=0.95`).
pub fn white_furnace_check() -> (f32, f32) {
    static CACHED: OnceLock<(f32, f32)> = OnceLock::new();
    *CACHED.get_or_init(|| {
        let mut min_e = f32::INFINITY;
        let mut max_e = 0.0f32;
        // (metal, diff_r, rough, spec_w, coat_w)
        let test_cases = [
            (0.0f32, 0.0f32, 0.25f32, 0.0f32, 0.0f32), // pure Lambert
            (0.0, 0.85, 0.50, 0.0, 0.0),               // rough EON diffuse
            (0.0, 0.0, 0.20, 1.0, 0.0),                // smooth dielectric (specular + diffuse)
            (0.0, 0.5, 0.70, 1.0, 0.0),                // rough dielectric (specular + EON diffuse)
            (1.0, 0.0, 0.15, 1.0, 0.0),                // smooth conductor (white F0=1)
            (1.0, 0.0, 0.75, 1.0, 0.0),                // rough conductor (Kulla-Conty MS-GGX)
            (0.0, 0.2, 0.40, 1.0, 1.0),                // clearcoated dielectric
        ];
        for &(metal, diff_r, rough, spec_w, coat_w) in &test_cases {
            let mut pbr = OpenPbrParams::default();
            pbr.base_color = [1.0, 1.0, 1.0];
            pbr.base_metalness = metal;
            pbr.base_diffuse_roughness = diff_r;
            pbr.specular_roughness = rough;
            pbr.specular_weight = spec_w;
            pbr.coat_weight = coat_w;
            pbr.coat_roughness = 0.25;
            pbr.coat_darkening = 0.0;
            pbr.recompute_flags();
            let mat = Material::from_pbr("furnace", pbr);
            let sp = SurfacePoint::resolve(&mat, &[], Vec3::ZERO, Vec3::Z, Vec3::Z, [1.0, 0.0, 0.0, 1.0], Vec2::ZERO, true);
            for &cos_o in &[0.15f32, 0.5, 0.95] {
                let wo = Vec3::new((1.0 - cos_o * cos_o).sqrt(), 0.0, cos_o);
                let mut sum = 0.0f32;
                const N: u32 = 2048;
                for i in 0..N {
                    let mut s = crate::sampler::ZSobolSampler::new(0, 0, i, 11, 1337);
                    let u_lobe = s.next_1d();
                    let u = s.next_2d();
                    if let Some(bs) = sample_bsdf(&sp, wo, u_lobe, u, true) {
                        sum += bs.weight.luminance();
                    }
                }
                let e = sum / N as f32;
                min_e = min_e.min(e);
                max_e = max_e.max(e);
            }
        }
        (min_e, max_e)
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn debug_furnace_cases() {
        let cases = [
            (0.0f32, 0.0f32, 0.25f32, 0.0f32, 0.0f32),
            (0.0, 0.85, 0.50, 0.0, 0.0),
            (0.0, 0.0, 0.20, 1.0, 0.0),
            (0.0, 0.5, 0.70, 1.0, 0.0),
            (1.0, 0.0, 0.15, 1.0, 0.0),
            (1.0, 0.0, 0.75, 1.0, 0.0),
            (0.0, 0.2, 0.40, 1.0, 1.0),
        ];
        for &(metal, diff_r, rough, spec_w, coat_w) in &cases {
            let mut pbr = OpenPbrParams::default();
            pbr.base_color = [1.0, 1.0, 1.0];
            pbr.base_metalness = metal;
            pbr.base_diffuse_roughness = diff_r;
            pbr.specular_roughness = rough;
            pbr.specular_weight = spec_w;
            pbr.coat_weight = coat_w;
            pbr.coat_roughness = 0.25;
            pbr.coat_darkening = 0.0;
            pbr.recompute_flags();
            let mat = Material::from_pbr("furnace", pbr);
            let sp = SurfacePoint::resolve(&mat, &[], Vec3::ZERO, Vec3::Z, Vec3::Z, [1.0, 0.0, 0.0, 1.0], Vec2::ZERO, true);
            for &cos_o in &[0.15f32, 0.5, 0.95] {
                let wo = Vec3::new((1.0 - cos_o * cos_o).sqrt(), 0.0, cos_o);
                let mut sum = 0.0f32;
                const N: u32 = 2048;
                for i in 0..N {
                    let mut s = crate::sampler::ZSobolSampler::new(0, 0, i, 11, 1337);
                    let u_lobe = s.next_1d();
                    let u = s.next_2d();
                    if let Some(bs) = sample_bsdf(&sp, wo, u_lobe, u, true) {
                        sum += bs.weight.luminance();
                    }
                }
                eprintln!("metal={metal} diff_r={diff_r} rough={rough} spec_w={spec_w} coat_w={coat_w} cos_o={cos_o} => {:.4}", sum / N as f32);
            }
        }
    }
}
