//! Manifold Next Event Estimation (MNEE) for unbiased 1- and 2-interface refractive specular caustics
//! (Hanika, Droske & Dachsbacher, EGSR 2015; Cycles `kernel/integrator/mnee.h`).
//!
//! Handles both:
//! - **1-interface caustics (`k = 1`)**: anatomical human eye cornea (`IOR = 1.376`) focusing light
//!   onto a recessed iris, or a single air-water interface focusing light onto a pool floor.
//! - **2-interface caustics (`k = 2`)**: solid refractive glass spheres, lenses, and crystal gems
//!   (`air -> glass -> air`) focusing bright caustics onto diffuse/glossy receivers.

use crate::bsdf::{eval_bsdf, fresnel_dielectric, SurfacePoint};
use jolteon_bvh::{SceneBvh, WorldTri};
use jolteon_ir::{Light, LightKind, Mat4, Onb, Ray, Scene, Vec3, LOBE_CAUSTIC_CASTER, PI};

const MAX_NEWTON_ITERS: usize = 16;
const SOLVER_TOL: f32 = 1e-4;
const MAX_CAUSTIC_GAIN: f32 = 30.0;

#[derive(Clone, Copy)]
struct ManifoldVertex {
    pos: Vec3,
    /// Outward-facing smooth unit normal (points from glass/cornea interior -> exterior air).
    n: Vec3,
    /// Geometric outward triangle normal for ray offsets.
    gn: Vec3,
    /// Orthonormal surface tangent basis `(s, t)` perpendicular to `n` (`dp/dalpha = s`, `dp/dbeta = t`).
    s: Vec3,
    t: Vec3,
    /// Weingarten shape operator: `dn/dalpha` and `dn/dbeta`.
    dn_ds: Vec3,
    dn_dt: Vec3,
    /// Refractive index of the caustic-caster interior (`> 1.0`).
    ior: f32,
    /// Medium absorption tint and Beer-Lambert depth (`0` = lossless tint).
    trans_col: Vec3,
    trans_depth: f32,
    obj_idx: u32,
}

#[derive(Clone, Copy)]
struct Mat2 {
    m00: f32,
    m01: f32,
    m10: f32,
    m11: f32,
}

impl Mat2 {
    #[inline(always)]
    fn det(self) -> f32 {
        self.m00 * self.m11 - self.m01 * self.m10
    }
    #[inline(always)]
    fn inv(self) -> Option<Self> {
        let d = self.det();
        if d.abs() < 1e-12 {
            return None;
        }
        let r = 1.0 / d;
        Some(Self {
            m00: self.m11 * r,
            m01: -self.m01 * r,
            m10: -self.m10 * r,
            m11: self.m00 * r,
        })
    }
    #[inline(always)]
    fn mul_vec(self, v: [f32; 2]) -> [f32; 2] {
        [self.m00 * v[0] + self.m01 * v[1], self.m10 * v[0] + self.m11 * v[1]]
    }
    #[inline(always)]
    fn mul(self, b: Self) -> Self {
        Self {
            m00: self.m00 * b.m00 + self.m01 * b.m10,
            m01: self.m00 * b.m01 + self.m01 * b.m11,
            m10: self.m10 * b.m00 + self.m11 * b.m10,
            m11: self.m10 * b.m01 + self.m11 * b.m11,
        }
    }
    #[inline(always)]
    fn sub(self, b: Self) -> Self {
        Self {
            m00: self.m00 - b.m00,
            m01: self.m01 - b.m01,
            m10: self.m10 - b.m10,
            m11: self.m11 - b.m11,
        }
    }
}

/// Extract position, smooth outward normal, orthonormal tangent frame `(s, t)`, and exact Weingarten
/// curvature derivatives `(dn/ds, dn/dt)` from a hit triangle on a smooth caustic-caster mesh.
#[inline]
fn build_manifold_vertex(scene: &Scene, tri: &WorldTri, pos: Vec3, u: f32, v: f32) -> Option<ManifoldVertex> {
    let mat = &scene.materials[tri.mat_idx as usize];
    if (mat.pbr.flags & LOBE_CAUSTIC_CASTER) == 0
        || mat.pbr.transmission_weight <= 0.3
        || mat.pbr.specular_roughness > 0.15
        || (mat.pbr.specular_ior - 1.0).abs() < 1e-3
    {
        return None;
    }
    let obj = &scene.objects[tri.obj_idx as usize];
    let mesh = &scene.meshes[obj.mesh_idx];
    let [i0, i1, i2] = mesh.indices[tri.local_tri_idx as usize];
    let (i0, i1, i2) = (i0 as usize, i1 as usize, i2 as usize);

    let p0 = obj.transform.transform_point(mesh.positions[i0]);
    let p1 = obj.transform.transform_point(mesh.positions[i1]);
    let p2 = obj.transform.transform_point(mesh.positions[i2]);
    let e1 = p1 - p0;
    let e2 = p2 - p0;
    let gn = tri.geom_normal();

    let (n, dn_du, dn_dv) = if mesh.normals.len() == mesh.positions.len() {
        let n0 = Mat4::transform_normal_with_inv(obj.inv_transform, mesh.normals[i0]).normalize();
        let n1 = Mat4::transform_normal_with_inv(obj.inv_transform, mesh.normals[i1]).normalize();
        let n2 = Mat4::transform_normal_with_inv(obj.inv_transform, mesh.normals[i2]).normalize();
        let dn1 = n1 - n0;
        let dn2 = n2 - n0;
        let n_unnorm = n0 + dn1 * u + dn2 * v;
        let nl = n_unnorm.len();
        if nl > 1e-6 {
            let nu = n_unnorm * (1.0 / nl);
            let du = (dn1 - nu * nu.dot(dn1)) * (1.0 / nl);
            let dv = (dn2 - nu * nu.dot(dn2)) * (1.0 / nl);
            (nu, du, dv)
        } else {
            (gn, Vec3::ZERO, Vec3::ZERO)
        }
    } else {
        (gn, Vec3::ZERO, Vec3::ZERO)
    };

    let onb = Onb::from_normal(n);
    let s = onb.t;
    let t = onb.b;

    // Convert triangle barycentric derivatives to orthonormal tangent coordinates (s, t)
    let m_st = Mat2 {
        m00: s.dot(e1),
        m01: s.dot(e2),
        m10: t.dot(e1),
        m11: t.dot(e2),
    };
    let (dn_ds, dn_dt) = if let Some(inv_m) = m_st.inv() {
        (
            dn_du * inv_m.m00 + dn_dv * inv_m.m10,
            dn_du * inv_m.m01 + dn_dv * inv_m.m11,
        )
    } else {
        (Vec3::ZERO, Vec3::ZERO)
    };

    Some(ManifoldVertex {
        pos,
        n,
        gn,
        s,
        t,
        dn_ds,
        dn_dt,
        ior: mat.pbr.specular_ior.clamp(1.01, 2.8),
        trans_col: Vec3::from_array(mat.pbr.transmission_color).clamp(0.01, 1.0),
        trans_depth: mat.pbr.transmission_depth,
        obj_idx: tri.obj_idx,
    })
}

/// Evaluate half-vector specular refraction constraint `c = [s·h, t·h]` and exact 2×2 derivatives
/// `(A = dc/du_i, B = dc/du_{i+1}, C = dc/du_{i-1})` plus light derivative `D_L` when `is_last`.
#[allow(clippy::too_many_arguments)]
fn eval_constraint_vertex(
    v: &ManifoldVertex,
    prev_pos: Vec3,
    next_pos: Vec3,
    is_dir_light: bool,
    dir_to_light: Vec3,
    prev_st: Option<(Vec3, Vec3)>,
    next_st: Option<(Vec3, Vec3)>,
) -> Option<([f32; 2], Mat2, Mat2, Mat2, Mat2, f32, f32, Vec3, Vec3, f32)> {
    let to_prev = prev_pos - v.pos;
    let d_i = to_prev.len();
    if d_i < 1e-6 {
        return None;
    }
    let wi = to_prev * (1.0 / d_i);

    let (wo, inv_do) = if is_dir_light {
        (dir_to_light, 0.0f32)
    } else {
        let to_next = next_pos - v.pos;
        let d_o = to_next.len();
        if d_o < 1e-6 {
            return None;
        }
        (to_next * (1.0 / d_o), 1.0 / d_o)
    };

    // Determine IOR on each side of this interface using outward normal `v.n`
    let wi_out = wi.dot(v.n) > 0.0;
    let (eta_i, eta_o) = if wi_out {
        (1.0f32, v.ior)
    } else {
        (v.ior, 1.0f32)
    };

    let h_raw = -(wi * eta_i + wo * eta_o);
    let h_len = h_raw.len();
    if h_len < 1e-5 {
        return None;
    }
    let sign_h = if h_raw.dot(v.n) >= 0.0 { 1.0f32 } else { -1.0f32 };
    let inv_hl = sign_h / h_len;
    let h = h_raw * inv_hl;
    let ndh = v.n.dot(h);

    let c = [v.s.dot(h), v.t.dot(h)];

    // Helper: project dH -> dh = (sign_h / h_len) * (dH - h * (h · dH))
    let dh_from_dcap = |d_cap_h: Vec3| -> Vec3 {
        (d_cap_h - h * h.dot(d_cap_h)) * inv_hl
    };

    // Diagonal block A = d(c_i) / d(alpha_i, beta_i)
    let inv_di = 1.0 / d_i;
    let d_cap_s = (v.s - wi * wi.dot(v.s)) * (eta_i * inv_di)
        + (v.s - wo * wo.dot(v.s)) * (eta_o * inv_do);
    let d_cap_t = (v.t - wi * wi.dot(v.t)) * (eta_i * inv_di)
        + (v.t - wo * wo.dot(v.t)) * (eta_o * inv_do);
    let dh_ds = dh_from_dcap(d_cap_s);
    let dh_dt = dh_from_dcap(d_cap_t);
    let a = Mat2 {
        m00: v.s.dot(dh_ds) - v.s.dot(v.dn_ds) * ndh,
        m01: v.s.dot(dh_dt) - v.s.dot(v.dn_dt) * ndh,
        m10: v.t.dot(dh_ds) - v.t.dot(v.dn_ds) * ndh,
        m11: v.t.dot(dh_dt) - v.t.dot(v.dn_dt) * ndh,
    };

    // Upper off-diagonal block B = d(c_i) / d(alpha_{i+1}, beta_{i+1})
    let b = if let Some((ns, nt)) = next_st {
        let dh_ns = dh_from_dcap(-(ns - wo * wo.dot(ns)) * (eta_o * inv_do));
        let dh_nt = dh_from_dcap(-(nt - wo * wo.dot(nt)) * (eta_o * inv_do));
        Mat2 {
            m00: v.s.dot(dh_ns),
            m01: v.s.dot(dh_nt),
            m10: v.t.dot(dh_ns),
            m11: v.t.dot(dh_nt),
        }
    } else {
        Mat2 { m00: 0.0, m01: 0.0, m10: 0.0, m11: 0.0 }
    };

    // Lower off-diagonal block C = d(c_i) / d(alpha_{i-1}, beta_{i-1})
    let c_blk = if let Some((ps, pt)) = prev_st {
        let dh_ps = dh_from_dcap(-(ps - wi * wi.dot(ps)) * (eta_i * inv_di));
        let dh_pt = dh_from_dcap(-(pt - wi * wi.dot(pt)) * (eta_i * inv_di));
        Mat2 {
            m00: v.s.dot(dh_ps),
            m01: v.s.dot(dh_pt),
            m10: v.t.dot(dh_ps),
            m11: v.t.dot(dh_pt),
        }
    } else {
        Mat2 { m00: 0.0, m01: 0.0, m10: 0.0, m11: 0.0 }
    };

    // Light perturbation block D_L = d(c_k) / d(light_perp_1, light_perp_2)
    let l_onb = Onb::from_normal(wo);
    let dl_scale = if is_dir_light { -eta_o } else { -eta_o * inv_do };
    let dh_l1 = dh_from_dcap(l_onb.t * dl_scale);
    let dh_l2 = dh_from_dcap(l_onb.b * dl_scale);
    let d_l = Mat2 {
        m00: v.s.dot(dh_l1),
        m01: v.s.dot(dh_l2),
        m10: v.t.dot(dh_l1),
        m11: v.t.dot(dh_l2),
    };

    Some((c, a, b, c_blk, d_l, eta_i, eta_o, wi, wo, d_i))
}

/// Project a proposed tangent point `target` back onto the smooth caustic-caster surface `obj_idx`
/// by shooting a ray from `from_pos` toward `target` (Cycles `mnee.h` projection).
fn project_onto_caster(
    scene: &Scene,
    bvh: &SceneBvh,
    from_pos: Vec3,
    target: Vec3,
    expected_obj: u32,
    prev_n: Vec3,
    expect_same_hemi: bool,
) -> Option<ManifoldVertex> {
    let delta = target - from_pos;
    let dist = delta.len();
    if dist < 1e-6 {
        return None;
    }
    let dir = delta * (1.0 / dist);
    let mut o = from_pos + dir * 2e-4;
    let mut rem = dist * 2.5 + 0.25;
    for _ in 0..4 {
        let ray = Ray::new(o, dir, 1e-5, rem);
        let hit = bvh.intersect_closest(&ray)?;
        let tri = &bvh.tris[hit.tri_idx as usize];
        let p = ray.at(hit.t);
        if tri.obj_idx == expected_obj {
            if let Some(mv) = build_manifold_vertex(scene, tri, p, hit.u, hit.v) {
                if !expect_same_hemi || mv.n.dot(prev_n) > 0.15 {
                    return Some(mv);
                }
            }
        }
        // Step past unrelated/wrong-hemisphere hits on the same mesh
        o = p + dir * 2e-4;
        rem -= hit.t + 2e-4;
        if rem <= 1e-4 {
            break;
        }
    }
    None
}

/// Evaluate unbiased MNEE caustic radiance contribution at diffuse/rough receiver `sp` for a
/// sampled light `light` (directional Sun, Point, Spot, AreaRect, or AreaDisk).
///
/// Returns `Vec3::ZERO` when the shadow ray does not hit a `LOBE_CAUSTIC_CASTER` mesh, when the
/// manifold walk fails to converge or hits TIR/occlusion, or when `sp` is itself specular/hair.
#[allow(clippy::too_many_arguments)]
pub fn eval_mnee_caustic_cpu(
    scene: &Scene,
    bvh: &SceneBvh,
    sp: &SurfacePoint,
    wo_cam: Vec3,
    light: &Light,
    light_pos_or_dir: Vec3,
    is_dir_light: bool,
    light_pick_prob: f32,
    light_area_or_intensity: f32,
    light_radiance_raw: Vec3,
    light_normal: Vec3,
    is_area_light: bool,
) -> Vec3 {
    // Only shade non-delta receivers (diffuse/rough surfaces, eye iris, floor, skin; never smooth glass/mirrors)
    if sp.roughness < 0.05 || (sp.flags & LOBE_CAUSTIC_CASTER) != 0 {
        return Vec3::ZERO;
    }
    let x0 = sp.pos + sp.geom_n * 2e-4;

    // 1. Seed ray from x0 straight toward the light to discover 1- or 2-interface caustic chain
    let (seed_dir, seed_max_t, x_l) = if is_dir_light {
        (light_pos_or_dir, 1e6f32, Vec3::ZERO)
    } else {
        let to_l = light_pos_or_dir - x0;
        let d = to_l.len();
        if d < 1e-5 {
            return Vec3::ZERO;
        }
        (to_l * (1.0 / d), d - 2e-4, light_pos_or_dir)
    };

    let mut chain = [None::<ManifoldVertex>; 2];
    let mut k = 0usize;
    {
        let mut o = x0;
        let mut rem = seed_max_t;
        for _ in 0..4 {
            let ray = Ray::new(o, seed_dir, 1e-4, rem);
            let Some(hit) = bvh.intersect_closest(&ray) else {
                break;
            };
            let tri = &bvh.tris[hit.tri_idx as usize];
            let p = ray.at(hit.t);
            let mat = &scene.materials[tri.mat_idx as usize];
            if !scene.objects[tri.obj_idx as usize].casts_shadow {
                o = p + seed_dir * 2e-4;
                rem -= hit.t + 2e-4;
                if rem <= 1e-4 { break; }
                continue;
            }
            if let Some(mv) = build_manifold_vertex(scene, tri, p, hit.u, hit.v) {
                if k < 2 {
                    chain[k] = Some(mv);
                    k += 1;
                    o = p + seed_dir * 2e-4;
                    rem -= hit.t + 2e-4;
                    if rem <= 1e-4 { break; }
                    continue;
                } else {
                    return Vec3::ZERO; // >2 interfaces not handled in fast chain
                }
            } else {
                // Opaque blocker before or behind the caustic caster
                if k == 0 || (mat.pbr.flags & LOBE_CAUSTIC_CASTER) == 0 {
                    return Vec3::ZERO;
                }
            }
        }
    }
    if k == 0 {
        return Vec3::ZERO;
    }

    // 2. Newton-Raphson manifold walk with backtracking line search
    let mut v0 = chain[0].unwrap();
    let mut v1 = chain[1];
    let mut converged = false;

    for _iter in 0..MAX_NEWTON_ITERS {
        if k == 1 {
            let Some((c1, a1, _, _, _, _, _, _, _, _)) = eval_constraint_vertex(
                &v0, x0, x_l, is_dir_light, seed_dir, None, None,
            ) else {
                return Vec3::ZERO;
            };
            let err = (c1[0] * c1[0] + c1[1] * c1[1]).sqrt();
            if err < SOLVER_TOL {
                converged = true;
                break;
            }
            let Some(inv_a1) = a1.inv() else { return Vec3::ZERO; };
            let mut du1 = inv_a1.mul_vec([-c1[0], -c1[1]]);
            let du1_len = (du1[0] * du1[0] + du1[1] * du1[1]).sqrt();
            let max_step = 0.25 * (v0.pos - x0).len().max(0.001);
            if du1_len > max_step {
                let sc = max_step / du1_len;
                du1[0] *= sc;
                du1[1] *= sc;
            }
            let mut step_ok = false;
            let mut beta = 1.0f32;
            for _ in 0..6 {
                let cand_p = v0.pos + v0.s * (du1[0] * beta) + v0.t * (du1[1] * beta);
                if let Some(nv0) = project_onto_caster(scene, bvh, x0, cand_p, v0.obj_idx, v0.n, true) {
                    if let Some((nc1, _, _, _, _, _, _, _, _, _)) = eval_constraint_vertex(
                        &nv0, x0, x_l, is_dir_light, seed_dir, None, None,
                    ) {
                        let nerr = (nc1[0] * nc1[0] + nc1[1] * nc1[1]).sqrt();
                        if nerr < err * 1.35 || nerr < SOLVER_TOL || _iter < 2 {
                            v0 = nv0;
                            step_ok = true;
                            break;
                        }
                    }
                }
                beta *= 0.5;
            }
            if !step_ok {
                return Vec3::ZERO;
            }
        } else {
            let mv1 = v1.unwrap();
            let Some((c1, a1, b1, _, _, _, _, _, _, _)) = eval_constraint_vertex(
                &v0, x0, mv1.pos, false, Vec3::ZERO, None, Some((mv1.s, mv1.t)),
            ) else {
                return Vec3::ZERO;
            };
            let Some((c2, a2, _, c2_blk, _, _, _, _, _, _)) = eval_constraint_vertex(
                &mv1, v0.pos, x_l, is_dir_light, seed_dir, Some((v0.s, v0.t)), None,
            ) else {
                return Vec3::ZERO;
            };
            let err = (c1[0] * c1[0] + c1[1] * c1[1]).sqrt().max((c2[0] * c2[0] + c2[1] * c2[1]).sqrt());
            if err < SOLVER_TOL {
                converged = true;
                break;
            }
            // Solve 4x4 block-tridiagonal system via 2x2 Schur complement
            let Some(inv_a1) = a1.inv() else { return Vec3::ZERO; };
            let m_t = c2_blk.mul(inv_a1);
            let schur = a2.sub(m_t.mul(b1));
            let Some(inv_s) = schur.inv() else { return Vec3::ZERO; };
            let tmp = m_t.mul_vec(c1);
            let rhs2 = [-c2[0] + tmp[0], -c2[1] + tmp[1]];
            let mut du2 = inv_s.mul_vec(rhs2);
            let b1_du2 = b1.mul_vec(du2);
            let mut du1 = inv_a1.mul_vec([-c1[0] - b1_du2[0], -c1[1] - b1_du2[1]]);
            let step_cap = 0.25 * (mv1.pos - v0.pos).len().max((v0.pos - x0).len()).max(0.001);
            let l1 = (du1[0] * du1[0] + du1[1] * du1[1]).sqrt();
            let l2 = (du2[0] * du2[0] + du2[1] * du2[1]).sqrt();
            let lmax = l1.max(l2);
            if lmax > step_cap {
                let sc = step_cap / lmax;
                du1[0] *= sc; du1[1] *= sc;
                du2[0] *= sc; du2[1] *= sc;
            }

            let mut step_ok = false;
            let mut beta = 1.0f32;
            for _ in 0..6 {
                let cp0 = v0.pos + v0.s * (du1[0] * beta) + v0.t * (du1[1] * beta);
                let cp1 = mv1.pos + mv1.s * (du2[0] * beta) + mv1.t * (du2[1] * beta);
                if let Some(nv0) = project_onto_caster(scene, bvh, x0, cp0, v0.obj_idx, v0.n, true) {
                    if let Some(nv1) = project_onto_caster(scene, bvh, nv0.pos, cp1, mv1.obj_idx, mv1.n, true) {
                        if let (Some((nc1, _, _, _, _, _, _, _, _, _)), Some((nc2, _, _, _, _, _, _, _, _, _))) = (
                            eval_constraint_vertex(&nv0, x0, nv1.pos, false, Vec3::ZERO, None, None),
                            eval_constraint_vertex(&nv1, nv0.pos, x_l, is_dir_light, seed_dir, None, None),
                        ) {
                            let nerr = (nc1[0] * nc1[0] + nc1[1] * nc1[1])
                                .sqrt()
                                .max((nc2[0] * nc2[0] + nc2[1] * nc2[1]).sqrt());
                            if nerr < err * 1.35 || nerr < SOLVER_TOL || _iter < 2 {
                                v0 = nv0;
                                v1 = Some(nv1);
                                step_ok = true;
                                break;
                            }
                        }
                    }
                }
                beta *= 0.5;
            }
            if !step_ok {
                return Vec3::ZERO;
            }
        }
    }

    if !converged {
        return Vec3::ZERO;
    }

    // 3. Evaluate final converged Jacobian `|det(du_1 / d(light_perp))|`, Fresnel, absorption & visibility
    let (wi0, d1, cos1_in, det_ul, trans_throughput, wo_last, last_pos, last_gn) = if k == 1 {
        let Some((c1, a1, _, _, d_l, eta_i, eta_o, wi1, wo1, d_1)) = eval_constraint_vertex(
            &v0, x0, x_l, is_dir_light, seed_dir, None, None,
        ) else {
            return Vec3::ZERO;
        };
        if (c1[0] * c1[0] + c1[1] * c1[1]).sqrt() > SOLVER_TOL * 2.0 {
            return Vec3::ZERO;
        }
        // Reject reflection solutions (refraction must have wi1 and wo1 on OPPOSITE sides of v0.n)
        if wi1.dot(v0.n) * wo1.dot(v0.n) >= -1e-4 {
            return Vec3::ZERO;
        }
        let Some(inv_a1) = a1.inv() else { return Vec3::ZERO; };
        let u_l = inv_a1.mul(d_l);
        let det = u_l.det().abs();
        let cos_inc = wo1.dot(v0.n).abs().clamp(0.0, 1.0);
        let fr = fresnel_dielectric(cos_inc, eta_o, eta_i);
        if fr >= 0.9999 {
            return Vec3::ZERO;
        }
        let eta_sq = (eta_i / eta_o) * (eta_i / eta_o);
        let mut t_col = v0.trans_col * ((1.0 - fr) * eta_sq);
        if v0.trans_depth > 1e-4 && eta_i > 1.01 {
            // Beer-Lambert inside anterior chamber / water from interface to receiver
            t_col *= Vec3::new(
                v0.trans_col.x.powf(d_1 / v0.trans_depth),
                v0.trans_col.y.powf(d_1 / v0.trans_depth),
                v0.trans_col.z.powf(d_1 / v0.trans_depth),
            );
        }
        (-wi1, d_1, wi1.dot(v0.n).abs(), det, t_col, wo1, v0.pos, v0.gn)
    } else {
        let mv1 = v1.unwrap();
        let Some((c1, a1, b1, _, _, eta1_i, eta1_o, wi1, wo1, d_1)) = eval_constraint_vertex(
            &v0, x0, mv1.pos, false, Vec3::ZERO, None, Some((mv1.s, mv1.t)),
        ) else {
            return Vec3::ZERO;
        };
        let Some((c2, a2, _, c2_blk, d_l, eta2_i, eta2_o, wi2, wo2, d_12)) = eval_constraint_vertex(
            &mv1, v0.pos, x_l, is_dir_light, seed_dir, Some((v0.s, v0.t)), None,
        ) else {
            return Vec3::ZERO;
        };
        let err = (c1[0] * c1[0] + c1[1] * c1[1]).sqrt().max((c2[0] * c2[0] + c2[1] * c2[1]).sqrt());
        if err > SOLVER_TOL * 2.0 {
            return Vec3::ZERO;
        }
        if wi1.dot(v0.n) * wo1.dot(v0.n) >= -1e-4 || wi2.dot(mv1.n) * wo2.dot(mv1.n) >= -1e-4 {
            return Vec3::ZERO;
        }
        let Some(inv_a1) = a1.inv() else { return Vec3::ZERO; };
        let m_t = c2_blk.mul(inv_a1);
        let schur = a2.sub(m_t.mul(b1));
        let Some(inv_s) = schur.inv() else { return Vec3::ZERO; };
        // Solve J * [U1; U2] = [0; -D_L] -> U2 = -inv_s * D_L, U1 = -inv_a1 * B1 * U2 = inv_a1 * B1 * inv_s * D_L
        let u1 = inv_a1.mul(b1).mul(inv_s).mul(d_l);
        let det = u1.det().abs();

        let fr1 = fresnel_dielectric(wo1.dot(v0.n).abs().clamp(0.0, 1.0), eta1_o, eta1_i);
        let fr2 = fresnel_dielectric(wo2.dot(mv1.n).abs().clamp(0.0, 1.0), eta2_o, eta2_i);
        if fr1 >= 0.9999 || fr2 >= 0.9999 {
            return Vec3::ZERO;
        }
        let eta_sq = ((eta1_i / eta1_o) * (eta2_i / eta2_o)).powi(2);
        let mut t_col = Vec3::splat((1.0 - fr1) * (1.0 - fr2) * eta_sq);
        if v0.trans_depth > 1e-4 {
            t_col *= Vec3::new(
                v0.trans_col.x.powf(d_12 / v0.trans_depth),
                v0.trans_col.y.powf(d_12 / v0.trans_depth),
                v0.trans_col.z.powf(d_12 / v0.trans_depth),
            );
        } else {
            t_col *= v0.trans_col;
        }
        (-wi1, d_1, wi1.dot(v0.n).abs(), det, t_col, wo2, mv1.pos, mv1.gn)
    };

    // Receiver front-hemisphere check
    let ndl = sp.shading_n.dot(wi0);
    if ndl <= 1e-5 || !det_ul.is_finite() || det_ul <= 1e-12 {
        return Vec3::ZERO;
    }

    // 4. Segment visibility checks along bent refractive path
    let seg_clear = |a: Vec3, b_dir: Vec3, dist: f32| -> bool {
        if dist <= 4e-4 {
            return true;
        }
        let r = Ray::new(a, b_dir, 2e-4, dist - 3e-4);
        !bvh.intersect_occluded(&r)
    };
    if !seg_clear(x0, wi0, d1) {
        return Vec3::ZERO;
    }
    if k == 2 {
        let mv1 = v1.unwrap();
        let d_12_v = mv1.pos - v0.pos;
        let d_12 = d_12_v.len();
        if d_12 > 4e-4 && !seg_clear(v0.pos + d_12_v * (2e-4 / d_12), d_12_v * (1.0 / d_12), d_12 - 2e-4) {
            return Vec3::ZERO;
        }
    }
    let last_offset = last_pos + last_gn * (if wo_last.dot(last_gn) >= 0.0 { 2e-4 } else { -2e-4 });
    let last_dist = if is_dir_light {
        1e6f32
    } else {
        (x_l - last_offset).len()
    };
    if !seg_clear(last_offset, wo_last, last_dist) {
        return Vec3::ZERO;
    }

    // 5. Evaluate receiver BSDF at exact refracted incidence direction `wi0` and combine with Jacobian
    let f_recv = eval_bsdf(sp, wo_cam, wi0);
    if f_recv.max_elem() <= 1e-6 {
        return Vec3::ZERO;
    }

    let solid_angle_jac = (cos1_in / (d1 * d1).max(1e-8)) * det_ul;
    let light_term = if is_dir_light {
        // Sun: `light_radiance_raw` is already directional irradiance E_sun; clamp extreme focal cusp
        let gain = solid_angle_jac.min(MAX_CAUSTIC_GAIN);
        light_radiance_raw * (gain / light_pick_prob.max(1e-6))
    } else if is_area_light {
        let cos_l = (-wo_last).dot(light_normal).max(0.0);
        if cos_l <= 1e-5 {
            return Vec3::ZERO;
        }
        let d_ref = (x_l - x0).len().max(1e-4);
        let max_jac = MAX_CAUSTIC_GAIN / (d_ref * d_ref);
        let jac = solid_angle_jac.min(max_jac);
        light_radiance_raw * (light_area_or_intensity * cos_l * jac / light_pick_prob.max(1e-6))
    } else {
        // Point or Spot light: `light_area_or_intensity` holds intensity factor (`rad_unatten`)
        let spot_att = match light.kind {
            LightKind::Spot { outer_angle_rad, blend, .. } => {
                let cs = (-wo_last).dot(light.dir.normalize());
                let co = (outer_angle_rad * 0.5).cos();
                let ci = (outer_angle_rad * 0.5 * (1.0 - blend.clamp(0.0, 0.99))).cos();
                let t = ((cs - co) / (ci - co).max(1e-4)).clamp(0.0, 1.0);
                t * t
            }
            _ => 1.0,
        };
        if spot_att <= 1e-5 {
            return Vec3::ZERO;
        }
        let d_ref = (x_l - x0).len().max(1e-4);
        let max_jac = MAX_CAUSTIC_GAIN / (d_ref * d_ref);
        let jac = solid_angle_jac.min(max_jac);
        let _ = PI;
        light_radiance_raw * (spot_att * jac / light_pick_prob.max(1e-6))
    };

    let contrib = f_recv * trans_throughput * light_term * ndl;
    if contrib.is_finite() { contrib.max(Vec3::ZERO) } else { Vec3::ZERO }
}
