use crate::{
    Aabb, Mat4, Material, SurfaceDetail, Texture2D, TextureMapping, UvTransform, Vec2, Vec3, PI,
};
use std::collections::HashMap;

/// Maximum number of per-pixel linear RGB Light Group AOV layers (`0` = env/emissive, `1..=7` = named light groups).
pub const MAX_LIGHT_GROUPS: usize = 8;

/// Configuration for crack-free adaptive mesh tessellation and physical micro-displacement.
#[derive(Clone, Copy, Debug)]
pub struct DisplaceSpec<'a> {
    pub max_edge_m: f32,
    pub max_tris: usize,
    pub world_from_local: Mat4,
    pub detail: SurfaceDetail,
    pub height_tex: Option<&'a Texture2D>,
    pub tex_amplitude_m: f32,
    pub mapping: TextureMapping,
    pub uv_transform: UvTransform,
    /// Height value corresponding to zero displacement (`0.5` for unsigned 8/16-bit PNGs, `0.0` for signed EXR/float maps).
    pub midlevel: f32,
    /// When `true`, subdivide smooth organic edges (`n_a·n_b >= 0.82`) using Phong tangent-plane interpolation
    /// so curved silhouettes round smoothly while sharp CAD creases stay crisp.
    pub smooth_subdiv: bool,
    /// When `true`, interpret RGB texture channels as tangent-space `[dT, dB, dN]` vector displacement
    /// (allowing overhanging folds, pores, scales, and stitched ridges).
    pub vector_space: bool,
}

/// Indexed triangle mesh in local space (Z-up meters).
#[derive(Clone, Debug, Default)]
pub struct Mesh {
    pub name: String,
    pub positions: Vec<Vec3>,
    pub normals: Vec<Vec3>,
    pub uvs: Vec<Vec2>,
    /// Optional tangent `[tx, ty, tz, handedness]` (matches glTF `TANGENT` / Hullyeah normal baking).
    pub tangents: Vec<[f32; 4]>,
    /// Optional per-vertex linear RGBA color (matches glTF `COLOR_0`). Empty when absent.
    pub colors: Vec<[f32; 4]>,
    pub indices: Vec<[u32; 3]>,
    /// Per-triangle material index into `Scene::materials`.
    pub tri_materials: Vec<u32>,
    pub bounds: Aabb,
    /// Source-face provenance records from a modeling kernel (glTF `SCULTA_provenance`).
    pub provenance: Vec<ProvenanceRecord>,
    /// Per-triangle index into `provenance` (`u32::MAX` = no record). Empty when the mesh has none.
    pub tri_provenance: Vec<u32>,
    /// Optional native 3D hair/fur polyline curve groom (enables Metal 3 hardware round curves on GPU
    /// while keeping triangle fallback geometry for CPU / glTF export).
    pub curves: Option<crate::HairGroom>,
}

/// One source face group as written by Sculta: persistent lineage (unique within its part),
/// creating operation id, and semantic face tags.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct ProvenanceRecord {
    pub lineage: u64,
    pub op: u32,
    pub tags: Vec<String>,
}

/// The geometry a critique question is about, and how to sample the rest of the image.
/// A triangle is in focus when it passes every non-empty filter. See `focus(...)` in Jolteon-Pipe.
#[derive(Clone, Debug, PartialEq)]
pub struct FocusSpec {
    /// Object (glTF node / part) names.
    pub parts: Vec<String>,
    /// Face tags; a triangle passes when its record has any of them.
    pub tags: Vec<String>,
    /// Face lineage ids.
    pub lineages: Vec<u64>,
    /// Samples every pixel takes; pixels whose paths touched the focus continue to the full `spp`.
    pub context_spp: u32,
    /// Pixel radius by which the touched set is grown before the remaining samples.
    pub dilate: u32,
}

impl Default for FocusSpec {
    fn default() -> Self {
        Self { parts: Vec::new(), tags: Vec::new(), lineages: Vec::new(), context_spp: 4, dilate: 1 }
    }
}

impl FocusSpec {
    /// Whether triangle `tri` of `mesh`, drawn as object `obj_name`, is in focus.
    pub fn selects(&self, obj_name: &str, mesh: &Mesh, tri: usize) -> bool {
        if !self.parts.is_empty() && !self.parts.iter().any(|p| p == obj_name) {
            return false;
        }
        if self.tags.is_empty() && self.lineages.is_empty() {
            return true;
        }
        let Some(rec) = mesh.tri_provenance.get(tri).and_then(|&r| mesh.provenance.get(r as usize)) else {
            return false;
        };
        (self.tags.is_empty() || rec.tags.iter().any(|t| self.tags.contains(t)))
            && (self.lineages.is_empty() || self.lineages.contains(&rec.lineage))
    }
}

impl Mesh {
    pub fn recompute_bounds(&mut self) {
        let mut b = Aabb::EMPTY;
        for &p in &self.positions {
            b.grow_point(p);
        }
        self.bounds = b;
    }

    pub fn ensure_normals(&mut self) {
        if self.normals.len() == self.positions.len() && !self.normals.is_empty() {
            return;
        }
        let mut acc = vec![Vec3::ZERO; self.positions.len()];
        for &[i0, i1, i2] in &self.indices {
            let (p0, p1, p2) = (
                self.positions[i0 as usize],
                self.positions[i1 as usize],
                self.positions[i2 as usize],
            );
            let fn_ = (p1 - p0).cross(p2 - p0);
            acc[i0 as usize] += fn_;
            acc[i1 as usize] += fn_;
            acc[i2 as usize] += fn_;
        }
        self.normals = acc.into_iter().map(|n| n.normalize()).collect();
    }

    pub fn ensure_uvs(&mut self) {
        if self.uvs.len() == self.positions.len() && !self.uvs.is_empty() {
            return;
        }
        // Box/triplanar fallback UVs so materials always have deterministic UVs
        self.uvs = self.positions.iter().enumerate().map(|(i, &p)| {
            let n = self.normals.get(i).copied().unwrap_or(Vec3::Z).abs();
            if n.z >= n.x && n.z >= n.y {
                Vec2::new(p.x, p.y)
            } else if n.x >= n.y {
                Vec2::new(p.y, p.z)
            } else {
                Vec2::new(p.x, p.z)
            }
        }).collect();
    }

    pub fn ensure_tangents(&mut self) {
        if self.tangents.len() == self.positions.len() && !self.tangents.is_empty() {
            return;
        }
        self.ensure_normals();
        self.ensure_uvs();
        let n_verts = self.positions.len();
        let mut tan1 = vec![Vec3::ZERO; n_verts];
        let mut tan2 = vec![Vec3::ZERO; n_verts];
        for &[i0, i1, i2] in &self.indices {
            let (i0, i1, i2) = (i0 as usize, i1 as usize, i2 as usize);
            let e1 = self.positions[i1] - self.positions[i0];
            let e2 = self.positions[i2] - self.positions[i0];
            let du1 = self.uvs[i1].x - self.uvs[i0].x;
            let dv1 = self.uvs[i1].y - self.uvs[i0].y;
            let du2 = self.uvs[i2].x - self.uvs[i0].x;
            let dv2 = self.uvs[i2].y - self.uvs[i0].y;
            let det = du1 * dv2 - du2 * dv1;
            if det.abs() > 1e-10 {
                let r = 1.0 / det;
                let sdir = (e1 * dv2 - e2 * dv1) * r;
                let tdir = (e2 * du1 - e1 * du2) * r;
                tan1[i0] += sdir; tan1[i1] += sdir; tan1[i2] += sdir;
                tan2[i0] += tdir; tan2[i1] += tdir; tan2[i2] += tdir;
            }
        }
        self.tangents = (0..n_verts).map(|i| {
            let n = self.normals[i];
            let t = tan1[i];
            let ortho = (t - n * n.dot(t)).try_normalize().unwrap_or_else(|| {
                let up = if n.z.abs() < 0.999 { Vec3::Z } else { Vec3::X };
                up.cross(n).normalize()
            });
            let w = if n.cross(t).dot(tan2[i]) < 0.0 { -1.0 } else { 1.0 };
            [ortho.x, ortho.y, ortho.z, w]
        }).collect();
    }

    pub fn tri_count(&self) -> usize { self.indices.len() }

    /// Extract macro convex CAD ridge & multi-segment `G1` fillet segments on the undisplaced mesh.
    pub fn extract_convex_edges(&self) -> Vec<ConvexEdgeSeg> {
        if self.indices.is_empty() || self.positions.is_empty() {
            return Vec::new();
        }
        let quant = |p: Vec3| -> [i64; 3] {
            [
                (p.x as f64 * 1e6).round() as i64,
                (p.y as f64 * 1e6).round() as i64,
                (p.z as f64 * 1e6).round() as i64,
            ]
        };
        let mut canon_pos: Vec<Vec3> = Vec::new();
        let mut key_to_cid: HashMap<[i64; 3], u32> = HashMap::with_capacity(self.positions.len());
        let mut vert_cid: Vec<u32> = Vec::with_capacity(self.positions.len());
        for &p in &self.positions {
            let k = quant(p);
            let cid = *key_to_cid.entry(k).or_insert_with(|| {
                let id = canon_pos.len() as u32;
                canon_pos.push(p);
                id
            });
            vert_cid.push(cid);
        }

        #[derive(Clone, Copy)]
        struct FaceInfo {
            n: Vec3,
            area2: f32,
            opp_cid: u32,
        }
        #[derive(Clone, Copy, Default)]
        struct EdgeSlot {
            count: u8,
            f0: Option<FaceInfo>,
            f1: Option<FaceInfo>,
        }

        let mut edge_map: HashMap<(u32, u32), EdgeSlot> =
            HashMap::with_capacity(self.indices.len() * 2);
        for &[i0, i1, i2] in &self.indices {
            let (i0, i1, i2) = (i0 as usize, i1 as usize, i2 as usize);
            if i0 >= vert_cid.len() || i1 >= vert_cid.len() || i2 >= vert_cid.len() {
                continue;
            }
            let (c0, c1, c2) = (vert_cid[i0], vert_cid[i1], vert_cid[i2]);
            if c0 == c1 || c1 == c2 || c2 == c0 {
                continue;
            }
            let p0 = canon_pos[c0 as usize];
            let p1 = canon_pos[c1 as usize];
            let p2 = canon_pos[c2 as usize];
            let cross = (p1 - p0).cross(p2 - p0);
            let area2 = cross.len();
            if area2 < 1e-12 {
                continue;
            }
            let n = cross * (1.0 / area2);
            for &(a, b, opp) in &[(c0, c1, c2), (c1, c2, c0), (c2, c0, c1)] {
                let key = if a < b { (a, b) } else { (b, a) };
                let slot = edge_map.entry(key).or_default();
                if slot.count == 0 {
                    slot.f0 = Some(FaceInfo {
                        n,
                        area2,
                        opp_cid: opp,
                    });
                    slot.count = 1;
                } else if slot.count == 1 {
                    slot.f1 = Some(FaceInfo {
                        n,
                        area2,
                        opp_cid: opp,
                    });
                    slot.count = 2;
                } else {
                    slot.count = 3;
                }
            }
        }

        let mut out = Vec::new();
        for (&(ca, cb), slot) in &edge_map {
            if slot.count != 2 {
                continue;
            }
            let (Some(fa), Some(fb)) = (slot.f0, slot.f1) else {
                continue;
            };
            let dot = fa.n.dot(fb.n).clamp(-1.0, 1.0);
            if dot > 0.992 {
                continue;
            }
            let pa = canon_pos[ca as usize];
            let pb = canon_pos[cb as usize];
            let edge_len = (pb - pa).len();
            if edge_len < 1e-6 {
                continue;
            }
            let p_opp_b = canon_pos[fb.opp_cid as usize];
            let p_opp_a = canon_pos[fa.opp_cid as usize];
            let Some(dir_b) = (p_opp_b - pa).try_normalize() else {
                continue;
            };
            let Some(dir_a) = (p_opp_a - pa).try_normalize() else {
                continue;
            };
            if fa.n.dot(dir_b) > -0.02 || fb.n.dot(dir_a) > -0.02 {
                continue;
            }

            let theta = dot.acos();
            let min_alt = (fa.area2.min(fb.area2)) / edge_len;
            let r_curv = min_alt / theta.max(1e-4);
            let strength = if theta >= 0.418 {
                ((theta - 0.18) * 1.15).clamp(0.35, 1.0)
            } else if r_curv < 0.0024 {
                (((0.0024 - r_curv) / 0.0019).clamp(0.15, 0.92))
                    * ((theta / 0.418).sqrt().clamp(0.45, 1.0))
            } else {
                0.0
            };
            if strength > 0.05 {
                out.push(ConvexEdgeSeg {
                    a: pa,
                    b: pb,
                    strength,
                });
            }
        }
        out
    }

    /// Adaptively tessellate edges longer than `spec.max_edge_m` without T-junctions across hard
    /// normal/UV seams, displace vertices along welded position normals, and refresh smooth-group normals.
    pub fn displace_crack_free(&mut self, spec: &DisplaceSpec<'_>) {
        if self.indices.is_empty() || self.positions.is_empty() {
            return;
        }
        self.ensure_normals();
        self.ensure_uvs();
        if spec.vector_space && spec.height_tex.is_some() {
            self.ensure_tangents();
        }
        let had_tangents =
            self.tangents.len() == self.positions.len() && !self.tangents.is_empty();
        let had_colors =
            self.colors.len() == self.positions.len() && !self.colors.is_empty();
        let had_prov =
            self.tri_provenance.len() == self.indices.len() && !self.tri_provenance.is_empty();

        let quant_pos = |p: Vec3| -> [i64; 3] {
            [
                (p.x as f64 * 1e6).round() as i64,
                (p.y as f64 * 1e6).round() as i64,
                (p.z as f64 * 1e6).round() as i64,
            ]
        };

        let max_e = spec.max_edge_m;
        let max_tris = spec.max_tris.max(self.indices.len());
        if max_e > 1e-5 {
            let max_e2 = max_e * max_e;
            for _pass in 0..6 {
                let tri_budget_rem = max_tris.saturating_sub(self.indices.len());
                if tri_budget_rem < 2 {
                    break;
                }
                let mut canon_by_key: HashMap<[i64; 3], (Vec3, Vec3)> =
                    HashMap::with_capacity(self.positions.len());
                let mut v_keys: Vec<[i64; 3]> = Vec::with_capacity(self.positions.len());
                for (vi, &p) in self.positions.iter().enumerate() {
                    let k = quant_pos(p);
                    v_keys.push(k);
                    let entry = canon_by_key.entry(k).or_insert((p, Vec3::ZERO));
                    entry.1 += self.normals[vi];
                }
                let mut key_all_smooth: HashMap<[i64; 3], bool> =
                    HashMap::with_capacity(canon_by_key.len());
                let mut v_canon: Vec<Vec3> = Vec::with_capacity(self.positions.len());
                let mut v_weld_n: Vec<Vec3> = Vec::with_capacity(self.positions.len());
                for (vi, &k) in v_keys.iter().enumerate() {
                    let (cp, nsum) = canon_by_key[&k];
                    let wn = nsum.try_normalize().unwrap_or(self.normals[vi]);
                    v_canon.push(cp);
                    v_weld_n.push(wn);
                    let smooth_here = wn.dot(self.normals[vi]) >= 0.90;
                    key_all_smooth
                        .entry(k)
                        .and_modify(|s| *s &= smooth_here)
                        .or_insert(smooth_here);
                }

                // Pass-atomic crack-free edge selection: collect ALL unique geometric edges exceeding
                // `max_e`, sort longest-first, and commit a fixed edge set BEFORE splitting ANY
                // triangle so every incident face across every UV/normal seam splits the exact same
                // geometric edges at the exact same canonical 3D midpoint (zero T-junction pinholes!).
                let canon_gkey = |ka: [i64; 3], kb: [i64; 3]| -> ([i64; 3], [i64; 3]) {
                    if ka <= kb { (ka, kb) } else { (kb, ka) }
                };
                let mut candidate_edges: HashMap<([i64; 3], [i64; 3]), (f32, Vec3, Vec3, Vec3, Vec3)> =
                    HashMap::new();
                for &[i0, i1, i2] in &self.indices {
                    for (a, b) in [(i0, i1), (i1, i2), (i2, i0)] {
                        let ka = v_keys[a as usize];
                        let kb = v_keys[b as usize];
                        if ka == kb {
                            continue;
                        }
                        let pa = v_canon[a as usize];
                        let pb = v_canon[b as usize];
                        let d2 = (pb - pa).len_sq();
                        if d2 <= max_e2 {
                            continue;
                        }
                        let gk = canon_gkey(ka, kb);
                        candidate_edges.entry(gk).or_insert_with(|| {
                            if ka <= kb {
                                (d2, pa, pb, v_weld_n[a as usize], v_weld_n[b as usize])
                            } else {
                                (d2, pb, pa, v_weld_n[b as usize], v_weld_n[a as usize])
                            }
                        });
                    }
                }
                if candidate_edges.is_empty() {
                    break;
                }
                // Splitting an edge adds <= 2 triangles (1 per adjacent face); sort longest-first
                // if capping to `max_tris` so large triangles refine uniformly with 0 T-junctions.
                let max_split_edges = (tri_budget_rem / 2).max(1);
                let mut edge_list: Vec<(([i64; 3], [i64; 3]), f32, Vec3, Vec3, Vec3, Vec3)> =
                    candidate_edges
                        .into_iter()
                        .map(|(gk, (d2, pa, pb, na, nb))| (gk, d2, pa, pb, na, nb))
                        .collect();
                if edge_list.len() > max_split_edges {
                    edge_list.select_nth_unstable_by(max_split_edges, |x, y| {
                        y.1.total_cmp(&x.1)
                    });
                    edge_list.truncate(max_split_edges);
                }

                let mut split_geom_mid: HashMap<([i64; 3], [i64; 3]), Vec3> =
                    HashMap::with_capacity(edge_list.len());
                for (gk, _, pa, pb, na_w, nb_w) in edge_list {
                    let mid_lin = (pa + pb) * 0.5;
                    let sm_a = key_all_smooth.get(&gk.0).copied().unwrap_or(false);
                    let sm_b = key_all_smooth.get(&gk.1).copied().unwrap_or(false);
                    let mid_pos = if spec.smooth_subdiv && sm_a && sm_b && na_w.dot(nb_w) >= 0.82 {
                        let proj_a = mid_lin - na_w * (mid_lin - pa).dot(na_w);
                        let proj_b = mid_lin - nb_w * (mid_lin - pb).dot(nb_w);
                        let mid_phong = (proj_a + proj_b) * 0.5;
                        mid_lin.lerp(mid_phong, 0.75)
                    } else {
                        mid_lin
                    };
                    split_geom_mid.insert(gk, mid_pos);
                }

                let mut attr_edge_mid: HashMap<(u32, u32), u32> = HashMap::new();
                let mut next_tris: Vec<[u32; 3]> = Vec::with_capacity(self.indices.len() * 2);
                let mut next_mats: Vec<u32> = Vec::with_capacity(self.tri_materials.len() * 2);
                let mut next_prov: Vec<u32> = if had_prov {
                    Vec::with_capacity(self.tri_provenance.len() * 2)
                } else {
                    Vec::new()
                };
                let mut any_split = false;

                for (ti, &[i0, i1, i2]) in self.indices.iter().enumerate() {
                    let mat_id = self.tri_materials.get(ti).copied().unwrap_or(0);
                    let prov_id = if had_prov { self.tri_provenance[ti] } else { u32::MAX };

                    let mut split_edge = |a: u32, b: u32| -> Option<u32> {
                        let gk = canon_gkey(v_keys[a as usize], v_keys[b as usize]);
                        let &mid_pos = split_geom_mid.get(&gk)?;
                        let key = if a < b { (a, b) } else { (b, a) };
                        if let Some(&mid) = attr_edge_mid.get(&key) {
                            return Some(mid);
                        }
                        let na_split = self.normals[a as usize];
                        let nb_split = self.normals[b as usize];
                        let na_w = v_weld_n[a as usize];
                        let nb_w = v_weld_n[b as usize];
                        let mid_n = (na_split + nb_split)
                            .try_normalize()
                            .unwrap_or(na_split);
                        let mid_wn = (na_w + nb_w).try_normalize().unwrap_or(mid_n);
                        let mid_uv = (self.uvs[a as usize] + self.uvs[b as usize]) * 0.5;
                        let new_idx = self.positions.len() as u32;
                        self.positions.push(mid_pos);
                        v_canon.push(mid_pos);
                        v_weld_n.push(mid_wn);
                        v_keys.push(quant_pos(mid_pos));
                        self.normals.push(mid_n);
                        self.uvs.push(mid_uv);
                        if had_tangents {
                            let ta = self.tangents[a as usize];
                            let tb = self.tangents[b as usize];
                            let t = Vec3::new(ta[0] + tb[0], ta[1] + tb[1], ta[2] + tb[2])
                                .try_normalize()
                                .unwrap_or(Vec3::X);
                            self.tangents.push([t.x, t.y, t.z, ta[3]]);
                        }
                        if had_colors {
                            let ca = self.colors[a as usize];
                            let cb = self.colors[b as usize];
                            self.colors.push([
                                0.5 * (ca[0] + cb[0]),
                                0.5 * (ca[1] + cb[1]),
                                0.5 * (ca[2] + cb[2]),
                                0.5 * (ca[3] + cb[3]),
                            ]);
                        }
                        attr_edge_mid.insert(key, new_idx);
                        Some(new_idx)
                    };

                    let m01 = split_edge(i0, i1);
                    let m12 = split_edge(i1, i2);
                    let m20 = split_edge(i2, i0);
                    let count =
                        u8::from(m01.is_some()) + u8::from(m12.is_some()) + u8::from(m20.is_some());
                    if count > 0 {
                        any_split = true;
                    }
                    let mut push_tri = |t: [u32; 3]| {
                        next_tris.push(t);
                        next_mats.push(mat_id);
                        if had_prov {
                            next_prov.push(prov_id);
                        }
                    };

                    match (m01, m12, m20) {
                        (None, None, None) => push_tri([i0, i1, i2]),
                        (Some(m), None, None) => {
                            push_tri([i0, m, i2]);
                            push_tri([m, i1, i2]);
                        }
                        (None, Some(m), None) => {
                            push_tri([i1, m, i0]);
                            push_tri([m, i2, i0]);
                        }
                        (None, None, Some(m)) => {
                            push_tri([i2, m, i1]);
                            push_tri([m, i0, i1]);
                        }
                        (Some(a), Some(b), None) => {
                            push_tri([a, i1, b]);
                            let d_a2 = (v_canon[a as usize] - v_canon[i2 as usize]).len_sq();
                            let d_b0 = (v_canon[b as usize] - v_canon[i0 as usize]).len_sq();
                            if d_a2 <= d_b0 {
                                push_tri([i0, a, i2]);
                                push_tri([a, b, i2]);
                            } else {
                                push_tri([i0, a, b]);
                                push_tri([i0, b, i2]);
                            }
                        }
                        (None, Some(a), Some(b)) => {
                            push_tri([a, i2, b]);
                            let d_a0 = (v_canon[a as usize] - v_canon[i0 as usize]).len_sq();
                            let d_b1 = (v_canon[b as usize] - v_canon[i1 as usize]).len_sq();
                            if d_a0 <= d_b1 {
                                push_tri([i1, a, i0]);
                                push_tri([a, b, i0]);
                            } else {
                                push_tri([i1, a, b]);
                                push_tri([i1, b, i0]);
                            }
                        }
                        (Some(b), None, Some(a)) => {
                            push_tri([a, i0, b]);
                            let d_a1 = (v_canon[a as usize] - v_canon[i1 as usize]).len_sq();
                            let d_b2 = (v_canon[b as usize] - v_canon[i2 as usize]).len_sq();
                            if d_a1 <= d_b2 {
                                push_tri([i2, a, i1]);
                                push_tri([a, b, i1]);
                            } else {
                                push_tri([i2, a, b]);
                                push_tri([i2, b, i1]);
                            }
                        }
                        (Some(a), Some(b), Some(c)) => {
                            push_tri([i0, a, c]);
                            push_tri([a, i1, b]);
                            push_tri([c, b, i2]);
                            push_tri([a, b, c]);
                        }
                    }
                }
                self.indices = next_tris;
                self.tri_materials = next_mats;
                if had_prov {
                    self.tri_provenance = next_prov;
                }
                if !any_split {
                    break;
                }
            }
        }

        let has_proc = spec.detail.has_procedural_grain();
        let has_tex = spec.height_tex.is_some() && spec.tex_amplitude_m.abs() > 1e-8;
        if !has_proc && !has_tex {
            self.recompute_bounds();
            return;
        }

        #[derive(Default)]
        struct PosGroup {
            pos_local: Vec3,
            n_sum_local: Vec3,
            tex_disp_sum_world: Vec3,
            tex_h_sum: f32,
            count: u32,
        }

        let mut groups: Vec<PosGroup> = Vec::new();
        let mut key_to_gid: HashMap<[i64; 3], usize> = HashMap::with_capacity(self.positions.len());
        let mut vert_gid: Vec<usize> = Vec::with_capacity(self.positions.len());

        for &p in &self.positions {
            let k = quant_pos(p);
            let gid = *key_to_gid.entry(k).or_insert_with(|| {
                let id = groups.len();
                groups.push(PosGroup {
                    pos_local: p,
                    ..PosGroup::default()
                });
                id
            });
            groups[gid].count += 1;
            vert_gid.push(gid);
        }

        for &[i0, i1, i2] in &self.indices {
            let p0 = self.positions[i0 as usize];
            let p1 = self.positions[i1 as usize];
            let p2 = self.positions[i2 as usize];
            let fn_area = (p1 - p0).cross(p2 - p0);
            groups[vert_gid[i0 as usize]].n_sum_local += fn_area;
            groups[vert_gid[i1 as usize]].n_sum_local += fn_area;
            groups[vert_gid[i2 as usize]].n_sum_local += fn_area;
        }

        let inv_world = spec.world_from_local.inverse();

        // UV-seam-safe per-vertex texture evaluation: sample each vertex at its OWN UV (never
        // averaging across UV seams where u=0.0 and u=1.0 would midpoint-teleport to u=0.5!),
        // then average the resulting scalar height / world displacement vector across welded group `gid`.
        if let Some(tex) = spec.height_tex {
            if spec.tex_amplitude_m.abs() > 1e-8 {
                let mid = spec.midlevel;
                let scale_factor = if (mid - 0.5).abs() < 1e-4 { 2.0 } else { 1.0 };
                if matches!(spec.mapping, TextureMapping::Uv) {
                    for vi in 0..self.positions.len() {
                        let gid = vert_gid[vi];
                        let uv = self.uvs[vi];
                        let uv_x = spec.uv_transform.apply([uv.x, uv.y]);
                        let s = tex.sample_bilinear(uv_x[0], uv_x[1]);
                        if spec.vector_space && had_tangents {
                            let dx = (s.x - mid) * scale_factor * spec.tex_amplitude_m;
                            let dy = (s.y - mid) * scale_factor * spec.tex_amplitude_m;
                            let dz = (s.z - mid) * scale_factor * spec.tex_amplitude_m;
                            let n_w = Mat4::transform_normal_with_inv(inv_world, self.normals[vi])
                                .try_normalize()
                                .unwrap_or(Vec3::Z);
                            let tv = self.tangents[vi];
                            let t_raw = spec
                                .world_from_local
                                .transform_vector(Vec3::new(tv[0], tv[1], tv[2]));
                            let t_w = (t_raw - n_w * n_w.dot(t_raw))
                                .try_normalize()
                                .unwrap_or_else(|| {
                                    let up = if n_w.z.abs() < 0.99 { Vec3::Z } else { Vec3::X };
                                    up.cross(n_w).normalize()
                                });
                            let b_w = n_w.cross(t_w) * tv[3];
                            groups[gid].tex_disp_sum_world += t_w * dx + b_w * dy + n_w * dz;
                        } else {
                            groups[gid].tex_h_sum += (s.x - mid) * scale_factor * spec.tex_amplitude_m;
                        }
                    }
                }
            }
        }

        let mut group_delta_local: Vec<Vec3> = Vec::with_capacity(groups.len());

        for g in &groups {
            let n_loc = g.n_sum_local.try_normalize().unwrap_or(Vec3::Z);
            let p_world = spec.world_from_local.transform_point(g.pos_local);
            let n_world = Mat4::transform_normal_with_inv(inv_world, n_loc)
                .try_normalize()
                .unwrap_or(n_loc);

            let mut disp_world = Vec3::ZERO;
            if has_proc {
                let (hp, _) = spec.detail.eval_grain_height_and_grad(p_world);
                disp_world += n_world * hp;
            }
            if let Some(tex) = spec.height_tex {
                if spec.tex_amplitude_m.abs() > 1e-8 {
                    let inv_c = 1.0 / g.count.max(1) as f32;
                    match spec.mapping {
                        TextureMapping::Uv => {
                            if spec.vector_space && had_tangents {
                                disp_world += g.tex_disp_sum_world * inv_c;
                            } else {
                                disp_world += n_world * (g.tex_h_sum * inv_c);
                            }
                        }
                        TextureMapping::Triplanar { scale } => {
                            let mid = spec.midlevel;
                            let scale_factor = if (mid - 0.5).abs() < 1e-4 { 2.0 } else { 1.0 };
                            let sc = scale.max(1e-4);
                            let ax = n_world.x.abs();
                            let ay = n_world.y.abs();
                            let az = n_world.z.abs();
                            let (wx, wy, wz) = (
                                ax * ax * ax * ax,
                                ay * ay * ay * ay,
                                az * az * az * az,
                            );
                            let inv = 1.0 / (wx + wy + wz).max(1e-6);
                            let h_raw = tex.sample_bilinear(p_world.y * sc, p_world.z * sc).x * (wx * inv)
                                + tex.sample_bilinear(p_world.x * sc, p_world.z * sc).x * (wy * inv)
                                + tex.sample_bilinear(p_world.x * sc, p_world.y * sc).x * (wz * inv);
                            disp_world += n_world * ((h_raw - mid) * scale_factor * spec.tex_amplitude_m);
                        }
                    }
                }
            }

            let p_world_disp = p_world + disp_world;
            let p_local_disp = inv_world.transform_point(p_world_disp);
            group_delta_local.push(p_local_disp - g.pos_local);
        }

        let mut smooth_keys: Vec<(usize, [i32; 3])> = Vec::with_capacity(self.positions.len());
        let mut smooth_map: HashMap<(usize, [i32; 3]), usize> =
            HashMap::with_capacity(self.positions.len());
        let mut vert_sid: Vec<usize> = Vec::with_capacity(self.positions.len());
        for (vi, &n) in self.normals.iter().enumerate() {
            let gid = vert_gid[vi];
            let nk = [
                (n.x * 200.0).round() as i32,
                (n.y * 200.0).round() as i32,
                (n.z * 200.0).round() as i32,
            ];
            let sid = *smooth_map.entry((gid, nk)).or_insert_with(|| {
                let id = smooth_keys.len();
                smooth_keys.push((gid, nk));
                id
            });
            vert_sid.push(sid);
            self.positions[vi] = groups[gid].pos_local + group_delta_local[gid];
        }

        let mut smooth_acc = vec![Vec3::ZERO; smooth_keys.len()];
        for &[i0, i1, i2] in &self.indices {
            let p0 = self.positions[i0 as usize];
            let p1 = self.positions[i1 as usize];
            let p2 = self.positions[i2 as usize];
            let fn_area = (p1 - p0).cross(p2 - p0);
            smooth_acc[vert_sid[i0 as usize]] += fn_area;
            smooth_acc[vert_sid[i1 as usize]] += fn_area;
            smooth_acc[vert_sid[i2 as usize]] += fn_area;
        }

        for (vi, &sid) in vert_sid.iter().enumerate() {
            if let Some(nn) = smooth_acc[sid].try_normalize() {
                self.normals[vi] = nn;
                if had_tangents {
                    let t_old = self.tangents[vi];
                    let tv = Vec3::new(t_old[0], t_old[1], t_old[2]);
                    if let Some(to) = (tv - nn * nn.dot(tv)).try_normalize() {
                        self.tangents[vi] = [to.x, to.y, to.z, t_old[3]];
                    }
                }
            }
        }
        self.recompute_bounds();
    }
}

/// Scene object instance referencing a `Mesh`.
#[derive(Clone, Debug)]
pub struct SceneObject {
    pub id: u32,
    pub name: String,
    pub mesh_idx: usize,
    pub transform: Mat4,
    pub inv_transform: Mat4,
    pub material_override: Option<u32>,
    pub is_hero: bool,
    pub is_shadow_catcher: bool,
    pub visible: bool,
    /// When `false` (e.g. studio `flag_card` negative-fill absorbers), primary camera rays pass straight
    /// through while secondary bounce and shadow rays interact at full physical opacity.
    pub visible_camera: bool,
    pub casts_shadow: bool,
    /// Automatically flagged for `UCX_*` / `UBX_*` / `USP_*` collision hulls (e.g. from Hullyeah).
    pub is_collision_hull: bool,
    /// Optional LOD index parsed from `*_LOD1` / `*_LOD2` (default 0 = base mesh).
    pub lod_level: u8,
    /// 32-bit light-linking membership mask (default `1` = default set; illuminated by light `L` iff `(L.light_link_mask & obj.light_link_bits) != 0`).
    pub light_link_bits: u32,
    /// 32-bit shadow-linking membership mask (default `1` = default set; casts shadow for light `L` iff `(L.shadow_link_mask & obj.shadow_link_bits) != 0`).
    pub shadow_link_bits: u32,
}

impl SceneObject {
    pub fn new(id: u32, name: impl Into<String>, mesh_idx: usize) -> Self {
        Self {
            id,
            name: name.into(),
            mesh_idx,
            transform: Mat4::IDENTITY,
            inv_transform: Mat4::IDENTITY,
            material_override: None,
            is_hero: true,
            is_shadow_catcher: false,
            visible: true,
            visible_camera: true,
            casts_shadow: true,
            is_collision_hull: false,
            lod_level: 0,
            light_link_bits: 1,
            shadow_link_bits: 1,
        }
    }

    pub fn set_transform(&mut self, m: Mat4) {
        self.transform = m;
        self.inv_transform = m.inverse();
    }
}

#[derive(Clone, Copy, Debug, PartialEq)]
pub enum CameraProjection {
    Perspective,
    Orthographic { ortho_scale: f32 },
}

/// Physical camera with Blender-exact lens/sensor/shift/DoF parity.
#[derive(Clone, Copy, Debug)]
pub struct Camera {
    pub pos: Vec3,
    pub target: Vec3,
    pub up: Vec3,
    /// Vertical field of view in degrees (auto-computed if focal_length_mm is set via `from_lens`).
    pub fov_y_deg: f32,
    pub focal_length_mm: f32,
    pub sensor_width_mm: f32,
    /// Architectural lens shift (fraction of sensor width/height; 0 = centered).
    pub shift_x: f32,
    pub shift_y: f32,
    /// Depth of field: `0.0` disables thin-lens aperture (pinhole).
    pub f_stop: f32,
    pub focus_distance: f32,
    pub aperture_blades: u32,
    pub aperture_rotation: f32,
    pub aperture_ratio: f32,
    pub z_near: f32,
    pub z_far: f32,
    pub projection: CameraProjection,
}

impl Default for Camera {
    fn default() -> Self {
        Self {
            pos: Vec3::new(3.0, -4.0, 2.4),
            target: Vec3::new(0.0, 0.0, 0.5),
            up: Vec3::Z,
            fov_y_deg: 40.0,
            focal_length_mm: 50.0,
            sensor_width_mm: 36.0,
            shift_x: 0.0,
            shift_y: 0.0,
            f_stop: 0.0,
            focus_distance: 5.0,
            aperture_blades: 0,
            aperture_rotation: 0.0,
            aperture_ratio: 1.0,
            z_near: 0.05,
            z_far: 1000.0,
            projection: CameraProjection::Perspective,
        }
    }
}

impl Camera {
    /// Radius in scene meters of the perspective camera's circular aperture.
    pub fn aperture_radius(&self) -> f32 {
        if matches!(self.projection, CameraProjection::Perspective)
            && self.f_stop > 0.01 && self.focus_distance > 0.05 {
            0.0005 * self.focal_length_mm / self.f_stop
        } else {
            0.0
        }
    }

    /// Compute orthonormal camera basis `(right, up, forward)` in Z-up world space.
    pub fn basis(&self) -> (Vec3, Vec3, Vec3) {
        let forward = (self.target - self.pos).normalize();
        let up_ref = if forward.dot(self.up).abs() > 0.999 { Vec3::Y } else { self.up };
        let right = forward.cross(up_ref).normalize();
        let up = right.cross(forward).normalize();
        (right, up, forward)
    }

    pub fn set_lens_mm(&mut self, focal_mm: f32, sensor_width_mm: f32, aspect: f32) {
        self.focal_length_mm = focal_mm.max(1.0);
        self.sensor_width_mm = sensor_width_mm.max(1.0);
        let fov_x = 2.0 * (0.5 * self.sensor_width_mm / self.focal_length_mm).atan();
        let fov_y = 2.0 * ((fov_x * 0.5).tan() / aspect.max(0.01)).atan();
        self.fov_y_deg = fov_y * (180.0 / PI);
    }

    /// Position camera to frame a world-space AABB at given azimuth/elevation (deg) and fill factor.
    pub fn frame_aabb(&mut self, bounds: Aabb, fill: f32, az_deg: f32, el_deg: f32, aspect: f32) {
        if !bounds.is_valid() { return; }
        let center = bounds.center();
        let ext = bounds.extent();
        let radius = (ext.len() * 0.5).max(0.01);
        let az = az_deg * (PI / 180.0);
        let el = el_deg * (PI / 180.0);
        // Convention: az=0 sits on -Y looking toward +Y (standard Blender front view), +az orbits CCW around +Z.
        let dir_from_target = Vec3::new(
            az.sin() * el.cos(),
            -az.cos() * el.cos(),
            el.sin(),
        ).normalize();
        let half_fov_y = (self.fov_y_deg * 0.5 * PI / 180.0).max(0.05);
        let half_fov_x = (half_fov_y.tan() * aspect.max(0.1)).atan();
        let min_half_fov = half_fov_y.min(half_fov_x);
        let fill_clamped = fill.clamp(0.15, 3.0);
        let dist = radius / (min_half_fov.sin() * fill_clamped);
        self.target = center;
        self.pos = center + dir_from_target * dist;
        self.up = Vec3::Z;
        self.focus_distance = dist;
    }

    /// Project a world-space point into normalized screen UV `[0,1]×[0,1]` (y=0 top) and view depth `z > 0`.
    pub fn project_point(&self, p: Vec3, aspect: f32) -> Option<(f32, f32, f32)> {
        let (right, up, forward) = self.basis();
        let rel = p - self.pos;
        let z = rel.dot(forward);
        if z <= self.z_near { return None; }
        let x = rel.dot(right);
        let y = rel.dot(up);
        match self.projection {
            CameraProjection::Perspective => {
                let half_h = (self.fov_y_deg * 0.5 * PI / 180.0).tan();
                let half_w = half_h * aspect;
                let ndc_x = x / (z * half_w) - 2.0 * self.shift_x;
                let ndc_y = y / (z * half_h) - 2.0 * self.shift_y;
                Some((0.5 * (ndc_x + 1.0), 0.5 * (1.0 - ndc_y), z))
            }
            CameraProjection::Orthographic { ortho_scale } => {
                let half_w = ortho_scale * 0.5;
                let half_h = half_w / aspect.max(0.01);
                let ndc_x = x / half_w - 2.0 * self.shift_x;
                let ndc_y = y / half_h - 2.0 * self.shift_y;
                Some((0.5 * (ndc_x + 1.0), 0.5 * (1.0 - ndc_y), z))
            }
        }
    }
}

/// Luminous efficacy linking render watts to lumens (`K_m`, as in Blender and Mitsuba).
/// A light tinted `color` emits `683 · Y(color)` lumens per watt, with `Y` the Rec.709 luminance,
/// so `lumens=`, `cd=` and `lux=` are exact for any tint and `incident()` reads `683 · Y(E)` lux.
pub const LUMENS_PER_WATT: f32 = 683.0;

#[derive(Clone, Copy, Debug)]
pub enum LightKind {
    AreaRect { size_x: f32, size_y: f32, spread_rad: f32 },
    AreaDisk { radius: f32, spread_rad: f32 },
    Sun { angular_diameter_rad: f32 },
    Point { radius: f32 },
    Spot { radius: f32, outer_angle_rad: f32, blend: f32 },
}

/// Physical light using exact Cycles photometric normalization.
#[derive(Clone, Debug)]
pub struct Light {
    /// A visible mesh supplies the radiance on rays that hit this area light.
    pub mesh_emitter: bool,
    /// Angular emission sampled over azimuth and squared sine of polar angle.
    pub angular_profile: Option<(u32, f32)>,
    pub visible_camera: bool,
    pub name: String,
    pub kind: LightKind,
    pub pos: Vec3,
    /// Unit direction the light shines toward (for Sun/Area/Spot).
    pub dir: Vec3,
    pub up: Vec3,
    /// Linear RGB tint (or converted from Kelvin).
    pub color: Vec3,
    /// Watts for Point/Spot/Area; W/m² irradiance for Sun.
    pub power: f32,
    /// Cycles Light Falloff smoothing in squared scene units.
    pub falloff_smooth: f32,
    /// Studio softbox UV edge feathering (`0.0` = sharp uniform edge, `0.0..=0.98` = flux-conserving smoothstep baffle roll-off).
    pub feather: f32,
    /// 32-bit light-linking mask (`u32::MAX` = illuminates all objects; otherwise only objects where `(light_link_mask & obj.light_link_bits) != 0`).
    pub light_link_mask: u32,
    /// 32-bit shadow-linking mask (`u32::MAX` = all shadow-casting objects occlude this light; otherwise only objects where `(shadow_link_mask & obj.shadow_link_bits) != 0`).
    pub shadow_link_mask: u32,
    /// Optional named Light Group for additive multi-layer OpenEXR relighting AOVs (`LightGroup_<name>`).
    pub group: Option<String>,
}

impl Light {
    pub fn area_rect(name: impl Into<String>, pos: Vec3, target: Vec3, size_x: f32, size_y: f32, color: Vec3, power: f32) -> Self {
        let dir = (target - pos).normalize();
        let up = if dir.z.abs() > 0.99 { Vec3::Y } else { Vec3::Z };
        Self {
            name: name.into(),
            mesh_emitter: false,
            angular_profile: None,
            falloff_smooth: 0.0,
            feather: 0.0,
            visible_camera: false,
            kind: LightKind::AreaRect { size_x: size_x.max(0.01), size_y: size_y.max(0.01), spread_rad: PI },
            pos,
            dir,
            up,
            color,
            power,
            light_link_mask: u32::MAX,
            shadow_link_mask: u32::MAX,
            group: None,
        }
    }

    pub fn area_disk(name: impl Into<String>, pos: Vec3, target: Vec3, radius: f32, color: Vec3, power: f32) -> Self {
        let dir = (target - pos).normalize();
        let up = if dir.z.abs() > 0.99 { Vec3::Y } else { Vec3::Z };
        Self {
            name: name.into(),
            mesh_emitter: false,
            angular_profile: None,
            falloff_smooth: 0.0,
            feather: 0.0,
            visible_camera: false,
            kind: LightKind::AreaDisk { radius: radius.max(0.005), spread_rad: PI },
            pos,
            dir,
            up,
            color,
            power,
            light_link_mask: u32::MAX,
            shadow_link_mask: u32::MAX,
            group: None,
        }
    }

    pub fn sun(name: impl Into<String>, dir_to_sun: Vec3, color: Vec3, irradiance: f32, angle_deg: f32) -> Self {
        Self {
            name: name.into(),
            mesh_emitter: false,
            angular_profile: None,
            falloff_smooth: 0.0,
            feather: 0.0,
            visible_camera: false,
            kind: LightKind::Sun { angular_diameter_rad: (angle_deg.max(0.05)) * PI / 180.0 },
            pos: Vec3::ZERO,
            dir: (-dir_to_sun).normalize(),
            up: Vec3::Z,
            color,
            power: irradiance,
            light_link_mask: u32::MAX,
            shadow_link_mask: u32::MAX,
            group: None,
        }
    }

    pub fn point(name: impl Into<String>, pos: Vec3, color: Vec3, power: f32, radius: f32) -> Self {
        Self {
            name: name.into(),
            mesh_emitter: false,
            angular_profile: None,
            falloff_smooth: 0.0,
            feather: 0.0,
            visible_camera: false,
            kind: LightKind::Point { radius: radius.max(0.0) },
            pos,
            dir: Vec3::new(0.0, 0.0, -1.0),
            up: Vec3::Y,
            color,
            power,
            light_link_mask: u32::MAX,
            shadow_link_mask: u32::MAX,
            group: None,
        }
    }

    pub fn spot(
        name: impl Into<String>,
        pos: Vec3,
        dir: Vec3,
        color: Vec3,
        power: f32,
        outer_angle_rad: f32,
        blend: f32,
        radius: f32,
    ) -> Self {
        let d = dir.normalize();
        let up = if d.z.abs() > 0.99 { Vec3::Y } else { Vec3::Z };
        Self {
            name: name.into(),
            mesh_emitter: false,
            angular_profile: None,
            falloff_smooth: 0.0,
            feather: 0.0,
            visible_camera: false,
            kind: LightKind::Spot {
                radius: radius.max(0.0),
                outer_angle_rad: outer_angle_rad.clamp(0.02, PI),
                blend: blend.clamp(0.0, 1.0),
            },
            pos,
            dir: d,
            up,
            color,
            power,
            light_link_mask: u32::MAX,
            shadow_link_mask: u32::MAX,
            group: None,
        }
    }

    /// Build orthonormal `(right, up, normal_out)` for an area light (shines along `normal_out = self.dir`).
    pub fn area_frame(&self) -> (Vec3, Vec3, Vec3) {
        let n = self.dir.normalize();
        let ref_up = if n.dot(self.up).abs() > 0.99 { Vec3::Y } else { self.up };
        let right = n.cross(ref_up).normalize();
        let up = right.cross(n).normalize();
        (right, up, n)
    }

    pub fn emitted_radiance(&self, direction: Vec3, textures: &[Texture2D]) -> Vec3 {
        let Some((id, scale)) = self.angular_profile else { return self.radiance() };
        let axis = if self.dir.z.abs() < 0.99 { Vec3::Z } else { Vec3::X };
        let tangent = self.dir.cross(axis).normalize();
        let azimuth = direction.dot(self.dir.cross(tangent)).atan2(direction.dot(tangent));
        let cosine = direction.dot(self.dir).clamp(0.0, 1.0);
        let image = &textures[id as usize];
        let half_texel = 0.5 / image.height as f32;
        let v = (1.0 - cosine * cosine).clamp(half_texel, 1.0 - half_texel);
        image.sample_bilinear(azimuth / std::f32::consts::TAU, v).xyz() * scale
    }

    /// Watts that emit one luminous lumen-equivalent of this light's tint: `1 / (683 · Y(color))`.
    fn watts_per_lumen(&self) -> f32 {
        1.0 / (LUMENS_PER_WATT * self.color.luminance().max(1e-6))
    }

    /// Fraction of a point light's isotropic flux a spot cone emits (Cycles smoothstep² falloff).
    fn spot_flux_fraction(outer_angle_rad: f32, blend: f32) -> f32 {
        let cos_o = (outer_angle_rad * 0.5).cos();
        let cos_i = (outer_angle_rad * 0.5 * (1.0 - blend.clamp(0.0, 0.99))).cos();
        // ∫ falloff(cosθ)² dω / 4π, with dω = 2π d(cosθ).
        const N: usize = 512;
        let mut acc = 0.0f64;
        for i in 0..N {
            let c = cos_o + (1.0 - cos_o) * (i as f32 + 0.5) / N as f32;
            let f = ((c - cos_o) / (cos_i - cos_o).max(1e-4)).clamp(0.0, 1.0);
            acc += (f * f) as f64;
        }
        (acc / N as f64 * (1.0 - cos_o as f64) * 0.5) as f32
    }

    /// Luminous flux in lumens leaving the light (`None` for Sun, which is specified as illuminance).
    pub fn lumens(&self) -> Option<f32> {
        let per_watt = 1.0 / self.watts_per_lumen();
        match self.kind {
            LightKind::Sun { .. } => None,
            LightKind::Spot { outer_angle_rad, blend, .. } => Some(self.power * per_watt * Self::spot_flux_fraction(outer_angle_rad, blend)),
            _ => Some(self.power * per_watt),
        }
    }

    /// Peak luminous intensity in candela (on-axis for Spot/Area, any direction for Point).
    pub fn candela(&self) -> Option<f32> {
        let per_watt = 1.0 / self.watts_per_lumen();
        match self.kind {
            LightKind::Sun { .. } => None,
            LightKind::Point { .. } | LightKind::Spot { .. } => Some(self.power * per_watt / (4.0 * PI)),
            LightKind::AreaRect { .. } | LightKind::AreaDisk { .. } => Some(self.power * per_watt / PI),
        }
    }

    /// Set `power` so the light emits `lm` lumens (Sun: lux on a surface facing it).
    pub fn set_lumens(&mut self, lm: f32) {
        let w = lm.max(0.0) * self.watts_per_lumen();
        self.power = match self.kind {
            LightKind::Spot { outer_angle_rad, blend, .. } => w / Self::spot_flux_fraction(outer_angle_rad, blend).max(1e-6),
            _ => w,
        };
    }

    /// Set `power` so the peak luminous intensity is `cd` candela (Sun: lux on a surface facing it).
    pub fn set_candela(&mut self, cd: f32) {
        let w = cd.max(0.0) * self.watts_per_lumen();
        self.power = match self.kind {
            LightKind::Sun { .. } => w,
            LightKind::Point { .. } | LightKind::Spot { .. } => w * 4.0 * PI,
            LightKind::AreaRect { .. } | LightKind::AreaDisk { .. } => w * PI,
        };
    }

    /// Set a Sun's `power` (W/m² irradiance) from illuminance in lux on a surface facing it.
    pub fn set_lux(&mut self, lux: f32) {
        self.power = lux.max(0.0) * self.watts_per_lumen();
    }

    /// Physical surface radiance (W/sr/m²) for Area lights or flux proxy for importance weighting.
    pub fn radiance(&self) -> Vec3 {
        match self.kind {
            LightKind::AreaRect { size_x, size_y, .. } => self.color * (self.power / (size_x * size_y * PI).max(1e-6)),
            LightKind::AreaDisk { radius, .. } => self.color * (self.power / (PI * radius * radius * PI).max(1e-6)),
            LightKind::Sun { .. } => self.color * self.power,
            LightKind::Point { .. } | LightKind::Spot { .. } => self.color * (self.power / (4.0 * PI)),
        }
    }

    /// Flux-conserving angular honeycomb-grid beam-spread multiplier (`1.0` when `spread_rad >= PI`).
    #[inline]
    pub fn eval_spread_shaping(spread_rad: f32, cos_l: f32) -> f32 {
        if spread_rad >= PI - 1e-4 {
            return 1.0;
        }
        let ratio = PI / spread_rad.clamp(0.08, PI);
        let p = ((ratio * ratio - 1.0) * 1.5).max(0.0);
        0.5 * (p + 2.0) * cos_l.clamp(0.0, 1.0).powf(p)
    }

    /// Exact flux-conserving softbox UV edge feathering + beam-spread multiplier on `AreaRect`
    /// (`u_norm`, `v_norm` in `[-1, 1]`). Returns exact `1.0` when `feather == 0` and `spread_rad == PI`.
    #[inline]
    pub fn eval_rect_shaping(&self, spread_rad: f32, u_norm: f32, v_norm: f32, cos_l: f32) -> f32 {
        let ang = Self::eval_spread_shaping(spread_rad, cos_l);
        let f = self.feather.clamp(0.0, 0.98);
        if f <= 1e-4 {
            return ang;
        }
        let rx = ((1.0 - u_norm.abs()) / f).clamp(0.0, 1.0);
        let ry = ((1.0 - v_norm.abs()) / f).clamp(0.0, 1.0);
        let wx = rx * rx * (3.0 - 2.0 * rx);
        let wy = ry * ry * (3.0 - 2.0 * ry);
        let mean_1d = (1.0 - 0.5 * f).max(0.05);
        ang * (wx * wy) / (mean_1d * mean_1d)
    }

    /// Exact flux-conserving softbox radial feathering + beam-spread multiplier on `AreaDisk` (`r_norm` in `[0, 1]`).
    #[inline]
    pub fn eval_disk_shaping(&self, spread_rad: f32, r_norm: f32, cos_l: f32) -> f32 {
        let ang = Self::eval_spread_shaping(spread_rad, cos_l);
        let f = self.feather.clamp(0.0, 0.98);
        if f <= 1e-4 {
            return ang;
        }
        let rt = ((1.0 - r_norm.clamp(0.0, 1.0)) / f).clamp(0.0, 1.0);
        let wr = rt * rt * (3.0 - 2.0 * rt);
        let mean_disk = (1.0 - f + 0.3 * f * f).max(0.05);
        ang * wr / mean_disk
    }
}

#[derive(Clone, Debug)]
pub enum EnvPreset {
    StudioSoft,
    Studio3Point,
    ProductDarkRim,
    ArchOvercast,
    ClearDaySky,
    GoldenHourSky,
    PhysicalSky {
        sun_elevation_deg: f32,
        sun_azimuth_deg: f32,
        air_density: f32,
        dust_density: f32,
        ozone_density: f32,
        altitude_m: f32,
    },
    Solid(Vec3),
    Hdri(Texture2D),
}

/// Homogeneous or exponential height-falloff participating medium for atmospheric haze,
/// volumetric fog, and god rays across Real-Time, Fast, and Path-Traced engines.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct WorldVolume {
    /// Extinction density `sigma_t` in `m^-1` (`<= 0.0` disables volume evaluation with zero overhead).
    pub density: f32,
    /// Linear RGB single-scattering albedo (`sigma_s = color * density`, `sigma_a = (1 - color) * density`).
    pub color: Vec3,
    /// Henyey-Greenstein phase anisotropy `g` in `-0.95..=0.95` (`0.0` isotropic, `0.6..0.85` crisp god rays).
    pub anisotropy: f32,
    /// Exponential height falloff `k` (`m^-1`) above `height_base` (`0.0` = uniform volume).
    pub height_falloff: f32,
    /// Base elevation `z0` (Z-up meters) where density is full strength when `height_falloff > 0`.
    pub height_base: f32,
    /// Maximum scattering/marching distance in meters (`<= 0.0` = auto default `60.0 m`).
    pub max_distance: f32,
    /// Volumetric emission radiance per meter at base density (`Vec3::ZERO` by default).
    pub emission: Vec3,
}

impl Default for WorldVolume {
    fn default() -> Self {
        Self {
            density: 0.0,
            color: Vec3::new(0.85, 0.88, 0.92),
            anisotropy: 0.65,
            height_falloff: 0.0,
            height_base: 0.0,
            max_distance: 0.0,
            emission: Vec3::ZERO,
        }
    }
}

impl WorldVolume {
    #[inline(always)]
    pub fn is_active(&self) -> bool {
        self.density > 1e-6
    }

    #[inline(always)]
    pub fn effective_max_distance(&self) -> f32 {
        if self.max_distance > 0.0 { self.max_distance } else { 60.0 }
    }

    #[inline(always)]
    pub fn clamped_anisotropy(&self) -> f32 {
        self.anisotropy.clamp(-0.95, 0.95)
    }

    #[inline(always)]
    pub fn clamped_color(&self) -> Vec3 {
        self.color.clamp(0.0, 1.0)
    }

    /// Local extinction density `rho(z)` at world height `z`.
    #[inline(always)]
    pub fn density_at(&self, z: f32) -> f32 {
        if self.height_falloff <= 1e-5 {
            self.density
        } else {
            let h = (z - self.height_base).max(0.0);
            self.density * (-self.height_falloff * h).exp()
        }
    }

    /// Exact closed-form optical depth `integral_0^t rho(o.z + s * d.z) ds`.
    #[inline]
    pub fn optical_depth(&self, o: Vec3, d: Vec3, t: f32) -> f32 {
        if !self.is_active() || t <= 0.0 {
            return 0.0;
        }
        let k = self.height_falloff;
        if k <= 1e-5 {
            return self.density * t;
        }
        let z0 = self.height_base;
        let za = o.z;
        let zb = o.z + d.z * t;
        let above_piece = |z_start: f32, z_end: f32, len: f32| -> f32 {
            let dz_k = k * (z_end - z_start);
            if dz_k.abs() < 1e-4 {
                let zm = 0.5 * (z_start + z_end);
                self.density * (-k * (zm - z0).max(0.0)).exp() * len
            } else {
                let ea = (-k * (z_start - z0).max(0.0)).exp();
                let eb = (-k * (z_end - z0).max(0.0)).exp();
                self.density * len * (ea - eb) / dz_k
            }
        };
        if za <= z0 && zb <= z0 {
            self.density * t
        } else if za >= z0 && zb >= z0 {
            above_piece(za, zb, t)
        } else {
            let t_cross = ((z0 - za) / d.z).clamp(0.0, t);
            if za < z0 {
                self.density * t_cross + above_piece(z0, zb, t - t_cross)
            } else {
                above_piece(za, z0, t_cross) + self.density * (t - t_cross)
            }
        }
    }

    /// Analytic inverse-CDF free-flight distance sample along `[0, t_seg]` (`u` in `[0, 1)`).
    /// Returns `Some(t_vol)` when a scattering/absorption event occurs before `t_seg`,
    /// or `None` when the ray transmits through to `t_seg` (exact unit weight `T / P = 1`).
    #[inline]
    pub fn sample_free_flight(&self, o: Vec3, d: Vec3, t_seg: f32, u: f32) -> Option<f32> {
        if !self.is_active() || t_seg <= 1e-6 {
            return None;
        }
        let xi = -(1.0 - u.clamp(0.0, 0.999_999)).ln();
        let tau_tot = self.optical_depth(o, d, t_seg);
        if xi >= tau_tot {
            return None;
        }
        let k = self.height_falloff;
        if k <= 1e-5 {
            return Some((xi / self.density).clamp(1e-5, t_seg));
        }
        let z0 = self.height_base;
        let invert_above = |z_start: f32, dz: f32, target_tau: f32, max_len: f32| -> f32 {
            let rho_a = self.density * (-k * (z_start - z0).max(0.0)).exp();
            if rho_a <= 1e-9 {
                return max_len;
            }
            let kd = k * dz;
            if kd.abs() < 1e-5 {
                (target_tau / rho_a).clamp(1e-5, max_len)
            } else {
                let arg = (1.0 - target_tau * kd / rho_a).max(1e-7);
                (-arg.ln() / kd).clamp(1e-5, max_len)
            }
        };
        let za = o.z;
        let zb = o.z + d.z * t_seg;
        let t_vol = if za <= z0 && zb <= z0 {
            xi / self.density
        } else if za >= z0 && zb >= z0 {
            invert_above(za, d.z, xi, t_seg)
        } else {
            let t_cross = ((z0 - za) / d.z).clamp(0.0, t_seg);
            if za < z0 {
                let tau1 = self.density * t_cross;
                if xi <= tau1 {
                    xi / self.density
                } else {
                    t_cross + invert_above(z0, d.z, xi - tau1, t_seg - t_cross)
                }
            } else {
                let tau1 = self.optical_depth(o, d, t_cross);
                if xi <= tau1 {
                    invert_above(za, d.z, xi, t_cross)
                } else {
                    t_cross + (xi - tau1) / self.density
                }
            }
        };
        Some(t_vol.clamp(1e-5, t_seg))
    }

    /// Normalized Henyey-Greenstein phase function `P_HG(cos_theta, g)` (integrates to 1 over sphere).
    #[inline(always)]
    pub fn eval_hg(cos_theta: f32, g: f32) -> f32 {
        let g = g.clamp(-0.95, 0.95);
        let g2 = g * g;
        let denom = (1.0 + g2 - 2.0 * g * cos_theta.clamp(-1.0, 1.0)).max(1e-5);
        (1.0 - g2) / (4.0 * PI * denom * denom.sqrt())
    }

    /// Exact Henyey-Greenstein importance-sampled direction around `ray_dir` (`cos_theta = dot(ray_dir, wi)`).
    #[inline]
    pub fn sample_hg(ray_dir: Vec3, g: f32, u: Vec2) -> Vec3 {
        let g = g.clamp(-0.95, 0.95);
        let cos_t = if g.abs() < 1e-3 {
            1.0 - 2.0 * u.x
        } else {
            let s = (1.0 - g * g) / (1.0 - g + 2.0 * g * u.x).max(1e-5);
            ((1.0 + g * g - s * s) / (2.0 * g)).clamp(-1.0, 1.0)
        };
        let sin_t = (1.0 - cos_t * cos_t).max(0.0).sqrt();
        let phi = crate::TAU * u.y;
        let w = ray_dir.normalize();
        let up = if w.z.abs() < 0.999 { Vec3::Z } else { Vec3::X };
        let t = up.cross(w).normalize();
        let b = w.cross(t);
        (t * (sin_t * phi.cos()) + b * (sin_t * phi.sin()) + w * cos_t).normalize()
    }
}

#[derive(Clone, Debug)]
pub struct EnvConfig {
    pub preset: EnvPreset,
    pub exposure_ev: f32,
    pub rotation_deg: f32,
    /// Camera-visible backdrop blur (`0.0` = sharp full-res env, `1.0` = maximally blurred specular mip).
    /// Does not alter scene lighting.
    pub bg_blur: f32,
    /// Relative EV offset for camera-visible sky background (`0.0` = match lighting exposure).
    /// Does not alter scene lighting.
    pub bg_exposure_ev: f32,
}

impl Default for EnvConfig {
    fn default() -> Self {
        Self {
            preset: EnvPreset::StudioSoft,
            exposure_ev: 0.0,
            rotation_deg: 0.0,
            bg_blur: 0.0,
            bg_exposure_ev: 0.0,
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ToneMapper {
    Agx,
    AgxPunchy,
    AgxHighContrast,
    PbrNeutral,
    AcesFitted,
    Filmic,
    Standard,
}

impl ToneMapper {
    pub fn from_str_opt(s: &str) -> Option<Self> {
        match s.to_ascii_lowercase().as_str() {
            "agx" => Some(Self::Agx),
            "agx_punchy" | "agx-punchy" | "punchy" => Some(Self::AgxPunchy),
            "agx_high_contrast" | "agx-high-contrast" | "high_contrast" => Some(Self::AgxHighContrast),
            "pbr_neutral" | "pbr-neutral" | "neutral" | "khronos" => Some(Self::PbrNeutral),
            "aces" | "aces_fitted" => Some(Self::AcesFitted),
            "filmic" => Some(Self::Filmic),
            "standard" | "srgb" | "none" => Some(Self::Standard),
            _ => None,
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum RenderEngineKind {
    /// Fast / EEVEE-Lite Mode: Studio hybrid raster (PCSS + Contact + LTC + MS-IBL + SSILVB + SSR).
    Fast,
    /// Real-Time Mode: 3-Cascade CSM + backface-culled SIMD V-Buffer + fast PBR/GTAO + Halton TAA / FXAA 3.11.
    Realtime,
    /// Path / Cycles-Lite Mode: BVH4 + WiVe + Woop Tri4SoA + ZSobol + Light Tree + MIS + Adaptive + À-Trous.
    Path,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum DenoiseMode {
    Off,
    Fast3x3,
    Atrous5x5,
    /// Optional runtime-loaded Intel Open Image Denoise (AOV-guided: linear HDR color + albedo + normal).
    Oidn,
}

#[derive(Clone, Copy, Debug)]
pub struct RenderConfig {
    pub width: u32,
    pub height: u32,
    pub engine: RenderEngineKind,
    pub spp: u32,
    pub max_bounces: u32,
    pub adaptive_threshold: f32,
    pub denoise: DenoiseMode,
    pub tonemap: ToneMapper,
    pub exposure_ev: f32,
    pub auto_exposure: bool,
    pub bloom_strength: f32,
    /// Procedural optical lens-dirt / combiner-glass dust scattering illuminated by bright glare (`0.0..=1.0`).
    pub lens_dirt: f32,
    /// Physical optical chromatic dispersion (spectral glare shift + quadratic lateral lens CA, `0.0..=1.0`).
    pub lens_dispersion: f32,
    pub ssr_enabled: bool,
    pub ssilvb_enabled: bool,
    pub sdf_ao_enabled: bool,
    /// Real-Time Mode: number of Halton-jittered TAA accumulation frames (1 = single-frame FXAA 3.11; >=2 = TAA).
    pub taa_frames: u32,
    /// Real-Time Mode: number of Cascaded Shadow Map splits (1..=4, default 3).
    pub csm_cascades: u32,
    /// Real-Time Mode: enable FXAA 3.11 edge AA (used on single-frame or post-TAA).
    pub fxaa_enabled: bool,
    /// Real-Time Mode: internal render resolution scale `0.5..=1.0` (Schuiten `post.cpp` pattern).
    pub rt_render_scale: f32,
    /// Real-Time Mode: post-TAA/FXAA Contrast-Adaptive Sharpening (CAS, `0.0..=1.0`, default `0.35`).
    pub rt_sharpen: f32,
    /// Real-Time / Fast Mode: stratified Vogel-disk soft shadow rays per light (`0` = auto: 1 in RT + denoiser, 2 in Fast; `1..=16`).
    pub shadow_samples: u32,
    /// Real-Time CPU Mode: trace exact BVH soft shadows for every light index `li`, not only `li == 0`
    /// (used by `--render-basis` so isolated unit-light passes match Metal GPU shadow parity and additivity).
    pub all_light_shadows: bool,
    /// Opt-in low-noise video preview mode for Real-Time GPU/CPU rendering: evaluates all lights
    /// deterministically (eliminating stochastic light-picking salt-and-pepper noise when `lights > 16`
    /// or fog `lights > 8`), pre-culls out-of-cone/backfacing punctual lights, adapts soft shadow taps
    /// by angular radius, and uses 4-tap IGN ray-traced AO.
    pub low_noise_preview: bool,
    /// Approximate one-tap shadows within pairs of stationary subpixel samples.
    /// Only available for full-resolution offline realtime renders on Metal.
    pub paired_shadows: bool,
    /// Optional minimum tap count near spherical and spot emitters in paired
    /// preview mode. Zero disables the override. The upper limit is 16.
    pub near_shadow_samples: u32,
    pub seed: u32,
    pub strict: bool,
    pub include_collision_hulls: bool,
    pub lod_level: u8,
    pub transparent_bg: bool,
    /// Dark-field studio photography mode: evaluates `EXP_OK` over foreground hero pixels (`obj_id != 0`)
    /// so intentional `#000000` dark-field studio voids pass `--strict` while under/overexposed heroes still fail.
    pub dark_field: bool,
    /// Explicit macro/bust framing mode: allows hero geometry to intentionally cross the frame border (`CLIP=0`).
    pub allow_crop: bool,
    /// Indirect bounce radiance luminance clamp (`<= 0.0` disables clamping for unbiased verification).
    pub indirect_clamp: f32,
    /// Secondary-bounce glossy roughness clamping (Filter Glossy; `false` for unbiased verification).
    pub filter_glossy: bool,
    /// World-space path guiding cell width in meters (`0.0` = disabled, `< 0.0` = auto from scene bounds).
    pub guide_cell: f32,
    /// When `true` (or when any `Light::group` is set), accumulate additive per-group linear RGB AOVs
    /// (`RenderBuffers::light_groups`, `sum(groups) == beauty`) and emit `LightGroup_<name>` layers in OpenEXR.
    pub output_light_groups: bool,
    /// When `true` and OIDN denoising is active, also denoise each `RenderBuffers::light_groups[g]`
    /// pass using the shared beauty `albedo` + `normal` auxiliary guide buffers for clean studio relighting.
    pub denoise_light_groups: bool,
}

impl Default for RenderConfig {
    fn default() -> Self {
        Self {
            width: 512,
            height: 512,
            engine: RenderEngineKind::Fast,
            spp: 16,
            max_bounces: 6,
            adaptive_threshold: 0.02,
            denoise: DenoiseMode::Atrous5x5,
            tonemap: ToneMapper::Agx,
            exposure_ev: 0.0,
            auto_exposure: false,
            bloom_strength: 0.03,
            lens_dirt: 0.0,
            lens_dispersion: 0.0,
            ssr_enabled: true,
            ssilvb_enabled: true,
            sdf_ao_enabled: false,
            taa_frames: 1,
            csm_cascades: 3,
            fxaa_enabled: true,
            rt_render_scale: 1.0,
            rt_sharpen: 0.35,
            shadow_samples: 0,
            all_light_shadows: false,
            low_noise_preview: false,
            paired_shadows: false,
            near_shadow_samples: 0,
            seed: 42,
            strict: true,
            include_collision_hulls: false,
            lod_level: 0,
            transparent_bg: false,
            dark_field: false,
            allow_crop: false,
            indirect_clamp: 10.0,
            filter_glossy: true,
            guide_cell: 0.0,
            output_light_groups: false,
            denoise_light_groups: false,
        }
    }
}

/// Authored Cycles path limits and per-sample mean RGB clamps. Zero disables a clamp.
#[derive(Clone, Copy, Debug)]
pub struct CyclesSampling {
    pub max_bounces: u32,
    pub direct_clamp: f32,
    pub indirect_clamp: f32,
}

impl CyclesSampling {
    pub fn clamp(self, c: Vec3, bounce: u32) -> Vec3 {
        let limit = if bounce == 0 { self.direct_clamp } else { self.indirect_clamp };
        let mean = (c.x.abs() + c.y.abs() + c.z.abs()) / 3.0;
        if limit > 0.0 && mean > limit { c * (limit / mean) } else { c }
    }
}

/// Undisplaced local-space convex ridge or tight CAD fillet segment for continuous physical-mm edge wear.
#[derive(Clone, Copy, Debug)]
pub struct ConvexEdgeSeg {
    pub a: Vec3,
    pub b: Vec3,
    pub strength: f32,
}

/// Physical shading preset for OBB-projected vector/raster decals.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum DecalPreset {
    #[default]
    Silkscreen,
    FoilSticker,
}

impl DecalPreset {
    pub fn from_str_opt(s: &str) -> Option<Self> {
        match s.to_ascii_lowercase().as_str() {
            "silkscreen" | "ink" | "pad_print" | "laser_mark" => Some(Self::Silkscreen),
            "foil_sticker" | "foil" | "sticker" | "vinyl" => Some(Self::FoilSticker),
            _ => None,
        }
    }
}

/// Oriented Bounding Box (OBB) decal projection frame in Z-up world space (`asset.extras.sculta_decals` or DSL).
#[derive(Clone, Debug)]
pub struct DecalAnchor {
    pub name: String,
    pub target_part: Option<String>,
    pub bind_obj_idx: Option<usize>,
    pub bind_world_from_local: Mat4,
    pub origin: Vec3,
    pub right: Vec3,
    pub up: Vec3,
    pub normal: Vec3,
    pub size: Vec3,
    pub default_preset: DecalPreset,
}

/// Active RGBA decal bound to a named [`DecalAnchor`].
#[derive(Clone, Debug)]
pub struct DecalLayer {
    pub anchor_name: String,
    pub anchor_idx: usize,
    pub texture_id: u32,
    pub preset: DecalPreset,
    pub opacity: f32,
    pub thickness_m: f32,
    pub crinkle: f32,
    pub peel: f32,
    /// Corner & edge vinyl scuff/alpha erosion strength (`0.0..1.5`).
    pub scuff: f32,
    pub roughness: f32,
}

/// Complete Scene IR shared across CPU, WASM, DSL, MCP, and future GPU crate.
/// Heavy payloads (`meshes` via `Arc<Mesh>`, `textures` via `Arc<Vec<u8>>` inside `Texture2D`)
/// make `Scene::clone()` genuinely O(1) CoW for transactional `Session::snapshot()`.
#[derive(Clone, Debug)]
pub struct Scene {
    pub meshes: Vec<std::sync::Arc<Mesh>>,
    pub mesh_convex_edges: Vec<std::sync::Arc<Vec<ConvexEdgeSeg>>>,
    pub materials: Vec<Material>,
    pub textures: Vec<Texture2D>,
    pub objects: Vec<SceneObject>,
    pub lights: Vec<Light>,
    pub decal_anchors: Vec<DecalAnchor>,
    pub decals: Vec<DecalLayer>,
    pub camera: Camera,
    /// True if `camera` was explicitly imported from a loaded `.glb`/`.gltf`/`.blend` scene.
    pub camera_from_asset: bool,
    pub view_transform: Option<ToneMapper>,
    pub exposure_ev: Option<f32>,
    pub cycles_sampling: Option<CyclesSampling>,
    pub env: EnvConfig,
    pub volume: WorldVolume,
    /// Optional 3D heterogeneous voxel smoke/fire volume (Woodcock delta tracking + blackbody).
    pub voxel_volume: Option<std::sync::Arc<crate::VoxelVolume>>,
    /// Non-fatal diagnostics (e.g. `.blend` unsupported nodes, loader warnings).
    pub warnings: Vec<String>,
    /// Fatal preflight issues when `--strict` is active (e.g. `.blend` unapplied modifiers/GeoNodes).
    pub preflight_errors: Vec<String>,
    /// Question-focused path tracing (`focus(...)`); `None` renders every pixel uniformly.
    pub focus: Option<FocusSpec>,
}

impl Default for Scene {
    fn default() -> Self {
        Self {
            meshes: Vec::new(),
            mesh_convex_edges: Vec::new(),
            materials: vec![Material::default()],
            textures: Vec::new(),
            objects: Vec::new(),
            lights: Vec::new(),
            decal_anchors: Vec::new(),
            decals: Vec::new(),
            camera: Camera::default(),
            camera_from_asset: false,
            view_transform: None,
            exposure_ev: None,
            cycles_sampling: None,
            env: EnvConfig::default(),
            volume: WorldVolume::default(),
            voxel_volume: None,
            warnings: Vec::new(),
            preflight_errors: Vec::new(),
            focus: None,
        }
    }
}

impl Scene {
    pub fn add_material(&mut self, mat: Material) -> u32 {
        let idx = self.materials.len() as u32;
        self.materials.push(mat);
        idx
    }

    pub fn add_texture(&mut self, tex: Texture2D) -> u32 {
        let idx = self.textures.len() as u32;
        self.textures.push(tex);
        idx
    }

    pub fn add_mesh(&mut self, mut mesh: Mesh) -> usize {
        mesh.ensure_normals();
        mesh.ensure_uvs();
        mesh.ensure_tangents();
        mesh.recompute_bounds();
        let edges = std::sync::Arc::new(mesh.extract_convex_edges());
        let idx = self.meshes.len();
        self.meshes.push(std::sync::Arc::new(mesh));
        self.mesh_convex_edges.push(edges);
        idx
    }

    pub fn add_displaced_mesh_from(&mut self, source_mesh_idx: usize, mesh: Mesh) -> usize {
        let edges = self
            .mesh_convex_edges
            .get(source_mesh_idx)
            .cloned()
            .unwrap_or_else(|| {
                let fallback = self
                    .meshes
                    .get(source_mesh_idx)
                    .map(|m| m.extract_convex_edges())
                    .unwrap_or_default();
                std::sync::Arc::new(fallback)
            });
        let idx = self.meshes.len();
        self.meshes.push(std::sync::Arc::new(mesh));
        if self.mesh_convex_edges.len() == idx {
            self.mesh_convex_edges.push(edges);
        } else {
            self.mesh_convex_edges.resize_with(idx, Default::default);
            self.mesh_convex_edges.push(edges);
        }
        idx
    }

    pub fn add_object(&mut self, mut obj: SceneObject) -> usize {
        obj.id = (self.objects.len() + 1) as u32;
        let idx = self.objects.len();
        self.objects.push(obj);
        idx
    }

    pub fn hero_bounds(&self, include_hulls: bool, lod_level: u8) -> Aabb {
        let mut b = Aabb::EMPTY;
        for obj in &self.objects {
            if !obj.visible || !obj.is_hero { continue; }
            if obj.is_collision_hull && !include_hulls { continue; }
            if obj.lod_level != lod_level { continue; }
            if let Some(m) = self.meshes.get(obj.mesh_idx) {
                b.grow_aabb(m.bounds.transform(obj.transform));
            }
        }
        if !b.is_valid() {
            for obj in &self.objects {
                if !obj.visible { continue; }
                if obj.is_collision_hull && !include_hulls { continue; }
                if let Some(m) = self.meshes.get(obj.mesh_idx) {
                    b.grow_aabb(m.bounds.transform(obj.transform));
                }
            }
        }
        b
    }

    pub fn object_bounds(&self, obj_idx: usize) -> Aabb {
        let Some(obj) = self.objects.get(obj_idx) else { return Aabb::EMPTY; };
        let Some(m) = self.meshes.get(obj.mesh_idx) else { return Aabb::EMPTY; };
        m.bounds.transform(obj.transform)
    }

    pub fn find_object(&self, name: &str) -> Option<usize> {
        self.objects.iter().position(|o| o.name == name)
    }

    /// True when any light restricts illumination or shadows to a subset of objects.
    pub fn has_light_linking(&self) -> bool {
        self.lights
            .iter()
            .any(|l| l.light_link_mask != u32::MAX || l.shadow_link_mask != u32::MAX)
    }

    /// True when light `light_idx` is permitted to illuminate object `obj_idx`.
    #[inline]
    pub fn light_illuminates_obj(&self, light_idx: usize, obj_idx: usize) -> bool {
        let Some(l) = self.lights.get(light_idx) else { return true };
        if l.light_link_mask == u32::MAX {
            return true;
        }
        let bits = self.objects.get(obj_idx).map(|o| o.light_link_bits).unwrap_or(1);
        (l.light_link_mask & bits) != 0
    }

    /// True when object `obj_idx` is permitted to cast shadows for light `light_idx`.
    #[inline]
    pub fn obj_shadows_light(&self, obj_idx: usize, light_idx: usize) -> bool {
        let Some(l) = self.lights.get(light_idx) else { return true };
        if l.shadow_link_mask == u32::MAX {
            return true;
        }
        let bits = self.objects.get(obj_idx).map(|o| o.shadow_link_bits).unwrap_or(1);
        (l.shadow_link_mask & bits) != 0
    }

    /// Resolve active light group AOV names (slot `0` = `"env"`, slots `1..MAX_LIGHT_GROUPS` = named groups)
    /// and the per-light group index table (`light_idx -> group_idx`).
    /// Returns empty vectors when neither `force_enable` nor any `Light::group` is active.
    pub fn resolve_light_groups(&self, force_enable: bool) -> (Vec<String>, Vec<u8>) {
        let any_explicit = self.lights.iter().any(|l| l.group.is_some());
        if !force_enable && !any_explicit {
            return (Vec::new(), Vec::new());
        }
        let sanitize = |raw: &str| -> String {
            let s: String = raw
                .chars()
                .map(|c| if c.is_ascii_alphanumeric() || c == '_' { c } else { '_' })
                .collect();
            if s.is_empty() { "light".to_string() } else { s }
        };
        let mut names = vec!["env".to_string()];
        let mut map = Vec::with_capacity(self.lights.len());
        for (li, l) in self.lights.iter().enumerate() {
            let raw_name = if let Some(ref g) = l.group {
                g.clone()
            } else if any_explicit {
                "default".to_string()
            } else if !l.name.is_empty() {
                l.name.clone()
            } else {
                format!("light_{li}")
            };
            let gname = sanitize(&raw_name);
            let idx = if let Some(pos) = names.iter().position(|n| n == &gname) {
                pos
            } else if names.len() < MAX_LIGHT_GROUPS {
                let pos = names.len();
                names.push(gname);
                pos
            } else {
                // Overflow folds into the last slot so additive conservation (`sum == beauty`) stays exact
                MAX_LIGHT_GROUPS - 1
            };
            map.push(idx as u8);
        }
        (names, map)
    }
}

#[cfg(test)]
mod volume_tests {
    use super::*;

    #[test]
    fn world_volume_optical_depth_and_free_flight_match_quadrature() {
        let vol = WorldVolume {
            density: 0.25,
            color: Vec3::new(0.8, 0.85, 0.9),
            anisotropy: 0.72,
            height_falloff: 0.4,
            height_base: 1.5,
            max_distance: 30.0,
            emission: Vec3::ZERO,
        };
        // Test ray crossing height_base both upward and downward
        for &(o, d, t) in &[
            (Vec3::new(0.0, 0.0, 0.5), Vec3::new(0.3, 0.2, 0.6).normalize(), 8.0f32),
            (Vec3::new(0.0, 0.0, 4.0), Vec3::new(0.1, -0.2, -0.8).normalize(), 6.0f32),
            (Vec3::new(0.0, 0.0, 2.5), Vec3::new(1.0, 0.0, 0.0), 5.0f32),
        ] {
            let analytic = vol.optical_depth(o, d, t);
            let n = 4096;
            let dt = t / n as f32;
            let mut quad = 0.0f32;
            for i in 0..n {
                let s = (i as f32 + 0.5) * dt;
                quad += vol.density_at(o.z + d.z * s) * dt;
            }
            assert!(
                (analytic - quad).abs() < 1e-4,
                "optical_depth mismatch: analytic={analytic} quad={quad}"
            );

            // Inverse CDF consistency: optical_depth(t_vol) == -ln(1 - u)
            for &u in &[0.1f32, 0.35, 0.65] {
                if let Some(tv) = vol.sample_free_flight(o, d, t, u) {
                    let tau_tv = vol.optical_depth(o, d, tv);
                    let expected_tau = -(1.0 - u).ln();
                    assert!(
                        (tau_tv - expected_tau).abs() < 1e-3,
                        "free-flight inverse CDF mismatch at u={u}: tau(tv)={tau_tv} expected={expected_tau}"
                    );
                }
            }
        }

        // Henyey-Greenstein normalization over sphere (integral_{-1}^1 2*pi * P_HG(mu) dmu == 1)
        for &g in &[0.0f32, 0.72, -0.5] {
            let n = 4096;
            let dmu = 2.0 / n as f32;
            let mut sum = 0.0f32;
            for i in 0..n {
                let mu = -1.0 + (i as f32 + 0.5) * dmu;
                sum += WorldVolume::eval_hg(mu, g) * (2.0 * PI) * dmu;
            }
            assert!((sum - 1.0).abs() < 1e-3, "HG integral for g={g} was {sum}");
        }
    }

    #[test]
    fn displacement_uv_seam_safe_and_phong_smooth_vs_vector() {
        // 1. UV-seam-safe height sampling: two split vertices at identical 3D position (0,0,0) with
        // u=0.0 and u=1.0 over a texture whose edges are 1.0 and center (u=0.5) is 0.0.
        // Naive UV averaging would sample u=0.5 -> height=0.0 (-amp); seam-safe sampling must give +amp!
        let mut rgba32f = Vec::with_capacity(64 * 4 * 4);
        for _y in 0..4 {
            for x in 0..64 {
                let u = (x as f32 + 0.5) / 64.0;
                let h = if (u - 0.5).abs() < 0.25 { 0.0 } else { 1.0 };
                rgba32f.extend_from_slice(&[h, h, h, 1.0]);
            }
        }
        let tex = Texture2D::from_rgba32f("seam_test", 64, 4, rgba32f);
        let mut m = Mesh {
            name: "seam_quad".into(),
            positions: vec![
                Vec3::new(0.0, 0.0, 0.0), // v0: u=0.0 (seam A)
                Vec3::new(1.0, 0.0, 0.0), // v1: u=0.1
                Vec3::new(0.0, 1.0, 0.0), // v2: u=0.0
                Vec3::new(0.0, 0.0, 0.0), // v3: u=1.0 (seam B, same 3D pos as v0)
                Vec3::new(-1.0, 0.0, 0.0), // v4: u=0.9
                Vec3::new(0.0, 1.0, 0.0), // v5: u=1.0 (same 3D pos as v2)
            ],
            normals: vec![Vec3::Z; 6],
            uvs: vec![
                Vec2::new(0.0, 0.5),
                Vec2::new(0.1, 0.5),
                Vec2::new(0.0, 0.5),
                Vec2::new(1.0, 0.5),
                Vec2::new(0.9, 0.5),
                Vec2::new(1.0, 0.5),
            ],
            indices: vec![[0, 1, 2], [3, 5, 4]],
            tri_materials: vec![0, 0],
            tri_provenance: vec![11, 22],
            ..Default::default()
        };
        let spec = DisplaceSpec {
            max_edge_m: 2.0, // no splits, isolate UV seam sampling
            max_tris: 100,
            world_from_local: Mat4::IDENTITY,
            detail: SurfaceDetail::default(),
            height_tex: Some(&tex),
            tex_amplitude_m: 0.05,
            mapping: TextureMapping::Uv,
            uv_transform: UvTransform::default(),
            midlevel: 0.5,
            smooth_subdiv: false,
            vector_space: false,
        };
        m.displace_crack_free(&spec);
        assert!(
            (m.positions[0].z - 0.05).abs() < 1e-4 && (m.positions[3].z - 0.05).abs() < 1e-4,
            "UV seam vertices must displace to +0.05 without mid-texture teleportation: v0={:?} v3={:?}",
            m.positions[0], m.positions[3]
        );
        assert_eq!(m.positions[0], m.positions[3], "UV seam must stay 100% watertight");

        // 2. Smooth Phong subdivision curves a coarse 30deg spherical patch outward toward r=1.0
        let a = 30.0f32.to_radians();
        let mut oct = Mesh {
            name: "arc".into(),
            positions: vec![
                Vec3::new(0.0, 0.0, 1.0),
                Vec3::new(a.sin(), 0.0, a.cos()),
                Vec3::new(0.0, a.sin(), a.cos()),
            ],
            normals: vec![
                Vec3::new(0.0, 0.0, 1.0),
                Vec3::new(a.sin(), 0.0, a.cos()),
                Vec3::new(0.0, a.sin(), a.cos()),
            ],
            uvs: vec![Vec2::new(0.0, 0.0), Vec2::new(1.0, 0.0), Vec2::new(0.0, 1.0)],
            indices: vec![[0, 1, 2]],
            tri_materials: vec![0],
            tri_provenance: vec![7],
            ..Default::default()
        };
        let mut oct_lin = oct.clone();
        let spec_smooth = DisplaceSpec {
            max_edge_m: 0.3,
            max_tris: 256,
            world_from_local: Mat4::IDENTITY,
            detail: SurfaceDetail::default(),
            height_tex: None,
            tex_amplitude_m: 0.0,
            mapping: TextureMapping::Uv,
            uv_transform: UvTransform::default(),
            midlevel: 0.5,
            smooth_subdiv: true,
            vector_space: false,
        };
        let mut spec_lin = spec_smooth;
        spec_lin.smooth_subdiv = false;
        oct.displace_crack_free(&spec_smooth);
        oct_lin.displace_crack_free(&spec_lin);
        let mean_r = |ms: &Mesh| ms.positions.iter().map(|p| p.len()).sum::<f32>() / ms.positions.len() as f32;
        assert!(
            mean_r(&oct) > mean_r(&oct_lin) + 0.005,
            "Phong smooth subdiv must round curved arc closer to r=1: smooth={} lin={}",
            mean_r(&oct), mean_r(&oct_lin)
        );
        assert_eq!(oct.tri_provenance.len(), oct.indices.len());
        assert!(oct.tri_provenance.iter().all(|&p| p == 7));

        // 3. Tangent-space Vector Displacement (RGB = [1.0, 0.5, 0.75] at midlevel=0.5 -> +dx along T, +0.5*dz along N)
        let vdm_tex = Texture2D::from_rgba32f("vdm", 2, 2, vec![1.0, 0.5, 0.75, 1.0].repeat(4));
        let mut vdm_mesh = Mesh {
            name: "vdm_tri".into(),
            positions: vec![Vec3::new(0.0, 0.0, 0.0), Vec3::new(1.0, 0.0, 0.0), Vec3::new(0.0, 1.0, 0.0)],
            normals: vec![Vec3::Z; 3],
            uvs: vec![Vec2::new(0.0, 0.0), Vec2::new(1.0, 0.0), Vec2::new(0.0, 1.0)],
            indices: vec![[0, 1, 2]],
            tri_materials: vec![0],
            ..Default::default()
        };
        vdm_mesh.displace_crack_free(&DisplaceSpec {
            max_edge_m: 5.0,
            max_tris: 16,
            world_from_local: Mat4::IDENTITY,
            detail: SurfaceDetail::default(),
            height_tex: Some(&vdm_tex),
            tex_amplitude_m: 0.1,
            mapping: TextureMapping::Uv,
            uv_transform: UvTransform::default(),
            midlevel: 0.5,
            smooth_subdiv: false,
            vector_space: true,
        });
        assert!(
            (vdm_mesh.positions[0].x - 0.1).abs() < 1e-4 && (vdm_mesh.positions[0].z - 0.05).abs() < 1e-4,
            "Vector displacement must shift along T (+0.1) and N (+0.05): {:?}",
            vdm_mesh.positions[0]
        );
    }
}
