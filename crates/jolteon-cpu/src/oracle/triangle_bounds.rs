// Hidden-object diagnostics cast one ray per missing object, often through the
// same large mesh. Keep the direct triangle test and its stable tie ordering.
// This is a conservative broad phase only. One local index serves all instances.
use jolteon_ir::{Aabb, Mesh, Ray, Vec3};

const BLOCK: usize = 32;
const GROUP: usize = 32;

pub(super) struct TriangleBounds {
    blocks: Vec<Aabb>,
    groups: Vec<Aabb>,
}

impl TriangleBounds {
    pub(super) fn new(mesh: &Mesh) -> Self {
        let blocks: Vec<_> = mesh
            .indices
            .chunks(BLOCK)
            .map(|tris| {
                let mut b = Aabb::EMPTY;
                for tri in tris {
                    for &index in tri {
                        if let Some(&p) = mesh.positions.get(index as usize) {
                            b.grow_point(p);
                        }
                    }
                }
                b
            })
            .collect();
        let groups = blocks
            .chunks(GROUP)
            .map(|blocks| blocks.iter().copied().fold(Aabb::EMPTY, Aabb::union))
            .collect();
        Self { blocks, groups }
    }

    pub(super) fn visit(
        &self,
        ray: &Ray,
        tris: &[[u32; 3]],
        mut intersect: impl FnMut(&[[u32; 3]]),
    ) {
        // The inverse instance transform retains the ray parameter. Expand
        // bounds by a scale-aware margin so grazes and flat blocks survive.
        let inv = Vec3::new(1. / ray.dir.x, 1. / ray.dir.y, 1. / ray.dir.z);
        let extent = ray.origin.abs() + Vec3::splat(1.);
        let intersects = |b: Aabb| {
            let margin = (extent + b.min.abs().max(b.max.abs())) * (32. * f32::EPSILON);
            let lo = (b.min - ray.origin - margin) * inv;
            let hi = (b.max - ray.origin + margin) * inv;
            // Handle parallel rays explicitly. Ignore axes with an overflowing reciprocal.
            let mut enter = ray.t_min;
            let mut exit = ray.t_max;
            for i in 0..3 {
                if inv.axis(i).is_finite() {
                    enter = enter.max(lo.axis(i).min(hi.axis(i)));
                    exit = exit.min(lo.axis(i).max(hi.axis(i)));
                } else if ray.dir.axis(i) == 0.
                    && (ray.origin.axis(i) < b.min.axis(i) - margin.axis(i)
                        || ray.origin.axis(i) > b.max.axis(i) + margin.axis(i))
                {
                    return false;
                }
            }
            enter <= exit
        };
        for (g, &bound) in self.groups.iter().enumerate() {
            if !intersects(bound) {
                continue;
            }
            let start = g * GROUP;
            for i in start..(start + GROUP).min(self.blocks.len()) {
                if intersects(self.blocks[i]) {
                    intersect(&tris[i * BLOCK..((i + 1) * BLOCK).min(tris.len())]);
                }
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::super::{compute_mesh_local_aabbs, raycast_scene_direct, transform_local_aabb};
    use super::*;
    use jolteon_ir::{Mat4, Scene, SceneObject};

    // Flat tiles exercise zero-width bounds and a final incomplete group.
    fn tiles() -> Mesh {
        let mut mesh = Mesh::default();
        for n in 0..(2 * BLOCK * GROUP + 5) {
            let i = mesh.positions.len() as u32;
            let p = Vec3::new((n % 47) as f32, (n / 47) as f32, 0.);
            mesh.positions.extend([p, p + Vec3::X, p + Vec3::Y]);
            mesh.indices.push([i, i + 1, i + 2]);
        }
        mesh
    }

    #[test]
    fn preserves_first_last_and_grazing_triangles_and_culls_irrelevant_blocks() {
        let mut mesh = tiles();
        mesh.indices.push([u32::MAX; 3]);
        let blocks = TriangleBounds::new(&mesh);
        for i in [
            0,
            BLOCK - 1,
            BLOCK,
            BLOCK * GROUP - 1,
            BLOCK * GROUP,
            mesh.indices.len() - 2,
        ] {
            let tri = mesh.indices[i];
            let start = mesh.positions[tri[0] as usize] + Vec3::Z;
            let mut visited = Vec::new();
            blocks.visit(
                &Ray::new(start, Vec3::new(-0., 0., -1.), 0., 1.),
                &mesh.indices,
                |part| visited.extend_from_slice(part),
            );
            assert!(visited.contains(&tri));
            assert!(visited.len() < mesh.indices.len() / 3);
        }
    }

    #[test]
    fn nearest_hits_agree_exactly_for_transformed_instances_and_finite_rays() {
        let mut scene = Scene::default();
        scene.meshes.push(tiles().into());
        for (i, t) in [
            Mat4::IDENTITY,
            Mat4::IDENTITY,
            Mat4::from_translation(Vec3::new(13., 8., 1.5))
                * Mat4::from_rotation_y(0.33)
                * Mat4::from_scale(Vec3::new(-0.33, 1.55, 0.125)),
        ]
        .into_iter()
        .enumerate()
        {
            let mut obj = SceneObject::new(1 + i as u32, "tile", 0);
            obj.set_transform(t);
            scene.objects.push(obj);
        }
        let local = compute_mesh_local_aabbs(&scene);
        let world: Vec<_> = scene
            .objects
            .iter()
            .enumerate()
            .map(|(i, o)| (i, transform_local_aabb(local[0], o.transform)))
            .collect();
        let index = [Some(TriangleBounds::new(&scene.meshes[0]))];
        let mut hits = [0; 3];
        for n in 0..1600 {
            let x = ((n * 1337) % 512) as f32 * 0.1 - 2.;
            let y = ((n * 83) % 487) as f32 * 0.1 - 2.;
            let dir = match n % 4 {
                0 => Vec3::new(0., -0., -1.),
                1 => Vec3::new(0.12, -0.19, -1.),
                2 => Vec3::new(1e-16, 0., -1.),
                _ => Vec3::new(0.001, 0.33, -1.),
            };
            let ray = Ray::new(
                Vec3::new(x, y, 4.),
                dir,
                1e-4,
                if n % 5 == 0 { 4. } else { 25. },
            );
            let reference = raycast_scene_direct(&scene, &world, &[], &ray);
            let result = raycast_scene_direct(&scene, &world, &index, &ray);
            assert_eq!(result, reference, "{ray:?}");
            if let Some((_, i)) = result {
                hits[i] += 1;
            }
        }
        assert!(hits[0] > 200 && hits[1] == 0 && hits[2] > 10, "{hits:?}");
    }
}
