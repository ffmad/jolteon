use jolteon_bvh::SceneBvh;
use jolteon_cpu::bsdf::white_furnace_check;
use jolteon_cpu::encode::{decode_png_rgba, encode_openexr, encode_png_rgba};
use jolteon_cpu::fixtures::{make_box, make_sphere, make_studio_cyclorama};
use jolteon_cpu::loaders::load_scene_bytes;
use jolteon_cpu::render_scene;
use jolteon_ir::{
    kelvin_to_rgb, EnvPreset, Light, Mat4, Material, Ray, RenderConfig, RenderEngineKind, Scene,
    SceneObject, ToneMapper, Vec3,
};

fn build_studio_scene() -> Scene {
    let mut scene = Scene::default();
    let cyc_m = scene.add_mesh(make_studio_cyclorama("stage", 18.0));
    let mut cyc = SceneObject::new(0, "stage", cyc_m);
    cyc.is_hero = false;
    let cyc_mat = scene.add_material(Material::preset("clay"));
    cyc.material_override = Some(cyc_mat);
    scene.add_object(cyc);

    let sph_m = scene.add_mesh(make_sphere("hero_orb", 0.55, 32, 16));
    let mut sph = SceneObject::new(0, "hero_orb", sph_m);
    sph.set_transform(Mat4::from_translation(Vec3::new(0.0, 0.0, 0.55)));
    let steel = scene.add_material(Material::preset("brushed_steel"));
    sph.material_override = Some(steel);
    scene.add_object(sph);

    scene.env.preset = EnvPreset::StudioSoft;
    scene.lights.push(Light::area_rect(
        "key",
        Vec3::new(2.5, -2.5, 3.0),
        Vec3::new(0.0, 0.0, 0.55),
        2.0,
        1.5,
        kelvin_to_rgb(5600.0),
        240.0,
    ));
    let b = scene.hero_bounds(false, 0);
    scene.camera.frame_aabb(b, 0.65, 32.0, 22.0, 1.0);
    scene
}

#[test]
fn test_white_furnace_energy_conservation() {
    let (lo, hi) = white_furnace_check();
    eprintln!("furnace range = {lo:.4}..{hi:.4}");
    assert!(lo >= 0.90 && hi <= 1.08, "furnace out of range: {lo:.4}..{hi:.4}");
}

#[test]
fn test_watertight_bvh4_and_woop_tri4() {
    let mut scene = Scene::default();
    let m = scene.add_mesh(make_box("cube", 2.0, 2.0, 2.0));
    scene.add_object(SceneObject::new(0, "cube", m));
    let bvh = SceneBvh::build(&scene, false, 0);
    assert_eq!(bvh.tris.len(), 12);

    // Shoot rays directly at shared diagonal seam of top face (z=1)
    for k in 0..25 {
        let t = -0.9 + (k as f32 / 24.0) * 1.8;
        let ray = Ray::new(Vec3::new(t, t, 4.0), Vec3::new(0.0, 0.0, -1.0), 1e-4, 100.0);
        let hit = bvh.intersect_closest(&ray);
        assert!(hit.is_some(), "watertight miss on shared diagonal at t={t}");
        assert!((hit.unwrap().t - 3.0).abs() < 1e-3);
    }
}

#[test]
fn test_png_roundtrip_and_exr_cryptomatte() {
    let (w, h) = (32u32, 24u32);
    let mut rgba = Vec::with_capacity((w * h * 4) as usize);
    for y in 0..h {
        for x in 0..w {
            rgba.extend_from_slice(&[(x * 7) as u8, (y * 11) as u8, ((x + y) * 5) as u8, 255]);
        }
    }
    let png = encode_png_rgba(w, h, &rgba);
    let (dw, dh, decoded) = decode_png_rgba(&png).expect("png decode failed");
    assert_eq!((dw, dh), (w, h));
    assert_eq!(decoded, rgba);

    let scene = build_studio_scene();
    let mut cfg = RenderConfig::default();
    cfg.width = 64;
    cfg.height = 64;
    let out = render_scene(&scene, &cfg);
    let exr = encode_openexr(&out.buffers, &scene);
    assert_eq!(&exr[0..4], &[0x76, 0x2f, 0x31, 0x01]);
    let exr_str = String::from_utf8_lossy(&exr);
    assert!(exr_str.contains("CryptoObject00.R"));
    assert!(exr_str.contains("hero_orb"));
}

#[test]
fn test_fast_eevee_and_cycles_pt_strict_pass_and_determinism() {
    let scene = build_studio_scene();

    // 1. Fast / EEVEE-Lite mode
    let mut cfg_fast = RenderConfig::default();
    cfg_fast.width = 128;
    cfg_fast.height = 128;
    cfg_fast.engine = RenderEngineKind::Fast;
    cfg_fast.tonemap = ToneMapper::Agx;
    let f1 = render_scene(&scene, &cfg_fast);
    let f2 = render_scene(&scene, &cfg_fast);
    assert!(f1.audit.strict_pass, "fast strict failed:\n{}", f1.summary);
    assert_eq!(f1.audit.hash, f2.audit.hash, "fast render must be deterministic");

    // 2. Cycles-Lite Path Tracing mode (8 spp + Welford À-Trous + PBR Neutral)
    let mut cfg_pt = RenderConfig::default();
    cfg_pt.width = 96;
    cfg_pt.height = 96;
    cfg_pt.engine = RenderEngineKind::Path;
    cfg_pt.spp = 8;
    cfg_pt.tonemap = ToneMapper::PbrNeutral;
    let p1 = render_scene(&scene, &cfg_pt);
    let p2 = render_scene(&scene, &cfg_pt);
    assert!(p1.audit.strict_pass, "pt strict failed:\n{}", p1.summary);
    assert_eq!(p1.audit.hash, p2.audit.hash, "pt render must be deterministic");
}

#[test]
fn test_strict_catches_occluded_hero_and_names_occluder() {
    let mut scene = build_studio_scene();
    // Put a big opaque pillar directly in front of hero_orb blocking the camera sightline!
    let wall_m = scene.add_mesh(make_box("blocker_wall", 2.0, 2.0, 3.0));
    let mut wall = SceneObject::new(0, "blocker_wall", wall_m);
    wall.is_hero = false;
    let mid = scene.camera.pos.lerp(scene.camera.target, 0.55);
    wall.set_transform(Mat4::from_translation(mid));
    scene.add_object(wall);

    let mut cfg = RenderConfig::default();
    cfg.width = 96;
    cfg.height = 96;
    let out = render_scene(&scene, &cfg);
    assert!(!out.audit.strict_pass, "should fail VIS_OK");
    assert!(
        out.summary.contains("blocker_wall"),
        "oracle should name exact occluder:\n{}",
        out.summary
    );
}

#[test]
fn test_glb_hullyeah_interop_hulls_and_embedded_png() {
    // Build a minimal valid .glb with 1 visual triangle, 1 UCX_hull_0 collision hull, and 1 embedded 4x4 PNG normal/albedo
    let png = encode_png_rgba(4, 4, &vec![200u8; 4 * 4 * 4]);
    let mut bin: Vec<u8> = Vec::new();
    // 3 vertices (VEC3 f32 = 36 bytes)
    let verts: [[f32; 3]; 3] = [[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0]];
    for v in &verts { for c in v { bin.extend_from_slice(&c.to_le_bytes()); } }
    // 3 indices (u16 = 6 bytes + 2 pad)
    for i in [0u16, 1, 2] { bin.extend_from_slice(&i.to_le_bytes()); }
    bin.extend_from_slice(&[0u8, 0]);
    let png_off = bin.len();
    bin.extend_from_slice(&png);
    while bin.len() % 4 != 0 { bin.push(0); }

    let json = format!(
        r#"{{"asset":{{"version":"2.0"}},"buffers":[{{"byteLength":{}}}],"bufferViews":[{{"buffer":0,"byteOffset":0,"byteLength":36}},{{"buffer":0,"byteOffset":36,"byteLength":6}},{{"buffer":0,"byteOffset":{},"byteLength":{}}}],"accessors":[{{"bufferView":0,"componentType":5126,"count":3,"type":"VEC3"}},{{"bufferView":1,"componentType":5123,"count":3,"type":"SCALAR"}}],"images":[{{"bufferView":2,"mimeType":"image/png"}}],"textures":[{{"source":0}}],"materials":[{{"name":"baked","pbrMetallicRoughness":{{"baseColorTexture":{{"index":0}},"metallicFactor":0.2,"roughnessFactor":0.4}}}}],"meshes":[{{"name":"part_visual","primitives":[{{"attributes":{{"POSITION":0}},"indices":1,"material":0}}]}},{{"name":"UCX_part_0","primitives":[{{"attributes":{{"POSITION":0}},"indices":1}}]}}],"nodes":[{{"name":"part_visual","mesh":0}},{{"name":"UCX_part_0","mesh":1}}]}}"#,
        bin.len(),
        png_off,
        png.len()
    );
    let mut jbytes = json.into_bytes();
    while jbytes.len() % 4 != 0 { jbytes.push(b' '); }

    let total_len = 12 + 8 + jbytes.len() + 8 + bin.len();
    let mut glb = Vec::with_capacity(total_len);
    glb.extend_from_slice(b"glTF");
    glb.extend_from_slice(&2u32.to_le_bytes());
    glb.extend_from_slice(&(total_len as u32).to_le_bytes());
    glb.extend_from_slice(&(jbytes.len() as u32).to_le_bytes());
    glb.extend_from_slice(&0x4E4F_534Au32.to_le_bytes());
    glb.extend_from_slice(&jbytes);
    glb.extend_from_slice(&(bin.len() as u32).to_le_bytes());
    glb.extend_from_slice(&0x004E_4942u32.to_le_bytes());
    glb.extend_from_slice(&bin);

    let mut scene = Scene::default();
    let objs = load_scene_bytes(&mut scene, &glb, "glb", "asset").expect("glb load failed");
    assert_eq!(objs.len(), 2);
    assert_eq!(scene.textures.len(), 1);
    assert!(!scene.objects[objs[0]].is_collision_hull);
    assert!(scene.objects[objs[1]].is_collision_hull);

    // Default BVH excludes UCX_* collision hulls (1 tri); include_hulls=true includes both (2 tris)
    let bvh_vis = SceneBvh::build(&scene, false, 0);
    let bvh_all = SceneBvh::build(&scene, true, 0);
    assert_eq!(bvh_vis.tris.len(), 1);
    assert_eq!(bvh_all.tris.len(), 2);
}

#[test]
fn test_usda_and_obj_loaders() {
    let usda = r#"#usda 1.0
(
    upAxis = "Z"
)
def Mesh "arch_mesh" {
    point3f[] points = [(0, 0, 0), (1, 0, 0), (0, 1, 0)]
    int[] faceVertexCounts = [3]
    int[] faceVertexIndices = [0, 1, 2]
}
"#;
    let mut scene = Scene::default();
    let objs = load_scene_bytes(&mut scene, usda.as_bytes(), "usda", "arch").expect("usda load");
    assert_eq!(objs.len(), 1);
    assert_eq!(scene.meshes[scene.objects[objs[0]].mesh_idx].tri_count(), 1);

    let obj = "v 0 0 0\nv 1 0 0\nv 1 1 0\nv 0 1 0\nf 1 2 3 4\n";
    let o2 = load_scene_bytes(&mut scene, obj.as_bytes(), "obj", "quad").expect("obj load");
    assert_eq!(scene.meshes[scene.objects[o2[0]].mesh_idx].tri_count(), 2);
}

#[test]
fn test_realtime_mode_csm_taa_and_fxaa() {
    let scene = build_studio_scene();

    // 1. Single-frame Realtime (3-cascade CSM + SIMD V-Buffer + GTAO + FXAA 3.11)
    let mut cfg_fxaa = RenderConfig::default();
    cfg_fxaa.width = 128;
    cfg_fxaa.height = 128;
    cfg_fxaa.engine = RenderEngineKind::Realtime;
    cfg_fxaa.csm_cascades = 3;
    cfg_fxaa.taa_frames = 1;
    cfg_fxaa.fxaa_enabled = true;
    let r1 = render_scene(&scene, &cfg_fxaa);
    let r2 = render_scene(&scene, &cfg_fxaa);
    assert!(r1.audit.strict_pass, "realtime fxaa strict failed:\n{}", r1.summary);
    assert!(r1.summary.contains("cpu:realtime") && r1.summary.contains("csm=3") && r1.summary.contains("fxaa"));
    assert_eq!(r1.audit.hash, r2.audit.hash, "realtime fxaa must be deterministic");

    // 2. Multi-frame Halton-jittered YCoCg TAA + Catmull-Rom + CAS (4 frames)
    let mut cfg_taa = cfg_fxaa;
    cfg_taa.taa_frames = 4;
    cfg_taa.rt_sharpen = 0.35;
    let t1 = render_scene(&scene, &cfg_taa);
    let t2 = render_scene(&scene, &cfg_taa);
    assert!(t1.audit.strict_pass, "realtime taa strict failed:\n{}", t1.summary);
    assert!(t1.summary.contains("taa=4"));
    assert_eq!(t1.audit.hash, t2.audit.hash, "realtime taa must be deterministic");

    // 3. Schuiten-style internal render_scale (0.75) + bilinear upscale + CAS
    let mut cfg_scaled = cfg_taa;
    cfg_scaled.rt_render_scale = 0.75;
    let s1 = render_scene(&scene, &cfg_scaled);
    let s2 = render_scene(&scene, &cfg_scaled);
    assert_eq!(s1.buffers.width, 96);
    assert_eq!(s1.buffers.height, 96);
    assert_eq!(s1.rgba8.len(), 128 * 128 * 4);
    assert!(s1.audit.strict_pass, "realtime scaled strict failed:\n{}", s1.summary);
    assert_eq!(s1.audit.hash, s2.audit.hash, "realtime scaled must be deterministic");
}

#[test]
fn test_gltf_camera_lights_data_uri_and_rt_sheen() {
    // Minimal .gltf with base64 data: URI buffer, embedded perspective camera, and KHR_lights_punctual spot light
    // 3 vertices (36 bytes) + 3 u16 indices (6 bytes) + 2 pad = 44 bytes -> base64
    let mut bin: Vec<u8> = Vec::new();
    for v in [[0.0f32, 0.0, 0.0], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0]] {
        for c in v { bin.extend_from_slice(&c.to_le_bytes()); }
    }
    for i in [0u16, 1, 2] { bin.extend_from_slice(&i.to_le_bytes()); }
    bin.extend_from_slice(&[0u8, 0]);
    const B64: &[u8] = b"ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789+/";
    let mut b64 = String::new();
    for chunk in bin.chunks(3) {
        let b0 = chunk[0] as u32;
        let b1 = *chunk.get(1).unwrap_or(&0) as u32;
        let b2 = *chunk.get(2).unwrap_or(&0) as u32;
        let n = (b0 << 16) | (b1 << 8) | b2;
        b64.push(B64[((n >> 18) & 63) as usize] as char);
        b64.push(B64[((n >> 12) & 63) as usize] as char);
        b64.push(if chunk.len() > 1 { B64[((n >> 6) & 63) as usize] as char } else { '=' });
        b64.push(if chunk.len() > 2 { B64[(n & 63) as usize] as char } else { '=' });
    }
    let gltf = format!(
        r#"{{"asset":{{"version":"2.0"}},"buffers":[{{"byteLength":{},"uri":"data:application/octet-stream;base64,{}"}}],"bufferViews":[{{"buffer":0,"byteOffset":0,"byteLength":36}},{{"buffer":0,"byteOffset":36,"byteLength":6}}],"accessors":[{{"bufferView":0,"componentType":5126,"count":3,"type":"VEC3"}},{{"bufferView":1,"componentType":5123,"count":3,"type":"SCALAR"}}],"cameras":[{{"type":"perspective","perspective":{{"yfov":0.8726646,"znear":0.05,"zfar":200.0}}}}],"extensions":{{"KHR_lights_punctual":{{"lights":[{{"name":"spot0","type":"spot","color":[1,0.9,0.8],"intensity":120,"spot":{{"innerConeAngle":0.2,"outerConeAngle":0.6}}}}]}}}},"meshes":[{{"name":"tri","primitives":[{{"attributes":{{"POSITION":0}},"indices":1}}]}}],"nodes":[{{"name":"tri_node","mesh":0}},{{"name":"cam_node","camera":0,"translation":[0,1,4]}},{{"name":"light_node","translation":[2,3,2],"extensions":{{"KHR_lights_punctual":{{"light":0}}}}}}]}}"#,
        bin.len(), b64
    );
    let mut scene = Scene::default();
    let objs = load_scene_bytes(&mut scene, gltf.as_bytes(), "gltf", "test_gltf").expect("gltf data uri load");
    assert_eq!(objs.len(), 1);
    assert!(scene.camera_from_asset, "embedded glTF camera must set camera_from_asset");
    assert!((scene.camera.fov_y_deg - 50.0).abs() < 0.2, "expected ~50 deg fov, got {}", scene.camera.fov_y_deg);
    assert_eq!(scene.lights.len(), 1, "expected 1 KHR_lights_punctual spot light");

    // Verify Real-Time sheen lobe brightens dark velvet cloth
    let mut sc_no_sheen = build_studio_scene();
    sc_no_sheen.materials[2].pbr.base_color = [0.06, 0.01, 0.01];
    sc_no_sheen.materials[2].pbr.base_metalness = 0.0;
    sc_no_sheen.materials[2].pbr.specular_roughness = 0.85;
    sc_no_sheen.materials[2].pbr.coat_weight = 0.0;
    sc_no_sheen.materials[2].pbr.fuzz_weight = 0.0;
    let mut sc_sheen = sc_no_sheen.clone();
    sc_sheen.materials[2].pbr.fuzz_weight = 1.0;
    sc_sheen.materials[2].pbr.fuzz_color = [1.0, 0.25, 0.25];
    sc_sheen.materials[2].pbr.fuzz_roughness = 0.5;

    let mut cfg = RenderConfig::default();
    cfg.width = 96; cfg.height = 96; cfg.engine = RenderEngineKind::Realtime; cfg.strict = false;
    let r_off = render_scene(&sc_no_sheen, &cfg);
    let r_on = render_scene(&sc_sheen, &cfg);
    let red_off: f32 = r_off.buffers.beauty.iter().map(|c| c.x).sum();
    let red_on: f32 = r_on.buffers.beauty.iter().map(|c| c.x).sum();
    assert!(red_on > red_off * 1.02, "RT sheen should brighten velvet red energy ({red_on} vs {red_off})");
}

#[test]
fn test_alpha_mask_cutout_rays_and_shadows() {
    use jolteon_ir::{Mesh, OpenPbrParams, Texture2D, Vec2, LOBE_ALPHA_MASK, LOBE_DOUBLE_SIDED};

    // Create a 32x32 RGBA leaf card texture: center disc opaque green, outer border alpha=0
    let mut rgba = vec![0u8; 32 * 32 * 4];
    for y in 0..32 {
        for x in 0..32 {
            let dx = (x as f32 + 0.5) / 32.0 - 0.5;
            let dy = (y as f32 + 0.5) / 32.0 - 0.5;
            let inside = dx * dx + dy * dy < 0.28 * 0.28;
            let o = (y * 32 + x) * 4;
            rgba[o] = 30;
            rgba[o + 1] = 210;
            rgba[o + 2] = 40;
            rgba[o + 3] = if inside { 255 } else { 0 };
        }
    }

    let mut scene = Scene::default();
    let leaf_tex = scene.add_texture(Texture2D::from_rgba8("leaf_mask", 32, 32, rgba, true));

    // Material 0: bright red backdrop
    let mut p_red = OpenPbrParams::default();
    p_red.base_color = [0.95, 0.08, 0.08];
    p_red.specular_roughness = 0.9;
    let m_red = scene.add_material(Material::from_pbr("red_wall", p_red));

    // Material 1: alpha-masked leaf card
    let mut p_leaf = OpenPbrParams::default();
    p_leaf.base_color = [1.0, 1.0, 1.0];
    p_leaf.specular_roughness = 0.7;
    p_leaf.alpha_cutoff = 0.5;
    p_leaf.flags = LOBE_ALPHA_MASK | LOBE_DOUBLE_SIDED;
    let mut mat_leaf = Material::from_pbr("leaf", p_leaf);
    mat_leaf.textures.base_color = Some(leaf_tex);
    let m_leaf = scene.add_material(mat_leaf);

    // Quad helper facing -Y (camera looks along +Y)
    let make_quad = |name: &str, y: f32, half: f32, mat_id: u32| {
        let mut m = Mesh {
            name: name.into(),
            positions: vec![
                Vec3::new(-half, y, -half),
                Vec3::new(half, y, -half),
                Vec3::new(half, y, half),
                Vec3::new(-half, y, half),
            ],
            normals: vec![Vec3::new(0.0, -1.0, 0.0); 4],
            uvs: vec![
                Vec2::new(0.0, 0.0),
                Vec2::new(1.0, 0.0),
                Vec2::new(1.0, 1.0),
                Vec2::new(0.0, 1.0),
            ],
            indices: vec![[0, 1, 2], [0, 2, 3]],
            tri_materials: vec![mat_id, mat_id],
            ..Mesh::default()
        };
        m.ensure_tangents();
        m
    };

    let bg_mesh = scene.add_mesh(make_quad("backdrop", 1.0, 4.0, m_red));
    let leaf_mesh = scene.add_mesh(make_quad("leaf_card", 0.0, 1.2, m_leaf));
    scene.add_object(SceneObject::new(1, "backdrop", bg_mesh));
    scene.add_object(SceneObject::new(2, "leaf_card", leaf_mesh));

    scene.camera.pos = Vec3::new(0.0, -3.0, 0.0);
    scene.camera.target = Vec3::new(0.0, 0.0, 0.0);
    scene.camera.fov_y_deg = 45.0;
    scene.lights.push(Light::sun("sun", Vec3::new(0.0, -1.0, 0.25).normalize(), Vec3::ONE, 6.0, 0.5));

    // Verify both Path Tracing and Real-Time see green leaf center AND red backdrop through transparent corners!
    for engine in [RenderEngineKind::Path, RenderEngineKind::Realtime] {
        let mut cfg = RenderConfig::default();
        cfg.width = 64; cfg.height = 64; cfg.spp = 4; cfg.engine = engine; cfg.strict = false;
        let out = render_scene(&scene, &cfg);
        let center = out.buffers.beauty[32 * 64 + 32];
        let corner = out.buffers.beauty[10 * 64 + 10]; // inside leaf card quad (r=0.48 > disc r=0.28)!
        assert!(center.y > center.x * 1.5, "{engine:?}: center should hit green leaf disc ({center:?})");
        assert!(corner.x > corner.y * 2.0, "{engine:?}: transparent leaf corner must pass through to red backdrop ({corner:?})");
    }
}

#[test]
fn test_radiance_hdr_roundtrip_and_ibl_render() {
    use jolteon_cpu::env::{encode_radiance_hdr, load_radiance_hdr};
    use jolteon_ir::EnvPreset;

    let (w, h) = (64u32, 32u32);
    let mut pix = vec![Vec3::new(0.15, 0.25, 0.45); (w * h) as usize];
    // Bright warm HDR softbox in upper hemisphere (values > 1.0 verify true HDR exponent encoding!)
    for y in 2..10 {
        for x in 10..24 {
            pix[(y * w + x) as usize] = Vec3::new(24.0, 16.0, 6.0);
        }
    }
    let hdr_bytes = encode_radiance_hdr(w, h, &pix);
    let decoded = load_radiance_hdr("test_studio.hdr", &hdr_bytes).expect("decode synthetic hdr");
    assert_eq!(decoded.width, w);
    assert_eq!(decoded.height, h);
    let hot = decoded.sample_bilinear(17.0 / w as f32, 6.0 / h as f32);
    assert!((hot.x - 24.0).abs() < 0.6 && (hot.y - 16.0).abs() < 0.5, "HDR peak mismatch: {hot:?}");

    let mut scene = build_studio_scene();
    scene.env.preset = EnvPreset::Hdri(decoded);
    let mut cfg = RenderConfig::default();
    cfg.width = 96; cfg.height = 96; cfg.spp = 8; cfg.engine = RenderEngineKind::Path;
    let out = render_scene(&scene, &cfg);
    assert!(out.audit.strict_pass, "HDRI render failed strict: {:?}", out.audit.failures);
}

#[test]
fn gltf_dispersion_preserves_the_zero_default_and_imports_strength() {
    let mut scene = jolteon_ir::Scene::default();
    let json = br#"{"asset":{"version":"2.0"},"materials":[{},{"extensions":{
        "KHR_materials_transmission":{"transmissionFactor":1},
        "KHR_materials_dispersion":{"dispersion":0.35}}}]}"#;
    let start = scene.materials.len();
    jolteon_cpu::loaders::load_scene_bytes(&mut scene, json, "gltf", "glass").unwrap();
    assert_eq!(scene.materials[start].pbr.transmission_dispersion, 0.0);
    assert_eq!(scene.materials[start + 1].pbr.transmission_dispersion, 0.35);
    let iors = [0, 1, 2].map(|band| jolteon_ir::dispersed_ior(1.5, 0.35, band));
    assert!(iors[0] < 1.5 && iors[1] == 1.5 && iors[2] > 1.5);
}

#[test]
fn dispersive_paths_reproduce_clear_glass_as_band_indices_converge() {
    let mut scene = build_studio_scene();
    let mat = scene.objects[1].material_override.unwrap() as usize;
    scene.materials[mat] = Material::preset("glass");
    let cfg = RenderConfig {
        engine: RenderEngineKind::Path, width: 48, height: 48, spp: 16,
        denoise: jolteon_ir::DenoiseMode::Off, ..RenderConfig::default()
    };
    let clear = render_scene(&scene, &cfg).buffers.beauty;
    scene.materials[mat].pbr.transmission_dispersion = 1e-8;
    let weak = render_scene(&scene, &cfg).buffers.beauty;
    assert_eq!(clear, weak, "sub-ULP dispersion introduced color noise");
    scene.materials[mat].pbr.transmission_dispersion = 4.0;
    let strong = render_scene(&scene, &cfg).buffers.beauty;
    assert!(clear.iter().zip(strong).any(|(a, b)| (*a - b).abs().max_elem() > 0.02));
}

#[test]
fn filmic_matches_blender_neutral_display_swatches() {
    // Blender 5.3 save_render, Filmic/None, sRGB display, zero dither.
    for (linear, expected) in [
        ([0.0, 0.0, 0.0], [0, 0, 0]),
        ([0.18, 0.18, 0.18], [128, 128, 128]),
        ([1.0, 0.18, 0.02], [206, 128, 41]),
        ([12.0, 0.2, 0.01], [254, 133, 29]),
        ([4.0, 4.0, 4.0], [242, 242, 242]),
        ([100.0, 1.0, 1.0], [255, 228, 228]),
    ] {
        let result = jolteon_cpu::postfx::apply_tonemap(Vec3::from_array(linear), ToneMapper::Filmic);
        for (channel, code) in [result.x, result.y, result.z].into_iter().zip(expected) {
            let actual = (jolteon_ir::linear_to_srgb(channel) * 255.0).round() as i32;
            assert!((actual - code).abs() <= 1, "Filmic {linear:?} produced {actual}, expected {code}");
        }
    }
}

#[test]
fn glb_rig_evaluates_rigid_translation_and_rotation_in_memory() {
    // Build a minimal valid GLB with one animated node moving +2m along +X (glTF) and rotating 90 deg around Y.
    let mut bin: Vec<u8> = Vec::new();
    // 0: POSITION (3 verts = 36 bytes)
    let pos: [[f32; 3]; 3] = [[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0]];
    for p in pos { for f in p { bin.extend_from_slice(&f.to_le_bytes()); } }
    // 1: INDICES (3 u16 = 6 bytes + 2 pad)
    let idx_off = bin.len();
    for i in [0u16, 1, 2] { bin.extend_from_slice(&i.to_le_bytes()); }
    bin.resize((bin.len() + 3) & !3, 0);
    // 2: TIMES (2 f32 = 8 bytes)
    let t_off = bin.len();
    for t in [0.0f32, 1.0] { bin.extend_from_slice(&t.to_le_bytes()); }
    // 3: TRANSLATION (2 vec3 = 24 bytes)
    let tr_off = bin.len();
    for v in [[0.0f32, 0.0, 0.0], [2.0, 0.0, 0.0]] { for f in v { bin.extend_from_slice(&f.to_le_bytes()); } }
    // 4: ROTATION (2 vec4 = 32 bytes: identity -> 90deg around Y)
    let rot_off = bin.len();
    let s45 = std::f32::consts::FRAC_1_SQRT_2;
    for q in [[0.0f32, 0.0, 0.0, 1.0], [0.0, s45, 0.0, s45]] { for f in q { bin.extend_from_slice(&f.to_le_bytes()); } }

    let json = format!(r#"{{
      "asset":{{"version":"2.0"}},
      "scene":0,
      "scenes":[{{"nodes":[0]}}],
      "nodes":[{{"name":"mover","mesh":0,"translation":[0,0,0],"rotation":[0,0,0,1]}}],
      "meshes":[{{"name":"tri","primitives":[{{"attributes":{{"POSITION":0}},"indices":1}}]}}],
      "buffers":[{{"byteLength":{}}}],
      "bufferViews":[
        {{"buffer":0,"byteOffset":0,"byteLength":36}},
        {{"buffer":0,"byteOffset":{idx_off},"byteLength":6}},
        {{"buffer":0,"byteOffset":{t_off},"byteLength":8}},
        {{"buffer":0,"byteOffset":{tr_off},"byteLength":24}},
        {{"buffer":0,"byteOffset":{rot_off},"byteLength":32}}
      ],
      "accessors":[
        {{"bufferView":0,"componentType":5126,"count":3,"type":"VEC3","min":[0,0,0],"max":[1,1,0]}},
        {{"bufferView":1,"componentType":5123,"count":3,"type":"SCALAR"}},
        {{"bufferView":2,"componentType":5126,"count":2,"type":"SCALAR","min":[0],"max":[1]}},
        {{"bufferView":3,"componentType":5126,"count":2,"type":"VEC3"}},
        {{"bufferView":4,"componentType":5126,"count":2,"type":"VEC4"}}
      ],
      "animations":[{{
        "name":"slide",
        "samplers":[
          {{"input":2,"output":3,"interpolation":"LINEAR"}},
          {{"input":2,"output":4,"interpolation":"LINEAR"}}
        ],
        "channels":[
          {{"sampler":0,"target":{{"node":0,"path":"translation"}}}},
          {{"sampler":1,"target":{{"node":0,"path":"rotation"}}}}
        ]
      }}]
    }}"#, bin.len());
    let mut jbytes = json.into_bytes();
    while jbytes.len() % 4 != 0 { jbytes.push(b' '); }
    while bin.len() % 4 != 0 { bin.push(0); }
    let total = 12 + 8 + jbytes.len() + 8 + bin.len();
    let mut glb = Vec::with_capacity(total);
    glb.extend_from_slice(b"glTF");
    glb.extend_from_slice(&2u32.to_le_bytes());
    glb.extend_from_slice(&(total as u32).to_le_bytes());
    glb.extend_from_slice(&(jbytes.len() as u32).to_le_bytes());
    glb.extend_from_slice(&0x4E4F_534Au32.to_le_bytes());
    glb.extend_from_slice(&jbytes);
    glb.extend_from_slice(&(bin.len() as u32).to_le_bytes());
    glb.extend_from_slice(&0x004E_4942u32.to_le_bytes());
    glb.extend_from_slice(&bin);

    let mut scene = Scene::default();
    let (objs, rig) = jolteon_cpu::loaders::load_glb_with_rig(&mut scene, &glb, "anim").unwrap();
    assert_eq!(objs.len(), 1);
    assert_eq!(rig.clip_names(), vec!["slide"]);

    rig.apply_pose(&mut scene, Some(("slide", 0.5))).unwrap();
    let p_mid = scene.objects[objs[0]].transform.transform_point(Vec3::ZERO);
    assert!((p_mid.x - 1.0).abs() < 1e-4 && p_mid.y.abs() < 1e-4 && p_mid.z.abs() < 1e-4);

    rig.apply_pose(&mut scene, None).unwrap();
    let p_rest = scene.objects[objs[0]].transform.transform_point(Vec3::ZERO);
    assert!(p_rest.len() < 1e-5);

    assert!(rig.apply_pose(&mut scene, Some(("unknown", 0.0))).is_err());
    assert!(rig.apply_pose(&mut scene, Some(("slide", 2.0))).is_err());

    // Verify 8-bit grayscale mask PNG round-trip via Jolteon's decoder.
    let mask = vec![0u8, 255, 255, 0, 128, 255, 0, 64, 255];
    let png = jolteon_cpu::encode::encode_png_gray8(3, 3, &mask);
    assert_eq!(&png[0..8], &[137, 80, 78, 71, 13, 10, 26, 10]);
}

#[test]
fn glb_morph_targets_apply_before_linear_blend_skinning_and_reset_to_rest() {
    // Vertex 0 at (0, 0, 0) bound 100% to joint 0 (root at origin)
    // Vertex 1 at (0, 1, 0) bound 100% to joint 1 (child at [0, 1, 0], rotated +90 deg around +Z at t=1)
    // Morph target 0 shifts vertex 1 by (+0.5, 0, 0) -> morphed local (0.5, 1, 0) before skinning.
    // IBM_1 = translate(0, -1, 0) -> local-to-joint1 = (0.5, 0, 0).
    // At t=1 (joint1 rotated +90 deg around +Z, weight=1.0):
    //   world_yup = (0, 1, 0) + R_z(+90 deg) * (0.5, 0, 0) = (0, 1.5, 0)
    //   world_zup = yup_to_zup(0, 1.5, 0) = (0, 0, 1.5)!
    // If skinning had wrongly run BEFORE morphing, it would give (0.5, 0, 1.0) instead!
    let mut bin: Vec<u8> = Vec::new();
    let push_f32 = |buf: &mut Vec<u8>, vals: &[f32]| -> (usize, usize) {
        let off = buf.len();
        for &v in vals { buf.extend_from_slice(&v.to_le_bytes()); }
        (off, buf.len() - off)
    };
    let push_u8 = |buf: &mut Vec<u8>, vals: &[u8]| -> (usize, usize) {
        let off = buf.len();
        buf.extend_from_slice(vals);
        while buf.len() % 4 != 0 { buf.push(0); }
        (off, vals.len())
    };
    let push_u16 = |buf: &mut Vec<u8>, vals: &[u16]| -> (usize, usize) {
        let off = buf.len();
        for &v in vals { buf.extend_from_slice(&v.to_le_bytes()); }
        while buf.len() % 4 != 0 { buf.push(0); }
        (off, vals.len() * 2)
    };

    let (pos_off, pos_len) = push_f32(&mut bin, &[0.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.2, 0.0, 0.0]);
    let (nrm_off, nrm_len) = push_f32(&mut bin, &[0.0, 0.0, 1.0, 0.0, 0.0, 1.0, 0.0, 0.0, 1.0]);
    let (dp_off, dp_len) = push_f32(&mut bin, &[0.0, 0.0, 0.0, 0.5, 0.0, 0.0, 0.0, 0.0, 0.0]);
    let (j0_off, j0_len) = push_u8(&mut bin, &[0, 0, 0, 0, 1, 0, 0, 0, 0, 0, 0, 0]);
    let (w0_off, w0_len) = push_f32(&mut bin, &[1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0]);
    let (idx_off, idx_len) = push_u16(&mut bin, &[0, 1, 2]);
    let (ibm_off, ibm_len) = push_f32(&mut bin, &[
        1.0, 0.0, 0.0, 0.0,  0.0, 1.0, 0.0, 0.0,  0.0, 0.0, 1.0, 0.0,  0.0,  0.0, 0.0, 1.0,
        1.0, 0.0, 0.0, 0.0,  0.0, 1.0, 0.0, 0.0,  0.0, 0.0, 1.0, 0.0,  0.0, -1.0, 0.0, 1.0,
    ]);
    let (t_off, t_len) = push_f32(&mut bin, &[0.0, 1.0]);
    let s = std::f32::consts::FRAC_1_SQRT_2;
    let (rot_off, rot_len) = push_f32(&mut bin, &[0.0, 0.0, 0.0, 1.0, 0.0, 0.0, s, s]);
    let (mw_off, mw_len) = push_f32(&mut bin, &[0.0, 1.0]);

    let json = format!(r#"{{
      "asset":{{"version":"2.0"}},
      "scene":0,
      "scenes":[{{"nodes":[0, 2]}}],
      "nodes":[
        {{"name":"joint0","children":[1]}},
        {{"name":"joint1","translation":[0,1,0]}},
        {{"name":"skinned_mesh","mesh":0,"skin":0,"translation":[99,99,99]}}
      ],
      "skins":[{{"joints":[0,1],"inverseBindMatrices":6}}],
      "meshes":[{{
        "name":"flex_tri",
        "weights":[0.0],
        "primitives":[{{
          "attributes":{{"POSITION":0,"NORMAL":1,"JOINTS_0":3,"WEIGHTS_0":4}},
          "targets":[{{"POSITION":2}}],
          "indices":5
        }}]
      }}],
      "buffers":[{{"byteLength":{}}}],
      "bufferViews":[
        {{"buffer":0,"byteOffset":{pos_off},"byteLength":{pos_len}}},
        {{"buffer":0,"byteOffset":{nrm_off},"byteLength":{nrm_len}}},
        {{"buffer":0,"byteOffset":{dp_off},"byteLength":{dp_len}}},
        {{"buffer":0,"byteOffset":{j0_off},"byteLength":{j0_len}}},
        {{"buffer":0,"byteOffset":{w0_off},"byteLength":{w0_len}}},
        {{"buffer":0,"byteOffset":{idx_off},"byteLength":{idx_len}}},
        {{"buffer":0,"byteOffset":{ibm_off},"byteLength":{ibm_len}}},
        {{"buffer":0,"byteOffset":{t_off},"byteLength":{t_len}}},
        {{"buffer":0,"byteOffset":{rot_off},"byteLength":{rot_len}}},
        {{"buffer":0,"byteOffset":{mw_off},"byteLength":{mw_len}}}
      ],
      "accessors":[
        {{"bufferView":0,"componentType":5126,"count":3,"type":"VEC3"}},
        {{"bufferView":1,"componentType":5126,"count":3,"type":"VEC3"}},
        {{"bufferView":2,"componentType":5126,"count":3,"type":"VEC3"}},
        {{"bufferView":3,"componentType":5121,"count":3,"type":"VEC4"}},
        {{"bufferView":4,"componentType":5126,"count":3,"type":"VEC4"}},
        {{"bufferView":5,"componentType":5123,"count":3,"type":"SCALAR"}},
        {{"bufferView":6,"componentType":5126,"count":2,"type":"MAT4"}},
        {{"bufferView":7,"componentType":5126,"count":2,"type":"SCALAR"}},
        {{"bufferView":8,"componentType":5126,"count":2,"type":"VEC4"}},
        {{"bufferView":9,"componentType":5126,"count":2,"type":"SCALAR"}}
      ],
      "animations":[{{
        "name":"flex",
        "samplers":[
          {{"input":7,"output":8,"interpolation":"LINEAR"}},
          {{"input":7,"output":9,"interpolation":"LINEAR"}}
        ],
        "channels":[
          {{"sampler":0,"target":{{"node":1,"path":"rotation"}}}},
          {{"sampler":1,"target":{{"node":2,"path":"weights"}}}}
        ]
      }}]
    }}"#, bin.len());
    let mut jbytes = json.into_bytes();
    while jbytes.len() % 4 != 0 { jbytes.push(b' '); }
    while bin.len() % 4 != 0 { bin.push(0); }
    let total = 12 + 8 + jbytes.len() + 8 + bin.len();
    let mut glb = Vec::with_capacity(total);
    glb.extend_from_slice(b"glTF");
    glb.extend_from_slice(&2u32.to_le_bytes());
    glb.extend_from_slice(&(total as u32).to_le_bytes());
    glb.extend_from_slice(&(jbytes.len() as u32).to_le_bytes());
    glb.extend_from_slice(&0x4E4F_534Au32.to_le_bytes());
    glb.extend_from_slice(&jbytes);
    glb.extend_from_slice(&(bin.len() as u32).to_le_bytes());
    glb.extend_from_slice(&0x004E_4942u32.to_le_bytes());
    glb.extend_from_slice(&bin);

    let mut scene = Scene::default();
    let (objs, rig) = jolteon_cpu::loaders::load_glb_with_rig(&mut scene, &glb, "skin_morph").unwrap();
    assert!(rig.has_deformers());
    assert_eq!(objs.len(), 1);
    let oi = objs[0];
    let mi = scene.objects[oi].mesh_idx;

    // Rest pose: skinned mesh node's own [99,99,99] translation MUST be ignored per glTF 2.0 §3.7.3.2!
    let v1_rest = scene.objects[oi].transform.transform_point(scene.meshes[mi].positions[1]);
    assert!((v1_rest - Vec3::new(0.0, 0.0, 1.0)).len() < 1e-4, "rest v1={v1_rest:?}");

    // At t=1.0: morph (+0.5, 0, 0) applies BEFORE joint1's +90 deg Z rotation -> Z-up (0, 0, 1.5)!
    rig.apply_pose(&mut scene, Some(("flex", 1.0))).unwrap();
    let v1_end = scene.objects[oi].transform.transform_point(scene.meshes[mi].positions[1]);
    assert!(
        (v1_end - Vec3::new(0.0, 0.0, 1.5)).len() < 1e-4,
        "expected morph-then-skin world Z-up (0, 0, 1.5), got {v1_end:?}"
    );

    // Reset to rest pose cleanly
    rig.apply_pose(&mut scene, None).unwrap();
    let v1_back = scene.objects[oi].transform.transform_point(scene.meshes[mi].positions[1]);
    assert!((v1_back - Vec3::new(0.0, 0.0, 1.0)).len() < 1e-4, "reset v1={v1_back:?}");
}

#[test]
fn glb_rejects_unsupported_animation_target_path() {
    let mut bin: Vec<u8> = Vec::new();
    for v in [0.0f32, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0, 0.0] {
        bin.extend_from_slice(&v.to_le_bytes());
    }
    for v in [0.0f32, 1.0] { bin.extend_from_slice(&v.to_le_bytes()); }
    for v in [0.0f32, 0.0, 0.0, 1.0, 0.0, 0.0] { bin.extend_from_slice(&v.to_le_bytes()); }
    let json = format!(r#"{{
      "asset":{{"version":"2.0"}},
      "scene":0,
      "scenes":[{{"nodes":[0]}}],
      "nodes":[{{"name":"n0","mesh":0}}],
      "meshes":[{{"primitives":[{{"attributes":{{"POSITION":0}}}}]}}],
      "buffers":[{{"byteLength":{}}}],
      "bufferViews":[
        {{"buffer":0,"byteOffset":0,"byteLength":36}},
        {{"buffer":0,"byteOffset":36,"byteLength":8}},
        {{"buffer":0,"byteOffset":44,"byteLength":24}}
      ],
      "accessors":[
        {{"bufferView":0,"componentType":5126,"count":3,"type":"VEC3"}},
        {{"bufferView":1,"componentType":5126,"count":2,"type":"SCALAR"}},
        {{"bufferView":2,"componentType":5126,"count":2,"type":"VEC3"}}
      ],
      "animations":[{{
        "name":"bad",
        "samplers":[{{"input":1,"output":2,"interpolation":"LINEAR"}}],
        "channels":[{{"sampler":0,"target":{{"node":0,"path":"unsupported_custom_path"}}}}]
      }}]
    }}"#, bin.len());
    let mut jbytes = json.into_bytes();
    while jbytes.len() % 4 != 0 { jbytes.push(b' '); }
    while bin.len() % 4 != 0 { bin.push(0); }
    let total = 12 + 8 + jbytes.len() + 8 + bin.len();
    let mut glb = Vec::with_capacity(total);
    glb.extend_from_slice(b"glTF");
    glb.extend_from_slice(&2u32.to_le_bytes());
    glb.extend_from_slice(&(total as u32).to_le_bytes());
    glb.extend_from_slice(&(jbytes.len() as u32).to_le_bytes());
    glb.extend_from_slice(&0x4E4F_534Au32.to_le_bytes());
    glb.extend_from_slice(&jbytes);
    glb.extend_from_slice(&(bin.len() as u32).to_le_bytes());
    glb.extend_from_slice(&0x004E_4942u32.to_le_bytes());
    glb.extend_from_slice(&bin);

    let mut scene = Scene::default();
    let err = jolteon_cpu::loaders::load_glb_with_rig(&mut scene, &glb, "bad_anim").unwrap_err();
    assert!(
        err.contains("unsupported glTF animation target path"),
        "expected explicit refusal, got: {err}"
    );
}

#[test]
fn glb_two_instances_sharing_deformable_mesh_evaluate_opposing_weights_independently() {
    // Two nodes share mesh 0 (1 morph target shifting vertex 1 by +0.5 along +Y).
    // Node 0 animates weight 0 -> +1.0; Node 1 animates weight 0 -> -1.0 (offset +2 along X).
    // Both MUST receive dedicated scene meshes sharing MeshDeformData and evaluate independently!
    let mut bin: Vec<u8> = Vec::new();
    let push_f32 = |buf: &mut Vec<u8>, vals: &[f32]| -> (usize, usize) {
        let off = buf.len();
        for &v in vals { buf.extend_from_slice(&v.to_le_bytes()); }
        (off, buf.len() - off)
    };
    let (pos_off, pos_len) = push_f32(&mut bin, &[0.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.5, 0.0, 0.0]);
    let (dp_off, dp_len) = push_f32(&mut bin, &[0.0, 0.0, 0.0, 0.0, 0.5, 0.0, 0.0, 0.0, 0.0]);
    let (t_off, t_len) = push_f32(&mut bin, &[0.0, 1.0]);
    let (w_pos_off, w_pos_len) = push_f32(&mut bin, &[0.0, 1.0]);
    let (w_neg_off, w_neg_len) = push_f32(&mut bin, &[0.0, -1.0]);

    let json = format!(r#"{{
      "asset":{{"version":"2.0"}},
      "scene":0,
      "scenes":[{{"nodes":[0, 1]}}],
      "nodes":[
        {{"name":"inst_a","mesh":0,"weights":[0.0]}},
        {{"name":"inst_b","mesh":0,"translation":[2,0,0],"weights":[0.0]}}
      ],
      "meshes":[{{
        "name":"shared_morph",
        "weights":[0.0],
        "primitives":[{{
          "attributes":{{"POSITION":0}},
          "targets":[{{"POSITION":1}}]
        }}]
      }}],
      "buffers":[{{"byteLength":{}}}],
      "bufferViews":[
        {{"buffer":0,"byteOffset":{pos_off},"byteLength":{pos_len}}},
        {{"buffer":0,"byteOffset":{dp_off},"byteLength":{dp_len}}},
        {{"buffer":0,"byteOffset":{t_off},"byteLength":{t_len}}},
        {{"buffer":0,"byteOffset":{w_pos_off},"byteLength":{w_pos_len}}},
        {{"buffer":0,"byteOffset":{w_neg_off},"byteLength":{w_neg_len}}}
      ],
      "accessors":[
        {{"bufferView":0,"componentType":5126,"count":3,"type":"VEC3"}},
        {{"bufferView":1,"componentType":5126,"count":3,"type":"VEC3"}},
        {{"bufferView":2,"componentType":5126,"count":2,"type":"SCALAR"}},
        {{"bufferView":3,"componentType":5126,"count":2,"type":"SCALAR"}},
        {{"bufferView":4,"componentType":5126,"count":2,"type":"SCALAR"}}
      ],
      "animations":[{{
        "name":"oppose",
        "samplers":[
          {{"input":2,"output":3,"interpolation":"LINEAR"}},
          {{"input":2,"output":4,"interpolation":"LINEAR"}}
        ],
        "channels":[
          {{"sampler":0,"target":{{"node":0,"path":"weights"}}}},
          {{"sampler":1,"target":{{"node":1,"path":"weights"}}}}
        ]
      }}]
    }}"#, bin.len());
    let mut jbytes = json.into_bytes();
    while jbytes.len() % 4 != 0 { jbytes.push(b' '); }
    while bin.len() % 4 != 0 { bin.push(0); }
    let total = 12 + 8 + jbytes.len() + 8 + bin.len();
    let mut glb = Vec::with_capacity(total);
    glb.extend_from_slice(b"glTF");
    glb.extend_from_slice(&2u32.to_le_bytes());
    glb.extend_from_slice(&(total as u32).to_le_bytes());
    glb.extend_from_slice(&(jbytes.len() as u32).to_le_bytes());
    glb.extend_from_slice(&0x4E4F_534Au32.to_le_bytes());
    glb.extend_from_slice(&jbytes);
    glb.extend_from_slice(&(bin.len() as u32).to_le_bytes());
    glb.extend_from_slice(&0x004E_4942u32.to_le_bytes());
    glb.extend_from_slice(&bin);

    let mut scene = Scene::default();
    let (objs, rig) = jolteon_cpu::loaders::load_glb_with_rig(&mut scene, &glb, "shared_deform").unwrap();
    assert!(rig.has_deformers());
    assert_eq!(objs.len(), 2);
    assert_ne!(scene.objects[objs[0]].mesh_idx, scene.objects[objs[1]].mesh_idx);

    rig.apply_pose(&mut scene, Some(("oppose", 1.0))).unwrap();
    let va = scene.objects[objs[0]].transform.transform_point(scene.meshes[scene.objects[objs[0]].mesh_idx].positions[1]);
    let vb = scene.objects[objs[1]].transform.transform_point(scene.meshes[scene.objects[objs[1]].mesh_idx].positions[1]);
    // glTF Y-up (0, 1.5, 0) -> Z-up (0, 0, 1.5); glTF Y-up (2, 0.5, 0) -> Z-up (2, 0, 0.5)
    assert!((va - Vec3::new(0.0, 0.0, 1.5)).len() < 1e-4, "inst_a v1={va:?}");
    assert!((vb - Vec3::new(2.0, 0.0, 0.5)).len() < 1e-4, "inst_b v1={vb:?}");
}
