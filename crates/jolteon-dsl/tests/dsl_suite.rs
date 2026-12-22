use jolteon_dsl::{gbnf_grammar, spec_text, Session};

#[test]
fn test_dsl_pipe_session_and_cow_tx() {
    assert!(spec_text().contains("Jolteon-Pipe"));
    assert!(gbnf_grammar().contains("root ::="));

    let mut sess = Session::new();
    let script = r#"
        stage = studio_cyclorama(size=20, color=(0.14, 0.15, 0.17), rough=0.85)
        hero = torus(0.65, 0.22, z0=0.05) | mat("brushed_steel", base=(0.70, 0.74, 0.80), metallic=0.95, rough=0.22, aniso=0.5)
        rig = env("studio_soft", ev=0.0, rot=35)
            + area_light("key", size=(2.5, 1.5), ev=4.0, temp=5600) | aim(hero, az=38, el=42, dist=5)
            + area_light("rim", size=(1.0, 3.0), ev=3.2, temp=7500) | aim(hero, az=-140, el=25, dist=4.5)
        cam = camera(fov=42) | frame(hero, fill=0.68, az=32, el=24)
        render(engine="fast", res=(128, 128), tone="agx", strict=true)
    "#;
    let out = sess.eval(script, true);
    assert!(out.ok, "DSL eval failed:\n{}", out.summary);
    assert!(out.summary.contains("strict=PASS"));

    // Checkpoint, mutate into broken camera (strict rollback), then restore
    sess.checkpoint("good");
    let bad = sess.eval(r#"camera(pos=(0, 0, 100), target=(0, 0, 200))"#, true);
    assert!(!bad.ok, "off-screen camera should fail strict");
    // Auto-rollback preserved the working scene!
    let check = sess.inspect(Some((0.5, 0.5)));
    assert!(check.contains("probe(0.500,0.500):"));

    sess.rollback("good").expect("rollback ok");
    let png = sess.export_png();
    assert_eq!(&png[0..4], &[137, 80, 78, 71]);
    let sheet = sess.export_contact_sheet("4view").expect("4view sheet");
    assert_eq!(&sheet[0..4], &[137, 80, 78, 71]);

    // Move 37 lazy probe-first eval + lazy pixel materialization on export
    let mut probe_sess = Session::new();
    let pr = probe_sess.eval_probe(script, true);
    assert!(pr.ok, "eval_probe failed:\n{}", pr.summary);
    assert!(!pr.rendered, "eval_probe must not allocate dense framebuffer");
    assert!(probe_sess.last_render.is_none());
    let insp = probe_sess.inspect(Some((0.5, 0.5)));
    assert!(insp.contains("probe(0.500,0.500):"));
    assert!(probe_sess.last_render.is_none(), "inspect after eval_probe must stay lazy");
    // Forced strict failure in eval_probe rolls back atomically
    let bad_p = probe_sess.eval_probe(r#"render(engine="fast", res=(128, 128), ev=9.0, strict=true)"#, true);
    assert!(!bad_p.ok, "ev=9.0 should fail strict in eval_probe");
    // Lazy materialization on export_png
    let lazy_png = probe_sess.export_png();
    assert_eq!(&lazy_png[0..4], &[137, 80, 78, 71]);
    assert!(probe_sess.last_render.is_some());
}

#[test]
fn shader_variant_keeps_source_material_and_texture_bindings() {
    use jolteon_ir::Material;
    let mut session = Session::new();
    let mut source = Material::preset("ceramic");
    source.name = "Paint".into();
    source.textures.uv_transform.scale = [2.0, 3.0];
    let original = session.scene.add_material(source);
    let result = session.eval_probe(r#"
        hero = sphere(0.4) | mat("paint_variant", from="Paint", shader="base=base*0.5; rough=x(uv)")
        camera(fov=45) | frame(hero)
    "#, false);
    assert!(!result.summary.starts_with("ERR"), "{}", result.summary);
    let mat_idx = session.scene.objects[session.vars["hero"][0]].material_override.unwrap();
    let material = &session.scene.materials[mat_idx as usize];
    assert_eq!(material.textures.uv_transform.scale, [2.0, 3.0]);
    assert!(!material.svm.is_empty());
    assert!(session.scene.materials[original as usize].svm.is_empty());
}

#[test]
fn a_failed_decode_does_not_install_partial_materials_or_consume_undo() {
    let mut session = Session::new();
    let count = session.scene.materials.len();
    let bytes = br#"{"asset":{"version":"2.0"},"materials":[{"name":"first"},{"extras":{"jolteon_shader":42}}]}"#;
    let error = session.load_bytes("hinge", "gltf", bytes).unwrap_err();
    assert!(error.contains("must be text"), "{error}");
    assert_eq!(session.scene.materials.len(), count);
    assert!(!session.vars.contains_key("hinge"));
    assert!(session.undo().is_err());
}

fn meter_lux(summary: &str, label: &str) -> f32 {
    let line = summary
        .lines()
        .find(|l| l.starts_with(&format!("incident '{label}'")))
        .unwrap_or_else(|| panic!("no reading '{label}' in:\n{summary}"));
    let e = line
        .split("E=")
        .nth(1)
        .unwrap()
        .split(" lx")
        .next()
        .unwrap();
    e.parse().unwrap()
}

#[test]
fn test_photometric_units_round_trip() {
    use jolteon_ir::{kelvin_to_rgb, Light, Vec3};
    let warm = kelvin_to_rgb(3200.0);
    let mut area = Light::area_rect(
        "a",
        Vec3::new(0.0, 0.0, 3.0),
        Vec3::ZERO,
        0.5,
        0.5,
        warm,
        1.0,
    );
    area.set_candela(1000.0);
    assert!((area.candela().unwrap() - 1000.0).abs() < 0.01);
    // A one-sided Lambertian emitter's flux is pi times its peak intensity.
    assert!((area.lumens().unwrap() - 1000.0 * std::f32::consts::PI).abs() < 0.1);
    let mut point = Light::point("p", Vec3::ZERO, warm, 1.0, 0.0);
    point.set_lumens(10_000.0);
    assert!((point.lumens().unwrap() - 10_000.0).abs() < 0.5);
    assert!((point.candela().unwrap() - 10_000.0 / (4.0 * std::f32::consts::PI)).abs() < 0.01);
    let mut spot = Light::spot("s", Vec3::ZERO, -Vec3::Z, Vec3::ONE, 1.0, 0.8, 0.2, 0.0);
    spot.set_lumens(800.0);
    assert!((spot.lumens().unwrap() - 800.0).abs() < 0.1);
    let mut sun = Light::sun("sun", Vec3::Z, warm, 1.0, 0.53);
    sun.set_lux(100_000.0);
    assert!(sun.lumens().is_none() && sun.candela().is_none());
    assert!(
        (sun.color.luminance() * sun.power * jolteon_ir::LUMENS_PER_WATT - 100_000.0).abs() < 1.0
    );
}

#[test]
fn test_photometric_units_reject_conflicts() {
    let mut s = Session::new();
    let both = s.eval(r#"point_light("p", power=100, lumens=800)"#, false);
    assert!(
        !both.ok && both.summary.contains("choose one intensity unit"),
        "{}",
        both.summary
    );
    let sun_cd = s.eval(r#"sun_light("sun", cd=1000)"#, false);
    assert!(
        !sun_cd.ok && sun_cd.summary.contains("does not accept cd="),
        "{}",
        sun_cd.summary
    );
    let area_lux = s.eval(r#"area_light("k", lux=500)"#, false);
    assert!(
        !area_lux.ok && area_lux.summary.contains("does not accept lux="),
        "{}",
        area_lux.summary
    );
}

/// CIE 171:2006 TC 5.2: 1000 cd source 3 m above a horizontal plane, Lambertian distribution.
#[test]
fn test_incident_meter_matches_cie171_point_source() {
    let mut s = Session::new();
    let out = s.eval(
        r#"
        env("solid", color=(0,0,0))
        floor = plane(8) | mat("lambert", base=(0.8,0.8,0.8), spec=0)
        iso = point_light("iso", pos=(0,0,3), cd=1000, radius=0)
        incident("A_iso", pos=(0,0,0))
        clear_lights()
        lum = area_light("lum", size=(0.01,0.01), pos=(0,0,3), target=(0,0,0), cd=1000)
        incident("A", pos=(0,0,0), normal=(0,0,1))
        incident("D", pos=(1.5,0,0))
        incident("J", pos=(1.5,1.5,0), facing=(1.5,1.5,1))
        incident("A_tilted", pos=(0,0,0), facing="lum")
        render(engine="fast", res=(32,32))
        "#,
        false,
    );
    assert!(out.rendered, "{}", out.summary);
    for (label, cie) in [
        ("A_iso", 111.11),
        ("A", 111.11),
        ("D", 71.11),
        ("J", 49.39),
        ("A_tilted", 111.11),
    ] {
        let e = meter_lux(&out.summary, label);
        assert!(
            ((e - cie) / cie).abs() < 0.002,
            "{label}: {e} lx vs CIE {cie} lx"
        );
    }
    assert!(out.summary.contains("EV100="), "{}", out.summary);
}

#[test]
fn test_incident_meter_respects_shadows_and_reports_bounce() {
    let mut s = Session::new();
    let out = s.eval(
        r#"
        env("solid", color=(0,0,0))
        floor = plane(8) | mat("lambert", base=(0.5,0.5,0.5), spec=0)
        blocker = box(1, 1, 0.1, at=(0,0,1.5), z0=1.5)
        sun = sun_light("sun", az=0, el=90, lux=50000)
        incident("shade", pos=(0,0,0))
        incident("open", pos=(3,0,0))
        incident("under_side", pos=(0,0,1.49), normal=(0,0,-1), bounce=1024)
        render(engine="fast", res=(32,32))
        "#,
        false,
    );
    assert!(meter_lux(&out.summary, "shade") < 1.0, "{}", out.summary);
    assert!(
        (meter_lux(&out.summary, "open") - 50_000.0).abs() < 50.0,
        "{}",
        out.summary
    );
    // The blocker's underside sees no sun, only light bounced off the sunlit floor.
    let bounce = meter_lux(&out.summary, "under_side");
    assert!(
        bounce > 1000.0 && bounce < 25_000.0,
        "bounce {bounce} lx:\n{}",
        out.summary
    );
}

#[test]
fn test_phase3_smooth_bloom_obb_decals_and_schuiten_1_to_5_upgrades() {
    use jolteon_cpu::encode::encode_png_rgba;
    use jolteon_cpu::postfx::apply_dual_kawase_bloom;
    use jolteon_ir::{multi_bounce_ao, specular_ao_lagarde, Texture2D, Vec3};
    use std::collections::HashMap;

    // 1. Sub-texel Jimenez bilinear tent bloom must decay strictly monotonically (zero 2x2 / 16x16 square blocks!)
    let (bw, bh) = (128usize, 128usize);
    let mut hdr = vec![Vec3::ZERO; bw * bh];
    hdr[64 * bw + 64] = Vec3::new(30.0, 8.0, 2.0);
    apply_dual_kawase_bloom(&mut hdr, bw, bh, 0.35);
    let mut prev = hdr[64 * bw + 65].luminance();
    assert!(prev > 0.01, "bloom halo must spread around bright impulse");
    for dx in 2..20 {
        let cur = hdr[64 * bw + (64 + dx)].luminance();
        assert!(
            cur < prev,
            "bloom halo had a block plateau/step at dx={dx}: cur={cur} >= prev={prev}"
        );
        prev = cur;
    }

    // 2. Halo-free straight-alpha decal bilinear interpolation check
    let rgba = vec![
        255, 255, 255, 255, 0, 0, 0, 0, 255, 255, 255, 255, 0, 0, 0, 0,
    ];
    let tex = Texture2D::from_rgba8("test_ink", 2, 2, rgba, true);
    let mid = tex.sample_bilinear_clamped_alpha(0.5, 0.5);
    assert!(
        (mid.w - 0.5).abs() < 1e-3 && mid.x > 0.99 && mid.y > 0.99 && mid.z > 0.99,
        "straight-alpha bilinear sample must preserve pure white ink without dark fringe: {mid:?}"
    );

    // 3. Jimenez (2016) Multi-Bounce Colored AO & Lagarde Specular Occlusion invariants
    assert_eq!(multi_bounce_ao(Vec3::new(0.8, 0.5, 0.2), 1.0), Vec3::ONE);
    let mb = multi_bounce_ao(Vec3::new(0.8, 0.2, 0.1), 0.5);
    assert!(mb.x > 0.5 && mb.x > mb.y && mb.y > mb.z);
    assert_eq!(specular_ao_lagarde(0.5, 1.0, 0.2), 1.0);
    assert!(specular_ao_lagarde(0.9, 0.45, 0.12) > specular_ao_lagarde(0.9, 0.45, 0.75));

    // 4. End-to-end crack-free displace + undisplaced EdgeSegBvh + Schuiten 1-5 + OBB foil_sticker decal
    let tmp_dir = std::env::temp_dir().join("jolteon_phase3_worktree_test");
    let _ = std::fs::create_dir_all(&tmp_dir);
    let decal_path = tmp_dir.join("caution_test.png");
    let mut sticker = vec![0u8; 32 * 32 * 4];
    for y in 4..28 {
        for x in 4..28 {
            let o = (y * 32 + x) * 4;
            sticker[o] = 220;
            sticker[o + 1] = 195;
            sticker[o + 2] = 45;
            sticker[o + 3] = 255;
        }
    }
    std::fs::write(&decal_path, encode_png_rgba(32, 32, &sticker)).expect("write temp sticker png");

    let mut sess = Session::new();
    sess.base_dir = Some(tmp_dir.clone());
    let script = r#"
        stage = studio_cyclorama(size=1.5, color=(0.12, 0.13, 0.15), rough=0.85)
        deck = box(0.06, 0.06, 0.02, z0=0)
          | displace("cast_stipple", mm=0.03, grain_mm=0.45, edge_mm=5.0)
          | mat("anodized", base=(0.03, 0.035, 0.045), metallic=0.15, rough=0.42, substrate="metal", bevel_mm=0.8, finish="cast_stipple", bump_mm=0.03, grain_mm=0.45, edge_wear=0.9, wear_mm=2.2, joint_grime=0.8, joint_mm=2.5, dust=0.45, scratches=0.75, scratch_mm=0.025)
        boss = box(0.024, 0.032, 0.008, z0=0.02)
          | mat("polymer_box", base=(0.025, 0.028, 0.032), metallic=0.0, rough=0.46, substrate="polymer", bevel_mm=0.6, edge_wear=0.85, wear_mm=1.8, joint_grime=0.7)
          | decal("caution_test", map="caution_test.png", preset="foil_sticker", at=(0.0, 0.0, 0.028), size=(0.018, 0.024, 0.004), normal=(0, 0, 1), up=(0, 1, 0), peel=0.55, crinkle=0.5, thickness_mm=0.09)
        area_light("key", power=8.0, size=(0.25, 0.25)) | aim(deck, az=-125, el=55, dist=0.32)
        env("product_dark_rim", ev=-1.0)
        camera(fov=24, fstop=5.6) | frame(deck, fill=0.78, az=-28, el=52) | focus_on(boss)
        render(engine="pt", res=(80, 80), spp=8, denoise="off", strict=false)
    "#;
    let res = sess.eval(script, false);
    assert!(res.ok && res.rendered, "{}", res.summary);

    let deck_oi = sess.vars["deck"][0];
    let deck_mid = sess.scene.objects[deck_oi].mesh_idx;
    let mesh = &sess.scene.meshes[deck_mid];
    assert!(mesh.indices.len() > 100);
    assert_eq!(sess.scene.mesh_convex_edges[deck_mid].len(), 12);

    let q = |p: Vec3| -> [i64; 3] {
        [
            (p.x as f64 * 1e6).round() as i64,
            (p.y as f64 * 1e6).round() as i64,
            (p.z as f64 * 1e6).round() as i64,
        ]
    };
    let mut edge_counts: HashMap<([i64; 3], [i64; 3]), usize> = HashMap::new();
    for &[i0, i1, i2] in &mesh.indices {
        let (k0, k1, k2) = (
            q(mesh.positions[i0 as usize]),
            q(mesh.positions[i1 as usize]),
            q(mesh.positions[i2 as usize]),
        );
        for (a, b) in [(k0, k1), (k1, k2), (k2, k0)] {
            let ek = if a <= b { (a, b) } else { (b, a) };
            *edge_counts.entry(ek).or_insert(0) += 1;
        }
    }
    assert_eq!(edge_counts.values().filter(|&&c| c != 2).count(), 0);

    let rgba_with_decal = sess.last_render.as_ref().expect("decal render").rgba8.clone();
    sess.scene.decals.clear();
    sess.last_render = None;
    let rgba_no_decal = sess.export_png();
    assert_ne!(rgba_with_decal, rgba_no_decal);
    let _ = std::fs::remove_dir_all(&tmp_dir);
}

#[test]
fn test_phase4_collimated_speckle_softbox_flags_and_dark_field_strict_oracle() {
    use jolteon_ir::{Light, SurfaceDetail, Vec3, PI};

    // 1. Coherent laser-speckle Rayleigh interference + Volume-Bragg eyebox angular cone
    let det = SurfaceDetail {
        collimated_axis: [0.0, -1.0, 0.0],
        eyebox_cos: (14.0_f32 * PI / 180.0).cos(),
        laser_speckle: 1.0,
        speckle_scale: 3800.0,
        ..SurfaceDetail::default()
    };
    assert!(det.is_collimated());
    assert_eq!(det.eval_laser_speckle_gain(Vec3::ZERO, Vec3::Z), 0.0);

    let wo_on = Vec3::new(0.0, -1.0, 0.0);
    let mut sum = 0.0f64;
    let mut min_g = f32::INFINITY;
    let mut max_g = 0.0f32;
    let n_pts = 64usize;
    for iz in 0..n_pts {
        for ix in 0..n_pts {
            let p = Vec3::new(ix as f32 * 0.00011, 0.0, iz as f32 * 0.00011);
            let g = det.eval_laser_speckle_gain(p, wo_on);
            sum += g as f64;
            min_g = min_g.min(g);
            max_g = max_g.max(g);
        }
    }
    let mean_g = sum / (n_pts * n_pts) as f64;
    assert!(
        min_g < 0.06 && max_g > 2.2 && (0.85..=1.18).contains(&mean_g),
        "coherent speckle must have dark destructive voids, bright sparkles, and unit mean: min={min_g:.3}, max={max_g:.3}, mean={mean_g:.3}"
    );

    // 2. Feathered + grid-shaped softbox exact flux conservation
    let mut sb = Light::area_rect("key", Vec3::Z, Vec3::ZERO, 0.3, 0.3, Vec3::ONE, 10.0);
    sb.feather = 0.65;
    let spread_rad = 65.0_f32 * PI / 180.0;
    assert!(sb.eval_rect_shaping(spread_rad, 0.995, 0.995, 1.0) < 0.01);
    let mut spatial_acc = 0.0f64;
    let n_uv = 100usize;
    for iv in 0..n_uv {
        let v = -1.0 + 2.0 * (iv as f32 + 0.5) / n_uv as f32;
        for iu in 0..n_uv {
            let u = -1.0 + 2.0 * (iu as f32 + 0.5) / n_uv as f32;
            spatial_acc += sb.eval_rect_shaping(PI, u, v, 1.0) as f64;
        }
    }
    let spatial_mean = spatial_acc / (n_uv * n_uv) as f64;
    assert!(
        (spatial_mean - 1.0).abs() < 0.01,
        "softbox feather must conserve 100% spatial flux: mean={spatial_mean:.4}"
    );

    let mut hemi_acc = 0.0f64;
    let n_mu = 500usize;
    for i in 0..n_mu {
        let mu = (i as f32 + 0.5) / n_mu as f32;
        // Hemispherical cosine-weighted average: \int_0^1 S(mu) * 2 * mu dmu == 1
        hemi_acc += (Light::eval_spread_shaping(spread_rad, mu) * 2.0 * mu) as f64;
    }
    let hemi_mean = hemi_acc / n_mu as f64;
    assert!(
        (hemi_mean - 1.0).abs() < 0.01,
        "softbox spread grid must conserve 100% hemispherical flux: mean={hemi_mean:.4}"
    );

    // 3. End-to-end unified dark-field strict=true render (on-axis eyebox vs off-axis top view, zero scale hack!)
    let mut sess = Session::new();
    let base_script = r#"
        housing = box(0.055, 0.075, 0.032, z0=0)
          | mat("anodized_gunmetal", base=(0.014, 0.016, 0.020), metallic=0.25, rough=0.40, bevel_mm=0.22)
        reticle = box(0.018, 0.0004, 0.012, at=(0.0, -0.042, 0.018))
          | mat("holo_ret", base=(1.0, 0.18, 0.04), emission=18.0, emission_color=(1.0, 0.16, 0.03), collimated=(0, -1, 0), eyebox_deg=14, speckle=0.90, speckle_mm=0.28)
        flag_card("neg_left", size=(0.30, 0.30)) | aim(housing, az=-92, el=18, dist=0.09)
        area_light("key", power=8.5, size=(0.24, 0.24), feather=0.65, spread=70) | aim(housing, az=-125, el=52, dist=0.30)
        area_light("rim", power=6.0, size=(0.16, 0.28), feather=0.55, spread=75) | aim(housing, az=125, el=36, dist=0.30)
        env("product_dark_rim", ev=-2.5, bg_ev=-20.0)
        camera(fov=26) | frame(housing, fill=0.72, az=0, el=3)
        render(engine="pt", res=(56, 56), spp=24, tone="agx_punchy", bloom=0.12, denoise="atrous", dark_field=true, strict=true)
    "#;
    let r_on = sess.eval(base_script, true);
    assert!(r_on.ok && r_on.rendered, "on-axis dark_field strict render failed:\n{}", r_on.summary);
    let rgba_on = &sess.last_render.as_ref().expect("on-axis output").rgba8;
    // Void corner has zero TPDF noise floor (only at most 1-2 LSB of 6-mip red bloom tail on a 56x56 frame)
    assert!(rgba_on[0] <= 2 && rgba_on[2] == 0, "void corner unexpected noise: {:?}", &rgba_on[0..3]);
    // Center reticle region must show bright AgX red-orange hologram emission
    let has_red_reticle = rgba_on
        .chunks_exact(4)
        .any(|px| px[0] > 180 && px[0] > px[1].saturating_add(25) && px[0] > px[2].saturating_add(45));
    assert!(has_red_reticle, "on-axis view must reconstruct bright red collimated reticle");

    // Off-axis top view using the EXACT SAME reticle (no scale hack!) must hide reticle and pass strict=true
    let r_top = sess.eval(
        r#"
        camera(fov=22) | frame(housing, fill=0.74, az=0, el=86)
        render(engine="pt", res=(56, 56), spp=24, tone="agx_punchy", bloom=0.06, denoise="atrous", dark_field=true, strict=true)
        "#,
        true,
    );
    assert!(r_top.ok && r_top.rendered, "off-axis top dark_field strict render failed:\n{}", r_top.summary);
    let rgba_top = &sess.last_render.as_ref().expect("top output").rgba8;
    assert_eq!(&rgba_top[0..3], &[0, 0, 0], "unbloomed dark-field void corner must remain exact #000000");
    let has_red_leak = rgba_top.chunks_exact(4).any(|px| px[0] > 160 && px[0] > px[1].saturating_mul(3));
    assert!(!has_red_leak, "off-axis top view must not leak collimated reticle outside eyebox");

    // Genuine underexposure (-10 EV) must STILL fail EXP_OK even when dark_field=true
    let r_under = sess.eval(
        r#"
        render(engine="pt", res=(64, 64), spp=16, ev=-10.0, dark_field=true, strict=true)
        "#,
        true,
    );
    assert!(
        !r_under.ok && r_under.summary.contains("EXP_OK"),
        "dark_field=true must still reject underexposed foreground: {}",
        r_under.summary
    );

    // Phase 5: Directional wear_bias=(x,y,z) parses and sets SurfaceDetail::wear_bias cleanly
    let r_bias = sess.eval(
        r#"
        housing | mat("biased", base=(0.01, 0.012, 0.015), metallic=0.3, rough=0.4, edge_wear=0.9, wear_bias=(0.25, -0.75, 0.65))
        "#,
        false,
    );
    assert!(r_bias.ok, "wear_bias DSL should parse cleanly: {}", r_bias.summary);
    let biased_mat = sess.scene.materials.iter().find(|m| m.name == "biased").expect("biased mat");
    assert!((biased_mat.detail.wear_bias[0] - 0.25).abs() < 1e-5);
    assert!((biased_mat.detail.wear_bias[1] + 0.75).abs() < 1e-5);
    assert!((biased_mat.detail.wear_bias[2] - 0.65).abs() < 1e-5);
}

#[test]
fn focus_sets_and_clears_the_question_focus() {
    let mut sess = Session::new();
    let ok = |sess: &mut Session, code: &str| {
        let r = sess.eval(code, false);
        assert!(r.ok, "{code}: {}", r.summary);
    };
    ok(&mut sess, r#"focus(parts="base, pin", tags="top", lineage=(3, 7), context_spp=2, dilate=0)"#);
    let f = sess.scene.focus.clone().expect("focus set");
    assert_eq!(f.parts, vec!["base".to_string(), "pin".to_string()]);
    assert_eq!(f.tags, vec!["top".to_string()]);
    assert_eq!(f.lineages, vec![3, 7]);
    assert_eq!((f.context_spp, f.dilate), (2, 0));

    ok(&mut sess, r#"focus(parts="pin")"#);
    let f = sess.scene.focus.clone().expect("focus set");
    assert_eq!((f.context_spp, f.dilate), (4, 1), "defaults");

    ok(&mut sess, "focus(off)");
    assert!(sess.scene.focus.is_none());

    assert!(!sess.eval("focus(context_spp=2)", false).ok, "a focus needs a selector");
    ok(&mut sess, r#"render(engine="pt", spp=8, adaptive=0)"#);
    assert_eq!(sess.config.adaptive_threshold, 0.0);
}

#[test]
fn skin_sss_dsl_preset_and_params_parse() {
    let mut sess = Session::new();
    let res = sess.eval(
        r#"sphere(0.5) | mat("skin", sss=0.85, sss_radius_mm=(4.8, 1.7, 0.7), sss_aniso=0.75)
render(engine="fast", res=(64,64), strict=false)"#,
        false,
    );
    assert!(res.ok, "skin sss parse failed: {}", res.summary);
    let mat = sess
        .scene
        .materials
        .iter()
        .find(|m| m.name == "skin")
        .expect("skin material created");
    assert!((mat.pbr.sss_weight - 0.85).abs() < 1e-5);
    assert!((mat.pbr.sss_radius[0] - 0.0048).abs() < 1e-6);
    assert!((mat.pbr.sss_radius[1] - 0.0017).abs() < 1e-6);
    assert!((mat.pbr.sss_radius[2] - 0.0007).abs() < 1e-6);
    assert!((mat.pbr.sss_anisotropy - 0.75).abs() < 1e-5);
    assert_ne!(mat.pbr.flags & jolteon_ir::LOBE_SSS, 0);
}

#[test]
fn voxel_volume_fire_and_smoke_dsl_roundtrip() {
    let mut sess = Session::new();
    let res = sess.eval(
        r#"plane(4.0)
fire_sim(pos=(0,0,0), size=(0.8,0.8,1.2), res=16, steps=6, density_scale=3.0, emission=0.8)
render(engine="pt", res=(32,32), spp=4, denoise="off", strict=false)"#,
        false,
    );
    assert!(res.ok, "fire_sim DSL failed: {}", res.summary);
    let vol = sess.scene.voxel_volume.as_ref().expect("voxel_volume created");
    assert!(vol.is_active());
    assert!(!vol.temperature.is_empty());
    assert!(!vol.flame.is_empty());
}

#[test]
fn hair_groom_and_human_eye_caustics_dsl_roundtrip() {
    let mut sess = Session::new();
    let res = sess.eval(
        r#"hair_groom(strands=120, segs=4, clumps=8, length=0.14) | mat("hair_auburn", tilt=3.0)
human_eye(radius=0.05, iris_color=(0.18, 0.40, 0.48), caustics=true, pos=(0.18, 0.0, 0.0))
sphere(0.08) | place(x=-0.18) | mat("caustic_glass", caustics=true)
sun_light("sun", az=45, el=35, power=4.0)
camera(pos=(0, -1.2, 0.05), target=(0, 0, 0))
render(engine="pt", res=(48,48), spp=4, denoise="off", strict=false)"#,
        false,
    );
    assert!(res.ok, "hair + human_eye DSL failed: {}", res.summary);
    assert!(sess.scene.materials.iter().any(|m| (m.pbr.flags & jolteon_ir::LOBE_HAIR) != 0));
    assert!(sess.scene.materials.iter().any(|m| (m.pbr.flags & jolteon_ir::LOBE_CAUSTIC_CASTER) != 0));
}

#[test]
fn dsl_light_linking_groups_and_displacement_roundtrip() {
    let mut sess = Session::new();
    let res = sess.eval(
        r#"left = sphere(0.3) | place(x=-0.55) | mat("left_mat", base=(0.85,0.85,0.85), spec=0) | displace("cast_stipple", mm=0.5, grain_mm=8.0, edge_mm=40.0, smooth=true, midlevel=0.5)
right = sphere(0.3) | place(x=0.55) | mat("right_mat", base=(0.85,0.85,0.85), spec=0)
blocker = box(0.8, 0.8, 0.04) | place(x=0.55, z=0.65) | hero(false) | mat("blk", base=(0.05,0.05,0.05))
env("studio_soft", ev=-20)
point_light("k_red", pos=(-0.55, -1.2, 0.8), color=(1,0,0), power=160, radius=0.04, group="key") | link(left)
point_light("r_blue", pos=(0.55, 0.0, 1.4), color=(0,0,1), power=180, radius=0.04, group="rim") | link(right) | shadow_exclude(blocker)
camera(pos=(0, -2.5, 0.2), target=(0, 0, 0), fov=34)
render(engine="pt", res=(48,36), spp=16, denoise="off", dark_field=true, light_groups=true, strict=false)"#,
        false,
    );
    assert!(res.rendered, "DSL light-linking + light-groups did not render: {}", res.summary);
    assert!(sess.scene.has_light_linking());
    let lg_pngs = sess.export_light_group_pngs();
    assert_eq!(lg_pngs.len(), 3, "expected env + key + rim light groups");
    let exr = sess.export_exr();
    let exr_s = String::from_utf8_lossy(&exr);
    assert!(exr_s.contains("LightGroup_key.R") && exr_s.contains("LightGroup_rim.B") && exr_s.contains("CryptoMaterial00.R"));
}
