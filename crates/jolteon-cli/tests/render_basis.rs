use std::fs;
use std::io::{BufRead, BufReader, Write};
use std::path::PathBuf;
use std::process::{Command, Stdio};

fn bin() -> &'static str {
    env!("CARGO_BIN_EXE_jolteon")
}

fn temp_dir(name: &str) -> PathBuf {
    let p = std::env::temp_dir().join(format!("jolteon_{name}_{}", std::process::id()));
    let _ = fs::remove_dir_all(&p);
    fs::create_dir_all(&p).unwrap();
    p
}

fn write_test_obj(dir: &PathBuf) -> PathBuf {
    let path = dir.join("cube.obj");
    let obj = "\
v -0.5 -0.5 0.0
v  0.5 -0.5 0.0
v  0.5  0.5 0.0
v -0.5  0.5 0.0
v -0.5 -0.5 1.0
v  0.5 -0.5 1.0
v  0.5  0.5 1.0
v -0.5  0.5 1.0
f 1 2 3 4
f 5 6 7 8
f 1 2 6 5
f 2 3 7 6
f 3 4 8 7
f 4 1 5 8
";
    fs::write(&path, obj).unwrap();
    path
}

fn check_basis_dir(dir: &PathBuf, expected_w: usize, expected_h: usize) {
    let manifest_path = dir.join("light_basis.json");
    assert!(manifest_path.exists(), "missing light_basis.json in {}", dir.display());
    let text = fs::read_to_string(&manifest_path).unwrap();
    let parsed = jolteon_cpu::loaders::parse_json(&text).expect("manifest JSON must parse");
    assert_eq!(
        parsed.get("schema_version").and_then(jolteon_cpu::loaders::JVal::as_str),
        Some("jolteon.light_basis.v1")
    );
    assert_eq!(parsed.get("valid").and_then(jolteon_cpu::loaders::JVal::as_bool), Some(true));
    assert_eq!(
        parsed.get("linearity_checked").and_then(jolteon_cpu::loaders::JVal::as_bool),
        Some(true)
    );
    assert_eq!(parsed.get("width").and_then(jolteon_cpu::loaders::JVal::as_usize), Some(expected_w));
    assert_eq!(parsed.get("height").and_then(jolteon_cpu::loaders::JVal::as_usize), Some(expected_h));
    assert_eq!(parsed.get("linear_radiance").and_then(jolteon_cpu::loaders::JVal::as_bool), Some(true));
    let scale = parsed.get("linear_scale").and_then(jolteon_cpu::loaders::JVal::as_f32).unwrap();
    assert!(scale > 0.0 && scale.is_finite());
    assert_eq!(
        parsed.get("per_pass_linear_scale").and_then(jolteon_cpu::loaders::JVal::as_bool),
        Some(true)
    );
    assert_eq!(
        parsed.get("combined_fg_clipped_pixels").and_then(jolteon_cpu::loaders::JVal::as_usize),
        Some(0)
    );
    assert_eq!(
        parsed.get("pass_fg_clipped_pixels").and_then(jolteon_cpu::loaders::JVal::as_usize),
        Some(0)
    );
    let max_err = parsed
        .get("linearity_check_max_err")
        .and_then(jolteon_cpu::loaders::JVal::as_f32)
        .unwrap();
    assert!(
        max_err < 0.002,
        "linearity_check_max_err must be < 0.002, got {max_err} (manifest:\n{text})"
    );
    let passes = parsed.get("passes").and_then(jolteon_cpu::loaders::JVal::as_arr).unwrap();
    assert_eq!(passes.len(), 4, "expected key, fill, rim, env passes");
    let ids: Vec<&str> = passes
        .iter()
        .map(|p| p.get("id").and_then(jolteon_cpu::loaders::JVal::as_str).unwrap())
        .collect();
    assert_eq!(ids, vec!["key", "fill", "rim", "env"]);
    for p in passes {
        for field in ["exr", "linear_png16", "preview_png"] {
            let fname = p.get(field).and_then(jolteon_cpu::loaders::JVal::as_str).unwrap();
            let fp = dir.join(fname);
            assert!(fp.exists() && fs::metadata(&fp).unwrap().len() > 32, "missing {fname}");
        }
    }
    let mask_name = parsed
        .get("foreground_mask_png")
        .and_then(jolteon_cpu::loaders::JVal::as_str)
        .unwrap();
    assert!(dir.join(mask_name).exists());
}

#[test]
fn cli_render_basis_cpu_emits_additive_manifest_and_passes() {
    let dir = temp_dir("cli_basis_cpu");
    let obj = write_test_obj(&dir);
    let out_dir = dir.join("basis_cpu");
    let output = Command::new(bin())
        .args([
            "render",
            obj.to_str().unwrap(),
            "--backend",
            "cpu",
            "--res",
            "96x96",
            "--shadow-samples",
            "4",
            "--render-basis",
            out_dir.to_str().unwrap(),
        ])
        .output()
        .expect("run jolteon render --render-basis");
    assert!(
        output.status.success(),
        "CPU render-basis failed:\nstdout={}\nstderr={}",
        String::from_utf8_lossy(&output.stdout),
        String::from_utf8_lossy(&output.stderr)
    );
    check_basis_dir(&out_dir, 96, 96);
    let _ = fs::remove_dir_all(&dir);
}

#[cfg(feature = "gpu")]
#[test]
fn cli_render_basis_gpu_emits_additive_manifest_and_passes() {
    let dir = temp_dir("cli_basis_gpu");
    let obj = write_test_obj(&dir);
    let out_dir = dir.join("basis_gpu");
    let output = Command::new(bin())
        .args([
            "render",
            obj.to_str().unwrap(),
            "--backend",
            "gpu",
            "--res",
            "128x128",
            "--shadow-samples",
            "8",
            "--render-basis",
            out_dir.to_str().unwrap(),
        ])
        .output()
        .expect("run jolteon render --backend gpu --render-basis");
    assert!(
        output.status.success(),
        "GPU render-basis failed:\nstdout={}\nstderr={}",
        String::from_utf8_lossy(&output.stdout),
        String::from_utf8_lossy(&output.stderr)
    );
    check_basis_dir(&out_dir, 128, 128);
    let _ = fs::remove_dir_all(&dir);
}

#[test]
fn cli_eval_and_batch_worker_render_basis_work_end_to_end() {
    let dir = temp_dir("cli_basis_eval_worker");
    let eval_out = dir.join("eval_basis");
    let script = "orb = sphere(1.0)\nrender(engine=\"realtime\",res=(64,64),taa=1,strict=false)";
    let eval_res = Command::new(bin())
        .args([
            "eval",
            "--backend",
            "cpu",
            "--render-basis",
            eval_out.to_str().unwrap(),
        ])
        .stdin(Stdio::piped())
        .stdout(Stdio::piped())
        .stderr(Stdio::piped())
        .spawn()
        .and_then(|mut child| {
            child.stdin.take().unwrap().write_all(script.as_bytes())?;
            child.wait_with_output()
        })
        .expect("run jolteon eval --render-basis");
    assert!(
        eval_res.status.success(),
        "eval --render-basis failed:\nstdout={}\nstderr={}",
        String::from_utf8_lossy(&eval_res.stdout),
        String::from_utf8_lossy(&eval_res.stderr)
    );
    check_basis_dir(&eval_out, 64, 64);

    // Also test `batch-worker` `render_basis` command using an existing GLB fixture if available,
    // or a minimal valid binary GLB triangle written right here.
    let glb_path = dir.join("tri.glb");
    write_minimal_glb(&glb_path);
    let worker_out = dir.join("worker_basis");

    let mut child = Command::new(bin())
        .args(["batch-worker", "--backend", "auto"])
        .stdin(Stdio::piped())
        .stdout(Stdio::piped())
        .stderr(Stdio::piped())
        .spawn()
        .expect("spawn batch-worker");
    let mut stdin = child.stdin.take().unwrap();
    let mut reader = BufReader::new(child.stdout.take().unwrap());

    let mut line = String::new();
    reader.read_line(&mut line).unwrap();
    assert!(line.contains("\"ready\":true"), "unexpected banner: {line}");

    writeln!(
        stdin,
        "{{\"cmd\":\"load\",\"model\":\"{}\"}}",
        glb_path.to_str().unwrap()
    )
    .unwrap();
    stdin.flush().unwrap();
    line.clear();
    reader.read_line(&mut line).unwrap();
    assert!(line.contains("\"ok\":true"), "load failed: {line}");

    writeln!(
        stdin,
        "{{\"cmd\":\"render_basis\",\"out_dir\":\"{}\",\"az\":32,\"el\":22,\"size\":[64,64],\"shadow_samples\":4}}",
        worker_out.to_str().unwrap()
    )
    .unwrap();
    stdin.flush().unwrap();
    line.clear();
    reader.read_line(&mut line).unwrap();
    assert!(line.contains("\"ok\":true"), "render_basis failed: {line}");
    drop(stdin);
    let status = child.wait().unwrap();
    assert!(status.success());

    check_basis_dir(&worker_out, 64, 64);
    let _ = fs::remove_dir_all(&dir);
}

fn write_minimal_glb(path: &PathBuf) {
    // 3 vertices (36 bytes) + 3 u16 indices (6 bytes, padded to 8) = 44 bytes BIN chunk
    let positions: [[f32; 3]; 3] = [[-0.5, 0.0, 0.0], [0.5, 0.0, 0.0], [0.0, 0.8, 0.2]];
    let indices: [u16; 3] = [0, 1, 2];
    let mut bin_data = Vec::new();
    for p in &positions {
        for c in p {
            bin_data.extend_from_slice(&c.to_le_bytes());
        }
    }
    for idx in &indices {
        bin_data.extend_from_slice(&idx.to_le_bytes());
    }
    while bin_data.len() % 4 != 0 {
        bin_data.push(0);
    }
    let json_str = format!(
        "{{\"asset\":{{\"version\":\"2.0\"}},\"scene\":0,\"scenes\":[{{\"nodes\":[0]}}],\"nodes\":[{{\"mesh\":0,\"name\":\"tri\"}}],\"meshes\":[{{\"primitives\":[{{\"attributes\":{{\"POSITION\":0}},\"indices\":1}}]}}],\"buffers\":[{{\"byteLength\":{}}}],\"bufferViews\":[{{\"buffer\":0,\"byteOffset\":0,\"byteLength\":36}},{{\"buffer\":0,\"byteOffset\":36,\"byteLength\":6}}],\"accessors\":[{{\"bufferView\":0,\"componentType\":5126,\"count\":3,\"type\":\"VEC3\",\"min\":[-0.5,0.0,0.0],\"max\":[0.5,0.8,0.2]}},{{\"bufferView\":1,\"componentType\":5123,\"count\":3,\"type\":\"SCALAR\"}}]}}",
        bin_data.len()
    );
    let mut json_bytes = json_str.into_bytes();
    while json_bytes.len() % 4 != 0 {
        json_bytes.push(b' ');
    }
    let total_len = 12 + 8 + json_bytes.len() + 8 + bin_data.len();
    let mut glb = Vec::with_capacity(total_len);
    glb.extend_from_slice(b"glTF");
    glb.extend_from_slice(&2u32.to_le_bytes());
    glb.extend_from_slice(&(total_len as u32).to_le_bytes());
    glb.extend_from_slice(&(json_bytes.len() as u32).to_le_bytes());
    glb.extend_from_slice(b"JSON");
    glb.extend_from_slice(&json_bytes);
    glb.extend_from_slice(&(bin_data.len() as u32).to_le_bytes());
    glb.extend_from_slice(b"BIN\0");
    glb.extend_from_slice(&bin_data);
    fs::write(path, glb).unwrap();
}

fn write_colored_quad_glb(path: &PathBuf, rgb_u8: [u8; 3]) {
    // glTF Y-up quad in XY plane (after glTF->Z-up becomes XZ plane facing -Y).
    let positions: [[f32; 3]; 4] = [
        [-1.0, -1.0, 0.0],
        [1.0, -1.0, 0.0],
        [1.0, 1.0, 0.0],
        [-1.0, 1.0, 0.0],
    ];
    let normals: [[f32; 3]; 4] = [[0.0, 0.0, 1.0]; 4];
    let colors: [[u8; 4]; 4] = [[rgb_u8[0], rgb_u8[1], rgb_u8[2], 255]; 4];
    let indices: [u16; 6] = [0, 1, 2, 0, 2, 3];
    let mut bin_data = Vec::new();
    for p in &positions {
        for c in p { bin_data.extend_from_slice(&c.to_le_bytes()); }
    }
    for n in &normals {
        for c in n { bin_data.extend_from_slice(&c.to_le_bytes()); }
    }
    for col in &colors {
        bin_data.extend_from_slice(col);
    }
    for idx in &indices {
        bin_data.extend_from_slice(&idx.to_le_bytes());
    }
    while bin_data.len() % 4 != 0 {
        bin_data.push(0);
    }
    // offsets: pos=0 (48B), nrm=48 (48B), col=96 (16B), idx=112 (12B)
    let json_str = format!(
        "{{\"asset\":{{\"version\":\"2.0\"}},\"scene\":0,\"scenes\":[{{\"nodes\":[0]}}],\"nodes\":[{{\"mesh\":0,\"name\":\"quad\"}}],\"materials\":[{{\"name\":\"white\",\"pbrMetallicRoughness\":{{\"baseColorFactor\":[1,1,1,1],\"metallicFactor\":0,\"roughnessFactor\":0.8}}}}],\"meshes\":[{{\"primitives\":[{{\"attributes\":{{\"POSITION\":0,\"NORMAL\":1,\"COLOR_0\":2}},\"indices\":3,\"material\":0}}]}}],\"buffers\":[{{\"byteLength\":{}}}],\"bufferViews\":[{{\"buffer\":0,\"byteOffset\":0,\"byteLength\":48}},{{\"buffer\":0,\"byteOffset\":48,\"byteLength\":48}},{{\"buffer\":0,\"byteOffset\":96,\"byteLength\":16}},{{\"buffer\":0,\"byteOffset\":112,\"byteLength\":12}}],\"accessors\":[{{\"bufferView\":0,\"componentType\":5126,\"count\":4,\"type\":\"VEC3\",\"min\":[-1,-1,0],\"max\":[1,1,0]}},{{\"bufferView\":1,\"componentType\":5126,\"count\":4,\"type\":\"VEC3\"}},{{\"bufferView\":2,\"componentType\":5121,\"normalized\":true,\"count\":4,\"type\":\"VEC4\"}},{{\"bufferView\":3,\"componentType\":5123,\"count\":6,\"type\":\"SCALAR\"}}]}}",
        bin_data.len()
    );
    let mut json_bytes = json_str.into_bytes();
    while json_bytes.len() % 4 != 0 {
        json_bytes.push(b' ');
    }
    let total_len = 12 + 8 + json_bytes.len() + 8 + bin_data.len();
    let mut glb = Vec::with_capacity(total_len);
    glb.extend_from_slice(b"glTF");
    glb.extend_from_slice(&2u32.to_le_bytes());
    glb.extend_from_slice(&(total_len as u32).to_le_bytes());
    glb.extend_from_slice(&(json_bytes.len() as u32).to_le_bytes());
    glb.extend_from_slice(b"JSON");
    glb.extend_from_slice(&json_bytes);
    glb.extend_from_slice(&(bin_data.len() as u32).to_le_bytes());
    glb.extend_from_slice(b"BIN\0");
    glb.extend_from_slice(&bin_data);
    fs::write(path, glb).unwrap();
}

fn many_lights_script(count: usize, with_fog: bool) -> String {
    let mut s = String::from(
        "sphere(0.6) | mat(\"matte\", base=(0.65, 0.58, 0.52), rough=0.65) | place(x=0, y=0, z=0.6)\n\
         env(\"studio_soft\", ev=-1.0)\n",
    );
    for i in 0..count {
        let ang = (i as f32) * (std::f32::consts::TAU / count as f32);
        let x = ang.cos() * 2.4;
        let y = ang.sin() * 2.4;
        let z = 1.2 + 0.5 * (i % 3) as f32;
        s.push_str(&format!(
            "point_light(\"p{i:02}\", pos=({x:.3}, {y:.3}, {z:.3}), power=18, temp=5200)\n"
        ));
    }
    if with_fog {
        s.push_str("fog(density=0.04, color=(0.85, 0.88, 0.92), aniso=0.5, max_dist=15)\n");
    }
    s.push_str("camera(pos=(0, -3.2, 1.1), target=(0, 0, 0.6), fov=42)\n");
    s.push_str("render(engine=\"realtime\", res=(128, 96), strict=false)\n");
    s
}

#[cfg(feature = "gpu")]
#[test]
fn cli_render_basis_gpu_many_lights_16_17_22_and_volume_are_additive() {
    let dir = temp_dir("cli_basis_many_lights_gpu");
    for (label, count, fog) in [
        ("lights_16", 16usize, false),
        ("lights_17", 17usize, false),
        ("lights_22", 22usize, false),
        ("vol_12", 12usize, true),
    ] {
        let script_path = dir.join(format!("{label}.jolt"));
        let out_dir = dir.join(format!("out_{label}"));
        fs::write(&script_path, many_lights_script(count, fog)).unwrap();
        let output = Command::new(bin())
            .args([
                "eval",
                script_path.to_str().unwrap(),
                "--backend",
                "gpu",
                "--render-basis",
                out_dir.to_str().unwrap(),
            ])
            .output()
            .expect("run jolteon eval --render-basis");
        assert!(
            output.status.success(),
            "{label} failed:\nstdout={}\nstderr={}",
            String::from_utf8_lossy(&output.stdout),
            String::from_utf8_lossy(&output.stderr)
        );
        let text = fs::read_to_string(out_dir.join("light_basis.json")).unwrap();
        let parsed = jolteon_cpu::loaders::parse_json(&text).unwrap();
        assert_eq!(parsed.get("valid").and_then(jolteon_cpu::loaders::JVal::as_bool), Some(true));
        let max_err = parsed
            .get("linearity_check_max_err")
            .and_then(jolteon_cpu::loaders::JVal::as_f32)
            .unwrap();
        let png16_err = parsed
            .get("png16_roundtrip_max_err")
            .and_then(jolteon_cpu::loaders::JVal::as_f32)
            .unwrap();
        assert!(
            max_err < 1e-4,
            "{label}: expected max_err < 1e-4, got {max_err} (manifest:\n{text})"
        );
        assert!(
            png16_err.is_finite() && png16_err < 0.01,
            "{label}: expected bounded png16_roundtrip_max_err, got {png16_err}"
        );
        let passes = parsed.get("passes").and_then(jolteon_cpu::loaders::JVal::as_arr).unwrap();
        assert_eq!(passes.len(), count + 1, "{label}: expected {count} lights + env");
    }
    let _ = fs::remove_dir_all(&dir);
}

#[test]
fn cli_eval_warns_explicitly_when_spp_is_capped() {
    let dir = temp_dir("cli_eval_spp_warn");
    let script_path = dir.join("spp_cap.jolt");
    fs::write(
        &script_path,
        "sphere(0.5) | place(x=0, y=0, z=0.5)\n\
         env(\"studio_soft\")\n\
         camera(pos=(0, -2.5, 0.7), target=(0, 0, 0.5), fov=40)\n\
         render(engine=\"realtime\", res=(64, 64), spp=6144, strict=false)\n",
    )
    .unwrap();
    let output = Command::new(bin())
        .args(["eval", script_path.to_str().unwrap(), "--backend", "cpu", "--no-strict"])
        .output()
        .expect("run jolteon eval");
    assert!(output.status.success());
    let stdout = String::from_utf8_lossy(&output.stdout);
    let stderr = String::from_utf8_lossy(&output.stderr);
    assert!(
        stderr.contains("6144") && stderr.contains("4096"),
        "expected explicit spp cap warning on stderr, got:\nstderr={stderr}\nstdout={stdout}"
    );
    assert!(
        stdout.contains("WARN:") && stdout.contains("6144") && stdout.contains("4096"),
        "expected explicit spp cap warning in summary, got:\nstdout={stdout}"
    );
    let _ = fs::remove_dir_all(&dir);
}

#[test]
fn cli_glb_vertex_color_0_tints_surface_cpu_and_gpu() {
    let dir = temp_dir("cli_glb_color0");
    let glb_path = dir.join("red_quad.glb");
    // Linear red [0.95, 0.05, 0.05] -> u8 [242, 13, 13]
    write_colored_quad_glb(&glb_path, [242, 13, 13]);

    let backends: &[&str] = if cfg!(feature = "gpu") { &["cpu", "gpu"] } else { &["cpu"] };
    for &backend in backends {
        let out_png = dir.join(format!("out_{backend}.png"));
        let output = Command::new(bin())
            .args([
                "render",
                glb_path.to_str().unwrap(),
                "--backend",
                backend,
                "--mode",
                "realtime",
                "--res",
                "64x64",
                "--az",
                "0",
                "--el",
                "0",
                "--no-strict",
                "--out",
                out_png.to_str().unwrap(),
            ])
            .output()
            .expect("render COLOR_0 glb");
        assert!(
            output.status.success(),
            "COLOR_0 render ({backend}) failed:\nstderr={}",
            String::from_utf8_lossy(&output.stderr)
        );
        let bytes = fs::read(&out_png).unwrap();
        let (w, h, rgba) = jolteon_cpu::encode::decode_png_rgba(&bytes).unwrap();
        let cx = (w / 2) as usize;
        let cy = (h / 2) as usize;
        let base = (cy * w as usize + cx) * 4;
        let (r, g, b) = (rgba[base], rgba[base + 1], rgba[base + 2]);
        assert!(
            r > 120 && r > g.saturating_add(50) && r > b.saturating_add(50),
            "COLOR_0 ({backend}): center pixel should be strongly red, got rgb=({r},{g},{b})"
        );
    }
    let _ = fs::remove_dir_all(&dir);
}

#[test]
fn batch_worker_render_switches_custom_hdr_env_and_rejects_invalid_envs() {
    let dir = temp_dir("batch_worker_env_switch");
    let glb_path = dir.join("tri.glb");
    write_minimal_glb(&glb_path);

    // Create a minimal valid Radiance .hdr file with bright blue-green sky (distinct from studio_3point).
    let hdr_path = dir.join("custom_sky.hdr");
    let mut hdr = b"#?RADIANCE\nFORMAT=32-bit_rle_rgbe\n\n-Y 4 +X 8\n".to_vec();
    for _ in 0..(4 * 8) {
        // RGBE bright cyan-blue (~(0.1, 4.0, 12.0)): exp = 128 + 4 = 132 -> scale 16 -> R=2, G=64, B=192
        hdr.extend_from_slice(&[2, 64, 192, 132]);
    }
    fs::write(&hdr_path, &hdr).unwrap();

    let mut child = Command::new(bin())
        .args(["batch-worker", "--backend", "auto"])
        .stdin(Stdio::piped())
        .stdout(Stdio::piped())
        .stderr(Stdio::piped())
        .spawn()
        .expect("spawn batch-worker");
    let mut stdin = child.stdin.take().unwrap();
    let mut reader = BufReader::new(child.stdout.take().unwrap());

    let mut line = String::new();
    reader.read_line(&mut line).unwrap();
    assert!(line.contains("\"ready\":true"));
    let banner = jolteon_cpu::loaders::parse_json(line.trim()).expect("banner json");
    let fp = banner
        .get("renderer_fingerprint")
        .and_then(jolteon_cpu::loaders::JVal::as_str)
        .expect("ready banner must include renderer_fingerprint");
    let sha = banner
        .get("binary_sha256")
        .and_then(jolteon_cpu::loaders::JVal::as_str)
        .expect("ready banner must include binary_sha256");
    assert_eq!(sha.len(), 64, "expected 64-char sha256 hex, got {sha}");
    assert_eq!(fp, format!("sha256:{}", &sha[..16]));

    let mut send = |json: &str| -> String {
        writeln!(stdin, "{json}").unwrap();
        stdin.flush().unwrap();
        line.clear();
        reader.read_line(&mut line).unwrap();
        line.clone()
    };

    let resp = send(&format!("{{\"cmd\":\"load\",\"model\":\"{}\"}}", glb_path.to_str().unwrap()));
    assert!(resp.contains("\"ok\":true"), "load failed: {resp}");

    let out_studio = dir.join("r_studio.png");
    let out_hdr1 = dir.join("r_hdr1.png");
    let out_overcast = dir.join("r_overcast.png");
    let out_hdr2 = dir.join("r_hdr2.png");

    // studio -> HDR -> overcast -> HDR on one resident scene.
    for (out_p, env_val) in [
        (&out_studio, "studio_3point"),
        (&out_hdr1, hdr_path.to_str().unwrap()),
        (&out_overcast, "arch_overcast"),
        (&out_hdr2, hdr_path.to_str().unwrap()),
    ] {
        let r = send(&format!(
            "{{\"cmd\":\"render\",\"out\":\"{}\",\"env\":\"{}\",\"size\":[64,64],\"az\":20,\"el\":15,\"engine\":\"fast\",\"strict\":false}}",
            out_p.to_str().unwrap(),
            env_val
        ));
        assert!(r.contains("\"ok\":true"), "render env={env_val} failed: {r}");
    }

    // Unknown preset and missing image path must return explicit errors, not silent fallback.
    let err_unknown = send(&format!(
        "{{\"cmd\":\"render\",\"out\":\"{}\",\"env\":\"totally_bogus_env\",\"size\":[32,32],\"az\":20,\"el\":15}}",
        dir.join("bad1.png").to_str().unwrap()
    ));
    assert!(err_unknown.contains("\"ok\":false"), "unknown env should fail: {err_unknown}");

    let err_missing = send(&format!(
        "{{\"cmd\":\"render\",\"out\":\"{}\",\"env\":\"/nonexistent/missing_sky.hdr\",\"size\":[32,32],\"az\":20,\"el\":15}}",
        dir.join("bad2.png").to_str().unwrap()
    ));
    assert!(err_missing.contains("\"ok\":false"), "missing hdr should fail: {err_missing}");

    drop(stdin);
    assert!(child.wait().unwrap().success());

    let b_studio = fs::read(&out_studio).unwrap();
    let b_hdr1 = fs::read(&out_hdr1).unwrap();
    let b_overcast = fs::read(&out_overcast).unwrap();
    let b_hdr2 = fs::read(&out_hdr2).unwrap();
    assert_ne!(b_studio, b_hdr1, "custom HDR render must differ from studio_3point");
    assert_ne!(b_overcast, b_hdr1, "custom HDR render must differ from arch_overcast");
    assert_eq!(b_hdr1, b_hdr2, "repeated HDR render after overcast switch must be byte-identical");

    let _ = fs::remove_dir_all(&dir);
}

#[cfg(feature = "gpu")]
#[test]
fn cli_render_basis_hotspot_fits_per_pass_scale_without_clipping() {
    let dir = temp_dir("cli_basis_hotspot_gpu");
    let script_path = dir.join("hotspot.jolt");
    let out_dir = dir.join("out_hot");
    fs::write(
        &script_path,
        "clear_lights()\n\
         ball = sphere(0.6, z0=0.0) | mat(\"ceramic\", color=(0.9,0.9,0.9), roughness=0.40)\n\
         env(\"studio_soft\",ev=-2,bg_ev=-2)\n\
         point_light(\"near\", pos=(0,-0.61,0.6), power=1, color=(1,0.9,0.8), radius=0.005)\n\
         camera(fov=37, pos=(0.45,-2.65,1.23), target=(0,0,0.6))\n\
         render(engine=\"realtime\",res=(128,96),taa=1,shadow_samples=8,tone=\"agx\",auto_ev=false,bloom=0)\n",
    )
    .unwrap();
    let output = Command::new(bin())
        .args([
            "eval",
            script_path.to_str().unwrap(),
            "--backend",
            "gpu",
            "--render-basis",
            out_dir.to_str().unwrap(),
        ])
        .output()
        .expect("run hotspot basis");
    assert!(
        output.status.success(),
        "hotspot basis failed:\nstdout={}\nstderr={}",
        String::from_utf8_lossy(&output.stdout),
        String::from_utf8_lossy(&output.stderr)
    );
    let text = fs::read_to_string(out_dir.join("light_basis.json")).unwrap();
    let parsed = jolteon_cpu::loaders::parse_json(&text).unwrap();
    assert_eq!(parsed.get("valid").and_then(jolteon_cpu::loaders::JVal::as_bool), Some(true));
    assert_eq!(
        parsed.get("combined_fg_clipped_pixels").and_then(jolteon_cpu::loaders::JVal::as_usize),
        Some(0),
        "combined hotspot must not clip foreground pixels (manifest:\n{text})"
    );
    assert_eq!(
        parsed.get("pass_fg_clipped_pixels").and_then(jolteon_cpu::loaders::JVal::as_usize),
        Some(0),
        "isolated hotspot passes must not clip foreground pixels (manifest:\n{text})"
    );
    let passes = parsed.get("passes").and_then(jolteon_cpu::loaders::JVal::as_arr).unwrap();
    let near = passes
        .iter()
        .find(|p| p.get("id").and_then(jolteon_cpu::loaders::JVal::as_str) == Some("near"))
        .unwrap();
    let env = passes
        .iter()
        .find(|p| p.get("id").and_then(jolteon_cpu::loaders::JVal::as_str) == Some("env"))
        .unwrap();
    let near_scale = near.get("linear_scale").and_then(jolteon_cpu::loaders::JVal::as_f32).unwrap();
    let near_peak = near.get("fg_peak_linear").and_then(jolteon_cpu::loaders::JVal::as_f32).unwrap();
    let env_scale = env.get("linear_scale").and_then(jolteon_cpu::loaders::JVal::as_f32).unwrap();
    assert!(near_peak > 64.0, "expected hotspot > 64.0, got {near_peak}");
    assert!(near_scale >= near_peak, "near_scale ({near_scale}) must cover near_peak ({near_peak})");
    assert!(env_scale <= 2.0, "dim env pass should keep tight scale <= 2.0, got {env_scale}");

    let _ = fs::remove_dir_all(&dir);
}

fn write_shot_v1_glb(path: &PathBuf, json_str: &str, positions: &[[f32; 3]], indices: &[u16]) {
    let mut bin_data = Vec::new();
    for p in positions {
        for c in p {
            bin_data.extend_from_slice(&c.to_le_bytes());
        }
    }
    let idx_off = bin_data.len();
    for &i in indices {
        bin_data.extend_from_slice(&i.to_le_bytes());
    }
    while bin_data.len() % 4 != 0 {
        bin_data.push(0);
    }
    let json_filled = json_str
        .replace("__BIN_LEN__", &bin_data.len().to_string())
        .replace("__POS_LEN__", &(positions.len() * 12).to_string())
        .replace("__IDX_OFF__", &idx_off.to_string())
        .replace("__IDX_LEN__", &(indices.len() * 2).to_string())
        .replace("__POS_COUNT__", &positions.len().to_string())
        .replace("__IDX_COUNT__", &indices.len().to_string());
    let mut json_bytes = json_filled.into_bytes();
    while json_bytes.len() % 4 != 0 {
        json_bytes.push(b' ');
    }
    let total_len = 12 + 8 + json_bytes.len() + 8 + bin_data.len();
    let mut glb = Vec::with_capacity(total_len);
    glb.extend_from_slice(b"glTF");
    glb.extend_from_slice(&2u32.to_le_bytes());
    glb.extend_from_slice(&(total_len as u32).to_le_bytes());
    glb.extend_from_slice(&(json_bytes.len() as u32).to_le_bytes());
    glb.extend_from_slice(&0x4E4F_534Au32.to_le_bytes());
    glb.extend_from_slice(&json_bytes);
    glb.extend_from_slice(&(bin_data.len() as u32).to_le_bytes());
    glb.extend_from_slice(&0x004E_4942u32.to_le_bytes());
    glb.extend_from_slice(&bin_data);
    fs::write(path, glb).unwrap();
}

#[test]
fn batch_worker_shot_v1_mount_transforms_lights_repeatability_and_errors() {
    let dir = temp_dir("shot_v1_mount");
    let site_glb = dir.join("site.glb");
    let actors_glb = dir.join("actors.glb");

    // Layer 1 (site): wide white diffuse floor at Y=0 in glTF +Y space (X in [-6,6], Z in [-6,6]).
    let floor_pos: [[f32; 3]; 4] = [
        [-6.0, 0.0, -6.0],
        [6.0, 0.0, -6.0],
        [6.0, 0.0, 6.0],
        [-6.0, 0.0, 6.0],
    ];
    let floor_idx: [u16; 6] = [0, 2, 1, 0, 3, 2];
    let site_json = r#"{
      "asset":{"version":"2.0"},
      "scene":0,
      "scenes":[{"nodes":[0]}],
      "materials":[{"name":"floor_mat","pbrMetallicRoughness":{"baseColorFactor":[0.85,0.85,0.85,1.0],"metallicFactor":0.0,"roughnessFactor":0.85}}],
      "nodes":[{"mesh":0,"name":"Floor"}],
      "meshes":[{"primitives":[{"attributes":{"POSITION":0},"indices":1,"material":0}]}],
      "buffers":[{"byteLength":__BIN_LEN__}],
      "bufferViews":[{"buffer":0,"byteOffset":0,"byteLength":__POS_LEN__},{"buffer":0,"byteOffset":__IDX_OFF__,"byteLength":__IDX_LEN__}],
      "accessors":[
        {"bufferView":0,"componentType":5126,"count":__POS_COUNT__,"type":"VEC3","min":[-6,0,-6],"max":[6,0,6]},
        {"bufferView":1,"componentType":5123,"count":__IDX_COUNT__,"type":"SCALAR"}
      ]
    }"#;
    write_shot_v1_glb(&site_glb, site_json, &floor_pos, &floor_idx);

    // Layer 2 (actors): actor "rover" at rest [-2, 0.5, 0] with child pivot "pivot_turret" and
    // world-root KHR point light "headlamp" placed directly above rover at [-2, 1.5, 0].
    let box_pos: [[f32; 3]; 4] = [
        [-0.35, 0.0, -0.35],
        [0.35, 0.0, -0.35],
        [0.35, 0.0, 0.35],
        [-0.35, 0.0, 0.35],
    ];
    let box_idx: [u16; 6] = [0, 2, 1, 0, 3, 2];
    let actors_json = r#"{
      "asset":{"version":"2.0"},
      "extensionsUsed":["KHR_lights_punctual"],
      "extensions":{"KHR_lights_punctual":{"lights":[{"name":"Headlamp","type":"point","color":[1.0,0.9,0.7],"intensity":180.0}]}},
      "scene":0,
      "scenes":[{"nodes":[0,2]}],
      "materials":[{"name":"rover_mat","pbrMetallicRoughness":{"baseColorFactor":[0.3,0.4,0.5,1.0],"metallicFactor":0.1,"roughnessFactor":0.6}}],
      "nodes":[
        {"name":"RoverRoot","translation":[-2.0,0.4,0.0],"children":[1],"extras":{"blueDraftPlacementId":"rover"}},
        {"name":"pivot_turret","mesh":0,"translation":[0.0,0.2,0.0]},
        {"name":"HeadlampNode","translation":[-2.0,1.4,0.0],"extensions":{"KHR_lights_punctual":{"light":0}},"extras":{"blueDraftLightId":"headlamp","blueDraftMount":"rover","jolteon_light_power":260.0,"jolteon_light_radius":0.1}}
      ],
      "meshes":[{"primitives":[{"attributes":{"POSITION":0},"indices":1,"material":0}]}],
      "buffers":[{"byteLength":__BIN_LEN__}],
      "bufferViews":[{"buffer":0,"byteOffset":0,"byteLength":__POS_LEN__},{"buffer":0,"byteOffset":__IDX_OFF__,"byteLength":__IDX_LEN__}],
      "accessors":[
        {"bufferView":0,"componentType":5126,"count":__POS_COUNT__,"type":"VEC3","min":[-0.35,0,-0.35],"max":[0.35,0,0.35]},
        {"bufferView":1,"componentType":5123,"count":__IDX_COUNT__,"type":"SCALAR"}
      ]
    }"#;
    write_shot_v1_glb(&actors_glb, actors_json, &box_pos, &box_idx);

    let mut child = Command::new(bin())
        .args(["batch-worker", "--backend", "auto"])
        .current_dir(&dir)
        .stdin(Stdio::piped())
        .stdout(Stdio::piped())
        .stderr(Stdio::piped())
        .spawn()
        .expect("spawn batch-worker");
    let mut stdin = child.stdin.take().unwrap();
    let mut reader = BufReader::new(child.stdout.take().unwrap());

    let mut banner_line = String::new();
    reader.read_line(&mut banner_line).unwrap();
    assert!(banner_line.contains("shot-v1"), "banner missing shot-v1: {banner_line}");

    let mut send = |req: &str| -> jolteon_cpu::loaders::JVal {
        writeln!(stdin, "{req}").unwrap();
        stdin.flush().unwrap();
        let mut line = String::new();
        reader.read_line(&mut line).unwrap();
        jolteon_cpu::loaders::parse_json(&line).unwrap_or_else(|e| panic!("bad json '{line}': {e}"))
    };

    // 1. Mount both layers using relative paths and explicit light_mounts.
    let mresp = send(
        r#"{"cmd":"mount","up":"+Y","layers":[{"id":"site","model":"site.glb","static":false},{"id":"actors","model":"actors.glb","static":false}],"env":{"source":"studio_soft","ev":-14.0,"bg_ev":-14.0},"keep_imported_lights":true,"light_mounts":{"headlamp":"rover"}}"#,
    );
    assert_eq!(mresp.get("ok").and_then(jolteon_cpu::loaders::JVal::as_bool), Some(true), "mount failed: {mresp:?}");
    assert_eq!(mresp.get("lights").and_then(jolteon_cpu::loaders::JVal::as_usize), Some(1));

    // 2. Frame A1 (rover at rest left X=-2, looking from +Z toward origin in +Y space, with depth_out + low_noise).
    let fa1 = send(
        r#"{"cmd":"render","frame":0,"clock_s":0.0,"seed":42,"out":"frames/a1.png","depth_out":"frames/a1_depth.png","eye":[0,5.5,7.5],"target":[0,0,0],"fov":45,"size":[128,96],"engine":"realtime","taa":1,"shadow_samples":4,"low_noise":true,"actors":{"rover":{"translation":[-2,0.4,0],"rotation":[0,0,0,1],"scale":1,"pivots":{"pivot_turret":{"translation":[0,0.2,0],"rotation":[0,0,0,1]}}}},"strict":false}"#,
    );
    assert_eq!(fa1.get("ok").and_then(jolteon_cpu::loaders::JVal::as_bool), Some(true), "fa1: {fa1:?}");

    // 3. Camera-only move: MUST skip TLAS, lights, env, and env_header updates!
    let fcam = send(
        r#"{"cmd":"render","frame":1,"clock_s":0.04,"seed":42,"out":"frames/cam.png","eye":[0.5,5.5,7.5],"target":[0,0,0],"fov":45,"size":[128,96],"engine":"realtime","taa":1,"shadow_samples":4,"low_noise":true,"actors":{"rover":{"translation":[-2,0.4,0],"rotation":[0,0,0,1],"scale":1,"pivots":{"pivot_turret":{"translation":[0,0.2,0],"rotation":[0,0,0,1]}}}},"strict":false}"#,
    );
    assert_eq!(fcam.get("ok").and_then(jolteon_cpu::loaders::JVal::as_bool), Some(true), "fcam: {fcam:?}");
    assert_eq!(fcam.get("tlas_updated").and_then(jolteon_cpu::loaders::JVal::as_bool), Some(false));
    assert_eq!(fcam.get("lights_updated").and_then(jolteon_cpu::loaders::JVal::as_bool), Some(false));
    assert_eq!(fcam.get("env_updated").and_then(jolteon_cpu::loaders::JVal::as_bool), Some(false));
    assert_eq!(fcam.get("env_header_updated").and_then(jolteon_cpu::loaders::JVal::as_bool), Some(false));

    // 4. Fog-only change: MUST update ONLY env_header (not env pixels, not TLAS, not lights)!
    let ffog = send(
        r#"{"cmd":"render","frame":2,"clock_s":0.08,"seed":42,"out":"frames/fog.png","eye":[0.5,5.5,7.5],"target":[0,0,0],"fov":45,"size":[128,96],"engine":"realtime","taa":1,"shadow_samples":4,"low_noise":true,"actors":{"rover":{"translation":[-2,0.4,0],"rotation":[0,0,0,1],"scale":1,"pivots":{"pivot_turret":{"translation":[0,0.2,0],"rotation":[0,0,0,1]}}}},"fog":{"density":0.02,"color":[0.6,0.7,0.9],"aniso":0.15,"height":20,"base":0,"dist":100},"strict":false}"#,
    );
    assert_eq!(ffog.get("ok").and_then(jolteon_cpu::loaders::JVal::as_bool), Some(true), "ffog: {ffog:?}");
    assert_eq!(ffog.get("tlas_updated").and_then(jolteon_cpu::loaders::JVal::as_bool), Some(false));
    assert_eq!(ffog.get("lights_updated").and_then(jolteon_cpu::loaders::JVal::as_bool), Some(false));
    assert_eq!(ffog.get("env_updated").and_then(jolteon_cpu::loaders::JVal::as_bool), Some(false));
    assert_eq!(ffog.get("env_header_updated").and_then(jolteon_cpu::loaders::JVal::as_bool), Some(true));

    // 5. Frame B: move rover to right X=+2 (with rotated pivot_turret), clearing fog back to 0.
    // Mounted headlamp MUST move from X=-2 to X=+2!
    let fb = send(
        r#"{"cmd":"render","frame":3,"clock_s":0.12,"seed":42,"out":"frames/b.png","eye":[0,5.5,7.5],"target":[0,0,0],"fov":45,"size":[128,96],"engine":"realtime","taa":1,"shadow_samples":4,"low_noise":true,"actors":{"rover":{"translation":[2,0.4,0],"rotation":[0,0,0,1],"scale":1,"pivots":{"pivot_turret":{"translation":[0,0.2,0],"rotation":[0,0.7071068,0,0.7071068]}}}},"strict":false}"#,
    );
    assert_eq!(fb.get("ok").and_then(jolteon_cpu::loaders::JVal::as_bool), Some(true), "fb: {fb:?}");
    assert_eq!(fb.get("tlas_updated").and_then(jolteon_cpu::loaders::JVal::as_bool), Some(true));
    assert_eq!(fb.get("lights_updated").and_then(jolteon_cpu::loaders::JVal::as_bool), Some(true));

    // 6. Frame A2: return to exact Frame A1 state -> MUST be byte-identical PNG & depth!
    let fa2 = send(
        r#"{"cmd":"render","frame":4,"clock_s":0.16,"seed":42,"out":"frames/a2.png","depth_out":"frames/a2_depth.png","eye":[0,5.5,7.5],"target":[0,0,0],"fov":45,"size":[128,96],"engine":"realtime","taa":1,"shadow_samples":4,"low_noise":true,"actors":{"rover":{"translation":[-2,0.4,0],"rotation":[0,0,0,1],"scale":1,"pivots":{"pivot_turret":{"translation":[0,0.2,0],"rotation":[0,0,0,1]}}}},"strict":false}"#,
    );
    assert_eq!(fa2.get("ok").and_then(jolteon_cpu::loaders::JVal::as_bool), Some(true), "fa2: {fa2:?}");

    // 7. Explicit error checks: unknown actor, unknown pivot, unknown light_weight, and strict reject.
    let err_actor = send(
        r#"{"cmd":"render","out":"frames/e1.png","eye":[0,5,7],"target":[0,0,0],"size":[64,48],"actors":{"ghost":{"translation":[0,0,0]}}}"#,
    );
    assert_eq!(err_actor.get("ok").and_then(jolteon_cpu::loaders::JVal::as_bool), Some(false));
    assert!(err_actor.get("error").and_then(jolteon_cpu::loaders::JVal::as_str).unwrap_or("").contains("unknown actor"));

    let err_pivot = send(
        r#"{"cmd":"render","out":"frames/e2.png","eye":[0,5,7],"target":[0,0,0],"size":[64,48],"actors":{"rover":{"pivots":{"pivot_missing":{"rotation":[0,0,0,1]}}}}}"#,
    );
    assert_eq!(err_pivot.get("ok").and_then(jolteon_cpu::loaders::JVal::as_bool), Some(false));
    assert!(err_pivot.get("error").and_then(jolteon_cpu::loaders::JVal::as_str).unwrap_or("").contains("unknown pivot"));

    let err_strict = send(
        r#"{"cmd":"render","out":"frames/e3.png","eye":[0,5.5,7.5],"target":[0,0,0],"fov":45,"size":[64,48],"engine":"realtime","taa":1,"light_weights":{"headlamp":0.0},"strict":true}"#,
    );
    assert_eq!(err_strict.get("ok").and_then(jolteon_cpu::loaders::JVal::as_bool), Some(false), "pitch-black frame must fail strict=true: {err_strict:?}");
    assert_eq!(err_strict.get("strict_pass").and_then(jolteon_cpu::loaders::JVal::as_bool), Some(false));

    drop(stdin);
    assert!(child.wait().unwrap().success());

    // Verify A1 == A2 byte-for-byte (both RGB and 16-bit metric depth), and verify depth values (sky=0, floor center ~9.3m = 930cm).
    let bytes_a1 = fs::read(dir.join("frames/a1.png")).unwrap();
    let bytes_b = fs::read(dir.join("frames/b.png")).unwrap();
    let bytes_a2 = fs::read(dir.join("frames/a2.png")).unwrap();
    assert_eq!(bytes_a1, bytes_a2, "A -> B -> A must be byte-identical");
    assert_ne!(bytes_a1, bytes_b, "A and B must differ");

    let depth_a1_bytes = fs::read(dir.join("frames/a1_depth.png")).unwrap();
    let depth_a2_bytes = fs::read(dir.join("frames/a2_depth.png")).unwrap();
    assert_eq!(depth_a1_bytes, depth_a2_bytes, "A -> B -> A depth_out must be byte-identical");
    let (dw, dh, depth16) = jolteon_cpu::encode::decode_png_gray16(&depth_a1_bytes).unwrap();
    assert_eq!((dw, dh), (128, 96));
    // Center pixel hits floor at origin (0,0,0) from eye (0,5.5,7.5) -> distance sqrt(5.5^2+7.5^2) = 9.30m -> ~930 cm.
    let center_cm = depth16[(dh as usize / 2) * (dw as usize) + (dw as usize / 2)];
    assert!(
        (880..=980).contains(&center_cm),
        "expected center floor metric depth ~930cm, got {center_cm}cm"
    );
    // Top-left corner misses the 12x12 floor -> sky == 0.
    assert_eq!(depth16[0], 0, "expected sky pixel depth to be 0");

    let (wa, ha, rgba_a) = jolteon_cpu::encode::decode_png_rgba(&bytes_a1).unwrap();
    let (wb, hb, rgba_b) = jolteon_cpu::encode::decode_png_rgba(&bytes_b).unwrap();
    let luma_centroid_x = |w: u32, h: u32, rgba: &[u8]| -> f64 {
        let (mut wx, mut ws) = (0.0f64, 0.0f64);
        for y in 0..h {
            for x in 0..w {
                let i = ((y * w + x) * 4) as usize;
                let lum = 0.2126 * rgba[i] as f64 + 0.7152 * rgba[i + 1] as f64 + 0.0722 * rgba[i + 2] as f64;
                if lum > 8.0 {
                    wx += x as f64 * lum;
                    ws += lum;
                }
            }
        }
        wx / ws.max(1e-6)
    };
    let cx_a = luma_centroid_x(wa, ha, &rgba_a);
    let cx_b = luma_centroid_x(wb, hb, &rgba_b);
    assert!(
        cx_a < (wa as f64) * 0.45 && cx_b > (wb as f64) * 0.55,
        "mounted headlamp illumination centroid must shift from left to right with rover: cx_a={cx_a:.1}, cx_b={cx_b:.1}"
    );

    let _ = fs::remove_dir_all(&dir);
}
