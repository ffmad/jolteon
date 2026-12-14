//! Persistent single-process batch evaluator (`jolteon batch-worker`).
//! Keeps the Metal/CPU device, compiled pipelines, environment caches, and loaded GLB
//! (meshes, textures, BLASes, rigid animation rig) resident across cameras and poses.
//! Evaluates rigid node animations in memory with sub-millisecond TLAS-only updates,
//! eliminating per-view process spawns and intermediate pose GLB churn.
use super::{BackendPref, FrameRenderer};
use jolteon_cpu::encode::{encode_png_gray8, encode_png_rgba};
use jolteon_cpu::env::BakedEnv;
use jolteon_cpu::fixtures::make_studio_cyclorama;
use jolteon_cpu::loaders::{load_glb_file_with_rig, parse_json, GlbRig, JVal};
use jolteon_cpu::{render_scene, RenderOutput};
use jolteon_ir::{
    kelvin_to_rgb, Aabb, DenoiseMode, EnvConfig, EnvPreset, Light, Mat4, Material,
    OpenPbrParams, RenderConfig, RenderEngineKind, Scene, SceneObject, ToneMapper, Vec3, PI,
};
use std::collections::{HashMap, HashSet};
use std::fs;
use std::io::{self, BufRead, Write};
use std::path::Path;
use std::process::ExitCode;
use std::sync::Arc;
use std::time::Instant;

pub(super) const VERSION_STAMP: &str = concat!("jolteon ", env!("CARGO_PKG_VERSION"), " (batch-v1)");

#[derive(Clone, Debug, PartialEq, Eq, Hash)]
struct EnvKey {
    preset: String,
    ev_bits: u32,
    bg_ev_bits: u32,
    rot_bits: u32,
    bg_blur_bits: u32,
}

#[derive(Clone, Debug, PartialEq, Eq)]
struct PoseKey {
    clip: String,
    secs_bits: u64,
}

#[derive(Clone, Debug, PartialEq, Eq)]
struct StudioKey {
    size_bits: u32,
    ground_bits: [u32; 3],
    rough_bits: u32,
    rot_bits: u32,
}

struct LoadedModel {
    scene: Scene,
    rig: GlbRig,
    subject_objs: Vec<usize>,
    subject_oids: HashSet<u32>,
    current_pose: Option<PoseKey>,
    #[cfg(feature = "gpu")]
    gpu_fast: Option<jolteon_gpu::GpuUploadedScene>,
    #[cfg(feature = "gpu")]
    gpu_fast_env: Option<EnvKey>,
    studio_scene: Option<Scene>,
    studio_key: Option<StudioKey>,
    studio_pose: Option<PoseKey>,
    #[cfg(feature = "gpu")]
    gpu_studio: Option<jolteon_gpu::GpuUploadedScene>,
    #[cfg(feature = "gpu")]
    gpu_studio_env: Option<EnvKey>,
}

struct WorkerState {
    renderer: FrameRenderer,
    env_cache: HashMap<EnvKey, Arc<BakedEnv>>,
    model: Option<LoadedModel>,
}

pub(super) fn run(args: &[String]) -> ExitCode {
    let mut backend = BackendPref::default_for_build();
    let mut it = args.iter();
    while let Some(arg) = it.next() {
        match arg.as_str() {
            "--backend" => match it
                .next()
                .ok_or_else(|| "missing backend".to_string())
                .and_then(|s| BackendPref::parse(s))
            {
                Ok(v) => backend = v,
                Err(e) => {
                    eprintln!("ERR [batch-worker]: {e}");
                    return ExitCode::from(2);
                }
            },
            other => {
                eprintln!("ERR [batch-worker]: unknown option '{other}'");
                return ExitCode::from(2);
            }
        }
    }

    let renderer = match FrameRenderer::open(backend) {
        Ok(r) => r,
        Err(e) => {
            eprintln!("ERR [batch-worker]: {e}");
            return ExitCode::FAILURE;
        }
    };
    #[cfg(feature = "gpu")]
    {
        let mut fast_cfg = RenderConfig::default();
        fast_cfg.engine = RenderEngineKind::Fast;
        renderer.warm_for(&fast_cfg);
    }

    let backend_name = match &renderer {
        FrameRenderer::Cpu => "cpu",
        #[cfg(feature = "gpu")]
        FrameRenderer::Gpu { .. } => jolteon_gpu::BACKEND_NAME,
    };

    let mut state = WorkerState {
        renderer,
        env_cache: HashMap::new(),
        model: None,
    };

    let stdin = io::stdin();
    let stdout = io::stdout();
    let mut out = stdout.lock();
    if writeln!(
        out,
        "{{\"ready\":true,\"version\":\"{}\",\"backend\":\"{}\"}}",
        json_escape(VERSION_STAMP),
        json_escape(backend_name)
    )
    .and_then(|_| out.flush())
    .is_err()
    {
        return ExitCode::FAILURE;
    }

    for line in stdin.lock().lines() {
        let line = match line {
            Ok(l) => l,
            Err(e) => {
                eprintln!("ERR [batch-worker]: stdin read: {e}");
                return ExitCode::FAILURE;
            }
        };
        let trimmed = line.trim();
        if trimmed.is_empty() {
            continue;
        }
        let resp = match state.handle_line(trimmed) {
            Ok(json) => json,
            Err(err) => format!("{{\"ok\":false,\"error\":\"{}\"}}", json_escape(&err)),
        };
        if writeln!(out, "{resp}").and_then(|_| out.flush()).is_err() {
            return ExitCode::FAILURE;
        }
    }
    ExitCode::SUCCESS
}

impl WorkerState {
    fn get_or_build_env(&mut self, settings: &EnvConfig, preset_name: &str) -> (EnvKey, Arc<BakedEnv>) {
        let key = EnvKey {
            preset: preset_name.to_ascii_lowercase(),
            ev_bits: settings.exposure_ev.to_bits(),
            bg_ev_bits: settings.bg_exposure_ev.to_bits(),
            rot_bits: settings.rotation_deg.to_bits(),
            bg_blur_bits: settings.bg_blur.to_bits(),
        };
        let baked = self
            .env_cache
            .entry(key.clone())
            .or_insert_with(|| Arc::new(BakedEnv::build(settings)))
            .clone();
        (key, baked)
    }

    fn handle_line(&mut self, line: &str) -> Result<String, String> {
        let req = parse_json(line)?;
        let cmd = req
            .get("cmd")
            .and_then(JVal::as_str)
            .ok_or("missing 'cmd' field")?;
        match cmd {
            "load" => self.cmd_load(&req),
            "render" => self.cmd_render(&req),
            "ping" => Ok("{\"ok\":true}".to_string()),
            other => Err(format!("unknown command '{other}'")),
        }
    }

    fn cmd_load(&mut self, req: &JVal) -> Result<String, String> {
        let t0 = Instant::now();
        let model_path = req
            .get("model")
            .and_then(JVal::as_str)
            .ok_or("load: missing 'model' path")?;
        let mut scene = Scene::default();
        let (subject_objs, rig) = load_glb_file_with_rig(&mut scene, Path::new(model_path), "study")?;
        let subject_oids: HashSet<u32> = subject_objs
            .iter()
            .filter_map(|&oi| scene.objects.get(oi).map(|o| o.id))
            .collect();
        let clips_json: Vec<String> = rig
            .clip_names()
            .into_iter()
            .map(|c| format!("\"{}\"", json_escape(c)))
            .collect();
        let obj_count = subject_objs.len();
        self.model = Some(LoadedModel {
            scene,
            rig,
            subject_objs,
            subject_oids,
            current_pose: None,
            #[cfg(feature = "gpu")]
            gpu_fast: None,
            #[cfg(feature = "gpu")]
            gpu_fast_env: None,
            studio_scene: None,
            studio_key: None,
            studio_pose: None,
            #[cfg(feature = "gpu")]
            gpu_studio: None,
            #[cfg(feature = "gpu")]
            gpu_studio_env: None,
        });
        let load_ms = t0.elapsed().as_secs_f64() * 1000.0;
        Ok(format!(
            "{{\"ok\":true,\"load_ms\":{load_ms:.3},\"objects\":{obj_count},\"clips\":[{}]}}",
            clips_json.join(",")
        ))
    }

    fn cmd_render(&mut self, req: &JVal) -> Result<String, String> {
        let t0 = Instant::now();
        let out_path = req
            .get("out")
            .and_then(JVal::as_str)
            .ok_or("render: missing 'out' path")?;
        let mask_out = req.get("mask_out").and_then(JVal::as_str);
        let sheet = req.get("sheet").and_then(JVal::as_str);
        let eye_opt = req.get("eye").and_then(JVal::as_vec3);
        let target_opt = req.get("target").and_then(JVal::as_vec3);
        let az_opt = req.get("az").and_then(JVal::as_f32);
        let el_opt = req.get("el").and_then(JVal::as_f32);
        let fill = req.get("fill").and_then(JVal::as_f32).unwrap_or(0.78);
        let orbit_mode = sheet.is_some() || (eye_opt.is_none() && (az_opt.is_some() || el_opt.is_some()));
        let (eye, target) = if orbit_mode {
            ([0.0f32; 3], [0.0f32; 3])
        } else {
            (
                eye_opt.ok_or("render: missing 'eye' (or 'az'/'el'/'sheet')")?,
                target_opt.ok_or("render: missing 'target' (or 'az'/'el'/'sheet')")?,
            )
        };
        let fov = req.get("fov").and_then(JVal::as_f32).unwrap_or(45.0);
        let size_arr = req
            .get("size")
            .and_then(JVal::as_arr)
            .filter(|a| a.len() >= 2)
            .ok_or("render: missing 'size'")?;
        let width = size_arr[0].as_usize().ok_or("render: invalid width")? as u32;
        let height = size_arr[1].as_usize().ok_or("render: invalid height")? as u32;
        let ev = req.get("ev").and_then(JVal::as_f32).unwrap_or(0.0);
        let strict = req.get("strict").and_then(JVal::as_bool).unwrap_or(true);
        let pose: Option<(String, f64)> = match req.get("pose") {
            Some(JVal::Arr(arr)) if arr.len() >= 2 => {
                let clip = arr[0].as_str().ok_or("render: pose[0] must be clip name")?;
                let secs = match &arr[1] {
                    JVal::Num(n) => *n,
                    _ => return Err("render: pose[1] must be seconds".into()),
                };
                Some((clip.to_string(), secs))
            }
            Some(JVal::Null) | None => None,
            _ => return Err("render: invalid 'pose' field".into()),
        };
        let pose_key = pose.as_ref().map(|(c, s)| PoseKey {
            clip: c.clone(),
            secs_bits: s.to_bits(),
        });

        let studio = req.get("studio").filter(|v| !matches!(v, JVal::Null));
        let mut cfg = RenderConfig::default();
        cfg.width = width;
        cfg.height = height;
        cfg.exposure_ev = 0.0;
        cfg.auto_exposure = req.get("auto_ev").and_then(JVal::as_bool).unwrap_or(false);
        cfg.strict = strict;
        if let Some(tone) = req.get("tone").and_then(JVal::as_str).and_then(ToneMapper::from_str_opt) {
            cfg.tonemap = tone;
        } else if orbit_mode {
            cfg.tonemap = ToneMapper::Agx;
        } else {
            cfg.tonemap = ToneMapper::AgxPunchy;
        }
        if let Some(den) = req.get("denoise").and_then(JVal::as_str) {
            cfg.denoise = match den {
                "off" => DenoiseMode::Off,
                "fast" => DenoiseMode::Fast3x3,
                _ => DenoiseMode::Atrous5x5,
            };
        }

        let (output, subject_oids) = if let Some(st) = studio {
            cfg.engine = RenderEngineKind::Path;
            cfg.spp = st.get("spp").and_then(JVal::as_usize).unwrap_or(128) as u32;
            cfg.bloom_strength = st.get("bloom").and_then(JVal::as_f32).unwrap_or(0.0);
            cfg.transparent_bg = false;

            let stage_size = st.get("size").and_then(JVal::as_f32).unwrap_or(6.0);
            let ground = st.get("ground").and_then(JVal::as_vec3).unwrap_or([0.05, 0.065, 0.081]);
            let rough = st.get("roughness").and_then(JVal::as_f32).unwrap_or(0.8);
            let rot = st.get("rotation").and_then(JVal::as_f32).unwrap_or(0.0);
            let skey = StudioKey {
                size_bits: stage_size.to_bits(),
                ground_bits: [ground[0].to_bits(), ground[1].to_bits(), ground[2].to_bits()],
                rough_bits: rough.to_bits(),
                rot_bits: rot.to_bits(),
            };

            let env_name = "arch_overcast";
            let mut env_settings = EnvConfig::default();
            env_settings.preset = EnvPreset::ArchOvercast;
            env_settings.exposure_ev = ev;
            env_settings.bg_exposure_ev = -4.0;
            let (_env_key, _baked_env) = self.get_or_build_env(&env_settings, env_name);

            let m = self.model.as_mut().ok_or("render: no model loaded")?;
            let rebuild_studio = m.studio_scene.is_none() || m.studio_key.as_ref() != Some(&skey);
            if rebuild_studio {
                let mut sc = m.scene.clone();
                let mut pbr = OpenPbrParams::default();
                pbr.base_color = ground;
                pbr.specular_roughness = rough;
                pbr.specular_weight = 0.25;
                let mat_id = sc.add_material(Material::from_pbr("studio_cyc", pbr));
                let mid = sc.add_mesh(make_studio_cyclorama("stage", stage_size));
                let mut obj = SceneObject::new(0, "stage", mid);
                obj.material_override = Some(mat_id);
                obj.is_hero = false;
                obj.set_transform(Mat4::from_euler_deg(0.0, 0.0, rot));
                sc.add_object(obj);
                m.studio_scene = Some(sc);
                m.studio_key = Some(skey);
                m.studio_pose = m.current_pose.clone();
                #[cfg(feature = "gpu")]
                {
                    m.gpu_studio = None;
                    m.gpu_studio_env = None;
                }
            }

            let sc = m.studio_scene.as_mut().unwrap();
            let pose_changed = m.studio_pose != pose_key;
            if pose_changed {
                let pose_ref = pose.as_ref().map(|(c, s)| (c.as_str(), *s));
                m.rig.apply_pose(sc, pose_ref)?;
                m.studio_pose = pose_key.clone();
            }

            // Compute posed subject bounds and aim all studio area lights identically to DSL `aim(subject, ...)`.
            let mut target_b = Aabb::EMPTY;
            for &oi in &m.subject_objs {
                target_b.grow_aabb(sc.object_bounds(oi));
            }
            let center = if target_b.is_valid() { target_b.center() } else { Vec3::ZERO };
            sc.lights.clear();
            if let Some(lights_arr) = st.get("lights").and_then(JVal::as_arr) {
                for (li, lj) in lights_arr.iter().enumerate() {
                    let sz = lj.get("size").and_then(JVal::as_arr).map(|a| {
                        [
                            a.first().and_then(JVal::as_f32).unwrap_or(1.0),
                            a.get(1).and_then(JVal::as_f32).unwrap_or(1.0),
                        ]
                    }).unwrap_or([1.0, 1.0]);
                    let power = lj.get("power").and_then(JVal::as_f32).unwrap_or(50.0);
                    let temp = lj.get("temp").and_then(JVal::as_f32).unwrap_or(5600.0);
                    let pos_init = lj.get("pos").and_then(JVal::as_vec3).map(Vec3::from_array).unwrap_or(Vec3::new(0.0, 0.0, 1.0));
                    let az = lj.get("az").and_then(JVal::as_f32).unwrap_or(38.0) * (PI / 180.0);
                    let el = lj.get("el").and_then(JVal::as_f32).unwrap_or(42.0) * (PI / 180.0);
                    let dist = lj.get("dist").and_then(JVal::as_f32).unwrap_or((target_b.extent().len() * 2.2).max(4.0));
                    let mut light = Light::area_rect(
                        format!("light{li}"),
                        pos_init,
                        Vec3::new(0.0, 0.0, 0.5),
                        sz[0],
                        sz[1],
                        kelvin_to_rgb(temp),
                        power,
                    );
                    let offset = Vec3::new(az.sin() * el.cos(), -az.cos() * el.cos(), el.sin()) * dist;
                    light.pos = center + offset;
                    light.dir = (center - light.pos).normalize();
                    sc.lights.push(light);
                }
            }

            sc.env = env_settings;
            sc.camera.pos = Vec3::from_array(eye);
            sc.camera.target = Vec3::from_array(target);
            sc.camera.up = Vec3::Z;
            sc.camera.fov_y_deg = fov;

            let out_img: RenderOutput = match &self.renderer {
                FrameRenderer::Cpu => render_scene(sc, &cfg),
                #[cfg(feature = "gpu")]
                FrameRenderer::Gpu { context, preference } => {
                    if m.gpu_studio.is_none() {
                        match jolteon_gpu::GpuUploadedScene::upload_scene_dynamic(
                            context,
                            sc,
                            &_baked_env,
                            cfg.include_collision_hulls,
                            cfg.lod_level,
                        ) {
                            Ok(u) => {
                                m.gpu_studio = Some(u);
                                m.gpu_studio_env = Some(_env_key.clone());
                            }
                            Err(e) if *preference == BackendPref::Auto => {
                                eprintln!("WARN [batch-worker]: GPU studio upload failed ({e}); using CPU");
                                return finish_output(render_scene(sc, &cfg), &m.subject_oids, out_path, mask_out, t0);
                            }
                            Err(e) => return Err(e),
                        }
                    } else {
                        let gpu = m.gpu_studio.as_mut().unwrap();
                        if pose_changed {
                            #[cfg(target_os = "macos")]
                            gpu.update_transforms(context, sc)?;
                        }
                        if m.gpu_studio_env.as_ref() != Some(&_env_key) {
                            gpu.update_env(context, sc, &_baked_env)?;
                            m.gpu_studio_env = Some(_env_key.clone());
                        }
                        gpu.update_lights(context, sc)?;
                    }
                    jolteon_gpu::render_uploaded_scene_gpu(
                        context,
                        m.gpu_studio.as_ref().unwrap(),
                        sc,
                        &cfg,
                    )?
                }
            };
            (out_img, m.subject_oids.clone())
        } else {
            cfg.engine = match req.get("engine").and_then(JVal::as_str).unwrap_or("fast") {
                "pt" | "path" => RenderEngineKind::Path,
                "realtime" | "rt" => RenderEngineKind::Realtime,
                _ => RenderEngineKind::Fast,
            };
            cfg.ssilvb_enabled = req.get("ssilvb").and_then(JVal::as_bool).unwrap_or(orbit_mode && cfg.engine == RenderEngineKind::Fast);
            cfg.ssr_enabled = req.get("ssr").and_then(JVal::as_bool).unwrap_or(false);
            cfg.transparent_bg = req.get("transparent").and_then(JVal::as_bool).unwrap_or(!orbit_mode);
            cfg.bloom_strength = req.get("bloom").and_then(JVal::as_f32).unwrap_or(0.0);
            if let Some(spp) = req.get("spp").and_then(JVal::as_usize) {
                cfg.spp = spp as u32;
            }
            let auto_lights = req.get("auto_lights").and_then(JVal::as_bool).unwrap_or(orbit_mode);

            let env_name = req
                .get("env")
                .and_then(JVal::as_str)
                .unwrap_or(if orbit_mode { "studio_soft" } else { "studio_3point" });
            let bg_ev = req
                .get("bg_ev")
                .and_then(JVal::as_f32)
                .unwrap_or(if orbit_mode { 0.0 } else { -3.0 });
            let mut env_settings = EnvConfig::default();
            env_settings.preset = match env_name.to_ascii_lowercase().as_str() {
                "studio_soft" => EnvPreset::StudioSoft,
                "product_dark_rim" => EnvPreset::ProductDarkRim,
                "arch_overcast" => EnvPreset::ArchOvercast,
                "clear_day_sky" => EnvPreset::ClearDaySky,
                "golden_hour_sky" => EnvPreset::GoldenHourSky,
                _ => EnvPreset::Studio3Point,
            };
            env_settings.exposure_ev = ev;
            env_settings.bg_exposure_ev = bg_ev;
            let (_env_key, _baked_env) = self.get_or_build_env(&env_settings, env_name);

            let m = self.model.as_mut().ok_or("render: no model loaded")?;
            let pose_changed = m.current_pose != pose_key;
            if pose_changed {
                let pose_ref = pose.as_ref().map(|(c, s)| (c.as_str(), *s));
                m.rig.apply_pose(&mut m.scene, pose_ref)?;
                m.current_pose = pose_key;
            }
            m.scene.env = env_settings;
            let b = m.scene.hero_bounds(cfg.include_collision_hulls, cfg.lod_level);
            if auto_lights && b.is_valid() {
                let c = b.center();
                let dist = (b.extent().len() * 2.6).max(3.5);
                let key_pos = c + Vec3::new(0.62, -0.52, 0.58).normalize() * dist;
                let rim_pos = c + Vec3::new(-0.55, 0.72, 0.42).normalize() * dist;
                m.scene.lights.clear();
                m.scene.lights.push(Light::area_rect(
                    "key_area", key_pos, c, dist * 0.45, dist * 0.32, kelvin_to_rgb(5600.0), dist * dist * 16.0,
                ));
                m.scene.lights.push(Light::area_rect(
                    "rim_area", rim_pos, c, dist * 0.30, dist * 0.55, kelvin_to_rgb(7400.0), dist * dist * 10.0,
                ));
            } else if !auto_lights {
                m.scene.lights.clear();
            }

            if orbit_mode {
                let aspect = width as f32 / height.max(1) as f32;
                let az = az_opt.unwrap_or(32.0);
                let el = el_opt.unwrap_or(20.0);
                m.scene.camera.fov_y_deg = fov;
                m.scene.camera.frame_aabb(b, fill, az, el, aspect);
            } else {
                m.scene.camera.pos = Vec3::from_array(eye);
                m.scene.camera.target = Vec3::from_array(target);
                m.scene.camera.up = Vec3::Z;
                m.scene.camera.fov_y_deg = fov;
            }

            // Ensure resident GPU scene is uploaded and synced for both single views and contact sheets.
            #[cfg(feature = "gpu")]
            if let FrameRenderer::Gpu { context, preference } = &self.renderer {
                if m.gpu_fast.is_none() {
                    match jolteon_gpu::GpuUploadedScene::upload_scene_dynamic(
                        context,
                        &m.scene,
                        &_baked_env,
                        cfg.include_collision_hulls,
                        cfg.lod_level,
                    ) {
                        Ok(u) => {
                            m.gpu_fast = Some(u);
                            m.gpu_fast_env = Some(_env_key.clone());
                        }
                        Err(e) if *preference == BackendPref::Auto => {
                            eprintln!("WARN [batch-worker]: GPU upload failed ({e}); using CPU");
                        }
                        Err(e) => return Err(e),
                    }
                } else {
                    let gpu = m.gpu_fast.as_mut().unwrap();
                    if pose_changed {
                        #[cfg(target_os = "macos")]
                        gpu.update_transforms(context, &m.scene)?;
                    }
                    if m.gpu_fast_env.as_ref() != Some(&_env_key) {
                        gpu.update_env(context, &m.scene, &_baked_env)?;
                        m.gpu_fast_env = Some(_env_key.clone());
                    }
                    gpu.update_lights(context, &m.scene)?;
                }
            }

            let out_img: RenderOutput = match &self.renderer {
                FrameRenderer::Cpu => render_scene(&m.scene, &cfg),
                #[cfg(feature = "gpu")]
                FrameRenderer::Gpu { context, .. } => {
                    if let Some(gpu) = m.gpu_fast.as_ref() {
                        jolteon_gpu::render_uploaded_scene_gpu(context, gpu, &m.scene, &cfg)?
                    } else {
                        render_scene(&m.scene, &cfg)
                    }
                }
            };

            if let Some(kind) = sheet {
                let png = match &self.renderer {
                    #[cfg(feature = "gpu")]
                    FrameRenderer::Gpu { context, .. } if m.gpu_fast.is_some() => {
                        let gpu = m.gpu_fast.as_ref().unwrap();
                        jolteon_cpu::render_contact_sheet_with(&m.scene, &cfg, kind, |view, tile| {
                            jolteon_gpu::render_uploaded_scene_gpu(context, gpu, view, tile)
                                .map(|img| img.rgba8)
                        })?
                    }
                    _ => jolteon_cpu::render_contact_sheet(&m.scene, &cfg, kind)?,
                };
                fs::write(out_path, &png).map_err(|e| format!("write '{out_path}': {e}"))?;
                let strict_pass = out_img.audit.strict_pass;
                let render_ms = t0.elapsed().as_secs_f64() * 1000.0;
                return Ok(format!(
                    "{{\"ok\":true,\"strict_pass\":{strict_pass},\"render_ms\":{render_ms:.3},\"summary\":\"{}\"}}",
                    json_escape(&out_img.summary)
                ));
            }

            (out_img, m.subject_oids.clone())
        };

        finish_output(output, &subject_oids, out_path, mask_out, t0)
    }
}

fn finish_output(
    output: RenderOutput,
    subject_oids: &HashSet<u32>,
    out_path: &str,
    mask_out: Option<&str>,
    t0: Instant,
) -> Result<String, String> {
        let w = output.buffers.width;
        let h = output.buffers.height;
        let png = encode_png_rgba(w, h, &output.rgba8);
        fs::write(out_path, &png).map_err(|e| format!("write '{out_path}': {e}"))?;
        if let Some(mp) = mask_out {
            let mut mask = vec![0u8; (w * h) as usize];
            for (dst, &oid) in mask.iter_mut().zip(output.buffers.obj_id.iter()) {
                if oid != 0 && subject_oids.contains(&oid) {
                    *dst = 255;
                }
            }
            let mask_png = encode_png_gray8(w, h, &mask);
            fs::write(mp, &mask_png).map_err(|e| format!("write mask '{mp}': {e}"))?;
        }
        let strict_pass = output.audit.strict_pass;
        let render_ms = t0.elapsed().as_secs_f64() * 1000.0;
        Ok(format!(
            "{{\"ok\":true,\"strict_pass\":{strict_pass},\"render_ms\":{render_ms:.3},\"summary\":\"{}\"}}",
            json_escape(&output.summary)
        ))
}

fn json_escape(s: &str) -> String {
    let mut out = String::with_capacity(s.len());
    for ch in s.chars() {
        match ch {
            '"' => out.push_str("\\\""),
            '\\' => out.push_str("\\\\"),
            '\n' => out.push_str("\\n"),
            '\r' => out.push_str("\\r"),
            '\t' => out.push_str("\\t"),
            c if (c as u32) < 0x20 => out.push(' '),
            c => out.push(c),
        }
    }
    out
}
