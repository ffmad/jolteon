//! `jolteon-dsl` — Declarative `Jolteon-Pipe` scene/lighting/render DSL, GBNF grammar, and
//! transactional `Session` with O(1) CoW checkpoints & auto-rollback on `--strict` failure.

use jolteon_ir::shader;

use jolteon_bvh::SceneBvh;
use jolteon_cpu::encode::{encode_openexr, encode_openexr_relight, encode_png_rgba};
use jolteon_cpu::fixtures::{
    make_box, make_cylinder, make_plane, make_sphere, make_studio_cyclorama, make_torus,
};
use jolteon_cpu::loaders::{decode_image_texture, load_scene_bytes};
#[cfg(not(target_arch = "wasm32"))]
use jolteon_cpu::loaders::load_scene_path;
use jolteon_cpu::oracle::probe_pixel;
use jolteon_cpu::realtime::TemporalHistory;
use jolteon_cpu::{render_contact_sheet, RenderOutput};
use jolteon_ir::{
    bake_facial_skin_maps, build_anatomical_eye_meshes_ex, build_eye_adnexa_meshes,
    generate_iris_maps, generate_sclera_texture, generate_skin_pore_maps, hair_melanin_sigma_a,
    hair_sigma_a_to_preview_albedo, kelvin_to_rgb, DecalAnchor, DecalLayer, DecalPreset,
    DenoiseMode, DisplaceSpec, EnvPreset, GrainKind, HairGroom, HairGroomConfig, Light, LightKind,
    Mat4, Material, OpenPbrParams, RenderConfig, RenderEngineKind, Scene, SceneObject,
    SurfaceDetail, TextureMapping, ToneMapper, UvTransform, Vec3, WearSubstrate,
    LOBE_CAUSTIC_CASTER, LOBE_DOUBLE_SIDED, LOBE_HAIR, PI,
};
use std::collections::BTreeMap;

/// Compact ~340-token language specification (`jolteon spec`).
pub fn spec_text() -> &'static str {
    r#"Jolteon-Pipe v0.1 (Z-up meters; solo or paired with forma/hullyeah .glb/.usda/.obj/.stl/.blend)
Sources:
  import("path.glb|obj|stl|usda|blend", as="hero")
  box(sx, sy, sz, z0=) | sphere(r, z0=) | cyl(r, h, z0=) | torus(R, r, z0=) | plane(size)
  hair_groom(center=(0,0,0), radii=(0.088,0.102,0.115), strands=10000, segs=10, clumps=72, length=0.22, root_r=0.00075, tip_r=0.00018, wave=0.0085, freq=2.2, clump=0.62, frizz=0.0022, gravity=0.85, part_x=0.02, sides=3, seed=1, save="out.hair")
  hair_swatch(pos=(0,0,0), size=(0.14,0.03,0.28), strands=2400, segs=10, radius=0.0006, wave=0.006, sides=3, seed=1)
  human_eye(radius=0.012, replace=eyeball_left, aim=(0,-1,1.56), gaze=(0,0), pupil=0.32, iris_color=(0.14,0.34,0.42), iris_inner=(0.62,0.38,0.12), veins=0.35, caustics=true, pos=(0,0,0))
  eyebrows(left=eyeball_left, right=eyeball_right, radius=0.012, strands=550, snap=head, seed=1)
  eyelashes(left=eyeball_left, right=eyeball_right, radius=0.012, strands=180, snap=head, seed=2)
  portrait_lights(head, hair=hair, eye_l=eye_l, eye_r=eye_r, key_power=16, fill_power=5.5, rim_power=80, catch_power=4.0, env_ev=-4.2)
  studio_cyclorama(size=20, color=(0.14,0.15,0.17), rough=0.85) | flag_card("neg", size=(0.4,0.4)) | aim(hero, az=-90, el=20, dist=0.18)
Object Pipe (|):
  mat("preset_or_name", from="existing_material", base=(r,g,b), metallic=, rough=, aniso=, ior=, trans=, caustics=, melanin=, redness=, tilt=, azimuth_rough=, hair_var=, dispersion=, sss=, sss_radius=(r,g,b), sss_radius_mm=(r,g,b), sss_aniso=, bevel_mm=, finish="cast_stipple"|"bead_blast"|"foil_crinkle", bump_mm=, grain_mm=, smudge=, edge_wear=, wear_mm=, wear_bias=(x,y,z), substrate="auto"|"metal"|"polymer", cavity=, joint_grime=, joint_mm=, dust=, dust_color=, scratches=, scratch_mm=, collimated=(ax,ay,az), eyebox_deg=, speckle=, speckle_mm=, normal_map=, disp_map=, disp_mm=, disp_midlevel=0.5, disp_smooth=true, disp_vector=false, triplanar_mm=, shader="..." or shader_file="path.surface", coat=, coat_rough=, fuzz=, irid=, emission=)
  displace(mm=0.03, finish="cast_stipple", grain_mm=0.32, map="height.png|.exr", edge_mm=0.6, max_tris=180000, midlevel=0.5, smooth=true, vector=false)
  skin_detail(left_eye=eyeball_left, right_eye=eyeball_right, base=(0.75,0.49,0.38), lip=(0.60,0.28,0.28), normal_scale=0.65, displace_mm=0.0, pore_tile=14.0, res=1024, seed=1)
  hide()
  decal("anchor_name", map="art.png", preset="foil_sticker"|"silkscreen", peel=0.35, scuff=0.45, crinkle=0.45, thickness_mm=0.08, rough=0.32, opacity=1.0)
  Surface shaders: assignments to base, rough, metallic, coat, ior, dispersion, trans_color, emission; inputs pos, normal, uv. Example: grain=noise(pos*6); rough=0.1+0.5*grain
  place(x=, y=, z=) | ground(z=0) | move(x,y,z) | rot(rx,ry,rz) | scale(s)
  shadow_catcher(true|false) | hero(true|false) | camera_visible(true|false)
Lighting & Environment:
  env("studio_soft"|"studio_3point"|"product_dark_rim"|"arch_overcast"|"clear_day_sky"|"golden_hour_sky"|"sky"|"path.exr|.hdr|.png|.jpg", ev=0, rot=0, bg_blur=0, bg_ev=0, sun_el=42, sun_az=35)
  fog(density=0.02, color=(0.85,0.88,0.92), aniso=0.65, height=0, base=0, dist=60, emission=(0,0,0))
  fire_sim(pos=(0,0,0), size=(1.28,1.28,1.92), res=48, steps=44, dt=0.024, density_scale=3.2, emission=0.9, albedo=(0.46,0.46,0.48), aniso=0.34, vorticity=4.5, seed=1, save="out.jvol")
  smoke_sim(pos=(0,0,0), size=(1.28,1.28,1.92), res=48, steps=44, dt=0.024, density_scale=2.8, albedo=(0.82,0.84,0.87), aniso=0.42, vorticity=4.5, seed=1, save="out.jvol")
  voxel_volume("path.jvol", density_scale=, emission=, albedo=, aniso=, temp_scale=) | fire_plume(...) | smoke_plume(...)
  area_light("key", size=(2.5,1.5), ev=4.2 | power=W | lumens=lm | cd=cd, feather=0.6, spread=75, temp=5600, color=(r,g,b), pos=(x,y,z), group="key") | aim(target, az=38, el=42, dist=5) | link(obj) | exclude(obj) | shadow_link(obj) | shadow_exclude(obj)
  sun_light("sun", az=35, el=42, power=5.0 | lux=lx, temp=5800, angle=0.53, group="sun")
  point_light("fill", pos=(x,y,z), power=100 | lumens=lm | cd=cd, temp=6500, radius=0.1, group="fill")
  clear_lights()
  Units: 683 lm per render watt of luminance; cd is peak (on-axis) intensity; one intensity unit per light.
Meter:
  incident("name", pos=(x,y,z) | obj, normal=(nx,ny,nz) | facing="light"|"camera"|(x,y,z), bounce=false|true|rays, strata=64)
  -> lux per light + env (+ bounce), EV100 (ISO 2720 flat, C=250), ev_hint (render ev putting 18% grey at 0.18)
Camera & Render:
  focus(parts="a,b", tags="top,side", lineage=(3,7), context_spp=4, dilate=1) | focus(off)  # pt only: full spp where paths touch the focus (Sculta --provenance .glb)
  camera(fov=45, lens=, fstop=0, focus=, shift=(sx,sy), pos=(x,y,z), target=(x,y,z)) | frame(hero, fill=0.72, az=32, el=22) | focus_on(part)
  render(engine="realtime"|"fast"|"pt", res=(512,512), spp=16, taa=1, csm=3, fxaa=true, rt_scale=1.0, sharpen=0.35, tone="agx"|"agx_punchy"|"pbr_neutral"|"aces"|"standard", denoise="atrous"|"fast"|"oidn"|"off", ev=0, auto_ev=false, bloom=0.03, lens_dirt=0, dispersion=0, ssr=true, ssilvb=true, transparent=false, dark_field=false, crop=false, include_hulls=false, lod=0, seed=42, adaptive=0.02, light_groups=false, denoise_light_groups=false, strict=true)"#
}

/// GBNF grammar for constrained decoding (`jolteon spec --gbnf`).
pub fn gbnf_grammar() -> &'static str {
    r#"root ::= (stmt "\n")*
stmt ::= (ident ws "=" ws)? expr (ws "|" ws call)*
expr ::= call (ws "+" ws call)*
call ::= ident "(" ws arglist? ws ")"
arglist ::= arg (ws "," ws arg)*
arg ::= (ident ws "=" ws)? value
value ::= string | tuple | number | bool | ident
tuple ::= "(" ws number (ws "," ws number)* ws ")"
bool ::= "true" | "false"
string ::= "\"" [^"\n]* "\""
number ::= "-"? [0-9]+ ("." [0-9]+)?
ident ::= [a-zA-Z_][a-zA-Z0-9_]*
ws ::= [ \t]*"#
}

#[derive(Clone, Debug)]
struct SessionSnapshot {
    scene: Scene,
    config: RenderConfig,
    vars: BTreeMap<String, Vec<usize>>,
    next_link_bit: u8,
    obj_link_bit: BTreeMap<usize, u8>,
    next_shadow_bit: u8,
    obj_shadow_bit: BTreeMap<usize, u8>,
}

#[derive(Clone, Debug)]
pub struct EvalResult {
    pub ok: bool,
    pub summary: String,
    pub rendered: bool,
}

#[derive(Clone, Debug)]
pub struct Session {
    pub scene: Scene,
    pub config: RenderConfig,
    pub vars: BTreeMap<String, Vec<usize>>,
    next_link_bit: u8,
    obj_link_bit: BTreeMap<usize, u8>,
    next_shadow_bit: u8,
    obj_shadow_bit: BTreeMap<usize, u8>,
    pub last_render: Option<RenderOutput>,
    pub last_probe_summary: Option<String>,
    pub temporal: TemporalHistory,
    cached_bvh: Option<(u64, std::sync::Arc<SceneBvh>)>,
    cached_env: Option<(u64, std::sync::Arc<jolteon_cpu::env::BakedEnv>)>,
    history: Vec<SessionSnapshot>,
    checkpoints: BTreeMap<String, SessionSnapshot>,
    #[cfg(not(target_arch = "wasm32"))]
    pub base_dir: Option<std::path::PathBuf>,
    /// `incident()` readings taken by the script being evaluated, appended to its summary.
    meter_notes: Vec<String>,
    /// Explicit parameter-clamping or evaluation warnings emitted during the latest eval.
    pub warnings: Vec<String>,
}

fn scene_geom_fingerprint(scene: &Scene, cfg: &RenderConfig) -> u64 {
    let mut h = 0xcbf2_9ce4_8422_2325u64;
    let mix = |h: &mut u64, v: u64| {
        *h ^= v;
        *h = h.wrapping_mul(0x1000_0000_01b3);
    };
    mix(&mut h, cfg.include_collision_hulls as u64);
    mix(&mut h, cfg.lod_level as u64);
    mix(&mut h, scene.meshes.len() as u64);
    mix(&mut h, scene.objects.len() as u64);
    for m in &scene.meshes {
        mix(&mut h, std::sync::Arc::as_ptr(m) as usize as u64);
        mix(&mut h, m.indices.len() as u64);
    }
    for o in &scene.objects {
        mix(&mut h, o.mesh_idx as u64);
        mix(&mut h, o.visible as u64);
        mix(&mut h, o.is_collision_hull as u64);
        mix(&mut h, o.is_shadow_catcher as u64);
        mix(&mut h, o.lod_level as u64);
        mix(&mut h, o.material_override.unwrap_or(u32::MAX) as u64);
        for &f in &o.transform.cols[0] { mix(&mut h, f.to_bits() as u64); }
        for &f in &o.transform.cols[1] { mix(&mut h, f.to_bits() as u64); }
        for &f in &o.transform.cols[2] { mix(&mut h, f.to_bits() as u64); }
        for &f in &o.transform.cols[3] { mix(&mut h, f.to_bits() as u64); }
    }
    h
}

fn scene_env_fingerprint(scene: &Scene) -> u64 {
    let mut h = 0xcbf2_9ce4_8422_2325u64;
    let mix = |h: &mut u64, v: u64| {
        *h ^= v;
        *h = h.wrapping_mul(0x1000_0000_01b3);
    };
    mix(&mut h, scene.env.exposure_ev.to_bits() as u64);
    mix(&mut h, scene.env.rotation_deg.to_bits() as u64);
    mix(&mut h, scene.env.bg_blur.to_bits() as u64);
    mix(&mut h, scene.env.bg_exposure_ev.to_bits() as u64);
    mix(&mut h, scene.volume.density.to_bits() as u64);
    mix(&mut h, scene.volume.color.x.to_bits() as u64);
    mix(&mut h, scene.volume.color.y.to_bits() as u64);
    mix(&mut h, scene.volume.color.z.to_bits() as u64);
    mix(&mut h, scene.volume.anisotropy.to_bits() as u64);
    mix(&mut h, scene.volume.height_falloff.to_bits() as u64);
    mix(&mut h, scene.volume.height_base.to_bits() as u64);
    mix(&mut h, scene.volume.max_distance.to_bits() as u64);
    mix(&mut h, scene.volume.emission.x.to_bits() as u64);
    mix(&mut h, scene.volume.emission.y.to_bits() as u64);
    mix(&mut h, scene.volume.emission.z.to_bits() as u64);
    if let Some(ref vv) = scene.voxel_volume {
        mix(&mut h, 0x564F_5845_4C31u64);
        mix(&mut h, std::sync::Arc::as_ptr(vv) as usize as u64);
        mix(&mut h, vv.density_scale.to_bits() as u64);
        mix(&mut h, vv.emission_scale.to_bits() as u64);
        mix(&mut h, vv.global_majorant.to_bits() as u64);
    }
    match &scene.env.preset {
        EnvPreset::StudioSoft => mix(&mut h, 1),
        EnvPreset::Studio3Point => mix(&mut h, 2),
        EnvPreset::ProductDarkRim => mix(&mut h, 3),
        EnvPreset::ArchOvercast => mix(&mut h, 4),
        EnvPreset::ClearDaySky => mix(&mut h, 5),
        EnvPreset::GoldenHourSky => mix(&mut h, 6),
        EnvPreset::Solid(c) => {
            mix(&mut h, 7);
            mix(&mut h, c.x.to_bits() as u64);
            mix(&mut h, c.y.to_bits() as u64);
            mix(&mut h, c.z.to_bits() as u64);
        }
        EnvPreset::PhysicalSky { sun_elevation_deg, sun_azimuth_deg, air_density, dust_density, ozone_density, altitude_m } => {
            mix(&mut h, 8);
            for f in [*sun_elevation_deg, *sun_azimuth_deg, *air_density, *dust_density, *ozone_density, *altitude_m] {
                mix(&mut h, f.to_bits() as u64);
            }
        }
        EnvPreset::Hdri(t) => {
            mix(&mut h, 9);
            mix(&mut h, std::sync::Arc::as_ptr(&t.rgba8) as usize as u64);
            mix(&mut h, std::sync::Arc::as_ptr(&t.rgba32f) as usize as u64);
        }
    }
    h
}

impl Default for Session {
    fn default() -> Self { Self::new() }
}

impl Session {
    pub fn new() -> Self {
        Self {
            scene: Scene::default(),
            config: RenderConfig::default(),
            vars: BTreeMap::new(),
            next_link_bit: 1,
            obj_link_bit: BTreeMap::new(),
            next_shadow_bit: 1,
            obj_shadow_bit: BTreeMap::new(),
            last_render: None,
            last_probe_summary: None,
            meter_notes: Vec::new(),
            warnings: Vec::new(),
            temporal: TemporalHistory::new(),
            cached_bvh: None,
            cached_env: None,
            history: Vec::new(),
            checkpoints: BTreeMap::new(),
            #[cfg(not(target_arch = "wasm32"))]
            base_dir: None,
        }
    }

    /// Return a cached `SceneBvh`, rebuilding only when geometry/transforms/LOD change.
    pub fn get_or_build_bvh(&mut self) -> std::sync::Arc<SceneBvh> {
        let key = scene_geom_fingerprint(&self.scene, &self.config);
        if let Some((k, ref b)) = self.cached_bvh {
            if k == key {
                return std::sync::Arc::clone(b);
            }
        }
        let b = std::sync::Arc::new(SceneBvh::build(
            &self.scene,
            self.config.include_collision_hulls,
            self.config.lod_level,
        ));
        self.cached_bvh = Some((key, std::sync::Arc::clone(&b)));
        b
    }

    /// Return a cached `BakedEnv`, rebuilding only when environment settings change.
    pub fn get_or_build_env(&mut self) -> std::sync::Arc<jolteon_cpu::env::BakedEnv> {
        let key = scene_env_fingerprint(&self.scene);
        if let Some((k, ref e)) = self.cached_env {
            if k == key {
                return std::sync::Arc::clone(e);
            }
        }
        let e = std::sync::Arc::new(jolteon_cpu::env::BakedEnv::build(&self.scene.env));
        self.cached_env = Some((key, std::sync::Arc::clone(&e)));
        e
    }

    /// Append this eval's `incident()` readings and warnings to its summary.
    fn with_meters(&mut self, summary: String) -> String {
        if self.meter_notes.is_empty() && self.warnings.is_empty() {
            return summary;
        }
        let mut s = summary.trim_end().to_string();
        for warn in &self.warnings {
            s.push('\n');
            s.push_str("WARN: ");
            s.push_str(warn);
        }
        for note in self.meter_notes.drain(..) {
            s.push('\n');
            s.push_str(&note);
        }
        s.push('\n');
        s
    }

    /// Take an incident meter reading at `pos` facing `normal` with the current scene.
    pub fn incident(&mut self, pos: Vec3, normal: Vec3, opts: jolteon_cpu::photometry::MeterOptions) -> jolteon_cpu::photometry::IncidentReading {
        let bvh = self.get_or_build_bvh();
        let env = self.get_or_build_env();
        jolteon_cpu::photometry::incident(&self.scene, &bvh, &env, &self.config, pos, normal, opts)
    }

    fn snapshot(&self) -> SessionSnapshot {
        SessionSnapshot {
            scene: self.scene.clone(),
            config: self.config,
            vars: self.vars.clone(),
            next_link_bit: self.next_link_bit,
            obj_link_bit: self.obj_link_bit.clone(),
            next_shadow_bit: self.next_shadow_bit,
            obj_shadow_bit: self.obj_shadow_bit.clone(),
        }
    }

    fn restore(&mut self, snap: SessionSnapshot) {
        self.scene = snap.scene;
        self.config = snap.config;
        self.vars = snap.vars;
        self.next_link_bit = snap.next_link_bit;
        self.obj_link_bit = snap.obj_link_bit;
        self.next_shadow_bit = snap.next_shadow_bit;
        self.obj_shadow_bit = snap.obj_shadow_bit;
    }

    /// Tonemap each additive Light Group AOV using the session's active exposure/tonemapper.
    pub fn export_light_group_pngs(&self) -> Vec<(String, Vec<u8>)> {
        let Some(ref r) = self.last_render else {
            return Vec::new();
        };
        let b = &r.buffers;
        if b.light_groups.is_empty() {
            return Vec::new();
        }
        let mut out = Vec::with_capacity(b.light_groups.len());
        for (gi, gname) in b.light_group_names.iter().enumerate() {
            if let Some(gbuf) = b.light_groups.get(gi) {
                let mut tmp = jolteon_cpu::postfx::RenderBuffers::new(b.width, b.height, 0);
                tmp.beauty = gbuf.clone();
                tmp.alpha = b.alpha.clone();
                let rgba = jolteon_cpu::postfx::resolve_to_rgba8(
                    &tmp,
                    self.config.tonemap,
                    self.config.exposure_ev,
                    false,
                    self.config.transparent_bg,
                );
                out.push((gname.clone(), encode_png_rgba(b.width, b.height, &rgba)));
            }
        }
        out
    }

    pub fn checkpoint(&mut self, tag: &str) {
        self.checkpoints.insert(tag.to_string(), self.snapshot());
    }

    pub fn rollback(&mut self, tag: &str) -> Result<(), String> {
        let Some(snap) = self.checkpoints.get(tag).cloned() else {
            return Err(format!("unknown checkpoint '{tag}'"));
        };
        self.restore(snap);
        self.last_render = None;
        self.last_probe_summary = None;
        self.temporal.reset();
        Ok(())
    }

    pub fn undo(&mut self) -> Result<(), String> {
        let Some(snap) = self.history.pop() else { return Err("nothing to undo".into()); };
        self.restore(snap);
        self.last_render = None;
        self.last_probe_summary = None;
        self.temporal.reset();
        Ok(())
    }

    pub fn reset(&mut self) {
        self.scene = Scene::default();
        self.config = RenderConfig::default();
        self.vars.clear();
        self.last_render = None;
        self.last_probe_summary = None;
        self.cached_bvh = None;
        self.cached_env = None;
        self.temporal.reset();
        self.history.clear();
        self.checkpoints.clear();
    }

    /// Load raw bytes (`.glb`, `.gltf`, `.obj`, `.stl`, `.usda`, `.blend`) directly into the session (works in WASM too!).
    pub fn load_bytes(&mut self, alias: &str, ext: &str, bytes: &[u8]) -> Result<String, String> {
        let previous = self.snapshot();
        let objs = load_scene_bytes(&mut self.scene, bytes, ext, alias)?;
        self.history.push(previous);
        self.vars.insert(alias.to_string(), objs.clone());
        let b = self.scene.hero_bounds(self.config.include_collision_hulls, self.config.lod_level);
        if b.is_valid() && !self.scene.camera_from_asset {
            let aspect = self.config.width as f32 / self.config.height.max(1) as f32;
            self.scene.camera.frame_aabb(b, 0.72, 32.0, 22.0, aspect);
        }
        let vis_cnt = objs.iter().filter(|&&i| !self.scene.objects[i].is_collision_hull && self.scene.objects[i].lod_level == 0).count();
        let hull_cnt = objs.iter().filter(|&&i| self.scene.objects[i].is_collision_hull).count();
        Ok(format!("loaded '{alias}' (.{ext}): {vis_cnt} visual objs, {hull_cnt} collision hulls (auto-hidden)"))
    }

    /// Load a scene from a filesystem path (supports external `.gltf` `.bin`/`.jpg`/`.png` resources!).
    #[cfg(not(target_arch = "wasm32"))]
    pub fn load_path(&mut self, alias: &str, path: &std::path::Path) -> Result<String, String> {
        let previous = self.snapshot();
        let objs = load_scene_path(&mut self.scene, path, alias)?;
        self.history.push(previous);
        self.vars.insert(alias.to_string(), objs.clone());
        let b = self.scene.hero_bounds(self.config.include_collision_hulls, self.config.lod_level);
        if b.is_valid() && !self.scene.camera_from_asset {
            let aspect = self.config.width as f32 / self.config.height.max(1) as f32;
            self.scene.camera.frame_aabb(b, 0.72, 32.0, 22.0, aspect);
        }
        let ext = path.extension().and_then(|s| s.to_str()).unwrap_or("glb");
        let vis_cnt = objs.iter().filter(|&&i| !self.scene.objects[i].is_collision_hull && self.scene.objects[i].lod_level == 0).count();
        let hull_cnt = objs.iter().filter(|&&i| self.scene.objects[i].is_collision_hull).count();
        Ok(format!("loaded '{alias}' (.{ext}): {vis_cnt} visual objs, {hull_cnt} collision hulls (auto-hidden)"))
    }

    /// Evaluate a `Jolteon-Pipe` script; if `strict` is true and render/strict fails, rolls back atomically.
    /// Reuses cached `SceneBvh` and `BakedEnv` across camera/lighting/material edits (0 ms rebuild).
    pub fn eval(&mut self, code: &str, strict: bool) -> EvalResult {
        let prev = self.snapshot();
        self.history.push(prev.clone());
        self.config.strict = strict;
        self.meter_notes.clear();
        self.warnings.clear();

        let statements = merge_multiline_statements(code);
        let mut did_render = false;
        for stmt in &statements {
            if let Err(e) = self.exec_stmt(stmt, &mut did_render, None) {
                if strict {
                    self.restore(prev);
                    self.history.pop();
                }
                return EvalResult { ok: false, summary: format!("ERR [dsl] {e}"), rendered: false };
            }
        }

        let bvh = self.get_or_build_bvh();
        let env = self.get_or_build_env();
        let out = jolteon_cpu::render_scene_with_cache(&self.scene, &bvh, &env, &self.config, &mut self.temporal);
        let ok = out.audit.strict_pass;
        let summary = self.with_meters(out.summary.clone());
        if !ok && strict {
            self.restore(prev);
            self.history.pop();
            return EvalResult { ok: false, summary, rendered: false };
        }
        self.last_render = Some(out);
        self.last_probe_summary = None;
        EvalResult { ok, summary, rendered: true }
    }

    /// Move 37 Lazy Probe-First Evaluation (~1-2 ms, zero dense framebuffer!):
    /// Runs `oracle::probe_audit()` over the cached BVH + IBL to validate all 9 `--strict` invariants
    /// and compute closed-form `hint: ev`/`fill` diagnostics. Rolls back atomically on strict failure,
    /// and leaves pixel materialization lazy until `export_png()` / `export_exr()` is called.
    pub fn eval_probe(&mut self, code: &str, strict: bool) -> EvalResult {
        let prev = self.snapshot();
        self.history.push(prev.clone());
        match self.probe_script(code, strict, None) {
            Ok(out) => out,
            Err(summary) => {
                if strict {
                    self.restore(prev);
                    self.history.pop();
                }
                EvalResult { ok: false, summary, rendered: false }
            }
        }
    }

    /// Evaluate an independent still from a named checkpoint, with one undo step.
    /// The script frames the resting scene before applying its sampled transforms.
    ///
    /// # Errors
    /// An unknown checkpoint, failed import, script error or failed strict audit
    /// preserves the previously active scene and its exportable image.
    #[cfg(not(target_arch = "wasm32"))]
    pub fn eval_probe_from_checkpoint(
        &mut self,
        tag: &str,
        code: &str,
        strict: bool,
        preload: Option<(&str, &std::path::Path)>,
    ) -> Result<EvalResult, String> {
        self.eval_probe_transaction(Some(tag), code, strict, preload)
    }

    /// Apply the optional preload and all script statements as one undoable MCP eval.
    /// A non-strict audit may commit. Import and script errors always roll back.
    #[cfg(not(target_arch = "wasm32"))]
    pub fn eval_probe_transaction(
        &mut self,
        checkpoint: Option<&str>,
        code: &str,
        strict: bool,
        preload: Option<(&str, &std::path::Path)>,
    ) -> Result<EvalResult, String> {
        let previous = self.snapshot();
        let depth = self.history.len();
        if let Some(tag) = checkpoint {
            let rest = self.checkpoints.get(tag).cloned()
                .ok_or_else(|| format!("unknown checkpoint '{tag}'"))?;
            self.restore(rest);
        }
        let result = (|| {
            if let Some((alias, path)) = preload {
                self.load_path(alias, path).map_err(|e| format!("load_path failed: {e}"))?;
            }
            self.probe_script(code, strict, preload.map(|(_, path)| path))
        })();
        self.history.truncate(depth);
        if result.is_ok() {
            self.history.push(previous);
            if checkpoint.is_some() { self.temporal.reset(); }
        } else {
            self.restore(previous);
        }
        result
    }

    fn probe_script(&mut self, code: &str, strict: bool, preload: Option<&std::path::Path>) -> Result<EvalResult, String> {
        self.config.strict = strict;
        self.meter_notes.clear();
        self.warnings.clear();
        let mut did_render = false;
        for stmt in merge_multiline_statements(code) {
            self.exec_stmt(&stmt, &mut did_render, preload).map_err(|e| format!("ERR [dsl] {e}"))?;
        }

        let bvh = self.get_or_build_bvh();
        let env = self.get_or_build_env();
        let audit = jolteon_cpu::oracle::probe_audit(&self.scene, &bvh, &env, &self.config);
        let ok = audit.strict_pass;
        let summary = self.with_meters(audit.format_summary(&self.scene, &self.config));
        if !ok && strict {
            return Err(summary);
        }
        self.last_render = None;
        self.last_probe_summary = Some(summary.clone());
        Ok(EvalResult { ok, summary, rendered: false })
    }

    /// Evaluate a `Jolteon-Pipe` script and write PNG directly to `out_path`.
    /// Automatically uses the constant-memory (`<32 MB`) streaming tiled PNG renderer for >2MP frames (e.g. 4K),
    /// and the full-buffer cached renderer for <=2MP frames.
    #[cfg(not(target_arch = "wasm32"))]
    pub fn eval_to_png_auto(&mut self, code: &str, strict: bool, out_path: &std::path::Path) -> Result<EvalResult, String> {
        let prev = self.snapshot();
        self.history.push(prev.clone());
        self.config.strict = strict;
        self.meter_notes.clear();
        self.warnings.clear();

        let statements = merge_multiline_statements(code);
        let mut did_render = false;
        for stmt in &statements {
            if let Err(e) = self.exec_stmt(stmt, &mut did_render, None) {
                if strict {
                    self.restore(prev);
                    self.history.pop();
                }
                return Ok(EvalResult { ok: false, summary: format!("ERR [dsl] {e}"), rendered: false });
            }
        }

        let px = self.config.width as u64 * self.config.height as u64;
        let bvh = self.get_or_build_bvh();
        let env = self.get_or_build_env();
        // Focused path tracing needs the whole frame (dilation, second pass), so it skips streaming.
        if px > 2_000_000 && self.scene.focus.is_none() {
            let f = std::fs::File::create(out_path)
                .map_err(|e| format!("create '{}': {e}", out_path.display()))?;
            let writer = std::io::BufWriter::with_capacity(65_536, f);
            let (audit, summary) = jolteon_cpu::render_scene_streaming_png(
                &self.scene, &bvh, &env, &self.config, writer,
            )?;
            let summary = self.with_meters(summary);
            let ok = audit.strict_pass;
            if !ok && strict {
                let _ = std::fs::remove_file(out_path);
                self.restore(prev);
                self.history.pop();
                return Ok(EvalResult { ok: false, summary, rendered: false });
            }
            self.last_render = None;
            self.last_probe_summary = Some(summary.clone());
            Ok(EvalResult { ok, summary, rendered: true })
        } else {
            let out = jolteon_cpu::render_scene_with_cache(
                &self.scene, &bvh, &env, &self.config, &mut self.temporal,
            );
            let ok = out.audit.strict_pass;
            let summary = self.with_meters(out.summary.clone());
            if !ok && strict {
                self.restore(prev);
                self.history.pop();
                return Ok(EvalResult { ok: false, summary, rendered: false });
            }
            let png = encode_png_rgba(self.config.width, self.config.height, &out.rgba8);
            std::fs::write(out_path, png)
                .map_err(|e| format!("write '{}': {e}", out_path.display()))?;
            self.last_render = Some(out);
            self.last_probe_summary = None;
            Ok(EvalResult { ok, summary, rendered: true })
        }
    }

    /// Evaluate a `Jolteon-Pipe` script using a custom render backend (e.g. Tier 2 Metal GPU).
    pub fn eval_with<F>(&mut self, code: &str, strict: bool, render_fn: F) -> EvalResult
    where
        F: FnOnce(&Scene, &RenderConfig, &mut TemporalHistory) -> RenderOutput,
    {
        self.try_eval_with(code, strict, |scene, cfg, history| Ok(render_fn(scene, cfg, history)))
    }

    /// Evaluate with a fallible renderer. A backend error participates in strict rollback.
    pub fn try_eval_with<F>(&mut self, code: &str, strict: bool, render_fn: F) -> EvalResult
    where
        F: FnOnce(&Scene, &RenderConfig, &mut TemporalHistory) -> Result<RenderOutput, String>,
    {
        let prev = self.snapshot();
        self.history.push(prev.clone());
        self.config.strict = strict;
        self.meter_notes.clear();
        self.warnings.clear();

        let statements = merge_multiline_statements(code);
        let mut did_render = false;
        for stmt in &statements {
            if let Err(e) = self.exec_stmt(stmt, &mut did_render, None) {
                if strict {
                    self.restore(prev);
                    self.history.pop();
                }
                return EvalResult { ok: false, summary: format!("ERR [dsl] {e}"), rendered: false };
            }
        }

        let out = match render_fn(&self.scene, &self.config, &mut self.temporal) {
            Ok(out) => out,
            Err(summary) => {
                if strict {
                    self.restore(prev);
                    self.history.pop();
                }
                return EvalResult { ok: false, summary, rendered: false };
            }
        };
        let ok = out.audit.strict_pass;
        let summary = self.with_meters(out.summary.clone());
        if !ok && strict {
            self.restore(prev);
            self.history.pop();
            return EvalResult { ok: false, summary, rendered: false };
        }
        self.last_render = Some(out);
        self.last_probe_summary = None;
        EvalResult { ok, summary, rendered: true }
    }

    /// Inspect current scene (reuses cached render or lazy probe summary without forcing dense render;
    /// optional `(u,v)` ray probe using cached BVH).
    pub fn inspect(&mut self, probe_uv: Option<(f32, f32)>) -> String {
        let mut text = if let Some(ref r) = self.last_render {
            r.summary.clone()
        } else if let Some(ref s) = self.last_probe_summary {
            s.clone()
        } else {
            let bvh = self.get_or_build_bvh();
            let env = self.get_or_build_env();
            let audit = jolteon_cpu::oracle::probe_audit(&self.scene, &bvh, &env, &self.config);
            let s = audit.format_summary(&self.scene, &self.config);
            self.last_probe_summary = Some(s.clone());
            s
        };
        if let Some((u, v)) = probe_uv {
            let bvh = self.get_or_build_bvh();
            let aspect = self.config.width as f32 / self.config.height.max(1) as f32;
            text.push_str(&probe_pixel(&self.scene, &bvh, u, v, aspect));
            text.push('\n');
        }
        text
    }

    /// Export current scene to PNG file, automatically streaming directly to disk for >2MP resolutions.
    #[cfg(not(target_arch = "wasm32"))]
    pub fn export_png_to_path(&mut self, path: &std::path::Path) -> Result<usize, String> {
        let px = self.config.width as u64 * self.config.height as u64;
        if px > 2_000_000 && self.last_render.is_none() {
            let bvh = self.get_or_build_bvh();
            let env = self.get_or_build_env();
            let f = std::fs::File::create(path).map_err(|e| e.to_string())?;
            let writer = std::io::BufWriter::with_capacity(65_536, f);
            let (_, summary) = jolteon_cpu::render_scene_streaming_png(
                &self.scene, &bvh, &env, &self.config, writer,
            )?;
            self.last_probe_summary = Some(summary);
            let n = std::fs::metadata(path).map(|m| m.len() as usize).unwrap_or(0);
            return Ok(n);
        }
        let b = self.export_png();
        let n = b.len();
        std::fs::write(path, b).map_err(|e| e.to_string())?;
        Ok(n)
    }

    pub fn export_png(&mut self) -> Vec<u8> {
        if self.last_render.is_none() {
            let bvh = self.get_or_build_bvh();
            let env = self.get_or_build_env();
            self.last_render = Some(jolteon_cpu::render_scene_with_cache(
                &self.scene, &bvh, &env, &self.config, &mut self.temporal,
            ));
        }
        let r = self.last_render.as_ref().unwrap();
        encode_png_rgba(self.config.width, self.config.height, &r.rgba8)
    }

    pub fn export_exr(&mut self) -> Vec<u8> {
        if self.last_render.is_none() {
            let bvh = self.get_or_build_bvh();
            let env = self.get_or_build_env();
            self.last_render = Some(jolteon_cpu::render_scene_with_cache(
                &self.scene, &bvh, &env, &self.config, &mut self.temporal,
            ));
        }
        let r = self.last_render.as_ref().unwrap();
        encode_openexr(&r.buffers, &self.scene)
    }

    pub fn export_relight_exr(&mut self) -> Vec<u8> {
        if self.last_render.is_none() {
            let bvh = self.get_or_build_bvh();
            let env = self.get_or_build_env();
            self.last_render = Some(jolteon_cpu::render_scene_with_cache(
                &self.scene, &bvh, &env, &self.config, &mut self.temporal,
            ));
        }
        let r = self.last_render.as_ref().unwrap();
        encode_openexr_relight(&r.buffers, &self.scene)
    }

    pub fn export_contact_sheet(&self, kind: &str) -> Result<Vec<u8>, String> {
        render_contact_sheet(&self.scene, &self.config, kind)
    }

    fn exec_stmt(&mut self, stmt: &str, did_render: &mut bool, preload: Option<&std::path::Path>) -> Result<(), String> {
        let s = stmt.trim();
        if s.is_empty() || s.starts_with('#') || s.starts_with("//") { return Ok(()); }

        // Optional `var = rhs`
        let (lhs_var, rhs) = if let Some((l, r)) = split_assignment(s) {
            (Some(l.trim().to_string()), r.trim())
        } else {
            (None, s)
        };

        // Split top-level `+` (e.g. `rig = env(...) + area_light(...) | aim(...) + ...`)
        let add_terms = split_top_level(rhs, '+');
        let mut collected_objs: Vec<usize> = Vec::new();
        for term in add_terms {
            let pipes = split_top_level(term.trim(), '|');
            if pipes.is_empty() { continue; }
            let mut active_target = self.eval_head(pipes[0].trim(), lhs_var.as_deref(), did_render, preload)?;
            for stage in &pipes[1..] {
                self.eval_pipe(stage.trim(), &mut active_target)?;
            }
            if let PipeTarget::Objects(ids) = active_target {
                collected_objs.extend(ids);
            }
        }
        if let Some(vname) = lhs_var {
            if !collected_objs.is_empty() {
                self.vars.insert(vname, collected_objs);
            }
        }
        Ok(())
    }

    fn eval_head(&mut self, expr: &str, lhs_var: Option<&str>, did_render: &mut bool, preload: Option<&std::path::Path>) -> Result<PipeTarget, String> {
        // Existing variable name? e.g. `hero | mat(...) | place(z=0)`
        if !expr.contains('(') {
            if let Some(ids) = self.vars.get(expr).cloned() {
                return Ok(PipeTarget::Objects(ids));
            }
            if let Some(oi) = self.scene.find_object(expr) {
                return Ok(PipeTarget::Objects(vec![oi]));
            }
            return Err(format!("unknown identifier '{expr}'"));
        }

        let (fname, args) = parse_call(expr)?;
        let alias = args.str_kw("as").or(lhs_var).unwrap_or(fname).to_string();

        match fname {
            "import" | "load" => {
                let path = args.str_pos(0).or_else(|| args.str_kw("path")).ok_or("import: missing path")?;
                #[cfg(not(target_arch = "wasm32"))]
                {
                    let resolved = if let Some(ref bd) = self.base_dir {
                        let p = std::path::Path::new(path);
                        if p.is_absolute() { p.to_path_buf() } else { bd.join(p) }
                    } else {
                        std::path::PathBuf::from(path)
                    };
                    if let Some(first) = preload {
                        let same = first == resolved || first.canonicalize().is_ok_and(|p| {
                            resolved.canonicalize().is_ok_and(|q| p == q)
                        });
                        if same {
                            return Err(format!("'{path}' is already in load_path; omit load_path and retry the import"));
                        }
                    }
                    let objs = load_scene_path(&mut self.scene, &resolved, &alias)?;
                    self.vars.insert(alias.clone(), objs.clone());
                    Ok(PipeTarget::Objects(objs))
                }
                #[cfg(target_arch = "wasm32")]
                {
                    let _ = (path, preload);
                    Err("import(path) requires pre-loading via jolteon_session_load in WASM".into())
                }
            }
            "box" => {
                let sx = args.f32_pos(0).or_else(|| args.f32_kw("sx")).unwrap_or(1.0);
                let sy = args.f32_pos(1).or_else(|| args.f32_kw("sy")).unwrap_or(sx);
                let sz = args.f32_pos(2).or_else(|| args.f32_kw("sz")).unwrap_or(sx);
                let mid = self.scene.add_mesh(make_box(&alias, sx, sy, sz));
                let oi = self.spawn_obj(&alias, mid, &args, true);
                Ok(PipeTarget::Objects(vec![oi]))
            }
            "sphere" => {
                let r = args.f32_pos(0).or_else(|| args.f32_kw("r")).unwrap_or(0.5);
                let segs = args.f32_kw("segs").unwrap_or(32.0) as u32;
                let mid = self.scene.add_mesh(make_sphere(&alias, r, segs, segs / 2));
                let oi = self.spawn_obj(&alias, mid, &args, true);
                Ok(PipeTarget::Objects(vec![oi]))
            }
            "cyl" | "cylinder" => {
                let r = args.f32_pos(0).or_else(|| args.f32_kw("r")).unwrap_or(0.5);
                let h = args.f32_pos(1).or_else(|| args.f32_kw("h")).unwrap_or(1.0);
                let segs = args.f32_kw("segs").unwrap_or(32.0) as u32;
                let mid = self.scene.add_mesh(make_cylinder(&alias, r, h, segs));
                let oi = self.spawn_obj(&alias, mid, &args, true);
                Ok(PipeTarget::Objects(vec![oi]))
            }
            "torus" => {
                let mr = args.f32_pos(0).or_else(|| args.f32_kw("R")).unwrap_or(0.6);
                let tr = args.f32_pos(1).or_else(|| args.f32_kw("r")).unwrap_or(0.2);
                let mid = self.scene.add_mesh(make_torus(&alias, mr, tr, 36, 20));
                let oi = self.spawn_obj(&alias, mid, &args, true);
                Ok(PipeTarget::Objects(vec![oi]))
            }
            "plane" => {
                let sz = args.f32_pos(0).or_else(|| args.f32_kw("size")).unwrap_or(10.0);
                let mid = self.scene.add_mesh(make_plane(&alias, sz));
                let oi = self.spawn_obj(&alias, mid, &args, false);
                Ok(PipeTarget::Objects(vec![oi]))
            }
            "hair_groom" => {
                let center = Vec3::from_array(args.vec3_kw("center").or_else(|| args.vec3_kw("pos")).unwrap_or([0.0, 0.0, 0.0]));
                let radii = Vec3::from_array(args.vec3_kw("radii").unwrap_or([0.088, 0.102, 0.115]));
                let mut cfg = HairGroomConfig::default();
                if let Some(n) = args.f32_kw("strands") { cfg.num_strands = (n as usize).clamp(16, 120_000); }
                if let Some(n) = args.f32_kw("segs") { cfg.segments_per_strand = (n as usize).clamp(3, 32); }
                if let Some(n) = args.f32_kw("clumps") { cfg.num_clumps = (n as usize).clamp(1, 1024); }
                if let Some(v) = args.f32_kw("length") { cfg.length = v.max(0.01); }
                if let Some(v) = args.f32_kw("root_r") { cfg.root_radius = v.max(2e-5); }
                if let Some(v) = args.f32_kw("tip_r") { cfg.tip_radius = v.max(1e-5); }
                if let Some(v) = args.f32_kw("wave") { cfg.wave_amp = v.max(0.0); }
                if let Some(v) = args.f32_kw("freq") { cfg.wave_freq = v.max(0.0); }
                if let Some(v) = args.f32_kw("clump") { cfg.clump_strength = v.clamp(0.0, 1.0); }
                if let Some(v) = args.f32_kw("frizz") { cfg.frizz = v.max(0.0); }
                if let Some(v) = args.f32_kw("gravity") { cfg.gravity = v; }
                if let Some(v) = args.f32_kw("part_x") { cfg.part_x = v; }
                if let Some(v) = args.f32_kw("seed") { cfg.seed = v as u32; }
                let sides = args.f32_kw("sides").unwrap_or(3.0) as u32;
                let mut groom = HairGroom::from_head_ellipsoid(&alias, center, radii, &cfg);
                if let Some(snap_name) = args.str_kw("snap") {
                    if let Some(oi) = self.resolve_first_object(snap_name) {
                        let mesh_idx = self.scene.objects[oi].mesh_idx;
                        let xf = self.scene.objects[oi].transform;
                        let mesh = self.scene.meshes[mesh_idx].clone();
                        groom.snap_to_surface(&mesh, xf, -0.0005, 0.0036);
                    } else {
                        return Err(format!("hair_groom: snap target '{snap_name}' not found"));
                    }
                }
                #[cfg(not(target_arch = "wasm32"))]
                if let Some(save_rel) = args.str_kw("save") {
                    let save_path = self.base_dir.as_deref().unwrap_or(std::path::Path::new(".")).join(save_rel);
                    std::fs::write(&save_path, groom.to_yuksel_hair())
                        .map_err(|e| format!("write .hair '{}': {e}", save_path.display()))?;
                }
                let mat_id = self.scene.add_material(Material::preset("hair_brunette"));
                let mid = self.scene.add_mesh(groom.to_mesh(mat_id, sides));
                let mut obj = SceneObject::new(0, &alias, mid);
                obj.material_override = Some(mat_id);
                obj.is_hero = true;
                let oi = self.scene.add_object(obj);
                Ok(PipeTarget::Objects(vec![oi]))
            }
            "hair_swatch" => {
                let pos = Vec3::from_array(args.vec3_kw("pos").unwrap_or([0.0, 0.0, 0.0]));
                let sz = args.vec3_kw("size").unwrap_or([0.14, 0.03, 0.28]);
                let strands = args.f32_kw("strands").unwrap_or(2400.0).clamp(8.0, 80_000.0) as usize;
                let segs = args.f32_kw("segs").unwrap_or(10.0).clamp(2.0, 32.0) as usize;
                let radius = args.f32_kw("radius").unwrap_or(0.0006).max(2e-5);
                let wave = args.f32_kw("wave").unwrap_or(0.006).max(0.0);
                let sides = args.f32_kw("sides").unwrap_or(3.0) as u32;
                let seed = args.f32_kw("seed").unwrap_or(1.0) as u32;
                let groom = HairGroom::swatch_lock(&alias, pos, sz[0], sz[1], sz[2], strands, segs, radius, wave, seed);
                let mat_id = self.scene.add_material(Material::preset("hair_brunette"));
                let mid = self.scene.add_mesh(groom.to_mesh(mat_id, sides));
                let mut obj = SceneObject::new(0, &alias, mid);
                obj.material_override = Some(mat_id);
                obj.is_hero = true;
                let oi = self.scene.add_object(obj);
                Ok(PipeTarget::Objects(vec![oi]))
            }
            "human_eye" => {
                let mut pos = Vec3::from_array(args.vec3_kw("pos").unwrap_or([0.0, 0.0, 0.0]));
                let mut r = args.f32_kw("radius").or_else(|| args.f32_pos(0)).unwrap_or(0.012);
                if let Some(rep_name) = args.str_kw("replace").or_else(|| args.str_kw("at")) {
                    if let Some((c, rad, rep_ids)) = self.resolve_obj_sphere(rep_name) {
                        pos = c;
                        if args.f32_kw("radius").is_none() && args.f32_pos(0).is_none() {
                            r = rad.clamp(0.008, 0.018);
                        }
                        if args.str_kw("replace").is_some() {
                            self.hide_objects(&rep_ids);
                        }
                    } else {
                        return Err(format!("human_eye: object '{rep_name}' not found"));
                    }
                }
                let iris_col = args.vec3_kw("iris_color").unwrap_or([0.16, 0.36, 0.44]);
                let inner_col = args.vec3_kw("iris_inner").unwrap_or([0.62, 0.38, 0.12]);
                let pupil_ratio = args.f32_kw("pupil").unwrap_or(0.32).clamp(0.18, 0.60);
                let veins = args.f32_kw("veins").unwrap_or(0.38).clamp(0.0, 1.5);
                let seed = args.f32_kw("seed").unwrap_or(1.0) as u32;
                let caustics = args.bool_kw("caustics").unwrap_or(true);
                let adnexa = args.bool_kw("adnexa").unwrap_or(true);

                let (iris_alb, iris_nrm) = generate_iris_maps(512, iris_col, inner_col, seed);
                let iris_tex_id = self.scene.textures.len() as u32;
                self.scene.textures.push(iris_alb);
                let iris_nrm_id = self.scene.textures.len() as u32;
                self.scene.textures.push(iris_nrm);
                let sclera_tex_id = self.scene.textures.len() as u32;
                self.scene.textures.push(generate_sclera_texture(512, veins, seed));

                let mut sclera_p = OpenPbrParams::default();
                sclera_p.base_color = [1.0, 1.0, 1.0];
                sclera_p.specular_roughness = 0.14;
                sclera_p.specular_ior = 1.40;
                sclera_p.coat_weight = 0.90;
                sclera_p.coat_roughness = 0.025;
                sclera_p.sss_weight = 0.85;
                sclera_p.sss_radius = [0.0036, 0.0018, 0.0012];
                sclera_p.sss_anisotropy = 0.65;
                let mut sclera_m = Material::from_pbr("eye_sclera_mat", sclera_p);
                sclera_m.textures.base_color = Some(sclera_tex_id);
                let sclera_mat = self.scene.add_material(sclera_m);

                let mut iris_p = OpenPbrParams::default();
                iris_p.base_color = [1.0, 1.0, 1.0];
                iris_p.base_diffuse_roughness = 0.62;
                iris_p.specular_roughness = 0.44;
                iris_p.specular_weight = 0.22;
                let mut iris_m = Material::from_pbr("eye_iris_mat", iris_p);
                iris_m.textures.base_color = Some(iris_tex_id);
                iris_m.textures.normal = Some(iris_nrm_id);
                iris_m.textures.normal_scale = 0.88;
                let iris_mat = self.scene.add_material(iris_m);

                let mut pupil_p = OpenPbrParams::default();
                pupil_p.base_color = [0.004, 0.004, 0.005];
                pupil_p.specular_weight = 0.0;
                pupil_p.specular_roughness = 0.95;
                let pupil_mat = self.scene.add_material(Material::from_pbr("eye_pupil_mat", pupil_p));

                let mut cornea_m = Material::preset("cornea");
                if !caustics {
                    cornea_m.pbr.flags &= !LOBE_CAUSTIC_CASTER;
                    cornea_m.pbr.recompute_flags();
                }
                let cornea_mat = self.scene.add_material(cornea_m);

                let (m_sclera, m_iris, m_cornea, m_pupil) = build_anatomical_eye_meshes_ex(
                    r, pupil_ratio, sclera_mat, iris_mat, cornea_mat, pupil_mat,
                );

                // Compute orientation: local -Y looks toward aim target or gaze (yaw_deg, pitch_deg)
                let look_dir = if let Some(aim_pt) = self.resolve_point_arg(&args, "aim") {
                    (aim_pt - pos).try_normalize().unwrap_or(Vec3::new(0.0, -1.0, 0.0))
                } else if let Some(g) = args.vec2_kw("gaze") {
                    let yaw = g[0] * (PI / 180.0);
                    let pitch = g[1] * (PI / 180.0);
                    Vec3::new(yaw.sin() * pitch.cos(), -yaw.cos() * pitch.cos(), pitch.sin()).normalize()
                } else {
                    Vec3::new(0.0, -1.0, 0.0)
                };
                // Right-handed Z-up eyeball frame: local -Y = look_dir, local +X = character left (+X), local +Z = up (+Z).
                let local_y = -look_dir;
                let ref_up = if local_y.z.abs() > 0.98 { Vec3::X } else { Vec3::Z };
                let local_x = local_y.cross(ref_up).normalize();
                let local_z = local_x.cross(local_y).normalize();
                let xf = Mat4 {
                    cols: [
                        [local_x.x, local_x.y, local_x.z, 0.0],
                        [local_y.x, local_y.y, local_y.z, 0.0],
                        [local_z.x, local_z.y, local_z.z, 0.0],
                        [pos.x, pos.y, pos.z, 1.0],
                    ],
                };

                let mut objs = Vec::with_capacity(6);
                for (suffix, mesh, mat_id, is_hero) in [
                    ("sclera", m_sclera, sclera_mat, true),
                    ("iris", m_iris, iris_mat, false),
                    ("pupil", m_pupil, pupil_mat, false),
                    ("cornea", m_cornea, cornea_mat, true),
                ] {
                    let mid = self.scene.add_mesh(mesh);
                    let mut obj = SceneObject::new(0, format!("{alias}_{suffix}"), mid);
                    obj.set_transform(xf);
                    obj.material_override = Some(mat_id);
                    obj.is_hero = is_hero;
                    objs.push(self.scene.add_object(obj));
                }

                // Anatomical lacrimal caruncle + wet tear meniscus anchored to the eyelid socket (un-rotated by gaze!)
                if adnexa {
                    let side_hint = args
                        .str_kw("side")
                        .or_else(|| args.str_kw("replace"))
                        .or_else(|| args.str_kw("at"))
                        .unwrap_or(&alias)
                        .to_ascii_lowercase();
                    let medial_sgn = if side_hint.contains("left") || side_hint.ends_with("_l") {
                        -1.0
                    } else if side_hint.contains("right") || side_hint.ends_with("_r") {
                        1.0
                    } else if pos.x >= 0.0 {
                        -1.0
                    } else {
                        1.0
                    };
                    let mut car_p = OpenPbrParams::default();
                    car_p.base_color = [0.46, 0.17, 0.16];
                    car_p.specular_roughness = 0.22;
                    car_p.specular_ior = 1.38;
                    car_p.coat_weight = 0.55;
                    car_p.coat_roughness = 0.04;
                    car_p.sss_weight = 0.85;
                    car_p.sss_radius = [0.0042, 0.0014, 0.0010];
                    car_p.sss_anisotropy = 0.65;
                    let caruncle_mat = self.scene.add_material(Material::from_pbr("eye_caruncle_mat", car_p));

                    let mut men_p = OpenPbrParams::default();
                    men_p.base_color = [0.995, 0.998, 1.0];
                    men_p.transmission_color = [0.995, 0.998, 1.0];
                    men_p.transmission_weight = 0.99;
                    men_p.specular_roughness = 0.015;
                    men_p.specular_ior = 1.337;
                    men_p.coat_weight = 0.85;
                    men_p.coat_roughness = 0.012;
                    men_p.transmission_depth = 0.08;
                    let meniscus_mat = self.scene.add_material(Material::from_pbr("eye_tear_meniscus_mat", men_p));

                    let (m_caruncle, m_meniscus) =
                        build_eye_adnexa_meshes(r, medial_sgn, caruncle_mat, meniscus_mat);
                    let socket_xf = Mat4::from_translation(pos);
                    for (suffix, mesh, mat_id, casts_sh) in [
                        ("caruncle", m_caruncle, caruncle_mat, true),
                        ("tear_meniscus", m_meniscus, meniscus_mat, false),
                    ] {
                        let mid = self.scene.add_mesh(mesh);
                        let mut obj = SceneObject::new(0, format!("{alias}_{suffix}"), mid);
                        obj.set_transform(socket_xf);
                        obj.material_override = Some(mat_id);
                        obj.is_hero = false;
                        obj.casts_shadow = casts_sh;
                        objs.push(self.scene.add_object(obj));
                    }
                }
                Ok(PipeTarget::Objects(objs))
            }
            "eyebrows" | "eyelashes" => {
                let left_eye = self
                    .resolve_point_arg(&args, "left")
                    .ok_or_else(|| format!("{fname}: missing left=(x,y,z) or left=eyeball_left"))?;
                let right_eye = self
                    .resolve_point_arg(&args, "right")
                    .ok_or_else(|| format!("{fname}: missing right=(x,y,z) or right=eyeball_right"))?;
                let mut r = args.f32_kw("radius").unwrap_or(0.0115);
                if args.f32_kw("radius").is_none() {
                    if let Some(lname) = args.str_kw("left") {
                        if let Some((_, rad, _)) = self.resolve_obj_sphere(lname) {
                            r = rad.clamp(0.008, 0.016);
                        }
                    }
                }
                let seed = args.f32_kw("seed").unwrap_or(if fname == "eyebrows" { 1.0 } else { 2.0 }) as u32;
                let sides = args.f32_kw("sides").unwrap_or(3.0) as u32;
                let mut groom = if fname == "eyebrows" {
                    let strands = args.f32_kw("strands").unwrap_or(620.0) as usize;
                    HairGroom::eyebrows(&alias, left_eye, right_eye, r, strands, seed)
                } else {
                    let strands = args.f32_kw("strands").unwrap_or(180.0) as usize;
                    HairGroom::eyelashes(&alias, left_eye, right_eye, r, strands, seed)
                };
                if let Some(snap_name) = args.str_kw("snap") {
                    if let Some(oi) = self.resolve_first_object(snap_name) {
                        let mesh_idx = self.scene.objects[oi].mesh_idx;
                        let xf = self.scene.objects[oi].transform;
                        let mesh = self.scene.meshes[mesh_idx].clone();
                        let (r_off, keep_out) = if fname == "eyebrows" {
                            (-0.00025, 0.00045)
                        } else {
                            (-0.00015, 0.00025)
                        };
                        groom.snap_to_surface(&mesh, xf, r_off, keep_out);
                    } else {
                        return Err(format!("{fname}: snap target '{snap_name}' not found"));
                    }
                }
                let preset_name = if fname == "eyebrows" { "hair_brunette" } else { "hair_black" };
                let mat_id = self.scene.add_material(Material::preset(preset_name));
                let mid = self.scene.add_mesh(groom.to_mesh(mat_id, sides));
                let mut obj = SceneObject::new(0, &alias, mid);
                obj.material_override = Some(mat_id);
                obj.is_hero = false;
                let oi = self.scene.add_object(obj);
                Ok(PipeTarget::Objects(vec![oi]))
            }
            "portrait_lights" => {
                // One-line photoreal portrait studio rig with Light Linking + additive LightGroup AOVs
                let head_b = self.resolve_bounds(args.ident_pos(0).or_else(|| args.str_kw("head")));
                let center = if let Some(c) = self.resolve_point_arg(&args, "center") {
                    c
                } else if head_b.is_valid() {
                    // For full-body meshes, center near upper head (~92% Z); for bust/head, near center
                    let h = head_b.max.z - head_b.min.z;
                    if h > 0.6 {
                        Vec3::new(head_b.center().x, head_b.min.y + 0.08, head_b.max.z - 0.11)
                    } else {
                        head_b.center()
                    }
                } else {
                    Vec3::new(0.0, 0.0, 1.56)
                };
                let key_p = args.f32_kw("key_power").unwrap_or(11.0);
                let fill_p = args.f32_kw("fill_power").unwrap_or(2.2);
                let rim_p = args.f32_kw("rim_power").unwrap_or(72.0);
                let catch_p = args.f32_kw("catch_power").unwrap_or(3.0);
                let env_ev = args.f32_kw("env_ev").unwrap_or(-5.0);

                self.scene.lights.clear();
                self.scene.env.preset = EnvPreset::StudioSoft;
                self.scene.env.exposure_ev = env_ev;

                let head_ids = args
                    .ident_pos(0)
                    .or_else(|| args.str_kw("head"))
                    .map(|n| self.resolve_objects_by_name(n))
                    .unwrap_or_default();
                let hair_ids = args
                    .str_kw("hair")
                    .map(|n| self.resolve_objects_by_name(n))
                    .unwrap_or_default();
                let mut eye_ids = Vec::new();
                for k in ["eyes", "eye_l", "eye_r"] {
                    if let Some(n) = args.str_kw(k) {
                        eye_ids.extend(self.resolve_objects_by_name(n));
                    }
                }

                // 1. Key softbox (editorial 50-deg Rembrandt key: sculpts nose/cheekbones + reveals skin pores!)
                let mut l_key = Light::area_rect(
                    "portrait_key",
                    center + Vec3::new(-0.62, -0.36, 0.30),
                    center,
                    0.42,
                    0.42,
                    kelvin_to_rgb(5300.0),
                    key_p,
                );
                l_key.group = Some("key".into());
                self.scene.lights.push(l_key);

                // 2. Soft cool skin fill (camera-right, excluded from hair so hair retains rich contrast)
                let mut l_fill = Light::area_rect(
                    "portrait_fill",
                    center + Vec3::new(0.60, -0.44, -0.04),
                    center,
                    0.65,
                    0.65,
                    kelvin_to_rgb(7400.0),
                    fill_p,
                );
                l_fill.group = Some("fill".into());
                if !hair_ids.is_empty() {
                    let mut mask = 0u32;
                    for &oi in &hair_ids {
                        let bit = self.ensure_obj_link_bit(oi);
                        mask |= 1u32 << bit;
                    }
                    l_fill.light_link_mask &= !mask;
                }
                self.scene.lights.push(l_fill);

                // 3. Hair rim light (warm back-side kicker linked ONLY to hair, shadow-excluded from head)
                if !hair_ids.is_empty() {
                    let mut l_rim = Light::point(
                        "portrait_hair_rim",
                        center + Vec3::new(0.28, -0.14, 0.26),
                        kelvin_to_rgb(4300.0),
                        rim_p,
                        0.035,
                    );
                    l_rim.group = Some("hair_rim".into());
                    let mut hmask = 0u32;
                    for &oi in &hair_ids {
                        let bit = self.ensure_obj_link_bit(oi);
                        hmask |= 1u32 << bit;
                    }
                    l_rim.light_link_mask = hmask;
                    if !head_ids.is_empty() {
                        let mut smask = 0u32;
                        for &oi in &head_ids {
                            let bit = self.ensure_obj_shadow_bit(oi);
                            smask |= 1u32 << bit;
                        }
                        l_rim.shadow_link_mask &= !smask;
                    }
                    self.scene.lights.push(l_rim);
                }

                // 4. Dedicated eye catchlight specular card (linked ONLY to eyes so skin gets zero harsh glare!)
                if !eye_ids.is_empty() {
                    let mut l_catch = Light::area_rect(
                        "portrait_eye_catch",
                        center + Vec3::new(-0.18, -0.46, 0.14),
                        center,
                        0.12,
                        0.12,
                        kelvin_to_rgb(5800.0),
                        catch_p,
                    );
                    l_catch.group = Some("eye_catch".into());
                    let mut emask = 0u32;
                    for &oi in &eye_ids {
                        let bit = self.ensure_obj_link_bit(oi);
                        emask |= 1u32 << bit;
                    }
                    l_catch.light_link_mask = emask;
                    self.scene.lights.push(l_catch);
                }
                Ok(PipeTarget::None)
            }
            "studio_cyclorama" | "cyclorama" => {
                let sz = args.f32_kw("size").or_else(|| args.f32_pos(0)).unwrap_or(20.0);
                let col = args.vec3_kw("color").unwrap_or([0.14, 0.15, 0.17]);
                let rough = args.f32_kw("rough").unwrap_or(0.85);
                let mut pbr = OpenPbrParams::default();
                pbr.base_color = col;
                pbr.specular_roughness = rough;
                pbr.specular_weight = 0.25;
                let mat_id = self.scene.add_material(Material::from_pbr("studio_cyc", pbr));
                let mid = self.scene.add_mesh(make_studio_cyclorama(&alias, sz));
                let mut obj = SceneObject::new(0, &alias, mid);
                obj.material_override = Some(mat_id);
                obj.is_hero = false;
                let oi = self.scene.add_object(obj);
                Ok(PipeTarget::Objects(vec![oi]))
            }
            "flag_card" | "black_flag" => {
                let sz = args.vec2_kw("size").unwrap_or([0.40, 0.40]);
                let col = args.vec3_kw("color").unwrap_or([0.001, 0.001, 0.001]);
                let rough = args.f32_kw("rough").unwrap_or(0.99);
                let mut pbr = OpenPbrParams::default();
                pbr.base_color = col;
                pbr.specular_roughness = rough.clamp(0.05, 1.0);
                pbr.specular_weight = 0.0;
                let mat_id = self.scene.add_material(Material::from_pbr(&format!("{alias}_flag"), pbr));
                let mid = self.scene.add_mesh(make_box(&alias, sz[0].max(0.01), sz[1].max(0.01), 0.002));
                let mut obj = SceneObject::new(0, &alias, mid);
                obj.material_override = Some(mat_id);
                obj.is_hero = false;
                obj.visible_camera = args.bool_kw("camera_visible").unwrap_or(false);
                obj.casts_shadow = args.bool_kw("casts_shadow").unwrap_or(true);
                if let Some(at) = args.vec3_kw("pos").or_else(|| args.vec3_kw("at")) {
                    obj.set_transform(Mat4::from_translation(Vec3::from_array(at)));
                }
                let oi = self.scene.add_object(obj);
                Ok(PipeTarget::Objects(vec![oi]))
            }
            "env" => {
                let preset_name = args.str_pos(0).or_else(|| args.str_kw("preset")).unwrap_or("studio_soft");
                let preset = match preset_name.to_ascii_lowercase().as_str() {
                    "studio_soft" => EnvPreset::StudioSoft,
                    "studio_3point" => EnvPreset::Studio3Point,
                    "product_dark_rim" => EnvPreset::ProductDarkRim,
                    "arch_overcast" => EnvPreset::ArchOvercast,
                    "clear_day_sky" => EnvPreset::ClearDaySky,
                    "golden_hour_sky" => EnvPreset::GoldenHourSky,
                    "sky" | "physical_sky" => EnvPreset::PhysicalSky {
                        sun_elevation_deg: args.f32_kw("sun_el").unwrap_or(35.0),
                        sun_azimuth_deg: args.f32_kw("sun_az").unwrap_or(40.0),
                        air_density: args.f32_kw("air").unwrap_or(1.0),
                        dust_density: args.f32_kw("dust").unwrap_or(1.0),
                        ozone_density: args.f32_kw("ozone").unwrap_or(1.0),
                        altitude_m: args.f32_kw("alt").unwrap_or(0.0),
                    },
                    "solid" => EnvPreset::Solid(Vec3::from_array(args.vec3_kw("color").unwrap_or([0.15, 0.15, 0.16]))),
                    other if jolteon_cpu::env::is_env_image_path(other) => {
                        #[cfg(not(target_arch = "wasm32"))]
                        {
                            let p = std::path::Path::new(preset_name);
                            let resolved = if p.is_absolute() || p.exists() {
                                p.to_path_buf()
                            } else if let Some(ref bd) = self.base_dir {
                                bd.join(p)
                            } else {
                                p.to_path_buf()
                            };
                            let bytes = std::fs::read(&resolved)
                                .map_err(|e| format!("env image '{}': {e}", resolved.display()))?;
                            EnvPreset::Hdri(jolteon_cpu::env::load_env_image(preset_name, &bytes)?)
                        }
                        #[cfg(target_arch = "wasm32")]
                        { EnvPreset::StudioSoft }
                    }
                    _ => EnvPreset::StudioSoft,
                };
                self.scene.env.preset = preset;
                if let Some(ev) = args.f32_kw("ev") { self.scene.env.exposure_ev = ev; }
                if let Some(rot) = args.f32_kw("rot") { self.scene.env.rotation_deg = rot; }
                if let Some(blur) = args.f32_kw("bg_blur") { self.scene.env.bg_blur = blur.clamp(0.0, 1.0); }
                if let Some(bg_ev) = args.f32_kw("bg_ev") { self.scene.env.bg_exposure_ev = bg_ev; }
                Ok(PipeTarget::None)
            }
            "fog" | "volume" => {
                if let Some(d) = args.f32_pos(0).or_else(|| args.f32_kw("density")) {
                    self.scene.volume.density = d.max(0.0);
                }
                if let Some(c) = args.vec3_kw("color") {
                    self.scene.volume.color = Vec3::from_array(c).clamp(0.0, 1.0);
                }
                if let Some(g) = args.f32_kw("aniso").or_else(|| args.f32_kw("anisotropy")) {
                    self.scene.volume.anisotropy = g.clamp(-0.95, 0.95);
                }
                if let Some(k) = args.f32_kw("height").or_else(|| args.f32_kw("height_falloff")) {
                    self.scene.volume.height_falloff = k.max(0.0);
                }
                if let Some(z0) = args.f32_kw("base").or_else(|| args.f32_kw("height_base")) {
                    self.scene.volume.height_base = z0;
                }
                if let Some(dist) = args.f32_kw("dist").or_else(|| args.f32_kw("max_dist")) {
                    self.scene.volume.max_distance = dist.max(0.0);
                }
                if let Some(em) = args.vec3_kw("emission") {
                    self.scene.volume.emission = Vec3::from_array(em).max(Vec3::ZERO);
                }
                Ok(PipeTarget::None)
            }
            cmd @ ("fire_sim" | "smoke_sim") => {
                let with_fire = cmd == "fire_sim";
                let mut scfg = jolteon_cpu::smoke_sim::SmokeSimConfig::default();
                scfg.with_fire = with_fire;
                if !with_fire {
                    scfg.density_scale = 2.8;
                    scfg.emission_scale = 0.0;
                    scfg.albedo = Vec3::new(0.82, 0.84, 0.87);
                    scfg.anisotropy = 0.42;
                }
                if let Some(p) = args.vec3_kw("pos") { scfg.center_base = Vec3::from_array(p); }
                if let Some(s) = args.vec3_kw("size") { scfg.size = Vec3::from_array(s).max(Vec3::splat(0.05)); }
                if let Some(r) = args.f32_kw("res") { scfg.res = (r.round() as u32).clamp(16, 128); }
                if let Some(st) = args.f32_kw("steps") { scfg.steps = (st.round() as u32).clamp(1, 240); }
                if let Some(dt) = args.f32_kw("dt") { scfg.dt = dt.clamp(0.002, 0.08); }
                if let Some(ds) = args.f32_kw("density_scale").or_else(|| args.f32_kw("extinction")) { scfg.density_scale = ds.max(0.0); }
                if let Some(em) = args.f32_kw("emission").or_else(|| args.f32_kw("emission_scale")) { scfg.emission_scale = em.max(0.0); }
                if let Some(al) = args.vec3_kw("albedo").or_else(|| args.vec3_kw("color")) { scfg.albedo = Vec3::from_array(al).clamp(0.0, 1.0); }
                if let Some(g) = args.f32_kw("aniso").or_else(|| args.f32_kw("anisotropy")) { scfg.anisotropy = g.clamp(-0.95, 0.95); }
                if let Some(v) = args.f32_kw("vorticity") { scfg.vorticity = v.clamp(0.0, 20.0); }
                if let Some(sd) = args.f32_kw("seed") { scfg.seed = sd.max(0.0) as u32; }
                let vol = jolteon_cpu::smoke_sim::simulate_smoke_or_fire(scfg);
                #[cfg(not(target_arch = "wasm32"))]
                if let Some(save_path) = args.str_kw("save") {
                    let out_p = self.base_dir.as_deref().unwrap_or(std::path::Path::new(".")).join(save_path);
                    std::fs::write(&out_p, vol.to_jvol_bytes())
                        .map_err(|e| format!("save .jvol '{}': {e}", out_p.display()))?;
                }
                self.scene.voxel_volume = Some(std::sync::Arc::new(vol));
                Ok(PipeTarget::None)
            }
            cmd @ ("fire_plume" | "smoke_plume") => {
                let with_fire = cmd == "fire_plume";
                let pos = Vec3::from_array(args.vec3_kw("pos").unwrap_or([0.0, 0.0, 0.0]));
                let size = Vec3::from_array(args.vec3_kw("size").unwrap_or([1.2, 1.2, 1.8])).max(Vec3::splat(0.05));
                let res = args.f32_kw("res").map_or(48u32, |r| (r.round() as u32).clamp(16, 128));
                let seed = args.f32_kw("seed").map_or(1u32, |s| s.max(0.0) as u32);
                let mut vol = jolteon_ir::VoxelVolume::procedural_fire_plume(pos, size, res, seed, with_fire);
                if let Some(ds) = args.f32_kw("density_scale").or_else(|| args.f32_kw("extinction")) { vol.density_scale = ds.max(0.0); }
                if let Some(em) = args.f32_kw("emission").or_else(|| args.f32_kw("emission_scale")) { vol.emission_scale = em.max(0.0); }
                if let Some(al) = args.vec3_kw("albedo").or_else(|| args.vec3_kw("color")) { vol.albedo = Vec3::from_array(al).clamp(0.0, 1.0); }
                if let Some(g) = args.f32_kw("aniso").or_else(|| args.f32_kw("anisotropy")) { vol.anisotropy = g.clamp(-0.95, 0.95); }
                vol.rebuild_majorants();
                self.scene.voxel_volume = Some(std::sync::Arc::new(vol));
                Ok(PipeTarget::None)
            }
            "voxel_volume" => {
                let path_str = args.str_pos(0).or_else(|| args.str_kw("path"))
                    .ok_or_else(|| "voxel_volume requires a .jvol file path".to_string())?;
                #[cfg(not(target_arch = "wasm32"))]
                {
                    let p = self.base_dir.as_deref().unwrap_or(std::path::Path::new(".")).join(path_str);
                    let bytes = std::fs::read(&p).map_err(|e| format!("read '{}': {e}", p.display()))?;
                    let mut vol = jolteon_ir::VoxelVolume::from_jvol_bytes(&bytes)?;
                    if let Some(ds) = args.f32_kw("density_scale").or_else(|| args.f32_kw("extinction")) { vol.density_scale = ds.max(0.0); }
                    if let Some(em) = args.f32_kw("emission").or_else(|| args.f32_kw("emission_scale")) { vol.emission_scale = em.max(0.0); }
                    if let Some(al) = args.vec3_kw("albedo").or_else(|| args.vec3_kw("color")) { vol.albedo = Vec3::from_array(al).clamp(0.0, 1.0); }
                    if let Some(g) = args.f32_kw("aniso").or_else(|| args.f32_kw("anisotropy")) { vol.anisotropy = g.clamp(-0.95, 0.95); }
                    if let Some(ts) = args.f32_kw("temp_scale") { vol.temperature_scale = ts.max(0.0); }
                    vol.rebuild_majorants();
                    self.scene.voxel_volume = Some(std::sync::Arc::new(vol));
                    Ok(PipeTarget::None)
                }
                #[cfg(target_arch = "wasm32")]
                {
                    let _ = path_str;
                    Err("voxel_volume file loading requires a native filesystem".to_string())
                }
            }
            "area_light" => {
                let lname = args.str_pos(0).or_else(|| args.str_kw("name")).unwrap_or("area");
                let sz = args.vec2_kw("size").unwrap_or([2.0, 2.0]);
                let col = if let Some(c) = args.vec3_kw("color") {
                    Vec3::from_array(c)
                } else if let Some(k) = args.f32_kw("temp") {
                    kelvin_to_rgb(k)
                } else {
                    Vec3::ONE
                };
                let power = if let Some(p) = args.f32_kw("power") {
                    p
                } else if let Some(ev) = args.f32_kw("ev") {
                    2.0f32.powf(ev) * 18.0
                } else {
                    250.0
                };
                let pos = Vec3::from_array(args.vec3_kw("pos").unwrap_or([3.0, -3.0, 4.0]));
                let target = Vec3::from_array(args.vec3_kw("target").unwrap_or([0.0, 0.0, 0.5]));
                let mut light = Light::area_rect(lname, pos, target, sz[0], sz[1], col, power);
                if let Some(f) = args.f32_kw("feather") {
                    light.feather = f.clamp(0.0, 0.98);
                }
                if let Some(sp_deg) = args.f32_kw("spread").or_else(|| args.f32_kw("spread_deg")) {
                    if let LightKind::AreaRect { ref mut spread_rad, .. } = light.kind {
                        *spread_rad = sp_deg.clamp(5.0, 180.0) * (PI / 180.0);
                    }
                }
                if let Some(vc) = args.bool_kw("camera_visible") {
                    light.visible_camera = vc;
                }
                if let Some(g) = args.str_kw("group") {
                    light.group = Some(g.to_string());
                }
                apply_photometric(&mut light, &args, &["power", "ev", "lumens", "cd"])?;
                let li = self.scene.lights.len();
                self.scene.lights.push(light);
                Ok(PipeTarget::Light(li))
            }
            "sun_light" => {
                let lname = args.str_pos(0).or_else(|| args.str_kw("name")).unwrap_or("sun");
                let az = args.f32_kw("az").unwrap_or(35.0) * (PI / 180.0);
                let el = args.f32_kw("el").unwrap_or(42.0) * (PI / 180.0);
                let dir_to_sun = Vec3::new(az.sin() * el.cos(), -az.cos() * el.cos(), el.sin()).normalize();
                let col = args.vec3_kw("color").map(Vec3::from_array)
                    .or_else(|| args.f32_kw("temp").map(kelvin_to_rgb))
                    .unwrap_or(Vec3::ONE);
                let power = args.f32_kw("power").unwrap_or(4.5);
                let angle = args.f32_kw("angle").unwrap_or(0.53);
                let mut light = Light::sun(lname, dir_to_sun, col, power, angle);
                if let Some(g) = args.str_kw("group") {
                    light.group = Some(g.to_string());
                }
                apply_photometric(&mut light, &args, &["power", "lux"])?;
                let li = self.scene.lights.len();
                self.scene.lights.push(light);
                Ok(PipeTarget::Light(li))
            }
            "point_light" => {
                let lname = args.str_pos(0).or_else(|| args.str_kw("name")).unwrap_or("point");
                let pos = Vec3::from_array(args.vec3_kw("pos").unwrap_or([2.0, -2.0, 3.0]));
                let col = args.vec3_kw("color").map(Vec3::from_array)
                    .or_else(|| args.f32_kw("temp").map(kelvin_to_rgb))
                    .unwrap_or(Vec3::ONE);
                let power = args.f32_kw("power").unwrap_or(150.0);
                let radius = args.f32_kw("radius").unwrap_or(0.05);
                let mut light = Light::point(lname, pos, col, power, radius);
                if let Some(g) = args.str_kw("group") {
                    light.group = Some(g.to_string());
                }
                apply_photometric(&mut light, &args, &["power", "lumens", "cd"])?;
                let li = self.scene.lights.len();
                self.scene.lights.push(light);
                Ok(PipeTarget::Light(li))
            }
            "incident" | "meter" => {
                let label = args.str_pos(0).or_else(|| args.str_kw("name")).unwrap_or("meter").to_string();
                let pos = if let Some(p) = args.vec3_kw("pos") {
                    Vec3::from_array(p)
                } else if let Some(ident) = args.ident_pos(0).or_else(|| args.kw.get("at").and_then(|a| match a { ArgVal::Ident(s) => Some(s.as_str()), _ => None })) {
                    let b = self.resolve_bounds(Some(ident));
                    if !b.is_valid() { return Err(format!("incident: unknown object '{ident}'")); }
                    b.center()
                } else {
                    return Err("incident() needs pos=(x,y,z) or an object to meter at".into());
                };
                let normal = if let Some(n) = args.vec3_kw("normal") {
                    Vec3::from_array(n)
                } else {
                    match args.kw.get("facing") {
                        Some(ArgVal::Tuple(t)) if t.len() == 3 => Vec3::new(t[0], t[1], t[2]) - pos,
                        Some(ArgVal::Str(name)) | Some(ArgVal::Ident(name)) => {
                            if name == "camera" {
                                self.scene.camera.pos - pos
                            } else if let Some(l) = self.scene.lights.iter().find(|l| l.name == *name) {
                                if matches!(l.kind, LightKind::Sun { .. }) { -l.dir } else { l.pos - pos }
                            } else {
                                return Err(format!("incident: facing='{name}' is neither 'camera' nor a light"));
                            }
                        }
                        Some(_) => return Err("incident: facing= takes a light name, \"camera\" or (x,y,z)".into()),
                        None => Vec3::Z,
                    }
                };
                if normal.len_sq() < 1e-12 { return Err("incident: receptor normal has zero length".into()); }
                let mut opts = jolteon_cpu::photometry::MeterOptions::default();
                if let Some(b) = args.kw.get("bounce") {
                    opts.bounce_rays = match b {
                        ArgVal::Bool(true) => 4096,
                        ArgVal::Bool(false) => 0,
                        ArgVal::Num(n) if *n >= 0.0 => *n as u32,
                        _ => return Err("incident: bounce= takes true/false or a ray count".into()),
                    };
                }
                if let Some(n) = args.f32_kw("strata") { opts.light_strata = (n as u32).clamp(1, 512); }
                let reading = self.incident(pos, normal, opts);
                self.meter_notes.push(reading.format(&label));
                Ok(PipeTarget::None)
            }
            "clear_lights" => {
                self.scene.lights.clear();
                Ok(PipeTarget::None)
            }
            "decal" => {
                self.apply_decal_call(&args, None)?;
                Ok(PipeTarget::None)
            }
            "focus" => {
                if matches!(args.pos.first(), Some(ArgVal::Bool(false))) || args.ident_pos(0) == Some("off") {
                    self.scene.focus = None;
                    return Ok(PipeTarget::None);
                }
                let list = |k: &str| -> Vec<String> {
                    args.str_kw(k)
                        .map(|s| s.split([',', ' ']).map(str::trim).filter(|t| !t.is_empty()).map(String::from).collect())
                        .unwrap_or_default()
                };
                let mut spec = jolteon_ir::FocusSpec { parts: list("parts"), tags: list("tags"), ..Default::default() };
                spec.lineages = match args.kw.get("lineage") {
                    Some(ArgVal::Tuple(v)) => v.iter().map(|&x| x.max(0.0) as u64).collect(),
                    Some(ArgVal::Num(x)) => vec![x.max(0.0) as u64],
                    _ => Vec::new(),
                };
                if spec.parts.is_empty() && spec.tags.is_empty() && spec.lineages.is_empty() {
                    return Err("focus() needs parts=, tags= or lineage= (or focus(off))".into());
                }
                if let Some(c) = args.f32_kw("context_spp") {
                    let req = c.max(0.0).round() as u32;
                    let clamped = req.clamp(1, 4096);
                    if clamped != req {
                        self.warnings.push(format!("focus(context_spp={req}) capped to {clamped} (supported range 1..=4096)"));
                    }
                    spec.context_spp = clamped;
                }
                if let Some(d) = args.f32_kw("dilate") { spec.dilate = (d as u32).min(16); }
                self.scene.focus = Some(spec);
                Ok(PipeTarget::None)
            }
            "camera" => {
                if let Some(fov) = args.f32_kw("fov") {
                    let clamped = fov.clamp(5.0, 140.0);
                    self.scene.camera.fov_y_deg = clamped;
                    let half_rad = (clamped * 0.5) * (PI / 180.0);
                    let sensor_h = self.scene.camera.sensor_width_mm.max(1.0);
                    self.scene.camera.focal_length_mm = (0.5 * sensor_h / half_rad.tan()).max(1.0);
                }
                if let Some(lens) = args.f32_kw("lens") {
                    let aspect = self.config.width as f32 / self.config.height.max(1) as f32;
                    self.scene.camera.set_lens_mm(lens, args.f32_kw("sensor").unwrap_or(36.0), aspect);
                }
                if let Some(fs) = args.f32_kw("fstop") { self.scene.camera.f_stop = fs; }
                if let Some(sh) = args.vec2_kw("shift") { self.scene.camera.shift_x = sh[0]; self.scene.camera.shift_y = sh[1]; }
                if let Some(p) = args.vec3_kw("pos") { self.scene.camera.pos = Vec3::from_array(p); }
                if let Some(t) = args.vec3_kw("target") { self.scene.camera.target = Vec3::from_array(t); }
                if let Some(fd) = args.f32_kw("focus") { self.scene.camera.focus_distance = fd; }
                Ok(PipeTarget::Camera)
            }
            "render" => {
                if let Some(eng) = args.str_kw("engine").or_else(|| args.str_kw("mode")) {
                    self.config.engine = match eng.to_ascii_lowercase().as_str() {
                        "pt" | "path" | "cycles" => RenderEngineKind::Path,
                        "realtime" | "rt" | "live" => RenderEngineKind::Realtime,
                        _ => RenderEngineKind::Fast,
                    };
                }
                if let Some(res) = args.vec2_kw("res") {
                    let rw = res[0].max(0.0).round() as u32;
                    let rh = res[1].max(0.0).round() as u32;
                    let cw = rw.clamp(32, 4096);
                    let ch = rh.clamp(32, 4096);
                    if cw != rw || ch != rh {
                        self.warnings.push(format!("render(res=({rw},{rh})) clamped to ({cw},{ch}) (supported range 32..=4096)"));
                    }
                    self.config.width = cw;
                    self.config.height = ch;
                }
                if let Some(w) = args.f32_kw("w") {
                    let req = w.max(0.0).round() as u32;
                    let clamped = req.clamp(32, 4096);
                    if clamped != req {
                        self.warnings.push(format!("render(w={req}) clamped to {clamped} (supported range 32..=4096)"));
                    }
                    self.config.width = clamped;
                }
                if let Some(h) = args.f32_kw("h") {
                    let req = h.max(0.0).round() as u32;
                    let clamped = req.clamp(32, 4096);
                    if clamped != req {
                        self.warnings.push(format!("render(h={req}) clamped to {clamped} (supported range 32..=4096)"));
                    }
                    self.config.height = clamped;
                }
                if let Some(spp) = args.f32_kw("spp") {
                    let req = spp.max(0.0).round() as u32;
                    let clamped = req.clamp(1, 4096);
                    if clamped != req {
                        self.warnings.push(format!("render(spp={req}) capped to {clamped} (supported range 1..=4096)"));
                    }
                    self.config.spp = clamped;
                }
                if let Some(a) = args.f32_kw("adaptive") { self.config.adaptive_threshold = a.max(0.0); }
                if let Some(taa) = args.f32_kw("taa") { self.config.taa_frames = (taa as u32).clamp(1, 32); }
                if let Some(ss) = args.f32_kw("shadow_samples") { self.config.shadow_samples = (ss as u32).clamp(1, 16); }
                if let Some(csm) = args.f32_kw("csm") { self.config.csm_cascades = (csm as u32).clamp(1, 4); }
                if let Some(fxaa) = args.bool_kw("fxaa") { self.config.fxaa_enabled = fxaa; }
                if let Some(sc) = args.f32_kw("rt_scale").or_else(|| args.f32_kw("scale")) {
                    self.config.rt_render_scale = sc.clamp(0.5, 1.0);
                }
                if let Some(sh) = args.f32_kw("sharpen").or_else(|| args.f32_kw("cas")) {
                    self.config.rt_sharpen = sh.clamp(0.0, 1.0);
                }
                if let Some(b) = args.f32_kw("bounces") { self.config.max_bounces = (b as u32).clamp(1, 16); }
                if let Some(t) = args.str_kw("tone").and_then(ToneMapper::from_str_opt) { self.config.tonemap = t; }
                if let Some(d) = args.str_kw("denoise") {
                    self.config.denoise = match d.to_ascii_lowercase().as_str() {
                        "off" | "none" => DenoiseMode::Off,
                        "fast" | "3x3" => DenoiseMode::Fast3x3,
                        "oidn" | "hq" => DenoiseMode::Oidn,
                        _ => DenoiseMode::Atrous5x5,
                    };
                }
                if let Some(ev) = args.f32_kw("ev") { self.config.exposure_ev = ev; }
                if let Some(ae) = args.bool_kw("auto_ev") { self.config.auto_exposure = ae; }
                if let Some(bl) = args.f32_kw("bloom") { self.config.bloom_strength = bl; }
                if let Some(ld) = args.f32_kw("lens_dirt") { self.config.lens_dirt = ld.clamp(0.0, 1.5); }
                if let Some(ca) = args.f32_kw("dispersion").or_else(|| args.f32_kw("ca")) {
                    self.config.lens_dispersion = ca.clamp(0.0, 1.5);
                }
                if let Some(ssr) = args.bool_kw("ssr") { self.config.ssr_enabled = ssr; }
                if let Some(ss) = args.bool_kw("ssilvb") { self.config.ssilvb_enabled = ss; }
                if let Some(tr) = args.bool_kw("transparent") { self.config.transparent_bg = tr; }
                if let Some(df) = args.bool_kw("dark_field") { self.config.dark_field = df; }
                if let Some(cr) = args.bool_kw("crop").or_else(|| args.bool_kw("allow_crop")) {
                    self.config.allow_crop = cr;
                }
                if let Some(ih) = args.bool_kw("include_hulls") { self.config.include_collision_hulls = ih; }
                if let Some(lod) = args.f32_kw("lod") { self.config.lod_level = lod as u8; }
                if let Some(seed) = args.f32_kw("seed") { self.config.seed = seed as u32; }
                if let Some(lg) = args.bool_kw("light_groups") { self.config.output_light_groups = lg; }
                if let Some(dlg) = args.bool_kw("denoise_light_groups") {
                    self.config.denoise_light_groups = dlg;
                    if dlg { self.config.output_light_groups = true; }
                }
                if let Some(st) = args.bool_kw("strict") { self.config.strict = st; }
                *did_render = true;
                Ok(PipeTarget::None)
            }
            other => Err(format!("unknown function '{other}'")),
        }
    }

    fn spawn_obj(&mut self, name: &str, mesh_idx: usize, args: &CallArgs, is_hero: bool) -> usize {
        let mut obj = SceneObject::new(0, name, mesh_idx);
        obj.is_hero = is_hero;
        let mut t = Vec3::from_array(args.vec3_kw("at").unwrap_or([0.0, 0.0, 0.0]));
        if let Some(z0) = args.f32_kw("z0") {
            let b = self.scene.meshes[mesh_idx].bounds;
            t.z = z0 - b.min.z;
        }
        let rot = args.vec3_kw("rot").unwrap_or([0.0, 0.0, 0.0]);
        let m = Mat4::from_translation(t) * Mat4::from_euler_deg(rot[0], rot[1], rot[2]);
        obj.set_transform(m);
        self.scene.add_object(obj)
    }

    fn eval_pipe(&mut self, stage: &str, target: &mut PipeTarget) -> Result<(), String> {
        let (fname, args) = parse_call(stage)?;
        match (fname, target) {
            ("mat", PipeTarget::Objects(ids)) => {
                let mname = args.str_pos(0).or_else(|| args.str_kw("name")).unwrap_or("custom");
                let mut mat = if let Some(arg) = args.kw.get("from") {
                    let ArgVal::Str(name) = arg else { return Err("mat(from=...) requires a quoted material name".into()); };
                    let mut matches = self.scene.materials.iter().filter(|m| m.name == *name);
                    let source = matches.next().ok_or_else(|| format!("unknown material '{name}'"))?;
                    if matches.next().is_some() { return Err(format!("ambiguous material name '{name}'")); }
                    let mut copy = source.clone();
                    copy.name = mname.to_string();
                    copy
                } else {
                    Material::preset(mname)
                };
                if let Some(c) = args.vec3_kw("base").or_else(|| args.vec3_kw("color")) { mat.pbr.base_color = c; }
                if let Some(m) = args.f32_kw("metallic").or_else(|| args.f32_kw("metal")) { mat.pbr.base_metalness = m; }
                if let Some(r) = args.f32_kw("rough").or_else(|| args.f32_kw("roughness")) { mat.pbr.specular_roughness = r; }
                if let Some(dr) = args.f32_kw("diff_rough") { mat.pbr.base_diffuse_roughness = dr; }
                if let Some(sw) = args.f32_kw("spec") { mat.pbr.specular_weight = sw.max(0.0); }
                if let Some(a) = args.f32_kw("aniso") { mat.pbr.specular_anisotropy = a; }
                if let Some(ior) = args.f32_kw("ior") { mat.pbr.specular_ior = ior; }
                if let Some(tr) = args.f32_kw("trans").or_else(|| args.f32_kw("transmission")) { mat.pbr.transmission_weight = tr; }
                if let Some(tc) = args.vec3_kw("trans_color") { mat.pbr.transmission_color = tc; }
                if let Some(co) = args.f32_kw("coat") { mat.pbr.coat_weight = co; }
                if let Some(cr) = args.f32_kw("coat_rough") { mat.pbr.coat_roughness = cr; }
                if let Some(fz) = args.f32_kw("fuzz").or_else(|| args.f32_kw("sheen")) { mat.pbr.fuzz_weight = fz; }
                if let Some(ir) = args.f32_kw("irid") { mat.pbr.thin_film_weight = ir; }
                if let Some(sss) = args.f32_kw("sss").or_else(|| args.f32_kw("subsurface")) {
                    mat.pbr.sss_weight = sss.clamp(0.0, 1.0);
                }
                if let Some(r_mm) = args.vec3_kw("sss_radius_mm") {
                    mat.pbr.sss_radius = [
                        (r_mm[0] * 0.001).max(0.0),
                        (r_mm[1] * 0.001).max(0.0),
                        (r_mm[2] * 0.001).max(0.0),
                    ];
                } else if let Some(r_mm) = args.f32_kw("sss_radius_mm") {
                    let v = (r_mm * 0.001).max(0.0);
                    mat.pbr.sss_radius = [v, v, v];
                } else if let Some(r) = args.vec3_kw("sss_radius") {
                    mat.pbr.sss_radius = [r[0].max(0.0), r[1].max(0.0), r[2].max(0.0)];
                } else if let Some(r) = args.f32_kw("sss_radius") {
                    let v = r.max(0.0);
                    mat.pbr.sss_radius = [v, v, v];
                }
                if let Some(g) = args.f32_kw("sss_aniso").or_else(|| args.f32_kw("sss_anisotropy")) {
                    mat.pbr.sss_anisotropy = g.clamp(-0.9, 0.9);
                }
                if let Some(c) = args.bool_kw("caustics") {
                    if c {
                        mat.pbr.flags |= LOBE_CAUSTIC_CASTER;
                    } else {
                        mat.pbr.flags &= !LOBE_CAUSTIC_CASTER;
                    }
                }
                if args.f32_kw("melanin").is_some() || (mat.pbr.flags & LOBE_HAIR) != 0 {
                    mat.pbr.flags |= LOBE_HAIR | LOBE_DOUBLE_SIDED;
                    if let Some(bn) = args.f32_kw("azimuth_rough").or_else(|| args.f32_kw("beta_n")) {
                        mat.pbr.coat_roughness = bn.clamp(0.05, 1.0);
                    }
                    if let Some(tilt_deg) = args.f32_kw("tilt") {
                        mat.pbr.sss_anisotropy = tilt_deg.clamp(-12.0, 12.0).to_radians();
                    }
                    if let Some(hv) = args.f32_kw("hair_var") {
                        mat.pbr.coat_weight = hv.clamp(0.0, 1.0);
                    }
                    if let Some(mel) = args.f32_kw("melanin") {
                        let red = args.f32_kw("redness").unwrap_or(0.28);
                        let tint = Vec3::from_array(args.vec3_kw("tint").unwrap_or([1.0, 1.0, 1.0]));
                        let bn = mat.pbr.coat_roughness.clamp(0.05, 1.0);
                        let sa = hair_melanin_sigma_a(mel, red, tint, bn);
                        mat.pbr.sss_radius = sa.to_array();
                        mat.pbr.base_color = hair_sigma_a_to_preview_albedo(sa, bn).to_array();
                    }
                }
                if let Some(em) = args.f32_kw("emission") { mat.pbr.emission_luminance = em; }
                if let Some(ec) = args.vec3_kw("emission_color") { mat.pbr.emission_color = ec; }
                if let Some(arg) = args.kw.get("dispersion") {
                    match arg {
                        ArgVal::Num(d) if d.is_finite() && *d >= 0.0 => mat.pbr.transmission_dispersion = *d,
                        _ => return Err("dispersion must be a finite nonnegative number".into()),
                    }
                }
                if let Some(arg) = args.kw.get("shader_file") {
                    if args.kw.contains_key("shader") { return Err("choose either shader or shader_file".into()); }
                    let ArgVal::Str(path) = arg else { return Err("shader_file requires a quoted path".into()); };
                    #[cfg(not(target_arch = "wasm32"))]
                    {
                        let path = self.base_dir.as_deref().unwrap_or(std::path::Path::new(".")).join(path);
                        let source = std::fs::read_to_string(&path).map_err(|e| format!("read {}: {e}", path.display()))?;
                        mat.svm = shader::compile(&source).map_err(|e| format!("{}: {e}", path.display()))?;
                    }
                    #[cfg(target_arch = "wasm32")]
                    return Err(format!("shader_file '{path}' requires a native filesystem; use inline shader source in WASM"));
                }
                if let Some(arg) = args.kw.get("shader") {
                    let ArgVal::Str(source) = arg else { return Err("shader requires a quoted surface program".into()); };
                    mat.svm = shader::compile(source)?;
                }

                if let Some(b_mm) = args.f32_kw("bevel_mm") {
                    mat.detail.bevel_radius = (b_mm * 0.001).max(0.0);
                } else if let Some(b_m) = args.f32_kw("bevel") {
                    mat.detail.bevel_radius = b_m.max(0.0);
                }
                if let Some(fin) = args.str_kw("finish") {
                    mat.detail.grain_kind = parse_grain_kind(fin)?;
                    if mat.detail.grain_kind != GrainKind::None && mat.detail.bump_amplitude == 0.0
                    {
                        mat.detail.bump_amplitude = match mat.detail.grain_kind {
                            GrainKind::CastStipple => 0.000_038,
                            GrainKind::BeadBlast => 0.000_018,
                            GrainKind::FoilCrinkle => 0.000_022,
                            GrainKind::None => 0.0,
                        };
                    }
                }
                if let Some(bump_mm) = args.f32_kw("bump_mm") {
                    mat.detail.bump_amplitude = bump_mm * 0.001;
                }
                if let Some(g_mm) = args.f32_kw("grain_mm") {
                    if g_mm > 1e-4 {
                        mat.detail.grain_scale = 1000.0 / g_mm;
                    }
                } else if let Some(gs) = args.f32_kw("grain_scale") {
                    mat.detail.grain_scale = gs.max(1e-3);
                }
                if let Some(sm) = args.f32_kw("smudge") {
                    mat.detail.smudge_roughness = sm.clamp(0.0, 0.6);
                }
                if let Some(sm_mm) = args.f32_kw("smudge_mm") {
                    if sm_mm > 1e-3 {
                        mat.detail.smudge_scale = 1000.0 / sm_mm;
                    }
                }
                if let Some(ew) = args.f32_kw("edge_wear") {
                    mat.detail.edge_wear = ew.clamp(0.0, 1.5);
                }
                if let Some(w_mm) = args.f32_kw("wear_mm") {
                    mat.detail.wear_radius = (w_mm * 0.001).max(1e-5);
                }
                if let Some(wc) = args.vec3_kw("wear_color") {
                    mat.detail.wear_color = wc;
                }
                if let Some(wr) = args.f32_kw("wear_rough") {
                    mat.detail.wear_roughness = wr.clamp(0.02, 1.0);
                }
                if let Some(sub) = args.str_kw("substrate") {
                    mat.detail.wear_substrate = parse_wear_substrate(sub)?;
                }
                if let Some(wb) = args.vec3_kw("wear_bias") {
                    mat.detail.wear_bias = wb;
                }
                if let Some(cav) = args
                    .f32_kw("cavity")
                    .or_else(|| args.f32_kw("cavity_dirt"))
                {
                    mat.detail.cavity_dirt = cav.clamp(0.0, 1.5);
                }
                if let Some(jg) = args
                    .f32_kw("joint_grime")
                    .or_else(|| args.f32_kw("joint"))
                {
                    mat.detail.joint_grime = jg.clamp(0.0, 1.5);
                }
                if let Some(j_mm) = args.f32_kw("joint_mm") {
                    mat.detail.joint_radius = (j_mm * 0.001).max(1e-5);
                }
                if let Some(du) = args.f32_kw("dust") {
                    mat.detail.dust = du.clamp(0.0, 1.5);
                }
                if let Some(dc) = args.vec3_kw("dust_color") {
                    mat.detail.dust_color = dc;
                }
                if let Some(sc) = args.f32_kw("scratches") {
                    mat.detail.scratches = sc.clamp(0.0, 2.0);
                }
                if let Some(sc_mm) = args.f32_kw("scratch_mm") {
                    mat.detail.scratch_depth = (sc_mm * 0.001).max(0.0);
                }
                if let Some(col_ax) = args.vec3_kw("collimated") {
                    mat.detail.collimated_axis = col_ax;
                }
                if let Some(eb_deg) = args.f32_kw("eyebox_deg") {
                    mat.detail.eyebox_cos = (eb_deg.clamp(0.5, 89.0) * (PI / 180.0)).cos();
                }
                if let Some(spk) = args.f32_kw("speckle").or_else(|| args.f32_kw("laser_speckle")) {
                    mat.detail.laser_speckle = spk.clamp(0.0, 1.0);
                }
                if let Some(spk_mm) = args.f32_kw("speckle_mm") {
                    if spk_mm > 1e-4 {
                        mat.detail.speckle_scale = 1000.0 / spk_mm;
                    }
                }

                if let Some(uv_s) = args.f32_kw("uv_scale") {
                    mat.textures.uv_transform.scale = [uv_s, uv_s];
                }
                if let Some(tp_mm) = args.f32_kw("triplanar_mm") {
                    if tp_mm > 1e-3 {
                        mat.textures.mapping = TextureMapping::Triplanar {
                            scale: 1000.0 / tp_mm,
                        };
                    }
                } else if let Some(tp_s) = args.f32_kw("triplanar_scale") {
                    mat.textures.mapping = TextureMapping::Triplanar {
                        scale: tp_s.max(1e-4),
                    };
                } else if args.bool_kw("triplanar") == Some(true) {
                    mat.textures.mapping = TextureMapping::Triplanar { scale: 40.0 };
                }
                if let Some(ns) = args.f32_kw("normal_scale") {
                    mat.textures.normal_scale = ns;
                }
                if let Some(os) = args.f32_kw("ao_strength") {
                    mat.textures.occlusion_strength = os.clamp(0.0, 1.0);
                }
                if let Some(p_base) = args.str_kw("base_map") {
                    mat.textures.base_color = Some(self.load_image_texture(p_base, true)?);
                }
                if let Some(p_nrm) = args.str_kw("normal_map") {
                    mat.textures.normal = Some(self.load_image_texture(p_nrm, false)?);
                }
                if let Some(p_mr) = args
                    .str_kw("mr_map")
                    .or_else(|| args.str_kw("rough_map"))
                {
                    mat.textures.metallic_roughness = Some(self.load_image_texture(p_mr, false)?);
                }
                if let Some(p_ao) = args.str_kw("ao_map") {
                    mat.textures.occlusion = Some(self.load_image_texture(p_ao, false)?);
                }
                let mut auto_disp_tex: Option<u32> = None;
                if let Some(p_disp) = args.str_kw("disp_map") {
                    let tid = self.load_image_texture(p_disp, false)?;
                    mat.textures.displacement = Some(tid);
                    auto_disp_tex = Some(tid);
                }
                if let Some(d_mm) = args.f32_kw("disp_mm") {
                    mat.textures.displacement_scale = d_mm * 0.001;
                }

                let mat_detail = mat.detail;
                let mat_mapping = mat.textures.mapping;
                let mat_uv_xform = mat.textures.uv_transform;
                let disp_amp = mat.textures.displacement_scale;
                let disp_edge_m = args.f32_kw("disp_edge_mm").unwrap_or(0.65) * 0.001;
                let disp_midlevel = args.f32_kw("disp_midlevel").unwrap_or(0.5);
                let disp_smooth = args.bool_kw("disp_smooth").unwrap_or(true);
                let disp_vector = args.bool_kw("disp_vector").unwrap_or(false);
                let disp_max_tris = args.f32_kw("disp_max_tris").unwrap_or(200_000.0).max(100.0) as usize;

                mat.pbr.recompute_flags();
                let mid = self.scene.add_material(mat);
                for &oi in ids.iter() {
                    if let Some(o) = self.scene.objects.get_mut(oi) {
                        o.material_override = Some(mid);
                    }
                }
                if auto_disp_tex.is_some() && disp_amp.abs() > 1e-8 {
                    self.apply_displacement_to_objects(
                        ids,
                        disp_edge_m,
                        disp_max_tris,
                        SurfaceDetail::default(),
                        auto_disp_tex,
                        disp_amp,
                        mat_mapping,
                        mat_uv_xform,
                        disp_midlevel,
                        disp_smooth,
                        disp_vector,
                    );
                } else if args.bool_kw("displace_grain") == Some(true)
                    && mat_detail.has_procedural_grain()
                {
                    self.apply_displacement_to_objects(
                        ids,
                        disp_edge_m,
                        disp_max_tris,
                        mat_detail,
                        None,
                        0.0,
                        mat_mapping,
                        mat_uv_xform,
                        0.5,
                        disp_smooth,
                        false,
                    );
                }
                Ok(())
            }
            ("displace", PipeTarget::Objects(ids)) => {
                let mut det = SurfaceDetail::default();
                if let Some(fin) = args.str_kw("finish").or_else(|| args.str_pos(0)) {
                    det.grain_kind = parse_grain_kind(fin)?;
                }
                let amp_m = args
                    .f32_kw("mm")
                    .or_else(|| args.f32_kw("disp_mm"))
                    .map(|v| v * 0.001)
                    .or_else(|| args.f32_kw("amp"))
                    .unwrap_or(0.000_035);
                if det.grain_kind != GrainKind::None {
                    det.bump_amplitude = amp_m;
                }
                if let Some(g_mm) = args.f32_kw("grain_mm") {
                    if g_mm > 1e-4 {
                        det.grain_scale = 1000.0 / g_mm;
                    }
                } else if let Some(gs) = args.f32_kw("scale") {
                    det.grain_scale = gs.max(1e-3);
                }
                let tex_id =
                    if let Some(p_map) = args.str_kw("map").or_else(|| args.str_kw("disp_map")) {
                        Some(self.load_image_texture(p_map, false)?)
                    } else {
                        None
                    };
                let mapping = if let Some(tp_mm) = args.f32_kw("triplanar_mm") {
                    TextureMapping::Triplanar {
                        scale: 1000.0 / tp_mm.max(1e-3),
                    }
                } else if args.bool_kw("triplanar") == Some(true) {
                    TextureMapping::Triplanar { scale: 40.0 }
                } else {
                    TextureMapping::Uv
                };
                let mut uv_xform = UvTransform::default();
                if let Some(us) = args.f32_kw("uv_scale") {
                    uv_xform.scale = [us, us];
                }
                let edge_m = args.f32_kw("edge_mm").unwrap_or(0.65) * 0.001;
                let max_tris = args.f32_kw("max_tris").unwrap_or(200_000.0).max(100.0) as usize;
                let midlevel = args.f32_kw("midlevel").unwrap_or(0.5);
                let smooth_subdiv = args.bool_kw("smooth").unwrap_or(true);
                let vector_space = args.bool_kw("vector").unwrap_or(false);
                let tex_amp = if tex_id.is_some() { amp_m } else { 0.0 };
                self.apply_displacement_to_objects(
                    ids, edge_m, max_tris, det, tex_id, tex_amp, mapping, uv_xform,
                    midlevel, smooth_subdiv, vector_space,
                );
                Ok(())
            }
            ("place" | "ground", PipeTarget::Objects(ids)) => {
                // Compute combined world AABB of target objects
                let mut b = jolteon_ir::Aabb::EMPTY;
                for &oi in ids.iter() { b.grow_aabb(self.scene.object_bounds(oi)); }
                let mut delta = Vec3::ZERO;
                if let Some(x) = args.f32_kw("x") { delta.x = x - b.center().x; }
                if let Some(y) = args.f32_kw("y") { delta.y = y - b.center().y; }
                if let Some(z) = args.f32_kw("z").or_else(|| args.f32_pos(0)) { delta.z = z - b.min.z; }
                let tm = Mat4::from_translation(delta);
                for &oi in ids.iter() {
                    if let Some(o) = self.scene.objects.get_mut(oi) {
                        let m = tm * o.transform;
                        o.set_transform(m);
                    }
                }
                Ok(())
            }
            ("move", PipeTarget::Objects(ids)) => {
                let dx = args.f32_pos(0).or_else(|| args.f32_kw("x")).unwrap_or(0.0);
                let dy = args.f32_pos(1).or_else(|| args.f32_kw("y")).unwrap_or(0.0);
                let dz = args.f32_pos(2).or_else(|| args.f32_kw("z")).unwrap_or(0.0);
                let tm = Mat4::from_translation(Vec3::new(dx, dy, dz));
                for &oi in ids.iter() {
                    if let Some(o) = self.scene.objects.get_mut(oi) {
                        let m = tm * o.transform;
                        o.set_transform(m);
                    }
                }
                Ok(())
            }
            ("rot", PipeTarget::Objects(ids)) => {
                let rx = args.f32_pos(0).or_else(|| args.f32_kw("x")).unwrap_or(0.0);
                let ry = args.f32_pos(1).or_else(|| args.f32_kw("y")).unwrap_or(0.0);
                let rz = args.f32_pos(2).or_else(|| args.f32_kw("z")).unwrap_or(0.0);
                let rm = Mat4::from_euler_deg(rx, ry, rz);
                for &oi in ids.iter() {
                    if let Some(o) = self.scene.objects.get_mut(oi) {
                        let m = rm * o.transform;
                        o.set_transform(m);
                    }
                }
                Ok(())
            }
            ("scale", PipeTarget::Objects(ids)) => {
                let sx = args.f32_pos(0).unwrap_or(1.0);
                let sy = args.f32_pos(1).unwrap_or(sx);
                let sz = args.f32_pos(2).unwrap_or(sx);
                let sm = Mat4::from_scale(Vec3::new(sx, sy, sz));
                for &oi in ids.iter() {
                    if let Some(o) = self.scene.objects.get_mut(oi) {
                        let m = sm * o.transform;
                        o.set_transform(m);
                    }
                }
                Ok(())
            }
            ("shadow_catcher", PipeTarget::Objects(ids)) => {
                let flag = args.bool_pos(0).unwrap_or(true);
                for &oi in ids.iter() {
                    if let Some(o) = self.scene.objects.get_mut(oi) {
                        o.is_shadow_catcher = flag;
                        if flag { o.is_hero = false; }
                    }
                }
                Ok(())
            }
            ("hero", PipeTarget::Objects(ids)) => {
                let flag = args.bool_pos(0).unwrap_or(true);
                for &oi in ids.iter() {
                    if let Some(o) = self.scene.objects.get_mut(oi) { o.is_hero = flag; }
                }
                Ok(())
            }
            ("skin_detail", PipeTarget::Objects(ids)) => {
                let base_skin = args.vec3_kw("base").unwrap_or([0.46, 0.27, 0.19]);
                let lip_tint = args.vec3_kw("lip").unwrap_or([0.32, 0.12, 0.12]);
                let normal_scale = args.f32_kw("normal_scale").unwrap_or(0.95).clamp(0.0, 2.5);
                let disp_mm = args.f32_kw("displace_mm").or_else(|| args.f32_kw("disp_mm")).unwrap_or(0.0).max(0.0);
                let pore_tile = args.f32_kw("pore_tile").unwrap_or(10.0).max(1.0);
                let res = args.f32_kw("res").unwrap_or(1024.0).clamp(256.0, 2048.0) as u32;
                let seed = args.f32_kw("seed").unwrap_or(1.0) as u32;
                let left_eye = self.resolve_point_arg(&args, "left_eye");
                let right_eye = self.resolve_point_arg(&args, "right_eye");

                for &oi in ids.iter() {
                    let mesh_idx = self.scene.objects[oi].mesh_idx;
                    let xf = self.scene.objects[oi].transform;
                    let has_uvs = self.scene.meshes[mesh_idx].uvs.len() == self.scene.meshes[mesh_idx].positions.len()
                        && !self.scene.meshes[mesh_idx].uvs.is_empty();

                    let mut mat = Material::preset("human_skin");
                    mat.pbr.base_diffuse_roughness = args.f32_kw("diff_rough").unwrap_or(0.38);
                    mat.pbr.specular_weight = args.f32_kw("spec").unwrap_or(0.58);
                    mat.pbr.coat_weight = args.f32_kw("coat").unwrap_or(0.12);
                    mat.pbr.coat_roughness = args.f32_kw("coat_rough").unwrap_or(0.28);
                    mat.pbr.fuzz_weight = args.f32_kw("fuzz").unwrap_or(0.22).clamp(0.0, 1.0);
                    mat.pbr.fuzz_roughness = args.f32_kw("fuzz_rough").unwrap_or(0.56).clamp(0.05, 1.0);
                    if let Some(sss) = args.f32_kw("sss") { mat.pbr.sss_weight = sss.clamp(0.0, 1.0); }
                    if let Some(sr) = args.vec3_kw("sss_radius_mm") {
                        mat.pbr.sss_radius = [sr[0] * 0.001, sr[1] * 0.001, sr[2] * 0.001];
                    }

                    let height_tex_id = if has_uvs && left_eye.is_some() && right_eye.is_some() {
                        let mesh_clone = self.scene.meshes[mesh_idx].clone();
                        let maps = bake_facial_skin_maps(
                            &mesh_clone,
                            xf,
                            left_eye.unwrap(),
                            right_eye.unwrap(),
                            base_skin,
                            lip_tint,
                            res,
                            pore_tile,
                            seed,
                        )?;
                        let alb_id = self.scene.textures.len() as u32;
                        self.scene.textures.push(maps.albedo);
                        let mr_id = self.scene.textures.len() as u32;
                        self.scene.textures.push(maps.metallic_roughness);
                        let nrm_id = self.scene.textures.len() as u32;
                        self.scene.textures.push(maps.normal);
                        let h_id = self.scene.textures.len() as u32;
                        self.scene.textures.push(maps.height_f32);
                        mat.pbr.base_color = [1.0, 1.0, 1.0];
                        mat.pbr.specular_roughness = 1.0; // modulated by facial MR texture
                        mat.textures.base_color = Some(alb_id);
                        mat.textures.metallic_roughness = Some(mr_id);
                        mat.textures.normal = Some(nrm_id);
                        mat.textures.normal_scale = normal_scale;
                        Some(h_id)
                    } else {
                        // Fallback for meshes without UVs or eye landmarks: tileable pore normal + MR
                        let (h_tex, nrm_tex, mr_tex) = generate_skin_pore_maps(512, 1.0, 0.25, seed);
                        let mr_id = self.scene.textures.len() as u32;
                        self.scene.textures.push(mr_tex);
                        let nrm_id = self.scene.textures.len() as u32;
                        self.scene.textures.push(nrm_tex);
                        let h_id = self.scene.textures.len() as u32;
                        self.scene.textures.push(h_tex);
                        mat.pbr.base_color = base_skin;
                        mat.pbr.specular_roughness = 1.0;
                        mat.textures.metallic_roughness = Some(mr_id);
                        mat.textures.normal = Some(nrm_id);
                        mat.textures.normal_scale = normal_scale;
                        mat.textures.uv_transform.scale = [pore_tile, pore_tile];
                        Some(h_id)
                    };
                    mat.pbr.recompute_flags();
                    let mid = self.scene.add_material(mat);
                    if let Some(o) = self.scene.objects.get_mut(oi) {
                        o.material_override = Some(mid);
                    }
                    if disp_mm > 1e-4 && has_uvs {
                        if let Some(hid) = height_tex_id {
                            let edge_m = args.f32_kw("edge_mm").unwrap_or(1.8) * 0.001;
                            let max_tris = args.f32_kw("max_tris").unwrap_or(160_000.0) as usize;
                            self.apply_displacement_to_objects(
                                &[oi],
                                edge_m,
                                max_tris,
                                SurfaceDetail::default(),
                                Some(hid),
                                disp_mm * 0.001,
                                TextureMapping::Uv,
                                UvTransform::default(),
                                0.5,
                                true,
                                false,
                            );
                        }
                    }
                }
                Ok(())
            }
            ("hide", PipeTarget::Objects(ids)) => {
                self.hide_objects(ids);
                Ok(())
            }
            ("camera_visible", PipeTarget::Objects(ids)) => {
                let flag = args.bool_pos(0).unwrap_or(true);
                for &oi in ids.iter() {
                    if let Some(o) = self.scene.objects.get_mut(oi) { o.visible_camera = flag; }
                }
                Ok(())
            }
            ("aim", PipeTarget::Objects(ids)) => {
                let target_b = self.resolve_bounds(args.ident_pos(0));
                let base_c = if target_b.is_valid() { target_b.center() } else { Vec3::ZERO };
                let center = base_c + Vec3::from_array(args.vec3_kw("offset").unwrap_or([0.0; 3]));
                let az = args.f32_kw("az").unwrap_or(38.0) * (PI / 180.0);
                let el = args.f32_kw("el").unwrap_or(42.0) * (PI / 180.0);
                let dist = args.f32_kw("dist").unwrap_or((target_b.extent().len() * 1.2).max(0.25));
                let offset = Vec3::new(az.sin() * el.cos(), -az.cos() * el.cos(), el.sin()) * dist;
                let pos = center + offset;
                let n = (center - pos).try_normalize().unwrap_or(-Vec3::Z);
                let ref_up = if n.z.abs() > 0.99 { Vec3::Y } else { Vec3::Z };
                let right = ref_up.cross(n).normalize();
                let up = n.cross(right).normalize();
                let m = Mat4 {
                    cols: [
                        [right.x, right.y, right.z, 0.0],
                        [up.x, up.y, up.z, 0.0],
                        [n.x, n.y, n.z, 0.0],
                        [pos.x, pos.y, pos.z, 1.0],
                    ],
                };
                for &oi in ids.iter() {
                    if let Some(o) = self.scene.objects.get_mut(oi) {
                        o.set_transform(m);
                    }
                }
                Ok(())
            }
            ("decal", PipeTarget::Objects(ids)) => {
                let hint_obj = ids.first().copied();
                self.apply_decal_call(&args, hint_obj)?;
                Ok(())
            }
            ("aim", PipeTarget::Light(li)) => {
                let target_b = self.resolve_bounds(args.ident_pos(0));
                let base_c = if target_b.is_valid() { target_b.center() } else { Vec3::ZERO };
                let center = base_c + Vec3::from_array(args.vec3_kw("offset").unwrap_or([0.0; 3]));
                let az = args.f32_kw("az").unwrap_or(38.0) * (PI / 180.0);
                let el = args.f32_kw("el").unwrap_or(42.0) * (PI / 180.0);
                let dist = args.f32_kw("dist").unwrap_or((target_b.extent().len() * 2.2).max(4.0));
                let offset = Vec3::new(az.sin() * el.cos(), -az.cos() * el.cos(), el.sin()) * dist;
                if let Some(light) = self.scene.lights.get_mut(*li) {
                    light.pos = center + offset;
                    light.dir = (center - light.pos).normalize();
                    if matches!(light.kind, LightKind::Sun { .. }) {
                        light.dir = (-offset).normalize();
                    }
                }
                Ok(())
            }
            ("group", PipeTarget::Light(li)) => {
                let gname = args
                    .str_pos(0)
                    .or_else(|| args.ident_pos(0))
                    .or_else(|| args.str_kw("name"))
                    .ok_or_else(|| "group() requires a light group name".to_string())?;
                if let Some(light) = self.scene.lights.get_mut(*li) {
                    light.group = Some(gname.to_string());
                }
                Ok(())
            }
            ("link" | "exclude" | "shadow_link" | "shadow_exclude", PipeTarget::Light(li)) => {
                let targets = self.resolve_link_targets(&args)?;
                if targets.is_empty() {
                    return Err(format!("{fname}() matched no scene objects"));
                }
                let is_shadow = fname.starts_with("shadow_");
                let is_exclude = fname.ends_with("exclude");
                let mut mask = 0u32;
                for oi in targets {
                    let bit = if is_shadow {
                        self.ensure_obj_shadow_bit(oi)
                    } else {
                        self.ensure_obj_link_bit(oi)
                    };
                    mask |= 1u32 << bit;
                }
                if let Some(light) = self.scene.lights.get_mut(*li) {
                    let dst = if is_shadow { &mut light.shadow_link_mask } else { &mut light.light_link_mask };
                    if is_exclude {
                        *dst &= !mask;
                    } else if *dst == u32::MAX {
                        *dst = mask;
                    } else {
                        *dst |= mask;
                    }
                }
                Ok(())
            }
            ("frame", PipeTarget::Camera) => {
                let target_b = self.resolve_bounds(args.ident_pos(0));
                let fill = args.f32_kw("fill").unwrap_or(0.72);
                let az = args.f32_kw("az").unwrap_or(32.0);
                let el = args.f32_kw("el").unwrap_or(22.0);
                let aspect = self.config.width as f32 / self.config.height.max(1) as f32;
                self.scene.camera.frame_aabb(target_b, fill, az, el, aspect);
                if let Some(focus_target) = args.str_kw("focus_on") {
                    self.focus_camera_on(focus_target, args.f32_kw("focus_offset").unwrap_or(0.0))?;
                }
                Ok(())
            }
            ("focus_on" | "focus", PipeTarget::Camera) => {
                let target_name = args
                    .ident_pos(0)
                    .or_else(|| args.str_kw("target"))
                    .ok_or_else(|| "focus_on() requires a target object or variable name".to_string())?;
                let offset = args.f32_kw("offset").unwrap_or(0.0);
                self.focus_camera_on(target_name, offset)?;
                Ok(())
            }
            _ => Err(format!("pipe stage '{fname}' not applicable to target")),
        }
    }

    fn resolve_link_targets(&self, args: &CallArgs) -> Result<Vec<usize>, String> {
        let mut out = Vec::new();
        let mut resolve_one = |name: &str| {
            if let Some(ids) = self.vars.get(name) {
                for &oi in ids {
                    if !out.contains(&oi) { out.push(oi); }
                }
                return;
            }
            for (oi, o) in self.scene.objects.iter().enumerate() {
                if o.name == name || o.name.ends_with(&format!("_{name}")) {
                    if !out.contains(&oi) { out.push(oi); }
                }
            }
        };
        for v in &args.pos {
            match v {
                ArgVal::Ident(s) | ArgVal::Str(s) => {
                    for tok in s.split(',').map(str::trim).filter(|t| !t.is_empty()) {
                        resolve_one(tok);
                    }
                }
                _ => {}
            }
        }
        if let Some(s) = args.str_kw("targets").or_else(|| args.str_kw("objs")) {
            for tok in s.split(',').map(str::trim).filter(|t| !t.is_empty()) {
                resolve_one(tok);
            }
        }
        Ok(out)
    }

    fn ensure_obj_link_bit(&mut self, oi: usize) -> u8 {
        if let Some(&b) = self.obj_link_bit.get(&oi) {
            return b;
        }
        let b = self.next_link_bit.min(31);
        if self.next_link_bit < 31 {
            self.next_link_bit += 1;
        } else {
            self.warnings.push("light linking: >31 distinct linked objects; sharing bit 31".into());
        }
        self.obj_link_bit.insert(oi, b);
        if let Some(o) = self.scene.objects.get_mut(oi) {
            o.light_link_bits = 1u32 << b;
        }
        b
    }

    fn ensure_obj_shadow_bit(&mut self, oi: usize) -> u8 {
        if let Some(&b) = self.obj_shadow_bit.get(&oi) {
            return b;
        }
        let b = self.next_shadow_bit.min(31);
        if self.next_shadow_bit < 31 {
            self.next_shadow_bit += 1;
        } else {
            self.warnings.push("shadow linking: >31 distinct linked objects; sharing bit 31".into());
        }
        self.obj_shadow_bit.insert(oi, b);
        if let Some(o) = self.scene.objects.get_mut(oi) {
            o.shadow_link_bits = 1u32 << b;
        }
        b
    }

    fn focus_camera_on(&mut self, name: &str, offset_m: f32) -> Result<(), String> {
        let b = self.resolve_bounds(Some(name));
        if !b.is_valid() {
            return Err(format!("focus_on: unknown target '{name}'"));
        }
        let (_, _, cam_fwd) = self.scene.camera.basis();
        let proj = (b.center() - self.scene.camera.pos).dot(cam_fwd) + offset_m;
        self.scene.camera.focus_distance = proj.max(0.003);
        Ok(())
    }

    fn load_image_texture(&mut self, rel_path: &str, is_srgb: bool) -> Result<u32, String> {
        let key = format!("{rel_path}#srgb={is_srgb}");
        if let Some((idx, _)) = self
            .scene
            .textures
            .iter()
            .enumerate()
            .find(|(_, t)| t.name == key)
        {
            return Ok(idx as u32);
        }
        #[cfg(not(target_arch = "wasm32"))]
        {
            let p = std::path::Path::new(rel_path);
            let full = if p.is_absolute() {
                p.to_path_buf()
            } else {
                self.base_dir
                    .as_deref()
                    .unwrap_or(std::path::Path::new("."))
                    .join(p)
            };
            let bytes = std::fs::read(&full)
                .map_err(|e| format!("read texture '{}': {e}", full.display()))?;
            let tex = decode_image_texture(&key, &bytes, is_srgb)
                .map_err(|e| format!("decode texture '{}': {e}", full.display()))?;
            let tid = self.scene.textures.len() as u32;
            self.scene.textures.push(tex);
            Ok(tid)
        }
        #[cfg(target_arch = "wasm32")]
        {
            let _ = (rel_path, is_srgb);
            Err("external file textures require a native filesystem".into())
        }
    }

    #[allow(clippy::too_many_arguments)]
    fn apply_displacement_to_objects(
        &mut self,
        ids: &[usize],
        max_edge_m: f32,
        max_tris: usize,
        detail: SurfaceDetail,
        tex_id: Option<u32>,
        tex_amplitude_m: f32,
        mapping: TextureMapping,
        uv_transform: UvTransform,
        midlevel: f32,
        smooth_subdiv: bool,
        vector_space: bool,
    ) {
        let tex_clone = tex_id.and_then(|id| self.scene.textures.get(id as usize).cloned());
        for &oi in ids {
            let Some(old_mesh_idx) = self.scene.objects.get(oi).map(|o| o.mesh_idx) else {
                continue;
            };
            let world_from_local = self.scene.objects[oi].transform;
            let mut new_mesh = (*self.scene.meshes[old_mesh_idx]).clone();
            let spec = DisplaceSpec {
                max_edge_m,
                max_tris,
                world_from_local,
                detail,
                height_tex: tex_clone.as_ref(),
                tex_amplitude_m,
                mapping,
                uv_transform,
                midlevel,
                smooth_subdiv,
                vector_space,
            };
            new_mesh.displace_crack_free(&spec);
            let new_idx = self.scene.add_displaced_mesh_from(old_mesh_idx, new_mesh);
            self.scene.objects[oi].mesh_idx = new_idx;
        }
    }

    fn apply_decal_call(
        &mut self,
        args: &CallArgs,
        piped_obj_idx: Option<usize>,
    ) -> Result<(), String> {
        let anchor_name = args
            .str_pos(0)
            .or_else(|| args.ident_pos(0))
            .or_else(|| args.str_kw("anchor"))
            .or_else(|| args.str_kw("name"))
            .ok_or_else(|| "decal() requires an anchor name as first argument".to_string())?
            .to_string();
        let map_path = args
            .str_kw("map")
            .or_else(|| args.str_pos(1))
            .ok_or_else(|| format!("decal('{anchor_name}'): missing map=\"path.png\""))?;
        let tex_id = self.load_image_texture(map_path, true)?;

        if let Some(at) = args.vec3_kw("at") {
            let sz = if let Some(s3) = args.vec3_kw("size") {
                Vec3::from_array(s3)
            } else if let Some(s2) = args.vec2_kw("size") {
                Vec3::new(s2[0], s2[1], 0.002)
            } else {
                return Err(format!(
                    "decal('{anchor_name}'): inline at=(...) also requires size=(w, h[, d])"
                ));
            };
            let normal = args
                .vec3_kw("normal")
                .map(Vec3::from_array)
                .unwrap_or(Vec3::Z)
                .try_normalize()
                .ok_or_else(|| format!("decal('{anchor_name}'): zero normal"))?;
            let up_hint = args
                .vec3_kw("up")
                .map(Vec3::from_array)
                .unwrap_or_else(|| if normal.z.abs() < 0.99 { Vec3::Z } else { Vec3::Y });
            let right = up_hint
                .cross(normal)
                .try_normalize()
                .ok_or_else(|| format!("decal('{anchor_name}'): up parallel to normal"))?;
            let up = normal.cross(right).normalize();
            let target_part = args.str_kw("part").map(ToString::to_string).or_else(|| {
                piped_obj_idx.and_then(|oi| self.scene.objects.get(oi).map(|o| o.name.clone()))
            });
            let bind_obj_idx = piped_obj_idx.or_else(|| {
                target_part
                    .as_deref()
                    .and_then(|n| self.scene.find_object(n))
            });
            let bind_world_from_local = bind_obj_idx
                .and_then(|oi| self.scene.objects.get(oi).map(|o| o.transform))
                .unwrap_or(Mat4::IDENTITY);
            let inline_preset = args
                .str_kw("preset")
                .or_else(|| args.str_kw("mode"))
                .and_then(DecalPreset::from_str_opt)
                .unwrap_or(DecalPreset::Silkscreen);
            let anc = DecalAnchor {
                name: anchor_name.clone(),
                target_part,
                bind_obj_idx,
                bind_world_from_local,
                origin: Vec3::from_array(at),
                right,
                up,
                normal,
                size: sz,
                default_preset: inline_preset,
            };
            if let Some(ex) = self
                .scene
                .decal_anchors
                .iter_mut()
                .find(|a| a.name == anchor_name)
            {
                *ex = anc;
            } else {
                self.scene.decal_anchors.push(anc);
            }
        }

        let Some(anchor_idx) = self
            .scene
            .decal_anchors
            .iter()
            .position(|a| a.name == anchor_name)
        else {
            let known: Vec<&str> = self
                .scene
                .decal_anchors
                .iter()
                .map(|a| a.name.as_str())
                .collect();
            return Err(format!(
                "decal: unknown anchor '{anchor_name}' (available anchors: {:?})",
                known
            ));
        };
        if let Some(oi) = piped_obj_idx {
            if let Some(anc) = self.scene.decal_anchors.get_mut(anchor_idx) {
                anc.bind_obj_idx = Some(oi);
                anc.bind_world_from_local = self.scene.objects[oi].transform;
            }
        }
        let default_preset = self.scene.decal_anchors[anchor_idx].default_preset;
        let preset = match args.str_kw("preset").or_else(|| args.str_kw("mode")) {
            Some(s) => DecalPreset::from_str_opt(s).ok_or_else(|| {
                format!("decal('{anchor_name}'): unknown preset '{s}' (expected foil_sticker or silkscreen)")
            })?,
            None => default_preset,
        };

        let (def_thick_mm, def_crinkle, def_rough) = match preset {
            DecalPreset::FoilSticker => (0.085, 0.45, 0.30),
            DecalPreset::Silkscreen => (0.0, 0.0, 0.44),
        };
        let layer = DecalLayer {
            anchor_name: anchor_name.clone(),
            anchor_idx,
            texture_id: tex_id,
            preset,
            opacity: args.f32_kw("opacity").unwrap_or(1.0).clamp(0.0, 1.0),
            thickness_m: (args.f32_kw("thickness_mm").unwrap_or(def_thick_mm) * 0.001).max(0.0),
            crinkle: args.f32_kw("crinkle").unwrap_or(def_crinkle).clamp(0.0, 2.0),
            peel: args.f32_kw("peel").unwrap_or(0.0).clamp(0.0, 2.0),
            scuff: args.f32_kw("scuff").unwrap_or(0.0).clamp(0.0, 2.0),
            roughness: args.f32_kw("rough").unwrap_or(def_rough).clamp(0.03, 1.0),
        };
        if let Some(ex) = self
            .scene
            .decals
            .iter_mut()
            .find(|d| d.anchor_name == anchor_name)
        {
            *ex = layer;
        } else {
            self.scene.decals.push(layer);
        }
        Ok(())
    }

    fn resolve_objects_by_name(&self, name: &str) -> Vec<usize> {
        if let Some(ids) = self.vars.get(name) {
            return ids.clone();
        }
        if let Some(oi) = self.scene.find_object(name) {
            return vec![oi];
        }
        Vec::new()
    }

    fn resolve_first_object(&self, name: &str) -> Option<usize> {
        self.resolve_objects_by_name(name).into_iter().next()
    }

    fn resolve_obj_sphere(&self, name: &str) -> Option<(Vec3, f32, Vec<usize>)> {
        let ids = self.resolve_objects_by_name(name);
        if ids.is_empty() {
            return None;
        }
        let mut b = jolteon_ir::Aabb::EMPTY;
        for &oi in &ids {
            b.grow_aabb(self.scene.object_bounds(oi));
        }
        if !b.is_valid() {
            return None;
        }
        let ext = b.extent();
        let rad = 0.5 * ext.x.max(ext.y).max(ext.z);
        Some((b.center(), rad, ids))
    }

    fn resolve_point_arg(&self, args: &CallArgs, key: &str) -> Option<Vec3> {
        if let Some(v) = args.vec3_kw(key) {
            return Some(Vec3::from_array(v));
        }
        if let Some(name) = args.str_kw(key) {
            if let Some((c, _, _)) = self.resolve_obj_sphere(name) {
                return Some(c);
            }
        }
        None
    }

    fn hide_objects(&mut self, ids: &[usize]) {
        for &oi in ids {
            let center = self.scene.object_bounds(oi).center();
            if let Some(o) = self.scene.objects.get_mut(oi) {
                o.visible_camera = false;
                o.casts_shadow = false;
                o.is_hero = false;
                o.set_transform(Mat4 {
                    cols: [
                        [0.0, 0.0, 0.0, 0.0],
                        [0.0, 0.0, 0.0, 0.0],
                        [0.0, 0.0, 0.0, 0.0],
                        [center.x, center.y, center.z, 1.0],
                    ],
                });
            }
        }
    }

    fn resolve_bounds(&self, ident: Option<&str>) -> jolteon_ir::Aabb {
        if let Some(name) = ident {
            if let Some(ids) = self.vars.get(name) {
                let mut b = jolteon_ir::Aabb::EMPTY;
                for &oi in ids {
                    let o = &self.scene.objects[oi];
                    if !o.is_collision_hull && o.lod_level == self.config.lod_level {
                        b.grow_aabb(self.scene.object_bounds(oi));
                    }
                }
                if b.is_valid() { return b; }
            }
            if let Some(oi) = self.scene.find_object(name) {
                return self.scene.object_bounds(oi);
            }
        }
        self.scene.hero_bounds(self.config.include_collision_hulls, self.config.lod_level)
    }
}

enum PipeTarget {
    None,
    Objects(Vec<usize>),
    Light(usize),
    Camera,
}

// ─────────────────────────────────────────────────────────────────────────────
// Lightweight Zero-Dep DSL Parser Helpers
// ─────────────────────────────────────────────────────────────────────────────

fn parse_grain_kind(s: &str) -> Result<GrainKind, String> {
    match s.trim().to_ascii_lowercase().as_str() {
        "none" | "off" | "smooth" => Ok(GrainKind::None),
        "cast_stipple" | "stipple" | "cast" | "edm" | "polymer" => Ok(GrainKind::CastStipple),
        "bead_blast" | "bead" | "anodized" | "matte_metal" => Ok(GrainKind::BeadBlast),
        "foil_crinkle" | "crinkle" | "foil" | "sticker" => Ok(GrainKind::FoilCrinkle),
        other => Err(format!(
            "unknown finish '{other}' (expected cast_stipple, bead_blast, foil_crinkle, or none)"
        )),
    }
}

fn parse_wear_substrate(s: &str) -> Result<WearSubstrate, String> {
    match s.trim().to_ascii_lowercase().as_str() {
        "auto" => Ok(WearSubstrate::Auto),
        "metal" | "alloy" | "aluminum" | "steel" | "anodized" => Ok(WearSubstrate::Metal),
        "polymer" | "dielectric" | "plastic" | "composite" => Ok(WearSubstrate::Dielectric),
        other => Err(format!(
            "unknown substrate '{other}' (expected auto, metal, or polymer)"
        )),
    }
}

fn merge_multiline_statements(code: &str) -> Vec<String> {
    let mut out: Vec<String> = Vec::new();
    for raw_line in code.lines() {
        let line = raw_line.split('#').next().unwrap_or("").trim();
        if line.is_empty() { continue; }
        if (line.starts_with('|') || line.starts_with('+')) && !out.is_empty() {
            let last = out.last_mut().unwrap();
            last.push(' ');
            last.push_str(line);
        } else {
            out.push(line.to_string());
        }
    }
    out
}

fn split_assignment(s: &str) -> Option<(&str, &str)> {
    let mut depth = 0i32;
    let mut in_str = false;
    for (i, ch) in s.char_indices() {
        match ch {
            '"' => in_str = !in_str,
            '(' | '[' if !in_str => depth += 1,
            ')' | ']' if !in_str => depth -= 1,
            '=' if !in_str && depth == 0 => {
                let lhs = s[..i].trim();
                if !lhs.is_empty() && lhs.chars().all(|c| c.is_ascii_alphanumeric() || c == '_') {
                    return Some((lhs, &s[i + 1..]));
                }
                return None;
            }
            _ => {}
        }
    }
    None
}

fn split_top_level(s: &str, delim: char) -> Vec<&str> {
    let mut out = Vec::new();
    let mut depth = 0i32;
    let mut in_str = false;
    let mut start = 0usize;
    for (i, ch) in s.char_indices() {
        match ch {
            '"' => in_str = !in_str,
            '(' | '[' if !in_str => depth += 1,
            ')' | ']' if !in_str => depth -= 1,
            c if c == delim && !in_str && depth == 0 => {
                out.push(&s[start..i]);
                start = i + c.len_utf8();
            }
            _ => {}
        }
    }
    out.push(&s[start..]);
    out
}

#[derive(Clone, Debug)]
enum ArgVal {
    Str(String),
    Num(f32),
    Bool(bool),
    Ident(String),
    Tuple(Vec<f32>),
}

struct CallArgs {
    pos: Vec<ArgVal>,
    kw: BTreeMap<String, ArgVal>,
}

impl CallArgs {
    fn str_pos(&self, i: usize) -> Option<&str> {
        match self.pos.get(i)? { ArgVal::Str(s) => Some(s), _ => None }
    }
    fn ident_pos(&self, i: usize) -> Option<&str> {
        match self.pos.get(i)? { ArgVal::Ident(s) | ArgVal::Str(s) => Some(s), _ => None }
    }
    fn f32_pos(&self, i: usize) -> Option<f32> {
        match self.pos.get(i)? { ArgVal::Num(n) => Some(*n), _ => None }
    }
    fn bool_pos(&self, i: usize) -> Option<bool> {
        match self.pos.get(i)? { ArgVal::Bool(b) => Some(*b), _ => None }
    }
    fn str_kw(&self, k: &str) -> Option<&str> {
        match self.kw.get(k)? { ArgVal::Str(s) | ArgVal::Ident(s) => Some(s), _ => None }
    }
    fn f32_kw(&self, k: &str) -> Option<f32> {
        match self.kw.get(k)? { ArgVal::Num(n) => Some(*n), _ => None }
    }
    fn bool_kw(&self, k: &str) -> Option<bool> {
        match self.kw.get(k)? { ArgVal::Bool(b) => Some(*b), _ => None }
    }
    fn vec2_kw(&self, k: &str) -> Option<[f32; 2]> {
        match self.kw.get(k)? { ArgVal::Tuple(v) if v.len() >= 2 => Some([v[0], v[1]]), _ => None }
    }
    fn vec3_kw(&self, k: &str) -> Option<[f32; 3]> {
        match self.kw.get(k)? { ArgVal::Tuple(v) if v.len() >= 3 => Some([v[0], v[1], v[2]]), _ => None }
    }
}

fn parse_call(s: &str) -> Result<(&str, CallArgs), String> {
    let s = s.trim();
    let Some(lp) = s.find('(') else { return Err(format!("expected call 'name(...)', got '{s}'")); };
    if !s.ends_with(')') { return Err(format!("missing closing ')' in '{s}'")); }
    let fname = s[..lp].trim();
    let inner = s[lp + 1..s.len() - 1].trim();
    let mut pos = Vec::new();
    let mut kw = BTreeMap::new();
    if !inner.is_empty() {
        for raw_arg in split_top_level(inner, ',') {
            let a = raw_arg.trim();
            if a.is_empty() { continue; }
            if let Some((k, v)) = split_assignment(a) {
                kw.insert(k.trim().to_string(), parse_val(v.trim())?);
            } else {
                pos.push(parse_val(a)?);
            }
        }
    }
    Ok((fname, CallArgs { pos, kw }))
}

fn parse_val(s: &str) -> Result<ArgVal, String> {
    if s.starts_with('"') && s.ends_with('"') && s.len() >= 2 {
        return Ok(ArgVal::Str(s[1..s.len() - 1].to_string()));
    }
    if s == "true" { return Ok(ArgVal::Bool(true)); }
    if s == "false" { return Ok(ArgVal::Bool(false)); }
    if (s.starts_with('(') && s.ends_with(')')) || (s.starts_with('[') && s.ends_with(']')) {
        let inner = &s[1..s.len() - 1];
        let mut nums = Vec::new();
        for part in inner.split(',') {
            let p = part.trim();
            if !p.is_empty() {
                nums.push(p.parse::<f32>().map_err(|_| format!("bad tuple number '{p}'"))?);
            }
        }
        return Ok(ArgVal::Tuple(nums));
    }
    if let Ok(n) = s.parse::<f32>() {
        return Ok(ArgVal::Num(n));
    }
    Ok(ArgVal::Ident(s.to_string()))
}

/// Apply one photometric unit (`lumens=`, `cd=`, `lux=`) to a light, rejecting conflicting
/// intensity units. `allowed` lists the intensity keywords this light accepts, in that order.
fn apply_photometric(light: &mut Light, args: &CallArgs, allowed: &[&str]) -> Result<(), String> {
    const UNITS: [&str; 5] = ["power", "ev", "lumens", "cd", "lux"];
    let given: Vec<&str> = UNITS.iter().copied().filter(|k| args.kw.contains_key(*k)).collect();
    if let Some(bad) = given.iter().find(|k| !allowed.contains(k)) {
        return Err(format!("'{}' does not accept {bad}= (use one of {})", light.name,
            allowed.iter().map(|k| format!("{k}=")).collect::<Vec<_>>().join(", ")));
    }
    if given.len() > 1 {
        return Err(format!("'{}' sets {} together; choose one intensity unit",
            light.name, given.iter().map(|k| format!("{k}=")).collect::<Vec<_>>().join(" and ")));
    }
    let value = |k: &str| -> Result<Option<f32>, String> {
        match args.kw.get(k) {
            None => Ok(None),
            Some(ArgVal::Num(v)) if v.is_finite() && *v >= 0.0 => Ok(Some(*v)),
            Some(_) => Err(format!("{k}= must be a finite nonnegative number")),
        }
    };
    if let Some(lm) = value("lumens")? { light.set_lumens(lm); }
    if let Some(cd) = value("cd")? { light.set_candela(cd); }
    if let Some(lx) = value("lux")? { light.set_lux(lx); }
    Ok(())
}
