//! Zero-dependency Scene Loaders (`.glb`, `.obj`, `.stl`, `.usda`) with first-class Forma & Hullyeah interop:
//! - glTF 2.0 `.glb`: full PBR + KHR extensions (`ior`, `transmission`, `volume`, `clearcoat`, `specular`,
//!   `emissive_strength`, `sheen`, `anisotropy`, `iridescence`, `unlit`, `texture_transform`, `lights_punctual`),
//!   embedded PNG texture decoding, vertex `TANGENT` (Hullyeah normal maps), auto-flagging `UCX_*` collision hulls
//!   & `*_LOD1`/`*_LOD2` LOD meshes, Y-up -> Z-up transform.
//! - Wavefront `.obj`, Binary & ASCII `.stl`, Minimal OpenUSD `.usda`.

use crate::encode::decode_png_rgba;
use crate::jpeg::decode_jpeg_rgba;
use jolteon_ir::{
    CameraProjection, Light, Mat4, Material, MaterialTextures, Mesh, OpenPbrParams, Scene,
    SceneObject, Texture2D, UvTransform, Vec2, Vec3, LOBE_ALPHA_BLEND, LOBE_ALPHA_MASK,
    LOBE_DOUBLE_SIDED, LOBE_UNLIT,
};
use std::collections::BTreeMap;

/// Auto-classify Hullyeah / Unreal collision hull names (`UCX_*`, `UBX_*`, `USP_*`, `UCP_*`).
pub fn is_collision_hull_name(name: &str) -> bool {
    let u = name.to_ascii_uppercase();
    u.starts_with("UCX_") || u.starts_with("UBX_") || u.starts_with("USP_") || u.starts_with("UCP_")
}

/// Auto-detect LOD level from node/mesh name (`*_LOD1`, `*_LOD2`, or bare `LOD1`/`LOD2` in Hullyeah `.usda`).
pub fn detect_lod_level(name: &str) -> u8 {
    let u = name.to_ascii_uppercase();
    if let Some(pos) = u.rfind("_LOD") {
        if let Ok(n) = u[pos + 4..].trim_matches(|c: char| !c.is_ascii_digit()).parse::<u8>() {
            return n;
        }
    }
    if let Some(rest) = u.strip_prefix("LOD") {
        if !rest.is_empty() && rest.chars().all(|c| c.is_ascii_digit()) {
            if let Ok(n) = rest.parse::<u8>() {
                return n;
            }
        }
    }
    0
}

/// Auto-detect and decode PNG or baseline JPEG bytes into `(width, height, rgba8)`.
pub fn decode_image_rgba(bytes: &[u8]) -> Result<(u32, u32, Vec<u8>), String> {
    if bytes.len() >= 8 && &bytes[0..8] == b"\x89PNG\r\n\x1a\n" {
        decode_png_rgba(bytes)
    } else if bytes.len() >= 2 && bytes[0] == 0xFF && bytes[1] == 0xD8 {
        decode_jpeg_rgba(bytes)
    } else {
        Err("image: unsupported format (expected PNG or baseline JPEG)".into())
    }
}

/// Dispatch loader by extension (`.glb`, `.gltf`, `.obj`, `.stl`, `.usda`, `.blend`).
pub fn load_scene_bytes(scene: &mut Scene, bytes: &[u8], ext: &str, alias: &str) -> Result<Vec<usize>, String> {
    if scene.meshes.is_empty() && scene.objects.is_empty() && scene.textures.is_empty() {
        let mut fresh = Scene::default();
        let objects = decode_scene_bytes(&mut fresh, bytes, ext, alias)?;
        fresh.env = scene.env.clone();
        *scene = fresh;
        return Ok(objects);
    }
    let mut candidate = scene.clone();
    let objects = decode_scene_bytes(&mut candidate, bytes, ext, alias)?;
    *scene = candidate;
    Ok(objects)
}

fn decode_scene_bytes(scene: &mut Scene, bytes: &[u8], ext: &str, alias: &str) -> Result<Vec<usize>, String> {
    match ext.to_ascii_lowercase().as_str() {
        "glb" => load_glb(scene, bytes, alias),
        "gltf" => {
            if bytes.starts_with(b"glTF") {
                load_glb(scene, bytes, alias)
            } else {
                load_gltf_bytes(scene, bytes, None, alias)
            }
        }
        "obj" => load_obj(scene, bytes, alias),
        "stl" => load_stl(scene, bytes, alias),
        "usda" => load_usda(scene, bytes, alias),
        "blend" => crate::blend::load_blend_sdna(scene, bytes, alias),
        other => Err(format!("unsupported format '.{other}' (expected .glb, .gltf, .obj, .stl, .usda, .blend)")),
    }
}

/// Load a scene from a filesystem path (streams `.glb` chunks directly from disk without buffering the
/// entire file in RAM; supports `.gltf` with external `.bin`/`.jpg`/`.png` resources!).
#[cfg(not(target_arch = "wasm32"))]
pub fn load_scene_path(scene: &mut Scene, path: &std::path::Path, alias: &str) -> Result<Vec<usize>, String> {
    if scene.meshes.is_empty() && scene.objects.is_empty() && scene.textures.is_empty() {
        let mut fresh = Scene::default();
        fresh.env = scene.env.clone();
        let objects = decode_scene_path(&mut fresh, path, alias)?;
        *scene = fresh;
        return Ok(objects);
    }
    let mut candidate = scene.clone();
    let objects = decode_scene_path(&mut candidate, path, alias)?;
    *scene = candidate;
    Ok(objects)
}

#[cfg(not(target_arch = "wasm32"))]
fn decode_scene_path(scene: &mut Scene, path: &std::path::Path, alias: &str) -> Result<Vec<usize>, String> {
    let ext = path.extension().and_then(|s| s.to_str()).unwrap_or("glb").to_ascii_lowercase();
    if ext == "blend" && crate::blender_bridge::available() {
        return crate::blender_bridge::load(scene, path, alias);
    }
    if ext == "glb" {
        return load_glb_file(scene, path, alias);
    }
    let bytes = std::fs::read(path).map_err(|e| format!("read '{}': {e}", path.display()))?;
    if ext == "gltf" && !bytes.starts_with(b"glTF") {
        load_gltf_bytes(scene, &bytes, path.parent(), alias)
    } else {
        decode_scene_bytes(scene, &bytes, &ext, alias)
    }
}

// ─────────────────────────────────────────────────────────────────────────────
// Minimal Zero-Dep JSON Parser (for glTF 2.0 `.glb`)
// ─────────────────────────────────────────────────────────────────────────────

#[derive(Clone, Debug)]
pub enum JVal {
    Null,
    Bool(bool),
    Num(f64),
    Str(String),
    Arr(Vec<JVal>),
    Obj(BTreeMap<String, JVal>),
}

impl JVal {
    pub fn get(&self, k: &str) -> Option<&JVal> {
        match self { JVal::Obj(m) => m.get(k), _ => None }
    }
    pub fn as_str(&self) -> Option<&str> { match self { JVal::Str(s) => Some(s), _ => None } }
    pub fn as_f32(&self) -> Option<f32> { match self { JVal::Num(n) => Some(*n as f32), _ => None } }
    pub fn as_usize(&self) -> Option<usize> { match self { JVal::Num(n) => Some(*n as usize), _ => None } }
    pub fn as_bool(&self) -> Option<bool> { match self { JVal::Bool(b) => Some(*b), _ => None } }
    pub fn as_arr(&self) -> Option<&[JVal]> { match self { JVal::Arr(a) => Some(a), _ => None } }
    pub fn as_vec3(&self) -> Option<[f32; 3]> {
        let a = self.as_arr()?;
        if a.len() >= 3 {
            Some([a[0].as_f32()?, a[1].as_f32()?, a[2].as_f32()?])
        } else { None }
    }
}

pub fn parse_json(src: &str) -> Result<JVal, String> {
    let b = src.as_bytes();
    let mut i = 0usize;
    let v = j_val(b, &mut i)?;
    Ok(v)
}

fn j_ws(b: &[u8], i: &mut usize) {
    while *i < b.len() && matches!(b[*i], b' ' | b'\t' | b'\r' | b'\n') { *i += 1; }
}

fn j_str(b: &[u8], i: &mut usize) -> Result<String, String> {
    if *i >= b.len() || b[*i] != b'"' { return Err("json: expected string".into()); }
    *i += 1;
    let mut s = String::new();
    while *i < b.len() {
        let c = b[*i];
        *i += 1;
        if c == b'"' { return Ok(s); }
        if c == b'\\' && *i < b.len() {
            let e = b[*i]; *i += 1;
            match e {
                b'"' => s.push('"'), b'\\' => s.push('\\'), b'/' => s.push('/'),
                b'n' => s.push('\n'), b'r' => s.push('\r'), b't' => s.push('\t'),
                b'u' if *i + 4 <= b.len() => {
                    if let Ok(hex) = std::str::from_utf8(&b[*i..*i + 4]) {
                        if let Ok(cp) = u32::from_str_radix(hex, 16) {
                            if let Some(ch) = char::from_u32(cp) { s.push(ch); }
                        }
                    }
                    *i += 4;
                }
                _ => s.push(e as char),
            }
        } else {
            s.push(c as char);
        }
    }
    Err("json: unterminated string".into())
}

fn j_val(b: &[u8], i: &mut usize) -> Result<JVal, String> {
    j_ws(b, i);
    if *i >= b.len() { return Err("json: unexpected EOF".into()); }
    match b[*i] {
        b'"' => Ok(JVal::Str(j_str(b, i)?)),
        b'{' => {
            *i += 1;
            let mut m = BTreeMap::new();
            j_ws(b, i);
            if *i < b.len() && b[*i] == b'}' { *i += 1; return Ok(JVal::Obj(m)); }
            loop {
                j_ws(b, i);
                let k = j_str(b, i)?;
                j_ws(b, i);
                if *i >= b.len() || b[*i] != b':' { return Err("json: expected ':'".into()); }
                *i += 1;
                let v = j_val(b, i)?;
                m.insert(k, v);
                j_ws(b, i);
                if *i < b.len() && b[*i] == b',' { *i += 1; continue; }
                if *i < b.len() && b[*i] == b'}' { *i += 1; break; }
                return Err("json: expected ',' or '}'".into());
            }
            Ok(JVal::Obj(m))
        }
        b'[' => {
            *i += 1;
            let mut a = Vec::new();
            j_ws(b, i);
            if *i < b.len() && b[*i] == b']' { *i += 1; return Ok(JVal::Arr(a)); }
            loop {
                a.push(j_val(b, i)?);
                j_ws(b, i);
                if *i < b.len() && b[*i] == b',' { *i += 1; continue; }
                if *i < b.len() && b[*i] == b']' { *i += 1; break; }
                return Err("json: expected ',' or ']'".into());
            }
            Ok(JVal::Arr(a))
        }
        b't' if b[*i..].starts_with(b"true") => { *i += 4; Ok(JVal::Bool(true)) }
        b'f' if b[*i..].starts_with(b"false") => { *i += 5; Ok(JVal::Bool(false)) }
        b'n' if b[*i..].starts_with(b"null") => { *i += 4; Ok(JVal::Null) }
        _ => {
            let start = *i;
            while *i < b.len() && matches!(b[*i], b'-' | b'+' | b'.' | b'e' | b'E' | b'0'..=b'9') {
                *i += 1;
            }
            let s = std::str::from_utf8(&b[start..*i]).map_err(|_| "json: utf8 num")?;
            let n: f64 = s.parse().map_err(|_| format!("json: bad number '{s}'"))?;
            Ok(JVal::Num(n))
        }
    }
}

// ─────────────────────────────────────────────────────────────────────────────
// glTF 2.0 `.glb` Loader (Forma + Hullyeah + Standard glTF 2.0 KHR)
// ─────────────────────────────────────────────────────────────────────────────

fn decode_base64_data_uri(uri: &str) -> Option<Vec<u8>> {
    let (_, payload) = uri.split_once(";base64,")?;
    let mut out = Vec::with_capacity((payload.len() * 3) / 4);
    let mut acc = 0u32;
    let mut bits = 0u32;
    for b in payload.bytes() {
        let v = match b {
            b'A'..=b'Z' => (b - b'A') as u32,
            b'a'..=b'z' => (b - b'a' + 26) as u32,
            b'0'..=b'9' => (b - b'0' + 52) as u32,
            b'+' => 62,
            b'/' => 63,
            b'=' => break,
            _ => continue,
        };
        acc = (acc << 6) | v;
        bits += 6;
        if bits >= 8 {
            bits -= 8;
            out.push(((acc >> bits) & 0xFF) as u8);
        }
    }
    Some(out)
}

fn load_gltf_bytes(
    scene: &mut Scene,
    json_bytes: &[u8],
    base_dir: Option<&std::path::Path>,
    alias: &str,
) -> Result<Vec<usize>, String> {
    let json_str = std::str::from_utf8(json_bytes).map_err(|_| "gltf: invalid utf8 JSON")?;
    let root = parse_json(json_str)?;
    let buffers_j = root.get("buffers").and_then(|v| v.as_arr()).unwrap_or(&[]);
    let mut owned_bufs: Vec<Vec<u8>> = Vec::with_capacity(buffers_j.len());
    for bj in buffers_j {
        if let Some(uri) = bj.get("uri").and_then(|v| v.as_str()) {
            if let Some(data) = decode_base64_data_uri(uri) {
                owned_bufs.push(data);
            } else {
                #[cfg(not(target_arch = "wasm32"))]
                {
                    let p = match base_dir {
                        Some(bd) => bd.join(uri),
                        None => std::path::PathBuf::from(uri),
                    };
                    let data = std::fs::read(&p)
                        .map_err(|e| format!("gltf: failed to read buffer '{}': {e}", p.display()))?;
                    owned_bufs.push(data);
                }
                #[cfg(target_arch = "wasm32")]
                {
                    let _ = base_dir;
                    return Err(format!("gltf: external buffer '{uri}' requires .glb or data: URI in WASM"));
                }
            }
        } else {
            owned_bufs.push(Vec::new());
        }
    }
    let buf_refs: Vec<&[u8]> = owned_bufs.iter().map(|b| b.as_slice()).collect();
    load_gltf_core(scene, &root, &BinSource::Slices(&buf_refs), base_dir, None, alias)
}

enum BinSource<'a> {
    Slices(&'a [&'a [u8]]),
    #[cfg(all(not(target_arch = "wasm32"), unix))]
    GlbFile {
        file: std::fs::File,
        bin_off: u64,
        bin_len: usize,
    },
    #[cfg(all(not(target_arch = "wasm32"), not(unix)))]
    GlbFile {
        file: std::sync::Mutex<std::fs::File>,
        bin_off: u64,
        bin_len: usize,
    },
}

impl<'a> BinSource<'a> {
    fn buf_len(&self, buf_i: usize) -> usize {
        match self {
            BinSource::Slices(s) => s.get(buf_i).map(|b| b.len()).unwrap_or(0),
            #[cfg(not(target_arch = "wasm32"))]
            BinSource::GlbFile { bin_len, .. } => if buf_i == 0 { *bin_len } else { 0 },
        }
    }

    fn read_range(&self, buf_i: usize, off: usize, len: usize) -> Option<std::borrow::Cow<'a, [u8]>> {
        if len == 0 {
            return Some(std::borrow::Cow::Borrowed(&[]));
        }
        match self {
            BinSource::Slices(s) => {
                let slice = s.get(buf_i).copied()?;
                if off + len <= slice.len() {
                    Some(std::borrow::Cow::Borrowed(&slice[off..off + len]))
                } else {
                    None
                }
            }
            #[cfg(all(not(target_arch = "wasm32"), unix))]
            BinSource::GlbFile { file, bin_off, bin_len } => {
                use std::os::unix::fs::FileExt;
                if buf_i != 0 || off + len > *bin_len {
                    return None;
                }
                let mut buf = vec![0u8; len];
                file.read_exact_at(&mut buf, *bin_off + off as u64).ok()?;
                Some(std::borrow::Cow::Owned(buf))
            }
            #[cfg(all(not(target_arch = "wasm32"), not(unix)))]
            BinSource::GlbFile { file, bin_off, bin_len } => {
                use std::io::{Read, Seek, SeekFrom};
                if buf_i != 0 || off + len > *bin_len {
                    return None;
                }
                let mut f = file.lock().ok()?;
                f.seek(SeekFrom::Start(*bin_off + off as u64)).ok()?;
                let mut buf = vec![0u8; len];
                f.read_exact(&mut buf).ok()?;
                Some(std::borrow::Cow::Owned(buf))
            }
        }
    }
}

/// Stream a `.glb` directly from disk: reads only the small JSON chunk + on-demand accessor/image
/// byte ranges so a 70 MB `.glb` never sits in RAM simultaneously with decoded meshes & BVH4!
#[cfg(not(target_arch = "wasm32"))]
pub(crate) fn load_glb_file(scene: &mut Scene, path: &std::path::Path, alias: &str) -> Result<Vec<usize>, String> {
    load_glb_file_with_rig(scene, path, alias).map(|(objs, _)| objs)
}

/// Stream a `.glb` directly from disk and return both created scene objects and its rigid animation rig.
#[cfg(not(target_arch = "wasm32"))]
pub fn load_glb_file_with_rig(
    scene: &mut Scene,
    path: &std::path::Path,
    alias: &str,
) -> Result<(Vec<usize>, GlbRig), String> {
    use std::io::{Read, Seek, SeekFrom};
    let mut f = std::fs::File::open(path).map_err(|e| format!("open '{}': {e}", path.display()))?;
    let file_len = f.metadata().map(|m| m.len()).unwrap_or(0);
    if file_len < 20 {
        return Err("glb: file too small".into());
    }
    let mut hdr = [0u8; 12];
    f.read_exact(&mut hdr).map_err(|e| format!("glb header: {e}"))?;
    if &hdr[0..4] != b"glTF" {
        return Err("glb: invalid magic header".into());
    }
    let version = u32::from_le_bytes([hdr[4], hdr[5], hdr[6], hdr[7]]);
    if version != 2 {
        return Err(format!("glb: unsupported glTF version {version}"));
    }

    let mut pos = 12u64;
    let mut json_bytes: Option<Vec<u8>> = None;
    let mut bin_off = 0u64;
    let mut bin_len = 0usize;
    while pos + 8 <= file_len {
        f.seek(SeekFrom::Start(pos)).map_err(|e| format!("glb seek: {e}"))?;
        let mut ch = [0u8; 8];
        if f.read_exact(&mut ch).is_err() { break; }
        let clen = u32::from_le_bytes([ch[0], ch[1], ch[2], ch[3]]) as u64;
        let ctype = u32::from_le_bytes([ch[4], ch[5], ch[6], ch[7]]);
        pos += 8;
        if pos + clen > file_len { break; }
        match ctype {
            0x4E4F_534A => {
                let mut jb = vec![0u8; clen as usize];
                f.read_exact(&mut jb).map_err(|e| format!("glb json: {e}"))?;
                json_bytes = Some(jb);
            }
            0x004E_4942 => {
                bin_off = pos;
                bin_len = clen as usize;
            }
            _ => {}
        }
        pos += clen;
    }
    let jb = json_bytes.ok_or("glb: missing JSON chunk")?;
    let json_str = std::str::from_utf8(&jb).map_err(|_| "glb: invalid utf8 JSON")?;
    let root = parse_json(json_str)?;
    drop(jb);
    #[cfg(unix)]
    let src = BinSource::GlbFile { file: f, bin_off, bin_len };
    #[cfg(not(unix))]
    let src = BinSource::GlbFile { file: std::sync::Mutex::new(f), bin_off, bin_len };
    load_gltf_core_with_rig(scene, &root, &src, path.parent(), Some(path), alias)
}

pub fn load_glb(scene: &mut Scene, bytes: &[u8], alias: &str) -> Result<Vec<usize>, String> {
    load_glb_with_rig(scene, bytes, alias).map(|(objs, _)| objs)
}

/// Parse an in-memory `.glb` and return both created scene objects and its rigid animation rig.
pub fn load_glb_with_rig(
    scene: &mut Scene,
    bytes: &[u8],
    alias: &str,
) -> Result<(Vec<usize>, GlbRig), String> {
    if bytes.len() < 20 || &bytes[0..4] != b"glTF" {
        return Err("glb: invalid magic header".into());
    }
    let version = u32::from_le_bytes([bytes[4], bytes[5], bytes[6], bytes[7]]);
    if version != 2 { return Err(format!("glb: unsupported glTF version {version}")); }

    let mut pos = 12usize;
    let mut json_slice: Option<&[u8]> = None;
    let mut bin_slice: &[u8] = &[];
    while pos + 8 <= bytes.len() {
        let clen = u32::from_le_bytes([bytes[pos], bytes[pos + 1], bytes[pos + 2], bytes[pos + 3]]) as usize;
        let ctype = u32::from_le_bytes([bytes[pos + 4], bytes[pos + 5], bytes[pos + 6], bytes[pos + 7]]);
        pos += 8;
        if pos + clen > bytes.len() { break; }
        match ctype {
            0x4E4F_534A => json_slice = Some(&bytes[pos..pos + clen]),
            0x004E_4942 => bin_slice = &bytes[pos..pos + clen],
            _ => {}
        }
        pos += clen;
    }
    let json_str = std::str::from_utf8(json_slice.ok_or("glb: missing JSON chunk")?)
        .map_err(|_| "glb: invalid utf8 JSON")?;
    let root = parse_json(json_str)?;
    let slices = [bin_slice];
    load_gltf_core_with_rig(scene, &root, &BinSource::Slices(&slices), None, None, alias)
}

/// Imported KHR punctual light bound to a glTF node with optional BlueDraft ID & actor mount.
#[derive(Clone, Debug)]
pub struct GlbRigLight {
    pub node_idx: usize,
    pub scene_light_idx: usize,
    pub id: String,
    pub name: String,
    pub mount: Option<String>,
    pub rest_light: Light,
}

/// Absolute local TRS override for a named child pivot under an actor.
#[derive(Clone, Debug, Default)]
pub struct PivotOverride {
    pub translation: Option<[f32; 3]>,
    pub rotation: Option<[f32; 4]>,
    pub scale: Option<[f32; 3]>,
}

/// Absolute world root TRS and child pivot overrides for a mounted BlueDraft placement actor.
#[derive(Clone, Debug, Default)]
pub struct ActorOverride {
    pub translation: Option<[f32; 3]>,
    pub rotation: Option<[f32; 4]>,
    pub scale: Option<[f32; 3]>,
    pub pivots: BTreeMap<String, PivotOverride>,
}

/// Rigid glTF node hierarchy and animation clips for zero-copy in-memory pose evaluation.
#[derive(Clone, Debug, Default)]
pub struct GlbRig {
    nodes: Vec<GlbRigNode>,
    roots: Vec<usize>,
    clips: Vec<GlbClip>,
    lights: Vec<GlbRigLight>,
    actor_nodes: BTreeMap<String, usize>,
    actor_pivots: BTreeMap<String, BTreeMap<String, usize>>,
    actor_scene_objs: BTreeMap<String, Vec<usize>>,
}

#[derive(Clone, Debug)]
struct GlbRigNode {
    name: String,
    placement_id: Option<String>,
    rest_matrix: Option<Mat4>,
    rest_t: Vec3,
    rest_r: [f32; 4],
    rest_s: Vec3,
    rest_world_zup: Mat4,
    children: Vec<usize>,
    scene_objs: Vec<usize>,
}

#[derive(Clone, Debug)]
pub struct GlbClip {
    pub name: String,
    pub duration_s: f32,
    tracks: Vec<GlbTrack>,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum GlbTrackPath {
    Translation,
    Rotation,
    Scale,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum GlbInterp {
    Step,
    Linear,
    CubicSpline,
}

#[derive(Clone, Debug)]
struct GlbTrack {
    node: usize,
    path: GlbTrackPath,
    interp: GlbInterp,
    times: Vec<f32>,
    values: Vec<[f32; 4]>,
}

fn quat_norm(q: [f32; 4]) -> [f32; 4] {
    let len = (q[0] * q[0] + q[1] * q[1] + q[2] * q[2] + q[3] * q[3]).sqrt();
    if len > 1e-12 {
        [q[0] / len, q[1] / len, q[2] / len, q[3] / len]
    } else {
        [0.0, 0.0, 0.0, 1.0]
    }
}

fn quat_slerp(a: [f32; 4], b: [f32; 4], t: f32) -> [f32; 4] {
    let a = quat_norm(a);
    let mut b = quat_norm(b);
    let mut dot = a[0] * b[0] + a[1] * b[1] + a[2] * b[2] + a[3] * b[3];
    if dot < 0.0 {
        dot = -dot;
        b = [-b[0], -b[1], -b[2], -b[3]];
    }
    if dot > 0.9995 {
        return quat_norm([
            a[0] + (b[0] - a[0]) * t,
            a[1] + (b[1] - a[1]) * t,
            a[2] + (b[2] - a[2]) * t,
            a[3] + (b[3] - a[3]) * t,
        ]);
    }
    let theta = dot.clamp(-1.0, 1.0).acos();
    let sin_t = theta.sin();
    let w0 = ((1.0 - t) * theta).sin() / sin_t;
    let w1 = (t * theta).sin() / sin_t;
    quat_norm([
        a[0] * w0 + b[0] * w1,
        a[1] * w0 + b[1] * w1,
        a[2] * w0 + b[2] * w1,
        a[3] * w0 + b[3] * w1,
    ])
}

impl GlbTrack {
    fn sample(&self, seconds: f32) -> [f32; 4] {
        let n = self.times.len();
        if n == 0 {
            return match self.path {
                GlbTrackPath::Translation => [0.0, 0.0, 0.0, 0.0],
                GlbTrackPath::Rotation => [0.0, 0.0, 0.0, 1.0],
                GlbTrackPath::Scale => [1.0, 1.0, 1.0, 0.0],
            };
        }
        let val_at = |i: usize| -> [f32; 4] {
            match self.interp {
                GlbInterp::CubicSpline => self.values[i * 3 + 1],
                _ => self.values[i],
            }
        };
        if seconds <= self.times[0] || n == 1 {
            let v = val_at(0);
            return if self.path == GlbTrackPath::Rotation { quat_norm(v) } else { v };
        }
        if seconds >= self.times[n - 1] {
            let v = val_at(n - 1);
            return if self.path == GlbTrackPath::Rotation { quat_norm(v) } else { v };
        }
        let idx = self.times.partition_point(|&t| t <= seconds).saturating_sub(1).min(n - 2);
        let t0 = self.times[idx];
        let t1 = self.times[idx + 1];
        let dt = t1 - t0;
        if dt <= 1e-12 || self.interp == GlbInterp::Step {
            let v = val_at(idx);
            return if self.path == GlbTrackPath::Rotation { quat_norm(v) } else { v };
        }
        let s = ((seconds - t0) / dt).clamp(0.0, 1.0);
        match self.interp {
            GlbInterp::Step => unreachable!(),
            GlbInterp::Linear => {
                let a = self.values[idx];
                let b = self.values[idx + 1];
                if self.path == GlbTrackPath::Rotation {
                    quat_slerp(a, b, s)
                } else {
                    [
                        a[0] + (b[0] - a[0]) * s,
                        a[1] + (b[1] - a[1]) * s,
                        a[2] + (b[2] - a[2]) * s,
                        a[3] + (b[3] - a[3]) * s,
                    ]
                }
            }
            GlbInterp::CubicSpline => {
                let v0 = self.values[idx * 3 + 1];
                let out0 = self.values[idx * 3 + 2];
                let in1 = self.values[(idx + 1) * 3];
                let v1 = self.values[(idx + 1) * 3 + 1];
                let s2 = s * s;
                let s3 = s2 * s;
                let h00 = 2.0 * s3 - 3.0 * s2 + 1.0;
                let h10 = s3 - 2.0 * s2 + s;
                let h01 = -2.0 * s3 + 3.0 * s2;
                let h11 = s3 - s2;
                let out = [
                    h00 * v0[0] + h10 * dt * out0[0] + h01 * v1[0] + h11 * dt * in1[0],
                    h00 * v0[1] + h10 * dt * out0[1] + h01 * v1[1] + h11 * dt * in1[1],
                    h00 * v0[2] + h10 * dt * out0[2] + h01 * v1[2] + h11 * dt * in1[2],
                    h00 * v0[3] + h10 * dt * out0[3] + h01 * v1[3] + h11 * dt * in1[3],
                ];
                if self.path == GlbTrackPath::Rotation { quat_norm(out) } else { out }
            }
        }
    }
}

impl GlbRig {
    pub fn clip_names(&self) -> Vec<&str> {
        self.clips.iter().map(|c| c.name.as_str()).collect()
    }

    pub fn lights(&self) -> &[GlbRigLight] {
        &self.lights
    }

    pub fn actor_ids(&self) -> Vec<&str> {
        self.actor_nodes.keys().map(String::as_str).collect()
    }

    pub fn has_actor(&self, actor_id: &str) -> bool {
        self.actor_nodes.contains_key(actor_id)
    }

    pub fn actor_rest_world(&self, actor_id: &str) -> Option<Mat4> {
        let &ni = self.actor_nodes.get(actor_id)?;
        self.nodes.get(ni).map(|n| n.rest_world_zup)
    }

    pub fn node_rest_world(&self, node_idx: usize) -> Option<Mat4> {
        self.nodes.get(node_idx).map(|n| n.rest_world_zup)
    }

    pub fn actor_pivot_names(&self, actor_id: &str) -> Vec<&str> {
        self.actor_pivots
            .get(actor_id)
            .map(|m| m.keys().map(String::as_str).collect())
            .unwrap_or_default()
    }

    pub fn has_actor_pivot(&self, actor_id: &str, pivot_name: &str) -> bool {
        self.actor_pivots
            .get(actor_id)
            .is_some_and(|m| m.contains_key(pivot_name))
    }

    pub fn actor_scene_objs(&self, actor_id: &str) -> &[usize] {
        self.actor_scene_objs
            .get(actor_id)
            .map(Vec::as_slice)
            .unwrap_or(&[])
    }

    /// Evaluate full-state non-cumulative actor world root TRS and child pivot local TRS overrides
    /// on top of neutral rest transforms, updating all bound `SceneObject`s in place.
    /// Returns `(actor_id -> current world Z-up Mat4, per-node current world Z-up Mat4)`.
    pub fn apply_actor_overrides(
        &self,
        scene: &mut Scene,
        up_is_yup: bool,
        overrides: &BTreeMap<String, ActorOverride>,
    ) -> Result<(BTreeMap<String, Mat4>, Vec<Mat4>), String> {
        if self.nodes.is_empty() {
            return Ok((BTreeMap::new(), Vec::new()));
        }

        let yup_to_zup = Mat4::yup_to_zup();
        let zup_to_yup = yup_to_zup.inverse();

        let mut locals: Vec<Mat4> = self
            .nodes
            .iter()
            .map(|n| {
                n.rest_matrix.unwrap_or_else(|| {
                    Mat4::from_translation(n.rest_t)
                        * Mat4::from_quat(n.rest_r)
                        * Mat4::from_scale(n.rest_s)
                })
            })
            .collect();

        let mut world_overrides: BTreeMap<usize, Mat4> = BTreeMap::new();
        for (actor_id, ov) in overrides {
            let Some(&actor_ni) = self.actor_nodes.get(actor_id) else {
                continue;
            };
            if ov.translation.is_some() || ov.rotation.is_some() || ov.scale.is_some() {
                let rn = &self.nodes[actor_ni];
                let t = ov.translation.map(Vec3::from_array).unwrap_or(rn.rest_t);
                let r = ov.rotation.map(quat_norm).unwrap_or(rn.rest_r);
                let s = ov.scale.map(Vec3::from_array).unwrap_or(rn.rest_s);
                let trs = Mat4::from_translation(t) * Mat4::from_quat(r) * Mat4::from_scale(s);
                let world_zup = if up_is_yup {
                    yup_to_zup * trs
                } else {
                    trs * yup_to_zup
                };
                world_overrides.insert(actor_ni, world_zup);
            }
            for (pivot_name, pov) in &ov.pivots {
                let piv_ni = self
                    .actor_pivots
                    .get(actor_id)
                    .and_then(|m| m.get(pivot_name))
                    .copied()
                    .ok_or_else(|| format!("unknown pivot '{pivot_name}' on actor '{actor_id}'"))?;
                let rn = &self.nodes[piv_ni];
                let t = pov.translation.map(Vec3::from_array).unwrap_or(rn.rest_t);
                let r = pov.rotation.map(quat_norm).unwrap_or(rn.rest_r);
                let s = pov.scale.map(Vec3::from_array).unwrap_or(rn.rest_s);
                let trs = Mat4::from_translation(t) * Mat4::from_quat(r) * Mat4::from_scale(s);
                locals[piv_ni] = if up_is_yup {
                    trs
                } else {
                    zup_to_yup * trs * yup_to_zup
                };
            }
        }

        let mut cur_worlds = vec![Mat4::IDENTITY; self.nodes.len()];

        fn propagate_ov(
            ni: usize,
            parent_m: Mat4,
            nodes: &[GlbRigNode],
            locals: &[Mat4],
            world_overrides: &BTreeMap<usize, Mat4>,
            cur_worlds: &mut [Mat4],
            scene: &mut Scene,
        ) {
            let world_m = world_overrides
                .get(&ni)
                .copied()
                .unwrap_or_else(|| parent_m * locals[ni]);
            cur_worlds[ni] = world_m;
            for &oi in &nodes[ni].scene_objs {
                if let Some(obj) = scene.objects.get_mut(oi) {
                    obj.set_transform(world_m);
                }
            }
            for &ci in &nodes[ni].children {
                if ci < nodes.len() {
                    propagate_ov(ci, world_m, nodes, locals, world_overrides, cur_worlds, scene);
                }
            }
        }

        for &root_i in &self.roots {
            if root_i < self.nodes.len() {
                propagate_ov(
                    root_i,
                    yup_to_zup,
                    &self.nodes,
                    &locals,
                    &world_overrides,
                    &mut cur_worlds,
                    scene,
                );
            }
        }

        let mut actor_worlds = BTreeMap::new();
        for (aid, &ani) in &self.actor_nodes {
            if let Some(&wm) = cur_worlds.get(ani) {
                actor_worlds.insert(aid.clone(), wm);
            }
        }
        Ok((actor_worlds, cur_worlds))
    }

    /// Evaluate rigid node transforms for rest pose (`None`) or a named clip timestamp and
    /// update the bound `SceneObject` transforms in memory without re-importing the GLB.
    pub fn apply_pose(&self, scene: &mut Scene, pose: Option<(&str, f64)>) -> Result<(), String> {
        if self.nodes.is_empty() {
            if let Some((name, _)) = pose {
                return Err(format!("unknown clip '{name}' (scene has no nodes)"));
            }
            return Ok(());
        }
        let mut t_arr: Vec<Vec3> = self.nodes.iter().map(|n| n.rest_t).collect();
        let mut r_arr: Vec<[f32; 4]> = self.nodes.iter().map(|n| n.rest_r).collect();
        let mut s_arr: Vec<Vec3> = self.nodes.iter().map(|n| n.rest_s).collect();
        let use_matrix: Vec<bool> = self.nodes.iter().map(|n| n.rest_matrix.is_some()).collect();

        if let Some((clip_name, seconds)) = pose {
            let clip = self
                .clips
                .iter()
                .find(|c| c.name == clip_name)
                .ok_or_else(|| format!("unknown clip '{clip_name}'"))?;
            if !seconds.is_finite() || seconds < 0.0 || seconds > clip.duration_s as f64 + 1e-6 {
                return Err(format!(
                    "pose time {seconds}s outside clip '{clip_name}' duration {}s",
                    clip.duration_s
                ));
            }
            let ts = seconds as f32;
            for tr in &clip.tracks {
                if tr.node >= self.nodes.len() {
                    continue;
                }
                if use_matrix[tr.node] {
                    return Err(format!("animated node {} uses matrix instead of TRS", tr.node));
                }
                let v = tr.sample(ts);
                match tr.path {
                    GlbTrackPath::Translation => t_arr[tr.node] = Vec3::new(v[0], v[1], v[2]),
                    GlbTrackPath::Rotation => r_arr[tr.node] = v,
                    GlbTrackPath::Scale => s_arr[tr.node] = Vec3::new(v[0], v[1], v[2]),
                }
            }
        }

        let locals: Vec<Mat4> = (0..self.nodes.len())
            .map(|i| {
                if use_matrix[i] {
                    self.nodes[i].rest_matrix.unwrap_or(Mat4::IDENTITY)
                } else {
                    Mat4::from_translation(t_arr[i]) * Mat4::from_quat(r_arr[i]) * Mat4::from_scale(s_arr[i])
                }
            })
            .collect();

        fn propagate(
            ni: usize,
            parent_m: Mat4,
            nodes: &[GlbRigNode],
            locals: &[Mat4],
            scene: &mut Scene,
        ) {
            let world_m = parent_m * locals[ni];
            for &oi in &nodes[ni].scene_objs {
                if let Some(obj) = scene.objects.get_mut(oi) {
                    obj.set_transform(world_m);
                }
            }
            for &ci in &nodes[ni].children {
                if ci < nodes.len() {
                    propagate(ci, world_m, nodes, locals, scene);
                }
            }
        }

        let yup_to_zup = Mat4::yup_to_zup();
        for &root_i in &self.roots {
            if root_i < self.nodes.len() {
                propagate(root_i, yup_to_zup, &self.nodes, &locals, scene);
            }
        }
        Ok(())
    }
}

fn load_gltf_core<'a>(
    scene: &mut Scene,
    root: &JVal,
    bin_src: &BinSource<'a>,
    base_dir: Option<&std::path::Path>,
    source_file: Option<&std::path::Path>,
    alias: &str,
) -> Result<Vec<usize>, String> {
    load_gltf_core_with_rig(scene, root, bin_src, base_dir, source_file, alias).map(|(objs, _)| objs)
}

fn load_gltf_core_with_rig<'a>(
    scene: &mut Scene,
    root: &JVal,
    bin_src: &BinSource<'a>,
    base_dir: Option<&std::path::Path>,
    source_file: Option<&std::path::Path>,
    alias: &str,
) -> Result<(Vec<usize>, GlbRig), String> {
    #[cfg(target_arch = "wasm32")]
    let _ = source_file;
    let buffer_views = root.get("bufferViews").and_then(|v| v.as_arr()).unwrap_or(&[]);
    let accessors = root.get("accessors").and_then(|v| v.as_arr()).unwrap_or(&[]);
    let images = root.get("images").and_then(|v| v.as_arr()).unwrap_or(&[]);
    let textures_j = root.get("textures").and_then(|v| v.as_arr()).unwrap_or(&[]);

    // 1. Resolve & decode PNG/JPEG images (bufferView, data: URI, or external files)
    let mut gltf_tex_to_scene: Vec<Option<u32>> = vec![None; textures_j.len()];
    enum ImgSource {
        None,
        BufRange(usize, usize, usize),
        Owned(Vec<u8>),
        #[cfg(not(target_arch = "wasm32"))]
        File(std::path::PathBuf),
    }
    let mut img_sources: Vec<ImgSource> = Vec::with_capacity(images.len());
    for img in images {
        if let Some(bv_i) = img.get("bufferView").and_then(|v| v.as_usize()) {
            if let Some(bv) = buffer_views.get(bv_i) {
                let buf_i = bv.get("buffer").and_then(|v| v.as_usize()).unwrap_or(0);
                let off = bv.get("byteOffset").and_then(|v| v.as_usize()).unwrap_or(0);
                let len = bv.get("byteLength").and_then(|v| v.as_usize()).unwrap_or(0);
                if off + len <= bin_src.buf_len(buf_i) {
                    img_sources.push(ImgSource::BufRange(buf_i, off, len));
                    continue;
                }
            }
        } else if let Some(uri) = img.get("uri").and_then(|v| v.as_str()) {
            if let Some(data) = decode_base64_data_uri(uri) {
                img_sources.push(ImgSource::Owned(data));
                continue;
            }
            #[cfg(not(target_arch = "wasm32"))]
            {
                let p = match base_dir {
                    Some(bd) => bd.join(uri),
                    None => std::path::PathBuf::from(uri),
                };
                img_sources.push(ImgSource::File(p));
                continue;
            }
        }
        img_sources.push(ImgSource::None);
    }
    #[cfg(target_arch = "wasm32")]
    let _ = base_dir;

    // Decode images in bounded batches (max 2 concurrent) + box-filter cap >1024px to keep peak RSS low!
    fn downscale_rgba_cap(mut w: u32, mut h: u32, mut rgba: Vec<u8>, max_dim: u32) -> (u32, u32, Vec<u8>) {
        while w > max_dim || h > max_dim {
            let nw = (w / 2).max(1);
            let nh = (h / 2).max(1);
            let mut out = vec![0u8; (nw * nh * 4) as usize];
            for y in 0..nh {
                let sy0 = (y * 2).min(h - 1) as usize;
                let sy1 = (y * 2 + 1).min(h - 1) as usize;
                for x in 0..nw {
                    let sx0 = (x * 2).min(w - 1) as usize;
                    let sx1 = (x * 2 + 1).min(w - 1) as usize;
                    let i00 = (sy0 * w as usize + sx0) * 4;
                    let i10 = (sy0 * w as usize + sx1) * 4;
                    let i01 = (sy1 * w as usize + sx0) * 4;
                    let i11 = (sy1 * w as usize + sx1) * 4;
                    let o = (y * nw + x) as usize * 4;
                    for c in 0..4 {
                        let sum = rgba[i00 + c] as u32 + rgba[i10 + c] as u32 + rgba[i01 + c] as u32 + rgba[i11 + c] as u32;
                        out[o + c] = ((sum + 2) >> 2) as u8;
                    }
                }
            }
            w = nw;
            h = nh;
            rgba = out;
        }
        (w, h, rgba)
    }

    let mut decoded_images: Vec<Option<(u32, u32, std::sync::Arc<Vec<u8>>)>> = vec![None; images.len()];
    let dec_ptr = decoded_images.as_mut_ptr() as usize;
    let decode_one = |img_i: usize| {
        let dec = match &img_sources[img_i] {
            ImgSource::BufRange(bi, off, len) => {
                bin_src.read_range(*bi, *off, *len).and_then(|b| decode_image_rgba(&b).ok())
            }
            ImgSource::Owned(v) => decode_image_rgba(v).ok(),
            #[cfg(not(target_arch = "wasm32"))]
            ImgSource::File(p) => std::fs::read(p).ok().and_then(|b| decode_image_rgba(&b).ok()),
            ImgSource::None => None,
        };
        if let Some((w, h, rgba)) = dec {
            let (cw, ch, crgba) = downscale_rgba_cap(w, h, rgba, 1024);
            // SAFETY: each index `img_i` exclusively writes `decoded_images[img_i]`.
            unsafe {
                *(dec_ptr as *mut Option<(u32, u32, std::sync::Arc<Vec<u8>>)>).add(img_i) =
                    Some((cw, ch, std::sync::Arc::new(crgba)));
            }
        }
    };
    #[cfg(target_arch = "wasm32")]
    {
        for img_i in 0..images.len() { decode_one(img_i); }
    }
    #[cfg(not(target_arch = "wasm32"))]
    {
        if images.len() <= 1 {
            for img_i in 0..images.len() { decode_one(img_i); }
        } else {
            let avail = std::thread::available_parallelism().map(|n| n.get()).unwrap_or(2);
            // Leave 1 core free so concurrent Metal/Vulkan shader compilation isn't starved.
            let threads = avail.saturating_sub(1).clamp(1, 6).min(images.len());
            if threads <= 1 {
                for img_i in 0..images.len() { decode_one(img_i); }
            } else {
                use std::sync::atomic::{AtomicUsize, Ordering};
                let next = AtomicUsize::new(0);
                std::thread::scope(|s| {
                    for _ in 0..threads {
                        s.spawn(|| loop {
                            let i = next.fetch_add(1, Ordering::Relaxed);
                            if i >= images.len() { break; }
                            decode_one(i);
                        });
                    }
                });
            }
        }
    }
    // Drop raw owned image buffers immediately now that decode is complete.
    drop(img_sources);

    // Deduplicate textures by `(src_image_idx, is_srgb)` and share `Arc<Vec<u8>>` with 0 copies!
    let mut src_to_scene_lin: Vec<Option<u32>> = vec![None; images.len()];
    let mut src_to_scene_srgb: Vec<Option<u32>> = vec![None; images.len()];
    let mut register_tex = |scene: &mut Scene, tex_idx: usize, is_srgb: bool| -> Option<u32> {
        let src_i = textures_j.get(tex_idx)?.get("source")?.as_usize()?;
        let cache = if is_srgb { &mut src_to_scene_srgb } else { &mut src_to_scene_lin };
        if let Some(existing) = cache.get(src_i).copied().flatten() {
            if tex_idx < gltf_tex_to_scene.len() {
                gltf_tex_to_scene[tex_idx] = Some(existing);
            }
            return Some(existing);
        }
        let (tw, th, ref rgba_arc) = decoded_images.get(src_i)?.as_ref()?;
        let id = scene.add_texture(Texture2D::from_shared_rgba8(
            format!("{alias}_tex{tex_idx}"), *tw, *th, std::sync::Arc::clone(rgba_arc), is_srgb,
        ));
        if src_i < cache.len() {
            cache[src_i] = Some(id);
        }
        if tex_idx < gltf_tex_to_scene.len() {
            gltf_tex_to_scene[tex_idx] = Some(id);
        }
        Some(id)
    };

    // 2. Parse materials (OpenPBR v1.1.2 + KHR extensions)
    let mats_j = root.get("materials").and_then(|v| v.as_arr()).unwrap_or(&[]);
    let mut mat_map: Vec<u32> = Vec::with_capacity(mats_j.len());
    for (mi, mj) in mats_j.iter().enumerate() {
        let mname = mj.get("extras").and_then(|e| e.get("jolteon_material_name"))
            .or_else(|| mj.get("name")).and_then(JVal::as_str).unwrap_or("gltf_mat").to_string();
        let mut pbr = OpenPbrParams::default();
        // glTF 2.0 spec §3.7.2.1 defaults: omitted baseColorFactor=[1,1,1,1], metallicFactor=1.0, roughnessFactor=1.0
        pbr.base_color = [1.0, 1.0, 1.0];
        pbr.base_metalness = 1.0;
        pbr.specular_roughness = 1.0;
        let mut mtex = MaterialTextures::new();

        let mut has_uv_xform = false;
        if let Some(pmr) = mj.get("pbrMetallicRoughness") {
            if let Some(bcf) = pmr.get("baseColorFactor").and_then(|v| v.as_arr()) {
                if bcf.len() >= 3 {
                    pbr.base_color = [
                        bcf[0].as_f32().unwrap_or(1.0),
                        bcf[1].as_f32().unwrap_or(1.0),
                        bcf[2].as_f32().unwrap_or(1.0),
                    ];
                }
                if bcf.len() >= 4 { pbr.opacity = bcf[3].as_f32().unwrap_or(1.0); }
            }
            if let Some(mf) = pmr.get("metallicFactor").and_then(|v| v.as_f32()) {
                pbr.base_metalness = mf;
            }
            if let Some(rf) = pmr.get("roughnessFactor").and_then(|v| v.as_f32()) {
                pbr.specular_roughness = rf;
            }
            if let Some(bct) = pmr.get("baseColorTexture") {
                if let Some(ti) = bct.get("index").and_then(|v| v.as_usize()) {
                    mtex.base_color = register_tex(scene, ti, true);
                }
                if let Some(tt) = bct.get("extensions").and_then(|e| e.get("KHR_texture_transform")) {
                    mtex.uv_transform = parse_uv_transform(tt);
                    has_uv_xform = true;
                }
            }
            if let Some(mrt) = pmr.get("metallicRoughnessTexture") {
                if let Some(ti) = mrt.get("index").and_then(|v| v.as_usize()) {
                    mtex.metallic_roughness = register_tex(scene, ti, false);
                }
                if !has_uv_xform {
                    if let Some(tt) = mrt.get("extensions").and_then(|e| e.get("KHR_texture_transform")) {
                        mtex.uv_transform = parse_uv_transform(tt);
                        has_uv_xform = true;
                    }
                }
            }
        }
        if let Some(nt) = mj.get("normalTexture") {
            if let Some(ti) = nt.get("index").and_then(|v| v.as_usize()) {
                mtex.normal = register_tex(scene, ti, false);
            }
            if let Some(sc) = nt.get("scale").and_then(|v| v.as_f32()) {
                mtex.normal_scale = sc;
            }
            if !has_uv_xform {
                if let Some(tt) = nt.get("extensions").and_then(|e| e.get("KHR_texture_transform")) {
                    mtex.uv_transform = parse_uv_transform(tt);
                }
            }
        }
        if let Some(ot) = mj.get("occlusionTexture") {
            if let Some(ti) = ot.get("index").and_then(|v| v.as_usize()) {
                mtex.occlusion = register_tex(scene, ti, false);
            }
            if let Some(st) = ot.get("strength").and_then(|v| v.as_f32()) {
                mtex.occlusion_strength = st;
            }
        }
        if let Some(ef) = mj.get("emissiveFactor").and_then(|v| v.as_vec3()) {
            pbr.emission_color = ef;
            if ef[0] + ef[1] + ef[2] > 1e-5 { pbr.emission_luminance = 1.0; }
        }
        if let Some(et) = mj.get("emissiveTexture") {
            if let Some(ti) = et.get("index").and_then(|v| v.as_usize()) {
                mtex.emissive = register_tex(scene, ti, true);
            }
        }
        if let Some(am) = mj.get("alphaMode").and_then(|v| v.as_str()) {
            match am {
                "MASK" => pbr.flags |= LOBE_ALPHA_MASK,
                "BLEND" if pbr.opacity <= 0.0 => pbr.flags |= LOBE_ALPHA_MASK,
                "BLEND" => pbr.flags |= LOBE_ALPHA_BLEND,
                _ => {}
            }
        }
        if let Some(ac) = mj.get("alphaCutoff").and_then(|v| v.as_f32()) { pbr.alpha_cutoff = ac; }
        if mj.get("doubleSided").and_then(|v| v.as_bool()).unwrap_or(false) { pbr.flags |= LOBE_DOUBLE_SIDED; }

        // KHR extensions
        if let Some(ext) = mj.get("extensions") {
            if let Some(v) = ext.get("KHR_materials_ior").and_then(|e| e.get("ior")).and_then(|v| v.as_f32()) {
                pbr.specular_ior = v;
            }
            if let Some(v) = ext.get("KHR_materials_transmission").and_then(|e| e.get("transmissionFactor")).and_then(|v| v.as_f32()) {
                pbr.transmission_weight = v;
            }
            if let Some(d) = ext.get("KHR_materials_dispersion").and_then(|e| e.get("dispersion")).and_then(|v| v.as_f32()) {
                pbr.transmission_dispersion = d.max(0.0);
            }
            if let Some(vol) = ext.get("KHR_materials_volume") {
                if let Some(ad) = vol.get("attenuationDistance").and_then(|v| v.as_f32()) { pbr.transmission_depth = ad; }
                if let Some(ac) = vol.get("attenuationColor").and_then(|v| v.as_vec3()) { pbr.transmission_color = ac; }
            }
            if let Some(cc) = ext.get("KHR_materials_clearcoat") {
                if let Some(f) = cc.get("clearcoatFactor").and_then(|v| v.as_f32()) { pbr.coat_weight = f; }
                if let Some(r) = cc.get("clearcoatRoughnessFactor").and_then(|v| v.as_f32()) { pbr.coat_roughness = r; }
            }
            if let Some(sp) = ext.get("KHR_materials_specular") {
                if let Some(f) = sp.get("specularFactor").and_then(|v| v.as_f32()) { pbr.specular_weight = f; }
                if let Some(c) = sp.get("specularColorFactor").and_then(|v| v.as_vec3()) { pbr.specular_color = c; }
            }
            if let Some(es) = ext.get("KHR_materials_emissive_strength").and_then(|e| e.get("emissiveStrength")).and_then(|v| v.as_f32()) {
                pbr.emission_luminance *= es;
            }
            if let Some(sh) = ext.get("KHR_materials_sheen") {
                if let Some(c) = sh.get("sheenColorFactor").and_then(|v| v.as_vec3()) {
                    // glTF packs the total sheen reflectance into a single RGB factor.
                    pbr.fuzz_weight = c[0].max(c[1]).max(c[2]);
                    if pbr.fuzz_weight > 0.0 {
                        pbr.fuzz_color = c.map(|v| v / pbr.fuzz_weight);
                    }
                }
                if let Some(r) = sh.get("sheenRoughnessFactor").and_then(|v| v.as_f32()) { pbr.fuzz_roughness = r; }
            }
            if let Some(an) = ext.get("KHR_materials_anisotropy") {
                if let Some(s) = an.get("anisotropyStrength").and_then(|v| v.as_f32()) { pbr.specular_anisotropy = s; }
                if let Some(r) = an.get("anisotropyRotation").and_then(|v| v.as_f32()) { pbr.specular_rotation = r / std::f32::consts::TAU; }
            }
            if let Some(ir) = ext.get("KHR_materials_iridescence") {
                if let Some(f) = ir.get("iridescenceFactor").and_then(|v| v.as_f32()) { pbr.thin_film_weight = f; }
                if let Some(ior) = ir.get("iridescenceIor").and_then(|v| v.as_f32()) { pbr.thin_film_ior = ior; }
                if let Some(th) = ir.get("iridescenceThicknessMaximum").and_then(|v| v.as_f32()) { pbr.thin_film_thickness_nm = th; }
            }
            if ext.get("KHR_materials_unlit").is_some() { pbr.flags |= LOBE_UNLIT; }
        }

        let extras = mj.get("extras");
        if extras.and_then(|e| e.get("jolteon_glossy_tint")).and_then(JVal::as_bool) == Some(true) {
            pbr.flags |= jolteon_ir::LOBE_GLOSSY_TINT;
        }
        if let Some(tint) = extras.and_then(|e| e.get("jolteon_mixed_glossy_color")).and_then(JVal::as_vec3) {
            pbr.flags |= jolteon_ir::LOBE_MIXED_GLOSSY;
            pbr.specular_color = tint;
        }
        if let Some(weight) = extras.and_then(|e| e.get("jolteon_velvet_weight")).and_then(JVal::as_f32) {
            pbr.flags |= jolteon_ir::LOBE_ASHIKHMIN_VELVET;
            pbr.fuzz_weight = weight.clamp(0.0, 1.0);
            if let Some(tint) = extras.and_then(|e| e.get("jolteon_velvet_color")).and_then(JVal::as_vec3) {
                pbr.fuzz_color = tint;
            }
        }
        if let Some(value) = extras.and_then(|e| e.get("jolteon_dispersion")).and_then(JVal::as_f32) {
            pbr.transmission_dispersion = value.max(0.0);
        }
        if let Some(color) = extras.and_then(|e| e.get("jolteon_transmission_color")).and_then(JVal::as_vec3) {
            pbr.transmission_color = color;
        }
        let mut mat = Material::from_pbr(if mname.is_empty() { format!("mat_{mi}") } else { mname }, pbr);
        if let Some(src) = extras.and_then(|e| e.get("jolteon_shader")) {
            let src = src.as_str().ok_or_else(|| format!("material '{}': jolteon_shader must be text", mat.name))?;
            mat.svm = jolteon_ir::shader::compile(src).map_err(|e| format!("material '{}': {e}", mat.name))?;
        }
        mat.textures = mtex;
        mat_map.push(scene.add_material(mat));
    }

    // Helper to fetch raw accessor byte span + (count, stride) with zero intermediate Vec<f32>/<u32> copies.
    let fetch_accessor_raw = |acc_idx: usize, elem_bytes: usize| -> Option<(std::borrow::Cow<'_, [u8]>, usize, usize, usize)> {
        let acc = accessors.get(acc_idx)?;
        let count = acc.get("count").and_then(|v| v.as_usize()).unwrap_or(0);
        if count == 0 { return None; }
        let comp_type = acc.get("componentType").and_then(|v| v.as_usize()).unwrap_or(5126);
        let bv_i = acc.get("bufferView").and_then(|v| v.as_usize())?;
        let bv = buffer_views.get(bv_i)?;
        let buf_i = bv.get("buffer").and_then(|v| v.as_usize()).unwrap_or(0);
        let bv_off = bv.get("byteOffset").and_then(|v| v.as_usize()).unwrap_or(0);
        let acc_off = acc.get("byteOffset").and_then(|v| v.as_usize()).unwrap_or(0);
        let stride = bv.get("byteStride").and_then(|v| v.as_usize()).unwrap_or(elem_bytes);
        let base = bv_off + acc_off;
        let byte_len = (count - 1) * stride + elem_bytes;
        let raw = bin_src.read_range(buf_i, base, byte_len)?;
        Some((raw, count, stride, comp_type))
    };

    // 3. Parse meshes in parallel across CPU cores directly into Mesh buffers.
    let meshes_j = root.get("meshes").and_then(|v| v.as_arr()).unwrap_or(&[]);
    let parse_one_mesh = |mi: usize| -> (Mesh, String) {
        let mj = &meshes_j[mi];
        let mname = mj.get("name").and_then(|v| v.as_str()).unwrap_or("").to_string();
        let mut mesh = Mesh {
            name: if mname.is_empty() { format!("{alias}_{mi}") } else { mname.clone() },
            ..Mesh::default()
        };

        let prims = mj.get("primitives").and_then(|v| v.as_arr()).unwrap_or(&[]);
        let mut est_v = 0usize;
        let mut est_t = 0usize;
        let mut has_any_uv = false;
        let mut has_any_tan = false;
        let mut has_any_color = false;
        for prim in prims {
            if let Some(attrs) = prim.get("attributes") {
                if let Some(pa) = attrs.get("POSITION").and_then(|v| v.as_usize()) {
                    let vc = accessors.get(pa).and_then(|a| a.get("count")).and_then(|v| v.as_usize()).unwrap_or(0);
                    est_v += vc;
                    if let Some(ia) = prim.get("indices").and_then(|v| v.as_usize()) {
                        est_t += accessors.get(ia).and_then(|a| a.get("count")).and_then(|v| v.as_usize()).unwrap_or(0) / 3;
                    } else {
                        est_t += vc / 3;
                    }
                }
                if attrs.get("TEXCOORD_0").is_some() { has_any_uv = true; }
                if attrs.get("TANGENT").is_some() { has_any_tan = true; }
                if attrs.get("COLOR_0").is_some() { has_any_color = true; }
            }
        }
        mesh.positions.reserve_exact(est_v);
        mesh.normals.reserve_exact(est_v);
        if has_any_uv { mesh.uvs.reserve_exact(est_v); }
        if has_any_tan { mesh.tangents.reserve_exact(est_v); }
        if has_any_color { mesh.colors.reserve_exact(est_v); }
        mesh.indices.reserve_exact(est_t);
        mesh.tri_materials.reserve_exact(est_t);

        let mut any_uv = false;
        let mut any_color = false;
        // Sculta face provenance (`SCULTA_provenance`): mesh-level records + per-primitive triangle ids.
        let prov_records: Vec<jolteon_ir::ProvenanceRecord> = mj
            .get("extensions")
            .and_then(|e| e.get("SCULTA_provenance"))
            .and_then(|p| p.get("records"))
            .and_then(JVal::as_arr)
            .unwrap_or(&[])
            .iter()
            .map(|r| jolteon_ir::ProvenanceRecord {
                lineage: r.get("lineage").and_then(|v| if let JVal::Num(n) = v { Some(*n as u64) } else { None }).unwrap_or(0),
                op: r.get("op").and_then(JVal::as_usize).unwrap_or(0) as u32,
                tags: r.get("tags").and_then(JVal::as_arr).unwrap_or(&[]).iter().filter_map(|t| t.as_str().map(String::from)).collect(),
            })
            .collect();
        let mut tri_prov: Vec<u32> = Vec::new();
        #[inline(always)]
        fn f32_le(s: &[u8], o: usize) -> f32 {
            f32::from_le_bytes([s[o], s[o + 1], s[o + 2], s[o + 3]])
        }
        for prim in prims {
            let Some(attrs) = prim.get("attributes") else { continue };
            let Some(pos_acc) = attrs.get("POSITION").and_then(|v| v.as_usize()) else { continue };
            let Some((pos_bytes, v_count, pos_stride, _)) = fetch_accessor_raw(pos_acc, 12) else { continue };
            if v_count == 0 { continue; }
            let nrm_opt = attrs.get("NORMAL").and_then(|v| v.as_usize()).and_then(|a| fetch_accessor_raw(a, 12));
            let uv_opt = attrs.get("TEXCOORD_0").and_then(|v| v.as_usize()).and_then(|a| fetch_accessor_raw(a, 8));
            let tan_opt = attrs.get("TANGENT").and_then(|v| v.as_usize()).and_then(|a| fetch_accessor_raw(a, 16));
            let col_opt = attrs.get("COLOR_0").and_then(|v| v.as_usize()).and_then(|a| {
                let acc = accessors.get(a)?;
                let comps = match acc.get("type").and_then(|v| v.as_str()) {
                    Some("VEC3") => 3usize,
                    Some("VEC4") => 4usize,
                    _ => return None,
                };
                let comp_type = acc.get("componentType").and_then(|v| v.as_usize())?;
                let comp_bytes = match comp_type {
                    5126 => 4usize, // FLOAT
                    5123 => 2usize, // UNSIGNED_SHORT (normalized)
                    5121 => 1usize, // UNSIGNED_BYTE (normalized)
                    _ => return None,
                };
                let elem_bytes = comps * comp_bytes;
                let (raw, count, stride, ct) = fetch_accessor_raw(a, elem_bytes)?;
                Some((raw, count, stride, ct, comps))
            });
            if uv_opt.is_some() { any_uv = true; }
            if col_opt.is_some() { any_color = true; }

            let base_v = mesh.positions.len() as u32;
            let ps: &[u8] = &pos_bytes;
            for v in 0..v_count {
                let p = v * pos_stride;
                if p + 12 > ps.len() { break; }
                mesh.positions.push(Vec3::new(f32_le(ps, p), f32_le(ps, p + 4), f32_le(ps, p + 8)));
            }
            let added_v = mesh.positions.len() - base_v as usize;

            if let Some((ref nb, nc, ns, _)) = nrm_opt {
                let nbs: &[u8] = nb;
                let lim = added_v.min(nc);
                for v in 0..lim {
                    let p = v * ns;
                    if p + 12 > nbs.len() { break; }
                    mesh.normals.push(Vec3::new(f32_le(nbs, p), f32_le(nbs, p + 4), f32_le(nbs, p + 8)).normalize());
                }
                while mesh.normals.len() < mesh.positions.len() {
                    mesh.normals.push(Vec3::Y);
                }
            } else {
                mesh.normals.resize(mesh.positions.len(), Vec3::Y);
            }

            if any_uv {
                if mesh.uvs.len() < base_v as usize {
                    mesh.uvs.resize(base_v as usize, Vec2::ZERO);
                }
                if let Some((ref ub, uc, us, _)) = uv_opt {
                    let ubs: &[u8] = ub;
                    let lim = added_v.min(uc);
                    for v in 0..lim {
                        let p = v * us;
                        if p + 8 > ubs.len() { break; }
                        mesh.uvs.push(Vec2::new(f32_le(ubs, p), f32_le(ubs, p + 4)));
                    }
                }
                while mesh.uvs.len() < mesh.positions.len() {
                    mesh.uvs.push(Vec2::ZERO);
                }
            }

            if let Some((ref tb, tc, ts, _)) = tan_opt {
                let tbs: &[u8] = tb;
                let lim = added_v.min(tc);
                for v in 0..lim {
                    let p = v * ts;
                    if p + 16 > tbs.len() { break; }
                    mesh.tangents.push([f32_le(tbs, p), f32_le(tbs, p + 4), f32_le(tbs, p + 8), f32_le(tbs, p + 12)]);
                }
            }

            if any_color {
                if mesh.colors.len() < base_v as usize {
                    mesh.colors.resize(base_v as usize, [1.0, 1.0, 1.0, 1.0]);
                }
                if let Some((ref cb, cc, cs, ct, comps)) = col_opt {
                    let cbs: &[u8] = cb;
                    let lim = added_v.min(cc);
                    let comp_bytes = match ct {
                        5126 => 4usize,
                        5123 => 2usize,
                        _ => 1usize,
                    };
                    let elem_bytes = comps * comp_bytes;
                    for v in 0..lim {
                        let p = v * cs;
                        if p + elem_bytes > cbs.len() { break; }
                        let read_c = |ci: usize| -> f32 {
                            let o = p + ci * comp_bytes;
                            match ct {
                                5126 => f32_le(cbs, o),
                                5123 => u16::from_le_bytes([cbs[o], cbs[o + 1]]) as f32 * (1.0 / 65535.0),
                                _ => cbs[o] as f32 * (1.0 / 255.0),
                            }
                            .clamp(0.0, 1.0)
                        };
                        let r = read_c(0);
                        let g = read_c(1);
                        let b = read_c(2);
                        let a = if comps >= 4 { read_c(3) } else { 1.0 };
                        mesh.colors.push([r, g, b, a]);
                    }
                }
                while mesh.colors.len() < mesh.positions.len() {
                    mesh.colors.push([1.0, 1.0, 1.0, 1.0]);
                }
            }

            let mat_idx = prim.get("material")
                .and_then(|v| v.as_usize())
                .and_then(|i| mat_map.get(i).copied())
                .unwrap_or(0);

            let tri_start = mesh.indices.len();
            if let Some(ia) = prim.get("indices").and_then(|v| v.as_usize()) {
                if let Some(acc) = accessors.get(ia) {
                    let count = acc.get("count").and_then(|v| v.as_usize()).unwrap_or(0);
                    let comp_type = acc.get("componentType").and_then(|v| v.as_usize()).unwrap_or(5125);
                    let elem_bytes = match comp_type { 5121 => 1usize, 5123 => 2, _ => 4 };
                    if let Some((raw, _, _, _)) = fetch_accessor_raw(ia, elem_bytes) {
                        let bs: &[u8] = &raw;
                        let n_tris = count / 3;
                        match comp_type {
                            5121 => {
                                for t in 0..n_tris {
                                    let o = t * 3;
                                    if o + 3 > bs.len() { break; }
                                    mesh.indices.push([base_v + bs[o] as u32, base_v + bs[o + 1] as u32, base_v + bs[o + 2] as u32]);
                                    mesh.tri_materials.push(mat_idx);
                                }
                            }
                            5123 => {
                                for t in 0..n_tris {
                                    let o = t * 6;
                                    if o + 6 > bs.len() { break; }
                                    let a = u16::from_le_bytes([bs[o], bs[o + 1]]) as u32;
                                    let b = u16::from_le_bytes([bs[o + 2], bs[o + 3]]) as u32;
                                    let c = u16::from_le_bytes([bs[o + 4], bs[o + 5]]) as u32;
                                    mesh.indices.push([base_v + a, base_v + b, base_v + c]);
                                    mesh.tri_materials.push(mat_idx);
                                }
                            }
                            _ => {
                                for t in 0..n_tris {
                                    let o = t * 12;
                                    if o + 12 > bs.len() { break; }
                                    let a = u32::from_le_bytes([bs[o], bs[o + 1], bs[o + 2], bs[o + 3]]);
                                    let b = u32::from_le_bytes([bs[o + 4], bs[o + 5], bs[o + 6], bs[o + 7]]);
                                    let c = u32::from_le_bytes([bs[o + 8], bs[o + 9], bs[o + 10], bs[o + 11]]);
                                    mesh.indices.push([base_v + a, base_v + b, base_v + c]);
                                    mesh.tri_materials.push(mat_idx);
                                }
                            }
                        }
                    }
                }
            } else {
                let n_tris = added_v / 3;
                for t in 0..n_tris {
                    let o = base_v + (t * 3) as u32;
                    mesh.indices.push([o, o + 1, o + 2]);
                    mesh.tri_materials.push(mat_idx);
                }
            }
            if !prov_records.is_empty() {
                let added_t = mesh.indices.len() - tri_start;
                tri_prov.resize(tri_start, u32::MAX);
                let ids_acc = prim.get("extensions")
                    .and_then(|e| e.get("SCULTA_provenance"))
                    .and_then(|p| p.get("triangles"))
                    .and_then(JVal::as_usize);
                let ct = ids_acc.and_then(|a| accessors.get(a)).and_then(|a| a.get("componentType")).and_then(JVal::as_usize);
                let eb = if ct == Some(5123) { 2 } else { 4 };
                if let Some((raw, n, stride, _)) = ids_acc.and_then(|a| fetch_accessor_raw(a, eb)) {
                    let bs: &[u8] = &raw;
                    for t in 0..n.min(added_t) {
                        let o = t * stride;
                        if o + eb > bs.len() { break; }
                        tri_prov.push(if eb == 2 {
                            u16::from_le_bytes([bs[o], bs[o + 1]]) as u32
                        } else {
                            u32::from_le_bytes([bs[o], bs[o + 1], bs[o + 2], bs[o + 3]])
                        });
                    }
                }
                tri_prov.resize(mesh.indices.len(), u32::MAX);
            }
        }
        if !prov_records.is_empty() {
            tri_prov.resize(mesh.indices.len(), u32::MAX);
            mesh.tri_provenance = tri_prov;
            mesh.provenance = prov_records;
        }
        if mesh.normals.len() != mesh.positions.len() { mesh.normals.clear(); }
        if mesh.tangents.len() != mesh.positions.len() { mesh.tangents.clear(); }
        if mesh.colors.len() != mesh.positions.len() { mesh.colors.clear(); }
        (mesh, mname)
    };

    let parsed_meshes: Vec<(Mesh, String)> = if meshes_j.len() <= 1 {
        (0..meshes_j.len()).map(parse_one_mesh).collect()
    } else {
        let mut out: Vec<Option<(Mesh, String)>> = (0..meshes_j.len()).map(|_| None).collect();
        let out_ptr = out.as_mut_ptr() as usize;
        crate::sampler::parallel_for_chunks(meshes_j.len(), |mi| {
            let item = parse_one_mesh(mi);
            // SAFETY: Each index `mi` writes exclusively to `out[mi]`.
            unsafe {
                *(out_ptr as *mut Option<(Mesh, String)>).add(mi) = Some(item);
            }
        });
        out.into_iter().flatten().collect()
    };

    let mut mesh_scene_ids: Vec<(usize, String)> = Vec::with_capacity(parsed_meshes.len());
    for (mesh, mname) in parsed_meshes {
        let s_idx = scene.add_mesh(mesh);
        mesh_scene_ids.push((s_idx, mname));
    }

    // 4. Traverse glTF node hierarchy applying Y-up -> Z-up root transform
    let nodes = root.get("nodes").and_then(|v| v.as_arr()).unwrap_or(&[]);
    let cameras_j = root.get("cameras").and_then(|v| v.as_arr()).unwrap_or(&[]);
    let khr_lights = root.get("extensions")
        .and_then(|e| e.get("KHR_lights_punctual"))
        .and_then(|kl| kl.get("lights"))
        .and_then(|l| l.as_arr())
        .unwrap_or(&[]);

    let active_scene = root.get("scene").and_then(JVal::as_usize).unwrap_or(0);
    if let Some(extras) = root.get("scenes").and_then(JVal::as_arr)
        .and_then(|scenes| scenes.get(active_scene)).and_then(|s| s.get("extras"))
    {
        if let Some(view) = extras.get("jolteon_view_transform").and_then(JVal::as_str) {
            scene.view_transform = jolteon_ir::ToneMapper::from_str_opt(view);
            scene.exposure_ev = extras.get("jolteon_exposure_ev").and_then(JVal::as_f32);
        }
        if let Some(cycles) = extras.get("jolteon_cycles") {
            if let Some(max_bounces) = cycles.get("max_bounces").and_then(JVal::as_usize) {
                scene.cycles_sampling = Some(jolteon_ir::CyclesSampling {
                    max_bounces: max_bounces.min(1024) as u32,
                    direct_clamp: cycles.get("direct_clamp").and_then(JVal::as_f32).unwrap_or(0.0),
                    indirect_clamp: cycles.get("indirect_clamp").and_then(JVal::as_f32).unwrap_or(0.0),
                });
            }
        }
        if let Some(rgb) = extras.get("jolteon_world").and_then(JVal::as_vec3) {
            scene.env.preset = jolteon_ir::EnvPreset::Solid(Vec3::from_array(rgb));
        }
        #[cfg(not(target_arch = "wasm32"))]
        if let Some(world_env) = extras.get("jolteon_world_env") {
            let resolved_path: Option<std::path::PathBuf> = world_env
                .get("path")
                .and_then(JVal::as_str)
                .map(std::path::PathBuf::from)
                .or_else(|| {
                    let ext = world_env.get("sidecar_ext").and_then(JVal::as_str)?;
                    let ext_clean = ext.trim_start_matches('.');
                    source_file.map(|p| p.with_extension(format!("world.{ext_clean}")))
                });
            if let Some(env_path) = resolved_path {
                if let Ok(bytes) = std::fs::read(&env_path) {
                    let name = env_path.to_string_lossy();
                    if let Ok(tex) = crate::env::load_env_image(&name, &bytes) {
                        let strength = world_env.get("strength").and_then(JVal::as_f32).unwrap_or(1.0);
                        let rot_deg = world_env.get("rotation_deg").and_then(JVal::as_f32).unwrap_or(0.0);
                        let bg_ev = world_env.get("bg_ev").and_then(JVal::as_f32).unwrap_or(0.0);
                        if strength <= 0.0 {
                            scene.env.preset = jolteon_ir::EnvPreset::Solid(Vec3::ZERO);
                        } else {
                            scene.env.preset = jolteon_ir::EnvPreset::Hdri(remap_blender_equirect(tex));
                            scene.env.exposure_ev = strength.log2();
                            scene.env.rotation_deg = rot_deg;
                            scene.env.bg_exposure_ev = bg_ev;
                        }
                    }
                }
            }
        }
        if let Some(world_sky) = extras.get("jolteon_world_sky") {
            let strength = world_sky.get("strength").and_then(JVal::as_f32).unwrap_or(1.0);
            if strength <= 0.0 {
                scene.env.preset = jolteon_ir::EnvPreset::Solid(Vec3::ZERO);
            } else {
                scene.env.preset = jolteon_ir::EnvPreset::PhysicalSky {
                    sun_elevation_deg: world_sky.get("sun_elevation_deg").and_then(JVal::as_f32).unwrap_or(38.0),
                    sun_azimuth_deg: world_sky.get("sun_azimuth_deg").and_then(JVal::as_f32).unwrap_or(40.0),
                    air_density: world_sky.get("air_density").and_then(JVal::as_f32).unwrap_or(1.0),
                    dust_density: world_sky.get("dust_density").and_then(JVal::as_f32).unwrap_or(1.0),
                    ozone_density: world_sky.get("ozone_density").and_then(JVal::as_f32).unwrap_or(1.0),
                    altitude_m: world_sky.get("altitude_m").and_then(JVal::as_f32).unwrap_or(0.0),
                };
                scene.env.exposure_ev = strength.log2();
                scene.env.rotation_deg = 0.0;
                scene.env.bg_exposure_ev = 0.0;
            }
        }
        if let Some(world_vol) = extras.get("jolteon_world_volume") {
            let density = world_vol.get("density").and_then(JVal::as_f32).unwrap_or(0.0).max(0.0);
            if density > 1e-6 {
                scene.volume.density = density;
                if let Some(c) = world_vol.get("color").and_then(JVal::as_vec3) {
                    scene.volume.color = Vec3::from_array(c).clamp(0.0, 1.0);
                }
                if let Some(g) = world_vol.get("anisotropy").and_then(JVal::as_f32) {
                    scene.volume.anisotropy = g.clamp(-0.95, 0.95);
                }
                if let Some(e) = world_vol.get("emission").and_then(JVal::as_vec3) {
                    scene.volume.emission = Vec3::from_array(e).max(Vec3::ZERO);
                }
            }
        }
        for area in extras.get("jolteon_area_lights").and_then(JVal::as_arr).unwrap_or_default() {
            let vector = |key| area.get(key).and_then(JVal::as_vec3).map(Vec3::from_array);
            let (Some(pos), Some(dir), Some(up), Some(color)) =
                (vector("pos"), vector("dir"), vector("up"), vector("color")) else { continue };
            let name = area.get("name").and_then(JVal::as_str).unwrap_or("area");
            let width = area.get("width").and_then(JVal::as_f32).unwrap_or(1.0);
            let height = area.get("height").and_then(JVal::as_f32).unwrap_or(width);
            let power = area.get("power").and_then(JVal::as_f32).unwrap_or(0.0);
            let mut light = if area.get("shape").and_then(JVal::as_str) == Some("DISK") {
                Light::area_disk(name, pos, pos + dir, width * 0.5, color, power)
            } else {
                Light::area_rect(name, pos, pos + dir, width, height, color, power)
            };
            light.mesh_emitter = area.get("shape").and_then(JVal::as_str) == Some("EMITTER");
            light.up = up;
            light.falloff_smooth = area.get("smooth").and_then(JVal::as_f32).unwrap_or(0.0).max(0.0);
            if let Some(profile) = area.get("profile").and_then(JVal::as_arr) {
                if profile.len() == 8 * 8 * 3 {
                    let values: Vec<f32> = profile.iter().map(|v| v.as_f32().unwrap_or_default()).collect();
                    let scale = values.iter().copied().fold(0.0f32, f32::max);
                    if scale > 0.0 {
                        let mut rgba = Vec::with_capacity(8 * 8 * 4);
                        for rgb in values.chunks_exact(3) {
                            rgba.extend(rgb.iter().map(|c| (c / scale * 255.0).round() as u8));
                            rgba.push(255);
                        }
                        let id = scene.add_texture(Texture2D::from_rgba8(name, 8, 8, rgba, false));
                        light.angular_profile = Some((id, scale));
                    }
                    light.visible_camera = area.get("camera_visible").and_then(JVal::as_bool).unwrap_or(false);
                }
            }
            scene.lights.push(light);
        }
    }

    let mut has_parent = vec![false; nodes.len()];
    for n in nodes {
        for ch in n.get("children").and_then(|v| v.as_arr()).unwrap_or(&[]) {
            if let Some(ci) = ch.as_usize() {
                if ci < has_parent.len() { has_parent[ci] = true; }
            }
        }
    }

    let mut created_objs = Vec::new();
    let mut node_objs: Vec<Vec<usize>> = vec![Vec::new(); nodes.len()];
    let mut node_worlds: Vec<Mat4> = vec![Mat4::IDENTITY; nodes.len()];
    let mut rig_lights: Vec<GlbRigLight> = Vec::new();
    let yup_to_zup = Mat4::yup_to_zup();

    #[allow(clippy::too_many_arguments)]
    fn visit_node(
        ni: usize,
        parent_m: Mat4,
        nodes: &[JVal],
        mesh_ids: &[(usize, String)],
        cameras_j: &[JVal],
        khr_lights: &[JVal],
        alias: &str,
        scene: &mut Scene,
        out_objs: &mut Vec<usize>,
        node_objs: &mut [Vec<usize>],
        node_worlds: &mut [Mat4],
        rig_lights: &mut Vec<GlbRigLight>,
    ) {
        let Some(node) = nodes.get(ni) else { return };
        let local_m = parse_gltf_node_matrix(node);
        let world_m = parent_m * local_m;
        if ni < node_worlds.len() {
            node_worlds[ni] = world_m;
        }
        let node_name = node.get("name").and_then(|v| v.as_str()).unwrap_or("");

        if let Some(mi) = node.get("mesh").and_then(|v| v.as_usize()) {
            if let Some(&(s_mesh, ref mname)) = mesh_ids.get(mi) {
                let obj_name = if !node_name.is_empty() {
                    node_name.to_string()
                } else if !mname.is_empty() {
                    mname.clone()
                } else if out_objs.is_empty() {
                    alias.to_string()
                } else {
                    format!("{alias}_{mi}")
                };
                let mut obj = SceneObject::new(0, &obj_name, s_mesh);
                obj.set_transform(world_m);
                obj.casts_shadow = node.get("extras").and_then(|e| e.get("jolteon_visible_shadow")).and_then(JVal::as_bool).unwrap_or(true);
                obj.is_collision_hull = is_collision_hull_name(&obj_name) || is_collision_hull_name(mname);
                obj.lod_level = detect_lod_level(&obj_name).max(detect_lod_level(mname));
                obj.is_hero = !obj.is_collision_hull && obj.lod_level == 0;
                let oi = scene.add_object(obj);
                out_objs.push(oi);
                node_objs[ni].push(oi);
            }
        }

        // Embedded glTF camera (first camera node becomes the active scene camera)
        if !scene.camera_from_asset {
            if let Some(ci) = node.get("camera").and_then(|v| v.as_usize()) {
                if let Some(cj) = cameras_j.get(ci) {
                    let pos = world_m.transform_point(Vec3::ZERO);
                    let fwd = world_m.transform_vector(Vec3::new(0.0, 0.0, -1.0)).normalize();
                    let up = world_m.transform_vector(Vec3::new(0.0, 1.0, 0.0)).normalize();
                    scene.camera.pos = pos;
                    scene.camera.target = pos + fwd * 5.0;
                    scene.camera.up = if up.len_sq() > 1e-4 { up } else { Vec3::Z };
                    let ctype = cj.get("type").and_then(|v| v.as_str()).unwrap_or("perspective");
                    if ctype == "orthographic" {
                        if let Some(o) = cj.get("orthographic") {
                            let xmag = o.get("xmag").and_then(|v| v.as_f32()).unwrap_or(1.0);
                            scene.camera.projection = CameraProjection::Orthographic { ortho_scale: (xmag * 2.0).max(0.01) };
                            scene.camera.z_near = o.get("znear").and_then(|v| v.as_f32()).unwrap_or(0.01).max(1e-4);
                            scene.camera.z_far = o.get("zfar").and_then(|v| v.as_f32()).unwrap_or(1000.0).max(scene.camera.z_near + 1.0);
                        }
                    } else if let Some(p) = cj.get("perspective") {
                        scene.camera.projection = CameraProjection::Perspective;
                        if let Some(yfov) = p.get("yfov").and_then(|v| v.as_f32()) {
                            scene.camera.fov_y_deg = yfov.to_degrees().clamp(5.0, 150.0);
                        }
                        scene.camera.z_near = p.get("znear").and_then(|v| v.as_f32()).unwrap_or(0.01).max(1e-4);
                        scene.camera.z_far = p.get("zfar").and_then(|v| v.as_f32()).unwrap_or(1000.0).max(scene.camera.z_near + 1.0);
                    }
                    if let Some(camera) = cj.get("extras").and_then(|e| e.get("jolteon_camera")) {
                        if let Some(mm) = camera.get("lens_mm").and_then(JVal::as_f32) { scene.camera.focal_length_mm = mm; }
                        if let Some(f) = camera.get("fstop").and_then(JVal::as_f32) { scene.camera.f_stop = f; }
                        if let Some(d) = camera.get("focus").and_then(JVal::as_f32) { scene.camera.focus_distance = d; }
                        scene.camera.aperture_blades = camera.get("blades").and_then(JVal::as_usize).unwrap_or(0).min(64) as u32;
                        scene.camera.aperture_rotation = camera.get("rotation").and_then(JVal::as_f32).unwrap_or(0.0);
                        scene.camera.aperture_ratio = camera.get("ratio").and_then(JVal::as_f32).unwrap_or(1.0).max(0.01);
                        if let Some(x) = camera.get("shift_x").and_then(JVal::as_f32) { scene.camera.shift_x = x; }
                        if let Some(y) = camera.get("shift_y").and_then(JVal::as_f32) { scene.camera.shift_y = y; }
                    }
                    scene.camera_from_asset = true;
                }
            }
        }

        // KHR_lights_punctual (directional, point, spot)
        if let Some(li) = node.get("extensions").and_then(|e| e.get("KHR_lights_punctual")).and_then(|l| l.get("light")).and_then(|v| v.as_usize()) {
            if let Some(lj) = khr_lights.get(li) {
                let col = lj.get("color").and_then(|v| v.as_vec3()).map(Vec3::from_array).unwrap_or(Vec3::ONE);
                let intensity = lj.get("intensity").and_then(|v| v.as_f32()).unwrap_or(100.0);
                let ltype = lj.get("type").and_then(|v| v.as_str()).unwrap_or("point");
                let pos = world_m.transform_point(Vec3::ZERO);
                let dir = world_m.transform_vector(Vec3::new(0.0, 0.0, -1.0)).normalize();
                let lname = lj.get("name").and_then(|v| v.as_str()).unwrap_or("gltf_light");
                let property = |key| node.get("extras").and_then(|e| e.get(key)).and_then(JVal::as_f32);
                let radius = property("jolteon_light_radius").unwrap_or(0.05);
                let col = node.get("extras").and_then(|e| e.get("jolteon_light_color"))
                    .and_then(JVal::as_vec3).map(Vec3::from_array).unwrap_or(col);
                let intensity = property("jolteon_light_power").unwrap_or(intensity);
                let mut light = match ltype {
                    "directional" => Light::sun(lname, -dir, col, intensity, property("jolteon_sun_angle").unwrap_or(0.53)),
                    "spot" => {
                        let spot = lj.get("spot");
                        let inner = spot.and_then(|s| s.get("innerConeAngle")).and_then(|v| v.as_f32()).unwrap_or(0.0);
                        let outer = spot.and_then(|s| s.get("outerConeAngle")).and_then(|v| v.as_f32()).unwrap_or(0.7854);
                        let blend = if outer > 1e-4 { (1.0 - inner / outer).clamp(0.0, 1.0) } else { 0.15 };
                        Light::spot(lname, pos, dir, col, intensity, outer * 2.0, blend, radius)
                    }
                    _ => Light::point(lname, pos, col, intensity, radius),
                };
                light.falloff_smooth = property("jolteon_falloff_smooth").unwrap_or(0.0).max(0.0);
                let scene_light_idx = scene.lights.len();
                let light_id = node
                    .get("extras")
                    .and_then(|e| e.get("blueDraftLightId"))
                    .and_then(JVal::as_str)
                    .map(ToString::to_string)
                    .unwrap_or_else(|| lname.to_string());
                let light_mount = node
                    .get("extras")
                    .and_then(|e| e.get("blueDraftMount"))
                    .and_then(JVal::as_str)
                    .map(ToString::to_string);
                rig_lights.push(GlbRigLight {
                    node_idx: ni,
                    scene_light_idx,
                    id: light_id,
                    name: lname.to_string(),
                    mount: light_mount,
                    rest_light: light.clone(),
                });
                scene.lights.push(light);
            }
        }

        for ch in node.get("children").and_then(|v| v.as_arr()).unwrap_or(&[]) {
            if let Some(ci) = ch.as_usize() {
                visit_node(
                    ci,
                    world_m,
                    nodes,
                    mesh_ids,
                    cameras_j,
                    khr_lights,
                    alias,
                    scene,
                    out_objs,
                    node_objs,
                    node_worlds,
                    rig_lights,
                );
            }
        }
    }

    let mut rig_roots = Vec::new();
    if nodes.is_empty() {
        for (mi, &(s_mesh, ref mname)) in mesh_scene_ids.iter().enumerate() {
            let name = if !mname.is_empty() { mname.clone() } else if mi == 0 { alias.to_string() } else { format!("{alias}_{mi}") };
            let mut obj = SceneObject::new(0, &name, s_mesh);
            obj.set_transform(yup_to_zup);
            obj.is_collision_hull = is_collision_hull_name(&name);
            obj.lod_level = detect_lod_level(&name);
            obj.is_hero = !obj.is_collision_hull && obj.lod_level == 0;
            created_objs.push(scene.add_object(obj));
        }
    } else {
        for ni in 0..nodes.len() {
            if !has_parent[ni] {
                rig_roots.push(ni);
                visit_node(
                    ni,
                    yup_to_zup,
                    nodes,
                    &mesh_scene_ids,
                    cameras_j,
                    khr_lights,
                    alias,
                    scene,
                    &mut created_objs,
                    &mut node_objs,
                    &mut node_worlds,
                    &mut rig_lights,
                );
            }
        }
    }

    // 5. Import Sculta world-space OBB decal projection frames (`asset.extras.sculta_decals`)
    if let Some(extras) = root.get("asset").and_then(|a| a.get("extras")) {
        let is_yup = extras
            .get("sculta_yup")
            .and_then(JVal::as_bool)
            .unwrap_or(true);
        let xform = if is_yup { yup_to_zup } else { Mat4::IDENTITY };
        if let Some(decals_arr) = extras.get("sculta_decals").and_then(JVal::as_arr) {
            for dj in decals_arr {
                let Some(name) = dj.get("name").and_then(JVal::as_str) else {
                    continue;
                };
                let (Some(orig), Some(right), Some(up), Some(normal), Some(sz)) = (
                    dj.get("origin").and_then(JVal::as_vec3),
                    dj.get("right").and_then(JVal::as_vec3),
                    dj.get("up").and_then(JVal::as_vec3),
                    dj.get("normal").and_then(JVal::as_vec3),
                    dj.get("size").and_then(JVal::as_vec3),
                ) else {
                    continue;
                };
                let target_part = dj
                    .get("part")
                    .or_else(|| dj.get("target"))
                    .and_then(JVal::as_str)
                    .map(ToString::to_string);
                let default_preset = dj
                    .get("mode")
                    .and_then(JVal::as_str)
                    .and_then(jolteon_ir::DecalPreset::from_str_opt)
                    .unwrap_or(jolteon_ir::DecalPreset::Silkscreen);

                let bind_obj_idx = target_part.as_deref().and_then(|pname| {
                    created_objs
                        .iter()
                        .copied()
                        .find(|&oi| scene.objects[oi].name == pname)
                });
                let bind_world_from_local = bind_obj_idx
                    .map(|oi| scene.objects[oi].transform)
                    .unwrap_or(Mat4::IDENTITY);

                let anchor = jolteon_ir::DecalAnchor {
                    name: name.to_string(),
                    target_part,
                    bind_obj_idx,
                    bind_world_from_local,
                    origin: xform.transform_point(Vec3::from_array(orig)),
                    right: xform.transform_vector(Vec3::from_array(right)).normalize(),
                    up: xform.transform_vector(Vec3::from_array(up)).normalize(),
                    normal: xform.transform_vector(Vec3::from_array(normal)).normalize(),
                    size: Vec3::from_array(sz),
                    default_preset,
                };
                if let Some(existing) = scene.decal_anchors.iter_mut().find(|a| a.name == name) {
                    *existing = anchor;
                } else {
                    scene.decal_anchors.push(anchor);
                }
            }
        }
    }

    // 6. Build rigid animation rig (node TRS + animation clips) for in-memory pose evaluation.
    let rig_nodes: Vec<GlbRigNode> = nodes
        .iter()
        .enumerate()
        .map(|(ni, node)| {
            let rest_matrix = node.get("matrix").and_then(|v| v.as_arr()).and_then(|m| {
                if m.len() != 16 {
                    return None;
                }
                let mut cols = [[0.0f32; 4]; 4];
                for c in 0..4 {
                    for r in 0..4 {
                        cols[c][r] = m[c * 4 + r].as_f32().unwrap_or(if c == r { 1.0 } else { 0.0 });
                    }
                }
                Some(Mat4 { cols })
            });
            let rest_t = node.get("translation").and_then(|v| v.as_vec3()).map(Vec3::from_array).unwrap_or(Vec3::ZERO);
            let rest_r = node.get("rotation").and_then(|v| v.as_arr()).and_then(|a| {
                if a.len() == 4 { Some([a[0].as_f32()?, a[1].as_f32()?, a[2].as_f32()?, a[3].as_f32()?]) } else { None }
            }).unwrap_or([0.0, 0.0, 0.0, 1.0]);
            let rest_s = node.get("scale").and_then(|v| v.as_vec3()).map(Vec3::from_array).unwrap_or(Vec3::ONE);
            let children = node
                .get("children")
                .and_then(|v| v.as_arr())
                .map(|arr| arr.iter().filter_map(JVal::as_usize).collect())
                .unwrap_or_default();
            let name = node
                .get("name")
                .and_then(|v| v.as_str())
                .unwrap_or("")
                .to_string();
            let placement_id = node
                .get("extras")
                .and_then(|e| e.get("blueDraftPlacementId"))
                .and_then(JVal::as_str)
                .map(ToString::to_string);
            GlbRigNode {
                name,
                placement_id,
                rest_matrix,
                rest_t,
                rest_r,
                rest_s,
                rest_world_zup: node_worlds.get(ni).copied().unwrap_or(Mat4::IDENTITY),
                children,
                scene_objs: std::mem::take(&mut node_objs[ni]),
            }
        })
        .collect();

    let mut rig_clips = Vec::new();
    for (ai, anim) in root.get("animations").and_then(|v| v.as_arr()).unwrap_or(&[]).iter().enumerate() {
        let cname = anim
            .get("name")
            .and_then(|v| v.as_str())
            .map(ToString::to_string)
            .unwrap_or_else(|| format!("clip_{ai}"));
        let samplers = anim.get("samplers").and_then(|v| v.as_arr()).unwrap_or(&[]);
        let channels = anim.get("channels").and_then(|v| v.as_arr()).unwrap_or(&[]);
        let mut tracks = Vec::new();
        let mut duration_s = 0.0f32;
        for ch in channels {
            let Some(target) = ch.get("target") else { continue };
            let Some(node) = target.get("node").and_then(JVal::as_usize) else { continue };
            let path = match target.get("path").and_then(JVal::as_str) {
                Some("translation") => GlbTrackPath::Translation,
                Some("rotation") => GlbTrackPath::Rotation,
                Some("scale") => GlbTrackPath::Scale,
                _ => continue,
            };
            let Some(si) = ch.get("sampler").and_then(JVal::as_usize) else { continue };
            let Some(samp) = samplers.get(si) else { continue };
            let Some(in_acc) = samp.get("input").and_then(JVal::as_usize) else { continue };
            let Some(out_acc) = samp.get("output").and_then(JVal::as_usize) else { continue };
            let interp = match samp.get("interpolation").and_then(JVal::as_str) {
                Some("STEP") => GlbInterp::Step,
                Some("CUBICSPLINE") => GlbInterp::CubicSpline,
                _ => GlbInterp::Linear,
            };
            let Some((tb, tc, ts, t_ct)) = fetch_accessor_raw(in_acc, 4) else { continue };
            if t_ct != 5126 || tc == 0 { continue; }
            let read_f32 = |b: &[u8], o: usize| f32::from_le_bytes([b[o], b[o + 1], b[o + 2], b[o + 3]]);
            let mut times = Vec::with_capacity(tc);
            for k in 0..tc {
                let p = k * ts;
                if p + 4 > tb.len() { break; }
                let t = read_f32(&tb, p);
                duration_s = duration_s.max(t);
                times.push(t);
            }
            let comps = if path == GlbTrackPath::Rotation { 4usize } else { 3usize };
            let Some((vb, vc, vs, v_ct)) = fetch_accessor_raw(out_acc, comps * 4) else { continue };
            if v_ct != 5126 { continue; }
            let expected = if interp == GlbInterp::CubicSpline { times.len() * 3 } else { times.len() };
            if vc < expected { continue; }
            let mut values = Vec::with_capacity(expected);
            for k in 0..expected {
                let p = k * vs;
                if p + comps * 4 > vb.len() { break; }
                let x = read_f32(&vb, p);
                let y = read_f32(&vb, p + 4);
                let z = read_f32(&vb, p + 8);
                let w = if comps == 4 { read_f32(&vb, p + 12) } else { 0.0 };
                values.push([x, y, z, w]);
            }
            if values.len() == expected {
                tracks.push(GlbTrack { node, path, interp, times, values });
            }
        }
        rig_clips.push(GlbClip { name: cname, duration_s, tracks });
    }

    let mut actor_nodes: BTreeMap<String, usize> = BTreeMap::new();
    for (ni, rn) in rig_nodes.iter().enumerate() {
        if let Some(ref pid) = rn.placement_id {
            actor_nodes.entry(pid.clone()).or_insert(ni);
        }
    }
    let mut actor_pivots: BTreeMap<String, BTreeMap<String, usize>> = BTreeMap::new();
    let mut actor_scene_objs: BTreeMap<String, Vec<usize>> = BTreeMap::new();
    fn collect_actor_descendants(
        ni: usize,
        root_ni: usize,
        nodes: &[GlbRigNode],
        pivots: &mut BTreeMap<String, usize>,
        objs: &mut Vec<usize>,
    ) {
        let Some(rn) = nodes.get(ni) else { return };
        objs.extend_from_slice(&rn.scene_objs);
        if ni != root_ni && !rn.name.is_empty() {
            pivots.entry(rn.name.clone()).or_insert(ni);
        }
        for &ci in &rn.children {
            if ci < nodes.len() {
                collect_actor_descendants(ci, root_ni, nodes, pivots, objs);
            }
        }
    }
    for (aid, &ani) in &actor_nodes {
        let mut pivots = BTreeMap::new();
        let mut objs = Vec::new();
        collect_actor_descendants(ani, ani, &rig_nodes, &mut pivots, &mut objs);
        actor_pivots.insert(aid.clone(), pivots);
        actor_scene_objs.insert(aid.clone(), objs);
    }

    let rig = GlbRig {
        nodes: rig_nodes,
        roots: rig_roots,
        clips: rig_clips,
        lights: rig_lights,
        actor_nodes,
        actor_pivots,
        actor_scene_objs,
    };

    Ok((created_objs, rig))
}

fn parse_uv_transform(tt: &JVal) -> UvTransform {
    let mut uv = UvTransform::default();
    if let Some(o) = tt.get("offset").and_then(|v| v.as_arr()) {
        if o.len() >= 2 { uv.offset = [o[0].as_f32().unwrap_or(0.0), o[1].as_f32().unwrap_or(0.0)]; }
    }
    if let Some(s) = tt.get("scale").and_then(|v| v.as_arr()) {
        if s.len() >= 2 { uv.scale = [s[0].as_f32().unwrap_or(1.0), s[1].as_f32().unwrap_or(1.0)]; }
    }
    if let Some(r) = tt.get("rotation").and_then(|v| v.as_f32()) { uv.rotation = r; }
    uv
}

fn parse_gltf_node_matrix(node: &JVal) -> Mat4 {
    if let Some(m) = node.get("matrix").and_then(|v| v.as_arr()) {
        if m.len() == 16 {
            let mut cols = [[0.0f32; 4]; 4];
            for c in 0..4 {
                for r in 0..4 {
                    cols[c][r] = m[c * 4 + r].as_f32().unwrap_or(if c == r { 1.0 } else { 0.0 });
                }
            }
            return Mat4 { cols };
        }
    }
    let t = node.get("translation").and_then(|v| v.as_vec3()).map(Vec3::from_array).unwrap_or(Vec3::ZERO);
    let r = node.get("rotation").and_then(|v| v.as_arr()).and_then(|a| {
        if a.len() == 4 { Some([a[0].as_f32()?, a[1].as_f32()?, a[2].as_f32()?, a[3].as_f32()?]) } else { None }
    }).unwrap_or([0.0, 0.0, 0.0, 1.0]);
    let s = node.get("scale").and_then(|v| v.as_vec3()).map(Vec3::from_array).unwrap_or(Vec3::ONE);
    Mat4::from_translation(t) * Mat4::from_quat(r) * Mat4::from_scale(s)
}

// ─────────────────────────────────────────────────────────────────────────────
// Wavefront `.obj` Loader
// ─────────────────────────────────────────────────────────────────────────────

pub fn load_obj(scene: &mut Scene, bytes: &[u8], alias: &str) -> Result<Vec<usize>, String> {
    let text = std::str::from_utf8(bytes).map_err(|_| "obj: invalid utf8")?;
    let mut raw_v = Vec::<Vec3>::new();
    let mut raw_vn = Vec::<Vec3>::new();
    let mut raw_vt = Vec::<Vec2>::new();
    let mut mesh = Mesh { name: alias.into(), ..Mesh::default() };

    for line in text.lines() {
        let line = line.trim();
        if line.is_empty() || line.starts_with('#') { continue; }
        let mut it = line.split_whitespace();
        let Some(cmd) = it.next() else { continue };
        match cmd {
            "v" => {
                let x: f32 = it.next().and_then(|s| s.parse().ok()).unwrap_or(0.0);
                let y: f32 = it.next().and_then(|s| s.parse().ok()).unwrap_or(0.0);
                let z: f32 = it.next().and_then(|s| s.parse().ok()).unwrap_or(0.0);
                raw_v.push(Vec3::new(x, y, z));
            }
            "vn" => {
                let x: f32 = it.next().and_then(|s| s.parse().ok()).unwrap_or(0.0);
                let y: f32 = it.next().and_then(|s| s.parse().ok()).unwrap_or(0.0);
                let z: f32 = it.next().and_then(|s| s.parse().ok()).unwrap_or(1.0);
                raw_vn.push(Vec3::new(x, y, z).normalize());
            }
            "vt" => {
                let u: f32 = it.next().and_then(|s| s.parse().ok()).unwrap_or(0.0);
                let v: f32 = it.next().and_then(|s| s.parse().ok()).unwrap_or(0.0);
                raw_vt.push(Vec2::new(u, v));
            }
            "f" => {
                let mut face_verts = Vec::new();
                for tok in it {
                    let parts: Vec<&str> = tok.split('/').collect();
                    let vi = parse_obj_idx(parts[0], raw_v.len());
                    let Some(vi) = vi else { continue };
                    let ti = parts.get(1).and_then(|s| parse_obj_idx(s, raw_vt.len()));
                    let ni = parts.get(2).and_then(|s| parse_obj_idx(s, raw_vn.len()));
                    let out_i = mesh.positions.len() as u32;
                    mesh.positions.push(raw_v[vi]);
                    if let Some(ni) = ni { mesh.normals.push(raw_vn[ni]); }
                    if let Some(ti) = ti { mesh.uvs.push(raw_vt[ti]); }
                    face_verts.push(out_i);
                }
                for k in 1..face_verts.len().saturating_sub(1) {
                    mesh.indices.push([face_verts[0], face_verts[k], face_verts[k + 1]]);
                    mesh.tri_materials.push(0);
                }
            }
            _ => {}
        }
    }
    if mesh.positions.is_empty() { return Err("obj: no vertices found".into()); }
    if mesh.normals.len() != mesh.positions.len() { mesh.normals.clear(); }
    if mesh.uvs.len() != mesh.positions.len() { mesh.uvs.clear(); }
    let m_idx = scene.add_mesh(mesh);
    let obj = SceneObject::new(0, alias, m_idx);
    Ok(vec![scene.add_object(obj)])
}

fn parse_obj_idx(s: &str, len: usize) -> Option<usize> {
    if s.is_empty() { return None; }
    let i: isize = s.parse().ok()?;
    let idx = if i < 0 { (len as isize + i) as usize } else { (i - 1) as usize };
    if idx < len { Some(idx) } else { None }
}

// ─────────────────────────────────────────────────────────────────────────────
// Binary & ASCII `.stl` Loader
// ─────────────────────────────────────────────────────────────────────────────

pub fn load_stl(scene: &mut Scene, bytes: &[u8], alias: &str) -> Result<Vec<usize>, String> {
    let mut mesh = Mesh { name: alias.into(), ..Mesh::default() };
    let is_binary = bytes.len() >= 84 && {
        let count = u32::from_le_bytes([bytes[80], bytes[81], bytes[82], bytes[83]]) as usize;
        84 + count * 50 == bytes.len()
    };

    if is_binary {
        let count = u32::from_le_bytes([bytes[80], bytes[81], bytes[82], bytes[83]]) as usize;
        mesh.positions.reserve(count * 3);
        mesh.normals.reserve(count * 3);
        mesh.indices.reserve(count);
        for t in 0..count {
            let o = 84 + t * 50;
            let rd = |off: usize| f32::from_le_bytes([bytes[off], bytes[off + 1], bytes[off + 2], bytes[off + 3]]);
            let v0 = Vec3::new(rd(o + 12), rd(o + 16), rd(o + 20));
            let v1 = Vec3::new(rd(o + 24), rd(o + 28), rd(o + 32));
            let v2 = Vec3::new(rd(o + 36), rd(o + 40), rd(o + 44));
            let fn_ = (v1 - v0).cross(v2 - v0).normalize();
            let base = mesh.positions.len() as u32;
            mesh.positions.extend_from_slice(&[v0, v1, v2]);
            mesh.normals.extend_from_slice(&[fn_, fn_, fn_]);
            mesh.indices.push([base, base + 1, base + 2]);
            mesh.tri_materials.push(0);
        }
    } else {
        let text = std::str::from_utf8(bytes).map_err(|_| "stl: invalid ascii utf8")?;
        let mut tri_v = Vec::with_capacity(3);
        for line in text.lines() {
            let t = line.trim();
            if let Some(rest) = t.strip_prefix("vertex ") {
                let mut it = rest.split_whitespace();
                let x: f32 = it.next().and_then(|s| s.parse().ok()).unwrap_or(0.0);
                let y: f32 = it.next().and_then(|s| s.parse().ok()).unwrap_or(0.0);
                let z: f32 = it.next().and_then(|s| s.parse().ok()).unwrap_or(0.0);
                tri_v.push(Vec3::new(x, y, z));
                if tri_v.len() == 3 {
                    let fn_ = (tri_v[1] - tri_v[0]).cross(tri_v[2] - tri_v[0]).normalize();
                    let base = mesh.positions.len() as u32;
                    mesh.positions.extend_from_slice(&tri_v);
                    mesh.normals.extend_from_slice(&[fn_, fn_, fn_]);
                    mesh.indices.push([base, base + 1, base + 2]);
                    mesh.tri_materials.push(0);
                    tri_v.clear();
                }
            }
        }
    }
    if mesh.indices.is_empty() { return Err("stl: no triangles found".into()); }
    let m_idx = scene.add_mesh(mesh);
    Ok(vec![scene.add_object(SceneObject::new(0, alias, m_idx))])
}

// ─────────────────────────────────────────────────────────────────────────────
// Minimal OpenUSD (`.usda`) ASCII Loader (supports Hullyeah `.usda` exports!)
// ─────────────────────────────────────────────────────────────────────────────

pub fn load_usda(scene: &mut Scene, bytes: &[u8], alias: &str) -> Result<Vec<usize>, String> {
    let text = std::str::from_utf8(bytes).map_err(|_| "usda: invalid utf8")?;
    let y_up = text.contains("upAxis = \"Y\"");
    let mut created = Vec::new();
    let mut search_from = 0usize;

    while let Some(rel) = text[search_from..].find("def Mesh \"") {
        let start = search_from + rel + 10;
        let Some(end_q) = text[start..].find('"') else { break };
        let mesh_name = &text[start..start + end_q];
        let body_start = start + end_q;
        let Some(brace_open) = text[body_start..].find('{') else { break };
        let block_start = body_start + brace_open + 1;
        // Find matching closing brace
        let mut depth = 1i32;
        let mut block_end = block_start;
        for (off, ch) in text[block_start..].char_indices() {
            if ch == '{' { depth += 1; }
            else if ch == '}' {
                depth -= 1;
                if depth == 0 { block_end = block_start + off; break; }
            }
        }
        let block = &text[block_start..block_end];
        search_from = block_end + 1;

        let points = parse_usda_vec3_array(block, "points = [");
        let counts = parse_usda_u32_array(block, "faceVertexCounts = [");
        let f_idx = parse_usda_u32_array(block, "faceVertexIndices = [");
        if points.is_empty() || f_idx.is_empty() { continue; }

        let mut mesh = Mesh {
            name: if mesh_name.is_empty() { alias.into() } else { mesh_name.into() },
            positions: points,
            ..Mesh::default()
        };
        let mut cursor = 0usize;
        for &c in &counts {
            let c = c as usize;
            if cursor + c > f_idx.len() { break; }
            for k in 1..c.saturating_sub(1) {
                mesh.indices.push([f_idx[cursor], f_idx[cursor + k], f_idx[cursor + k + 1]]);
                mesh.tri_materials.push(0);
            }
            cursor += c;
        }
        let m_idx = scene.add_mesh(mesh);
        let mut obj = SceneObject::new(0, mesh_name, m_idx);
        if y_up { obj.set_transform(Mat4::yup_to_zup()); }
        obj.is_collision_hull = is_collision_hull_name(mesh_name) || block.contains("CollisionAPI");
        obj.lod_level = detect_lod_level(mesh_name);
        obj.is_hero = !obj.is_collision_hull && obj.lod_level == 0;
        created.push(scene.add_object(obj));
    }

    if created.is_empty() {
        return Err("usda: no `def Mesh` prims found".into());
    }
    Ok(created)
}

fn parse_usda_vec3_array(block: &str, marker: &str) -> Vec<Vec3> {
    let Some(s) = block.find(marker) else { return Vec::new() };
    let rest = &block[s + marker.len()..];
    let Some(e) = rest.find(']') else { return Vec::new() };
    let inner = &rest[..e];
    let mut out = Vec::new();
    let mut cur = inner;
    while let Some(o) = cur.find('(') {
        let after = &cur[o + 1..];
        let Some(c) = after.find(')') else { break };
        let nums: Vec<f32> = after[..c].split(',').filter_map(|p| p.trim().parse().ok()).collect();
        if nums.len() >= 3 { out.push(Vec3::new(nums[0], nums[1], nums[2])); }
        cur = &after[c + 1..];
    }
    out
}

fn parse_usda_u32_array(block: &str, marker: &str) -> Vec<u32> {
    let Some(s) = block.find(marker) else { return Vec::new() };
    let rest = &block[s + marker.len()..];
    let Some(e) = rest.find(']') else { return Vec::new() };
    rest[..e].split(',').filter_map(|p| p.trim().parse().ok()).collect()
}

/// Remap an equirectangular environment image from Blender Cycles' horizontal convention
/// (`u_blender = (0.5 - atan2(y, x) / TAU) mod 1`) into Jolteon's (`u = atan2(y, x) / TAU`).
#[cfg(not(target_arch = "wasm32"))]
fn remap_blender_equirect(mut tex: Texture2D) -> Texture2D {
    let w = tex.width as usize;
    let h = tex.height as usize;
    if w < 2 || h == 0 || tex.rgba32f.len() < w * h * 4 {
        return tex;
    }
    let mut remapped = vec![0.0f32; w * h * 4];
    let half = w / 2;
    for y in 0..h {
        let row_off = y * w * 4;
        for x in 0..w {
            let src_x = (half + w - 1 - x) % w;
            let s = row_off + src_x * 4;
            let d = row_off + x * 4;
            remapped[d..d + 4].copy_from_slice(&tex.rgba32f[s..s + 4]);
        }
    }
    tex.rgba32f = std::sync::Arc::new(remapped);
    tex
}
