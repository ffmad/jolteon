//! Optics and shutter state for an already-mounted scene. Each request supplies
//! a complete pose. An interrupted exposure must never leak into another shot.
use super::{fs, JVal, Path, RenderConfig, RenderEngineKind, ToneMapper, Vec3};
use jolteon_cpu::postfx::{resolve_to_rgba8, RenderBuffers};
use jolteon_ir::Camera;

fn scalar(req: &JVal, name: &str, fallback: f32, lo: f32, hi: f32) -> Result<f32, String> {
    match req.get(name) {
        None => Ok(fallback),
        Some(value) => value
            .as_f32()
            .filter(|v| (lo..=hi).contains(v))
            .ok_or_else(|| format!("render: {name} must be in [{lo}, {hi}]")),
    }
}

fn uint(req: &JVal, name: &str, fallback: usize, lo: usize, hi: usize) -> Result<usize, String> {
    match req.get(name) {
        None => Ok(fallback),
        Some(JVal::Num(n)) if n.fract() == 0. && (lo as f64..=hi as f64).contains(n) => {
            Ok(*n as usize)
        }
        _ => Err(format!("render: {name} must be an integer in [{lo}, {hi}]")),
    }
}

/// Convert all camera quantities together. In particular, changing fov also
/// changes the entrance pupil, following the Jolt camera(fov=...) convention.
pub(super) fn camera(
    req: &JVal,
    pos: Vec3,
    target: Vec3,
    custom_up: Option<Vec3>,
) -> Result<Camera, String> {
    let fov = scalar(req, "fov", 45., 1., 175.)?;
    let roll = scalar(req, "roll", 0., -720., 720.)?.to_radians();
    let fstop = scalar(req, "fstop", 0., 0., 64.)?;
    let focus = scalar(req, "focus", 5., 0.05, 1e5)?;
    if fstop > 0. && (fstop <= 0.05 || focus <= 0.05) {
        return Err("render: physical aperture requires fstop and focus > 0.05".into());
    }
    let [sx, sy] = match req.get("shift") {
        None => [0.; 2],
        Some(JVal::Arr(a)) if a.len() == 2 => {
            let component = |i: usize| {
                a[i].as_f32()
                    .filter(|n| n.is_finite())
                    .ok_or("render: shift requires two finite values")
            };
            [component(0)?, component(1)?]
        }
        _ => return Err("render: shift requires two finite values".into()),
    };
    let delta = target - pos;
    if !delta.len_sq().is_finite() || delta.len_sq() < 1e-12 {
        return Err("render: camera eye and target must be distinct finite points".into());
    }
    let forward = delta.normalize();
    // Match buildRolledCameraMatrix in Companion: positive roll brings the
    // original right axis towards the original up axis.
    let up_ref = custom_up.unwrap_or_else(|| {
        if forward.z.abs() > 0.995 {
            Vec3::Y
        } else {
            Vec3::Z
        }
    });
    let right = forward.cross(up_ref);
    if !right.len_sq().is_finite() || right.len_sq() < 1e-12 {
        return Err("render: up_vec must be non-zero and transverse to the view".into());
    }
    let right = right.normalize();
    let up = right.cross(forward) * roll.cos() - right * roll.sin();
    let default = Camera::default();
    Ok(Camera {
        pos,
        target,
        up,
        fov_y_deg: fov,
        focal_length_mm: (0.5 * default.sensor_width_mm / (0.5 * fov.to_radians()).tan()).max(1.0),
        shift_x: sx,
        shift_y: sy,
        f_stop: fstop,
        focus_distance: focus,
        ..default
    })
}

/// First-hit ray length -> axial camera distance. Pinhole RT with a single
/// sample gives exact pixel-centre rays. Jittered / thin-lens paths give an
/// estimate at the pixel centre, so picking should use the pinhole pass.
fn axial_depth(d: f32, x: u32, y: u32, w: u32, h: u32, cam: &Camera) -> f32 {
    if !d.is_finite() || d <= 0. || d >= 1e20 {
        return 0.;
    }
    let t = (0.5 * cam.fov_y_deg.to_radians()).tan();
    let sx = ((2. * x as f32 + 1.) / w as f32 - 1. + 2. * cam.shift_x) * t * (w as f32 / h as f32);
    let sy = (1. - (2. * y as f32 + 1.) / h as f32 + 2. * cam.shift_y) * t;
    d / (1. + sx * sx + sy * sy).sqrt()
}

pub(super) fn write_focus_depth(
    path: &str,
    buffers: &RenderBuffers,
    cfg: &RenderConfig,
    cam: &Camera,
    gpu: bool,
) -> Result<(), String> {
    use std::io::{BufWriter, Write};
    let p = Path::new(path);
    let save = || -> std::io::Result<()> {
        if let Some(dir) = p.parent().filter(|d| !d.as_os_str().is_empty()) {
            fs::create_dir_all(dir)?;
        }
        let mut file = BufWriter::new(fs::File::create(p)?);
        for y in 0..cfg.height {
            let v = y * buffers.height / cfg.height;
            for x in 0..cfg.width {
                let u = x * buffers.width / cfg.width;
                let d = buffers.depth[(v * buffers.width + u) as usize];
                // CPU realtime and fast store camera-space z already.
                // All GPU paths and CPU PT store first-hit ray distance.
                let z = if gpu || cfg.engine == RenderEngineKind::Path {
                    axial_depth(d, u, v, buffers.width, buffers.height, cam)
                } else if d.is_finite() && d > 0. && d < 1e20 {
                    d
                } else {
                    0.
                };
                file.write_all(&z.to_le_bytes())?;
            }
        }
        file.flush()
    };
    save().map_err(|e| format!("write focus_depth_out '{path}': {e}"))
}

/// Metadata that must stay constant for the duration of a shutter interval.
/// Camera, lights, pose, exposure and RNG seed are deliberately independent.
#[derive(PartialEq)]
struct ExposureKey {
    frame: usize,
    out: String,
    count: usize,
    size: (u32, u32),
    engine: RenderEngineKind,
    spp: u32,
    tone: ToneMapper,
    strict: bool,
}

pub(super) struct Shutter {
    key: ExposureKey,
    next: usize,
    sum: Vec<Vec3>,
    pub(super) first_failure: Option<usize>,
}

impl Shutter {
    pub(super) fn start(
        previous: Option<Self>,
        req: &JVal,
        cfg: &RenderConfig,
        out: &str,
    ) -> Result<Option<Self>, String> {
        let count = uint(req, "shutter_samples", 1, 1, 8)?;
        let index = uint(req, "shutter_index", 0, 0, count - 1)?;
        if count == 1 {
            return Ok(None);
        }
        if cfg.rt_render_scale != 1. || cfg.auto_exposure || cfg.transparent_bg {
            return Err("render: multi-sample shutter requires full size, manual exposure and opaque output".into());
        }
        if req.get("frame").is_none() || req.get("shutter_index").is_none() {
            return Err("render: shutter_samples > 1 requires frame and shutter_index".into());
        }
        let key = ExposureKey {
            frame: uint(req, "frame", 0, 0, u32::MAX as usize)?,
            out: out.into(),
            count,
            size: (cfg.width, cfg.height),
            engine: cfg.engine,
            spp: cfg.spp,
            tone: cfg.tonemap,
            strict: cfg.strict,
        };
        if index == 0 {
            return Ok(Some(Self {
                key,
                next: 0,
                sum: Vec::new(),
                first_failure: None,
            }));
        }
        previous
            .filter(|s| s.key == key && s.next == index)
            .map(Some)
            .ok_or_else(|| {
                "render: interrupted or mismatched shutter sequence, restart at index 0".into()
            })
    }

    pub(super) fn info(&self) -> String {
        let index = self.next;
        let count = self.key.count;
        format!(r#""shutter_index":{index},"shutter_samples":{count},"#)
    }

    /// Accumulate exposure-weighted scene-linear radiance. Only the final
    /// sample supplies depth and mask, so send the centre pose last.
    pub(super) fn integrate(
        &mut self,
        buf: &mut RenderBuffers,
        cfg: &RenderConfig,
        pass: bool,
    ) -> Result<Option<Vec<u8>>, String> {
        if (buf.width, buf.height) != self.key.size {
            return Err("render: shutter buffer does not match requested size".into());
        }
        if !pass {
            self.first_failure.get_or_insert(self.next);
        }
        let gain = cfg.exposure_ev.exp2() / self.key.count as f32;
        if self.next == 0 {
            self.sum.resize(buf.beauty.len(), Vec3::ZERO);
        }
        for (sum, &color) in self.sum.iter_mut().zip(&buf.beauty) {
            *sum += color * gain;
            if !sum.is_finite() {
                return Err("render: non-finite shutter radiance".into());
            }
        }
        self.next += 1;
        if self.next < self.key.count {
            return Ok(None);
        }
        std::mem::swap(&mut self.sum, &mut buf.beauty);
        Ok(Some(resolve_to_rgba8(buf, cfg.tonemap, 0., false, false)))
    }
}

#[cfg(test)]
mod tests {
    use super::super::{parse_json, parse_scale_strict};
    use super::*;

    #[test]
    fn camera_controls_share_stage_basis_and_reset() {
        let input =
            parse_json(r#"{"roll":90,"fstop":1.6,"focus":0.458,"fov":30,"shift":[0.15,-0.05]}"#)
                .unwrap();
        let lens = camera(&input, Vec3::ZERO, Vec3::Y, None).unwrap();
        let (x, y, _) = lens.project_point(Vec3::Y, 1.).unwrap();
        assert!((x - 0.35).abs() < 1e-6 && (y - 0.45).abs() < 1e-6);
        assert!((lens.aperture_radius() - 0.0209928).abs() < 1e-5);
        assert!((lens.focus_distance - 0.458).abs() < 1e-6);
        assert!(lens.basis().0.dot(Vec3::Z) > 0.999);
        let next = camera(&parse_json("{}").unwrap(), Vec3::ZERO, Vec3::Y, None).unwrap();
        assert_eq!(
            (next.shift_x, next.shift_y, next.aperture_radius()),
            (0., 0., 0.)
        );
        assert!(next.basis().0.dot(Vec3::X) > 0.999);
        for bad in [
            r#"{"shift":[0]}"#,
            r#"{"focus":-1}"#,
            r#"{"fstop":"1.4"}"#,
            r#"{"fstop":0.01}"#,
        ] {
            assert!(camera(&parse_json(bad).unwrap(), Vec3::ZERO, Vec3::Y, None).is_err());
        }
    }

    #[test]
    fn focus_depth_is_axial_across_shifted_camera() {
        let c = Camera {
            fov_y_deg: 90.,
            shift_x: 0.25,
            shift_y: -0.5,
            ..Camera::default()
        };
        // Pixel (0,0) of 2x1 is exactly centred horizontally after shift.
        assert!((axial_depth(2f32.sqrt(), 0, 0, 2, 1, &c) - 1.).abs() < 1e-5);
        assert!((axial_depth(6f32.sqrt(), 1, 0, 2, 1, &c) - 1.).abs() < 1e-5);
        assert_eq!(axial_depth(f32::INFINITY, 0, 0, 2, 1, &c), 0.);
        assert_eq!(
            parse_scale_strict(&parse_json("[1,2,3]").unwrap(), "s").unwrap(),
            [1., 2., 3.]
        );
        assert_eq!(
            parse_scale_strict(&parse_json("5").unwrap(), "s").unwrap(),
            [5.; 3]
        );
    }

    #[test]
    fn cpu_realtime_and_fast_picking_already_store_axial_depth() {
        let c = Camera {
            fov_y_deg: 90.,
            ..Camera::default()
        };
        let mut b = RenderBuffers::new(2, 1, 0);
        let mut cfg = RenderConfig {
            width: 2,
            height: 1,
            ..Default::default()
        };
        let path = std::env::temp_dir().join(format!("jolteon-focus-{}.bin", std::process::id()));
        for (gpu, engine, distance) in [
            (false, RenderEngineKind::Realtime, 2.),
            (false, RenderEngineKind::Fast, 2.),
            (false, RenderEngineKind::Path, 8f32.sqrt()),
            (true, RenderEngineKind::Realtime, 8f32.sqrt()),
        ] {
            cfg.engine = engine;
            b.depth[0] = distance;
            write_focus_depth(path.to_str().unwrap(), &b, &cfg, &c, gpu).unwrap();
            let bytes = std::fs::read(&path).unwrap();
            assert!((f32::from_le_bytes(bytes[..4].try_into().unwrap()) - 2.).abs() < 1e-5);
            assert_eq!(&bytes[4..], 0f32.to_le_bytes().as_slice());
        }
        std::fs::remove_file(path).unwrap();
    }

    #[test]
    fn shutter_is_scene_linear_before_tone_mapping() {
        let initial = parse_json(r#"{"frame":0,"shutter_index":0,"shutter_samples":2}"#).unwrap();
        let last = parse_json(r#"{"frame":0,"shutter_index":1,"shutter_samples":2}"#).unwrap();
        let mut cfg = RenderConfig {
            width: 2,
            height: 1,
            exposure_ev: 1.,
            ..Default::default()
        };
        let mut b = RenderBuffers::new(2, 1, 0);
        b.beauty.fill(Vec3::splat(0.25));
        let mut s = Shutter::start(None, &initial, &cfg, "a").unwrap().unwrap();
        assert!(s.integrate(&mut b, &cfg, true).unwrap().is_none());
        cfg.exposure_ev = -1.;
        b.beauty.fill(Vec3::splat(4.));
        let mut s = Shutter::start(Some(s), &last, &cfg, "a").unwrap().unwrap();
        let result = s.integrate(&mut b, &cfg, false).unwrap().unwrap();
        assert_eq!(b.beauty[0].x, 1.25);
        assert_eq!(result, resolve_to_rgba8(&b, cfg.tonemap, 0., false, false));
        assert_eq!(s.first_failure, Some(1));
    }

    #[test]
    fn stale_or_mismatched_shutter_cannot_commit() {
        let first = parse_json(r#"{"frame":9,"shutter_index":0,"shutter_samples":3}"#).unwrap();
        let second = parse_json(r#"{"frame":9,"shutter_index":1,"shutter_samples":3}"#).unwrap();
        let cfg = RenderConfig {
            width: 1,
            height: 1,
            ..Default::default()
        };
        assert!(Shutter::start(None, &second, &cfg, "x").is_err());
        let mut b = RenderBuffers::new(1, 1, 0);
        let mut prev = Shutter::start(None, &first, &cfg, "x").unwrap().unwrap();
        prev.integrate(&mut b, &cfg, true).unwrap();
        assert!(Shutter::start(Some(prev), &second, &cfg, "y").is_err());
        for bad in [
            r#"{"frame":9,"shutter_index":0,"shutter_samples":9}"#,
            r#"{"frame":9,"shutter_index":0.5,"shutter_samples":3}"#,
            r#"{"frame":9,"shutter_index":3,"shutter_samples":3}"#,
            r#"{"frame":9,"shutter_samples":2}"#,
        ] {
            assert!(Shutter::start(None, &parse_json(bad).unwrap(), &cfg, "x").is_err());
        }
    }
}
