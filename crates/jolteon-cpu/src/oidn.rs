//! Optional zero-dependency runtime dynamic loader for Intel Open Image Denoise (OIDN 2.x).
//!
//! Feeds full linear HDR `color` + `albedo` + `normal` AOVs (`hdr=true`, `cleanAux=true`,
//! `quality=HIGH`) to preserve crisp surface micro-texture while eliminating dark shadow noise.
//! Reuses the compiled Metal/CPU OIDN filter graph across same-resolution frames.

use crate::postfx::RenderBuffers;
use jolteon_ir::Vec3;

#[cfg(any(target_os = "macos", target_os = "linux"))]
mod imp {
    use super::*;
    use std::ffi::{CStr, CString, c_char, c_int, c_void};
    use std::path::{Path, PathBuf};
    use std::sync::{Mutex, OnceLock};

    const RTLD_LAZY: c_int = 0x1;
    const RTLD_LOCAL: c_int = 0x4;
    const OIDN_DEVICE_TYPE_CPU: c_int = 1;
    const OIDN_DEVICE_TYPE_METAL: c_int = 5;
    const OIDN_FORMAT_FLOAT3: c_int = 3;
    const OIDN_QUALITY_HIGH: c_int = 6;

    unsafe extern "C" {
        fn dlopen(filename: *const c_char, flags: c_int) -> *mut c_void;
        fn dlsym(handle: *mut c_void, symbol: *const c_char) -> *mut c_void;
    }

    type FnNewDevice = unsafe extern "C" fn(c_int) -> *mut c_void;
    type FnCommitDevice = unsafe extern "C" fn(*mut c_void);
    type FnReleaseDevice = unsafe extern "C" fn(*mut c_void);
    type FnGetDeviceError = unsafe extern "C" fn(*mut c_void, *mut *const c_char) -> c_int;
    type FnNewFilter = unsafe extern "C" fn(*mut c_void, *const c_char) -> *mut c_void;
    type FnSetFilterImage = unsafe extern "C" fn(
        *mut c_void,
        *const c_char,
        *mut c_void,
        c_int,
        usize,
        usize,
        usize,
        usize,
        usize,
    );
    type FnSetFilterBool = unsafe extern "C" fn(*mut c_void, *const c_char, bool);
    type FnSetFilterInt = unsafe extern "C" fn(*mut c_void, *const c_char, c_int);
    type FnCommitFilter = unsafe extern "C" fn(*mut c_void);
    type FnExecuteFilter = unsafe extern "C" fn(*mut c_void);
    type FnReleaseFilter = unsafe extern "C" fn(*mut c_void);
    type FnNewBuffer = unsafe extern "C" fn(*mut c_void, usize) -> *mut c_void;
    type FnWriteBuffer = unsafe extern "C" fn(*mut c_void, usize, usize, *const c_void);
    type FnReadBuffer = unsafe extern "C" fn(*mut c_void, usize, usize, *mut c_void);
    type FnReleaseBuffer = unsafe extern "C" fn(*mut c_void);

    struct OidnApi {
        _lib: *mut c_void,
        new_device: FnNewDevice,
        commit_device: FnCommitDevice,
        release_device: FnReleaseDevice,
        get_device_error: FnGetDeviceError,
        new_filter: FnNewFilter,
        set_filter_image: FnSetFilterImage,
        set_filter_bool: FnSetFilterBool,
        set_filter_int: FnSetFilterInt,
        commit_filter: FnCommitFilter,
        execute_filter: FnExecuteFilter,
        release_filter: FnReleaseFilter,
        new_buffer: FnNewBuffer,
        write_buffer: FnWriteBuffer,
        read_buffer: FnReadBuffer,
        release_buffer: FnReleaseBuffer,
    }

    // SAFETY: Loaded C function pointers from libOpenImageDenoise are process-global and immutable.
    unsafe impl Send for OidnApi {}
    unsafe impl Sync for OidnApi {}

    struct OidnSession {
        device: *mut c_void,
        filter: *mut c_void,
        buf_color: *mut c_void,
        buf_albedo: *mut c_void,
        buf_normal: *mut c_void,
        buf_out: *mut c_void,
        width: usize,
        height: usize,
        backend: &'static str,
        scratch_color: Vec<f32>,
        scratch_albedo: Vec<f32>,
        scratch_normal: Vec<f32>,
        scratch_out: Vec<f32>,
    }

    // SAFETY: Protected behind a Mutex; all OIDN calls happen serialized under lock.
    unsafe impl Send for OidnSession {}

    impl OidnSession {
        fn release(&mut self, api: &OidnApi) {
            unsafe {
                if !self.filter.is_null() {
                    (api.release_filter)(self.filter);
                }
                for b in [self.buf_color, self.buf_albedo, self.buf_normal, self.buf_out] {
                    if !b.is_null() {
                        (api.release_buffer)(b);
                    }
                }
                if !self.device.is_null() {
                    (api.release_device)(self.device);
                }
            }
            self.filter = std::ptr::null_mut();
            self.buf_color = std::ptr::null_mut();
            self.buf_albedo = std::ptr::null_mut();
            self.buf_normal = std::ptr::null_mut();
            self.buf_out = std::ptr::null_mut();
            self.device = std::ptr::null_mut();
        }
    }

    fn candidate_lib_paths() -> Vec<PathBuf> {
        let lib_name = if cfg!(target_os = "macos") {
            "libOpenImageDenoise.dylib"
        } else {
            "libOpenImageDenoise.so"
        };
        let mut out = Vec::new();
        if let Ok(dir) = std::env::var("JOLTEON_OIDN_DIR") {
            let p = PathBuf::from(dir);
            if p.is_file() {
                out.push(p);
            } else {
                out.push(p.join(lib_name));
            }
        }
        if let Ok(exe) = std::env::current_exe() {
            let real = std::fs::canonicalize(&exe).unwrap_or(exe);
            if let Some(dir) = real.parent() {
                out.push(dir.join("runtime/oidn/lib").join(lib_name));
                if let Some(p2) = dir.parent().and_then(Path::parent) {
                    out.push(p2.join("runtime/oidn/lib").join(lib_name));
                }
            }
        }
        if let Ok(home) = std::env::var("HOME") {
            out.push(
                PathBuf::from(home)
                    .join(".local/share/jolteon/runtime/oidn/lib")
                    .join(lib_name),
            );
        }
        if cfg!(target_os = "macos") {
            out.push(PathBuf::from("/opt/homebrew/opt/open-image-denoise/lib").join(lib_name));
            out.push(PathBuf::from("/usr/local/opt/open-image-denoise/lib").join(lib_name));
        }
        out.push(PathBuf::from(lib_name));
        out
    }

    unsafe fn sym<T>(lib: *mut c_void, name: &[u8]) -> Result<T, String> {
        let ptr = unsafe { dlsym(lib, name.as_ptr() as *const c_char) };
        if ptr.is_null() {
            return Err(format!(
                "missing OIDN symbol {}",
                CStr::from_bytes_with_nul(name)
                    .ok()
                    .and_then(|c| c.to_str().ok())
                    .unwrap_or("?")
            ));
        }
        Ok(unsafe { std::mem::transmute_copy(&ptr) })
    }

    fn load_api() -> Result<&'static OidnApi, String> {
        static API: OnceLock<Result<OidnApi, String>> = OnceLock::new();
        API.get_or_init(|| {
            let mut last_err = String::from("libOpenImageDenoise not found");
            for path in candidate_lib_paths() {
                let s = path.to_string_lossy();
                let Ok(cpath) = CString::new(s.as_ref()) else { continue };
                let lib = unsafe { dlopen(cpath.as_ptr(), RTLD_LAZY | RTLD_LOCAL) };
                if lib.is_null() {
                    last_err = format!("cannot load OIDN at '{s}'");
                    continue;
                }
                let loaded = unsafe {
                    Ok(OidnApi {
                        _lib: lib,
                        new_device: sym(lib, b"oidnNewDevice\0")?,
                        commit_device: sym(lib, b"oidnCommitDevice\0")?,
                        release_device: sym(lib, b"oidnReleaseDevice\0")?,
                        get_device_error: sym(lib, b"oidnGetDeviceError\0")?,
                        new_filter: sym(lib, b"oidnNewFilter\0")?,
                        set_filter_image: sym(lib, b"oidnSetFilterImage\0")?,
                        set_filter_bool: sym(lib, b"oidnSetFilterBool\0")?,
                        set_filter_int: sym(lib, b"oidnSetFilterInt\0")?,
                        commit_filter: sym(lib, b"oidnCommitFilter\0")?,
                        execute_filter: sym(lib, b"oidnExecuteFilter\0")?,
                        release_filter: sym(lib, b"oidnReleaseFilter\0")?,
                        new_buffer: sym(lib, b"oidnNewBuffer\0")?,
                        write_buffer: sym(lib, b"oidnWriteBuffer\0")?,
                        read_buffer: sym(lib, b"oidnReadBuffer\0")?,
                        release_buffer: sym(lib, b"oidnReleaseBuffer\0")?,
                    })
                };
                match loaded {
                    Ok(api) => return Ok(api),
                    Err(e) => last_err = e,
                }
            }
            Err(last_err)
        })
        .as_ref()
        .map_err(Clone::clone)
    }

    fn check_err(api: &OidnApi, dev: *mut c_void) -> Result<(), String> {
        let mut msg: *const c_char = std::ptr::null();
        let code = unsafe { (api.get_device_error)(dev, &mut msg) };
        if code != 0 {
            let text = if msg.is_null() {
                "unknown OIDN error".to_string()
            } else {
                unsafe { CStr::from_ptr(msg) }.to_string_lossy().into_owned()
            };
            return Err(format!("OIDN error {code}: {text}"));
        }
        Ok(())
    }

    fn create_session(api: &OidnApi, w: usize, h: usize) -> Result<OidnSession, String> {
        let pref = std::env::var("JOLTEON_OIDN_DEVICE")
            .unwrap_or_else(|_| "auto".into())
            .to_ascii_lowercase();
        let candidates: &[(c_int, &'static str)] = if pref == "cpu" {
            &[(OIDN_DEVICE_TYPE_CPU, "oidn-cpu")]
        } else if cfg!(target_os = "macos") {
            &[
                (OIDN_DEVICE_TYPE_METAL, "oidn-metal"),
                (OIDN_DEVICE_TYPE_CPU, "oidn-cpu"),
            ]
        } else {
            &[(OIDN_DEVICE_TYPE_CPU, "oidn-cpu")]
        };

        let mut dev = std::ptr::null_mut();
        let mut backend = "oidn-cpu";
        let mut last_err = String::from("no OIDN device available");
        for &(kind, label) in candidates {
            let d = unsafe { (api.new_device)(kind) };
            if d.is_null() {
                continue;
            }
            unsafe { (api.commit_device)(d) };
            match check_err(api, d) {
                Ok(()) => {
                    dev = d;
                    backend = label;
                    break;
                }
                Err(e) => {
                    last_err = e;
                    unsafe { (api.release_device)(d) };
                }
            }
        }
        if dev.is_null() {
            return Err(last_err);
        }

        let bytes = w * h * 3 * std::mem::size_of::<f32>();
        let filter = unsafe { (api.new_filter)(dev, b"RT\0".as_ptr() as *const c_char) };
        let buf_color = unsafe { (api.new_buffer)(dev, bytes) };
        let buf_albedo = unsafe { (api.new_buffer)(dev, bytes) };
        let buf_normal = unsafe { (api.new_buffer)(dev, bytes) };
        let buf_out = unsafe { (api.new_buffer)(dev, bytes) };
        let mut sess = OidnSession {
            device: dev,
            filter,
            buf_color,
            buf_albedo,
            buf_normal,
            buf_out,
            width: w,
            height: h,
            backend,
            scratch_color: vec![0.0; w * h * 3],
            scratch_albedo: vec![0.0; w * h * 3],
            scratch_normal: vec![0.0; w * h * 3],
            scratch_out: vec![0.0; w * h * 3],
        };
        if let Err(e) = check_err(api, dev) {
            sess.release(api);
            return Err(e);
        }
        unsafe {
            (api.set_filter_image)(filter, b"color\0".as_ptr() as *const c_char, buf_color, OIDN_FORMAT_FLOAT3, w, h, 0, 0, 0);
            (api.set_filter_image)(filter, b"albedo\0".as_ptr() as *const c_char, buf_albedo, OIDN_FORMAT_FLOAT3, w, h, 0, 0, 0);
            (api.set_filter_image)(filter, b"normal\0".as_ptr() as *const c_char, buf_normal, OIDN_FORMAT_FLOAT3, w, h, 0, 0, 0);
            (api.set_filter_image)(filter, b"output\0".as_ptr() as *const c_char, buf_out, OIDN_FORMAT_FLOAT3, w, h, 0, 0, 0);
            (api.set_filter_bool)(filter, b"hdr\0".as_ptr() as *const c_char, true);
            (api.set_filter_bool)(filter, b"cleanAux\0".as_ptr() as *const c_char, true);
            (api.set_filter_int)(filter, b"quality\0".as_ptr() as *const c_char, OIDN_QUALITY_HIGH);
            (api.commit_filter)(filter);
        }
        if let Err(e) = check_err(api, dev) {
            sess.release(api);
            return Err(e);
        }
        Ok(sess)
    }

    static SESSION: OnceLock<Mutex<Option<OidnSession>>> = OnceLock::new();

    pub fn is_available() -> bool {
        load_api().is_ok()
    }

    pub fn denoise_buffers(buf: &mut RenderBuffers) -> Result<&'static str, String> {
        denoise_buffers_with_lgs(buf, false)
    }

    /// Denoise `buf.beauty` (and optionally every `buf.light_groups[g]` layer reusing the exact
    /// same uploaded `albedo` + `normal` guide buffers on GPU/CPU with zero session rebuild).
    pub fn denoise_buffers_with_lgs(buf: &mut RenderBuffers, denoise_lgs: bool) -> Result<&'static str, String> {
        let api = load_api()?;
        let w = buf.width as usize;
        let h = buf.height as usize;
        let n = w * h;
        if n == 0 || buf.beauty.len() < n {
            return Err("empty framebuffer".into());
        }
        let mutex = SESSION.get_or_init(|| Mutex::new(None));
        let mut guard = mutex.lock().map_err(|_| "OIDN lock poisoned".to_string())?;
        let recreate = match guard.as_ref() {
            Some(s) => s.width != w || s.height != h,
            None => true,
        };
        if recreate {
            if let Some(mut old) = guard.take() {
                old.release(api);
            }
            *guard = Some(create_session(api, w, h)?);
        }
        let sess = guard.as_mut().unwrap();

        for i in 0..n {
            let c = buf.beauty[i];
            let o = i * 3;
            sess.scratch_color[o] = if c.x.is_finite() { c.x.max(0.0) } else { 0.0 };
            sess.scratch_color[o + 1] = if c.y.is_finite() { c.y.max(0.0) } else { 0.0 };
            sess.scratch_color[o + 2] = if c.z.is_finite() { c.z.max(0.0) } else { 0.0 };

            let is_geo = buf.depth.get(i).copied().map(f32::is_finite).unwrap_or(false);
            if is_geo {
                let a = buf.albedo.get(i).copied().unwrap_or(Vec3::ZERO);
                sess.scratch_albedo[o] = if a.x.is_finite() { a.x.clamp(0.0, 1.0) } else { 0.0 };
                sess.scratch_albedo[o + 1] = if a.y.is_finite() { a.y.clamp(0.0, 1.0) } else { 0.0 };
                sess.scratch_albedo[o + 2] = if a.z.is_finite() { a.z.clamp(0.0, 1.0) } else { 0.0 };

                let nm = buf.normal.get(i).copied().unwrap_or(Vec3::ZERO);
                let l = nm.len();
                if l > 1e-4 && l.is_finite() {
                    let u = nm * (1.0 / l);
                    sess.scratch_normal[o] = u.x.clamp(-1.0, 1.0);
                    sess.scratch_normal[o + 1] = u.y.clamp(-1.0, 1.0);
                    sess.scratch_normal[o + 2] = u.z.clamp(-1.0, 1.0);
                } else {
                    sess.scratch_normal[o] = 0.0;
                    sess.scratch_normal[o + 1] = 0.0;
                    sess.scratch_normal[o + 2] = 0.0;
                }
            } else {
                // Background sky: pass zero auxiliary normal/albedo so OIDN keeps roof/horizon edges crisp
                sess.scratch_albedo[o] = 0.0;
                sess.scratch_albedo[o + 1] = 0.0;
                sess.scratch_albedo[o + 2] = 0.0;
                sess.scratch_normal[o] = 0.0;
                sess.scratch_normal[o + 1] = 0.0;
                sess.scratch_normal[o + 2] = 0.0;
            }
        }

        let bytes = n * 3 * std::mem::size_of::<f32>();
        unsafe {
            (api.write_buffer)(sess.buf_color, 0, bytes, sess.scratch_color.as_ptr() as *const c_void);
            (api.write_buffer)(sess.buf_albedo, 0, bytes, sess.scratch_albedo.as_ptr() as *const c_void);
            (api.write_buffer)(sess.buf_normal, 0, bytes, sess.scratch_normal.as_ptr() as *const c_void);
            (api.execute_filter)(sess.filter);
            (api.read_buffer)(sess.buf_out, 0, bytes, sess.scratch_out.as_mut_ptr() as *mut c_void);
        }
        check_err(api, sess.device)?;

        for i in 0..n {
            let o = i * 3;
            let r = sess.scratch_out[o];
            let g = sess.scratch_out[o + 1];
            let b = sess.scratch_out[o + 2];
            buf.beauty[i] = Vec3::new(
                if r.is_finite() { r.max(0.0) } else { 0.0 },
                if g.is_finite() { g.max(0.0) } else { 0.0 },
                if b.is_finite() { b.max(0.0) } else { 0.0 },
            );
        }

        if denoise_lgs && !buf.light_groups.is_empty() {
            // Reuse the already-uploaded albedo & normal guide buffers for each additive Light Group AOV!
            for lg in &mut buf.light_groups {
                if lg.len() < n {
                    continue;
                }
                let mut energy = 0.0f32;
                for i in 0..n {
                    let c = lg[i];
                    let o = i * 3;
                    let rx = if c.x.is_finite() { c.x.max(0.0) } else { 0.0 };
                    let gx = if c.y.is_finite() { c.y.max(0.0) } else { 0.0 };
                    let bx = if c.z.is_finite() { c.z.max(0.0) } else { 0.0 };
                    sess.scratch_color[o] = rx;
                    sess.scratch_color[o + 1] = gx;
                    sess.scratch_color[o + 2] = bx;
                    energy += rx + gx + bx;
                }
                if energy <= 1e-6 {
                    continue;
                }
                unsafe {
                    (api.write_buffer)(sess.buf_color, 0, bytes, sess.scratch_color.as_ptr() as *const c_void);
                    (api.execute_filter)(sess.filter);
                    (api.read_buffer)(sess.buf_out, 0, bytes, sess.scratch_out.as_mut_ptr() as *mut c_void);
                }
                check_err(api, sess.device)?;
                for i in 0..n {
                    let o = i * 3;
                    let r = sess.scratch_out[o];
                    let g = sess.scratch_out[o + 1];
                    let b = sess.scratch_out[o + 2];
                    lg[i] = Vec3::new(
                        if r.is_finite() { r.max(0.0) } else { 0.0 },
                        if g.is_finite() { g.max(0.0) } else { 0.0 },
                        if b.is_finite() { b.max(0.0) } else { 0.0 },
                    );
                }
            }
        }
        Ok(sess.backend)
    }
}

#[cfg(not(any(target_os = "macos", target_os = "linux")))]
mod imp {
    use super::*;
    pub fn is_available() -> bool {
        false
    }
    pub fn denoise_buffers(_buf: &mut RenderBuffers) -> Result<&'static str, String> {
        Err("OIDN runtime loader is not supported on this target".into())
    }
    pub fn denoise_buffers_with_lgs(_buf: &mut RenderBuffers, _denoise_lgs: bool) -> Result<&'static str, String> {
        Err("OIDN runtime loader is not supported on this target".into())
    }
}

pub use imp::{denoise_buffers, denoise_buffers_with_lgs, is_available};

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn oidn_aov_denoise_runs_when_runtime_installed() {
        if !is_available() {
            return;
        }
        let mut buf = RenderBuffers::new(64, 64, 0);
        for y in 0..64 {
            for x in 0..64 {
                let i = y * 64 + x;
                let noise: f32 = if (x ^ y) & 1 == 0 { 0.25 } else { -0.25 };
                buf.beauty[i] = Vec3::splat((0.5f32 + noise).max(0.0));
                buf.albedo[i] = Vec3::splat(0.5);
                buf.normal[i] = Vec3::Z;
                buf.depth[i] = 2.0;
            }
        }
        let backend = denoise_buffers(&mut buf).expect("oidn denoise");
        assert!(backend.starts_with("oidn-"), "unexpected backend {backend}");
        let center = buf.beauty[32 * 64 + 32];
        assert!(
            center.is_finite() && (center.x - 0.5).abs() < 0.08,
            "expected smooth denoised 0.5, got {center:?}"
        );
    }
}
