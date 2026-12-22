use crate::Vec3;

/// Active lobe bitflags for branch-free fast-path skipping in BSDF evaluation.
pub const LOBE_METAL: u32 = 1 << 0;
pub const LOBE_TRANSMISSION: u32 = 1 << 1;
pub const LOBE_THIN_WALLED: u32 = 1 << 2;
pub const LOBE_COAT: u32 = 1 << 3;
pub const LOBE_FUZZ: u32 = 1 << 4;
pub const LOBE_THIN_FILM: u32 = 1 << 5;
pub const LOBE_SSS: u32 = 1 << 6;
pub const LOBE_EMISSION: u32 = 1 << 7;
pub const LOBE_UNLIT: u32 = 1 << 8;
pub const LOBE_ANISO: u32 = 1 << 9;
pub const LOBE_ALPHA_MASK: u32 = 1 << 10;
pub const LOBE_ALPHA_BLEND: u32 = 1 << 11;
pub const LOBE_DOUBLE_SIDED: u32 = 1 << 12;

/// Legacy Blender Glossy reflects a constant RGB tint at every angle.
pub const LOBE_GLOSSY_TINT: u32 = 1 << 13;
pub const LOBE_ASHIKHMIN_VELVET: u32 = 1 << 14;
pub const LOBE_MIXED_GLOSSY: u32 = 1 << 15;
/// Chiang et al. (2016) / Marschner physically based hair fiber BSDF (R + TT + TRT + TRRT).
pub const LOBE_HAIR: u32 = 1 << 16;
/// Smooth refractive dielectric eligible for Manifold Next Event Estimation (MNEE) specular caustics
/// (e.g., human eye cornea -> iris caustics, crystal glass spheres/lenses, water surfaces).
pub const LOBE_CAUSTIC_CASTER: u32 = 1 << 17;

/// Exact 160-byte (10 × vec4) `#[repr(C)]` OpenPBR v1.1.2 GPU/CPU-shared material parameters.
/// Matches ASWF OpenPBR Surface v1.1.2, Blender 4.x/5.x Principled BSDF v2, and glTF 2.0 KHR.
#[derive(Clone, Copy, Debug)]
#[repr(C)]
pub struct OpenPbrParams {
    pub base_color: [f32; 3],
    pub base_weight: f32,

    pub base_metalness: f32,
    pub base_diffuse_roughness: f32,
    pub specular_roughness: f32,
    pub specular_ior: f32,

    pub specular_color: [f32; 3],
    pub specular_weight: f32,

    pub specular_anisotropy: f32,
    pub specular_rotation: f32,
    pub thin_film_weight: f32,
    pub thin_film_thickness_nm: f32,

    pub transmission_color: [f32; 3],
    pub transmission_weight: f32,

    pub transmission_depth: f32,
    pub transmission_dispersion: f32,
    pub diffuse_transmission_weight: f32,
    pub thin_film_ior: f32,

    pub coat_color: [f32; 3],
    pub coat_weight: f32,

    pub coat_roughness: f32,
    pub coat_ior: f32,
    pub coat_darkening: f32,
    pub fuzz_weight: f32,

    pub fuzz_color: [f32; 3],
    pub fuzz_roughness: f32,

    pub sss_radius: [f32; 3],
    pub sss_weight: f32,

    pub emission_color: [f32; 3],
    pub emission_luminance: f32,

    pub opacity: f32,
    pub alpha_cutoff: f32,
    pub sss_anisotropy: f32,
    pub flags: u32,
}

const _: () = assert!(std::mem::size_of::<OpenPbrParams>() == 192);

impl Default for OpenPbrParams {
    fn default() -> Self {
        Self {
            base_color: [0.8, 0.8, 0.8],
            base_weight: 1.0,
            base_metalness: 0.0,
            base_diffuse_roughness: 0.0,
            specular_roughness: 0.35,
            specular_ior: 1.5,
            specular_color: [1.0, 1.0, 1.0],
            specular_weight: 1.0,
            specular_anisotropy: 0.0,
            specular_rotation: 0.0,
            thin_film_weight: 0.0,
            thin_film_thickness_nm: 400.0,
            transmission_color: [1.0, 1.0, 1.0],
            transmission_weight: 0.0,
            transmission_depth: 0.0,
            transmission_dispersion: 0.0,
            diffuse_transmission_weight: 0.0,
            thin_film_ior: 1.5,
            coat_color: [1.0, 1.0, 1.0],
            coat_weight: 0.0,
            coat_roughness: 0.05,
            coat_ior: 1.5,
            coat_darkening: 1.0,
            fuzz_weight: 0.0,
            fuzz_color: [1.0, 1.0, 1.0],
            fuzz_roughness: 0.5,
            sss_radius: [0.02, 0.01, 0.005],
            sss_weight: 0.0,
            emission_color: [1.0, 1.0, 1.0],
            emission_luminance: 0.0,
            opacity: 1.0,
            alpha_cutoff: 0.5,
            sss_anisotropy: 0.0,
            flags: 0,
        }
    }
}

/// Three-band approximation from KHR_materials_dispersion (channels ordered RGB).
pub fn dispersed_ior(ior: f32, dispersion: f32, channel: usize) -> f32 {
    (ior + (channel as f32 - 1.0) * (ior - 1.0) * 0.025 * dispersion).max(1.0)
}

/// Cauchy IOR offset and signed linear-sRGB response integrated from CIE 1931 under D65.
/// Boundaries in nm: 380, 435, 455, 475, 495, 515, 535, 555, 575, 595, 615, 640, 780.
/// Each bin uses its response-weighted mean inverse-square wavelength. The first bin
/// is nearest the Fraunhofer d line and doubles as the common camera/lighting sample.
pub const PATH_SPECTRAL_BANDS: [(f32, Vec3); 12] = [
    (0.00080986, Vec3::new(0.32482715, 0.10616897, -0.01967028)),
    (-0.00411931, Vec3::new(0.41757726, 0.01288965, -0.01000691)),
    (0.00621977, Vec3::new(0.12411759, 0.22010996, -0.0295117)),
    (-0.0088898, Vec3::new(0.36971206, -0.02334691, -0.00457257)),
    (0.01274434, Vec3::new(-0.06886628, 0.29145646, -0.03193627)),
    (-0.01482864, Vec3::new(0.17448379, -0.0172626, -0.00138426)),
    (0.01927148, Vec3::new(-0.17368541, 0.27144274, -0.01709472)),
    (0.02679174, Vec3::new(-0.145474, 0.15661374, 0.03173229)),
    (0.03588665, Vec3::new(-0.07868721, 0.05958545, 0.14362112)),
    (0.04593016, Vec3::new(-0.01251102, -0.00845832, 0.3474599)),
    (0.05656394, Vec3::new(0.03790928, -0.04135857, 0.38551431)),
    (0.06977394, Vec3::new(0.03059676, -0.02784056, 0.20584907)),
];

/// Chiang, Kutz & Burley (SIGGRAPH 2016) Eq. (5) random-walk single-scattering albedo inversion
/// combined with Van de Hulst similarity scaling for Henyey-Greenstein anisotropy `g`.
///
/// Maps observed diffuse subsurface reflectance `albedo` (`[0, 1]` per channel) and reduced
/// transport mean free path `radius` (metres per channel, matching OpenPBR v1.1.2) to exact
/// volume coefficients `(sigma_t, sigma_s, alpha)` such that:
/// - `albedo = 0` => `alpha = 0`
/// - `albedo = 1` => `alpha = 1` (lossless white-furnace conservation for all `g`)
/// - `sigma_t * (1 - g * alpha) == 1 / radius` (similarity-invariant transport mean free path).
#[inline]
pub fn sss_random_walk_coefficients(albedo: Vec3, radius: Vec3, anisotropy: f32) -> (Vec3, Vec3, Vec3) {
    let g = anisotropy.clamp(-0.9, 0.9);
    let inv_1mg = 1.0 / (1.0 - g);
    let a_arr = albedo.to_array();
    let r_arr = radius.to_array();
    let mut sigma_t = [0.0f32; 3];
    let mut sigma_s = [0.0f32; 3];
    let mut alpha = [0.0f32; 3];
    for c in 0..3 {
        let a = a_arr[c].clamp(0.0, 1.0);
        let alpha_iso = if a <= 1e-6 {
            0.0
        } else if a >= 0.99999 {
            1.0
        } else {
            let s = (4.09712 + 4.20863 * a - (9.59217 + 41.6808 * a + 17.7126 * a * a).sqrt())
                .clamp(0.0, 1.0);
            (1.0 - s * s).clamp(0.0, 1.0)
        };
        let d = r_arr[c].max(1e-6);
        let ss = alpha_iso * inv_1mg / d;
        let sa = (1.0 - alpha_iso) / d;
        let st = (ss + sa).max(1e-6);
        sigma_t[c] = st;
        sigma_s[c] = ss;
        alpha[c] = (ss / st).clamp(0.0, 1.0);
    }
    (Vec3::from_array(sigma_t), Vec3::from_array(sigma_s), Vec3::from_array(alpha))
}

/// Chiang, Bitterli, Tappan & Burley (EGSR 2016) Eq. (6): convert desired direct hair reflectance
/// `color` and azimuthal roughness `beta_n` into fiber absorption coefficient `sigma_a`.
#[inline]
pub fn hair_color_to_sigma_a(color: Vec3, beta_n: f32) -> Vec3 {
    let bn = beta_n.clamp(0.05, 1.0);
    let denom = 5.969
        - 0.215 * bn
        + 2.532 * bn * bn
        - 10.73 * bn * bn * bn
        + 5.574 * bn * bn * bn * bn
        + 0.245 * bn * bn * bn * bn * bn;
    let c = color.to_array();
    let mut out = [0.0f32; 3];
    for i in 0..3 {
        let v = c[i].clamp(1e-5, 1.0);
        if v >= 0.99999 {
            out[i] = 0.0;
        } else {
            let x = v.ln() / denom;
            out[i] = x * x;
        }
    }
    Vec3::from_array(out)
}

/// Inverse of Chiang (2016) Eq. (6): map fiber absorption `sigma_a` back to approximate perceptual
/// RGB albedo (for OIDN `albedo` AOV and fast/realtime viewport previews).
#[inline]
pub fn hair_sigma_a_to_preview_albedo(sigma_a: Vec3, beta_n: f32) -> Vec3 {
    let bn = beta_n.clamp(0.05, 1.0);
    let denom = 5.969
        - 0.215 * bn
        + 2.532 * bn * bn
        - 10.73 * bn * bn * bn
        + 5.574 * bn * bn * bn * bn
        + 0.245 * bn * bn * bn * bn * bn;
    let s = sigma_a.to_array();
    Vec3::new(
        (-s[0].max(0.0).sqrt() * denom).exp().clamp(0.0, 1.0),
        (-s[1].max(0.0).sqrt() * denom).exp().clamp(0.0, 1.0),
        (-s[2].max(0.0).sqrt() * denom).exp().clamp(0.0, 1.0),
    )
}

/// Chiang et al. (2016) Eq. (11) melanin absorption model: maps perceptual `[0, 1]` `melanin`
/// concentration and `melanin_redness` ratio (eumelanin vs pheomelanin) plus optional dye `tint`
/// to physical keratin fiber absorption `sigma_a`.
#[inline]
pub fn hair_melanin_sigma_a(melanin: f32, melanin_redness: f32, tint: Vec3, beta_n: f32) -> Vec3 {
    let m = melanin.clamp(0.0, 0.9995);
    let r = melanin_redness.clamp(0.0, 1.0);
    let conc = -(1.0 - m).max(1e-4).ln();
    let eu = conc * (1.0 - r);
    let pheo = conc * r;
    let sigma_eu = Vec3::new(0.419, 0.697, 1.37);
    let sigma_pheo = Vec3::new(0.187, 0.400, 1.05);
    let mut sa = sigma_eu * eu + sigma_pheo * pheo;
    if tint.min_elem() < 0.999 {
        sa += hair_color_to_sigma_a(tint, beta_n);
    }
    sa
}

impl OpenPbrParams {
    pub fn recompute_flags(&mut self) {
        let mut f = self.flags
            & (LOBE_THIN_WALLED
                | LOBE_UNLIT
                | LOBE_ALPHA_MASK
                | LOBE_ALPHA_BLEND
                | LOBE_DOUBLE_SIDED
                | LOBE_GLOSSY_TINT
                | LOBE_ASHIKHMIN_VELVET
                | LOBE_MIXED_GLOSSY
                | LOBE_HAIR
                | LOBE_CAUSTIC_CASTER);
        if (f & LOBE_HAIR) != 0 {
            f |= LOBE_DOUBLE_SIDED;
            if self.emission_luminance > 1e-5 && Vec3::from_array(self.emission_color).max_elem() > 1e-5 {
                f |= LOBE_EMISSION;
            }
            self.flags = f;
            return;
        }
        if self.base_metalness > 1e-4 { f |= LOBE_METAL; }
        if self.transmission_weight > 1e-4 || self.diffuse_transmission_weight > 1e-4 { f |= LOBE_TRANSMISSION; }
        if self.coat_weight > 1e-4 { f |= LOBE_COAT; }
        if self.fuzz_weight > 1e-4 { f |= LOBE_FUZZ; }
        if self.thin_film_weight > 1e-4 { f |= LOBE_THIN_FILM; }
        if self.sss_weight > 1e-4 { f |= LOBE_SSS; }
        if self.emission_luminance > 1e-5 && Vec3::from_array(self.emission_color).max_elem() > 1e-5 {
            f |= LOBE_EMISSION;
        }
        if self.specular_anisotropy.abs() > 1e-3 { f |= LOBE_ANISO; }
        self.flags = f;
    }
}

/// Cycles-style `[u32; 4]` Shader Virtual Machine instruction (shared by Rust and Metal).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
#[repr(C)]
pub struct SvmOp {
    pub op: u32,
    pub a: u32,
    pub b: u32,
    pub c: u32,
}

const _: () = assert!(std::mem::size_of::<SvmOp>() == 16);

pub mod svm_op {
    pub const NOP: u32 = 0;
    pub const CONST_COLOR: u32 = 1;
    pub const IMAGE_TEX: u32 = 2;
    pub const NOISE_FBM: u32 = 3;
    pub const CHECKER: u32 = 4;
    pub const MIX_COLOR: u32 = 5;
    pub const COLOR_RAMP: u32 = 6;
    pub const MATH: u32 = 7;
    pub const MAP_RANGE: u32 = 8;
    pub const NORMAL_MAP: u32 = 9;
    pub const BUMP: u32 = 10;
    pub const FRESNEL: u32 = 11;
    pub const LAYER_WEIGHT: u32 = 12;
    pub const PRINCIPLED_OUT: u32 = 13;
    pub const EMISSION_OUT: u32 = 14;
    pub const GLASS_OUT: u32 = 15;
}

/// Optional UV transform (`KHR_texture_transform` / Blender `Mapping` node).
#[derive(Clone, Copy, Debug)]
pub struct UvTransform {
    pub offset: [f32; 2],
    pub scale: [f32; 2],
    pub rotation: f32,
}

impl Default for UvTransform {
    fn default() -> Self {
        Self { offset: [0.0, 0.0], scale: [1.0, 1.0], rotation: 0.0 }
    }
}

impl UvTransform {
    #[inline(always)]
    pub fn apply(self, uv: [f32; 2]) -> [f32; 2] {
        let u = uv[0] * self.scale[0];
        let v = uv[1] * self.scale[1];
        if self.rotation.abs() > 1e-6 {
            let (s, c) = self.rotation.sin_cos();
            [u * c - v * s + self.offset[0], u * s + v * c + self.offset[1]]
        } else {
            [u + self.offset[0], v + self.offset[1]]
        }
    }
}

/// Texture projection coordinate mode.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub enum TextureMapping {
    #[default]
    Uv,
    /// Seamless 3-axis world/local-space box projection (`scale` in tiles per meter).
    Triplanar { scale: f32 },
}

/// Procedural micro-surface relief finish mode.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum GrainKind {
    #[default]
    None,
    /// Isotropic VDI-27 EDM / injection-molded cast polymer & cast aluminum micro-stipple.
    CastStipple,
    /// Fine isotropic bead-blasted anodized metal micro-pits.
    BeadBlast,
    /// Subtle low-frequency adhesive/laminate crinkle warp for foil stickers.
    FoilCrinkle,
}

/// Underlying physical substrate revealed when a topcoat or surface abrades at convex edges.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum WearSubstrate {
    /// Infer from `base_metalness >= 0.30` (`Metal`) vs dielectric polymer (`Dielectric`).
    #[default]
    Auto,
    /// Anodized, painted, or coated metal: sharp bistable (`< 0.06`) chip to bright conductive alloy (`metallic -> 1.0`).
    Metal,
    /// Molded polymer / composite: chalky matte micro-abrasion (`metallic = 0.0` preserved, never chrome).
    Dielectric,
}

/// Raytraced bevel, procedural micro-relief, handling smudge roughness, and Schuiten/Marso weathering parameters.
#[derive(Clone, Copy, Debug)]
pub struct SurfaceDetail {
    /// Raytraced bevel radius in meters (`0.0` = disabled; e.g. `0.00025` for `0.25 mm`).
    pub bevel_radius: f32,
    /// Procedural micro-relief finish mode.
    pub grain_kind: GrainKind,
    /// Spatial frequency of procedural micro-relief in cells per meter (e.g. `3200.0` ≈ `0.31 mm` pitch).
    pub grain_scale: f32,
    /// Micro-relief surface height amplitude in meters (e.g. `0.000035` = `35 µm`).
    pub bump_amplitude: f32,
    /// Broad fingerprint/oil smudge roughness variation amplitude (`0.0..0.5`).
    pub smudge_roughness: f32,
    /// Spatial frequency of broad smudges in cycles per meter (default `75.0` ≈ `13 mm`).
    pub smudge_scale: f32,
    /// Convex-curvature edge wear / chipping strength (`0.0..1.5`).
    pub edge_wear: f32,
    /// Curvature sensor & convex-edge BVH query radius in meters (default `0.00085` = `0.85 mm`).
    pub wear_radius: f32,
    /// Exposed metallic substrate linear RGB color under chipped coating.
    pub wear_color: [f32; 3],
    /// Exposed metallic substrate specular roughness.
    pub wear_roughness: f32,
    /// Physical substrate behavior under edge abrasion (`Auto`, `Metal`, `Dielectric`).
    pub wear_substrate: WearSubstrate,
    /// Optional directional bias for asymmetric holster/handling wear (`[0; 3]` = unbiased; e.g. `(0.2, -0.7, 0.6)`).
    pub wear_bias: [f32; 3],
    /// Concave self-crevice darkening & roughening strength (`0.0..1.5`).
    pub cavity_dirt: f32,
    /// Cross-component 3D joint grime accumulation in bolt seats, dial collars, and part seams (`0.0..1.5`).
    pub joint_grime: f32,
    /// Cross-component joint sensor radius in meters (default `0.0018` = `1.8 mm`).
    pub joint_radius: f32,
    /// Hsu-Wong sheltered upward-facing settled matte dust (`0.0..1.5`).
    pub dust: f32,
    /// Linear RGB albedo of settled fine matte dust.
    pub dust_color: [f32; 3],
    /// Mérillou dual-scale sparse handling micro-scratches (`0.0..2.0`).
    pub scratches: f32,
    /// Physical V-groove micro-scratch relief depth in meters (default `0.000024` = `24 µm`).
    pub scratch_depth: f32,
    /// Unit world-space axis toward the shooter eyebox for Volume-Bragg collimated holograms (`[0; 3]` = disabled).
    pub collimated_axis: [f32; 3],
    /// Cosine of the collimated eyebox half-angle (`cos(14°) ≈ 0.9703` by default).
    pub eyebox_cos: f32,
    /// Coherent monochromatic laser interference speckle contrast (`0.0..=1.0`).
    pub laser_speckle: f32,
    /// Spatial frequency of coherent laser speckle grains in cells per meter (default `3800.0` ≈ `0.26 mm`).
    pub speckle_scale: f32,
}

impl Default for SurfaceDetail {
    fn default() -> Self {
        Self {
            bevel_radius: 0.0,
            grain_kind: GrainKind::None,
            grain_scale: 3200.0,
            bump_amplitude: 0.0,
            smudge_roughness: 0.0,
            smudge_scale: 75.0,
            edge_wear: 0.0,
            wear_radius: 0.00085,
            wear_color: [0.68, 0.72, 0.77],
            wear_roughness: 0.20,
            wear_substrate: WearSubstrate::Auto,
            wear_bias: [0.0, 0.0, 0.0],
            cavity_dirt: 0.0,
            joint_grime: 0.0,
            joint_radius: 0.0018,
            dust: 0.0,
            dust_color: [0.052, 0.050, 0.047],
            scratches: 0.0,
            scratch_depth: 0.000_024,
            collimated_axis: [0.0, 0.0, 0.0],
            eyebox_cos: 0.970_295_7,
            laser_speckle: 0.0,
            speckle_scale: 3800.0,
        }
    }
}

/// Jimenez et al. (SIGGRAPH 2016) cubic multi-bounce colored ambient occlusion.
#[inline]
pub fn multi_bounce_ao(albedo: Vec3, ao: f32) -> Vec3 {
    if ao >= 0.9999 {
        return Vec3::ONE;
    }
    let ao = ao.clamp(0.0, 1.0);
    let ch = |r: f32| -> f32 {
        let r = r.clamp(0.0, 0.99);
        let a = 2.0404 * r - 0.3324;
        let b = -4.7951 * r + 0.6417;
        let c = 2.7552 * r + 0.6903;
        (((a * ao + b) * ao + c) * ao).clamp(0.0, 1.0)
    };
    Vec3::new(ch(albedo.x), ch(albedo.y), ch(albedo.z))
}

/// Lagarde & de Rousiers (SIGGRAPH 2014, Eq. 26) roughness- & view-dependent specular occlusion.
#[inline]
pub fn specular_ao_lagarde(nov: f32, ao: f32, roughness: f32) -> f32 {
    if ao >= 0.9999 {
        return 1.0;
    }
    let nov = nov.clamp(0.001, 1.0);
    let ao = ao.clamp(0.0, 1.0);
    let exponent = (-16.0 * roughness.clamp(0.0, 1.0) - 1.0).exp2();
    ((nov + ao).powf(exponent) - 1.0 + ao).clamp(0.0, 1.0)
}

#[inline(always)]
fn hash_cell_u32(ix: i32, iy: i32, iz: i32, seed: u32) -> u32 {
    let mut h = (ix as u32).wrapping_mul(0x9E37_79B1)
        ^ (iy as u32).wrapping_mul(0x85EB_CA77)
        ^ (iz as u32).wrapping_mul(0xC2B2_AE3D)
        ^ seed;
    h ^= h >> 16;
    h = h.wrapping_mul(0x7FEB_352D);
    h ^= h >> 15;
    h = h.wrapping_mul(0x846C_A68B);
    h ^ (h >> 16)
}

#[inline(always)]
fn grad_vec3_c2(ix: i32, iy: i32, iz: i32, seed: u32) -> Vec3 {
    let h = hash_cell_u32(ix, iy, iz, seed);
    let z = (h & 0xFFFF) as f32 * (2.0 / 65535.0) - 1.0;
    let phi = ((h >> 16) & 0xFFFF) as f32 * (std::f32::consts::TAU / 65536.0);
    let r = (1.0 - z * z).max(0.0).sqrt();
    Vec3::new(r * phi.cos(), r * phi.sin(), z)
}

/// Continuous `C²` quintic 3D gradient (Perlin) noise with exact analytical 3D gradient.
#[inline]
fn perlin3_grad_c2(p: Vec3, seed: u32) -> (f32, Vec3) {
    let i0 = p.x.floor() as i32;
    let j0 = p.y.floor() as i32;
    let k0 = p.z.floor() as i32;
    let fx = p.x - i0 as f32;
    let fy = p.y - j0 as f32;
    let fz = p.z - k0 as f32;

    let ux = fx * fx * fx * (fx * (fx * 6.0 - 15.0) + 10.0);
    let uy = fy * fy * fy * (fy * (fy * 6.0 - 15.0) + 10.0);
    let uz = fz * fz * fz * (fz * (fz * 6.0 - 15.0) + 10.0);
    let dux = 30.0 * fx * fx * (fx - 1.0) * (fx - 1.0);
    let duy = 30.0 * fy * fy * (fy - 1.0) * (fy - 1.0);
    let duz = 30.0 * fz * fz * (fz - 1.0) * (fz - 1.0);

    let g000 = grad_vec3_c2(i0, j0, k0, seed);
    let g100 = grad_vec3_c2(i0 + 1, j0, k0, seed);
    let g010 = grad_vec3_c2(i0, j0 + 1, k0, seed);
    let g110 = grad_vec3_c2(i0 + 1, j0 + 1, k0, seed);
    let g001 = grad_vec3_c2(i0, j0, k0 + 1, seed);
    let g101 = grad_vec3_c2(i0 + 1, j0, k0 + 1, seed);
    let g011 = grad_vec3_c2(i0, j0 + 1, k0 + 1, seed);
    let g111 = grad_vec3_c2(i0 + 1, j0 + 1, k0 + 1, seed);

    let v000 = g000.dot(Vec3::new(fx, fy, fz));
    let v100 = g100.dot(Vec3::new(fx - 1.0, fy, fz));
    let v010 = g010.dot(Vec3::new(fx, fy - 1.0, fz));
    let v110 = g110.dot(Vec3::new(fx - 1.0, fy - 1.0, fz));
    let v001 = g001.dot(Vec3::new(fx, fy, fz - 1.0));
    let v101 = g101.dot(Vec3::new(fx - 1.0, fy, fz - 1.0));
    let v011 = g011.dot(Vec3::new(fx, fy - 1.0, fz - 1.0));
    let v111 = g111.dot(Vec3::new(fx - 1.0, fy - 1.0, fz - 1.0));

    let k0_c = v000;
    let k1_c = v100 - v000;
    let k2_c = v010 - v000;
    let k3_c = v001 - v000;
    let k4_c = v000 - v100 - v010 + v110;
    let k5_c = v000 - v010 - v001 + v011;
    let k6_c = v000 - v100 - v001 + v101;
    let k7_c = -v000 + v100 + v010 - v110 + v001 - v101 - v011 + v111;

    let val = k0_c
        + k1_c * ux
        + k2_c * uy
        + k3_c * uz
        + k4_c * ux * uy
        + k5_c * uy * uz
        + k6_c * uz * ux
        + k7_c * ux * uy * uz;

    let g_interp = g000
        + (g100 - g000) * ux
        + (g010 - g000) * uy
        + (g001 - g000) * uz
        + (g000 - g100 - g010 + g110) * (ux * uy)
        + (g000 - g010 - g001 + g011) * (uy * uz)
        + (g000 - g100 - g001 + g101) * (uz * ux)
        + (-g000 + g100 + g010 - g110 + g001 - g101 - g011 + g111) * (ux * uy * uz);

    let dv_du = Vec3::new(
        dux * (k1_c + k4_c * uy + k6_c * uz + k7_c * uy * uz),
        duy * (k2_c + k5_c * uz + k4_c * ux + k7_c * uz * ux),
        duz * (k3_c + k6_c * ux + k5_c * uy + k7_c * ux * uy),
    );
    (val, g_interp + dv_du)
}

#[inline(always)]
fn rot_oct1(p: Vec3) -> Vec3 {
    const K: f32 = 1.0 / 9.0;
    Vec3::new(
        (p.x + 4.0 * p.y + 8.0 * p.z) * K,
        (4.0 * p.x + 7.0 * p.y - 4.0 * p.z) * K,
        (-8.0 * p.x + 4.0 * p.y - p.z) * K,
    )
}

#[inline(always)]
fn rot_oct1_t(g: Vec3) -> Vec3 {
    const K: f32 = 1.0 / 9.0;
    Vec3::new(
        (g.x + 4.0 * g.y - 8.0 * g.z) * K,
        (4.0 * g.x + 7.0 * g.y + 4.0 * g.z) * K,
        (8.0 * g.x - 4.0 * g.y - g.z) * K,
    )
}

#[inline(always)]
fn rot_oct2(p: Vec3) -> Vec3 {
    const K: f32 = 1.0 / 9.0;
    Vec3::new(
        (4.0 * p.x + 7.0 * p.y - 4.0 * p.z) * K,
        (-8.0 * p.x + 4.0 * p.y - p.z) * K,
        (p.x + 4.0 * p.y + 8.0 * p.z) * K,
    )
}

#[inline(always)]
fn rot_oct2_t(g: Vec3) -> Vec3 {
    const K: f32 = 1.0 / 9.0;
    Vec3::new(
        (4.0 * g.x - 8.0 * g.y + g.z) * K,
        (7.0 * g.x + 4.0 * g.y + 4.0 * g.z) * K,
        (-4.0 * g.x - g.y + 8.0 * g.z) * K,
    )
}

/// Smooth 3D value-noise FBM in `[0, 1]` for low-frequency handling smudges and edge-wear breakup.
#[inline]
pub fn eval_value_fbm3(mut p: Vec3, octaves: u32, seed: u32) -> f32 {
    let mut sum = 0.0f32;
    let mut amp = 0.5f32;
    let mut norm = 0.0f32;
    for oct in 0..octaves {
        let s = seed.wrapping_add(oct.wrapping_mul(0x9E37_79B9));
        let i0 = p.x.floor() as i32;
        let j0 = p.y.floor() as i32;
        let k0 = p.z.floor() as i32;
        let fx = p.x - i0 as f32;
        let fy = p.y - j0 as f32;
        let fz = p.z - k0 as f32;
        let ux = fx * fx * (3.0 - 2.0 * fx);
        let uy = fy * fy * (3.0 - 2.0 * fy);
        let uz = fz * fz * (3.0 - 2.0 * fz);
        let lat = |dx: i32, dy: i32, dz: i32| -> f32 {
            (hash_cell_u32(i0 + dx, j0 + dy, k0 + dz, s) & 0xFFFF) as f32 * (1.0 / 65535.0)
        };
        let c00 = lat(0, 0, 0) + (lat(1, 0, 0) - lat(0, 0, 0)) * ux;
        let c10 = lat(0, 1, 0) + (lat(1, 1, 0) - lat(0, 1, 0)) * ux;
        let c01 = lat(0, 0, 1) + (lat(1, 0, 1) - lat(0, 0, 1)) * ux;
        let c11 = lat(0, 1, 1) + (lat(1, 1, 1) - lat(0, 1, 1)) * ux;
        let c0 = c00 + (c10 - c00) * uy;
        let c1 = c01 + (c11 - c01) * uy;
        sum += amp * (c0 + (c1 - c0) * uz);
        norm += amp;
        p = p * 2.07 + Vec3::new(13.7, -7.3, 5.1);
        amp *= 0.5;
    }
    if norm > 0.0 {
        sum / norm
    } else {
        0.5
    }
}

/// Smooth 2-octave laminate adhesive crinkle wave world-space gradient for `FoilSticker` decals.
#[inline]
pub fn eval_foil_crinkle_grad(pos: Vec3, amplitude_m: f32) -> Vec3 {
    if amplitude_m.abs() <= 1e-8 {
        return Vec3::ZERO;
    }
    let s1 = 440.0f32;
    let s2 = 1020.0f32;
    let (_h1, g1) = perlin3_grad_c2(pos * s1, 0xD6E8_FEB8);
    let (_h2, g2) =
        perlin3_grad_c2(rot_oct1(pos * s2) + Vec3::new(5.4, -9.2, 3.7), 0xA076_1D64);
    (g1 * (0.72 * s1) + rot_oct1_t(g2) * (0.28 * s2)) * (amplitude_m * 2.2)
}

/// Evaluate one sparse 3D cellular octave of tapered, slightly curved Mérillou V-groove + ploughed-lip scratches.
#[inline]
fn merillou_scratch_octave(
    pos: Vec3,
    sn: Vec3,
    freq: f32,
    spawn_prob: f32,
    half_width_m: f32,
    depth_m: f32,
    seed: u32,
) -> (Vec3, f32, f32) {
    let q = pos * freq;
    let i0 = (q.x - 0.5).floor() as i32;
    let j0 = (q.y - 0.5).floor() as i32;
    let k0 = (q.z - 0.5).floor() as i32;
    let hw_q = (half_width_m * freq).max(0.0015);

    let mut grad_world = Vec3::ZERO;
    let mut cut_mask = 0.0f32;
    let mut burr_mask = 0.0f32;

    for dk in 0..=1 {
        let kz = k0 + dk;
        for dj in 0..=1 {
            let jy = j0 + dj;
            for di in 0..=1 {
                let ix = i0 + di;
                let h0 = hash_cell_u32(ix, jy, kz, seed);
                let prob = (h0 & 0xFFFF) as f32 * (1.0 / 65535.0);
                if prob >= spawn_prob {
                    continue;
                }
                let h1 = hash_cell_u32(ix, jy, kz, seed ^ 0xA5A5_5A5A);
                let h2 = hash_cell_u32(ix, jy, kz, seed ^ 0x3C6E_F372);

                let jx = ((h0 >> 16) & 0xFF) as f32 * (1.0 / 255.0) - 0.5;
                let jy_off = ((h0 >> 24) & 0xFF) as f32 * (1.0 / 255.0) - 0.5;
                let jz = (h1 & 0xFF) as f32 * (1.0 / 255.0) - 0.5;
                let center = Vec3::new(
                    ix as f32 + 0.5 + jx * 0.58,
                    jy as f32 + 0.5 + jy_off * 0.58,
                    kz as f32 + 0.5 + jz * 0.58,
                );

                let rel = q - center;
                if rel.len_sq() > 0.62 {
                    continue;
                }
                let z_dist = rel.dot(sn).abs();
                if z_dist >= 0.44 {
                    continue;
                }
                let z_t = ((0.44 - z_dist) / 0.28).clamp(0.0, 1.0);
                let z_gate = z_t * z_t * (3.0 - 2.0 * z_t);

                let dx = ((h1 >> 8) & 0xFF) as f32 * (1.0 / 127.5) - 1.0;
                let dy = ((h1 >> 16) & 0xFF) as f32 * (1.0 / 127.5) - 1.0;
                let dz = ((h1 >> 24) & 0xFF) as f32 * (1.0 / 127.5) - 1.0;
                let dir_raw = Vec3::new(dx, dy, dz);
                let Some(t_dir) = (dir_raw - sn * sn.dot(dir_raw)).try_normalize() else {
                    continue;
                };
                let b_dir = sn.cross(t_dir);

                let half_len = 0.22 + 0.24 * ((h2 & 0xFF) as f32 * (1.0 / 255.0));
                let bend = (((h2 >> 8) & 0xFF) as f32 * (1.0 / 255.0) - 0.5) * 0.24;
                let amp_var = 0.55 + 0.45 * (((h2 >> 16) & 0xFF) as f32 * (1.0 / 255.0));

                let along = rel.dot(t_dir);
                if along.abs() >= half_len {
                    continue;
                }
                let s_along = along / half_len;
                let taper = (1.0 - s_along * s_along).clamp(0.0, 1.0);
                let eff_hw = hw_q * (0.45 + 0.55 * taper);
                let perp = rel.dot(b_dir) - bend * (along * along);
                let u = perp / eff_hw;
                let au = u.abs();
                if au >= 2.25 {
                    continue;
                }

                let mut dh_du = 0.0f32;
                let w = taper * z_gate * amp_var;
                if au < 1.0 {
                    let om = 1.0 - u * u;
                    dh_du += 4.0 * u * om;
                    cut_mask = cut_mask.max(om * om * w);
                }
                if au > 0.72 && au < 2.22 {
                    let s = (au - 1.47) * (1.0 / 0.75);
                    if s.abs() < 1.0 {
                        let oms = 1.0 - s * s;
                        let ridge = oms * oms;
                        dh_du += -0.30 * 4.0 * s * oms * (1.0 / 0.75) * u.signum();
                        burr_mask = burr_mask.max(ridge * w);
                    }
                }

                let dperp_dworld = (b_dir - t_dir * (2.0 * bend * along)) * freq;
                grad_world += dperp_dworld * (dh_du * (w * depth_m / eff_hw));
            }
        }
    }
    (grad_world, cut_mask, burr_mask)
}

/// Mérillou et al. (2001) dual-scale anisotropic V-groove + ploughed-burr handling micro-scratches.
#[inline]
pub fn eval_merillou_scratches(
    pos: Vec3,
    sn: Vec3,
    density: f32,
    depth_m: f32,
) -> (Vec3, f32, f32) {
    if density <= 1e-4 || depth_m <= 1e-8 {
        return (Vec3::ZERO, 0.0, 0.0);
    }
    let p1 = (0.19 * density).clamp(0.0, 0.65);
    let p2 = (0.24 * density).clamp(0.0, 0.72);
    let (g1, c1, b1) = merillou_scratch_octave(pos, sn, 84.0, p1, 0.000_050, depth_m, 0x6A09_E667);
    let (g2, c2, b2) =
        merillou_scratch_octave(pos, sn, 175.0, p2, 0.000_036, depth_m * 0.60, 0xBB67_AE85);
    (g1 + g2, c1.max(c2 * 0.75), b1.max(b2 * 0.75))
}

/// Variance-normalized 3D coherent complex phasor octave `(re, im)` with exact unit variance `E[re² + im²] = 1`
/// everywhere in `R³` (zero lattice-periodicity modulation).
#[inline]
fn coherent_phasor_octave(p: Vec3, seed: u32) -> (f32, f32) {
    const PHASORS_16: [(f32, f32); 16] = [
        (1.0, 0.0),
        (0.923_879_5, 0.382_683_43),
        (0.707_106_77, 0.707_106_77),
        (0.382_683_43, 0.923_879_5),
        (0.0, 1.0),
        (-0.382_683_43, 0.923_879_5),
        (-0.707_106_77, 0.707_106_77),
        (-0.923_879_5, 0.382_683_43),
        (-1.0, 0.0),
        (-0.923_879_5, -0.382_683_43),
        (-0.707_106_77, -0.707_106_77),
        (-0.382_683_43, -0.923_879_5),
        (0.0, -1.0),
        (0.382_683_43, -0.923_879_5),
        (0.707_106_77, -0.707_106_77),
        (0.923_879_5, -0.382_683_43),
    ];
    let i0 = p.x.floor() as i32;
    let j0 = p.y.floor() as i32;
    let k0 = p.z.floor() as i32;
    let fx = p.x - i0 as f32;
    let fy = p.y - j0 as f32;
    let fz = p.z - k0 as f32;
    let ux = fx * fx * fx * (fx * (fx * 6.0 - 15.0) + 10.0);
    let uy = fy * fy * fy * (fy * (fy * 6.0 - 15.0) + 10.0);
    let uz = fz * fz * fz * (fz * (fz * 6.0 - 15.0) + 10.0);

    let ph = |dx: i32, dy: i32, dz: i32| -> (f32, f32) {
        let idx = (hash_cell_u32(i0 + dx, j0 + dy, k0 + dz, seed) & 15) as usize;
        PHASORS_16[idx]
    };
    let lerp2 = |a: (f32, f32), b: (f32, f32), t: f32| -> (f32, f32) {
        (a.0 + (b.0 - a.0) * t, a.1 + (b.1 - a.1) * t)
    };
    let c00 = lerp2(ph(0, 0, 0), ph(1, 0, 0), ux);
    let c10 = lerp2(ph(0, 1, 0), ph(1, 1, 0), ux);
    let c01 = lerp2(ph(0, 0, 1), ph(1, 0, 1), ux);
    let c11 = lerp2(ph(0, 1, 1), ph(1, 1, 1), ux);
    let c0 = lerp2(c00, c10, uy);
    let c1 = lerp2(c01, c11, uy);
    let (re, im) = lerp2(c0, c1, uz);

    let wx = (1.0 - ux) * (1.0 - ux) + ux * ux;
    let wy = (1.0 - uy) * (1.0 - uy) + uy * uy;
    let wz = (1.0 - uz) * (1.0 - uz) + uz * uz;
    let inv_sigma = 1.0 / (wx * wy * wz).max(1e-4).sqrt();
    (re * inv_sigma, im * inv_sigma)
}

impl SurfaceDetail {
    /// Returns `true` when this material acts as a Volume-Bragg collimated optical hologram.
    #[inline(always)]
    pub fn is_collimated(&self) -> bool {
        Vec3::from_array(self.collimated_axis).len_sq() > 0.25
    }

    /// Smooth angular eyebox transmission weight (`1.0` inside eyebox cone, `0.0` outside).
    #[inline]
    pub fn collimated_eyebox_weight(&self, wo: Vec3) -> f32 {
        let Some(axis) = Vec3::from_array(self.collimated_axis).try_normalize() else {
            return 1.0;
        };
        let Some(v) = wo.try_normalize() else {
            return 0.0;
        };
        let c = v.dot(axis);
        let c_outer = self.eyebox_cos.clamp(-0.99, 0.9995);
        let c_inner = (c_outer + (1.0 - c_outer) * 0.35).min(0.9999);
        let t = ((c - c_outer) / (c_inner - c_outer).max(1e-4)).clamp(0.0, 1.0);
        t * t * (3.0 - 2.0 * t)
    }

    /// Evaluate coherent monochromatic laser-speckle intensity multiplier (`mean ≈ 1.0` inside eyebox, `0.0` outside).
    /// Models two-scale random-phasor Rayleigh interference (`I = |E|²`) with destructive-interference dark voids
    /// and bright constructive-interference sparkles plus subtle angular pupil parallax.
    #[inline]
    pub fn eval_laser_speckle_gain(&self, pos: Vec3, wo: Vec3) -> f32 {
        let eye = self.collimated_eyebox_weight(wo);
        if eye <= 1e-5 {
            return 0.0;
        }
        let spk = self.laser_speckle.clamp(0.0, 1.0);
        if spk <= 1e-4 {
            return eye;
        }
        let scale = self.speckle_scale.max(10.0);
        let p_parallax = pos + wo * (0.32 / scale);
        let (re1, im1) = coherent_phasor_octave(p_parallax * scale, 0x6C50_B47D);
        let p2 = Vec3::new(
            p_parallax.x * 0.86 - p_parallax.y * 0.51,
            p_parallax.x * 0.51 + p_parallax.y * 0.86,
            p_parallax.z,
        ) * (scale * 2.13)
            + Vec3::new(17.3, -9.7, 5.1);
        let (re2, im2) = coherent_phasor_octave(p2, 0x9E37_79B9);
        // 0.80² + 0.60² == 1.00 -> exact unit-mean negative-exponential Rayleigh speckle intensity!
        let re = 0.80 * re1 + 0.60 * re2;
        let im = 0.80 * im1 + 0.60 * im2;
        let rayleigh_i = re * re + im * im;
        // High-contrast coherent interference shaping while preserving exact unit mean E[shaped] ≈ 1.005:
        // deepens destructive-interference phase-vortex voids (`I < 0.62 -> 0..0.16`, ~46% of area)
        // while preserving sparkling constructive peaks (`1.5..3.8x`), matching 650 nm / 590 nm holograms.
        let shaped = if rayleigh_i < 0.62 {
            let t = rayleigh_i * (1.0 / 0.62);
            (t * t * t) * 0.16
        } else {
            0.16 + (rayleigh_i - 0.62) * 1.68
        };
        eye * (1.0 + spk * (shaped - 1.0)).max(0.0)
    }

    #[inline(always)]
    pub fn needs_bvh_probe(&self) -> bool {
        self.bevel_radius > 1e-6
            || self.edge_wear > 1e-4
            || self.cavity_dirt > 1e-4
            || self.joint_grime > 1e-4
            || self.dust > 1e-4
    }

    #[inline(always)]
    pub fn has_procedural_grain(&self) -> bool {
        self.grain_kind != GrainKind::None && self.bump_amplitude.abs() > 1e-8
    }

    /// Evaluate continuous `C²` procedural micro-relief height in meters and world-space 3D gradient `∇h(pos)`.
    #[inline]
    pub fn eval_grain_height_and_grad(&self, pos: Vec3) -> (f32, Vec3) {
        if !self.has_procedural_grain() {
            return (0.0, Vec3::ZERO);
        }
        let s = self.grain_scale.max(1e-3);
        let a_norm = self.bump_amplitude * 2.0;
        match self.grain_kind {
            GrainKind::None => (0.0, Vec3::ZERO),
            GrainKind::CastStipple => {
                let f0 = s * 0.42;
                let f1 = s * 1.08;
                let f2 = s * 2.10;
                let (v0, g0) = perlin3_grad_c2(pos * f0, 0x1B87_3593);
                let (v1, g1) =
                    perlin3_grad_c2(rot_oct1(pos * f1) + Vec3::new(19.3, -11.7, 7.9), 0xCC9E_2D51);
                let (v2, g2) = perlin3_grad_c2(
                    rot_oct2(pos * f2) + Vec3::new(-7.4, 13.1, -5.2),
                    0x517C_C1B7,
                );
                let h1 = v1 - 0.42 * v1 * v1;
                let dh1 = 1.0 - 0.84 * v1;
                let h2 = v2 - 0.38 * v2 * v2;
                let dh2 = 1.0 - 0.76 * v2;
                let h = (v0 * 0.14 + h1 * 0.88 + h2 * 0.40) * a_norm;
                let grad = (g0 * (0.14 * f0)
                    + rot_oct1_t(g1) * (0.88 * dh1 * f1)
                    + rot_oct2_t(g2) * (0.40 * dh2 * f2))
                    * a_norm;
                (h, grad)
            }
            GrainKind::BeadBlast => {
                let f0 = s * 0.55;
                let f1 = s * 1.30;
                let f2 = s * 2.55;
                let (v0, g0) = perlin3_grad_c2(pos * f0, 0x85EB_CA6B);
                let (v1, g1) = perlin3_grad_c2(
                    rot_oct1(pos * f1) + Vec3::new(-8.1, 23.4, -14.2),
                    0xC2B2_AE35,
                );
                let (v2, g2) = perlin3_grad_c2(
                    rot_oct2(pos * f2) + Vec3::new(11.3, -6.7, 17.9),
                    0x94D0_49BB,
                );
                let h = (v0 * 0.16 + v1 * 0.82 + v2 * 0.42) * a_norm;
                let grad = (g0 * (0.16 * f0)
                    + rot_oct1_t(g1) * (0.82 * f1)
                    + rot_oct2_t(g2) * (0.42 * f2))
                    * a_norm;
                (h, grad)
            }
            GrainKind::FoilCrinkle => {
                let f0 = s * 0.42;
                let f1 = s * 0.95;
                let (v0, g0) = perlin3_grad_c2(pos * f0, 0x27D4_EB2D);
                let (v1, g1) =
                    perlin3_grad_c2(rot_oct1(pos * f1) + Vec3::new(5.4, -9.2, 3.7), 0x1656_67B1);
                let h = (v0 * 0.42 + v1 * 0.16) * a_norm;
                let grad = (g0 * (0.42 * f0) + rot_oct1_t(g1) * (0.16 * f1)) * a_norm;
                (h, grad)
            }
        }
    }
}

/// Texture bindings for a material (1:1 parity with Forma & Hullyeah `.glb` PBR outputs).
#[derive(Clone, Copy, Debug, Default)]
pub struct MaterialTextures {
    pub base_color: Option<u32>,
    /// glTF metallicRoughnessTexture (G = roughness, B = metallic; R may carry AO in Hullyeah ORM).
    pub metallic_roughness: Option<u32>,
    /// Tangent-space normal map (decoded using vertex `TANGENT` + bitangent sign, or triplanar frame).
    pub normal: Option<u32>,
    pub normal_scale: f32,
    /// Occlusion texture (R channel = baked AO, matching Hullyeah Multi-Cone SDF-AO).
    pub occlusion: Option<u32>,
    pub occlusion_strength: f32,
    pub emissive: Option<u32>,
    /// Optional height/displacement texture (R channel in `[0, 1]`, centered around `0.5`).
    pub displacement: Option<u32>,
    /// Physical displacement amplitude in meters (`0.0` = disabled).
    pub displacement_scale: f32,
    pub mapping: TextureMapping,
    pub uv_transform: UvTransform,
}

impl MaterialTextures {
    pub fn new() -> Self {
        Self {
            normal_scale: 1.0,
            occlusion_strength: 1.0,
            ..Self::default()
        }
    }
}

/// Full named material in `Scene`.
#[derive(Clone, Debug)]
pub struct Material {
    pub name: String,
    pub pbr: OpenPbrParams,
    pub textures: MaterialTextures,
    pub detail: SurfaceDetail,
    pub svm: Vec<SvmOp>,
    pub svm_consts: Vec<f32>,
}

impl Default for Material {
    fn default() -> Self {
        let mut pbr = OpenPbrParams::default();
        pbr.recompute_flags();
        Self {
            name: "default".into(),
            pbr,
            textures: MaterialTextures::new(),
            detail: SurfaceDetail::default(),
            svm: Vec::new(),
            svm_consts: Vec::new(),
        }
    }
}

impl Material {
    pub fn from_pbr(name: impl Into<String>, mut pbr: OpenPbrParams) -> Self {
        pbr.recompute_flags();
        Self {
            name: name.into(),
            pbr,
            textures: MaterialTextures::new(),
            detail: SurfaceDetail::default(),
            svm: Vec::new(),
            svm_consts: Vec::new(),
        }
    }

    /// Construct a physically based Chiang (2016) / Marschner hair material from melanin concentration.
    /// Encodes `sigma_a` in `sss_radius`, azimuthal roughness `beta_n` in `coat_roughness`,
    /// longitudinal roughness `beta_m` in `specular_roughness`, fiber IOR in `specular_ior`,
    /// cuticle tilt angle (radians) in `sss_anisotropy`, and random melanin variation in `coat_weight`.
    #[allow(clippy::too_many_arguments)]
    pub fn hair_melanin(
        name: impl Into<String>,
        melanin: f32,
        melanin_redness: f32,
        tint: Vec3,
        beta_m: f32,
        beta_n: f32,
        tilt_deg: f32,
        ior: f32,
        random_variation: f32,
    ) -> Self {
        let bm = beta_m.clamp(0.05, 1.0);
        let bn = beta_n.clamp(0.05, 1.0);
        let sa = hair_melanin_sigma_a(melanin, melanin_redness, tint, bn);
        let preview = hair_sigma_a_to_preview_albedo(sa, bn);
        let mut p = OpenPbrParams::default();
        p.base_color = preview.to_array();
        p.specular_roughness = bm;
        p.coat_roughness = bn;
        p.specular_ior = ior.clamp(1.01, 2.5);
        p.specular_weight = 1.0;
        p.sss_radius = sa.to_array();
        p.sss_weight = 0.0;
        p.sss_anisotropy = tilt_deg.clamp(-12.0, 12.0).to_radians();
        p.coat_weight = random_variation.clamp(0.0, 1.0);
        p.flags = LOBE_HAIR | LOBE_DOUBLE_SIDED;
        Self::from_pbr(name, p)
    }

    pub fn preset(name: &str) -> Self {
        let mut p = OpenPbrParams::default();
        match name {
            "hair" | "hair_brunette" => {
                return Self::hair_melanin(name, 0.76, 0.28, Vec3::ONE, 0.28, 0.34, 2.5, 1.55, 0.18);
            }
            "hair_blonde" => {
                return Self::hair_melanin(name, 0.24, 0.34, Vec3::ONE, 0.25, 0.30, 2.5, 1.55, 0.16);
            }
            "hair_auburn" | "hair_red" => {
                return Self::hair_melanin(name, 0.60, 0.76, Vec3::ONE, 0.26, 0.32, 2.5, 1.55, 0.20);
            }
            "hair_black" => {
                return Self::hair_melanin(name, 0.985, 0.04, Vec3::ONE, 0.30, 0.34, 2.5, 1.55, 0.08);
            }
            "hair_silver" | "hair_grey" => {
                return Self::hair_melanin(name, 0.06, 0.08, Vec3::ONE, 0.28, 0.34, 2.5, 1.55, 0.12);
            }
            "hair_white" => {
                return Self::hair_melanin(name, 0.0, 0.0, Vec3::ONE, 0.28, 0.32, 2.0, 1.55, 0.0);
            }
            "cornea" | "eye_cornea" => {
                p.base_color = [0.995, 0.998, 1.0];
                p.transmission_color = [0.995, 0.998, 1.0];
                p.transmission_weight = 1.0;
                p.specular_roughness = 0.008;
                p.specular_ior = 1.376;
                p.transmission_depth = 0.08;
                p.flags = LOBE_CAUSTIC_CASTER;
            }
            "caustic_glass" | "crystal" => {
                p.base_color = [0.98, 0.995, 1.0];
                p.transmission_color = [0.96, 0.992, 0.988];
                p.transmission_weight = 1.0;
                p.specular_roughness = 0.01;
                p.specular_ior = 1.52;
                p.transmission_depth = 0.45;
                p.flags = LOBE_CAUSTIC_CASTER;
            }
            "brushed_steel" | "steel" => {
                p.base_color = [0.68, 0.72, 0.78];
                p.base_metalness = 0.95;
                p.specular_roughness = 0.22;
                p.specular_anisotropy = 0.55;
            }
            "gold" => {
                p.base_color = [0.94, 0.77, 0.37];
                p.specular_color = [1.0, 0.92, 0.68];
                p.base_metalness = 1.0;
                p.specular_roughness = 0.16;
            }
            "copper" => {
                p.base_color = [0.92, 0.52, 0.38];
                p.base_metalness = 1.0;
                p.specular_roughness = 0.20;
            }
            "glass" | "clear_glass" => {
                p.base_color = [0.98, 0.99, 1.0];
                p.transmission_color = [0.96, 0.99, 0.98];
                p.transmission_weight = 1.0;
                p.specular_roughness = 0.02;
                p.specular_ior = 1.52;
                p.transmission_depth = 0.5;
            }
            "frosted_glass" => {
                p.base_color = [0.95, 0.97, 0.99];
                p.transmission_weight = 0.95;
                p.specular_roughness = 0.25;
                p.specular_ior = 1.5;
            }
            "car_paint" => {
                p.base_color = [0.58, 0.05, 0.06];
                p.base_metalness = 0.35;
                p.specular_roughness = 0.28;
                p.coat_weight = 1.0;
                p.coat_roughness = 0.03;
                p.coat_ior = 1.55;
            }
            "ceramic" | "porcelain" => {
                p.base_color = [0.88, 0.87, 0.84];
                p.specular_roughness = 0.18;
                p.coat_weight = 0.6;
                p.coat_roughness = 0.04;
            }
            "velvet" | "cloth" => {
                p.base_color = [0.16, 0.22, 0.38];
                p.base_diffuse_roughness = 0.75;
                p.specular_weight = 0.15;
                p.specular_roughness = 0.85;
                p.fuzz_weight = 0.9;
                p.fuzz_color = [0.55, 0.65, 0.9];
                p.fuzz_roughness = 0.45;
            }
            "iridescent" => {
                p.base_color = [0.22, 0.25, 0.32];
                p.base_metalness = 0.8;
                p.specular_roughness = 0.18;
                p.thin_film_weight = 1.0;
                p.thin_film_thickness_nm = 460.0;
                p.thin_film_ior = 1.45;
            }
            "clay" | "matte" => {
                p.base_color = [0.65, 0.63, 0.60];
                p.base_diffuse_roughness = 0.6;
                p.specular_weight = 0.25;
                p.specular_roughness = 0.7;
            }
            "skin" | "human_skin" => {
                // Measured dermal/epidermal human skin preset (OpenPBR v1.1.2 / Chiang 2016):
                // dual-lobe specular (broad matte-satin pore lobe + subtle sebum coat), vellus peach fuzz,
                // and forward-scattering random-walk dermis MFP (R=4.8mm, G=1.7mm, B=0.7mm).
                p.base_color = [0.76, 0.48, 0.36];
                p.specular_ior = 1.40;
                p.specular_weight = 0.56;
                p.specular_roughness = 0.50;
                p.coat_weight = 0.12;
                p.coat_roughness = 0.28;
                p.coat_ior = 1.45;
                p.coat_darkening = 0.0;
                p.fuzz_weight = 0.22;
                p.fuzz_color = [0.97, 0.88, 0.80];
                p.fuzz_roughness = 0.56;
                p.sss_weight = 1.0;
                p.sss_radius = [0.0048, 0.0017, 0.0007];
                p.sss_anisotropy = 0.75;
            }
            _ => {}
        }
        Self::from_pbr(name, p)
    }
}
