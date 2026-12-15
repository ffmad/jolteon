use std::ops::{Add, AddAssign, Div, Mul, MulAssign, Neg, Sub, SubAssign};

pub const PI: f32 = std::f32::consts::PI;
pub const TAU: f32 = std::f32::consts::TAU;
pub const INV_PI: f32 = std::f32::consts::FRAC_1_PI;
pub const INV_TAU: f32 = 0.159_154_94;

#[derive(Clone, Copy, Debug, Default, PartialEq)]
#[repr(C)]
pub struct Vec2 {
    pub x: f32,
    pub y: f32,
}

impl Vec2 {
    pub const ZERO: Self = Self { x: 0.0, y: 0.0 };
    #[inline(always)]
    pub const fn new(x: f32, y: f32) -> Self { Self { x, y } }
    #[inline(always)]
    pub fn dot(self, o: Self) -> f32 { self.x * o.x + self.y * o.y }
    #[inline(always)]
    pub fn len(self) -> f32 { self.dot(self).sqrt() }
}

impl Add for Vec2 {
    type Output = Self;
    #[inline(always)] fn add(self, o: Self) -> Self { Self::new(self.x + o.x, self.y + o.y) }
}
impl Sub for Vec2 {
    type Output = Self;
    #[inline(always)] fn sub(self, o: Self) -> Self { Self::new(self.x - o.x, self.y - o.y) }
}
impl Mul<f32> for Vec2 {
    type Output = Self;
    #[inline(always)] fn mul(self, s: f32) -> Self { Self::new(self.x * s, self.y * s) }
}

#[derive(Clone, Copy, Debug, Default, PartialEq)]
#[repr(C)]
pub struct Vec3 {
    pub x: f32,
    pub y: f32,
    pub z: f32,
}

impl Vec3 {
    pub const ZERO: Self = Self { x: 0.0, y: 0.0, z: 0.0 };
    pub const ONE: Self = Self { x: 1.0, y: 1.0, z: 1.0 };
    pub const X: Self = Self { x: 1.0, y: 0.0, z: 0.0 };
    pub const Y: Self = Self { x: 0.0, y: 1.0, z: 0.0 };
    pub const Z: Self = Self { x: 0.0, y: 0.0, z: 1.0 };

    #[inline(always)] pub const fn new(x: f32, y: f32, z: f32) -> Self { Self { x, y, z } }
    #[inline(always)] pub const fn splat(v: f32) -> Self { Self { x: v, y: v, z: v } }
    #[inline(always)] pub const fn from_array(a: [f32; 3]) -> Self { Self { x: a[0], y: a[1], z: a[2] } }
    #[inline(always)] pub const fn to_array(self) -> [f32; 3] { [self.x, self.y, self.z] }
    #[inline(always)] pub fn axis(self, i: usize) -> f32 { match i { 0 => self.x, 1 => self.y, _ => self.z } }
    #[inline(always)] pub fn dot(self, o: Self) -> f32 { self.x * o.x + self.y * o.y + self.z * o.z }
    #[inline(always)] pub fn cross(self, o: Self) -> Self {
        Self::new(
            self.y * o.z - self.z * o.y,
            self.z * o.x - self.x * o.z,
            self.x * o.y - self.y * o.x,
        )
    }
    #[inline(always)] pub fn len_sq(self) -> f32 { self.dot(self) }
    #[inline(always)] pub fn len(self) -> f32 { self.len_sq().sqrt() }
    #[inline(always)] pub fn normalize(self) -> Self {
        let l = self.len();
        if l > 1e-20 { self * (1.0 / l) } else { Self::Z }
    }
    #[inline(always)] pub fn try_normalize(self) -> Option<Self> {
        let l = self.len();
        if l > 1e-12 { Some(self * (1.0 / l)) } else { None }
    }
    #[inline(always)] pub fn min(self, o: Self) -> Self { Self::new(self.x.min(o.x), self.y.min(o.y), self.z.min(o.z)) }
    #[inline(always)] pub fn max(self, o: Self) -> Self { Self::new(self.x.max(o.x), self.y.max(o.y), self.z.max(o.z)) }
    #[inline(always)] pub fn clamp(self, lo: f32, hi: f32) -> Self {
        Self::new(self.x.clamp(lo, hi), self.y.clamp(lo, hi), self.z.clamp(lo, hi))
    }
    #[inline(always)] pub fn abs(self) -> Self { Self::new(self.x.abs(), self.y.abs(), self.z.abs()) }
    #[inline(always)] pub fn max_elem(self) -> f32 { self.x.max(self.y).max(self.z) }
    #[inline(always)] pub fn min_elem(self) -> f32 { self.x.min(self.y).min(self.z) }
    #[inline(always)] pub fn luminance(self) -> f32 { 0.2126 * self.x + 0.7152 * self.y + 0.0722 * self.z }
    #[inline(always)] pub fn lerp(self, o: Self, t: f32) -> Self { self + (o - self) * t }
    #[inline(always)] pub fn is_finite(self) -> bool { self.x.is_finite() && self.y.is_finite() && self.z.is_finite() }
    #[inline(always)] pub fn mul_elem(self, o: Self) -> Self { Self::new(self.x * o.x, self.y * o.y, self.z * o.z) }
    #[inline(always)] pub fn div_elem(self, o: Self) -> Self { Self::new(self.x / o.x, self.y / o.y, self.z / o.z) }
    #[inline(always)] pub fn reflect(self, n: Self) -> Self { self - n * (2.0 * self.dot(n)) }
    #[inline(always)] pub fn exp(self) -> Self { Self::new(self.x.exp(), self.y.exp(), self.z.exp()) }
}

impl Add for Vec3 {
    type Output = Self;
    #[inline(always)] fn add(self, o: Self) -> Self { Self::new(self.x + o.x, self.y + o.y, self.z + o.z) }
}
impl AddAssign for Vec3 {
    #[inline(always)] fn add_assign(&mut self, o: Self) { self.x += o.x; self.y += o.y; self.z += o.z; }
}
impl Sub for Vec3 {
    type Output = Self;
    #[inline(always)] fn sub(self, o: Self) -> Self { Self::new(self.x - o.x, self.y - o.y, self.z - o.z) }
}
impl SubAssign for Vec3 {
    #[inline(always)] fn sub_assign(&mut self, o: Self) { self.x -= o.x; self.y -= o.y; self.z -= o.z; }
}
impl Mul<f32> for Vec3 {
    type Output = Self;
    #[inline(always)] fn mul(self, s: f32) -> Self { Self::new(self.x * s, self.y * s, self.z * s) }
}
impl Mul<Vec3> for f32 {
    type Output = Vec3;
    #[inline(always)] fn mul(self, v: Vec3) -> Vec3 { Vec3::new(self * v.x, self * v.y, self * v.z) }
}
impl Mul<Vec3> for Vec3 {
    type Output = Self;
    #[inline(always)] fn mul(self, o: Self) -> Self { Self::new(self.x * o.x, self.y * o.y, self.z * o.z) }
}
impl MulAssign<f32> for Vec3 {
    #[inline(always)] fn mul_assign(&mut self, s: f32) { self.x *= s; self.y *= s; self.z *= s; }
}
impl MulAssign<Vec3> for Vec3 {
    #[inline(always)] fn mul_assign(&mut self, o: Self) { self.x *= o.x; self.y *= o.y; self.z *= o.z; }
}
impl Div<f32> for Vec3 {
    type Output = Self;
    #[inline(always)] fn div(self, s: f32) -> Self { let inv = 1.0 / s; Self::new(self.x * inv, self.y * inv, self.z * inv) }
}
impl Neg for Vec3 {
    type Output = Self;
    #[inline(always)] fn neg(self) -> Self { Self::new(-self.x, -self.y, -self.z) }
}

#[derive(Clone, Copy, Debug, Default, PartialEq)]
#[repr(C)]
pub struct Vec4 {
    pub x: f32,
    pub y: f32,
    pub z: f32,
    pub w: f32,
}

impl Vec4 {
    #[inline(always)] pub const fn new(x: f32, y: f32, z: f32, w: f32) -> Self { Self { x, y, z, w } }
    #[inline(always)] pub const fn xyz(self) -> Vec3 { Vec3::new(self.x, self.y, self.z) }
}

/// Column-major 4x4 transformation matrix.
#[derive(Clone, Copy, Debug, PartialEq)]
#[repr(C)]
pub struct Mat4 {
    pub cols: [[f32; 4]; 4],
}

impl Default for Mat4 {
    fn default() -> Self { Self::IDENTITY }
}

impl Mat4 {
    pub const IDENTITY: Self = Self {
        cols: [
            [1.0, 0.0, 0.0, 0.0],
            [0.0, 1.0, 0.0, 0.0],
            [0.0, 0.0, 1.0, 0.0],
            [0.0, 0.0, 0.0, 1.0],
        ],
    };

    pub fn from_translation(t: Vec3) -> Self {
        let mut m = Self::IDENTITY;
        m.cols[3] = [t.x, t.y, t.z, 1.0];
        m
    }

    pub fn from_scale(s: Vec3) -> Self {
        Self {
            cols: [
                [s.x, 0.0, 0.0, 0.0],
                [0.0, s.y, 0.0, 0.0],
                [0.0, 0.0, s.z, 0.0],
                [0.0, 0.0, 0.0, 1.0],
            ],
        }
    }

    pub fn from_rotation_x(rad: f32) -> Self {
        let (s, c) = rad.sin_cos();
        Self {
            cols: [
                [1.0, 0.0, 0.0, 0.0],
                [0.0, c, s, 0.0],
                [0.0, -s, c, 0.0],
                [0.0, 0.0, 0.0, 1.0],
            ],
        }
    }

    pub fn from_rotation_y(rad: f32) -> Self {
        let (s, c) = rad.sin_cos();
        Self {
            cols: [
                [c, 0.0, -s, 0.0],
                [0.0, 1.0, 0.0, 0.0],
                [s, 0.0, c, 0.0],
                [0.0, 0.0, 0.0, 1.0],
            ],
        }
    }

    pub fn from_rotation_z(rad: f32) -> Self {
        let (s, c) = rad.sin_cos();
        Self {
            cols: [
                [c, s, 0.0, 0.0],
                [-s, c, 0.0, 0.0],
                [0.0, 0.0, 1.0, 0.0],
                [0.0, 0.0, 0.0, 1.0],
            ],
        }
    }

    /// Euler XYZ rotation in degrees (matches Blender & Forma).
    pub fn from_euler_deg(rx: f32, ry: f32, rz: f32) -> Self {
        let d = PI / 180.0;
        Self::from_rotation_z(rz * d) * Self::from_rotation_y(ry * d) * Self::from_rotation_x(rx * d)
    }

    /// Quaternion `(x, y, z, w)` to Mat4.
    pub fn from_quat(q: [f32; 4]) -> Self {
        let [x, y, z, w] = q;
        let len = (x * x + y * y + z * z + w * w).sqrt();
        let (x, y, z, w) = if len > 1e-12 { (x / len, y / len, z / len, w / len) } else { (0.0, 0.0, 0.0, 1.0) };
        let xx = x * x; let yy = y * y; let zz = z * z;
        let xy = x * y; let xz = x * z; let yz = y * z;
        let wx = w * x; let wy = w * y; let wz = w * z;
        Self {
            cols: [
                [1.0 - 2.0 * (yy + zz), 2.0 * (xy + wz), 2.0 * (xz - wy), 0.0],
                [2.0 * (xy - wz), 1.0 - 2.0 * (xx + zz), 2.0 * (yz + wx), 0.0],
                [2.0 * (xz + wy), 2.0 * (yz - wx), 1.0 - 2.0 * (xx + yy), 0.0],
                [0.0, 0.0, 0.0, 1.0],
            ],
        }
    }

    /// Convert glTF Y-up (+Y up, +Z forward) to Jolteon/Blender/Forma Z-up (+Z up, -Y forward):
    /// `(x, y, z)_gltf -> (x, -z, y)_zup`.
    pub fn yup_to_zup() -> Self {
        Self {
            cols: [
                [1.0, 0.0, 0.0, 0.0],
                [0.0, 0.0, 1.0, 0.0],
                [0.0, -1.0, 0.0, 0.0],
                [0.0, 0.0, 0.0, 1.0],
            ],
        }
    }

    #[inline(always)]
    pub fn mul_vec4(self, v: Vec4) -> Vec4 {
        let c = self.cols;
        Vec4::new(
            c[0][0] * v.x + c[1][0] * v.y + c[2][0] * v.z + c[3][0] * v.w,
            c[0][1] * v.x + c[1][1] * v.y + c[2][1] * v.z + c[3][1] * v.w,
            c[0][2] * v.x + c[1][2] * v.y + c[2][2] * v.z + c[3][2] * v.w,
            c[0][3] * v.x + c[1][3] * v.y + c[2][3] * v.z + c[3][3] * v.w,
        )
    }

    #[inline(always)]
    pub fn transform_point(self, p: Vec3) -> Vec3 {
        let c = self.cols;
        Vec3::new(
            c[0][0] * p.x + c[1][0] * p.y + c[2][0] * p.z + c[3][0],
            c[0][1] * p.x + c[1][1] * p.y + c[2][1] * p.z + c[3][1],
            c[0][2] * p.x + c[1][2] * p.y + c[2][2] * p.z + c[3][2],
        )
    }

    #[inline(always)]
    pub fn transform_vector(self, v: Vec3) -> Vec3 {
        let c = self.cols;
        Vec3::new(
            c[0][0] * v.x + c[1][0] * v.y + c[2][0] * v.z,
            c[0][1] * v.x + c[1][1] * v.y + c[2][1] * v.z,
            c[0][2] * v.x + c[1][2] * v.y + c[2][2] * v.z,
        )
    }

    pub fn transpose(self) -> Self {
        let mut out = [[0.0; 4]; 4];
        for i in 0..4 {
            for j in 0..4 {
                out[i][j] = self.cols[j][i];
            }
        }
        Self { cols: out }
    }

    /// General 4x4 matrix inverse (Gauss-Jordan / cofactor). Falls back to IDENTITY if singular.
    pub fn inverse(self) -> Self {
        let mut a = [[0.0f64; 8]; 4];
        for r in 0..4 {
            for c in 0..4 {
                a[r][c] = self.cols[c][r] as f64;
                a[r][c + 4] = if r == c { 1.0 } else { 0.0 };
            }
        }
        for i in 0..4 {
            let mut pivot = i;
            let mut max_v = a[i][i].abs();
            for r in (i + 1)..4 {
                if a[r][i].abs() > max_v {
                    max_v = a[r][i].abs();
                    pivot = r;
                }
            }
            if max_v < 1e-18 {
                return Self::IDENTITY;
            }
            if pivot != i {
                a.swap(i, pivot);
            }
            let div = a[i][i];
            for c in 0..8 { a[i][c] /= div; }
            for r in 0..4 {
                if r != i {
                    let f = a[r][i];
                    for c in 0..8 { a[r][c] -= f * a[i][c]; }
                }
            }
        }
        let mut out = [[0.0f32; 4]; 4];
        for r in 0..4 {
            for c in 0..4 {
                out[c][r] = a[r][c + 4] as f32;
            }
        }
        Self { cols: out }
    }

    /// Transform a surface normal using the inverse-transpose of the upper 3x3.
    pub fn transform_normal_with_inv(inv_self: Self, n: Vec3) -> Vec3 {
        let it = inv_self.transpose();
        it.transform_vector(n).normalize()
    }
}

impl Mul for Mat4 {
    type Output = Self;
    fn mul(self, rhs: Self) -> Self {
        let mut cols = [[0.0; 4]; 4];
        for c in 0..4 {
            for r in 0..4 {
                cols[c][r] = self.cols[0][r] * rhs.cols[c][0]
                    + self.cols[1][r] * rhs.cols[c][1]
                    + self.cols[2][r] * rhs.cols[c][2]
                    + self.cols[3][r] * rhs.cols[c][3];
            }
        }
        Self { cols }
    }
}

/// Branchless Duff et al. (2017) Orthonormal Basis.
#[derive(Clone, Copy, Debug)]
pub struct Onb {
    pub t: Vec3,
    pub b: Vec3,
    pub n: Vec3,
}

impl Onb {
    #[inline(always)]
    pub fn from_normal(n: Vec3) -> Self {
        let sign = if n.z >= 0.0 { 1.0 } else { -1.0 };
        let a = -1.0 / (sign + n.z);
        let b = n.x * n.y * a;
        let t = Vec3::new(1.0 + sign * n.x * n.x * a, sign * b, -sign * n.x);
        let bi = Vec3::new(b, sign + n.y * n.y * a, -n.y);
        Self { t, b: bi, n }
    }
    #[inline(always)]
    pub fn to_world(self, v: Vec3) -> Vec3 {
        self.t * v.x + self.b * v.y + self.n * v.z
    }
    #[inline(always)]
    pub fn to_local(self, v: Vec3) -> Vec3 {
        Vec3::new(v.dot(self.t), v.dot(self.b), v.dot(self.n))
    }
}

#[derive(Clone, Copy, Debug)]
#[repr(C)]
pub struct Aabb {
    pub min: Vec3,
    pub max: Vec3,
}

impl Default for Aabb {
    fn default() -> Self { Self::EMPTY }
}

impl Aabb {
    pub const EMPTY: Self = Self {
        min: Vec3::splat(f32::INFINITY),
        max: Vec3::splat(f32::NEG_INFINITY),
    };

    #[inline(always)]
    pub fn new(min: Vec3, max: Vec3) -> Self { Self { min, max } }

    #[inline(always)]
    pub fn is_valid(self) -> bool {
        self.min.x <= self.max.x && self.min.y <= self.max.y && self.min.z <= self.max.z
    }

    #[inline(always)]
    pub fn grow_point(&mut self, p: Vec3) {
        self.min = self.min.min(p);
        self.max = self.max.max(p);
    }

    #[inline(always)]
    pub fn grow_aabb(&mut self, o: Self) {
        if o.is_valid() {
            self.min = self.min.min(o.min);
            self.max = self.max.max(o.max);
        }
    }

    #[inline(always)]
    pub fn union(self, o: Self) -> Self {
        Self { min: self.min.min(o.min), max: self.max.max(o.max) }
    }

    #[inline(always)]
    pub fn center(self) -> Vec3 { (self.min + self.max) * 0.5 }

    #[inline(always)]
    pub fn extent(self) -> Vec3 { (self.max - self.min).max(Vec3::ZERO) }

    #[inline(always)]
    pub fn half_area(self) -> f32 {
        if !self.is_valid() { return 0.0; }
        let e = self.max - self.min;
        e.x * e.y + e.y * e.z + e.z * e.x
    }

    #[inline(always)]
    pub fn surface_area(self) -> f32 { 2.0 * self.half_area() }

    pub fn transform(self, m: Mat4) -> Self {
        if !self.is_valid() { return Self::EMPTY; }
        let mut out = Self::EMPTY;
        for ix in 0..2 {
            for iy in 0..2 {
                for iz in 0..2 {
                    let p = Vec3::new(
                        if ix == 0 { self.min.x } else { self.max.x },
                        if iy == 0 { self.min.y } else { self.max.y },
                        if iz == 0 { self.min.z } else { self.max.z },
                    );
                    out.grow_point(m.transform_point(p));
                }
            }
        }
        out
    }
}

#[derive(Clone, Copy, Debug)]
pub struct Ray {
    pub origin: Vec3,
    pub dir: Vec3,
    pub t_min: f32,
    pub t_max: f32,
}

impl Ray {
    #[inline(always)]
    pub fn new(origin: Vec3, dir: Vec3, t_min: f32, t_max: f32) -> Self {
        Self { origin, dir, t_min, t_max }
    }
    #[inline(always)]
    pub fn at(self, t: f32) -> Vec3 { self.origin + self.dir * t }
}

/// IEEE-754 binary32 (`f32`) -> binary16 (`f16`) round-to-nearest, ties-to-even
/// (for OpenEXR / compact LUTs, zero external deps).
#[inline(always)]
pub fn f32_to_f16(v: f32) -> u16 {
    let bits = v.to_bits();
    let sign = ((bits >> 16) & 0x8000) as u16;
    let exp = ((bits >> 23) & 0xFF) as i32;
    let mant = bits & 0x007F_FFFF;
    if exp == 255 {
        return if mant == 0 {
            sign | 0x7C00
        } else {
            sign | 0x7E00 | ((mant >> 13) as u16)
        };
    }
    let new_exp = exp - 127 + 15;
    if new_exp >= 31 {
        return sign | 0x7C00;
    }
    if new_exp <= 0 {
        if new_exp < -10 {
            return sign;
        }
        let sig = mant | 0x0080_0000;
        let shift = (14 - new_exp) as u32;
        let half = 1u32 << (shift - 1);
        let mask = (1u32 << shift) - 1;
        let rem = sig & mask;
        let mut h_mant = sig >> shift;
        if rem > half || (rem == half && (h_mant & 1) != 0) {
            h_mant += 1;
        }
        // Carry to 0x0400 produces exact min-normal 2^-14 (exp=1, mant=0).
        return sign | (h_mant as u16);
    }
    let rem = mant & 0x1FFF;
    let mut h_mant = mant >> 13;
    if rem > 0x1000 || (rem == 0x1000 && (h_mant & 1) != 0) {
        h_mant += 1;
    }
    // Use addition (not bitwise OR) so mantissa carry (`h_mant == 0x0400`) increments `new_exp`
    // cleanly and `new_exp == 30` carrying to `31` produces ±Inf (`0x7C00`).
    sign | (((new_exp as u16) << 10) + (h_mant as u16))
}

/// IEEE-754 `f16` -> `f32`.
#[inline(always)]
pub fn f16_to_f32(h: u16) -> f32 {
    let sign = ((h as u32) & 0x8000) << 16;
    let exp = ((h >> 10) & 0x1F) as u32;
    let mant = (h & 0x03FF) as u32;
    let bits = if exp == 0 {
        if mant == 0 {
            sign
        } else {
            let mut m = mant;
            let mut e = 127 - 14;
            while (m & 0x0400) == 0 {
                m <<= 1;
                e -= 1;
            }
            m &= 0x03FF;
            sign | (e << 23) | (m << 13)
        }
    } else if exp == 31 {
        sign | 0x7F80_0000 | (mant << 13)
    } else {
        sign | ((exp + 127 - 15) << 23) | (mant << 13)
    };
    f32::from_bits(bits)
}

/// IEC 61966-2-1 sRGB -> Linear.
#[inline(always)]
pub fn srgb_to_linear(c: f32) -> f32 {
    if c <= 0.04045 { c / 12.92 } else { ((c + 0.055) / 1.055).powf(2.4) }
}

/// IEC 61966-2-1 Linear -> sRGB.
#[inline(always)]
pub fn linear_to_srgb(c: f32) -> f32 {
    let c = c.clamp(0.0, 1.0);
    if c <= 0.003_130_8 { c * 12.92 } else { 1.055 * c.powf(1.0 / 2.4) - 0.055 }
}

/// Tanner Helland correlated color temperature (Kelvin -> linear Rec.709 RGB).
pub fn kelvin_to_rgb(temp_k: f32) -> Vec3 {
    let t = (temp_k.clamp(1000.0, 40000.0)) * 0.01;
    let r = if t <= 66.0 { 1.0 } else { (329.69873 * (t - 60.0).powf(-0.13320476) / 255.0).clamp(0.0, 1.0) };
    let g = if t <= 66.0 {
        ((99.4708 * t.ln() - 161.11957) / 255.0).clamp(0.0, 1.0)
    } else {
        (288.12216 * (t - 60.0).powf(-0.07551485) / 255.0).clamp(0.0, 1.0)
    };
    let b = if t >= 66.0 {
        1.0
    } else if t <= 19.0 {
        0.0
    } else {
        ((138.51773 * (t - 10.0).ln() - 305.0448) / 255.0).clamp(0.0, 1.0)
    };
    Vec3::new(srgb_to_linear(r), srgb_to_linear(g), srgb_to_linear(b))
}

/// 64-bit FNV-1a deterministic hash (for `--strict` pixel hash & caching).
pub fn fnv1a_64(bytes: &[u8]) -> u64 {
    let mut h: u64 = 0xcbf2_9ce4_8422_2325;
    for &b in bytes {
        h ^= b as u64;
        h = h.wrapping_mul(0x0100_0000_01b3);
    }
    h
}

/// Cryptomatte v1.2.0 `MurmurHash3_x86_32` (seed = 0) -> float32 ID with exponent clamped to `[1..254]`.
pub fn cryptomatte_hash_f32(name: &str) -> (u32, f32) {
    let data = name.as_bytes();
    let len = data.len();
    let nblocks = len / 4;
    let mut h1: u32 = 0;
    const C1: u32 = 0xcc9e_2d51;
    const C2: u32 = 0x1b87_3593;
    for i in 0..nblocks {
        let mut k1 = u32::from_le_bytes([data[i * 4], data[i * 4 + 1], data[i * 4 + 2], data[i * 4 + 3]]);
        k1 = k1.wrapping_mul(C1).rotate_left(15).wrapping_mul(C2);
        h1 ^= k1;
        h1 = h1.rotate_left(13).wrapping_mul(5).wrapping_add(0xe654_6b64);
    }
    let tail = &data[nblocks * 4..];
    let mut k1: u32 = 0;
    if tail.len() >= 3 { k1 ^= (tail[2] as u32) << 16; }
    if tail.len() >= 2 { k1 ^= (tail[1] as u32) << 8; }
    if !tail.is_empty() {
        k1 ^= tail[0] as u32;
        k1 = k1.wrapping_mul(C1).rotate_left(15).wrapping_mul(C2);
        h1 ^= k1;
    }
    h1 ^= len as u32;
    h1 ^= h1 >> 16;
    h1 = h1.wrapping_mul(0x85eb_ca6b);
    h1 ^= h1 >> 13;
    h1 = h1.wrapping_mul(0xc2b2_ae35);
    h1 ^= h1 >> 16;

    // Cryptomatte float encoding: avoid denormals (exp=0) and Inf/NaN (exp=255)
    let exp = (h1 >> 23) & 0xFF;
    let f_bits = if exp == 0 {
        h1 | (1 << 23)
    } else if exp == 255 {
        (h1 & !(0xFF << 23)) | (254 << 23)
    } else {
        h1
    };
    (h1, f32::from_bits(f_bits))
}

#[cfg(test)]
mod f16_tests {
    use super::{f16_to_f32, f32_to_f16};

    #[test]
    fn f32_to_f16_roundtrips_every_finite_binary16_code() {
        for code in 0u16..=u16::MAX {
            let exp = (code >> 10) & 0x1F;
            let mant = code & 0x03FF;
            if exp == 31 && mant != 0 {
                // NaN -> must stay NaN.
                let out = f32_to_f16(f16_to_f32(code));
                assert_eq!((out >> 10) & 0x1F, 31, "NaN lost exp for {code:#06x}");
                assert_ne!(out & 0x03FF, 0, "NaN turned into Inf for {code:#06x}");
                continue;
            }
            let f = f16_to_f32(code);
            let rt = f32_to_f16(f);
            assert_eq!(rt, code, "f16 roundtrip mismatch for {code:#06x} (f={f}) -> {rt:#06x}");
        }
    }

    #[test]
    fn f32_to_f16_carries_across_every_exponent_boundary_and_subnormal_edge() {
        // Exact sweep on both sides of every normal power of two (2^-14 ..= 2^15), both signs.
        for exp in -14i32..=15 {
            let exact = 2.0f32.powi(exp);
            for sign in [1.0f32, -1.0f32] {
                let s_exact = sign * exact;
                // Slightly below power of two (within < 0.25 ULP of the preceding binade) -> must carry up.
                let just_below = s_exact * (1.0 - 1.0 / 8192.0);
                let got_below = f16_to_f32(f32_to_f16(just_below));
                assert_eq!(
                    got_below, s_exact,
                    "carry-up failed for {just_below} (expected {s_exact}, got {got_below})"
                );
                // Slightly above power of two -> must round down to exact power of two.
                let just_above = s_exact * (1.0 + 1.0 / 8192.0);
                let got_above = f16_to_f32(f32_to_f16(just_above));
                assert_eq!(
                    got_above, s_exact,
                    "round-down failed for {just_above} (expected {s_exact}, got {got_above})"
                );
            }
        }
        // Specific regression reported: 7.99902344 -> 0x4800 (8.0), NOT 0x4400 (4.0).
        assert_eq!(f32_to_f16(8.0 * (1.0 - 1.0 / 8192.0)), 0x4800);
        // Subnormal -> min normal carry: 2^-14 - 2^-25 is exact tie between 0x03FF (odd) and 0x0400 (even).
        let min_norm = 2.0f32.powi(-14);
        let sub_tie = min_norm - 2.0f32.powi(-25);
        assert_eq!(f32_to_f16(sub_tie), 0x0400);
        assert_eq!(f32_to_f16(-sub_tie), 0x8400);
        // Halfway between 0 and min subnormal 2^-24 ties to even (0x0000); strictly above rounds to 0x0001.
        let half_min_sub = 2.0f32.powi(-25);
        assert_eq!(f32_to_f16(half_min_sub), 0x0000);
        assert_eq!(f32_to_f16(half_min_sub * 1.001), 0x0001);
        assert_eq!(f32_to_f16(-half_min_sub * 1.001), 0x8001);
        // Max finite f16 = 65504 (0x7BFF); 65519 stays finite, 65520 ties to even (+Inf 0x7C00).
        assert_eq!(f32_to_f16(65519.0), 0x7BFF);
        assert_eq!(f32_to_f16(65520.0), 0x7C00);
        assert_eq!(f32_to_f16(-65520.0), 0xFC00);
    }
}
