//! Zero-dependency Image Codecs:
//! - Fast pure-Rust PNG encoder (Paeth filter + fixed-Huffman/RLE deflate + CRC32 + Adler-32)
//! - Complete pure-Rust PNG decoder (stored / fixed & dynamic Huffman inflate, all 5 PNG filters,
//!   RGB/RGBA/Grayscale/GrayAlpha/Palette — decodes Forma & Hullyeah `.glb` embedded textures!)
//! - Pure-Rust OpenEXR 2.0 single-part scanline writer (`f16` RGBA/albedo/normal + `f32` Z + Cryptomatte)
//! - Contact-sheet image composer (`turn6`, `4view`, `light_matrix`).

use crate::postfx::{resolve_linear_to_rgba8, RenderBuffers};
use jolteon_ir::{cryptomatte_hash_f32, f32_to_f16, Scene, ToneMapper, Vec3};

// ─────────────────────────────────────────────────────────────────────────────
// CRC-32 & Adler-32
// ─────────────────────────────────────────────────────────────────────────────

const CRC32_TABLE: [u32; 256] = {
    let mut t = [0u32; 256];
    let mut i = 0usize;
    while i < 256 {
        let mut c = i as u32;
        let mut k = 0;
        while k < 8 {
            let mask = (c & 1).wrapping_neg();
            c = (c >> 1) ^ (0xEDB8_8320 & mask);
            k += 1;
        }
        t[i] = c;
        i += 1;
    }
    t
};

#[cfg(not(any(target_arch = "wasm32", all(target_arch = "aarch64", target_feature = "crc"))))]
const CRC32_TABLES: [[u32; 256]; 8] = {
    let mut tables = [CRC32_TABLE; 8];
    let mut t = 1usize;
    while t < 8 {
        let mut i = 0usize;
        while i < 256 {
            let prev = tables[t - 1][i];
            tables[t][i] = (prev >> 8) ^ tables[0][(prev & 0xFF) as usize];
            i += 1;
        }
        t += 1;
    }
    tables
};

fn crc32_update(mut crc: u32, data: &[u8]) -> u32 {
    // The IEEE polynomial is required for PNG. CRC32C has a different polynomial.
    #[cfg(all(target_arch = "aarch64", target_feature = "crc"))]
    let data = {
        let mut words = data.chunks_exact(8);
        for bytes in &mut words {
            let word = u64::from_le_bytes(bytes.try_into().unwrap());
            // SAFETY: cfg above requires the target CPU to support crc.
            crc = unsafe { std::arch::aarch64::__crc32d(crc, word) };
        }
        words.remainder()
    };
    #[cfg(not(any(target_arch = "wasm32", all(target_arch = "aarch64", target_feature = "crc"))))]
    let data = {
        let mut chunks = data.chunks_exact(8);
        for ch in &mut chunks {
            let lo = u32::from_le_bytes([ch[0], ch[1], ch[2], ch[3]]) ^ crc;
            let hi = u32::from_le_bytes([ch[4], ch[5], ch[6], ch[7]]);
            crc = CRC32_TABLES[7][(lo & 0xFF) as usize]
                ^ CRC32_TABLES[6][((lo >> 8) & 0xFF) as usize]
                ^ CRC32_TABLES[5][((lo >> 16) & 0xFF) as usize]
                ^ CRC32_TABLES[4][(lo >> 24) as usize]
                ^ CRC32_TABLES[3][(hi & 0xFF) as usize]
                ^ CRC32_TABLES[2][((hi >> 8) & 0xFF) as usize]
                ^ CRC32_TABLES[1][((hi >> 16) & 0xFF) as usize]
                ^ CRC32_TABLES[0][(hi >> 24) as usize];
        }
        chunks.remainder()
    };
    for &b in data {
        crc = (crc >> 8) ^ CRC32_TABLE[((crc ^ b as u32) & 0xFF) as usize];
    }
    crc
}

fn crc32(data: &[u8]) -> u32 {
    !crc32_update(0xFFFF_FFFF, data)
}

fn adler32_update(mut s1: u32, mut s2: u32, data: &[u8]) -> (u32, u32) {
    const MOD: u32 = 65521;
    for chunk in data.chunks(5552) {
        let mut it = chunk.chunks_exact(8);
        for c in &mut it {
            s1 += c[0] as u32; s2 += s1;
            s1 += c[1] as u32; s2 += s1;
            s1 += c[2] as u32; s2 += s1;
            s1 += c[3] as u32; s2 += s1;
            s1 += c[4] as u32; s2 += s1;
            s1 += c[5] as u32; s2 += s1;
            s1 += c[6] as u32; s2 += s1;
            s1 += c[7] as u32; s2 += s1;
        }
        for &b in it.remainder() {
            s1 += b as u32;
            s2 += s1;
        }
        s1 %= MOD;
        s2 %= MOD;
    }
    (s1, s2)
}

#[cfg(not(target_arch = "wasm32"))]
#[inline]
fn adler32_combine_zero_init(s1_a: u32, s2_a: u32, r1_b: u32, r2_b: u32, len_b: usize) -> (u32, u32) {
    const MOD: u64 = 65521;
    let rem = (len_b as u64) % MOD;
    let s1 = (s1_a as u64 + r1_b as u64) % MOD;
    let s2 = (s2_a as u64 + rem * (s1_a as u64) + r2_b as u64) % MOD;
    (s1 as u32, s2 as u32)
}

fn adler32(data: &[u8]) -> u32 {
    let (s1, s2) = adler32_update(1, 0, data);
    (s2 << 16) | s1
}

#[inline(always)]
fn paeth(a: u8, b: u8, c: u8) -> u8 {
    let (a, b, c) = (a as i32, b as i32, c as i32);
    let p = a + b - c;
    let pa = (p - a).abs();
    let pb = (p - b).abs();
    let pc = (p - c).abs();
    if pa <= pb && pa <= pc { a as u8 } else if pb <= pc { b as u8 } else { c as u8 }
}

// ─────────────────────────────────────────────────────────────────────────────
// Fast Zero-Dep PNG Encoder (Paeth filter + Fixed-Huffman Zero-Run Deflate)
// ─────────────────────────────────────────────────────────────────────────────

const FIXED_LIT_TABLE: [(u16, u8); 256] = {
    let mut t = [(0u16, 0u8); 256];
    let mut sym = 0u32;
    while sym < 256 {
        let (code, len) = if sym <= 143 {
            (0x30 + sym, 8u32)
        } else {
            (0x190 + (sym - 144), 9u32)
        };
        let rev = (code.reverse_bits() >> (32 - len)) as u16;
        t[sym as usize] = (rev, len as u8);
        sym += 1;
    }
    t
};

struct BitWriter {
    out: Vec<u8>,
    buf: u64,
    bits: u32,
}

impl BitWriter {
    fn new(cap: usize) -> Self { Self { out: Vec::with_capacity(cap), buf: 0, bits: 0 } }
    #[inline(always)]
    fn write_bits(&mut self, val: u32, n: u32) {
        self.buf |= (val as u64) << self.bits;
        self.bits += n;
        if self.bits >= 32 {
            self.out.extend_from_slice(&(self.buf as u32).to_le_bytes());
            self.buf >>= 32;
            self.bits -= 32;
        }
    }
    #[inline(always)]
    fn write_huff(&mut self, code_msb: u32, len: u32) {
        let rev = code_msb.reverse_bits() >> (32 - len);
        self.write_bits(rev, len);
    }
    fn flush_bytes(&mut self) {
        while self.bits >= 8 {
            self.out.push(self.buf as u8);
            self.buf >>= 8;
            self.bits -= 8;
        }
    }
    fn finish(mut self) -> Vec<u8> {
        self.flush_bytes();
        if self.bits > 0 { self.out.push(self.buf as u8); }
        self.out
    }
}

#[inline(always)]
fn emit_fixed_lit(bw: &mut BitWriter, sym: u32) {
    let (code, len) = FIXED_LIT_TABLE[sym as usize];
    bw.write_bits(code as u32, len as u32);
}

#[inline(always)]
fn emit_fixed_len_dist1(bw: &mut BitWriter, run: usize) {
    // Encode run (3..=258) at distance=1 (dist code 0 => 5 bits of 0)
    const LEN_BASE: [usize; 29] = [
        3, 4, 5, 6, 7, 8, 9, 10, 11, 13, 15, 17, 19, 23, 27, 31,
        35, 43, 51, 59, 67, 83, 99, 115, 131, 163, 195, 227, 258,
    ];
    const LEN_EXTRA: [u32; 29] = [
        0, 0, 0, 0, 0, 0, 0, 0, 1, 1, 1, 1, 2, 2, 2, 2,
        3, 3, 3, 3, 4, 4, 4, 4, 5, 5, 5, 5, 0,
    ];
    let mut idx = 28usize;
    for k in 0..28 {
        if run < LEN_BASE[k + 1] { idx = k; break; }
    }
    let sym = 257 + idx as u32;
    if sym <= 279 {
        bw.write_huff(sym - 256, 7);
    } else {
        bw.write_huff(0xC0 + (sym - 280), 8);
    }
    let ex = LEN_EXTRA[idx];
    if ex > 0 {
        bw.write_bits((run - LEN_BASE[idx]) as u32, ex);
    }
    // Distance = 1 => fixed 5-bit distance code 0
    bw.write_bits(0, 5);
}

#[inline]
fn compress_fixed_rle_slice(bw: &mut BitWriter, data: &[u8]) {
    let len = data.len();
    let mut i = 0usize;
    while i < len {
        let b = data[i];
        emit_fixed_lit(bw, b as u32);
        i += 1;
        // Fast check for >=3 repeated bytes (especially long Paeth zero-runs!) before looping.
        if i + 2 < len && data[i] == b && data[i + 1] == b && data[i + 2] == b {
            let max_run = (len - i).min(258);
            let mut run = 3usize;
            while run < max_run && data[i + run] == b {
                run += 1;
            }
            emit_fixed_len_dist1(bw, run);
            i += run;
        }
    }
}

/// Fast zero-dep fixed-Huffman + RLE zlib compressor (beats stored blocks by 3–10× at ~200+ MB/s).
fn zlib_compress_fast(data: &[u8]) -> Vec<u8> {
    let mut bw = BitWriter::new(data.len() / 2 + 64);
    // Zlib header: CMF=0x78, FLG=0x01
    bw.out.push(0x78);
    bw.out.push(0x01);

    // Single final fixed-Huffman deflate block (BFINAL=1, BTYPE=01)
    bw.write_bits(0b011, 3);
    compress_fixed_rle_slice(&mut bw, data);
    // End-of-block symbol 256 (7 bits of 0)
    bw.write_huff(0, 7);
    let mut out = bw.finish();
    out.extend_from_slice(&adler32(data).to_be_bytes());
    out
}

fn write_png_chunk_io<W: std::io::Write>(w: &mut W, tag: &[u8; 4], payload: &[u8]) -> std::io::Result<()> {
    w.write_all(&(payload.len() as u32).to_be_bytes())?;
    w.write_all(tag)?;
    w.write_all(payload)?;
    let c = !crc32_update(crc32_update(0xFFFF_FFFF, tag), payload);
    w.write_all(&c.to_be_bytes())?;
    Ok(())
}

/// Constant-memory (`~100 KB`) streaming RGBA8 PNG encoder:
/// encodes one scanline at a time with Paeth filtering, fixed-Huffman + RLE deflate,
/// running Adler-32, and chunked 64 KB `IDAT` frames so 4K/8K exports never allocate a full-frame buffer.
pub struct StreamPngEncoder<W: std::io::Write> {
    writer: W,
    stride: usize,
    height: usize,
    rows_written: usize,
    prev_row: Vec<u8>,
    filtered_row: Vec<u8>,
    bw: BitWriter,
    adler_s1: u32,
    adler_s2: u32,
}

impl<W: std::io::Write> StreamPngEncoder<W> {
    const IDAT_FLUSH_BYTES: usize = 65_536;

    pub fn new(mut writer: W, width: u32, height: u32) -> std::io::Result<Self> {
        writer.write_all(&[137, 80, 78, 71, 13, 10, 26, 10])?;
        let mut ihdr = [0u8; 13];
        ihdr[0..4].copy_from_slice(&width.to_be_bytes());
        ihdr[4..8].copy_from_slice(&height.to_be_bytes());
        ihdr[8] = 8; // bit depth
        ihdr[9] = 6; // RGBA
        write_png_chunk_io(&mut writer, b"IHDR", &ihdr)?;

        let mut bw = BitWriter::new(Self::IDAT_FLUSH_BYTES + 4096);
        // Zlib header: CMF=0x78, FLG=0x01
        bw.out.push(0x78);
        bw.out.push(0x01);
        // Single final fixed-Huffman deflate block (BFINAL=1, BTYPE=01)
        bw.write_bits(0b011, 3);

        let stride = width as usize * 4;
        Ok(Self {
            writer,
            stride,
            height: height as usize,
            rows_written: 0,
            prev_row: vec![0u8; stride],
            filtered_row: vec![0u8; stride + 1],
            bw,
            adler_s1: 1,
            adler_s2: 0,
        })
    }

    /// Encode a single RGBA8 scanline (`rgba_row.len() == width * 4`).
    pub fn write_row(&mut self, rgba_row: &[u8]) -> std::io::Result<()> {
        debug_assert_eq!(rgba_row.len(), self.stride);
        self.filtered_row[0] = 4; // Paeth filter
        for x in 0..self.stride {
            let a = if x >= 4 { rgba_row[x - 4] } else { 0 };
            let b = self.prev_row[x];
            let c = if x >= 4 { self.prev_row[x - 4] } else { 0 };
            self.filtered_row[1 + x] = rgba_row[x].wrapping_sub(paeth(a, b, c));
        }
        self.prev_row.copy_from_slice(rgba_row);

        let (s1, s2) = adler32_update(self.adler_s1, self.adler_s2, &self.filtered_row);
        self.adler_s1 = s1;
        self.adler_s2 = s2;

        compress_fixed_rle_slice(&mut self.bw, &self.filtered_row);
        self.rows_written += 1;

        if self.bw.out.len() >= Self::IDAT_FLUSH_BYTES {
            write_png_chunk_io(&mut self.writer, b"IDAT", &self.bw.out)?;
            self.bw.out.clear();
        }
        Ok(())
    }

    /// Finish the deflate stream, write final `IDAT` + `IEND` chunks, and flush the writer.
    pub fn finish(mut self) -> std::io::Result<W> {
        debug_assert_eq!(self.rows_written, self.height);
        // End-of-block symbol 256 (7 bits of 0)
        self.bw.write_huff(0, 7);
        self.bw.flush_bytes();
        if self.bw.bits > 0 {
            self.bw.out.push(self.bw.buf as u8);
            self.bw.buf = 0;
            self.bw.bits = 0;
        }
        let adler = (self.adler_s2 << 16) | self.adler_s1;
        self.bw.out.extend_from_slice(&adler.to_be_bytes());
        if !self.bw.out.is_empty() {
            write_png_chunk_io(&mut self.writer, b"IDAT", &self.bw.out)?;
            self.bw.out.clear();
        }
        write_png_chunk_io(&mut self.writer, b"IEND", &[])?;
        self.writer.flush()?;
        Ok(self.writer)
    }
}

fn write_png_chunk(out: &mut Vec<u8>, tag: &[u8; 4], payload: &[u8]) {
    out.extend_from_slice(&(payload.len() as u32).to_be_bytes());
    let start = out.len();
    out.extend_from_slice(tag);
    out.extend_from_slice(payload);
    let c = crc32(&out[start..]);
    out.extend_from_slice(&c.to_be_bytes());
}

/// Paeth reads the previous *source* row only. One row of overlap therefore suffices
/// for an independent band, even for big-endian 16-bit samples.
fn filter_band<const BPP: usize>(
    rows: std::ops::Range<usize>,
    stride: usize,
    read: &impl Fn(usize, &mut [u8]),
) -> Vec<u8> {
    let mut prev = vec![0u8; stride];
    let mut row = vec![0u8; stride];
    if rows.start > 0 { read(rows.start - 1, &mut prev); }
    let mut filtered = vec![0u8; rows.len() * (stride + 1)];
    for (y, line) in rows.zip(filtered.chunks_exact_mut(stride + 1)) {
        read(y, &mut row);
        line[0] = 4;
        let dst = &mut line[1..];
        for x in 0..stride.min(BPP) {
            dst[x] = row[x].wrapping_sub(prev[x]);
        }
        for x in BPP..stride {
            let p = paeth(row[x - BPP], prev[x], prev[x - BPP]);
            dst[x] = row[x].wrapping_sub(p);
        }
        std::mem::swap(&mut row, &mut prev);
    }
    filtered
}

#[cfg(not(target_arch = "wasm32"))]
fn deflate_bands<const BPP: usize>(
    height: usize,
    stride: usize,
    read: &(impl Fn(usize, &mut [u8]) + Sync),
) -> Vec<u8> {
    // Use up to 32 bands and respect the renderer's JOLTEON_THREADS cap.
    // Never split an RLE run. Each scanline starts with a Paeth tag (4), so only
    // the preceding row's last filtered byte matters, even for a run over 258 bytes.
    let step = (256 * 1024 / (stride + 1)).max(height.div_ceil(32)).max(1);
    let serial = || zlib_compress_fast(&filter_band::<BPP>(0..height, stride, read));
    if height <= step || stride == 0 {
        return serial();
    }
    let mut ranges = Vec::new();
    let mut start = 0;
    let x = stride - 1;
    let mut prev = vec![0; stride];
    let mut row = vec![0; stride];
    for end in step..height {
        if end - start < step { continue; }
        read(end - 1, &mut row);
        if end > 1 { read(end - 2, &mut prev); }
        let pred = if x < BPP { prev[x] } else { paeth(row[x - BPP], prev[x], prev[x - BPP]) };
        if row[x].wrapping_sub(pred) != 4 {
            ranges.push(start..end);
            start = end;
        }
    }
    if ranges.is_empty() { return serial(); }
    ranges.push(start..height);

    let parts: Vec<_> = ranges.iter().map(|_| std::sync::OnceLock::new()).collect();
    crate::sampler::parallel_for_chunks(parts.len(), |k| {
        parts[k].get_or_init(|| {
            let filtered = filter_band::<BPP>(ranges[k].clone(), stride, read);
            let mut part = BitWriter::new(filtered.len() / 2 + 64);
            compress_fixed_rle_slice(&mut part, &filtered);
            (part, adler32_update(0, 0, &filtered), filtered.len())
        });
    });
    // Join unpadded bitstreams into a single final fixed-Huffman block. BitWriter
    // spills complete LE words and keeps <32 pending bits in buf.
    let cap = parts.iter().map(|v| v.get().unwrap().0.out.len() + 4).sum::<usize>();
    let mut bw = BitWriter::new(cap + 8);
    bw.out.extend_from_slice(&[0x78, 0x01]);
    bw.write_bits(0b011, 3);
    let (mut s1, mut s2) = (1u32, 0u32);
    for slot in parts {
        let (part, (a, b), len) = slot.into_inner().unwrap();
        for word in part.out.chunks_exact(4) {
            bw.write_bits(u32::from_le_bytes(word.try_into().unwrap()), 32);
        }
        bw.write_bits(part.buf as u32, part.bits);
        (s1, s2) = adler32_combine_zero_init(s1, s2, a, b, len);
    }
    bw.write_huff(0, 7);
    let mut out = bw.finish();
    out.extend_from_slice(&((s2 << 16) | s1).to_be_bytes());
    out
}

fn encode_rows<const BPP: usize>(
    width: u32, height: u32, depth: u8, color: u8, read: impl Fn(usize, &mut [u8]) + Sync,
) -> Vec<u8> {
    let stride = width as usize * BPP;
    let h = height as usize;
    #[cfg(target_arch = "wasm32")]
    let compressed = zlib_compress_fast(&filter_band::<BPP>(0..h, stride, &read));
    #[cfg(not(target_arch = "wasm32"))]
    let compressed = deflate_bands::<BPP>(h, stride, &read);
    let mut png = Vec::with_capacity(compressed.len() + 64);
    png.extend_from_slice(&[137, 80, 78, 71, 13, 10, 26, 10]);
    let mut ihdr = [0u8; 13];
    ihdr[..4].copy_from_slice(&width.to_be_bytes());
    ihdr[4..8].copy_from_slice(&height.to_be_bytes());
    ihdr[8] = depth;
    ihdr[9] = color;
    write_png_chunk(&mut png, b"IHDR", &ihdr);
    write_png_chunk(&mut png, b"IDAT", &compressed);
    write_png_chunk(&mut png, b"IEND", &[]);
    png
}

/// Encode RGBA8 image to PNG bytes (zero dependencies, Paeth filtered + fast fixed-Huffman deflate).
pub fn encode_png_rgba(width: u32, height: u32, rgba: &[u8]) -> Vec<u8> {
    encode_rows::<4>(width, height, 8, 6, |y, dst| {
        let offset = y * dst.len();
        dst.copy_from_slice(&rgba[offset..offset + dst.len()]);
    })
}

/// Encode 8-bit grayscale image (e.g. subject foreground mask) to PNG bytes.
pub fn encode_png_gray8(width: u32, height: u32, gray: &[u8]) -> Vec<u8> {
    encode_rows::<1>(width, height, 8, 0, |y, dst| {
        let offset = y * dst.len();
        dst.copy_from_slice(&gray[offset..offset + dst.len()]);
    })
}

/// Encode 16-bit big-endian grayscale image (`gray16.len() == width * height`) to RFC 2083 PNG bytes.
/// Uses standard PNG color type 0 (Grayscale), bit depth 16, and 2-byte Paeth filtering (e.g., metric
/// camera ray depth in centimetres: `0` for sky, `1..=65535` for `round(metres * 100)`).
pub fn encode_png_gray16(width: u32, height: u32, gray16: &[u16]) -> Vec<u8> {
    encode_rows::<2>(width, height, 16, 0, |y, dst| {
        let n = dst.len() / 2;
        for (pair, sample) in dst.chunks_exact_mut(2).zip(&gray16[y * n..(y + 1) * n]) {
            pair.copy_from_slice(&sample.to_be_bytes());
        }
    })
}

/// Encode 16-bit big-endian RGB image (`rgb16.len() == width * height * 3`) to RFC 2083 PNG bytes.
/// Uses standard PNG color type 2 (Truecolor RGB), bit depth 16, and 6-byte Paeth filtering so
/// downstream crates (e.g. `image` in `bluedraft-engine`) decode linear HDR basis passes directly.
pub fn encode_png_rgb16(width: u32, height: u32, rgb16: &[u16]) -> Vec<u8> {
    encode_rows::<6>(width, height, 16, 2, |y, dst| {
        let n = dst.len() / 2;
        for (pair, sample) in dst.chunks_exact_mut(2).zip(&rgb16[y * n..(y + 1) * n]) {
            pair.copy_from_slice(&sample.to_be_bytes());
        }
    })
}

/// Encode scene-referred linear RGB radiance (`RenderBuffers::beauty`) into a scaled 16-bit RGB PNG.
/// Consumers reconstruct linear radiance via `rgb_linear = (u16 as f32 / 65535.0) * linear_scale`.
pub fn encode_linear_beauty_png16(buf: &RenderBuffers, linear_scale: f32) -> Vec<u8> {
    let inv_scale = if linear_scale > 1e-8 { 1.0 / linear_scale } else { 1.0 };
    let mut rgb16 = Vec::with_capacity(buf.beauty.len() * 3);
    for c in &buf.beauty {
        let r = if c.x.is_finite() { (c.x.max(0.0) * inv_scale).clamp(0.0, 1.0) } else { 0.0 };
        let g = if c.y.is_finite() { (c.y.max(0.0) * inv_scale).clamp(0.0, 1.0) } else { 0.0 };
        let b = if c.z.is_finite() { (c.z.max(0.0) * inv_scale).clamp(0.0, 1.0) } else { 0.0 };
        rgb16.push((r * 65535.0 + 0.5) as u16);
        rgb16.push((g * 65535.0 + 0.5) as u16);
        rgb16.push((b * 65535.0 + 0.5) as u16);
    }
    encode_png_rgb16(buf.width, buf.height, &rgb16)
}

/// Decode a 16-bit Grayscale PNG (`bit_depth == 16`, `color_type == 0`) to `(width, height, gray16)`.
pub fn decode_png_gray16(bytes: &[u8]) -> Result<(u32, u32, Vec<u16>), String> {
    if bytes.len() < 8 || &bytes[0..8] != &[137, 80, 78, 71, 13, 10, 26, 10] {
        return Err("png16: invalid signature".into());
    }
    let mut pos = 8usize;
    let mut width = 0u32;
    let mut height = 0u32;
    let mut bit_depth = 0u8;
    let mut color_type = 0u8;
    let mut idat = Vec::new();
    while pos + 12 <= bytes.len() {
        let len = u32::from_be_bytes([bytes[pos], bytes[pos + 1], bytes[pos + 2], bytes[pos + 3]]) as usize;
        let tag = &bytes[pos + 4..pos + 8];
        if pos + 12 + len > bytes.len() { break; }
        let payload = &bytes[pos + 8..pos + 8 + len];
        match tag {
            b"IHDR" if len >= 13 => {
                width = u32::from_be_bytes([payload[0], payload[1], payload[2], payload[3]]);
                height = u32::from_be_bytes([payload[4], payload[5], payload[6], payload[7]]);
                bit_depth = payload[8];
                color_type = payload[9];
            }
            b"IDAT" => idat.extend_from_slice(payload),
            b"IEND" => break,
            _ => {}
        }
        pos += 12 + len;
    }
    if width == 0 || height == 0 { return Err("png16: missing IHDR".into()); }
    if bit_depth != 16 || color_type != 0 {
        return Err(format!("png16: expected 16-bit Grayscale (depth=16, type=0), got depth={bit_depth} type={color_type}"));
    }
    let w = width as usize;
    let h = height as usize;
    let bpp = 2usize;
    let stride = w * bpp;
    let expected = h.saturating_mul(stride + 1);
    let raw = zlib_decompress_with_capacity(&idat, expected)?;
    if raw.len() < expected { return Err("png16: truncated scanlines".into()); }

    let mut prev_row = vec![0u8; stride];
    let mut curr_row = vec![0u8; stride];
    let mut gray16 = Vec::with_capacity(w * h);
    for y in 0..h {
        let ftype = raw[y * (stride + 1)];
        let src = &raw[y * (stride + 1) + 1..y * (stride + 1) + 1 + stride];
        for x in 0..stride {
            let a = if x >= bpp { curr_row[x - bpp] } else { 0 };
            let b = prev_row[x];
            let c = if x >= bpp { prev_row[x - bpp] } else { 0 };
            curr_row[x] = match ftype {
                0 => src[x],
                1 => src[x].wrapping_add(a),
                2 => src[x].wrapping_add(b),
                3 => src[x].wrapping_add(((a as u16 + b as u16) >> 1) as u8),
                4 => src[x].wrapping_add(paeth(a, b, c)),
                _ => src[x],
            };
        }
        for px in curr_row.chunks_exact(2) {
            gray16.push(u16::from_be_bytes([px[0], px[1]]));
        }
        std::mem::swap(&mut prev_row, &mut curr_row);
    }
    Ok((width, height, gray16))
}

/// Decode a 16-bit Truecolor RGB PNG (`bit_depth == 16`, `color_type == 2`) to `(width, height, rgb16)`.
pub fn decode_png_rgb16(bytes: &[u8]) -> Result<(u32, u32, Vec<u16>), String> {
    if bytes.len() < 8 || &bytes[0..8] != &[137, 80, 78, 71, 13, 10, 26, 10] {
        return Err("png16: invalid signature".into());
    }
    let mut pos = 8usize;
    let mut width = 0u32;
    let mut height = 0u32;
    let mut bit_depth = 0u8;
    let mut color_type = 0u8;
    let mut idat = Vec::new();
    while pos + 12 <= bytes.len() {
        let len = u32::from_be_bytes([bytes[pos], bytes[pos + 1], bytes[pos + 2], bytes[pos + 3]]) as usize;
        let tag = &bytes[pos + 4..pos + 8];
        if pos + 12 + len > bytes.len() { break; }
        let payload = &bytes[pos + 8..pos + 8 + len];
        match tag {
            b"IHDR" if len >= 13 => {
                width = u32::from_be_bytes([payload[0], payload[1], payload[2], payload[3]]);
                height = u32::from_be_bytes([payload[4], payload[5], payload[6], payload[7]]);
                bit_depth = payload[8];
                color_type = payload[9];
            }
            b"IDAT" => idat.extend_from_slice(payload),
            b"IEND" => break,
            _ => {}
        }
        pos += 12 + len;
    }
    if width == 0 || height == 0 { return Err("png16: missing IHDR".into()); }
    if bit_depth != 16 || color_type != 2 {
        return Err(format!("png16: expected 16-bit RGB (depth=16, type=2), got depth={bit_depth} type={color_type}"));
    }
    let w = width as usize;
    let h = height as usize;
    let bpp = 6usize;
    let stride = w * bpp;
    let expected = h.saturating_mul(stride + 1);
    let raw = zlib_decompress_with_capacity(&idat, expected)?;
    if raw.len() < expected { return Err("png16: truncated scanlines".into()); }

    let mut prev_row = vec![0u8; stride];
    let mut curr_row = vec![0u8; stride];
    let mut rgb16 = Vec::with_capacity(w * h * 3);
    for y in 0..h {
        let ftype = raw[y * (stride + 1)];
        let src = &raw[y * (stride + 1) + 1..y * (stride + 1) + 1 + stride];
        for x in 0..stride {
            let a = if x >= bpp { curr_row[x - bpp] } else { 0 };
            let b = prev_row[x];
            let c = if x >= bpp { prev_row[x - bpp] } else { 0 };
            curr_row[x] = match ftype {
                0 => src[x],
                1 => src[x].wrapping_add(a),
                2 => src[x].wrapping_add(b),
                3 => src[x].wrapping_add(((a as u16 + b as u16) >> 1) as u8),
                4 => src[x].wrapping_add(paeth(a, b, c)),
                _ => src[x],
            };
        }
        for pair in curr_row.chunks_exact(2) {
            rgb16.push(u16::from_be_bytes([pair[0], pair[1]]));
        }
        core::mem::swap(&mut prev_row, &mut curr_row);
    }
    Ok((width, height, rgb16))
}

// ─────────────────────────────────────────────────────────────────────────────
// Pure-Rust PNG Decoder + RFC 1951 Inflate (for Forma/Hullyeah .glb textures!)
// ─────────────────────────────────────────────────────────────────────────────

struct BitReader<'a> {
    data: &'a [u8],
    pos: usize,
    buf: u64,
    bits: u32,
}

impl<'a> BitReader<'a> {
    fn new(data: &'a [u8]) -> Self { Self { data, pos: 0, buf: 0, bits: 0 } }
    #[inline(always)]
    fn fill(&mut self) {
        while self.bits <= 56 && self.pos < self.data.len() {
            self.buf |= (self.data[self.pos] as u64) << self.bits;
            self.pos += 1;
            self.bits += 8;
        }
    }
    #[inline(always)]
    fn read_bits(&mut self, n: u32) -> Result<u32, String> {
        if n == 0 { return Ok(0); }
        self.fill();
        if self.bits < n { return Err("inflate: unexpected EOF".into()); }
        let v = (self.buf & ((1u64 << n) - 1)) as u32;
        self.buf >>= n;
        self.bits -= n;
        Ok(v)
    }
    fn align_byte(&mut self) {
        let drop = self.bits & 7;
        self.buf >>= drop;
        self.bits -= drop;
    }
    fn read_u16_le(&mut self) -> Result<u16, String> {
        let lo = self.read_bits(8)? as u16;
        let hi = self.read_bits(8)? as u16;
        Ok(lo | (hi << 8))
    }
}

const HUFF_FAST_BITS: usize = 9;
const HUFF_FAST_MASK: u64 = (1u64 << HUFF_FAST_BITS) - 1;

struct HuffTable {
    fast: [u32; 1 << HUFF_FAST_BITS],
    counts: [u16; 16],
    symbols: Vec<u16>,
}

impl HuffTable {
    fn from_lengths(lengths: &[u8]) -> Result<Self, String> {
        let mut counts = [0u16; 16];
        for &l in lengths {
            if l > 15 { return Err("inflate: invalid code length".into()); }
            if l > 0 { counts[l as usize] += 1; }
        }
        let mut offsets = [0u16; 16];
        let mut total = 0u16;
        for b in 1..16 {
            offsets[b] = total;
            total += counts[b];
        }
        let mut symbols = vec![0u16; total as usize];
        for (sym, &l) in lengths.iter().enumerate() {
            if l > 0 {
                let off = offsets[l as usize] as usize;
                symbols[off] = sym as u16;
                offsets[l as usize] += 1;
            }
        }
        // Build 9-bit fast LSB-first lookup table for codes of length 1..=9 (~98% of all DEFLATE symbols)
        let mut fast = [0u32; 1 << HUFF_FAST_BITS];
        let mut code = 0u32;
        let mut idx = 0usize;
        for len in 1..=HUFF_FAST_BITS {
            let cnt = counts[len] as usize;
            let step = 1usize << len;
            for _ in 0..cnt {
                let sym = symbols[idx] as u32;
                idx += 1;
                // Bit-reverse `code` of width `len` for LSB-first DEFLATE bit stream
                let mut rev = 0usize;
                for b in 0..len {
                    if ((code >> (len - 1 - b)) & 1) != 0 {
                        rev |= 1 << b;
                    }
                }
                let entry = ((len as u32) << 16) | sym;
                let mut p = rev;
                while p < (1 << HUFF_FAST_BITS) {
                    fast[p] = entry;
                    p += step;
                }
                code += 1;
            }
            code <<= 1;
        }
        Ok(Self { fast, counts, symbols })
    }

    #[inline(always)]
    fn decode(&self, br: &mut BitReader) -> Result<u16, String> {
        if br.bits < 15 {
            br.fill();
        }
        let entry = self.fast[(br.buf & HUFF_FAST_MASK) as usize];
        if entry != 0 {
            let len = entry >> 16;
            if br.bits >= len {
                br.buf >>= len;
                br.bits -= len;
                return Ok((entry & 0xFFFF) as u16);
            }
        }
        let mut code = 0i32;
        let mut first = 0i32;
        let mut index = 0i32;
        for len in 1..16 {
            code |= br.read_bits(1)? as i32;
            let count = self.counts[len] as i32;
            if code - count < first {
                return Ok(self.symbols[(index + (code - first)) as usize]);
            }
            index += count;
            first = (first + count) << 1;
            code <<= 1;
        }
        Err("inflate: invalid huffman code".into())
    }
}

/// Pure-Rust RFC 1950/1951 zlib inflate (also reused by gzip `.blend` reader!).
pub fn zlib_decompress(data: &[u8]) -> Result<Vec<u8>, String> {
    zlib_decompress_with_capacity(data, data.len().saturating_mul(4).max(1024))
}

/// Pure-Rust zlib inflate with exact pre-allocated output capacity (avoids 2× Vec doubling on large PNGs).
pub fn zlib_decompress_with_capacity(data: &[u8], cap: usize) -> Result<Vec<u8>, String> {
    if data.len() < 6 { return Err("zlib: truncated stream".into()); }
    inflate_raw_with_capacity(&data[2..data.len() - 4], cap)
}

/// Pure-Rust RFC 1951 raw deflate inflate.
pub fn inflate_raw(data: &[u8]) -> Result<Vec<u8>, String> {
    inflate_raw_with_capacity(data, data.len().saturating_mul(4).max(1024))
}

fn inflate_raw_with_capacity(data: &[u8], cap: usize) -> Result<Vec<u8>, String> {
    const LEN_BASE: [usize; 29] = [
        3, 4, 5, 6, 7, 8, 9, 10, 11, 13, 15, 17, 19, 23, 27, 31,
        35, 43, 51, 59, 67, 83, 99, 115, 131, 163, 195, 227, 258,
    ];
    const LEN_EX: [u32; 29] = [
        0, 0, 0, 0, 0, 0, 0, 0, 1, 1, 1, 1, 2, 2, 2, 2,
        3, 3, 3, 3, 4, 4, 4, 4, 5, 5, 5, 5, 0,
    ];
    const DIST_BASE: [usize; 30] = [
        1, 2, 3, 4, 5, 7, 9, 13, 17, 25, 33, 49, 65, 97, 129, 193,
        257, 385, 513, 769, 1025, 1537, 2049, 3073, 4097, 6145, 8193, 12289, 16385, 24577,
    ];
    const DIST_EX: [u32; 30] = [
        0, 0, 0, 0, 1, 1, 2, 2, 3, 3, 4, 4, 5, 5, 6, 6,
        7, 7, 8, 8, 9, 9, 10, 10, 11, 11, 12, 12, 13, 13,
    ];
    const CL_ORDER: [usize; 19] = [16, 17, 18, 0, 8, 7, 9, 6, 10, 5, 11, 4, 12, 3, 13, 2, 14, 1, 15];

    let mut br = BitReader::new(data);
    let mut out = Vec::with_capacity(cap);

    loop {
        let bfinal = br.read_bits(1)?;
        let btype = br.read_bits(2)?;
        if btype == 0 {
            br.align_byte();
            let len = br.read_u16_le()? as usize;
            let _nlen = br.read_u16_le()?;
            for _ in 0..len {
                out.push(br.read_bits(8)? as u8);
            }
        } else if btype == 1 || btype == 2 {
            let (lit_tbl, dist_tbl) = if btype == 1 {
                let mut ll = [0u8; 288];
                for i in 0..=143 { ll[i] = 8; }
                for i in 144..=255 { ll[i] = 9; }
                for i in 256..=279 { ll[i] = 7; }
                for i in 280..=287 { ll[i] = 8; }
                let dl = [5u8; 32];
                (HuffTable::from_lengths(&ll)?, HuffTable::from_lengths(&dl)?)
            } else {
                let hlit = br.read_bits(5)? as usize + 257;
                let hdist = br.read_bits(5)? as usize + 1;
                let hclen = br.read_bits(4)? as usize + 4;
                let mut cl = [0u8; 19];
                for i in 0..hclen {
                    cl[CL_ORDER[i]] = br.read_bits(3)? as u8;
                }
                let cl_tbl = HuffTable::from_lengths(&cl)?;
                let mut lens = vec![0u8; hlit + hdist];
                let mut i = 0usize;
                while i < lens.len() {
                    let sym = cl_tbl.decode(&mut br)? as usize;
                    if sym < 16 {
                        lens[i] = sym as u8;
                        i += 1;
                    } else if sym == 16 {
                        let rep = br.read_bits(2)? as usize + 3;
                        let prev = if i > 0 { lens[i - 1] } else { 0 };
                        for _ in 0..rep { if i < lens.len() { lens[i] = prev; i += 1; } }
                    } else if sym == 17 {
                        let rep = br.read_bits(3)? as usize + 3;
                        i = (i + rep).min(lens.len());
                    } else {
                        let rep = br.read_bits(7)? as usize + 11;
                        i = (i + rep).min(lens.len());
                    }
                }
                (HuffTable::from_lengths(&lens[..hlit])?, HuffTable::from_lengths(&lens[hlit..])?)
            };

            loop {
                let sym = lit_tbl.decode(&mut br)? as usize;
                if sym < 256 {
                    out.push(sym as u8);
                } else if sym == 256 {
                    break;
                } else {
                    let l_idx = sym - 257;
                    if l_idx >= 29 { return Err("inflate: bad length sym".into()); }
                    let length = LEN_BASE[l_idx] + br.read_bits(LEN_EX[l_idx])? as usize;
                    let d_idx = dist_tbl.decode(&mut br)? as usize;
                    if d_idx >= 30 { return Err("inflate: bad dist sym".into()); }
                    let dist = DIST_BASE[d_idx] + br.read_bits(DIST_EX[d_idx])? as usize;
                    if dist == 0 || dist > out.len() { return Err("inflate: bad backreference".into()); }
                    for _ in 0..length {
                        let b = out[out.len() - dist];
                        out.push(b);
                    }
                }
            }
        } else {
            return Err("inflate: invalid block type 3".into());
        }
        if bfinal != 0 { break; }
    }
    Ok(out)
}

/// Decode a PNG image (RGB, RGBA, Grayscale, GrayAlpha, Indexed) to `(width, height, rgba8)`.
pub fn decode_png_rgba(bytes: &[u8]) -> Result<(u32, u32, Vec<u8>), String> {
    if bytes.len() < 8 || &bytes[0..8] != &[137, 80, 78, 71, 13, 10, 26, 10] {
        return Err("png: invalid signature".into());
    }
    let mut pos = 8usize;
    let mut width = 0u32;
    let mut height = 0u32;
    let mut bit_depth = 8u8;
    let mut color_type = 6u8;
    let mut idat = Vec::new();
    let mut palette: Vec<[u8; 3]> = Vec::new();

    while pos + 12 <= bytes.len() {
        let len = u32::from_be_bytes([bytes[pos], bytes[pos + 1], bytes[pos + 2], bytes[pos + 3]]) as usize;
        let tag = &bytes[pos + 4..pos + 8];
        if pos + 12 + len > bytes.len() { break; }
        let payload = &bytes[pos + 8..pos + 8 + len];
        match tag {
            b"IHDR" if len >= 13 => {
                width = u32::from_be_bytes([payload[0], payload[1], payload[2], payload[3]]);
                height = u32::from_be_bytes([payload[4], payload[5], payload[6], payload[7]]);
                bit_depth = payload[8];
                color_type = payload[9];
            }
            b"PLTE" => {
                for ch in payload.chunks_exact(3) {
                    palette.push([ch[0], ch[1], ch[2]]);
                }
            }
            b"IDAT" => idat.extend_from_slice(payload),
            b"IEND" => break,
            _ => {}
        }
        pos += 12 + len;
    }

    if width == 0 || height == 0 { return Err("png: missing IHDR".into()); }
    if bit_depth != 8 { return Err(format!("png: unsupported bit depth {bit_depth}")); }
    let bpp: usize = match color_type {
        0 => 1, // Grayscale
        2 => 3, // RGB
        3 => 1, // Indexed
        4 => 2, // GrayAlpha
        6 => 4, // RGBA
        _ => return Err(format!("png: unsupported color type {color_type}")),
    };

    let w = width as usize;
    let h = height as usize;
    let stride = w * bpp;
    let expected = h.saturating_mul(stride + 1);
    let raw = zlib_decompress_with_capacity(&idat, expected)?;
    drop(idat);
    if raw.len() < expected { return Err("png: truncated scanlines".into()); }

    // Unfilter scanlines streaming row-by-row directly into final RGBA8 (avoids a full H*stride `recon` copy!).
    let mut prev_row = vec![0u8; stride];
    let mut curr_row = vec![0u8; stride];
    let mut rgba = Vec::with_capacity(w * h * 4);
    for y in 0..h {
        let ftype = raw[y * (stride + 1)];
        let src = &raw[y * (stride + 1) + 1..y * (stride + 1) + 1 + stride];
        for x in 0..stride {
            let a = if x >= bpp { curr_row[x - bpp] } else { 0 };
            let b = prev_row[x];
            let c = if x >= bpp { prev_row[x - bpp] } else { 0 };
            curr_row[x] = match ftype {
                0 => src[x],
                1 => src[x].wrapping_add(a),
                2 => src[x].wrapping_add(b),
                3 => src[x].wrapping_add(((a as u16 + b as u16) >> 1) as u8),
                4 => src[x].wrapping_add(paeth(a, b, c)),
                _ => src[x],
            };
        }
        match color_type {
            0 => {
                for &g in &curr_row[..w] { rgba.extend_from_slice(&[g, g, g, 255]); }
            }
            2 => {
                for px in curr_row.chunks_exact(3) { rgba.extend_from_slice(&[px[0], px[1], px[2], 255]); }
            }
            3 => {
                for &idx in &curr_row[..w] {
                    let c = palette.get(idx as usize).copied().unwrap_or([255, 0, 255]);
                    rgba.extend_from_slice(&[c[0], c[1], c[2], 255]);
                }
            }
            4 => {
                for px in curr_row.chunks_exact(2) { rgba.extend_from_slice(&[px[0], px[0], px[0], px[1]]); }
            }
            6 => {
                rgba.extend_from_slice(&curr_row);
            }
            _ => unreachable!(),
        }
        core::mem::swap(&mut prev_row, &mut curr_row);
    }
    drop(raw);
    Ok((width, height, rgba))
}

// ─────────────────────────────────────────────────────────────────────────────
// Zero-Dep OpenEXR 2.0 Scanline Writer (Multi-AOV + Cryptomatte v1.2.0)
// ─────────────────────────────────────────────────────────────────────────────

/// Write a valid single-part uncompressed OpenEXR 2.0 file with linear `RGBA`, `albedo`, `normal` (`f16`),
/// `Z` (`f32`), `CryptoObject00` & `CryptoMaterial00` (`f32` MurmurHash3_x86_32 ID + coverage), and optional
/// additive `LightGroup_<name>.{R,G,B}` (`f16`) relighting AOV channels (parallel scanline encoding).
pub fn encode_openexr(buf: &RenderBuffers, scene: &Scene) -> Vec<u8> {
    encode_openexr_impl(buf, scene, false)
}

/// Write a compact single-part uncompressed OpenEXR 2.0 file containing ONLY linear `RGBA` (`f16`)
/// and additive `LightGroup_<name>.{R,G,B}` (`f16`) channels — ~2.5–4× smaller & faster for
/// zero-retrace `jolteon relight` workflows when Cryptomatte/Z/albedo/normal are not needed.
pub fn encode_openexr_relight(buf: &RenderBuffers, scene: &Scene) -> Vec<u8> {
    encode_openexr_impl(buf, scene, true)
}

fn encode_openexr_impl(buf: &RenderBuffers, scene: &Scene, compact_relight: bool) -> Vec<u8> {
    let w = buf.width as usize;
    let h = buf.height as usize;

    #[derive(Clone, Copy)]
    enum ChSrc {
        Alpha,
        Beauty(usize),
        CryptoObj(usize),
        CryptoMat(usize),
        Depth,
        Albedo(usize),
        Normal(usize),
        LightGroup(usize, usize), // (group_idx, rgb_comp)
    }

    let mut channels: Vec<(String, u32, ChSrc)> = vec![
        ("A".into(), 1, ChSrc::Alpha),
        ("B".into(), 1, ChSrc::Beauty(2)),
        ("G".into(), 1, ChSrc::Beauty(1)),
        ("R".into(), 1, ChSrc::Beauty(0)),
    ];
    if !compact_relight {
        channels.extend([
            ("CryptoObject00.A".into(), 2, ChSrc::CryptoObj(3)),
            ("CryptoObject00.B".into(), 2, ChSrc::CryptoObj(2)),
            ("CryptoObject00.G".into(), 2, ChSrc::CryptoObj(1)),
            ("CryptoObject00.R".into(), 2, ChSrc::CryptoObj(0)),
            ("CryptoMaterial00.A".into(), 2, ChSrc::CryptoMat(3)),
            ("CryptoMaterial00.B".into(), 2, ChSrc::CryptoMat(2)),
            ("CryptoMaterial00.G".into(), 2, ChSrc::CryptoMat(1)),
            ("CryptoMaterial00.R".into(), 2, ChSrc::CryptoMat(0)),
            ("Z".into(), 2, ChSrc::Depth),
            ("albedo.B".into(), 1, ChSrc::Albedo(2)),
            ("albedo.G".into(), 1, ChSrc::Albedo(1)),
            ("albedo.R".into(), 1, ChSrc::Albedo(0)),
            ("normal.X".into(), 1, ChSrc::Normal(0)),
            ("normal.Y".into(), 1, ChSrc::Normal(1)),
            ("normal.Z".into(), 1, ChSrc::Normal(2)),
        ]);
    }
    for (gi, gname) in buf.light_group_names.iter().enumerate() {
        if gi < buf.light_groups.len() && buf.light_groups[gi].len() == w * h {
            channels.push((format!("LightGroup_{gname}.B"), 1, ChSrc::LightGroup(gi, 2)));
            channels.push((format!("LightGroup_{gname}.G"), 1, ChSrc::LightGroup(gi, 1)));
            channels.push((format!("LightGroup_{gname}.R"), 1, ChSrc::LightGroup(gi, 0)));
        }
    }
    // Channels MUST be sorted lexicographically by name per OpenEXR 2.0 spec!
    channels.sort_by(|a, b| a.0.cmp(&b.0));

    let bytes_per_pixel: usize = channels.iter().map(|(_, t, _)| if *t == 1 { 2 } else { 4 }).sum();
    let scan_bytes = (w * bytes_per_pixel) as u32;
    let line_stride = 8 + (scan_bytes as usize);
    let mut out = Vec::with_capacity(h * line_stride + h * 8 + 4096);
    // Magic + Version 2 (single-part scanline)
    out.extend_from_slice(&[0x76, 0x2f, 0x31, 0x01]);
    out.extend_from_slice(&2u32.to_le_bytes());

    let write_attr = |out: &mut Vec<u8>, name: &str, ty: &str, val: &[u8]| {
        out.extend_from_slice(name.as_bytes()); out.push(0);
        out.extend_from_slice(ty.as_bytes()); out.push(0);
        out.extend_from_slice(&(val.len() as u32).to_le_bytes());
        out.extend_from_slice(val);
    };

    // channels attribute
    let mut ch_val = Vec::new();
    for (cname, ptype, _) in &channels {
        ch_val.extend_from_slice(cname.as_bytes());
        ch_val.push(0);
        ch_val.extend_from_slice(&ptype.to_le_bytes());
        ch_val.extend_from_slice(&[0u8, 0, 0, 0]); // pLinear + reserved
        ch_val.extend_from_slice(&1i32.to_le_bytes()); // xSampling
        ch_val.extend_from_slice(&1i32.to_le_bytes()); // ySampling
    }
    ch_val.push(0);
    write_attr(&mut out, "channels", "chlist", &ch_val);

    // compression = 0 (NO_COMPRESSION)
    write_attr(&mut out, "compression", "compression", &[0u8]);

    // dataWindow & displayWindow (box2i)
    let mut box2i = Vec::with_capacity(16);
    box2i.extend_from_slice(&0i32.to_le_bytes());
    box2i.extend_from_slice(&0i32.to_le_bytes());
    box2i.extend_from_slice(&(w as i32 - 1).to_le_bytes());
    box2i.extend_from_slice(&(h as i32 - 1).to_le_bytes());
    write_attr(&mut out, "dataWindow", "box2i", &box2i);
    write_attr(&mut out, "displayWindow", "box2i", &box2i);
    write_attr(&mut out, "lineOrder", "lineOrder", &[0u8]); // INCREASING_Y
    write_attr(&mut out, "pixelAspectRatio", "float", &1.0f32.to_le_bytes());
    let mut swc = [0u8; 8];
    swc[0..4].copy_from_slice(&0.0f32.to_le_bytes());
    swc[4..8].copy_from_slice(&0.0f32.to_le_bytes());
    write_attr(&mut out, "screenWindowCenter", "v2f", &swc);
    write_attr(&mut out, "screenWindowWidth", "float", &1.0f32.to_le_bytes());

    let mut id_to_hash: Vec<f32> = Vec::new();
    let mut mid_to_hash: Vec<f32> = Vec::new();
    if !compact_relight {
        // Cryptomatte v1.2.0 manifest metadata: CryptoObject
        let mut manifest = String::from("{");
        id_to_hash.resize(scene.objects.len() + 2, 0.0f32);
        for (i, obj) in scene.objects.iter().enumerate() {
            let (h32, hf) = cryptomatte_hash_f32(&obj.name);
            if (obj.id as usize) < id_to_hash.len() {
                id_to_hash[obj.id as usize] = hf;
            }
            if i > 0 { manifest.push(','); }
            manifest.push_str(&format!("\"{}\":\"{:08x}\"", obj.name, h32));
        }
        manifest.push('}');
        write_attr(&mut out, "cryptomatte/f834d0a/conversion", "string", b"uint32_to_float32");
        write_attr(&mut out, "cryptomatte/f834d0a/hash", "string", b"MurmurHash3_32");
        write_attr(&mut out, "cryptomatte/f834d0a/name", "string", b"CryptoObject");
        write_attr(&mut out, "cryptomatte/f834d0a/manifest", "string", manifest.as_bytes());

        // Cryptomatte v1.2.0 manifest metadata: CryptoMaterial
        let (mat_key_h, _) = cryptomatte_hash_f32("CryptoMaterial");
        let mat_key_hex = format!("{mat_key_h:08x}");
        let mat_key_prefix = &mat_key_hex[..7];
        let mut mat_manifest = String::from("{");
        mid_to_hash.resize(scene.materials.len() + 2, 0.0f32);
        for (i, mat) in scene.materials.iter().enumerate() {
            let mname = if mat.name.is_empty() { format!("material_{i}") } else { mat.name.clone() };
            let (h32, hf) = cryptomatte_hash_f32(&mname);
            mid_to_hash[i + 1] = hf;
            if i > 0 { mat_manifest.push(','); }
            mat_manifest.push_str(&format!("\"{mname}\":\"{h32:08x}\""));
        }
        mat_manifest.push('}');
        write_attr(&mut out, &format!("cryptomatte/{mat_key_prefix}/conversion"), "string", b"uint32_to_float32");
        write_attr(&mut out, &format!("cryptomatte/{mat_key_prefix}/hash"), "string", b"MurmurHash3_32");
        write_attr(&mut out, &format!("cryptomatte/{mat_key_prefix}/name"), "string", b"CryptoMaterial");
        write_attr(&mut out, &format!("cryptomatte/{mat_key_prefix}/manifest"), "string", mat_manifest.as_bytes());
    }

    // End of header
    out.push(0);

    // Pre-populate exact line offset table and allocate full scanline block once for parallel encoding
    let offset_table_pos = out.len();
    let data_start = offset_table_pos + h * 8;
    out.resize(data_start + h * line_stride, 0);
    for y in 0..h {
        let line_offset = (data_start + y * line_stride) as u64;
        out[offset_table_pos + y * 8..offset_table_pos + (y + 1) * 8].copy_from_slice(&line_offset.to_le_bytes());
    }

    let has_mat_id = buf.mat_id.len() == w * h;
    let ch_srcs: Vec<ChSrc> = channels.iter().map(|(_, _, s)| *s).collect();
    let encode_row = |y: usize, dst: &mut [u8]| {
        dst[0..4].copy_from_slice(&(y as i32).to_le_bytes());
        dst[4..8].copy_from_slice(&scan_bytes.to_le_bytes());
        let mut p = 8usize;
        let row = y * w;
        for &src in &ch_srcs {
            match src {
                ChSrc::Alpha => {
                    for x in 0..w {
                        let b = f32_to_f16(buf.alpha[row + x]).to_le_bytes();
                        dst[p] = b[0]; dst[p + 1] = b[1]; p += 2;
                    }
                }
                ChSrc::Beauty(c) => {
                    for x in 0..w {
                        let v = buf.beauty[row + x];
                        let val = if c == 0 { v.x } else if c == 1 { v.y } else { v.z };
                        let b = f32_to_f16(val).to_le_bytes();
                        dst[p] = b[0]; dst[p + 1] = b[1]; p += 2;
                    }
                }
                ChSrc::CryptoObj(c) => match c {
                    0 => for x in 0..w {
                        let oid = buf.obj_id[row + x] as usize;
                        let hid = id_to_hash.get(oid).copied().unwrap_or(0.0);
                        dst[p..p + 4].copy_from_slice(&hid.to_le_bytes()); p += 4;
                    },
                    1 => for x in 0..w {
                        let cov = if buf.obj_id[row + x] != 0 { 1.0f32 } else { 0.0f32 };
                        dst[p..p + 4].copy_from_slice(&cov.to_le_bytes()); p += 4;
                    },
                    _ => { dst[p..p + w * 4].fill(0); p += w * 4; }
                },
                ChSrc::CryptoMat(c) => match c {
                    0 => for x in 0..w {
                        let mid = if has_mat_id { buf.mat_id[row + x] as usize } else { 0 };
                        let hid = mid_to_hash.get(mid).copied().unwrap_or(0.0);
                        dst[p..p + 4].copy_from_slice(&hid.to_le_bytes()); p += 4;
                    },
                    1 => for x in 0..w {
                        let cov = if has_mat_id && buf.mat_id[row + x] != 0 { 1.0f32 } else { 0.0f32 };
                        dst[p..p + 4].copy_from_slice(&cov.to_le_bytes()); p += 4;
                    },
                    _ => { dst[p..p + w * 4].fill(0); p += w * 4; }
                },
                ChSrc::Depth => {
                    for x in 0..w {
                        let z = if buf.depth[row + x].is_finite() { buf.depth[row + x] } else { 0.0 };
                        dst[p..p + 4].copy_from_slice(&z.to_le_bytes()); p += 4;
                    }
                }
                ChSrc::Albedo(c) => {
                    for x in 0..w {
                        let v = buf.albedo[row + x];
                        let val = if c == 0 { v.x } else if c == 1 { v.y } else { v.z };
                        let b = f32_to_f16(val).to_le_bytes();
                        dst[p] = b[0]; dst[p + 1] = b[1]; p += 2;
                    }
                }
                ChSrc::Normal(c) => {
                    for x in 0..w {
                        let v = buf.normal[row + x];
                        let val = if c == 0 { v.x } else if c == 1 { v.y } else { v.z };
                        let b = f32_to_f16(val).to_le_bytes();
                        dst[p] = b[0]; dst[p + 1] = b[1]; p += 2;
                    }
                }
                ChSrc::LightGroup(gi, c) => {
                    let gbuf = &buf.light_groups[gi];
                    for x in 0..w {
                        let v = gbuf[row + x];
                        let val = if c == 0 { v.x } else if c == 1 { v.y } else { v.z };
                        let b = f32_to_f16(val).to_le_bytes();
                        dst[p] = b[0]; dst[p + 1] = b[1]; p += 2;
                    }
                }
            }
        }
    };

    #[cfg(not(target_arch = "wasm32"))]
    {
        let n_threads = std::thread::available_parallelism()
            .map(|t| t.get())
            .unwrap_or(4)
            .clamp(1, 16);
        let rows_per = (h + n_threads - 1) / n_threads;
        if h >= 32 && n_threads > 1 && line_stride > 0 {
            let scan_data = &mut out[data_start..];
            std::thread::scope(|scope| {
                for (ci, chunk) in scan_data.chunks_mut(rows_per * line_stride).enumerate() {
                    let y0 = ci * rows_per;
                    let encode_ref = &encode_row;
                    scope.spawn(move || {
                        for (dy, row_dst) in chunk.chunks_exact_mut(line_stride).enumerate() {
                            encode_ref(y0 + dy, row_dst);
                        }
                    });
                }
            });
        } else {
            for y in 0..h {
                encode_row(y, &mut out[data_start + y * line_stride..data_start + (y + 1) * line_stride]);
            }
        }
    }
    #[cfg(target_arch = "wasm32")]
    {
        for y in 0..h {
            encode_row(y, &mut out[data_start + y * line_stride..data_start + (y + 1) * line_stride]);
        }
    }
    out
}

/// Convert IEEE-754 binary16 half-float bits to `f32`.
#[inline]
pub fn f16_to_f32(h: u16) -> f32 {
    let sign = ((h >> 15) as u32) << 31;
    let exp = ((h >> 10) & 0x1F) as u32;
    let mant = (h & 0x3FF) as u32;
    if exp == 0 {
        if mant == 0 {
            return f32::from_bits(sign);
        }
        let mut m = mant;
        let mut e = 127i32 - 14;
        while (m & 0x400) == 0 {
            m <<= 1;
            e -= 1;
        }
        m &= 0x3FF;
        f32::from_bits(sign | ((e as u32) << 23) | (m << 13))
    } else if exp == 31 {
        f32::from_bits(sign | (0xFF << 23) | (mant << 13))
    } else {
        f32::from_bits(sign | ((exp + 112) << 23) | (mant << 13))
    }
}

/// Decoded OpenEXR 2.0 multi-layer beauty + additive Light Group AOVs for zero-retrace relighting.
#[derive(Clone, Debug)]
pub struct ExrLightGroups {
    pub width: u32,
    pub height: u32,
    pub beauty: Vec<Vec3>,
    pub alpha: Vec<f32>,
    pub group_names: Vec<String>,
    pub groups: Vec<Vec<Vec3>>,
}

/// Per-group linear gain and RGB tint adjustment for `relight_openexr`.
#[derive(Clone, Debug)]
pub struct RelightRule {
    pub group: String,
    pub gain: f32,
    pub tint: Vec3,
}

/// Decode a single-part uncompressed OpenEXR 2.0 file written by `encode_openexr`,
/// extracting linear `RGBA` plus every `LightGroup_<name>.{R,G,B}` channel layer.
pub fn decode_openexr_light_groups(bytes: &[u8]) -> Result<ExrLightGroups, String> {
    if bytes.len() < 16 || &bytes[0..4] != &[0x76, 0x2f, 0x31, 0x01] {
        return Err("not a valid OpenEXR file (bad magic)".into());
    }
    let mut pos = 8usize;
    let mut channels: Vec<(String, u32)> = Vec::new();
    let mut data_window: Option<(i32, i32, i32, i32)> = None;
    let mut compression: u8 = 0;

    let read_cstr = |b: &[u8], p: &mut usize| -> Result<String, String> {
        let start = *p;
        while *p < b.len() && b[*p] != 0 {
            *p += 1;
        }
        if *p >= b.len() {
            return Err("truncated OpenEXR header string".into());
        }
        let s = String::from_utf8_lossy(&b[start..*p]).into_owned();
        *p += 1;
        Ok(s)
    };

    while pos < bytes.len() {
        if bytes[pos] == 0 {
            pos += 1;
            break;
        }
        let attr_name = read_cstr(bytes, &mut pos)?;
        let _attr_type = read_cstr(bytes, &mut pos)?;
        if pos + 4 > bytes.len() {
            return Err("truncated OpenEXR attribute length".into());
        }
        let attr_len = u32::from_le_bytes(bytes[pos..pos + 4].try_into().unwrap()) as usize;
        pos += 4;
        if pos + attr_len > bytes.len() {
            return Err(format!("truncated OpenEXR attribute '{attr_name}'"));
        }
        let val = &bytes[pos..pos + attr_len];
        pos += attr_len;

        match attr_name.as_str() {
            "channels" => {
                let mut cp = 0usize;
                while cp < val.len() && val[cp] != 0 {
                    let cname = read_cstr(val, &mut cp)?;
                    if cp + 16 > val.len() {
                        return Err("truncated OpenEXR chlist entry".into());
                    }
                    let ptype = u32::from_le_bytes(val[cp..cp + 4].try_into().unwrap());
                    cp += 16;
                    channels.push((cname, ptype));
                }
            }
            "dataWindow" if val.len() >= 16 => {
                let x0 = i32::from_le_bytes(val[0..4].try_into().unwrap());
                let y0 = i32::from_le_bytes(val[4..8].try_into().unwrap());
                let x1 = i32::from_le_bytes(val[8..12].try_into().unwrap());
                let y1 = i32::from_le_bytes(val[12..16].try_into().unwrap());
                data_window = Some((x0, y0, x1, y1));
            }
            "compression" if !val.is_empty() => {
                compression = val[0];
            }
            _ => {}
        }
    }

    if compression != 0 {
        return Err(format!("relight EXR decoder currently supports uncompressed OpenEXR (got compression={compression})"));
    }
    let (x0, y0, x1, y1) = data_window.ok_or("OpenEXR missing dataWindow")?;
    if x1 < x0 || y1 < y0 {
        return Err("invalid OpenEXR dataWindow".into());
    }
    let w = (x1 - x0 + 1) as usize;
    let h = (y1 - y0 + 1) as usize;
    let n = w * h;

    let mut group_names: Vec<String> = Vec::new();
    for (cname, _) in &channels {
        if let Some(rest) = cname.strip_prefix("LightGroup_") {
            if let Some((gname, _)) = rest.rsplit_once('.') {
                if !group_names.iter().any(|g| g == gname) {
                    group_names.push(gname.to_string());
                }
            }
        }
    }

    #[derive(Clone, Copy)]
    enum Dst {
        Ignore,
        Beauty(usize),
        Alpha,
        Group(usize, usize),
    }

    let mut ch_dsts: Vec<(u32, Dst)> = Vec::with_capacity(channels.len());
    for (cname, ptype) in &channels {
        let dst = match cname.as_str() {
            "R" => Dst::Beauty(0),
            "G" => Dst::Beauty(1),
            "B" => Dst::Beauty(2),
            "A" => Dst::Alpha,
            other => {
                if let Some(rest) = other.strip_prefix("LightGroup_") {
                    if let Some((gname, comp)) = rest.rsplit_once('.') {
                        let gi = group_names.iter().position(|g| g == gname);
                        let ci = match comp { "R" => Some(0), "G" => Some(1), "B" => Some(2), _ => None };
                        if let (Some(g), Some(c)) = (gi, ci) { Dst::Group(g, c) } else { Dst::Ignore }
                    } else {
                        Dst::Ignore
                    }
                } else {
                    Dst::Ignore
                }
            }
        };
        ch_dsts.push((*ptype, dst));
    }

    if pos + h * 8 > bytes.len() {
        return Err("truncated OpenEXR offset table".into());
    }
    let mut offsets = Vec::with_capacity(h);
    for y in 0..h {
        let off = u64::from_le_bytes(bytes[pos + y * 8..pos + y * 8 + 8].try_into().unwrap()) as usize;
        offsets.push(off);
    }

    // Validate all scanline headers & map row_y -> payload start so scanlines can decode in parallel
    let mut row_payload: Vec<usize> = vec![usize::MAX; h];
    let mut ch_plan: Vec<(u32, usize, Dst)> = Vec::with_capacity(ch_dsts.len());
    let mut scan_total_bytes = 0usize;
    for &(ptype, dst) in &ch_dsts {
        let elem_bytes = match ptype {
            1 => 2usize,
            0 | 2 => 4usize,
            _ => return Err(format!("unsupported OpenEXR pixel type {ptype}")),
        };
        let span = w * elem_bytes;
        ch_plan.push((ptype, scan_total_bytes, dst));
        scan_total_bytes += span;
    }
    for &off in &offsets {
        if off + 8 > bytes.len() {
            return Err("truncated OpenEXR scanline header".into());
        }
        let y_coord = i32::from_le_bytes(bytes[off..off + 4].try_into().unwrap());
        let data_size = u32::from_le_bytes(bytes[off + 4..off + 8].try_into().unwrap()) as usize;
        let row_y = (y_coord - y0) as usize;
        if row_y >= h || off + 8 + data_size > bytes.len() || data_size < scan_total_bytes {
            return Err("corrupt OpenEXR scanline bounds".into());
        }
        row_payload[row_y] = off + 8;
    }

    let mut beauty = vec![Vec3::ZERO; n];
    let mut alpha = vec![1.0f32; n];
    let mut groups: Vec<Vec<Vec3>> = (0..group_names.len()).map(|_| vec![Vec3::ZERO; n]).collect();

    let decode_row = |row_y: usize, b_row: &mut [Vec3], a_row: &mut [f32], g_rows: &mut [&mut [Vec3]]| {
        let base = row_payload[row_y];
        if base == usize::MAX {
            return;
        }
        for &(ptype, ch_off, dst) in &ch_plan {
            let rp = base + ch_off;
            match dst {
                Dst::Ignore => {}
                Dst::Alpha => {
                    if ptype == 1 {
                        for x in 0..w {
                            a_row[x] = f16_to_f32(u16::from_le_bytes([bytes[rp + x * 2], bytes[rp + x * 2 + 1]]));
                        }
                    } else {
                        for x in 0..w {
                            a_row[x] = f32::from_le_bytes(bytes[rp + x * 4..rp + x * 4 + 4].try_into().unwrap());
                        }
                    }
                }
                Dst::Beauty(c) => {
                    if ptype == 1 {
                        for x in 0..w {
                            let v = f16_to_f32(u16::from_le_bytes([bytes[rp + x * 2], bytes[rp + x * 2 + 1]]));
                            if c == 0 { b_row[x].x = v; } else if c == 1 { b_row[x].y = v; } else { b_row[x].z = v; }
                        }
                    } else {
                        for x in 0..w {
                            let v = f32::from_le_bytes(bytes[rp + x * 4..rp + x * 4 + 4].try_into().unwrap());
                            if c == 0 { b_row[x].x = v; } else if c == 1 { b_row[x].y = v; } else { b_row[x].z = v; }
                        }
                    }
                }
                Dst::Group(g, c) => {
                    let gr = &mut g_rows[g];
                    if ptype == 1 {
                        for x in 0..w {
                            let v = f16_to_f32(u16::from_le_bytes([bytes[rp + x * 2], bytes[rp + x * 2 + 1]]));
                            if c == 0 { gr[x].x = v; } else if c == 1 { gr[x].y = v; } else { gr[x].z = v; }
                        }
                    } else {
                        for x in 0..w {
                            let v = f32::from_le_bytes(bytes[rp + x * 4..rp + x * 4 + 4].try_into().unwrap());
                            if c == 0 { gr[x].x = v; } else if c == 1 { gr[x].y = v; } else { gr[x].z = v; }
                        }
                    }
                }
            }
        }
    };

    #[cfg(not(target_arch = "wasm32"))]
    {
        let n_threads = std::thread::available_parallelism()
            .map(|t| t.get())
            .unwrap_or(4)
            .clamp(1, 16);
        let rows_per = (h + n_threads - 1) / n_threads;
        if h >= 32 && n_threads > 1 {
            let mut g_iters: Vec<_> = groups.iter_mut().map(|g| g.chunks_mut(rows_per * w)).collect();
            std::thread::scope(|scope| {
                for (ci, (b_chunk, a_chunk)) in beauty.chunks_mut(rows_per * w).zip(alpha.chunks_mut(rows_per * w)).enumerate() {
                    let y0 = ci * rows_per;
                    let mut g_chunks: Vec<&mut [Vec3]> = g_iters.iter_mut().filter_map(|it| it.next()).collect();
                    let decode_ref = &decode_row;
                    scope.spawn(move || {
                        let local_rows = b_chunk.len() / w;
                        let mut g_row_iters: Vec<_> = g_chunks.iter_mut().map(|gc| gc.chunks_exact_mut(w)).collect();
                        for (dy, (b_row, a_row)) in b_chunk.chunks_exact_mut(w).zip(a_chunk.chunks_exact_mut(w)).enumerate() {
                            if dy >= local_rows { break; }
                            let mut g_rows: Vec<&mut [Vec3]> = g_row_iters.iter_mut().filter_map(|it| it.next()).collect();
                            decode_ref(y0 + dy, b_row, a_row, &mut g_rows);
                        }
                    });
                }
            });
        } else {
            let mut g_row_iters: Vec<_> = groups.iter_mut().map(|g| g.chunks_exact_mut(w)).collect();
            for (y, (b_row, a_row)) in beauty.chunks_exact_mut(w).zip(alpha.chunks_exact_mut(w)).enumerate() {
                let mut g_rows: Vec<&mut [Vec3]> = g_row_iters.iter_mut().filter_map(|it| it.next()).collect();
                decode_row(y, b_row, a_row, &mut g_rows);
            }
        }
    }
    #[cfg(target_arch = "wasm32")]
    {
        let mut g_row_iters: Vec<_> = groups.iter_mut().map(|g| g.chunks_exact_mut(w)).collect();
        for (y, (b_row, a_row)) in beauty.chunks_exact_mut(w).zip(alpha.chunks_exact_mut(w)).enumerate() {
            let mut g_rows: Vec<&mut [Vec3]> = g_row_iters.iter_mut().filter_map(|it| it.next()).collect();
            decode_row(y, b_row, a_row, &mut g_rows);
        }
    }

    Ok(ExrLightGroups {
        width: w as u32,
        height: h as u32,
        beauty,
        alpha,
        group_names,
        groups,
    })
}

/// Zero-retrace studio relighting from decoded OpenEXR additive Light Groups:
/// combines `sum_g (L_g * gain_g * tint_g)` in parallel linear HDR, then tonemaps to sRGB RGBA8.
pub fn relight_openexr(
    exr: &ExrLightGroups,
    rules: &[RelightRule],
    solo: Option<&str>,
    mute: &[String],
    exposure_ev: f32,
    tm: ToneMapper,
    transparent_bg: bool,
) -> (Vec<Vec3>, Vec<u8>) {
    let n = (exr.width as usize) * (exr.height as usize);
    let mut combined = vec![Vec3::ZERO; n];
    if exr.groups.is_empty() {
        combined.copy_from_slice(&exr.beauty);
    } else {
        let mut active: Vec<(usize, Vec3)> = Vec::new();
        for (gi, gname) in exr.group_names.iter().enumerate() {
            if let Some(s) = solo {
                if gname != s {
                    continue;
                }
            }
            if mute.iter().any(|m| m == gname) {
                continue;
            }
            let mut scale = Vec3::ONE;
            for r in rules {
                if r.group == *gname {
                    scale = scale * (r.tint * r.gain);
                }
            }
            if scale.x.abs() < 1e-7 && scale.y.abs() < 1e-7 && scale.z.abs() < 1e-7 {
                continue;
            }
            active.push((gi, scale));
        }

        #[cfg(not(target_arch = "wasm32"))]
        {
            let n_threads = std::thread::available_parallelism()
                .map(|t| t.get())
                .unwrap_or(4)
                .clamp(1, 16);
            if n >= 16_384 && n_threads > 1 && !active.is_empty() {
                let chunk_len = (n + n_threads - 1) / n_threads;
                let active_ref = &active;
                let groups_ref = &exr.groups;
                std::thread::scope(|scope| {
                    for (ci, out_chunk) in combined.chunks_mut(chunk_len).enumerate() {
                        let base = ci * chunk_len;
                        scope.spawn(move || {
                            for (i, dst) in out_chunk.iter_mut().enumerate() {
                                let idx = base + i;
                                let mut acc = Vec3::ZERO;
                                for &(gi, sc) in active_ref {
                                    acc += groups_ref[gi][idx] * sc;
                                }
                                *dst = acc;
                            }
                        });
                    }
                });
            } else {
                for &(gi, sc) in &active {
                    let gbuf = &exr.groups[gi];
                    for i in 0..n {
                        combined[i] += gbuf[i] * sc;
                    }
                }
            }
        }
        #[cfg(target_arch = "wasm32")]
        {
            for &(gi, sc) in &active {
                let gbuf = &exr.groups[gi];
                for i in 0..n {
                    combined[i] += gbuf[i] * sc;
                }
            }
        }
    }
    let rgba8 = resolve_linear_to_rgba8(
        exr.width,
        exr.height,
        &combined,
        &exr.alpha,
        tm,
        exposure_ev,
        transparent_bg,
    );
    (combined, rgba8)
}

/// Stitch a grid of equal-sized RGBA8 tiles into a single contact sheet PNG (`cols × rows`).
pub fn compose_contact_sheet(tiles: &[Vec<u8>], tile_w: u32, tile_h: u32, cols: u32, rows: u32) -> Vec<u8> {
    let out_w = tile_w * cols;
    let out_h = tile_h * rows;
    let mut canvas = vec![24u8; (out_w * out_h * 4) as usize];
    for p in canvas.chunks_exact_mut(4) { p[3] = 255; }

    for (ti, tile) in tiles.iter().enumerate() {
        let cx = (ti as u32) % cols;
        let cy = (ti as u32) / cols;
        if cy >= rows { break; }
        let ox = (cx * tile_w) as usize;
        let oy = (cy * tile_h) as usize;
        for y in 0..tile_h as usize {
            let src_off = y * tile_w as usize * 4;
            let dst_off = ((oy + y) * out_w as usize + ox) * 4;
            let len = tile_w as usize * 4;
            if src_off + len <= tile.len() && dst_off + len <= canvas.len() {
                canvas[dst_off..dst_off + len].copy_from_slice(&tile[src_off..src_off + len]);
            }
        }
    }
    encode_png_rgba(out_w, out_h, &canvas)
}

#[cfg(test)]
pub(crate) fn zlib_compress_for_test(data: &[u8]) -> Vec<u8> {
    zlib_compress_fast(data)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn png_crc32_matches_ieee_vector() {
        assert_eq!(crc32(b"123456789"), 0xcbf4_3926);
    }

    #[cfg(not(target_arch = "wasm32"))]
    #[test]
    fn deflate_bands_preserve_serial_bytes_across_paeth_runs() {
        fn check<const BPP: usize>(stride: usize, height: usize, input: &[u8]) {
            let read = |y: usize, dst: &mut [u8]| {
                dst.copy_from_slice(&input[y * stride..(y + 1) * stride]);
            };
            let filtered = filter_band::<BPP>(0..height, stride, &read);
            let expected = zlib_compress_fast(&filtered);
            let actual = deflate_bands::<BPP>(height, stride, &read);
            assert!(expected == actual, "band seam at stride={stride} height={height}");
        }
        // A run of Paeth residual 4 crossing the row tag at row 256, including
        // cases on both sides of the DEFLATE length limit and tiny final bands.
        let (w, h) = (1023, 513);
        for len in [1, 2, 3, 255, 257, 258, 259, 516] {
            let mut raw = vec![0; w * h];
            for i in 0..len {
                raw[256 * w - len + i] = ((i + 1) * 4) as u8;
            }
            raw[256 * w] = 4;
            raw[256 * w + 1] = 8;
            check::<1>(w, h, &raw);
        }
        let raw: Vec<_> = (0..610_000u32)
            .map(|i| i.wrapping_mul(2654435761).rotate_left(i % 13) as u8)
            .collect();
        check::<2>(794, 737, &raw);
        check::<4>(1532, 396, &raw);
        check::<6>(1506, 389, &raw);
        check::<1>(1, 265_000, &raw);
        check::<1>(1023, 256, &raw);
    }

    #[test]
    fn stream_png_encoder_roundtrip_bit_identical() {
        let w = 257u32;
        let h = 193u32;
        let mut rgba = vec![0u8; (w * h * 4) as usize];
        for y in 0..h {
            for x in 0..w {
                let i = ((y * w + x) * 4) as usize;
                // Mix flat runs (exercises RLE) + noisy gradients (exercises multi-IDAT flush)
                if y < 60 {
                    rgba[i] = 42;
                    rgba[i + 1] = 128;
                    rgba[i + 2] = 200;
                    rgba[i + 3] = 255;
                } else {
                    let hval = (x.wrapping_mul(73856093) ^ y.wrapping_mul(19349663)) as u8;
                    rgba[i] = ((x * 3 + y) & 255) as u8 ^ hval;
                    rgba[i + 1] = ((x + y * 5) & 255) as u8;
                    rgba[i + 2] = ((x * 7 + y * 11) & 255) as u8;
                    rgba[i + 3] = if (x + y) % 13 == 0 { 180 } else { 255 };
                }
            }
        }
        let mut out = Vec::new();
        let mut enc = StreamPngEncoder::new(&mut out, w, h).unwrap();
        let stride = (w * 4) as usize;
        for y in 0..h as usize {
            enc.write_row(&rgba[y * stride..(y + 1) * stride]).unwrap();
        }
        enc.finish().unwrap();

        let (dw, dh, decoded) = decode_png_rgba(&out).expect("stream PNG must decode cleanly");
        assert_eq!((dw, dh), (w, h));
        assert_eq!(decoded, rgba, "StreamPngEncoder must roundtrip bit-identically");
    }

    #[test]
    fn png_rgb16_roundtrip_bit_identical() {
        let w = 67u32;
        let h = 53u32;
        let mut rgb16 = Vec::with_capacity((w * h * 3) as usize);
        for y in 0..h {
            for x in 0..w {
                rgb16.push(((x * 977 + y * 313) & 0xFFFF) as u16);
                rgb16.push(((x * 131 + y * 1229) & 0xFFFF) as u16);
                rgb16.push(if y < 10 { 0 } else { 65535u16.saturating_sub((x * 503) as u16) });
            }
        }
        let png = encode_png_rgb16(w, h, &rgb16);
        let (dw, dh, decoded) = decode_png_rgb16(&png).expect("16-bit RGB PNG must decode cleanly");
        assert_eq!((dw, dh), (w, h));
        assert_eq!(decoded, rgb16, "encode_png_rgb16 must roundtrip bit-identically");
    }

    #[test]
    fn png_gray16_roundtrip_bit_identical() {
        let w = 67u32;
        let h = 53u32;
        let mut gray16 = Vec::with_capacity((w * h) as usize);
        for y in 0..h {
            for x in 0..w {
                gray16.push(if y < 8 { 0 } else { ((x * 733 + y * 977) & 0xFFFF) as u16 });
            }
        }
        let png = encode_png_gray16(w, h, &gray16);
        let (dw, dh, decoded) = decode_png_gray16(&png).expect("16-bit Grayscale PNG must decode cleanly");
        assert_eq!((dw, dh), (w, h));
        assert_eq!(decoded, gray16, "encode_png_gray16 must roundtrip bit-identically");
    }

    #[test]
    fn openexr_light_groups_roundtrip_and_relight() {
        let mut buf = RenderBuffers::new(8, 6, 0);
        let sc = Scene::default();
        buf.alloc_light_groups(vec!["key".into(), "rim".into()]);
        for i in 0..48 {
            buf.light_groups[0][i] = Vec3::new(0.4, 0.3, 0.2);
            buf.light_groups[1][i] = Vec3::new(0.1, 0.2, 0.5);
            buf.beauty[i] = buf.light_groups[0][i] + buf.light_groups[1][i];
            buf.alpha[i] = 1.0;
        }
        let exr_bytes = encode_openexr(&buf, &sc);
        let dec = decode_openexr_light_groups(&exr_bytes).expect("decode EXR light groups");
        assert_eq!((dec.width, dec.height), (8, 6));
        assert_eq!(dec.group_names, vec!["key".to_string(), "rim".to_string()]);
        let rules = vec![
            RelightRule { group: "key".into(), gain: 2.0, tint: Vec3::ONE },
            RelightRule { group: "rim".into(), gain: 0.5, tint: Vec3::new(1.0, 0.5, 0.2) },
        ];
        let (lin, rgba) = relight_openexr(&dec, &rules, None, &[], 0.0, ToneMapper::Agx, false);
        assert_eq!(rgba.len(), 8 * 6 * 4);
        let p = lin[0];
        assert!((p.x - 0.85).abs() < 2e-3 && (p.y - 0.65).abs() < 2e-3 && (p.z - 0.45).abs() < 2e-3, "got {p:?}");
        let (lin_solo, _) = relight_openexr(&dec, &[], Some("rim"), &[], 0.0, ToneMapper::Agx, false);
        assert!((lin_solo[0].z - 0.5).abs() < 2e-3 && (lin_solo[0].x - 0.1).abs() < 2e-3);

        // Compact relight EXR skips Cryptomatte/Z/albedo/normal and roundtrips identically
        let compact = encode_openexr_relight(&buf, &sc);
        assert!(compact.len() < exr_bytes.len() / 2, "compact EXR should be <50% size ({} vs {})", compact.len(), exr_bytes.len());
        let dec_c = decode_openexr_light_groups(&compact).expect("decode compact relight EXR");
        assert_eq!(dec_c.group_names, dec.group_names);
        let (lin_c, rgba_c) = relight_openexr(&dec_c, &rules, None, &[], 0.0, ToneMapper::Agx, false);
        assert_eq!(lin_c, lin);
        assert_eq!(rgba_c, rgba);
    }
}
