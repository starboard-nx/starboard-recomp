//! Zero-dependency separable Lanczos-3 RGB resizer and baseline JFIF JPEG encoder
//! (for converting the 48x48 3DS SMDH icon to the 256x256 Switch Homebrew Menu JPEG).

use std::f64::consts::PI;

#[inline]
fn sinc(x: f64) -> f64 {
    if x.abs() < 1e-12 {
        1.0
    } else {
        let px = PI * x;
        px.sin() / px
    }
}

#[inline]
fn lanczos3(x: f64) -> f64 {
    let ax = x.abs();
    if ax < 3.0 {
        sinc(ax) * sinc(ax / 3.0)
    } else {
        0.0
    }
}

/// Resize an interleaved RGB8 image (`src_w x src_h`) to (`dst_w x dst_h`) using Lanczos-3.
pub fn resize_rgb_lanczos3(
    src: &[u8],
    src_w: usize,
    src_h: usize,
    dst_w: usize,
    dst_h: usize,
) -> Vec<u8> {
    assert_eq!(src.len(), src_w * src_h * 3);
    // Pass 1: horizontal resample (src_w -> dst_w, keeping src_h).
    let mut tmp = vec![0.0f64; dst_w * src_h * 3];
    let scale_x = src_w as f64 / dst_w as f64;
    let filter_scale_x = scale_x.max(1.0);
    let support_x = 3.0 * filter_scale_x;

    let mut x_weights: Vec<(usize, Vec<(usize, f64)>)> = Vec::with_capacity(dst_w);
    for dx in 0..dst_w {
        let center = (dx as f64 + 0.5) * scale_x - 0.5;
        let left = (center - support_x).floor() as isize;
        let right = (center + support_x).ceil() as isize;
        let mut ws = Vec::new();
        let mut sum = 0.0;
        for sx in left..=right {
            let clamped = sx.clamp(0, (src_w as isize) - 1) as usize;
            let w = lanczos3((sx as f64 - center) / filter_scale_x);
            if w != 0.0 {
                ws.push((clamped, w));
                sum += w;
            }
        }
        if sum != 0.0 {
            for (_, w) in &mut ws {
                *w /= sum;
            }
        }
        x_weights.push((dx, ws));
    }

    for y in 0..src_h {
        let row_in = y * src_w * 3;
        let row_out = y * dst_w * 3;
        for (dx, ws) in &x_weights {
            let (mut r, mut g, mut b) = (0.0, 0.0, 0.0);
            for &(sx, w) in ws {
                let p = row_in + sx * 3;
                r += src[p] as f64 * w;
                g += src[p + 1] as f64 * w;
                b += src[p + 2] as f64 * w;
            }
            let q = row_out + dx * 3;
            tmp[q] = r;
            tmp[q + 1] = g;
            tmp[q + 2] = b;
        }
    }

    // Pass 2: vertical resample (src_h -> dst_h).
    let mut dst = vec![0u8; dst_w * dst_h * 3];
    let scale_y = src_h as f64 / dst_h as f64;
    let filter_scale_y = scale_y.max(1.0);
    let support_y = 3.0 * filter_scale_y;

    for dy in 0..dst_h {
        let center = (dy as f64 + 0.5) * scale_y - 0.5;
        let left = (center - support_y).floor() as isize;
        let right = (center + support_y).ceil() as isize;
        let mut ws = Vec::new();
        let mut sum = 0.0;
        for sy in left..=right {
            let clamped = sy.clamp(0, (src_h as isize) - 1) as usize;
            let w = lanczos3((sy as f64 - center) / filter_scale_y);
            if w != 0.0 {
                ws.push((clamped, w));
                sum += w;
            }
        }
        if sum != 0.0 {
            for (_, w) in &mut ws {
                *w /= sum;
            }
        }
        let row_out = dy * dst_w * 3;
        for dx in 0..dst_w {
            let (mut r, mut g, mut b) = (0.0, 0.0, 0.0);
            for &(sy, w) in &ws {
                let p = (sy * dst_w + dx) * 3;
                r += tmp[p] * w;
                g += tmp[p + 1] * w;
                b += tmp[p + 2] * w;
            }
            let q = row_out + dx * 3;
            dst[q] = r.round().clamp(0.0, 255.0) as u8;
            dst[q + 1] = g.round().clamp(0.0, 255.0) as u8;
            dst[q + 2] = b.round().clamp(0.0, 255.0) as u8;
        }
    }
    dst
}

// Standard JPEG Annex K quantization tables (natural order).
const STD_LUMA_QUANT: [u8; 64] = [
    16, 11, 10, 16, 24, 40, 51, 61,
    12, 12, 14, 19, 26, 58, 60, 55,
    14, 13, 16, 24, 40, 57, 69, 56,
    14, 17, 22, 29, 51, 87, 80, 62,
    18, 22, 37, 56, 68, 109, 103, 77,
    24, 35, 55, 64, 81, 104, 113, 92,
    49, 64, 78, 87, 103, 121, 120, 101,
    72, 92, 95, 98, 112, 100, 103, 99,
];

const STD_CHROMA_QUANT: [u8; 64] = [
    17, 18, 24, 47, 99, 99, 99, 99,
    18, 21, 26, 66, 99, 99, 99, 99,
    24, 26, 56, 99, 99, 99, 99, 99,
    47, 66, 99, 99, 99, 99, 99, 99,
    99, 99, 99, 99, 99, 99, 99, 99,
    99, 99, 99, 99, 99, 99, 99, 99,
    99, 99, 99, 99, 99, 99, 99, 99,
    99, 99, 99, 99, 99, 99, 99, 99,
];

const ZIGZAG: [usize; 64] = [
    0, 1, 8, 16, 9, 2, 3, 10,
    17, 24, 32, 25, 18, 11, 4, 5,
    12, 19, 26, 33, 40, 48, 41, 34,
    27, 20, 13, 6, 7, 14, 21, 28,
    35, 42, 49, 56, 57, 50, 43, 36,
    29, 22, 15, 23, 30, 37, 44, 51,
    58, 59, 52, 45, 38, 31, 39, 46,
    53, 60, 61, 54, 47, 55, 62, 63,
];

// Standard Annex K Huffman tables.
const STD_DC_LUMA_BITS: [u8; 16] = [0, 1, 5, 1, 1, 1, 1, 1, 1, 0, 0, 0, 0, 0, 0, 0];
const STD_DC_LUMA_VALS: [u8; 12] = [0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11];

const STD_DC_CHROMA_BITS: [u8; 16] = [0, 3, 1, 1, 1, 1, 1, 1, 1, 1, 1, 0, 0, 0, 0, 0];
const STD_DC_CHROMA_VALS: [u8; 12] = [0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11];

const STD_AC_LUMA_BITS: [u8; 16] = [0, 2, 1, 3, 3, 2, 4, 3, 5, 5, 4, 4, 0, 0, 1, 125];
const STD_AC_LUMA_VALS: [u8; 162] = [
    0x01, 0x02, 0x03, 0x00, 0x04, 0x11, 0x05, 0x12, 0x21, 0x31, 0x41, 0x06, 0x13, 0x51, 0x61, 0x07,
    0x22, 0x71, 0x14, 0x32, 0x81, 0x91, 0xa1, 0x08, 0x23, 0x42, 0xb1, 0xc1, 0x15, 0x52, 0xd1, 0xf0,
    0x24, 0x33, 0x62, 0x72, 0x82, 0x09, 0x0a, 0x16, 0x17, 0x18, 0x19, 0x1a, 0x25, 0x26, 0x27, 0x28,
    0x29, 0x2a, 0x34, 0x35, 0x36, 0x37, 0x38, 0x39, 0x3a, 0x43, 0x44, 0x45, 0x46, 0x47, 0x48, 0x49,
    0x4a, 0x53, 0x54, 0x55, 0x56, 0x57, 0x58, 0x59, 0x5a, 0x63, 0x64, 0x65, 0x66, 0x67, 0x68, 0x69,
    0x6a, 0x73, 0x74, 0x75, 0x76, 0x77, 0x78, 0x79, 0x7a, 0x83, 0x84, 0x85, 0x86, 0x87, 0x88, 0x89,
    0x8a, 0x92, 0x93, 0x94, 0x95, 0x96, 0x97, 0x98, 0x99, 0x9a, 0xa2, 0xa3, 0xa4, 0xa5, 0xa6, 0xa7,
    0xa8, 0xa9, 0xaa, 0xb2, 0xb3, 0xb4, 0xb5, 0xb6, 0xb7, 0xb8, 0xb9, 0xba, 0xc2, 0xc3, 0xc4, 0xc5,
    0xc6, 0xc7, 0xc8, 0xc9, 0xca, 0xd2, 0xd3, 0xd4, 0xd5, 0xd6, 0xd7, 0xd8, 0xd9, 0xda, 0xe1, 0xe2,
    0xe3, 0xe4, 0xe5, 0xe6, 0xe7, 0xe8, 0xe9, 0xea, 0xf1, 0xf2, 0xf3, 0xf4, 0xf5, 0xf6, 0xf7, 0xf8,
    0xf9, 0xfa,
];

const STD_AC_CHROMA_BITS: [u8; 16] = [0, 2, 1, 2, 4, 4, 3, 4, 7, 5, 4, 4, 0, 1, 2, 119];
const STD_AC_CHROMA_VALS: [u8; 162] = [
    0x00, 0x01, 0x02, 0x03, 0x11, 0x04, 0x05, 0x21, 0x31, 0x06, 0x12, 0x41, 0x51, 0x07, 0x61, 0x71,
    0x13, 0x22, 0x32, 0x81, 0x08, 0x14, 0x42, 0x91, 0xa1, 0xb1, 0xc1, 0x09, 0x23, 0x33, 0x52, 0xf0,
    0x15, 0x62, 0x72, 0xd1, 0x0a, 0x16, 0x24, 0x34, 0xe1, 0x25, 0xf1, 0x17, 0x18, 0x19, 0x1a, 0x26,
    0x27, 0x28, 0x29, 0x2a, 0x35, 0x36, 0x37, 0x38, 0x39, 0x3a, 0x43, 0x44, 0x45, 0x46, 0x47, 0x48,
    0x49, 0x4a, 0x53, 0x54, 0x55, 0x56, 0x57, 0x58, 0x59, 0x5a, 0x63, 0x64, 0x65, 0x66, 0x67, 0x68,
    0x69, 0x6a, 0x73, 0x74, 0x75, 0x76, 0x77, 0x78, 0x79, 0x7a, 0x82, 0x83, 0x84, 0x85, 0x86, 0x87,
    0x88, 0x89, 0x8a, 0x92, 0x93, 0x94, 0x95, 0x96, 0x97, 0x98, 0x99, 0x9a, 0xa2, 0xa3, 0xa4, 0xa5,
    0xa6, 0xa7, 0xa8, 0xa9, 0xaa, 0xb2, 0xb3, 0xb4, 0xb5, 0xb6, 0xb7, 0xb8, 0xb9, 0xba, 0xc2, 0xc3,
    0xc4, 0xc5, 0xc6, 0xc7, 0xc8, 0xc9, 0xca, 0xd2, 0xd3, 0xd4, 0xd5, 0xd6, 0xd7, 0xd8, 0xd9, 0xda,
    0xe2, 0xe3, 0xe4, 0xe5, 0xe6, 0xe7, 0xe8, 0xe9, 0xea, 0xf2, 0xf3, 0xf4, 0xf5, 0xf6, 0xf7, 0xf8,
    0xf9, 0xfa,
];

fn build_huff_lut(bits: &[u8; 16], vals: &[u8]) -> [(u16, u8); 256] {
    let mut lut = [(0u16, 0u8); 256];
    let mut code: u32 = 0;
    let mut idx = 0usize;
    for len in 1..=16u8 {
        let count = bits[(len - 1) as usize] as usize;
        for _ in 0..count {
            let sym = vals[idx] as usize;
            lut[sym] = (code as u16, len);
            code += 1;
            idx += 1;
        }
        code <<= 1;
    }
    lut
}

fn scale_quant_table(base: &[u8; 64], quality: u8) -> [u8; 64] {
    let q = quality.clamp(1, 100) as u32;
    let scale = if q < 50 { 5000 / q } else { 200 - 2 * q };
    let mut out = [0u8; 64];
    for i in 0..64 {
        let v = ((base[i] as u32 * scale + 50) / 100).clamp(1, 255);
        out[i] = v as u8;
    }
    out
}

struct BitWriter {
    buf: Vec<u8>,
    bit_buf: u32,
    bit_count: u8,
}

impl BitWriter {
    fn new(cap: usize) -> Self {
        Self {
            buf: Vec::with_capacity(cap),
            bit_buf: 0,
            bit_count: 0,
        }
    }

    #[inline]
    fn write_bits(&mut self, bits: u16, count: u8) {
        self.bit_buf = (self.bit_buf << count) | (bits as u32 & ((1u32 << count) - 1));
        self.bit_count += count;
        while self.bit_count >= 8 {
            self.bit_count -= 8;
            let b = ((self.bit_buf >> self.bit_count) & 0xFF) as u8;
            self.buf.push(b);
            if b == 0xFF {
                self.buf.push(0x00);
            }
        }
    }

    fn flush_pad(&mut self) {
        if self.bit_count > 0 {
            let pad = 8 - self.bit_count;
            self.write_bits(((1u32 << pad) - 1) as u16, pad);
        }
    }
}

#[inline]
fn val_category(v: i32) -> (u8, u16) {
    if v == 0 {
        return (0, 0);
    }
    let abs_v = v.unsigned_abs();
    let cat = (32 - abs_v.leading_zeros()) as u8;
    let bits = if v > 0 {
        v as u16
    } else {
        (v + (1 << cat) - 1) as u16
    };
    (cat, bits)
}

fn fdct_8x8(block: &[f64; 64], cos_lut: &[[f64; 8]; 8]) -> [f64; 64] {
    let mut tmp = [0.0f64; 64];
    // 1D DCT on rows
    for y in 0..8 {
        let row = y * 8;
        for u in 0..8 {
            let mut sum = 0.0;
            for x in 0..8 {
                sum += block[row + x] * cos_lut[u][x];
            }
            tmp[row + u] = sum;
        }
    }
    // 1D DCT on columns
    let mut out = [0.0f64; 64];
    for v in 0..8 {
        for u in 0..8 {
            let mut sum = 0.0;
            for y in 0..8 {
                sum += tmp[y * 8 + u] * cos_lut[v][y];
            }
            let cu = if u == 0 { std::f64::consts::FRAC_1_SQRT_2 } else { 1.0 };
            let cv = if v == 0 { std::f64::consts::FRAC_1_SQRT_2 } else { 1.0 };
            out[v * 8 + u] = 0.25 * cu * cv * sum;
        }
    }
    out
}

fn encode_block(
    bw: &mut BitWriter,
    samples: &[f64; 64],
    cos_lut: &[[f64; 8]; 8],
    quant: &[u8; 64],
    dc_lut: &[(u16, u8); 256],
    ac_lut: &[(u16, u8); 256],
    prev_dc: &mut i32,
) {
    let dct = fdct_8x8(samples, cos_lut);
    let mut zz = [0i32; 64];
    for i in 0..64 {
        let pos = ZIGZAG[i];
        zz[i] = (dct[pos] / quant[pos] as f64).round() as i32;
    }

    // DC coefficient
    let diff = zz[0] - *prev_dc;
    *prev_dc = zz[0];
    let (cat, bits) = val_category(diff);
    let (hcode, hlen) = dc_lut[cat as usize];
    bw.write_bits(hcode, hlen);
    if cat > 0 {
        bw.write_bits(bits, cat);
    }

    // AC coefficients
    let mut last_nz = 63usize;
    while last_nz > 0 && zz[last_nz] == 0 {
        last_nz -= 1;
    }
    let mut i = 1usize;
    while i <= last_nz {
        let mut zeros = 0u8;
        while i <= last_nz && zz[i] == 0 {
            zeros += 1;
            i += 1;
        }
        while zeros >= 16 {
            let (hc, hl) = ac_lut[0xF0]; // ZRL
            bw.write_bits(hc, hl);
            zeros -= 16;
        }
        let (acat, abits) = val_category(zz[i]);
        let sym = ((zeros << 4) | acat) as usize;
        let (hc, hl) = ac_lut[sym];
        bw.write_bits(hc, hl);
        bw.write_bits(abits, acat);
        i += 1;
    }
    if last_nz < 63 {
        let (hc, hl) = ac_lut[0x00]; // EOB
        bw.write_bits(hc, hl);
    }
}

/// Encode an interleaved RGB8 image into a standard baseline JFIF JPEG (YCbCr 4:4:4).
pub fn encode_rgb_jpeg(rgb: &[u8], width: u16, height: u16, quality: u8) -> Vec<u8> {
    let w = width as usize;
    let h = height as usize;
    assert_eq!(rgb.len(), w * h * 3);

    let q_luma = scale_quant_table(&STD_LUMA_QUANT, quality);
    let q_chroma = scale_quant_table(&STD_CHROMA_QUANT, quality);
    let dc_luma = build_huff_lut(&STD_DC_LUMA_BITS, &STD_DC_LUMA_VALS);
    let dc_chroma = build_huff_lut(&STD_DC_CHROMA_BITS, &STD_DC_CHROMA_VALS);
    let ac_luma = build_huff_lut(&STD_AC_LUMA_BITS, &STD_AC_LUMA_VALS);
    let ac_chroma = build_huff_lut(&STD_AC_CHROMA_BITS, &STD_AC_CHROMA_VALS);

    let mut cos_lut = [[0.0f64; 8]; 8];
    for (u, row) in cos_lut.iter_mut().enumerate() {
        for (x, cell) in row.iter_mut().enumerate() {
            *cell = (((2 * x + 1) * u) as f64 * PI / 16.0).cos();
        }
    }

    let mut out = Vec::with_capacity(w * h);
    // SOI
    out.extend_from_slice(&[0xFF, 0xD8]);
    // APP0 JFIF 1.01
    out.extend_from_slice(&[
        0xFF, 0xE0, 0x00, 0x10, b'J', b'F', b'I', b'F', 0x00, 0x01, 0x01, 0x00, 0x00, 0x01, 0x00,
        0x01, 0x00, 0x00,
    ]);

    // DQT (luma id=0, chroma id=1, in zigzag order)
    let write_dqt = |dst: &mut Vec<u8>, id: u8, qt: &[u8; 64]| {
        dst.extend_from_slice(&[0xFF, 0xDB, 0x00, 0x43, id]);
        for &pos in &ZIGZAG {
            dst.push(qt[pos]);
        }
    };
    write_dqt(&mut out, 0, &q_luma);
    write_dqt(&mut out, 1, &q_chroma);

    // SOF0 (Baseline DCT, 8-bit, 3 components Y/Cb/Cr 4:4:4)
    out.extend_from_slice(&[
        0xFF,
        0xC0,
        0x00,
        17,
        8,
        (height >> 8) as u8,
        (height & 0xFF) as u8,
        (width >> 8) as u8,
        (width & 0xFF) as u8,
        3,
        1, 0x11, 0, // Y
        2, 0x11, 1, // Cb
        3, 0x11, 1, // Cr
    ]);

    // DHT
    let write_dht = |dst: &mut Vec<u8>, tc_th: u8, bits: &[u8; 16], vals: &[u8]| {
        let len = (2 + 1 + 16 + vals.len()) as u16;
        dst.extend_from_slice(&[0xFF, 0xC4, (len >> 8) as u8, (len & 0xFF) as u8, tc_th]);
        dst.extend_from_slice(bits);
        dst.extend_from_slice(vals);
    };
    write_dht(&mut out, 0x00, &STD_DC_LUMA_BITS, &STD_DC_LUMA_VALS);
    write_dht(&mut out, 0x10, &STD_AC_LUMA_BITS, &STD_AC_LUMA_VALS);
    write_dht(&mut out, 0x01, &STD_DC_CHROMA_BITS, &STD_DC_CHROMA_VALS);
    write_dht(&mut out, 0x11, &STD_AC_CHROMA_BITS, &STD_AC_CHROMA_VALS);

    // SOS
    out.extend_from_slice(&[
        0xFF, 0xDA, 0x00, 12, 3,
        1, 0x00,
        2, 0x11,
        3, 0x11,
        0x00, 0x3F, 0x00,
    ]);

    let mut bw = BitWriter::new(w * h);
    let (mut prev_y, mut prev_cb, mut prev_cr) = (0i32, 0i32, 0i32);

    let mut y_blk = [0.0f64; 64];
    let mut cb_blk = [0.0f64; 64];
    let mut cr_blk = [0.0f64; 64];

    for by in (0..h).step_by(8) {
        for bx in (0..w).step_by(8) {
            for dy in 0..8 {
                let py = (by + dy).min(h - 1);
                for dx in 0..8 {
                    let px = (bx + dx).min(w - 1);
                    let idx = (py * w + px) * 3;
                    let r = rgb[idx] as f64;
                    let g = rgb[idx + 1] as f64;
                    let b = rgb[idx + 2] as f64;
                    let i = dy * 8 + dx;
                    y_blk[i] = 0.299 * r + 0.587 * g + 0.114 * b - 128.0;
                    cb_blk[i] = -0.168736 * r - 0.331264 * g + 0.5 * b;
                    cr_blk[i] = 0.5 * r - 0.418688 * g - 0.081312 * b;
                }
            }
            encode_block(&mut bw, &y_blk, &cos_lut, &q_luma, &dc_luma, &ac_luma, &mut prev_y);
            encode_block(&mut bw, &cb_blk, &cos_lut, &q_chroma, &dc_chroma, &ac_chroma, &mut prev_cb);
            encode_block(&mut bw, &cr_blk, &cos_lut, &q_chroma, &dc_chroma, &ac_chroma, &mut prev_cr);
        }
    }
    bw.flush_pad();
    out.extend_from_slice(&bw.buf);
    // EOI
    out.extend_from_slice(&[0xFF, 0xD9]);
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn encode_valid_jfif_header_and_eoi() {
        let mut src = vec![0u8; 48 * 48 * 3];
        for y in 0..48 {
            for x in 0..48 {
                let p = (y * 48 + x) * 3;
                src[p] = (x * 5) as u8;
                src[p + 1] = (y * 5) as u8;
                src[p + 2] = 128;
            }
        }
        let big = resize_rgb_lanczos3(&src, 48, 48, 256, 256);
        assert_eq!(big.len(), 256 * 256 * 3);
        let jpg = encode_rgb_jpeg(&big, 256, 256, 92);
        assert!(jpg.len() > 1000);
        assert_eq!(&jpg[0..2], &[0xFF, 0xD8]);
        assert_eq!(&jpg[jpg.len() - 2..], &[0xFF, 0xD9]);
    }
}
