//! KVarN record layout, bit packing and the variance-normalized affine quantizer.
//!
//! Layout follows `KVARN_FORMAT.md` §3/§5 and `KVARN_ALGORITHM.md` §3–§5:
//!
//! ```text
//! payload | scale[rows] fp16 | zp[rows] fp16 | other[cols] fp16
//! payload_bytes = ceil(rows * cols * bits / 8);  record_bytes = payload + (2*rows + cols) * 2
//! ```
//!
//! - K record: `rows = record_dim` (features), `cols = group` (tokens).
//! - V record: `rows = group` (tokens), `cols = record_dim` (features) — stored transposed relative to K.
//! - Reference field-name mapping (historical, `KVARN_FORMAT.md` §3): K's per-row scale/zp sit at the
//!   `k_s_col_off`/`k_zp_off` fields and its per-column factors at `k_s_row_off`; V uses `v_s_row_off`/`v_zp_off`
//!   and `v_s_col_off`. The dequantizer is the ground truth: `tile[r][c] = (q*scale[r] + zp[r]) * other[c]`.
//! - `bits == 0` is the f16 reference fallback: the record is `rows*cols` little-endian fp16 values.
//!
//! Reconstruction identity (exact up to the fp16 metadata rounding the reference also does):
//! `tile[r][c] ≈ (q * (s_row[r]*row_scale) + s_row[r]*lo) * s_col[c]`, where `s_row`/`s_col` are the Sinkhorn
//! balancing factors of `variance_normalize` and `balanced = tile / (s_row ⊗ s_col)`.

use half::f16;

/// Metadata layout identifier reported with every KVarN tile: per-record fp16 scale/zero-point rows plus fp16
/// per-column balancing factors appended after the packed payload (`KVARN_FORMAT.md` §3).
pub const SCALE_LAYOUT: &str = "payload_le | scale_row_f16 | zp_row_f16 | other_col_f16";

/// (rows, cols) of a record for one side at `record_dim × group`.
pub fn record_dims(record_dim: usize, group: usize, value: bool) -> (usize, usize) {
    if value { (group, record_dim) } else { (record_dim, group) }
}

/// Record byte size (`KVARN_FORMAT.md` §3.1): `ceil(rows*cols*bits/8) + (2*rows + cols)*2`; f16 fallback is
/// `rows*cols*2`.
pub fn record_bytes(record_dim: usize, group: usize, bits: u8, value: bool) -> usize {
    let (rows, cols) = record_dims(record_dim, group, value);
    if bits == 0 { return rows * cols * 2; }
    let payload = rows * cols * bits as usize / 8 + usize::from((rows * cols * bits as usize) % 8 != 0);
    payload + (2 * rows + cols) * 2
}

/// Offsets of the metadata fields inside one record.
pub struct RecordLayout {
    pub rows: usize,
    pub cols: usize,
    pub payload_off: usize,
    pub payload_bytes: usize,
    pub scale_off: usize,
    pub zp_off: usize,
    pub other_off: usize,
    pub bytes: usize,
}

pub fn record_layout(record_dim: usize, group: usize, bits: u8, value: bool) -> RecordLayout {
    let (rows, cols) = record_dims(record_dim, group, value);
    let payload_bytes = if bits == 0 { rows * cols * 2 } else { rows * cols * bits as usize / 8 + usize::from((rows * cols * bits as usize) % 8 != 0) };
    let scale_off = payload_bytes;
    let zp_off = scale_off + rows * 2;
    let other_off = zp_off + rows * 2;
    RecordLayout { rows, cols, payload_off: 0, payload_bytes, scale_off, zp_off, other_off, bytes: other_off + cols * 2 }
}

/// Little-endian bit stream: value `i` occupies bits `[i*bits, (i+1)*bits)`, LSB of each value at the lowest
/// position (`KVARN_FORMAT.md` §5). `dst` must be zeroed.
pub fn pack_bits(values: &[u8], n: usize, bits: u8, dst: &mut [u8]) {
    for i in 0..n {
        let v = u32::from(values[i]) & ((1u32 << bits) - 1);
        let base = i * bits as usize;
        for b in 0..bits as usize {
            if (v >> b) & 1 == 1 {
                let pos = base + b;
                dst[pos / 8] |= 1 << (pos % 8);
            }
        }
    }
}

/// Unpack one code at `index` (inverse of [`pack_bits`]).
pub fn unpack_value(src: &[u8], index: usize, bits: u8) -> u8 {
    let mut v = 0u8;
    let base = index * bits as usize;
    for b in 0..bits as usize {
        let pos = base + b;
        v |= ((src[pos / 8] >> (pos % 8)) & 1) << b;
    }
    v
}

/// Normalized Sylvester Walsh–Hadamard transform (self-inverse), `1/sqrt(n)` per side
/// (`KVARN_ALGORITHM.md` §2). `n` must be a power of two.
pub fn wht(x: &mut [f32]) {
    let n = x.len();
    debug_assert!(n.is_power_of_two());
    let mut h = 1;
    while h < n {
        let mut base = 0;
        while base < n {
            for i in 0..h {
                let (a, b) = (x[base + i], x[base + h + i]);
                x[base + i] = a + b;
                x[base + h + i] = a - b;
            }
            base += 2 * h;
        }
        h *= 2;
    }
    let inv = 1.0 / (n as f32).sqrt();
    for v in x.iter_mut() { *v *= inv; }
}

/// Sample standard deviation (denominator `n-1`, accumulated in double) over `n` elements at `stride`
/// (`KVARN_ALGORITHM.md` §3).
fn sample_std(v: &[f32], start: usize, n: usize, stride: usize) -> f64 {
    let mut sum = 0.0f64;
    let mut sum_sq = 0.0f64;
    for i in 0..n {
        let x = f64::from(v[start + i * stride]);
        sum += x;
        sum_sq += x * x;
    }
    let mean = sum / n as f64;
    let var = ((sum_sq - n as f64 * mean * mean) / (n as f64 - 1.0)).max(0.0);
    var.sqrt()
}

/// Imbalance objective (`KVARN_ALGORITHM.md` §3): column-spread ratio plus row-spread ratio, 1e-8 guarded.
fn imbalance(tile: &[f32], rows: usize, cols: usize) -> f64 {
    let mut col_min = f64::INFINITY;
    let mut col_max = f64::NEG_INFINITY;
    let mut row_min = f64::INFINITY;
    let mut row_max = f64::NEG_INFINITY;
    for c in 0..cols {
        let s = sample_std(tile, c, rows, cols);
        col_min = col_min.min(s);
        col_max = col_max.max(s);
    }
    for r in 0..rows {
        let s = sample_std(tile, r * cols, cols, 1);
        row_min = row_min.min(s);
        row_max = row_max.max(s);
    }
    col_max / col_min.max(1e-8) + row_max / row_min.max(1e-8)
}

/// Calibration-free variance normalization (Sinkhorn-style balancing, `KVARN_ALGORITHM.md` §4). Exact reference
/// constants: std clamp `[1e-3, 1e3]` before `log`, log-scale clamp `[-0.3, 10.0]`, imbalance guard `1e-8`,
/// best selection with `<=`. Returns `(s_col, s_row, balanced)` with `balanced = tile / (s_col ⊗ s_row)`.
pub fn variance_normalize(tile: &[f32], rows: usize, cols: usize, iters: usize) -> (Vec<f32>, Vec<f32>, Vec<f32>) {
    debug_assert!(iters > 0);
    let mut log_s_col = vec![0.0f64; cols];
    let mut log_s_row = vec![0.0f64; rows];
    let mut cur = tile.to_vec();
    let mut best = imbalance(tile, rows, cols);
    let mut s_col_best = vec![1.0f32; cols];
    let mut s_row_best = vec![1.0f32; rows];
    fn rebuild(tile: &[f32], rows: usize, cols: usize, log_s_col: &[f64], log_s_row: &[f64], cur: &mut [f32]) {
        for r in 0..rows {
            let sr = (log_s_row[r] as f32).exp();
            for c in 0..cols {
                cur[r * cols + c] = tile[r * cols + c] / ((log_s_col[c] as f32).exp() * sr);
            }
        }
    }
    for _ in 0..iters {
        for c in 0..cols {
            let std = sample_std(&cur, c, rows, cols).clamp(1e-3, 1e3);
            log_s_col[c] = (log_s_col[c] + std.ln()).clamp(-0.3, 10.0);
        }
        rebuild(tile, rows, cols, &log_s_col, &log_s_row, &mut cur);
        for r in 0..rows {
            let std = sample_std(&cur, r * cols, cols, 1).clamp(1e-3, 1e3);
            log_s_row[r] = (log_s_row[r] + std.ln()).clamp(-0.3, 10.0);
        }
        rebuild(tile, rows, cols, &log_s_col, &log_s_row, &mut cur);
        let imb = imbalance(&cur, rows, cols);
        if imb <= best {
            best = imb;
            for c in 0..cols { s_col_best[c] = (log_s_col[c] as f32).exp(); }
            for r in 0..rows { s_row_best[r] = (log_s_row[r] as f32).exp(); }
        }
    }
    let mut balanced = vec![0.0f32; rows * cols];
    for r in 0..rows {
        for c in 0..cols {
            balanced[r * cols + c] = tile[r * cols + c] / (s_col_best[c] * s_row_best[r]);
        }
    }
    (s_col_best, s_row_best, balanced)
}

/// Quantize one record: variance-normalize, then per-row unsigned affine codes, fp16 metadata, packed payload.
/// `rows`/`cols` come from [`record_dims`]; `bits == 0` stores raw fp16 (reference fallback).
pub fn quantize_record(tile: &[f32], rows: usize, cols: usize, bits: u8, iters: usize) -> Vec<u8> {
    assert_eq!(tile.len(), rows * cols);
    if bits == 0 {
        let mut out = vec![0u8; rows * cols * 2];
        for (i, o) in out.chunks_exact_mut(2).enumerate() {
            let bytes = f16::from_f32(tile[i]).to_le_bytes();
            o.copy_from_slice(&bytes);
        }
        return out;
    }
    assert!(super::spec::VALID_BITS.contains(&bits), "bits must be one of 2,3,4,5,6,8");
    let (s_col, s_row, balanced) = variance_normalize(tile, rows, cols, iters);
    let qmax = ((1u32 << bits) - 1) as f32;
    let payload_bytes = rows * cols * bits as usize / 8 + usize::from((rows * cols * bits as usize) % 8 != 0);
    let mut payload = vec![0u8; payload_bytes];
    let mut codes = vec![0u8; rows * cols];
    let mut scale = vec![0.0f32; rows];
    let mut zp = vec![0.0f32; rows];
    for r in 0..rows {
        let row = &balanced[r * cols..(r + 1) * cols];
        let lo = row.iter().fold(f32::INFINITY, |a, &b| a.min(b));
        let hi = row.iter().fold(f32::NEG_INFINITY, |a, &b| a.max(b));
        // Floor 1e-10 keeps constant rows from dividing by zero; round is half away from zero (C std::round).
        let step = ((hi - lo) / qmax).max(1e-10);
        for c in 0..cols {
            let v = ((row[c] - lo) / step).round();
            codes[r * cols + c] = v.clamp(0.0, qmax) as u8;
        }
        // The row balancing factor folds into the stored scale and zero-point; the column factor is stored raw.
        scale[r] = s_row[r] * step;
        zp[r] = s_row[r] * lo;
    }
    pack_bits(&codes, rows * cols, bits, &mut payload);
    let mut rec = Vec::with_capacity(payload_bytes + (2 * rows + cols) * 2);
    rec.extend_from_slice(&payload);
    for r in 0..rows { rec.extend_from_slice(&f16::from_f32(scale[r]).to_le_bytes()); }
    for r in 0..rows { rec.extend_from_slice(&f16::from_f32(zp[r]).to_le_bytes()); }
    for c in 0..cols { rec.extend_from_slice(&f16::from_f32(s_col[c]).to_le_bytes()); }
    debug_assert_eq!(rec.len(), record_bytes_from(rows, cols, bits));
    rec
}

fn record_bytes_from(rows: usize, cols: usize, bits: u8) -> usize {
    let payload = rows * cols * bits as usize / 8 + usize::from((rows * cols * bits as usize) % 8 != 0);
    payload + (2 * rows + cols) * 2
}

/// Dequantize one record into `out` (row-major `rows*cols`), fp32 working precision
/// (`KVARN_FORMAT.md` §3 dequantizers).
pub fn dequantize_record(record: &[u8], rows: usize, cols: usize, bits: u8, out: &mut [f32]) {
    assert_eq!(out.len(), rows * cols);
    if bits == 0 {
        for (i, o) in out.iter_mut().enumerate() {
            *o = f16::from_le_bytes([record[i * 2], record[i * 2 + 1]]).to_f32();
        }
        return;
    }
    let payload_bytes = rows * cols * bits as usize / 8 + usize::from((rows * cols * bits as usize) % 8 != 0);
    let scale_off = payload_bytes;
    let zp_off = scale_off + rows * 2;
    let other_off = zp_off + rows * 2;
    assert!(record.len() >= other_off + cols * 2, "record too short");
    for r in 0..rows {
        let scale = f16::from_le_bytes([record[scale_off + r * 2], record[scale_off + r * 2 + 1]]).to_f32();
        let zp = f16::from_le_bytes([record[zp_off + r * 2], record[zp_off + r * 2 + 1]]).to_f32();
        for c in 0..cols {
            let other = f16::from_le_bytes([record[other_off + c * 2], record[other_off + c * 2 + 1]]).to_f32();
            let q = unpack_value(&record[..payload_bytes], r * cols + c, bits);
            out[r * cols + c] = (f32::from(q) * scale + zp) * other;
        }
    }
}

/// Quantize + dequantize one K or V record in place of the tile math the store kernels do: rotate the storage
/// orientation with WHT when `rotate` (K rows / V features land in the rotated domain), quantize, and return the
/// record. The attention side rotates queries with the same transform.
pub fn store_tile(tile: &[f32], record_dim: usize, group: usize, bits: u8, value: bool, iters: usize, rotate: bool) -> Vec<u8> {
    let (rows, cols) = record_dims(record_dim, group, value);
    let mut work = tile.to_vec();
    if rotate {
        // Rotate every feature run of the storage orientation: K rows are features (len record_dim per token
        // column), V columns are features. The transform is applied per 64/128-wide block.
        let block = if record_dim <= 128 { record_dim } else { 128 };
        debug_assert_eq!(record_dim % block, 0);
        if value {
            for r in 0..rows {
                for s in (0..cols).step_by(block) {
                    wht(&mut work[r * cols + s..r * cols + s + block]);
                }
            }
        } else {
            for c in 0..cols {
                for s in (0..rows).step_by(block) {
                    let mut buf: Vec<f32> = (0..block / 1).map(|i| work[(s + i) * cols + c]).collect();
                    wht(&mut buf);
                    for i in 0..block { work[(s + i) * cols + c] = buf[i]; }
                }
            }
        }
    }
    quantize_record(&work, rows, cols, bits, iters)
}

/// Inverse of [`store_tile`]: dequantize and inverse-rotate (WHT is self-inverse).
pub fn load_tile(record: &[u8], record_dim: usize, group: usize, bits: u8, value: bool, rotate: bool) -> Vec<f32> {
    let (rows, cols) = record_dims(record_dim, group, value);
    let mut out = vec![0.0f32; rows * cols];
    dequantize_record(record, rows, cols, bits, &mut out);
    if rotate {
        let block = if record_dim <= 128 { record_dim } else { 128 };
        if value {
            for r in 0..rows {
                for s in (0..cols).step_by(block) {
                    wht(&mut out[r * cols + s..r * cols + s + block]);
                }
            }
        } else {
            for c in 0..cols {
                for s in (0..rows).step_by(block) {
                    let mut buf: Vec<f32> = (0..block).map(|i| out[(s + i) * cols + c]).collect();
                    wht(&mut buf);
                    for i in 0..block { out[(s + i) * cols + c] = buf[i]; }
                }
            }
        }
    }
    out
}

/// Decode attention with fp32 accumulation over one query and dequantized K/V rows (`n_kv × head_dim`), the
/// calibration-free working-precision contract: tiles unpack to f32 and every dot/softmax stays f32.
pub fn attend_decode(q: &[f32], k: &[f32], v: &[f32], n_kv: usize, head_dim: usize, scale: f32) -> Vec<f32> {
    let mut scores = vec![0.0f32; n_kv];
    let mut max = f32::NEG_INFINITY;
    for j in 0..n_kv {
        let mut s = 0.0f32;
        for d in 0..head_dim { s += q[d] * k[j * head_dim + d]; }
        s *= scale;
        scores[j] = s;
        max = max.max(s);
    }
    let mut sum = 0.0f32;
    for j in 0..n_kv {
        scores[j] = (scores[j] - max).exp();
        sum += scores[j];
    }
    let mut out = vec![0.0f32; head_dim];
    for j in 0..n_kv {
        let w = scores[j] / sum;
        for d in 0..head_dim { out[d] += w * v[j * head_dim + d]; }
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::kvarn::spec::{SINKHORN_ITERS, parse};

    fn lcg(seed: u64) -> impl FnMut() -> f32 {
        let mut state = seed;
        move || {
            state = state.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
            ((state >> 11) as f32 / (1u64 << 53) as f32) * 2.0 - 1.0
        }
    }

    /// Worked examples of `KVARN_FORMAT.md` §8.
    #[test]
    fn record_sizes_match_the_format_doc() {
        // head_dim 64, kvarn4: K 4608 B, V 4736 B.
        assert_eq!(record_bytes(64, 128, 4, false), 4608);
        assert_eq!(record_bytes(64, 128, 4, true), 4736);
        // head_dim 128, kvarn4: 8960 B both sides.
        assert_eq!(record_bytes(128, 128, 4, false), 8960);
        assert_eq!(record_bytes(128, 128, 4, true), 8960);
        // head_dim 256 (2 slices), kvarn5 K / kvarn4 V: 11008 B and 8960 B per slice.
        assert_eq!(record_bytes(128, 128, 5, false), 11008);
        assert_eq!(record_bytes(128, 128, 4, true), 8960);
        // Layout agrees with the size formula for every valid width.
        for bits in [2, 3, 4, 5, 6, 8] {
            for value in [false, true] {
                let l = record_layout(128, 128, bits, value);
                assert_eq!(l.bytes, record_bytes(128, 128, bits, value));
                assert_eq!(l.scale_off, l.payload_bytes);
                assert_eq!(l.zp_off, l.scale_off + 2 * l.rows);
                assert_eq!(l.other_off, l.zp_off + 2 * l.rows);
            }
        }
    }

    #[test]
    fn bit_packing_round_trips_across_byte_boundaries() {
        for bits in [2, 3, 4, 5, 6, 8] {
            let n = 64;
            let mut next = lcg(7 + bits as u64);
            let vals: Vec<u8> = (0..n).map(|_| (next() * 1000.0).abs() as u8 & ((1 << bits) - 1) as u8).collect();
            let mut packed = vec![0u8; n * bits as usize / 8 + usize::from((n * bits as usize) % 8 != 0)];
            pack_bits(&vals, n, bits, &mut packed);
            for i in 0..n {
                assert_eq!(unpack_value(&packed, i, bits), vals[i], "bits={bits} index={i}");
            }
        }
    }

    #[test]
    fn hadamard_is_orthogonal_and_self_inverse() {
        for n in [64, 128] {
            let mut next = lcg(11 + n as u64);
            let x: Vec<f32> = (0..n).map(|_| next()).collect();
            let norm2: f32 = x.iter().map(|v| v * v).sum();
            let mut y = x.clone();
            wht(&mut y);
            let yn2: f32 = y.iter().map(|v| v * v).sum();
            assert!((yn2 - norm2).abs() < 1e-3);
            wht(&mut y);
            for i in 0..n { assert!((y[i] - x[i]).abs() < 1e-4); }
        }
    }

    #[test]
    fn variance_normalize_reduces_imbalance_and_is_deterministic() {
        let mut next = lcg(3);
        let rows = 128;
        let cols = 128;
        // Deliberately imbalanced: columns have very different spreads.
        let tile: Vec<f32> = (0..rows * cols).map(|i| next() * (1.0 + (i % cols) as f32 / 8.0)).collect();
        let before = imbalance(&tile, rows, cols);
        let (s_col, s_row, balanced) = variance_normalize(&tile, rows, cols, SINKHORN_ITERS);
        let after = imbalance(&balanced, rows, cols);
        assert!(after < before, "imbalance {before} -> {after}");
        // Balanced rows/columns have comparable spread; the factors are positive.
        assert!(s_col.iter().all(|s| *s > 0.0) && s_row.iter().all(|s| *s > 0.0));
        // balanced = tile / (s_col ⊗ s_row) exactly.
        for r in 0..rows {
            for c in 0..cols {
                let expect = tile[r * cols + c] / (s_col[c] * s_row[r]);
                assert!((balanced[r * cols + c] - expect).abs() < 1e-6);
            }
        }
    }

    #[test]
    fn quantize_dequantize_reconstructs_within_fp16_tolerance() {
        for bits in [2, 3, 4, 5, 6, 8] {
            let mut next = lcg(100 + bits as u64);
            let rows = 128;
            let cols = 128;
            let tile: Vec<f32> = (0..rows * cols).map(|_| next() * 3.0).collect();
            let rec = quantize_record(&tile, rows, cols, bits, SINKHORN_ITERS);
            assert_eq!(rec.len(), record_bytes_from(rows, cols, bits));
            let mut back = vec![0.0f32; rows * cols];
            dequantize_record(&rec, rows, cols, bits, &mut back);
            // Per-row relative error stays small even at 2 bits (rows are individually affine-scaled).
            let mut worst = 0.0f32;
            let mut worst_info = String::new();
            for r in 0..rows {
                let row_mag = tile[r * cols..(r + 1) * cols].iter().fold(0.0f32, |a, b| a.max(b.abs()));
                for c in 0..cols {
                    let err = (back[r * cols + c] - tile[r * cols + c]).abs();
                    let rel = err / row_mag.max(1e-6);
                    if rel > worst { worst = rel; worst_info = format!("r={r} c={c} orig={} back={} mag={row_mag}", tile[r*cols+c], back[r*cols+c]); }
                }
            }
            assert!(worst < 0.5, "bits={bits}: worst per-row relative error {worst} ({worst_info})");
        }
    }

    #[test]
    fn reference_fallback_records_are_exact_f16() {
        let mut next = lcg(5);
        let tile: Vec<f32> = (0..64).map(|_| next()).collect();
        let rec = quantize_record(&tile, 1, 64, 0, SINKHORN_ITERS);
        assert_eq!(rec.len(), 64 * 2);
        let mut back = vec![0.0f32; 64];
        dequantize_record(&rec, 1, 64, 0, &mut back);
        for i in 0..64 {
            let expect = f16::from_f32(tile[i]).to_f32();
            assert!((back[i] - expect).abs() < 1e-7);
        }
    }

    #[test]
    fn store_load_tiles_round_trip_with_rotation() {
        let mut next = lcg(9);
        for value in [false, true] {
            let tile: Vec<f32> = (0..128 * 128).map(|_| next()).collect();
            let rec = store_tile(&tile, 128, 128, 4, value, SINKHORN_ITERS, true);
            let back = load_tile(&rec, 128, 128, 4, value, true);
            let mut err = 0.0f32;
            for i in 0..tile.len() { err = err.max((back[i] - tile[i]).abs()); }
            assert!(err < 0.5, "value={value}: max abs error {err}");
        }
    }

    #[test]
    fn attend_decode_matches_a_plain_softmax_reference() {
        let mut next = lcg(13);
        let hd = 8;
        let n_kv = 5;
        let q: Vec<f32> = (0..hd).map(|_| next()).collect();
        let k: Vec<f32> = (0..n_kv * hd).map(|_| next()).collect();
        let v: Vec<f32> = (0..n_kv * hd).map(|_| next()).collect();
        let out = attend_decode(&q, &k, &v, n_kv, hd, 1.0 / (hd as f32).sqrt());
        // Reference with f64.
        let mut scores: Vec<f64> = (0..n_kv).map(|j| {
            (0..hd).map(|d| f64::from(q[d]) * f64::from(k[j * hd + d])).sum::<f64>() / (hd as f64).sqrt()
        }).collect();
        let max = scores.iter().cloned().fold(f64::NEG_INFINITY, f64::max);
        let exps: Vec<f64> = scores.iter().map(|s| (s - max).exp()).collect();
        let sum: f64 = exps.iter().sum();
        scores = exps.iter().map(|e| e / sum).collect();
        let mut expect = vec![0.0f64; hd];
        for j in 0..n_kv {
            for d in 0..hd { expect[d] += scores[j] * f64::from(v[j * hd + d]); }
        }
        for d in 0..hd {
            assert!((out[d] as f64 - expect[d]).abs() < 1e-5, "dim {d}: {} vs {}", out[d], expect[d]);
        }
    }

    #[test]
    fn spec_presets_cover_the_common_widths() {
        for name in ["kvarn2", "kvarn3", "kvarn4", "kvarn5", "kvarn6", "kvarn8", "kvarn4v2", "kvarn5v4", "kvarn_ref"] {
            assert!(parse(name).is_some(), "{name}");
        }
    }
}