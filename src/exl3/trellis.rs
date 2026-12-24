//! EXL3 trellis geometry: `tensor_core_perm`, MSB-first tail-biting ring packing/unpacking, `H_128` transforms and
//! reference reconstruction / fused forward math (`EXL3_CODEBOOK_AND_FORMAT.md` §3–§4, `EXL3_HADAMARD.md`).

use crate::exl3::codebook::{decode, Codebook};
use crate::exl3::format::KRate;
use anyhow::{bail, Result};

/// Fractional-bit mask for half-integer rates (`1.5/2.5/3.5`): even ring positions get `KA`, odd get `KA+1`.
pub const HALF_RATE_MASK: u32 = 0xAAAA;
/// Normalized `H_128` scale factor `1 / sqrt(128)`.
pub const INV_SQRT_128: f32 = 0.088_388_35;
/// `H_128` normalized scale as an exact f32 literal (bits `0x3db504f3`).
pub const INV_SQRT_128_EXACT: f32 = 0.088_388_347_648_318_45;

/// Ring position -> row-major 16x16 index matching `mma.m16n8k16` operand-B lane layout.
pub fn tensor_core_perm() -> [u8; 256] {
    let mut perm = [0u8; 256];
    for i in 0..256usize {
        let t = i >> 3;
        let j = i & 7;
        let r0 = (t & 3) * 2;
        let c0 = t >> 2;
        let r = r0 + (j & 1) + if (j & 2) != 0 { 8 } else { 0 };
        let c = c0 + if (j & 4) != 0 { 8 } else { 0 };
        perm[i] = (r * 16 + c) as u8;
    }
    perm
}

/// Inverse permutation: row-major 16x16 index -> ring position.
pub fn tensor_core_perm_inverse() -> [u8; 256] {
    let perm = tensor_core_perm();
    let mut inv = [0u8; 256];
    for (i, &p) in perm.iter().enumerate() {
        inv[p as usize] = i as u8;
    }
    inv
}

#[inline]
fn frac_d(i: usize, rate: KRate) -> usize {
    let base = usize::from(rate.bits);
    if rate.half {
        base + (((HALF_RATE_MASK >> (i & 15)) & 1) as usize)
    } else {
        base
    }
}

/// Bits in one 16x16 tile's ring (also the number of `u16` words stored in the trellis last dimension).
pub fn tile_bits(rate: KRate) -> usize {
    rate.words_per_tile()
}

/// Unpack the 256 16-bit windows of one 16x16 tile from its little-endian `u16` trellis words.
/// Input `words` must have [`KRate::words_per_tile`] entries (raw `int16` bit patterns).
pub fn unpack_windows_u16(words: &[u16], rate: KRate) -> Result<[u16; 256]> {
    let expected = rate.words_per_tile();
    if words.len() != expected {
        bail!("trellis tile has {} u16 words, rate {} expects {expected}", words.len(), rate.as_f32());
    }
    if KRate::new(rate.bits, rate.half) != Some(rate) {
        bail!("invalid EXL3 rate {}+{}", rate.bits, if rate.half { 0.5 } else { 0.0 });
    }
    if expected % 2 != 0 {
        bail!("tile ring bits {expected} is not a whole number of u32 words");
    }
    let nw = expected / 2;
    let mut ring = Vec::with_capacity(nw);
    for w in 0..nw {
        let lo = u32::from(words[2 * w]);
        let hi = u32::from(words[2 * w + 1]);
        ring.push(lo | (hi << 16));
    }
    let r_bits = (expected * 16) as u32;
    let mut out = [0u16; 256];
    let mut s = 0usize;
    for (i, slot) in out.iter_mut().enumerate() {
        s += frac_d(i, rate);
        let start = ((s as i64 - 16).rem_euclid(r_bits as i64)) as usize;
        let wi = start >> 5;
        let o = start & 31;
        let v = (u64::from(ring[wi]) << 32) | u64::from(ring[(wi + 1) % nw]);
        *slot = ((v >> (48 - o)) & 0xFFFF) as u16;
    }
    Ok(out)
}

/// Pack 256 16-bit windows into the little-endian `u16` trellis words (MSB-first ring layout). Only the low
/// `D(i)` bits of each window are written; high overlap bits are ignored, matching the reference packer.
pub fn pack_windows_u16(windows: &[u16; 256], rate: KRate) -> Result<Vec<u16>> {
    if KRate::new(rate.bits, rate.half) != Some(rate) {
        bail!("invalid EXL3 rate {}+{}", rate.bits, if rate.half { 0.5 } else { 0.0 });
    }
    let bpb = rate.words_per_tile();
    if bpb % 2 != 0 {
        bail!("tile ring bits {bpb} is not a whole number of u32 words");
    }
    let nw = bpb / 2;
    let mut ring = vec![0u32; nw];
    let mut pos = 0usize;
    for (i, &window) in windows.iter().enumerate() {
        let d = frac_d(i, rate);
        let mask = if d >= 16 { 0xFFFFu32 } else { (1u32 << d) - 1 };
        let v = u32::from(window) & mask;
        for b in (0..d).rev() {
            if (v >> b) & 1 == 1 {
                ring[pos >> 5] |= 1u32 << (31 - (pos & 31));
            }
            pos += 1;
        }
    }
    let mut out = vec![0u16; bpb];
    for (w, &word) in ring.iter().enumerate() {
        out[2 * w] = word as u16;
        out[2 * w + 1] = (word >> 16) as u16;
    }
    Ok(out)
}

/// Normalized Sylvester Walsh-Hadamard `H_128` applied independently to every contiguous 128-element chunk.
/// `H_128` is symmetric and self-inverse; each chunk is scaled by `1/sqrt(128)`.
pub fn hadamard_128(data: &mut [f32]) -> Result<()> {
    if data.len() % 128 != 0 {
        bail!("H_128 input length {} is not a multiple of 128", data.len());
    }
    for chunk in data.chunks_exact_mut(128) {
        hadamard_chunk(chunk);
    }
    Ok(())
}

fn hadamard_chunk(x: &mut [f32]) {
    debug_assert_eq!(x.len(), 128);
    let n = 128usize;
    let mut h = 1usize;
    while h < n {
        let mut base = 0;
        while base < n {
            for j in 0..h {
                let a = x[base + j];
                let b = x[base + j + h];
                x[base + j] = a + b;
                x[base + j + h] = a - b;
            }
            base += 2 * h;
        }
        h *= 2;
    }
    for v in x.iter_mut() {
        *v *= INV_SQRT_128_EXACT;
    }
}

/// Apply `H_128` along the row dimension of a row-major `[rows, cols]` matrix (each column is transformed in
/// 128-row blocks). `rows` must be a multiple of 128.
fn hadamard_along_rows(data: &mut [f32], rows: usize, cols: usize) -> Result<()> {
    if rows % 128 != 0 {
        bail!("H_128 along k requires k {rows} to be a multiple of 128");
    }
    if data.len() != rows * cols {
        bail!("matrix shape {rows}x{cols} does not match {} elements", data.len());
    }
    let mut buf = [0.0f32; 128];
    for rb in (0..rows).step_by(128) {
        for c in 0..cols {
            for i in 0..128 {
                buf[i] = data[(rb + i) * cols + c];
            }
            hadamard_chunk(&mut buf);
            for i in 0..128 {
                data[(rb + i) * cols + c] = buf[i];
            }
        }
    }
    Ok(())
}

/// Apply `H_128` along the column dimension of a row-major `[rows, cols]` matrix (each row is transformed in
/// 128-column blocks). `cols` must be a multiple of 128.
fn hadamard_along_cols(data: &mut [f32], rows: usize, cols: usize) -> Result<()> {
    if cols % 128 != 0 {
        bail!("H_128 along n requires n {cols} to be a multiple of 128");
    }
    if data.len() != rows * cols {
        bail!("matrix shape {rows}x{cols} does not match {} elements", data.len());
    }
    for r in 0..rows {
        hadamard_128(&mut data[r * cols..(r + 1) * cols])?;
    }
    Ok(())
}

/// Borrowed view of a `trellis` tensor: `(k/16, n/16, 16*K)` int16 values, last dim in little-endian `u16` words.
#[derive(Clone, Copy, Debug)]
pub struct TrellisView<'a> {
    pub tiles_k: usize,
    pub tiles_n: usize,
    pub words_per_tile: usize,
    pub data: &'a [i16],
}

impl<'a> TrellisView<'a> {
    pub fn new(shape: &[usize], data: &'a [i16]) -> Result<Self> {
        if shape.len() != 3 {
            bail!("trellis must be 3-D (k/16, n/16, 16*K), got shape {shape:?}");
        }
        let (tiles_k, tiles_n, words) = (shape[0], shape[1], shape[2]);
        let want = tiles_k.checked_mul(tiles_n).and_then(|v| v.checked_mul(words))
            .ok_or_else(|| anyhow::anyhow!("trellis shape overflow"))?;
        if data.len() != want {
            bail!("trellis data has {} values, shape {shape:?} needs {want}", data.len());
        }
        Ok(Self { tiles_k, tiles_n, words_per_tile: words, data })
    }

    pub fn k(&self) -> usize { self.tiles_k * 16 }
    pub fn n(&self) -> usize { self.tiles_n * 16 }

    pub fn tile_words_i16(&self, tr: usize, tc: usize) -> &'a [i16] {
        let idx = (tr * self.tiles_n + tc) * self.words_per_tile;
        &self.data[idx..idx + self.words_per_tile]
    }
}

/// Reconstruct the dense original-basis weight `W[k, n]` (f32): decode tiles -> `H_128` left/right ->
/// `diag(suh) * ... * diag(svh)`. Bias is an output epilogue and is not folded into `W`.
pub fn reconstruct_exl3(
    view: &TrellisView,
    suh: &[f32],
    svh: &[f32],
    cb: Codebook,
    rate: KRate,
) -> Result<Vec<f32>> {
    if rate.words_per_tile() != view.words_per_tile {
        bail!("trellis last dim {} does not match rate {} ({} words)", view.words_per_tile, rate.as_f32(), rate.words_per_tile());
    }
    rate.require_codebook(cb)?;
    let k = view.k();
    let n = view.n();
    if suh.len() != k { bail!("suh has {} values, expected k={k}", suh.len()); }
    if svh.len() != n { bail!("svh has {} values, expected n={n}", svh.len()); }
    if k % 128 != 0 { bail!("EXL3 reconstruction requires k {k} % 128 == 0"); }
    if n % 128 != 0 { bail!("EXL3 reconstruction requires n {n} % 128 == 0"); }

    let perm = tensor_core_perm();
    let mut w = vec![0.0f32; k * n];
    let mut words = vec![0u16; view.words_per_tile];
    for tr in 0..view.tiles_k {
        for tc in 0..view.tiles_n {
            let raw = view.tile_words_i16(tr, tc);
            for (dst, &src) in words.iter_mut().zip(raw.iter()) {
                *dst = src as u16;
            }
            let windows = unpack_windows_u16(&words, rate)?;
            for i in 0..256 {
                let pos = perm[i] as usize;
                let row = tr * 16 + pos / 16;
                let col = tc * 16 + pos % 16;
                w[row * n + col] = decode(cb, windows[i]).to_f32();
            }
        }
    }
    hadamard_along_rows(&mut w, k, n)?;
    hadamard_along_cols(&mut w, k, n)?;
    for r in 0..k {
        let sr = suh[r];
        if sr == 1.0 { continue; }
        for c in 0..n { w[r * n + c] *= sr; }
    }
    for r in 0..k {
        let base = r * n;
        for c in 0..n { w[base + c] *= svh[c]; }
    }
    Ok(w)
}

/// Reference CPU forward pass: `y[M, n] = x[M, k] * W` with EXL3 fused math, without materializing `W`:
/// `x_rot = H_128(x * suh)`, accumulate `x_rot * W_hat` by decoding tiles on the fly, then
/// `y = H_128(y_rot) * svh (+ bias)`. Requires `k % 128 == 0` and `n % 128 == 0`.
pub fn forward_cpu(
    x: &[f32],
    m: usize,
    view: &TrellisView,
    suh: &[f32],
    svh: &[f32],
    bias: Option<&[f32]>,
    cb: Codebook,
    rate: KRate,
) -> Result<Vec<f32>> {
    if rate.words_per_tile() != view.words_per_tile {
        bail!("trellis last dim {} does not match rate {} ({} words)", view.words_per_tile, rate.as_f32(), rate.words_per_tile());
    }
    rate.require_codebook(cb)?;
    let k = view.k();
    let n = view.n();
    if k % 128 != 0 { bail!("EXL3 forward requires k {k} % 128 == 0"); }
    if n % 128 != 0 { bail!("EXL3 forward requires n {n} % 128 == 0"); }
    if x.len() != m * k { bail!("x has {} values, expected {m}x{k}", x.len()); }
    if suh.len() != k { bail!("suh has {} values, expected k={k}", suh.len()); }
    if svh.len() != n { bail!("svh has {} values, expected n={n}", svh.len()); }
    if let Some(b) = bias { if b.len() != n { bail!("bias has {} values, expected n={n}", b.len()); } }

    let mut x_rot = vec![0.0f32; m * k];
    for r in 0..m {
        for j in 0..k { x_rot[r * k + j] = x[r * k + j] * suh[j]; }
    }
    hadamard_along_cols(&mut x_rot, m, k)?;

    let perm = tensor_core_perm();
    let mut y = vec![0.0f32; m * n];
    let mut words = vec![0u16; view.words_per_tile];
    for tr in 0..view.tiles_k {
        for tc in 0..view.tiles_n {
            let raw = view.tile_words_i16(tr, tc);
            for (dst, &src) in words.iter_mut().zip(raw.iter()) { *dst = src as u16; }
            let windows = unpack_windows_u16(&words, rate)?;
            for i in 0..256 {
                let pos = perm[i] as usize;
                let row_in = tr * 16 + pos / 16;
                let col_out = tc * 16 + pos % 16;
                let wv = decode(cb, windows[i]).to_f32();
                if wv == 0.0 { continue; }
                for b in 0..m {
                    y[b * n + col_out] += x_rot[b * k + row_in] * wv;
                }
            }
        }
    }
    hadamard_along_cols(&mut y, m, n)?;
    for b in 0..m {
        let base = b * n;
        for col in 0..n { y[base + col] *= svh[col]; }
        if let Some(bias) = bias {
            for col in 0..n { y[base + col] += bias[col]; }
        }
    }
    Ok(y)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn tensor_core_perm_is_a_bijection_with_known_entries() {
        let p = tensor_core_perm();
        let inv = tensor_core_perm_inverse();
        let mut seen = [false; 256];
        for i in 0..256 {
            assert!(!seen[p[i] as usize], "duplicate {}", p[i]);
            seen[p[i] as usize] = true;
            assert_eq!(inv[p[i] as usize] as usize, i);
        }
        // i=0: lane 0, j=0 -> r=0, c=0; i=1: j=1 -> r=1,c=0 -> row-major 16.
        assert_eq!(p[0], 0);
        assert_eq!(p[1], 16);
        // i=8: t=1, j=0 -> r0=2,c0=0 -> 32.
        assert_eq!(p[8], 32);
        // i=7 (t=0, j=7): r=1+8=9, c=0+8=8 -> 152.
        assert_eq!(p[7], 152);
    }

    #[test]
    fn ring_packing_round_trips_all_rates() {
        let mut state = 0x1234_5678_9abc_def0u64;
        let mut next = move || {
            state ^= state << 13; state ^= state >> 7; state ^= state << 17; state as u64
        };
        let rates: Vec<KRate> = (1..=8).map(|k| KRate::new(k, false).unwrap())
            .chain((1..=3).map(|k| KRate::new(k, true).unwrap())).collect();
        for rate in rates {
            let words = rate.words_per_tile();
            assert_eq!(tile_bits(rate), words);
            assert_eq!(words % 2, 0);
            let mut windows = [0u16; 256];
            for w in windows.iter_mut() { *w = next() as u16; }
            let packed = pack_windows_u16(&windows, rate).unwrap();
            assert_eq!(packed.len(), words);
            let unpacked = unpack_windows_u16(&packed, rate).unwrap();
            for i in 0..256 {
                let d = frac_d(i, rate);
                let mask = if d >= 16 { 0xFFFF } else { (1u16 << d) - 1 };
                assert_eq!(unpacked[i] & mask, windows[i] & mask, "rate {} i {i}", rate.as_f32());
            }
            // Repacking unpacked windows reproduces the exact packed ring (overlap bits are consistent).
            let repacked = pack_windows_u16(&unpacked, rate).unwrap();
            assert_eq!(repacked, packed, "rate {}", rate.as_f32());
            // A raw word stream with random bits round-trips through unpack -> pack only if it is a valid ring;
            // any ring built by pack must unpack to the same 256 windows.
            let words_again = pack_windows_u16(&unpacked, rate).unwrap();
            assert_eq!(unpack_windows_u16(&words_again, rate).unwrap(), unpacked);
        }
        // Wrong word count and invalid rate are rejected.
        assert!(unpack_windows_u16(&[0u16; 3], KRate::new(4, false).unwrap()).is_err());
        assert!(pack_windows_u16(&[0u16; 256], KRate { bits: 4, half: true }).is_err());
    }

    #[test]
    fn half_rate_alternates_bits_per_position() {
        let rate = KRate::new(1, true).unwrap();
        let d: Vec<usize> = (0..16).map(|i| frac_d(i, rate)).collect();
        assert_eq!(d, vec![1, 2, 1, 2, 1, 2, 1, 2, 1, 2, 1, 2, 1, 2, 1, 2]);
        assert_eq!(rate.words_per_tile(), 24);
    }

    #[test]
    fn hadamard_128_is_normalized_and_self_inverse() {
        let mut state = 9u64;
        let mut next = || { state = state.wrapping_mul(6364136223846793005).wrapping_add(1); ((state >> 11) as f32 / (1u64 << 53) as f32) * 2.0 - 1.0 };
        let x: Vec<f32> = (0..256).map(|_| next()).collect();
        let norm: f32 = x.iter().map(|v| v * v).sum();
        let mut y = x.clone();
        hadamard_128(&mut y).unwrap();
        let norm_y: f32 = y.iter().map(|v| v * v).sum();
        assert!((norm_y - norm).abs() < 1e-4, "{norm_y} vs {norm}");
        hadamard_128(&mut y).unwrap();
        for i in 0..x.len() { assert!((y[i] - x[i]).abs() < 1e-4); }
        assert!(hadamard_128(&mut [0.0f32; 127]).is_err());
    }

    fn random_trellis(rate: KRate, tiles_k: usize, tiles_n: usize, seed: u64) -> Vec<i16> {
        let mut s = seed;
        (0..tiles_k * tiles_n * rate.words_per_tile()).map(|_| {
            s ^= s << 13; s ^= s >> 7; s ^= s << 17; s as i16
        }).collect()
    }

    #[test]
    fn reconstruction_and_fused_forward_agree() {
        for &(rate, cb) in &[
            (KRate::new(4, false).unwrap(), Codebook::Mul1),
            (KRate::new(3, true).unwrap(), Codebook::Mul1),
        ] {
            let (tk, tn) = (2usize, 2usize); // k=32? not multiple 128; use 8x8 tiles for k=n=128
            let _ = (tk, tn);
            let (tk, tn) = (8usize, 8usize);
            let data = random_trellis(rate, tk, tn, 0xABC + rate.x2() as u64);
            let shape = [tk, tn, rate.words_per_tile()];
            let view = TrellisView::new(&shape, &data).unwrap();
            let k = view.k();
            let n = view.n();
            let suh: Vec<f32> = (0..k).map(|i| 1.0 + (i % 7) as f32 * 0.01).collect();
            let svh: Vec<f32> = (0..n).map(|i| 0.9 + (i % 5) as f32 * 0.02).collect();
            let bias: Vec<f32> = (0..n).map(|i| (i as f32 * 0.001) - 0.05).collect();
            let w = reconstruct_exl3(&view, &suh, &svh, cb, rate).unwrap();
            assert_eq!(w.len(), k * n);
            // Dense reference y = x @ W.
            let (m, k_in) = (3usize, k);
            let mut s = 77u64;
            let x: Vec<f32> = (0..m * k_in).map(|_| { s = s.wrapping_mul(2862933555777941757).wrapping_add(3037000493); ((s >> 33) as f32 / (1u64 << 31) as f32) - 1.0 }).collect();
            let mut dense = vec![0.0f32; m * n];
            for r in 0..m {
                for c in 0..n {
                    let mut acc = 0.0f64;
                    for j in 0..k_in { acc += f64::from(x[r * k_in + j]) * f64::from(w[j * n + c]); }
                    dense[r * n + c] = acc as f32 + bias[c];
                }
            }
            let fused = forward_cpu(&x, m, &view, &suh, &svh, Some(&bias), cb, rate).unwrap();
            let mut max_diff = 0.0f32;
            for i in 0..dense.len() { max_diff = max_diff.max((dense[i] - fused[i]).abs()); }
            assert!(max_diff < 2e-3, "rate {} fused vs dense max diff {max_diff}", rate.as_f32());

            // Bias adds to every row, and m=1 works without materializing W.
            let fused1 = forward_cpu(&x[..k_in], 1, &view, &suh, &svh, Some(&bias), cb, rate).unwrap();
            for c in 0..n { assert!((fused1[c] - fused[c]).abs() < 1e-6); }
        }
    }

    #[test]
    fn reconstruction_rejects_bad_shapes_and_rate_codebook_pairs() {
        let rate = KRate::new(4, false).unwrap();
        let data = vec![0i16; 8 * 8 * rate.words_per_tile()];
        let view = TrellisView::new(&[8, 8, rate.words_per_tile()], &data).unwrap();
        let suh = vec![1.0f32; 128];
        let svh = vec![1.0f32; 128];
        assert!(reconstruct_exl3(&view, &suh, &svh, Codebook::Mul1, rate).is_ok());
        let half = KRate::new(3, true).unwrap();
        assert!(reconstruct_exl3(&view, &suh, &svh, Codebook::Mul1, half).is_err());
        // Wrong suh length.
        assert!(reconstruct_exl3(&view, &suh[..127], &svh, Codebook::Mul1, rate).is_err());
        // k not a multiple of 128.
        let small = vec![0i16; 4 * 8 * rate.words_per_tile()];
        let view_small = TrellisView::new(&[4, 8, rate.words_per_tile()], &small).unwrap();
        assert!(reconstruct_exl3(&view_small, &vec![1.0; 64], &svh, Codebook::Mul1, rate).is_err());
    }
}
