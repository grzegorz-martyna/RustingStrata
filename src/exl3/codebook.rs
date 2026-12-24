//! Bit-exact procedural EXL3 codebooks (`EXL3_CODEBOOK_AND_FORMAT.md` §1).
//!
//! Codebook IDs: `0 = 3inst` (no marker tensor), `1 = mcg` (`.mcg` marker), `2 = mul1` (`.mul1` marker).
//! `3inst`/`mcg` sum two IEEE-754 binary16 lanes; `mul1` uses the exact fp16 constants from the reference
//! (`0x6400`, `0x1EEE`, `0xC931`) and the fp64 form is bit-identical over all 65,536 inputs.

use half::f16;

/// LOP3 mask clearing exponent bits 14..12 in both 16-bit lanes.
pub const LOP3_MASK: u32 = 0x8FFF_8FFF;
/// LOP3 XOR placing both lanes into the finite fp16 exponent range.
pub const LOP3_XOR: u32 = 0x3B60_3B60;
/// `3inst` multiplier.
pub const INST3_MULT: u32 = 89_226_354;
/// `3inst` addend.
pub const INST3_ADD: u32 = 64_248_484;
/// `mcg` multiplier.
pub const MCG_MULT: u32 = 0xCBAC_1FED;
/// `mul1` multiplier.
pub const MUL1_MULT: u32 = 0x83DC_D12D;
/// `mul1` fp16 bias `1024.0`; adding the byte sum yields exact fp16 `1024..=2044`.
pub const MUL1_ACC_BIAS: u16 = 0x6400;
/// `mul1` exact fp16 constant `1774 / 262144 = 0.00676727294921875`.
pub const MUL1_K_INV_H: u16 = 0x1EEE;
/// `mul1` exact fp16 constant `-1329 / 128 = -10.3828125`.
pub const MUL1_K_BIAS_H: u16 = 0xC931;
/// `mul1` exact fp32 reciprocal scale `1774 / 262144`.
pub const MUL1_K_INV: f32 = 0.006_767_273;
/// `mul1` fp32 residual `1024 * k_inv + k_bias - (-510 * k_inv)`.
pub const MUL1_K_RESID: f32 = -0.001_815_795_898_437_5;
/// Magic-bit constant `float(2^23)`.
pub const MAGIC_BITS: u32 = 0x4B00_0000;
/// `MAGIC_BITS` interpreted as float minus this gives the integer `byte_sum - 510`.
pub const MAGIC_BIAS: f32 = 8_389_118.0;
/// Scale of the int8 reconstruct path (`4 * 1774 / 262144`).
pub const RECON_INT8_SCALE_MUL1: f32 = 0.027_069_092;
/// Number of entries in a full procedural codebook.
pub const LUT_LEN: usize = 65_536;
/// Full fp16 LUT size in bytes.
pub const LUT_BYTES: usize = LUT_LEN * 2;

/// Procedural EXL3 codebook selected by marker tensor or manifest id.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum Codebook {
    /// `3inst` (id 0, no marker).
    Inst3,
    /// `mcg` (id 1, `.mcg` marker).
    Mcg,
    /// `mul1` (id 2, `.mul1` marker; required for half-integer rates).
    Mul1,
}

impl Codebook {
    pub const fn id(self) -> u8 {
        match self { Codebook::Inst3 => 0, Codebook::Mcg => 1, Codebook::Mul1 => 2 }
    }

    pub const fn name(self) -> &'static str {
        match self { Codebook::Inst3 => "3inst", Codebook::Mcg => "mcg", Codebook::Mul1 => "mul1" }
    }

    pub fn from_id(id: u8) -> Option<Self> {
        match id { 0 => Some(Codebook::Inst3), 1 => Some(Codebook::Mcg), 2 => Some(Codebook::Mul1), _ => None }
    }

    /// Parse a manifest codebook name (`3inst`, `mcg`, `mul1`); unknown names are rejected.
    pub fn parse(name: &str) -> Option<Self> {
        match name.trim().to_ascii_lowercase().as_str() {
            "3inst" | "inst3" | "0" => Some(Codebook::Inst3),
            "mcg" | "1" => Some(Codebook::Mcg),
            "mul1" | "2" => Some(Codebook::Mul1),
            _ => None,
        }
    }

    /// Marker tensors are mutually exclusive; absence of both selects `3inst`.
    pub fn from_markers(mcg: bool, mul1: bool) -> Result<Self, &'static str> {
        match (mcg, mul1) {
            (true, true) => Err("checkpoint has both .mcg and .mul1 marker tensors"),
            (true, false) => Ok(Codebook::Mcg),
            (false, true) => Ok(Codebook::Mul1),
            (false, false) => Ok(Codebook::Inst3),
        }
    }

    /// Kernel codebook-table index for an integer rate `1..=8`.
    pub fn table_index(self, bits: u8) -> Option<u8> {
        if !(1..=8).contains(&bits) { return None; }
        Some(match self { Codebook::Inst3 => 0, Codebook::Mcg => 8, Codebook::Mul1 => 16 } + bits - 1)
    }

    /// Kernel codebook-table index for half-integer rates (`1.5/2.5/3.5`) — `mul1` only.
    pub fn half_table_index(self, ka: u8) -> Option<u8> {
        if self != Codebook::Mul1 || !(1..=3).contains(&ka) { return None; }
        Some(24 + ka - 1)
    }

    /// Decode one 16-bit ring window to fp16.
    #[inline]
    pub fn decode(self, w: u16) -> f16 {
        decode(self, w)
    }

    /// Build the 65,536-entry fp16 lookup table (128 KiB).
    pub fn lut(self) -> Vec<f16> {
        lut(self)
    }
}

#[inline]
fn add_half(a: u16, b: u16) -> f16 {
    f16::from_bits(a) + f16::from_bits(b)
}

#[inline]
pub fn decode_3inst(w: u16) -> f16 {
    let x = (u32::from(w).wrapping_mul(INST3_MULT).wrapping_add(INST3_ADD) & LOP3_MASK) ^ LOP3_XOR;
    add_half((x & 0xFFFF) as u16, (x >> 16) as u16)
}

#[inline]
pub fn decode_mcg(w: u16) -> f16 {
    let x = (u32::from(w).wrapping_mul(MCG_MULT) & LOP3_MASK) ^ LOP3_XOR;
    add_half((x & 0xFFFF) as u16, (x >> 16) as u16)
}

#[inline]
fn mul1_byte_sum(w: u16) -> u32 {
    let x = u32::from(w).wrapping_mul(MUL1_MULT);
    (x & 0xFF) + ((x >> 8) & 0xFF) + ((x >> 16) & 0xFF) + (x >> 24)
}

#[inline]
pub fn decode_mul1(w: u16) -> f16 {
    let sum = mul1_byte_sum(w);
    let h = f16::from_bits(MUL1_ACC_BIAS + sum as u16);
    // The fp16 FMA form and this fp64 form are bit-identical for all 65,536 inputs.
    f16::from_f64(h.to_f64() * (1774.0 / 262144.0) + (-1329.0 / 128.0))
}

#[inline]
pub fn decode(cb: Codebook, w: u16) -> f16 {
    match cb {
        Codebook::Inst3 => decode_3inst(w),
        Codebook::Mcg => decode_mcg(w),
        Codebook::Mul1 => decode_mul1(w),
    }
}

pub fn lut(cb: Codebook) -> Vec<f16> {
    (0..LUT_LEN).map(|w| decode(cb, w as u16)).collect()
}

/// Raw fp16 magic-bit form for `mul1` (CUDA/fast path helper): exact `1024.0 + byte_sum`.
#[inline]
pub fn mul1_raw_f16(w: u16) -> f16 {
    f16::from_bits(MUL1_ACC_BIAS + mul1_byte_sum(w) as u16)
}

/// fp32 magic-bit decode of `mul1`: `(byte_sum - 510) * k_inv + k_resid`.
#[inline]
pub fn mul1_f32_magic(w: u16) -> f32 {
    let sum = mul1_byte_sum(w);
    (sum as f32 - 510.0) * MUL1_K_INV + MUL1_K_RESID
}

/// `mul1 -> int8` q value with the reference arithmetic shift (no clipping needed over 0..=65535).
#[inline]
pub fn mul1_int8(w: u16) -> i8 {
    ((mul1_byte_sum(w) as i32 - 509) >> 2) as i8
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn constants_match_the_reference_hex_patterns() {
        assert_eq!(f16::from_bits(MUL1_ACC_BIAS).to_f32(), 1024.0);
        assert_eq!(f16::from_bits(MUL1_K_INV_H).to_f64(), 1774.0 / 262_144.0);
        assert_eq!(f16::from_bits(MUL1_K_BIAS_H).to_f64(), -1329.0 / 128.0);
        assert_eq!(f32::from_bits(MAGIC_BITS), 8_388_608.0);
        assert_eq!(LOP3_MASK, 0x8FFF_8FFF);
        assert_eq!(LOP3_XOR, 0x3B60_3B60);
    }

    #[test]
    fn marker_selection_and_ids() {
        assert_eq!(Codebook::from_markers(false, false).unwrap(), Codebook::Inst3);
        assert_eq!(Codebook::from_markers(true, false).unwrap(), Codebook::Mcg);
        assert_eq!(Codebook::from_markers(false, true).unwrap(), Codebook::Mul1);
        assert!(Codebook::from_markers(true, true).is_err());
        for cb in [Codebook::Inst3, Codebook::Mcg, Codebook::Mul1] {
            assert_eq!(Codebook::from_id(cb.id()), Some(cb));
            assert_eq!(Codebook::parse(cb.name()), Some(cb));
        }
        assert_eq!(Codebook::Inst3.table_index(4), Some(3));
        assert_eq!(Codebook::Mcg.table_index(8), Some(15));
        assert_eq!(Codebook::Mul1.table_index(1), Some(16));
        assert_eq!(Codebook::Mul1.half_table_index(1), Some(24));
        assert_eq!(Codebook::Mul1.half_table_index(3), Some(26));
        assert_eq!(Codebook::Inst3.half_table_index(1), None);
    }

    #[test]
    fn decode_paths_are_finite_and_deterministic() {
        for cb in [Codebook::Inst3, Codebook::Mcg, Codebook::Mul1] {
            let table = cb.lut();
            assert_eq!(table.len(), LUT_LEN);
            for w in (0..LUT_LEN).step_by(257) {
                let d = cb.decode(w as u16);
                assert_eq!(d.to_bits(), table[w].to_bits());
                assert!(d.is_finite(), "{} {w} -> {d}", cb.name());
            }
        }
    }

    #[test]
    fn mul1_fp16_form_matches_all_inputs_and_int8_range() {
        for w in 0..=u16::MAX {
            let x = u32::from(w).wrapping_mul(MUL1_MULT);
            let sum = ((x & 0xFF) + ((x >> 8) & 0xFF) + ((x >> 16) & 0xFF) + (x >> 24)) as u16;
            let h = f16::from_bits(MUL1_ACC_BIAS + sum);
            let reference = f16::from_f64(h.to_f64() * (1774.0 / 262144.0) + (-1329.0 / 128.0));
            assert_eq!(decode_mul1(w).to_bits(), reference.to_bits(), "w={w}");
            let q = mul1_int8(w);
            assert!((-128..=127).contains(&q));
            let magic = (f32::from_bits(MAGIC_BITS) + (sum as f32) - MAGIC_BIAS) * MUL1_K_INV + MUL1_K_RESID;
            assert!((mul1_f32_magic(w) - magic).abs() < 1e-6);
        }
    }
}
