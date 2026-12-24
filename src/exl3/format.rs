//! Standardized EXL3 manifest / quantization-config parsing and ragged mixed-K / half-bit MoE descriptors.
//!
//! Accepted files:
//! - `quantization_config.json` (object), or `config.json` with a `quantization_config` object (or relative path).
//! - Tensor records come from `tensor_storage` (`stored_tensors`, `quant_format`, `bits_per_weight`, marker
//!   multipliers) when present; actual tensor shapes/markers in safetensors remain authoritative.
//! - Optional ragged expert metadata under `exl3_kfc` / `kfc` / `ragged_experts`: an array of entries with
//!   `[expert_ptr, k_rate, codebook_id, shape_stride]` (JSON arrays use the binary table's `k_rate` in half-bit
//!   units, i.e. `2 * K`; JSON objects accept `k_rate` in bits, e.g. `4` or `1.5`, or `k_rate_x2`).

use crate::exl3::codebook::Codebook;
use crate::exl3::safetensors::TensorStore;
use anyhow::{bail, Context, Result};
use serde_json::Value;
use std::collections::BTreeMap;
use std::path::{Path, PathBuf};

/// Trellis rate per weight: integer `1..=8`, or half-integer `1.5/2.5/3.5` (`mul1` only).
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct KRate {
    /// Integer rate, or the floor `KA` of a half-integer rate.
    pub bits: u8,
    /// `true` for `KA + 0.5` (alternating `KA` / `KA+1` bits per ring position).
    pub half: bool,
}

impl KRate {
    pub fn new(bits: u8, half: bool) -> Option<Self> {
        if half {
            if (1..=3).contains(&bits) { Some(Self { bits, half: true }) } else { None }
        } else if (1..=8).contains(&bits) {
            Some(Self { bits, half: false })
        } else {
            None
        }
    }

    pub fn from_f32(k: f32) -> Option<Self> {
        let twice = k * 2.0;
        if !twice.is_finite() || (twice - twice.round()).abs() > 1e-4 {
            return None;
        }
        let x2 = twice.round() as u32;
        Self::from_x2(x2)
    }

    /// Half-bit units: `2 * K` (`1.5 -> 3`, `4 -> 8`). This is the `k_rate` field of the ragged table.
    pub fn x2(self) -> u32 {
        u32::from(self.bits) * 2 + u32::from(self.half)
    }

    pub fn from_x2(x2: u32) -> Option<Self> {
        if x2 == 0 { return None; }
        Self::new((x2 / 2) as u8, x2 % 2 == 1)
    }

    pub fn as_f32(self) -> f32 {
        f32::from(self.bits) + if self.half { 0.5 } else { 0.0 }
    }

    /// `trellis` last dimension / number of little-endian `u16` words per tile: `16*K` (or `16*KA+8`).
    pub fn words_per_tile(self) -> usize {
        16 * usize::from(self.bits) + if self.half { 8 } else { 0 }
    }

    /// Number of little-endian `u32` ring words per tile (`words_per_tile / 2`).
    pub fn ring_u32_words(self) -> usize {
        self.words_per_tile() / 2
    }

    /// Derive the rate from a trellis tensor's last dimension, validating codebook compatibility.
    pub fn from_trellis_last_dim(dim: usize, cb: Codebook) -> Result<Self> {
        if dim == 0 {
            bail!("trellis last dimension is zero (K = 0 is invalid)");
        }
        match dim % 16 {
            0 => {
                let bits = dim / 16;
                let rate = KRate::new(bits as u8, false)
                    .filter(|_| bits <= 8)
                    .ok_or_else(|| anyhow::anyhow!("trellis last dimension {dim} gives unsupported integer rate {}", dim as f32 / 16.0))?;
                Ok(rate)
            }
            8 => {
                if cb != Codebook::Mul1 {
                    bail!("half-integer trellis rate (last dim {dim}) requires the mul1 codebook");
                }
                let ka = (dim - 8) / 16;
                let rate = KRate::new(ka as u8, true)
                    .ok_or_else(|| anyhow::anyhow!("trellis last dimension {dim} gives unsupported half-integer rate"))?;
                Ok(rate)
            }
            _ => bail!("trellis last dimension {dim} is not 16*K for integer or half-integer K"),
        }
    }

    pub fn require_codebook(self, cb: Codebook) -> Result<()> {
        if self.half && cb != Codebook::Mul1 {
            bail!("half-integer rate {} requires mul1, got {}", self.as_f32(), cb.name());
        }
        Ok(())
    }
}

/// One row of the ragged expert metadata table `[expert_ptr, k_rate, codebook_id, shape_stride]`.
/// `k_rate` is stored in half-bit units (`KRate::x2`), avoiding a per-expert float and allowing half-bit rates.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct ExpertEntry {
    pub expert_ptr: u32,
    pub k_rate: u32,
    pub codebook_id: u32,
    pub shape_stride: u32,
}

impl ExpertEntry {
    pub fn new(expert_ptr: u32, rate: KRate, codebook: Codebook, shape_stride: u32) -> Self {
        Self { expert_ptr, k_rate: rate.x2(), codebook_id: u32::from(codebook.id()), shape_stride }
    }

    pub fn from_raw(raw: [u32; 4]) -> Result<Self> {
        let e = Self { expert_ptr: raw[0], k_rate: raw[1], codebook_id: raw[2], shape_stride: raw[3] };
        e.rate()?;
        e.codebook()?;
        Ok(e)
    }

    pub fn raw(self) -> [u32; 4] {
        [self.expert_ptr, self.k_rate, self.codebook_id, self.shape_stride]
    }

    pub fn rate(self) -> Result<KRate> {
        KRate::from_x2(self.k_rate).ok_or_else(|| anyhow::anyhow!("expert_ptr {}: invalid k_rate {}", self.expert_ptr, self.k_rate))
    }

    pub fn codebook(self) -> Result<Codebook> {
        Codebook::from_id(self.codebook_id as u8)
            .ok_or_else(|| anyhow::anyhow!("expert_ptr {}: invalid codebook_id {}", self.expert_ptr, self.codebook_id))
    }

    pub fn validate(self) -> Result<()> {
        let rate = self.rate()?;
        let cb = self.codebook()?;
        rate.require_codebook(cb)?;
        if self.shape_stride == 0 {
            bail!("expert_ptr {}: shape_stride must be > 0", self.expert_ptr);
        }
        Ok(())
    }
}

/// Ragged per-expert table: entries keep their own K rate/codebook/stride; nothing is padded to the widest K.
#[derive(Clone, Debug, Default)]
pub struct RaggedExperts {
    entries: Vec<ExpertEntry>,
}

impl RaggedExperts {
    pub fn from_entries(entries: Vec<ExpertEntry>) -> Result<Self> {
        if entries.is_empty() { bail!("ragged expert table is empty"); }
        for e in &entries { e.validate()?; }
        // Pointers are offsets into the expert payload; check non-decreasing only when they look like offsets.
        for w in entries.windows(2) {
            if w[1].expert_ptr < w[0].expert_ptr {
                bail!("ragged expert table pointers are not non-decreasing ({} then {})", w[0].expert_ptr, w[1].expert_ptr);
            }
        }
        Ok(Self { entries })
    }

    pub fn from_raw_table(rows: &[[u32; 4]]) -> Result<Self> {
        let entries = rows.iter().map(|&r| ExpertEntry::from_raw(r)).collect::<Result<Vec<_>>>()?;
        Self::from_entries(entries)
    }

    /// Parse a JSON array of objects (rates in bits) or raw arrays (`k_rate` in half-bit units).
    pub fn from_json(value: &Value) -> Result<Self> {
        let arr = value.as_array().ok_or_else(|| anyhow::anyhow!("ragged expert table must be a JSON array"))?;
        let mut entries = Vec::with_capacity(arr.len());
        for (i, v) in arr.iter().enumerate() {
            if let Some(row) = v.as_array() {
                if row.len() != 4 { bail!("ragged expert row {i}: expected 4 values"); }
                let raw = [
                    row[0].as_u64().ok_or_else(|| anyhow::anyhow!("row {i}: bad expert_ptr"))? as u32,
                    row[1].as_u64().ok_or_else(|| anyhow::anyhow!("row {i}: bad k_rate"))? as u32,
                    row[2].as_u64().ok_or_else(|| anyhow::anyhow!("row {i}: bad codebook_id"))? as u32,
                    row[3].as_u64().ok_or_else(|| anyhow::anyhow!("row {i}: bad shape_stride"))? as u32,
                ];
                entries.push(ExpertEntry::from_raw(raw)?);
                continue;
            }
            let o = v.as_object().ok_or_else(|| anyhow::anyhow!("ragged expert row {i}: expected object or array"))?;
            let ptr = o.get("expert_ptr").and_then(Value::as_u64)
                .ok_or_else(|| anyhow::anyhow!("row {i}: missing expert_ptr"))? as u32;
            let rate = if let Some(x2) = o.get("k_rate_x2").and_then(Value::as_u64) {
                KRate::from_x2(x2 as u32).ok_or_else(|| anyhow::anyhow!("row {i}: invalid k_rate_x2 {x2}"))?
            } else if let Some(v) = o.get("k_rate") {
                parse_rate_json(v).ok_or_else(|| anyhow::anyhow!("row {i}: invalid k_rate {v}"))?
            } else {
                bail!("row {i}: missing k_rate");
            };
            let cb = match o.get("codebook_id") {
                Some(Value::Number(n)) => Codebook::from_id(n.as_u64().unwrap_or(99) as u8),
                Some(Value::String(s)) => Codebook::parse(s),
                _ => None,
            }.ok_or_else(|| anyhow::anyhow!("row {i}: invalid codebook_id"))?;
            let stride = o.get("shape_stride").and_then(Value::as_u64)
                .ok_or_else(|| anyhow::anyhow!("row {i}: missing shape_stride"))? as u32;
            entries.push(ExpertEntry::new(ptr, rate, cb, stride));
        }
        Self::from_entries(entries)
    }

    pub fn entries(&self) -> &[ExpertEntry] { &self.entries }
    pub fn len(&self) -> usize { self.entries.len() }
    pub fn is_empty(&self) -> bool { self.entries.is_empty() }
    pub fn get(&self, idx: usize) -> Option<ExpertEntry> { self.entries.get(idx).copied() }

    /// Sum of bytes for the expert payload at each entry's own rate (not padded to the widest rate). Each expert
    /// payload consists of `shape_stride` tile records of `words_per_tile` u16 words.
    pub fn host_payload_bytes(&self) -> usize {
        self.entries.iter().map(|e| {
            let words = e.rate().map_or(0, KRate::words_per_tile);
            usize::from(e.k_rate > 0) * usize::try_from(e.shape_stride).unwrap_or(0) * words * 2
        }).sum()
    }

    /// Compare against a uniform-padding estimate (all experts at max rate) to prove mixed-K layouts do not pad.
    pub fn padded_payload_bytes(&self) -> usize {
        let max_rate = self.entries.iter().filter_map(|e| e.rate().ok()).map(KRate::words_per_tile).max().unwrap_or(0);
        self.entries.iter().map(|e| usize::try_from(e.shape_stride).unwrap_or(0) * max_rate * 2).sum()
    }
}

fn parse_rate_json(v: &Value) -> Option<KRate> {
    match v {
        Value::Number(n) => {
            let f = n.as_f64()?;
            if f.fract() == 0.0 {
                let i = f as u32;
                if (1..=8).contains(&i) {
                    KRate::new(i as u8, false)
                } else {
                    KRate::from_x2(i)
                }
            } else {
                KRate::from_f32(f as f32)
            }
        }
        Value::String(s) => KRate::from_f32(s.parse::<f32>().ok()?),
        _ => None,
    }
}

/// One module/tensor entry from `tensor_storage`.
#[derive(Clone, Debug)]
pub struct TensorDescriptor {
    pub stored_tensors: BTreeMap<String, Vec<usize>>,
    pub quant_format: Option<String>,
    pub bits_per_weight: Option<f64>,
    pub mul1_multiplier: Option<u32>,
    pub mcg_multiplier: Option<u32>,
}

/// Parsed EXL3 quantization metadata.
#[derive(Clone, Debug)]
pub struct Exl3Manifest {
    pub raw: Value,
    pub source_path: Option<PathBuf>,
    pub version: Option<String>,
    pub bits: Option<f64>,
    pub head_bits: Option<u32>,
    pub codebook: Option<Codebook>,
    pub tensor_storage: BTreeMap<String, TensorDescriptor>,
    pub ragged_experts: Option<RaggedExperts>,
    /// True when the checkpoint declares EXL3_MIX (per-expert mixed integer/half-bit rates inside a layer).
    pub exl3_mix: bool,
}

impl Exl3Manifest {
    /// Load `quantization_config.json` or `config.json["quantization_config"]` from a checkpoint directory.
    pub fn open(dir: impl AsRef<Path>) -> Result<Self> {
        let dir = dir.as_ref();
        let qpath = dir.join("quantization_config.json");
        let cpath = dir.join("config.json");
        let (raw, source_path) = if qpath.exists() {
            let v: Value = serde_json::from_slice(&std::fs::read(&qpath).with_context(|| format!("reading {}", qpath.display()))?)
                .with_context(|| format!("parsing {}", qpath.display()))?;
            (v, Some(qpath))
        } else if cpath.exists() {
            let cfg: Value = serde_json::from_slice(&std::fs::read(&cpath).with_context(|| format!("reading {}", cpath.display()))?)
                .with_context(|| format!("parsing {}", cpath.display()))?;
            match cfg.get("quantization_config") {
                Some(Value::Object(_)) => (cfg["quantization_config"].clone(), Some(cpath)),
                Some(Value::String(rel)) => {
                    let p = dir.join(rel);
                    let v: Value = serde_json::from_slice(&std::fs::read(&p).with_context(|| format!("reading {}", p.display()))?)
                        .with_context(|| format!("parsing {}", p.display()))?;
                    (v, Some(p))
                }
                _ => bail!("{}: missing quantization_config object", cpath.display()),
            }
        } else {
            bail!("{}: neither quantization_config.json nor config.json found", dir.display());
        };
        Self::from_value(raw, source_path)
    }

    /// Build a manifest from standardized quantization metadata stored in safetensors `__metadata__` headers
    /// (used when a checkpoint omits `config.json`/`quantization_config.json`). Returns `None` when no EXL3
    /// metadata is present.
    pub fn from_safetensors_metadata(store: &TensorStore, source_path: Option<PathBuf>) -> Result<Option<Self>> {
        let mut obj = serde_json::Map::new();
        const KNOWN_KEYS: [&str; 15] = [
            "quant_method", "version", "bits", "head_bits", "codebook", "tensor_storage",
            "EXL3_MIX", "exl3_mix", "exl3_kfc", "kfc", "ragged_experts", "quant_format",
            "format", "method", "exl3",
        ];
        for shard in store.shards() {
            for (k, v) in shard.metadata() {
                if k == "quantization_config" {
                    if let Ok(val) = serde_json::from_str::<Value>(v) {
                        if let Some(o) = val.as_object() {
                            for (ik, iv) in o { obj.insert(ik.clone(), iv.clone()); }
                        }
                    }
                    continue;
                }
                if !KNOWN_KEYS.contains(&k.as_str()) { continue; }
                let val = serde_json::from_str::<Value>(v).unwrap_or_else(|_| Value::String(v.clone()));
                if k == "exl3" {
                    if let Some(o) = val.as_object() {
                        for (ik, iv) in o { obj.insert(ik.clone(), iv.clone()); }
                    } else if val.as_str().is_some_and(|s| s.to_ascii_lowercase().contains("mix")) {
                        obj.insert("EXL3_MIX".into(), Value::Bool(true));
                    }
                    continue;
                }
                obj.insert(k.clone(), val);
            }
        }
        if obj.is_empty() { return Ok(None); }
        let has_exl3 = obj.get("quant_method").and_then(Value::as_str)
                .is_some_and(|s| s.to_ascii_lowercase().contains("exl3"))
            || obj.contains_key("EXL3_MIX") || obj.contains_key("exl3_mix")
            || obj.contains_key("exl3_kfc") || obj.contains_key("kfc") || obj.contains_key("ragged_experts")
            || obj.contains_key("tensor_storage");
        if !has_exl3 { return Ok(None); }
        obj.entry("quant_method".to_string()).or_insert_with(|| Value::String("exl3".into()));
        Ok(Some(Self::from_value(Value::Object(obj), source_path)?))
    }

    pub fn from_value(raw: Value, source_path: Option<PathBuf>) -> Result<Self> {
        let obj = raw.as_object().ok_or_else(|| anyhow::anyhow!("EXL3 manifest is not a JSON object"))?;
        if let Some(qm) = obj.get("quant_method").and_then(Value::as_str) {
            if !qm.eq_ignore_ascii_case("exl3") {
                bail!("quant_method is {qm}, expected exl3");
            }
        }
        let version = obj.get("version").and_then(Value::as_str).map(str::to_string);
        let bits = obj.get("bits").and_then(Value::as_f64);
        let head_bits = obj.get("head_bits").and_then(Value::as_u64).map(|v| v as u32);
        let codebook = match obj.get("codebook").and_then(Value::as_str) {
            Some(name) => Some(Codebook::parse(name).ok_or_else(|| anyhow::anyhow!("unknown EXL3 codebook {name}"))?),
            None => None,
        };
        let mut tensor_storage = BTreeMap::new();
        if let Some(Value::Object(ts)) = obj.get("tensor_storage") {
            for (key, val) in ts {
                let o = val.as_object().ok_or_else(|| anyhow::anyhow!("tensor_storage[{key}] is not an object"))?;
                let mut stored_tensors = BTreeMap::new();
                if let Some(Value::Object(st)) = o.get("stored_tensors") {
                    for (tname, tval) in st {
                        let shape = tval.get("shape").and_then(Value::as_array)
                            .map(|a| a.iter().filter_map(|x| x.as_u64().map(|d| d as usize)).collect())
                            .unwrap_or_default();
                        stored_tensors.insert(tname.clone(), shape);
                    }
                }
                let quant_format = o.get("quant_format").and_then(Value::as_str).map(str::to_string);
                if let Some(qf) = &quant_format {
                    if !qf.eq_ignore_ascii_case("exl3") { bail!("tensor_storage[{key}]: quant_format {qf} is not exl3"); }
                }
                let bits_per_weight = o.get("bits_per_weight").and_then(Value::as_f64);
                let mul1_multiplier = o.get("mul1_multiplier").and_then(Value::as_u64).map(|v| v as u32);
                let mcg_multiplier = o.get("mcg_multiplier").and_then(Value::as_u64).map(|v| v as u32);
                if let (Some(a), Some(b)) = (mul1_multiplier, mcg_multiplier) {
                    if a != 0 && b != 0 { bail!("tensor_storage[{key}]: both mul1 and mcg markers set"); }
                }
                if codebook == Some(Codebook::Mul1) {
                    if let Some(m) = mcg_multiplier { if m != 0 { bail!("manifest codebook mul1 contradicts mcg marker"); } }
                }
                tensor_storage.insert(key.clone(), TensorDescriptor {
                    stored_tensors, quant_format, bits_per_weight, mul1_multiplier, mcg_multiplier,
                });
            }
        }
        let ragged_experts = extract_ragged(obj)?;
        let exl3_mix = detect_exl3_mix(obj, ragged_experts.as_ref());
        Ok(Self {
            raw, source_path, version, bits, head_bits, codebook, tensor_storage, ragged_experts, exl3_mix,
        })
    }

    /// Validate a module's recorded shape/marker metadata against what was found in safetensors.
    pub fn check_module(&self, key: &str, trellis_shape: &[usize], cb: Codebook, rate: KRate) -> Result<()> {
        if let Some(desc) = self.tensor_storage.get(key) {
            let bw = rate.as_f32() as f64;
            if let Some(b) = desc.bits_per_weight {
                if (b - bw).abs() > 1e-6 {
                    bail!("manifest tensor_storage[{key}] says {b} bpw but trellis shape implies {bw}");
                }
            }
            // Per-module marker tensors are authoritative; only contradict an explicitly recorded multiplier.
            if desc.mul1_multiplier.is_some_and(|m| m != 0) && cb != Codebook::Mul1 {
                bail!("manifest tensor_storage[{key}] records a mul1 marker but safetensors selects {}", cb.name());
            }
            if desc.mcg_multiplier.is_some_and(|m| m != 0) && cb != Codebook::Mcg {
                bail!("manifest tensor_storage[{key}] records an mcg marker but safetensors selects {}", cb.name());
            }
            if let Some(stored) = desc.stored_tensors.get("trellis") {
                if !stored.is_empty() && stored.as_slice() != trellis_shape {
                    bail!("manifest tensor_storage[{key}] trellis shape {stored:?} != safetensors {trellis_shape:?}");
                }
            }
        }
        Ok(())
    }
}

/// Manifest keys that may carry an EXL3_MIX / EXL3-KFC ragged expert table (checked in priority order).
pub const RAGGED_MANIFEST_KEYS: [&str; 5] = ["EXL3_MIX", "exl3_mix", "exl3_kfc", "kfc", "ragged_experts"];

fn detect_exl3_mix(obj: &serde_json::Map<String, Value>, ragged: Option<&RaggedExperts>) -> bool {
    if ragged.is_some() { return true; }
    for key in ["EXL3_MIX", "exl3_mix"] {
        if let Some(v) = obj.get(key) {
            match v {
                Value::Bool(b) => if *b { return true; },
                Value::Null => {}
                _ => return true,
            }
        }
    }
    for key in ["quant_method", "quant_format", "format", "method"] {
        if obj.get(key).and_then(Value::as_str).is_some_and(|s| s.to_ascii_uppercase().contains("EXL3_MIX")) {
            return true;
        }
    }
    false
}

fn extract_ragged(obj: &serde_json::Map<String, Value>) -> Result<Option<RaggedExperts>> {
    for key in RAGGED_MANIFEST_KEYS {
        let Some(v) = obj.get(key) else { continue };
        let table = match v {
            Value::Array(_) => Some(v),
            Value::Object(o) => {
                // Single layer table directly, or per-layer map, or `{ "experts": [...] }`.
                if let Some(t) = o.get("experts").or_else(|| o.get("table")).or_else(|| o.get("entries")) {
                    t.as_array().map(|_| t)
                } else if let Some(Value::Object(layers)) = o.get("layers") {
                    layers
                        .values()
                        .find_map(|v| v.as_array().map(|_| v))
                } else if let Some((_, Value::Array(_))) = o.iter().find(|(_, v)| v.is_array()) {
                    // Per-layer map: pick the first layer table for the top-level summary; callers can parse
                    // individual layers with `ragged_experts_for_layer`.
                    o.iter().find_map(|(_, v)| v.as_array().map(|_| v))
                } else {
                    None
                }
            }
            // EXL3_MIX may also be a boolean/enabled marker without a table; headers remain authoritative.
            _ => None,
        };
        if let Some(t) = table { return Ok(Some(RaggedExperts::from_json(t)?)); }
    }
    Ok(None)
}

/// Parse a per-layer ragged table from a manifest with `EXL3_MIX`/`exl3_kfc.layers.<layer>` or a flat table.
pub fn ragged_experts_for_layer(manifest: &Exl3Manifest, layer: &str) -> Result<Option<RaggedExperts>> {
    for key in RAGGED_MANIFEST_KEYS {
        let Some(v) = manifest.raw.get(key) else { continue };
        if let Some(o) = v.as_object() {
            if let Some(Value::Object(layers)) = o.get("layers") {
                if let Some(t) = layers.get(layer) { return Ok(Some(RaggedExperts::from_json(t)?)); }
            }
            if let Some(t) = o.get(layer) {
                if t.is_array() { return Ok(Some(RaggedExperts::from_json(t)?)); }
            }
        }
    }
    Ok(None)
}

/// Minimum metadata-field validation error marker (kept as alias for callers that want a name).
pub type ManifestError = anyhow::Error;

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn rates_cover_integer_half_and_reject_mul1_only_violations() {
        for k in 1..=8 {
            let r = KRate::new(k, false).unwrap();
            assert_eq!(r.words_per_tile(), 16 * k as usize);
            assert_eq!(r.ring_u32_words(), 8 * k as usize);
            assert_eq!(r.x2(), 2 * u32::from(k));
            assert_eq!(KRate::from_x2(r.x2()), Some(r));
            assert_eq!(KRate::from_f32(k as f32), Some(r));
        }
        for (ka, dim) in [(1u8, 24usize), (2, 40), (3, 56)] {
            let r = KRate::from_trellis_last_dim(dim, Codebook::Mul1).unwrap();
            assert_eq!(r, KRate { bits: ka, half: true });
            assert_eq!(r.words_per_tile(), dim);
            assert_eq!(r.as_f32(), ka as f32 + 0.5);
            assert!(KRate::from_trellis_last_dim(dim, Codebook::Inst3).is_err());
            assert!(KRate::from_trellis_last_dim(dim, Codebook::Mcg).is_err());
            assert!(KRate::from_trellis_last_dim(dim, Codebook::Mul1).unwrap().require_codebook(Codebook::Mul1).is_ok());
        }
        assert!(KRate::from_f32(4.25).is_none());
        assert!(KRate::from_f32(0.5).is_none());
        assert!(KRate::from_trellis_last_dim(0, Codebook::Mul1).is_err());
        assert!(KRate::from_trellis_last_dim(128, Codebook::Mul1).unwrap() == KRate::new(8, false).unwrap());
    }

    #[test]
    fn ragged_table_keeps_mixed_rates_without_padding() {
        let rows = [
            [0, KRate::new(2, false).unwrap().x2(), 0, 10],
            [10, KRate::new(4, false).unwrap().x2(), 2, 10],
            [20, KRate::new(3, true).unwrap().x2(), 2, 10],
            [30, KRate::new(8, false).unwrap().x2(), 1, 10],
        ];
        let ragged = RaggedExperts::from_raw_table(&rows).unwrap();
        assert_eq!(ragged.len(), 4);
        assert_eq!(ragged.get(2).unwrap().rate().unwrap().as_f32(), 3.5);
        assert_eq!(ragged.get(3).unwrap().codebook().unwrap(), Codebook::Mcg);
        // Bytes follow each expert's own width: 2+4+3.5+8 rates must be less than 4*8 (uniform max padding).
        let actual = ragged.host_payload_bytes();
        let padded = ragged.padded_payload_bytes();
        assert!(actual < padded, "actual {actual} padded {padded}");
        assert_eq!(actual, 10 * 2 * (16.0 * 17.5) as usize);
        // Half-bit requires mul1.
        let bad = [[0, KRate::new(1, true).unwrap().x2(), 0, 10]];
        assert!(RaggedExperts::from_raw_table(&bad).is_err());
        // Non-decreasing pointers.
        let bad = [[10, 8, 0, 1], [5, 8, 0, 1]];
        assert!(RaggedExperts::from_raw_table(&bad).is_err());
    }

    #[test]
    fn ragged_json_objects_in_bits_and_raw_arrays_in_x2() {
        let obj = serde_json::json!([
            {"expert_ptr": 0, "k_rate": 2, "codebook_id": "3inst", "shape_stride": 8},
            {"expert_ptr": 8, "k_rate": 3.5, "codebook_id": 2, "shape_stride": 8},
            {"expert_ptr": 16, "k_rate_x2": 12, "codebook_id": 1, "shape_stride": 8},
        ]);
        let r = RaggedExperts::from_json(&obj).unwrap();
        assert_eq!(r.get(0).unwrap().rate().unwrap(), KRate::new(2, false).unwrap());
        assert_eq!(r.get(1).unwrap().rate().unwrap(), KRate::new(3, true).unwrap());
        assert_eq!(r.get(2).unwrap().rate().unwrap(), KRate::new(6, false).unwrap());
        let arr = serde_json::json!([[0, 3, 2, 8], [8, 8, 0, 8]]);
        let r = RaggedExperts::from_json(&arr).unwrap();
        assert_eq!(r.get(0).unwrap().rate().unwrap(), KRate::new(1, true).unwrap());
        assert_eq!(r.get(1).unwrap().rate().unwrap(), KRate::new(4, false).unwrap());
    }

    #[test]
    fn manifest_parses_tensor_storage_and_kfc() {
        let raw = serde_json::json!({
            "quant_method": "exl3",
            "version": "1.7.4",
            "bits": 3.0,
            "head_bits": 6,
            "codebook": "mul1",
            "tensor_storage": {
                "model.layers.0.mlp.experts.0": {
                    "stored_tensors": {
                        "trellis": {"shape": [4, 8, 64]},
                        "suh": {"shape": [64]},
                        "svh": {"shape": [128]}
                    },
                    "quant_format": "exl3",
                    "bits_per_weight": 4.0,
                    "mul1_multiplier": 2212286765u64
                }
            },
            "exl3_kfc": {"experts": [{"expert_ptr": 0, "k_rate": 4, "codebook_id": 2, "shape_stride": 32}]}
        });
        let m = Exl3Manifest::from_value(raw, None).unwrap();
        assert_eq!(m.version.as_deref(), Some("1.7.4"));
        assert_eq!(m.codebook, Some(Codebook::Mul1));
        let d = m.tensor_storage.get("model.layers.0.mlp.experts.0").unwrap();
        assert_eq!(d.bits_per_weight, Some(4.0));
        assert_eq!(d.stored_tensors.get("trellis").unwrap(), &vec![4, 8, 64]);
        assert_eq!(m.ragged_experts.as_ref().unwrap().len(), 1);
        m.check_module("model.layers.0.mlp.experts.0", &[4, 8, 64], Codebook::Mul1, KRate::new(4, false).unwrap()).unwrap();
        assert!(m.check_module("model.layers.0.mlp.experts.0", &[4, 8, 64], Codebook::Mul1, KRate::new(2, false).unwrap()).is_err());
        // Non-exl3 quant method is rejected.
        assert!(Exl3Manifest::from_value(serde_json::json!({"quant_method": "gguf"}), None).is_err());
    }

    #[test]
    fn exl3_mix_declarations_and_config_json_layout_parse() {
        // EXL3_MIX as a boolean marker with per-layer tables; headers remain authoritative without a table.
        let raw = serde_json::json!({
            "quant_method": "exl3",
            "EXL3_MIX": true,
            "layers": { "0": [[0, 3, 2, 64]] }
        });
        // EXL3_MIX metadata without table parses as a marker.
        let m = Exl3Manifest::from_value(raw, None).unwrap();
        assert!(m.exl3_mix);
        assert!(m.ragged_experts.is_none());

        let raw = serde_json::json!({
            "quant_method": "exl3",
            "exl3_mix": { "layers": { "3": [
                {"expert_ptr": 0, "k_rate": 1.5, "codebook_id": "mul1", "shape_stride": 16},
                {"expert_ptr": 16, "k_rate": 3.0, "codebook_id": "3inst", "shape_stride": 16},
            ]}}
        });
        let m = Exl3Manifest::from_value(raw, None).unwrap();
        assert!(m.exl3_mix);
        let layer = ragged_experts_for_layer(&m, "3").unwrap().unwrap();
        assert_eq!(layer.get(0).unwrap().rate().unwrap().as_f32(), 1.5);
        assert_eq!(layer.get(1).unwrap().rate().unwrap().as_f32(), 3.0);
        assert_eq!(m.ragged_experts.as_ref().unwrap().len(), 2);

        // Standard config.json with an embedded quantization_config object.
        let dir = std::env::temp_dir().join(format!("strata-exl3-fmt-{}-{}", std::process::id(), unique()));
        std::fs::create_dir_all(&dir).unwrap();
        std::fs::write(dir.join("config.json"), serde_json::json!({
            "model_type": "qwen4",
            "quantization_config": { "quant_method": "exl3", "bits": 3.0, "codebook": "mul1" }
        }).to_string()).unwrap();
        let m = Exl3Manifest::open(&dir).unwrap();
        assert_eq!(m.bits, Some(3.0));
        assert!(!m.exl3_mix);
        std::fs::remove_dir_all(&dir).ok();
    }

    fn unique() -> u64 {
        use std::hash::{Hash, Hasher};
        let mut h = std::collections::hash_map::DefaultHasher::new();
        std::time::SystemTime::now().hash(&mut h);
        h.finish()
    }
}
