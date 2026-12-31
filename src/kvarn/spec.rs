//! Tagged KV quantization specs for the KVarN backend: bitwidth presets, asymmetric K/V splits, the f16
//! reference fallback and explicit `kvarn<k>[v<v>][_g<g>]` overrides. Tags travel with every tile.

/// Tokens per record group in the reference format (`KVAR_N_GROUP`).
pub const KVAR_N_GROUP: usize = 128;
/// Extended group the pool also accepts (`kvarn_k4v2_g64`).
pub const KVAR_N_GROUP_SMALL: usize = 64;
/// Valid payload bit widths (reference set).
pub const VALID_BITS: [u8; 6] = [2, 3, 4, 5, 6, 8];
/// Sinkhorn iterations of the variance normalization (reference default; must be > 0).
pub const SINKHORN_ITERS: usize = 16;

/// A tagged KV quantization spec. `k_bits`/`v_bits` of 0 mean the f16 reference fallback (no quantization);
/// the tag travels with every tile so a mixed cache reports exactly what each tile holds.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct KvarnSpec {
    /// Stable tag: 0 for the reference fallback, else `k<<8 | v<<4 | group_code` (group_code 0 = g128, 1 = g64).
    pub id: u16,
    pub name: &'static str,
    pub k_bits: u8,
    pub v_bits: u8,
    /// Tokens per record group.
    pub group: usize,
}

impl KvarnSpec {
    /// The f16 reference fallback: tiles stay exact, no quantization, no metadata.
    pub const REFERENCE: KvarnSpec = KvarnSpec { id: 0, name: "kvarn_ref", k_bits: 0, v_bits: 0, group: KVAR_N_GROUP };

    pub fn is_reference(self) -> bool {
        self.k_bits == 0 && self.v_bits == 0
    }

    /// Symmetric spec: K and V share the bitwidth. Asymmetric specs split K/V (e.g. `kvarn4v2`).
    pub fn symmetric(self) -> bool {
        self.k_bits == self.v_bits
    }

    pub fn valid_bits(bits: u8) -> bool {
        bits == 0 || VALID_BITS.contains(&bits)
    }

    /// Name that `parse` maps back to the same bits, group and tag: a shipped preset's name when one matches,
    /// `kvarn_ref` for the reference fallback, else the explicit `kvarn<k>v<v>[_g64]` spelling.
    pub fn canonical_name(self) -> String {
        if self.is_reference() {
            return "kvarn_ref".to_string();
        }
        for &(name, k, v, g) in PRESETS {
            if k != 0 && (k, v, g) == (self.k_bits, self.v_bits, self.group) {
                return name.to_string();
            }
        }
        format!("kvarn{}v{}{}", self.k_bits, self.v_bits, if self.group == KVAR_N_GROUP_SMALL { "_g64" } else { "" })
    }

    /// Tag for a (k, v, group) triple. Reference is 0; everything else is deterministic so tagged tiles
    /// survive restarts and mix freely in one pool report.
    pub fn tag(k_bits: u8, v_bits: u8, group: usize) -> u16 {
        if k_bits == 0 && v_bits == 0 { return 0; }
        let g = match group { KVAR_N_GROUP_SMALL => 1u16, _ => 0u16 };
        (u16::from(k_bits) << 8) | (u16::from(v_bits) << 4) | g
    }

    /// Geometry of one head: record dim and slice count (reference table, `KVARN_FORMAT.md` §6).
    pub fn geometry(head_dim: usize) -> Option<(usize, usize)> {
        match head_dim {
            64 => Some((64, 1)),
            128 => Some((128, 1)),
            256 => Some((128, 2)),
            512 => Some((128, 4)),
            _ => None,
        }
    }

    /// Per-head geometry for this spec; same table as [`KvarnSpec::geometry`].
    pub fn geometry_for(self, head_dim: usize) -> Option<(usize, usize)> {
        Self::geometry(head_dim)
    }

    /// Runtime validation (`KVARN_OVERVIEW.md` §"Validation"): reference or both sides in
    /// `{2,3,4,5,6,8}`, group in `{64,128}`, and the tag agrees with the fields.
    pub fn validate(self) -> Result<(), &'static str> {
        if !matches!(self.group, KVAR_N_GROUP | KVAR_N_GROUP_SMALL) {
            return Err("KVarN group must be 64 or 128");
        }
        if self.is_reference() {
            return if self.id == 0 { Ok(()) } else { Err("reference spec must carry tag 0") };
        }
        if self.k_bits == 0 || self.v_bits == 0 {
            return Err("KVarN bits must be both reference (0) or both in {2,3,4,5,6,8}");
        }
        if !VALID_BITS.contains(&self.k_bits) || !VALID_BITS.contains(&self.v_bits) {
            return Err("KVarN bits must be in {2,3,4,5,6,8}");
        }
        if self.id != Self::tag(self.k_bits, self.v_bits, self.group) {
            return Err("KVarN spec tag does not match its fields");
        }
        Ok(())
    }

    /// All ordered `(k, v)` pairs of the common payload widths (`6 x 6 = 36`) for the requested group size.
    pub fn all_pairs(group: usize) -> Vec<KvarnSpec> {
        let mut out = Vec::with_capacity(36);
        for &k in &VALID_BITS {
            for &v in &VALID_BITS {
                out.push(KvarnSpec { id: Self::tag(k, v, group), name: "kvarn_custom", k_bits: k, v_bits: v, group });
            }
        }
        out
    }
}

/// The shipped presets: symmetric low/mid/high bitwidths, asymmetric K/V splits, and the f16 fallback.
pub const PRESETS: &[(&str, u8, u8, usize)] = &[
    ("kvarn_ref", 0, 0, KVAR_N_GROUP),
    ("kvarn2", 2, 2, KVAR_N_GROUP),
    ("kvarn3", 3, 3, KVAR_N_GROUP),
    ("kvarn4", 4, 4, KVAR_N_GROUP),
    ("kvarn5", 5, 5, KVAR_N_GROUP),
    ("kvarn6", 6, 6, KVAR_N_GROUP),
    ("kvarn8", 8, 8, KVAR_N_GROUP),
    ("kvarn4v2", 4, 2, KVAR_N_GROUP),
    ("kvarn5v4", 5, 4, KVAR_N_GROUP),
    ("kvarn6v4", 6, 4, KVAR_N_GROUP),
    ("kvarn8v4", 8, 4, KVAR_N_GROUP),
];

/// Parse a spec name: a preset, `f16`/`ref` (the fallback), or an explicit override
/// `kvarn<k>[v<v>][_g<g>]` / `kvarn_k<k>v<v>_g<g>` (e.g. `kvarn_k4v2_g128`, `kvarn5v4_g64`).
pub fn parse(name: &str) -> Option<KvarnSpec> {
    let lower = name.trim().to_ascii_lowercase();
    for &(pname, k, v, g) in PRESETS {
        if lower == pname || (lower == "f16" && k == 0) || (lower == "ref" && k == 0) {
            return Some(KvarnSpec { id: KvarnSpec::tag(k, v, g), name: pname, k_bits: k, v_bits: v, group: g });
        }
    }
    if !lower.starts_with("kvarn") { return None; }
    let mut rest = &lower[5..];
    rest = rest.trim_start_matches(['_', '-', ':']);
    let mut k: Option<u8> = None;
    let mut v: Option<u8> = None;
    let mut group = KVAR_N_GROUP;
    // Strip a leading `k` marker of the explicit form (`k4v2_g128`).
    if let Some(r) = rest.strip_prefix('k') { rest = r; }
    for part in rest.split(['_', '-', ':']) {
        if part.is_empty() { continue; }
        if let Some(gstr) = part.strip_prefix('g') {
            let g: usize = gstr.parse().ok()?;
            if g != KVAR_N_GROUP && g != KVAR_N_GROUP_SMALL { return None; }
            group = g;
            continue;
        }
        // Numeric head with an optional `v<NNN>` tail (`4`, `4v2`).
        let split = part.find(|c: char| !c.is_ascii_digit()).unwrap_or(part.len());
        let (head, tail) = part.split_at(split);
        let n: u8 = head.parse().ok()?;
        if tail.is_empty() {
            // Bare number: first is K, a second is V.
            if k.is_none() { k = Some(n); } else if v.is_none() { v = Some(n); } else { return None; }
        } else if let Some(vstr) = tail.strip_prefix('v') {
            let bits: u8 = vstr.parse().ok()?;
            k = Some(n);
            v = Some(bits);
        } else {
            return None;
        }
    }
    let k = k?;
    let v = v.unwrap_or(k);
    if !KvarnSpec::valid_bits(k) || !KvarnSpec::valid_bits(v) { return None; }
    // A quantized side must use a valid width; the f16 fallback is only the all-zero spec (never a custom name).
    if k == 0 || v == 0 { return None; }
    let spec = KvarnSpec { id: KvarnSpec::tag(k, v, group), name: "kvarn_custom", k_bits: k, v_bits: v, group };
    spec.validate().ok()?;
    Some(spec)
}

/// Every spec name the CLI accepts for `--kv`/`--k`/`--v`.
pub fn names() -> Vec<&'static str> {
    PRESETS.iter().map(|p| p.0).collect()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn presets_parse_and_tag_stably() {
        let s = parse("kvarn4").unwrap();
        assert_eq!((s.k_bits, s.v_bits, s.group, s.id), (4, 4, 128, 4 << 8 | 4 << 4));
        assert!(s.symmetric());
        let a = parse("kvarn4v2").unwrap();
        assert!(!a.symmetric());
        assert_eq!(parse("f16").unwrap(), KvarnSpec::REFERENCE);
        assert_eq!(parse("ref").unwrap().id, 0);
    }

    #[test]
    fn explicit_overrides_parse() {
        let s = parse("kvarn_k4v2_g128").unwrap();
        assert_eq!((s.k_bits, s.v_bits, s.group), (4, 2, 128));
        let g = parse("kvarn5v4_g64").unwrap();
        assert_eq!((g.k_bits, g.v_bits, g.group, g.id & 0xF), (5, 4, 64, 1));
        assert!(parse("kvarn4_g32").is_none());
        assert!(parse("kvarn7").is_none());
        assert!(parse("k4v2").is_none());
        assert!(parse("k0v4").is_none());
        assert!(parse("kvarn0").is_none());
        assert!(parse("kvarn0v0_g64").is_none());
    }

    #[test]
    fn every_ordered_pair_and_group_parses_and_validates() {
        for group in [KVAR_N_GROUP, KVAR_N_GROUP_SMALL] {
            let mut seen = std::collections::HashSet::new();
            for spec in KvarnSpec::all_pairs(group) {
                spec.validate().unwrap();
                assert!(seen.insert(spec.id), "duplicate tag {}", spec.id);
                let name = format!("kvarn_k{}v{}_g{}", spec.k_bits, spec.v_bits, group);
                let parsed = parse(&name).unwrap();
                assert_eq!((parsed.k_bits, parsed.v_bits, parsed.group, parsed.id),
                           (spec.k_bits, spec.v_bits, group, spec.id));
            }
            assert_eq!(seen.len(), 36);
        }
        let bad = KvarnSpec { id: 7, name: "bad", k_bits: 4, v_bits: 7, group: 128 };
        assert!(bad.validate().is_err());
        let bad = KvarnSpec { id: 0, name: "bad", k_bits: 0, v_bits: 0, group: 64 };
        assert!(bad.validate().is_ok()); // reference fallback geometry still valid at g64
        let bad = KvarnSpec { id: 0, name: "bad", k_bits: 4, v_bits: 4, group: 128 };
        assert!(bad.validate().is_err());
    }

    #[test]
    fn geometry_matches_the_reference_table() {
        assert_eq!(KvarnSpec::geometry(64), Some((64, 1)));
        assert_eq!(KvarnSpec::geometry(128), Some((128, 1)));
        assert_eq!(KvarnSpec::geometry(256), Some((128, 2)));
        assert_eq!(KvarnSpec::geometry(512), Some((128, 4)));
        assert_eq!(KvarnSpec::geometry(96), None);
    }
}
