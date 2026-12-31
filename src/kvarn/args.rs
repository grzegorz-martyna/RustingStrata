//! Resolution of `--kv`/`--k`/`--v` names into a KVarN spec. Legacy names (`f16`, `q8`, `q5`, `q4`, `q2`,
//! `turbo4/3/2` and the short `4/3/2`) are left to the backend; any name that starts with `kvarn` selects KVarN.
//!
//! K and V sides are resolved independently so `--kv kvarn4 --v kvarn2` and `--kv kvarn4v2` select the same
//! (`K=4, V=2`, group 128) spec. Mixing a KVarN side with a legacy side is rejected: the reference spec is the
//! only all-or-nothing fallback.

use super::spec::{self, KvarnSpec};
use anyhow::{bail, Result};

/// Whether a side name selects the KVarN cache (`kvarn...`, case-insensitive).
pub fn is_kvarn_name(name: &str) -> bool {
    name.trim().to_ascii_lowercase().starts_with("kvarn")
}

/// Parse one side name: `Ok(Some(spec))` for KVarN, `Ok(None)` for a non-KVarN (legacy) name, `Err` for a malformed
/// `kvarn` name. Legacy names are validated by the backend-facing caller.
pub fn side_spec(name: &str) -> Result<Option<KvarnSpec>> {
    let name = name.trim();
    if !is_kvarn_name(name) {
        return Ok(None);
    }
    let Some(spec) = spec::parse(name) else {
        bail!(
            "unsupported KVarN KV spec {name:?}; use a preset ({}) or kvarn<k>v<v>[_g64|_g128]",
            spec::names().join(", ")
        );
    };
    spec.validate().map_err(|e| anyhow::anyhow!("KVarN KV spec {name:?}: {e}"))?;
    Ok(Some(spec))
}

/// Combine the K side and V side of a KVarN selection: K bits from the K side, V bits from the V side. Both sides
/// must use the same group and either both be the f16 reference or both be quantized.
pub fn combine(k_name: &str, v_name: &str, k: KvarnSpec, v: KvarnSpec) -> Result<KvarnSpec> {
    if k.group != v.group {
        bail!("KVarN K/V group mismatch: K={k_name} uses group {}, V={v_name} uses group {}", k.group, v.group);
    }
    if (k.k_bits == 0) != (v.v_bits == 0) {
        bail!(
            "KVarN KV needs both sides quantized or both the f16 reference: K={k_name} (bits {}), V={v_name} (bits {})",
            k.k_bits, v.v_bits
        );
    }
    let spec = KvarnSpec {
        id: KvarnSpec::tag(k.k_bits, v.v_bits, k.group),
        name: if k.k_bits == 0 { "kvarn_ref" } else { "kvarn_custom" },
        k_bits: k.k_bits,
        v_bits: v.v_bits,
        group: k.group,
    };
    spec.validate().map_err(|e| anyhow::anyhow!("KVarN KV ({k_name}, {v_name}): {e}"))?;
    Ok(spec)
}

/// Resolve the K and V side names. `Ok(None)` when neither side is KVarN (legacy format); `Ok(Some(spec))` when both
/// are KVarN; `Err` when a KVarN name is malformed or only one side is KVarN.
pub fn resolve_sides(k_name: &str, v_name: &str) -> Result<Option<KvarnSpec>> {
    let (ks, vs) = (side_spec(k_name)?, side_spec(v_name)?);
    match (ks, vs) {
        (None, None) => Ok(None),
        (Some(k), Some(v)) => Ok(Some(combine(k_name, v_name, k, v)?)),
        (Some(_), None) => bail!(
            "KVarN KV needs both K and V KVarN: K={k_name} is KVarN, V={v_name} is not; use e.g. --kv kvarn4v2 (or --kv {k_name} for both halves)"
        ),
        (None, Some(_)) => bail!(
            "KVarN KV needs both K and V KVarN: V={v_name} is KVarN, K={k_name} is not; use e.g. --kv kvarn4v2 (or --kv {v_name} for both halves)"
        ),
    }
}

/// The KVarN spec published through `STRATA_KV_K`/`STRATA_KV_V` (each falling back to `STRATA_KV`), or `None` when
/// the environment names a legacy format (or sets nothing). A malformed KVarN name is an error, not a silent f16
/// fallback.
pub fn spec_from_env() -> Result<Option<KvarnSpec>> {
    let get = |side: &str| std::env::var(side).ok().or_else(|| std::env::var("STRATA_KV").ok());
    let (k, v) = (get("STRATA_KV_K"), get("STRATA_KV_V"));
    match (k, v) {
        (None, None) => Ok(None),
        // A single side without the other: the missing side is the legacy default, so a KVarN side is a mixed
        // selection and is rejected; legacy-only stays None.
        (Some(k), None) => resolve_sides(&k, "f16"),
        (None, Some(v)) => resolve_sides("f16", &v),
        (Some(k), Some(v)) => resolve_sides(&k, &v),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn preset_and_override_names_resolve() {
        let s = resolve_sides("kvarn4v2", "kvarn4v2").unwrap().unwrap();
        assert_eq!((s.k_bits, s.v_bits, s.group), (4, 2, 128));
        assert_eq!(s.canonical_name(), "kvarn4v2");
        let s = resolve_sides("kvarn4", "kvarn2").unwrap().unwrap();
        assert_eq!((s.k_bits, s.v_bits, s.group), (4, 2, 128));
        assert_eq!(s.canonical_name(), "kvarn4v2");
        let s = resolve_sides("kvarn_k4v2_g64", "kvarn_k4v2_g64").unwrap().unwrap();
        assert_eq!((s.k_bits, s.v_bits, s.group), (4, 2, 64));
        assert_eq!(s.canonical_name(), "kvarn4v2_g64");
        assert_eq!(spec::parse(&s.canonical_name()).unwrap().id, s.id);
        let r = resolve_sides("kvarn_ref", "kvarn_ref").unwrap().unwrap();
        assert!(r.is_reference());
        assert_eq!(r.canonical_name(), "kvarn_ref");
    }

    #[test]
    fn legacy_and_mixed_sides_are_handled_explicitly() {
        assert!(resolve_sides("f16", "q8").unwrap().is_none());
        assert!(resolve_sides("4", "3").unwrap().is_none());
        let mixed = resolve_sides("kvarn4", "f16").unwrap_err().to_string();
        assert!(mixed.contains("both K and V"), "{mixed}");
        let mixed = resolve_sides("q8", "kvarn4v2").unwrap_err().to_string();
        assert!(mixed.contains("both K and V"), "{mixed}");
        let bad = resolve_sides("kvarn9", "kvarn9").unwrap_err().to_string();
        assert!(bad.contains("unsupported KVarN"), "{bad}");
        let mismatch = resolve_sides("kvarn4", "kvarn4v2_g64").unwrap_err().to_string();
        assert!(mismatch.contains("group mismatch"), "{mismatch}");
        let one_ref = resolve_sides("kvarn_ref", "kvarn4").unwrap_err().to_string();
        assert!(one_ref.contains("both sides"), "{one_ref}");
    }

    #[test]
    fn every_spec_name_round_trips_through_canonical_name() {
        for name in spec::names() {
            let s = spec::parse(name).unwrap();
            let canon = s.canonical_name();
            assert_eq!(spec::parse(&canon).unwrap(), s, "{name} -> {canon}");
        }
    }
}
