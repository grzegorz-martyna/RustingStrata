//! Clap-free EXL3 inspection and smoke-test seam (`exl3` CLI integration).
//!
//! Reports honest host RAM and device VRAM from the checkpoint headers and residency planner: parameter counts,
//! procedural codebook LUTs, actual vs padded ragged mixed-K payload bytes, and per-module resident/offloaded
//! placement. `--smoke` runs one or more modules through the resolved CPU/CUDA backend and checks finite output
//! (and small-module CUDA vs CPU agreement).

use crate::exl3::backend::{
    CpuExl3Backend, Exl3Backend, Exl3BackendKind, resolve_backend,
};
use crate::exl3::codebook::{Codebook, LUT_BYTES};
use crate::exl3::format::{Exl3Manifest, RAGGED_MANIFEST_KEYS, RaggedExperts, ragged_experts_for_layer};
use crate::exl3::runtime::{
    Exl3Linear, Exl3Model, MemoryReport, NgramEmbedding, OpenOptions, PleTable, Placement, TokenEmbedding,
    inspect_linear,
};
use anyhow::{Context, Result, bail};
use serde_json::{Value, json};
use std::collections::{BTreeSet, HashSet};
use std::io::Write;
use std::path::{Path, PathBuf};

/// Options for one EXL3 inspect/smoke run.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct InspectOptions {
    /// Requested compute backend (`auto` falls back to CPU when CUDA is unavailable).
    pub backend: Exl3BackendKind,
    /// CUDA device index used when opening a GPU handle.
    pub device: usize,
    /// Device memory available to EXL3 weights after fixed allocations (bytes). `0` = host only.
    pub device_budget_bytes: usize,
    /// Decode/prefill workspace and graph-capture reservation on device before weights (bytes).
    pub fixed_device_bytes: usize,
    /// Host-side activation/message workspace reported honestly (bytes).
    pub host_workspace_bytes: usize,
    /// Module keys kept hot on the device when a budget is set.
    pub hot_keys: HashSet<String>,
    /// Module keys selected for the smoke test (empty: smallest linear by parameter count).
    pub modules: Vec<String>,
    /// Run the backend smoke test.
    pub smoke: bool,
    /// Batch rows used by the smoke test (`1` exercises the fused GEMV kernel).
    pub smoke_rows: usize,
    /// Print module keys only in human output (JSON always includes the module list).
    pub list: bool,
    /// Emit JSON instead of the human-readable report.
    pub json: bool,
}

impl Default for InspectOptions {
    fn default() -> Self {
        Self {
            backend: Exl3BackendKind::Auto,
            device: 0,
            device_budget_bytes: 0,
            fixed_device_bytes: 0,
            host_workspace_bytes: 0,
            hot_keys: HashSet::new(),
            modules: Vec::new(),
            smoke: false,
            smoke_rows: 1,
            list: false,
            json: false,
        }
    }
}

/// Parsed CLI invocation.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct CliOptions {
    /// Checkpoint directory containing the manifest and safetensors shards.
    pub model: PathBuf,
    /// Inspect/smoke options.
    pub inspect: InspectOptions,
}

/// A parsed command.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum Command {
    /// `--help` / `-h`.
    Help,
    /// Inspect (and optionally smoke-test) an EXL3 checkpoint.
    Inspect(CliOptions),
}

/// One module's header summary.
#[derive(Clone, Debug, PartialEq)]
pub struct ModuleSummary {
    pub key: String,
    pub k: usize,
    pub n: usize,
    pub parameters: usize,
    pub rate_bits: f32,
    pub codebook: String,
    pub trellis_bytes: usize,
    pub aux_bytes: usize,
    pub total_bytes: usize,
    pub resident_on_device: bool,
    pub placement: String,
}

/// Aggregate ragged mixed-K expert table accounting (actual bytes at each expert's own rate vs padded to widest).
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct RaggedSummary {
    pub tables: usize,
    pub entries: usize,
    pub actual_bytes: usize,
    pub padded_bytes: usize,
    pub saved_bytes: usize,
    pub mixed_k: bool,
    pub half_bit: bool,
    pub rates: Vec<String>,
}

/// Result of one smoke forward.
#[derive(Clone, Debug, PartialEq)]
pub struct SmokeReport {
    pub key: String,
    pub backend: String,
    pub k: usize,
    pub n: usize,
    pub rows: usize,
    pub output_values: usize,
    pub finite: bool,
    pub max_abs_diff: Option<f32>,
    pub max_rel_diff: Option<f32>,
    pub passed: bool,
}

/// Honest inspect report: header/parameter counts, module residency, ragged accounting and memory totals.
#[derive(Clone, Debug)]
pub struct InspectReport {
    pub model: String,
    pub backend: String,
    pub parameters: usize,
    pub modules: Vec<ModuleSummary>,
    pub device_resident_modules: usize,
    pub host_offload_modules: usize,
    pub device_resident_bytes: usize,
    pub host_offload_bytes: usize,
    pub codebooks: Vec<String>,
    pub codebook_lut_bytes: usize,
    pub trellis_bytes: usize,
    pub ragged: Option<RaggedSummary>,
    /// Bundled EXL3-KFC sidecars discovered beside the shards: `(role, path)`.
    pub sidecars: Vec<(String, String)>,
    /// Header-authoritative metadata for `per_layer_token_embd.weight` when present (may be padded vs config).
    pub ple: Option<PleTable>,
    /// EXL3-KFC offloaded n-gram/PLE sidecar metadata when present (`format=exl3_ngram_trellis`).
    pub ngram: Option<NgramEmbedding>,
    /// Token-embedding ring-codec table (`embed_tokens.trellis` + `.signs`) when present.
    pub token_embedding: Option<TokenEmbedding>,
    pub memory: MemoryReport,
    pub summary: String,
    pub smoke: Vec<SmokeReport>,
}

const USAGE: &str = "\
exl3: inspect an EXL3 checkpoint and report honest host RAM / device VRAM

USAGE:
    rustingstrata exl3 [OPTIONS] [MODEL]
    rustingstrata exl3 inspect [OPTIONS] [MODEL]

ARGS:
    <MODEL>                     EXL3 checkpoint directory (manifest + safetensors shards)

OPTIONS:
    -m, --model <PATH>          Checkpoint directory (alternative to positional MODEL)
        --backend <KIND>        Compute backend: auto (default), cpu, or cuda
        --device <N>            CUDA device index for --backend cuda/auto smoke (default 0)
        --vram-mb <MB>          Device budget for EXL3 weights in MiB (alias: --device-budget-mb)
        --device-budget-mb <MB> Device budget for EXL3 weights in MiB
        --fixed-device-mb <MB>  Fixed device workspace/graph reserve subtracted before weights
        --host-workspace-mb <MB> Host activation/message workspace to report
        --hot <KEY>             Keep module KEY hot on device (repeatable, comma-separated allowed)
        --module <KEY>          Module KEY to smoke-test (repeatable; default: smallest linear)
        --smoke                 Run the backend smoke test (fused GEMV for 1 row, GEMM for more)
        --smoke-rows <N>        Smoke batch rows (default 1)
        --list                  List module keys (human output)
        --json                  Emit the report as JSON
    -h, --help                  Print this help
";

/// Parse CLI arguments (without the program name or a leading `exl3`/`inspect` token; those are tolerated).
pub fn parse_args(args: &[String]) -> Result<Command> {
    let mut model: Option<PathBuf> = None;
    let mut opts = InspectOptions::default();
    let mut i = 0usize;
    if args.first().is_some_and(|a| a == "exl3") {
        i = 1;
        if args.get(1).is_some_and(|a| a == "inspect") { i = 2; }
    } else if args.first().is_some_and(|a| a == "inspect") {
        i = 1;
    }
    while i < args.len() {
        let arg = args[i].as_str();
        if arg == "-h" || arg == "--help" { return Ok(Command::Help); }
        if arg == "--json" { opts.json = true; i += 1; continue; }
        if arg == "--smoke" { opts.smoke = true; i += 1; continue; }
        if arg == "--list" { opts.list = true; i += 1; continue; }
        let (flag, inline) = match arg.split_once('=') {
            Some((f, v)) if f.starts_with("--") => (f, Some(v)),
            _ => (arg, None),
        };
        match flag {
            "--model" | "-m" => {
                model = Some(PathBuf::from(take_value(args, &mut i, inline, flag)?));
            }
            "--backend" => {
                let v = take_value(args, &mut i, inline, flag)?;
                opts.backend = Exl3BackendKind::parse(&v)
                    .ok_or_else(|| anyhow::anyhow!("unknown backend {v:?}; expected auto, cpu, or cuda"))?;
            }
            "--device" => {
                let v = take_value(args, &mut i, inline, flag)?;
                opts.device = parse_usize(flag, &v)?;
            }
            "--vram-mb" | "--device-budget-mb" => {
                let v = take_value(args, &mut i, inline, flag)?;
                opts.device_budget_bytes = parse_mb(flag, &v)?;
            }
            "--fixed-device-mb" => {
                let v = take_value(args, &mut i, inline, flag)?;
                opts.fixed_device_bytes = parse_mb(flag, &v)?;
            }
            "--host-workspace-mb" => {
                let v = take_value(args, &mut i, inline, flag)?;
                opts.host_workspace_bytes = parse_mb(flag, &v)?;
            }
            "--hot" => {
                let v = take_value(args, &mut i, inline, flag)?;
                for part in v.split(',') {
                    let key = part.trim();
                    if !key.is_empty() { opts.hot_keys.insert(key.to_string()); }
                }
            }
            "--module" => {
                let v = take_value(args, &mut i, inline, flag)?;
                let key = v.trim();
                if key.is_empty() { bail!("--module: empty module key"); }
                opts.modules.push(key.to_string());
            }
            "--smoke-rows" => {
                let v = take_value(args, &mut i, inline, flag)?;
                opts.smoke_rows = parse_usize(flag, &v)?;
                if opts.smoke_rows == 0 { bail!("--smoke-rows must be >= 1"); }
            }
            _ if arg.starts_with('-') => bail!("unknown option {arg}\n\n{USAGE}"),
            _ => {
                if model.is_some() { bail!("unexpected extra positional argument {arg:?}"); }
                model = Some(PathBuf::from(arg));
            }
        }
        i += 1;
    }
    let model = model.ok_or_else(|| anyhow::anyhow!("missing EXL3 checkpoint path (positional or --model)\n\n{USAGE}"))?;
    Ok(Command::Inspect(CliOptions { model, inspect: opts }))
}

fn take_value(args: &[String], i: &mut usize, inline: Option<&str>, flag: &str) -> Result<String> {
    if let Some(v) = inline { return Ok(v.to_string()); }
    *i += 1;
    args.get(*i).cloned().ok_or_else(|| anyhow::anyhow!("missing value for {flag}"))
}

fn parse_usize(flag: &str, v: &str) -> Result<usize> {
    v.trim().parse::<usize>().map_err(|e| anyhow::anyhow!("{flag}: invalid integer {v:?}: {e}"))
}

fn parse_mb(flag: &str, v: &str) -> Result<usize> {
    let mb: f64 = v.trim().parse().map_err(|e| anyhow::anyhow!("{flag}: invalid megabytes {v:?}: {e}"))?;
    if !mb.is_finite() || mb < 0.0 { bail!("{flag}: megabytes must be finite and >= 0"); }
    let bytes = mb * 1024.0 * 1024.0;
    if bytes > usize::MAX as f64 { bail!("{flag}: value too large"); }
    Ok(bytes.round() as usize)
}

fn rate_label(bits: f32, half: bool) -> String {
    if half { format!("{bits:.1}") } else { format!("{}", bits as u32) }
}

/// Inspect a checkpoint directory without loading trellis payloads.
pub fn inspect(path: impl AsRef<Path>, opts: &InspectOptions) -> Result<InspectReport> {
    let root = path.as_ref().to_path_buf();
    let model = Exl3Model::open(&root).with_context(|| format!("opening EXL3 checkpoint {}", root.display()))?;
    inspect_model(&model, opts)
}

/// Inspect an already opened EXL3 model.
pub fn inspect_model(model: &Exl3Model, opts: &InspectOptions) -> Result<InspectReport> {
    for key in &opts.modules {
        if !model.linear_keys.iter().any(|k| k == key) {
            bail!("unknown EXL3 module {key:?}; use --list to see available modules");
        }
    }
    let open_opts = OpenOptions {
        device_budget_bytes: opts.device_budget_bytes,
        fixed_device_bytes: opts.fixed_device_bytes,
        host_workspace_bytes: opts.host_workspace_bytes,
        hot_keys: opts.hot_keys.clone(),
    };
    let (mgr, memory) = model.plan_residency(&open_opts)?;
    let mut modules = Vec::with_capacity(model.linear_keys.len());
    let mut parameters = 0usize;
    let mut trellis_bytes = 0usize;
    let mut device_resident_modules = 0usize;
    let mut host_offload_modules = 0usize;
    let mut device_resident_bytes = 0usize;
    let mut host_offload_bytes = 0usize;
    for key in &model.linear_keys {
        let meta = inspect_linear(&model.store, key).with_context(|| format!("inspecting {key}"))?;
        let tbl: usize = meta.trellis_shape.iter().try_fold(1usize, |a, &b| a.checked_mul(b))
            .ok_or_else(|| anyhow::anyhow!("{key}: trellis shape overflow"))?;
        let tbytes = tbl.checked_mul(2).ok_or_else(|| anyhow::anyhow!("{key}: trellis byte size overflow"))?;
        let aux_bytes = (meta.k + meta.n) * 4 + if meta.has_bias { meta.n * 4 } else { 0 };
        let total_bytes = tbytes.checked_add(aux_bytes).ok_or_else(|| anyhow::anyhow!("{key}: module byte size overflow"))?;
        let params = meta.k.checked_mul(meta.n).ok_or_else(|| anyhow::anyhow!("{key}: parameter count overflow"))?;
        let placement = mgr.placement(key).unwrap_or(Placement::Host);
        let resident_on_device = placement == Placement::Device;
        if resident_on_device {
            device_resident_modules += 1;
            device_resident_bytes = device_resident_bytes.saturating_add(total_bytes);
        } else {
            host_offload_modules += 1;
            host_offload_bytes = host_offload_bytes.saturating_add(total_bytes);
        }
        parameters = parameters.saturating_add(params);
        trellis_bytes = trellis_bytes.saturating_add(tbytes);
        modules.push(ModuleSummary {
            key: key.clone(),
            k: meta.k,
            n: meta.n,
            parameters: params,
            rate_bits: meta.rate.as_f32(),
            codebook: meta.codebook.name().to_string(),
            trellis_bytes: tbytes,
            aux_bytes,
            total_bytes,
            resident_on_device,
            placement: if resident_on_device { "device".to_string() } else { "host".to_string() },
        });
    }
    let mut codebook_ids: Vec<u8> = model.codebooks_used.iter().copied().collect();
    codebook_ids.sort_unstable();
    let codebooks: Vec<String> = codebook_ids.iter()
        .filter_map(|&id| Codebook::from_id(id).map(|cb| cb.name().to_string()))
        .collect();
    let codebook_lut_bytes = codebook_ids.len() * LUT_BYTES;
    let ragged = ragged_summary(&model)?;
    let sidecars = model.sidecars().entries().into_iter()
        .map(|(role, path)| (role.to_string(), path.display().to_string()))
        .collect();
    let ple = model.ple_table()?;
    let ngram = model.ngram_embedding()?;
    let token_embedding = model.token_embedding().cloned();
    Ok(InspectReport {
        model: model.root.display().to_string(),
        backend: opts.backend.name().to_string(),
        parameters,
        modules,
        device_resident_modules,
        host_offload_modules,
        device_resident_bytes,
        host_offload_bytes,
        codebooks,
        codebook_lut_bytes,
        trellis_bytes,
        ragged,
        sidecars,
        ple,
        ngram,
        token_embedding,
        summary: memory.summary(),
        memory,
        smoke: Vec::new(),
    })
}

fn ragged_summary(model: &Exl3Model) -> Result<Option<RaggedSummary>> {
    let manifest: &Exl3Manifest = &model.manifest;
    let mut tables: Vec<RaggedExperts> = Vec::new();
    let mut collected_layers = false;
    for key in RAGGED_MANIFEST_KEYS {
        let Some(v) = manifest.raw.get(key) else { continue };
        if let Some(o) = v.as_object() {
            if let Some(Value::Object(layers)) = o.get("layers") {
                let mut names: Vec<String> = layers.keys().cloned().collect();
                names.sort();
                for name in names {
                    if let Some(r) = ragged_experts_for_layer(manifest, &name)? { tables.push(r); }
                }
                collected_layers = true;
                break;
            }
            if o.get("experts").is_none() && o.get("table").is_none() && o.get("entries").is_none() {
                let mut names: Vec<String> = o.iter().filter(|(_, v)| v.is_array()).map(|(k, _)| k.clone()).collect();
                if !names.is_empty() {
                    names.sort();
                    for name in names {
                        if let Some(r) = ragged_experts_for_layer(manifest, &name)? { tables.push(r); }
                    }
                    collected_layers = true;
                    break;
                }
            }
        }
    }
    if !collected_layers && tables.is_empty() {
        if let Some(r) = &manifest.ragged_experts { tables.push(r.clone()); }
    }
    if tables.is_empty() {
        // EXL3_MIX may omit a JSON table entirely: derive per-projection tables from each expert's own header.
        tables = model.header_ragged_experts()?.into_iter().map(|(_, r)| r).collect();
    }
    if tables.is_empty() { return Ok(None); }
    let (mut entries, mut actual_bytes, mut padded_bytes) = (0usize, 0usize, 0usize);
    let mut half_bit = false;
    let mut rates: BTreeSet<String> = BTreeSet::new();
    for t in &tables {
        entries += t.len();
        actual_bytes = actual_bytes.saturating_add(t.host_payload_bytes());
        padded_bytes = padded_bytes.saturating_add(t.padded_payload_bytes());
        for e in t.entries() {
            let rate = e.rate()?;
            let cb = e.codebook()?;
            rate.require_codebook(cb)?;
            half_bit |= rate.half;
            rates.insert(rate_label(rate.as_f32(), rate.half));
        }
    }
    let mixed_k = rates.len() > 1;
    Ok(Some(RaggedSummary {
        tables: tables.len(),
        entries,
        actual_bytes,
        padded_bytes,
        saved_bytes: padded_bytes.saturating_sub(actual_bytes),
        mixed_k,
        half_bit,
        rates: rates.into_iter().collect(),
    }))
}

fn select_smoke_keys(model: &Exl3Model, opts: &InspectOptions) -> Result<Vec<String>> {
    if !opts.modules.is_empty() { return Ok(opts.modules.clone()); }
    let mut best: Option<(usize, String)> = None;
    for key in &model.linear_keys {
        let meta = inspect_linear(&model.store, key).with_context(|| format!("inspecting {key}"))?;
        let params = meta.k.saturating_mul(meta.n);
        if best.as_ref().is_none_or(|(p, k)| params < *p || (params == *p && key < k)) {
            best = Some((params, key.clone()));
        }
    }
    Ok(best.map(|(_, k)| vec![k]).unwrap_or_default())
}

fn deterministic_x(k: usize, rows: usize) -> Vec<f32> {
    let mut state = 0x9e37_79b9_7f4a_7c15u64 ^ ((k as u64) << 17) ^ (rows as u64);
    let n = k.saturating_mul(rows);
    let mut x = Vec::with_capacity(n);
    for _ in 0..n {
        state = state.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
        let u = ((state >> 40) as f32) / ((1u64 << 24) as f32);
        x.push((u * 2.0 - 1.0) * 0.5);
    }
    x
}

fn smoke_one(backend: &dyn Exl3Backend, linear: &Exl3Linear, rows: usize) -> Result<SmokeReport> {
    if rows == 0 { bail!("--smoke-rows must be >= 1"); }
    let x = deterministic_x(linear.k, rows);
    let got = backend.forward(linear, None, 0, &x, rows)
        .with_context(|| format!("smoke forward {} on {}", linear.key, backend.name()))?;
    let want_len = rows.checked_mul(linear.n).ok_or_else(|| anyhow::anyhow!("{}: output size overflow", linear.key))?;
    if got.len() != want_len {
        bail!("smoke {}: backend returned {} values, expected {want_len}", linear.key, got.len());
    }
    let finite = got.iter().all(|v| v.is_finite());
    if !finite {
        bail!("smoke {} on {} produced non-finite output", linear.key, backend.name());
    }
    let mut max_abs_diff = None;
    let mut max_rel_diff = None;
    let mut passed = true;
    if backend.name() == "cuda" && linear.k.saturating_mul(linear.n) <= 4_000_000 {
        let cpu = CpuExl3Backend.forward(linear, None, 0, &x, rows)
            .with_context(|| format!("CPU reference forward {}", linear.key))?;
        let mut max_abs = 0.0f32;
        let mut max_rel = 0.0f32;
        let mut scale = 1.0f32;
        for (a, b) in cpu.iter().zip(got.iter()) {
            let d = (a - b).abs();
            max_abs = max_abs.max(d);
            max_rel = max_rel.max(d / a.abs().max(b.abs()).max(1.0));
            scale = scale.max(a.abs());
        }
        max_abs_diff = Some(max_abs);
        max_rel_diff = Some(max_rel);
        passed = max_abs.is_finite() && max_rel.is_finite() && max_abs <= 5e-2 * scale + 1e-3;
        if !passed {
            bail!(
                "smoke {}: CUDA output differs from CPU reference (max_abs {max_abs:e} > tolerance, max_rel {max_rel:e})",
                linear.key
            );
        }
    }
    Ok(SmokeReport {
        key: linear.key.clone(),
        backend: backend.name().to_string(),
        k: linear.k,
        n: linear.n,
        rows,
        output_values: got.len(),
        finite,
        max_abs_diff,
        max_rel_diff,
        passed,
    })
}

/// Execute a parsed CLI invocation, writing human or JSON output to `out`, and return the report.
pub fn execute(options: &CliOptions, out: &mut dyn Write) -> Result<InspectReport> {
    let opts = &options.inspect;
    let model = Exl3Model::open(&options.model)
        .with_context(|| format!("opening EXL3 checkpoint {}", options.model.display()))?;
    let mut report = inspect_model(&model, opts)?;
    if opts.smoke || opts.backend == Exl3BackendKind::Cuda {
        let gpu = match opts.backend {
            Exl3BackendKind::Cpu => None,
            Exl3BackendKind::Cuda => Some(crate::cuda::Gpu::new(opts.device).map_err(|e| {
                anyhow::anyhow!("CUDA unavailable for EXL3 backend: {e:#}")
            })?),
            Exl3BackendKind::Auto => crate::cuda::Gpu::new(opts.device).ok(),
        };
        let backend = resolve_backend(opts.backend, gpu.as_ref())?;
        report.backend = backend.name().to_string();
        if opts.smoke {
            let keys = select_smoke_keys(&model, opts)?;
            if keys.is_empty() { bail!("no EXL3 modules available for --smoke"); }
            for key in keys {
                let linear = model.linear(&key)?;
                report.smoke.push(smoke_one(backend.as_ref(), &linear, opts.smoke_rows)?);
            }
        }
    }
    if opts.json {
        writeln!(out, "{}", serde_json::to_string_pretty(&report_json(&report))?)?;
    } else {
        write_human(&report, opts, out)?;
    }
    Ok(report)
}

/// Run the EXL3 CLI seam and return the process exit code (0 on success; errors propagate for the caller to print).
pub fn run_cli(args: &[String]) -> Result<i32> {
    match parse_args(args)? {
        Command::Help => {
            println!("{USAGE}");
            Ok(0)
        }
        Command::Inspect(options) => {
            let mut out = std::io::stdout().lock();
            execute(&options, &mut out)?;
            Ok(0)
        }
    }
}

fn mib(bytes: usize) -> f64 { bytes as f64 / (1024.0 * 1024.0) }

fn write_human(report: &InspectReport, opts: &InspectOptions, out: &mut dyn Write) -> Result<()> {
    writeln!(out, "EXL3 inspect: {}", report.model)?;
    writeln!(out, "backend: {}", report.backend)?;
    writeln!(
        out,
        "modules: {} ({} device resident, {} host offload) | parameters: {} | trellis bytes: {} ({:.2} MiB)",
        report.modules.len(), report.device_resident_modules, report.host_offload_modules,
        report.parameters, report.trellis_bytes, mib(report.trellis_bytes),
    )?;
    writeln!(
        out,
        "codebooks: {} ({}) | LUT bytes: {} ({:.2} MiB)",
        report.codebooks.len(), report.codebooks.join(", "), report.codebook_lut_bytes, mib(report.codebook_lut_bytes),
    )?;
    if let Some(r) = &report.ragged {
        writeln!(
            out,
            "ragged experts: {} tables, {} entries, actual {} B ({:.2} MiB) vs padded {} B ({:.2} MiB), saved {} B; mixed_k={} half_bit={} rates=[{}]",
            r.tables, r.entries, r.actual_bytes, mib(r.actual_bytes), r.padded_bytes, mib(r.padded_bytes),
            r.saved_bytes, r.mixed_k, r.half_bit, r.rates.join(", "),
        )?;
    } else {
        writeln!(out, "ragged experts: none")?;
    }
    if !report.sidecars.is_empty() {
        let joined = report.sidecars.iter().map(|(r, p)| format!("{r}={p}")).collect::<Vec<_>>().join(", ");
        writeln!(out, "sidecars: {joined}")?;
    }
    if let Some(p) = &report.ple {
        writeln!(
            out,
            "per_layer_token_embd.weight: header shape {:?} ({} B), declared {:?}, padded_beyond_config={}",
            p.shape, p.nbytes, p.declared_shape, p.padded_beyond_config,
        )?;
    }
    if let Some(e) = &report.token_embedding {
        writeln!(
            out,
            "token embedding: {} K={} codebook={} vocab={} row_words={} groups={} group_dim={} hidden={} trellis={} B ({:?}, {:.2} MiB) signs={} B ({:?}) total={:.2} MiB",
            e.key, e.k_rate.as_f32(), e.codebook.name(), e.vocab_size, e.row_words, e.groups,
            e.group_dim, e.hidden_dim, e.trellis_bytes, e.trellis_dtype, mib(e.trellis_bytes),
            e.signs_bytes, e.signs_dtype, mib(e.total_bytes),
        )?;
    }
    if let Some(n) = &report.ngram {
        let rows_note = match n.declared_rows {
            Some(d) if d != n.rows => format!("{d} (header sum {})", n.rows),
            Some(_) => format!("{}", n.rows),
            None => format!("{} (no metadata)", n.rows),
        };
        let format = n.format.as_deref().unwrap_or("unknown");
        let k_bits = n.k_rate.map_or_else(|| "unknown".to_string(), |r| format!("{}", r.as_f32()));
        let codebook = n.codebook.map_or("unknown", |c| c.name());
        let row_dim = n.row_dim.map_or_else(|| "unknown".to_string(), |v| v.to_string());
        let row_words = n.row_words.map_or_else(|| "unknown".to_string(), |v| v.to_string());
        writeln!(
            out,
            "ngram embedding: format={format} K={k_bits} codebook={codebook} row_dim={row_dim} row_words={row_words} rows={rows_note} shards={} table={:.2} MiB head={} B total={:.2} MiB",
            n.shards.len(), mib(n.table_bytes), n.head_bytes, mib(n.total_bytes),
        )?;
        let bias = n.head_bias.as_ref().map_or("none".to_string(), |t| format!("{:?}{:?}", t.dtype, t.shape));
        let offsets = n.head_offsets_values.as_deref().map_or("none".to_string(), |v| format!("{} entries", v.len()));
        let vocab = n.head_vocab_sizes_values.as_deref().map_or("none".to_string(), |v| format!("{} entries", v.len()));
        let mult = n.layer_multipliers_values.as_deref().map_or("none".to_string(), |v| format!("{v:?}"));
        writeln!(out, "  head_bias={bias} head_offsets={offsets} head_vocab_sizes={vocab} layer_multipliers={mult}")?;
    }
    if opts.list && !opts.json {
        for m in &report.modules { writeln!(out, "{}", m.key)?; }
    } else {
        writeln!(
            out,
            "modules:\n  {:<52} {:>6} {:>6} {:>5} {:>7} {:>8} {:>8}  {}",
            "key", "k", "n", "bits", "cb", "bytes", "MiB", "placement",
        )?;
        for m in &report.modules {
            writeln!(
                out,
                "  {:<52} {:>6} {:>6} {:>5.1} {:>7} {:>8} {:>8.2}  {}",
                m.key, m.k, m.n, m.rate_bits, m.codebook, m.total_bytes, mib(m.total_bytes), m.placement,
            )?;
        }
    }
    let mem = &report.memory;
    writeln!(
        out,
        "RAM: {:.2} MiB (weights {:.2}, codebooks {:.2}, aux {:.2}, workspace {:.2})",
        mib(mem.total_ram_bytes), mib(mem.host_weights_bytes), mib(mem.host_codebook_bytes),
        mib(mem.host_aux_bytes), mib(mem.host_workspace_bytes),
    )?;
    writeln!(
        out,
        "VRAM: {:.2} / {:.2} MiB (weights {:.2}, workspace {:.2}, overhead {:.2})",
        mib(mem.total_vram_bytes), mib(mem.budget_vram_bytes), mib(mem.device_weights_bytes),
        mib(mem.device_workspace_bytes), mib(mem.device_overhead_bytes),
    )?;
    writeln!(out, "{}", report.summary)?;
    for s in &report.smoke {
        match (s.max_abs_diff, s.max_rel_diff) {
            (Some(a), Some(r)) => writeln!(
                out,
                "smoke: {} on {} rows={} values={} finite={} passed={} max_abs_diff={a:e} max_rel_diff={r:e}",
                s.key, s.backend, s.rows, s.output_values, s.finite, s.passed,
            )?,
            _ => writeln!(
                out,
                "smoke: {} on {} rows={} values={} finite={} passed={}",
                s.key, s.backend, s.rows, s.output_values, s.finite, s.passed,
            )?,
        }
    }
    Ok(())
}

fn memory_json(m: &MemoryReport) -> Value {
    json!({
        "host_weights_bytes": m.host_weights_bytes,
        "host_codebook_bytes": m.host_codebook_bytes,
        "host_aux_bytes": m.host_aux_bytes,
        "host_workspace_bytes": m.host_workspace_bytes,
        "device_weights_bytes": m.device_weights_bytes,
        "device_workspace_bytes": m.device_workspace_bytes,
        "device_overhead_bytes": m.device_overhead_bytes,
        "total_ram_bytes": m.total_ram_bytes,
        "total_vram_bytes": m.total_vram_bytes,
        "budget_vram_bytes": m.budget_vram_bytes,
    })
}

fn report_json(r: &InspectReport) -> Value {
    json!({
        "model": r.model,
        "backend": r.backend,
        "parameters": r.parameters,
        "modules": r.modules.iter().map(|m| json!({
            "key": m.key,
            "k": m.k,
            "n": m.n,
            "parameters": m.parameters,
            "rate_bits": m.rate_bits,
            "codebook": m.codebook,
            "trellis_bytes": m.trellis_bytes,
            "aux_bytes": m.aux_bytes,
            "total_bytes": m.total_bytes,
            "resident_on_device": m.resident_on_device,
            "placement": m.placement,
        })).collect::<Vec<_>>(),
        "device_resident_modules": r.device_resident_modules,
        "host_offload_modules": r.host_offload_modules,
        "device_resident_bytes": r.device_resident_bytes,
        "host_offload_bytes": r.host_offload_bytes,
        "codebooks": r.codebooks,
        "codebook_lut_bytes": r.codebook_lut_bytes,
        "trellis_bytes": r.trellis_bytes,
        "ragged": r.ragged.as_ref().map(|g| json!({
            "tables": g.tables,
            "entries": g.entries,
            "actual_bytes": g.actual_bytes,
            "padded_bytes": g.padded_bytes,
            "saved_bytes": g.saved_bytes,
            "mixed_k": g.mixed_k,
            "half_bit": g.half_bit,
            "rates": g.rates,
        })),
        "sidecars": r.sidecars.iter().map(|(role, path)| json!({"role": role, "path": path})).collect::<Vec<_>>(),
        "ple": r.ple.as_ref().map(|p| json!({
            "name": p.name,
            "dtype": format!("{:?}", p.dtype),
            "shape": p.shape,
            "nbytes": p.nbytes,
            "declared_shape": p.declared_shape,
            "padded_beyond_config": p.padded_beyond_config,
        })),
        "token_embedding": r.token_embedding.as_ref().map(|e| json!({
            "key": e.key,
            "trellis_name": e.trellis_name,
            "signs_name": e.signs_name,
            "vocab_size": e.vocab_size,
            "row_words": e.row_words,
            "groups": e.groups,
            "group_dim": e.group_dim,
            "hidden_dim": e.hidden_dim,
            "k_bits": e.k_rate.as_f32(),
            "codebook": e.codebook.name(),
            "trellis_dtype": format!("{:?}", e.trellis_dtype),
            "signs_dtype": format!("{:?}", e.signs_dtype),
            "trellis_bytes": e.trellis_bytes,
            "signs_bytes": e.signs_bytes,
            "total_bytes": e.total_bytes,
        })),
        "ngram": r.ngram.as_ref().map(|n| json!({
            "path": n.path.display().to_string(),
            "format": n.format,
            "version": n.version,
            "k_bits": n.k_rate.map(|r| r.as_f32()),
            "codebook": n.codebook.map(|c| c.name()),
            "row_dim": n.row_dim,
            "declared_rows": n.declared_rows,
            "shard_rows": n.shard_rows,
            "rows": n.rows,
            "row_words": n.row_words,
            "shards": n.shards.len(),
            "table_bytes": n.table_bytes,
            "head_bytes": n.head_bytes,
            "total_bytes": n.total_bytes,
            "prefix": n.prefix,
            "head_bias": n.head_bias.as_ref().map(|t| json!({
                "name": t.name, "dtype": format!("{:?}", t.dtype), "shape": t.shape, "nbytes": t.nbytes,
            })),
            "head_offsets": n.head_offsets.as_ref().map(|t| json!({
                "name": t.name, "dtype": format!("{:?}", t.dtype), "shape": t.shape, "nbytes": t.nbytes,
            })),
            "head_vocab_sizes": n.head_vocab_sizes.as_ref().map(|t| json!({
                "name": t.name, "dtype": format!("{:?}", t.dtype), "shape": t.shape, "nbytes": t.nbytes,
            })),
            "layer_multipliers": n.layer_multipliers.as_ref().map(|t| json!({
                "name": t.name, "dtype": format!("{:?}", t.dtype), "shape": t.shape, "nbytes": t.nbytes,
            })),
            "head_offsets_values": n.head_offsets_values,
            "head_vocab_sizes_values": n.head_vocab_sizes_values,
            "layer_multipliers_values": n.layer_multipliers_values,
        })),
        "memory": memory_json(&r.memory),
        "summary": r.summary,
        "smoke": r.smoke.iter().map(|s| json!({
            "key": s.key,
            "backend": s.backend,
            "k": s.k,
            "n": s.n,
            "rows": s.rows,
            "output_values": s.output_values,
            "finite": s.finite,
            "max_abs_diff": s.max_abs_diff,
            "max_rel_diff": s.max_rel_diff,
            "passed": s.passed,
        })).collect::<Vec<_>>(),
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::exl3::format::KRate;
    use crate::exl3::runtime::OpenOptions;
    use crate::exl3::safetensors::Dtype;
    use crate::exl3::trellis::pack_windows_u16;
    use std::time::{SystemTime, UNIX_EPOCH};

    fn temp_dir(tag: &str) -> PathBuf {
        let nanos = SystemTime::now().duration_since(UNIX_EPOCH).unwrap().as_nanos();
        let dir = std::env::temp_dir().join(format!("strata-exl3-cli-{tag}-{}-{nanos}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        dir
    }

    fn write_safetensors(path: &Path, tensors: &[(&str, Dtype, Vec<usize>, Vec<u8>)]) {
        use std::io::Write;
        let mut header = serde_json::Map::new();
        let mut data = Vec::new();
        for (name, dtype, shape, bytes) in tensors {
            let start = data.len();
            data.extend_from_slice(bytes);
            let end = data.len();
            let dtype_s = match dtype {
                Dtype::F32 => "F32", Dtype::F16 => "F16", Dtype::I16 => "I16", Dtype::U16 => "U16",
                Dtype::I32 => "I32", _ => panic!("test writes only F32/F16/I16/I32"),
            };
            header.insert(name.to_string(), json!({
                "dtype": dtype_s, "shape": shape, "data_offsets": [start, end]
            }));
        }
        let header = serde_json::to_vec(&Value::Object(header)).unwrap();
        let mut f = std::fs::File::create(path).unwrap();
        f.write_all(&(header.len() as u64).to_le_bytes()).unwrap();
        f.write_all(&header).unwrap();
        f.write_all(&data).unwrap();
    }

    fn write_safetensors_meta(
        path: &Path,
        metadata: Value,
        tensors: &[(&str, Dtype, Vec<usize>, Vec<u8>)],
    ) {
        use std::io::Write;
        let mut header = serde_json::Map::new();
        header.insert("__metadata__".to_string(), metadata);
        let mut data = Vec::new();
        for (name, dtype, shape, bytes) in tensors {
            let start = data.len();
            data.extend_from_slice(bytes);
            let end = data.len();
            let dtype_s = match dtype {
                Dtype::F32 => "F32", Dtype::F16 => "F16", Dtype::BF16 => "BF16", Dtype::I16 => "I16",
                Dtype::U16 => "U16", Dtype::I32 => "I32", Dtype::I64 => "I64", Dtype::U64 => "U64",
                Dtype::U8 => "U8", Dtype::I8 => "I8", _ => panic!("unsupported test dtype"),
            };
            header.insert(name.to_string(), json!({
                "dtype": dtype_s, "shape": shape, "data_offsets": [start, end]
            }));
        }
        let header = serde_json::to_vec(&Value::Object(header)).unwrap();
        let mut f = std::fs::File::create(path).unwrap();
        f.write_all(&(header.len() as u64).to_le_bytes()).unwrap();
        f.write_all(&header).unwrap();
        f.write_all(&data).unwrap();
    }

    fn add_linear(dir: &Path, key: &str, rate: KRate, cb: Codebook) {
        let (tk, tn) = (8usize, 8usize);
        let words = rate.words_per_tile();
        let mut state = 0x1234_5678u64;
        let mut next = || { state ^= state << 13; state ^= state >> 7; state ^= state << 17; state as u16 };
        let mut trellis = Vec::with_capacity(tk * tn * words);
        for _ in 0..tk * tn {
            let mut windows = [0u16; 256];
            for w in windows.iter_mut() { *w = next(); }
            let packed = pack_windows_u16(&windows, rate).unwrap();
            trellis.extend(packed.iter().map(|&w| w as i16));
        }
        let mut tbytes = Vec::with_capacity(trellis.len() * 2);
        for w in &trellis { tbytes.extend_from_slice(&w.to_le_bytes()); }
        let suh: Vec<f32> = (0..128).map(|i| if i % 2 == 0 { 0.5 } else { -0.25 }).collect();
        let svh: Vec<f32> = (0..128).map(|i| if i % 3 == 0 { 0.75 } else { -0.125 }).collect();
        let suh_b: Vec<u8> = suh.iter().flat_map(|v| v.to_le_bytes()).collect();
        let svh_b: Vec<u8> = svh.iter().flat_map(|v| v.to_le_bytes()).collect();
        let trellis_name = format!("{key}.trellis");
        let suh_name = format!("{key}.suh");
        let svh_name = format!("{key}.svh");
        let mut owned: Vec<(String, Dtype, Vec<usize>, Vec<u8>)> = vec![
            (trellis_name, Dtype::I16, vec![tk, tn, words], tbytes),
            (suh_name, Dtype::F32, vec![128], suh_b),
            (svh_name, Dtype::F32, vec![128], svh_b),
        ];
        match cb {
            Codebook::Inst3 => {}
            Codebook::Mcg => owned.push((format!("{key}.mcg"), Dtype::I32, vec![], 0i32.to_le_bytes().to_vec())),
            Codebook::Mul1 => owned.push((format!("{key}.mul1"), Dtype::I32, vec![], 0i32.to_le_bytes().to_vec())),
        }
        let refs: Vec<(&str, Dtype, Vec<usize>, Vec<u8>)> = owned.iter()
            .map(|(n, d, s, b)| (n.as_str(), d.clone(), s.clone(), b.clone())).collect();
        let shard = dir.join(format!("shard-{}.safetensors", key.replace('.', "_")));
        write_safetensors(&shard, &refs);
    }

    fn add_token_embedding(dir: &Path, key: &str, vocab: usize, groups: usize, rate: KRate) -> (usize, usize) {
        let group_dim = crate::exl3::runtime::TOKEN_EMBEDDING_GROUP_DIM;
        let row_words = groups * (1 + group_dim * rate.x2() as usize / 32);
        let trellis = format!("{key}.trellis");
        let signs = format!("{key}.signs");
        write_safetensors(&dir.join("embed-cli.safetensors"), &[
            (&trellis, Dtype::I16, vec![vocab, row_words], vec![0u8; vocab * row_words * 2]),
            (&signs, Dtype::F16, vec![groups, group_dim], vec![0u8; groups * group_dim * 2]),
        ]);
        (row_words, group_dim)
    }

    fn write_manifest(dir: &Path, ragged: Option<Value>) {
        let mut m = json!({
            "quant_method": "exl3",
            "version": "1.7.4",
            "bits": 4.0,
            "head_bits": 6,
            "codebook": "mul1",
        });
        if let Some(r) = ragged { m["exl3_kfc"] = r; }
        std::fs::write(dir.join("quantization_config.json"), serde_json::to_vec_pretty(&m).unwrap()).unwrap();
    }

    #[test]
    fn parser_defaults_aliases_help_and_errors() {
        assert_eq!(parse_args(&["--help".into()]).unwrap(), Command::Help);
        let Command::Inspect(c) = parse_args(&["model-dir".into()]).unwrap() else { panic!() };
        assert_eq!(c.model, PathBuf::from("model-dir"));
        assert_eq!(c.inspect, InspectOptions::default());
        let args: Vec<String> = [
            "exl3", "inspect", "--model=ckpt", "--backend", "cpu", "--device", "1",
            "--vram-mb", "1024", "--fixed-device-mb=64", "--host-workspace-mb", "2.5",
            "--hot", "a,b", "--hot", "c", "--module", "m1", "--smoke", "--smoke-rows", "3",
            "--list", "--json",
        ].iter().map(|s| s.to_string()).collect();
        let Command::Inspect(c) = parse_args(&args).unwrap() else { panic!() };
        assert_eq!(c.model, PathBuf::from("ckpt"));
        assert_eq!(c.inspect.backend, Exl3BackendKind::Cpu);
        assert_eq!(c.inspect.device, 1);
        assert_eq!(c.inspect.device_budget_bytes, 1024 * 1024 * 1024);
        assert_eq!(c.inspect.fixed_device_bytes, 64 * 1024 * 1024);
        assert_eq!(c.inspect.host_workspace_bytes, (2.5 * 1024.0 * 1024.0) as usize);
        assert_eq!(c.inspect.hot_keys.len(), 3);
        assert!(c.inspect.hot_keys.contains("a") && c.inspect.hot_keys.contains("c"));
        assert_eq!(c.inspect.modules, vec!["m1"]);
        assert!(c.inspect.smoke && c.inspect.list && c.inspect.json);
        assert_eq!(c.inspect.smoke_rows, 3);

        assert!(parse_args(&[]).is_err());
        assert!(parse_args(&["m".into(), "--bogus".into()]).is_err());
        assert!(parse_args(&["m".into(), "--backend".into(), "vulkan".into()]).is_err());
        assert!(parse_args(&["m".into(), "--backend".into()]).is_err());
        assert!(parse_args(&["m".into(), "--vram-mb".into(), "-1".into()]).is_err());
        assert!(parse_args(&["m".into(), "--smoke-rows".into(), "0".into()]).is_err());
        assert!(parse_args(&["a".into(), "b".into()]).is_err());
    }

    #[test]
    fn inspect_reports_honest_memory_ragged_and_cpu_smoke() {
        let dir = temp_dir("inspect");
        let ragged = json!({ "layers": { "0": [
            { "expert_ptr": 0, "k_rate": 2.0, "codebook_id": "3inst", "shape_stride": 64 },
            { "expert_ptr": 64, "k_rate": 3.5, "codebook_id": "mul1", "shape_stride": 64 },
        ]}});
        write_manifest(&dir, Some(ragged));
        add_linear(&dir, "model.layers.0.mlp.experts.0", KRate::new(2, false).unwrap(), Codebook::Inst3);
        add_linear(&dir, "model.layers.0.mlp.experts.1", KRate::new(3, true).unwrap(), Codebook::Mul1);
        let model = Exl3Model::open(&dir).unwrap();
        assert_eq!(model.module_count(), 2);

        let opts = InspectOptions {
            backend: Exl3BackendKind::Cpu,
            // One module fits (5 KiB / 8 KiB each); the 10,000 B budget holds only the hot one.
            device_budget_bytes: 10_000,
            fixed_device_bytes: 0,
            host_workspace_bytes: 4096,
            hot_keys: HashSet::from(["model.layers.0.mlp.experts.1".to_string()]),
            ..InspectOptions::default()
        };
        let report = inspect(&dir, &opts).unwrap();
        assert_eq!(report.parameters, 2 * 128 * 128);
        assert_eq!(report.modules.len(), 2);
        assert_eq!(report.device_resident_modules, 1);
        assert_eq!(report.host_offload_modules, 1);
        assert_eq!(report.device_resident_bytes, report.memory.device_weights_bytes);
        assert_eq!(report.host_offload_bytes, report.memory.host_weights_bytes);
        assert_eq!(report.host_offload_modules, 1);
        // Honor the hot key when planning device residency.
        assert!(report.modules.iter().any(|m| m.key.ends_with("experts.1") && m.resident_on_device));
        assert_eq!(report.codebooks.len(), 2);
        assert_eq!(report.codebook_lut_bytes, 2 * LUT_BYTES);
        let r = report.ragged.as_ref().expect("ragged summary");
        assert_eq!(r.tables, 1);
        assert_eq!(r.entries, 2);
        assert_eq!(r.actual_bytes, 64 * 32 * 2 + 64 * 56 * 2);
        assert_eq!(r.padded_bytes, 2 * 64 * 56 * 2);
        assert_eq!(r.saved_bytes, r.padded_bytes - r.actual_bytes);
        assert!(r.mixed_k && r.half_bit);
        assert!(report.memory.host_workspace_bytes == 4096);
        assert_eq!(report.memory.total_ram_bytes,
            report.memory.host_weights_bytes + report.memory.host_codebook_bytes
                + report.memory.host_aux_bytes + report.memory.host_workspace_bytes);
        assert_eq!(report.memory.total_vram_bytes,
            report.memory.device_weights_bytes + report.memory.device_workspace_bytes
                + report.memory.device_overhead_bytes);
        assert!(report.summary.contains("exl3 memory"));

        // JSON + CPU smoke via the CLI seam, deterministic 2-row GEMM path.
        let cli = CliOptions {
            model: dir.clone(),
            inspect: InspectOptions {
                backend: Exl3BackendKind::Cpu,
                smoke: true,
                smoke_rows: 2,
                json: true,
                device_budget_bytes: 10_000,
                ..InspectOptions::default()
            },
        };
        let mut out = Vec::new();
        let report = execute(&cli, &mut out).unwrap();
        assert_eq!(report.smoke.len(), 1);
        let s = &report.smoke[0];
        assert_eq!(s.backend, "cpu");
        assert_eq!(s.rows, 2);
        assert_eq!(s.output_values, 2 * 128);
        assert!(s.finite && s.passed);
        let parsed: Value = serde_json::from_slice(&out).unwrap();
        assert_eq!(parsed["parameters"], 2 * 128 * 128);
        assert_eq!(parsed["codebook_lut_bytes"], 2 * LUT_BYTES);
        assert_eq!(parsed["smoke"][0]["passed"], true);
        assert_eq!(parsed["ragged"]["mixed_k"], true);

        // Selecting an explicit module and human output keeps the memory report.
        let cli = CliOptions {
            model: dir.clone(),
            inspect: InspectOptions {
                backend: Exl3BackendKind::Cpu,
                modules: vec!["model.layers.0.mlp.experts.0".into()],
                smoke: true,
                list: true,
                ..InspectOptions::default()
            },
        };
        let mut out = Vec::new();
        let report = execute(&cli, &mut out).unwrap();
        assert_eq!(report.smoke[0].key, "model.layers.0.mlp.experts.0");
        let text = String::from_utf8(out).unwrap();
        assert!(text.contains("model.layers.0.mlp.experts.0"));
        assert!(text.contains("exl3 memory"));
        assert!(text.contains("smoke:"));
        assert!(text.contains("ragged experts:"));

        // Unknown module is rejected clearly.
        let bad = CliOptions {
            model: dir.clone(),
            inspect: InspectOptions { modules: vec!["nope".into()], ..InspectOptions::default() },
        };
        assert!(execute(&bad, &mut Vec::new()).is_err());

        // Explicit CUDA on a machine without a usable driver/GPU reports "CUDA unavailable".
        if crate::cuda::Gpu::new(0).is_err() {
            let cli = CliOptions {
                model: dir.clone(),
                inspect: InspectOptions { backend: Exl3BackendKind::Cuda, ..InspectOptions::default() },
            };
            let err = execute(&cli, &mut Vec::new()).unwrap_err().to_string();
            assert!(err.contains("CUDA unavailable"), "{err}");
        }
        std::fs::remove_dir_all(&dir).ok();
    }

    #[test]
    fn inspect_reports_token_embedding_and_excludes_it_from_smoke() {
        let dir = temp_dir("token-embedding");
        write_manifest(&dir, None);
        let linear_key = "model.layers.0.self_attn.q_proj";
        add_linear(&dir, linear_key, KRate::new(4, false).unwrap(), Codebook::Mul1);
        let emb_key = "model.language_model.embed_tokens";
        let rate = KRate::new(2, false).unwrap();
        let (vocab, groups) = (4usize, 2usize);
        let (row_words, group_dim) = add_token_embedding(&dir, emb_key, vocab, groups, rate);
        let opts = InspectOptions {
            backend: Exl3BackendKind::Cpu,
            json: true,
            smoke: true,
            smoke_rows: 2,
            ..InspectOptions::default()
        };
        let cli = CliOptions { model: dir.clone(), inspect: opts };
        let mut out = Vec::new();
        let report = execute(&cli, &mut out).unwrap();
        assert_eq!(report.modules.len(), 1);
        // Default smoke selection only considers linear modules, never the token-embedding table.
        assert_eq!(report.smoke.len(), 1);
        assert_eq!(report.smoke[0].key, linear_key);
        assert!(report.smoke[0].passed && report.smoke[0].finite);
        let e = report.token_embedding.as_ref().expect("token embedding metadata");
        assert_eq!(e.key, emb_key);
        assert_eq!(e.vocab_size, vocab);
        assert_eq!(e.row_words, row_words);
        assert_eq!(e.groups, groups);
        assert_eq!(e.group_dim, group_dim);
        assert_eq!(e.hidden_dim, groups * group_dim);
        assert_eq!(e.k_rate, rate);
        assert_eq!(e.codebook, Codebook::Mul1);
        assert_eq!(e.total_bytes, vocab * row_words * 2 + groups * group_dim * 2);
        assert!(report.memory.host_aux_bytes >= e.total_bytes);
        let parsed: Value = serde_json::from_slice(&out).unwrap();
        assert_eq!(parsed["token_embedding"]["key"], emb_key);
        assert_eq!(parsed["token_embedding"]["vocab_size"], vocab);
        assert_eq!(parsed["token_embedding"]["row_words"], row_words);
        assert_eq!(parsed["token_embedding"]["groups"], groups);
        assert_eq!(parsed["token_embedding"]["group_dim"], group_dim);
        assert_eq!(parsed["token_embedding"]["hidden_dim"], groups * group_dim);
        assert_eq!(parsed["token_embedding"]["k_bits"], 2.0);
        assert_eq!(parsed["token_embedding"]["codebook"], "mul1");
        assert_eq!(parsed["token_embedding"]["total_bytes"], json!(e.total_bytes));

        // Human output reports the embedding separately from linear modules.
        let cli = CliOptions {
            model: dir.clone(),
            inspect: InspectOptions {
                backend: Exl3BackendKind::Cpu,
                modules: vec![linear_key.into()],
                smoke: true,
                ..InspectOptions::default()
            },
        };
        let mut out = Vec::new();
        execute(&cli, &mut out).unwrap();
        let text = String::from_utf8(out).unwrap();
        assert!(text.contains("token embedding:"), "{text}");
        assert!(text.contains(emb_key), "{text}");
        assert!(text.contains("K=2 codebook=mul1"), "{text}");
        std::fs::remove_dir_all(&dir).ok();
    }

    #[test]
    fn inspect_reports_ngram_sidecar_metadata_and_memory() {
        let dir = temp_dir("ngram-report");
        write_manifest(&dir, None);
        add_linear(&dir, "model.layers.0.self_attn.q_proj", KRate::new(4, false).unwrap(), Codebook::Mul1);
        let prefix = "model.language_model.layers.1.ple.ple_embedding.ngram_embedding";
        let i64_bytes = |v: &[i64]| -> Vec<u8> { v.iter().flat_map(|x| x.to_le_bytes()).collect() };
        let owned: Vec<(String, Dtype, Vec<usize>, Vec<u8>)> = vec![
            (format!("{prefix}.shard_0.trellis"), Dtype::I16, vec![2, 65], vec![0u8; 2 * 65 * 2]),
            (format!("{prefix}.head_bias"), Dtype::F16, vec![16, 128], vec![0u8; 16 * 128 * 2]),
            (format!("{prefix}.head_offsets"), Dtype::I64, vec![16], i64_bytes(&[0; 16])),
            (format!("{prefix}.head_vocab_sizes"), Dtype::I64, vec![16], i64_bytes(&[0; 16])),
            (format!("{prefix}.layer_multipliers"), Dtype::I64, vec![3], i64_bytes(&[1, 2, 3])),
        ];
        let refs: Vec<(&str, Dtype, Vec<usize>, Vec<u8>)> = owned.iter()
            .map(|(n, d, s, b)| (n.as_str(), d.clone(), s.clone(), b.clone())).collect();
        write_safetensors_meta(
            &dir.join(crate::exl3::safetensors::SIDECAR_NGRAM),
            json!({
                "format": "exl3_ngram_trellis", "version": "1", "K": "8", "codebook": "mul1",
                "row_dim": "128", "rows": "2", "shard_rows": "2"
            }),
            &refs,
        );
        let opts = InspectOptions { backend: Exl3BackendKind::Cpu, json: true, ..InspectOptions::default() };
        let report = inspect(&dir, &opts).unwrap();
        assert_eq!(report.modules.len(), 1);
        let n = report.ngram.as_ref().expect("ngram metadata");
        assert_eq!(n.rows, 2);
        assert_eq!(n.row_words, Some(65));
        assert_eq!(n.shards.len(), 1);
        assert_eq!(n.k_rate, Some(KRate::new(8, false).unwrap()));
        assert!(report.memory.host_aux_bytes >= n.total_bytes);
        let json = report_json(&report);
        assert_eq!(json["ngram"]["shards"], 1);
        assert_eq!(json["ngram"]["rows"], 2);
        assert_eq!(json["ngram"]["row_dim"], 128);
        assert_eq!(json["ngram"]["k_bits"], 8.0);
        assert_eq!(json["ngram"]["layer_multipliers_values"], json!([1, 2, 3]));
        let cli = CliOptions {
            model: dir.clone(),
            inspect: InspectOptions { backend: Exl3BackendKind::Cpu, ..InspectOptions::default() },
        };
        let mut out = Vec::new();
        execute(&cli, &mut out).unwrap();
        let text = String::from_utf8(out).unwrap();
        assert!(text.contains("ngram embedding:"), "{text}");
        assert!(text.contains("shards=1"), "{text}");
        std::fs::remove_dir_all(&dir).ok();
    }

    #[test]
    fn run_cli_help_and_missing_checkpoint_are_clear() {
        assert_eq!(run_cli(&["--help".into()]).unwrap(), 0);
        assert!(run_cli(&["/definitely/not/an/exl3/checkpoint".into()]).is_err());
    }

    #[test]
    fn store_and_residency_helpers_are_accessible() {
        // Guard against accidental API drift of types re-exported by the CLI.
        let _ = OpenOptions::default();
    }
}
