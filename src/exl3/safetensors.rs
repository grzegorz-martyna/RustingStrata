//! Minimal safetensors reader used by the EXL3 loader: mmap-backed, multi-shard aware, little-endian.

use anyhow::{bail, Context, Result};
use memmap2::Mmap;
use serde_json::Value;
use std::collections::{BTreeSet, HashMap};
use std::fs::File;
use std::path::{Component, Path, PathBuf};

/// Safetensors element types we may meet in an EXL3 checkpoint.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum Dtype {
    F32,
    F16,
    BF16,
    F64,
    I16,
    U16,
    I32,
    U32,
    I64,
    U64,
    I8,
    U8,
    Bool,
    Other(String),
}

impl Dtype {
    pub fn parse(s: &str) -> Self {
        match s {
            "F32" => Dtype::F32,
            "F16" => Dtype::F16,
            "BF16" => Dtype::BF16,
            "F64" => Dtype::F64,
            "I16" => Dtype::I16,
            "U16" => Dtype::U16,
            "I32" => Dtype::I32,
            "U32" => Dtype::U32,
            "I64" => Dtype::I64,
            "U64" => Dtype::U64,
            "I8" => Dtype::I8,
            "U8" => Dtype::U8,
            "BOOL" => Dtype::Bool,
            other => Dtype::Other(other.to_string()),
        }
    }

    pub fn elem_bytes(&self) -> Result<usize> {
        Ok(match self {
            Dtype::F32 | Dtype::I32 | Dtype::U32 => 4,
            Dtype::F16 | Dtype::BF16 | Dtype::I16 | Dtype::U16 => 2,
            Dtype::F64 | Dtype::I64 | Dtype::U64 => 8,
            Dtype::I8 | Dtype::U8 | Dtype::Bool => 1,
            Dtype::Other(s) => bail!("unsupported safetensors dtype {s}"),
        })
    }
}

/// Standardized EXL3-KFC bundled sidecar filenames placed beside the backbone shards.
pub const SIDECAR_MTP: &str = "model-mtp-exl3.safetensors";
pub const SIDECAR_VISION: &str = "model-vision-exl3.safetensors";
pub const SIDECAR_NGRAM: &str = "ngram_embedding.safetensors";

/// Optional EXL3-KFC sidecar files discovered in the checkpoint directory (exposed so callers that support MTP,
/// vision or PLE can load them, while backbone-only callers can ignore them).
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct Sidecars {
    pub mtp: Option<PathBuf>,
    pub vision: Option<PathBuf>,
    pub ngram_embedding: Option<PathBuf>,
}

impl Sidecars {
    pub fn is_empty(&self) -> bool {
        self.mtp.is_none() && self.vision.is_none() && self.ngram_embedding.is_none()
    }

    /// `(role, path)` pairs in a stable order.
    pub fn entries(&self) -> Vec<(&'static str, &Path)> {
        let mut out = Vec::new();
        if let Some(p) = &self.mtp { out.push(("mtp", p.as_path())); }
        if let Some(p) = &self.vision { out.push(("vision", p.as_path())); }
        if let Some(p) = &self.ngram_embedding { out.push(("ngram_embedding", p.as_path())); }
        out
    }

    fn detect(files: &[PathBuf]) -> Self {
        let find = |want: &str| files.iter().find(|p| p.file_name().is_some_and(|n| n == want)).cloned();
        Self {
            mtp: find(SIDECAR_MTP),
            vision: find(SIDECAR_VISION),
            ngram_embedding: find(SIDECAR_NGRAM),
        }
    }
}

/// Decode a floating-point tensor payload to `f32` (F32/F16/BF16/F64).
pub fn decode_f32(name: &str, dtype: &Dtype, bytes: &[u8]) -> Result<Vec<f32>> {
    Ok(match dtype {
        Dtype::F32 => bytes.chunks_exact(4).map(|c| f32::from_le_bytes(c.try_into().unwrap())).collect(),
        Dtype::F16 => bytes.chunks_exact(2).map(|c| half::f16::from_le_bytes([c[0], c[1]]).to_f32()).collect(),
        Dtype::BF16 => bytes.chunks_exact(2)
            .map(|c| f32::from_bits((u16::from_le_bytes([c[0], c[1]]) as u32) << 16))
            .collect(),
        Dtype::F64 => bytes.chunks_exact(8).map(|c| f64::from_le_bytes(c.try_into().unwrap()) as f32).collect(),
        other => bail!("{name}: expected F32/F16/BF16/F64, got {other:?}"),
    })
}

/// One tensor entry inside a safetensors shard.
#[derive(Clone, Debug)]
pub struct TensorInfo {
    pub name: String,
    pub dtype: Dtype,
    pub shape: Vec<usize>,
    /// Absolute byte range in the shard mmap (data section offset already applied).
    pub start: usize,
    pub end: usize,
}

impl TensorInfo {
    pub fn numel(&self) -> usize {
        self.shape.iter().copied().product()
    }

    pub fn nbytes(&self) -> usize {
        self.end.saturating_sub(self.start)
    }
}

/// One mmap-backed safetensors shard.
pub struct SafeTensors {
    path: PathBuf,
    mmap: Mmap,
    tensors: HashMap<String, TensorInfo>,
    metadata: HashMap<String, String>,
}

impl SafeTensors {
    pub fn open(path: impl AsRef<Path>) -> Result<Self> {
        let path = path.as_ref().to_path_buf();
        let file = File::open(&path).with_context(|| format!("opening safetensors {}", path.display()))?;
        let mmap = unsafe { Mmap::map(&file) }.with_context(|| format!("mmap {}", path.display()))?;
        if mmap.len() < 8 {
            bail!("{}: safetensors file shorter than 8-byte header", path.display());
        }
        let header_len = u64::from_le_bytes(mmap[..8].try_into().unwrap()) as usize;
        if header_len == 0 || header_len > 512 << 20 {
            bail!("{}: implausible safetensors header length {header_len}", path.display());
        }
        let data_start = 8usize.checked_add(header_len).context("safetensors header overflow")?;
        if data_start > mmap.len() {
            bail!("{}: safetensors header length {header_len} exceeds file", path.display());
        }
        let header: Value = serde_json::from_slice(&mmap[8..data_start])
            .with_context(|| format!("parsing safetensors header {}", path.display()))?;
        let obj = header.as_object().ok_or_else(|| anyhow::anyhow!("{}: header is not an object", path.display()))?;
        let mut tensors = HashMap::new();
        let mut metadata = HashMap::new();
        if let Some(Value::Object(meta)) = obj.get("__metadata__") {
            for (k, v) in meta {
                let s = match v {
                    Value::String(s) => s.clone(),
                    other => other.to_string(),
                };
                metadata.insert(k.clone(), s);
            }
        }
        for (name, entry) in obj {
            if name == "__metadata__" { continue; }
            let e = entry.as_object().ok_or_else(|| anyhow::anyhow!("{name}: tensor entry is not an object"))?;
            let dtype = Dtype::parse(e.get("dtype").and_then(Value::as_str).ok_or_else(|| anyhow::anyhow!("{name}: missing dtype"))?);
            let shape: Vec<usize> = e.get("shape").and_then(Value::as_array)
                .ok_or_else(|| anyhow::anyhow!("{name}: missing shape"))?
                .iter().map(|v| v.as_u64().map(|x| x as usize).ok_or_else(|| anyhow::anyhow!("{name}: bad shape dim")))
                .collect::<Result<_>>()?;
            let offsets = e.get("data_offsets").and_then(Value::as_array)
                .ok_or_else(|| anyhow::anyhow!("{name}: missing data_offsets"))?;
            if offsets.len() != 2 { bail!("{name}: data_offsets must have two entries"); }
            let rel_start = offsets[0].as_u64().ok_or_else(|| anyhow::anyhow!("{name}: bad start"))? as usize;
            let rel_end = offsets[1].as_u64().ok_or_else(|| anyhow::anyhow!("{name}: bad end"))? as usize;
            if rel_end < rel_start { bail!("{name}: inverted data offsets"); }
            let start = data_start.checked_add(rel_start).context("tensor start overflow")?;
            let end = data_start.checked_add(rel_end).context("tensor end overflow")?;
            if end > mmap.len() { bail!("{name}: tensor range {rel_start}..{rel_end} exceeds file"); }
            let elem = dtype.elem_bytes().with_context(|| format!("{name}: dtype"))?;
            let numel: usize = shape.iter().copied().try_fold(1usize, |a, b| a.checked_mul(b)).unwrap_or(usize::MAX);
            if shape.iter().any(|&d| d == 0) || numel == 0 {
                // Empty tensor is legal in safetensors; keep zero-sized range.
            } else if numel.checked_mul(elem) != Some(end - start) {
                bail!("{name}: shape {shape:?} x {elem} B does not match byte range {}", end - start);
            }
            tensors.insert(name.clone(), TensorInfo { name: name.clone(), dtype, shape, start, end });
        }
        Ok(Self { path, mmap, tensors, metadata })
    }

    pub fn path(&self) -> &Path { &self.path }

    /// `__metadata__` string map from the safetensors header.
    pub fn metadata(&self) -> &HashMap<String, String> { &self.metadata }

    pub fn info(&self, name: &str) -> Option<&TensorInfo> { self.tensors.get(name) }

    pub fn bytes(&self, name: &str) -> Result<&[u8]> {
        let info = self.info(name).ok_or_else(|| anyhow::anyhow!("{}: missing tensor {name}", self.path.display()))?;
        Ok(&self.mmap[info.start..info.end])
    }

    pub fn bytes_of(&self, info: &TensorInfo) -> &[u8] {
        &self.mmap[info.start..info.end]
    }

    pub fn names(&self) -> impl Iterator<Item = &str> {
        self.tensors.keys().map(String::as_str)
    }

    /// Read a contiguous floating-point tensor as f32 (F32/F16/BF16/F64; used for scales, biases and aux tables).
    pub fn read_f32(&self, name: &str) -> Result<Vec<f32>> {
        let info = self.info(name).ok_or_else(|| anyhow::anyhow!("missing tensor {name}"))?;
        decode_f32(name, &info.dtype, self.bytes_of(info))
    }

    pub fn read_i16(&self, name: &str) -> Result<Vec<i16>> {
        let info = self.info(name).ok_or_else(|| anyhow::anyhow!("missing tensor {name}"))?;
        if info.dtype != Dtype::I16 && info.dtype != Dtype::U16 {
            bail!("{name}: expected I16/U16, got {:?}", info.dtype);
        }
        Ok(self.bytes_of(info).chunks_exact(2).map(|c| i16::from_le_bytes([c[0], c[1]])).collect())
    }

    pub fn read_u16(&self, name: &str) -> Result<Vec<u16>> {
        Ok(self.read_i16(name)?.into_iter().map(|v| v as u16).collect())
    }

    pub fn read_i64(&self, name: &str) -> Result<Vec<i64>> {
        let info = self.info(name).ok_or_else(|| anyhow::anyhow!("missing tensor {name}"))?;
        match info.dtype {
            Dtype::I64 => Ok(self.bytes_of(info).chunks_exact(8).map(|c| i64::from_le_bytes(c.try_into().unwrap())).collect()),
            Dtype::U64 => Ok(self.bytes_of(info).chunks_exact(8).map(|c| u64::from_le_bytes(c.try_into().unwrap()) as i64).collect()),
            ref other => bail!("{name}: expected I64, got {other:?}"),
        }
    }
}

/// Multi-shard safetensors set indexed by tensor name.
pub struct TensorStore {
    shards: Vec<SafeTensors>,
    index: HashMap<String, (usize, TensorInfo)>,
    total_bytes: usize,
    sidecars: Sidecars,
}

/// Validate that a `weight_map` shard name is a plain relative path confined to the checkpoint directory:
/// no absolute/root/prefix, no `..` or `.` components, no backslashes (so Windows-style separators cannot
/// smuggle traversal on Unix either) and no NUL bytes.
fn validate_shard_name(name: &str) -> Result<()> {
    let reject = |reason: &str| -> anyhow::Error {
        anyhow::anyhow!("weight_map shard {name:?} would escape the checkpoint directory: {reason}")
    };
    if name.is_empty() {
        return Err(reject("empty shard name"));
    }
    if name.contains('\0') {
        return Err(reject("contains a NUL byte"));
    }
    if name.contains('\\') {
        return Err(reject("contains a backslash"));
    }
    let shard = Path::new(name);
    if shard.is_absolute() {
        return Err(reject("absolute path"));
    }
    for component in shard.components() {
        match component {
            Component::Normal(_) => {}
            Component::ParentDir => return Err(reject("contains a `..` component")),
            Component::CurDir => return Err(reject("contains a `.` component")),
            Component::RootDir => return Err(reject("absolute path")),
            Component::Prefix(_) => return Err(reject("has a path prefix")),
        }
    }
    Ok(())
}

/// Canonicalize a checkpoint-internal candidate and require it to resolve under `root_canonical`, so a
/// symlink inside the checkpoint cannot make the loader open a file outside it. Missing shards get a clear
/// "missing" error naming the shard.
fn confine_to_checkpoint(root_canonical: &Path, candidate: &Path, what: &str, name: &str) -> Result<()> {
    let resolved = match std::fs::canonicalize(candidate) {
        Ok(resolved) => resolved,
        Err(err) if err.kind() == std::io::ErrorKind::NotFound => {
            bail!("{what} {name:?} is missing: {}", candidate.display());
        }
        Err(err) => {
            return Err(err).with_context(|| format!("resolving {what} {name:?} at {}", candidate.display()));
        }
    };
    if !resolved.starts_with(root_canonical) {
        bail!(
            "{what} {name:?} escapes the checkpoint directory: {} resolves to {} outside {}",
            candidate.display(),
            resolved.display(),
            root_canonical.display()
        );
    }
    if !resolved.is_file() {
        bail!("{what} {name:?} is not a regular file: {}", candidate.display());
    }
    Ok(())
}

impl TensorStore {
    /// Open a checkpoint directory or a single `.safetensors` file. Multi-shard checkpoints are discovered from
    /// `model.safetensors.index.json`'s `weight_map`, or by scanning `*.safetensors` in sorted order.
    pub fn open(path: impl AsRef<Path>) -> Result<Self> {
        let path = path.as_ref();
        if path.is_file() {
            return Self::from_files(vec![path.to_path_buf()]);
        }
        let root_canonical = std::fs::canonicalize(path)
            .with_context(|| format!("resolving checkpoint directory {}", path.display()))?;
        let index_path = path.join("model.safetensors.index.json");
        let index_file = path.join("quantization_config.json");
        if !index_path.exists() && index_file.exists() {
            // Standard EXL3 layout can keep shards beside quantization_config.json; scan all `.safetensors`.
        }
        if index_path.exists() {
            confine_to_checkpoint(&root_canonical, &index_path, "checkpoint index", "model.safetensors.index.json")?;
            let v: Value = serde_json::from_slice(&std::fs::read(&index_path)
                .with_context(|| format!("reading {}", index_path.display()))?)
                .with_context(|| format!("parsing {}", index_path.display()))?;
            let weight_map = v.get("weight_map").and_then(Value::as_object)
                .ok_or_else(|| anyhow::anyhow!("{}: missing weight_map", index_path.display()))?;
            let mut files: BTreeSet<PathBuf> = BTreeSet::new();
            for file in weight_map.values() {
                let name = file.as_str().ok_or_else(|| anyhow::anyhow!("weight_map value is not a string"))?;
                validate_shard_name(name)?;
                let shard = path.join(name);
                confine_to_checkpoint(&root_canonical, &shard, "weight_map shard", name)?;
                files.insert(shard);
            }
            // EXL3-KFC sidecars live beside the shards and may be absent from the backbone index. Include the
            // standardized filenames when present so MTP/vision/PLE tensors are loadable (or ignorable).
            for sidecar in [SIDECAR_MTP, SIDECAR_VISION, SIDECAR_NGRAM] {
                let p = path.join(sidecar);
                if p.is_file() && !files.iter().any(|f| f.file_name().is_some_and(|n| n == sidecar)) {
                    confine_to_checkpoint(&root_canonical, &p, "checkpoint sidecar", sidecar)?;
                    files.insert(p);
                }
            }
            let mut store = Self::from_files(files.into_iter().collect())?;
            // Prefer the index for lookup ordering, but every referenced tensor must exist.
            for name in weight_map.keys() {
                if !store.index.contains_key(name) { bail!("index references missing tensor {name}"); }
            }
            store.total_bytes = store.index.values().map(|(_, i)| i.nbytes()).sum();
            return Ok(store);
        }
        let mut files: Vec<PathBuf> = std::fs::read_dir(path)
            .with_context(|| format!("reading directory {}", path.display()))?
            .filter_map(|e| e.ok().map(|e| e.path()))
            .filter(|p| p.extension().is_some_and(|x| x == "safetensors"))
            .collect();
        files.sort();
        if files.is_empty() { bail!("{}: no .safetensors files found", path.display()); }
        for file in &files {
            let name = file.file_name().map(|n| n.to_string_lossy().into_owned()).unwrap_or_default();
            confine_to_checkpoint(&root_canonical, file, "checkpoint shard", &name)?;
        }
        Self::from_files(files)
    }

    pub fn from_files(files: Vec<PathBuf>) -> Result<Self> {
        let mut shards = Vec::with_capacity(files.len());
        let mut index = HashMap::new();
        for (si, path) in files.into_iter().enumerate() {
            let st = SafeTensors::open(&path)?;
            for (name, info) in &st.tensors {
                if index.insert(name.clone(), (si, info.clone())).is_some() {
                    bail!("tensor {name} appears in more than one shard");
                }
            }
            shards.push(st);
        }
        let total_bytes = index.values().map(|(_, i)| i.nbytes()).sum();
        let sidecars = Sidecars::detect(&shards.iter().map(|s| s.path.clone()).collect::<Vec<_>>());
        Ok(Self { shards, index, total_bytes, sidecars })
    }

    pub fn shards(&self) -> &[SafeTensors] { &self.shards }

    pub fn total_bytes(&self) -> usize { self.total_bytes }

    /// Standardized EXL3-KFC sidecars found among the opened files.
    pub fn sidecars(&self) -> &Sidecars { &self.sidecars }

    /// Path of the shard holding `name`.
    pub fn shard_path(&self, name: &str) -> Option<&Path> {
        self.index.get(name).and_then(|(si, _)| self.shards.get(*si).map(|s| s.path()))
    }

    /// Whether `name` lives in a known EXL3-KFC sidecar file.
    pub fn is_sidecar_tensor(&self, name: &str) -> bool {
        let Some(p) = self.shard_path(name) else { return false };
        p.file_name().is_some_and(|n| n == SIDECAR_MTP || n == SIDECAR_VISION || n == SIDECAR_NGRAM)
    }

    /// Safetensors `__metadata__` of the shard holding `name`, if present.
    pub fn shard_metadata_for(&self, name: &str) -> Option<&HashMap<String, String>> {
        let (si, _) = self.index.get(name)?;
        Some(self.shards[*si].metadata())
    }

    /// Whether `name` is an EXL3-KFC n-gram/PLE shard tensor (e.g. `...ngram_embedding.shard_N.trellis`)
    /// rather than an EXL3 linear module. Such sidecar tables carry `format=exl3_ngram_trellis` metadata and
    /// have no per-module `suh`/`svh`/markers, so they must be excluded from linear module discovery.
    pub fn is_ngram_tensor(&self, name: &str) -> bool {
        let Some((si, _)) = self.index.get(name) else { return false };
        let shard = &self.shards[*si];
        let is_ngram_file = shard.path().file_name().is_some_and(|n| n == SIDECAR_NGRAM);
        let is_ngram_format = shard.metadata().get("format").is_some_and(|f| f == "exl3_ngram_trellis");
        if !name.ends_with(".trellis") { return false; }
        if is_ngram_format { return true; }
        if !is_ngram_file { return false; }
        // Metadata-less fallback: a `.trellis` in the ngram sidecar without suh/su is a table shard.
        let key = name.trim_end_matches(".trellis");
        !(self.contains(&format!("{key}.suh")) || self.contains(&format!("{key}.su")))
    }

    /// Sum of tensor payload bytes in one safetensors shard file (e.g. an offloaded sidecar table).
    pub fn shard_file_bytes(&self, path: &Path) -> usize {
        self.index.values()
            .filter(|(si, _)| self.shards[*si].path() == path)
            .map(|(_, info)| info.nbytes())
            .sum()
    }

    pub fn contains(&self, name: &str) -> bool { self.index.contains_key(name) }

    pub fn info(&self, name: &str) -> Option<&TensorInfo> { self.index.get(name).map(|(_, i)| i) }

    pub fn bytes(&self, name: &str) -> Result<&[u8]> {
        let (si, info) = self.index.get(name).ok_or_else(|| anyhow::anyhow!("missing tensor {name}"))?;
        Ok(self.shards[*si].bytes_of(info))
    }

    pub fn read_f32(&self, name: &str) -> Result<Vec<f32>> {
        let (si, info) = self.index.get(name).ok_or_else(|| anyhow::anyhow!("missing tensor {name}"))?;
        decode_f32(name, &info.dtype, self.shards[*si].bytes_of(info))
    }

    pub fn read_i16(&self, name: &str) -> Result<Vec<i16>> {
        let (si, info) = self.index.get(name).ok_or_else(|| anyhow::anyhow!("missing tensor {name}"))?;
        if info.dtype != Dtype::I16 && info.dtype != Dtype::U16 {
            bail!("{name}: expected I16/U16, got {:?}", info.dtype);
        }
        Ok(self.shards[*si].bytes_of(info).chunks_exact(2).map(|c| i16::from_le_bytes([c[0], c[1]])).collect())
    }

    /// Zero-copy little-endian aligned view of an I16/U16 tensor payload. `None` when the mapping is unaligned
    /// (or the host is big-endian), in which case callers copy with [`read_i16`](Self::read_i16).
    pub fn i16_slice_opt(&self, name: &str) -> Result<Option<&[i16]>> {
        let (si, info) = self.index.get(name).ok_or_else(|| anyhow::anyhow!("missing tensor {name}"))?;
        if info.dtype != Dtype::I16 && info.dtype != Dtype::U16 {
            bail!("{name}: expected I16/U16, got {:?}", info.dtype);
        }
        let bytes = self.shards[*si].bytes_of(info);
        if !cfg!(target_endian = "little") || bytes.len() % 2 != 0 || (bytes.as_ptr() as usize) % 2 != 0 {
            return Ok(None);
        }
        // SAFETY: the mmap lives as long as `self`, the range is in-bounds, 2-byte aligned and little-endian;
        // I16/U16 bit patterns are valid `i16` values.
        let words = unsafe { std::slice::from_raw_parts(bytes.as_ptr().cast::<i16>(), bytes.len() / 2) };
        Ok(Some(words))
    }

    /// Zero-copy view or a clear error when the tensor is unaligned/not I16.
    pub fn i16_slice(&self, name: &str) -> Result<&[i16]> {
        self.i16_slice_opt(name)?
            .ok_or_else(|| anyhow::anyhow!("{name}: tensor mapping is not 2-byte aligned little-endian"))
    }

    pub fn read_u16(&self, name: &str) -> Result<Vec<u16>> {
        Ok(self.read_i16(name)?.into_iter().map(|v| v as u16).collect())
    }

    pub fn read_i64(&self, name: &str) -> Result<Vec<i64>> {
        let (si, info) = self.index.get(name).ok_or_else(|| anyhow::anyhow!("missing tensor {name}"))?;
        match info.dtype {
            Dtype::I64 => Ok(self.shards[*si].bytes_of(info).chunks_exact(8)
                .map(|c| i64::from_le_bytes(c.try_into().unwrap())).collect()),
            Dtype::U64 => Ok(self.shards[*si].bytes_of(info).chunks_exact(8)
                .map(|c| u64::from_le_bytes(c.try_into().unwrap()) as i64).collect()),
            ref other => bail!("{name}: expected I64, got {other:?}"),
        }
    }

    pub fn names(&self) -> Vec<&str> {
        let mut names: Vec<&str> = self.index.keys().map(String::as_str).collect();
        names.sort_unstable();
        names
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::io::Write;

    pub(crate) fn write_safetensors(path: &Path, tensors: &[(&str, Dtype, Vec<usize>, Vec<u8>)]) {
        let mut header = serde_json::Map::new();
        let mut data = Vec::new();
        for (name, dtype, shape, bytes) in tensors {
            let start = data.len();
            data.extend_from_slice(bytes);
            let end = data.len();
            let dtype_s = match dtype {
                Dtype::F32 => "F32", Dtype::F16 => "F16", Dtype::BF16 => "BF16", Dtype::F64 => "F64",
                Dtype::I16 => "I16", Dtype::U16 => "U16", Dtype::I32 => "I32", Dtype::U32 => "U32",
                Dtype::I64 => "I64", Dtype::U64 => "U64", Dtype::I8 => "I8", Dtype::U8 => "U8",
                Dtype::Bool => "BOOL", Dtype::Other(s) => s.as_str(),
            };
            header.insert(name.to_string(), serde_json::json!({
                "dtype": dtype_s, "shape": shape, "data_offsets": [start, end]
            }));
        }
        let header = serde_json::to_vec(&Value::Object(header)).unwrap();
        let mut f = File::create(path).unwrap();
        f.write_all(&(header.len() as u64).to_le_bytes()).unwrap();
        f.write_all(&header).unwrap();
        f.write_all(&data).unwrap();
    }

    #[test]
    fn reads_tensors_and_offsets() {
        let dir = std::env::temp_dir().join(format!("strata-st-{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        let path = dir.join("model.safetensors");
        let elems: Vec<f32> = vec![1.0, -2.5, 3.25];
        let bytes: Vec<u8> = elems.iter().flat_map(|v| v.to_le_bytes()).collect();
        write_safetensors(&path, &[("w", Dtype::F32, vec![3], bytes)]);
        let st = SafeTensors::open(&path).unwrap();
        assert_eq!(st.info("w").unwrap().shape, vec![3]);
        assert_eq!(st.read_f32("w").unwrap(), elems);
        assert!(st.bytes("missing").is_err());
        std::fs::remove_dir_all(&dir).ok();
    }

    #[test]
    fn reads_bf16_and_discovers_index_shards_and_sidecars() {
        let dir = std::env::temp_dir().join(format!("strata-st-bf16-{}-{}", std::process::id(), unique()));
        std::fs::create_dir_all(&dir).unwrap();
        let bf16: Vec<u8> = [1.0f32, -2.0, 0.5].iter()
            .flat_map(|&x| ((x.to_bits() >> 16) as u16).to_le_bytes())
            .collect();
        // Core shard listed by the HF index plus the three standardized EXL3-KFC sidecars.
        let core = dir.join("model-00001-of-00002.safetensors");
        write_safetensors(&core, &[
            ("model.embed_tokens.weight", Dtype::BF16, vec![2, 2], vec![0u8; 8]),
        ]);
        let mtp = dir.join(SIDECAR_MTP);
        write_safetensors(&mtp, &[("mtp.weight", Dtype::I16, vec![1], vec![7u8, 0])]);
        let vision = dir.join(SIDECAR_VISION);
        write_safetensors(&vision, &[("vision.weight", Dtype::F16, vec![1], vec![0u8, 0x3c])]);
        let ngram = dir.join(SIDECAR_NGRAM);
        write_safetensors(&ngram, &[("per_layer_token_embd.weight", Dtype::BF16, vec![1, 3], bf16)]);
        let index = serde_json::json!({
            "metadata": { "total_size": 8 },
            "weight_map": { "model.embed_tokens.weight": "model-00001-of-00002.safetensors" }
        });
        std::fs::write(dir.join("model.safetensors.index.json"), serde_json::to_vec(&index).unwrap()).unwrap();
        let store = TensorStore::open(&dir).unwrap();
        assert!(store.contains("model.embed_tokens.weight"));
        assert!(store.contains("mtp.weight"));
        assert!(store.contains("vision.weight"));
        assert!(store.contains("per_layer_token_embd.weight"));
        assert_eq!(store.sidecars().mtp.as_deref(), Some(mtp.as_path()));
        assert_eq!(store.sidecars().vision.as_deref(), Some(vision.as_path()));
        assert_eq!(store.sidecars().ngram_embedding.as_deref(), Some(ngram.as_path()));
        assert!(store.is_sidecar_tensor("per_layer_token_embd.weight"));
        assert!(!store.is_sidecar_tensor("model.embed_tokens.weight"));
        assert_eq!(store.shard_path("mtp.weight"), Some(mtp.as_path()));
        assert_eq!(store.read_f32("per_layer_token_embd.weight").unwrap(), vec![1.0, -2.0, 0.5]);
        // F16 + raw SafeTensors metadata access.
        let single = dir.join("single.safetensors");
        write_safetensors(&single, &[("h", Dtype::F16, vec![2], [0u8, 0x3c, 0u8, 0xbc].to_vec())]);
        let st = SafeTensors::open(&single).unwrap();
        assert_eq!(st.read_f32("h").unwrap(), vec![1.0, -1.0]);
        assert!(st.metadata().is_empty());
        std::fs::remove_dir_all(&dir).ok();
    }

    fn temp_ckpt(tag: &str) -> PathBuf {
        let dir = std::env::temp_dir().join(format!("strata-st-{tag}-{}-{}", std::process::id(), unique()));
        std::fs::create_dir_all(&dir).unwrap();
        dir
    }

    fn write_index(dir: &Path, weight_map: serde_json::Value) {
        std::fs::write(
            dir.join("model.safetensors.index.json"),
            serde_json::to_vec(&serde_json::json!({ "weight_map": weight_map })).unwrap(),
        ).unwrap();
    }

    fn open_err(dir: &Path) -> String {
        match TensorStore::open(dir) {
            Ok(_) => panic!("expected TensorStore::open({}) to be rejected", dir.display()),
            Err(e) => format!("{e:#}"),
        }
    }

    fn f32_bytes(v: f32) -> Vec<u8> { v.to_le_bytes().to_vec() }

    #[test]
    fn loads_valid_two_shard_index_with_nested_relative_shard() {
        let dir = temp_ckpt("valid-two-shard");
        let sub = dir.join("sub");
        std::fs::create_dir_all(&sub).unwrap();
        write_safetensors(&dir.join("a.safetensors"), &[("a", Dtype::F32, vec![1], f32_bytes(1.5))]);
        let nested = sub.join("ok.safetensors");
        write_safetensors(&nested, &[("b", Dtype::F32, vec![1], f32_bytes(-2.0))]);
        write_index(&dir, serde_json::json!({ "a": "a.safetensors", "b": "sub/ok.safetensors" }));
        let store = TensorStore::open(&dir).unwrap();
        assert_eq!(store.read_f32("a").unwrap(), vec![1.5]);
        assert_eq!(store.read_f32("b").unwrap(), vec![-2.0]);
        assert_eq!(store.shard_path("b"), Some(nested.as_path()));
        std::fs::remove_dir_all(&dir).ok();
    }

    #[test]
    fn rejects_parent_dir_weight_map_shard() {
        let base = temp_ckpt("parent-dir");
        let dir = base.join("ckpt");
        std::fs::create_dir_all(&dir).unwrap();
        // Real safetensors file outside the checkpoint referencing the indexed tensor name.
        write_safetensors(&base.join("outside.safetensors"), &[("evil", Dtype::F32, vec![1], f32_bytes(42.0))]);
        write_index(&dir, serde_json::json!({ "evil": "../outside.safetensors" }));
        let err = open_err(&dir);
        assert!(err.contains("weight_map"), "{err}");
        assert!(err.contains("shard"), "{err}");
        assert!(err.contains("../outside.safetensors"), "{err}");
        assert!(err.contains("escape"), "{err}");
        std::fs::remove_dir_all(&base).ok();
    }

    #[test]
    fn rejects_absolute_weight_map_shard() {
        let base = temp_ckpt("absolute");
        let dir = base.join("ckpt");
        std::fs::create_dir_all(&dir).unwrap();
        let outside = base.join("outside.safetensors");
        write_safetensors(&outside, &[("evil", Dtype::F32, vec![1], f32_bytes(42.0))]);
        let abs = outside.to_str().unwrap().to_string();
        assert!(Path::new(&abs).is_absolute());
        write_index(&dir, serde_json::json!({ "evil": abs }));
        let err = open_err(&dir);
        assert!(err.contains("weight_map"), "{err}");
        assert!(err.contains("shard"), "{err}");
        assert!(err.contains(&abs), "{err}");
        assert!(err.contains("escape"), "{err}");
        std::fs::remove_dir_all(&base).ok();
    }

    #[test]
    fn rejects_backslash_weight_map_shard() {
        let dir = temp_ckpt("backslash");
        for bad in ["..\\outside.safetensors", "C:\\outside.safetensors"] {
            write_index(&dir, serde_json::json!({ "evil": bad }));
            let err = open_err(&dir);
            assert!(err.contains("weight_map"), "{bad:?}: {err}");
            assert!(err.contains("shard"), "{bad:?}: {err}");
            assert!(err.contains("outside.safetensors"), "{bad:?}: {err}");
            assert!(err.contains("escape"), "{bad:?}: {err}");
        }
        std::fs::remove_dir_all(&dir).ok();
    }

    #[test]
    fn rejects_empty_dot_and_nul_weight_map_shard_names() {
        let dir = temp_ckpt("bad-names");
        for bad in ["", "./ok.safetensors", "sub/../ok.safetensors", "a\0b.safetensors"] {
            write_index(&dir, serde_json::json!({ "evil": bad }));
            let err = open_err(&dir);
            assert!(err.contains("weight_map"), "{bad:?}: {err}");
            assert!(err.contains("shard"), "{bad:?}: {err}");
            assert!(err.contains("escape"), "{bad:?}: {err}");
        }
        std::fs::remove_dir_all(&dir).ok();
    }

    #[test]
    fn missing_index_shard_reports_shard_path() {
        let dir = temp_ckpt("missing");
        write_index(&dir, serde_json::json!({ "x": "missing.safetensors" }));
        let err = open_err(&dir);
        assert!(err.contains("weight_map"), "{err}");
        assert!(err.contains("shard"), "{err}");
        assert!(err.contains("missing"), "{err}");
        assert!(err.contains("missing.safetensors"), "{err}");
        std::fs::remove_dir_all(&dir).ok();
    }

    #[cfg(unix)]
    #[test]
    fn rejects_symlink_weight_map_shard_pointing_outside() {
        use std::os::unix::fs::symlink;
        let base = temp_ckpt("symlink-out");
        let dir = base.join("ckpt");
        std::fs::create_dir_all(&dir).unwrap();
        let outside = base.join("outside.safetensors");
        write_safetensors(&outside, &[("evil", Dtype::F32, vec![1], f32_bytes(42.0))]);
        symlink(&outside, dir.join("shard.safetensors")).unwrap();
        write_index(&dir, serde_json::json!({ "evil": "shard.safetensors" }));
        let err = open_err(&dir);
        assert!(err.contains("weight_map"), "{err}");
        assert!(err.contains("shard"), "{err}");
        assert!(err.contains("escape"), "{err}");
        std::fs::remove_dir_all(&base).ok();
    }

    #[cfg(unix)]
    #[test]
    fn allows_symlink_weight_map_shard_resolving_inside_checkpoint() {
        use std::os::unix::fs::symlink;
        let dir = temp_ckpt("symlink-in");
        write_safetensors(&dir.join("real.safetensors"), &[("x", Dtype::F32, vec![1], f32_bytes(3.0))]);
        let alias = dir.join("alias.safetensors");
        symlink("real.safetensors", &alias).unwrap();
        write_index(&dir, serde_json::json!({ "x": "alias.safetensors" }));
        let store = TensorStore::open(&dir).unwrap();
        assert_eq!(store.read_f32("x").unwrap(), vec![3.0]);
        assert_eq!(store.shard_path("x"), Some(alias.as_path()));
        std::fs::remove_dir_all(&dir).ok();
    }

    #[cfg(unix)]
    #[test]
    fn rejects_symlinked_sidecar_escaping_checkpoint() {
        use std::os::unix::fs::symlink;
        let base = temp_ckpt("sidecar-out");
        let dir = base.join("ckpt");
        std::fs::create_dir_all(&dir).unwrap();
        let outside = base.join("outside.safetensors");
        write_safetensors(&outside, &[("evil", Dtype::F32, vec![1], f32_bytes(7.0))]);
        write_safetensors(&dir.join("model.safetensors"), &[("a", Dtype::F32, vec![1], f32_bytes(1.0))]);
        write_index(&dir, serde_json::json!({ "a": "model.safetensors" }));
        symlink(&outside, dir.join(SIDECAR_MTP)).unwrap();
        let err = open_err(&dir);
        assert!(err.contains("sidecar"), "{err}");
        assert!(err.contains("escape"), "{err}");
        std::fs::remove_dir_all(&base).ok();
    }

    #[cfg(unix)]
    #[test]
    fn rejects_symlinked_scanned_shard_escaping_checkpoint() {
        use std::os::unix::fs::symlink;
        let base = temp_ckpt("scan-out");
        let dir = base.join("ckpt");
        let outside_dir = base.join("outside");
        std::fs::create_dir_all(&dir).unwrap();
        std::fs::create_dir_all(&outside_dir).unwrap();
        let outside = outside_dir.join("outside.safetensors");
        write_safetensors(&outside, &[("evil", Dtype::F32, vec![1], f32_bytes(7.0))]);
        write_safetensors(&dir.join("model.safetensors"), &[("a", Dtype::F32, vec![1], f32_bytes(1.0))]);
        symlink(&outside, dir.join("extra.safetensors")).unwrap();
        let err = open_err(&dir);
        assert!(err.contains("shard"), "{err}");
        assert!(err.contains("escape"), "{err}");
        std::fs::remove_dir_all(&base).ok();
    }

    #[cfg(unix)]
    #[test]
    fn rejects_symlinked_index_escaping_checkpoint() {
        use std::os::unix::fs::symlink;
        let base = temp_ckpt("index-out");
        let dir = base.join("ckpt");
        std::fs::create_dir_all(&dir).unwrap();
        write_safetensors(&dir.join("model.safetensors"), &[("a", Dtype::F32, vec![1], f32_bytes(1.0))]);
        let outside_index = base.join("outside_index.json");
        std::fs::write(&outside_index, serde_json::to_vec(&serde_json::json!({
            "weight_map": { "a": "model.safetensors" }
        })).unwrap()).unwrap();
        symlink(&outside_index, dir.join("model.safetensors.index.json")).unwrap();
        let err = open_err(&dir);
        assert!(err.contains("index"), "{err}");
        assert!(err.contains("escape"), "{err}");
        std::fs::remove_dir_all(&base).ok();
    }

    fn unique() -> u64 {
        use std::hash::{Hash, Hasher};
        let mut h = std::collections::hash_map::DefaultHasher::new();
        std::time::SystemTime::now().hash(&mut h);
        h.finish()
    }
}
