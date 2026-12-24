//! Minimal safetensors reader used by the EXL3 loader: mmap-backed, multi-shard aware, little-endian.

use anyhow::{bail, Context, Result};
use memmap2::Mmap;
use serde_json::Value;
use std::collections::{BTreeSet, HashMap};
use std::fs::File;
use std::path::{Path, PathBuf};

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
        Ok(Self { path, mmap, tensors })
    }

    pub fn path(&self) -> &Path { &self.path }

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

    /// Read a contiguous f32 tensor (used for scales/biases in tests and aux tables).
    pub fn read_f32(&self, name: &str) -> Result<Vec<f32>> {
        let info = self.info(name).ok_or_else(|| anyhow::anyhow!("missing tensor {name}"))?;
        let bytes = self.bytes_of(info);
        match info.dtype {
            Dtype::F32 => Ok(bytes.chunks_exact(4).map(|c| f32::from_le_bytes(c.try_into().unwrap())).collect()),
            Dtype::F16 => Ok(bytes.chunks_exact(2).map(|c| half::f16::from_le_bytes([c[0], c[1]]).to_f32()).collect()),
            ref d => bail!("{name}: expected F32/F16, got {d:?}"),
        }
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
}

/// Multi-shard safetensors set indexed by tensor name.
pub struct TensorStore {
    shards: Vec<SafeTensors>,
    index: HashMap<String, (usize, TensorInfo)>,
    total_bytes: usize,
}

impl TensorStore {
    /// Open a checkpoint directory or a single `.safetensors` file. Multi-shard checkpoints are discovered from
    /// `model.safetensors.index.json`'s `weight_map`, or by scanning `*.safetensors` in sorted order.
    pub fn open(path: impl AsRef<Path>) -> Result<Self> {
        let path = path.as_ref();
        if path.is_file() {
            return Self::from_files(vec![path.to_path_buf()]);
        }
        let index_path = path.join("model.safetensors.index.json");
        let index_file = path.join("quantization_config.json");
        if !index_path.exists() && index_file.exists() {
            // Standard EXL3 layout can keep shards beside quantization_config.json; scan all `.safetensors`.
        }
        if index_path.exists() {
            let v: Value = serde_json::from_slice(&std::fs::read(&index_path)
                .with_context(|| format!("reading {}", index_path.display()))?)
                .with_context(|| format!("parsing {}", index_path.display()))?;
            let weight_map = v.get("weight_map").and_then(Value::as_object)
                .ok_or_else(|| anyhow::anyhow!("{}: missing weight_map", index_path.display()))?;
            let mut files: BTreeSet<PathBuf> = BTreeSet::new();
            for file in weight_map.values() {
                let name = file.as_str().ok_or_else(|| anyhow::anyhow!("weight_map value is not a string"))?;
                files.insert(path.join(name));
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
        Ok(Self { shards, index, total_bytes })
    }

    pub fn shards(&self) -> &[SafeTensors] { &self.shards }

    pub fn total_bytes(&self) -> usize { self.total_bytes }

    pub fn contains(&self, name: &str) -> bool { self.index.contains_key(name) }

    pub fn info(&self, name: &str) -> Option<&TensorInfo> { self.index.get(name).map(|(_, i)| i) }

    pub fn bytes(&self, name: &str) -> Result<&[u8]> {
        let (si, info) = self.index.get(name).ok_or_else(|| anyhow::anyhow!("missing tensor {name}"))?;
        Ok(self.shards[*si].bytes_of(info))
    }

    pub fn read_f32(&self, name: &str) -> Result<Vec<f32>> {
        let (si, info) = self.index.get(name).ok_or_else(|| anyhow::anyhow!("missing tensor {name}"))?;
        let bytes = self.shards[*si].bytes_of(info);
        match info.dtype {
            Dtype::F32 => Ok(bytes.chunks_exact(4).map(|c| f32::from_le_bytes(c.try_into().unwrap())).collect()),
            Dtype::F16 => Ok(bytes.chunks_exact(2).map(|c| half::f16::from_le_bytes([c[0], c[1]]).to_f32()).collect()),
            ref d => bail!("{name}: expected F32/F16, got {d:?}"),
        }
    }

    pub fn read_i16(&self, name: &str) -> Result<Vec<i16>> {
        let (si, info) = self.index.get(name).ok_or_else(|| anyhow::anyhow!("missing tensor {name}"))?;
        if info.dtype != Dtype::I16 && info.dtype != Dtype::U16 {
            bail!("{name}: expected I16/U16, got {:?}", info.dtype);
        }
        Ok(self.shards[*si].bytes_of(info).chunks_exact(2).map(|c| i16::from_le_bytes([c[0], c[1]])).collect())
    }

    pub fn read_u16(&self, name: &str) -> Result<Vec<u16>> {
        Ok(self.read_i16(name)?.into_iter().map(|v| v as u16).collect())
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
}
