//! Ring-codec embedding tables and hashed n-gram lookup (`exl3_ngram_trellis` / token embeddings).
//!
//! A ring is a tail-biting trellis over the `mul1` codebook plus an fp16 scale, packed as
//! `(1 + dim * K / 16)` little-endian `u16` words: word 0 is the fp16 scale, the remaining words hold the
//! `dim * K` bit stream where bits `[i*K, (i+1)*K)` are the low `K` bits of position `i`'s state. State `i`
//! stacks the symbols of positions `i, i-1, ...` from bit 0 up (16 bits total, wrapping modulo `dim`).
//!
//! N-gram rows are one ring plus a per-head bias: `row[i] = decode_mul1(state_i) * scale + head_bias[head]`.
//! Token embedding rows are zero-padded to `GROUP_DIM = 256`, split into groups (one ring each), and each
//! decoded group is rotated by the orthonormal Walsh-Hadamard transform and multiplied by `signs[g]`.
//!
//! Reference: exllamav3 `modules/quant/exl3_lib/ngram_codec.py`, `modules/embedding.py`,
//! `modules/ngram_embedding.py`, and `exllamav3_ext/ngram.cu`.

use crate::exl3::codebook::{decode_mul1, Codebook};
use crate::exl3::format::KRate;
use crate::exl3::runtime::{Exl3Model, NgramEmbedding, TOKEN_EMBEDDING_GROUP_DIM};
use crate::exl3::safetensors::TensorStore;
use anyhow::{bail, Context, Result};
use half::f16;

/// Default n-gram ring width in the reference codec (`ROW_DIM = 160`); real tables may be narrower.
pub const NGRAM_ROW_DIM: usize = 160;

fn integer_k(rate: KRate, what: &str) -> Result<u8> {
    if rate.half {
        bail!(
            "{what}: ring codec requires an integer K in 1..=8, got {:.1} (half-bit rates are only defined for 3-D linear tiles)",
            rate.as_f32()
        );
    }
    if !(1..=8).contains(&rate.bits) {
        bail!("{what}: invalid ring-codec K {}", rate.as_f32());
    }
    Ok(rate.bits)
}

/// Number of ring positions encoded by `words` packed words at integer rate `k`.
pub fn ring_dim(words: usize, k: u8) -> Result<usize> {
    if !(1..=8).contains(&k) {
        bail!("ring codec K must be an integer in 1..=8, got {k}");
    }
    if words < 2 {
        bail!("ring needs at least a scale word plus one payload word, got {words} words");
    }
    let payload_bits = (words - 1)
        .checked_mul(16)
        .ok_or_else(|| anyhow::anyhow!("ring word count overflow"))?;
    if payload_bits % usize::from(k) != 0 {
        bail!("ring payload ({payload_bits} bits) is not divisible by K={k}");
    }
    let dim = payload_bits / usize::from(k);
    if dim == 0 || dim % 16 != 0 {
        bail!("ring dimension {dim} (words={words}, K={k}) must be a non-zero multiple of 16");
    }
    Ok(dim)
}

/// Packed words per ring for `dim` positions at integer rate `k`.
pub fn words_for_ring(k: u8, dim: usize) -> Result<usize> {
    if !(1..=8).contains(&k) {
        bail!("ring codec K must be an integer in 1..=8, got {k}");
    }
    if dim == 0 || dim % 16 != 0 {
        bail!("ring dimension {dim} must be a non-zero multiple of 16");
    }
    let bits = dim
        .checked_mul(usize::from(k))
        .ok_or_else(|| anyhow::anyhow!("ring bit count overflow"))?;
    if bits % 16 != 0 {
        bail!("ring with dim={dim} and K={k} does not pack into whole 16-bit words");
    }
    Ok(1 + bits / 16)
}

/// Pack one ring from per-position trellis states (only their low `K` bits are stored) and an fp16 scale.
pub fn pack_ring_row(states: &[u16], scale: f16, k: u8) -> Result<Vec<u16>> {
    let words = words_for_ring(k, states.len())?;
    let mask = (1u32 << k) - 1;
    let mut out = vec![0u16; words];
    out[0] = scale.to_bits();
    for (i, &state) in states.iter().enumerate() {
        let sym = u32::from(state) & mask;
        for bit_in_symbol in 0..usize::from(k) {
            if (sym >> bit_in_symbol) & 1 == 0 {
                continue;
            }
            let bit = i * usize::from(k) + bit_in_symbol;
            let wi = 1 + (bit >> 4);
            out[wi] |= 1u16 << (bit & 15);
        }
    }
    Ok(out)
}

/// Unpack one ring into the 16-bit stacked states at every position and its fp32 scale.
pub fn unpack_ring_row(packed: &[u16], k: u8) -> Result<(Vec<u16>, f32)> {
    let dim = ring_dim(packed.len(), k)?;
    let scale = f16::from_bits(packed[0]).to_f32();
    let stream = &packed[1..];
    let nwords = stream.len();
    let k_usize = usize::from(k);
    let mask = (1u32 << k) - 1;
    let mut symbols = vec![0u16; dim];
    for (i, sym) in symbols.iter_mut().enumerate() {
        let bit = i * k_usize;
        let wi = bit >> 4;
        let shift = bit & 15;
        let lo = u32::from(stream[wi]);
        let hi = u32::from(stream[(wi + 1) % nwords]);
        let window = lo | (hi << 16);
        *sym = ((window >> shift) & mask) as u16;
    }
    let mut states = vec![0u16; dim];
    let steps = (15 + k_usize) / k_usize;
    for j in 0..steps {
        let shift = j * k_usize;
        for i in 0..dim {
            // `torch.roll(symbols, j)`: position i takes the symbol j positions earlier modulo dim.
            let src = symbols[(i + dim - (j % dim)) % dim];
            states[i] |= (u32::from(src) << shift) as u16;
        }
    }
    Ok((states, scale))
}

/// Decode one ring into `dim` fp32 values: `decode_mul1(state_i) * scale`.
pub fn decode_ring_row(packed: &[u16], k: u8) -> Result<Vec<f32>> {
    let (states, scale) = unpack_ring_row(packed, k)?;
    Ok(states
        .into_iter()
        .map(|state| decode_mul1(state).to_f32() * scale)
        .collect())
}

/// Orthonormal Walsh-Hadamard transform over the whole slice (power-of-two length), butterfly order of the
/// reference dequant kernel. Applies the transform in place.
pub fn hadamard_rotate(x: &mut [f32]) -> Result<()> {
    let n = x.len();
    if n == 0 || !n.is_power_of_two() {
        bail!("Hadamard rotation needs a non-zero power-of-two length, got {n}");
    }
    let mut h = 1usize;
    while h < n {
        let step = h * 2;
        for base in (0..n).step_by(step) {
            for i in 0..h {
                let a = x[base + i];
                let b = x[base + i + h];
                x[base + i] = a + b;
                x[base + i + h] = a - b;
            }
        }
        h = step;
    }
    let norm = (n as f32).sqrt().recip();
    for v in x.iter_mut() {
        *v *= norm;
    }
    Ok(())
}

/// Decode one n-gram row ring and add the optional per-head bias.
pub fn decode_ngram_row(packed: &[u16], k: u8, head_bias: Option<&[f32]>) -> Result<Vec<f32>> {
    let mut out = decode_ring_row(packed, k)?;
    if let Some(bias) = head_bias {
        if bias.len() != out.len() {
            bail!("ngram head_bias length {} != row_dim {}", bias.len(), out.len());
        }
        for (v, b) in out.iter_mut().zip(bias) {
            *v += *b;
        }
    }
    Ok(out)
}

/// Decode one token-embedding row: each 256-wide group is unrotated to `decode_mul1(state) * scale`,
/// Hadamard-rotated, multiplied by its sign vector, and concatenated then truncated to `hidden_dim`.
pub fn decode_token_embedding_row(
    packed_row: &[u16],
    k: u8,
    signs: &[f32],
    groups: usize,
    hidden_dim: usize,
) -> Result<Vec<f32>> {
    let group_dim = TOKEN_EMBEDDING_GROUP_DIM;
    if groups == 0 || hidden_dim == 0 || hidden_dim > groups.saturating_mul(group_dim) {
        bail!(
            "token embedding dimensions invalid: groups={groups} group_dim={group_dim} hidden_dim={hidden_dim}"
        );
    }
    if signs.len() != groups.saturating_mul(group_dim) {
        bail!(
            "token embedding signs length {} != groups*group_dim {}",
            signs.len(),
            groups.saturating_mul(group_dim)
        );
    }
    let group_words = words_for_ring(k, group_dim)?;
    let expected = groups
        .checked_mul(group_words)
        .ok_or_else(|| anyhow::anyhow!("token embedding row word count overflow"))?;
    if packed_row.len() != expected {
        bail!(
            "token embedding row has {} words, expected {expected} (groups={groups}, K={k}, group_words={group_words})",
            packed_row.len()
        );
    }
    let mut out = Vec::with_capacity(groups * group_dim);
    for g in 0..groups {
        let ring = &packed_row[g * group_words..(g + 1) * group_words];
        let mut vals = decode_ring_row(ring, k)?;
        hadamard_rotate(&mut vals)?;
        let sign_row = &signs[g * group_dim..(g + 1) * group_dim];
        for (v, s) in vals.iter_mut().zip(sign_row) {
            *v *= *s;
        }
        out.extend_from_slice(&vals);
    }
    out.truncate(hidden_dim);
    Ok(out)
}

/// Loaded, validated view of an `exl3_ngram_trellis` sidecar for row decoding and hashed n-gram lookups.
/// Table payloads stay in the store's mmap and are decoded per row on demand.
#[derive(Clone, Debug)]
pub struct NgramEmbeddingTable {
    pub meta: NgramEmbedding,
    pub k: u8,
    pub row_dim: usize,
    pub row_words: usize,
    pub num_heads: usize,
    pub ngram_size: usize,
    pub heads_per_ngram: usize,
    pub head_offsets: Vec<i64>,
    pub head_vocab_sizes: Vec<i64>,
    pub layer_multipliers: Vec<i64>,
    pub head_bias: Option<Vec<f32>>,
    shard_ends: Vec<usize>,
}

impl NgramEmbeddingTable {
    pub fn from_meta(store: &TensorStore, meta: NgramEmbedding) -> Result<Self> {
        if let Some(format) = meta.format.as_deref() {
            if format != "exl3_ngram_trellis" {
                bail!("ngram sidecar: unsupported format {format:?} (expected exl3_ngram_trellis)");
            }
        }
        if let Some(codebook) = meta.codebook {
            if codebook != Codebook::Mul1 {
                bail!("ngram sidecar: ring codec requires mul1, got {}", codebook.name());
            }
        }
        let row_words = meta.row_words.ok_or_else(|| anyhow::anyhow!("ngram sidecar: no trellis shards"))?;
        let k = match meta.k_rate {
            Some(rate) => integer_k(rate, "ngram sidecar")?,
            None => {
                // Fall back to the layout when K metadata is absent.
                let row_dim = meta.row_dim.ok_or_else(|| anyhow::anyhow!(
                    "ngram sidecar: metadata K is absent and row_dim is unknown"
                ))?;
                if row_dim == 0 || (row_words - 1).checked_mul(16).is_none_or(|b| b % row_dim != 0) {
                    bail!("ngram sidecar: metadata K is absent and row_words={row_words} does not imply an integer K for row_dim={row_dim}");
                }
                let bits = (row_words - 1) * 16 / row_dim;
                if !(1..=8).contains(&bits) {
                    bail!("ngram sidecar: metadata K is absent and layout implies unsupported K={bits}");
                }
                bits as u8
            }
        };
        let row_dim = ring_dim(row_words, k)?;
        if let Some(declared) = meta.row_dim {
            if declared != row_dim {
                bail!("ngram sidecar: metadata row_dim {declared} != ring layout dimension {row_dim} (row_words={row_words}, K={k})");
            }
        }
        if meta.shards.is_empty() || meta.rows == 0 {
            bail!("ngram sidecar: no rows in trellis shards");
        }
        let mut shard_ends = Vec::with_capacity(meta.shards.len());
        let mut end = 0usize;
        for shard in &meta.shards {
            if shard.row_words != row_words {
                bail!("{}: shard row_words {} != {row_words}", shard.name, shard.row_words);
            }
            end = end
                .checked_add(shard.rows)
                .ok_or_else(|| anyhow::anyhow!("ngram sidecar: shard row count overflow"))?;
            shard_ends.push(end);
        }
        if end != meta.rows {
            bail!("ngram sidecar: shard rows sum {end} != header total {}", meta.rows);
        }
        let head_offsets = meta
            .head_offsets_values
            .clone()
            .ok_or_else(|| anyhow::anyhow!("ngram sidecar: missing head_offsets tensor"))?;
        let head_vocab_sizes = meta
            .head_vocab_sizes_values
            .clone()
            .ok_or_else(|| anyhow::anyhow!("ngram sidecar: missing head_vocab_sizes tensor"))?;
        let layer_multipliers = meta
            .layer_multipliers_values
            .clone()
            .ok_or_else(|| anyhow::anyhow!("ngram sidecar: missing layer_multipliers tensor"))?;
        let num_heads = head_offsets.len();
        if num_heads == 0 {
            bail!("ngram sidecar: head_offsets is empty");
        }
        if head_vocab_sizes.len() != num_heads {
            bail!(
                "ngram sidecar: head_vocab_sizes has {} entries for {num_heads} heads",
                head_vocab_sizes.len()
            );
        }
        let ngram_size = layer_multipliers.len();
        if ngram_size < 2 {
            bail!("ngram sidecar: layer_multipliers must hold at least 2 entries, got {ngram_size}");
        }
        if num_heads % (ngram_size - 1) != 0 {
            bail!(
                "ngram sidecar: {num_heads} heads not divisible by ngram_size-1 = {}",
                ngram_size - 1
            );
        }
        let heads_per_ngram = num_heads / (ngram_size - 1);
        if heads_per_ngram == 0 {
            bail!("ngram sidecar: heads_per_ngram must be > 0");
        }
        for h in 0..num_heads {
            let size = head_vocab_sizes[h];
            let offset = head_offsets[h];
            if size <= 0 {
                bail!("ngram sidecar: head {h} has non-positive vocab size {size}");
            }
            if offset < 0 {
                bail!("ngram sidecar: head {h} has negative offset {offset}");
            }
            let end_row = offset
                .checked_add(size)
                .ok_or_else(|| anyhow::anyhow!("ngram sidecar: head {h} row range overflow"))?;
            if end_row > meta.rows as i64 {
                bail!(
                    "ngram sidecar: head {h} rows [{offset}, {end_row}) exceed table rows {}",
                    meta.rows
                );
            }
        }
        let head_bias = match &meta.head_bias {
            Some(info) => {
                let bias = store.read_f32(&info.name)?;
                let expected = num_heads
                    .checked_mul(row_dim)
                    .ok_or_else(|| anyhow::anyhow!("ngram sidecar: head_bias size overflow"))?;
                if bias.len() != expected {
                    bail!(
                        "{}: head_bias has {} values, expected num_heads*row_dim = {expected}",
                        info.name,
                        bias.len()
                    );
                }
                Some(bias)
            }
            None => None,
        };
        Ok(Self {
            meta,
            k,
            row_dim,
            row_words,
            num_heads,
            ngram_size,
            heads_per_ngram,
            head_offsets,
            head_vocab_sizes,
            layer_multipliers,
            head_bias,
            shard_ends,
        })
    }

    /// Number of preceding context tokens (`ngram_size - 1`).
    pub fn context_len(&self) -> usize {
        self.ngram_size - 1
    }

    /// Total embedding values returned per token position (`num_heads * head_dim`).
    pub fn embed_dim(&self) -> usize {
        self.num_heads * self.row_dim
    }

    /// Compute global table row ids for the last `out_len` positions of `history` (one sequence, int64 token
    /// ids). Matches the reference incremental hash:
    /// - with `segment = true`, n-grams never cross an EOS boundary (positions before the EOS or the start of
    ///   the sequence substitute `eos_token_id`);
    /// - `mixed = XOR_s(shifted[s] * layer_multipliers[s])` with wrapping int64 arithmetic;
    /// - head `h` maps to `mixed.rem_euclid(vocab_size[h]) + offset[h]`.
    pub fn compute_ngram_ids(
        &self,
        history: &[i64],
        out_len: usize,
        eos_token_id: i64,
        segment: bool,
    ) -> Result<Vec<usize>> {
        if out_len == 0 {
            bail!("ngram lookup out_len must be > 0");
        }
        if out_len > history.len() {
            bail!("ngram lookup out_len {out_len} exceeds history length {}", history.len());
        }
        let start = history.len() - out_len;
        let k = self.ngram_size;
        let mut ids = Vec::with_capacity(out_len.saturating_mul(self.num_heads));
        for p in start..history.len() {
            // Last EOS strictly before p, scanning only as far back as the longest n-gram needs.
            let mut prev_eos: Option<usize> = None;
            let scan_lo = p.saturating_sub(k - 1);
            for q in (scan_lo..p).rev() {
                if segment && history[q] == eos_token_id {
                    prev_eos = Some(q);
                    break;
                }
            }
            let seg_start = prev_eos.map_or(0usize, |e| e + 1);
            let mut mixed = history[p].wrapping_mul(self.layer_multipliers[0]);
            let mut head_base = 0usize;
            for s in 1..k {
                let src = if p >= s && p - s >= seg_start {
                    history[p - s]
                } else {
                    eos_token_id
                };
                mixed ^= src.wrapping_mul(self.layer_multipliers[s]);
                for h in head_base..head_base + self.heads_per_ngram {
                    let size = self.head_vocab_sizes[h];
                    let offset = self.head_offsets[h];
                    let mut m = mixed % size;
                    if m < 0 {
                        m += size;
                    }
                    let row = offset
                        .checked_add(m)
                        .ok_or_else(|| anyhow::anyhow!("ngram row id overflow for head {h}"))?;
                    if row < 0 || row as usize >= self.meta.rows {
                        bail!("ngram row id {row} out of range [0, {}) for head {h}", self.meta.rows);
                    }
                    ids.push(row as usize);
                }
                head_base += self.heads_per_ngram;
            }
        }
        Ok(ids)
    }

    /// Decode one global table row from the mmap'd shards, adding its head bias.
    pub fn decode_row(&self, store: &TensorStore, row: usize) -> Result<Vec<f32>> {
        if row >= self.meta.rows {
            bail!("ngram row {row} out of range [0, {})", self.meta.rows);
        }
        let shard_idx = self
            .shard_ends
            .partition_point(|&end| end <= row);
        let shard = self
            .meta
            .shards
            .get(shard_idx)
            .ok_or_else(|| anyhow::anyhow!("ngram row {row}: no shard covers it"))?;
        let shard_start = if shard_idx == 0 { 0 } else { self.shard_ends[shard_idx - 1] };
        let local_row = row - shard_start;
        let bytes = store
            .bytes(&shard.name)
            .with_context(|| format!("reading ngram shard {}", shard.name))?;
        let row_bytes = self
            .row_words
            .checked_mul(2)
            .ok_or_else(|| anyhow::anyhow!("ngram row byte size overflow"))?;
        let off = local_row
            .checked_mul(row_bytes)
            .ok_or_else(|| anyhow::anyhow!("ngram row offset overflow"))?;
        let end = off
            .checked_add(row_bytes)
            .ok_or_else(|| anyhow::anyhow!("ngram row offset overflow"))?;
        let raw = bytes.get(off..end).ok_or_else(|| anyhow::anyhow!(
            "{}: row {local_row} bytes [{off}, {end}) exceed tensor payload {}",
            shard.name,
            bytes.len()
        ))?;
        let packed: Vec<u16> = raw
            .chunks_exact(2)
            .map(|c| u16::from_le_bytes([c[0], c[1]]))
            .collect();
        // Searchsorted over head offsets like the reference kernel: upper_bound(row) - 1, clamped.
        let head = self
            .head_offsets
            .partition_point(|&o| o <= row as i64)
            .saturating_sub(1)
            .min(self.num_heads - 1);
        let bias = self.head_bias.as_ref().map(|b| &b[head * self.row_dim..(head + 1) * self.row_dim]);
        decode_ngram_row(&packed, self.k, bias)
    }

    /// Decode a list of global row ids to flat `(ids.len(), row_dim)` fp32 values.
    pub fn decode_rows(&self, store: &TensorStore, rows: &[usize]) -> Result<Vec<f32>> {
        let mut out = Vec::with_capacity(rows.len().saturating_mul(self.row_dim));
        for &row in rows {
            out.extend(self.decode_row(store, row)?);
        }
        Ok(out)
    }

    /// Full reference lookup: hash `history` for its last `out_len` positions and decode each head row.
    /// Returns flat values `(out_len, num_heads * row_dim)`.
    pub fn lookup(
        &self,
        store: &TensorStore,
        history: &[i64],
        out_len: usize,
        eos_token_id: i64,
        segment: bool,
    ) -> Result<Vec<f32>> {
        let ids = self.compute_ngram_ids(history, out_len, eos_token_id, segment)?;
        self.decode_rows(store, &ids)
    }
}

impl Exl3Model {
    /// Load and validate the n-gram sidecar lookup view when this checkpoint has one.
    pub fn ngram_table(&self) -> Result<Option<NgramEmbeddingTable>> {
        let Some(meta) = self.ngram_embedding()? else { return Ok(None) };
        Ok(Some(NgramEmbeddingTable::from_meta(&self.store, meta)?))
    }

    /// Convenience lookup on the checkpoint's n-gram sidecar; errors when no sidecar is present.
    pub fn ngram_lookup(
        &self,
        history: &[i64],
        out_len: usize,
        eos_token_id: i64,
        segment: bool,
    ) -> Result<Vec<f32>> {
        let table = self
            .ngram_table()?
            .ok_or_else(|| anyhow::anyhow!("{}: checkpoint has no ngram_embedding sidecar", self.root.display()))?;
        table.lookup(&self.store, history, out_len, eos_token_id, segment)
    }

    /// Decode token-embedding rows for `ids` in order, returning `(ids.len(), hidden_dim)` fp32 values.
    /// Table payloads remain mmap'd and are decoded per row on demand.
    pub fn token_embedding_lookup(&self, ids: &[usize]) -> Result<Vec<f32>> {
        let meta = self
            .token_embedding
            .as_ref()
            .ok_or_else(|| anyhow::anyhow!("{}: checkpoint has no token-embedding ring table", self.root.display()))?;
        if meta.codebook != Codebook::Mul1 {
            bail!("{}: token embedding supports only mul1, got {}", meta.key, meta.codebook.name());
        }
        let k = integer_k(meta.k_rate, &format!("token embedding {}", meta.key))?;
        let group_words = words_for_ring(k, TOKEN_EMBEDDING_GROUP_DIM)?;
        let expected_row_words = meta
            .groups
            .checked_mul(group_words)
            .ok_or_else(|| anyhow::anyhow!("{}: row word count overflow", meta.key))?;
        if meta.row_words != expected_row_words || meta.group_dim != TOKEN_EMBEDDING_GROUP_DIM {
            bail!(
                "{}: token embedding layout row_words={} groups={} group_dim={} does not match K={k} group_words={group_words}",
                meta.key,
                meta.row_words,
                meta.groups,
                meta.group_dim
            );
        }
        let signs = self
            .store
            .read_f32(&meta.signs_name)
            .with_context(|| format!("reading {}", meta.signs_name))?;
        let bytes = self
            .store
            .bytes(&meta.trellis_name)
            .with_context(|| format!("reading {}", meta.trellis_name))?;
        let row_bytes = meta
            .row_words
            .checked_mul(2)
            .ok_or_else(|| anyhow::anyhow!("{}: row byte size overflow", meta.key))?;
        let mut out = Vec::with_capacity(ids.len().saturating_mul(meta.hidden_dim));
        for &id in ids {
            if id >= meta.vocab_size {
                bail!("{}: token id {id} out of range [0, {})", meta.key, meta.vocab_size);
            }
            let off = id
                .checked_mul(row_bytes)
                .ok_or_else(|| anyhow::anyhow!("{}: row offset overflow", meta.key))?;
            let end = off
                .checked_add(row_bytes)
                .ok_or_else(|| anyhow::anyhow!("{}: row offset overflow", meta.key))?;
            let raw = bytes.get(off..end).ok_or_else(|| anyhow::anyhow!(
                "{}: row {id} bytes [{off}, {end}) exceed tensor payload {}",
                meta.trellis_name,
                bytes.len()
            ))?;
            let packed: Vec<u16> = raw
                .chunks_exact(2)
                .map(|c| u16::from_le_bytes([c[0], c[1]]))
                .collect();
            out.extend(decode_token_embedding_row(
                &packed,
                k,
                &signs,
                meta.groups,
                meta.hidden_dim,
            )?);
        }
        Ok(out)
    }

    /// Decode a single token-embedding row by token id.
    pub fn token_embedding_row(&self, token_id: usize) -> Result<Vec<f32>> {
        self.token_embedding_lookup(&[token_id])
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::exl3::safetensors::Dtype;
    use crate::exl3::runtime::OpenOptions;
    use std::path::{Path, PathBuf};
    use std::time::{SystemTime, UNIX_EPOCH};

    fn temp_dir(tag: &str) -> PathBuf {
        let nanos = SystemTime::now().duration_since(UNIX_EPOCH).unwrap().as_nanos();
        let dir = std::env::temp_dir().join(format!("strata-exl3-embed-{tag}-{}-{nanos}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        dir
    }

    fn write_safetensors_meta(
        path: &Path,
        metadata: serde_json::Value,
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
                Dtype::F32 => "F32", Dtype::F16 => "F16", Dtype::BF16 => "BF16", Dtype::F64 => "F64",
                Dtype::I16 => "I16", Dtype::U16 => "U16", Dtype::I32 => "I32", Dtype::U32 => "U32",
                Dtype::I64 => "I64", Dtype::U64 => "U64", Dtype::I8 => "I8", Dtype::U8 => "U8",
                Dtype::Bool => "BOOL", Dtype::Other(s) => s.as_str(),
            };
            header.insert(name.to_string(), serde_json::json!({
                "dtype": dtype_s, "shape": shape, "data_offsets": [start, end]
            }));
        }
        let header = serde_json::to_vec(&serde_json::Value::Object(header)).unwrap();
        let mut f = std::fs::File::create(path).unwrap();
        f.write_all(&(header.len() as u64).to_le_bytes()).unwrap();
        f.write_all(&header).unwrap();
        f.write_all(&data).unwrap();
    }

    fn write_linear(dir: &Path, key: &str) {
        let words = 32usize;
        write_safetensors_meta(
            &dir.join("model.safetensors"),
            serde_json::json!({}),
            &[
                (&format!("{key}.trellis"), Dtype::I16, vec![8, 8, words], vec![0u8; 64 * words * 2]),
                (&format!("{key}.suh"), Dtype::F32, vec![128], vec![0u8; 128 * 4]),
                (&format!("{key}.svh"), Dtype::F32, vec![128], vec![0u8; 128 * 4]),
                (&format!("{key}.mul1"), Dtype::I32, vec![], 0i32.to_le_bytes().to_vec()),
            ],
        );
        std::fs::write(
            dir.join("quantization_config.json"),
            serde_json::json!({
                "quant_method": "exl3", "version": "1.7.4", "bits": 2.0, "head_bits": 6,
                "codebook": "mul1"
            }).to_string(),
        ).unwrap();
    }

    #[test]
    fn ring_pack_unpack_roundtrip_stacking_and_scales() {
        for k in 1u8..=8 {
            for dim in [16usize, 160, 256] {
                let words = words_for_ring(k, dim).unwrap();
                assert_eq!(ring_dim(words, k).unwrap(), dim);
                let states: Vec<u16> = (0..dim)
                    .map(|i| ((i as u32 * 37 + k as u32 * 11) & ((1 << k) - 1)) as u16)
                    .collect();
                let scale = f16::from_f32(0.375);
                let packed = pack_ring_row(&states, scale, k).unwrap();
                assert_eq!(packed.len(), words);
                assert_eq!(packed[0], scale.to_bits());
                let (unpacked, unpacked_scale) = unpack_ring_row(&packed, k).unwrap();
                assert_eq!(unpacked_scale, scale.to_f32());
                // state[i] stacks symbol[i], symbol[i-1], ... from bit 0 up, 16 bits total.
                let mask = (1u32 << k) - 1;
                let steps = (15 + usize::from(k)) / usize::from(k);
                for i in 0..dim {
                    let mut expected = 0u32;
                    for j in 0..steps {
                        let sym = states[(i + dim - (j % dim)) % dim] as u32 & mask;
                        expected |= (sym << (j * usize::from(k))) as u16 as u32;
                    }
                    assert_eq!(unpacked[i], expected as u16, "K={k} dim={dim} i={i}");
                }
                let decoded = decode_ring_row(&packed, k).unwrap();
                assert_eq!(decoded.len(), dim);
                for (i, &state) in unpacked.iter().enumerate() {
                    assert_eq!(decoded[i], decode_mul1(state).to_f32() * scale.to_f32());
                }
            }
        }
        // Invalid layouts are rejected.
        assert!(ring_dim(1, 8).is_err());
        assert!(ring_dim(2, 8).is_err()); // dim 2 is not a multiple of 16
        assert!(words_for_ring(0, 256).is_err());
        assert!(pack_ring_row(&[0; 15], f16::from_f32(1.0), 1).is_err());
    }

    #[test]
    fn hadamard_matches_baseline_step_and_is_involutory() {
        let mut x = vec![1.0f32, 0.0, 0.0, 0.0];
        hadamard_rotate(&mut x).unwrap();
        for v in &x {
            assert!((v - 0.5).abs() < 1e-6);
        }
        let orig: Vec<f32> = (0..256).map(|i| ((i as f32 * 0.73).sin() + 0.25).cos()).collect();
        let mut y = orig.clone();
        hadamard_rotate(&mut y).unwrap();
        let norm_in: f32 = orig.iter().map(|v| v * v).sum();
        let norm_out: f32 = y.iter().map(|v| v * v).sum();
        assert!((norm_in - norm_out).abs() < 1e-3);
        hadamard_rotate(&mut y).unwrap();
        for (a, b) in orig.iter().zip(&y) {
            assert!((a - b).abs() < 1e-5);
        }
        assert!(hadamard_rotate(&mut [0.0; 3]).is_err());
    }

    #[test]
    fn token_embedding_row_applies_group_rotation_signs_and_truncation() {
        let k = 2u8;
        let groups = 2usize;
        let group_dim = TOKEN_EMBEDDING_GROUP_DIM;
        let group_words = words_for_ring(k, group_dim).unwrap();
        let mut packed = Vec::new();
        let mut expected = Vec::new();
        let signs: Vec<f32> = (0..groups * group_dim)
            .map(|i| if i % 3 == 0 { -1.0 } else { 1.0 })
            .collect();
        for g in 0..groups {
            let states: Vec<u16> = (0..group_dim)
                .map(|i| ((i * 3 + g * 7) & 3) as u16)
                .collect();
            let scale = f16::from_f32(0.5);
            let ring = pack_ring_row(&states, scale, k).unwrap();
            let mut vals = decode_ring_row(&ring, k).unwrap();
            hadamard_rotate(&mut vals).unwrap();
            for (i, v) in vals.iter_mut().enumerate() {
                *v *= signs[g * group_dim + i];
                expected.push(*v);
            }
            packed.extend_from_slice(&ring);
        }
        assert_eq!(packed.len(), groups * group_words);
        let got = decode_token_embedding_row(&packed, k, &signs, groups, groups * group_dim - 7).unwrap();
        assert_eq!(got.len(), groups * group_dim - 7);
        for (a, b) in got.iter().zip(&expected[..got.len()]) {
            assert!((a - b).abs() < 1e-6);
        }
        assert!(decode_token_embedding_row(&packed, 3, &signs, groups, 256).is_err());
    }

    #[test]
    fn ngram_sharding_hash_eos_and_bias_match_reference() {
        let dir = temp_dir("ngram");
        write_linear(&dir, "model.layers.0.self_attn.q_proj");
        let prefix = "model.layers.0.ngram_embedding";
        let k = 2u8;
        let row_dim = 16usize;
        let row_words = words_for_ring(k, row_dim).unwrap();
        assert_eq!(row_words, 1 + row_dim * usize::from(k) / 16);
        let total_rows = 8usize;
        // Two shards; the numeric order must win over lexical order (shard_2 after shard_1).
        let shard_rows = 4usize;
        let make_ring = |seed: usize| -> Vec<u16> {
            let states: Vec<u16> = (0..row_dim)
                .map(|i| (((i + seed * 5) * 3) & 3) as u16)
                .collect();
            pack_ring_row(&states, f16::from_f32(0.25 * (seed % 4 + 1) as f32), k).unwrap()
        };
        let encode_words = |rows: &[Vec<u16>]| -> Vec<u8> {
            rows.iter().flatten().flat_map(|w| w.to_le_bytes()).collect()
        };
        // Numeric order shard_2 then shard_10: row 0..3 come from shard_2 (make_ring(0)),
        // rows 4..7 from shard_10 (make_ring(1)).
        let shard_10 = vec![make_ring(1); shard_rows];
        let shard_2 = vec![make_ring(0); shard_rows];
        let head_bias: Vec<f32> = (0..4 * row_dim)
            .map(|i| f16::from_f32((i as f32) * 0.01).to_f32())
            .collect();
        let bias_f16: Vec<u8> = head_bias.iter().map(|v| f16::from_f32(*v).to_bits().to_le_bytes()).flatten().collect();
        let i64_bytes = |v: &[i64]| -> Vec<u8> { v.iter().flat_map(|x| x.to_le_bytes()).collect() };
        // ngram_size = 4 multipliers -> 3 head blocks x 2 heads/block = 6 heads? use 2 heads/block => 6.
        // Keep 4 heads with multipliers len 3 -> ngram_size 3, 2 heads per block.
        let multipliers = vec![3i64, 5, 7];
        let tensors: Vec<(String, Dtype, Vec<usize>, Vec<u8>)> = vec![
            (format!("{prefix}.shard_10.trellis"), Dtype::I16, vec![shard_rows, row_words], encode_words(&shard_10)),
            (format!("{prefix}.shard_2.trellis"), Dtype::I16, vec![shard_rows, row_words], encode_words(&shard_2)),
            (format!("{prefix}.head_bias"), Dtype::F16, vec![4, row_dim], bias_f16),
            (format!("{prefix}.head_offsets"), Dtype::I64, vec![4], i64_bytes(&[0, 2, 4, 6])),
            (format!("{prefix}.head_vocab_sizes"), Dtype::I64, vec![4], i64_bytes(&[2, 2, 2, 2])),
            (format!("{prefix}.layer_multipliers"), Dtype::I64, vec![3], i64_bytes(&multipliers)),
        ];
        // Force 4 heads x 2 rows per? total_rows 8, offsets 0,2,4,6 sizes 2.
        let refs: Vec<(&str, Dtype, Vec<usize>, Vec<u8>)> = tensors
            .iter()
            .map(|(n, d, s, b)| (n.as_str(), d.clone(), s.clone(), b.clone()))
            .collect();
        write_safetensors_meta(
            &dir.join(crate::exl3::safetensors::SIDECAR_NGRAM),
            serde_json::json!({
                "format": "exl3_ngram_trellis", "version": "1", "K": "2", "codebook": "mul1",
                "row_dim": "16", "rows": "8", "shard_rows": "4"
            }),
            &refs,
        );
        // Manifest must not claim the ngram tensors, but Exl3Model::open discovers the sidecar.
        let model = Exl3Model::open(&dir).unwrap();
        let table = model.ngram_table().unwrap().unwrap();
        assert_eq!(table.k, 2);
        assert_eq!(table.row_dim, row_dim);
        assert_eq!(table.num_heads, 4);
        assert_eq!(table.ngram_size, 3);
        assert_eq!(table.heads_per_ngram, 2);
        assert_eq!(table.meta.rows, total_rows);
        // Shards must be in numeric order: shard_2 before shard_10.
        assert!(table.meta.shards[0].name.contains(".shard_2."), "{:?}", table.meta.shards);
        assert!(table.meta.shards[1].name.contains(".shard_10."));
        let first = table.decode_row(&model.store, 0).unwrap();
        let expected0 = {
            let mut v = decode_ring_row(&make_ring(0), k).unwrap();
            for (x, b) in v.iter_mut().zip(&head_bias[..row_dim]) { *x += *b; }
            v
        };
        for (a, b) in first.iter().zip(&expected0) { assert!((a - b).abs() < 1e-6); }
        let row4 = table.decode_row(&model.store, 4).unwrap();
        // Row 4 lies in head 2 (offsets [0, 2, 4, 6]).
        let head2 = &head_bias[2 * row_dim..3 * row_dim];
        let expected4 = {
            let mut v = decode_ring_row(&make_ring(1), k).unwrap();
            for (x, b) in v.iter_mut().zip(head2) { *x += *b; }
            v
        };
        for (a, b) in row4.iter().zip(&expected4) { assert!((a - b).abs() < 1e-6); }

        // Hash check: history [10, 20, 30] with out_len 1, ngram_size 3. The 2-gram heads use
        // mixed2 = 30*3 ^ 20*5 and the 3-gram heads mixed3 = mixed2 ^ 10*7.
        let history = [10i64, 20, 30];
        let mixed2 = 30i64.wrapping_mul(3) ^ 20i64.wrapping_mul(5);
        let mixed3 = mixed2 ^ 10i64.wrapping_mul(7);
        let expected_ids = vec![
            (0 + mixed2.rem_euclid(2)) as usize,
            (2 + mixed2.rem_euclid(2)) as usize,
            (4 + mixed3.rem_euclid(2)) as usize,
            (6 + mixed3.rem_euclid(2)) as usize,
        ];
        let ids = table.compute_ngram_ids(&history, 1, 999, true).unwrap();
        assert_eq!(ids, expected_ids);
        let full = table.lookup(&model.store, &history, 1, 999, true).unwrap();
        assert_eq!(full.len(), table.embed_dim());
        assert!(full.iter().all(|v| v.is_finite()));

        // EOS segmentation: with segment=true a 3-gram crossing EOS substitutes eos for the older token;
        // with segment=false it uses the actual older token.
        let eos = 99i64;
        let hist = [10i64, eos, 20, 30];
        let seg_true = table.compute_ngram_ids(&hist, 1, eos, true).unwrap();
        let seg_false = table.compute_ngram_ids(&hist, 1, eos, false).unwrap();
        assert_eq!(seg_true, seg_false);
        // p = 2 after token 10, EOS at index 1: the 3-gram would reach past EOS to token 10.
        let hist2 = [10i64, eos, 30];
        let seg_true2 = table.compute_ngram_ids(&hist2, 1, eos, true).unwrap();
        let seg_false2 = table.compute_ngram_ids(&hist2, 1, eos, false).unwrap();
        assert_ne!(seg_true2, seg_false2);
        let mixed2 = 30i64.wrapping_mul(3) ^ eos.wrapping_mul(5);
        let mixed_true = mixed2 ^ eos.wrapping_mul(7);
        let mixed_false = mixed2 ^ 10i64.wrapping_mul(7);
        let expected = |m3: i64| vec![
            (0 + mixed2.rem_euclid(2)) as usize,
            (2 + mixed2.rem_euclid(2)) as usize,
            (4 + m3.rem_euclid(2)) as usize,
            (6 + m3.rem_euclid(2)) as usize,
        ];
        assert_eq!(seg_true2, expected(mixed_true));
        assert_eq!(seg_false2, expected(mixed_false));

        // Invalid layouts/rates fail clearly.
        let bad = NgramEmbeddingTable {
            k: 0,
            ..table.clone()
        };
        assert!(bad.decode_row(&model.store, 0).is_err());
        let _ = OpenOptions::default();
        std::fs::remove_dir_all(&dir).ok();
    }

    #[test]
    fn token_embedding_lookup_reads_real_layout_from_store() {
        let dir = temp_dir("token");
        write_linear(&dir, "model.layers.0.self_attn.q_proj");
        let key = "model.language_model.embed_tokens";
        let k = 2u8;
        let groups = 2usize;
        let group_dim = TOKEN_EMBEDDING_GROUP_DIM;
        let row_words = groups * words_for_ring(k, group_dim).unwrap();
        let vocab = 4usize;
        let mut trellis = Vec::new();
        for id in 0..vocab {
            for g in 0..groups {
                let states: Vec<u16> = (0..group_dim)
                    .map(|i| (((i + id * 17 + g * 5) * 3) & 3) as u16)
                    .collect();
                trellis.extend(pack_ring_row(&states, f16::from_f32(0.125 * (id + 1) as f32), k).unwrap());
            }
        }
        let trellis_bytes: Vec<u8> = trellis.iter().flat_map(|w| w.to_le_bytes()).collect();
        let signs: Vec<f32> = (0..groups * group_dim)
            .map(|i| if i % 2 == 0 { 1.0 } else { -1.0 })
            .collect();
        let signs_bytes: Vec<u8> = signs.iter().flat_map(|v| f16::from_f32(*v).to_bits().to_le_bytes()).collect();
        write_safetensors_meta(
            &dir.join("embed.safetensors"),
            serde_json::json!({}),
            &[
                (&format!("{key}.trellis"), Dtype::I16, vec![vocab, row_words], trellis_bytes),
                (&format!("{key}.signs"), Dtype::F16, vec![groups, group_dim], signs_bytes),
            ],
        );
        // Expose the embedding shard in the index so the store discovers it; the linear stays in model.safetensors.
        std::fs::write(
            dir.join("model.safetensors.index.json"),
            serde_json::json!({
                "weight_map": {
                    "model.layers.0.self_attn.q_proj.trellis": "model.safetensors",
                    "model.layers.0.self_attn.q_proj.suh": "model.safetensors",
                    "model.layers.0.self_attn.q_proj.svh": "model.safetensors",
                    format!("{key}.trellis"): "embed.safetensors",
                    format!("{key}.signs"): "embed.safetensors"
                }
            }).to_string(),
        ).unwrap();
        let model = Exl3Model::open(&dir).unwrap();
        assert!(model.token_embedding().is_some());
        let row = model.token_embedding_row(2).unwrap();
        assert_eq!(row.len(), groups * group_dim);
        let rows = model.token_embedding_lookup(&[1, 3]).unwrap();
        assert_eq!(rows.len(), 2 * groups * group_dim);
        assert!(rows.iter().all(|v| v.is_finite()));
        // Same id decodes identically; different ids differ.
        assert_eq!(model.token_embedding_row(1).unwrap(), rows[..groups * group_dim].to_vec());
        assert_ne!(model.token_embedding_row(1).unwrap(), model.token_embedding_row(3).unwrap());
        assert!(model.token_embedding_lookup(&[vocab]).is_err());
        std::fs::remove_dir_all(&dir).ok();
    }

    /// Real-checkpoint numeric validation, opt-in because it needs a full local EXL3 directory:
    /// `STRATA_EXL3_REAL_MODEL=/path/to/Qwen4 cargo test ... real_checkpoint_embedding -- --ignored --nocapture`
    #[test]
    #[ignore = "set STRATA_EXL3_REAL_MODEL to a real EXL3 checkpoint directory"]
    fn real_checkpoint_embedding_and_ngram_lookup() {
        let root = std::env::var("STRATA_EXL3_REAL_MODEL")
            .expect("STRATA_EXL3_REAL_MODEL must point to a real EXL3 checkpoint directory");
        let model = Exl3Model::open(&root).unwrap();
        if model.token_embedding().is_some() {
            let t0 = std::time::Instant::now();
            let ids = [0usize, 1, 42, 248043];
            let rows = model.token_embedding_lookup(&ids).unwrap();
            let hidden = model.token_embedding().unwrap().hidden_dim;
            assert_eq!(rows.len(), ids.len() * hidden);
            assert!(rows.iter().all(|v| v.is_finite()));
            let sum_sq: f64 = rows.iter().map(|&v| f64::from(v) * f64::from(v)).sum();
            let mean = rows.iter().map(|&v| f64::from(v)).sum::<f64>() / rows.len() as f64;
            let rms = (sum_sq / rows.len() as f64).sqrt();
            assert!(rms > 0.0 && rms < 100.0, "implausible embedding rms {rms}");
            println!("token embedding: {} ids x {hidden}, mean {mean:.5e}, rms {rms:.5e}, {:?}", ids.len(), t0.elapsed());
            assert_eq!(rows[..hidden].to_vec(), model.token_embedding_row(0).unwrap());
        }
        if model.ngram_embedding().unwrap().is_some() {
            let table = model.ngram_table().unwrap().unwrap();
            let eos = 248044i64;
            let t0 = std::time::Instant::now();
            // ngram_size = 3, context 2; history length 2 + out_len.
            let history = [10i64, 20, 30, 40];
            let out = table.lookup(&model.store, &history, 2, eos, true).unwrap();
            assert_eq!(out.len(), 2 * table.embed_dim());
            assert!(out.iter().all(|v| v.is_finite()));
            let rms = (out.iter().map(|&v| f64::from(v) * f64::from(v)).sum::<f64>() / out.len() as f64).sqrt();
            assert!(rms > 0.0 && rms < 100.0, "implausible ngram rms {rms}");
            let again = table.lookup(&model.store, &history, 2, eos, true).unwrap();
            assert_eq!(out, again);
            let other = table.lookup(&model.store, &[10i64, 21, 30, 40], 2, eos, true).unwrap();
            assert_ne!(out, other);
            println!(
                "ngram embedding: {} heads x {}, K={}, shards {}, {} values in {:?}, rms {rms:.5e}",
                table.num_heads, table.row_dim, table.k, table.meta.shards.len(), out.len(), t0.elapsed()
            );
        }
    }
}
