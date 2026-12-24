//! Standardized saved-logits reference format and KL-divergence statistics.
//!
//! File format, version 1 (all integers little-endian):
//!
//! | offset | size | field |
//! | --- | --- | --- |
//! | 0 | 8 | magic `STRKREF\0` |
//! | 8 | 4 | version (`1`) |
//! | 12 | 4 | `n_vocab` |
//! | 16 | 4 | `ctx_len` (tokens per chunk, >= 4) |
//! | 20 | 4 | `n_chunks` |
//! | 24 | 4 | `n_prompt` (`== n_chunks * ctx_len`) |
//! | 28 | 4 | `n_positions` (`== n_chunks * (ctx_len - 1 - ctx_len / 2)`) |
//! | 32 | 4 | flags (`0`, reserved) |
//! | 36 | `4 * n_prompt` | prompt token IDs (`u32` each) |
//! | ... | `4 * n_positions` | target token IDs, one per scored position (`u32` each) |
//! | ... | `4 * n_positions * n_vocab` | logits, row-major, raw IEEE-754 `f32` little-endian |
//!
//! A reference is scored the same way `perplexity` scores a chunk: the first `ctx_len / 2` tokens are
//! prefilled (the prompt prefix through index `ctx_len / 2`), and positions `ctx_len / 2 .. ctx_len - 1`
//! predict the following token. For each chunk the stored target at a scored position is therefore the
//! prompt token at that position plus one, and the row's logits predict it. The stored logits are the raw
//! model logits before the log-softmax; KL and PPL are computed in `f64` through a stable log-sum-exp.

use anyhow::{ensure, Context, Result};
use std::fs::File;
use std::io::{BufReader, BufWriter, Read, Write};
use std::path::Path;

pub const MAGIC: [u8; 8] = *b"STRKREF\0";
pub const VERSION: u32 = 1;
const HEADER_BYTES: usize = 36;

/// The versioned header and token metadata of a reference file.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct RefHeader {
    n_vocab: usize,
    ctx_len: usize,
    n_chunks: usize,
    prompt_ids: Vec<u32>,
    target_ids: Vec<u32>,
}

impl RefHeader {
    /// Build and validate a header. `prompt_ids` holds every scored chunk's tokens concatenated
    /// (`n_chunks * ctx_len`); `target_ids` holds the predicted token at each scored position
    /// (`n_chunks * positions_per_chunk`). Every target must equal the prompt token after its position.
    pub fn new(n_vocab: usize, ctx_len: usize, n_chunks: usize, prompt_ids: Vec<u32>, target_ids: Vec<u32>) -> Result<Self> {
        ensure!(n_vocab > 0, "n_vocab must be greater than 0");
        ensure!(ctx_len >= 4, "ctx_len {ctx_len}: need at least 4 tokens per chunk");
        ensure!(n_chunks > 0, "n_chunks must be greater than 0");
        for (name, value) in [("n_vocab", n_vocab), ("ctx_len", ctx_len), ("n_chunks", n_chunks)] {
            ensure!(value <= u32::MAX as usize, "{name} {value} does not fit in u32");
        }
        let per = ctx_len - 1 - ctx_len / 2;
        let expected_prompt = ctx_len.checked_mul(n_chunks).context("prompt token count overflow")?;
        let expected_positions = per.checked_mul(n_chunks).context("position count overflow")?;
        ensure!(prompt_ids.len() == expected_prompt,
            "prompt token count {} does not match n_chunks * ctx_len = {n_chunks} * {ctx_len} = {expected_prompt}", prompt_ids.len());
        ensure!(target_ids.len() == expected_positions,
            "target token count {} does not match n_chunks * scored_per_chunk = {n_chunks} * {per} = {expected_positions}", target_ids.len());
        let header = Self { n_vocab, ctx_len, n_chunks, prompt_ids, target_ids };
        header.validate()?;
        Ok(header)
    }

    fn validate(&self) -> Result<()> {
        ensure!(self.n_vocab > 0 && self.n_vocab <= u32::MAX as usize, "invalid n_vocab {}", self.n_vocab);
        ensure!(self.ctx_len >= 4 && self.ctx_len <= u32::MAX as usize, "invalid ctx_len {}", self.ctx_len);
        ensure!(self.n_chunks > 0 && self.n_chunks <= u32::MAX as usize, "invalid n_chunks {}", self.n_chunks);
        let per = self.positions_per_chunk();
        let expected_prompt = self.ctx_len.checked_mul(self.n_chunks).context("prompt token count overflow")?;
        let expected_positions = per.checked_mul(self.n_chunks).context("position count overflow")?;
        ensure!(self.prompt_ids.len() == expected_prompt,
            "prompt token count {} does not match {expected_prompt}", self.prompt_ids.len());
        ensure!(self.target_ids.len() == expected_positions,
            "target token count {} does not match {expected_positions}", self.target_ids.len());
        let vocab = u32::try_from(self.n_vocab).context("n_vocab exceeds u32")?;
        for (i, &id) in self.prompt_ids.iter().enumerate() {
            ensure!(id < vocab, "prompt token {id} at index {i} is outside vocabulary {vocab}");
        }
        for (i, &id) in self.target_ids.iter().enumerate() {
            ensure!(id < vocab, "target token {id} at index {i} is outside vocabulary {vocab}");
            let chunk = i / per;
            let within = i % per;
            let prompt_index = chunk * self.ctx_len + self.ctx_len / 2 + 1 + within;
            let want = self.prompt_ids[prompt_index];
            ensure!(id == want, "target token {id} at position {i} does not match prompt token {want} at {prompt_index}");
        }
        Ok(())
    }

    pub fn n_vocab(&self) -> usize { self.n_vocab }
    pub fn ctx_len(&self) -> usize { self.ctx_len }
    pub fn n_chunks(&self) -> usize { self.n_chunks }
    pub fn prompt_ids(&self) -> &[u32] { &self.prompt_ids }
    pub fn target_ids(&self) -> &[u32] { &self.target_ids }
    /// Scored positions per chunk (`ctx_len - 1 - ctx_len / 2`).
    pub fn positions_per_chunk(&self) -> usize { self.ctx_len - 1 - self.ctx_len / 2 }
    pub fn positions(&self) -> usize { self.target_ids.len() }
    pub fn chunk_prompt(&self, chunk: usize) -> Result<&[u32]> {
        ensure!(chunk < self.n_chunks, "chunk {chunk} outside 0..{}", self.n_chunks);
        let start = chunk * self.ctx_len;
        Ok(&self.prompt_ids[start..start + self.ctx_len])
    }
    pub fn chunk_targets(&self, chunk: usize) -> Result<&[u32]> {
        ensure!(chunk < self.n_chunks, "chunk {chunk} outside 0..{}", self.n_chunks);
        let per = self.positions_per_chunk();
        let start = chunk * per;
        Ok(&self.target_ids[start..start + per])
    }
    fn logits_len(&self) -> Result<usize> {
        self.positions().checked_mul(self.n_vocab).context("logits row count overflow")
    }
    fn encoded_len(&self) -> Result<u64> {
        let ids = self.prompt_ids.len().checked_add(self.target_ids.len()).and_then(|n| n.checked_mul(4))
            .context("token section size overflow")?;
        let logits = self.logits_len()?.checked_mul(4).context("logits section size overflow")?;
        let body = ids.checked_add(logits).and_then(|n| n.checked_add(HEADER_BYTES)).context("file size overflow")?;
        u64::try_from(body).context("file size exceeds u64")
    }

    fn write<W: Write>(&self, out: &mut W) -> Result<()> {
        self.validate()?;
        out.write_all(&MAGIC)?;
        for value in [
            VERSION,
            self.n_vocab as u32,
            self.ctx_len as u32,
            self.n_chunks as u32,
            self.prompt_ids.len() as u32,
            self.target_ids.len() as u32,
            0,
        ] {
            out.write_all(&value.to_le_bytes())?;
        }
        for &id in &self.prompt_ids { out.write_all(&id.to_le_bytes())?; }
        for &id in &self.target_ids { out.write_all(&id.to_le_bytes())?; }
        Ok(())
    }
}

fn read_u32<R: Read>(r: &mut R, what: &str) -> Result<u32> {
    let mut b = [0u8; 4];
    r.read_exact(&mut b).with_context(|| format!("reading {what}"))?;
    Ok(u32::from_le_bytes(b))
}

fn read_u32_vec<R: Read>(r: &mut R, len: usize, what: &str) -> Result<Vec<u32>> {
    let mut ids = Vec::with_capacity(len);
    let mut b = [0u8; 4];
    for i in 0..len {
        r.read_exact(&mut b).with_context(|| format!("reading {what} {i}"))?;
        ids.push(u32::from_le_bytes(b));
    }
    Ok(ids)
}

/// Streaming writer for a reference file. Create with [`RefWriter::create`], write one vocabulary-sized
/// row per scored position, then call [`RefWriter::finish`].
pub struct RefWriter<W: Write> {
    out: W,
    header: RefHeader,
    rows_written: usize,
}

impl<W: Write> RefWriter<W> {
    pub fn new(mut out: W, header: RefHeader) -> Result<Self> {
        header.write(&mut out)?;
        Ok(Self { out, header, rows_written: 0 })
    }

    pub fn write_logits(&mut self, logits: &[f32]) -> Result<()> {
        ensure!(self.rows_written < self.header.positions(),
            "wrote more than {} logit rows", self.header.positions());
        ensure!(logits.len() == self.header.n_vocab(),
            "row {} has {} logits, expected vocabulary {}", self.rows_written, logits.len(), self.header.n_vocab());
        for (i, &x) in logits.iter().enumerate() {
            ensure!(x.is_finite(), "logit {i} in row {} is not finite ({x})", self.rows_written);
        }
        for &x in logits { self.out.write_all(&x.to_le_bytes())?; }
        self.rows_written += 1;
        Ok(())
    }

    pub fn finish(mut self) -> Result<()> {
        ensure!(self.rows_written == self.header.positions(),
            "wrote {} logit rows, expected {}", self.rows_written, self.header.positions());
        self.out.flush()?;
        Ok(())
    }
}

impl RefWriter<BufWriter<File>> {
    pub fn create(path: &Path, header: RefHeader) -> Result<Self> {
        let file = File::create(path).with_context(|| format!("creating reference {}", path.display()))?;
        Self::new(BufWriter::new(file), header).with_context(|| format!("writing reference header to {}", path.display()))
    }
}

/// Whole-file reference payload: header metadata plus all logit rows, row-major.
#[derive(Debug, Clone, PartialEq)]
pub struct KlReference {
    pub header: RefHeader,
    pub logits: Vec<f32>,
}

impl KlReference {
    pub fn load(path: &Path) -> Result<Self> {
        let mut reader = RefReader::open(path)?;
        let expected = reader.header().logits_len()?;
        let mut logits = Vec::with_capacity(expected);
        let mut row = Vec::new();
        while reader.read_logits(&mut row)? {
            logits.extend_from_slice(&row);
        }
        ensure!(logits.len() == expected, "reference {} has {} logits, expected {expected}", path.display(), logits.len());
        Ok(Self { header: reader.into_header(), logits })
    }

    pub fn save(&self, path: &Path) -> Result<()> {
        write_reference(path, &self.header, &self.logits)
    }

    pub fn row(&self, position: usize) -> Result<&[f32]> {
        let vocab = self.header.n_vocab();
        ensure!(position < self.header.positions(), "position {position} outside 0..{}", self.header.positions());
        let start = position * vocab;
        Ok(&self.logits[start..start + vocab])
    }
}

/// Write a whole reference atomically enough for CLI use: header followed by all rows.
pub fn write_reference(path: &Path, header: &RefHeader, logits: &[f32]) -> Result<()> {
    let expected = header.logits_len()?;
    ensure!(logits.len() == expected, "reference payload has {} logits, expected {expected}", logits.len());
    let mut writer = RefWriter::create(path, header.clone())?;
    for row in logits.chunks_exact(header.n_vocab()) {
        writer.write_logits(row)?;
    }
    writer.finish()
}

/// Read a whole reference file (header validation plus all logits).
pub fn read_reference(path: &Path) -> Result<KlReference> {
    KlReference::load(path)
}

/// Streaming reference reader. Validates the magic, version, metadata, token IDs, exact file length and,
/// as each row is read, that every logit is finite.
#[derive(Debug)]
pub struct RefReader {
    input: BufReader<File>,
    header: RefHeader,
    total_rows: usize,
    rows_read: usize,
}

impl RefReader {
    pub fn open(path: &Path) -> Result<Self> {
        let file = File::open(path).with_context(|| format!("opening reference {}", path.display()))?;
        let file_len = file.metadata().with_context(|| format!("reading metadata of {}", path.display()))?.len();
        let mut input = BufReader::new(file);
        let mut magic = [0u8; 8];
        input.read_exact(&mut magic).with_context(|| format!("reading reference magic from {}", path.display()))?;
        ensure!(magic == MAGIC, "{}: not a RustingStrata KL reference (bad magic {:?})", path.display(), magic);
        let version = read_u32(&mut input, "version")?;
        ensure!(version == VERSION, "{}: unsupported reference version {version} (this build reads version {VERSION})", path.display());
        let n_vocab = read_u32(&mut input, "n_vocab")? as usize;
        let ctx_len = read_u32(&mut input, "ctx_len")? as usize;
        let n_chunks = read_u32(&mut input, "n_chunks")? as usize;
        let n_prompt = read_u32(&mut input, "n_prompt")? as usize;
        let n_positions = read_u32(&mut input, "n_positions")? as usize;
        let flags = read_u32(&mut input, "flags")?;
        ensure!(flags == 0, "{}: unsupported reference flags {flags:#x}", path.display());
        ensure!(n_vocab > 0, "{}: n_vocab must be greater than 0", path.display());
        ensure!(ctx_len >= 4, "{}: ctx_len {ctx_len} must be at least 4", path.display());
        ensure!(n_chunks > 0, "{}: n_chunks must be greater than 0", path.display());
        let per = ctx_len - 1 - ctx_len / 2;
        let expected_prompt = ctx_len.checked_mul(n_chunks).context("prompt token count overflow")?;
        let expected_positions = per.checked_mul(n_chunks).context("position count overflow")?;
        ensure!(n_prompt == expected_prompt,
            "{}: n_prompt {n_prompt} does not match n_chunks * ctx_len = {n_chunks} * {ctx_len} = {expected_prompt}", path.display());
        ensure!(n_positions == expected_positions,
            "{}: n_positions {n_positions} does not match n_chunks * scored_per_chunk = {n_chunks} * {per} = {expected_positions}", path.display());
        // Check the file length against the header before allocating the token vectors: a corrupt header
        // must not ask for more memory than the file could possibly contain.
        let token_bytes = expected_prompt.checked_add(expected_positions)
            .and_then(|n| n.checked_mul(4))
            .and_then(|n| u64::try_from(n).ok())
            .context("token section size overflow")?;
        let logits_bytes = expected_positions.checked_mul(n_vocab)
            .and_then(|n| n.checked_mul(4))
            .and_then(|n| u64::try_from(n).ok())
            .context("logits section size overflow")?;
        let expected_len = (HEADER_BYTES as u64).checked_add(token_bytes).and_then(|n| n.checked_add(logits_bytes))
            .context("reference file size overflow")?;
        ensure!(file_len == expected_len,
            "{}: file has {file_len} bytes, expected {expected_len} for {n_positions} positions of vocabulary {n_vocab}",
            path.display());
        let prompt_ids = read_u32_vec(&mut input, n_prompt, "prompt token")?;
        let target_ids = read_u32_vec(&mut input, n_positions, "target token")?;
        let header = RefHeader::new(n_vocab, ctx_len, n_chunks, prompt_ids, target_ids)
            .with_context(|| format!("invalid reference header in {}", path.display()))?;
        anyhow::ensure!(header.encoded_len()? == expected_len, "{}: inconsistent header size", path.display());
        let total_rows = header.positions();
        Ok(Self { input, header, total_rows, rows_read: 0 })
    }

    pub fn header(&self) -> &RefHeader { &self.header }
    pub fn rows_read(&self) -> usize { self.rows_read }
    pub fn remaining(&self) -> usize { self.total_rows - self.rows_read }
    pub fn into_header(self) -> RefHeader { self.header }

    /// Read the next logits row into `buf`, returning `false` after the final row.
    pub fn read_logits(&mut self, buf: &mut Vec<f32>) -> Result<bool> {
        if self.rows_read >= self.total_rows { return Ok(false); }
        let vocab = self.header.n_vocab();
        let mut raw = vec![0u8; vocab * 4];
        self.input.read_exact(&mut raw).with_context(|| format!("reading logits row {} of reference", self.rows_read))?;
        buf.clear();
        buf.reserve(vocab);
        for (i, chunk) in raw.chunks_exact(4).enumerate() {
            let x = f32::from_le_bytes([chunk[0], chunk[1], chunk[2], chunk[3]]);
            ensure!(x.is_finite(), "logit {i} in row {} of reference is not finite ({x})", self.rows_read);
            buf.push(x);
        }
        self.rows_read += 1;
        Ok(true)
    }
}

/// Numerically stable `log(sum(exp(x_i)))` in `f64`.
pub fn log_sum_exp(logits: &[f32]) -> f64 {
    if logits.is_empty() { return f64::NEG_INFINITY; }
    let max = logits.iter().map(|&x| x as f64).fold(f64::NEG_INFINITY, f64::max);
    if max == f64::NEG_INFINITY { return f64::NEG_INFINITY; }
    if max == f64::INFINITY { return f64::INFINITY; }
    let sum: f64 = logits.iter().map(|&x| ((x as f64) - max).exp()).sum();
    max + sum.ln()
}

/// Log-probabilities from raw logits, computed in `f64` through [`log_sum_exp`].
pub fn log_probs(logits: &[f32]) -> Vec<f64> {
    let lse = log_sum_exp(logits);
    if lse == f64::NEG_INFINITY { return vec![f64::NEG_INFINITY; logits.len()]; }
    logits.iter().map(|&x| x as f64 - lse).collect()
}

fn check_row_pair(p_logits: &[f32], q_logits: &[f32]) -> Result<()> {
    ensure!(!p_logits.is_empty(), "cannot compare empty logits rows");
    ensure!(p_logits.len() == q_logits.len(), "logits length mismatch: reference {} vs candidate {}", p_logits.len(), q_logits.len());
    for (label, logits) in [("reference", p_logits), ("candidate", q_logits)] {
        for (i, &x) in logits.iter().enumerate() {
            ensure!(x.is_finite(), "{label} logit {i} is not finite ({x})");
        }
    }
    Ok(())
}

/// Forward KL divergence `D_KL(P || Q) = sum_i P(i) * (log P(i) - log Q(i))` in nats.
/// `p_logits` is the reference model's row, `q_logits` the candidate's.
pub fn forward_kl(p_logits: &[f32], q_logits: &[f32]) -> Result<f64> {
    check_row_pair(p_logits, q_logits)?;
    let (lse_p, lse_q) = (log_sum_exp(p_logits), log_sum_exp(q_logits));
    let mut kl = 0.0;
    for (&p, &q) in p_logits.iter().zip(q_logits) {
        let lp = p as f64 - lse_p;
        let lq = q as f64 - lse_q;
        kl += lp.exp() * (lp - lq);
    }
    Ok(if kl < 0.0 { 0.0 } else { kl })
}

/// Per-position comparison of a reference logits row against a candidate logits row.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct RowMetrics {
    pub kl: f64,
    /// `-log P(target)` under the reference model.
    pub nll_ref: f64,
    /// `-log Q(target)` under the candidate model.
    pub nll_candidate: f64,
    /// Whether both rows put the target distribution's argmax on the same token.
    pub top1_match: bool,
}

/// One pass over a reference/candidate row pair: forward KL, target NLLs and top-1 agreement.
pub fn compare_logits(p_logits: &[f32], q_logits: &[f32], target: u32) -> Result<RowMetrics> {
    check_row_pair(p_logits, q_logits)?;
    let target = target as usize;
    ensure!(target < p_logits.len(), "target token {target} is outside vocabulary {}", p_logits.len());
    let (lse_p, lse_q) = (log_sum_exp(p_logits), log_sum_exp(q_logits));
    let (mut kl, mut argmax_p, mut argmax_q, mut best_p, mut best_q) = (0.0, 0, 0, f64::NEG_INFINITY, f64::NEG_INFINITY);
    for (i, (&p, &q)) in p_logits.iter().zip(q_logits).enumerate() {
        let (pf, qf) = (p as f64, q as f64);
        if pf > best_p { best_p = pf; argmax_p = i; }
        if qf > best_q { best_q = qf; argmax_q = i; }
        let lp = pf - lse_p;
        let lq = qf - lse_q;
        kl += lp.exp() * (lp - lq);
    }
    let (lp_target, lq_target) = (p_logits[target] as f64 - lse_p, q_logits[target] as f64 - lse_q);
    Ok(RowMetrics {
        kl: if kl < 0.0 { 0.0 } else { kl },
        nll_ref: -lp_target,
        nll_candidate: -lq_target,
        top1_match: argmax_p == argmax_q,
    })
}

/// Linear-interpolated quantile (`p` in 0..=1) of an already sorted slice.
pub fn quantile(sorted: &[f64], p: f64) -> f64 {
    if sorted.is_empty() { return f64::NAN; }
    let p = p.clamp(0.0, 1.0);
    let pos = p * (sorted.len() - 1) as f64;
    let lo = pos.floor() as usize;
    let hi = pos.ceil() as usize;
    if lo == hi { sorted[lo] } else { sorted[lo] + (sorted[hi] - sorted[lo]) * (pos - lo as f64) }
}

/// Aggregate KL report across scored positions.
#[derive(Debug, Clone, PartialEq)]
pub struct KlSummary {
    pub positions: usize,
    pub vocab: usize,
    pub chunks: usize,
    pub kl_mean: f64,
    pub kl_median: f64,
    pub kl_p99: f64,
    pub kl_max: f64,
    pub ppl_ref: f64,
    pub ppl_candidate: f64,
    pub top1_matches: usize,
    pub top1_agreement: f64,
}

impl KlSummary {
    /// Summarize per-position KL values and summed NLLs. Perplexities are `exp(nll_total / positions)`.
    pub fn new(kls: &[f64], nll_ref_total: f64, nll_candidate_total: f64, top1_matches: usize, vocab: usize, chunks: usize) -> Result<Self> {
        ensure!(!kls.is_empty(), "cannot summarize zero scored positions");
        for (i, &k) in kls.iter().enumerate() {
            ensure!(k.is_finite(), "KL at position {i} is not finite ({k})");
        }
        let positions = kls.len();
        let mean = kls.iter().sum::<f64>() / positions as f64;
        let mut sorted = kls.to_vec();
        sorted.sort_by(f64::total_cmp);
        let median = quantile(&sorted, 0.5);
        let p99 = quantile(&sorted, 0.99);
        let max = *sorted.last().unwrap();
        let matches = top1_matches.min(positions);
        Ok(Self {
            positions,
            vocab,
            chunks,
            kl_mean: mean,
            kl_median: median,
            kl_p99: p99,
            kl_max: max,
            ppl_ref: (nll_ref_total / positions as f64).exp(),
            ppl_candidate: (nll_candidate_total / positions as f64).exp(),
            top1_matches: matches,
            top1_agreement: matches as f64 / positions as f64,
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::sync::atomic::{AtomicU64, Ordering};

    static NEXT_TEMP: AtomicU64 = AtomicU64::new(0);

    fn temp_path(tag: &str) -> std::path::PathBuf {
        std::env::temp_dir().join(format!("strata-klref-{}-{}-{tag}.bin", std::process::id(), NEXT_TEMP.fetch_add(1, Ordering::Relaxed)))
    }

    fn sample_header() -> RefHeader {
        // ctx_len 4 -> first = 2, scored positions = 1 (token at index 3 predicts the next prompt token).
        RefHeader::new(5, 4, 2, vec![0, 1, 2, 3, 1, 2, 3, 4], vec![3, 4]).unwrap()
    }

    #[test]
    fn header_round_trip_and_streaming_io() {
        let header = sample_header();
        assert_eq!(header.positions_per_chunk(), 1);
        assert_eq!(header.positions(), 2);
        assert_eq!(header.chunk_prompt(1).unwrap(), &[1, 2, 3, 4]);
        assert_eq!(header.chunk_targets(1).unwrap(), &[4]);
        let rows = vec![
            vec![0.0, 1.0, 2.0, 3.0, 4.0],
            vec![-2.5, 0.25, 1.5, 0.0, -1.0],
        ];
        let path = temp_path("roundtrip");
        {
            let mut w = RefWriter::create(&path, header.clone()).unwrap();
            for row in &rows { w.write_logits(row).unwrap(); }
            w.finish().unwrap();
        }
        let mut r = RefReader::open(&path).unwrap();
        assert_eq!(r.header(), &header);
        assert_eq!(r.remaining(), 2);
        let mut row = Vec::new();
        let mut got = Vec::new();
        while r.read_logits(&mut row).unwrap() { got.push(row.clone()); }
        assert_eq!(got, rows);
        assert_eq!(r.rows_read(), 2);
        let loaded = KlReference::load(&path).unwrap();
        assert_eq!(loaded.header, header);
        assert_eq!(loaded.row(0).unwrap(), rows[0].as_slice());
        assert_eq!(loaded.row(1).unwrap(), rows[1].as_slice());
        let p2 = temp_path("save");
        loaded.save(&p2).unwrap();
        assert_eq!(read_reference(&p2).unwrap(), loaded);
        let _ = std::fs::remove_file(&path);
        let _ = std::fs::remove_file(&p2);
    }

    #[test]
    fn header_and_file_validation() {
        // Count mismatches, out-of-vocabulary ids and target/prompt disagreement are rejected.
        assert!(RefHeader::new(0, 4, 1, vec![0, 1, 2, 3], vec![3]).is_err());
        assert!(RefHeader::new(5, 3, 1, vec![0, 1, 2], vec![2]).is_err());
        assert!(RefHeader::new(5, 4, 1, vec![0, 1, 2, 3], vec![]).is_err());
        assert!(RefHeader::new(5, 4, 1, vec![0, 1, 2, 3], vec![2]).is_err());
        assert!(RefHeader::new(3, 4, 1, vec![0, 1, 2, 3], vec![3]).is_err());

        let header = sample_header();
        let rows = vec![vec![0.0, 1.0, 2.0, 3.0, 4.0], vec![1.0, 0.0, 0.0, 0.0, 0.0]];
        let path = temp_path("validate");
        {
            let mut w = RefWriter::create(&path, header.clone()).unwrap();
            for row in &rows { w.write_logits(row).unwrap(); }
            w.finish().unwrap();
        }
        let valid = std::fs::read(&path).unwrap();

        let bad_magic = temp_path("bad-magic");
        let mut bytes = valid.clone();
        bytes[0] = b'X';
        std::fs::write(&bad_magic, &bytes).unwrap();
        assert!(RefReader::open(&bad_magic).is_err());

        let bad_version = temp_path("bad-version");
        let mut bytes = valid.clone();
        bytes[8..12].copy_from_slice(&2u32.to_le_bytes());
        std::fs::write(&bad_version, &bytes).unwrap();
        let err = RefReader::open(&bad_version).unwrap_err().to_string();
        assert!(err.contains("unsupported reference version 2"), "{err}");

        let truncated = temp_path("truncated");
        std::fs::write(&truncated, &valid[..valid.len() - 1]).unwrap();
        assert!(RefReader::open(&truncated).is_err());

        let trailing = temp_path("trailing");
        let mut bytes = valid.clone();
        bytes.push(0);
        std::fs::write(&trailing, &bytes).unwrap();
        assert!(RefReader::open(&trailing).is_err());

        let non_finite = temp_path("nan");
        let mut bytes = valid.clone();
        let last = bytes.len() - 4;
        bytes[last..].copy_from_slice(&f32::NAN.to_le_bytes());
        std::fs::write(&non_finite, &bytes).unwrap();
        let mut r = RefReader::open(&non_finite).unwrap();
        assert!(r.read_logits(&mut vec![0.0; 4]).is_ok());
        assert!(r.read_logits(&mut vec![0.0; 4]).is_err());

        let bad_id = temp_path("bad-id");
        let mut bytes = valid.clone();
        // First prompt token starts at byte 36.
        bytes[36..40].copy_from_slice(&99u32.to_le_bytes());
        std::fs::write(&bad_id, &bytes).unwrap();
        assert!(RefReader::open(&bad_id).is_err());

        for p in [&path, &bad_magic, &bad_version, &truncated, &trailing, &non_finite, &bad_id] {
            let _ = std::fs::remove_file(p);
        }
    }

    #[test]
    fn log_probs_are_stable_and_forward_kl_matches_the_definition() {
        // Large shared offset must not overflow the exponentials.
        let big = [1000.0f32, 1000.0];
        assert!((log_sum_exp(&big) - (1000.0 + 2.0f64.ln())).abs() < 1e-12);
        let lp = log_probs(&big);
        assert!((lp[0] - 0.5f64.ln()).abs() < 1e-12);
        assert!((lp[0].exp() + lp[1].exp() - 1.0).abs() < 1e-12);

        // Uniform P = (1/2, 1/2), Q = (1/3, 2/3): D_KL(P || Q) = 0.5*ln(1.125).
        let p = [0.0f32, 0.0];
        let q = [0.0f32, 2.0f32.ln()];
        let want = 0.5 * (1.125f64).ln();
        let got = forward_kl(&p, &q).unwrap();
        // q's ln2 is an f32, so compare at f32 precision.
        assert!((got - want).abs() < 1e-6, "forward_kl {got}, want {want}");
        assert!(forward_kl(&p, &p).unwrap().abs() < 1e-12);
        let reverse = forward_kl(&q, &p).unwrap();
        assert!(reverse > 0.0 && (reverse - want).abs() > 1e-3, "KL must be asymmetric: {reverse}");
        assert!(forward_kl(&[0.0], &[0.0, 1.0]).is_err());
        assert!(forward_kl(&[0.0, f32::NAN], &[0.0, 0.0]).is_err());

        let row = compare_logits(&p, &q, 1).unwrap();
        assert!((row.kl - want).abs() < 1e-6);
        assert!((row.nll_ref - 2.0f64.ln()).abs() < 1e-12);
        // Q has target 1 probability 2/3.
        assert!((row.nll_candidate - (1.5f64).ln()).abs() < 1e-6);
        // P ties choose token 0; Q's argmax is token 1.
        assert!(!row.top1_match);
        assert!(compare_logits(&p, &p, 1).unwrap().top1_match);
        let flipped = compare_logits(&[0.0, 1.0], &[1.0, 0.0], 0).unwrap();
        assert!(!flipped.top1_match);
        assert!(compare_logits(&p, &p, 2).is_err());
    }

    #[test]
    fn summary_reports_median_mean_p99_and_ppl() {
        let kls = [1.0, 2.0, 3.0, 4.0, 100.0];
        let s = KlSummary::new(&kls, 10.0 * 5.0, 5.0 * 5.0, 4, 2048, 7).unwrap();
        assert_eq!(s.positions, 5);
        assert_eq!((s.vocab, s.chunks), (2048, 7));
        assert!((s.kl_mean - 22.0).abs() < 1e-12);
        assert!((s.kl_median - 3.0).abs() < 1e-12);
        // Linear interpolation at 0.99 * (5 - 1) = 3.96 between 4 and 100.
        assert!((s.kl_p99 - 96.16).abs() < 1e-12);
        assert_eq!(s.kl_max, 100.0);
        assert!((s.ppl_ref - 10.0f64.exp()).abs() < 1e-9);
        assert!((s.ppl_candidate - 5.0f64.exp()).abs() < 1e-9);
        assert_eq!(s.top1_matches, 4);
        assert!((s.top1_agreement - 0.8).abs() < 1e-12);
        assert!(KlSummary::new(&[], 0.0, 0.0, 0, 1, 1).is_err());
        assert!(KlSummary::new(&[1.0, f64::NAN], 0.0, 0.0, 0, 1, 1).is_err());
    }
}
