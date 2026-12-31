//! Reference-counted KVarN tile pool: tagged tiles, prefix routing, idle-cache LRU, MTP rollback, cancellation
//! hooks and decode-workspace accounting.
//!
//! Routing: a radix tree over token ids; every completed group boundary owns one quantized tile. A live handle
//! holds reference counts on the tiles along its path. Normal release moves tiles whose count drops to zero into
//! an idle cache (prefix reuse across requests); an abort releases them instead (unshared KV tiles recycled
//! immediately, shared prefixes kept). Capacity pressure evicts idle tiles least-recently-used first.
//!
//! Every tile carries its own metadata tag (`spec_id`, K/V bits, group size, scale layout) so a pool report and a
//! dequantize call never rely on hidden global state.
//!
//! Accounting: the decode workspace is pre-allocated and subtracted—plus the profiler reserve clamp and any graph
//! capture overhead—*before* the KV tile capacity is reported, so a VRAM figure never over-promises tiles
//! (`AGENTS.md`: no silent VRAM regressions).

use anyhow::{bail, Result};
use rayon::prelude::*;
use std::collections::{HashMap, VecDeque};

use crate::cancel::CancellationToken;
use super::spec::{KvarnSpec, SINKHORN_ITERS};
use super::tile::{self, record_bytes, SCALE_LAYOUT};

/// Explicit metadata tag that travels with one physical tile.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct TileMeta {
    pub tile: u32,
    /// Stable spec tag ([`KvarnSpec::id`]): 0 = f16 reference fallback.
    pub spec_id: u16,
    pub k_bits: u8,
    pub v_bits: u8,
    pub group: usize,
    /// Layout identifier of the variance/scale metadata in each record.
    pub scale_layout: &'static str,
    pub sealed: bool,
    pub refs: u32,
    pub idle: bool,
}

/// One quantized tile: `group` tokens of K and V for every head slice of one layer.
struct Tile {
    id: u32,
    spec: KvarnSpec,
    /// Quantized record bytes per side (empty until sealed; the reference fallback stores f16 rows).
    k: Vec<u8>,
    v: Vec<u8>,
    /// Live handles covering this tile.
    refs: u32,
    /// Last-use stamp for LRU.
    used: u64,
    /// Idle-cache membership (refs == 0, kept for prefix reuse).
    idle: bool,
    /// Bumped every time a slot is recycled; stale rollback journal entries are ignored.
    generation: u32,
}

impl Tile {
    fn meta(&self) -> TileMeta {
        TileMeta {
            tile: self.id,
            spec_id: self.spec.id,
            k_bits: self.spec.k_bits,
            v_bits: self.spec.v_bits,
            group: self.spec.group,
            scale_layout: SCALE_LAYOUT,
            sealed: !self.k.is_empty() && !self.v.is_empty(),
            refs: self.refs,
            idle: self.idle,
        }
    }
}

/// Radix node: one token; `tile` is set when the node completes a group boundary.
struct Node {
    token: u32,
    parent: Option<usize>,
    children: HashMap<u32, usize>,
    tile: Option<u32>,
    refs: u32,
    used: u64,
}

/// A live prefix path: the tiles whose references the handle holds.
#[derive(Debug)]
pub struct PrefixHandle {
    nodes: Vec<usize>,
    tiles: Vec<u32>,
    tokens: usize,
}

impl PrefixHandle {
    pub fn tokens(&self) -> usize { self.tokens }
    pub fn tiles(&self) -> &[u32] { &self.tiles }
}

enum Entry {
    /// Previous record bytes of a tile before a seal overwrote them (undo for MTP rejection).
    Seal { tile: u32, generation: u32, prev_k: Vec<u8>, prev_v: Vec<u8> },
}

/// Rollback mark: journal length at checkpoint time.
#[derive(Debug, Clone, Copy)]
pub struct Mark {
    pub journal_len: usize,
}

/// Quantized records for one tile, produced by [`TilePool::seal_job`] (or the free function
/// [`prepare_seal`]). Preparing a job on host threads/rayon can overlap with routing/decode metadata work and is
/// committed later with [`TilePool::seal_precomputed`].
#[derive(Clone, Debug)]
pub struct SealJob {
    pub spec_id: u16,
    pub k: Vec<u8>,
    pub v: Vec<u8>,
}

pub struct TilePool {
    spec: KvarnSpec,
    head_dim: usize,
    record_dim: usize,
    head_slices: usize,
    /// Bytes of one side's records per tile (all head slices).
    k_side_bytes: usize,
    v_side_bytes: usize,
    pub tile_bytes: usize,
    max_tiles: usize,
    tiles: Vec<Option<Tile>>,
    free: Vec<u32>,
    idle: VecDeque<u32>,
    next: u32,
    clock: u64,
    nodes: Vec<Node>,
    journal: Vec<Entry>,
    rotate: bool,
    iters: usize,
}

impl TilePool {
    /// Pool for one layer's cache at `head_dim` with `spec`'s bitwidths. `max_tiles == 0` means unlimited.
    pub fn new(spec: KvarnSpec, head_dim: usize, max_tiles: usize) -> Result<TilePool> {
        spec.validate().map_err(|e| anyhow::anyhow!(e))?;
        let (record_dim, head_slices) = spec
            .geometry_for(head_dim)
            .ok_or_else(|| anyhow::anyhow!("unsupported head_dim {head_dim} for KVarN"))?;
        let group = spec.group;
        let k_side = head_slices * record_bytes(record_dim, group, spec.k_bits, false);
        let v_side = head_slices * record_bytes(record_dim, group, spec.v_bits, true);
        Ok(TilePool {
            spec, head_dim, record_dim, head_slices,
            k_side_bytes: k_side, v_side_bytes: v_side,
            tile_bytes: k_side + v_side,
            max_tiles,
            tiles: Vec::new(), free: Vec::new(), idle: VecDeque::new(),
            next: 0, clock: 0,
            nodes: vec![Node { token: 0, parent: None, children: HashMap::new(), tile: None, refs: 0, used: 0 }],
            journal: Vec::new(),
            rotate: true,
            iters: SINKHORN_ITERS,
        })
    }

    /// Rotation domain: K (and V) are stored Hadamard-rotated; queries rotate with the same transform
    /// (`KVARN_ALGORITHM.md` §8). Off keeps the original domain.
    pub fn set_rotate(&mut self, rotate: bool) { self.rotate = rotate; }

    /// Sinkhorn iterations used by later seals (reference default 16; must be > 0).
    pub fn set_iters(&mut self, iters: usize) {
        if iters > 0 { self.iters = iters; }
    }

    pub fn spec(&self) -> KvarnSpec { self.spec }
    pub fn head_dim(&self) -> usize { self.head_dim }
    pub fn rotate(&self) -> bool { self.rotate }

    pub fn allocated(&self) -> usize { self.tiles.iter().filter(|t| t.is_some()).count() }
    pub fn idle_count(&self) -> usize { self.tiles.iter().flatten().filter(|t| t.idle && t.refs == 0).count() }
    pub fn used_bytes(&self) -> usize {
        self.tiles.iter().flatten().map(|t| t.k.len() + t.v.len()).sum()
    }

    /// Metadata tags of every allocated tile (including idle ones).
    pub fn tiles_meta(&self) -> Vec<TileMeta> {
        self.tiles.iter().flatten().map(Tile::meta).collect()
    }

    pub fn tile_meta(&self, tile_id: u32) -> Result<TileMeta> {
        self.tiles
            .get(tile_id as usize)
            .and_then(|t| t.as_ref())
            .map(Tile::meta)
            .ok_or_else(|| anyhow::anyhow!("tile {tile_id} gone"))
    }

    /// Walk/create the radix path for `tokens`; every node on the path gains a reference, and every completed
    /// group boundary gets a tile with its refs bumped. The trailing partial group stays in the caller's stage
    /// (never sealed early).
    pub fn acquire(&mut self, tokens: &[u32]) -> Result<PrefixHandle> {
        let group = self.spec.group;
        let mut node = 0usize;
        let mut handle = PrefixHandle { nodes: Vec::new(), tiles: Vec::new(), tokens: tokens.len() };
        for (i, tok) in tokens.iter().enumerate() {
            match self.nodes[node].children.get(tok).copied() {
                Some(child) => node = child,
                None => {
                    self.clock += 1;
                    let child = self.nodes.len();
                    self.nodes.push(Node {
                        token: *tok, parent: Some(node), children: HashMap::new(),
                        tile: None, refs: 0, used: self.clock,
                    });
                    self.nodes[node].children.insert(*tok, child);
                    node = child;
                }
            }
            self.nodes[node].used = self.clock;
            self.nodes[node].refs += 1;
            handle.nodes.push(node);
            if (i + 1) % group == 0 {
                let tile = match self.ensure_tile(node) {
                    Ok(t) => t,
                    Err(e) => {
                        self.abort_release(handle);
                        return Err(e);
                    }
                };
                self.tiles[tile as usize].as_mut().unwrap().refs += 1;
                handle.tiles.push(tile);
            }
        }
        Ok(handle)
    }

    /// Cancellation-aware acquire: checks `token` before starting and at every completed group boundary. A
    /// cancelled acquire aborts its partial handle immediately (unshared tiles recycled, shared prefixes kept).
    pub fn acquire_cancellable(&mut self, tokens: &[u32], token: &CancellationToken) -> Result<Option<PrefixHandle>> {
        if token.cancelled() { return Ok(None); }
        let group = self.spec.group;
        let mut node = 0usize;
        let mut handle = PrefixHandle { nodes: Vec::new(), tiles: Vec::new(), tokens: tokens.len() };
        for (i, tok) in tokens.iter().enumerate() {
            if i > 0 && i % group == 0 && token.cancelled() {
                self.abort_release(handle);
                return Ok(None);
            }
            match self.nodes[node].children.get(tok).copied() {
                Some(child) => node = child,
                None => {
                    self.clock += 1;
                    let child = self.nodes.len();
                    self.nodes.push(Node {
                        token: *tok, parent: Some(node), children: HashMap::new(),
                        tile: None, refs: 0, used: self.clock,
                    });
                    self.nodes[node].children.insert(*tok, child);
                    node = child;
                }
            }
            self.nodes[node].used = self.clock;
            self.nodes[node].refs += 1;
            handle.nodes.push(node);
            if (i + 1) % group == 0 {
                let tile = match self.ensure_tile(node) {
                    Ok(t) => t,
                    Err(e) => {
                        self.abort_release(handle);
                        return Err(e);
                    }
                };
                self.tiles[tile as usize].as_mut().unwrap().refs += 1;
                handle.tiles.push(tile);
            }
        }
        if token.cancelled() {
            self.abort_release(handle);
            return Ok(None);
        }
        Ok(Some(handle))
    }

    fn ensure_tile(&mut self, node: usize) -> Result<u32> {
        if let Some(t) = self.nodes[node].tile {
            return Ok(t);
        }
        let tile = self.alloc_tile()?;
        self.nodes[node].tile = Some(tile);
        Ok(tile)
    }

    fn alloc_tile(&mut self) -> Result<u32> {
        self.clock += 1;
        if let Some(id) = self.free.pop() {
            self.idle.retain(|&x| x != id);
            let spec = self.spec;
            let t = self.tiles[id as usize].as_mut().unwrap();
            t.spec = spec;
            t.k.clear(); t.v.clear(); t.refs = 0; t.idle = false; t.used = self.clock;
            t.generation = t.generation.wrapping_add(1);
            return Ok(id);
        }
        if self.max_tiles > 0 && self.allocated() >= self.max_tiles {
            // Evict the least-recently-used idle tile (refs == 0) before growing past the cap.
            if let Some(id) = self.evict_idle() { return Ok(id); }
            bail!("KVarN pool at capacity ({0} tiles) and no idle tile to evict", self.max_tiles);
        }
        let id = self.next;
        self.next += 1;
        self.tiles.push(None);
        self.tiles[id as usize] = Some(Tile {
            id, spec: self.spec, k: Vec::new(), v: Vec::new(), refs: 0,
            used: self.clock, idle: false, generation: 1,
        });
        Ok(id)
    }

    /// Detach a node's tile. Leaf nodes with no tile and no live refs are pruned upward so the radix cannot grow
    /// without bound across unique prefixes.
    fn detach_tile(&mut self, node: usize) -> Option<u32> {
        let tile = self.nodes.get_mut(node)?.tile.take()?;
        self.try_prune(node);
        Some(tile)
    }

    fn try_prune(&mut self, mut node: usize) {
        while node != 0 {
            let (parent, token, leaf, idle) = {
                let n = &self.nodes[node];
                (n.parent, n.token, n.children.is_empty() && n.tile.is_none(), n.refs == 0)
            };
            if !leaf || !idle { break; }
            if let Some(p) = parent {
                self.nodes[p].children.remove(&token);
            }
            node = parent.unwrap_or(0);
        }
    }

    /// Drop the least-recently-used idle tile, returning its id for reuse. `None` when nothing is evictable.
    fn evict_idle(&mut self) -> Option<u32> {
        let mut victim: Option<(u64, u32)> = None;
        for t in self.tiles.iter().flatten() {
            if t.idle && t.refs == 0 && victim.is_none_or(|(u, _)| t.used < u) {
                victim = Some((t.used, t.id));
            }
        }
        let id = victim?.1;
        if let Some(node) = self.node_of_tile(id) {
            let _ = self.detach_tile(node);
        }
        self.idle.retain(|&x| x != id);
        let t = self.tiles[id as usize].as_mut()?;
        t.k.clear();
        t.v.clear();
        t.idle = false;
        t.generation = t.generation.wrapping_add(1);
        Some(id)
    }

    fn node_of_tile(&self, tile: u32) -> Option<usize> {
        self.nodes.iter().position(|n| n.tile == Some(tile))
    }

    /// Normal release: refs drop; tiles at zero go to the idle cache (prefix reuse keeps them).
    pub fn release(&mut self, handle: PrefixHandle) {
        self.clock += 1;
        for tile in handle.tiles {
            if let Some(t) = self.tiles.get_mut(tile as usize).and_then(|t| t.as_mut()) {
                t.refs = t.refs.saturating_sub(1);
                t.used = self.clock;
                if t.refs == 0 && !t.idle {
                    t.idle = true;
                    self.idle.push_back(tile);
                }
            }
        }
        for node in handle.nodes.iter().rev() {
            let n = &mut self.nodes[*node];
            n.refs = n.refs.saturating_sub(1);
            n.used = self.clock;
        }
        for node in handle.nodes.iter().rev().copied() {
            self.try_prune(node);
        }
    }

    /// Abort release: tiles whose refs drop to zero are recycled immediately (unshared KV tiles freed now);
    /// tiles still referenced by another live handle keep their prefix.
    pub fn abort_release(&mut self, handle: PrefixHandle) {
        self.clock += 1;
        for tile in handle.tiles {
            let drops = {
                let Some(t) = self.tiles.get_mut(tile as usize).and_then(|t| t.as_mut()) else { continue };
                t.refs = t.refs.saturating_sub(1);
                t.refs == 0
            };
            if drops {
                if let Some(node) = self.node_of_tile(tile) {
                    let _ = self.detach_tile(node);
                }
                self.idle.retain(|&x| x != tile);
                if let Some(t) = self.tiles.get_mut(tile as usize).and_then(|t| t.as_mut()) {
                    t.k.clear();
                    t.v.clear();
                    t.idle = false;
                    t.generation = t.generation.wrapping_add(1);
                }
                if !self.free.contains(&tile) { self.free.push(tile); }
            }
        }
        for node in handle.nodes.iter().rev() {
            let n = &mut self.nodes[*node];
            n.refs = n.refs.saturating_sub(1);
        }
        for node in handle.nodes.iter().rev().copied() {
            self.try_prune(node);
        }
    }

    /// Release according to cancellation state: aborted/disconnected requests recycle unshared tiles at once;
    /// completed requests keep their prefix cached for reuse.
    pub fn finish(&mut self, handle: PrefixHandle, token: &CancellationToken) {
        if token.cancelled() { self.abort_release(handle); } else { self.release(handle); }
    }

    /// Quantize one tile's completed group into a [`SealJob`] without mutating the pool. Pure/parallel host work
    /// that can be overlapped with acquire/decode scheduling, then committed with [`seal_precomputed`].
    pub fn seal_job(&self, k_tile: &[f32], v_tile: &[f32]) -> Result<SealJob> {
        prepare_seal(self.spec, self.head_dim, k_tile, v_tile, self.rotate, self.iters)
    }

    /// Seal one tile's completed group: quantize the flat K/V tiles (`head_slices * record_dim * group` floats
    /// each) into records, journaling the previous bytes for rollback.
    pub fn seal(&mut self, tile_id: u32, k_tile: &[f32], v_tile: &[f32]) -> Result<()> {
        let job = self.seal_job(k_tile, v_tile)?;
        self.seal_precomputed(tile_id, job)
    }

    /// Commit a previously prepared [`SealJob`] onto `tile_id`, journaling previous bytes with the slot's
    /// generation so stale marks cannot corrupt a recycled slot.
    pub fn seal_precomputed(&mut self, tile_id: u32, job: SealJob) -> Result<()> {
        anyhow::ensure!(job.spec_id == self.spec.id, "seal job spec tag {} does not match pool {}", job.spec_id, self.spec.id);
        anyhow::ensure!(job.k.len() == self.k_side_bytes && job.v.len() == self.v_side_bytes,
            "seal job record sizes {} / {} do not match tile {} / {}", job.k.len(), job.v.len(), self.k_side_bytes, self.v_side_bytes);
        let slot = self.tiles.get_mut(tile_id as usize).and_then(|t| t.as_mut())
            .ok_or_else(|| anyhow::anyhow!("tile {tile_id} gone"))?;
        let prev_k = std::mem::replace(&mut slot.k, job.k);
        let prev_v = std::mem::replace(&mut slot.v, job.v);
        let generation = slot.generation;
        slot.used = self.clock;
        self.journal.push(Entry::Seal { tile: tile_id, generation, prev_k, prev_v });
        Ok(())
    }

    /// Dequantize one side of a sealed tile back to flat f32 (host attention, fp32 accumulation downstream).
    /// Uses the tile's own metadata tag; the rotation domain is inverted so callers see original-space values.
    pub fn dequant_side(&self, tile_id: u32, value: bool) -> Result<Vec<f32>> {
        let t = self.tiles.get(tile_id as usize).and_then(|t| t.as_ref())
            .ok_or_else(|| anyhow::anyhow!("tile {tile_id} gone"))?;
        anyhow::ensure!(!t.k.is_empty() && !t.v.is_empty(), "tile {tile_id} not sealed");
        let spec = t.spec;
        let bits = if value { spec.v_bits } else { spec.k_bits };
        let group = spec.group;
        let rb = record_bytes(self.record_dim, group, bits, value);
        let side = if value { &t.v } else { &t.k };
        anyhow::ensure!(side.len() >= self.head_slices * rb, "tile {tile_id} record short");
        let mut out = vec![0.0f32; self.head_slices * self.record_dim * group];
        for s in 0..self.head_slices {
            let rows = tile::load_tile(&side[s * rb..(s + 1) * rb], self.record_dim, group, bits, value, self.rotate);
            out[s * self.record_dim * group..(s + 1) * self.record_dim * group].copy_from_slice(&rows);
        }
        Ok(out)
    }

    /// Allocate a detached tile for an append-only single-sequence cache (no radix prefix node). The tile is never
    /// idle, so capacity eviction cannot recycle it; seal it with [`TilePool::seal_tokens`] or [`TilePool::seal`].
    pub fn alloc_standalone(&mut self) -> Result<u32> {
        self.alloc_tile()
    }

    /// Seal one completed group given token-major K/V (`[group, head_dim]`, all KV heads flattened in the
    /// projection's own order). Converts to the per-slice record layout of [`TilePool::seal`].
    pub fn seal_tokens(&mut self, tile_id: u32, k_tokens: &[f32], v_tokens: &[f32]) -> Result<()> {
        let group = self.spec.group;
        let kv_dim = self.head_dim;
        let expect = group * kv_dim;
        anyhow::ensure!(
            k_tokens.len() == expect && v_tokens.len() == expect,
            "KV token tile must be {group} x {kv_dim} = {expect} floats per side, got {} / {}",
            k_tokens.len(), v_tokens.len()
        );
        let (rd, slices) = self.spec.geometry_for(kv_dim)
            .ok_or_else(|| anyhow::anyhow!("unsupported head_dim {kv_dim} for KVarN"))?;
        let mut k_tile = vec![0f32; slices * rd * group];
        let mut v_tile = vec![0f32; slices * rd * group];
        for s in 0..slices {
            let base = s * rd * group;
            for f in 0..rd {
                let dim = s * rd + f;
                for t in 0..group {
                    k_tile[base + f * group + t] = k_tokens[t * kv_dim + dim];
                    v_tile[base + t * rd + f] = v_tokens[t * kv_dim + dim];
                }
            }
        }
        self.seal(tile_id, &k_tile, &v_tile)
    }

    /// Dequantize a sealed tile back to token-major K/V (`[group, head_dim]`): the inverse layout of
    /// [`TilePool::seal_tokens`], in original (unrotated) space.
    pub fn dequant_tile(&self, tile_id: u32) -> Result<(Vec<f32>, Vec<f32>)> {
        let group = self.spec.group;
        let kv_dim = self.head_dim;
        let (k_flat, v_flat) = (self.dequant_side(tile_id, false)?, self.dequant_side(tile_id, true)?);
        let (rd, slices) = self.spec.geometry_for(kv_dim)
            .ok_or_else(|| anyhow::anyhow!("unsupported head_dim {kv_dim} for KVarN"))?;
        let mut k_tok = vec![0f32; group * kv_dim];
        let mut v_tok = vec![0f32; group * kv_dim];
        for s in 0..slices {
            let base = s * rd * group;
            for f in 0..rd {
                let dim = s * rd + f;
                for t in 0..group {
                    k_tok[t * kv_dim + dim] = k_flat[base + f * group + t];
                    v_tok[t * kv_dim + dim] = v_flat[base + t * rd + f];
                }
            }
        }
        Ok((k_tok, v_tok))
    }

    /// Rollback mark for speculative (MTP) writes: records the journal length.
    pub fn checkpoint(&self) -> Mark {
        Mark { journal_len: self.journal.len() }
    }

    /// Commit everything up to `mark`: drop older undo entries so the journal stays bounded.
    pub fn commit(&mut self, mark: Mark) {
        if mark.journal_len <= self.journal.len() {
            self.journal.drain(..mark.journal_len);
        }
    }

    /// Reject a draft: undo every seal made after `mark` (MTP rollback aligned to tile boundaries). Entries whose
    /// tile slot was recycled since the seal are skipped (generation mismatch).
    pub fn rollback(&mut self, mark: Mark) {
        while self.journal.len() > mark.journal_len {
            match self.journal.pop() {
                Some(Entry::Seal { tile, generation, prev_k, prev_v }) => {
                    if let Some(t) = self.tiles.get_mut(tile as usize).and_then(|t| t.as_mut()) {
                        if t.generation == generation {
                            t.k = prev_k;
                            t.v = prev_v;
                        }
                    }
                }
                None => break,
            }
        }
    }
}

/// Prepare quantized K/V records for one tile without a pool (pure host function). Uses rayon across head slices
/// when there is more than one; deterministic and identical to [`TilePool::seal`].
pub fn prepare_seal(spec: KvarnSpec, head_dim: usize, k_tile: &[f32], v_tile: &[f32], rotate: bool, iters: usize) -> Result<SealJob> {
    spec.validate().map_err(|e| anyhow::anyhow!(e))?;
    anyhow::ensure!(iters > 0, "Sinkhorn iterations must be > 0");
    let (record_dim, head_slices) = spec.geometry_for(head_dim).ok_or_else(|| anyhow::anyhow!("unsupported head_dim {head_dim} for KVarN"))?;
    let expect = head_slices * record_dim * spec.group;
    anyhow::ensure!(k_tile.len() == expect && v_tile.len() == expect, "tile payload must be {expect} floats per side");
    let encode = |data: &[f32], value: bool, bits: u8| -> Vec<u8> {
        let parts: Vec<Vec<u8>> = (0..head_slices).into_par_iter().map(|s| {
            let base = s * record_dim * spec.group;
            tile::store_tile(&data[base..base + record_dim * spec.group], record_dim, spec.group, bits, value, iters, rotate)
        }).collect();
        let mut out = Vec::with_capacity(head_slices * parts.first().map_or(0, Vec::len));
        for p in parts { out.extend_from_slice(&p); }
        out
    };
    let k = encode(k_tile, false, spec.k_bits);
    let v = encode(v_tile, true, spec.v_bits);
    Ok(SealJob { spec_id: spec.id, k, v })
}

/// Pre-allocated decode workspace: per-layer query staging, K/V dequant scratch and output in fp32, plus a small
/// metadata slab. Allocated once at load and subtracted before any KV capacity figure is reported.
#[derive(Debug, Clone, Copy)]
pub struct DecodeWorkspace {
    pub bytes: usize,
    pub per_layer: usize,
}

pub fn decode_workspace(n_layers: usize, n_head_kv: usize, head_dim: usize, group: usize) -> DecodeWorkspace {
    // Q staging + output + two dequant scratch tiles of the live group, all fp32; 4 KiB of per-layer metadata.
    let per_layer = (3 + 2 * group) * n_head_kv * head_dim * 4 + 4096;
    DecodeWorkspace { bytes: n_layers * per_layer, per_layer }
}

/// Default clamp on the CUDA memory profiler's over-reservation: the driver and context reserve memory the free
/// figure never accounts for; 64 MiB keeps the reported KV capacity honest (`STRATA_KVARN_RESERVE_MIB` overrides).
pub const PROFILER_RESERVE_DEFAULT: usize = 64 << 20;

/// Fixed graph/capture overhead subtracted alongside the workspace for CUDA-graph backends that keep capture
/// arenas alive (override with `STRATA_KVARN_GRAPH_MIB`).
pub const GRAPH_CAPTURE_RESERVE_DEFAULT: usize = 0;

pub fn profiler_reserve() -> usize {
    std::env::var("STRATA_KVARN_RESERVE_MIB").ok().and_then(|v| v.parse::<usize>().ok())
        .map(|mib| mib.saturating_mul(1 << 20))
        .unwrap_or(PROFILER_RESERVE_DEFAULT)
}

pub fn graph_capture_reserve() -> usize {
    std::env::var("STRATA_KVARN_GRAPH_MIB").ok().and_then(|v| v.parse::<usize>().ok())
        .map(|mib| mib.saturating_mul(1 << 20))
        .unwrap_or(GRAPH_CAPTURE_RESERVE_DEFAULT)
}

/// Clamp a profiler-reported free-VRAM figure by the reserve before anything is computed from it.
pub fn clamp_profiler_free(reported: usize, reserve: usize) -> usize {
    reported.saturating_sub(reserve)
}

/// KV tile capacity from clamped free VRAM after the decode workspace and graph/capture overhead.
pub fn kv_tile_capacity_with_overhead(
    free_vram: usize,
    ws: &DecodeWorkspace,
    tile_bytes: usize,
    reserve: usize,
    graph_overhead: usize,
) -> usize {
    let avail = clamp_profiler_free(free_vram, reserve)
        .saturating_sub(ws.bytes)
        .saturating_sub(graph_overhead);
    avail / tile_bytes.max(1)
}

/// KV tile capacity from clamped free VRAM after the decode workspace: the figure the engine may promise.
pub fn kv_tile_capacity(free_vram: usize, ws: &DecodeWorkspace, tile_bytes: usize, reserve: usize) -> usize {
    kv_tile_capacity_with_overhead(free_vram, ws, tile_bytes, reserve, 0)
}

/// Human-readable accounting line; logs the fixed workspace/reserve/overhead before any capacity figure.
pub fn accounting_report(
    free_vram: usize,
    ws: &DecodeWorkspace,
    tile_bytes: usize,
    reserve: usize,
    graph_overhead: usize,
) -> String {
    let cap = kv_tile_capacity_with_overhead(free_vram, ws, tile_bytes, reserve, graph_overhead);
    let avail = clamp_profiler_free(free_vram, reserve).saturating_sub(ws.bytes).saturating_sub(graph_overhead);
    format!(
        "kvarn: fixed decode workspace {} MiB, profiler reserve {} MiB, graph overhead {} MiB, tile {} B -> {} tiles ({} MiB)",
        ws.bytes >> 20, reserve >> 20, graph_overhead >> 20, tile_bytes, cap, avail >> 20
    )
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::kvarn::spec::{KvarnSpec, parse};

    fn pool(spec: KvarnSpec, max: usize) -> TilePool {
        TilePool::new(spec, 128, max).unwrap()
    }

    #[test]
    fn tile_bytes_match_the_format_doc() {
        let p = pool(parse("kvarn4").unwrap(), 0);
        // head_dim 128, kvarn4: 8960 B per side -> 17920 B a tile.
        assert_eq!(p.k_side_bytes, 8960);
        assert_eq!(p.v_side_bytes, 8960);
        assert_eq!(p.tile_bytes, 17920);
        let p64 = TilePool::new(parse("kvarn4").unwrap(), 64, 0).unwrap();
        assert_eq!(p64.tile_bytes, 4608 + 4736);
        let p256 = TilePool::new(parse("kvarn5v4").unwrap(), 256, 0).unwrap();
        // 2 slices: K 11008 B, V 8960 B each.
        assert_eq!(p256.k_side_bytes, 2 * 11008);
        assert_eq!(p256.v_side_bytes, 2 * 8960);
    }

    fn rel_rms(got: &[f32], want: &[f32]) -> f32 {
        let num: f64 = got.iter().zip(want).map(|(a, b)| ((a - b) as f64).powi(2)).sum();
        let den: f64 = want.iter().map(|b| (*b as f64).powi(2)).sum();
        (num / den.max(1e-30)).sqrt() as f32
    }

    fn smooth_tile(group: usize, kv_dim: usize, seed: f32) -> (Vec<f32>, Vec<f32>) {
        let k: Vec<f32> = (0..group * kv_dim)
            .map(|i| {
                let (t, d) = (i / kv_dim, i % kv_dim);
                ((t as f32 * 0.07 + d as f32 * 0.11 + seed).sin() * 0.8) + (d as f32 * 0.03).cos() * 0.4
            })
            .collect();
        let v: Vec<f32> = (0..group * kv_dim)
            .map(|i| {
                let (t, d) = (i / kv_dim, i % kv_dim);
                ((t as f32 * 0.05 - d as f32 * 0.09 + seed * 2.0).cos() * 0.7) - (t as f32 * 0.02).sin() * 0.3
            })
            .collect();
        (k, v)
    }

    #[test]
    fn standalone_token_tiles_seal_and_dequantize_in_token_order() {
        let spec = parse("kvarn4v2").unwrap();
        let (group, kv_dim) = (spec.group, 256usize);
        let mut p = TilePool::new(spec, kv_dim, 0).unwrap();
        let (k, v) = smooth_tile(group, kv_dim, 0.3);
        let id = p.alloc_standalone().unwrap();
        p.seal_tokens(id, &k, &v).unwrap();
        let (kd, vd) = p.dequant_tile(id).unwrap();
        assert_eq!((kd.len(), vd.len()), (group * kv_dim, group * kv_dim));
        let (rk, rv) = (rel_rms(&kd, &k), rel_rms(&vd, &v));
        assert!(rk < 0.35, "K token-major roundtrip relative RMS {rk}");
        assert!(rv < 0.5, "V token-major roundtrip relative RMS {rv}");
        // Detached tiles are live, not idle: capacity eviction cannot recycle them.
        assert_eq!(p.idle_count(), 0);
        assert_eq!(p.allocated(), 1);
        // A second detached tile past the cap is refused instead of evicting the live one.
        let mut capped = TilePool::new(parse("kvarn4").unwrap(), 128, 1).unwrap();
        let first = capped.alloc_standalone().unwrap();
        capped.seal_tokens(first, &smooth_tile(128, 128, 0.1).0, &smooth_tile(128, 128, 0.1).1).unwrap();
        assert!(capped.alloc_standalone().is_err(), "live detached tile must not be evicted for capacity");
    }

    #[test]
    fn standalone_reference_tiles_round_trip_at_f16_precision() {
        let spec = KvarnSpec::REFERENCE;
        let (group, kv_dim) = (spec.group, 128usize);
        let mut p = TilePool::new(spec, kv_dim, 0).unwrap();
        let (k, v) = smooth_tile(group, kv_dim, 1.1);
        let id = p.alloc_standalone().unwrap();
        p.seal_tokens(id, &k, &v).unwrap();
        let (kd, vd) = p.dequant_tile(id).unwrap();
        assert!(rel_rms(&kd, &k) < 2e-3, "reference K roundtrip {}", rel_rms(&kd, &k));
        assert!(rel_rms(&vd, &v) < 2e-3, "reference V roundtrip {}", rel_rms(&vd, &v));
        // Token order is preserved: token 0's coefficients differ from token 1's.
        assert_ne!(kd[..kv_dim], kd[kv_dim..2 * kv_dim]);
    }

    #[test]
    fn acquire_reuses_shared_prefix_tiles() {
        let mut p = pool(parse("kvarn4").unwrap(), 0);
        let a: Vec<u32> = (0..256).map(|i| 1000 + i).collect();
        let b: Vec<u32> = (0..256).map(|i| 1000 + i % 251).collect(); // shares the first 251 tokens with a
        let h1 = p.acquire(&a).unwrap();
        let h2 = p.acquire(&b).unwrap();
        // First group (128 tokens) is identical: one tile, two refs.
        assert_eq!(h1.tiles[0], h2.tiles[0]);
        assert_eq!(p.tiles[h1.tiles[0] as usize].as_ref().unwrap().refs, 2);
        assert_eq!(p.allocated(), 3); // two distinct group tiles + ... a's second group, b's second group differs
        p.release(h1);
        assert_eq!(p.tiles[h2.tiles[0] as usize].as_ref().unwrap().refs, 1);
        assert!(!p.tiles[h2.tiles[0] as usize].as_ref().unwrap().idle);
    }

    #[test]
    fn release_caches_and_abort_recycles_unshared_tiles() {
        let mut p = pool(parse("kvarn4").unwrap(), 0);
        let tokens: Vec<u32> = (0..128).map(|i| i).collect();
        let h = p.acquire(&tokens).unwrap();
        p.release(h);
        assert_eq!(p.idle_count(), 1);
        assert_eq!(p.allocated(), 1); // cached, reusable
        // Same prefix again: the cached tile is reused, not re-quantized.
        let h2 = p.acquire(&tokens).unwrap();
        assert_eq!(h2.tiles[0], 0);
        p.release(h2);

        let mut p2 = pool(parse("kvarn4").unwrap(), 0);
        let h3 = p2.acquire(&tokens).unwrap();
        p2.abort_release(h3);
        assert_eq!(p2.idle_count(), 0);
        assert_eq!(p2.free.len(), 1); // recycled immediately
        assert_eq!(p2.allocated(), 1);
    }

    #[test]
    fn abort_keeps_tiles_shared_with_other_handles() {
        let mut p = pool(parse("kvarn4").unwrap(), 0);
        let tokens: Vec<u32> = (0..128).map(|i| i).collect();
        let h1 = p.acquire(&tokens).unwrap();
        let h2 = p.acquire(&tokens).unwrap();
        p.abort_release(h1);
        // h2 still holds the tile: it survives.
        assert_eq!(p.tiles[h2.tiles[0] as usize].as_ref().unwrap().refs, 1);
        p.release(h2);
        assert_eq!(p.idle_count(), 1);
    }

    #[test]
    fn capacity_evicts_idle_lru_first() {
        let mut p = pool(parse("kvarn4").unwrap(), 2);
        let t1: Vec<u32> = (0..128).map(|i| i).collect();
        let t2: Vec<u32> = (0..128).map(|i| 500 + i).collect();
        let h1 = p.acquire(&t1).unwrap();
        let h2 = p.acquire(&t2).unwrap();
        p.release(h1);
        p.release(h2);
        // Both idle; a third acquisition must evict one instead of growing past the cap.
        let t3: Vec<u32> = (0..128).map(|i| 900 + i).collect();
        let h3 = p.acquire(&t3).unwrap();
        assert!(p.allocated() <= 2);
        assert_eq!(h3.tiles.len(), 1);
        p.release(h3);
    }

    #[test]
    fn capacity_eviction_reuses_the_victim_without_duplicating_free_slots() {
        let mut p = pool(parse("kvarn4").unwrap(), 2);
        let t1: Vec<u32> = (0..128).map(|i| i).collect();
        let t2: Vec<u32> = (0..128).map(|i| 500 + i).collect();
        let t3: Vec<u32> = (0..128).map(|i| 900 + i).collect();
        let t4: Vec<u32> = (0..128).map(|i| 1300 + i).collect();
        let h1 = p.acquire(&t1).unwrap();
        p.release(h1);
        let h2 = p.acquire(&t2).unwrap();
        p.release(h2);
        let h3 = p.acquire(&t3).unwrap();
        let h4 = p.acquire(&t4).unwrap();
        assert_ne!(h3.tiles[0], h4.tiles[0], "evicted slot must not stay on the free list");
        assert_eq!(p.allocated(), 2);
        assert_eq!(p.tile_meta(h3.tiles[0]).unwrap().refs, 1);
        assert_eq!(p.tile_meta(h4.tiles[0]).unwrap().refs, 1);
        p.release(h3);
        p.release(h4);
    }

    #[test]
    fn failed_acquire_rolls_back_partial_refs_and_tiles() {
        let mut p = pool(parse("kvarn4").unwrap(), 1);
        let tokens: Vec<u32> = (0..256).map(|i| 41 + i).collect();
        // Second group boundary cannot allocate: the whole partial handle must roll back.
        assert!(p.acquire(&tokens).is_err());
        assert_eq!(p.allocated(), 1);
        assert_eq!(p.idle_count(), 0);
        let meta = p.tile_meta(0).unwrap();
        assert_eq!(meta.refs, 0);
        assert_eq!(p.tiles[0].as_ref().unwrap().refs, 0);
        assert_eq!(p.nodes[0].refs, 0);
        assert!(p.nodes.iter().all(|n| n.refs == 0), "node refs leaked after failed acquire");
        assert_eq!(p.free, vec![0]);
        // The recycled slot is fully usable for a fresh prefix.
        let h = p.acquire(&tokens[..128]).unwrap();
        assert_eq!(h.tiles, vec![0]);
        p.release(h);
    }

    #[test]
    fn seal_and_rollback_restore_previous_records() {
        let mut p = pool(parse("kvarn4").unwrap(), 0);
        let tokens: Vec<u32> = (0..128).map(|i| i as u32).collect();
        let h = p.acquire(&tokens).unwrap();
        let tile = h.tiles[0];
        let mut state = 42u64;
        let mut next = || {
            state = state.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
            ((state >> 11) as f32 / (1u64 << 53) as f32) * 2.0 - 1.0
        };
        let k: Vec<f32> = (0..128 * 128).map(|_| next()).collect();
        let v: Vec<f32> = (0..128 * 128).map(|_| next()).collect();
        p.seal(tile, &k, &v).unwrap();
        let sealed_k = p.tiles[tile as usize].as_ref().unwrap().k.clone();
        assert!(!sealed_k.is_empty());

        let mark = p.checkpoint();
        // MTP draft seals different content onto the same tile, then is rejected.
        let k2: Vec<f32> = (0..128 * 128).map(|_| next()).collect();
        let v2: Vec<f32> = (0..128 * 128).map(|_| next()).collect();
        p.seal(tile, &k2, &v2).unwrap();
        let draft_k = p.tiles[tile as usize].as_ref().unwrap().k.clone();
        assert_ne!(draft_k, sealed_k, "the draft seal must differ from the committed one");
        p.rollback(mark);
        assert_eq!(p.tiles[tile as usize].as_ref().unwrap().k, sealed_k, "rollback must restore the committed records");
        // The restored tile dequantizes back to the first seal's content.
        let back = p.dequant_side(tile, false).unwrap();
        let mut err = 0.0f32;
        for i in 0..k.len() { err = err.max((back[i] - k[i]).abs()); }
        assert!(err < 0.5, "rollback did not restore the sealed tile (err {err})");
    }

    #[test]
    fn workspace_is_subtracted_before_capacity() {
        let ws = decode_workspace(64, 8, 128, 128);
        assert!(ws.bytes > 0);
        let tile_bytes = 17920;
        let free = 8 << 30; // 8 GiB reported
        let cap = kv_tile_capacity(free, &ws, tile_bytes, PROFILER_RESERVE_DEFAULT);
        let naive = (free - ws.bytes) / tile_bytes;
        let clamped_free = clamp_profiler_free(free, PROFILER_RESERVE_DEFAULT);
        assert_eq!(cap, (clamped_free - ws.bytes) / tile_bytes);
        assert!(cap < naive, "the profiler clamp must reduce the promised tile count");
        // A tiny free figure saturates to zero instead of wrapping.
        assert_eq!(kv_tile_capacity(1024, &ws, tile_bytes, PROFILER_RESERVE_DEFAULT), 0);
        // Graph/capture overhead is subtracted too, before the division.
        let graph = 4 << 20;
        assert_eq!(kv_tile_capacity_with_overhead(free, &ws, tile_bytes, PROFILER_RESERVE_DEFAULT, graph),
                   (clamped_free - ws.bytes - graph) / tile_bytes);
    }

    #[test]
    fn tile_tags_travel_with_each_tile_and_dequantize_consistently() {
        let mut p = pool(parse("kvarn_k5v4_g64").unwrap(), 0);
        let tokens: Vec<u32> = (0..64).map(|i| i + 7).collect();
        let h = p.acquire(&tokens).unwrap();
        let tile = h.tiles[0];
        let spec = p.spec();
        let meta = p.tile_meta(tile).unwrap();
        assert_eq!((meta.spec_id, meta.k_bits, meta.v_bits, meta.group),
                   (spec.id, 5, 4, 64));
        assert!(!meta.sealed);
        assert_eq!(meta.scale_layout, SCALE_LAYOUT);
        let k: Vec<f32> = (0..64 * 128).map(|i| ((i % 31) as f32 - 15.0) / 15.0).collect();
        let v: Vec<f32> = (0..64 * 128).map(|i| ((i % 17) as f32 - 8.0) / 8.0).collect();
        // Prepare out of order (host work overlap), then commit.
        let job = p.seal_job(&k, &v).unwrap();
        assert_eq!(job.spec_id, spec.id);
        p.seal_precomputed(tile, job).unwrap();
        let meta = p.tile_meta(tile).unwrap();
        assert!(meta.sealed);
        assert_eq!(p.tiles_meta().len(), 1);
        assert_eq!(p.tiles_meta()[0], meta);
        assert_eq!(p.dequant_side(tile, false).unwrap().len(), k.len());
        assert_eq!(p.dequant_side(tile, true).unwrap().len(), v.len());
    }

    #[test]
    fn cancelled_acquire_and_finish_recycle_unshared_tiles() {
        let mut p = pool(parse("kvarn4").unwrap(), 0);
        let tokens: Vec<u32> = (0..256).map(|i| i + 1).collect();
        // Cancelled before starting: no nodes/tiles created, no leaked refs.
        let t = CancellationToken::new();
        t.cancel("client disconnect");
        assert!(p.acquire_cancellable(&tokens, &t).unwrap().is_none());
        assert_eq!(p.allocated(), 0);
        assert_eq!(p.used_bytes(), 0);

        // Shared prefix stays alive when one handle is aborted via finish(), unshared leaf is recycled.
        let keep = p.acquire(&tokens[..128]).unwrap();
        let drop = p.acquire(&tokens).unwrap();
        assert_eq!(drop.tiles.len(), 2);
        let t2 = CancellationToken::new();
        t2.cancel("client disconnect");
        p.finish(drop, &t2);
        let meta = p.tile_meta(keep.tiles[0]).unwrap();
        assert_eq!(meta.refs, 1);
        assert!(meta.sealed == false);
        // Leaf tile of the aborted handle is on the free list, while the shared tile is not.
        assert!(p.free.len() >= 1);
        let t3 = CancellationToken::new();
        p.finish(keep, &t3);
        assert_eq!(p.idle_count(), 1);
    }

    #[test]
    fn rollback_ignores_recycled_slots_and_commit_bounds_journal() {
        let mut p = pool(parse("kvarn4").unwrap(), 1);
        let t1: Vec<u32> = (0..128).map(|i| i).collect();
        let h = p.acquire(&t1).unwrap();
        let tile = h.tiles[0];
        let k: Vec<f32> = vec![0.25; 128 * 128];
        let v: Vec<f32> = vec![0.5; 128 * 128];
        p.seal(tile, &k, &v).unwrap();
        let mark = p.checkpoint();
        p.commit(mark);
        assert!(p.journal.is_empty());
        // Seal again, abort the handle -> slot is recycled with a new generation; rollback from old mark is a no-op.
        p.seal(tile, &k, &v).unwrap();
        let old_mark = p.checkpoint();
        p.seal(tile, &k, &v).unwrap();
        p.abort_release(h);
        assert_eq!(p.free.len(), 1);
        // Recycle the slot and roll back a mark taken against the previous generation: the stale journal
        // entry must not write old bytes into the recycled slot.
        let t2: Vec<u32> = (0..128).map(|i| 500 + i).collect();
        let h2 = p.acquire(&t2).unwrap();
        assert_eq!(h2.tiles[0], tile);
        p.rollback(old_mark);
        assert!(p.tiles[tile as usize].as_ref().unwrap().k.is_empty());
        let job = p.seal_job(&k, &v).unwrap();
        p.seal_precomputed(tile, job).unwrap();
        p.release(h2);
    }
}
