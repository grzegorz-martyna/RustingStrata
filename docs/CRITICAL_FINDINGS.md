# Critical findings outside the EXL3 Qwen4 implementation scope

Status (updated 2026-12-31, after the fork wrap-up):

| Finding | Severity | Status |
|---|---|---|
| 1. `serve::gone()` `O_NONBLOCK` race | Critical | **Fixed** in `src/serve.rs`: non-blocking `recv(MSG_PEEK \| MSG_DONTWAIT)` probe on Unix (never changes the socket mode), old probe kept only for non-Unix; `libc` added as a Unix dependency; 5 `gone_tests`. |
| 2. safetensors `weight_map` shard path traversal | High | **Fixed** in `src/exl3/safetensors.rs`: `validate_shard_name` + `confine_to_checkpoint` for index shards, index file, sidecars and scanned shards; 11 new tests. Residual: TOCTOU (confinement canonicalizes before opening). |
| 3. Pre-auth buffering/thread exhaustion | High | **Fixed** in `src/serve.rs` + `src/main.rs`: the request head is read first and the key is checked before any body byte is buffered (401, `Connection: close`, drain); keyed heads get a 30 s `PREAUTH_TIME` and `STRATA_PREAUTH_MAX` (default 256) bounds pre-auth connections with a 503. Bodyless unauthenticated heads keep flowing to the arms (the page, `/health`, preflights stay key-less). 11 tests. |

The original review text below is kept for reference (line numbers are from the review checkout).

Reviewed 2026-12-31 at commit `adb4d3e5` plus the working tree (which was moving while this
review ran: `src/exl3/qwen4.rs`, `src/exl3/backend.rs`, `src/cuda/exl3.rs`, `src/cuda/exl3_kernels.cu`,
`src/main.rs`, `docs/USAGE.md`, `docs/exl3-qwen4-impl.md` and the untracked `src/exl3/generate.rs` were being
edited). Line numbers are from the checkout at review time; re-check `src/main.rs` before applying.

Out of scope and not reviewed as findings: EXL3 Qwen4 dense/CUDA weight math, hot-module placement,
generate/chat CLI dispatch, and doc edits (the reconciliation list below is for the lead, not a change request).

Areas checked without a critical finding: `src/cancel.rs` signal/token wiring; `src/serve.rs` HTTP request
parsing, body/chunk bounds, header/Host/key checks and CORS; `src/kvarn/pool.rs` ref-counting, eviction,
abort/release cleanup and node pruning; `src/exl3/safetensors.rs` header/dtype/offset/shape bounds and the
`i16_slice_opt` unsafe block; `src/tokenizer.rs` GGUF/HF loading; `src/sandbox.rs`/`src/chats.rs`/`src/hf.rs`
path confinement; `src/web/index.html` escaping and the sandboxed iframe preview. The unauthenticated
body-buffering issue below is the only DoS-adjacent item reported; the documented `--max-waiting` default of
"no limit" (`docs/HOSTING.md:93`, `:411`) is treated as a known operational control rather than a finding.

## Finding 1

**Severity:** Critical

**Status:** Fixed (see the table above).

**Title:** `serve::gone()` flips `O_NONBLOCK` on a socket shared by the watcher and the handler; a concurrent
call can block in `peek()` on the model thread and wedge the whole server, and concurrent writes can fail with
`WouldBlock`.

**Evidence:**

`src/serve.rs:233-238`:

```rust
pub fn gone(c: &std::net::TcpStream) -> bool {
    if c.set_nonblocking(true).is_err() { return false; }
    let r = c.peek(&mut [0]);
    let _ = c.set_nonblocking(false);
    match r { Ok(n) => n == 0, Err(e) => e.kind() != std::io::ErrorKind::WouldBlock }
}
```

Every chat request starts a watcher on a `try_clone()` of the connection that calls `gone` every 200 ms while
the handler keeps using the original stream (`src/main.rs:7426-7438`):

```rust
if let Ok(conn) = w.try_clone() {
    std::thread::spawn(move || {
        while !watch_token.cancelled() {
            std::thread::sleep(Duration::from_millis(200));
            ...
            } else if serve::gone(&conn) {
```

The same socket has additional concurrent callers:

- `Client::submit` polls `serve::gone` on `self.conn` every 250 ms while a `--parallel` request waits for a
  slot (`src/main.rs:6333`), while the watcher thread is also polling the same socket.
- In single-slot mode (`--parallel 1`, the default) `handle` runs on the model thread and itself calls
  `serve::gone(&w)` at `src/main.rs:7629`, `:7667`, `:7683` and `:7733`, concurrently with the watcher.

`set_nonblocking` uses `FIONBIO` on the open file description, which is shared by `try_clone()`. Race order:

1. watcher: `set_nonblocking(true)`; handler: `set_nonblocking(true)`;
2. watcher: `peek()` returns `WouldBlock`; handler: `peek()` is about to run;
3. watcher: `set_nonblocking(false)`;
4. handler: `peek()` now runs on a blocking socket; with no readable data and an open peer it blocks until the
   peer sends or closes.

**Impact:** In the single-slot server the handler is the model thread; once it is blocked in `peek()`, every
request in the model queue is stuck behind it, and `/health` and `/api/stats` still answer while the server
does not generate. A client that simply waits for its reply keeps the server wedged indefinitely. In
`--parallel`, the blocked request thread and its slot can hang the same way. Separately, while the watcher
holds nonblocking mode, a handler write on the shared fd can return `WouldBlock`; many response paths use
`let _ = write!(...)`, so a reply can be silently truncated, and an SSE/JSON write using `?` aborts the
generation. A watcher blocked in `peek` also holds its duplicated fd, keeping the TCP connection open after
`handle` returns.

**Why out of scope:** This is the existing server disconnect/cancellation plumbing (`src/serve.rs`,
`src/main.rs`), not the EXL3 Qwen4 weight/CUDA or generate/chat work.

**Suggested fix:** Do not change the socket's blocking mode from another thread. Detect peer close with
`recv(MSG_PEEK | MSG_DONTWAIT)`/`poll(POLLRDHUP)` on Unix (and the equivalent non-mode-changing probe on
Windows), or make the connection nonblocking for its whole life and funnel every read/write through a wrapper
that retries `WouldBlock` under the existing read/write deadlines.

## Finding 2

**Severity:** High

**Status:** Fixed (see the table above).

**Title:** safetensors `model.safetensors.index.json` shard names are joined without confinement, so a
malicious checkpoint can make the EXL3 loader open files outside the checkpoint directory.

**Evidence:** `src/exl3/safetensors.rs:275-278`:

```rust
for file in weight_map.values() {
    let name = file.as_str().ok_or_else(|| anyhow::anyhow!("weight_map value is not a string"))?;
    files.insert(path.join(name));
}
```

There is no check that `name` is a plain relative path: an absolute name replaces `path` in `Path::join`, and
`../` components are accepted. `TensorStore::from_files` then `SafeTensors::open`s and mmaps each path.

**Impact:** A checkpoint with a crafted index (for example a downloaded Hugging Face repo) can make the
loader read/map any file on the host that happens to parse as safetensors, escaping the model directory and
the checkpoint's trust boundary. There is no write and no direct exfiltration of non-safetensors files, but a
checkpoint can pull in foreign tensors or probe/map arbitrary host paths; a huge or special target file can
also make loading fail or stall. This is untrusted-input path traversal in model loading.

**Why out of scope:** The EXL3 safetensors reader is not part of the current Qwen4 dense/CUDA implementation
pass; the current `--model`/HF-download flow accepts third-party checkpoint directories.

**Suggested fix:** Validate every `weight_map` value as a relative path with no root, prefix or `..`
components (the same rule as `serve::plain_file_name`/`sandbox::path_ok` where file names are joined), and
canonicalize the checkpoint directory plus shard path to ensure the result is inside it before opening.

## Finding 3

**Severity:** High

**Status:** Fixed (see the table above).

**Title:** Unauthenticated connections are fully buffered and each gets its own thread before any key check;
with the default unlimited `--max-waiting`, strangers can hold unbounded memory/threads and even with a limit
can occupy every slot for up to 120 s.

**Evidence:**

- Each accepted connection spawns a thread before authentication (`src/main.rs:4089`), and that thread reads
  the whole request (headers + body up to the route's limit, default 8 MiB) before any route or key handling:
  `src/main.rs:4100` (`read_request_limited(..., max_body, ...)`), `src/serve.rs:71-148`, `REQUEST_TIME = 120 s`
  (`src/serve.rs:179`).
- The key check is only in `handle`, after the body is read: `src/main.rs:7198`
  (`let Some(who) = keys.who(&auth) else { ... 401 ... }`).
- `--max-waiting` defaults to `usize::MAX`: `src/main.rs:4011` (`host.max_waiting.map_or(usize::MAX, ...)`),
  documented as "no limit" in `docs/HOSTING.md:93`/`:411`.

**Impact:** With a key configured but `--max-waiting` left at the default (the HOSTING quick start and systemd
example both omit it), any network client that can reach the port can keep thousands of threads and up to
8 MiB per connection alive for up to 120 s with `Content-Length` or chunked slow sends. Even when
`--max-waiting N` is set as the docs recommend, an unauthenticated client can occupy all N places with slow
requests and deny service to legitimate keyed users for the request-time limit; the key never protects the
queue because it is checked after buffering. This is reachable behind the documented reverse proxy, where
every peer is loopback.

**Why out of scope:** HTTP server accept/read/auth ordering, not the EXL3 Qwen4 implementation.

**Suggested fix:** Enforce authentication on the request line/headers before reading the body for routes that
need a key (and refuse unauthenticated bodies early), and give `--max-waiting` a finite default (or apply a
separate pre-auth connection cap) so one unauthenticated client cannot occupy the whole queue.

---

# Doc claims to reconcile

Each item was checked against the current checkout.

1. **`docs/QUANTIZATION.md:18` names a `TilePool::with_budget` API that does not exist.**
   `src/kvarn/pool.rs` has only `TilePool::new(spec, head_dim, max_tiles)` (`:140`); the budget/capacity
   arithmetic is the free functions `kv_tile_capacity`, `kv_tile_capacity_with_overhead` and
   `accounting_report` (`src/kvarn/pool.rs:566-598`). Fix the table row.

2. **`docs/SERVER.md:32` says the fallback monitor exits after waiting on active connections.**
   `src/main.rs:4037-4051` only calls `std::process::exit(0)` when `open_conns` is 0 twice; when `n > 0` it
   logs and sleeps 5 s in a loop forever. A stuck/uncooperative request is never force-exited by this monitor.
   Either make the monitor exit after a bounded wait or correct the doc.

3. **The abort `finish` value is documented as `"abort"` but Own handlers record `"cancelled"`.**
   `README.md:92`, `docs/USAGE.md:553` and `docs/SERVER.md:22` say the usage `finish` is `"abort"`. The main
   engine does set `"abort"` (`src/main.rs:7736`), but `Runner::Own` handlers (all non-main-engine models,
   including EXL3 Qwen4) return `Done.finish = "cancelled"` on cancellation (`src/exl3/chat.rs:102`, `:212`,
   `:218`; same in the other Own handlers) and `handle` records it verbatim (`src/main.rs:7490`).
   `IMPLEMENTATION_STATUS.md:85` itself says `finish=cancelled`, and `docs/HOSTING.md:364` lists neither
   `abort` nor `cancelled`. Pick one value (or document both) and align these docs.

4. **`docs/HOSTING.md:172-173` says nothing, not even a stream's headers, is sent until the prompt is
   prefilled.** Code writes the SSE head before prefill (`src/main.rs:7631`) and `serve::alive`/`alive_progress`
   send keep-alives and `prompt_progress` chunks while it runs (`src/serve.rs:264-311`, `:422-433`); this is
   also what `docs/USAGE.md:643` describes. Fix HOSTING.

5. **`docs/QUANTIZATION.md:58`, `IMPLEMENTATION_STATUS.md:95-96` and `ROADMAP.md:46` say EXL3
   `generate`/`chat` dispatch is not wired.** The current working tree wires it (`src/main.rs:3115-3118`,
   `:3726-3729`; `src/exl3/generate.rs`, untracked at review time). This is in-flight work: re-verify after the
   EXL3/generate pass lands, then update those lines.

6. **`docs/HOSTING.md:311` says the Docker port is published on the loopback address only.** The `docker run`
   example uses `-p 127.0.0.1:8080:8080`, but `docker-compose.yml:13-14` publishes `"8080:8080"` (all
   interfaces). Either bind compose to `127.0.0.1:8080:8080` or correct the doc; as written the Compose path
   exposes the unauthenticated-by-default server port more widely than the doc claims.

7. **`docs/HOSTING.md:50` omits `GET /slots` from the customer-key route list.** The code allows it
   (`src/main.rs:7201`), and `docs/USAGE.md:573` says customer keys see only their own slots. Add `/slots`
   (read-only, owner-filtered) to the table.

8. **`README.md:74` says the server's live KV cache still uses the `--kv` options.** That is true for the GGUF
   engine, but the EXL3 Qwen4 `serve` path uses KVarN (`src/exl3/qwen4.rs:985`, `:1697`;
   `docs/QUANTIZATION.md:12`), whose spec is selected by `STRATA_EXL3_KVARN`, not `--kv`. Qualify the sentence
   (GGUF server cache) so it does not contradict QUANTIZATION.md.
