# Server shutdown and cancellation

`rustingstrata serve` installs `SIGINT`/`SIGTERM` handlers (`src/cancel.rs`) feeding one shared `CancellationToken`. Chat requests create a child token linked to shutdown plus a client-disconnect watcher.

## Boundaries

| Event | New requests | Active work | Shared prefixes |
|---|---|---|---|
| `SIGINT` / `SIGTERM` | `503 Service Unavailable` (`Retry-After: 5`) | Prefill stops after the current chunk; decode stops after the current token; queued requests are cancelled | Shared KVarN tiles kept; unshared tiles recycled immediately |
| Client closes HTTP/SSE connection | - | That request's token fires; stops at next chunk/token boundary | Same cleanup |
| Request unwinds/returns early | - | Request guard cancels its token on drop | Same cleanup |

No silent truncation: a cancelled request logs and reports:

```text
abort: stopped at a token boundary (client disconnect)
abort: stopped at a chunk boundary (signal)
```

| Surface | Abort metadata |
|---|---|
| Server log | Disclosure line above; usage `finish` = `"abort"` (main GGUF engine) or `"cancelled"` (`Own` handlers such as EXL3 Qwen4) |
| Non-stream JSON | HTTP `503` for signal or `500` for client cancellation; `"type": "cancelled"`; `"abort": {"boundary": "token|chunk", "reason": "signal|client disconnect", "message": "..."}` at top level and under `error` |
| OpenAI SSE stream | Final `data: {"error": {"type": "cancelled", ...}, "abort": {...}}` |
| Anthropic SSE stream | Final `{"type": "error", "error": {"type": "cancelled", ...}, "abort": {...}}` |

A client that disconnected gets no response bytes (socket closed); the server still logs the abort and frees its state.

## Process exit

- Model loop saves the expert profile and exits cleanly once requests drain.
- Fallback monitor exits `0` after shutdown once two consecutive checks see no open connections. It cannot force-exit while a request connection stays open: with `--max-waiting` unlimited (the default) or a client that never closes, it keeps logging and retrying every 5 s; Docker's `stop_grace_period`/SIGKILL or systemd `TimeoutStopSec` bounds that case.
- Docker image uses exec-form `ENTRYPOINT ["rustingstrata"]` and `STOPSIGNAL SIGTERM`, so signals reach the binary directly (no shell wrapper).
- `docker-compose.yml` sets `stop_grace_period: 30s`. Raise it for very large `--chunk` values; the default Docker 10 s may hard-kill during cleanup.
- systemd: `KillSignal=SIGTERM` (default); set `TimeoutStopSec` above the longest cleanup/chunk.

## Docker Compose

```bash
docker build -t rustingstrata .
docker compose up -d
docker compose logs -f
docker compose stop        # SIGTERM -> token -> bounded stop -> exit
```

Compose file mounts `./models` (or `$STRATA_MODELS_DIR`) at `/models` and a named cache volume at `/cache`, with NVIDIA GPU reservation. See [HOSTING.md](HOSTING.md) for keys/TLS/reverse proxy.
