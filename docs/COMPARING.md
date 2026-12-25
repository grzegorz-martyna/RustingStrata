# Compare RustingStrata and llama.cpp

Use the same machine, GGUF revision, prompt tokenizer/template, backend flags and Engram/PLE file. Run one engine at a time; record driver, engine revisions, layer split and CPU-expert placement.

## Normalized speed bench

```bash
# RustingStrata: greedy/temp 0, fixed seed, 1 discarded warmup per depth, timed repeats, Markdown table.
rustingstrata bench --model "$M" --gpu --pp 512,4096 --tg 128 --reps 5 --seed 42
rustingstrata bench --model "$M" --gpu --pp 512,4096 --tg 128 --reps 5 --seed 42 --json
rs-bench -m "$M" -p 512,4096 -n 128 -r 5 --seed 42 --temp 0

# llama.cpp: same file/GPU; tune -ncmoe/-ub for the file and record the flags.
llama-bench -m "$M" -fa 1 -t 6 -r 5 -p 512,4096 -n 128
```

| Field | RustingStrata | llama.cpp |
|---|---|---|
| Prefill (pp) | mean (min-max) tok/s per `--pp` depth | `pp512`/`pp4096` |
| Decode (tg) | mean (min-max) tok/s per `--pp` depth | `tg128` |
| Warmup | discarded pass per depth (`--warmup 1`) | `-r` repeats (run at least one warmup) |
| Sampling | greedy, fixed seed reported | greedy `-n 128` (no sampling) |
| Memory | peak RAM (`VmHWM`) and approximate peak VRAM | `n_gpu_layers`, offload flags |

## Saved-reference KL (quality)

Standardized reference: versioned `STRKREF\0` v1 header with vocabulary, context length, chunk count, prompt token IDs, scored target IDs, then raw little-endian `f32` logits per scored position. KL uses stable `f64` log-sum-exp and forward `D_KL(P || Q)` (P = reference, Q = candidate).

```bash
# Reference run: scores perplexity and writes ref.kref.
rustingstrata perplexity --model "$M_REF" --file corpus.txt --ctx-len 512 --chunks 36 --gpu --mtp 0 --ref-out ref.kref

# Candidate run: re-runs saved prompt tokens greedily and compares.
rustingstrata kl --model "$M_NEW" --ref ref.kref --gpu --mtp 0
rustingstrata kl --model "$M_NEW" --ref ref.kref --gpu --mtp 0 --json
rs-bench -m "$M_NEW" --kl-div --ref-logits ref.kref --gpu --mtp 0
```

`kl` output: forward KL median (primary), mean, p99, max, reference/candidate PPL, top-1 agreement. `--json` schema is `strata.kl.v1`.

## Legacy llama.cpp KLD base

`perplexity --kld-base FILE` still writes llama-perplexity's `_logits_` format, comparable with `llama-perplexity --kl-divergence --kl-divergence-base` or `tools/kld_compare.py`.

```bash
rustingstrata perplexity --model "$M" --file corpus.txt --ctx-len 512 --chunks 36 --gpu --mtp 0 --kld-base rusting.bin
tools/kld_compare.py rusting.bin llama.bin
llama-perplexity -m "$M" -f corpus.txt -c 512 --chunks 36 --kl-divergence --kl-divergence-base rusting.bin
```

## Prompt/chat checks

Use greedy, f16 KV, no drafts/MTP, one slot for the baseline. Compare token counts first (BOS/newline/EOS differences), then first differing token; `tools/parity.py` checks token-by-token agreement on supported models.

```bash
rustingstrata generate --model "$M" --gpu --backend vulkan --device 0 \
  --ctx 8192 --kv f16 --threads 6 --chunk 512 --mtp 0 --fixed-experts \
  --temp 0 --repeat-penalty 1 --prompt 'The capital of France is' -n 128
```

For server latency, use the same request body/template/system/thinking/sampling on both engines; warm up; report median/range at each prompt depth; separate cold prompts from reused prefixes and in-engine timings from client wall time. See [BENCHMARKS.md](BENCHMARKS.md).
