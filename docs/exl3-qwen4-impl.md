# EXL3 Qwen4 runtime implementation notes

Authoritative references: ExLlamaV3 `architecture/qwen4_exp.py` + `modules/{hyperconnections,ple,qsa_indexer,gated_delta_net,gated_delta_net_fn/gated_delta_rule,attn,block_sparse_mlp}.py`; local checkpoint `/home/grzes/lama/models/Qwen4-35B-A3B-exl3-3.17bpw`.

## Checkpoint layout (text-only)
- Filter keys to `model.language_model.*` + `lm_head.*`; ignore `mtp.*` and `model.visual.*`.
- `model.language_model.embed_tokens.{trellis,signs}` ring-codec table (`Exl3Model::token_embedding_lookup`).
- `model.language_model.layers.{i}.{attn,mlp}_hyper_connection.{hc_norm,input_mix_weight_down,input_mix_weight_up,block_inject_weight}.weight` (dense F16).
- Global `model.language_model.hyper_connection_mixer.{hc_norm,input_mix_weight_down,input_mix_weight_up}.weight` (no inject).
- GDN layer: `linear_attn.{in_proj_qkv,in_proj_z,out_proj}` EXL3; `{in_proj_a,in_proj_b}.weight`, `conv1d.weight`, `A_log`, `dt_bias`, `norm.weight` dense F16/BF16.
- Full-attn layer: `self_attn.{q_proj,k_proj,v_proj,o_proj}` EXL3; `{q_norm,k_norm}.weight` dense; `self_attn.indexer.{index_qk_proj}` EXL3 + `{q_layernorm,k_layernorm}.weight`.
- MoE: `mlp.gate.weight` [256,2048], `mlp.shared_expert_gate.weight` [1,2048], `mlp.experts.{e}.{gate,up,down}_proj` EXL3 (separate tensors, uniform locally), `mlp.shared_expert.{gate,up,down}_proj` EXL3.
- PLE layer at 0-based index `i` where `i+1 in ple_layer_ids`: `layers.{i}.ple.{key_proj,value_proj,conv1d}.weight`, `{norm_key,norm_query,norm_conv}.weight` (grouped RMS, `1+w`), ngram sidecar `ngram_embedding.safetensors`.
- `lm_head` EXL3.

## Norm/rope conventions
- RMSNorm with `constant_bias=1.0`: multiply by `(weight + 1)`. Applies to: HC/PLE grouped norms, attention `q_norm`/`k_norm`, indexer `q_layernorm`/`k_layernorm`. GDN `linear_attn.norm.weight` is GatedRMSNorm `constant_bias=0` (raw weight, sigmoid gate).
- Partial NeoX RoPE: `rope_dim = int(head_dim * partial_rotary_factor)`, pairs `(i, i+rope_dim/2)` with `inv_freq[i] = theta^(-2i/rope_dim)`.

## Math
- GatedResidual: `normed = x * rsqrt(mean(x^2,D)+eps) * (1+norm_w)`; `t = silu(down(normed)/H)`; `w = sigmoid(up(t))`; `mixed = mean_h(w[h]*normed[h])`; site `post = 2*sigmoid(inject(normed)/H)`; `x[h] += post[h]*y`. Final mixer returns `mixed` only (cast f16 before `lm_head`).
- GDN: conv depthwise kernel 4 causal + SiLU; `q,k` L2 norm eps 1e-6; grouped pairing `kh = vh / (nv/nk)`; `g = -softplus(a+dt_bias,20)*exp(A_log)`; `beta=sigmoid(b)`; per v-head fp32 state `S[kd,vd]`: `kv_mem = S^T k`, `v_t = v - kv_mem*exp(g)`, `S = S*exp(g) + beta*k⊗v_t`, `out = S^T q / sqrt(kd)`; GatedRMSNorm fp32 sigmoid gate; `out_proj`.
- QSA: indexer q normed+roped at pos; raw_k cached unnormed; pooled block = mean cr raw keys (f32->f16), k-norm, rope at block start; score = `sum_heads relu(q·k)/sqrt(idx_head_dim)`; top `block_topk=budget/cr` blocks by (score desc, idx asc), plus incomplete tail block; dense when visible blocks <= block_topk.
- Attention: q_proj per head interleaved `[q head_dim | gate head_dim]`; q/k norms `1+w`; partial rope; GQA scale `head_dim^-0.5`; gate `sigmoid` applied per head before `o_proj`.
- PLE: ngram lookup from eos-padded history (len ngram_size-1) + token; key/value projections; `key` grouped norm, `query` grouped norm on streams; `gate=dot(q_h,k_h)/sqrt(D)`; `ss=sign(g)*sqrt(max(|g|,1e-6))`; `gated=sigmoid(ss)*value`; norm_conv grouped norm; dilated causal conv (kernel ple_conv_kernel_size, dilation ngram_size, state `(kernel-1)*dilation`) + SiLU; `streams += gated + conv`.
- MoE: fp32 router softmax over all experts, top-k, renormalize selected (`+1e-20`), `*routed_scaling_factor`; expert SwiGLU; shared expert `sigmoid(shared_gate·x)`.

## KVarN
- One `TilePool` per full-attn layer, `head_dim = n_kv * head_dim`, `set_rotate(false)`; default spec `kvarn4v2` g128 (`STRATA_EXL3_KVARN` override).
- `acquire_cancellable(full_tokens)` on each completed group; seal only newly created tile(s) with slice-major K `[s][f][t]` and V `[s][t][f]`; release old handle with `finish(old, cancel)`; reset/abort uses `abort_release`.
- Dequant tile to token-major `[t][kv*head_dim]` via `dequant_side(false/true)`: slice s -> `kv = s/slices_per_head`, `seg = s%slices_per_head`, dim `kv*head_dim+seg*record_dim+f`.
