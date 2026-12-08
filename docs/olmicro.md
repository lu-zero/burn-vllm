# Olmicro

Support for Ai2's [Olmicro](https://github.com/allenai/olmicro) family (Apache 2.0): five
fully open hybrid base models from 275M to 2.7B parameters. This document records the
architecture as read from the released HF modeling code and the upstream repository, the
load path chosen here, and what has and has not been verified.

References:

- `allenai/olmicro` on GitHub: `src/olmicro/model.py` (config), `plugins/transformers_plugin`
  (`modular_olmicro.py` → `modeling_olmicro.py`, the weight converter).
- `allenai/olmicro-275m-base` on Hugging Face: `config.json`, `modeling_olmicro.py`,
  `model.safetensors`, `tokenizer.json`.

## Architecture

Olmicro is a decoder-only hybrid: **Gated DeltaNet (GDN) linear attention** in most layers
and **causal softmax attention without positional encoding (NoPE)** every fifth layer
(layers 4, 9, 14, …; `layer_types[i] == "full_attention"`). There is no RoPE anywhere.

Every block is **peri-norm** (RMSNorm before *and* after each sub-layer), and the MLP is
SwiGLU. Embeddings are scaled by `sqrt(d_model)` and RMS-normalized before layer 0.

```text
x = RMSNorm(embed_tokens[token] * sqrt(d_model))
for layer in layers:
    x = x + RMSNorm(mixer(RMSNorm(x)))          # GDN or NoPE attention
    x = x + RMSNorm(mlp(RMSNorm(x)))            # SwiGLU: down(silu(gate(x)) * up(x))
logits = lm_head(RMSNorm(x))
```

`RMSNorm` is the usual `x * rsqrt(mean(x^2) + eps) * w`, computed in f32. Norm epsilons:
1e-6 for every block norm and the final norm, 1e-6 for the embedding norm, and **1e-5** for
the GDN output norm (the `flash-linear-attention` default that the reference passes
explicitly).

### Sizes

Every size uses the same block design; only width, depth and head count change
(`src/olmicro/model.py` in the upstream repo):

| Size | d_model | layers | heads | params |
|---|---|---|---|---|
| 275M | 640 | 10 | 8 | 275,493,760 |
| 450M | 768 | 15 | 8 | 454,166,976 |
| 810M | 1024 | 15 | 16 | 810,354,816 |
| 1.4B | 1280 | 20 | 16 | 1,422,110,720 |
| 2.7B | 1536 | 30 | 16 | 2,688,613,632 |

Shared constants: `head_dim = 128` for both attention and GDN, 8 KV heads (so the 16-head
sizes are GQA with group 2), GDN `expand_v = 2.0` (value head dim 256), SwiGLU hidden
`8 * d_model`, vocab 100352 (the tokenizer has 100278 entries; the embedding is padded).

### Full-attention layers

```text
q = W_q x, k = W_k x, v = W_v x           # [n_heads*128], [n_kv*128], [n_kv*128]
q = per_head_RMSNorm(q, q_norm); k = per_head_RMSNorm(k, k_norm)
attn = softmax(q k^T / sqrt(128)) v        # causal, GQA repeat, no RoPE
out = W_o (attn * sigmoid(W_gate x))       # elementwise gate before o_proj
```

### Gated DeltaNet layers

Separate `q/k/v/a/b/g` projections, a depthwise causal `Conv1d(kernel=4)` + SiLU on each of
q, k and v, and the delta rule:

```text
beta = 2 * sigmoid(W_b x)                          # allow_neg_eigval
g    = -exp(A_log) * softplus(W_a x + dt_bias)      # log decay per value head
q, k = l2norm(q, eps=1e-6), l2norm(k, eps=1e-6);  q *= 1/sqrt(128)
S_t  = S_{t-1} * exp(g_t)
delta = (v_t - S_{t-1}^T k_t) * beta_t
S_t  = S_t + k_t delta^T                            # S: [128, 256] per head
o_t  = RMSNormGated(S_t^T q_t, silu(W_g x_t))       # per-head norm, eps 1e-5
y    = W_o o
```

`A_log` and `dt_bias` are per value head. The recurrence is run token by token here, which
is mathematically identical to the chunked kernel the reference uses for prefill.

### Tensor names (HF safetensors)

| Pattern | Shape (HF order) |
|---|---|
| `model.embed_tokens.weight` | `[vocab, hidden]` |
| `model.embed_norm.weight`, `model.norm.weight` | `[hidden]` |
| `lm_head.weight` | `[vocab, hidden]` (untied in the released checkpoints) |
| `model.layers.N.input_layernorm.weight` | `[hidden]` |
| `model.layers.N.post_attention_layernorm.weight` | `[hidden]` |
| `model.layers.N.ffn_layernorm.weight` | `[hidden]` |
| `model.layers.N.post_feedforward_layernorm.weight` | `[hidden]` |
| `model.layers.N.mlp.{gate,up,down}_proj.weight` | `[inter, hidden]`, `[inter, hidden]`, `[hidden, inter]` |
| `model.layers.N.linear_attn.{q,k}_proj.weight` | `[key_dim, hidden]` |
| `model.layers.N.linear_attn.v_proj.weight` | `[value_dim, hidden]` |
| `model.layers.N.linear_attn.{a,b}_proj.weight` | `[n_v_heads, hidden]` |
| `model.layers.N.linear_attn.g_proj.weight` | `[value_dim, hidden]` |
| `model.layers.N.linear_attn.o_proj.weight` | `[hidden, value_dim]` |
| `model.layers.N.linear_attn.{q,k,v}_conv1d.weight` | `[channels, 1, 4]` |
| `model.layers.N.linear_attn.A_log`, `dt_bias` | `[n_v_heads]` |
| `model.layers.N.linear_attn.o_norm.weight` | `[value_head_dim]` |
| `model.layers.N.self_attn.{q,k,v,o}_proj.weight` | `[q_dim, hidden]`, `[kv_dim, hidden]`, `[kv_dim, hidden]`, `[hidden, q_dim]` |
| `model.layers.N.self_attn.q_norm.weight`, `k_norm.weight` | `[128]` |
| `model.layers.N.self_attn.attn_gate.weight` | `[q_dim, hidden]` |

## Load path

**Chosen: a safetensors reader, no GGUF conversion.** `crates/model-loader` gains
`Safetensors` (mmap + JSON header, F32/F16/BF16 decoded to f32) and `OlmicroConfig`, which
parses the HF `config.json` and validates the full tensor inventory. The tokenizer is read
from the checkpoint's own `tokenizer.json` (`Tokenizer::from_hf_json`).

Why not convert to GGUF first:

- No existing GGUF tooling knows the `olmicro` architecture (it is not in transformers or
  vLLM upstream), so a converter would have to be written from scratch.
- `model-loader` only *reads* GGUF; a conversion would also need a GGUF writer plus the
  tokenizer metadata mapping (the Olmicro tokenizer is GPT-NeoX-style byte-level BPE with a
  different pre-tokenizer regex).
- Safetensors is a trivial format (8-byte header length, JSON header, raw data), and
  `tokenizer.json` is already the canonical tokenizer for these checkpoints. This keeps the
  HF checkpoint the single source of truth.

`config.json`-driven parsing means the same code path covers all five sizes.

## Running

```sh
cargo build --release
./target/release/burn-vllm \
  --model ~/.cache/huggingface/hub/models--allenai--olmicro-275m-base/snapshots/<rev> \
  -p "The capital of France is" -n 20
```

`--model` accepts either the snapshot directory or a `*.safetensors` file (its directory must
contain `config.json` and `tokenizer.json`). This path runs on the CPU before any GPU device
is created, so `--backend` is ignored. Olmicro checkpoints are base language models with no
chat template, so the prompt is fed verbatim (no `--raw` needed). `--temp` defaults to greedy
(0) on this path. `OLMICRO_PROMPT_IDS` overrides tokenization with a comma-separated id list
and `OLMICRO_DEBUG=1` prints the top-8 logits per step, mirroring `INKLING2_*`.

## Verification

- **Torch oracle, exact.** The official remote code (`modeling_olmicro.py`, transformers
  remote-code path, f32, CPU) on `allenai/olmicro-275m-base` with the prompt
  `The capital of France is` gives top-5 next-token logits `279:9.07243, 12366:8.50905,
  264:8.15385, 198:8.05308, 271:8.03942`. This implementation produces the same ids with
  values within ~1e-4, and the same 20-token greedy continuation
  (`… the city of ___, which is located in the ___ region of France.\nA. Paris; Paris`).
  The comparison is encoded as the gated test
  `olmicro::tests::real_checkpoint_matches_torch_reference` (set `OLMICRO_MODEL_DIR` to the
  snapshot directory; skipped otherwise).
- Synthetic-checkpoint tests exercise tensor inventory, forward determinism and the
  recurrence without needing the weights.
- `cargo test --locked --workspace --all-targets` passes.

## What remains

- **Other sizes (450M–2.7B)** are supported by the config-driven loader but have not been
  downloaded or run; only the 275M checkpoint was verified.
- **Chunked / batched prefill.** Each token runs a full forward, so prompt processing is
  O(prompt) sequential steps. A chunked GDN kernel (like the GPU Qwen3.5 path) would be much
  faster for long prompts.
- **GDN state checkpointing.** The recurrent/conv state lives in memory only; there is no
  save/restore or prefix caching for the linear layers.
- **GPU path.** Olmicro runs on the CPU path only; `--backend` does not apply.
- **Exactness vs bf16 torch.** Weights are upcast to f32 and all math is f32. The oracle
  comparison above was run in f32 as well; bf16-weight numerics differ slightly.
- **Long context.** The models are trained up to 65536 tokens; the KV cache here grows
  unboundedly and `--ctx` is not applied to this path.
