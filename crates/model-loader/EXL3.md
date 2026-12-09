# EXL3 trellis weights in `model-loader`

This is an independent Rust implementation of exllamav3's EXL3 weight format,
cross-checked against the Apache-2.0 CPU reference in
`vllm.cpp/src/vt/cpu/cpu_exl3_dequant.cpp`. The format itself comes from
exllamav3 (MIT).

## Stored tensors

One quantized linear is four safetensors entries:

| Tensor | Dtype | Shape | Meaning |
| --- | --- | --- | --- |
| `<prefix>.trellis` | I16 | `[k/16, n/16, 16*bits]` | packed 16x16 tiles |
| `<prefix>.suh` | F16 | `[k]` | input-side per-channel scale |
| `<prefix>.svh` | F16 | `[n]` | output-side per-channel scale |
| `<prefix>.mul1` | I32 | `[]` | codebook marker (`mul1`) |

`k` and `n` are the input and output features. `bits` is
`trellis.shape[2] / 16`; it is per module (3, 4, 5 and 6 all occur in the
Qwen3.8-27B checkpoint). If `.mul1` is absent and `.mcg` is present the
codebook is MCG; if neither is present it is the default 3INST.

No codebook tensor is stored. The `mul1` multiplier is a format constant.

## API

```rust
use model_loader::{Exl3Tensor, ShardedSafeTensors};

let checkpoint = ShardedSafeTensors::open("Qwen3.8-27B-EXL3-3.5bpw".as_ref())?;
let shard = checkpoint.shards().iter()
    .find(|s| s.tensor("model.layers.0.mlp.down_proj.trellis").is_some())
    .unwrap();
let tensor = Exl3Tensor::from_shard(shard, "model.layers.0.mlp.down_proj")?;
let mut weights = vec![0.0f32; tensor.k * tensor.n];
tensor.dequantize(&mut weights)?;
```

`weights` is row-major `[k, n]`, matching a PyTorch `nn.Linear` weight after
transposing `[n, k]`.

## Decode chain

1. **Window read.** Each 16x16 tile is a tail-biting rate-1 stream. Weight `t`'s
   16-bit codeword is a funnel shift over two unaligned little-endian u32
   words from the trellis.
2. **Codebook.** `mul1` multiplies the codeword, sums its four bytes, reinterprets
   `0x6400 + sum` as an fp16 integer, then applies an fp16 affine map and rounds
   once to fp16.
3. **Tensor-core permutation.** Codeword index `t` is scattered to
   `(row, col)` inside the tile.
4. **Hadamard-128.** Row blocks are transformed, scaled by `1/sqrt(128)` and
   rounded to fp16; then multiplied by `suh`. Column blocks do the same and are
   multiplied by `svh`.

## NEON fast path (aarch64)

`src/exl3_neon.rs` holds the aarch64 vector versions; every other target keeps
the scalar path. Dispatch is at runtime (`is_aarch64_feature_detected!("fp16")`)
because the fp16 conversion instructions are ARMv8.2, not baseline; the f32
butterflies are baseline NEON.

Vectorized stages:

- **mul1 codebook** - four codewords per iteration. The wrapping multiply,
  four-byte sum, fp16 reinterpretation, fp16 affine map and single fp16
  rounding all run as NEON integer/fp16 ops. The affine stays a separate
  multiply and add, never a fused multiply-add: the scalar chain rounds the
  product before adding.
- **Tensor-core permutation** - NEON has no scatter store, so the permutation
  is applied through the inverse index table: the tile is walked in row-major
  order, the codewords that belong at each position are gathered, decoded as
  one vector and stored contiguously. The window-read word indices are
  resolved once per `(bits, permutation)` rather than once per codeword.
- **Hadamard-128** - the row-block butterflies (`stride = n`, `lanes = n`)
  vectorize the whole row width; the column-block butterflies keep the 128
  values in L1 and exchange lanes inside vectors for the first two stages
  (`len` 1 and 2), where the butterfly distance is below the vector width.
- **`suh`/`svh` scales** - the fp16 scale is widened with `vcvt` and the
  multiply and rounding point are the scalar ones, four elements at a time.

All rounding points of the scalar chain are preserved exactly, and the parity
tests are bit-for-bit, not tolerance-based: every one of the 65536 mul1
codewords, random butterflies and scales, every bit width 1..=8 on synthetic
trellises, and the real checkpoint tensors below.

## Verification

- Unit tests: permutation bijection, known `mul1` codewords, constant-trellis
  reconstruction.
- NEON parity tests (`--lib`, aarch64): codebook over all codewords, row and
  column Hadamards, scale/round and `svh` stages against the scalar oracle,
  plus full-chain parity on real tensors when `EXL3_CHECKPOINT` is set:
  `model.language_model.layers.39.self_attn.k_proj` (4 bits),
  `model.language_model.layers.9.mlp.gate_proj` (3 bits),
  `model.language_model.layers.63.self_attn.o_proj` (5 bits) and a 128x128
  sub-block of `lm_head` (6 bits); the whole 6-bit `lm_head` is the ignored
  `neon_checkpoint_parity_bits6_full`.
- Integration test (`tests/exl3_checkpoint.rs`, gated on `EXL3_CHECKPOINT`):
  decodes the smallest EXL3 tensor in the real Qwen3.8-27B checkpoint and
  checks finite output, plus one real tensor per bit width (3, 4, 5, 6).
  Example: `model.language_model.layers.39.self_attn.k_proj`, `k=5120`,
  `n=1024`, 4 bits, range approximately `[-0.29, 0.30]`.
- Benchmark (gated on `EXL3_CHECKPOINT`, aarch64):
  `EXL3_CHECKPOINT=... cargo test -p model-loader --release --lib bench_exl3_neon -- --ignored --nocapture`
  prints scalar vs NEON ms, ns/element and speedup per stage and per tensor.
