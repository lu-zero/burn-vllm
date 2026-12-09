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

## Verification

- Unit tests: permutation bijection, known `mul1` codewords, constant-trellis
  reconstruction.
- Integration test (`tests/exl3_checkpoint.rs`, gated on `EXL3_CHECKPOINT`):
  decodes the smallest EXL3 tensor in the real Qwen3.8-27B checkpoint and
  checks finite output. Example:
  `model.language_model.layers.39.self_attn.k_proj`, `k=5120`, `n=1024`,
  4 bits, range approximately `[-0.29, 0.30]`.
