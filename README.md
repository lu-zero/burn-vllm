# burn-vllm

A Rust/[CubeCL](https://github.com/tracel-ai/cubecl) port of the Qwen3.5 MoE path of
`vllm.cpp`, built on `burn-cubecl` 0.23.0-pre.2. No nvcc: kernels are written in CubeCL and
JIT-compiled at runtime (NVRTC on CUDA, WGSL/SPIR-V on wgpu), so the build is a plain
`cargo build` and the same kernels run on NVIDIA, AMD, Intel and Apple GPUs.

## Status

- Model: `qwen35moe` GGUF (Qwen3.5-35B-A3B): 30 Gated-DeltaNet layers + 10 gated
  full-attention layers, 256-expert top-8 MoE with a gated shared expert.
- Weight formats read directly from the GGUF: F32, Q8_0, MXFP4, Q5_K, Q6_K.
- Single sequence, chunked prefill, paged KV cache (16-token blocks, FP16-packed K/V)
  with RadixAttention prefix reuse. Continuous batching is designed in
  `docs/proposals/continuous-batching.md`.
- Experts larger than VRAM: each layer keeps an LRU pool of expert slots on the device and
  refills misses from the mmap'd GGUF. With enough VRAM every expert is resident and decode
  never syncs with the host for routing.
- Also reads Ai2 **Olmicro** HF safetensors checkpoints (hybrid Gated DeltaNet / NoPE
  attention, 275M–2.7B) on the CPU path; see [docs/olmicro.md](docs/olmicro.md).
- Also runs **NemoChonk** checkpoint directories (`params.json` + consolidated
  safetensors index, text-only f32 CPU reference) with `--model <dir>`. The
  checkpoint's Tekken tokenizer needs the `tekken-tokenizer` branch (PR #119);
  until it lands, prompts are token ids from `NEMO_PROMPT_IDS` or text encoded
  with a Hugging Face `tokenizer.json` passed via `--tokenizer`.

## Usage

```sh
cargo build --release
./target/release/burn-vllm --prompt "Why is the sky blue?" -n 200
./target/release/burn-vllm --backend wgpu --prompt "..."
./target/release/burn-vllm --selftest     # GPU kernels vs CPU references on real tensors
```

Options: `--model PATH`, `--temp/--top-k/--top-p/--seed` (`--temp 0` = greedy), `--ctx N`,
`--chunk N` (prefill chunk), `--vram-gb F` (budget used to size the expert cache),
`--expert-slots N` (per layer; 256 = all resident), `--mtp K`, `--no-think`, `--raw`.


### Mistral Multimodal Embed (Clipstral)

`mistral_contrastive` GGUFs (e.g. `Mistral-Multimodal-Embed-1B`) also run, as embedding
models: text through a causal 14-layer tower pooled at EOS, images through a 24-layer ViT
(2D RoPE, 2x2 patch merging, max pooling), and videos through the ViT plus a 4-layer
temporal encoder over 16 sampled frames. All outputs share one L2-normalized 1024-d space.

```sh
./target/release/burn-vllm --model Mistral-Multimodal-Embed-1B-Q3_K.gguf --backend wgpu \
  --tokenizer tokenizer.json \
  --embed-text "a gothic cathedral" --embed-image photo.jpg --embed-video clip.mp4
```

Each input prints one JSON line with its embedding. These GGUFs carry no tokenizer, so pass
the Hugging Face `tokenizer.json` from the model repo with `--tokenizer`. Images use the
`keep_ratio` transform at 448 px; videos sample 16 frames at 224 px and need `ffmpeg`.

### OpenAI-compatible server

```sh
./target/release/burn-vllm --serve 127.0.0.1:8000 --temp 0.7
curl localhost:8000/v1/chat/completions -H 'Content-Type: application/json' \
  -d '{"messages":[{"role":"user","content":"Hi"}],"max_tokens":64,"stream":true}'
```

Endpoints: `POST /v1/chat/completions` (streaming and not, `stop`, `max_tokens` /
`max_completion_tokens`, `temperature`, `top_p`, `top_k`, `seed`, `stream_options.include_usage`,
`chat_template_kwargs.enable_thinking`), `POST /v1/completions` (raw prompt, no chat template),
`GET /v1/models`. The `model` field is accepted and ignored; the served name is the GGUF's file
name. Limits: one sequence at a time (requests queue), `n` must be 1, and `tools` are ignored.
With thinking on (the default), the model's reasoning is returned in `reasoning_content` (chat
message and stream deltas) and the answer in `content`; the `<think>` tags are not returned.

## Layout

| File | Contents |
|---|---|
| `crates/model-loader` | backend-neutral mmap GGUF (v2/v3) and safetensors readers, GGML block layouts, f32 dequantizer, strict error & session validation |
| `src/bin/hf-download.rs` | resumable Hugging Face downloader: API listing, Range resume, sha256 verification, timeouts and retries |
| `src/olmicro.rs` | Olmicro (HF safetensors) CPU forward: hybrid Gated DeltaNet + NoPE attention |
| `docs/kernel-specs.md` | backend-neutral kernel specs (inputs/outputs, reduction order, numeric contracts, negative controls) |
| `src/quant.rs` | CubeCL GPU repacking into 4-byte-aligned kernel layouts (re-exporting `GgmlType` and dequant from `model-loader`) |
| `src/kernels.rs` | CubeCL kernels: quantized matmul / dequant, RMSNorm, GDN conv + recurrence, RoPE + gated attention, MoE routing / grouped experts / combine |
| `src/gpu.rs` | buffers, launch wrappers, dequant + burn tiled GEMM for prefill |
| `src/model.rs` | Qwen3.5 MoE weights, expert residency, forward pass |
| `src/tokenizer.rs` | byte-level BPE from GGUF metadata (qwen35 pre-tokenizer) |
| `src/selftest.rs` | kernel correctness checks |
| `src/generate.rs` | one generation turn (prefill, greedy / sampled / MTP decode) shared by the CLI and server; chat template |
| `src/server.rs` | OpenAI-compatible HTTP API on axum; one engine thread owns the model |
| `src/embed.rs` | Clipstral (`mistral_contrastive`) weights and forwards: text tower (EOS pooling), ViT + patch merging, temporal encoder, shared projection |
| `src/imageproc.rs` | image decode, keep-ratio area resize, SigLIP normalization, patch columns, ffmpeg video frame sampling |
