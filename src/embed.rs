//! Mistral Multimodal Embed (Clipstral, `mistral_contrastive`) inference: text, image
//! and video embeddings in one shared 1024-dimensional space.
//!
//! The text tower is a causal Llama-style encoder pooled at the EOS token; the vision
//! tower is a ViT with 2D RoPE, 2x2 patch merging and amax pooling; the temporal encoder
//! attends across all frames' merged tokens for video clips.

use crate::gpu::{Buf, Gpu, QWeight};
use crate::imageproc::{self, PreparedImage};
use crate::quant;
use anyhow::{Context, Result, ensure};
use model_loader::{ContrastiveConfig, Gguf, TensorInfo, TensorSession, validate_contrastive};
use std::path::Path;

/// Minimum rows before a linear switches from the streamed kernel to the GEMM path.
const GEMM_MIN_M: usize = 64;
/// The video processor samples 16 frames per clip.
const VIDEO_FRAMES: usize = 16;
/// Video frames are encoded at 224 px (the published video processor's longest edge).
const VIDEO_MAX_SIZE: usize = 224;
/// Image longest edge for the default `keep_ratio` transform.
const IMAGE_MAX_SIZE: usize = 448;

pub struct Options<'a> {
    pub texts: &'a [String],
    pub images: &'a [std::path::PathBuf],
    pub videos: &'a [std::path::PathBuf],
    pub tokenizer: Option<&'a Path>,
}

/// Embed every requested input, printing one JSON line per embedding.
pub fn run(gpu: Gpu, gguf: Gguf, opts: &Options<'_>) -> Result<()> {
    let tok = match opts.tokenizer {
        Some(path) => crate::tokenizer::Tokenizer::from_hf_json(path)?,
        None => crate::tokenizer::Tokenizer::from_gguf(&gguf)
            .context("this GGUF carries no tokenizer; pass --tokenizer tokenizer.json")?,
    };
    let model = EmbedModel::load(gpu, gguf)?;
    for text in opts.texts {
        let ids = tok.encode_sequence(text)?;
        let embedding = model.embed_text(&ids)?;
        println!(
            "{}",
            serde_json::json!({"text": text, "embedding": embedding})
        );
    }
    for path in opts.images {
        let img = imageproc::load_image(path, IMAGE_MAX_SIZE)?;
        let embedding = model.embed_images(std::slice::from_ref(&img))?;
        println!(
            "{}",
            serde_json::json!({"image": path.display().to_string(), "embedding": embedding})
        );
    }
    for path in opts.videos {
        let frames = imageproc::load_video_frames(path, VIDEO_FRAMES, VIDEO_MAX_SIZE)?;
        let embedding = model.embed_video(&frames)?;
        println!(
            "{}",
            serde_json::json!({"video": path.display().to_string(), "embedding": embedding})
        );
    }
    Ok(())
}

pub struct EmbedModel {
    cfg: ContrastiveConfig,
    gpu: Gpu,
    gguf: Gguf,
    embed_tokens: TensorInfo,
    text: TextTower,
    vision: VisionTower,
    temporal: TemporalEncoder,
}

struct TextLayer {
    ln1: Buf,
    ln2: Buf,
    q: QWeight,
    k: QWeight,
    v: QWeight,
    o: QWeight,
    gate: QWeight,
    up: QWeight,
    down: QWeight,
}

struct TextTower {
    layers: Vec<TextLayer>,
    norm: Buf,
    projection: QWeight,
}

struct VisionLayer {
    ln1: Buf,
    ln2: Buf,
    q: QWeight,
    k: QWeight,
    v: QWeight,
    o: QWeight,
    gate: QWeight,
    up: QWeight,
    down: QWeight,
}

struct VisionTower {
    patch_conv: QWeight,
    ln_pre: Buf,
    layers: Vec<VisionLayer>,
    pre_mm_norm: Buf,
    merger: QWeight,
    contrastive_norm: Buf,
    projection: QWeight,
}

struct TemporalBlock {
    n1w: Buf,
    n1b: Buf,
    n2w: Buf,
    n2b: Buf,
    q: QWeight,
    qb: Buf,
    k: QWeight,
    kb: Buf,
    v: QWeight,
    vb: Buf,
    o: QWeight,
    ob: Buf,
    fc: QWeight,
    fcb: Buf,
    proj: QWeight,
    projb: Buf,
}

struct TemporalEncoder {
    blocks: Vec<TemporalBlock>,
    nw: Buf,
    nb: Buf,
}

fn upload_f32(gpu: &Gpu, s: &mut TensorSession<'_>, name: &str) -> Result<Buf> {
    Ok(gpu.upload_f32(&s.take_f32(name)?))
}

fn upload_weight(gpu: &Gpu, s: &mut TensorSession<'_>, name: &str) -> Result<QWeight> {
    let t = s.take(name)?;
    let (&n, rest) = t
        .dims
        .split_last()
        .filter(|(_, rest)| !rest.is_empty())
        .with_context(|| format!("{name}: rank must be at least 2"))?;
    // Rows are the leading dimension (e.g. the patch conv's out channels); the
    // contiguous inner dimensions flatten into the row width.
    let k = rest.iter().product::<u64>() as usize;
    let p = quant::repack(t.ty, s.gguf().bytes(t));
    Ok(QWeight {
        fmt: p.fmt,
        n: n as usize,
        k,
        w0: gpu.upload_u32(&p.w0),
        w1: gpu.upload_u32(&p.w1),
    })
}

/// L2-normalize in place; the model's features are always unit vectors.
fn l2_normalize(v: &mut [f32]) {
    let norm = v.iter().map(|x| x * x).sum::<f32>().sqrt().max(1e-12);
    v.iter_mut().for_each(|x| *x /= norm);
}

/// 1D RoPE cos/sin tables `[t, hd/2]`: angle = position * theta^(-2j/hd).
fn rope_1d(t: usize, hd: usize, theta: f32) -> (Vec<f32>, Vec<f32>) {
    let half = hd / 2;
    let mut cos = Vec::with_capacity(t * half);
    let mut sin = Vec::with_capacity(t * half);
    for p in 0..t {
        for j in 0..half {
            let angle = p as f64 * (theta as f64).powf(-2.0 * j as f64 / hd as f64);
            cos.push(angle.cos() as f32);
            sin.push(angle.sin() as f32);
        }
    }
    (cos, sin)
}

/// 2D RoPE cos/sin tables `[gh*gw, hd/2]`: the first `hd/4` pairs rotate by the row index,
/// the next `hd/4` by the column index (row-major tokens, as the patch conv emits them).
fn rope_2d(gh: usize, gw: usize, hd: usize, theta: f32) -> (Vec<f32>, Vec<f32>) {
    let half = hd / 2;
    let quarter = half / 2;
    let freq = |k: usize| (theta as f64).powf(-2.0 * k as f64 / hd as f64);
    let mut cos = Vec::with_capacity(gh * gw * half);
    let mut sin = Vec::with_capacity(gh * gw * half);
    for r in 0..gh {
        for c in 0..gw {
            for j in 0..quarter {
                let a = r as f64 * freq(2 * j);
                cos.push(a.cos() as f32);
                sin.push(a.sin() as f32);
            }
            for j in 0..quarter {
                let a = c as f64 * freq(2 * j + 1);
                cos.push(a.cos() as f32);
                sin.push(a.sin() as f32);
            }
        }
    }
    (cos, sin)
}

/// 3D RoPE (temporal encoder) cos/sin tables `[t, hd/2]` over (frame, row, col) positions.
/// The temporal frequencies split `hd/2` into time, height and width thirds.
fn rope_3d(frames: usize, gh: usize, gw: usize, hd: usize, theta: f32) -> (Vec<f32>, Vec<f32>) {
    let half = hd / 2;
    let n_h = half / 3;
    let n_w = half / 3;
    let n_t = half - n_h - n_w;
    let freq = |k: usize, n: usize| (theta as f64).powf(-(k as f64) / n.max(1) as f64);
    let p = gh * gw;
    let mut cos = Vec::with_capacity(frames * p * half);
    let mut sin = Vec::with_capacity(frames * p * half);
    for f in 0..frames {
        for patch in 0..p {
            let (r, c) = (patch / gw, patch % gw);
            let mut push = |a: f64| {
                cos.push(a.cos() as f32);
                sin.push(a.sin() as f32);
            };
            for k in 0..n_t {
                push(f as f64 * freq(k, n_t));
            }
            for k in 0..n_h {
                push(r as f64 * freq(k, n_h));
            }
            for k in 0..n_w {
                push(c as f64 * freq(k, n_w));
            }
        }
    }
    (cos, sin)
}

impl EmbedModel {
    pub fn load(gpu: Gpu, gguf: Gguf) -> Result<Self> {
        let cfg = validate_contrastive(&gguf)?;
        let mut s = gguf.session();
        let _ = s.take("logit_scale")?;
        let embed_tokens = s
            .take_with_rank("text_model.embed_tokens.weight", 2)?
            .clone();
        let text_norm = upload_f32(&gpu, &mut s, "text_model.norm.weight")?;
        let text_projection = upload_weight(&gpu, &mut s, "text_model.text_projection.weight")?;
        let mut text_layers = Vec::with_capacity(cfg.text_layers);
        for i in 0..cfg.text_layers {
            let b = format!("text_model.layers.{i}.");
            text_layers.push(TextLayer {
                ln1: upload_f32(&gpu, &mut s, &format!("{b}input_layernorm.weight"))?,
                ln2: upload_f32(&gpu, &mut s, &format!("{b}post_attention_layernorm.weight"))?,
                q: upload_weight(&gpu, &mut s, &format!("{b}self_attn.q_proj.weight"))?,
                k: upload_weight(&gpu, &mut s, &format!("{b}self_attn.k_proj.weight"))?,
                v: upload_weight(&gpu, &mut s, &format!("{b}self_attn.v_proj.weight"))?,
                o: upload_weight(&gpu, &mut s, &format!("{b}self_attn.o_proj.weight"))?,
                gate: upload_weight(&gpu, &mut s, &format!("{b}mlp.gate_proj.weight"))?,
                up: upload_weight(&gpu, &mut s, &format!("{b}mlp.up_proj.weight"))?,
                down: upload_weight(&gpu, &mut s, &format!("{b}mlp.down_proj.weight"))?,
            });
        }

        let patch_conv = upload_weight(&gpu, &mut s, "vision_model.patch_conv.weight")?;
        let ln_pre = upload_f32(&gpu, &mut s, "vision_model.ln_pre.weight")?;
        let mut vision_layers = Vec::with_capacity(cfg.vision_layers);
        for i in 0..cfg.vision_layers {
            let b = format!("vision_model.layers.{i}.");
            vision_layers.push(VisionLayer {
                ln1: upload_f32(&gpu, &mut s, &format!("{b}input_layernorm.weight"))?,
                ln2: upload_f32(&gpu, &mut s, &format!("{b}post_attention_layernorm.weight"))?,
                q: upload_weight(&gpu, &mut s, &format!("{b}self_attn.q_proj.weight"))?,
                k: upload_weight(&gpu, &mut s, &format!("{b}self_attn.k_proj.weight"))?,
                v: upload_weight(&gpu, &mut s, &format!("{b}self_attn.v_proj.weight"))?,
                o: upload_weight(&gpu, &mut s, &format!("{b}self_attn.o_proj.weight"))?,
                gate: upload_weight(&gpu, &mut s, &format!("{b}mlp.gate_proj.weight"))?,
                up: upload_weight(&gpu, &mut s, &format!("{b}mlp.up_proj.weight"))?,
                down: upload_weight(&gpu, &mut s, &format!("{b}mlp.down_proj.weight"))?,
            });
        }
        let pre_mm_norm = upload_f32(&gpu, &mut s, "vision_model.pre_mm_projector_norm.weight")?;
        let merger = upload_weight(
            &gpu,
            &mut s,
            "vision_model.patch_merger.merging_layer.weight",
        )?;
        let contrastive_norm =
            upload_f32(&gpu, &mut s, "vision_model.contrastive_pre_norm.weight")?;
        let visual_projection =
            upload_weight(&gpu, &mut s, "vision_model.visual_projection.weight")?;

        let mut temporal_blocks = Vec::with_capacity(cfg.temporal_layers);
        for i in 0..cfg.temporal_layers {
            let b = format!("temporal_encoder.blocks.{i}.");
            temporal_blocks.push(TemporalBlock {
                n1w: upload_f32(&gpu, &mut s, &format!("{b}norm1.weight"))?,
                n1b: upload_f32(&gpu, &mut s, &format!("{b}norm1.bias"))?,
                n2w: upload_f32(&gpu, &mut s, &format!("{b}norm2.weight"))?,
                n2b: upload_f32(&gpu, &mut s, &format!("{b}norm2.bias"))?,
                q: upload_weight(&gpu, &mut s, &format!("{b}q_proj.weight"))?,
                qb: upload_f32(&gpu, &mut s, &format!("{b}q_proj.bias"))?,
                k: upload_weight(&gpu, &mut s, &format!("{b}k_proj.weight"))?,
                kb: upload_f32(&gpu, &mut s, &format!("{b}k_proj.bias"))?,
                v: upload_weight(&gpu, &mut s, &format!("{b}v_proj.weight"))?,
                vb: upload_f32(&gpu, &mut s, &format!("{b}v_proj.bias"))?,
                o: upload_weight(&gpu, &mut s, &format!("{b}out_proj.weight"))?,
                ob: upload_f32(&gpu, &mut s, &format!("{b}out_proj.bias"))?,
                fc: upload_weight(&gpu, &mut s, &format!("{b}mlp.c_fc.weight"))?,
                fcb: upload_f32(&gpu, &mut s, &format!("{b}mlp.c_fc.bias"))?,
                proj: upload_weight(&gpu, &mut s, &format!("{b}mlp.c_proj.weight"))?,
                projb: upload_f32(&gpu, &mut s, &format!("{b}mlp.c_proj.bias"))?,
            });
        }
        let temporal_norm = if cfg.temporal_layers > 0 {
            Some((
                upload_f32(&gpu, &mut s, "temporal_encoder.norm.weight")?,
                upload_f32(&gpu, &mut s, "temporal_encoder.norm.bias")?,
            ))
        } else {
            None
        };
        s.finish()?;

        let (nw, nb) =
            temporal_norm.unwrap_or_else(|| (gpu.upload_f32(&[0.0]), gpu.upload_f32(&[0.0])));
        Ok(Self {
            cfg,
            gpu,
            gguf,
            embed_tokens,
            text: TextTower {
                layers: text_layers,
                norm: text_norm,
                projection: text_projection,
            },
            vision: VisionTower {
                patch_conv,
                ln_pre,
                layers: vision_layers,
                pre_mm_norm,
                merger,
                contrastive_norm,
                projection: visual_projection,
            },
            temporal: TemporalEncoder {
                blocks: temporal_blocks,
                nw,
                nb,
            },
        })
    }

    pub fn config(&self) -> &ContrastiveConfig {
        &self.cfg
    }

    /// Dequantize the embedding rows of `ids` on the host from the mmap'd GGUF.
    fn embed_rows(&self, ids: &[u32]) -> Vec<f32> {
        let h = self.cfg.text_hidden;
        let row_bytes = self
            .embed_tokens
            .ty
            .row_bytes(h)
            .expect("validated embedding row width");
        let all = self.gguf.bytes(&self.embed_tokens);
        let mut x = vec![0f32; ids.len() * h];
        for (i, &t) in ids.iter().enumerate() {
            let src = &all[t as usize * row_bytes..(t as usize + 1) * row_bytes];
            quant::dequant(self.embed_tokens.ty, src, &mut x[i * h..(i + 1) * h])
                .expect("validated embedding row");
        }
        x
    }

    /// Embed token ids (BOS/EOS included): causal text tower, EOS pooling, projection.
    pub fn embed_text(&self, ids: &[u32]) -> Result<Vec<f32>> {
        let cfg = &self.cfg;
        ensure!(!ids.is_empty(), "empty text");
        let t = ids.len();
        let h = cfg.text_hidden;
        let nh = cfg.text_heads;
        let hd = cfg.text_head_dim;
        let eps = cfg.eps;
        let gpu = &self.gpu;

        let (cos, sin) = rope_1d(t, hd, cfg.text_rope_theta);
        let cos = gpu.upload_f32(&cos);
        let sin = gpu.upload_f32(&sin);
        let mut x = gpu.upload_f32(&self.embed_rows(ids));
        for layer in &self.text.layers {
            let n = gpu.rmsnorm(&x, &layer.ln1, t, h, eps);
            let q = gpu.linear(&layer.q, &n, t, GEMM_MIN_M);
            let k = gpu.linear(&layer.k, &n, t, GEMM_MIN_M);
            let v = gpu.linear(&layer.v, &n, t, GEMM_MIN_M);
            gpu.rope_pairs(&q, &cos, &sin, t, nh, hd);
            gpu.rope_pairs(&k, &cos, &sin, t, nh, hd);
            let attn = gpu.alloc(t * h);
            gpu.embed_attention(&q, &k, &v, &attn, t, nh, 0, hd);
            let o = gpu.linear(&layer.o, &attn, t, GEMM_MIN_M);
            gpu.add_inplace(&x, &o, t * h);
            let n2 = gpu.rmsnorm(&x, &layer.ln2, t, h, eps);
            let g = gpu.linear(&layer.gate, &n2, t, GEMM_MIN_M);
            let u = gpu.linear(&layer.up, &n2, t, GEMM_MIN_M);
            let s = gpu.swiglu(&g, &u, t * cfg.text_inter);
            let d = gpu.linear(&layer.down, &s, t, GEMM_MIN_M);
            gpu.add_inplace(&x, &d, t * h);
        }
        let xn = gpu.rmsnorm(&x, &self.text.norm, t, h, eps);
        let host = gpu.read_f32(&xn);
        let eos = ids
            .iter()
            .position(|&id| id == cfg.eos_token)
            .context("text must contain the EOS token for pooling")?;
        let row = gpu.upload_f32(&host[eos * h..(eos + 1) * h]);
        let proj = gpu.linear(&self.text.projection, &row, 1, 1);
        let mut out = gpu.read_f32(&proj);
        l2_normalize(&mut out);
        Ok(out)
    }

    /// Run the ViT over `images` (frames of one clip share the same patch grid) and the
    /// 2x2 merge; returns merged tokens `[frames*Pm, dim]` and the merged grid per frame.
    fn encode_patches(&self, images: &[PreparedImage]) -> Result<(Buf, usize, usize, usize)> {
        let cfg = &self.cfg;
        let gpu = &self.gpu;
        let patch = cfg.patch;
        let dim = cfg.vision_dim;
        let nh = cfg.vision_heads;
        let hd = cfg.vision_head_dim;
        let eps = cfg.eps;
        let frames = images.len();
        ensure!(frames > 0, "no frames");
        let (gh, gw) = (images[0].h / patch, images[0].w / patch);
        ensure!(gw > 0 && gh > 0, "image smaller than one patch");
        let p = gh * gw;
        let k = 3 * patch * patch;
        let mut cols = Vec::with_capacity(frames * p * k);
        for img in images {
            ensure!(
                img.h / patch == gh && img.w / patch == gw,
                "frames must share one patch grid"
            );
            let (c, _, _) = imageproc::patch_columns(&img.pixels, img.h, img.w, patch);
            cols.extend_from_slice(&c);
        }
        let m = frames * p;
        let x = gpu.upload_f32(&cols);
        let mut x = gpu.linear(&self.vision.patch_conv, &x, m, GEMM_MIN_M);
        x = gpu.rmsnorm(&x, &self.vision.ln_pre, m, dim, eps);

        let half = hd / 2;
        let (cos1, sin1) = rope_2d(gh, gw, hd, cfg.vision_rope_theta);
        let mut cos = Vec::with_capacity(frames * p * half);
        let mut sin = Vec::with_capacity(frames * p * half);
        for _ in 0..frames {
            cos.extend_from_slice(&cos1);
            sin.extend_from_slice(&sin1);
        }
        let cos = gpu.upload_f32(&cos);
        let sin = gpu.upload_f32(&sin);

        for layer in &self.vision.layers {
            let n = gpu.rmsnorm(&x, &layer.ln1, m, dim, eps);
            let q = gpu.linear(&layer.q, &n, m, GEMM_MIN_M);
            let k = gpu.linear(&layer.k, &n, m, GEMM_MIN_M);
            let v = gpu.linear(&layer.v, &n, m, GEMM_MIN_M);
            gpu.rope_pairs(&q, &cos, &sin, m, nh, hd);
            gpu.rope_pairs(&k, &cos, &sin, m, nh, hd);
            let attn = gpu.alloc(m * dim);
            // Each frame attends only to its own patches (block-diagonal over frames).
            gpu.embed_attention(&q, &k, &v, &attn, m, nh, p, hd);
            let o = gpu.linear(&layer.o, &attn, m, GEMM_MIN_M);
            gpu.add_inplace(&x, &o, m * dim);
            let n2 = gpu.rmsnorm(&x, &layer.ln2, m, dim, eps);
            let g = gpu.linear(&layer.gate, &n2, m, GEMM_MIN_M);
            let u = gpu.linear(&layer.up, &n2, m, GEMM_MIN_M);
            let s = gpu.swiglu(&g, &u, m * cfg.vision_inter);
            let d = gpu.linear(&layer.down, &s, m, GEMM_MIN_M);
            gpu.add_inplace(&x, &d, m * dim);
        }
        let x = gpu.rmsnorm(&x, &self.vision.pre_mm_norm, m, dim, eps);

        // 2x2 merge per frame; frames are row blocks of one tall grid, so a single call
        // over the concatenated tokens merges each frame independently.
        let merged = gpu.alloc(frames * p * dim);
        gpu.merge_2x2(&x, &merged, gw, dim);
        let y = gpu.linear(&self.vision.merger, &merged, frames * p / 4, GEMM_MIN_M);
        Ok((y, frames * p / 4, gh / 2, gw / 2))
    }

    /// Project pooled vision features into the shared space.
    fn project_vision(&self, pooled: &[f32]) -> Vec<f32> {
        let row = self.gpu.upload_f32(pooled);
        let proj = self
            .gpu
            .linear(&self.vision.projection, &row, 1, GEMM_MIN_M);
        let mut out = self.gpu.read_f32(&proj);
        l2_normalize(&mut out);
        out
    }

    /// Embed images (each frame through the ViT, max-pooled over merged tokens).
    pub fn embed_images(&self, images: &[PreparedImage]) -> Result<Vec<f32>> {
        let (y, tokens, _, _) = self.encode_patches(images)?;
        let x = self.gpu.rmsnorm(
            &y,
            &self.vision.contrastive_norm,
            tokens,
            self.cfg.vision_dim,
            self.cfg.eps,
        );
        let host = self.gpu.read_f32(&x);
        let dim = self.cfg.vision_dim;
        let mut pooled = vec![f32::MIN; dim];
        for row in host.chunks_exact(dim) {
            for (p, &v) in pooled.iter_mut().zip(row) {
                *p = p.max(v);
            }
        }
        Ok(self.project_vision(&pooled))
    }

    /// Temporal encoder: 3D RoPE, pre-norm LayerNorm blocks over all frames' tokens.
    fn temporal_forward(&self, x: Buf, frames: usize, gh: usize, gw: usize) -> Result<Buf> {
        let cfg = &self.cfg;
        let gpu = &self.gpu;
        let dim = cfg.vision_dim;
        let nh = cfg.temporal_heads;
        let hd = dim / nh;
        let p = gh * gw;
        let t = frames * p;
        let eps = 1e-5;
        let (cos, sin) = rope_3d(frames, gh, gw, hd, cfg.temporal_rope_theta);
        let cos = gpu.upload_f32(&cos);
        let sin = gpu.upload_f32(&sin);
        let mut x = x;
        for block in &self.temporal.blocks {
            let n = gpu.layernorm(&x, &block.n1w, &block.n1b, t, dim, eps);
            let q = gpu.linear(&block.q, &n, t, GEMM_MIN_M);
            let k = gpu.linear(&block.k, &n, t, GEMM_MIN_M);
            let v = gpu.linear(&block.v, &n, t, GEMM_MIN_M);
            gpu.add_bias(&q, &block.qb, t, dim);
            gpu.add_bias(&k, &block.kb, t, dim);
            gpu.add_bias(&v, &block.vb, t, dim);
            gpu.rope_half(&q, &cos, &sin, t, nh, hd);
            gpu.rope_half(&k, &cos, &sin, t, nh, hd);
            let attn = gpu.alloc(t * dim);
            gpu.embed_attention(&q, &k, &v, &attn, t, nh, t, hd);
            let o = gpu.linear(&block.o, &attn, t, GEMM_MIN_M);
            gpu.add_bias(&o, &block.ob, t, dim);
            gpu.add_inplace(&x, &o, t * dim);
            let n2 = gpu.layernorm(&x, &block.n2w, &block.n2b, t, dim, eps);
            let fc = gpu.linear(&block.fc, &n2, t, GEMM_MIN_M);
            gpu.add_bias(&fc, &block.fcb, t, 4 * dim);
            gpu.gelu(&fc, t * 4 * dim);
            let pj = gpu.linear(&block.proj, &fc, t, GEMM_MIN_M);
            gpu.add_bias(&pj, &block.projb, t, dim);
            gpu.add_inplace(&x, &pj, t * dim);
        }
        Ok(gpu.layernorm(&x, &self.temporal.nw, &self.temporal.nb, t, dim, eps))
    }

    /// Embed a video clip: per-frame ViT, temporal encoder, max pool, projection.
    pub fn embed_video(&self, frames: &[PreparedImage]) -> Result<Vec<f32>> {
        ensure!(
            self.cfg.temporal_layers > 0,
            "checkpoint has no temporal encoder"
        );
        let (y, tokens, gh, gw) = self.encode_patches(frames)?;
        let x = self.temporal_forward(y, frames.len(), gh, gw)?;
        let x = self.gpu.rmsnorm(
            &x,
            &self.vision.contrastive_norm,
            tokens,
            self.cfg.vision_dim,
            self.cfg.eps,
        );
        let host = self.gpu.read_f32(&x);
        let dim = self.cfg.vision_dim;
        let mut pooled = vec![f32::MIN; dim];
        for row in host.chunks_exact(dim) {
            for (p, &v) in pooled.iter_mut().zip(row) {
                *p = p.max(v);
            }
        }
        Ok(self.project_vision(&pooled))
    }
}
