//! Weight-only LoRA adapter for the Inkling-2 self-speculative draft.
//!
//! Loads a PEFT `adapter_model.safetensors` (+ `adapter_config.json`) and applies
//! `y += scale * B (A x)` on top of the base projection output. Only the attention
//! projections the adapter targets are affected. The adapter is trained for the
//! 1-loop draft pass only; it must not be merged into the 3-loop verifier.

use anyhow::{Context, Result, bail, ensure};
use std::collections::HashMap;
use std::path::Path;

/// The five attention projections the Inkling-2 p1 adapter targets.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum Target {
    Q,
    K,
    V,
    O,
    Rel,
}

impl Target {
    fn from_module(name: &str) -> Option<Self> {
        Some(match name {
            "q_proj" => Self::Q,
            "k_proj" => Self::K,
            "v_proj" => Self::V,
            "o_proj" => Self::O,
            "relative_position_bias" => Self::Rel,
            _ => return None,
        })
    }
}

struct LoraTensor {
    /// `[rank, in]`, row-major.
    a: Vec<f32>,
    /// `[out, rank]`, row-major.
    b: Vec<f32>,
    rank: usize,
    inner: usize,
    out: usize,
}

impl LoraTensor {
    /// `y += scale * B (A x)`.
    fn apply(&self, x: &[f32], y: &mut [f32], scale: f32) {
        debug_assert_eq!(x.len(), self.inner);
        debug_assert_eq!(y.len(), self.out);
        let mut tmp = vec![0.0f32; self.rank];
        for (r, row) in self.a.chunks_exact(self.inner).enumerate() {
            tmp[r] = row.iter().zip(x).map(|(a, b)| a * b).sum();
        }
        for (o, row) in self.b.chunks_exact(self.rank).enumerate() {
            let v: f32 = row.iter().zip(&tmp).map(|(b, t)| b * t).sum();
            y[o] += scale * v;
        }
    }
}

/// The adapter: per physical layer, the targeted projections' low-rank deltas.
pub struct Lora {
    scale: f32,
    layers: Vec<HashMap<Target, LoraTensor>>,
}

impl Lora {
    /// Load a PEFT adapter directory (`adapter_config.json` + `adapter_model.safetensors`).
    pub fn load(dir: &Path) -> Result<Self> {
        let cfg_path = dir.join("adapter_config.json");
        let cfg: serde_json::Value = serde_json::from_slice(
            &std::fs::read(&cfg_path).with_context(|| format!("read {}", cfg_path.display()))?,
        )
        .with_context(|| format!("parse {}", cfg_path.display()))?;
        let rank = cfg["r"]
            .as_u64()
            .context("adapter_config.json: missing r")? as usize;
        let alpha = cfg["lora_alpha"]
            .as_f64()
            .context("adapter_config.json: missing lora_alpha")? as f32;
        ensure!(rank > 0, "adapter rank must be positive");

        let st_path = dir.join("adapter_model.safetensors");
        let data =
            std::fs::read(&st_path).with_context(|| format!("read {}", st_path.display()))?;
        ensure!(data.len() >= 8, "{}: truncated header", st_path.display());
        let hlen = u64::from_le_bytes(data[..8].try_into().unwrap()) as usize;
        ensure!(
            8 + hlen <= data.len(),
            "{}: bad header length",
            st_path.display()
        );
        let header: serde_json::Value =
            serde_json::from_slice(&data[8..8 + hlen]).context("parse safetensors header")?;
        let base = 8 + hlen;

        // (layer, target, is_b) -> (shape, values)
        type Raw = (Vec<usize>, Vec<f32>);
        let mut raw: HashMap<(usize, Target, bool), Raw> = HashMap::new();
        for (name, info) in header.as_object().context("safetensors header")? {
            if name == "__metadata__" {
                continue;
            }
            let Some(rest) = name.split(".language_model.layers.").nth(1) else {
                continue;
            };
            let (layer, rest) = rest.split_once('.').context("layer index")?;
            let layer: usize = layer.parse().context("layer index")?;
            let Some(rest) = rest.strip_prefix("self_attn.") else {
                continue;
            };
            let (module, rest) = rest.split_once('.').context("module")?;
            let Some(target) = Target::from_module(module) else {
                continue;
            };
            let is_b = match rest {
                "linear.lora_A.weight" => false,
                "linear.lora_B.weight" => true,
                other => bail!("{}: unexpected adapter suffix {other}", st_path.display()),
            };
            let shape: Vec<usize> = info["shape"]
                .as_array()
                .context("shape")?
                .iter()
                .map(|v| v.as_u64().unwrap_or(0) as usize)
                .collect();
            let offsets = info["data_offsets"].as_array().context("data_offsets")?;
            let [start, end] = [offsets[0].as_u64(), offsets[1].as_u64()];
            let (start, end) = (start.unwrap() as usize, end.unwrap() as usize);
            ensure!(
                base + end <= data.len(),
                "{}: tensor out of bounds",
                st_path.display()
            );
            let bytes = &data[base + start..base + end];
            let values = match info["dtype"].as_str().context("dtype")? {
                "F32" => bytes
                    .as_chunks::<4>()
                    .0
                    .iter()
                    .map(|b| f32::from_le_bytes(*b))
                    .collect(),
                "BF16" => bytes
                    .as_chunks::<2>()
                    .0
                    .iter()
                    .map(|b| f32::from_bits((u16::from_le_bytes(*b) as u32) << 16))
                    .collect(),
                other => bail!("{}: unsupported adapter dtype {other}", st_path.display()),
            };
            raw.insert((layer, target, is_b), (shape, values));
        }

        let mut layers: Vec<HashMap<Target, LoraTensor>> = Vec::new();
        for ((layer, target, is_b), (shape, values)) in &raw {
            if *is_b {
                continue;
            }
            let (b_shape, b_values) = raw
                .get(&(*layer, *target, true))
                .with_context(|| format!("layer {layer} {target:?}: missing lora_B"))?;
            let (rank, inner) = (shape[0], shape[1]);
            ensure!(
                shape.len() == 2 && b_shape.len() == 2,
                "adapter tensors must be 2-D"
            );
            ensure!(
                b_shape[1] == rank,
                "layer {layer} {target:?}: rank mismatch"
            );
            if layers.len() <= *layer {
                layers.resize_with(layer + 1, HashMap::new);
            }
            layers[*layer].insert(
                *target,
                LoraTensor {
                    a: values.clone(),
                    b: b_values.clone(),
                    rank,
                    inner,
                    out: b_shape[0],
                },
            );
        }
        Ok(Self {
            scale: alpha / rank as f32,
            layers,
        })
    }

    pub fn scale(&self) -> f32 {
        self.scale
    }

    /// Apply this layer's delta for `target`, if the adapter has one.
    pub fn apply(&self, layer: usize, target: Target, x: &[f32], y: &mut [f32]) {
        if let Some(t) = self.layers.get(layer).and_then(|m| m.get(&target)) {
            t.apply(x, y, self.scale);
        }
    }

    /// Number of targeted projections (for reporting).
    pub fn modules(&self) -> usize {
        self.layers.iter().map(HashMap::len).sum()
    }
}
