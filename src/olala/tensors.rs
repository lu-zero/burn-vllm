//! Olala (P1) tensor inventory, derived from the GGUF config.
//!
//! The pinned 989-tensor GGUFs (`bf16`, `q8_0-safe2`, `q6_k`, `q5_k_m`) all have the
//! same tensor names and dims. Quantization changes the type of the weight matrices
//! (BF16 / Q8_0 / Q5_K / Q6_K / ...), but the 614 scalar/norm/expert-router tensors
//! stay F32. Each expected tensor therefore records its dims and whether its type
//! is fixed to F32; `validate` checks both, plus that no tensor is missing or
//! unexpected. Per-layer names come from `olala.layer_types` (Mamba `M` vs
//! attention `V`), matching `src_models_olala.cpp::load_arch_tensors`.

use crate::olala::OlalaConfig;
use crate::quant::GgmlType;
use anyhow::{Result, ensure};
use lm_loader::gguf::Gguf;
use std::collections::HashSet;

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Expected {
    pub name: String,
    /// ggml order: `dims[0]` is the contiguous (row) dimension.
    pub dims: Vec<u64>,
    /// F32 in every GGUF variant; quantized weights instead vary per quant tier.
    pub fixed_f32: bool,
}

fn add(out: &mut Vec<Expected>, name: String, dims: &[u64], fixed_f32: bool) {
    out.push(Expected {
        name,
        dims: dims.to_vec(),
        fixed_f32,
    });
}

/// All tensors the forward will need: globals, 4 geodesic scalars + mixer output +
/// 8 MoE tensors on every block, 15 Mamba extras on `M` blocks and 12 attention
/// extras on `V` blocks (987 block tensors + 2 globals = 989 for the pinned model).
pub fn expected(cfg: &OlalaConfig) -> Vec<Expected> {
    let h = cfg.hidden as u64;
    let mut out = Vec::with_capacity(64 * cfg.n_layers + 2);
    add(
        &mut out,
        "token_embd.weight".into(),
        &[h, cfg.vocab as u64],
        false,
    );
    add(
        &mut out,
        "output.weight".into(),
        &[h, cfg.vocab as u64],
        false,
    );

    let d_state = cfg.ssm_state as u64;
    let h_ssm = cfg.ssm_n_heads() as u64;
    let d_v = cfg.ssm_headdim as u64;
    let r = cfg.ssm_mimo_r as u64;
    let g = cfg.ssm_group as u64;
    // Per-head static in_proj: [z | x | dt | A | trap] x H (2*d_v + 3 per head).
    let d_in_static = h_ssm * (2 * d_v + 3);
    // Dynamic in_proj: B, C (R*G*d_state each), then rotary angle inputs.
    let d_in_dyn = 2 * g * d_state * r + cfg.ssm_n_ang as u64;
    let head_dim = cfg.n_embd_head as u64;
    let latent = cfg.moe_latent as u64;
    let ff_exp = cfg.moe_ff_exp as u64;
    let n_expert = cfg.moe_n_exp as u64;

    for il in 0..cfg.n_layers {
        let p = format!("blk.{il}.");
        for suffix in [
            "geo_mixer_scale",
            "geo_mixer_bias",
            "geo_mlp_scale",
            "geo_mlp_bias",
        ] {
            add(&mut out, format!("{p}{suffix}"), &[1], true);
        }

        let is_mamba = !cfg.layer_types[il];
        let mixer_in = if is_mamba {
            h_ssm * d_v // 48 * 64 = 3072
        } else {
            cfg.attn_n_signal as u64 * head_dim // 36 * 128 = 4608
        };
        add(
            &mut out,
            format!("{p}attn_output.weight"),
            &[mixer_in, h],
            false,
        );

        if is_mamba {
            add(
                &mut out,
                format!("{p}ssm_in.weight"),
                &[h, d_in_static],
                false,
            );
            add(
                &mut out,
                format!("{p}ssm_in_dyn.weight"),
                &[h, d_in_dyn],
                false,
            );
            for suffix in ["ssm_b_norm.weight", "ssm_c_norm.weight"] {
                add(&mut out, format!("{p}{suffix}"), &[d_state], true);
            }
            for suffix in ["ssm_b_bias", "ssm_c_bias"] {
                add(&mut out, format!("{p}{suffix}"), &[d_state, r, h_ssm], true);
            }
            for suffix in ["ssm_dt_bias", "ssm_d"] {
                add(&mut out, format!("{p}{suffix}"), &[h_ssm], true);
            }
            for suffix in ["ssm_mimo_x", "ssm_mimo_z", "ssm_mimo_o"] {
                add(&mut out, format!("{p}{suffix}"), &[d_v, r, h_ssm], true);
            }
            add(
                &mut out,
                format!("{p}ssm_m3_bias"),
                &[d_state, 2 * r, h_ssm],
                true,
            );
            add(
                &mut out,
                format!("{p}ssm_m3_mxz"),
                &[d_v, 2 * r, h_ssm],
                true,
            );
            add(&mut out, format!("{p}ssm_m3_norms"), &[d_state, 2], true);
            add(&mut out, format!("{p}ssm_m3_misc"), &[h_ssm, 2], true);
        } else {
            add(
                &mut out,
                format!("{p}attn_q.weight"),
                &[h, cfg.attn_n_heads as u64 * head_dim],
                false,
            );
            for suffix in ["attn_wa_k.weight", "attn_wa_v.weight"] {
                add(
                    &mut out,
                    format!("{p}{suffix}"),
                    &[h, cfg.attn_n_heads_kv as u64 * cfg.attn_rank as u64],
                    false,
                );
            }
            for suffix in ["attn_wb_k.weight", "attn_wb_v.weight"] {
                add(
                    &mut out,
                    format!("{p}{suffix}"),
                    &[h, cfg.attn_rank as u64 * head_dim],
                    false,
                );
            }
            for suffix in [
                "attn_shift_k.weight",
                "attn_shift_v.weight",
                "attn_lambda.weight",
            ] {
                add(
                    &mut out,
                    format!("{p}{suffix}"),
                    &[h, cfg.attn_n_heads_kv as u64],
                    false,
                );
            }
            add(
                &mut out,
                format!("{p}attn_softmax_scaler"),
                &[cfg.attn_n_heads as u64],
                true,
            );
            for suffix in ["attn_q_norm.weight", "attn_k_norm.weight"] {
                add(&mut out, format!("{p}{suffix}"), &[head_dim], true);
            }
            add(
                &mut out,
                format!("{p}attn_gate.weight"),
                &[h, cfg.attn_n_signal as u64 * head_dim],
                false,
            );
        }

        // MoE: identical on M and V blocks.
        add(
            &mut out,
            format!("{p}ffn_gate_inp.weight"),
            &[h, n_expert],
            true,
        );
        add(&mut out, format!("{p}exp_probs_b"), &[n_expert], true);
        add(
            &mut out,
            format!("{p}ffn_latent_down.weight"),
            &[h, latent],
            false,
        );
        add(
            &mut out,
            format!("{p}ffn_latent_up.weight"),
            &[latent, h],
            false,
        );
        add(
            &mut out,
            format!("{p}ffn_up_exps.weight"),
            &[latent, ff_exp, n_expert],
            false,
        );
        add(
            &mut out,
            format!("{p}ffn_down_exps.weight"),
            &[ff_exp, latent, n_expert],
            false,
        );
        let sf = cfg.moe_ff_shexp as u64;
        add(&mut out, format!("{p}ffn_up_shexp.weight"), &[h, sf], false);
        add(
            &mut out,
            format!("{p}ffn_down_shexp.weight"),
            &[sf, h],
            false,
        );
    }
    out
}

fn listed(items: &[String], limit: usize) -> String {
    items
        .iter()
        .take(limit)
        .cloned()
        .collect::<Vec<_>>()
        .join("\n")
}

/// Check the full tensor inventory against the GGUF: names (including unexpected
/// ones), dims, and F32-vs-weight type class. Fails with a compact report.
pub fn validate(g: &Gguf) -> Result<()> {
    let cfg = OlalaConfig::from_gguf(g)?;
    let want = expected(&cfg);
    let mut seen = HashSet::with_capacity(want.len());
    let mut missing = Vec::new();
    let mut mismatched = Vec::new();
    for e in &want {
        match g.tensors.get(&e.name) {
            Some(t) => {
                seen.insert(t.name.as_str());
                let ty_ok = (t.ty == GgmlType::F32) == e.fixed_f32;
                if t.dims != e.dims || !ty_ok {
                    mismatched.push(format!(
                        "{}: dims {:?} (want {:?}), type {:?} ({})",
                        e.name,
                        t.dims,
                        e.dims,
                        t.ty,
                        if e.fixed_f32 {
                            "want F32"
                        } else {
                            "want weight"
                        }
                    ));
                }
            }
            None => missing.push(e.name.clone()),
        }
    }
    let unexpected: Vec<String> = g
        .tensors
        .keys()
        .filter(|name| !seen.contains(name.as_str()))
        .cloned()
        .collect();
    ensure!(
        missing.is_empty() && mismatched.is_empty() && unexpected.is_empty(),
        "olala tensor inventory mismatch: {} expected, {} present; {} missing, {} mismatched, {} unexpected\n\
         missing:\n{}\nmismatched:\n{}\nunexpected:\n{}",
        want.len(),
        g.tensors.len(),
        missing.len(),
        mismatched.len(),
        unexpected.len(),
        listed(&missing, 8),
        listed(&mismatched, 8),
        listed(&unexpected, 8)
    );
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::olala::parse_layer_types;
    use std::path::Path;

    fn pinned_config() -> OlalaConfig {
        OlalaConfig {
            n_layers: 36,
            hidden: 1536,
            vocab: 151936,
            attn_n_heads: 48,
            attn_n_heads_kv: 12,
            attn_n_signal: 36,
            attn_n_noise: 12,
            n_embd_head: 128,
            moe_n_exp: 256,
            moe_topk: 6,
            moe_ff_exp: 768,
            moe_ff_shexp: 1536,
            moe_n_shared: 1,
            moe_latent: 384,
            ssm_inner: 3072,
            ssm_state: 128,
            ssm_group: 1,
            ssm_dtrank: 64,
            ssm_mimo_r: 4,
            ssm_headdim: 64,
            attn_rank: 4,
            ssm_n_ang: 32,
            layer_types: parse_layer_types("MMMMVMMMMVMMMMVMMMMVMMMMVMMMMVMMMMVM", 36).unwrap(),
            ..Default::default()
        }
    }

    #[test]
    fn pinned_inventory_has_all_989_names() {
        let want = expected(&pinned_config());
        assert_eq!(want.len(), 989);
        let names: HashSet<&str> = want.iter().map(|e| e.name.as_str()).collect();
        assert_eq!(names.len(), want.len(), "duplicate expected tensor names");
        assert!(want.iter().all(|e| !e.dims.is_empty()));

        let by_name = |name: &str| want.iter().find(|e| e.name == name).unwrap().clone();
        assert_eq!(by_name("token_embd.weight").dims, vec![1536, 151936]);
        assert_eq!(by_name("blk.0.ssm_in.weight").dims, vec![1536, 6288]);
        assert_eq!(by_name("blk.0.ssm_in_dyn.weight").dims, vec![1536, 1056]);
        assert_eq!(by_name("blk.0.ssm_m3_bias").dims, vec![128, 8, 48]);
        assert_eq!(by_name("blk.4.attn_q.weight").dims, vec![1536, 6144]);
        assert_eq!(by_name("blk.4.attn_output.weight").dims, vec![4608, 1536]);
        assert_eq!(
            by_name("blk.4.ffn_up_exps.weight").dims,
            vec![384, 768, 256]
        );
    }

    /// Both variants have the same 989 names/dims and F32 classification; the
    /// weight matrices differ in type, which `validate` intentionally permits.
    #[test]
    fn pinned_ggufs_validate() {
        for file in [
            "Olala-v1.0-mini-7A1B-bf16.gguf",
            "Olala-v1.0-mini-7A1B-q8_0-safe2.gguf",
        ] {
            let path = Path::new("/mnt/models/olala-v1-mini").join(file);
            if !path.exists() {
                eprintln!("skipping: {} not present", path.display());
                continue;
            }
            let g = Gguf::open(&path).unwrap();
            assert_eq!(g.tensors.len(), 989);
            validate(&g).unwrap();
        }
    }
}
