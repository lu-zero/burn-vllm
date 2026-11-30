//! Olala's mixture-of-experts FFN (routed latent experts + dense shared expert).
//!
//! Router logits are exact f32 (`ffn_gate_inp.weight` is F32 in every GGUF),
//! `score = sigmoid(logit) + exp_probs_b` is used only for the stable descending
//! top-k, and the **unbiased** sigmoid values are normalized and scaled by
//! `expert_weights_scale`. Expert stacks use GGUF order (`dims[0]` contiguous):
//! expert `e` begins at `e * dims[1] * row_bytes(dims[0])`. All weight dots are
//! exact dequantized f32 with a single accumulator, via the P1 helpers.

use crate::{
    gguf::Gguf,
    olala::{OlalaConfig, util},
};
use anyhow::{Result, ensure};

/// 2^-14, the minimum denominator for the unbiased router weights.
const SUM_CLAMP: f32 = 6.103515625e-5;

#[inline]
fn sigmoid(x: f32) -> f32 {
    1.0 / (1.0 + (-x).exp())
}

#[inline]
fn relu_sqr(x: f32) -> f32 {
    let r = if x > 0.0 { x } else { 0.0 };
    r * r
}

fn relu_sqr_vec(v: &[f32]) -> Vec<f32> {
    v.iter().map(|&z| relu_sqr(z)).collect()
}

/// Stable descending top-k: on equal scores the lower expert index wins (a
/// strict `>` comparison, as in `ggml_argsort_top_k` / `olala_moe_select`).
fn select_topk(scores: &[f32], k: usize) -> Vec<usize> {
    assert!(
        k <= scores.len(),
        "olala: top-k {k} > {} experts",
        scores.len()
    );
    let mut used = vec![false; scores.len()];
    let mut out = Vec::with_capacity(k);
    for slot in 0..k {
        let mut best: Option<usize> = None;
        let mut best_score = f32::NEG_INFINITY;
        for (e, &s) in scores.iter().enumerate() {
            if !used[e] && s > best_score {
                best = Some(e);
                best_score = s;
            }
        }
        // All-NaN remainder: the oracle still emits an in-bounds index so that
        // the expert gather cannot panic (the token's output is garbage anyway).
        let e = best.unwrap_or(slot);
        used[e] = true;
        out.push(e);
    }
    out
}

/// Unbiased sigmoid weights: sum in f32 selection order, clamp, divide, scale.
fn moe_weights(logits: &[f32], sel: &[usize], w_scale: f32) -> Vec<f32> {
    let mut w: Vec<f32> = sel.iter().map(|&e| sigmoid(logits[e])).collect();
    let mut sum = 0.0f32;
    for &v in &w {
        sum += v;
    }
    if sum < SUM_CLAMP {
        sum = SUM_CLAMP;
    }
    for v in &mut w {
        *v = (*v / sum) * w_scale;
    }
    w
}

/// The projections needed by one MoE block. Kept as an interface so the routing
/// and accumulation logic can be exercised on a tiny synthetic block layout in
/// unit tests; the production implementation reads GGUF tensors directly.
trait MoeWeights {
    fn latent_down(&self, x: &[f32]) -> Result<Vec<f32>>;
    fn router_logits(&self, x: &[f32]) -> Result<Vec<f32>>;
    fn up_expert(&self, expert: usize, latent: &[f32]) -> Result<Vec<f32>>;
    fn down_expert(&self, expert: usize, hidden: &[f32]) -> Result<Vec<f32>>;
    fn latent_up(&self, routed: &[f32]) -> Result<Vec<f32>>;
    /// Up_shexp -> ReLU² -> down_shexp, unweighted.
    fn shared(&self, x: &[f32]) -> Result<Vec<f32>>;

    /// Batch the three projections that read `x` into one dispatch:
    /// `(latent_down, router_logits, up_shexp_pre_relu)`. `None` means the
    /// implementation has no batched path and callers use the trait methods.
    fn batched_pre(&self, _x: &[f32]) -> Result<Option<(Vec<f32>, Vec<f32>, Vec<f32>)>> {
        Ok(None)
    }

    /// Batch the selected experts' up projections (they share `latent`).
    fn batched_up_experts(
        &self,
        _experts: &[usize],
        _latent: &[f32],
    ) -> Result<Option<Vec<Vec<f32>>>> {
        Ok(None)
    }

    /// Batch the selected experts' down projections; `hiddens[ei]` is expert
    /// `experts[ei]`'s ReLU² input.
    fn batched_down_experts(
        &self,
        _experts: &[usize],
        _hiddens: &[Vec<f32>],
    ) -> Result<Option<Vec<Vec<f32>>>> {
        Ok(None)
    }

    /// `ffn_down_shexp` applied to the already-ReLU²'d shared-expert hidden.
    fn shared_down(&self, _hidden: &[f32]) -> Result<Option<Vec<f32>>> {
        Ok(None)
    }
}

fn moe_core<W: MoeWeights>(w: &W, bias: &[f32], x: &[f32], cfg: &OlalaConfig) -> Result<Vec<f32>> {
    let n_exp = cfg.moe_n_exp;
    let k = cfg.moe_topk;
    ensure!(
        k > 0 && k <= n_exp,
        "olala: invalid expert top-k {k}/{n_exp}"
    );
    ensure!(
        bias.len() == n_exp,
        "olala: exp_probs_b has {} entries, want {n_exp}",
        bias.len()
    );

    // Batched path: latent_down + router_logits + up_shexp share `x`, and the
    // selected experts' up/down projections can each share one dispatch. The
    // accumulation into `routed` stays in selection order.
    if let Some((latent, logits, shexp_up)) = w.batched_pre(x)? {
        let scores: Vec<f32> = logits
            .iter()
            .zip(bias)
            .map(|(&l, &b)| sigmoid(l) + b)
            .collect();
        let sel = select_topk(&scores, k);
        let weights = moe_weights(&logits, &sel, cfg.moe_w_scale);
        let ups = w.batched_up_experts(&sel, &latent)?;
        let hiddens: Vec<Vec<f32>> = match ups {
            Some(ups) => {
                ensure!(ups.len() == sel.len(), "olala: batched up count mismatch");
                ups.into_iter().map(|up| relu_sqr_vec(&up)).collect()
            }
            None => sel
                .iter()
                .map(|&e| Ok(relu_sqr_vec(&w.up_expert(e, &latent)?)))
                .collect::<Result<Vec<_>>>()?,
        };
        let downs = w.batched_down_experts(&sel, &hiddens)?;
        let mut routed: Option<Vec<f32>> = None;
        for (slot, (&expert, &weight)) in sel.iter().zip(&weights).enumerate() {
            let down = match &downs {
                Some(downs) => {
                    ensure!(
                        downs.len() == sel.len(),
                        "olala: batched down count mismatch"
                    );
                    downs[slot].clone()
                }
                None => w.down_expert(expert, &hiddens[slot])?,
            };
            ensure!(
                down.len() == cfg.moe_latent,
                "olala: expert {expert} down has {} rows, want {}",
                down.len(),
                cfg.moe_latent
            );
            match &mut routed {
                None => routed = Some(down.iter().map(|&v| v * weight).collect()),
                Some(acc) => {
                    for (a, &v) in acc.iter_mut().zip(&down) {
                        *a += v * weight;
                    }
                }
            }
        }
        let routed_lat = routed.expect("olala: empty expert selection");
        let routed = w.latent_up(&routed_lat)?;
        let shared = match w.shared_down(&relu_sqr_vec(&shexp_up))? {
            Some(shared) => shared,
            // Non-production implementations without `shared_down` recompute
            // the shared expert from `x`; the result is identical.
            None => w.shared(x)?,
        };
        ensure!(
            routed.len() == cfg.hidden,
            "olala: routed has {} entries, want {}",
            routed.len(),
            cfg.hidden
        );
        ensure!(
            shared.len() == cfg.hidden,
            "olala: shared has {} entries, want {}",
            shared.len(),
            cfg.hidden
        );
        return Ok(routed.iter().zip(&shared).map(|(&a, &b)| a + b).collect());
    }

    let latent = w.latent_down(x)?;
    let logits = w.router_logits(x)?;
    ensure!(
        logits.len() == n_exp,
        "olala: router logits have {} entries, want {n_exp}",
        logits.len()
    );
    ensure!(
        latent.len() == cfg.moe_latent,
        "olala: latent has {} entries, want {}",
        latent.len(),
        cfg.moe_latent
    );

    let scores: Vec<f32> = logits
        .iter()
        .zip(bias)
        .map(|(&l, &b)| sigmoid(l) + b)
        .collect();
    let sel = select_topk(&scores, k);
    let weights = moe_weights(&logits, &sel, cfg.moe_w_scale);

    // Accumulate the selected experts in selection order 0..k. The first
    // contribution is assigned (not added to zero) to preserve signed zero and
    // the reference kernel's exact fp operation order.
    let mut routed: Option<Vec<f32>> = None;
    for (&expert, &weight) in sel.iter().zip(&weights) {
        let up = w.up_expert(expert, &latent)?;
        ensure!(
            up.len() == cfg.moe_ff_exp,
            "olala: expert {expert} up has {} rows, want {}",
            up.len(),
            cfg.moe_ff_exp
        );
        let hidden = relu_sqr_vec(&up);
        let down = w.down_expert(expert, &hidden)?;
        ensure!(
            down.len() == cfg.moe_latent,
            "olala: expert {expert} down has {} rows, want {}",
            down.len(),
            cfg.moe_latent
        );
        match &mut routed {
            None => routed = Some(down.iter().map(|&v| v * weight).collect()),
            Some(acc) => {
                for (a, &v) in acc.iter_mut().zip(&down) {
                    *a += v * weight;
                }
            }
        }
    }
    // `select_topk` always returns at least one expert (k > 0).
    let routed_lat = routed.expect("olala: empty expert selection");
    let routed = w.latent_up(&routed_lat)?;
    let shared = w.shared(x)?;
    ensure!(
        routed.len() == cfg.hidden,
        "olala: routed has {} entries, want {}",
        routed.len(),
        cfg.hidden
    );
    ensure!(
        shared.len() == cfg.hidden,
        "olala: shared has {} entries, want {}",
        shared.len(),
        cfg.hidden
    );
    Ok(routed.iter().zip(&shared).map(|(&a, &b)| a + b).collect())
}

struct GgufMoe<'a> {
    g: &'a Gguf,
    prefix: String,
}

impl<'a> GgufMoe<'a> {
    fn new(g: &'a Gguf, layer: usize) -> Self {
        Self {
            g,
            prefix: format!("blk.{layer}."),
        }
    }

    fn name(&self, suffix: &str) -> String {
        format!("{}{suffix}", self.prefix)
    }
}

impl MoeWeights for GgufMoe<'_> {
    fn latent_down(&self, x: &[f32]) -> Result<Vec<f32>> {
        util::matvec2(self.g, &self.name("ffn_latent_down.weight"), x)
    }

    fn router_logits(&self, x: &[f32]) -> Result<Vec<f32>> {
        util::matvec2(self.g, &self.name("ffn_gate_inp.weight"), x)
    }

    fn up_expert(&self, expert: usize, latent: &[f32]) -> Result<Vec<f32>> {
        util::matvec3(self.g, &self.name("ffn_up_exps.weight"), expert, latent)
    }

    fn down_expert(&self, expert: usize, hidden: &[f32]) -> Result<Vec<f32>> {
        util::matvec3(self.g, &self.name("ffn_down_exps.weight"), expert, hidden)
    }

    fn latent_up(&self, routed: &[f32]) -> Result<Vec<f32>> {
        util::matvec2(self.g, &self.name("ffn_latent_up.weight"), routed)
    }

    fn shared(&self, x: &[f32]) -> Result<Vec<f32>> {
        let up = util::matvec2(self.g, &self.name("ffn_up_shexp.weight"), x)?;
        let hidden = relu_sqr_vec(&up);
        util::matvec2(self.g, &self.name("ffn_down_shexp.weight"), &hidden)
    }

    fn batched_pre(&self, x: &[f32]) -> Result<Option<(Vec<f32>, Vec<f32>, Vec<f32>)>> {
        let outs = util::matvec2_many(
            self.g,
            &[
                &self.name("ffn_latent_down.weight"),
                &self.name("ffn_gate_inp.weight"),
                &self.name("ffn_up_shexp.weight"),
            ],
            x,
        )?;
        let mut outs = match outs {
            Some(outs) => outs,
            None => return Ok(None),
        };
        let shexp_up = outs.pop().expect("olala: missing up_shexp");
        let logits = outs.pop().expect("olala: missing router");
        let latent = outs.pop().expect("olala: missing latent_down");
        Ok(Some((latent, logits, shexp_up)))
    }

    fn batched_up_experts(
        &self,
        experts: &[usize],
        latent: &[f32],
    ) -> Result<Option<Vec<Vec<f32>>>> {
        let xs: Vec<&[f32]> = experts.iter().map(|_| &latent[..]).collect();
        util::matvec3_many(self.g, &self.name("ffn_up_exps.weight"), experts, &xs)
    }

    fn batched_down_experts(
        &self,
        experts: &[usize],
        hiddens: &[Vec<f32>],
    ) -> Result<Option<Vec<Vec<f32>>>> {
        let xs: Vec<&[f32]> = hiddens.iter().map(Vec::as_slice).collect();
        util::matvec3_many(self.g, &self.name("ffn_down_exps.weight"), experts, &xs)
    }

    fn shared_down(&self, hidden: &[f32]) -> Result<Option<Vec<f32>>> {
        Ok(Some(util::matvec2(
            self.g,
            &self.name("ffn_down_shexp.weight"),
            hidden,
        )?))
    }
}

/// Run block `layer`'s MoE FFN on hidden state `x`.
pub fn moe_forward(g: &Gguf, layer: usize, x: &[f32], cfg: &OlalaConfig) -> Result<Vec<f32>> {
    ensure!(
        x.len() == cfg.hidden,
        "olala: MoE input has {} values, want {}",
        x.len(),
        cfg.hidden
    );
    let w = GgufMoe::new(g, layer);
    let bias = util::f32_vec(g, &w.name("exp_probs_b"))?;
    moe_core(&w, &bias, x, cfg)
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::path::Path;

    fn cfg() -> OlalaConfig {
        OlalaConfig {
            hidden: 3,
            moe_n_exp: 4,
            moe_topk: 2,
            moe_latent: 2,
            moe_ff_exp: 3,
            moe_ff_shexp: 3,
            moe_n_shared: 1,
            moe_w_scale: 2.0,
            ..Default::default()
        }
    }

    /// Flat f32 block with GGUF dims `[cols, rows, experts]`: expert `e` starts
    /// at `e * rows * cols`, row `r` at `+ r * cols`, dim0 is contiguous.
    fn matvec_expert(w: &[f32], cols: usize, rows: usize, e: usize, x: &[f32]) -> Vec<f32> {
        assert_eq!(w.len(), cols * rows * 4);
        assert_eq!(x.len(), cols);
        (0..rows)
            .map(|r| {
                let row = &w[e * rows * cols + r * cols..][..cols];
                row.iter().zip(x).map(|(&a, &b)| a * b).sum::<f32>()
            })
            .collect()
    }

    /// A tiny MoE whose weights are laid out exactly like the GGUF expert stacks.
    struct TinyMoe {
        latent_down: Vec<f32>, // [3, 2]
        logits: Vec<f32>,      // [3, 4]
        up: Vec<f32>,          // [2, 3, 4]
        down: Vec<f32>,        // [3, 2, 4]
        latent_up: Vec<f32>,   // [2, 3]
        sh_up: Vec<f32>,       // [3, 3]
        sh_down: Vec<f32>,     // [3, 3]
    }

    impl TinyMoe {
        fn new() -> Self {
            Self {
                // row0 = x[0], row1 = x[1]
                latent_down: vec![1.0, 0.0, 0.0, 0.0, 1.0, 0.0],
                // logits per expert: e0=x0, e1=x1, e2=x2, e3=x0+x1+x2
                logits: vec![
                    1.0, 0.0, 0.0, //
                    0.0, 1.0, 0.0, //
                    0.0, 0.0, 1.0, //
                    1.0, 1.0, 1.0, //
                ],
                // expert 2: [x0, -x0, 2*x1]; expert 3: [x1, 2*x0-x1, x0+x1]
                up: vec![
                    0.0, 0.0, 0.0, 0.0, 0.0, 0.0, // e0
                    0.0, 0.0, 0.0, 0.0, 0.0, 0.0, // e1
                    1.0, 0.0, -1.0, 0.0, 0.0, 2.0, // e2
                    0.0, 1.0, 2.0, -1.0, 1.0, 1.0, // e3
                ],
                // expert 2: [h0, h1]; expert 3: [2*h1, h0]
                down: vec![
                    0.0, 0.0, 0.0, 0.0, 0.0, 0.0, // e0
                    0.0, 0.0, 0.0, 0.0, 0.0, 0.0, // e1
                    1.0, 0.0, 0.0, 0.0, 1.0, 0.0, // e2
                    0.0, 2.0, 0.0, 1.0, 0.0, 0.0, // e3
                ],
                latent_up: vec![1.0, 0.0, 0.0, 1.0, 1.0, 1.0],
                sh_up: vec![1.0, 0.0, 0.0, -1.0, 0.0, 0.0, 0.0, 1.0, 0.0],
                sh_down: vec![0.0, 0.0, 1.0, 0.0, 1.0, 0.0, 3.0, 0.0, 0.0],
            }
        }
    }

    impl MoeWeights for TinyMoe {
        fn latent_down(&self, x: &[f32]) -> Result<Vec<f32>> {
            Ok(matvec2_flat(&self.latent_down, 3, 2, x))
        }
        fn router_logits(&self, x: &[f32]) -> Result<Vec<f32>> {
            Ok(matvec2_flat(&self.logits, 3, 4, x))
        }
        fn up_expert(&self, e: usize, latent: &[f32]) -> Result<Vec<f32>> {
            Ok(matvec_expert(&self.up, 2, 3, e, latent))
        }
        fn down_expert(&self, e: usize, hidden: &[f32]) -> Result<Vec<f32>> {
            Ok(matvec_expert(&self.down, 3, 2, e, hidden))
        }
        fn latent_up(&self, routed: &[f32]) -> Result<Vec<f32>> {
            Ok(matvec2_flat(&self.latent_up, 2, 3, routed))
        }
        fn shared(&self, x: &[f32]) -> Result<Vec<f32>> {
            let up = matvec2_flat(&self.sh_up, 3, 3, x);
            Ok(matvec2_flat(&self.sh_down, 3, 3, &relu_sqr_vec(&up)))
        }
    }

    fn matvec2_flat(w: &[f32], cols: usize, rows: usize, x: &[f32]) -> Vec<f32> {
        assert_eq!(w.len(), cols * rows);
        (0..rows)
            .map(|r| {
                let row = &w[r * cols..][..cols];
                row.iter().zip(x).map(|(&a, &b)| a * b).sum::<f32>()
            })
            .collect()
    }

    fn near(a: f32, b: f64, tol: f64, what: &str) {
        assert!(
            (a as f64 - b).abs() <= tol,
            "{what}: got {a}, expected {b} (±{tol})"
        );
    }

    #[test]
    fn relu_sqr_zeroes_negatives_and_squares_positives() {
        assert_eq!(relu_sqr(0.0), 0.0);
        assert_eq!(relu_sqr(-3.0), 0.0);
        assert_eq!(relu_sqr(4.0), 16.0);
    }

    #[test]
    fn topk_ties_go_to_lower_index() {
        // Scores: sigmoid(0)+b. e0=0.5+0.2, e1=0.5+0.2 (exact tie), e2=0.5+0.3.
        let scores = [0.7f32, 0.7, 0.8, 0.1];
        assert_eq!(select_topk(&scores, 1), vec![2]);
        assert_eq!(select_topk(&scores, 3), vec![2, 0, 1]);

        // An all-NaN remainder falls back to in-bounds indices, like the oracle.
        let nan = [0.5f32, f32::NAN, f32::NAN];
        assert_eq!(select_topk(&nan, 3), vec![0, 1, 2]);
    }

    #[test]
    fn weights_use_unbiased_sigmoid_and_sum_clamp() {
        let logits = [5.0f32, 4.0];
        let sel = [0usize, 1];
        let w = moe_weights(&logits, &sel, 2.45);
        let s0 = sigmoid(5.0) as f64;
        let s1 = sigmoid(4.0) as f64;
        near(w[0], 2.45 * s0 / (s0 + s1), 1e-6, "weight 0");
        near(w[1], 2.45 * s1 / (s0 + s1), 1e-6, "weight 1");
        near(w[0] + w[1], 2.45, 1e-6, "weight sum");

        // Very negative logits: their tiny sigmoids are divided by the 2^-14
        // clamp instead of by their actual (smaller) sum.
        let w = moe_weights(&[-20.0f32, -20.0], &[0, 1], 2.45);
        near(
            w[0],
            2.45 * sigmoid(-20.0) as f64 / SUM_CLAMP as f64,
            1e-9,
            "clamped weight",
        );
        assert_eq!(w[0], w[1]);
        assert!(w.iter().all(|v| v.is_finite()));
    }

    #[test]
    fn tiny_synthetic_expert_block_layout() {
        let tiny = TinyMoe::new();
        let x = [2.0f32, -3.0, 5.0];
        let latent = [2.0f32, -3.0];

        // Expert e starts at e*rows*cols in the flat f32 stack; dim0 contiguous.
        assert_eq!(
            matvec_expert(&tiny.up, 2, 3, 2, &latent),
            vec![2.0, -2.0, -6.0]
        );
        assert_eq!(
            matvec_expert(&tiny.down, 3, 2, 3, &[2.0, 49.0, 0.0]),
            vec![98.0, 2.0]
        );
        assert_eq!(
            matvec_expert(&tiny.up, 2, 3, 0, &latent),
            vec![0.0, 0.0, 0.0]
        );

        let logits = tiny.router_logits(&x).unwrap();
        assert_eq!(logits, vec![2.0, -3.0, 5.0, 4.0]);
        let scores: Vec<f32> = logits.iter().map(|&l| sigmoid(l)).collect();
        assert_eq!(select_topk(&scores, 2), vec![2, 3]);
        let weights = moe_weights(&logits, &[2, 3], 2.0);
        near(
            weights[0],
            2.0 * sigmoid(5.0) as f64 / (sigmoid(5.0) + sigmoid(4.0)) as f64,
            1e-6,
            "expert 2 weight",
        );
        near(
            weights[1],
            2.0 * sigmoid(4.0) as f64 / (sigmoid(5.0) + sigmoid(4.0)) as f64,
            1e-6,
            "expert 3 weight",
        );

        // ReLU²: expert 2 gives [2,-2,-6] -> [4,0,0]; expert 3 gives
        // [-3,7,-1] -> [0,49,0]. Down projections -> [4,0] and [98,0].
        let out = moe_core(&tiny, &[0.0; 4], &x, &cfg()).unwrap();
        // Both down experts put their nonzero row in latent slot 0; slot 1 is
        // zero. Shared expert: relu²(x0)=4 -> sh_down row2 (3*x0) = 12.
        let routed = 4.0f64 * weights[0] as f64 + 98.0f64 * weights[1] as f64;
        near(out[0], routed, 1e-5, "routed[0]");
        near(out[1], 0.0, 1e-5, "routed[1]");
        near(out[2], routed + 12.0, 1e-5, "routed + shared");
    }

    #[test]
    fn router_bias_can_reorder_experts() {
        // A large bias on expert 1 overtakes expert 2's logit advantage.
        let scores: Vec<f32> = [5.0f32, 4.0]
            .iter()
            .zip([0.0f32, 0.5].iter())
            .map(|(&l, &b)| sigmoid(l) + b)
            .collect();
        assert_eq!(select_topk(&scores, 1), vec![1]);
    }

    fn read_dump(path: &Path, want: &[i32]) -> std::io::Result<Vec<f32>> {
        use std::io::Read;
        let mut bytes = Vec::new();
        std::fs::File::open(path)?.read_to_end(&mut bytes)?;
        let mut dims = vec![0i32; 4];
        for (d, b) in dims.iter_mut().zip(bytes.chunks_exact(4)) {
            *d = i32::from_le_bytes(b.try_into().unwrap());
        }
        assert_eq!(
            &dims[..want.len()],
            want,
            "unexpected dump header in {}",
            path.display()
        );
        let n: usize = dims.iter().map(|&d| d as usize).product();
        assert_eq!(
            bytes.len(),
            16 + n * 4,
            "unexpected dump length in {}",
            path.display()
        );
        let mut out = Vec::with_capacity(n);
        for b in bytes[16..].chunks_exact(4) {
            out.push(f32::from_le_bytes(b.try_into().unwrap()));
        }
        Ok(out)
    }

    #[test]
    fn oracle_topk_blk00() {
        let dump = Path::new("/tmp/opencode/olala-dump-ref");
        if !dump.exists() {
            eprintln!("skipping: no oracle dump directory");
            return;
        }
        let x = read_dump(&dump.join("block_00_in.bin"), &[1536, 2]).unwrap();
        let y = read_dump(&dump.join("m_00_06_kernel_out.bin"), &[64, 48, 2]).unwrap();
        let want = read_dump(&dump.join("moe_topk_blk00.bin"), &[6, 2]).unwrap();
        let mut checked = 0;
        for model in [
            "Olala-v1.0-mini-7A1B-bf16.gguf",
            "Olala-v1.0-mini-7A1B-q8_0-safe2.gguf",
        ] {
            let path = Path::new("/mnt/models/olala-v1-mini").join(model);
            if !path.exists() {
                continue;
            }
            let g = Gguf::open(&path).unwrap();
            let cfg = OlalaConfig::from_gguf(&g).unwrap();
            let scale = util::f32_vec(&g, "blk.0.geo_mixer_scale").unwrap()[0];
            let bias = util::f32_vec(&g, "blk.0.geo_mixer_bias").unwrap()[0];
            let exp_b = util::f32_vec(&g, "blk.0.exp_probs_b").unwrap();
            for t in 0..2 {
                let mixer =
                    util::matvec2(&g, "blk.0.attn_output.weight", &y[t * 3072..][..3072]).unwrap();
                let cur = crate::olala::geodesic::geodesic(
                    &x[t * 1536..][..1536],
                    &mixer,
                    scale,
                    bias,
                    0,
                );
                let logits = util::matvec2(&g, "blk.0.ffn_gate_inp.weight", &cur).unwrap();
                let scores: Vec<f32> = logits
                    .iter()
                    .zip(&exp_b)
                    .map(|(&l, &b)| sigmoid(l) + b)
                    .collect();
                let got = select_topk(&scores, cfg.moe_topk);
                let oracle: Vec<usize> = want[t * 6..][..6].iter().map(|&v| v as usize).collect();
                assert_eq!(
                    got, oracle,
                    "{model} token {t}: router top-k differs from oracle"
                );
            }
            checked += 1;
        }
        assert!(
            checked > 0,
            "no pinned Olala GGUF available for oracle top-k check"
        );
    }

    /// Reconstruct block 0's output from the oracle's mamba-kernel dump and
    /// compare against the oracle's next-block input: this exercises geodesic,
    /// the whole MoE (router, experts, shared, accumulation), and geodesic again.
    #[test]
    fn oracle_block00_output() {
        let dump = Path::new("/tmp/opencode/olala-dump-ref");
        if !dump.exists() {
            return;
        }
        let x = read_dump(&dump.join("block_00_in.bin"), &[1536, 2]).unwrap();
        let y = read_dump(&dump.join("m_00_06_kernel_out.bin"), &[64, 48, 2]).unwrap();
        let next = read_dump(&dump.join("block_01_in.bin"), &[1536, 2]).unwrap();
        let mut checked = 0;
        for model in [
            "Olala-v1.0-mini-7A1B-bf16.gguf",
            "Olala-v1.0-mini-7A1B-q8_0-safe2.gguf",
        ] {
            let path = Path::new("/mnt/models/olala-v1-mini").join(model);
            if !path.exists() {
                continue;
            }
            let g = Gguf::open(&path).unwrap();
            let cfg = OlalaConfig::from_gguf(&g).unwrap();
            let gs = util::f32_vec(&g, "blk.0.geo_mixer_scale").unwrap()[0];
            let gb = util::f32_vec(&g, "blk.0.geo_mixer_bias").unwrap()[0];
            let ms = util::f32_vec(&g, "blk.0.geo_mlp_scale").unwrap()[0];
            let mb = util::f32_vec(&g, "blk.0.geo_mlp_bias").unwrap()[0];
            for t in 0..2 {
                let mixer =
                    util::matvec2(&g, "blk.0.attn_output.weight", &y[t * 3072..][..3072]).unwrap();
                let cur =
                    crate::olala::geodesic::geodesic(&x[t * 1536..][..1536], &mixer, gs, gb, 0);
                let mlp = moe_forward(&g, 0, &cur, &cfg).unwrap();
                let out = crate::olala::geodesic::geodesic(&cur, &mlp, ms, mb, 0);
                let want = &next[t * 1536..][..1536];
                let dot: f64 = out
                    .iter()
                    .zip(want)
                    .map(|(&a, &b)| a as f64 * b as f64)
                    .sum();
                let aa: f64 = out.iter().map(|&a| a as f64 * a as f64).sum();
                let bb: f64 = want.iter().map(|&b| b as f64 * b as f64).sum();
                let cos = dot / (aa * bb).sqrt();
                let maxdiff = out
                    .iter()
                    .zip(want)
                    .map(|(&a, &b)| (a - b).abs())
                    .fold(0.0f32, f32::max);
                assert!(cos > 0.99999, "{model} token {t}: block 0 cosine {cos}");
                assert!(
                    maxdiff < 1e-2,
                    "{model} token {t}: block 0 maxdiff {maxdiff}"
                );
            }
            checked += 1;
        }
        assert!(
            checked > 0,
            "no pinned Olala GGUF available for block 0 check"
        );
    }

    #[test]
    fn pinned_gguf_moe_smoke() {
        let path = Path::new("/mnt/models/olala-v1-mini/Olala-v1.0-mini-7A1B-bf16.gguf");
        if !path.exists() {
            eprintln!("skipping: olala bf16 GGUF not present");
            return;
        }
        let g = Gguf::open(path).unwrap();
        let cfg = OlalaConfig::from_gguf(&g).unwrap();
        let x = vec![0.01f32; cfg.hidden];
        let out = moe_forward(&g, 0, &x, &cfg).unwrap();
        assert_eq!(out.len(), cfg.hidden);
        assert!(out.iter().all(|v| v.is_finite()), "non-finite MoE output");

        // The expert stack indexing rule from the plan: expert 1's first row
        // is `rows * row_bytes` bytes past expert 0's first row.
        let up = g.tensor("blk.0.ffn_up_exps.weight").unwrap();
        assert_eq!(up.dims, vec![384, 768, 256]);
        let lat = vec![0.25f32; 384];
        let e0 = util::matvec3(&g, "blk.0.ffn_up_exps.weight", 0, &lat).unwrap();
        let e1 = util::matvec3(&g, "blk.0.ffn_up_exps.weight", 1, &lat).unwrap();
        assert_eq!(e0.len(), 768);
        assert_ne!(e0[..32], e1[..32]);
    }
}
