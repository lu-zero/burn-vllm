//! Differential-TPA V-layer attention (V2) for Olala.
//!
//! Mirrors `build_olala_v_mixer` in `llama.cpp-olala/src/models/olala.cpp` and the
//! reference kernels `ggml_compute_forward_olala_tpa_prep{,_factored}` /
//! `ggml_compute_forward_olala_tpa_attn`. All math is f32; dots use a single
//! accumulator per output row (see `crate::olala::util`).
//!
//! A `TpaState` is **per V layer**. It keeps the pre-shift K0/V0 of the last
//! token (the recurrent token-shift cache) and one full K/V cell per visited
//! position. Storing the already token-shifted, RMS-normalized K and the
//! already token-shifted V in each cell is equivalent to the fork's factored
//! cache: the factored kernel re-applies each cell's stored shift scalars at
//! read time, which reconstructs exactly `rms_inv(Ktil) * Ktil` and `Vtil`
//! computed at insertion time from the previous cell's *pre-shift* K0/V0.

use crate::{
    gguf::Gguf,
    olala::{
        OlalaConfig,
        util::{f32_vec, matvec2, matvec2_many},
    },
};
use anyhow::{Result, ensure};
use rayon::prelude::*;

/// State for one differential-TPA (V) layer.
pub struct TpaState {
    /// Pre-shift K0 (first `hn*dh` floats) and V0 (next `hn*dh` floats) of the
    /// previous token, laid out as `[hn][dh]`.
    pub shift: Vec<f32>,
    /// Per-position K cells, each `[hn][dh]`, RMS-normalized and weighted by
    /// `attn_k_norm` (llama.cpp authoritative; mistral.rs moved this weight to Q).
    pub keys: Vec<Vec<f32>>,
    /// Per-position V cells, each `[hn][dh]`, after token shift.
    pub vals: Vec<Vec<f32>>,
}

impl TpaState {
    pub fn new(cfg: &OlalaConfig) -> Self {
        let kv = cfg.attn_n_heads_kv * cfg.n_embd_head;
        Self {
            shift: vec![0.0f32; 2 * kv],
            keys: Vec::new(),
            vals: Vec::new(),
        }
    }
}

/// `1 / (1 + exp(-x))`.
fn sigmoid(x: f32) -> f32 {
    1.0 / (1.0 + (-x).exp())
}

/// Stable SiLU: `z / (1 + exp(-z))` for z >= 0, `z*exp(z)/(1+exp(z))` otherwise.
/// The conditional form is required by the mistral.rs parity investigation: the
/// unconditional form overflows to NaN/∞ for very negative gates.
fn stable_silu(z: f32) -> f32 {
    if z >= 0.0 {
        z / (1.0 + (-z).exp())
    } else {
        let e = z.exp();
        z * e / (1.0 + e)
    }
}

/// Reciprocal RMS: `1 / sqrt(sum_sq / n + eps)`.
fn rms_inv(sum_sq: f32, n: usize, eps: f32) -> f32 {
    1.0 / (sum_sq / n as f32 + eps).sqrt()
}

/// `0` at sequence position 0, `1` afterwards (doc-start mask).
fn token_shift_mask(pos: usize) -> f32 {
    if pos == 0 { 0.0 } else { 1.0 }
}

/// Differential combine of one signal head with its noise head.
fn differential_combine(signal: f32, noise: f32, lambda: f32) -> f32 {
    signal - lambda * noise
}

/// Logit softcapping used by Olala: `cap * tanh(s / cap)`.
fn softcap(s: f32, cap: f32) -> f32 {
    if cap > 0.0 { cap * (s / cap).tanh() } else { s }
}

/// Numerically stable softmax over a slice of finite scores.
fn softmax(scores: &[f32]) -> Vec<f32> {
    if scores.is_empty() {
        return Vec::new();
    }
    let mut mx = f32::NEG_INFINITY;
    for &s in scores {
        if s > mx {
            mx = s;
        }
    }
    let mut out = Vec::with_capacity(scores.len());
    if mx.is_infinite() {
        // No live cells (all masked): keep the row all-zero.
        out.resize(scores.len(), 0.0);
        return out;
    }
    let mut sum = 0.0f32;
    for &s in scores {
        let e = (s - mx).exp();
        out.push(e);
        sum += e;
    }
    for p in &mut out {
        *p /= sum;
    }
    out
}

/// Attention output for one query head. Each head reads only its own `qs`
/// slice and one shared K/V cell per position, so heads are independent.
/// Score accumulation, softcap, softmax and output accumulation are kept in
/// the same order as the original serial loop (bit-identical results).
fn attention_head(
    head: usize,
    group: usize,
    dh: usize,
    scale: f32,
    cap: f32,
    qs: &[f32],
    keys: &[Vec<f32>],
    vals: &[Vec<f32>],
) -> Vec<f32> {
    let hn_i = head / group;
    let qbase = head * dh;
    let kbase = hn_i * dh;
    let mut scores = Vec::with_capacity(keys.len());
    for kc in keys {
        let mut s = 0.0f32;
        for d in 0..dh {
            s += qs[qbase + d] * kc[kbase + d];
        }
        scores.push(softcap(s * scale, cap));
    }
    let probs = softmax(&scores);
    let mut out = vec![0.0f32; dh];
    for (c, &w) in probs.iter().enumerate() {
        if w == 0.0 {
            continue;
        }
        let vc = &vals[c];
        for d in 0..dh {
            out[d] += w * vc[kbase + d];
        }
    }
    out
}

/// Causal attention over all heads. Heads are computed in parallel; collecting
/// into a `Vec<Vec<f32>>` preserves head order regardless of scheduling, then
/// each head's values are copied into its disjoint output slab.
fn parallel_attention(
    h: usize,
    group: usize,
    dh: usize,
    cap: f32,
    qs: &[f32],
    keys: &[Vec<f32>],
    vals: &[Vec<f32>],
) -> Vec<f32> {
    let scale = 1.0 / dh as f32;
    let per_head: Vec<Vec<f32>> = (0..h)
        .into_par_iter()
        .map(|head| attention_head(head, group, dh, scale, cap, qs, keys, vals))
        .collect();
    let mut attn = vec![0.0f32; h * dh];
    for (head, out) in per_head.into_iter().enumerate() {
        attn[head * dh..(head + 1) * dh].copy_from_slice(&out);
    }
    attn
}

/// Run one differential-TPA V-layer mixer step for a single token.
///
/// Returns the mixer vector (`n_embd` floats) to be fed into geodesic #1.
/// `pos` is the absolute 0-based token position; `state` belongs to this
/// `layer` only. At `pos == 0` the shift gates are zeroed and the cache is
/// reset, so a fresh sequence needs no special handling here.
pub fn tpa_forward(
    g: &Gguf,
    layer: usize,
    x: &[f32],
    pos: usize,
    state: &mut TpaState,
    cfg: &OlalaConfig,
) -> Result<Vec<f32>> {
    let h = cfg.attn_n_heads;
    let hn = cfg.attn_n_heads_kv;
    let hs = cfg.attn_n_signal;
    let rank = cfg.attn_rank;
    let dh = cfg.n_embd_head;
    ensure!(
        h > 0 && hn > 0 && dh > 0 && rank > 0,
        "olala: invalid TPA geometry"
    );
    ensure!(
        h % hn == 0,
        "olala: heads {h} not divisible by kv heads {hn}"
    );
    let group = h / hn;
    let snr = hs / hn;
    ensure!(
        hs % hn == 0 && snr > 0,
        "olala: signal heads {hs} not a multiple of {hn}"
    );
    ensure!(
        group == snr + 1,
        "olala: head group {group} != snr+1 ({})",
        snr + 1
    );
    ensure!(
        x.len() == cfg.hidden,
        "olala: TPA input {} != hidden {}",
        x.len(),
        cfg.hidden
    );

    let p = format!("blk.{layer}.");
    // Nine projections; order matches the fork's `wlist` (wq, wa_k/v, wb_k/v,
    // shift_k/v, lambda, gate). The output projection is applied at the end.
    // All nine read the same `x`, so they share one Rayon dispatch.
    let names = [
        "attn_q.weight",       // h*dh
        "attn_wa_k.weight",    // hn*rank
        "attn_wa_v.weight",    // hn*rank
        "attn_wb_k.weight",    // rank*dh
        "attn_wb_v.weight",    // rank*dh
        "attn_shift_k.weight", // hn
        "attn_shift_v.weight", // hn
        "attn_lambda.weight",  // hn
        "attn_gate.weight",    // hs*dh
    ];
    let names: Vec<String> = names.iter().map(|suffix| format!("{p}{suffix}")).collect();
    let name_refs: Vec<&str> = names.iter().map(String::as_str).collect();
    let mut proj_iter = match matvec2_many(g, &name_refs, x)? {
        Some(outs) => outs.into_iter(),
        None => name_refs
            .iter()
            .map(|n| matvec2(g, n, x))
            .collect::<Result<Vec<_>>>()?
            .into_iter(),
    };
    let q = proj_iter.next().expect("olala: missing attn_q"); // h*dh
    let ak = proj_iter.next().expect("olala: missing attn_wa_k"); // hn*rank
    let av = proj_iter.next().expect("olala: missing attn_wa_v"); // hn*rank
    let bk = proj_iter.next().expect("olala: missing attn_wb_k"); // rank*dh
    let bv = proj_iter.next().expect("olala: missing attn_wb_v"); // rank*dh
    let sk = proj_iter.next().expect("olala: missing attn_shift_k"); // hn
    let sv = proj_iter.next().expect("olala: missing attn_shift_v"); // hn
    let el = proj_iter.next().expect("olala: missing attn_lambda"); // hn
    let gt = proj_iter.next().expect("olala: missing attn_gate"); // hs*dh
    let q_norm = f32_vec(g, &format!("{p}attn_q_norm.weight"))?; // dh
    let k_norm = f32_vec(g, &format!("{p}attn_k_norm.weight"))?; // dh
    let scaler = f32_vec(g, &format!("{p}attn_softmax_scaler"))?; // h

    ensure!(
        q.len() == h * dh,
        "olala: {} wrong q shape {}",
        layer,
        q.len()
    );
    ensure!(
        ak.len() == hn * rank && av.len() == hn * rank,
        "olala: {layer} wrong TPA A shape"
    );
    ensure!(
        bk.len() == rank * dh && bv.len() == rank * dh,
        "olala: {layer} wrong TPA B shape"
    );
    ensure!(
        sk.len() == hn && sv.len() == hn && el.len() == hn,
        "olala: {layer} wrong gate shape"
    );
    ensure!(
        gt.len() == hs * dh,
        "olala: {layer} wrong gate projection shape"
    );
    ensure!(
        q_norm.len() == dh && k_norm.len() == dh,
        "olala: {layer} wrong norm shape"
    );
    ensure!(scaler.len() == h, "olala: {layer} wrong scaler shape");

    let kv = hn * dh;
    // Rank-4 (rank-R generally) factorization: K0[h,d] = (1/R) * sum_r A[h,r]*B[r,d].
    // Accumulate r in ascending order, then scale, matching the fork's `raw()`.
    let mut k0 = vec![0.0f32; kv];
    let mut v0 = vec![0.0f32; kv];
    for hn_i in 0..hn {
        for d in 0..dh {
            let mut ks = 0.0f32;
            let mut vs = 0.0f32;
            for r in 0..rank {
                ks += bk[r * dh + d] * ak[hn_i * rank + r];
                vs += bv[r * dh + d] * av[hn_i * rank + r];
            }
            k0[hn_i * dh + d] = ks / rank as f32;
            v0[hn_i * dh + d] = vs / rank as f32;
        }
    }

    // Token shift. The gates are zero at pos 0. The shift cache stores the
    // PRE-shift K0/V0 of this token for use by the next one.
    if state.shift.len() != 2 * kv {
        state.shift.resize(2 * kv, 0.0);
    }
    let pmask = token_shift_mask(pos);
    let mut ktil = vec![0.0f32; kv];
    let mut vtil = vec![0.0f32; kv];
    for hn_i in 0..hn {
        let a_k = sigmoid(sk[hn_i]) * pmask;
        let a_v = sigmoid(sv[hn_i]) * pmask;
        for d in 0..dh {
            let i = hn_i * dh + d;
            ktil[i] = a_k * state.shift[i] + (1.0 - a_k) * k0[i];
            vtil[i] = a_v * state.shift[kv + i] + (1.0 - a_v) * v0[i];
            state.shift[i] = k0[i];
            state.shift[kv + i] = v0[i];
        }
    }

    // QK-norm (llama.cpp authoritative). K cells are stored RMS-normalized and
    // multiplied by attn_k_norm; Q gets attn_q_norm. In the fork's factored
    // path k_norm is folded into Q instead, which is algebraically identical
    // because all Q heads of a group share the same K cell.
    let mut k_cell = vec![0.0f32; kv];
    for hn_i in 0..hn {
        let base = hn_i * dh;
        let mut ss = 0.0f32;
        for d in 0..dh {
            let v = ktil[base + d];
            ss += v * v;
        }
        let rs = rms_inv(ss, dh, cfg.eps);
        for d in 0..dh {
            k_cell[base + d] = ktil[base + d] * rs * k_norm[d];
        }
    }

    // Scalable softmax: Q *= softmax_scaler[h] * ln(min(pos+1, slw_wsize)).
    // ln(1) = 0 at pos 0, so Q is zero there and attention is uniform.
    let lp = ((pos + 1).min(cfg.slw_wsize.max(1)) as f32).ln();
    let mut qs = vec![0.0f32; h * dh];
    for head in 0..h {
        let base = head * dh;
        let mut ss = 0.0f32;
        for d in 0..dh {
            let v = q[base + d];
            ss += v * v;
        }
        let rs = rms_inv(ss, dh, cfg.eps);
        for d in 0..dh {
            qs[base + d] = ((q[base + d] * rs) * q_norm[d]) * lp * scaler[head];
        }
    }

    // Append this token's cell to the causal cache. If a caller hands us a
    // state with stale cells (or a fresh sequence at pos 0), drop them.
    if pos == 0 || state.keys.len() > pos {
        state.keys.truncate(pos.min(state.keys.len()));
        state.vals.truncate(pos.min(state.vals.len()));
    }
    state.keys.push(k_cell);
    state.vals.push(vtil);

    // Causal attention over cached cells. Score scale is 1/head_dim, NOT
    // 1/sqrt(head_dim); there is no sliding-window mask (the window only caps
    // the log above). Softcap is applied after scaling.
    let attn = parallel_attention(h, group, dh, cfg.softcap, &qs, &state.keys, &state.vals);

    // Differential combine per noise head: 3 signal slabs - sigmoid(lambda) *
    // the 4th (noise) slab, followed by the block-level stable SiLU gate.
    let mut y = vec![0.0f32; hs * dh];
    for hn_i in 0..hn {
        let lam = sigmoid(el[hn_i]);
        let noise_base = (hn_i * group + snr) * dh;
        for j in 0..snr {
            let sig_base = (hn_i * group + j) * dh;
            let ybase = (hn_i * snr + j) * dh;
            for d in 0..dh {
                let combined = differential_combine(attn[sig_base + d], attn[noise_base + d], lam);
                y[ybase + d] = combined * stable_silu(gt[ybase + d] + cfg.gate_bias);
            }
        }
    }

    matvec2(g, &format!("{p}attn_output.weight"), &y)
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::path::Path;

    fn cfg() -> OlalaConfig {
        OlalaConfig {
            attn_n_heads: 48,
            attn_n_heads_kv: 12,
            attn_n_signal: 36,
            attn_n_noise: 12,
            attn_rank: 4,
            n_embd_head: 128,
            hidden: 1536,
            eps: 1e-6,
            slw_wsize: 32768,
            softcap: 150.0,
            gate_bias: 1.15,
            ..Default::default()
        }
    }

    #[test]
    fn token_shift_mask_zero_only_at_start() {
        assert_eq!(token_shift_mask(0), 0.0);
        assert_eq!(token_shift_mask(1), 1.0);
        assert_eq!(token_shift_mask(42), 1.0);
    }

    #[test]
    fn softcap_hand_computed() {
        assert_eq!(softcap(0.0, 150.0), 0.0);
        // 150 * tanh(1) = 114.23912331915846
        assert!((softcap(150.0, 150.0) - 114.23912331915846).abs() < 1e-4);
        // 150 * tanh(-0.5) = -69.31757362258069
        assert!((softcap(-75.0, 150.0) + 69.31757362258069).abs() < 1e-4);
        // Large scores approach the cap without exceeding it (f32 tanh may
        // saturate to exactly 1.0 for scores above ~20 * cap).
        assert!(softcap(1000.0, 150.0) < 150.0);
        assert_eq!(softcap(1e6, 150.0), 150.0);
        // A non-positive cap disables softcapping (llama.cpp `attn_soft_cap`).
        assert_eq!(softcap(3.0, 0.0), 3.0);
    }

    #[test]
    fn differential_combine_hand_computed() {
        assert_eq!(differential_combine(3.0, 4.0, 0.25), 2.0);
        assert_eq!(differential_combine(3.0, 4.0, 0.0), 3.0);
        assert_eq!(differential_combine(3.0, 4.0, 1.0), -1.0);
    }

    #[test]
    fn stable_silu_hand_computed() {
        assert_eq!(stable_silu(0.0), 0.0);
        // 1/(1+e^-1) = 0.7310585786300049; -e^-1/(1+e^-1) = -0.2689414213699951
        assert!((stable_silu(1.0) - 0.7310585786300049).abs() < 1e-6);
        assert!((stable_silu(-1.0) + 0.2689414213699951).abs() < 1e-6);
        assert!((stable_silu(50.0) - 50.0).abs() < 1e-6);
        // The conditional branch must not produce NaN/Inf for large negative z.
        let z = stable_silu(-100.0);
        assert!(z.is_finite() && z < 0.0 && z.abs() < 1e-12);
        assert!(stable_silu(-1000.0).is_finite());
    }

    #[test]
    fn rms_inv_and_softmax_hand_computed() {
        // 1/sqrt(8/4) = 1/sqrt(2)
        assert!((rms_inv(8.0, 4, 0.0) - std::f32::consts::FRAC_1_SQRT_2).abs() < 1e-6);
        // eps changes the result: 1/sqrt(8/4 + 1) = 1/sqrt(3)
        assert!((rms_inv(8.0, 4, 1.0) - 1.0 / 3.0f32.sqrt()).abs() < 1e-6);

        let p = softmax(&[1.0, 2.0, 3.0]);
        // Subtracting the max makes these exp(0), exp(-1), exp(-2).
        let e = (1.0f32, (2.0f32 - 3.0).exp(), (1.0f32 - 3.0).exp());
        let sum = e.0 + e.1 + e.2;
        assert!((p[2] - e.0 / sum).abs() < 1e-6);
        assert!((p[1] - e.1 / sum).abs() < 1e-6);
        assert!((p[0] - e.2 / sum).abs() < 1e-6);
        assert!((p[0] + p[1] + p[2] - 1.0).abs() < 1e-6);
        assert!(softmax(&[]).is_empty());
    }

    /// The parallel path must reproduce the old serial head loop exactly, for
    /// any Rayon schedule: identical score order, softcap/softmax and output
    /// accumulation order (compared with `f32::to_bits`, not a tolerance).
    #[test]
    fn parallel_attention_matches_serial_bitwise() {
        let (h, hn, dh, cells) = (48usize, 12usize, 16usize, 7usize);
        let group = h / hn;
        let cap = 150.0f32;
        let mut seed = 0x1234_5678_9abc_def0u64;
        let mut next = || {
            seed ^= seed << 13;
            seed ^= seed >> 7;
            seed ^= seed << 17;
            ((seed >> 11) as f32 / (1u64 << 42) as f32) * 2.0 - 1.0
        };
        let qs: Vec<f32> = (0..h * dh).map(|_| next().abs() * 300.0).collect();
        let mut keys = Vec::new();
        let mut vals = Vec::new();
        for c in 0..cells {
            let mut k = vec![0.0f32; hn * dh];
            let mut v = vec![0.0f32; hn * dh];
            for i in 0..hn * dh {
                k[i] = next() * 300.0;
                v[i] = next();
            }
            if c == 3 {
                // Opposite-sign cell: softcap saturates and its softmax weight
                // underflows to exactly zero (exercising the `w == 0` skip).
                for x in &mut k {
                    *x = -1e6;
                }
            }
            keys.push(k);
            vals.push(v);
        }

        // Serial transcription of the original loop.
        let scale = 1.0 / dh as f32;
        let mut want = vec![0.0f32; h * dh];
        for head in 0..h {
            let qbase = head * dh;
            let kbase = (head / group) * dh;
            let mut scores = Vec::with_capacity(cells);
            for c in 0..cells {
                let mut s = 0.0f32;
                for d in 0..dh {
                    s += qs[qbase + d] * keys[c][kbase + d];
                }
                scores.push(softcap(s * scale, cap));
            }
            let probs = softmax(&scores);
            for (c, &w) in probs.iter().enumerate() {
                if w == 0.0 {
                    continue;
                }
                for d in 0..dh {
                    want[qbase + d] += w * vals[c][kbase + d];
                }
            }
        }

        for threads in [1, 3, 8] {
            let pool = rayon::ThreadPoolBuilder::new()
                .num_threads(threads)
                .build()
                .unwrap();
            let got = pool.install(|| parallel_attention(h, group, dh, cap, &qs, &keys, &vals));
            assert_eq!(got.len(), want.len());
            for (i, (a, b)) in got.iter().zip(&want).enumerate() {
                assert_eq!(
                    a.to_bits(),
                    b.to_bits(),
                    "threads={threads} head={} d={}: got {a}, want {b}",
                    i / dh,
                    i % dh
                );
            }
        }
    }

    #[test]
    fn state_layout_and_reset() {
        let cfg = cfg();
        let mut st = TpaState::new(&cfg);
        assert_eq!(st.shift.len(), 2 * 12 * 128);
        assert!(st.keys.is_empty() && st.vals.is_empty());
        assert!(st.shift.iter().all(|v| *v == 0.0));

        // Simulate the cache bookkeeping done by tpa_forward at pos 0/1.
        let cell = vec![0.25f32; 12 * 128];
        st.keys.push(cell.clone());
        st.vals.push(cell.clone());
        st.keys.push(cell.clone());
        st.vals.push(cell.clone());
        // A new sequence at pos 0 drops stale cells.
        st.keys.truncate(0);
        st.vals.truncate(0);
        assert!(st.keys.is_empty() && st.vals.is_empty());
    }

    /// At pos 0 the scalable-softmax log is ln(1) = 0, so Q is zero and the
    /// single attention cell is selected with weight 1. The mixer therefore
    /// reduces to a closed form that does not exercise attention at all; this
    /// independently checks all nine projections, the rank factorization and
    /// the differential/gate combine against the real pinned GGUF.
    #[test]
    fn real_v_layer_pos0_matches_closed_form() {
        let model = Path::new("/mnt/models/olala-v1-mini/Olala-v1.0-mini-7A1B-q8_0-safe2.gguf");
        let dump = Path::new("/tmp/opencode/olala-dump-ref/block_04_in.bin");
        if !model.exists() || !dump.exists() {
            eprintln!("skipping: pinned Olala GGUF or oracle dump not present");
            return;
        }
        let g = Gguf::open(model).unwrap();
        let cfg = OlalaConfig::from_gguf(&g).unwrap();
        let bytes = std::fs::read(dump).unwrap();
        let dims = [
            i32::from_le_bytes(bytes[0..4].try_into().unwrap()),
            i32::from_le_bytes(bytes[4..8].try_into().unwrap()),
        ];
        assert_eq!(dims[0], cfg.hidden as i32);
        assert_eq!(dims[1], 2);
        let token = |i: usize| -> Vec<f32> {
            let off = 16 + i * cfg.hidden * 4;
            bytes[off..off + cfg.hidden * 4]
                .chunks_exact(4)
                .map(|b| f32::from_le_bytes(b.try_into().unwrap()))
                .collect()
        };
        let x0 = token(0);
        let x1 = token(1);

        let mut state = TpaState::new(&cfg);
        let got = tpa_forward(&g, 4, &x0, 0, &mut state, &cfg).unwrap();
        assert_eq!(got.len(), cfg.hidden);
        assert!(got.iter().all(|v| v.is_finite()));
        assert_eq!(state.keys.len(), 1);
        assert_eq!(state.vals.len(), 1);

        // Independent closed form for pos 0.
        let p = "blk.4.";
        let ak = matvec2(&g, &format!("{p}attn_wa_k.weight"), &x0).unwrap();
        let av = matvec2(&g, &format!("{p}attn_wa_v.weight"), &x0).unwrap();
        let bv = matvec2(&g, &format!("{p}attn_wb_v.weight"), &x0).unwrap();
        let el = matvec2(&g, &format!("{p}attn_lambda.weight"), &x0).unwrap();
        let gt = matvec2(&g, &format!("{p}attn_gate.weight"), &x0).unwrap();
        let hn = cfg.attn_n_heads_kv;
        let dh = cfg.n_embd_head;
        let rank = cfg.attn_rank;
        let snr = cfg.attn_n_signal / hn;
        let mut v0 = vec![0.0f32; hn * dh];
        for i in 0..hn {
            for d in 0..dh {
                let mut s = 0.0f32;
                for r in 0..rank {
                    s += bv[r * dh + d] * av[i * rank + r];
                }
                v0[i * dh + d] = s / rank as f32;
            }
        }
        let mut y = vec![0.0f32; cfg.attn_n_signal * dh];
        for i in 0..hn {
            let lam = sigmoid(el[i]);
            for j in 0..snr {
                // With Q = 0 all four heads of a group read the same V cell,
                // so signal == noise == v0[i] and the combine is (1-lam)*v0[i].
                for d in 0..dh {
                    y[(i * snr + j) * dh + d] = ((1.0 - lam) * v0[i * dh + d])
                        * stable_silu(gt[(i * snr + j) * dh + d] + cfg.gate_bias);
                }
            }
        }
        let want = matvec2(&g, &format!("{p}attn_output.weight"), &y).unwrap();
        for (a, b) in got.iter().zip(&want) {
            assert!(
                (a - b).abs() <= 1e-5 * b.abs().max(1.0),
                "pos0 closed form: got {a}, want {b}"
            );
        }
        // K0 is also cached (pre-shift) even though it is unused at pos 0.
        let bk = matvec2(&g, &format!("{p}attn_wb_k.weight"), &x0).unwrap();
        for i in 0..hn {
            for d in 0..dh {
                let mut s = 0.0f32;
                for r in 0..rank {
                    s += bk[r * dh + d] * ak[i * rank + r];
                }
                assert!((state.shift[i * dh + d] - s / rank as f32).abs() <= 1e-5);
            }
        }

        // The next token sees both cells but must not rewrite cell 0.
        let cell0 = state.keys[0].clone();
        let val0 = state.vals[0].clone();
        let got1 = tpa_forward(&g, 4, &x1, 1, &mut state, &cfg).unwrap();
        assert_eq!(got1.len(), cfg.hidden);
        assert!(got1.iter().all(|v| v.is_finite()));
        assert_eq!(state.keys.len(), 2);
        assert_eq!(state.vals.len(), 2);
        assert_eq!(state.keys[0], cell0);
        assert_eq!(state.vals[0], val0);
    }

    /// Independent transcription of the fork's *factored* path for the second
    /// token: `ggml_olala_tpa_prep_factored` stores A/B factors, per-cell RMS
    /// scales and shift gates, then `ggml_olala_tpa_attn` reconstructs the
    /// shifted K/V at read time. Our implementation stores the reconstructed
    /// cells instead; the two must agree numerically.
    #[test]
    fn real_v_layer_pos1_matches_factored_reference() {
        let model = Path::new("/mnt/models/olala-v1-mini/Olala-v1.0-mini-7A1B-q8_0-safe2.gguf");
        let dump = Path::new("/tmp/opencode/olala-dump-ref/block_04_in.bin");
        if !model.exists() || !dump.exists() {
            eprintln!("skipping: pinned Olala GGUF or oracle dump not present");
            return;
        }
        let g = Gguf::open(model).unwrap();
        let cfg = OlalaConfig::from_gguf(&g).unwrap();
        let bytes = std::fs::read(dump).unwrap();
        let token = |i: usize| -> Vec<f32> {
            let off = 16 + i * cfg.hidden * 4;
            bytes[off..off + cfg.hidden * 4]
                .chunks_exact(4)
                .map(|b| f32::from_le_bytes(b.try_into().unwrap()))
                .collect()
        };
        let x0 = token(0);
        let x1 = token(1);

        let mut state = TpaState::new(&cfg);
        tpa_forward(&g, 4, &x0, 0, &mut state, &cfg).unwrap();
        let got = tpa_forward(&g, 4, &x1, 1, &mut state, &cfg).unwrap();

        let p = "blk.4.";
        let h = cfg.attn_n_heads;
        let hn = cfg.attn_n_heads_kv;
        let dh = cfg.n_embd_head;
        let rank = cfg.attn_rank;
        let group = h / hn;
        let snr = cfg.attn_n_signal / hn;
        let kv = hn * dh;

        // Raw K0/V0 of each token (pre-shift), using the fork's `raw()` order.
        let raw_kv = |x: &[f32]| -> (Vec<f32>, Vec<f32>) {
            let ak = matvec2(&g, &format!("{p}attn_wa_k.weight"), x).unwrap();
            let av = matvec2(&g, &format!("{p}attn_wa_v.weight"), x).unwrap();
            let bk = matvec2(&g, &format!("{p}attn_wb_k.weight"), x).unwrap();
            let bv = matvec2(&g, &format!("{p}attn_wb_v.weight"), x).unwrap();
            let mut k = vec![0.0f32; kv];
            let mut v = vec![0.0f32; kv];
            for i in 0..hn {
                for d in 0..dh {
                    let (mut ks, mut vs) = (0.0f32, 0.0f32);
                    for r in 0..rank {
                        ks += bk[r * dh + d] * ak[i * rank + r];
                        vs += bv[r * dh + d] * av[i * rank + r];
                    }
                    k[i * dh + d] = ks / rank as f32;
                    v[i * dh + d] = vs / rank as f32;
                }
            }
            (k, v)
        };
        let (k0_0, v0_0) = raw_kv(&x0);
        let (k0_1, v0_1) = raw_kv(&x1);
        let gates = |x: &[f32]| {
            (
                matvec2(&g, &format!("{p}attn_shift_k.weight"), x).unwrap(),
                matvec2(&g, &format!("{p}attn_shift_v.weight"), x).unwrap(),
            )
        };
        let (sk0, sv0) = gates(&x0);
        let (sk1, sv1) = gates(&x1);

        // Reconstruct the effective (shifted, normalized) K/V of each cell.
        let zero = vec![0.0f32; kv];
        let mut kcells: Vec<Vec<f32>> = Vec::new();
        let mut vcells: Vec<Vec<f32>> = Vec::new();
        for c in 0..2 {
            let (cur_k, cur_v) = if c == 0 {
                (&k0_0, &v0_0)
            } else {
                (&k0_1, &v0_1)
            };
            let (prev_k, prev_v) = if c == 0 {
                (&zero, &zero)
            } else {
                (&k0_0, &v0_0)
            };
            let (sk, sv) = if c == 0 { (&sk0, &sv0) } else { (&sk1, &sv1) };
            let pmask = token_shift_mask(c);
            let mut kc = vec![0.0f32; kv];
            let mut vc = vec![0.0f32; kv];
            for i in 0..hn {
                let ak = sigmoid(sk[i]) * pmask;
                let av = sigmoid(sv[i]) * pmask;
                let base = i * dh;
                let mut ss = 0.0f32;
                for d in 0..dh {
                    let k = ak * prev_k[base + d] + (1.0 - ak) * cur_k[base + d];
                    kc[base + d] = k;
                    ss += k * k;
                    vc[base + d] = av * prev_v[base + d] + (1.0 - av) * cur_v[base + d];
                }
                let rs = rms_inv(ss, dh, cfg.eps);
                for d in 0..dh {
                    kc[base + d] *= rs;
                }
            }
            kcells.push(kc);
            vcells.push(vc);
        }

        // Factored path folds attn_k_norm into Q (q·(k*kn) == (q*kn)·k).
        let q = matvec2(&g, &format!("{p}attn_q.weight"), &x1).unwrap();
        let q_norm = f32_vec(&g, &format!("{p}attn_q_norm.weight")).unwrap();
        let k_norm = f32_vec(&g, &format!("{p}attn_k_norm.weight")).unwrap();
        let scaler = f32_vec(&g, &format!("{p}attn_softmax_scaler")).unwrap();
        let lp = (2.0f32).ln();
        let mut qs = vec![0.0f32; h * dh];
        for head in 0..h {
            let base = head * dh;
            let ss: f32 = q[base..base + dh].iter().map(|v| v * v).sum();
            let rs = rms_inv(ss, dh, cfg.eps);
            for d in 0..dh {
                qs[base + d] = ((q[base + d] * rs) * q_norm[d]) * lp * scaler[head] * k_norm[d];
            }
        }

        let mut attn = vec![0.0f32; h * dh];
        for head in 0..h {
            let base = head * dh;
            let kbase = (head / group) * dh;
            let scores: Vec<f32> = kcells
                .iter()
                .map(|kc| {
                    let s: f32 = (0..dh).map(|d| qs[base + d] * kc[kbase + d]).sum();
                    softcap(s / dh as f32, cfg.softcap)
                })
                .collect();
            let probs = softmax(&scores);
            for (c, &w) in probs.iter().enumerate() {
                for d in 0..dh {
                    attn[base + d] += w * vcells[c][kbase + d];
                }
            }
        }

        let el = matvec2(&g, &format!("{p}attn_lambda.weight"), &x1).unwrap();
        let gt = matvec2(&g, &format!("{p}attn_gate.weight"), &x1).unwrap();
        let mut y = vec![0.0f32; cfg.attn_n_signal * dh];
        for i in 0..hn {
            let lam = sigmoid(el[i]);
            for j in 0..snr {
                let sig = (i * group + j) * dh;
                let noi = (i * group + snr) * dh;
                let ybase = (i * snr + j) * dh;
                for d in 0..dh {
                    y[ybase + d] = differential_combine(attn[sig + d], attn[noi + d], lam)
                        * stable_silu(gt[ybase + d] + cfg.gate_bias);
                }
            }
        }
        let want = matvec2(&g, &format!("{p}attn_output.weight"), &y).unwrap();
        let mut max_err = 0.0f32;
        for (a, b) in got.iter().zip(&want) {
            max_err = max_err.max((a - b).abs());
            assert!(
                (a - b).abs() <= 1e-4 * b.abs().max(1.0),
                "pos1 factored reference: got {a}, want {b}"
            );
        }
        eprintln!("pos1 factored reference max abs diff: {max_err:e}");
    }
}
