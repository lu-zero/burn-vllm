//! GDP delta-product mixer (C3 owner): conv1d, softplus decay, beta and three
//! Householder factors, 24 QK heads x 128 / 24 V heads x 64, Mamba2 output gate.
//!
//! The public shape is frozen by `super`; C3 adds the weight fields and the
//! recurrence here. The numeric contract is `docs/kernel-specs.md` §7.4.
//!
//! Layout readings (no oracle exists for this model):
//! - key/value factors are stored head-major, factor-minor, `[h][i][:]`, which
//!   matches the documented `w_beta[3h + i]` row order;
//! - the recurrent state stores `S^T`, one independent row of `qk_dim` per
//!   `(value head, value index)`, so the three factors apply per row in
//!   ascending `i` and rows never read each other.

use anyhow::{Result, ensure};
use rayon::prelude::*;

use super::NemoConfig;

/// L2-normalization floor of the delta factors (`1e-6`, §7.4).
const DELTA_EPS: f32 = 1e-6;

/// GDP mixer weights for one block.
///
/// Shapes are relative to [`NemoConfig`]; `hh = gdp_householder`,
/// `nk = gdp_qk_heads`, `nh = gdp_v_heads`, `dk = gdp_qk_dim`, `dv = gdp_v_dim`.
/// The large projections are [`Rows4`] (four-row interleaved, a permutation of
/// row-major); the small ones are row-major `[rows, cols]`.
#[derive(Debug, Default, Clone)]
pub struct GdpW {
    /// `wq`: `[nk * dk, dim]`.
    pub wq: Proj,
    /// `wk`: `[hh * nk * dk, dim]`, factor `(h, i)` at rows `(h * hh + i) * dk`.
    pub wk: Proj,
    /// `wv`: `[hh * nh * dv, dim]`, factor `(h, i)` at rows `(h * hh + i) * dv`.
    pub wv: Proj,
    /// `q_conv1d`: `[nk * dk, kernel]`, channel `c` taps at `c * kernel`.
    pub conv_q: Vec<f32>,
    /// `k_conv1d`: `[hh * nk * dk, kernel]`.
    pub conv_k: Vec<f32>,
    /// `v_conv1d`: `[hh * nh * dv, kernel]`.
    pub conv_v: Vec<f32>,
    /// `w_decay`: `[nh, dim]`.
    pub w_decay: Vec<f32>,
    /// `A_log`: `[nh]`.
    pub a_log: Vec<f32>,
    /// `dt_bias`: `[nh]`.
    pub dt_bias: Vec<f32>,
    /// `w_beta`: `[hh * nh, dim]`, row `h * hh + i`.
    pub w_beta: Vec<f32>,
    /// `o_norm`: `[nh * dv]`.
    pub o_norm: Vec<f32>,
    /// `wo_gate`: `[nh * dv, dim]`.
    pub wo_gate: Proj,
    /// `wo`: `[dim, nh * dv]`.
    pub wo: Proj,
}

/// GDP recurrent state.
///
/// `ssm` is `[nh][dv][dk]` (see the module note on the `S^T` layout); `conv` is
/// the `kernel - 1` deep history of the three convolution streams,
/// concatenated `[q | k | v]` and oldest-first within each stream.
#[derive(Debug, Default, Clone)]
pub struct GdpState {
    /// Recurrent SSM state.
    pub ssm: Vec<f32>,
    /// Short-convolution ring buffer (kernel 4).
    pub conv: Vec<f32>,
}

/// One GDP mixer applied to `x` (`[dim]`), advancing `st`.
pub fn forward(cfg: &NemoConfig, w: &GdpW, x: &[f32], st: &mut GdpState) -> Result<Vec<f32>> {
    ensure!(cfg.dim > 0, "nemochonk: GDP needs a non-zero dim");
    ensure!(
        x.len() == cfg.dim,
        "nemochonk: GDP input has {} values, expected {}",
        x.len(),
        cfg.dim
    );
    // q, k, v and the gate all read the same activation: one dispatch.
    let [q, k, v, gate] = Proj::matvec_multi([&w.wq, &w.wk, &w.wv, &w.wo_gate], x);
    let mut o = forward_state(cfg, w, x, q, k, v, st)?;
    gate_and_norm(cfg, w, &mut o, &gate);
    Ok(w.wo.matvec(&o))
}

/// `T` independent GDP mixers over one shared state, in token order.
///
/// The per-token glue (convolution, decay/beta, head norms, output gate) is
/// independent across tokens and runs as flat pool dispatches over all `T`
/// tokens at once; only the delta-product recurrence is sequential in the
/// token dimension, and it runs as one dispatch: every participant owns a
/// block of state rows and walks the tokens in order, since a row's update
/// depends only on its own state and the per-token read-only vectors. Every
/// per-row operation keeps [`forward_state`]'s exact order.
pub fn forward_batch<const T: usize>(
    cfg: &NemoConfig,
    w: &GdpW,
    xs: &[&[f32]; T],
    st: &mut GdpState,
) -> Result<[Vec<f32>; T]> {
    let d = gdp_dims(cfg, w, st, cfg.dim)?;
    for x in xs {
        ensure!(
            x.len() == cfg.dim,
            "nemochonk: GDP input has {} values, expected {}",
            x.len(),
            cfg.dim
        );
    }
    let GdpDims {
        dim,
        nk,
        nh,
        dk,
        dv,
        hh,
        kernel,
        qw,
        kw,
        vw,
        ow,
        hist,
    } = d;

    // q, k, v and the gate all read the same activations: one dispatch.
    let [q, k, v, gates] = Proj::matvec_tokens_multi([&w.wq, &w.wk, &w.wv, &w.wo_gate], xs);

    let mut arena = crate::core::arena::F32Arena::take();
    let per = nh + hh * nh;
    let kh = hh * nk;
    let mut parts = arena.split(&[
        T * qw,                  // q conv output
        T * kw,                  // k conv output
        T * vw,                  // v conv output
        T * per,                 // decay then beta, token-major
        T * (kh + nk) * dk,      // khat then qhat, token-major
        (st.ssm.len() / dk) * T, // recurrence output, row-major transposed
        T * ow,                  // gated and normalized output, token-major
    ]);
    let os_flat = parts.pop().unwrap();
    let ot = parts.pop().unwrap();
    let kq = parts.pop().unwrap();
    let db = parts.pop().unwrap();
    let v_out = parts.pop().unwrap();
    let k_out = parts.pop().unwrap();
    let q_out = parts.pop().unwrap();

    // Convolution: every (token, channel) is independent given the history,
    // so the whole group runs as one dispatch per stream and the history is
    // advanced once at the end instead of once per token.
    crate::core::stage("gdp.conv", || {
        let (q_hist, rest) = st.conv.split_at_mut(hist * qw);
        let (k_hist, v_hist) = rest.split_at_mut(hist * kw);
        conv_batch::<T>(q_hist, &w.conv_q, &q, q_out, kernel);
        conv_batch::<T>(k_hist, &w.conv_k, &k, k_out, kernel);
        conv_batch::<T>(v_hist, &w.conv_v, &v, v_out, kernel);
    });

    // decay (nh per token) then beta (hh * nh per token): one flat task space.
    crate::core::stage("gdp.decay", || {
        crate::core::for_each_row_mut(db, |i, out| {
            let (t, r) = (i / per, i % per);
            if r < nh {
                let h = r;
                let z = dot(&w.w_decay[h * dim..(h + 1) * dim], xs[t]) + w.dt_bias[h];
                *out = (-(w.a_log[h].exp()) * softplus(z)).exp();
            } else {
                let r = r - nh;
                *out = sigmoid(dot(&w.w_beta[r * dim..(r + 1) * dim], xs[t]));
            }
        });
    });

    // Head norms: khat for every (token, factor), qhat for every (token, head).
    crate::core::stage("gdp.heads_norm", || {
        crate::core::for_each_chunk_mut(kq, dk, |g, out| {
            let (t, r) = (g / (kh + nk), g % (kh + nk));
            let src = if r < kh {
                &k_out[t * kw + r * dk..][..dk]
            } else {
                &q_out[t * qw + (r - kh) * dk..][..dk]
            };
            let n2: f32 = src.iter().map(|x| x * x).sum();
            let inv = 1.0 / (n2 + DELTA_EPS).sqrt();
            // The query read-out carries the dk^-1/2 scale (#127).
            let q_scale = if r < kh {
                1.0
            } else {
                (dk as f32).sqrt().recip()
            };
            for (o, &x) in out.iter_mut().zip(src) {
                *o = x * inv * q_scale;
            }
        });
    });

    // Recurrence: one dispatch, token loop inside a participant's row block.
    const ROWS: usize = 8;
    crate::core::stage("gdp.recur", || {
        let mut pairs: Vec<(&mut [f32], &mut [f32])> = st
            .ssm
            .chunks_mut(ROWS * dk)
            .zip(ot.chunks_mut(ROWS * T))
            .collect();
        crate::core::for_each_row_mut(&mut pairs, |g, (s8, o8)| {
            let rem = (s8.len() / dk).min(ROWS);
            let mut hs = [0usize; ROWS];
            let mut khs = [0usize; ROWS];
            let mut es = [0usize; ROWS];
            for r in 0..rem {
                let row = g * ROWS + r;
                hs[r] = row / dv;
                khs[r] = (row / dv) % nk;
                es[r] = row % dv;
            }
            for t in 0..T {
                for r in 0..rem {
                    let dcy = db[t * per + hs[r]];
                    for j in 0..dk {
                        s8[r * dk + j] *= dcy;
                    }
                }
                for i in 0..hh {
                    let mut a = [0.0f32; ROWS];
                    for j in 0..dk {
                        for r in 0..rem {
                            let kv = kq[(t * (kh + nk) + khs[r] * hh + i) * dk + j];
                            a[r] = s8[r * dk + j].mul_add(kv, a[r]);
                        }
                    }
                    let mut coeff = [0.0f32; ROWS];
                    for r in 0..rem {
                        let f = hs[r] * hh + i;
                        coeff[r] = db[t * per + nh + f] * (v_out[t * vw + f * dv + es[r]] - a[r]);
                    }
                    for j in 0..dk {
                        for r in 0..rem {
                            let kv = kq[(t * (kh + nk) + khs[r] * hh + i) * dk + j];
                            s8[r * dk + j] = kv.mul_add(coeff[r], s8[r * dk + j]);
                        }
                    }
                }
                for r in 0..rem {
                    let mut a = 0.0f32;
                    for j in 0..dk {
                        let qv = kq[(t * (kh + nk) + kh + khs[r]) * dk + j];
                        a = s8[r * dk + j].mul_add(qv, a);
                    }
                    o8[r * T + t] = a;
                }
            }
        });
    });

    // Output gate and per-head norm: the gate multiplies before the norm
    // statistic is taken (#127), then the norm and head weight apply.
    crate::core::stage("gdp.gate", || {
        crate::core::for_each_row_mut(ot, |idx, v| {
            *v *= silu(gates[idx % T][idx / T]);
        });
        crate::core::for_each_row_mut(os_flat, |idx, out| {
            let (t, he) = (idx / ow, idx % ow);
            let h = he / dv;
            let e = he % dv;
            let mut ss = 0.0f32;
            for e2 in 0..dv {
                let val = ot[(h * dv + e2) * T + t];
                ss += val * val;
            }
            let scale = 1.0 / (ss / dv as f32 + cfg.norm_eps).sqrt();
            *out = ot[(h * dv + e) * T + t] * scale * w.o_norm[h * dv + e];
        });
    });

    let refs: [&[f32]; T] = std::array::from_fn(|t| &os_flat[t * ow..(t + 1) * ow]);
    Ok(crate::core::stage("gdp.wo", || w.wo.matvec_tokens(&refs)))
}

/// Causal depthwise convolution of `T` tokens for one stream, written to the
/// flat `[T][width]` output; the history advances by `T` tokens once.
fn conv_batch<const T: usize>(
    hist: &mut [f32],
    w: &[f32],
    xs: &[Vec<f32>],
    out: &mut [f32],
    kernel: usize,
) {
    let width = xs[0].len();
    let taps = kernel - 1;
    // A chunk never spans two tokens.
    let chunk = if width % 128 == 0 { 128 } else { width };
    crate::core::for_each_chunk_mut(out, chunk, |g, block| {
        let base = g * chunk;
        let t = base / width;
        let c0 = base % width;
        for (j, o) in block.iter_mut().enumerate() {
            let c = c0 + j;
            let mut acc = 0.0f32;
            for tt in 0..taps {
                // hist[tt] is x_{t - taps + tt}: oldest first.
                let idx = t as isize + tt as isize - taps as isize;
                let val = if idx >= 0 {
                    xs[idx as usize][c]
                } else {
                    hist[(t + tt) * width + c]
                };
                acc = val.mul_add(w[c * kernel + tt], acc);
            }
            *o = silu(xs[t][c].mul_add(w[c * kernel + taps], acc));
        }
    });
    // hist[tt] = x_{T - taps + tt}; older entries shift down. Ascending tt is
    // safe in place: new[tt] reads old[T + tt] > tt, which is never written.
    for tt in 0..taps {
        let idx = T as isize - taps as isize + tt as isize;
        if idx >= 0 {
            hist[tt * width..(tt + 1) * width].copy_from_slice(&xs[idx as usize]);
        } else {
            hist.copy_within((T + tt) * width..(T + tt + 1) * width, tt * width);
        }
    }
}

/// Shapes of one GDP mixer, shared by the single-token and grouped paths.
struct GdpDims {
    dim: usize,
    nk: usize,
    nh: usize,
    dk: usize,
    dv: usize,
    hh: usize,
    kernel: usize,
    qw: usize,
    kw: usize,
    vw: usize,
    ow: usize,
    hist: usize,
}

/// Validates the GDP weights and state for an input of `x_len` values, sizing
/// the state buffers on first use.
fn gdp_dims(cfg: &NemoConfig, w: &GdpW, st: &mut GdpState, x_len: usize) -> Result<GdpDims> {
    let dim = cfg.dim;
    let nk = cfg.gdp_qk_heads;
    let nh = cfg.gdp_v_heads;
    let dk = cfg.gdp_qk_dim;
    let dv = cfg.gdp_v_dim;
    let hh = cfg.gdp_householder;
    let kernel = cfg.gdp_conv_kernel;
    ensure!(
        dim > 0 && nk > 0 && nh > 0 && dk > 0 && dv > 0 && hh > 0 && kernel > 0,
        "nemochonk: GDP needs non-zero dim, heads, head dims, householder and conv kernel"
    );
    ensure!(
        x_len == dim,
        "nemochonk: GDP input has {x_len} values, expected {dim}"
    );
    ensure!(
        nh % nk == 0,
        "nemochonk: GDP has {nh} value heads, not a multiple of {nk} qk heads"
    );

    let qw = nk * dk;
    let kw = hh * nk * dk;
    let vw = hh * nh * dv;
    let ow = nh * dv;

    expect_len("wq", w.wq.len(), qw * dim)?;
    expect_len("wk", w.wk.len(), kw * dim)?;
    expect_len("wv", w.wv.len(), vw * dim)?;
    expect_len("q_conv1d", w.conv_q.len(), qw * kernel)?;
    expect_len("k_conv1d", w.conv_k.len(), kw * kernel)?;
    expect_len("v_conv1d", w.conv_v.len(), vw * kernel)?;
    expect_len("w_decay", w.w_decay.len(), nh * dim)?;
    expect_len("A_log", w.a_log.len(), nh)?;
    expect_len("dt_bias", w.dt_bias.len(), nh)?;
    expect_len("w_beta", w.w_beta.len(), hh * nh * dim)?;
    expect_len("o_norm", w.o_norm.len(), ow)?;
    expect_len("wo_gate", w.wo_gate.len(), ow * dim)?;
    expect_len("wo", w.wo.len(), dim * ow)?;

    let ssm_len = nh * dv * dk;
    let hist = kernel - 1;
    let conv_len = hist * (qw + kw + vw);
    if st.ssm.is_empty() {
        st.ssm = vec![0.0; ssm_len];
    }
    if st.conv.is_empty() {
        st.conv = vec![0.0; conv_len];
    }
    ensure!(
        st.ssm.len() == ssm_len,
        "nemochonk: GDP ssm state has {} values, expected {ssm_len}",
        st.ssm.len()
    );
    ensure!(
        st.conv.len() == conv_len,
        "nemochonk: GDP conv state has {} values, expected {conv_len}",
        st.conv.len()
    );
    Ok(GdpDims {
        dim,
        nk,
        nh,
        dk,
        dv,
        hh,
        kernel,
        qw,
        kw,
        vw,
        ow,
        hist,
    })
}

/// The stateful half of a GDP mixer: convolution history, decay/beta and the
/// delta-product recurrence, from the projected q/k/v. Returns the value-mix
/// vector before the output gate.
fn forward_state(
    cfg: &NemoConfig,
    w: &GdpW,
    x: &[f32],
    q_raw: Vec<f32>,
    k_raw: Vec<f32>,
    v_raw: Vec<f32>,
    st: &mut GdpState,
) -> Result<Vec<f32>> {
    let d = gdp_dims(cfg, w, st, x.len())?;
    let GdpDims {
        dim,
        nk,
        nh,
        dk,
        dv,
        hh,
        kernel,
        qw,
        kw,
        vw,
        ow,
        hist,
    } = d;

    let (q, k, v) = crate::core::stage("gdp.conv", || {
        let (q_hist, rest) = st.conv.split_at_mut(hist * qw);
        let (k_hist, v_hist) = rest.split_at_mut(hist * kw);
        (
            conv_stream(q_hist, &w.conv_q, &q_raw, kernel),
            conv_stream(k_hist, &w.conv_k, &k_raw, kernel),
            conv_stream(v_hist, &w.conv_v, &v_raw, kernel),
        )
    });

    let decay: Vec<f32> = crate::core::stage("gdp.decay", || {
        (0..nh)
            .map(|h| {
                let z = dot(&w.w_decay[h * dim..(h + 1) * dim], x) + w.dt_bias[h];
                (-(w.a_log[h].exp()) * softplus(z)).exp()
            })
            .collect()
    });
    let beta: Vec<f32> = crate::core::stage("gdp.beta", || {
        (0..hh * nh)
            .map(|r| sigmoid(dot(&w.w_beta[r * dim..(r + 1) * dim], x)))
            .collect()
    });
    let (khat, qhat) = crate::core::stage("gdp.heads_norm", || {
        let khat: Vec<f32> = (0..hh * nk)
            .flat_map(|f| l2_normalize(&k[f * dk..(f + 1) * dk], DELTA_EPS))
            .collect();
        let q_scale = (dk as f32).sqrt().recip();
        let qhat: Vec<f32> = (0..nk)
            .flat_map(|h| l2_normalize(&q[h * dk..(h + 1) * dk], DELTA_EPS))
            .map(|v| v * q_scale)
            .collect();
        (khat, qhat)
    });

    // Every `(head, value index)` row is independent: decay, the three factors
    // in ascending order, then the query read-out. Eight rows run interleaved
    // so one row's fma latency is hidden by the other seven; each row keeps
    // its exact operation order, so the result is bit-identical.
    const ROWS: usize = 8;
    let mut o: Vec<f32> = vec![0.0; st.ssm.len() / dk];
    crate::core::stage("gdp.recur", || {
        st.ssm
            .par_chunks_mut(ROWS * dk)
            .enumerate()
            .map(|(g, s8)| {
                let mut out = [0.0f32; ROWS];
                if s8.len() < ROWS * dk {
                    // Sub-tile tail (small test configs): one row at a time.
                    for (r, out_r) in out.iter_mut().enumerate() {
                        let Some(s) = s8.get_mut(r * dk..(r + 1) * dk) else {
                            break;
                        };
                        let row = g * ROWS + r;
                        let h = row / dv;
                        let e = row % dv;
                        let kh = h % nk;
                        for sv in s.iter_mut() {
                            *sv *= decay[h];
                        }
                        for i in 0..hh {
                            let f = kh * hh + i;
                            delta_update_row(
                                s,
                                &khat[f * dk..(f + 1) * dk],
                                beta[h * hh + i],
                                v[(h * hh + i) * dv + e],
                            );
                        }
                        *out_r = dot(s, &qhat[kh * dk..(kh + 1) * dk]);
                    }
                    return out;
                }
                let mut rest = s8;
                let (s0, rest) = rest.split_at_mut(dk);
                let (s1, rest) = rest.split_at_mut(dk);
                let (s2, rest) = rest.split_at_mut(dk);
                let (s3, rest) = rest.split_at_mut(dk);
                let (s4, rest) = rest.split_at_mut(dk);
                let (s5, rest) = rest.split_at_mut(dk);
                let (s6, rest) = rest.split_at_mut(dk);
                let (s7, _) = rest.split_at_mut(dk);
                let mut rows: [&mut [f32]; ROWS] = [s0, s1, s2, s3, s4, s5, s6, s7];
                let mut hs = [0usize; ROWS];
                let mut khs = [0usize; ROWS];
                let mut es = [0usize; ROWS];
                for r in 0..ROWS {
                    let row = g * ROWS + r;
                    hs[r] = row / dv;
                    khs[r] = (row / dv) % nk;
                    es[r] = row % dv;
                }
                for r in 0..ROWS {
                    let dcy = decay[hs[r]];
                    for sv in rows[r].iter_mut() {
                        *sv *= dcy;
                    }
                }
                for i in 0..hh {
                    let k: [&[f32]; ROWS] = std::array::from_fn(|r| {
                        let f = khs[r] * hh + i;
                        &khat[f * dk..(f + 1) * dk]
                    });
                    let mut a = [0.0f32; ROWS];
                    for j in 0..dk {
                        for (r, ar) in a.iter_mut().enumerate() {
                            *ar = rows[r][j].mul_add(k[r][j], *ar);
                        }
                    }
                    let coeff: [f32; ROWS] = std::array::from_fn(|r| {
                        beta[hs[r] * hh + i] * (v[(hs[r] * hh + i) * dv + es[r]] - a[r])
                    });
                    for j in 0..dk {
                        for (r, row) in rows.iter_mut().enumerate() {
                            row[j] = k[r][j].mul_add(coeff[r], row[j]);
                        }
                    }
                }
                let q: [&[f32]; ROWS] =
                    std::array::from_fn(|r| &qhat[khs[r] * dk..(khs[r] + 1) * dk]);
                let mut a = [0.0f32; ROWS];
                for j in 0..dk {
                    for (r, ar) in a.iter_mut().enumerate() {
                        *ar = rows[r][j].mul_add(q[r][j], *ar);
                    }
                }
                a
            })
            .collect::<Vec<[f32; ROWS]>>()
            .into_iter()
            .flatten()
            .take(o.len())
            .enumerate()
            .for_each(|(i, x)| o[i] = x);
    });
    Ok(o)
}

/// The output half of a GDP mixer: SiLU gate, then per-head RMS norm and
/// head weight — gate first, since it changes the norm statistic.
fn gate_and_norm(cfg: &NemoConfig, w: &GdpW, o: &mut [f32], gate: &[f32]) {
    let nh = cfg.gdp_v_heads;
    let dv = cfg.gdp_v_dim;
    for (v, g) in o.iter_mut().zip(gate) {
        *v *= silu(*g);
    }
    let eps = cfg.norm_eps;
    for h in 0..nh {
        let row = &mut o[h * dv..(h + 1) * dv];
        let scale = rms_scale(row, eps);
        for (v, n) in row.iter_mut().zip(&w.o_norm[h * dv..(h + 1) * dv]) {
            *v = *v * scale * n;
        }
    }
}

/// One generalized Householder factor on a state row:
/// `row <- row (I - beta k k^T) + beta v k^T = row + beta (v - row . k) k`.
#[inline]
fn delta_update_row(row: &mut [f32], khat: &[f32], beta: f32, v: f32) {
    let coeff = beta * (v - dot(row, khat));
    for (r, k) in row.iter_mut().zip(khat) {
        *r = k.mul_add(coeff, *r);
    }
}

/// Causal depthwise convolution (kernel `kernel`) followed by SiLU, updating
/// the oldest-first history.
fn conv_stream(hist: &mut [f32], w: &[f32], x: &[f32], kernel: usize) -> Vec<f32> {
    let width = x.len();
    let taps = kernel - 1;
    let mut out = vec![0.0f32; width];
    for (c, o) in out.iter_mut().enumerate() {
        let mut acc = 0.0f32;
        for t in 0..taps {
            acc = hist[t * width + c].mul_add(w[c * kernel + t], acc);
        }
        acc = x[c].mul_add(w[c * kernel + taps], acc);
        *o = silu(acc);
    }
    if taps > 0 {
        hist.copy_within(width.., 0);
        hist[(taps - 1) * width..].copy_from_slice(x);
    }
    out
}

/// Four-row-interleaved f32 matrix.
///
/// Element `(4g + r, j)` lives at `data[(g * cols + j) * 4 + r]`: the four rows
/// of a group are one NEON lane vector, so a dot runs four rows per FMA while
/// every row keeps its own ascending accumulator. Rows past the end are zero
/// padded. It is a pure permutation of a row-major matrix.
#[derive(Debug, Default, Clone, PartialEq)]
pub struct Rows4 {
    rows: usize,
    cols: usize,
    data: Vec<f32>,
}

impl Rows4 {
    /// Interleaves a row-major `[rows, cols]` matrix.
    pub fn from_rows(rows: usize, cols: usize, data: Vec<f32>) -> Self {
        assert_eq!(
            data.len(),
            rows * cols,
            "nemochonk: Rows4 needs rows * cols values"
        );
        let groups = rows.div_ceil(4);
        let mut out = vec![0.0f32; groups * cols * 4];
        for r in 0..rows {
            for j in 0..cols {
                out[((r / 4) * cols + j) * 4 + r % 4] = data[r * cols + j];
            }
        }
        Self {
            rows,
            cols,
            data: out,
        }
    }

    pub fn rows(&self) -> usize {
        self.rows
    }

    pub fn cols(&self) -> usize {
        self.cols
    }

    pub fn len(&self) -> usize {
        self.rows * self.cols
    }

    pub fn is_empty(&self) -> bool {
        self.rows == 0 || self.cols == 0
    }

    pub fn fill(&mut self, v: f32) {
        self.data.fill(v);
    }

    /// Row-major copy (reference and tests).
    pub fn to_rows(&self) -> Vec<f32> {
        let mut out = vec![0.0f32; self.rows * self.cols];
        for r in 0..self.rows {
            for j in 0..self.cols {
                out[r * self.cols + j] = self.data[((r / 4) * self.cols + j) * 4 + r % 4];
            }
        }
        out
    }

    fn group(&self, g: usize) -> &[f32] {
        &self.data[g * self.cols * 4..][..self.cols * 4]
    }
}

/// How a packed projection is dotted.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum PackedMode {
    /// Quantized-activation kernels (`NEMO_PACKED=1`): fast, approximate.
    Q8,
    /// Dequantize each row on the fly, then the exact ascending dot
    /// (`NEMO_PACKED=exact`): bit-identical to the f32 path.
    Exact,
}

/// Whether dense GDP projections stay in their GGUF block encoding, and how
/// they are dotted. Unset/`0` keeps the f32 path.
pub fn packed_mode() -> Option<PackedMode> {
    static MODE: std::sync::OnceLock<Option<PackedMode>> = std::sync::OnceLock::new();
    *MODE.get_or_init(|| match std::env::var("NEMO_PACKED").as_deref() {
        Ok("1") => Some(PackedMode::Q8),
        Ok("exact") => Some(PackedMode::Exact),
        _ => None,
    })
}

pub fn packed_enabled() -> bool {
    packed_mode().is_some()
}

/// Which dense projection families stay packed when `NEMO_PACKED` is set,
/// from `NEMO_PACKED_SCOPE`: `gdp` (default), `attn` (GDP + attention) or
/// `ffn`/`all` (GDP + attention + dense FFN and shared expert).
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct PackedScope {
    pub gdp: bool,
    pub attn: bool,
    pub ffn: bool,
}

/// Whether packed rows use the Q8_K activation kernels
/// (`NEMO_PACKED_Q8K=1`): one weight row decoded once for every token of a
/// group instead of one quantized dot per token.
pub fn packed_q8k() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var("NEMO_PACKED_Q8K").as_deref() == Ok("1"))
}

/// Whether a GGML type has a Q8_K multi-token row kernel here.
pub(crate) fn has_q8k_kernel(ty: crate::quant::GgmlType) -> bool {
    matches!(
        ty,
        crate::quant::GgmlType::Q4K | crate::quant::GgmlType::Q5K | crate::quant::GgmlType::Q6K
    )
}

/// One K-quant weight row against `n` token-major Q8_K activation runs.
pub(crate) fn kquant_row_multi(
    ty: crate::quant::GgmlType,
    row: &[u8],
    q: &[crate::q8k::Q8K],
    n: usize,
    out: &mut [f32],
    scratch: &mut [f32],
) {
    let r = match ty {
        crate::quant::GgmlType::Q4K => crate::q8k::dot_q4_k_q8_k_row_multi(row, q, n, out, scratch),
        crate::quant::GgmlType::Q5K => crate::q8k::dot_q5_k_q8_k_row_multi(row, q, n, out, scratch),
        crate::quant::GgmlType::Q6K => crate::q8k::dot_q6_k_q8_k_row_multi(row, q, n, out, scratch),
        _ => unreachable!("no Q8_K row kernel for this type"),
    };
    r.expect("K-quant multi row");
}

/// Token-major Q8_K blocks of a group of activations, or `None` when the Q8_K
/// kernels are off.
pub(crate) fn q8k_blocks<const T: usize>(xs: &[&[f32]; T]) -> Option<Vec<crate::q8k::Q8K>> {
    if !packed_q8k() {
        return None;
    }
    let flat: Vec<f32> = xs.iter().flat_map(|x| x.iter().copied()).collect();
    Some(crate::q8k::quantize_q8_k_blocks(&flat).expect("K-quant row width"))
}

pub fn packed_scope() -> PackedScope {
    static SCOPE: std::sync::OnceLock<PackedScope> = std::sync::OnceLock::new();
    *SCOPE.get_or_init(|| {
        if packed_mode().is_none() {
            return PackedScope::default();
        }
        match std::env::var("NEMO_PACKED_SCOPE").as_deref() {
            Ok("attn") => PackedScope {
                gdp: true,
                attn: true,
                ffn: false,
            },
            Ok("ffn") | Ok("all") => PackedScope {
                gdp: true,
                attn: true,
                ffn: true,
            },
            _ => PackedScope {
                gdp: true,
                attn: false,
                ffn: false,
            },
        }
    })
}

/// One large GDP projection: exact f32 rows, or the checkpoint's packed GGML
/// blocks.
#[derive(Debug, Clone, PartialEq)]
pub enum Proj {
    F32(Rows4),
    Packed(PackedW),
}

impl Default for Proj {
    fn default() -> Self {
        Self::F32(Rows4::default())
    }
}

/// A dense projection kept in its GGML block encoding, with the activation
/// quantized per call.
#[derive(Debug, Clone, PartialEq)]
pub struct PackedW {
    ty: crate::quant::GgmlType,
    data: Vec<u8>,
    rows: usize,
    cols: usize,
    mode: PackedMode,
}

impl PackedW {
    pub fn new(
        ty: crate::quant::GgmlType,
        data: Vec<u8>,
        rows: usize,
        cols: usize,
        mode: PackedMode,
    ) -> Self {
        Self {
            ty,
            data,
            rows,
            cols,
            mode,
        }
    }

    /// Dequantizes rows `4g..4g + 4` into `scratch`, interleaved four rows at a
    /// time (`scratch[j * 4 + r]`), the layout the f32 kernels read. The tail
    /// of `scratch` is the row-major dequant buffer.
    fn dequant_group(&self, g: usize, scratch: &mut [f32]) {
        let inter = 4 * self.cols;
        let (dst, tmp) = scratch.split_at_mut(inter);
        for r in 0..4 {
            let row = g * 4 + r;
            if row >= self.rows {
                break;
            }
            let out = &mut tmp[..self.cols];
            lm_loader::ggml::dequant(self.ty, self.row(row), out).expect("packed row dequantizes");
            for (j, &v) in out.iter().enumerate() {
                dst[j * 4 + r] = v;
            }
        }
    }

    pub(crate) fn rows(&self) -> usize {
        self.rows
    }

    pub(crate) fn cols(&self) -> usize {
        self.cols
    }

    pub(crate) fn mode(&self) -> PackedMode {
        self.mode
    }

    pub(crate) fn ty(&self) -> crate::quant::GgmlType {
        self.ty
    }

    fn row_bytes(&self) -> usize {
        self.data.len() / self.rows
    }

    pub(crate) fn row(&self, r: usize) -> &[u8] {
        &self.data[r * self.row_bytes()..][..self.row_bytes()]
    }

    /// Encoded rows from `r` to the end.
    pub(crate) fn rows_from(&self, r: usize) -> &[u8] {
        &self.data[r * self.row_bytes()..]
    }

    /// One row against a pre-quantized activation.
    pub(crate) fn q8_row(&self, r: usize, qx: &crate::cpu_moe::QuantX, x: &[f32]) -> f32 {
        crate::cpu_moe::dot_q8(self.ty, self.row(r), qx, x)
    }

    /// One row dequantized into `out` (the exact path).
    pub(crate) fn dequant_row(&self, r: usize, out: &mut [f32]) {
        lm_loader::ggml::dequant(self.ty, self.row(r), &mut out[..self.cols])
            .expect("packed row dequantizes");
    }

    /// Reorders row blocks `[i][h]` into `[h][i]`, the inverse of the
    /// converter's head-major layout.
    pub fn permute_blocks(&self, rows_per_head: usize, heads: usize, hh: usize) -> Self {
        let block = rows_per_head * self.row_bytes();
        let mut data = vec![0u8; self.data.len()];
        for i in 0..hh {
            for h in 0..heads {
                let src = (i * heads + h) * block;
                let dst = (h * hh + i) * block;
                data[dst..dst + block].copy_from_slice(&self.data[src..src + block]);
            }
        }
        Self {
            data,
            ..self.clone()
        }
    }
}

impl Proj {
    pub fn rows(&self) -> usize {
        match self {
            Proj::F32(w) => w.rows(),
            Proj::Packed(w) => w.rows,
        }
    }

    pub fn cols(&self) -> usize {
        match self {
            Proj::F32(w) => w.cols(),
            Proj::Packed(w) => w.cols,
        }
    }

    pub fn len(&self) -> usize {
        self.rows() * self.cols()
    }

    pub fn is_empty(&self) -> bool {
        self.rows() == 0 || self.cols() == 0
    }

    /// Row-major copy (reference and tests).
    pub fn to_rows(&self) -> Vec<f32> {
        match self {
            Proj::F32(w) => w.to_rows(),
            Proj::Packed(p) => (0..p.rows)
                .flat_map(|r| {
                    lm_loader::ggml::dequant_to_vec(p.ty, p.row(r), p.cols)
                        .expect("packed row dequantizes")
                })
                .collect(),
        }
    }

    fn qx(&self, x: &[f32]) -> Option<crate::cpu_moe::QuantX> {
        match self {
            Proj::Packed(p) if p.mode == PackedMode::Q8 => {
                Some(crate::cpu_moe::QuantX::from_f32(x))
            }
            _ => None,
        }
    }

    fn needs_scratch(&self) -> bool {
        matches!(self, Proj::Packed(p) if p.mode == PackedMode::Exact)
    }

    fn group_dot(
        &self,
        g: usize,
        x: &[f32],
        qx: Option<&crate::cpu_moe::QuantX>,
        qk: Option<&[crate::q8k::Q8K]>,
    ) -> [f32; 4] {
        match self {
            Proj::F32(w) => rows4_dot(w.group(g), x),
            Proj::Packed(p) if packed_q8k() && has_q8k_kernel(p.ty) => {
                let q = qk.expect("Q8_K mode quantizes the activation");
                let mut o = [0.0f32; 4];
                with_scratch(9, |s| {
                    let (lanes, obuf) = s.split_at_mut(8);
                    for (r, slot) in o.iter_mut().enumerate() {
                        let row = g * 4 + r;
                        if row < p.rows {
                            kquant_row_multi(p.ty, p.row(row), q, 1, &mut obuf[..1], lanes);
                            *slot = obuf[0];
                        }
                    }
                });
                o
            }
            Proj::Packed(p) => match p.mode {
                PackedMode::Q8 => {
                    let qx = qx.expect("Q8 mode quantizes the activation");
                    let mut o = [0.0f32; 4];
                    for (r, slot) in o.iter_mut().enumerate() {
                        let row = g * 4 + r;
                        if row < p.rows {
                            *slot = crate::cpu_moe::dot_q8(p.ty, p.row(row), qx, x);
                        }
                    }
                    o
                }
                PackedMode::Exact => with_scratch(5 * p.cols, |scratch| {
                    p.dequant_group(g, scratch);
                    rows4_dot(&scratch[..4 * p.cols], x)
                }),
            },
        }
    }

    fn group_dot_tokens<const T: usize>(
        &self,
        g: usize,
        xs: &[&[f32]; T],
        qxs: &[crate::cpu_moe::QuantX],
    ) -> [[f32; 4]; T] {
        match self {
            Proj::F32(w) => rows4_dot_tokens::<T>(w.group(g), xs),
            Proj::Packed(p) => match p.mode {
                PackedMode::Q8 => std::array::from_fn(|t| {
                    let mut o = [0.0f32; 4];
                    for (r, slot) in o.iter_mut().enumerate() {
                        let row = g * 4 + r;
                        if row < p.rows {
                            *slot = crate::cpu_moe::dot_q8(p.ty, p.row(row), &qxs[t], xs[t]);
                        }
                    }
                    o
                }),
                PackedMode::Exact => with_scratch(5 * p.cols, |scratch| {
                    p.dequant_group(g, scratch);
                    rows4_dot_tokens::<T>(&scratch[..4 * p.cols], xs)
                }),
            },
        }
    }
}

thread_local! {
    /// Per-thread dequant scratch for the exact packed dots.
    static ROW_SCRATCH: std::cell::RefCell<Vec<f32>> = const { std::cell::RefCell::new(Vec::new()) };
}

pub(crate) fn with_scratch<R>(len: usize, f: impl FnOnce(&mut [f32]) -> R) -> R {
    ROW_SCRATCH.with(|cell| {
        let mut buf = cell.borrow_mut();
        if buf.len() < len {
            buf.resize(len, 0.0);
        }
        f(&mut buf[..len])
    })
}

/// Token block of the packed tile: a thread's 8-row weight tile (16.9 KB at
/// K=3072) plus this much Q8_K activation (418 KB) stays well inside the 2 MB
/// L2, so the activation block is never evicted mid-sweep. At T <= 128 this is
/// the old single-block walk.
const TILE_TOKENS: usize = 128;

/// Runs the 8x8 SMMLA tile over packed Q6_K rows when the stage applies,
/// filling `out` `[rows][T]` row-major. Returns whether it ran.
fn tile_into<const T: usize>(p: &PackedW, q: &[crate::q8k::Q8K], out: &mut [[f32; T]]) -> bool {
    if !crate::q8k::smmla_enabled() || T == 0 || T % 8 != 0 || p.rows % 8 != 0 {
        return false;
    }
    let tile = match p.ty {
        crate::quant::GgmlType::Q6K => crate::q8k::dot_q6_k_q8_k_tile8,
        crate::quant::GgmlType::Q5K => crate::q8k::dot_q5_k_q8_k_tile8,
        _ => return false,
    };
    let nb = q.len() / T;
    crate::core::stage("gdp.tile", || {
        // Token block outer: each block's activation slice is read once per
        // row sweep instead of the whole [T, K] batch being re-read.
        for t0 in (0..T).step_by(TILE_TOKENS) {
            let n = (T - t0).min(TILE_TOKENS);
            let qt = &q[t0 * nb..(t0 + n) * nb];
            crate::core::for_each_chunk_mut(&mut out[..], 8, |g, o8| {
                with_scratch(8 * n, |tile_buf| {
                    tile(p.rows_from(g * 8), qt, n, tile_buf).expect("checked tile shapes");
                    for (r, row) in o8.iter_mut().enumerate() {
                        row[t0..t0 + n].copy_from_slice(&tile_buf[r * n..(r + 1) * n]);
                    }
                });
            });
        }
    });
    true
}

/// `T` activations through every row of a packed projection in token-major
/// order, or `None` when the type has no Q8_K kernel.
///
/// This is the packed Q8_K entry point: the 8x8 SMMLA tile is tried first and
/// the per-row kernel covers what the tile cannot (a type without a tile, `T`
/// or the row count not a multiple of 8). Both fill the same row-major
/// `[rows][T]` buffer, transposed to token-major once here.
pub(crate) fn packed_tokens<const T: usize>(
    p: &PackedW,
    xs: &[&[f32]; T],
) -> Option<[Vec<f32>; T]> {
    if !packed_q8k() || !has_q8k_kernel(p.ty) || T == 0 {
        return None;
    }
    packed_tokens_q(p, &q8k_blocks(xs)?)
}

/// [`packed_tokens`] with the activations already quantized, so a group of
/// matrices over the same tokens quantizes once.
fn packed_tokens_q<const T: usize>(p: &PackedW, q: &[crate::q8k::Q8K]) -> Option<[Vec<f32>; T]> {
    if !has_q8k_kernel(p.ty) {
        return None;
    }
    let mut out = vec![[0.0f32; T]; p.rows];
    if !tile_into(p, q, &mut out) {
        crate::core::stage("gdp.rows", || {
            crate::core::for_each_row_mut(&mut out, |r, o| {
                with_scratch(9 * T, |s| {
                    let (lanes, obuf) = s.split_at_mut(8 * T);
                    kquant_row_multi(p.ty, p.row(r), q, T, &mut obuf[..T], lanes);
                    o.copy_from_slice(&obuf[..T]);
                });
            });
        });
    }
    Some(std::array::from_fn(|t| out.iter().map(|a| a[t]).collect()))
}

impl Proj {
    /// One activation through every row.
    pub fn matvec(&self, x: &[f32]) -> Vec<f32> {
        let qx = self.qx(x);
        let mut out = vec![0.0f32; self.rows()];
        let qk = q8k_blocks::<1>(&[x]);
        crate::core::stage("gdp.proj", || {
            crate::core::for_each_chunk_mut(&mut out, 4, |g, o| {
                let got = self.group_dot(g, x, qx.as_ref(), qk.as_deref());
                o.copy_from_slice(&got[..o.len()]);
            });
        });
        out
    }

    /// `T` activations through every row, one region.
    pub fn matvec_tokens<const T: usize>(&self, xs: &[&[f32]; T]) -> [Vec<f32>; T] {
        if let Proj::Packed(p) = self {
            if let Some(ys) = packed_tokens(p, xs) {
                return ys;
            }
        }
        let qxs: Vec<crate::cpu_moe::QuantX> = if matches!(self, Proj::Packed(p) if p.mode == PackedMode::Q8)
        {
            xs.iter()
                .map(|x| crate::cpu_moe::QuantX::from_f32(x))
                .collect()
        } else {
            Vec::new()
        };
        let groups = self.rows().div_ceil(4);
        let mut out = vec![[0.0f32; 4]; groups * T];
        crate::core::stage("gdp.proj.tok", || {
            crate::core::for_each_chunk_mut(&mut out, T, |g, chunk| {
                chunk.copy_from_slice(&self.group_dot_tokens::<T>(g, xs, &qxs));
            });
        });
        std::array::from_fn(|t| {
            let mut v = vec![0.0f32; self.rows()];
            for (r, slot) in v.iter_mut().enumerate() {
                *slot = out[(r / 4) * T + t][r % 4];
            }
            v
        })
    }

    /// Several matrices against one activation in one region.
    pub fn matvec_multi<const N: usize>(ms: [&Proj; N], x: &[f32]) -> [Vec<f32>; N] {
        let qx = ms[0].qx(x);
        let groups: [usize; N] = std::array::from_fn(|m| ms[m].rows().div_ceil(4));
        let offsets: [usize; N] = std::array::from_fn(|m| groups[..m].iter().sum());
        let total: usize = groups.iter().sum();
        let mut out = vec![[0.0f32; 4]; total];
        let qk = q8k_blocks::<1>(&[x]);
        crate::core::stage("gdp.proj.multi", || {
            crate::core::for_each_row_mut(&mut out, |idx, o| {
                let m = offsets.iter().rposition(|&off| off <= idx).unwrap_or(0);
                *o = ms[m].group_dot(idx - offsets[m], x, qx.as_ref(), qk.as_deref());
            });
        });
        std::array::from_fn(|m| {
            let mut v = vec![0.0f32; ms[m].rows()];
            for (r, slot) in v.iter_mut().enumerate() {
                *slot = out[offsets[m] + r / 4][r % 4];
            }
            v
        })
    }

    /// Several matrices against `T` activations in one region.
    pub fn matvec_tokens_multi<const T: usize, const N: usize>(
        ms: [&Proj; N],
        xs: &[&[f32]; T],
    ) -> [[Vec<f32>; T]; N] {
        // A packed matrix with a Q8_K kernel leaves the group path whole, so
        // the region below only carries the f32, Q8 and exact modes. The
        // activations are quantized once for all of them.
        let qk = q8k_blocks(xs);
        let mut done: [Option<[Vec<f32>; T]>; N] = std::array::from_fn(|m| match ms[m] {
            Proj::Packed(p) => qk.as_deref().and_then(|q| packed_tokens_q(p, q)),
            Proj::F32(_) => None,
        });
        // Only the packed Q8 group path reads the quantized activations; a
        // matrix already solved by the Q8_K tile must not pay for them.
        let need_qx = (0..N).any(|m| {
            done[m].is_none() && matches!(ms[m], Proj::Packed(p) if p.mode == PackedMode::Q8)
        });
        let qxs: Vec<crate::cpu_moe::QuantX> = if need_qx {
            xs.iter()
                .map(|x| crate::cpu_moe::QuantX::from_f32(x))
                .collect()
        } else {
            Vec::new()
        };
        let groups: [usize; N] = std::array::from_fn(|m| {
            if done[m].is_some() {
                0
            } else {
                ms[m].rows().div_ceil(4)
            }
        });
        let offsets: [usize; N] = std::array::from_fn(|m| groups[..m].iter().sum());
        let total: usize = groups.iter().sum();
        let mut out = vec![[[0.0f32; 4]; T]; total];
        crate::core::stage("gdp.proj.tok.multi", || {
            crate::core::for_each_row_mut(&mut out, |idx, o| {
                let m = offsets.iter().rposition(|&off| off <= idx).unwrap_or(0);
                *o = ms[m].group_dot_tokens::<T>(idx - offsets[m], xs, &qxs);
            });
        });
        std::array::from_fn(|m| match done[m].take() {
            Some(v) => v,
            None => std::array::from_fn(|t| {
                let mut v = vec![0.0f32; ms[m].rows()];
                for (r, slot) in v.iter_mut().enumerate() {
                    *slot = out[offsets[m] + r / 4][t][r % 4];
                }
                v
            }),
        })
    }
}

/// Four row dots as one NEON vector; each lane is one row's ascending
/// `mul_add` accumulator.
#[cfg(target_arch = "aarch64")]
#[inline]
fn rows4_dot(w: &[f32], x: &[f32]) -> [f32; 4] {
    use std::arch::aarch64::*;
    debug_assert_eq!(w.len(), x.len() * 4);
    let mut out = [0.0f32; 4];
    // SAFETY: NEON is baseline on aarch64; each load reads four in-bounds
    // lanes of `w` (x.len() * 4 long).
    unsafe {
        let mut acc = vdupq_n_f32(0.0);
        for (j, &xj) in x.iter().enumerate() {
            acc = vfmaq_f32(acc, vld1q_f32(w[j * 4..].as_ptr()), vdupq_n_f32(xj));
        }
        vst1q_f32(out.as_mut_ptr(), acc);
    }
    out
}

#[cfg(not(target_arch = "aarch64"))]
#[inline]
fn rows4_dot(w: &[f32], x: &[f32]) -> [f32; 4] {
    debug_assert_eq!(w.len(), x.len() * 4);
    let mut a = [0.0f32; 4];
    for (j, &xj) in x.iter().enumerate() {
        for (r, ar) in a.iter_mut().enumerate() {
            *ar = w[j * 4 + r].mul_add(xj, *ar);
        }
    }
    a
}

/// `T` token dots for one group of four rows: `T` NEON accumulators over the
/// same weight vector, one lane per row.
#[cfg(target_arch = "aarch64")]
#[inline]
fn rows4_dot_tokens<const T: usize>(w: &[f32], xs: &[&[f32]; T]) -> [[f32; 4]; T] {
    use std::arch::aarch64::*;
    let cols = w.len() / 4;
    // SAFETY: NEON is baseline on aarch64; each load reads four in-bounds
    // lanes of `w` (cols * 4 long).
    unsafe {
        let mut acc: [float32x4_t; T] = std::array::from_fn(|_| vdupq_n_f32(0.0));
        for j in 0..cols {
            let wv = vld1q_f32(w[j * 4..].as_ptr());
            for (t, a) in acc.iter_mut().enumerate() {
                *a = vfmaq_f32(*a, wv, vdupq_n_f32(xs[t][j]));
            }
        }
        std::array::from_fn(|t| {
            let mut r = [0.0f32; 4];
            vst1q_f32(r.as_mut_ptr(), acc[t]);
            r
        })
    }
}

#[cfg(not(target_arch = "aarch64"))]
#[inline]
fn rows4_dot_tokens<const T: usize>(w: &[f32], xs: &[&[f32]; T]) -> [[f32; 4]; T] {
    let cols = w.len() / 4;
    let mut acc = [[0.0f32; 4]; T];
    for j in 0..cols {
        for r in 0..4 {
            let wj = w[j * 4 + r];
            for (t, a) in acc.iter_mut().enumerate() {
                a[r] = wj.mul_add(xs[t][j], a[r]);
            }
        }
    }
    acc
}

#[inline]
fn dot(a: &[f32], b: &[f32]) -> f32 {
    let mut s = 0.0f32;
    for (&x, &y) in a.iter().zip(b) {
        s = x.mul_add(y, s);
    }
    s
}

fn l2_normalize(x: &[f32], eps: f32) -> Vec<f32> {
    let n2: f32 = x.iter().map(|v| v * v).sum();
    let inv = 1.0 / (n2 + eps).sqrt();
    x.iter().map(|v| v * inv).collect()
}

fn rms_scale(x: &[f32], eps: f32) -> f32 {
    let mean = x.iter().map(|v| v * v).sum::<f32>() / x.len() as f32;
    1.0 / (mean + eps).sqrt()
}

fn sigmoid(x: f32) -> f32 {
    1.0 / (1.0 + (-x).exp())
}

/// `log(1 + exp(x))`, stable above 20.
fn softplus(x: f32) -> f32 {
    if x > 20.0 { x } else { x.exp().ln_1p() }
}

fn silu(x: f32) -> f32 {
    x / (1.0 + (-x).exp())
}

fn expect_len(name: &str, got: usize, want: usize) -> Result<()> {
    ensure!(
        got == want,
        "nemochonk: GDP {name} has {got} values, expected {want}"
    );
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Deterministic weights in `[-1, 1]` without a rand dependency.
    struct Lcg(u64);

    impl Lcg {
        fn new(seed: u64) -> Self {
            Self(seed)
        }

        fn f32(&mut self) -> f32 {
            self.0 = self
                .0
                .wrapping_mul(6364136223846793005)
                .wrapping_add(1442695040888963407);
            ((self.0 >> 40) as f32 / (1u32 << 24) as f32) * 2.0 - 1.0
        }

        fn vec(&mut self, n: usize, scale: f32) -> Vec<f32> {
            (0..n).map(|_| self.f32() * scale).collect()
        }
    }

    /// Small but non-degenerate: 2 qk heads, 4 value heads, 3x2 head dims,
    /// 3 factors, kernel 4, width 5.
    fn cfg() -> NemoConfig {
        NemoConfig {
            dim: 5,
            gdp_qk_heads: 2,
            gdp_v_heads: 4,
            gdp_qk_dim: 3,
            gdp_v_dim: 2,
            gdp_conv_kernel: 4,
            gdp_householder: 3,
            norm_eps: 1e-5,
            ..Default::default()
        }
    }

    fn weights(c: &NemoConfig, rng: &mut Lcg) -> GdpW {
        let dim = c.dim;
        let qw = c.gdp_qk_heads * c.gdp_qk_dim;
        let kw = c.gdp_householder * qw;
        let vw = c.gdp_householder * c.gdp_v_heads * c.gdp_v_dim;
        let ow = c.gdp_v_heads * c.gdp_v_dim;
        let kern = c.gdp_conv_kernel;
        GdpW {
            wq: Proj::F32(Rows4::from_rows(qw, dim, rng.vec(qw * dim, 0.5))),
            wk: Proj::F32(Rows4::from_rows(kw, dim, rng.vec(kw * dim, 0.5))),
            wv: Proj::F32(Rows4::from_rows(vw, dim, rng.vec(vw * dim, 0.5))),
            conv_q: rng.vec(qw * kern, 0.5),
            conv_k: rng.vec(kw * kern, 0.5),
            conv_v: rng.vec(vw * kern, 0.5),
            w_decay: rng.vec(c.gdp_v_heads * dim, 0.5),
            a_log: rng.vec(c.gdp_v_heads, 0.5),
            dt_bias: rng.vec(c.gdp_v_heads, 0.5),
            w_beta: rng.vec(c.gdp_householder * c.gdp_v_heads * dim, 0.5),
            o_norm: (0..ow).map(|i| 0.5 + 0.1 * i as f32).collect(),
            wo_gate: Proj::F32(Rows4::from_rows(ow, dim, rng.vec(ow * dim, 0.5))),
            wo: Proj::F32(Rows4::from_rows(dim, ow, rng.vec(dim * ow, 0.5))),
        }
    }

    /// Independent f64 implementation of the §7.4 recurrence: explicit
    /// matrix form `S <- S (I - beta k k^T) + beta v k^T` on `[dv, dk]`
    /// state blocks, f64 convolution and f64 norms. The output chain follows
    /// the model reference: the gate multiplies before the gated RMSNorm, and
    /// the read-out carries the `dk^-1/2` scale.
    struct Reference {
        ssm: Vec<f64>,
        conv: [Vec<f64>; 3],
        widths: [usize; 3],
    }

    impl Reference {
        fn new(c: &NemoConfig) -> Self {
            let qw = c.gdp_qk_heads * c.gdp_qk_dim;
            let kw = c.gdp_householder * qw;
            let vw = c.gdp_householder * c.gdp_v_heads * c.gdp_v_dim;
            let widths = [qw, kw, vw];
            let hist = c.gdp_conv_kernel - 1;
            Self {
                ssm: vec![0.0; c.gdp_v_heads * c.gdp_v_dim * c.gdp_qk_dim],
                conv: [
                    vec![0.0; hist * qw],
                    vec![0.0; hist * kw],
                    vec![0.0; hist * vw],
                ],
                widths,
            }
        }

        fn step(&mut self, c: &NemoConfig, w: &GdpW, x: &[f32]) -> Vec<f64> {
            let dim = c.dim;
            let nk = c.gdp_qk_heads;
            let nh = c.gdp_v_heads;
            let dk = c.gdp_qk_dim;
            let dv = c.gdp_v_dim;
            let hh = c.gdp_householder;
            let x: Vec<f64> = x.iter().map(|&v| v as f64).collect();

            let q = mv64(&w.wq.to_rows(), dim, &x);
            let k = mv64(&w.wk.to_rows(), dim, &x);
            let v = mv64(&w.wv.to_rows(), dim, &x);
            let ws = [&w.conv_q, &w.conv_k, &w.conv_v];
            let xs = [q, k, v];
            let mut conv = [Vec::new(), Vec::new(), Vec::new()];
            for s in 0..3 {
                conv[s] = conv64(
                    &mut self.conv[s],
                    ws[s],
                    &xs[s],
                    self.widths[s],
                    c.gdp_conv_kernel,
                );
            }
            let [q, k, v] = conv;

            let mut g = vec![0.0f64; nh];
            for h in 0..nh {
                let z: f64 = (0..dim)
                    .map(|j| w.w_decay[h * dim + j] as f64 * x[j])
                    .sum::<f64>()
                    + w.dt_bias[h] as f64;
                let sp = if z > 20.0 { z } else { z.exp().ln_1p() };
                g[h] = (-(w.a_log[h] as f64).exp() * sp).exp();
            }

            let mut o = vec![0.0f64; nh * dv];
            for h in 0..nh {
                let base = h * dv * dk;
                for e in &mut self.ssm[base..base + dv * dk] {
                    *e *= g[h];
                }
                for i in 0..hh {
                    let f = (h % nk) * hh + i;
                    let n2: f64 = k[f * dk..(f + 1) * dk].iter().map(|v| v * v).sum();
                    let inv = 1.0 / (n2 + 1e-6).sqrt();
                    let kh: Vec<f64> = k[f * dk..(f + 1) * dk].iter().map(|&v| v * inv).collect();
                    let z: f64 = (0..dim)
                        .map(|j| w.w_beta[(h * hh + i) * dim + j] as f64 * x[j])
                        .sum();
                    let beta = 1.0 / (1.0 + (-z).exp());
                    for j in 0..dv {
                        let row = &mut self.ssm[base + j * dk..base + (j + 1) * dk];
                        let proj: f64 = row.iter().zip(&kh).map(|(a, b)| a * b).sum();
                        let coeff = beta * (v[(h * hh + i) * dv + j] as f64 - proj);
                        for (r, kk) in row.iter_mut().zip(&kh) {
                            *r += kk * coeff;
                        }
                    }
                }
                for j in 0..dv {
                    let row = &self.ssm[base + j * dk..base + (j + 1) * dk];
                    let qh = &q[(h % nk) * dk..(h % nk + 1) * dk];
                    let n2: f64 = qh.iter().map(|v| v * v).sum();
                    let inv = 1.0 / (n2 + 1e-6).sqrt();
                    o[h * dv + j] = row.iter().zip(qh).map(|(a, &b)| a * b * inv).sum::<f64>()
                        * (dk as f64).powf(-0.5);
                }
            }

            let gate = mv64(&w.wo_gate.to_rows(), dim, &x);
            let mut o: Vec<f64> = o
                .iter()
                .zip(&gate)
                .map(|(o, &g)| o * (g / (1.0 + (-g).exp())))
                .collect();

            let eps = c.norm_eps as f64;
            for h in 0..nh {
                let row = &mut o[h * dv..(h + 1) * dv];
                let ms: f64 = row.iter().map(|v| v * v).sum::<f64>() / dv as f64;
                let scale = 1.0 / (ms + eps).sqrt();
                for (j, v) in row.iter_mut().enumerate() {
                    *v = *v * scale * w.o_norm[h * dv + j] as f64;
                }
            }

            mv64(&w.wo.to_rows(), o.len(), &o)
        }
    }

    fn mv64(w: &[f32], cols: usize, x: &[f64]) -> Vec<f64> {
        w.chunks(cols)
            .map(|row| row.iter().zip(x).map(|(&a, &b)| a as f64 * b).sum())
            .collect()
    }

    fn conv64(hist: &mut [f64], w: &[f32], x: &[f64], width: usize, kernel: usize) -> Vec<f64> {
        let taps = kernel - 1;
        let mut out = vec![0.0; width];
        for (c, o) in out.iter_mut().enumerate() {
            let mut acc = 0.0;
            for t in 0..taps {
                acc += hist[t * width + c] * w[c * kernel + t] as f64;
            }
            acc += x[c] * w[c * kernel + taps] as f64;
            *o = acc / (1.0 + (-acc).exp());
        }
        if taps > 0 {
            hist.copy_within(width.., 0);
            hist[(taps - 1) * width..].copy_from_slice(x);
        }
        out
    }

    #[test]
    fn batch_matches_per_token_at_real_head_geometry() {
        let c = NemoConfig {
            dim: 8,
            gdp_qk_heads: 24,
            gdp_v_heads: 24,
            gdp_qk_dim: 8,
            gdp_v_dim: 64,
            gdp_conv_kernel: 4,
            gdp_householder: 3,
            norm_eps: 1e-5,
            ..Default::default()
        };
        let mut rng = Lcg::new(9);
        let w = weights(&c, &mut rng);
        let xs: Vec<Vec<f32>> = (0..4).map(|_| rng.vec(c.dim, 1.0)).collect();
        let mut st = GdpState::default();
        let single: Vec<Vec<f32>> = xs
            .iter()
            .map(|x| forward(&c, &w, x, &mut st).unwrap())
            .collect();
        let mut st2 = GdpState::default();
        let refs: [&[f32]; 4] = std::array::from_fn(|t| xs[t].as_slice());
        let batch = forward_batch::<4>(&c, &w, &refs, &mut st2).unwrap();
        for t in 0..4 {
            assert_eq!(single[t], batch[t], "token {t}");
        }
        assert_eq!(st.ssm, st2.ssm, "ssm state");
        assert_eq!(st.conv, st2.conv, "conv state");
    }

    #[test]
    fn batch_matches_per_token() {
        let c = cfg();
        let mut rng = Lcg::new(7);
        let w = weights(&c, &mut rng);
        let xs: Vec<Vec<f32>> = (0..4).map(|_| rng.vec(c.dim, 1.0)).collect();
        let mut st = GdpState::default();
        let single: Vec<Vec<f32>> = xs
            .iter()
            .map(|x| forward(&c, &w, x, &mut st).unwrap())
            .collect();
        let mut st2 = GdpState::default();
        let refs: [&[f32]; 4] = std::array::from_fn(|t| xs[t].as_slice());
        let batch = forward_batch::<4>(&c, &w, &refs, &mut st2).unwrap();
        for t in 0..4 {
            assert_eq!(single[t], batch[t], "token {t}");
        }
        assert_eq!(st.ssm, st2.ssm, "ssm state");
        assert_eq!(st.conv, st2.conv, "conv state");
    }

    #[test]
    fn recurrence_matches_f64_reference() {
        let c = cfg();
        let mut rng = Lcg::new(7);
        let w = weights(&c, &mut rng);
        let mut st = GdpState::default();
        let mut reference = Reference::new(&c);
        for t in 0..8 {
            let x = rng.vec(c.dim, 1.0);
            let got = forward(&c, &w, &x, &mut st).unwrap();
            let want = reference.step(&c, &w, &x);
            for (g, r) in got.iter().zip(&want) {
                let err = (*g as f64 - r).abs();
                assert!(
                    err <= 1e-4 * r.abs() + 1e-6,
                    "token {t}: {g} vs {r} (err {err})"
                );
            }
        }
    }

    #[test]
    fn householder_factor_spectrum_and_involution() {
        // Exactly normalized: the 1e-6 floor is a stability detail tested elsewhere.
        let k = l2_normalize(&[0.3, -0.7, 0.2, 0.5], 0.0);
        let norm = dot(&k, &k).sqrt();
        let k: Vec<f32> = k.iter().map(|v| v / norm).collect();
        let apply = |row: &[f32], beta: f32| {
            let mut r = row.to_vec();
            delta_update_row(&mut r, &k, beta, 0.0);
            r
        };

        // Along k the eigenvalue is 1 - beta; the orthogonal complement is fixed.
        for &beta in &[0.25f32, 0.5, 2.0] {
            let r = apply(&k, beta);
            for j in 0..k.len() {
                assert!((r[j] - (1.0 - beta) * k[j]).abs() < 1e-6, "beta {beta}");
            }
        }
        let mut w = vec![1.0, 1.0, 1.0, 1.0];
        let proj = dot(&w, &k);
        for j in 0..w.len() {
            w[j] -= proj * k[j];
        }
        let r = apply(&w, 0.5);
        for j in 0..w.len() {
            assert!((r[j] - w[j]).abs() < 1e-6);
        }

        // beta = 2 is a true Householder reflector: orthogonal and involutive.
        let mut e = vec![0.0; k.len()];
        e[1] = 1.0;
        let p = apply(&e, 2.0);
        let pp = apply(&p, 2.0);
        for j in 0..k.len() {
            assert!((pp[j] - e[j]).abs() < 1e-6, "not involutive");
        }
        assert!((dot(&p, &p) - dot(&e, &e)).abs() < 1e-6, "not orthogonal");

        // beta in (0, 1) is a contraction: the norm never grows.
        let p = apply(&e, 0.5);
        assert!(dot(&p, &p) <= dot(&e, &e) + 1e-6, "not a contraction");
    }

    #[test]
    fn householder_order_is_recorded() {
        let ks = [
            l2_normalize(&[1.0, 0.2, -0.3], DELTA_EPS),
            l2_normalize(&[-0.4, 0.9, 0.1], DELTA_EPS),
            l2_normalize(&[0.2, -0.1, 0.8], DELTA_EPS),
        ];
        let vs = [0.7f32, -0.2, 0.4];
        let betas = [0.3f32, 0.6, 0.8];
        let mut ascending = vec![0.5f32, -0.3, 0.2];
        let mut descending = ascending.clone();
        for i in 0..3 {
            delta_update_row(&mut ascending, &ks[i], betas[i], vs[i]);
        }
        for i in (0..3).rev() {
            delta_update_row(&mut descending, &ks[i], betas[i], vs[i]);
        }
        assert!(
            ascending
                .iter()
                .zip(&descending)
                .any(|(a, b)| (a - b).abs() > 1e-4),
            "factor order did not change the result: {ascending:?} vs {descending:?}"
        );
    }

    #[test]
    fn conv_is_causal_with_window_kernel() {
        let kernel = 4;
        let width = 3;
        let w: Vec<f32> = (0..width * kernel).map(|i| 0.1 + i as f32 * 0.05).collect();
        let run = |tokens: &[Vec<f32>]| {
            let mut hist = vec![0.0f32; (kernel - 1) * width];
            let mut last = Vec::new();
            for t in tokens {
                last = conv_stream(&mut hist, &w, t, kernel);
            }
            last
        };
        let toks: Vec<Vec<f32>> = vec![
            vec![1.0, 2.0, 3.0],
            vec![-1.0, 0.5, 2.0],
            vec![0.2, -0.3, 0.7],
            vec![0.9, 0.1, -0.4],
        ];
        // One token older than the window must not change the last output.
        let y1 = run(&toks);
        let mut shifted = vec![vec![5.0, -2.0, 1.0]];
        shifted.extend(toks.clone());
        let y2 = run(&shifted);
        for j in 0..width {
            assert!((y1[j] - y2[j]).abs() < 1e-6, "conv is not causal");
        }

        // Chunked convolution equals the per-token sliding window.
        let seq: Vec<Vec<f32>> = (0..6)
            .map(|t| vec![t as f32 + 0.5, 1.0 - t as f32, (t as f32) * 0.3 - 1.0])
            .collect();
        let mut hist = vec![0.0f32; (kernel - 1) * width];
        for t in 0..seq.len() {
            let got = conv_stream(&mut hist, &w, &seq[t], kernel);
            for c in 0..width {
                let mut want = 0.0f32;
                for tap in 0..kernel {
                    let idx = t as isize - (kernel - 1 - tap) as isize;
                    let xv = if idx < 0 { 0.0 } else { seq[idx as usize][c] };
                    want += xv * w[c * kernel + tap];
                }
                let want = silu(want);
                assert!((got[c] - want).abs() < 1e-6, "token {t} channel {c}");
            }
        }
    }

    #[test]
    fn state_rewind_is_exact() {
        let c = cfg();
        let mut rng = Lcg::new(3);
        let w = weights(&c, &mut rng);
        let x0 = rng.vec(c.dim, 1.0);
        let x1 = rng.vec(c.dim, 1.0);
        let x2 = rng.vec(c.dim, 1.0);
        let mut st = GdpState::default();
        forward(&c, &w, &x0, &mut st).unwrap();
        let saved = st.clone();
        let y1 = forward(&c, &w, &x1, &mut st).unwrap();
        let y2 = forward(&c, &w, &x2, &mut st).unwrap();

        st = saved.clone();
        assert_eq!(forward(&c, &w, &x1, &mut st).unwrap(), y1);
        assert_eq!(forward(&c, &w, &x2, &mut st).unwrap(), y2);

        let mut replay = saved;
        forward(&c, &w, &x1, &mut replay).unwrap();
        forward(&c, &w, &x2, &mut replay).unwrap();
        assert_eq!(st.ssm, replay.ssm);
        assert_eq!(st.conv, replay.conv);
    }

    #[test]
    fn zero_value_update_is_a_contraction() {
        let c = cfg();
        let mut rng = Lcg::new(11);
        let mut w = weights(&c, &mut rng);
        let vw = c.gdp_householder * c.gdp_v_heads * c.gdp_v_dim;
        w.wv = Proj::F32(Rows4::from_rows(vw, c.dim, vec![0.0; vw * c.dim]));
        let mut st = GdpState::default();
        let mut prev = f64::INFINITY;
        for _ in 0..6 {
            let x = rng.vec(c.dim, 1.0);
            forward(&c, &w, &x, &mut st).unwrap();
            let norm = st
                .ssm
                .iter()
                .map(|&v| (v as f64) * (v as f64))
                .sum::<f64>()
                .sqrt();
            assert!(norm <= prev + 1e-5, "state norm grew: {norm} > {prev}");
            prev = norm;
        }
    }

    #[test]
    fn zero_key_stays_finite() {
        let c = cfg();
        let mut rng = Lcg::new(5);
        let mut w = weights(&c, &mut rng);
        let kw = c.gdp_householder * c.gdp_qk_heads * c.gdp_qk_dim;
        w.wk = Proj::F32(Rows4::from_rows(kw, c.dim, vec![0.0; kw * c.dim]));
        w.conv_k.fill(0.0);
        let mut st = GdpState::default();
        for _ in 0..3 {
            let x = rng.vec(c.dim, 1.0);
            let y = forward(&c, &w, &x, &mut st).unwrap();
            assert!(y.iter().all(|v| v.is_finite()), "zero k produced {y:?}");
            assert!(st.ssm.iter().all(|v| v.is_finite()));
        }
    }

    #[test]
    fn rejects_bad_shapes() {
        let c = cfg();
        let mut rng = Lcg::new(1);
        let w = weights(&c, &mut rng);
        let mut st = GdpState::default();
        assert!(forward(&c, &w, &[0.0; 2], &mut st).is_err());
        let mut bad = weights(&c, &mut rng);
        let ow = c.gdp_v_heads * c.gdp_v_dim;
        bad.wo = Proj::F32(Rows4::from_rows(c.dim, ow + 4, vec![0.0; c.dim * (ow + 4)]));
        assert!(forward(&c, &bad, &vec![0.0; c.dim], &mut st).is_err());
        let mut bad_state = GdpState {
            ssm: vec![0.0; 1],
            conv: Vec::new(),
        };
        assert!(forward(&c, &w, &vec![0.0; c.dim], &mut bad_state).is_err());
    }
}
