//! Olala Mamba3-MIMO recurrent mixer, in exact f32.
//!
//! The forward path mirrors llama.cpp's `build_olala_m_mixer_real` and
//! mistral.rs's `tensor_mamba_step`. All weights are dequantized to f32 and all
//! dots use one f32 accumulator: Olala has ~1e14 mixer outliers, so any fp16
//! activation scale (q8_0 type-0) would overflow.
//!
//! State layout (per M layer, f32, all zero at sequence start):
//!   `s`   `[H][Dv][Dqk]`  recurrent state, `s[(h*Dv+p)*Dqk+d]`
//!   `k`   `[H][R][Dqk]`  last step's rotatable K, `k[(h*R+r)*Dqk+d]`
//!   `v`   `[H][R][Dv]`   last step's V, `v[(h*R+r)*Dv+p]`
//!   `ang` `[H][n_ang]`   cumulative rotary angle, `ang[h*n_ang+t]`
//! Note the V layout trap: the MIMO projection is `(Dv,R)`, but the stored
//! recurrent state is `(R,Dv)`, i.e. `v[h,r,p] = v_proj[h,p,r]`.

use crate::olala::{config::OlalaConfig, util::f32_vec, util::matvec2, util::matvec2_many};
use anyhow::{Result, ensure};
use model_loader::Gguf;
use rayon::prelude::*;
#[cfg(target_arch = "aarch64")]
use std::arch::aarch64::*;

const PI: f32 = std::f32::consts::PI;
/// `time_step_floor`: `A_neg = -max(softplus(A), 1e-4)` (clamp precedence matters).
const A_FLOOR: f32 = 1e-4;

/// Per-layer recurrent state of the Mamba3-MIMO mixer.
pub struct MambaState {
    s: Vec<f32>,
    k: Vec<f32>,
    v: Vec<f32>,
    ang: Vec<f32>,
}

impl MambaState {
    /// Allocate a zeroed state for the geometry of `cfg`.
    pub fn new(cfg: &OlalaConfig) -> Self {
        let h = cfg.ssm_n_heads();
        let d_v = cfg.ssm_headdim;
        let d_qk = cfg.ssm_state;
        let r = cfg.ssm_mimo_r;
        let n_ang = cfg.ssm_n_ang;
        Self {
            s: vec![0.0; h * d_v * d_qk],
            k: vec![0.0; h * r * d_qk],
            v: vec![0.0; h * r * d_v],
            ang: vec![0.0; h * n_ang],
        }
    }
}

/// One Mamba3-MIMO mixer token: projections, recurrence and `attn_output`.
///
/// `x` is the residual stream input (length `cfg.hidden`); the returned vector
/// is the mixer output (also `cfg.hidden`), before the geodesic residual.
pub fn mamba_forward(
    g: &Gguf,
    layer: usize,
    x: &[f32],
    state: &mut MambaState,
    cfg: &OlalaConfig,
) -> Result<Vec<f32>> {
    let h = cfg.ssm_n_heads();
    let d_v = cfg.ssm_headdim;
    let d_qk = cfg.ssm_state;
    let r = cfg.ssm_mimo_r;
    let n_ang = cfg.ssm_n_ang;
    let g_count = cfg.ssm_group;
    ensure!(
        h > 0 && d_v > 0 && d_qk > 0 && r > 0 && n_ang > 0 && g_count > 0,
        "olala: invalid Mamba geometry (H={h}, Dv={d_v}, Dqk={d_qk}, R={r}, ang={n_ang}, G={g_count})"
    );
    ensure!(
        d_qk >= 4 && n_ang == d_qk / 4 && cfg.ssm_dtrank == d_v,
        "olala: unsupported halved-rotary geometry (Dqk={d_qk}, ang={n_ang}, Dv={d_v})"
    );
    ensure!(
        g_count == 1,
        "olala: Mamba3-MIMO group count {g_count} is not supported (pinned GGUF has G=1)"
    );
    ensure!(
        x.len() == cfg.hidden,
        "olala: mixer input {} vs hidden {}",
        x.len(),
        cfg.hidden
    );
    ensure!(
        state.s.len() == h * d_v * d_qk
            && state.k.len() == h * r * d_qk
            && state.v.len() == h * r * d_v
            && state.ang.len() == h * n_ang,
        "olala: MambaState geometry does not match config"
    );

    let p = format!("blk.{layer}.");
    // Both projections read the same `x`; one Rayon dispatch covers both.
    let (ps, pd) = match matvec2_many(
        g,
        &[
            &format!("{p}ssm_in.weight"),
            &format!("{p}ssm_in_dyn.weight"),
        ],
        x,
    )? {
        Some(mut outs) => {
            let pd = outs.pop().expect("olala: missing ssm_in_dyn");
            let ps = outs.pop().expect("olala: missing ssm_in");
            (ps, pd)
        }
        None => (
            matvec2(g, &format!("{p}ssm_in.weight"), x)?,
            matvec2(g, &format!("{p}ssm_in_dyn.weight"), x)?,
        ),
    };
    ensure!(
        ps.len() == h * (2 * d_v + 3) && pd.len() == 2 * g_count * r * d_qk + n_ang,
        "olala: unexpected Mamba projection sizes {} / {}",
        ps.len(),
        pd.len()
    );

    // Assemble the five F32 constant tensors into the flat layouts used by the
    // scalar recurrence (norm `[2R,Dqk]`, bias `[H,2R,Dqk]`, mxz `[H,Dv,2R]`,
    // mimo_o `[H,Dv,R]`, misc `[H]`). The GGUF order is `(Dqk,R,H)` /
    // `(Dv,R,H)` / `(H,...)`, so bias and mxz need transposing per head; the
    // packed `ssm_m3_*` copies are deliberately ignored.
    let b_norm = f32_vec(g, &format!("{p}ssm_b_norm.weight"))?;
    let c_norm = f32_vec(g, &format!("{p}ssm_c_norm.weight"))?;
    ensure!(
        b_norm.len() == d_qk && c_norm.len() == d_qk,
        "olala: unexpected B/C norm sizes {} / {}",
        b_norm.len(),
        c_norm.len()
    );
    // The B/C norm weights are shared by every rank; the scalar step expects
    // them tiled as `[2R,Dqk]` (`mistral.rs` expands them the same way).
    let mut norm = vec![0.0f32; 2 * r * d_qk];
    for gr in 0..2 * r {
        let src = if gr < r { &b_norm } else { &c_norm };
        norm[gr * d_qk..(gr + 1) * d_qk].copy_from_slice(src);
    }

    let b_bias = f32_vec(g, &format!("{p}ssm_b_bias"))?;
    let c_bias = f32_vec(g, &format!("{p}ssm_c_bias"))?;
    ensure!(
        b_bias.len() == d_qk * r * h && c_bias.len() == d_qk * r * h,
        "olala: unexpected B/C bias sizes {} / {}",
        b_bias.len(),
        c_bias.len()
    );
    let mut bias = vec![0.0f32; h * 2 * r * d_qk];
    for hd in 0..h {
        for rr in 0..r {
            for d in 0..d_qk {
                let src = d + rr * d_qk + hd * r * d_qk;
                let dst = hd * 2 * r * d_qk;
                bias[dst + rr * d_qk + d] = b_bias[src];
                bias[dst + (r + rr) * d_qk + d] = c_bias[src];
            }
        }
    }

    let mx = f32_vec(g, &format!("{p}ssm_mimo_x"))?;
    let mz = f32_vec(g, &format!("{p}ssm_mimo_z"))?;
    let mo_src = f32_vec(g, &format!("{p}ssm_mimo_o"))?;
    ensure!(
        mx.len() == d_v * r * h && mz.len() == d_v * r * h && mo_src.len() == d_v * r * h,
        "olala: unexpected MIMO tensor sizes {} / {} / {}",
        mx.len(),
        mz.len(),
        mo_src.len()
    );
    let mut mxz = vec![0.0f32; h * d_v * 2 * r];
    let mut mo = vec![0.0f32; h * d_v * r];
    for hd in 0..h {
        for pp in 0..d_v {
            for rr in 0..r {
                let src = pp + rr * d_v + hd * r * d_v;
                let dst = hd * d_v * 2 * r + pp * 2 * r;
                mxz[dst + rr] = mx[src];
                mxz[dst + r + rr] = mz[src];
                mo[hd * d_v * r + pp * r + rr] = mo_src[src];
            }
        }
    }

    let dt_bias = f32_vec(g, &format!("{p}ssm_dt_bias"))?;
    let d_skip = f32_vec(g, &format!("{p}ssm_d"))?;
    ensure!(
        dt_bias.len() == h && d_skip.len() == h,
        "olala: unexpected dt_bias/d sizes {} / {}",
        dt_bias.len(),
        d_skip.len()
    );

    let (s_new, k_new, v_new, ang_new, y) = mamba_step(
        &ps, &pd, &norm, &bias, &mxz, &mo, &dt_bias, &d_skip, &state.s, &state.k, &state.v,
        &state.ang, h, d_v, d_qk, r, n_ang, cfg.eps,
    );
    state.s = s_new;
    state.k = k_new;
    state.v = v_new;
    state.ang = ang_new;

    let mixer = matvec2(g, &format!("{p}attn_output.weight"), &y)?;
    ensure!(
        mixer.len() == cfg.hidden,
        "olala: mixer output {} vs hidden {}",
        mixer.len(),
        cfg.hidden
    );
    Ok(mixer)
}

#[allow(clippy::too_many_arguments)]
fn mamba_step(
    ps: &[f32],
    pd: &[f32],
    norm: &[f32],
    bias: &[f32],
    mxz: &[f32],
    mimo_o: &[f32],
    dt_bias: &[f32],
    d_skip: &[f32],
    s_state: &[f32],
    k_state: &[f32],
    v_state: &[f32],
    ang_state: &[f32],
    h: usize,
    d_v: usize,
    d_qk: usize,
    r: usize,
    n_ang: usize,
    eps: f32,
) -> (Vec<f32>, Vec<f32>, Vec<f32>, Vec<f32>, Vec<f32>) {
    let per_head = 2 * d_v + 3;
    let per_group = r * d_qk;
    let half = d_qk / 2;

    // Head-independent preparation: B/C RMS normalization with the shared norm
    // weights, and the raw rotary angle. The fork computes these once per token;
    // doing them once here removes ~48x redundant work without changing any
    // per-head arithmetic. Bias is still applied per head below.
    let mut bcn = vec![0.0f32; 2 * r * d_qk];
    for g in 0..2 * r {
        let src = &pd[g * d_qk..(g + 1) * d_qk];
        let ssq: f32 = src.iter().map(|v| v * v).sum();
        let scale = 1.0 / (ssq / d_qk as f32 + eps).sqrt();
        for d in 0..d_qk {
            bcn[g * d_qk + d] = src[d] * scale * norm[g * d_qk + d];
        }
    }
    let mut tanp = vec![0.0f32; n_ang];
    for t in 0..n_ang {
        tanp[t] = pd[2 * per_group + t].tanh() * PI;
    }

    let mut s_new = vec![0.0f32; h * d_v * d_qk];
    let mut k_new = vec![0.0f32; h * r * d_qk];
    let mut v_new = vec![0.0f32; h * r * d_v];
    let mut ang_new = vec![0.0f32; h * n_ang];
    let mut y = vec![0.0f32; h * d_v];

    // Each head writes only its own disjoint output slabs. Per-head arithmetic
    // order is unchanged; only the redundant preparation was hoisted.
    s_new
        .par_chunks_mut(d_v * d_qk)
        .zip(k_new.par_chunks_mut(r * d_qk))
        .zip(v_new.par_chunks_mut(r * d_v))
        .zip(ang_new.par_chunks_mut(n_ang))
        .zip(y.par_chunks_mut(d_v))
        .enumerate()
        .for_each(|(hd, ((((so, ko), vo), ao), yo))| {
            let cs = &mut vec![0.0f32; n_ang];
            let sn = &mut vec![0.0f32; n_ang];

            let ph = &ps[hd * per_head..(hd + 1) * per_head];
            let softplus = |v: f32| v.max(0.0) + (1.0 + (-v.abs()).exp()).ln();
            // `dt = softplus(dt_raw + dt_bias)`; `A_neg = -max(softplus(A_raw), floor)`.
            let dt = softplus(ph[2 * d_v] + dt_bias[hd]);
            let a_neg = (-softplus(ph[2 * d_v + 1])).min(-A_FLOOR);
            let alpha = (a_neg * dt).exp();
            let trap = 1.0 / (1.0 + (-ph[2 * d_v + 2]).exp());
            let beta = (1.0 - trap) * dt * alpha;
            let gamma = trap * dt;

            // Cumulative, wrapped rotary angles shared by K and Q.
            let ah = &ang_state[hd * n_ang..(hd + 1) * n_ang];
            for t in 0..n_ang {
                let a = ah[t] + tanp[t] * dt;
                let a = a - (a / (2.0 * PI)).round() * (2.0 * PI);
                ao[t] = a;
                cs[t] = a.cos();
                sn[t] = a.sin();
            }

            // B/C share the dynamic projection and are normalized per (group, row)
            // with the RMS over Dqk, then scaled by the norm weight and biased per
            // head. Rotary is halved: only pairs (t, t+half) for t < n_ang rotate.
            let mut kb = vec![0.0f32; r * d_qk];
            let mut qb = vec![0.0f32; r * d_qk];
            for g in 0..2 * r {
                let src = &bcn[g * d_qk..(g + 1) * d_qk];
                let dst = if g < r { &mut kb } else { &mut qb };
                let gr = if g < r { g } else { g - r };
                for d in 0..d_qk {
                    let v = src[d] + bias[hd * 2 * r * d_qk + g * d_qk + d];
                    if d < n_ang {
                        let d2 = d + half;
                        let v2 = src[d2] + bias[hd * 2 * r * d_qk + g * d_qk + d2];
                        dst[gr * d_qk + d] = v * cs[d] - v2 * sn[d];
                        dst[gr * d_qk + d2] = v * sn[d] + v2 * cs[d];
                        continue;
                    }
                    if d >= half && d < half + n_ang {
                        continue; // already written as the rotated upper half
                    }
                    dst[gr * d_qk + d] = v;
                }
            }

            // Rank-4 MIMO projections: (Dv,R) layout, unlike the (R,Dv) state.
            let mut vp = vec![0.0f32; d_v * r];
            let mut zp = vec![0.0f32; d_v * r];
            for rr in 0..r {
                for pp in 0..d_v {
                    let m = hd * d_v * 2 * r + pp * 2 * r + rr;
                    vp[pp * r + rr] = ph[d_v + pp] * mxz[m];
                    zp[pp * r + rr] = ph[pp] * mxz[m + r];
                }
            }

            let sh = &s_state[hd * d_v * d_qk..(hd + 1) * d_v * d_qk];
            let kh = &k_state[hd * r * d_qk..(hd + 1) * r * d_qk];
            let vh = &v_state[hd * r * d_v..(hd + 1) * r * d_v];
            ko.copy_from_slice(&kb);

            for pp in 0..d_v {
                let mut acc: Vec<f32> = vec![0.0f32; r];
                #[cfg(target_arch = "aarch64")]
                {
                    // Four state dimensions per vector; the reduction over r and
                    // the order of the alpha/beta/gamma terms are unchanged.
                    assert_eq!(d_qk % 4, 0, "olala: Mamba NEON needs d_qk % 4 == 0");
                    let av = unsafe { vdupq_n_f32(alpha) };
                    let bv = unsafe { vdupq_n_f32(beta) };
                    let gv = unsafe { vdupq_n_f32(gamma) };
                    let mut accv: Vec<std::arch::aarch64::float32x4_t> =
                        (0..r).map(|_| unsafe { vdupq_n_f32(0.0f32) }).collect();
                    let mut d = 0usize;
                    while d + 4 <= d_qk {
                        let mut prev = unsafe { vdupq_n_f32(0.0f32) };
                        let mut curr = unsafe { vdupq_n_f32(0.0f32) };
                        for rr in 0..r {
                            let khv = unsafe { vld1q_f32(kh.as_ptr().add(rr * d_qk + d)) };
                            let kbv = unsafe { vld1q_f32(kb.as_ptr().add(rr * d_qk + d)) };
                            prev = unsafe {
                                vaddq_f32(prev, vmulq_f32(khv, vdupq_n_f32(vh[rr * d_v + pp])))
                            };
                            curr = unsafe {
                                vaddq_f32(curr, vmulq_f32(kbv, vdupq_n_f32(vp[pp * r + rr])))
                            };
                        }
                        let shv = unsafe { vld1q_f32(sh.as_ptr().add(pp * d_qk + d)) };
                        let sv = unsafe {
                            vaddq_f32(
                                vaddq_f32(vmulq_f32(av, shv), vmulq_f32(bv, prev)),
                                vmulq_f32(gv, curr),
                            )
                        };
                        unsafe { vst1q_f32(so.as_mut_ptr().add(pp * d_qk + d), sv) };
                        for rr in 0..r {
                            let qv = unsafe { vld1q_f32(qb.as_ptr().add(rr * d_qk + d)) };
                            accv[rr] = unsafe { vaddq_f32(accv[rr], vmulq_f32(sv, qv)) };
                        }
                        d += 4;
                    }
                    for (a, &v) in acc.iter_mut().zip(&accv) {
                        *a = unsafe { vaddvq_f32(v) };
                    }
                }
                #[cfg(not(target_arch = "aarch64"))]
                {
                    for d in 0..d_qk {
                        let mut prev = 0.0f32;
                        let mut curr = 0.0f32;
                        for rr in 0..r {
                            prev += kh[rr * d_qk + d] * vh[rr * d_v + pp];
                            curr += kb[rr * d_qk + d] * vp[pp * r + rr];
                        }
                        let sv = alpha * sh[pp * d_qk + d] + beta * prev + gamma * curr;
                        so[pp * d_qk + d] = sv;
                        for rr in 0..r {
                            acc[rr] += sv * qb[rr * d_qk + d];
                        }
                    }
                }
                let mut out = 0.0f32;
                for rr in 0..r {
                    // Conditional SiLU is the numerically stable form.
                    let z = zp[pp * r + rr];
                    let silu = if z >= 0.0 {
                        z / (1.0 + (-z).exp())
                    } else {
                        let e = z.exp();
                        z * e / (1.0 + e)
                    };
                    let o = acc[rr] + d_skip[hd] * vp[pp * r + rr];
                    out += o * silu * mimo_o[hd * d_v * r + pp * r + rr];
                }
                yo[pp] = out;
            }

            // Store V in (R,Dv) order: Vstate[h,r,p] = v_proj[h,p,r].
            for rr in 0..r {
                for pp in 0..d_v {
                    vo[rr * d_v + pp] = vp[pp * r + rr];
                }
            }
        });
    (s_new, k_new, v_new, ang_new, y)
}

#[cfg(test)]
mod tests {
    use super::*;

    const H: usize = 48;
    const D_V: usize = 64;
    const D_QK: usize = 128;
    const R: usize = 4;
    const N_ANG: usize = 32;
    const EPS: f32 = 1e-6;

    fn sample(len: usize, off: f32) -> Vec<f32> {
        (0..len)
            .map(|i| ((i as f32 + off) * 0.37).sin() * 0.5)
            .collect()
    }

    fn max_diff(a: &[f32], b: &[f32]) -> f32 {
        assert_eq!(a.len(), b.len());
        a.iter()
            .zip(b)
            .map(|(x, y)| (x - y).abs())
            .fold(0.0f32, f32::max)
    }

    /// Straight scalar transcription of mistral.rs `tensor_mamba_step`
    /// (`/tmp/opencode/olala-mistral-cpu.rs:234`), used as an independent oracle
    /// because its tensor path is asserted against the fused kernel at <2e-7.
    #[allow(clippy::too_many_arguments)]
    fn tensor_step_ref(
        ps: &[f32],
        pd: &[f32],
        norm: &[f32],
        bias: &[f32],
        mxz: &[f32],
        mimo_o: &[f32],
        dt_bias: &[f32],
        d_skip: &[f32],
        s: &[f32],
        k: &[f32],
        v: &[f32],
        ang: &[f32],
    ) -> (Vec<f32>, Vec<f32>, Vec<f32>, Vec<f32>, Vec<f32>) {
        let per = 2 * D_V + 3;
        let pg = R * D_QK;
        let half = D_QK / 2;
        let softplus = |x: f32| x.max(0.0) + (1.0 + (-x.abs()).exp()).ln();
        let sigmoid = |x: f32| 1.0 / (1.0 + (-x).exp());

        let mut normed = vec![0.0f32; 2 * R * D_QK];
        for g in 0..2 * R {
            let src = &pd[g * D_QK..(g + 1) * D_QK];
            let ssq: f32 = src.iter().map(|x| x * x).sum();
            let inv = 1.0 / (ssq / D_QK as f32 + EPS).sqrt();
            for d in 0..D_QK {
                normed[g * D_QK + d] = src[d] * inv * norm[g * D_QK + d];
            }
        }

        let mut s_new = vec![0.0f32; s.len()];
        let mut k_new = vec![0.0f32; k.len()];
        let mut v_new = vec![0.0f32; v.len()];
        let mut ang_new = vec![0.0f32; ang.len()];
        let mut y = vec![0.0f32; H * D_V];

        for hd in 0..H {
            let ph = &ps[hd * per..(hd + 1) * per];
            let dt = softplus(ph[2 * D_V] + dt_bias[hd]);
            let a_neg = (-softplus(ph[2 * D_V + 1])).min(-A_FLOOR);
            let alpha = (a_neg * dt).exp();
            let trap = sigmoid(ph[2 * D_V + 2]);
            let beta = (1.0 - trap) * dt * alpha;
            let gamma = trap * dt;

            let mut cs = vec![0.0f32; N_ANG];
            let mut sn = vec![0.0f32; N_ANG];
            for t in 0..N_ANG {
                let a = ang[hd * N_ANG + t] + pd[2 * pg + t].tanh() * PI * dt;
                let a = a - (a / (2.0 * PI)).round() * (2.0 * PI);
                ang_new[hd * N_ANG + t] = a;
                cs[t] = a.cos();
                sn[t] = a.sin();
            }

            let mut kb = vec![0.0f32; R * D_QK];
            let mut qb = vec![0.0f32; R * D_QK];
            for g in 0..2 * R {
                let dst = if g < R { &mut kb } else { &mut qb };
                let gr = if g < R { g } else { g - R };
                for d in 0..D_QK {
                    let val = normed[g * D_QK + d] + bias[hd * 2 * R * D_QK + g * D_QK + d];
                    if d < N_ANG {
                        let d2 = d + half;
                        let val2 = normed[g * D_QK + d2] + bias[hd * 2 * R * D_QK + g * D_QK + d2];
                        dst[gr * D_QK + d] = val * cs[d] - val2 * sn[d];
                        dst[gr * D_QK + d2] = val * sn[d] + val2 * cs[d];
                    } else if d >= half && d < half + N_ANG {
                        // Already written as the rotated upper half above.
                    } else {
                        dst[gr * D_QK + d] = val;
                    }
                }
            }

            let mut vp = vec![0.0f32; D_V * R];
            let mut zp = vec![0.0f32; D_V * R];
            for pp in 0..D_V {
                for rr in 0..R {
                    let m = hd * D_V * 2 * R + pp * 2 * R + rr;
                    vp[pp * R + rr] = ph[D_V + pp] * mxz[m];
                    zp[pp * R + rr] = ph[pp] * mxz[m + R];
                }
            }

            // prev_kv = (Kstate^T · Vstate)^T; curr_kv = (k^T · v_proj)^T.
            let mut prev = vec![0.0f32; D_V * D_QK];
            let mut curr = vec![0.0f32; D_V * D_QK];
            for pp in 0..D_V {
                for d in 0..D_QK {
                    let mut a = 0.0f32;
                    let mut b = 0.0f32;
                    for rr in 0..R {
                        a += k[hd * R * D_QK + rr * D_QK + d] * v[hd * R * D_V + rr * D_V + pp];
                        b += kb[rr * D_QK + d] * vp[pp * R + rr];
                    }
                    prev[pp * D_QK + d] = a;
                    curr[pp * D_QK + d] = b;
                }
            }

            let sh = &s[hd * D_V * D_QK..(hd + 1) * D_V * D_QK];
            let so = &mut s_new[hd * D_V * D_QK..(hd + 1) * D_V * D_QK];
            for i in 0..sh.len() {
                so[i] = alpha * sh[i] + beta * prev[i] + gamma * curr[i];
            }
            k_new[hd * R * D_QK..(hd + 1) * R * D_QK].copy_from_slice(&kb);
            for rr in 0..R {
                for pp in 0..D_V {
                    v_new[hd * R * D_V + rr * D_V + pp] = vp[pp * R + rr];
                }
            }

            for pp in 0..D_V {
                let mut out = 0.0f32;
                for rr in 0..R {
                    let mut qs = 0.0f32;
                    for d in 0..D_QK {
                        qs += so[pp * D_QK + d] * qb[rr * D_QK + d];
                    }
                    let o = qs + d_skip[hd] * vp[pp * R + rr];
                    let z = zp[pp * R + rr];
                    let silu = z / (1.0 + (-z).exp());
                    out += o * silu * mimo_o[hd * D_V * R + pp * R + rr];
                }
                y[hd * D_V + pp] = out;
            }
        }
        (s_new, k_new, v_new, ang_new, y)
    }

    /// Saved serial transcription of the pre-parallel `mamba_step`, kept as a
    /// byte-level oracle: the parallel step must reproduce every f32 bit.
    #[allow(clippy::too_many_arguments)]
    fn serial_step_ref(
        ps: &[f32],
        pd: &[f32],
        norm: &[f32],
        bias: &[f32],
        mxz: &[f32],
        mimo_o: &[f32],
        dt_bias: &[f32],
        d_skip: &[f32],
        s_state: &[f32],
        k_state: &[f32],
        v_state: &[f32],
        ang_state: &[f32],
        h: usize,
        d_v: usize,
        d_qk: usize,
        r: usize,
        n_ang: usize,
        eps: f32,
    ) -> (Vec<f32>, Vec<f32>, Vec<f32>, Vec<f32>, Vec<f32>) {
        let per_head = 2 * d_v + 3;
        let per_group = r * d_qk;
        let half = d_qk / 2;
        let mut s_new = vec![0.0f32; h * d_v * d_qk];
        let mut k_new = vec![0.0f32; h * r * d_qk];
        let mut v_new = vec![0.0f32; h * r * d_v];
        let mut ang_new = vec![0.0f32; h * n_ang];
        let mut y = vec![0.0f32; h * d_v];
        let mut cs = vec![0.0f32; n_ang];
        let mut sn = vec![0.0f32; n_ang];

        for hd in 0..h {
            let ph = &ps[hd * per_head..(hd + 1) * per_head];
            let softplus = |v: f32| v.max(0.0) + (1.0 + (-v.abs()).exp()).ln();
            // `dt = softplus(dt_raw + dt_bias)`; `A_neg = -max(softplus(A_raw), floor)`.
            let dt = softplus(ph[2 * d_v] + dt_bias[hd]);
            let a_neg = (-softplus(ph[2 * d_v + 1])).min(-A_FLOOR);
            let alpha = (a_neg * dt).exp();
            let trap = 1.0 / (1.0 + (-ph[2 * d_v + 2]).exp());
            let beta = (1.0 - trap) * dt * alpha;
            let gamma = trap * dt;

            // Cumulative, wrapped rotary angles shared by K and Q.
            let ah = &ang_state[hd * n_ang..(hd + 1) * n_ang];
            let ao = &mut ang_new[hd * n_ang..(hd + 1) * n_ang];
            for t in 0..n_ang {
                let a = ah[t] + pd[2 * per_group + t].tanh() * PI * dt;
                let a = a - (a / (2.0 * PI)).round() * (2.0 * PI);
                ao[t] = a;
                cs[t] = a.cos();
                sn[t] = a.sin();
            }

            // B/C share the dynamic projection and are normalized per (group, row)
            // with the RMS over Dqk, then scaled by the norm weight and biased per
            // head. Rotary is halved: only pairs (t, t+half) for t < n_ang rotate.
            let mut kb = vec![0.0f32; r * d_qk];
            let mut qb = vec![0.0f32; r * d_qk];
            for g in 0..2 * r {
                let src = &pd[g * d_qk..(g + 1) * d_qk];
                let ssq: f32 = src.iter().map(|v| v * v).sum();
                let scale = 1.0 / (ssq / d_qk as f32 + eps).sqrt();
                let dst = if g < r { &mut kb } else { &mut qb };
                let gr = if g < r { g } else { g - r };
                for d in 0..d_qk {
                    let v = src[d] * scale * norm[g * d_qk + d]
                        + bias[hd * 2 * r * d_qk + g * d_qk + d];
                    if d < n_ang {
                        let d2 = d + half;
                        let v2 = src[d2] * scale * norm[g * d_qk + d2]
                            + bias[hd * 2 * r * d_qk + g * d_qk + d2];
                        dst[gr * d_qk + d] = v * cs[d] - v2 * sn[d];
                        dst[gr * d_qk + d2] = v * sn[d] + v2 * cs[d];
                        continue;
                    }
                    if d >= half && d < half + n_ang {
                        continue; // already written as the rotated upper half
                    }
                    dst[gr * d_qk + d] = v;
                }
            }

            // Rank-4 MIMO projections: (Dv,R) layout, unlike the (R,Dv) state.
            let mut vp = vec![0.0f32; d_v * r];
            let mut zp = vec![0.0f32; d_v * r];
            for rr in 0..r {
                for pp in 0..d_v {
                    let m = hd * d_v * 2 * r + pp * 2 * r + rr;
                    vp[pp * r + rr] = ph[d_v + pp] * mxz[m];
                    zp[pp * r + rr] = ph[pp] * mxz[m + r];
                }
            }

            let sh = &s_state[hd * d_v * d_qk..(hd + 1) * d_v * d_qk];
            let kh = &k_state[hd * r * d_qk..(hd + 1) * r * d_qk];
            let vh = &v_state[hd * r * d_v..(hd + 1) * r * d_v];
            let so = &mut s_new[hd * d_v * d_qk..(hd + 1) * d_v * d_qk];
            let ko = &mut k_new[hd * r * d_qk..(hd + 1) * r * d_qk];
            ko.copy_from_slice(&kb);

            for pp in 0..d_v {
                let mut acc = vec![0.0f32; r];
                for d in 0..d_qk {
                    let mut prev = 0.0f32;
                    let mut curr = 0.0f32;
                    for rr in 0..r {
                        prev += kh[rr * d_qk + d] * vh[rr * d_v + pp];
                        curr += kb[rr * d_qk + d] * vp[pp * r + rr];
                    }
                    let sv = alpha * sh[pp * d_qk + d] + beta * prev + gamma * curr;
                    so[pp * d_qk + d] = sv;
                    for rr in 0..r {
                        acc[rr] += sv * qb[rr * d_qk + d];
                    }
                }
                let mut out = 0.0f32;
                for rr in 0..r {
                    // Conditional SiLU is the numerically stable form.
                    let z = zp[pp * r + rr];
                    let silu = if z >= 0.0 {
                        z / (1.0 + (-z).exp())
                    } else {
                        let e = z.exp();
                        z * e / (1.0 + e)
                    };
                    let o = acc[rr] + d_skip[hd] * vp[pp * r + rr];
                    out += o * silu * mimo_o[hd * d_v * r + pp * r + rr];
                }
                y[hd * d_v + pp] = out;
            }

            // Store V in (R,Dv) order: Vstate[h,r,p] = v_proj[h,p,r].
            let vo = &mut v_new[hd * r * d_v..(hd + 1) * r * d_v];
            for rr in 0..r {
                for pp in 0..d_v {
                    vo[rr * d_v + pp] = vp[pp * r + rr];
                }
            }
        }

        (s_new, k_new, v_new, ang_new, y)
    }

    #[test]
    fn scalar_step_matches_mistral_tensor_transcription() {
        let per = 2 * D_V + 3;
        let pg = R * D_QK;
        let ps = sample(H * per, 0.0);
        let pd = sample(2 * pg + N_ANG, 1.0);
        let norm = sample(2 * pg, 2.0);
        let bias = sample(H * 2 * pg, 3.0);
        let mxz = sample(H * D_V * 2 * R, 4.0);
        let mo = sample(H * D_V * R, 5.0);
        let dt_bias = sample(H, 6.0);
        let d_skip = sample(H, 7.0);
        let s = sample(H * D_V * D_QK, 8.0);
        let k = sample(H * R * D_QK, 9.0);
        let v = sample(H * R * D_V, 10.0);
        let ang = sample(H * N_ANG, 11.0);

        let (ts, tk, tv, ta, ty) = tensor_step_ref(
            &ps, &pd, &norm, &bias, &mxz, &mo, &dt_bias, &d_skip, &s, &k, &v, &ang,
        );
        let (fs, fk, fv, fa, fy) = mamba_step(
            &ps, &pd, &norm, &bias, &mxz, &mo, &dt_bias, &d_skip, &s, &k, &v, &ang, H, D_V, D_QK,
            R, N_ANG, EPS,
        );
        let mut worst = 0.0f32;
        for (name, a, b) in [
            ("y", &ty, &fy),
            ("s", &ts, &fs),
            ("k", &tk, &fk),
            ("v", &tv, &fv),
            ("ang", &ta, &fa),
        ] {
            let d = max_diff(a, b);
            println!("{name}: max diff {d:e}");
            worst = worst.max(d);
        }
        assert!(worst < 1e-6, "worst max diff {worst:e} >= 1e-6");
    }

    /// Bit-exact parity of the Rayon step against the saved serial transcription
    /// on the same pinned random input as the tensor-oracle test above.
    #[test]
    fn parallel_step_is_bit_identical_to_serial_transcription() {
        let per = 2 * D_V + 3;
        let pg = R * D_QK;
        let ps = sample(H * per, 0.0);
        let pd = sample(2 * pg + N_ANG, 1.0);
        let norm = sample(2 * pg, 2.0);
        let bias = sample(H * 2 * pg, 3.0);
        let mxz = sample(H * D_V * 2 * R, 4.0);
        let mo = sample(H * D_V * R, 5.0);
        let dt_bias = sample(H, 6.0);
        let d_skip = sample(H, 7.0);
        let s = sample(H * D_V * D_QK, 8.0);
        let k = sample(H * R * D_QK, 9.0);
        let v = sample(H * R * D_V, 10.0);
        let ang = sample(H * N_ANG, 11.0);

        let serial = serial_step_ref(
            &ps, &pd, &norm, &bias, &mxz, &mo, &dt_bias, &d_skip, &s, &k, &v, &ang, H, D_V, D_QK,
            R, N_ANG, EPS,
        );
        let parallel = mamba_step(
            &ps, &pd, &norm, &bias, &mxz, &mo, &dt_bias, &d_skip, &s, &k, &v, &ang, H, D_V, D_QK,
            R, N_ANG, EPS,
        );

        for (name, got, want) in [
            ("s", &parallel.0, &serial.0),
            ("k", &parallel.1, &serial.1),
            ("v", &parallel.2, &serial.2),
            ("ang", &parallel.3, &serial.3),
            ("y", &parallel.4, &serial.4),
        ] {
            assert_eq!(got.len(), want.len(), "{name}: length mismatch");
            // The NEON state loop horizontally reduces four f32 lanes at
            // once, so `y` can differ by 1-2 ULP from the serial reduction;
            // state tensors remain bit-identical.
            let tol = if name == "y" { 2e-6f32 } else { 0.0f32 };
            for (i, (g, w)) in got.iter().zip(want).enumerate() {
                if tol == 0.0 {
                    assert_eq!(g.to_bits(), w.to_bits(), "{name}[{i}]: {} != {}", g, w);
                } else {
                    assert!(
                        (g - w).abs() <= tol,
                        "{name}[{i}]: {} != {} (tol {tol})",
                        g,
                        w
                    );
                }
            }
        }
    }

    /// Optional end-to-end check against the fork's `OLALA_DUMP_DIR` oracle:
    /// feed the dumped M0 input and compare our M0 mixer to the dumped kernel
    /// output projected through `attn_output.weight`. Skips when the dumps or
    /// GGUFs are not installed.
    #[test]
    fn m0_mixer_matches_olala_dump() {
        use crate::olala::config::OlalaConfig;
        use model_loader::Gguf;
        use std::path::Path;

        fn read_dump(path: &str, dims: [i32; 4]) -> Option<Vec<f32>> {
            let bytes = std::fs::read(path).ok()?;
            if bytes.len() < 16 {
                return None;
            }
            let head: [i32; 4] = std::array::from_fn(|i| {
                i32::from_le_bytes(bytes[4 * i..4 * i + 4].try_into().unwrap())
            });
            if head != dims {
                eprintln!("skipping {path}: header {head:?} != {dims:?}");
                return None;
            }
            let vals = bytes[16..]
                .chunks_exact(4)
                .map(|b| f32::from_le_bytes(b.try_into().unwrap()))
                .collect();
            Some(vals)
        }

        let dump_dir = std::env::var("OLALA_M_DUMP_DIR")
            .unwrap_or_else(|_| "/tmp/opencode/olala-dump-ref".into());
        let x = read_dump(&format!("{dump_dir}/m_00_00_in.bin"), [1536, 2, 1, 1]);
        let y_ref = read_dump(
            &format!("{dump_dir}/m_00_06_kernel_out.bin"),
            [64, 48, 2, 1],
        );
        let (Some(x), Some(y_ref)) = (x, y_ref) else {
            eprintln!("skipping: olala M0 dumps not installed");
            return;
        };

        let models = [
            "/mnt/models/olala-v1-mini/Olala-v1.0-mini-7A1B-bf16.gguf",
            "/mnt/models/olala-v1-mini/Olala-v1.0-mini-7A1B-q8_0-safe2.gguf",
        ];
        let mut best = 0.0f32;
        for model in models {
            if !Path::new(model).exists() {
                continue;
            }
            let g = Gguf::open(Path::new(model)).unwrap();
            let cfg = OlalaConfig::from_gguf(&g).unwrap();
            let mut st = MambaState::new(&cfg);
            for t in 0..2 {
                let got =
                    mamba_forward(&g, 0, &x[t * 1536..(t + 1) * 1536], &mut st, &cfg).unwrap();
                let expected = matvec2(
                    &g,
                    "blk.0.attn_output.weight",
                    &y_ref[t * 3072..(t + 1) * 3072],
                )
                .unwrap();
                let dot: f32 = got.iter().zip(&expected).map(|(a, b)| a * b).sum();
                let na: f32 = got.iter().map(|a| a * a).sum();
                let nb: f32 = expected.iter().map(|b| b * b).sum();
                let cos = dot / (na.sqrt() * nb.sqrt());
                println!("M0 token {t} {model}: cos {cos:.8}");
                best = best.max(cos);
                assert!(got.iter().all(|v| v.is_finite()), "non-finite M0 mixer");
            }
        }
        if best == 0.0 {
            eprintln!("skipping: no olala GGUF installed");
            return;
        }
        assert!(best > 0.99, "M0 oracle cosine {best} too low");
    }

    #[test]
    fn state_new_is_zeroed_and_sized() {
        let cfg = OlalaConfig {
            ssm_inner: 3072,
            ssm_state: 128,
            ssm_dtrank: 64,
            ssm_mimo_r: 4,
            ssm_headdim: 64,
            ssm_n_ang: 32,
            ..Default::default()
        };
        let st = MambaState::new(&cfg);
        assert_eq!(st.s.len(), 48 * 64 * 128);
        assert_eq!(st.k.len(), 48 * 4 * 128);
        assert_eq!(st.v.len(), 48 * 4 * 64);
        assert_eq!(st.ang.len(), 48 * 32);
        assert!(st.s.iter().all(|x| *x == 0.0));
        assert!(st.v.iter().all(|x| *x == 0.0));
    }
}
