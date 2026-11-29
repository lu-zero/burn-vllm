//! Olala's geodesic residual update.
//!
//! Exact f32 transcription of llama.cpp's `olala_geodesic_kernel` (the oracle path).
//! `g` is projected onto the subspace perpendicular to `x`, then `x` is rotated by
//! an angle derived from `||g_perp|| / ||x||`, the per-layer `scale`/`bias`, and the
//! block index. All reductions use a single f32 accumulator, matching the reference.

/// Largest permitted rotation angle (π/4). There is deliberately **no lower clamp**:
/// a negative bias may flip the sign of the tangent term (llama.cpp is authoritative;
/// mistral.rs' extra `theta0 >= 0` clamp is not reproduced here).
const PI4: f32 = std::f32::consts::FRAC_PI_4;

/// `out = x*cos(theta) + (g - proj_x(g)) * (||x|| / ||g_perp||) * sin(theta)`.
///
/// # Panics
/// Panics if `x` and `g` have different lengths (the caller always passes two
/// hidden-state vectors from the same block).
pub fn geodesic(x: &[f32], g: &[f32], scale: f32, bias: f32, layer: usize) -> Vec<f32> {
    assert_eq!(x.len(), g.len(), "olala: geodesic vectors differ in length");

    // One accumulator per reduction: `Iterator::sum` folds in f32 order.
    let xx = x.iter().map(|&v| v * v).sum::<f32>().max(1e-12);
    let xg = x.iter().zip(g).map(|(&a, &b)| a * b).sum::<f32>();
    let proj = xg / xx;

    let gp: Vec<f32> = g.iter().zip(x).map(|(&gi, &xi)| gi - proj * xi).collect();
    let tn = gp.iter().map(|&d| d * d).sum::<f32>().sqrt().max(1e-8);

    let r = xx.sqrt();
    let r_min = r.max(1e-6);
    let theta0 = (tn / r_min).min(PI4);
    // llama.cpp multiplies by `1/(layer+1)` rather than dividing; keep that
    // rounding, as well as the top-only clamp on both angles.
    let theta = ((theta0 * scale + bias) * (1.0 / (layer + 1) as f32)).min(PI4);

    let c = theta.cos();
    let s = theta.sin() * r / tn;
    x.iter().zip(gp).map(|(&xi, gi)| xi * c + gi * s).collect()
}

#[cfg(test)]
mod tests {
    use super::*;

    fn close(actual: &[f32], expected: &[f64], tol: f64, what: &str) {
        assert_eq!(actual.len(), expected.len(), "{what}: length");
        for (i, (&a, &e)) in actual.iter().zip(expected).enumerate() {
            assert!(
                (a as f64 - e).abs() <= tol,
                "{what}[{i}]: got {a}, expected {e} (±{tol})"
            );
        }
    }

    #[test]
    fn hand_computed_rotation() {
        // x=(3,4), g=(4,3): xx=25, xg=24, proj=0.96, g_perp=(1.12,-0.84),
        // tn=1.4, theta=tn/||x||=0.28 (scale=1, bias=0, layer=0).
        let t = 0.28f64;
        let c = t.cos();
        let s = t.sin() * 5.0 / 1.4;
        let want = [3.0 * c + 1.12 * s, 4.0 * c - 0.84 * s];
        close(
            &geodesic(&[3.0, 4.0], &[4.0, 3.0], 1.0, 0.0, 0),
            &want,
            1e-6,
            "rotation",
        );
    }

    #[test]
    fn negative_theta_is_not_clamped_from_below() {
        // theta0 = min(1, pi/4) = pi/4; bias -1 makes theta negative at layer 0.
        let t = std::f64::consts::FRAC_PI_4 - 1.0;
        let out = geodesic(&[1.0, 0.0], &[0.0, 1.0], 1.0, -1.0, 0);
        close(&out, &[t.cos(), t.sin()], 1e-6, "negative theta");
        assert!(out[1] < 0.0, "negative theta must flip the tangent term");
    }

    #[test]
    fn clamps_on_xx_tn_r_and_theta() {
        // xx = 1e-16 -> clamped to 1e-12, so R = Rmin = 1e-6; the 1e-12 tangent
        // is clamped to 1e-8, giving theta0 = 0.01 and a large tangent scale.
        let out = geodesic(&[1e-8, 0.0], &[0.0, 1e-12], 1.0, 0.0, 0);
        let t = 0.01f64;
        let want = [1e-8 * t.cos(), 1e-12 * (t.sin() * 1e-6 / 1e-8)];
        close(&out, &want, 1e-12, "clamped norms");

        // Both theta clamps: theta0 saturates at pi/4 and the final angle is
        // clamped back to pi/4 despite a far larger scale/bias product. The
        // tangent vector's own length cancels against the 1/tn scale here.
        let out = geodesic(&[1.0, 0.0], &[0.0, 100.0], 10.0, 100.0, 0);
        let t = std::f64::consts::FRAC_PI_4;
        close(&out, &[t.cos(), t.sin()], 1e-6, "theta upper clamp");

        // Layer division: layer=3 -> theta0/4, with theta0 = 1.4/5 = 0.28.
        let theta0 = 1.4f64 / 5.0;
        let t = theta0 / 4.0;
        let c = t.cos();
        let s = t.sin() * 5.0 / 1.4;
        let want = [3.0 * c + 1.12 * s, 4.0 * c - 0.84 * s];
        close(
            &geodesic(&[3.0, 4.0], &[4.0, 3.0], 1.0, 0.0, 3),
            &want,
            1e-6,
            "layer scaling",
        );
    }

    #[test]
    fn zero_tangent_keeps_x() {
        // g parallel to x has no perpendicular component: gp=0 and the 1e-8
        // tangent clamp bounds the scale to 1e8*||x||*sin(theta), but theta=0
        // from theta0 = 1e-8/||x|| -> tiny; with x=(100,0) the output is ~x.
        let out = geodesic(&[100.0, 0.0], &[50.0, 0.0], 1.0, 0.0, 0);
        assert!(out[0] > 99.99 && out[0] < 100.01, "got {}", out[0]);
        assert_eq!(out[1], 0.0);
    }

    #[test]
    #[should_panic(expected = "geodesic vectors differ in length")]
    fn mismatched_lengths_panic() {
        geodesic(&[1.0, 2.0], &[1.0], 1.0, 0.0, 0);
    }
}
