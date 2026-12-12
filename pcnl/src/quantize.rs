//! Stage 2b of `pcnl/RESEARCH_PLAN.md`: serving a member or a student at a
//! declared bit-width.
//!
//! The artifact is a **grid**, not a floating-point format: symmetric
//! round-to-nearest with one scale per block. That keeps the bytes reproducible
//! without depending on a kernel's rounding, which is the only way a gate can be
//! closed on the artifact that is actually served.
//!
//! Two measured quantities carry the stage's argument:
//!
//! * `rho = ‖q‖_F / ‖w‖_F`, the **reconstruction-norm ratio**. In a normalized
//!   (`model::Variant::Cosine`) member the forward map sees only
//!   `Ŵ = W/(‖W‖_F + ε)`, so the radius is a gauge direction — but a quantizer
//!   that *shrinks* the radius multiplies the effective step size by `≈ 1/ρ`,
//!   because the normalization derivative's norm is `≤ K/‖W‖` and attains it.
//!   [`restore_radius`] is therefore mandatory, not cosmetic, and ρ is reported.
//! * `max_over_rms`, the tail statistic. Normalization bounds the scale, not the
//!   tail: a `d×d` matrix with Gaussian entries and `‖W‖_F = 1` still has
//!   `max|W_ij|/RMS ≈ 2√(ln d)`, so per-tensor 4-bit still pays for the maximum
//!   and per-block scales remain necessary.
//!
//! [`quantize_angular`] is the declared alternative: quantize each row's
//! *direction* on a fixed spherical grid and store one radius per row. It is the
//! geometry used directly, and it is a fixed grid rather than a learned
//! codebook — the plan's "angular codebook" arm, in its cheapest form.

/// A declared grid: `bits` per value, one scale per `block` consecutive values.
///
/// `block == 0` means one scale for the whole slice (the outlier-sensitive
/// per-tensor control).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct QuantSpec {
    pub bits: u8,
    pub block: usize,
}

impl QuantSpec {
    pub fn new(bits: u8, block: usize) -> Self {
        assert!((2..=16).contains(&bits), "bits {bits} outside 2..=16");
        Self { bits, block }
    }

    /// `2^{b-1} - 1`: the largest representable integer at this width, i.e. the
    /// number of steps either side of zero.
    pub fn levels(&self) -> f64 {
        ((1u32 << (self.bits - 1)) - 1) as f64
    }
}

/// One quantized block-structured matrix, already dequantized to `f32`.
#[derive(Clone, Debug)]
pub struct Quantized {
    /// Dequantized values, row-major, same length as the input.
    pub values: Vec<f32>,
    /// The scale of each block, in input order.
    pub scales: Vec<f32>,
    /// `‖q − w‖_F / ‖w‖_F`.
    pub rel_err: f64,
    /// `‖q‖_F / ‖w‖_F`.
    pub rho: f64,
    /// `max|w| / RMS(w)` of the **input**, the tail statistic the gate reports.
    pub max_over_rms: f64,
    /// Largest absolute reconstruction error on any single entry.
    pub max_abs_err: f64,
}

/// Frobenius norm of a flat slice.
pub fn frobenius(w: &[f32]) -> f64 {
    w.iter()
        .map(|v| (f64::from(*v)).powi(2))
        .sum::<f64>()
        .sqrt()
}

/// `max|w| / RMS(w)`; `0` for an all-zero slice (nothing to pay for).
pub fn max_over_rms(w: &[f32]) -> f64 {
    if w.is_empty() {
        return 0.0;
    }
    let rms = frobenius(w) / (w.len() as f64).sqrt();
    if rms == 0.0 {
        return 0.0;
    }
    let m = w.iter().map(|v| f64::from(*v).abs()).fold(0.0, f64::max);
    m / rms
}

/// Quantize one matrix with [`QuantSpec`]; scales come from the weights and
/// nothing else, so no test row can leak into a scale.
pub fn quantize(w: &[f32], spec: QuantSpec) -> Quantized {
    let levels = spec.levels();
    let block = if spec.block == 0 || spec.block > w.len() {
        w.len().max(1)
    } else {
        spec.block
    };
    let mut values = vec![0.0f32; w.len()];
    let mut scales = Vec::with_capacity(w.len().div_ceil(block));
    let mut max_abs_err = 0.0f64;
    for chunk in w.chunks(block) {
        let amax = chunk
            .iter()
            .map(|v| f64::from(*v).abs())
            .fold(0.0, f64::max);
        // An all-zero block needs no scale; store 1.0 so the value stays 0 and
        // the scale is not a division by zero.
        let scale = if amax == 0.0 { 1.0 } else { amax / levels };
        let at = scales.len() * block;
        for (i, v) in chunk.iter().enumerate() {
            let q = (f64::from(*v) / scale).round().clamp(-levels, levels);
            let deq = (q * scale) as f32;
            max_abs_err = max_abs_err.max((f64::from(deq) - f64::from(*v)).abs());
            values[at + i] = deq;
        }
        scales.push(scale as f32);
    }
    let qn = frobenius(&values);
    let wn = frobenius(w);
    let rel_err = if wn == 0.0 {
        0.0
    } else {
        frobenius_diff(&values, w) / wn
    };
    let rho = if wn == 0.0 { 1.0 } else { qn / wn };
    let tail = max_over_rms(w);
    Quantized {
        values,
        scales,
        rel_err,
        rho,
        max_over_rms: tail,
        max_abs_err,
    }
}

fn frobenius_diff(a: &[f32], b: &[f32]) -> f64 {
    a.iter()
        .zip(b)
        .map(|(x, y)| (f64::from(*x) - f64::from(*y)).powi(2))
        .sum::<f64>()
        .sqrt()
}

/// Rescale a quantized matrix so its Frobenius norm equals `original_norm`, i.e.
/// restore the radial gauge the forward map does not see.
///
/// This is the copy that may be served: a quantizer that loses radius would
/// otherwise change the effective gradient scale by `≈ 1/ρ` (§Stage 2b item 6).
pub fn restore_radius(q: &Quantized, original_norm: f64) -> Vec<f32> {
    let n = frobenius(&q.values);
    if n == 0.0 || !original_norm.is_finite() {
        return q.values.clone();
    }
    let c = (original_norm / n) as f32;
    q.values.iter().map(|v| v * c).collect()
}

/// Direction-only quantization: each row is projected onto the unit sphere, the
/// direction is quantized on a fixed grid, and the radius is stored separately.
///
/// This is the plan's "pure angular" arm in its cheapest form. It is a fixed
/// grid, not a learned codebook; a learned codebook is an open question (§10).
pub fn quantize_angular(w: &[f32], cols: usize, bits: u8) -> Quantized {
    assert!(cols > 0, "rows must be non-empty");
    assert!(
        w.len().is_multiple_of(cols),
        "slice is not a whole number of rows"
    );
    let levels = ((1u32 << (bits - 1)) - 1) as f64;
    let mut values = vec![0.0f32; w.len()];
    let mut scales = Vec::with_capacity(w.len() / cols);
    let mut max_abs_err = 0.0f64;
    for (r, row) in w.chunks(cols).enumerate() {
        let radius = frobenius(row);
        if radius == 0.0 {
            scales.push(1.0);
            continue;
        }
        scales.push(radius as f32);
        let unit: Vec<f64> = row.iter().map(|v| f64::from(*v) / radius).collect();
        let scale = 1.0 / levels;
        for (c, u) in unit.iter().enumerate() {
            let q = (u / scale).round().clamp(-levels, levels);
            let dir = q * scale;
            let v = (radius * dir) as f32;
            max_abs_err = max_abs_err.max((f64::from(v) - f64::from(row[c])).abs());
            values[r * cols + c] = v;
        }
    }
    let qn = frobenius(&values);
    let wn = frobenius(w);
    let rel_err = if wn == 0.0 {
        0.0
    } else {
        frobenius_diff(&values, w) / wn
    };
    let rho = if wn == 0.0 { 1.0 } else { qn / wn };
    let tail = max_over_rms(w);
    Quantized {
        values,
        scales,
        rel_err,
        rho,
        max_over_rms: tail,
        max_abs_err,
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn ramp(n: usize) -> Vec<f32> {
        (0..n).map(|i| ((i as f32) * 0.37).sin()).collect()
    }

    #[test]
    fn round_trip_is_monotone_in_bits() {
        let w = ramp(1024);
        let e8 = quantize(&w, QuantSpec::new(8, 0)).rel_err;
        let e4 = quantize(&w, QuantSpec::new(4, 0)).rel_err;
        assert!(e8 < e4, "8-bit {e8} should beat 4-bit {e4}");
        // levels = 7 at 4 bits, so the error is at most half a step per entry.
        let step = w.iter().map(|v| f64::from(*v).abs()).fold(0.0, f64::max) / 7.0;
        assert!(e4 < step * (w.len() as f64).sqrt(), "4-bit error {e4}");
    }

    #[test]
    fn blocks_beat_a_per_tensor_scale_with_one_outlier() {
        let mut w = ramp(4096);
        w[1234] = 50.0;
        let per_tensor = quantize(&w, QuantSpec::new(4, 0)).rel_err;
        let blocked = quantize(&w, QuantSpec::new(4, 32)).rel_err;
        assert!(
            blocked < per_tensor,
            "blocked {blocked} should beat per-tensor {per_tensor}"
        );
    }

    #[test]
    fn restore_sets_rho_and_keeps_direction() {
        let w = ramp(1024);
        let q = quantize(&w, QuantSpec::new(4, 32));
        let norm = frobenius(&w);
        let restored = restore_radius(&q, norm);
        assert!((frobenius(&restored) - norm).abs() / norm < 1e-5);
        // Restoring only the radius leaves the *angular* part of the error
        // exactly where quantization put it: the cosine is unchanged.
        let cos = |a: &[f32]| {
            a.iter()
                .zip(&w)
                .map(|(x, y)| f64::from(*x) * f64::from(*y))
                .sum::<f64>()
                / (frobenius(a) * norm)
        };
        assert!(
            (cos(&restored) - cos(&q.values)).abs() < 1e-9,
            "restore must not rotate the artifact"
        );
    }

    #[test]
    fn zero_blocks_are_handled() {
        let w = vec![0.0f32; 64];
        let q = quantize(&w, QuantSpec::new(4, 16));
        assert!(q.values.iter().all(|v| *v == 0.0));
        assert_eq!(q.rho, 1.0);
        assert_eq!(q.max_over_rms, 0.0);
    }

    #[test]
    fn tail_statistic_matches_the_analytic_estimate() {
        // 768x768 Gaussian with ||W||_F = 1: max/RMS ~ 2*sqrt(ln d) ~ 5.16.
        let d = 768usize;
        let mut s = 0u64;
        let w: Vec<f32> = (0..d * d)
            .map(|_| {
                // xorshift-ish deterministic normal via Box-Muller on two draws
                s = s
                    .wrapping_mul(6364136223846793005)
                    .wrapping_add(1442695040888963407);
                let u1 = ((s >> 11) as f64 + 1.0) / (1u64 << 53) as f64;
                s = s
                    .wrapping_mul(6364136223846793005)
                    .wrapping_add(1442695040888963407);
                let u2 = ((s >> 11) as f64 + 1.0) / (1u64 << 53) as f64;
                let z = (-2.0 * u1.ln()).sqrt() * (2.0 * std::f64::consts::PI * u2).cos();
                z as f32
            })
            .collect();
        let norm = frobenius(&w);
        let unit: Vec<f32> = w.iter().map(|v| (f64::from(*v) / norm) as f32).collect();
        let ratio = max_over_rms(&unit);
        assert!(
            (4.0..6.5).contains(&ratio),
            "max/RMS {ratio} outside the analytic band ~5"
        );
    }

    #[test]
    fn angular_grid_quantizes_direction() {
        let cols = 16;
        let w = ramp(cols * 8);
        let q = quantize_angular(&w, cols, 4);
        assert_eq!(q.values.len(), w.len());
        assert!((q.rho - 1.0).abs() < 0.15, "rho {}", q.rho);
        // with 7 levels per coordinate the direction error is bounded
        assert!(q.rel_err < 0.6, "angular error {}", q.rel_err);
    }
}
