//! N8: finite-map defect certificate for the compressed rational flow.
//!
//! For an isometric basis `V`, reduced generator `G` and full columns `HV`,
//! define `D = i V G - H V`. Then
//!
//! ```text
//! ||exp(-itH) psi - V exp(tG) V* psi||
//!   <= ||psi - V V* psi|| + integral_0^t ||D exp(sG) V* psi|| ds
//!   <= leakage + t ||D|| ||V* psi|| exp(omega_+ t),
//! ```
//!
//! where `omega_+ = max(0, lambda_max(Re G))` covers the returned inexact
//! generator. The `f64` path is a measured estimate. [`interval_terms`] repeats
//! it with directed `f64` endpoints, encloses `G = V* H V` from the declared
//! `H` and `V`, and applies a Gershgorin bound to the enclosed Hermitian part.
//! Its `hi` endpoint is therefore a directed bound on the declared finite
//! matrices, but still not a certified enclosure of a physical reduction. The
//! separately measured map error uses nalgebra's Padé exponential and is only a
//! diagnostic witness. Neither path is an unconditional physical-SM certificate:
//! the self-adjoint operator, the physical reduction, and the matrix-specific
//! defect bound remain assumptions.

use crate::sm_bridge::{bind_artifact, canonical_json_sha256, reported_residual, sha256_hex};
use nalgebra::{DMatrix, DVector};
use nested_fock_algebra::exact_inner::{JointOuterBasis, NestedVector};
use num_complex::Complex64 as C;
use serde_json::{Map, Value, json};
use std::collections::{BTreeMap, BTreeSet};

pub const DEFECT_SCHEMA: &str = "sm-defect-certificate/v1";

const SM_DEFECT_PROOF: &[u8] = include_bytes!("../../docs/fixtures/sm_defect_proof.ndjson");

#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Interval {
    pub lo: f64,
    pub hi: f64,
}

/// Round down, but keep an exact zero exact. Without the zero case, summing
/// nonnegative terms would make a lower endpoint `-denorm_min`, which reads as a
/// negative leakage or norm.
fn down(x: f64) -> f64 {
    if x == 0.0 { 0.0 } else { x.next_down() }
}

fn up(x: f64) -> f64 {
    if x == 0.0 { 0.0 } else { x.next_up() }
}

fn add_down(a: f64, b: f64) -> f64 {
    down(a + b)
}

fn add_up(a: f64, b: f64) -> f64 {
    up(a + b)
}

fn mul_down(a: f64, b: f64) -> f64 {
    down(a * b)
}

fn mul_up(a: f64, b: f64) -> f64 {
    up(a * b)
}

// An enclosed numeric carrier: these methods take `self` by value (the type is
// `Copy`) and mirror the scalar operators, so they stay inherent.
#[allow(clippy::should_implement_trait)]
impl Interval {
    pub fn point(x: f64) -> Self {
        assert!(x.is_finite(), "interval endpoints must be finite");
        Self { lo: x, hi: x }
    }
    pub fn add(self, other: Self) -> Self {
        Self {
            lo: add_down(self.lo, other.lo),
            hi: add_up(self.hi, other.hi),
        }
    }
    pub fn sub(self, other: Self) -> Self {
        Self {
            lo: down(self.lo - other.hi),
            hi: up(self.hi - other.lo),
        }
    }
    pub fn neg(self) -> Self {
        Self {
            lo: -self.hi,
            hi: -self.lo,
        }
    }
    pub fn mul(self, other: Self) -> Self {
        let lower = [
            mul_down(self.lo, other.lo),
            mul_down(self.lo, other.hi),
            mul_down(self.hi, other.lo),
            mul_down(self.hi, other.hi),
        ];
        let upper = [
            mul_up(self.lo, other.lo),
            mul_up(self.lo, other.hi),
            mul_up(self.hi, other.lo),
            mul_up(self.hi, other.hi),
        ];
        Self {
            lo: lower.iter().copied().fold(f64::INFINITY, f64::min),
            hi: upper.iter().copied().fold(f64::NEG_INFINITY, f64::max),
        }
    }
    pub fn div_positive(self, divisor: f64) -> Self {
        assert!(divisor > 0.0, "interval division by a positive constant");
        Self {
            lo: down(self.lo / divisor),
            hi: up(self.hi / divisor),
        }
    }
    pub fn square_upper(self) -> f64 {
        mul_up(self.lo, self.lo).max(mul_up(self.hi, self.hi))
    }
    pub fn sqrt_upper(self) -> f64 {
        up(self.hi.max(0.0).sqrt())
    }
    pub fn exp_upper(self) -> f64 {
        up(self.hi.exp())
    }
    pub fn max0(self) -> f64 {
        self.hi.max(0.0)
    }
    /// Outward-rounded `max(0, lambda_max(sym part))` is supplied by the caller.
    pub fn nonnegative(self) -> Option<Self> {
        (self.lo.is_finite() && self.hi.is_finite() && self.lo >= 0.0).then_some(self)
    }
}

#[derive(Clone, Copy, Debug, PartialEq)]
pub struct ComplexInterval {
    pub re: Interval,
    pub im: Interval,
}

#[allow(clippy::should_implement_trait)]
impl ComplexInterval {
    pub fn point(x: C) -> Self {
        Self {
            re: Interval::point(x.re),
            im: Interval::point(x.im),
        }
    }
    pub fn add(self, other: Self) -> Self {
        Self {
            re: self.re.add(other.re),
            im: self.im.add(other.im),
        }
    }
    pub fn mul(self, other: Self) -> Self {
        Self {
            re: self.re.mul(other.re).sub(self.im.mul(other.im)),
            im: self.re.mul(other.im).add(self.im.mul(other.re)),
        }
    }
    pub fn sub(self, other: Self) -> Self {
        self.add(ComplexInterval {
            re: other.re.neg(),
            im: other.im.neg(),
        })
    }
    pub fn scale(self, factor: C) -> Self {
        self.mul(Self::point(factor))
    }
    pub fn norm_square_upper(self) -> f64 {
        add_up(self.re.square_upper(), self.im.square_upper())
    }
}

/// One term per error component. `evolution_bound` is the Duhamel state bound
/// `leakage + time * defect_action_envelope`; the remaining fields stay
/// separate so a reader can see what was priced.
#[derive(Clone, Debug)]
pub struct DefectTerms {
    pub initial_leakage: f64,
    pub defect_frobenius: f64,
    /// `||D c||` for the projected seed coefficients, rather than the
    /// worst-case full-column Frobenius norm. This is a diagnostic; the
    /// certified bound still uses `defect_frobenius`.
    pub defect_seed_action: f64,
    /// Resolution-converged estimate of `sup_{0<=s<=time} ||D exp(sG) c||`,
    /// sampled along the returned trajectory rather than derived from
    /// `||D G||_F ||c|| exp(omega_+ time)`. The analytic product is deliberately
    /// **not** used: every entry of a SIRK generator `G = gamma I - B^-1`
    /// carries the shift while `exp(sG)` stays `O(1)`, so the product prices
    /// the shift (measured `||D G||_F ~ 1.5e4` against a trajectory maximum of
    /// `3.6`). Still a measured estimate, not an enclosure.
    pub defect_action_envelope: f64,
    /// Retained for the record: identical to `evolution_bound`, whose formula
    /// is now this state-dependent bound.
    pub state_weighted_bound: f64,
    pub seed_norm: f64,
    pub reduced_growth: f64,
    pub flow_growth: f64,
    pub time: f64,
    /// `leakage + time * defect_action_envelope`: bounds `||e(t)||` through the
    /// Duhamel representation with the sampled defect action.
    pub evolution_bound: f64,
    /// `leakage + time * defect_frobenius * seed_norm * flow_growth`: the
    /// conservative uniform-column bound. It is the shifted analytic product,
    /// so it prices the generator's scale as well as the defect; it is kept
    /// under its own name now that `evolution_bound` samples the trajectory,
    /// because a record that only carries the tighter estimate cannot show what
    /// the worst-case column argument gives.
    pub frobenius_product_bound: f64,
}

impl DefectTerms {
    /// The measured fields at their reported precision.
    ///
    /// `to_json` and `certificate_json` both build records from this map, so the
    /// two cannot report different digits for the same measurement. `time` is an
    /// input and stays exact; the interval endpoints elsewhere in the record are
    /// directed and are never rounded.
    fn reported_fields(&self) -> Vec<(&'static str, f64)> {
        vec![
            ("initial_leakage", reported_residual(self.initial_leakage)),
            ("defect_frobenius", reported_residual(self.defect_frobenius)),
            (
                "defect_seed_action",
                reported_residual(self.defect_seed_action),
            ),
            (
                "defect_action_envelope",
                reported_residual(self.defect_action_envelope),
            ),
            (
                "state_weighted_bound",
                reported_residual(self.state_weighted_bound),
            ),
            ("seed_norm", reported_residual(self.seed_norm)),
            ("reduced_growth", reported_residual(self.reduced_growth)),
            ("flow_growth", reported_residual(self.flow_growth)),
            ("evolution_bound", reported_residual(self.evolution_bound)),
            (
                "frobenius_product_bound",
                reported_residual(self.frobenius_product_bound),
            ),
        ]
    }

    pub fn to_json(&self, extra: Value) -> Value {
        let mut record = Map::new();
        for (key, value) in self.reported_fields() {
            record.insert(key.into(), json!(value));
        }
        record.insert("time".into(), json!(self.time));
        record.insert("extra".into(), extra);
        Value::Object(record)
    }
}

fn add_scaled(out: &mut NestedVector, state: &NestedVector, factor: C) {
    for (basis, amplitude) in state {
        let value = out.entry(basis.clone()).or_default();
        *value += *amplitude * factor;
        if *value == C::new(0.0, 0.0) {
            out.remove(basis);
        }
    }
}

fn joint_norm(state: &NestedVector) -> f64 {
    state
        .values()
        .map(|amplitude| amplitude.norm_sqr())
        .sum::<f64>()
        .sqrt()
}

/// Componentwise complex conjugation of a nested vector.
///
/// For a real symmetric `(H, ψ)` in the Mehler basis the adjoint flow is the
/// conjugate of the forward flow, `e^{+i(t−s)H}ψ = overline{e^{−i(t−s)H}ψ}`.
/// The Duhamel return-amplitude overlap needs the **adjoint** flow, so the
/// reduced vector `w(t−s) ≈ e^{−i(t−s)H}ψ` must be conjugated before it is
/// paired with the defect action. Using `w(t−s)` unconjugated evaluates the
/// wrong time sign.
pub fn conjugate_nested(state: &NestedVector) -> NestedVector {
    state
        .iter()
        .map(|(basis, amplitude)| (basis.clone(), amplitude.conj()))
        .collect()
}

fn inner(a: &NestedVector, b: &NestedVector) -> C {
    a.iter()
        .filter_map(|(basis, x)| b.get(basis).map(|y| x.conj() * y))
        .sum()
}

/// Apply `D = i V G - H V` to a reduced coefficient vector, returning the
/// full-space defect vector. This is the state-dependent object behind the
/// integral bound; [`defect_frobenius`] is its worst case over the reduced
/// coordinate directions.
pub fn defect_action(
    basis: &[NestedVector],
    full_images: &[NestedVector],
    generator: &DMatrix<C>,
    coefficients: &[C],
) -> NestedVector {
    let rank = basis.len();
    assert_eq!(full_images.len(), rank);
    assert_eq!(coefficients.len(), rank);
    assert_eq!(generator.nrows(), rank);
    assert_eq!(generator.ncols(), rank);
    let mut d = NestedVector::new();
    for column in 0..rank {
        for row in 0..rank {
            let factor = C::i() * generator[(row, column)] * coefficients[column];
            add_scaled(&mut d, &basis[row], factor);
        }
        add_scaled(&mut d, &full_images[column], -coefficients[column]);
    }
    d
}

/// `D = i V G - H V` column by column, with the full (unprojected) `H V`.
///
/// Resolution-converged estimate of `sup_{0<=s<=time} ||D exp(sG) c||`.
///
/// The estimator samples the defect trajectory and refines the grid until the
/// sampled maximum stops moving, then adds the observed last-step change as a
/// remainder. It deliberately does **not** use the analytic Lipschitz product
/// `||D G||_F ||c|| exp(omega_+ time)`: for a SIRK generator `G = gamma I - B^-1`
/// every entry of `G` carries the shift `gamma`, while `exp(sG)` is `O(1)` on
/// the interval, so that product is larger than the defect it bounds by the
/// square of the shift (measured on the phi4 continuous-momentum operator:
/// `||DG||_F ~ 1.5e4` against a sampled maximum of `3.6`). The sampled route is
/// basis-covariant, shift-free, and — unlike the product — it is bounded by
/// what the returned flow actually does.
///
/// This remains a *measured* estimate, not an enclosure, exactly as the module
/// documents for the `f64` path.
fn defect_action_envelope(
    basis: &[NestedVector],
    full_images: &[NestedVector],
    generator: &DMatrix<C>,
    coefficients: &[C],
    time: f64,
) -> f64 {
    let rank = coefficients.len();
    let seed = DVector::from_iterator(rank, coefficients.iter().copied());
    let sample = |s: f64| -> f64 {
        let evolved = (generator * C::new(s, 0.0)).exp() * &seed;
        joint_norm(&defect_action(
            basis,
            full_images,
            generator,
            evolved.as_slice(),
        ))
    };
    // Small reduced systems (the phi4 cells are rank 4) can afford a fine grid;
    // larger ones stop earlier so the certificate stays a small multiple of the
    // solve it prices.
    let max_steps = if rank <= 8 { 4096 } else { 256 };
    sampled_sup(&sample, time, max_steps)
}

/// Resolution-converged estimate of `sup_{0<=s<=time} f(s)`: double the grid
/// until the sampled maximum stops moving, then add the observed last-step
/// change as the remainder. Shared by the SM cell path and the finite fixture
/// so the two cannot drift apart.
fn sampled_sup(sample: &impl Fn(f64) -> f64, time: f64, max_steps: usize) -> f64 {
    if time <= 0.0 || time.is_nan() {
        return sample(0.0);
    }
    let tolerance = 1e-3;
    let mut steps = 8usize;
    let mut previous = 0.0f64;
    loop {
        let mut maximum = 0.0f64;
        for index in 0..=steps {
            maximum = maximum.max(sample(time * index as f64 / steps as f64));
        }
        let change = (maximum - previous).abs();
        if steps >= max_steps || (steps > 8 && change <= tolerance * (1.0 + maximum)) {
            return maximum + change;
        }
        previous = maximum;
        steps *= 2;
    }
}

pub fn defect_frobenius(
    basis: &[NestedVector],
    full_images: &[NestedVector],
    generator: &DMatrix<C>,
) -> f64 {
    let rank = basis.len();
    assert_eq!(full_images.len(), rank);
    assert_eq!(generator.nrows(), rank);
    assert_eq!(generator.ncols(), rank);
    let mut total = 0.0;
    for column in 0..rank {
        let mut d = NestedVector::new();
        for row in 0..rank {
            add_scaled(&mut d, &basis[row], C::i() * generator[(row, column)]);
        }
        add_scaled(&mut d, &full_images[column], C::new(-1.0, 0.0));
        total += d.values().map(|a| a.norm_sqr()).sum::<f64>();
    }
    total.sqrt()
}

/// Largest eigenvalue of the Hermitian part of `G` (nonzero only for the
/// returned inexact generator).
pub fn reduced_growth(generator: &DMatrix<C>) -> f64 {
    let symmetric = (generator + generator.adjoint()) * C::new(0.5, 0.0);
    symmetric
        .symmetric_eigen()
        .eigenvalues
        .iter()
        .copied()
        .fold(f64::NEG_INFINITY, f64::max)
}

/// Point (non-enclosed) defect terms for the actual returned solve.
pub fn defect_terms(
    basis: &[NestedVector],
    full_images: &[NestedVector],
    generator: &DMatrix<C>,
    state: &NestedVector,
    time: f64,
) -> DefectTerms {
    let coefficients: DVector<C> =
        DVector::from_iterator(basis.len(), basis.iter().map(|vector| inner(vector, state)));
    let mut projected = NestedVector::new();
    for (vector, coefficient) in basis.iter().zip(coefficients.iter()) {
        add_scaled(&mut projected, vector, *coefficient);
    }
    let mut residual = state.clone();
    for (basis, amplitude) in &projected {
        let value = residual.entry(basis.clone()).or_default();
        *value -= *amplitude;
    }
    residual.retain(|_, amplitude| *amplitude != C::new(0.0, 0.0));
    let leakage = joint_norm(&residual);
    let seed = coefficients
        .iter()
        .map(|c| c.norm_sqr())
        .sum::<f64>()
        .sqrt();
    let defect = defect_frobenius(basis, full_images, generator);
    let seed_action = joint_norm(&defect_action(
        basis,
        full_images,
        generator,
        coefficients.as_slice(),
    ));
    let action_envelope =
        defect_action_envelope(basis, full_images, generator, coefficients.as_slice(), time);
    let growth = reduced_growth(generator).max(0.0);
    let flow = (growth * time).exp();
    DefectTerms {
        initial_leakage: leakage,
        defect_frobenius: defect,
        defect_seed_action: seed_action,
        defect_action_envelope: action_envelope,
        state_weighted_bound: leakage + time * action_envelope,
        seed_norm: seed,
        reduced_growth: growth,
        flow_growth: flow,
        time,
        // State norm: Duhamel gives `||e(t)|| <= leakage + int_0^t ||D exp(sG) c|| ds`,
        // which is the sampled defect action integrated over the interval. The
        // Frobenius product `defect * seed * flow` stays reported (and feeds the
        // interval enclosure), but it prices the worst reduced direction rather
        // than the trajectory and carries the shift scale.
        evolution_bound: leakage + time * action_envelope,
        frobenius_product_bound: leakage + time * defect * seed * flow,
    }
}

// ---------------------------------------------------------------------------
// Amplitude-overlap bound
// ---------------------------------------------------------------------------

/// Amplitude (not state-norm) defect bound for a return probability.
///
/// A probability is quadratic in an amplitude, so
/// `| |a|^2 - |b|^2 | <= 2|a - b| + |a - b|^2` for `|a|,|b| <= 1`: pricing the
/// amplitude difference `A = <psi|psi(t)> - <psi|w(t)>` directly, instead of
/// `||e(t)||`, removes the near-orthogonality penalty that makes the state
/// bound unusable for probability responses.
///
/// Variation of constants gives `A = <psi|e(t)>` with
/// `e(t) = e^{-itH}ell - int_0^t e^{-i(t-s)H} r(s) ds` and
/// `r(s) = D exp(sG) c`. Splitting the exact evolved seed `u(tau) = e^{-itau H}psi`
/// into the computable reduced flow `w(tau) = V exp(tau G) c` plus an error of
/// norm `||e(tau)|| <= int_0^tau ||r||` yields
///
/// ```text
/// |A| <= ||ell|| + int_0^t |<w(t-s)|r(s)>| ds + (int_0^t ||r(s)|| ds)^2 / 2
/// ```
///
/// * `overlap` is **computed**, not majorised: it is the one place where the
///   defect's oscillation can cancel against the propagated seed, and a
///   Cauchy-Schwarz bound here is what made the state route blind.
/// * `replacement` is the price of substituting the reduced flow for the exact
///   one; since the double integral over `sigma + s <= t` is half the square, it
///   is `(int ||r||)^2 / 2`. This term is what remains after the overlap, and it
///   is the honest floor of a defect-only certificate.
///
/// Point f64 estimate: exact `exp`/`G` and floating arithmetic remain
/// assumptions, and the quadrature is converged, not enclosed.
#[derive(Clone, Debug)]
pub struct AmplitudeBound {
    /// `||ell||`: how much of the seed lies outside the Krylov basis.
    pub initial_leakage: f64,
    /// `int_0^t ||r(s)|| ds`.
    pub defect_action_integral: f64,
    /// `int_0^t |<w(t-s)|r(s)>| ds`, the computed overlap.
    pub overlap_integral: f64,
    /// `int_0^t (int_0^{t-s} ||r||) ||r(s)|| ds`, the price of substituting the
    /// reduced flow for the exact one. Bounded above by `(int ||r||)^2 / 2`
    /// (the whole square is twice the triangle), and computed rather than
    /// majorised: the defect grows with `s` here, so the accumulated norm is
    /// smallest exactly where `||r(s)||` is largest.
    pub replacement_integral: f64,
    /// The symmetric majorant `(int_0^t ||r|| ds)^2 / 2`, kept for comparison.
    pub replacement_majorant: f64,
    /// `leakage + overlap + replacement`.
    pub amplitude_bound: f64,
    /// `2 * amplitude_bound + amplitude_bound^2`.
    pub probability_bound: f64,
    /// Quadrature panels used for the converged estimate.
    pub panels: usize,
    pub time: f64,
}

impl AmplitudeBound {
    /// The measured fields at their reported precision, matching
    /// [`DefectTerms`]. `panels` is a count and `time` is an input, so both stay
    /// exact.
    pub fn to_json(&self) -> serde_json::Value {
        serde_json::json!({
            "initial_leakage": reported_residual(self.initial_leakage),
            "defect_action_integral": reported_residual(self.defect_action_integral),
            "overlap_integral": reported_residual(self.overlap_integral),
            "replacement_integral": reported_residual(self.replacement_integral),
            "replacement_majorant": reported_residual(self.replacement_majorant),
            "amplitude_bound": reported_residual(self.amplitude_bound),
            "probability_bound": reported_residual(self.probability_bound),
            "panels": self.panels,
            "time": self.time,
        })
    }
}

/// See [`AmplitudeBound`]. `basis`, `full_images`, `generator` and `state` are
/// exactly the arguments of [`defect_terms`], so both bounds can be formed from
/// one solve.
pub fn amplitude_terms(
    basis: &[NestedVector],
    full_images: &[NestedVector],
    generator: &DMatrix<C>,
    state: &NestedVector,
    time: f64,
) -> AmplitudeBound {
    let rank = basis.len();
    let coefficients = DVector::from_iterator(rank, basis.iter().map(|v| inner(v, state)));
    let mut projected = NestedVector::new();
    for (vector, coefficient) in basis.iter().zip(coefficients.iter()) {
        add_scaled(&mut projected, vector, *coefficient);
    }
    let mut residual = state.clone();
    for (label, amplitude) in &projected {
        let value = residual.entry(label.clone()).or_default();
        *value -= *amplitude;
    }
    residual.retain(|_, amplitude| *amplitude != C::new(0.0, 0.0));
    let leakage = joint_norm(&residual);
    let seed = DVector::from_iterator(rank, coefficients.iter().copied());
    let flow =
        |tau: f64, seed: &DVector<C>| -> DVector<C> { (generator * C::new(tau, 0.0)).exp() * seed };
    let state_at = |coef: &DVector<C>| -> NestedVector {
        let mut out = NestedVector::new();
        for (vector, c) in basis.iter().zip(coef.iter()) {
            add_scaled(&mut out, vector, *c);
        }
        out
    };
    // Integrands: `||r(s)||` and `|<w(t-s)|r(s)>|`.
    let norms = |s: f64| -> (f64, f64) {
        let r = defect_action(basis, full_images, generator, flow(s, &seed).as_slice());
        // Adjoint flow: `⟨ψ, e^{-i(t-s)H} r⟩ = ⟨e^{+i(t-s)H}ψ, r⟩`, and for a
        // real symmetric `(H, ψ)` the adjoint flow is the conjugate of the
        // reduced flow (see [`conjugate_nested`]).
        let w = state_at(&flow(time - s, &seed));
        (joint_norm(&r), inner(&conjugate_nested(&w), &r).norm())
    };
    let max_panels = if rank <= 8 { 4096 } else { 256 };
    let tolerance = 1e-6;
    let mut panels = 16usize;
    let mut previous = (0.0f64, 0.0f64);
    loop {
        // Composite trapezoid: the integrands are analytic on the interval, so
        // this converges geometrically in the panel count.
        let h = time / panels as f64;
        let weights: Vec<f64> = (0..=panels)
            .map(|index| {
                if index == 0 || index == panels {
                    0.5 * h
                } else {
                    h
                }
            })
            .collect();
        let sampled = norms_grid(&norms, time, panels);
        let mut total = (0.0f64, 0.0f64);
        for (index, (norm, overlap)) in sampled.iter().enumerate() {
            total.0 += weights[index] * norm;
            total.1 += weights[index] * overlap;
        }
        let change = ((total.0 - previous.0).abs(), (total.1 - previous.1).abs());
        let converged =
            change.0 <= tolerance * (1.0 + total.0) && change.1 <= tolerance * (1e-3 + total.1);
        if panels >= max_panels || (panels > 16 && converged) {
            let integral = total.0 + change.0;
            let overlap = total.1 + change.1;
            // Replacement: `int_0^t F(t-s) ||r(s)|| ds` with
            // `F(t-s) = int_0^{t-s} ||r||` from a cumulative trapezoid on the
            // same grid, so no extra kernel evaluations are needed.
            let mut cumulative = vec![0.0f64; panels + 1];
            for index in 1..=panels {
                cumulative[index] =
                    cumulative[index - 1] + 0.5 * h * (sampled[index - 1].0 + sampled[index].0);
            }
            let mut replacement = 0.0f64;
            for index in 0..=panels {
                replacement += weights[index] * cumulative[panels - index] * sampled[index].0;
            }
            let majorant = 0.5 * integral * integral;
            let replacement = replacement.min(majorant);
            let amplitude = leakage + overlap + replacement;
            return AmplitudeBound {
                initial_leakage: leakage,
                defect_action_integral: integral,
                overlap_integral: overlap,
                replacement_integral: replacement,
                replacement_majorant: majorant,
                amplitude_bound: amplitude,
                probability_bound: 2.0 * amplitude + amplitude * amplitude,
                panels,
                time,
            };
        }
        previous = total;
        panels *= 2;
    }
}

fn norms_grid(norms: &impl Fn(f64) -> (f64, f64), time: f64, panels: usize) -> Vec<(f64, f64)> {
    (0..=panels)
        .map(|index| norms(time * index as f64 / panels as f64))
        .collect()
}

// ---------------------------------------------------------------------------
// Interval-enclosed amplitude bound
// ---------------------------------------------------------------------------

/// Interval-enclosed version of [`AmplitudeBound`].
///
/// The Duhamel amplitude bound is
///
/// ```text
/// |A| <= ||l|| + int_0^t |<w(t-s)|r(s)>| ds + (int_0^t ||r|| ds)^2 / 2,
/// ```
///
/// and each piece is enclosed here with outward-rounded [`Interval`] endpoints:
///
/// * `initial_leakage` repeats the directed `||psi - sum c_j v_j||` enclosure;
/// * the two integrals are computed **exactly**, not by quadrature: replacing
///   `e^{sG}` by its Taylor polynomial makes `||r(s)||^2` and
///   `|<u(t-s), r(s)>|^2` polynomials in `s`, whose coefficients are formed in
///   `Interval` arithmetic and integrated analytically
///   (`int_0^1 sum_k c_k x^k dx = sum_k c_k/(k+1)`; a partial cell uses
///   `(b^{k+1} - a^{k+1})/(k+1)`). No quadrature nodes and no `f64` Newton
///   iteration enter the enclosure. The only truncation is the exponential
///   tail, bounded from `||G||`, `||D||`, `||V||`, `||c||`; the integrals are
///   then converted to `int ||r||` and `int |<u,r>|` with Cauchy–Schwarz,
///   `int f <= sqrt(t * int f^2)`;
/// * the **signed** pairing `int <u,r>` is enclosed directly: both `u` and `r`
///   are polynomials in the local time, so their inner product is too, and its
///   coefficients are integrated exactly. No absolute value and no
///   `sqrt(t * int |<u,r>|^2)` step is taken, so the term keeps the defect's
///   cancellation against the seed;
/// * `R7` charges the two hypotheses of the Duhamel assembly instead of
///   assuming them. `real_symmetry_defect` is the relative imaginary part of
///   `psi` (the state, not the complex-by-construction SIRK basis, whose shift
///   solves are `z = i gamma`) and adds a relative surcharge that is exactly
///   zero for the real Mehler seed; `orthogonality_defect` measures
///   `||V*V - I||_F` and adds it as a relative surcharge on the charge; the
///   Neumann-series hypothesis `||B^{-1}|| ||DeltaB|| < 1` behind the
///   shift-residual inflation is checked where `B` is formed (`joint_sirk`) and
///   its verified margin is recorded here;
/// * a second-derivative (mean-value) remainder is **not** used: on this
///   operator `max |(|<u,r>|^2)''| ~ ||D||^2 ||G||^2 ~ 1e10` while the measured
///   integrand is `~1e-8`, so that route inflates the charge by nine orders of
///   magnitude and can never certify a 1e-3 response;
/// * the replacement term `int_0^t F(t-s) ||r(s)|| ds` uses a **piecewise**
///   Cauchy-Schwarz bound for `F` on `h/4` cells (converging to the true
///   `int ||r||`) and, for each cell, an interval evaluation of the action
///   polynomial as the sup of `||r||` — a true upper bound on the cell, unlike
///   a sampled mean;
/// * the GMRES residual bound `max shift_solve_error_bounds` inflates the defect
///   and generator norms, because `G` is built from the numerically solved
///   bounded resolvent.
///
/// Scope, stated plainly: every step of the assembly is interval arithmetic
/// over the **declared** `f64` matrices, which enter as exact point intervals;
/// the only widening is directed rounding and the Taylor tail. The declared
/// matrices themselves are not certified physical data: the reduced generator
/// is built from a numerically solved bounded resolvent, and its residual is
/// charged through `generator_inflation` under the Neumann hypothesis that
/// `joint_sirk` verifies (`neumann_shift_margin`) and records here.
#[derive(Clone, Debug)]
pub struct AmplitudeIntervalTerms {
    pub initial_leakage: Interval,
    pub defect_action_integral: Interval,
    pub overlap_integral: Interval,
    pub replacement_integral: Interval,
    /// The Taylor tail of the exponential, the only truncation in the integrals.
    pub truncation_remainder: Interval,
    /// `R7`: the relative imaginary-part defect of `psi`; zero for the real
    /// Mehler seed. The SIRK basis is complex by construction and is not charged.
    pub real_symmetry_defect: Interval,
    /// The surcharge this defect adds to `amplitude_bound`.
    pub real_symmetry_inflation: Interval,
    /// `R7`: `||V*V - I||_F`, charged instead of assuming an exact isometry.
    pub orthogonality_defect: Interval,
    /// The relative surcharge `||V*V - I||_F * (leakage + overlap + replacement)`.
    pub orthogonality_inflation: Interval,
    pub amplitude_bound: Interval,
    pub probability_bound: Interval,
    /// Taylor degree of the exact polynomial integrands.
    pub degree: usize,
    /// `||G||_F` used for the Taylor scaling (a diagnostic of conditioning).
    pub generator_norm: f64,
    /// `||B^{-1}|| ||DeltaB||` verified by `joint_sirk` before the shift-residual
    /// inflation is applied; zero when no bounded resolvent is formed.
    pub neumann_shift_margin: f64,
    pub time: f64,
}

impl AmplitudeIntervalTerms {
    pub fn to_json(&self) -> Value {
        let interval = |value: Interval| json!({ "lo": value.lo, "hi": value.hi });
        json!({
            "initial_leakage": interval(self.initial_leakage),
            "defect_action_integral": interval(self.defect_action_integral),
            "overlap_integral": interval(self.overlap_integral),
            "replacement_integral": interval(self.replacement_integral),
            "truncation_remainder": interval(self.truncation_remainder),
            "real_symmetry_defect": interval(self.real_symmetry_defect),
            "real_symmetry_inflation": interval(self.real_symmetry_inflation),
            "orthogonality_defect": interval(self.orthogonality_defect),
            "orthogonality_inflation": interval(self.orthogonality_inflation),
            "amplitude_bound": interval(self.amplitude_bound),
            "probability_bound": interval(self.probability_bound),
            "degree": self.degree,
            "neumann_shift_margin": self.neumann_shift_margin,
            "time": self.time,
            "rounding": "f64-directed-endpoints",
            "integrand_integration": "exact polynomial interval integration (sum c_k/(k+1)), no quadrature nodes",
            "declared_inputs": "the f64 matrices enter as exact intervals; shift-solve residuals are charged through generator_inflation",
        })
    }
}

/// Outward-rounded interval power of a nonnegative point, by squaring.
fn interval_pow(mut base: Interval, mut exponent: usize) -> Interval {
    let mut result = Interval::point(1.0);
    while exponent > 0 {
        if exponent & 1 == 1 {
            result = result.mul(base);
        }
        base = base.mul(base);
        exponent >>= 1;
    }
    result
}

/// Exact enclosure of `int_a^b sum_k c_k x^k dx` for `0 <= a <= b`, using
/// `int x^k dx = (b^{k+1} - a^{k+1})/(k+1)` in interval arithmetic.
fn integrate_polynomial(coefficients: &[Interval], a: Interval, b: Interval) -> Interval {
    let mut total = Interval::point(0.0);
    for (k, coefficient) in coefficients.iter().enumerate() {
        let weight = interval_pow(b, k + 1)
            .sub(interval_pow(a, k + 1))
            .div_positive((k + 1) as f64);
        total = total.add(coefficient.mul(weight));
    }
    total
}

/// `int_0^1 sum_k c_k x^k dx = sum_k c_k/(k+1)` with directed rounding.
fn integrate_unit(coefficients: &[Interval]) -> Interval {
    let mut total = Interval::point(0.0);
    for (k, coefficient) in coefficients.iter().enumerate() {
        let exact = 1.0 / (k + 1) as f64;
        total = total.add(coefficient.mul(Interval {
            lo: down(exact),
            hi: up(exact),
        }));
    }
    total
}

/// Polynomial product in interval arithmetic (all coefficients upward-rounded).
fn polynomial_product(left: &[Interval], right: &[Interval]) -> Vec<Interval> {
    if left.is_empty() || right.is_empty() {
        return Vec::new();
    }
    let mut product = vec![Interval::point(0.0); left.len() + right.len() - 1];
    for (i, a) in left.iter().enumerate() {
        for (j, b) in right.iter().enumerate() {
            product[i + j] = product[i + j].add(a.mul(*b));
        }
    }
    product
}

/// Interval matrix-vector product.
fn interval_matvec(
    matrix: &[Vec<ComplexInterval>],
    vector: &[ComplexInterval],
) -> Vec<ComplexInterval> {
    matrix
        .iter()
        .map(|row| {
            let mut acc = ComplexInterval::point(C::new(0.0, 0.0));
            for (factor, value) in row.iter().zip(vector) {
                acc = acc.add(factor.mul(*value));
            }
            acc
        })
        .collect()
}

/// Frobenius norm of a list of nested vectors, upward-rounded.
fn nested_frobenius_upper(vectors: &[NestedVector]) -> f64 {
    let mut total = Interval::point(0.0);
    for vector in vectors {
        for amplitude in vector.values() {
            let norm_sq = ComplexInterval::point(*amplitude).norm_square_upper();
            total = total.add(Interval {
                lo: 0.0,
                hi: norm_sq,
            });
        }
    }
    total.sqrt_upper()
}

/// Enclosed amplitude bound. See [`AmplitudeIntervalTerms`].
pub fn amplitude_interval_terms(
    basis: &[NestedVector],
    full_images: &[NestedVector],
    generator: &DMatrix<C>,
    state: &NestedVector,
    time: f64,
    solve_residuals: &[f64],
    neumann_shift_margin: f64,
) -> AmplitudeIntervalTerms {
    let rank = basis.len();
    assert_eq!(full_images.len(), rank);
    assert_eq!(generator.nrows(), rank);
    assert_eq!(generator.ncols(), rank);
    // `R7`: the Neumann-series shift-residual inflation below is only valid
    // under `||B^{-1}|| ||DeltaB|| < 1`, checked where `B` is formed.
    assert!(
        neumann_shift_margin.is_finite() && neumann_shift_margin < 1.0,
        "Neumann shift-residual inflation needs ||B^-1|| ||dB|| < 1, got {neumann_shift_margin:e}"
    );

    // Coefficients c_j = <v_j, psi> and the leakage, in upward-rounded
    // arithmetic over the declared basis and state data. `R7`: the coefficients
    // stay `ComplexInterval`; collapsing each to one `f64` endpoint before the
    // residual and the flow polynomials threw away the enclosure they exist to
    // carry.
    let mut coefficients: Vec<ComplexInterval> = Vec::with_capacity(rank);
    let mut coefficient_square = 0.0_f64;
    for vector in basis {
        let mut acc = ComplexInterval::point(C::new(0.0, 0.0));
        for (label, amplitude) in vector {
            let Some(value) = state.get(label) else {
                continue;
            };
            let conj = ComplexInterval {
                re: Interval::point(amplitude.re),
                im: Interval::point(-amplitude.im),
            };
            acc = acc.add(conj.mul(ComplexInterval::point(*value)));
        }
        coefficient_square = add_up(coefficient_square, acc.norm_square_upper());
        coefficients.push(acc);
    }
    let seed_norm = Interval::point(up(coefficient_square.sqrt()));

    // The residual `psi - sum c_j v_j` in the same interval arithmetic, so the
    // leakage carries the coefficient enclosure into the charge.
    let mut residual: BTreeMap<JointOuterBasis, ComplexInterval> = state
        .iter()
        .map(|(label, amplitude)| (label.clone(), ComplexInterval::point(*amplitude)))
        .collect();
    for (vector, coefficient) in basis.iter().zip(coefficients.iter()) {
        for (label, amplitude) in vector {
            let entry = residual
                .entry(label.clone())
                .or_insert_with(|| ComplexInterval::point(C::new(0.0, 0.0)));
            *entry = entry.sub(coefficient.mul(ComplexInterval::point(*amplitude)));
        }
    }
    let mut leakage_square = 0.0_f64;
    for amplitude in residual.values() {
        leakage_square = add_up(leakage_square, amplitude.norm_square_upper());
    }
    let initial_leakage = Interval::point(up(leakage_square.sqrt()));

    // Directed norms of the declared data.
    let basis_norm = nested_frobenius_upper(basis);
    let defect_columns: Vec<NestedVector> = (0..rank)
        .map(|column| {
            let mut coefficients = vec![C::new(0.0, 0.0); rank];
            coefficients[column] = C::new(1.0, 0.0);
            defect_action(basis, full_images, generator, &coefficients)
        })
        .collect();
    let defect_norm = nested_frobenius_upper(&defect_columns);
    let mut generator_square = 0.0_f64;
    for row in 0..rank {
        for column in 0..rank {
            let value = generator[(row, column)];
            generator_square = add_up(generator_square, value.norm_sqr());
        }
    }
    let generator_norm = up(generator_square.sqrt());
    let solve_error = solve_residuals.iter().copied().fold(0.0_f64, f64::max);
    // The shifted solves produce the bounded-resolvent compression; an inverse
    // error of `eps` perturbs `B^-1` by about `||B^-1||^2 ||dB||`, and `G` by
    // that amount, so the defect columns inherit `~||G||^2 ||V|| eps`.
    let generator_inflation = mul_up(generator_norm, mul_up(basis_norm, solve_error));
    let generator_norm = add_up(generator_norm, generator_inflation);
    let generator_square = mul_up(generator_norm, generator_norm);
    let defect_inflation = mul_up(generator_square, mul_up(basis_norm, solve_error));
    let defect_norm = add_up(defect_norm, defect_inflation);

    let enclosed_generator: Vec<Vec<ComplexInterval>> = (0..rank)
        .map(|row| {
            (0..rank)
                .map(|column| ComplexInterval::point(generator[(row, column)]))
                .collect()
        })
        .collect();
    let spectral_growth = hermitian_growth_upper(&enclosed_generator);
    let growth_upper = spectral_growth.hi.max(0.0);
    let flow = (growth_upper * time).exp();
    let seed = seed_norm.hi;
    let g_time = generator_norm * time;

    // Entire-integrand route. Both integrands are polynomials in `s` once the
    // matrix exponential is replaced by its Taylor polynomial:
    //
    //   r(s) = D e^{sG} c   ~  sum_k s^k (D G^k c) / k!,
    //   u(s) = V e^{(t-s)G} c.
    //
    // `||r(s)||^2` and `|<u(s), r(s)>|^2` are then integrated **exactly** in
    // interval arithmetic (no quadrature nodes, no derivative majorants). The
    // only truncation is the exponential tail, bounded below from `||G||` and
    // `||D||`. This keeps the sampled cancellation that the mean-value route
    // destroys: a second-derivative majorant of `|<u,r>|^2` is `~||D||^2||G||^2`
    // and exceeds the measured integrand by nine orders of magnitude here.
    // Step-wise Taylor enclosure. A single Taylor polynomial over `[0, t]` is
    // unusable here: `||G||_F t` is 10-15, so the series terms reach `~1e8`
    // while the integrands are `~1e-3`, and both the f64 evaluation and the
    // interval widths lose every digit to cancellation. Splitting `[0, t]` into
    // `steps` subintervals with `h ||G|| <= 1/2` keeps every coefficient at
    // `O(||D|| ||c||)`; on each subinterval the integrands are again polynomials
    // in the local time `delta`, so their coefficients are integrated exactly
    // (`R7`: `sum c_k/(k+1)`, no quadrature nodes).
    let degree = 24usize;
    let steps = ((2.0 * g_time).ceil() as usize).max(1);
    let h = time / steps as f64;
    let h_m = h * generator_norm;
    let scale = ComplexInterval::point(C::new(1.0 / generator_norm.max(f64::MIN_POSITIVE), 0.0));
    let normalized: Vec<Vec<ComplexInterval>> = enclosed_generator
        .iter()
        .map(|row| row.iter().map(|entry| entry.mul(scale)).collect())
        .collect();
    let identity: Vec<Vec<ComplexInterval>> = (0..rank)
        .map(|row| {
            (0..rank)
                .map(|column| {
                    ComplexInterval::point(C::new(if row == column { 1.0 } else { 0.0 }, 0.0))
                })
                .collect()
        })
        .collect();
    // `E = sum_{k<K} (h G)^k / k!` in interval arithmetic.
    let mut term = identity.clone();
    let mut step_matrix = identity.clone();
    for k in 1..degree {
        term = interval_matmul(&term, &normalized);
        let factor = Interval::point(h_m / k as f64);
        for row in term.iter_mut() {
            for entry in row.iter_mut() {
                *entry = entry.mul(ComplexInterval {
                    re: factor,
                    im: Interval::point(0.0),
                });
            }
        }
        for (target, source) in step_matrix.iter_mut().zip(term.iter()) {
            for (value, increment) in target.iter_mut().zip(source.iter()) {
                *value = value.add(*increment);
            }
        }
    }
    // Taylor truncation of `e^{hG}`: `(h||G||)^K / K! e^{h||G||}`.
    let mut step_tail = (h_m).exp();
    for k in 1..degree {
        step_tail *= h_m / k as f64;
    }
    let step_tail = up(step_tail);
    for row in step_matrix.iter_mut() {
        for entry in row.iter_mut() {
            entry.re = Interval {
                lo: down(entry.re.lo - step_tail),
                hi: up(entry.re.hi + step_tail),
            };
            entry.im = Interval {
                lo: down(entry.im.lo - step_tail),
                hi: up(entry.im.hi + step_tail),
            };
        }
    }
    // Prefix and suffix products: `Pfx[i] ~ e^{s_i G}`, `Sfx[i] ~ e^{(t-s_i)G}`.
    let mut prefix = Vec::with_capacity(steps + 1);
    prefix.push(identity.clone());
    for i in 0..steps {
        prefix.push(interval_matmul(&step_matrix, &prefix[i]));
    }
    let mut suffix = vec![identity.clone(); steps + 1];
    for i in (0..steps).rev() {
        suffix[i] = interval_matmul(&suffix[i + 1], &step_matrix);
    }

    // A nested-vector label table shared by every polynomial.
    let mut label_set: BTreeSet<JointOuterBasis> = BTreeSet::new();
    for column in &defect_columns {
        label_set.extend(column.keys().cloned());
    }
    for vector in basis {
        label_set.extend(vector.keys().cloned());
    }
    let labels: Vec<JointOuterBasis> = label_set.into_iter().collect();
    let defect_map = |coeff: &[ComplexInterval]| -> Vec<ComplexInterval> {
        labels
            .iter()
            .map(|label| {
                let mut acc = ComplexInterval::point(C::new(0.0, 0.0));
                for (weight, column) in coeff.iter().zip(&defect_columns) {
                    if let Some(amplitude) = column.get(label) {
                        acc = acc.add(weight.mul(ComplexInterval::point(*amplitude)));
                    }
                }
                acc
            })
            .collect()
    };
    let basis_map = |coeff: &[ComplexInterval]| -> Vec<ComplexInterval> {
        labels
            .iter()
            .map(|label| {
                let mut acc = ComplexInterval::point(C::new(0.0, 0.0));
                for (weight, vector) in coeff.iter().zip(basis) {
                    if let Some(amplitude) = vector.get(label) {
                        acc = acc.add(weight.mul(ComplexInterval::point(*amplitude)));
                    }
                }
                acc
            })
            .collect()
    };

    let interval_coefficients: Vec<ComplexInterval> = coefficients.clone();
    // Per-step polynomials in the local time `delta in [0, h]`.
    let mut action_poly: Vec<Vec<Vec<ComplexInterval>>> = Vec::with_capacity(steps);
    let mut adjoint_poly: Vec<Vec<Vec<ComplexInterval>>> = Vec::with_capacity(steps);
    for i in 0..steps {
        let mut r_coeff = interval_matvec(&prefix[i], &interval_coefficients);
        let mut u_coeff = interval_matvec(&suffix[i + 1], &interval_coefficients);
        let mut r_terms = Vec::with_capacity(degree);
        let mut u_terms = Vec::with_capacity(degree);
        r_terms.push(defect_map(&r_coeff));
        u_terms.push(basis_map(&u_coeff));
        for k in 1..degree {
            r_coeff = interval_matvec(&normalized, &r_coeff);
            u_coeff = interval_matvec(&normalized, &u_coeff);
            let factor = Interval::point(h_m / k as f64);
            for value in r_coeff.iter_mut().chain(u_coeff.iter_mut()) {
                *value = value.mul(ComplexInterval {
                    re: factor,
                    im: Interval::point(0.0),
                });
            }
            r_terms.push(defect_map(&r_coeff));
            u_terms.push(basis_map(&u_coeff));
        }
        // `e^{(t-s)G} = e^{(t-s_{i+1})G} e^{(h-delta)G}`, so expand
        // `(h-delta)^k = sum_m C(k,m) h^{k-m} (-1)^m delta^m`.
        let mut u_poly = vec![vec![ComplexInterval::point(C::new(0.0, 0.0)); labels.len()]; degree];
        for (m, poly_row) in u_poly.iter_mut().enumerate() {
            let mut binomial = 1.0_f64;
            let sign = if m % 2 == 0 { 1.0 } else { -1.0 };
            for (k, term) in u_terms.iter().enumerate().skip(m) {
                if k > m {
                    binomial *= k as f64 / (k - m) as f64;
                }
                // Coefficients carry `h^k` (the polynomial is evaluated at the
                // normalised local time `x = delta / h`), so `(h - delta)^k`
                // contributes `binom(k, m) (-1)^m` with no extra power of `h`.
                let weight = sign * binomial;
                for (target, source) in poly_row.iter_mut().zip(term.iter()) {
                    *target = target.add(source.mul(ComplexInterval {
                        re: Interval::point(weight),
                        im: Interval::point(0.0),
                    }));
                }
            }
        }
        action_poly.push(r_terms);
        adjoint_poly.push(u_poly);
    }

    // `R7`: exact polynomial integration, no quadrature nodes. On each Taylor
    // step both integrands are polynomials in the normalised local time
    // `x = delta/h in [0, 1]`:
    //
    //   ||r(x)||^2      = sum_label (Re r_label)^2 + (Im r_label)^2,
    //   <u(x), r(x)>    = sum_label conj(u_label) r_label,
    //
    // so their coefficients are formed in interval arithmetic and integrated
    // analytically (`int_0^1 x^k dx = 1/(k+1)`). The old path evaluated a
    // plain-`f64` Newton Gauss-Legendre rule on the same coefficients; this one
    // has no node iteration and no `f64` intermediate in the enclosure.
    let polynomial_width = 2 * degree - 1;
    let mut action_coefficients: Vec<Vec<Interval>> = Vec::with_capacity(steps);
    let mut step_action: Vec<Interval> = Vec::with_capacity(steps);
    let mut overlap_signed = zero_interval();
    for step in 0..steps {
        let r_poly = &action_poly[step];
        let u_poly = &adjoint_poly[step];
        let mut action = vec![Interval::point(0.0); polynomial_width];
        let mut overlap_re = vec![Interval::point(0.0); polynomial_width];
        let mut overlap_im = vec![Interval::point(0.0); polynomial_width];
        for label in 0..labels.len() {
            let r_re: Vec<Interval> = (0..degree).map(|k| r_poly[k][label].re).collect();
            let r_im: Vec<Interval> = (0..degree).map(|k| r_poly[k][label].im).collect();
            for term in [
                polynomial_product(&r_re, &r_re),
                polynomial_product(&r_im, &r_im),
            ] {
                for (target, value) in action.iter_mut().zip(term.iter()) {
                    *target = target.add(*value);
                }
            }
            let u_re: Vec<Interval> = (0..degree).map(|k| u_poly[k][label].re).collect();
            let u_im: Vec<Interval> = (0..degree).map(|k| u_poly[k][label].im).collect();
            // The bilinear pairing `u r` (not `conj(u) r`): this is the
            // quantity the previous Gauss path formed, and R7 hardens its
            // enclosure rather than redefining the observable. For real
            // `(u, r)` the two agree.
            for (slot, value) in overlap_re
                .iter_mut()
                .zip(polynomial_product(&u_re, &r_re).iter())
            {
                *slot = slot.add(*value);
            }
            for (slot, value) in overlap_re
                .iter_mut()
                .zip(polynomial_product(&u_im, &r_im).iter())
            {
                *slot = slot.sub(*value);
            }
            for term in [
                polynomial_product(&u_re, &r_im),
                polynomial_product(&u_im, &r_re),
            ] {
                for (slot, value) in overlap_im.iter_mut().zip(term.iter()) {
                    *slot = slot.add(*value);
                }
            }
        }
        // The coefficients are in the normalised local time `x = delta/h`, so
        // `int_0^1 poly(x) dx` must be rescaled by `h` to return the integral
        // over the step in `delta` (the old Gauss weights carried `h/2`).
        let step_scale = Interval::point(h);
        overlap_signed = overlap_signed.add(ComplexInterval {
            re: integrate_unit(&overlap_re).mul(step_scale),
            im: integrate_unit(&overlap_im).mul(step_scale),
        });
        step_action.push(integrate_unit(&action).mul(step_scale));
        action_coefficients.push(action);
    }
    // `int_from^to ||r||^2` from the cached per-step coefficients.
    let integrate_segment = |step: usize, lo: f64, hi: f64| -> Interval {
        if hi <= lo {
            return Interval::point(0.0);
        }
        integrate_polynomial(
            &action_coefficients[step],
            Interval {
                lo: down(lo / h),
                hi: up(lo / h),
            },
            Interval {
                lo: down(hi / h),
                hi: up(hi / h),
            },
        )
        .mul(Interval::point(h))
    };
    // `int_from^to ||r||^2` from the cached step polynomials.
    let action_on = |from: f64, to: f64| -> f64 {
        if to <= from {
            return 0.0;
        }
        let mut total = 0.0_f64;
        let mut cursor = from;
        let mut guard = 0usize;
        while cursor < to && guard <= steps + 1 {
            guard += 1;
            let step_index = ((cursor / h).floor() as usize).min(steps - 1);
            let start = step_index as f64 * h;
            let seg_end = to.min(start + h);
            let lo = (cursor - start).max(0.0);
            let hi = (seg_end - start).min(h);
            let value = if hi <= lo {
                0.0
            } else if hi - lo >= h * (1.0 - 1e-12) {
                step_action[step_index].hi.max(0.0)
            } else {
                integrate_segment(step_index, lo, hi).hi.max(0.0)
            };
            total = add_up(total, value);
            if seg_end <= cursor {
                break;
            }
            cursor = seg_end;
        }
        total
    };

    // Rigorous sup of `||r||` on one cell: the action polynomial is evaluated
    // with an **interval** local time, so its range is enclosed rather than
    // sampled. (The previous eight-point mean of squares was an average, not an
    // upper bound.)
    let sup_on_step = |step_index: usize, lo: f64, hi: f64| -> f64 {
        let delta = ComplexInterval {
            re: Interval {
                lo: down(lo / h),
                hi: up(hi / h),
            },
            im: Interval::point(0.0),
        };
        let polynomial = &action_poly[step_index];
        let mut values = polynomial[degree - 1].clone();
        for k in (0..degree - 1).rev() {
            for (value, coefficient) in values.iter_mut().zip(polynomial[k].iter()) {
                *value = value.mul(delta).add(*coefficient);
            }
        }
        let mut square = 0.0_f64;
        for value in &values {
            square = add_up(square, value.norm_square_upper());
        }
        square.max(0.0).sqrt()
    };
    let sup_norm_on = |lower: f64, upper: f64| -> f64 {
        let first = ((lower / h).floor() as usize).min(steps - 1);
        let last = ((upper / h).floor() as usize).min(steps - 1);
        let mut sup = 0.0_f64;
        for step_index in first..=last {
            let start = step_index as f64 * h;
            let lo = (lower - start).max(0.0);
            let hi = (upper - start).min(h);
            if hi > lo {
                sup = sup.max(sup_on_step(step_index, lo, hi));
            }
        }
        up(sup)
    };

    // Taylor tail over the whole interval: `steps` local truncations.
    let steps_f = steps as f64;
    let tail_plain = up(steps_f * step_tail / (1.0 - (h_m / (degree as f64 + 1.0)).min(0.5)));
    let action_scale = defect_norm * seed * flow;
    let adjoint_scale = basis_norm * seed * flow;
    let action_tail = Interval::point(mul_up(
        2.0 * time,
        mul_up(action_scale, mul_up(action_scale, tail_plain)),
    ));
    let overlap_tail = Interval::point(mul_up(
        time,
        mul_up(
            2.0,
            mul_up(
                mul_up(action_scale, adjoint_scale),
                add_up(
                    mul_up(adjoint_scale, mul_up(action_scale, tail_plain)),
                    mul_up(action_scale, mul_up(adjoint_scale, tail_plain)),
                ),
            ),
        ),
    ));
    let truncation_remainder = action_tail.add(overlap_tail);
    // The overlap term is the **signed** integral: taking its interval extremes
    // keeps whatever cancellation the defect has against the propagated seed,
    // instead of bounding `int |<u,r>|` through `sqrt(t * int |<u,r>|^2)`.
    let abs_re = overlap_signed.re.lo.abs().max(overlap_signed.re.hi.abs());
    let abs_im = overlap_signed.im.lo.abs().max(overlap_signed.im.hi.abs());
    let overlap_magnitude = up(add_up(mul_up(abs_re, abs_re), mul_up(abs_im, abs_im)).sqrt());
    let overlap_integral = Interval::point(add_up(overlap_magnitude, overlap_tail.hi));

    // `int_0^tau ||r||` from a **piecewise** Cauchy-Schwarz bound on the step
    // cells. On each cell the inequality `int f <= sqrt(|cell| int f^2)` is
    // sharp because `f = ||r||` is nearly constant there; the single-interval
    // form `sqrt(tau int ||r||^2)` loses a factor whenever the defect density
    // is peaked, and this bound is what multiplies every replacement cell.
    // One cell per Taylor step: the cell boundaries then coincide with the
    // cached step integrals, so `F` costs no extra Gauss evals (a finer cell
    // grid buys well under 1% on the replacement term and several seconds).
    let cells = steps;
    let cell_width = time / cells as f64;
    let mut cumulative = Vec::with_capacity(cells + 1);
    cumulative.push(0.0_f64);
    for cell in 0..cells {
        let square = action_on(cell as f64 * cell_width, (cell + 1) as f64 * cell_width);
        let piece = up(mul_up(cell_width, square).max(0.0).sqrt());
        cumulative.push(add_up(cumulative[cell], piece));
    }
    let tail_norm = up(mul_up(time, action_tail.hi.max(0.0)).sqrt());
    let norm_integral = |tau: f64| -> f64 {
        if tau <= 0.0 {
            return 0.0;
        }
        let full = ((tau / cell_width).floor() as usize).min(cells);
        let mut total = cumulative[full];
        let remainder = tau - full as f64 * cell_width;
        if remainder > 0.0 && full < cells {
            let square = action_on(full as f64 * cell_width, tau);
            total = add_up(total, up(mul_up(remainder, square).max(0.0).sqrt()));
        }
        add_up(total, tail_norm)
    };
    let defect_action_integral = Interval::point(norm_integral(time));

    // Replacement term: `int_0^t F(t-s) ||r(s)|| ds` with `F(tau) =
    // int_0^tau ||r||`. `F(t-s)` decreases in `s`, so the left endpoint of each
    // cell times the sup of `||r||` on that cell encloses the integral and
    // recovers the measured triangular value (the symmetric majorant
    // `(int ||r||)^2 / 2` is 6.8x larger here, because the defect density is
    // concentrated near `t`).
    // `F` is smooth, so its cell can stay at the Taylor-step width (cached);
    // `||r||` is what varies inside a step, so the sup is taken on quarters of
    // that cell. `F(t - s)` decreases in `s`, so the coarse left endpoint is
    // still an upper bound for its fine sub-cells.
    let sup_per_cell = 4usize;
    let sup_cells = sup_per_cell * cells;
    let sup_width = time / sup_cells as f64;
    let mut replacement = 0.0_f64;
    let sup_inflation = up(action_tail.hi.max(0.0).sqrt());
    for cell in 0..sup_cells {
        let lower = cell as f64 * sup_width;
        let upper = (cell + 1) as f64 * sup_width;
        let sup = add_up(sup_norm_on(lower, upper), sup_inflation);
        let coarse = (cell as f64 * sup_width / cell_width).floor() as usize;
        let remaining = norm_integral(time - (coarse as f64 * cell_width));
        replacement = add_up(replacement, mul_up(mul_up(remaining, sup), sup_width));
    }
    let replacement_integral = Interval::point(up(replacement));

    // --- R7: charge the isometry and real-symmetry hypotheses. ---
    //
    // `orthogonality_defect = ||V*V - I||_F` is measured here rather than
    // assumed: the Duhamel assembly replaces `psi` by `V c` and converts norms
    // through `V`, which an inexact frame perturbs. The defect is charged as a
    // relative surcharge on the whole charge (exactly zero for an exact frame).
    let mut gram_defect_square = 0.0_f64;
    for i in 0..rank {
        for j in 0..rank {
            let target = C::new(if i == j { 1.0 } else { 0.0 }, 0.0);
            let deviation = inner(&basis[i], &basis[j]) - target;
            gram_defect_square = add_up(gram_defect_square, deviation.norm_sqr());
        }
    }
    let orthogonality_defect = Interval::point(up(gram_defect_square.sqrt()));
    let pre_charge = initial_leakage
        .add(overlap_integral)
        .add(replacement_integral);
    let orthogonality_inflation =
        Interval::point(mul_up(orthogonality_defect.hi, pre_charge.hi.max(0.0)));

    // Real symmetry of `(H, psi)` is the hypothesis of the Q6 conjugation
    // identity. Neither `V` nor `HV` can test it here: a Hashimoto shift solve
    // is complex (`z = i gamma`), so the SIRK basis and its images are complex
    // **by construction** even for a real `H`, and charging their imaginary
    // parts would charge the solver, not the physics. The state `psi` is the
    // one input this function sees whose reality the identity requires, so the
    // defect is its relative imaginary part; it is exactly zero for the real
    // Mehler seed and the surcharge never multiplies the exponentially large
    // `exp(omega t)` used only for the Taylor tail.
    let mut state_imag = 0.0_f64;
    for amplitude in state.values() {
        state_imag = state_imag.max(amplitude.im.abs());
    }
    let seed_real = seed_norm.hi.max(f64::MIN_POSITIVE);
    let imag_relative = state_imag / seed_real;
    let real_symmetry_defect = Interval::point(imag_relative);
    let real_symmetry_inflation =
        Interval::point(mul_up(mul_up(2.0, imag_relative), pre_charge.hi.max(0.0)));

    // The amplitude bound is `leakage + overlap + replacement`, plus the two
    // R7 surcharges (both identically zero for a real isometry).
    let amplitude_bound = pre_charge
        .add(real_symmetry_inflation)
        .add(orthogonality_inflation);
    let probability_bound = Interval {
        lo: add_down(
            mul_down(2.0, amplitude_bound.lo),
            mul_down(amplitude_bound.lo, amplitude_bound.lo),
        ),
        hi: add_up(
            mul_up(2.0, amplitude_bound.hi),
            mul_up(amplitude_bound.hi, amplitude_bound.hi),
        ),
    };
    AmplitudeIntervalTerms {
        initial_leakage,
        defect_action_integral,
        overlap_integral,
        replacement_integral,
        truncation_remainder,
        real_symmetry_defect,
        real_symmetry_inflation,
        orthogonality_defect,
        orthogonality_inflation,
        amplitude_bound,
        probability_bound,
        degree,
        generator_norm,
        neumann_shift_margin,
        time,
    }
}

// ---------------------------------------------------------------------------
// Two-seed transition-amplitude enclosure (`X3a`)
// ---------------------------------------------------------------------------

/// Public result of [`transition_amplitude_interval_terms`].  The four upper
/// bounds mirror the four right-hand-side terms of
/// `BookProof.Phi4.duhamel_transition_amplitude_bound_near`:
/// `‖ψi - wi 0‖ * ‖ψf‖`, the coherent overlap integral, the final-path
/// residual integral, and the final-seed near-real mismatch integral.
#[derive(Clone, Debug)]
pub struct TransitionIntervalTerms {
    pub initial_leakage_term: Interval,
    pub coherent_integral: Interval,
    pub final_residual_term: Interval,
    pub near_seed_mismatch: Interval,
    pub near_seed_term: Interval,
    pub amplitude_bound: Interval,
    pub initial_path_leakage: Interval,
    pub final_path_leakage: Interval,
    pub initial_residual_integral: Interval,
    pub final_residual_integral_only: Interval,
    pub final_seed_norm: Interval,
    pub degree: usize,
    pub initial_generator_norm: f64,
    pub final_generator_norm: f64,
    pub initial_neumann_margin: f64,
    pub final_neumann_margin: f64,
    pub time: f64,
}

impl TransitionIntervalTerms {
    pub fn to_json(&self) -> Value {
        let interval = |value: Interval| json!({ "lo": value.lo, "hi": value.hi });
        json!({
            "initial_leakage_term": interval(self.initial_leakage_term),
            "coherent_integral": interval(self.coherent_integral),
            "final_residual_term": interval(self.final_residual_term),
            "near_seed_mismatch": interval(self.near_seed_mismatch),
            "near_seed_term": interval(self.near_seed_term),
            "amplitude_bound": interval(self.amplitude_bound),
            "initial_path_leakage": interval(self.initial_path_leakage),
            "final_path_leakage": interval(self.final_path_leakage),
            "initial_residual_integral": interval(self.initial_residual_integral),
            "final_residual_integral_only": interval(self.final_residual_integral_only),
            "final_seed_norm": interval(self.final_seed_norm),
            "degree": self.degree,
            "initial_generator_norm": self.initial_generator_norm,
            "final_generator_norm": self.final_generator_norm,
            "initial_neumann_margin": self.initial_neumann_margin,
            "final_neumann_margin": self.final_neumann_margin,
            "time": self.time,
            "rounding": "f64-directed-endpoints",
        })
    }
}

/// Private per-seed path enclosure: defect residual polynomials and their
/// integrated norm, mirroring the polynomial machinery of
/// [`amplitude_interval_terms`] for one seed.
struct PathEnclosure {
    degree: usize,
    steps: usize,
    h: f64,
    labels: Vec<JointOuterBasis>,
    initial_leakage: Interval,
    generator_norm: f64,
    action_scale: f64,
    adjoint_scale: f64,
    tail_plain: f64,
    action_tail: Interval,
    action_coefficients: Vec<Vec<Interval>>,
    step_action: Vec<Interval>,
    action_poly: Vec<Vec<Vec<ComplexInterval>>>,
    path_poly: Vec<Vec<Vec<ComplexInterval>>>,
    cumulative: Vec<f64>,
    tail_norm: f64,
}

fn path_integrate_segment(
    action_coefficients: &[Vec<Interval>],
    h: f64,
    step: usize,
    lo: f64,
    hi: f64,
) -> Interval {
    if hi <= lo {
        return Interval::point(0.0);
    }
    integrate_polynomial(
        &action_coefficients[step],
        Interval {
            lo: down(lo / h),
            hi: up(lo / h),
        },
        Interval {
            lo: down(hi / h),
            hi: up(hi / h),
        },
    )
    .mul(Interval::point(h))
}

fn path_action_on(
    action_coefficients: &[Vec<Interval>],
    step_action: &[Interval],
    h: f64,
    steps: usize,
    from: f64,
    to: f64,
) -> f64 {
    if to <= from {
        return 0.0;
    }
    let mut total = 0.0_f64;
    let mut cursor = from;
    let mut guard = 0usize;
    while cursor < to && guard <= steps + 1 {
        guard += 1;
        let step_index = ((cursor / h).floor() as usize).min(steps - 1);
        let start = step_index as f64 * h;
        let seg_end = to.min(start + h);
        let lo = (cursor - start).max(0.0);
        let hi = (seg_end - start).min(h);
        let value = if hi <= lo {
            0.0
        } else if hi - lo >= h * (1.0 - 1e-12) {
            step_action[step_index].hi.max(0.0)
        } else {
            path_integrate_segment(action_coefficients, h, step_index, lo, hi)
                .hi
                .max(0.0)
        };
        total = add_up(total, value);
        if seg_end <= cursor {
            break;
        }
        cursor = seg_end;
    }
    total
}

fn path_generator_norm(
    basis: &[NestedVector],
    full_images: &[NestedVector],
    generator: &DMatrix<C>,
    solve_residuals: &[f64],
) -> f64 {
    let rank = basis.len();
    assert_eq!(full_images.len(), rank);
    assert_eq!(generator.nrows(), rank);
    assert_eq!(generator.ncols(), rank);
    let basis_norm = nested_frobenius_upper(basis);
    let mut generator_square = 0.0_f64;
    for row in 0..rank {
        for column in 0..rank {
            let value = generator[(row, column)];
            generator_square = add_up(generator_square, value.norm_sqr());
        }
    }
    let generator_norm = up(generator_square.sqrt());
    let solve_error = solve_residuals.iter().copied().fold(0.0_f64, f64::max);
    let generator_inflation = mul_up(generator_norm, mul_up(basis_norm, solve_error));
    add_up(generator_norm, generator_inflation)
}

impl PathEnclosure {
    fn build(
        basis: &[NestedVector],
        full_images: &[NestedVector],
        generator: &DMatrix<C>,
        state: &NestedVector,
        time: f64,
        solve_residuals: &[f64],
        neumann_shift_margin: f64,
        forced_steps: Option<usize>,
    ) -> Self {
        let rank = basis.len();
        assert_eq!(full_images.len(), rank);
        assert_eq!(generator.nrows(), rank);
        assert_eq!(generator.ncols(), rank);
        assert!(
            neumann_shift_margin.is_finite() && neumann_shift_margin < 1.0,
            "Neumann shift-residual inflation needs ||B^-1|| ||dB|| < 1, got {neumann_shift_margin:e}"
        );
        let mut coefficients: Vec<ComplexInterval> = Vec::with_capacity(rank);
        let mut coefficient_square = 0.0_f64;
        for vector in basis {
            let mut acc = ComplexInterval::point(C::new(0.0, 0.0));
            for (label, amplitude) in vector {
                let Some(value) = state.get(label) else {
                    continue;
                };
                let conj = ComplexInterval {
                    re: Interval::point(amplitude.re),
                    im: Interval::point(-amplitude.im),
                };
                acc = acc.add(conj.mul(ComplexInterval::point(*value)));
            }
            coefficient_square = add_up(coefficient_square, acc.norm_square_upper());
            coefficients.push(acc);
        }
        let seed_norm = Interval::point(up(coefficient_square.sqrt()));
        let mut residual: BTreeMap<JointOuterBasis, ComplexInterval> = state
            .iter()
            .map(|(label, amplitude)| (label.clone(), ComplexInterval::point(*amplitude)))
            .collect();
        for (vector, coefficient) in basis.iter().zip(coefficients.iter()) {
            for (label, amplitude) in vector {
                let entry = residual
                    .entry(label.clone())
                    .or_insert_with(|| ComplexInterval::point(C::new(0.0, 0.0)));
                *entry = entry.sub(coefficient.mul(ComplexInterval::point(*amplitude)));
            }
        }
        let mut leakage_square = 0.0_f64;
        for amplitude in residual.values() {
            leakage_square = add_up(leakage_square, amplitude.norm_square_upper());
        }
        let initial_leakage = Interval::point(up(leakage_square.sqrt()));

        let basis_norm = nested_frobenius_upper(basis);
        let defect_columns: Vec<NestedVector> = (0..rank)
            .map(|column| {
                let mut point = vec![C::new(0.0, 0.0); rank];
                point[column] = C::new(1.0, 0.0);
                defect_action(basis, full_images, generator, &point)
            })
            .collect();
        let defect_norm = nested_frobenius_upper(&defect_columns);
        let mut generator_square = 0.0_f64;
        for row in 0..rank {
            for column in 0..rank {
                let value = generator[(row, column)];
                generator_square = add_up(generator_square, value.norm_sqr());
            }
        }
        let generator_norm = up(generator_square.sqrt());
        let solve_error = solve_residuals.iter().copied().fold(0.0_f64, f64::max);
        let generator_inflation = mul_up(generator_norm, mul_up(basis_norm, solve_error));
        let generator_norm = add_up(generator_norm, generator_inflation);
        let generator_square = mul_up(generator_norm, generator_norm);
        let defect_inflation = mul_up(generator_square, mul_up(basis_norm, solve_error));
        let defect_norm = add_up(defect_norm, defect_inflation);

        let enclosed_generator: Vec<Vec<ComplexInterval>> = (0..rank)
            .map(|row| {
                (0..rank)
                    .map(|column| ComplexInterval::point(generator[(row, column)]))
                    .collect()
            })
            .collect();
        let spectral_growth = hermitian_growth_upper(&enclosed_generator);
        let growth_upper = spectral_growth.hi.max(0.0);
        let flow = (growth_upper * time).exp();
        let seed = seed_norm.hi;
        let g_time = generator_norm * time;

        let degree = 24usize;
        let steps = forced_steps.unwrap_or(((2.0 * g_time).ceil() as usize).max(1));
        assert!(steps >= 1, "path enclosure needs at least one Taylor step");
        let h = time / steps as f64;
        let h_m = h * generator_norm;
        let scale = ComplexInterval::point(C::new(
            1.0 / generator_norm.max(f64::MIN_POSITIVE),
            0.0,
        ));
        let normalized: Vec<Vec<ComplexInterval>> = enclosed_generator
            .iter()
            .map(|row| row.iter().map(|entry| entry.mul(scale)).collect())
            .collect();
        let identity: Vec<Vec<ComplexInterval>> = (0..rank)
            .map(|row| {
                (0..rank)
                    .map(|column| {
                        ComplexInterval::point(C::new(if row == column { 1.0 } else { 0.0 }, 0.0))
                    })
                    .collect()
            })
            .collect();
        let mut term = identity.clone();
        let mut step_matrix = identity.clone();
        for k in 1..degree {
            term = interval_matmul(&term, &normalized);
            let factor = Interval::point(h_m / k as f64);
            for row in term.iter_mut() {
                for entry in row.iter_mut() {
                    *entry = entry.mul(ComplexInterval {
                        re: factor,
                        im: Interval::point(0.0),
                    });
                }
            }
            for (target, source) in step_matrix.iter_mut().zip(term.iter()) {
                for (value, increment) in target.iter_mut().zip(source.iter()) {
                    *value = value.add(*increment);
                }
            }
        }
        let mut step_tail = (h_m).exp();
        for k in 1..degree {
            step_tail *= h_m / k as f64;
        }
        let step_tail = up(step_tail);
        for row in step_matrix.iter_mut() {
            for entry in row.iter_mut() {
                entry.re = Interval {
                    lo: down(entry.re.lo - step_tail),
                    hi: up(entry.re.hi + step_tail),
                };
                entry.im = Interval {
                    lo: down(entry.im.lo - step_tail),
                    hi: up(entry.im.hi + step_tail),
                };
            }
        }
        let mut prefix = Vec::with_capacity(steps + 1);
        prefix.push(identity.clone());
        for i in 0..steps {
            prefix.push(interval_matmul(&step_matrix, &prefix[i]));
        }
        let mut suffix = vec![identity.clone(); steps + 1];
        for i in (0..steps).rev() {
            suffix[i] = interval_matmul(&suffix[i + 1], &step_matrix);
        }

        let mut label_set: BTreeSet<JointOuterBasis> = BTreeSet::new();
        for column in &defect_columns {
            label_set.extend(column.keys().cloned());
        }
        for vector in basis {
            label_set.extend(vector.keys().cloned());
        }
        let labels: Vec<JointOuterBasis> = label_set.into_iter().collect();
        let defect_map = |coeff: &[ComplexInterval]| -> Vec<ComplexInterval> {
            labels
                .iter()
                .map(|label| {
                    let mut acc = ComplexInterval::point(C::new(0.0, 0.0));
                    for (weight, column) in coeff.iter().zip(&defect_columns) {
                        if let Some(amplitude) = column.get(label) {
                            acc = acc.add(weight.mul(ComplexInterval::point(*amplitude)));
                        }
                    }
                    acc
                })
                .collect()
        };
        let basis_map = |coeff: &[ComplexInterval]| -> Vec<ComplexInterval> {
            labels
                .iter()
                .map(|label| {
                    let mut acc = ComplexInterval::point(C::new(0.0, 0.0));
                    for (weight, vector) in coeff.iter().zip(basis) {
                        if let Some(amplitude) = vector.get(label) {
                            acc = acc.add(weight.mul(ComplexInterval::point(*amplitude)));
                        }
                    }
                    acc
                })
                .collect()
        };

        let interval_coefficients: Vec<ComplexInterval> = coefficients.clone();
        let mut action_poly: Vec<Vec<Vec<ComplexInterval>>> = Vec::with_capacity(steps);
        let mut path_poly: Vec<Vec<Vec<ComplexInterval>>> = Vec::with_capacity(steps);
        for i in 0..steps {
            let mut r_coeff = interval_matvec(&prefix[i], &interval_coefficients);
            let mut r_terms = Vec::with_capacity(degree);
            r_terms.push(defect_map(&r_coeff));
            for k in 1..degree {
                r_coeff = interval_matvec(&normalized, &r_coeff);
                let factor = Interval::point(h_m / k as f64);
                for value in r_coeff.iter_mut() {
                    *value = value.mul(ComplexInterval {
                        re: factor,
                        im: Interval::point(0.0),
                    });
                }
                r_terms.push(defect_map(&r_coeff));
            }
            action_poly.push(r_terms);

            let mut u_coeff = interval_matvec(&suffix[i + 1], &interval_coefficients);
            let mut u_terms = Vec::with_capacity(degree);
            u_terms.push(basis_map(&u_coeff));
            for k in 1..degree {
                u_coeff = interval_matvec(&normalized, &u_coeff);
                let factor = Interval::point(h_m / k as f64);
                for value in u_coeff.iter_mut() {
                    *value = value.mul(ComplexInterval {
                        re: factor,
                        im: Interval::point(0.0),
                    });
                }
                u_terms.push(basis_map(&u_coeff));
            }
            let mut u_poly =
                vec![vec![ComplexInterval::point(C::new(0.0, 0.0)); labels.len()]; degree];
            for (m, poly_row) in u_poly.iter_mut().enumerate() {
                let mut binomial = 1.0_f64;
                let sign = if m % 2 == 0 { 1.0 } else { -1.0 };
                for (k, term) in u_terms.iter().enumerate().skip(m) {
                    if k > m {
                        binomial *= k as f64 / (k - m) as f64;
                    }
                    let weight = sign * binomial;
                    for (target, source) in poly_row.iter_mut().zip(term.iter()) {
                        *target = target.add(source.mul(ComplexInterval {
                            re: Interval::point(weight),
                            im: Interval::point(0.0),
                        }));
                    }
                }
            }
            path_poly.push(u_poly);
        }

        let polynomial_width = 2 * degree - 1;
        let mut action_coefficients: Vec<Vec<Interval>> = Vec::with_capacity(steps);
        let mut step_action: Vec<Interval> = Vec::with_capacity(steps);
        for step in 0..steps {
            let r_poly = &action_poly[step];
            let mut action = vec![Interval::point(0.0); polynomial_width];
            for label in 0..labels.len() {
                let r_re: Vec<Interval> = (0..degree).map(|k| r_poly[k][label].re).collect();
                let r_im: Vec<Interval> = (0..degree).map(|k| r_poly[k][label].im).collect();
                for term in [
                    polynomial_product(&r_re, &r_re),
                    polynomial_product(&r_im, &r_im),
                ] {
                    for (target, value) in action.iter_mut().zip(term.iter()) {
                        *target = target.add(*value);
                    }
                }
            }
            let step_scale = Interval::point(h);
            step_action.push(integrate_unit(&action).mul(step_scale));
            action_coefficients.push(action);
        }

        let steps_f = steps as f64;
        let tail_plain = up(
            steps_f * step_tail / (1.0 - (h_m / (degree as f64 + 1.0)).min(0.5)),
        );
        let action_scale = mul_up(mul_up(defect_norm, seed), flow);
        let adjoint_scale = mul_up(mul_up(basis_norm, seed), flow);
        let action_tail = Interval::point(mul_up(
            2.0 * time,
            mul_up(action_scale, mul_up(action_scale, tail_plain)),
        ));
        let cells = steps;
        let cell_width = time / cells as f64;
        let mut cumulative = Vec::with_capacity(cells + 1);
        cumulative.push(0.0_f64);
        for cell in 0..cells {
            let square = path_action_on(
                &action_coefficients,
                &step_action,
                h,
                steps,
                cell as f64 * cell_width,
                (cell + 1) as f64 * cell_width,
            );
            let piece = up(mul_up(cell_width, square).max(0.0).sqrt());
            cumulative.push(add_up(cumulative[cell], piece));
        }
        let tail_norm = up(mul_up(time, action_tail.hi.max(0.0)).sqrt());
        PathEnclosure {
            degree,
            steps,
            h,
            labels,
            initial_leakage,
            generator_norm,
            action_scale,
            adjoint_scale,
            tail_plain,
            action_tail,
            action_coefficients,
            step_action,
            action_poly,
            path_poly,
            cumulative,
            tail_norm,
        }
    }

    fn norm_integral(&self, tau: f64) -> f64 {
        if tau <= 0.0 {
            return 0.0;
        }
        let cell_width = self.h;
        let full = ((tau / cell_width).floor() as usize).min(self.steps);
        let mut total = self.cumulative[full];
        let remainder = tau - full as f64 * cell_width;
        if remainder > 0.0 && full < self.steps {
            let square = path_action_on(
                &self.action_coefficients,
                &self.step_action,
                self.h,
                self.steps,
                full as f64 * cell_width,
                tau,
            );
            total = add_up(total, up(mul_up(remainder, square).max(0.0).sqrt()));
        }
        add_up(total, self.tail_norm)
    }

    fn sup_norm_on(&self, lower: f64, upper: f64) -> f64 {
        self.sup_vector_poly_on(&self.action_poly, lower, upper)
    }

    fn sup_vector_poly_on(
        &self,
        polynomials: &[Vec<Vec<ComplexInterval>>],
        lower: f64,
        upper: f64,
    ) -> f64 {
        let first = ((lower / self.h).floor() as usize).min(self.steps - 1);
        let last = ((upper / self.h).floor() as usize).min(self.steps - 1);
        let mut sup = 0.0_f64;
        for step_index in first..=last {
            let start = step_index as f64 * self.h;
            let lo = (lower - start).max(0.0);
            let hi = (upper - start).min(self.h);
            if hi > lo {
                sup = sup.max(vector_poly_sup(
                    &polynomials[step_index],
                    self.degree,
                    self.h,
                    lo,
                    hi,
                ));
            }
        }
        up(sup)
    }
}

fn vector_poly_sup(
    polynomial: &[Vec<ComplexInterval>],
    degree: usize,
    h: f64,
    lo: f64,
    hi: f64,
) -> f64 {
    let delta = ComplexInterval {
        re: Interval {
            lo: down(lo / h),
            hi: up(hi / h),
        },
        im: Interval::point(0.0),
    };
    let mut values = polynomial[degree - 1].clone();
    for k in (0..degree - 1).rev() {
        for (value, coefficient) in values.iter_mut().zip(polynomial[k].iter()) {
            *value = value.mul(delta).add(*coefficient);
        }
    }
    let mut square = 0.0_f64;
    for value in &values {
        square = add_up(square, value.norm_square_upper());
    }
    square.max(0.0).sqrt()
}

/// **Two-seed transition-amplitude interval enclosure.**  For an initial seed
/// `ψi` and final seed `ψf` with their own reduced flows `wi(s) = V_i e^{s G_i} c_i`,
/// `wf(s) = V_f e^{s G_f} c_f` and defect residuals `ri`, `rf` (encoded by the
/// exported full images and reduced generators), this returns an upper bound on
/// `‖⟪ψf, e^{-itH} ψi⟫ - ⟪ψf, wi(t)⟫‖` matching the right-hand side of
/// `BookProof.Phi4.duhamel_transition_amplitude_bound_near` with
/// `ε = ‖conjL2 ψf - ψf‖`.
#[allow(clippy::too_many_arguments)]
pub fn transition_amplitude_interval_terms(
    initial_basis: &[NestedVector],
    initial_images: &[NestedVector],
    initial_generator: &DMatrix<C>,
    initial_state: &NestedVector,
    final_basis: &[NestedVector],
    final_images: &[NestedVector],
    final_generator: &DMatrix<C>,
    final_state: &NestedVector,
    time: f64,
    initial_solve_residuals: &[f64],
    initial_neumann_shift_margin: f64,
    final_solve_residuals: &[f64],
    final_neumann_shift_margin: f64,
) -> TransitionIntervalTerms {
    assert!(
        time.is_finite() && time > 0.0,
        "transition enclosure needs finite positive time, got {time:e}"
    );
    let initial_norm = path_generator_norm(
        initial_basis,
        initial_images,
        initial_generator,
        initial_solve_residuals,
    );
    let final_norm = path_generator_norm(
        final_basis,
        final_images,
        final_generator,
        final_solve_residuals,
    );
    let steps_i = ((2.0 * initial_norm * time).ceil() as usize).max(1);
    let steps_f = ((2.0 * final_norm * time).ceil() as usize).max(1);
    let common_steps = steps_i.max(steps_f);
    let initial = PathEnclosure::build(
        initial_basis,
        initial_images,
        initial_generator,
        initial_state,
        time,
        initial_solve_residuals,
        initial_neumann_shift_margin,
        Some(common_steps),
    );
    let final_path = PathEnclosure::build(
        final_basis,
        final_images,
        final_generator,
        final_state,
        time,
        final_solve_residuals,
        final_neumann_shift_margin,
        Some(common_steps),
    );

    let final_seed_norm_hi = nested_frobenius_upper(std::slice::from_ref(final_state));
    let final_seed_norm = Interval {
        lo: 0.0,
        hi: final_seed_norm_hi,
    };
    let initial_leakage_term = initial.initial_leakage.mul(final_seed_norm);

    let initial_residual_integral = Interval::point(initial.norm_integral(time));
    let final_residual_integral_only = Interval::point(final_path.norm_integral(time));

    // Coherent term: exact bilinear overlap polynomial integration on the
    // common Taylor step grid (`wf` path against the initial defect residual).
    let mut union_labels: BTreeSet<JointOuterBasis> = BTreeSet::new();
    union_labels.extend(initial.labels.iter().cloned());
    union_labels.extend(final_path.labels.iter().cloned());
    let common_pairs: Vec<(usize, usize)> = union_labels
        .iter()
        .filter_map(|label| {
            let ri = initial.labels.binary_search(label).ok()?;
            let rf = final_path.labels.binary_search(label).ok()?;
            Some((ri, rf))
        })
        .collect();
    let polynomial_width = 2 * initial.degree - 1;
    let mut overlap_signed = zero_interval();
    for step in 0..common_steps {
        let r_poly = &initial.action_poly[step];
        let u_poly = &final_path.path_poly[step];
        let mut overlap_re = vec![Interval::point(0.0); polynomial_width];
        let mut overlap_im = vec![Interval::point(0.0); polynomial_width];
        for &(ri, rf) in &common_pairs {
            let r_re: Vec<Interval> =
                (0..initial.degree).map(|k| r_poly[k][ri].re).collect();
            let r_im: Vec<Interval> =
                (0..initial.degree).map(|k| r_poly[k][ri].im).collect();
            let u_re: Vec<Interval> =
                (0..final_path.degree).map(|m| u_poly[m][rf].re).collect();
            let u_im: Vec<Interval> =
                (0..final_path.degree).map(|m| u_poly[m][rf].im).collect();
            for (slot, value) in overlap_re
                .iter_mut()
                .zip(polynomial_product(&u_re, &r_re).iter())
            {
                *slot = slot.add(*value);
            }
            for (slot, value) in overlap_re
                .iter_mut()
                .zip(polynomial_product(&u_im, &r_im).iter())
            {
                *slot = slot.sub(*value);
            }
            for term in [
                polynomial_product(&u_re, &r_im),
                polynomial_product(&u_im, &r_re),
            ] {
                for (slot, value) in overlap_im.iter_mut().zip(term.iter()) {
                    *slot = slot.add(*value);
                }
            }
        }
        let step_scale = Interval::point(initial.h);
        overlap_signed = overlap_signed.add(ComplexInterval {
            re: integrate_unit(&overlap_re).mul(step_scale),
            im: integrate_unit(&overlap_im).mul(step_scale),
        });
    }
    let tail_plain_comb = add_up(initial.tail_plain, final_path.tail_plain);
    let overlap_tail = Interval::point(mul_up(
        time,
        mul_up(
            2.0,
            mul_up(
                mul_up(initial.action_scale, final_path.adjoint_scale),
                add_up(
                    mul_up(
                        final_path.adjoint_scale,
                        mul_up(initial.action_scale, tail_plain_comb),
                    ),
                    mul_up(
                        initial.action_scale,
                        mul_up(final_path.adjoint_scale, tail_plain_comb),
                    ),
                ),
            ),
        ),
    ));
    let abs_re = overlap_signed.re.lo.abs().max(overlap_signed.re.hi.abs());
    let abs_im = overlap_signed.im.lo.abs().max(overlap_signed.im.hi.abs());
    let overlap_magnitude = up(add_up(mul_up(abs_re, abs_re), mul_up(abs_im, abs_im)).sqrt());
    let coherent_integral = Interval::point(add_up(overlap_magnitude, overlap_tail.hi));

    let leakage_f_times = final_path.initial_leakage.mul(initial_residual_integral);
    let sup_per_cell = 4usize;
    let sup_cells = sup_per_cell * initial.steps;
    let sup_width = time / sup_cells as f64;
    let sup_inflation = up(initial.action_tail.hi.max(0.0).sqrt());
    let cell_width_i = time / initial.steps as f64;
    let mut cross = 0.0_f64;
    for cell in 0..sup_cells {
        let lower = cell as f64 * sup_width;
        let upper = (cell + 1) as f64 * sup_width;
        let sup = add_up(initial.sup_norm_on(lower, upper), sup_inflation);
        let coarse = (cell as f64 * sup_width / cell_width_i).floor() as usize;
        let remaining = final_path.norm_integral(time - coarse as f64 * cell_width_i);
        cross = add_up(cross, mul_up(mul_up(remaining, sup), sup_width));
    }
    let final_residual_term = leakage_f_times.add(Interval {
        lo: 0.0,
        hi: cross,
    });

    let mut mismatch_square = 0.0_f64;
    for amplitude in final_state.values() {
        let im = amplitude.im;
        mismatch_square = add_up(
            mismatch_square,
            mul_up(4.0, mul_up(im.abs(), im.abs())),
        );
    }
    let mismatch_hi = up(mismatch_square.max(0.0).sqrt());
    let near_seed_mismatch = Interval {
        lo: 0.0,
        hi: mismatch_hi,
    };
    let near_seed_term = Interval {
        lo: 0.0,
        hi: mul_up(mismatch_hi, initial_residual_integral.hi.max(0.0)),
    };

    let amplitude_bound = initial_leakage_term
        .add(coherent_integral)
        .add(final_residual_term)
        .add(near_seed_term);
    TransitionIntervalTerms {
        initial_leakage_term,
        coherent_integral,
        final_residual_term,
        near_seed_mismatch,
        near_seed_term,
        amplitude_bound,
        initial_path_leakage: initial.initial_leakage,
        final_path_leakage: final_path.initial_leakage,
        initial_residual_integral,
        final_residual_integral_only,
        final_seed_norm,
        degree: initial.degree,
        initial_generator_norm: initial.generator_norm,
        final_generator_norm: final_path.generator_norm,
        initial_neumann_margin: initial_neumann_shift_margin,
        final_neumann_margin: final_neumann_shift_margin,
        time,
    }
}

// ---------------------------------------------------------------------------
// Interval fixture
// ---------------------------------------------------------------------------

#[derive(Clone, Debug)]
pub struct IntervalTerms {
    pub initial_leakage: Interval,
    pub defect_frobenius: Interval,
    pub seed_norm: Interval,
    pub spectral_growth: Interval,
    pub flow_growth: Interval,
    pub time: Interval,
    pub evolution_bound: Interval,
}

fn abs_upper(interval: Interval) -> f64 {
    interval.lo.abs().max(interval.hi.abs())
}

fn zero_interval() -> ComplexInterval {
    ComplexInterval::point(C::new(0.0, 0.0))
}

fn complex_conj(value: ComplexInterval) -> ComplexInterval {
    ComplexInterval {
        re: value.re,
        im: value.im.neg(),
    }
}

fn interval_matmul(
    left: &[Vec<ComplexInterval>],
    right: &[Vec<ComplexInterval>],
) -> Vec<Vec<ComplexInterval>> {
    assert!(!left.is_empty());
    assert_eq!(left[0].len(), right.len());
    let columns = right.first().map_or(0, Vec::len);
    let mut product = vec![vec![zero_interval(); columns]; left.len()];
    for (row, output) in product.iter_mut().enumerate() {
        for (column, entry) in output.iter_mut().enumerate() {
            let mut sum = zero_interval();
            for (inner, factor) in left[row].iter().enumerate() {
                sum = sum.add(factor.mul(right[inner][column]));
            }
            *entry = sum;
        }
    }
    product
}

fn interval_dense(matrix: &DMatrix<C>) -> Vec<Vec<ComplexInterval>> {
    (0..matrix.nrows())
        .map(|row| {
            (0..matrix.ncols())
                .map(|column| ComplexInterval::point(matrix[(row, column)]))
                .collect()
        })
        .collect()
}

fn interval_adjoint(matrix: &[Vec<ComplexInterval>]) -> Vec<Vec<ComplexInterval>> {
    (0..matrix[0].len())
        .map(|row| {
            (0..matrix.len())
                .map(|column| complex_conj(matrix[column][row]))
                .collect()
        })
        .collect()
}

/// Enclose the columns of `H V` from the exact declared `f64` matrices, in the
/// same column-per-basis-vector layout as [`interval_terms`]. Every add and
/// multiply rounds outward, so each endpoint bounds the exact real-arithmetic
/// product for the declared input data.
pub fn full_images_enclosure(h: &DMatrix<C>, v: &DMatrix<C>) -> Vec<Vec<ComplexInterval>> {
    let product = interval_matmul(&interval_dense(h), &interval_dense(v));
    (0..product[0].len())
        .map(|column| (0..product.len()).map(|row| product[row][column]).collect())
        .collect()
}

/// Enclose `G = V* H V` from the exact declared `f64` matrices. Every add and
/// multiply rounds outward, so each endpoint bounds the exact real-arithmetic
/// product for the declared input data.
pub fn reduced_generator_enclosure(h: &DMatrix<C>, v: &DMatrix<C>) -> Vec<Vec<ComplexInterval>> {
    let v = interval_dense(v);
    let hv = interval_matmul(&interval_dense(h), &v);
    interval_matmul(&interval_adjoint(&v), &hv)
}

/// Gershgorin upper bound on `lambda_max(Re G)` for an enclosed `G`. Each row
/// disc uses directed complex magnitudes; the maximum row upper endpoint bounds
/// every eigenvalue of every matrix in the interval family.
fn hermitian_growth_upper(generator: &[Vec<ComplexInterval>]) -> Interval {
    let half = Interval::point(0.5);
    let mut bound = 0.0_f64;
    for (row, generator_row) in generator.iter().enumerate() {
        let mut radius = 0.0_f64;
        for (column, cell) in generator_row.iter().enumerate() {
            if row == column {
                continue;
            }
            // Re G[row][column] = (G[row][column] + conj G[column][row]) / 2.
            let re = cell.re.add(generator[column][row].re).mul(half);
            let im = cell.im.sub(generator[column][row].im).mul(half);
            let re_abs = abs_upper(re);
            let im_abs = abs_upper(im);
            let modulus = add_up(mul_up(re_abs, re_abs), mul_up(im_abs, im_abs)).sqrt();
            radius = add_up(radius, up(modulus));
        }
        // The diagonal of the Hermitian part is Re G[row][row].
        bound = bound.max(add_up(generator[row][row].re.hi, radius));
    }
    Interval {
        lo: 0.0,
        hi: bound.max(0.0),
    }
}

fn ci_norm_square(sum: &mut Interval, z: ComplexInterval) {
    *sum = sum.add(Interval {
        lo: 0.0,
        hi: z.norm_square_upper(),
    });
}

/// `f64` directed-endpoint repetition of [`defect_terms`].
///
/// Addition, subtraction, multiplication, square and sqrt round outward with
/// `next_down`/`next_up`; `exp` also rounds its upper endpoint outward. The
/// basis and state are exact `f64` data; `full_images` and `generator` must
/// enclose `H V` and `V* H V` from the declared `H` and `V` (see
/// [`full_images_enclosure`] and [`reduced_generator_enclosure`]). The spectral
/// growth is a directed Gershgorin bound on the enclosed Hermitian part. The
/// result is a directed bound for the declared finite matrices, not a physical
/// reduction certificate. The measured map error separately uses Padé without
/// an error enclosure. The caller owns the theorem hypotheses.
pub fn interval_terms(
    basis: &[Vec<C>],
    full_images: &[Vec<ComplexInterval>],
    generator: &[Vec<ComplexInterval>],
    state: &[C],
    time: f64,
) -> IntervalTerms {
    let rank = basis.len();
    assert_eq!(full_images.len(), rank);
    assert_eq!(generator.len(), rank);
    let to_vec = |slice: &[C]| -> Vec<ComplexInterval> {
        slice.iter().copied().map(ComplexInterval::point).collect()
    };
    let basis: Vec<Vec<ComplexInterval>> = basis.iter().map(|v| to_vec(v)).collect();
    let images = full_images.to_vec();
    let state: Vec<ComplexInterval> = to_vec(state);
    let zero = ComplexInterval::point(C::new(0.0, 0.0));
    // coefficients c_j = <v_j, psi>
    let mut coefficients = Vec::with_capacity(rank);
    for v in &basis {
        let mut acc = zero;
        for (a, b) in v.iter().zip(&state) {
            // conj(a) * b
            let conj = ComplexInterval {
                re: a.re,
                im: a.im.neg(),
            };
            acc = acc.add(conj.mul(*b));
        }
        coefficients.push(acc);
    }
    let mut seed_square = Interval::point(0.0);
    for c in &coefficients {
        ci_norm_square(&mut seed_square, *c);
    }
    let seed_norm = Interval::point(seed_square.sqrt_upper());
    // residual = psi - sum c_j v_j
    let mut residual: Vec<ComplexInterval> = state.clone();
    for (c, v) in coefficients.iter().zip(&basis) {
        for (r, x) in residual.iter_mut().zip(v) {
            *r = r.sub(c.mul(*x));
        }
    }
    let mut leakage_square = Interval::point(0.0);
    for r in &residual {
        ci_norm_square(&mut leakage_square, *r);
    }
    let initial_leakage = Interval::point(leakage_square.sqrt_upper());
    let mut defect_square = Interval::point(0.0);
    for column in 0..rank {
        let mut d: Vec<ComplexInterval> = vec![zero; state.len()];
        for (row, v) in basis.iter().enumerate() {
            let value = generator[row][column];
            let factor = ComplexInterval {
                re: value.im.neg(),
                im: value.re,
            };
            for (out, x) in d.iter_mut().zip(v) {
                *out = out.add(x.mul(factor));
            }
        }
        for (out, x) in d.iter_mut().zip(&images[column]) {
            *out = out.sub(*x);
        }
        for value in d {
            ci_norm_square(&mut defect_square, value);
        }
    }
    let defect_frobenius = Interval::point(defect_square.sqrt_upper());
    let spectral_growth = hermitian_growth_upper(generator);
    let flow_growth = Interval::point(spectral_growth.mul(Interval::point(time)).exp_upper());
    let evolution_bound = initial_leakage.add(
        Interval::point(time)
            .mul(defect_frobenius)
            .mul(seed_norm)
            .mul(flow_growth),
    );
    IntervalTerms {
        initial_leakage,
        defect_frobenius,
        seed_norm,
        spectral_growth,
        flow_growth,
        time: Interval::point(time),
        evolution_bound,
    }
}

/// The actual dense inputs of the finite N8 fixture, so a bridge record can
/// bind their hashes instead of restating duplicate matrices.
pub fn finite_fixture_inputs() -> (DMatrix<C>, DMatrix<C>, DVector<C>) {
    let h = DMatrix::from_row_slice(
        4,
        4,
        &[
            C::new(0.7, 0.0),
            C::new(0.0, 0.3),
            C::new(0.2, 0.0),
            C::new(0.0, 0.0),
            C::new(0.0, -0.3),
            C::new(1.1, 0.0),
            C::new(0.0, 0.0),
            C::new(0.15, 0.0),
            C::new(0.2, 0.0),
            C::new(0.0, 0.0),
            C::new(-0.4, 0.0),
            C::new(0.0, -0.25),
            C::new(0.0, 0.0),
            C::new(0.15, 0.0),
            C::new(0.0, 0.25),
            C::new(0.9, 0.0),
        ],
    );
    let v = DMatrix::from_row_slice(
        4,
        2,
        &[
            C::new(1.0, 0.0),
            C::new(0.0, 0.0),
            C::new(0.0, 0.0),
            C::new(1.0, 0.0),
            C::new(0.0, 0.0),
            C::new(0.0, 0.0),
            C::new(0.0, 0.0),
            C::new(0.0, 0.0),
        ],
    );
    let psi = DVector::from_vec(vec![
        C::new(0.5, 0.1),
        C::new(0.2, -0.4),
        C::new(0.6, 0.0),
        C::new(0.0, 0.3),
    ]);
    let psi = psi.map(|x| x / psi.norm());
    (h, v, psi)
}

/// A small independent finite fixture: a 4x4 Hermitian H, a 4x2 isometry and
/// `G = V* H V`. Returns point terms, interval terms and the directly measured
/// map error (the direct value is a check, not an enclosure).
pub fn finite_fixture(time: f64) -> (DefectTerms, IntervalTerms, f64) {
    let (h, v, psi) = finite_fixture_inputs();
    let generator = v.adjoint() * &h * &v;
    let basis: Vec<Vec<C>> = (0..2)
        .map(|column| (0..4).map(|row| v[(row, column)]).collect())
        .collect();
    let state: Vec<C> = psi.iter().copied().collect();
    let images_enclosure = full_images_enclosure(&h, &v);
    let generator_enclosure = reduced_generator_enclosure(&h, &v);
    let interval = interval_terms(
        &basis,
        &images_enclosure,
        &generator_enclosure,
        &state,
        time,
    );
    // Dense point terms for the same fixture (the SM cell uses `defect_terms`).
    let coefficients = v.adjoint() * &psi;
    let projected = &v * &coefficients;
    let leakage = (&psi - &projected).norm();
    let seed = coefficients.norm();
    let mut defect_square = 0.0;
    let mut action = DVector::<C>::zeros(4);
    for column in 0..2 {
        let mut d = DVector::<C>::zeros(4);
        for row in 0..2 {
            d += v.column(row) * (C::i() * generator[(row, column)]);
        }
        d -= (&h * &v).column(column).into_owned();
        defect_square += d.norm_squared();
        action += d * coefficients[column];
    }
    let defect = defect_square.sqrt();
    let seed_action = action.norm();
    let growth = reduced_growth(&generator).max(0.0);
    let flow = (growth * time).exp();
    // Same quantity and same estimator as `defect_action_envelope`: the defect
    // action sampled along the trajectory. The old `||D||_F seed e^{omega t}`
    // product is *smaller* here only because this fixture's generator is
    // ordinary (no rational shift scale); sharing the helper keeps the fixture
    // and the shipped SM path on one formula.
    let envelope = sampled_sup(
        &|s: f64| {
            let evolved = (&generator * C::new(s, 0.0)).exp() * &coefficients;
            let mut d = &v * (&generator * &evolved) * C::i();
            d -= &h * (&v * &evolved);
            d.norm()
        },
        time,
        64,
    );
    let terms = DefectTerms {
        initial_leakage: leakage,
        defect_frobenius: defect,
        defect_seed_action: seed_action,
        defect_action_envelope: envelope,
        state_weighted_bound: leakage + time * envelope,
        seed_norm: seed,
        reduced_growth: growth,
        flow_growth: flow,
        time,
        evolution_bound: leakage + time * envelope,
        frobenius_product_bound: leakage + time * defect * seed * flow,
    };
    let exact = (&h * (-C::i() * time)).exp() * &psi;
    let compressed = &v * (&generator * C::new(time, 0.0)).exp() * (&v.adjoint() * &psi);
    let measured = (&exact - &compressed).norm();
    (terms, interval, measured)
}

fn dense_json(matrix: &DMatrix<C>) -> Value {
    Value::Array(
        (0..matrix.nrows())
            .map(|row| {
                Value::Array(
                    (0..matrix.ncols())
                        .map(|column| {
                            let value = matrix[(row, column)];
                            json!([value.re, value.im])
                        })
                        .collect(),
                )
            })
            .collect(),
    )
}

fn vector_json(vector: &DVector<C>) -> Value {
    Value::Array(
        vector
            .iter()
            .map(|value| json!([value.re, value.im]))
            .collect(),
    )
}

fn interval_json(interval: Interval) -> Value {
    json!({"lo": interval.lo, "hi": interval.hi})
}

fn interval_matrix_json(matrix: &[Vec<ComplexInterval>]) -> Value {
    Value::Array(
        matrix
            .iter()
            .map(|row| {
                Value::Array(
                    row.iter()
                        .map(|value| {
                            json!({
                                "re": interval_json(value.re),
                                "im": interval_json(value.im),
                            })
                        })
                        .collect(),
                )
            })
            .collect(),
    )
}

/// N8 proof-facing record: binds the actual finite fixture, the certificate
/// reader's terms and the measured map error. The record is deliberately
/// `conditionally-bounded`; interval arithmetic encloses `HV` and `G`, the
/// spectral bound is directed, and nanoda checks the finite endpoint
/// arithmetic. The Duhamel representation, its integral bound and the
/// skew-adjoint flow bound are kernel-verified. `SmDefectSkew.lean` proves the
/// declared finite fixture is Hermitian and `A = iH` is skew-adjoint, with its
/// exported payload independently replayed by nanoda; the physical reduction
/// remains open.
pub fn finite_fixture_bridge(time: f64) -> Value {
    let (h, v, psi) = finite_fixture_inputs();
    let full_images_enclosure = full_images_enclosure(&h, &v);
    let generator_enclosure = reduced_generator_enclosure(&h, &v);
    let (terms, interval, measured) = finite_fixture(time);
    let hashes = CertificateHashes {
        operator: canonical_json_sha256(&json!({"h": dense_json(&h)})),
        state: canonical_json_sha256(&json!({"psi": vector_json(&psi)})),
        basis: canonical_json_sha256(&json!({"v": dense_json(&v)})),
    };
    let certificate = certificate_json(&terms, &hashes);
    bind_artifact(json!({
        "schema": crate::sm_bridge::BRIDGE_SCHEMA,
        "claim_id": "n8_finite_map_defect",
        "status": "conditionally-bounded",
        "endpoint": "N8-finite-map",
        "operator": {
            "name": "finite 4x4 Hermitian H with 4x2 isometric V",
            "identity_sha256": hashes.operator,
            "source": "fock_sirk::sm_defect::finite_fixture_inputs",
        },
        "state": {
            "basis": ["v_0", "v_1"],
            "identity_sha256": hashes.state,
            "note": "psi is the normalized declared state vector; the isometry hash is bound under the embedded certificate hashes.basis",
        },
        "artifact": {
            "time": time,
            "certificate": certificate,
            "full_images_enclosure": interval_matrix_json(&full_images_enclosure),
            "generator_enclosure": interval_matrix_json(&generator_enclosure),
            "interval_terms": {
                "initial_leakage": interval_json(interval.initial_leakage),
                "defect_frobenius": interval_json(interval.defect_frobenius),
                "seed_norm": interval_json(interval.seed_norm),
                "spectral_growth": interval_json(interval.spectral_growth),
                "flow_growth": interval_json(interval.flow_growth),
                "time": interval_json(interval.time),
                "evolution_bound": interval_json(interval.evolution_bound),
            },
            "measured_map_error": reported_residual(measured),
            "measured_within_interval_hi": measured <= interval.evolution_bound.hi,
            "rounding": {
                "mode": "f64-directed-endpoints",
                "directed": true,
                "scope": "add/sub/mul/square/sqrt/exp in interval_terms; enclosed HV and V*HV; Gershgorin row sums",
                "spectral_growth_directed": true,
                "spectral_growth_scope": "Gershgorin upper bound on the enclosed Hermitian part of V*HV",
                "spectral_input_enclosed": true,
                "full_images_enclosed": true,
                "pade_exponential_directed": false,
                "note": "endpoint arithmetic rounds outward, HV and V*HV are enclosed from the declared H and V, and lambda_max(Re G) is Gershgorin-bounded; the Duhamel representation, integral bound and skew-adjoint flow bound are kernel-verified, and A = iH is kernel-verified for the declared finite fixture by SmDefectSkew; the physical reduction remains open, so evolution_bound.hi is a directed bound for the finite fixture, not a physical certificate; the measured map error separately uses Pade without an error enclosure",
            },
        },
        "theorem": {
            "lean_name": "Analytic.SmDefect.finite_map",
            "statement": "||exp(-itH) psi - V exp(tG) V* psi|| <= leakage + t ||D|| ||V* psi|| exp(omega_+ t)",
            "proof_status": "not-run",
            "remaining": "The Duhamel representation and the N8 bound are kernel-verified for a skew-adjoint generator A, including the flow bound ||exp((-r)A)|| = 1. `BookProof.Sm.ChapterSmDefectSkew.A_skew` proves A = iH is skew-adjoint for the declared finite fixture and its exported payload is nanoda-verified; the physical reduction remains open, and the measured map error separately uses nalgebra's Pade exponential without an error enclosure.",
        },
        "finite_endpoint_proof": {
            "lean_name": "BookProof.Sm.ChapterSmDefect.finite_map_endpoint",
            "statement": "5*10^32*measured <= 5*10^32*leakage + defect*seed*flow for the declared 16-decimal N8 endpoint rationals",
            "proof_status": "kernel-verified",
            "checker": "nanoda_lib via prob_kernel::verify::verify_export",
            "payload": "docs/fixtures/sm_defect_proof.ndjson",
            "payload_sha256": sha256_hex(SM_DEFECT_PROOF),
            "declarations": 273,
            "scope": "finite endpoint arithmetic only; the Duhamel/flow theorem is separate",
        },
        "analytic_defect_proof": {
            "lean_name": "BookProof.Sm.ChapterSmDefectAnalytic.norm_duhamel_representation_le_of_skew",
            "statement": "for u' = -A u + b with star A = -A, u t = exp(-t A) u 0 + integral exp(-(t-s)A) b s, and ||u t|| <= leakage + t*defect*seed*exp(omega*t) when ||exp(-t A) u 0|| <= leakage and ||b s|| <= defect*seed*exp(omega*t)",
            "proof_status": "kernel-verified",
            "checker": "nanoda_lib via prob_kernel::verify::verify_export",
            "payload": "docs/fixtures/sm_defect_analytic_proof.ndjson.gz",
            "compressed_payload_sha256": "ccddf3b7c83edfed0d44aa6d9b9ae81080bff7fc04b04ded4829f65028f96445",
            "payload_sha256": "83e3571ed458dff72b086934d57724be3b4763f47d58a07439b401c0d714ed31",
            "declarations": 38336,
            "scope": "Duhamel representation and skew-adjoint flow bound formalized; the physical reduction is open",
        },
        "matrix_skew_proof": {
            "lean_name": "BookProof.Sm.ChapterSmDefectSkew.A_skew",
            "hermitian_name": "BookProof.Sm.ChapterSmDefectSkew.H_hermitian",
            "statement": "the declared exact-rational 4x4 fixture H is Hermitian and A = i*H satisfies A^H = -A",
            "proof_status": "kernel-verified",
            "checker": "nanoda_lib via prob_kernel::verify::verify_export",
            "payload": "docs/fixtures/sm_defect_skew_proof.ndjson.gz",
            "compressed_payload_sha256": "eeb92d5b0fc588851ee4600b692c092a3d8e0a982b509b1947c38bc32c7dd9aa",
            "payload_sha256": "498ae454792caafc7fb4150fb1cfb7a9ecf336d6a3b84d2ee9dcf9f80db528cc",
            "declarations": 7540,
            "source": "fock_sirk/lean/SmDefectSkew.lean",
            "source_sha256": "acc3dfc49fad2760020f33617e2ff72e3d74b999a4643046ae6efd2d149afc53",
            "fixture_provenance": {
                "check": "fock_sirk/tests/sm_defect_bridge.rs::lean_matrix_matches_rust_fixture_provenance",
                "status": "test-checked",
                "note": "the H cells are parsed from the Lean source as exact rationals and compared entrywise with finite_fixture_inputs",
            },
            "scope": "the declared finite fixture only; the physical reduction remains open",
        },
        "hypotheses": [
            "H is the declared finite 4x4 Hermitian matrix; its hash is bound under operator.identity_sha256.",
            "V is the declared 4x2 isometry and G = V* H V; its hash is bound under state.identity_sha256.",
            "The bound's exponential is exact; the measured map error uses nalgebra's Pade exp and is a check, not an enclosure.",
            "interval_terms uses directed f64 endpoints, encloses HV and G = V*HV from the declared H and V, and applies a Gershgorin spectral bound; its hi endpoint is a directed bound for the finite fixture, not a physical reduction certificate.",
            "The endpoint Lean proof checks only the finite arithmetic; the analytic Lean proof derives the Duhamel representation, the integral bound, and the skew-adjoint flow bound; the nanoda-verified `SmDefectSkew` payload identifies A = iH for the declared finite matrix and leaves the physical reduction open.",
        ],
        "not_claimed": [
            "No SM cell, physical-sector reduction, cutoff or continuum claim.",
            "No certified f64 enclosure and no Padé-error enclosure.",
            "No resolution of the N11 response and no promotion of N12.",
        ],
    }))
}

// ---------------------------------------------------------------------------
// Certificate reader
// ---------------------------------------------------------------------------

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct CertificateHashes {
    pub operator: String,
    pub state: String,
    pub basis: String,
}

impl std::fmt::Display for DefectError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "{self:?}")
    }
}

impl std::error::Error for DefectError {}

#[derive(Clone, Debug, PartialEq, Eq)]
pub enum DefectError {
    Missing(&'static str),
    Shape(&'static str),
    NegativeOrNonfinite(&'static str),
    BoundBelowLeakage,
    HashMismatch(&'static str),
    Status,
}

pub fn certificate_json(terms: &DefectTerms, hashes: &CertificateHashes) -> Value {
    let mut fields = Map::new();
    for (key, value) in terms.reported_fields() {
        // `defect_seed_action` is a diagnostic of the term record; the
        // certificate has always carried only the bound's inputs.
        if key == "defect_seed_action" {
            continue;
        }
        fields.insert(key.into(), json!(value));
    }
    fields.insert("time".into(), json!(terms.time));
    json!({
        "schema": DEFECT_SCHEMA,
        "status": "conditionally-bounded",
        "theorem": "||exp(-itH)psi - V exp(tG)V*psi|| <= leakage + t ||D|| ||V*psi|| exp(omega_+ t)",
        "fields": fields,
        "hashes": {
            "operator": hashes.operator,
            "state": hashes.state,
            "basis": hashes.basis,
        },
        "assumptions": [
            "V is isometric in the declared joint inner product",
            "H is the identified self-adjoint realization (SM3/SM5 open)",
            "G is the returned reduced generator; omega_+ covers its Hermitian part",
            "the finite exponential is approximate; Padé/rounding are not enclosed here",
        ],
    })
}

fn number(map: &Map<String, Value>, key: &'static str) -> Result<f64, DefectError> {
    map.get(key)
        .and_then(Value::as_f64)
        .ok_or(DefectError::Missing(key))
}

pub fn verify_certificate(root: &Value, expected: &CertificateHashes) -> Result<(), DefectError> {
    if root.get("schema").and_then(Value::as_str) != Some(DEFECT_SCHEMA) {
        return Err(DefectError::Shape("schema"));
    }
    if root.get("status").and_then(Value::as_str) != Some("conditionally-bounded") {
        return Err(DefectError::Status);
    }
    let fields = root
        .get("fields")
        .and_then(Value::as_object)
        .ok_or(DefectError::Missing("fields"))?;
    for key in [
        "initial_leakage",
        "defect_frobenius",
        "seed_norm",
        "reduced_growth",
        "flow_growth",
        "time",
        "evolution_bound",
    ] {
        let value = number(fields, key)?;
        if !value.is_finite() || value < 0.0 || (key == "time" && value == 0.0) {
            return Err(DefectError::NegativeOrNonfinite(key));
        }
    }
    if number(fields, "evolution_bound")? < number(fields, "initial_leakage")? {
        return Err(DefectError::BoundBelowLeakage);
    }
    let hashes = root
        .get("hashes")
        .and_then(Value::as_object)
        .ok_or(DefectError::Missing("hashes"))?;
    for (key, expected) in [
        ("operator", &expected.operator),
        ("state", &expected.state),
        ("basis", &expected.basis),
    ] {
        let value = hashes
            .get(key)
            .and_then(Value::as_str)
            .ok_or(DefectError::Missing("hashes"))?;
        if value.len() != 64 || !value.bytes().all(|b| b.is_ascii_hexdigit()) {
            return Err(DefectError::Shape("hashes"));
        }
        if value != expected {
            return Err(DefectError::HashMismatch(key));
        }
    }
    Ok(())
}

/// Convenience for JSON-producing drivers: a map from label to certificate.
pub fn certificates_json(
    terms: &[DefectTerms],
    hashes: &CertificateHashes,
) -> BTreeMap<String, Value> {
    terms
        .iter()
        .enumerate()
        .map(|(step, terms)| (format!("step_{step}"), certificate_json(terms, hashes)))
        .collect()
}

// ---------------------------------------------------------------------------
// U4: Exact IEEE-754 dyadic-rational export for Lean / CRT certificates
// ---------------------------------------------------------------------------

/// Canonical exact IEEE-754 binary dyadic rational `mantissa * 2^exp`.
///
/// Zero is represented as `{ mantissa: 0, exp: 0 }`; every nonzero finite double
/// has odd `mantissa` and satisfies `(mantissa as f64) * 2.0_f64.powi(exp as i32) == x`
/// bit-for-bit (including subnormals).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct DyadicRat {
    pub mantissa: i64,
    pub exp: i16,
}

impl DyadicRat {
    /// Nonnegative `K` such that the reduced denominator divides `2^K`
    /// (matches `ChapterScalarCrtCertificate.IsDyadic K q`).
    pub fn den_pow2(self) -> u32 {
        if self.exp < 0 { (-self.exp) as u32 } else { 0 }
    }

    pub fn to_json(self) -> Value {
        json!({
            "mantissa": self.mantissa,
            "exp": self.exp,
            "den_pow2": self.den_pow2(),
        })
    }

    /// Deterministic Lean 4 `ℚ` literal for this dyadic rational.
    /// Emits `(m : ℚ)` for zero integer exponent, `((m : ℚ) * (2 : ℚ) ^ e)` for
    /// positive exponents, and `((m : ℚ) / (2 : ℚ) ^ k)` for negative exponents.
    pub fn to_lean_rat(self) -> String {
        if self.mantissa == 0 {
            return "(0 : ℚ)".to_string();
        }
        if self.exp == 0 {
            format!("({} : ℚ)", self.mantissa)
        } else if self.exp > 0 {
            format!("(({} : ℚ) * (2 : ℚ) ^ {})", self.mantissa, self.exp)
        } else {
            format!(
                "(({} : ℚ) / (2 : ℚ) ^ {})",
                self.mantissa,
                -(self.exp as i32)
            )
        }
    }

    /// Reconstruct the `f64` value when representable within normal exponent range.
    pub fn to_f64(self) -> f64 {
        if self.mantissa == 0 {
            0.0
        } else {
            (self.mantissa as f64) * 2.0_f64.powi(self.exp as i32)
        }
    }
}

/// Decompose a finite `f64` into its bit-exact canonical dyadic rational `mantissa * 2^exp`.
/// Returns `None` for `NaN` or `±Inf`.
pub fn f64_to_dyadic(x: f64) -> Option<DyadicRat> {
    if !x.is_finite() {
        return None;
    }
    if x == 0.0 {
        return Some(DyadicRat {
            mantissa: 0,
            exp: 0,
        });
    }
    let bits = x.to_bits();
    let sign = (bits >> 63) != 0;
    let biased_exp = ((bits >> 52) & 0x7ff) as i32;
    let frac = bits & ((1u64 << 52) - 1);
    let (sig, mut exp): (u64, i32) = if biased_exp == 0 {
        (frac, 1 - 1023 - 52)
    } else {
        ((1u64 << 52) | frac, biased_exp - 1023 - 52)
    };
    let tz = sig.trailing_zeros();
    let reduced = (sig >> tz) as i64;
    exp += tz as i32;
    Some(DyadicRat {
        mantissa: if sign { -reduced } else { reduced },
        exp: exp as i16,
    })
}

pub(crate) fn dyadic_matrix_json(mat: &DMatrix<nalgebra::Complex<f64>>) -> Result<Value, DefectError> {
    let mut rows = Vec::with_capacity(mat.nrows());
    for i in 0..mat.nrows() {
        let mut row = Vec::with_capacity(mat.ncols());
        for j in 0..mat.ncols() {
            let z = mat[(i, j)];
            let re = f64_to_dyadic(z.re).ok_or(DefectError::NegativeOrNonfinite("matrix.re"))?;
            let im = f64_to_dyadic(z.im).ok_or(DefectError::NegativeOrNonfinite("matrix.im"))?;
            row.push(json!({ "re": re.to_json(), "im": im.to_json() }));
        }
        rows.push(Value::Array(row));
    }
    Ok(Value::Array(rows))
}

pub(crate) fn dyadic_vector_json(vec: &DVector<nalgebra::Complex<f64>>) -> Result<Value, DefectError> {
    let mut out = Vec::with_capacity(vec.len());
    for i in 0..vec.len() {
        let z = vec[i];
        let re = f64_to_dyadic(z.re).ok_or(DefectError::NegativeOrNonfinite("vector.re"))?;
        let im = f64_to_dyadic(z.im).ok_or(DefectError::NegativeOrNonfinite("vector.im"))?;
        out.push(json!({ "re": re.to_json(), "im": im.to_json() }));
    }
    Ok(Value::Array(out))
}

/// Export an exact dyadic-rational certificate payload (`phi4-dyadic-crt-certificate/v1`)
/// matching the Lean `phi4_dyadic_crt_duhamel_return_bound` hypotheses.
#[allow(clippy::too_many_arguments)]
pub fn phi4_dyadic_certificate_json(
    v: &DMatrix<nalgebra::Complex<f64>>,
    hv: &DMatrix<nalgebra::Complex<f64>>,
    g: &DMatrix<nalgebra::Complex<f64>>,
    c: &DVector<nalgebra::Complex<f64>>,
    neumann_shift_margin: f64,
    amplitude_re: f64,
    amplitude_im: f64,
    duhamel_bound: f64,
) -> Result<Value, DefectError> {
    if !neumann_shift_margin.is_finite() || neumann_shift_margin <= 0.0 {
        return Err(DefectError::NegativeOrNonfinite("neumann_shift_margin"));
    }
    if !duhamel_bound.is_finite() || duhamel_bound < 0.0 {
        return Err(DefectError::NegativeOrNonfinite("duhamel_bound"));
    }
    let a_re =
        f64_to_dyadic(amplitude_re).ok_or(DefectError::NegativeOrNonfinite("amplitude_re"))?;
    let a_im =
        f64_to_dyadic(amplitude_im).ok_or(DefectError::NegativeOrNonfinite("amplitude_im"))?;
    let margin_d = f64_to_dyadic(neumann_shift_margin)
        .ok_or(DefectError::NegativeOrNonfinite("neumann_shift_margin"))?;
    let bound_d =
        f64_to_dyadic(duhamel_bound).ok_or(DefectError::NegativeOrNonfinite("duhamel_bound"))?;
    let k_max = a_re
        .den_pow2()
        .max(a_im.den_pow2())
        .max(margin_d.den_pow2())
        .max(bound_d.den_pow2());
    let amp_mod = amplitude_re.hypot(amplitude_im);
    // Outward-rounded enclosure of `(|amp| ± duhamel_bound)^2`: the exact
    // rational amplitude and bound are the dyadic values exported above.
    let amp_sq = Interval::point(amplitude_re)
        .mul(Interval::point(amplitude_re))
        .add(Interval::point(amplitude_im).mul(Interval::point(amplitude_im)));
    let amp_mod_lo = down(amp_sq.lo.max(0.0).sqrt());
    let amp_mod_hi = up(amp_sq.hi.max(0.0).sqrt());
    let lo_rad = down(amp_mod_lo - duhamel_bound);
    let lo_prob = if lo_rad <= 0.0 {
        0.0
    } else {
        mul_down(lo_rad, lo_rad)
    };
    let hi_rad = up(amp_mod_hi + duhamel_bound);
    let hi_prob = mul_up(hi_rad, hi_rad);
    Ok(json!({
        "schema": "phi4-dyadic-crt-certificate/v1",
        "lean_theorem": "BookProof.Phi4.phi4_dyadic_crt_duhamel_return_bound",
        "basis_V": dyadic_matrix_json(v)?,
        "action_HV": dyadic_matrix_json(hv)?,
        "generator_G": dyadic_matrix_json(g)?,
        "seed_c": dyadic_vector_json(c)?,
        "neumann_shift_margin": margin_d.to_json(),
        "amplitude": {
            "re": a_re.to_json(),
            "im": a_im.to_json(),
            "mod": amp_mod,
        },
        "duhamel_bound": bound_d.to_json(),
        "dyadic_exponent_K": k_max,
        "return_probability_interval": [lo_prob, hi_prob],
    }))
}

#[cfg(test)]
mod dyadic_tests {
    use super::*;

    #[test]
    fn f64_to_dyadic_roundtrip_normal_zero_subnormal() {
        for &val in &[
            0.0,
            -0.0,
            1.0,
            -0.5,
            std::f64::consts::PI,
            f64::MIN_POSITIVE,
            f64::MIN_POSITIVE / 16.0,
            1e-320,
        ] {
            let d = f64_to_dyadic(val).expect("finite double");
            assert_eq!(d.to_f64(), val);
            if val != 0.0 {
                assert_ne!(d.mantissa & 1, 0, "canonical mantissa must be odd");
            }
        }
        assert!(f64_to_dyadic(f64::NAN).is_none());
        assert!(f64_to_dyadic(f64::INFINITY).is_none());
        assert!(f64_to_dyadic(f64::NEG_INFINITY).is_none());
    }

    #[test]
    fn dyadic_lean_rat_literals_are_canonical() {
        let lit = |x: f64| f64_to_dyadic(x).expect("finite double").to_lean_rat();
        assert_eq!(lit(0.0), "(0 : ℚ)");
        assert_eq!(lit(-0.0), "(0 : ℚ)");
        assert_eq!(lit(3.0), "(3 : ℚ)");
        assert_eq!(lit(-0.5), "((-1 : ℚ) / (2 : ℚ) ^ 1)");
        assert_eq!(lit(0.5), "((1 : ℚ) / (2 : ℚ) ^ 1)");
        assert_eq!(lit(1.0), "(1 : ℚ)");
        assert_eq!(lit(-6.0), "((-3 : ℚ) * (2 : ℚ) ^ 1)");
    }
}
