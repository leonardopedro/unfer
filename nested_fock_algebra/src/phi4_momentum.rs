//! The continuous-momentum scalar fibre and a localized classical packet wall.
//!
//! The implemented shift-invert benchmark uses the fibre operator
//!
//! ```text
//! h_cont(k, φ) = ½ p_φ² + ½ (k₁²+k₂²+k₃²) φ² + (λ/4)(φ² − v²)²
//! ```
//!
//! on `L²(ℝ³_k × ℝ_φ)`.  The four coordinates `(φ, k₁, k₂, k₃)` are **all
//! continuous**: mode 0 carries the conjugate pair `q₀ = a†+a = φ`,
//! `p₀ = i(a†−a)/2 = p_φ`, and modes 1..=3 are the continuous momentum
//! multipliers `k_r = a†_r+a_r`.  No momentum sum, no spatial lattice and no
//! finite-difference neighbour link occurs anywhere: the gradient is the
//! diagonal continuous multiplier `½|k|²φ²`, which is why λφ⁴ needs no
//! spatial-derivative jet constraint.  The only discrete objects are the finite
//! Mehler–Hermite occupation window and the Krylov rank, both explicit solver
//! parameters (`docs/PHI4_NUMERICAL_PLAN.md`).
//!
//! ## Mehler widths
//!
//! `width_phi` and `width_k` are the physical widths of the continuous Mehler
//! reference Gaussian, i.e. the dimensionless coordinates are
//! `q₀ = φ/width_phi` and `q_r = k_r/width_k`.  The operator is `h_cont`
//! transported into those coordinates:
//!
//! ```text
//! h = ½ p₀²/width_phi²
//!   + ½ width_phi² width_k² Σ_r q_r² q₀²
//!   + (λ/4)(width_phi⁴ q₀⁴ − 2 v² width_phi² q₀² + v⁴),
//! ```
//!
//! which is exactly `h_cont` at unit widths (the fixture point of
//! `docs/fixtures/phi4_momentum_mehler.json`).  The full nonnegative square is
//! retained: the `λ v⁴/4` constant is an explicit term, never dropped.
//!
//! ## Outer enclosure
//!
//! The physical operator is the Quadratic Ordering `H = dΓ(h_cont)`; build it
//! with [`InnerExpr::d_gamma`] on a one-particle outer excitation.  Products
//! must be formed *inside* `h` (`dΓ(B²) ≠ dΓ(B)²` for occupation ≥ 2), and an
//! inner constant `cI` lifts to `c N_out`, so the outer vacuum is annihilated
//! identically.
//!
//! [`frozen_jet_comparison`] is the **comparison-only** decoupled static-jet
//! fibre (`BookProof/Phi4/ChapterScalarJet.lean`): it keeps the same diagonal
//! expectations but omits the continuous momentum–field coupling `½|k|²φ²`.
//! `ScalarGrid::periodic` / `two_site` in [`crate::phi4_scalar`] are the other
//! frozen comparison benchmarks.

use crate::exact_inner::{
    ActionError, ActionLimits, InnerExpr, InnerVector, JointInnerBasis, JointOuterBasis,
    NestedVector,
};
use num_complex::Complex64;
use std::collections::{BTreeMap, BTreeSet};

/// Mehler mode of the continuous field coordinate `φ`.
pub const PHI_MODE: u32 = 0;
/// Mehler modes of the continuous momentum multipliers `(k₁, k₂, k₃)`.
pub const MOMENTUM_MODES: [u32; 3] = [1, 2, 3];

/// Gaussian wall localized by χ(x) = exp(−π|x|²). Each real field is
/// Σ 2a χ(x) cos(2π u·x), with packet amplitudes a and centres u in cycles per length.
/// Computes λ/4 times the continuous Fourier norm squared of χ(field² − v²).
/// The finite sum labels analytic packet products. This evaluates a classical potential.
pub fn localized_packet_wall(packets: &[([f64; 3], f64)], lam: f64, v: f64) -> f64 {
    // Each Fourier term represents the transform of c exp(−π n |x|² + 2π i u·x).
    let mut terms = vec![(1.0, [0.0; 3], -v * v)];
    for &(left, a) in packets {
        for &(right, b) in packets {
            for s in [-1.0, 1.0] {
                for t in [-1.0, 1.0] {
                    let centre = std::array::from_fn(|j| s * left[j] + t * right[j]);
                    terms.push((3.0, centre, a * b));
                }
            }
        }
    }
    let mut norm_sq = 0.0;
    for &(n, left, a) in &terms {
        for &(m, right, b) in &terms {
            let distance_sq: f64 = (0..3).map(|j| (left[j] - right[j]).powi(2)).sum();
            let width: f64 = n + m;
            norm_sq +=
                a * b * width.powf(-1.5) * (-std::f64::consts::PI * distance_sq / width).exp();
        }
    }
    lam * norm_sq / 4.0
}

/// `R6a`: the localized continuous quartic Gram
/// `W_jk = (λ/4) ∫_{ℝ³} |χ|² f_j² f_k² d³x` for the two packet centres of
/// [`localized_packet_wall`], `u₀ = (1,0,0)`, `u₁ = (0,2,0)`, with
/// `χ(x) = e^{−π|x|²}` and `f_j(x) = 2χ(x) cos(2π u_j·x)`.
///
/// Because `|χ|² f_j² f_k² = 16χ⁶ cos² cos²`, every entry is a Gaussian cosine
/// transform `∫χ⁶ cos(2π c·x) d³x = 6^{−3/2} e^{−π|c|²/6}`, so the Gram is
/// available in closed form (it is **not** the Fourier-normalized two-packet
/// coefficient of `docs/fixtures/phi4_localized_wall.json`). At `λ = 1` the
/// entry values, the determinant and the completed-chain forms on
/// `|2m,2m⟩ − |2m−2,2m+2⟩` are the ones recorded in
/// `docs/fixtures/phi4_localized_quartic_gram.json`.
pub fn localized_quartic_gram(lam: f64) -> [[f64; 2]; 2] {
    let centres = [[1.0, 0.0, 0.0], [0.0, 2.0, 0.0]];
    let transform = |c: [f64; 3]| -> f64 {
        let norm_sq: f64 = c.iter().map(|coordinate| coordinate * coordinate).sum();
        (-std::f64::consts::PI * norm_sq / 6.0).exp() / (6.0 * 6f64.sqrt())
    };
    let mut gram = [[0.0; 2]; 2];
    for (j, uj) in centres.iter().enumerate() {
        for (k, uk) in centres.iter().enumerate() {
            let twice = |u: &[f64; 3]| std::array::from_fn(|r| 2.0 * u[r]);
            let difference: [f64; 3] = std::array::from_fn(|r| 2.0 * (uj[r] - uk[r]));
            let total: [f64; 3] = std::array::from_fn(|r| 2.0 * (uj[r] + uk[r]));
            gram[j][k] = lam
                * (transform([0.0; 3])
                    + transform(twice(uj))
                    + transform(twice(uk))
                    + 0.5 * (transform(difference) + transform(total)));
        }
    }
    gram
}

/// One continuous Mehler–Hermite factor `He_n(q) e^{−q²/4}` at `q`.
#[cfg(test)]
fn mehler_factor(n: u32, q: f64) -> Option<f64> {
    let hermite = match n {
        0 => 1.0,
        1 => q,
        2 => q * q - 1.0,
        3 => q * q * q - 3.0 * q,
        4 => q * q * q * q - 6.0 * q * q + 3.0,
        _ => return None,
    };
    Some(hermite * (-q * q / 4.0).exp())
}

/// The exact one-dimensional convolution `∫ g_a(p) g_b(Q−p) dp` of
/// `g_n(p) = He_n(p) e^{−p²/4}`, for the pairs the Cadabra2 fixture certifies.
fn convolution_factor(a: u32, b: u32, q: f64) -> Option<f64> {
    let gaussian = (-q * q / 8.0).exp() * (2.0 * std::f64::consts::PI).sqrt();
    match (a.min(b), a.max(b)) {
        (0, 0) => Some(gaussian),
        (0, 1) => Some(gaussian * q / 2.0),
        (0, 2) => Some(gaussian * q * q / 4.0),
        (2, 2) => Some(gaussian * (q.powi(4) / 16.0 - q * q + 2.0)),
        _ => None,
    }
}

/// `∫_R conv_{ab}(Q) conv_{cd}(Q) dQ`, the one-dimensional factor of the
/// continuous `Ψ` overlap. A convolution of modes with total parity
/// `(a + b) mod 2` is itself odd or even in `Q`, so a product with odd total
/// parity integrates to zero **exactly**; the remaining closed forms are the
/// ones certified in `docs/phi4_momentum_nested.cdb` section 7b.
fn convolution_overlap_factor(a: u32, b: u32, c: u32, d: u32) -> Option<f64> {
    let parity = |n: u32| n % 2;
    if (parity(a) + parity(b) + parity(c) + parity(d)) % 2 == 1 {
        return Some(0.0);
    }
    let pi32 = std::f64::consts::PI.powf(1.5);
    let left = (a.min(b), a.max(b));
    let right = (c.min(d), c.max(d));
    let key = if left <= right {
        (left, right)
    } else {
        (right, left)
    };
    match key {
        ((0, 0), (0, 0)) => Some(4.0 * pi32),
        ((0, 0), (0, 2)) => Some(2.0 * pi32),
        ((0, 2), (0, 2)) => Some(3.0 * pi32),
        ((0, 1), (0, 1)) => Some(2.0 * pi32),
        _ => None,
    }
}

/// `∫_{ℝ³} Ψ_{α,β}(Q) Ψ_{γ,δ}(Q) d³Q`, the continuous overlap of two
/// convolution packets. The `Ψ` are real, so this is **not** a Hermitian
/// inner product: the diagonal is the Plancherel norm and the off-diagonal is
/// the plain product integral. Entries of opposite parity vanish exactly.
pub fn continuous_mehler_overlap(
    alpha: [u32; 3],
    beta: [u32; 3],
    gamma: [u32; 3],
    delta: [u32; 3],
) -> Option<f64> {
    let mut total = 1.0;
    for r in 0..3 {
        total *= convolution_overlap_factor(alpha[r], beta[r], gamma[r], delta[r])?;
    }
    Some(total)
}

/// Continuous momentum-convolution `Ψ_{α,β}(Q) = ∫_{ℝ³} g_α(p) g_β(Q−p) d³p`
/// of the Mehler–Hermite functions `g_α(p) = ∏_r He_{α_r}(p_r) e^{−p_r²/4}`.
///
/// The integral is over **continuous** `ℝ³_p` — there is no momentum sum and no
/// finite-mode projection. The closed forms are the ones certified in
/// `docs/phi4_momentum_nested.cdb` (section 7) and recorded in
/// `docs/fixtures/phi4_momentum_convolution.json`; the five covered pairs are
/// `(0,0,0)∗(0,0,0)`, `(2,0,0)∗(0,0,0)`, `(2,0,0)∗(0,2,0)` and the odd
/// `(1,0,0)∗(0,0,0)` and `(1,0,0)∗(0,1,0)`, and an unsupported pair returns
/// `None` rather than a guess.
pub fn continuous_mehler_convolution(alpha: [u32; 3], beta: [u32; 3], q: [f64; 3]) -> Option<f64> {
    let mut total = 1.0;
    for r in 0..3 {
        total *= convolution_factor(alpha[r], beta[r], q[r])?;
    }
    Some(total)
}

/// `∫_{ℝ³} |Ψ_{α,β}(Q)|² d³Q`, the same quantity as the Plancherel integral
/// `∫_{ℝ³} |ĝ_α(x) ĝ_β(x)|² d³x`. Per-coordinate factors are exact:
/// `4π^{3/2}` for `(0,0)`, `2π^{3/2}` for `(0,1)`, `3π^{3/2}` for `(2,0)`,
/// `41π^{3/2}/4` for `(2,2)`.
pub fn continuous_mehler_convolution_norm(alpha: [u32; 3], beta: [u32; 3]) -> Option<f64> {
    let pi = std::f64::consts::PI;
    let mut total = 1.0;
    for r in 0..3 {
        total *= match (alpha[r].min(beta[r]), alpha[r].max(beta[r])) {
            (0, 0) => 4.0 * pi.powf(1.5),
            (0, 1) => 2.0 * pi.powf(1.5),
            (0, 2) => 3.0 * pi.powf(1.5),
            (2, 2) => 41.0 * pi.powf(1.5) / 4.0,
            _ => return None,
        };
    }
    Some(total)
}

/// A continuous-momentum λφ⁴ inner Hamiltonian `h_cont`.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct ScalarMomCont {
    pub lam: f64,
    pub v: f64,
    /// Physical width of the Mehler reference Gaussian in `φ`.
    pub width_phi: f64,
    /// Physical width of the Mehler reference Gaussian in each `k_r`.
    pub width_k: f64,
}

fn scaled(expr: InnerExpr, coefficient: f64) -> InnerExpr {
    expr.scaled(Complex64::new(coefficient, 0.0))
}

fn product(factors: Vec<InnerExpr>) -> InnerExpr {
    InnerExpr::Product(factors)
}

fn sum(terms: Vec<InnerExpr>) -> InnerExpr {
    InnerExpr::Sum(terms)
}

/// Quadratures and momenta of the diagonal phase unitary
/// `U = exp(i Σ_m θ_m n_m)`: `q_m → cos θ_m q_m + 2 sin θ_m p_m` and
/// `p_m → cos θ_m p_m − ½ sin θ_m q_m` (the extra factors are the model's
/// unnormalized pair `q = a†+a`, `p = i(a†−a)/2`, so `U` acts as a squeeze
/// rather than a rotation).  Feed the result to
/// [`ScalarMomCont::hamiltonian_with`] to build `U h U†`.
///
/// Any nonzero `θ` makes `U h U†` a different matrix from `h`; the conjugation
/// is a change of basis, not a physical change.
pub fn phase_rotated_quadratures(theta: [f64; 4]) -> ([InnerExpr; 4], [InnerExpr; 4]) {
    let mut quadratures = Vec::with_capacity(4);
    let mut momenta = Vec::with_capacity(4);
    for (mode, &angle) in theta.iter().enumerate() {
        let (sin, cos) = angle.sin_cos();
        let q = InnerExpr::coordinate(mode as u32);
        let p = InnerExpr::momentum(mode as u32);
        quadratures.push(InnerExpr::Sum(vec![
            q.clone().scaled(Complex64::new(cos, 0.0)),
            p.clone().scaled(Complex64::new(2.0 * sin, 0.0)),
        ]));
        momenta.push(InnerExpr::Sum(vec![
            p.scaled(Complex64::new(cos, 0.0)),
            q.scaled(Complex64::new(-0.5 * sin, 0.0)),
        ]));
    }
    (
        quadratures.try_into().expect("four quadratures"),
        momenta.try_into().expect("four momenta"),
    )
}

/// `exp(i Σ_m θ_m n_m)` for an occupation vector.
pub fn occupation_phase(occupations: &[u32; 4], theta: [f64; 4]) -> Complex64 {
    let angle: f64 = occupations
        .iter()
        .zip(theta)
        .map(|(&n, t)| f64::from(n) * t)
        .sum();
    Complex64::new(angle.cos(), angle.sin())
}

/// Inner state `Uψ` for `U = exp(i Σ_m θ_m n_m)`, diagonal in occupations.
pub fn phase_rotate_inner(state: &InnerVector, theta: [f64; 4]) -> InnerVector {
    state
        .iter()
        .map(|(basis, amplitude)| {
            let phase = occupation_phase(&occupations_of(basis), theta);
            (basis.clone(), amplitude * phase)
        })
        .collect()
}

/// The lift `Γ(U)` of a diagonal single-particle phase: a universe carrying
/// `k` outer copies of an inner configuration is multiplied by `phase^k`.
pub fn phase_rotate_nested(state: &NestedVector, theta: [f64; 4]) -> NestedVector {
    state
        .iter()
        .map(|(outer, amplitude)| {
            let phase = outer
                .inner_occupations()
                .into_iter()
                .map(|(inner, count)| {
                    let single = occupation_phase(&occupations_of(inner), theta);
                    single.powi(count as i32)
                })
                .fold(Complex64::new(1.0, 0.0), |acc, p| acc * p);
            (outer.clone(), amplitude * phase)
        })
        .collect()
}

/// `n!` as `f64`; the Mehler Gram weight of `He_n`.
pub fn hermite_gram(n: u32) -> f64 {
    (1..=u64::from(n))
        .map(|k| k as f64)
        .product::<f64>()
        .max(1.0)
}

fn occupation_norm(occupations: &[u32; 4]) -> f64 {
    occupations.iter().map(|&n| hermite_gram(n)).product()
}

impl ScalarMomCont {
    /// The fixture point: `λ = v = 1` at unit Mehler widths.
    pub fn unit() -> Self {
        Self {
            lam: 1.0,
            v: 1.0,
            width_phi: 1.0,
            width_k: 1.0,
        }
    }

    pub fn with_parameters(lam: f64, v: f64, width_phi: f64, width_k: f64) -> Self {
        Self {
            lam,
            v,
            width_phi,
            width_k,
        }
    }

    /// The ordered inner Hamiltonian `h_cont` (see the module documentation).
    ///
    /// The tree is built directly — never through `Expression::expand()` — and
    /// every product is formed inside `h` before the single `dΓ` lift.
    pub fn hamiltonian(&self) -> InnerExpr {
        let quadratures = std::array::from_fn(|mode| InnerExpr::coordinate(mode as u32));
        let momenta = std::array::from_fn(|mode| InnerExpr::momentum(mode as u32));
        self.hamiltonian_with(&quadratures, &momenta)
    }

    /// `h_cont` with the coordinate and momentum operators supplied by the
    /// caller, indexed by Mehler mode (`0` is `φ`).  [`Self::hamiltonian`] is
    /// the identity choice.  This is the change-of-basis hook: substituting
    /// `q_m → cos θ_m q_m + 2 sin θ_m p_m` and `p_m → cos θ_m p_m − ½ sin θ_m q_m`
    /// builds `U h U†` for the diagonal phase unitary
    /// `U = exp(i Σ_m θ_m n_m)`, whose action on an occupation label is the
    /// phase `exp(i Σ_m θ_m n_m)`.  Both substitutions are linear and
    /// homogeneous, so the substituted tree keeps `h`'s per-mode parity and
    /// total degree.
    pub fn hamiltonian_with(
        &self,
        quadratures: &[InnerExpr; 4],
        momenta: &[InnerExpr; 4],
    ) -> InnerExpr {
        let wphi = self.width_phi;
        let wphi2 = wphi * wphi;
        let wk2 = self.width_k * self.width_k;
        let q0 = quadratures[PHI_MODE as usize].clone();

        let p0 = momenta[PHI_MODE as usize].clone();
        let kinetic = scaled(product(vec![p0.clone(), p0]), 0.5 / wphi2);

        let mut gradient = InnerExpr::Scalar(Complex64::new(0.0, 0.0));
        for r in MOMENTUM_MODES {
            let qr = quadratures[r as usize].clone();
            gradient = sum(vec![
                gradient,
                scaled(
                    product(vec![qr.clone(), qr, q0.clone(), q0.clone()]),
                    0.5 * wphi2 * wk2,
                ),
            ]);
        }

        let quarter = self.lam / 4.0;
        let wall = sum(vec![
            scaled(
                product(vec![q0.clone(), q0.clone(), q0.clone(), q0.clone()]),
                quarter * wphi2 * wphi2,
            ),
            scaled(
                product(vec![q0.clone(), q0.clone()]),
                -0.5 * self.lam * self.v * self.v * wphi2,
            ),
            InnerExpr::Scalar(Complex64::new(quarter * self.v.powi(4), 0.0)),
        ]);

        sum(vec![kinetic, gradient, wall])
    }

    /// The one-particle inner basis label of a Hermite occupation vector.
    pub fn inner_basis(&self, occupations: [u32; 4]) -> Result<JointInnerBasis, ActionError> {
        JointInnerBasis::new(
            occupations
                .iter()
                .enumerate()
                .map(|(mode, &n)| (mode as u32, n)),
            [],
        )
    }

    /// Apply `h` to a superposition of **unnormalized** product Hermites
    /// `Σ_occ c_occ He_occ(φ) Π He_{n_r}(k_r)`, returning the same unnormalized
    /// Hermite coefficients of the image.
    ///
    /// The inner action itself is the ordered normalized-occupation action;
    /// the `√(n₀! n₁! n₂! n₃!)` factors are the exact Mehler Gram conversion
    /// (`‖He_n‖² = n!`).  Nothing is reordered.
    pub fn hermite_apply(
        &self,
        support: &[([u32; 4], f64)],
    ) -> Result<BTreeMap<[u32; 4], f64>, ActionError> {
        let mut input = InnerVector::new();
        for (occupations, coefficient) in support {
            let basis = self.inner_basis(*occupations)?;
            let amplitude = coefficient * occupation_norm(occupations).sqrt();
            let previous = input.get(&basis).copied().unwrap_or_default();
            input.insert(basis, previous + Complex64::new(amplitude, 0.0));
        }
        let image = self.hamiltonian().apply(&input, ActionLimits::default())?;
        let mut column = BTreeMap::new();
        for (basis, amplitude) in image {
            let occupations = occupations_of(&basis);
            let coefficient = amplitude.re / occupation_norm(&occupations).sqrt();
            if coefficient != 0.0 {
                let previous = column.get(&occupations).copied().unwrap_or(0.0);
                column.insert(occupations, previous + coefficient);
            }
        }
        Ok(column)
    }

    /// `‖Σ c_occ He_occ‖²` in the continuous Mehler measure `e^{-|q|²/2}`.
    pub fn hermite_norm_squared(support: &[([u32; 4], f64)]) -> f64 {
        support
            .iter()
            .map(|(occupations, coefficient)| {
                coefficient * coefficient * occupation_norm(occupations)
            })
            .sum()
    }

    /// The unit-norm inner state of a superposition of unnormalized product
    /// Hermites, in the ordered normalized-occupation representation.
    pub fn hermite_state(&self, support: &[([u32; 4], f64)]) -> InnerVector {
        let norm = Self::hermite_norm_squared(support).sqrt();
        let mut state = InnerVector::new();
        for (occupations, coefficient) in support {
            let basis = self
                .inner_basis(*occupations)
                .expect("occupation vector is a valid inner label");
            let amplitude = coefficient * occupation_norm(occupations).sqrt() / norm;
            let previous = state.get(&basis).copied().unwrap_or_default();
            state.insert(basis, previous + Complex64::new(amplitude, 0.0));
        }
        state
    }

    /// One outer excitation of a unit-norm inner state — an element of the
    /// nested Fock space on which `dΓ(h_cont)` acts.
    pub fn one_particle(&self, support: &[([u32; 4], f64)]) -> crate::exact_inner::NestedVector {
        let mut state = crate::exact_inner::NestedVector::new();
        // Each outer label carries exactly one inner configuration, so the
        // unit-norm inner amplitudes are preserved by the lift.
        for (basis, amplitude) in self.hermite_state(support) {
            let outer = JointOuterBasis::bosonic([(basis, 1)]).expect("bosonic label");
            state.insert(outer, amplitude);
        }
        state
    }

    /// Every single-universe outer label with **even** occupations in all four
    /// modes, `n₀` of the requested `φ` parity, and total Hermite degree
    /// `n₀+n₁+n₂+n₃ ≤ max_degree`.
    ///
    /// `h_cont` is even in every coordinate — quadratic and quartic in `q₀`,
    /// and quadratic in each `q_r` — so each coordinate's occupation parity is
    /// separately conserved.  The even-occupation sector is exactly closed
    /// under the generator for an even-window seed, so no odd-`k` label is
    /// inside the model's reachable spectrum from the Mehler vacuum.
    pub fn window_labels(max_degree: u32) -> BTreeSet<JointOuterBasis> {
        Self::window_labels_of_parity(max_degree, 0)
    }

    /// As [`Self::window_labels`], with the field occupation restricted to the
    /// given `φ` parity (`0` even, `1` odd).  `h_cont` is even in `φ`, so the
    /// two parities decouple exactly.
    pub fn window_labels_of_parity(max_degree: u32, parity: u32) -> BTreeSet<JointOuterBasis> {
        assert!(parity <= 1, "parity is 0 or 1");
        let mut labels = BTreeSet::new();
        let mut n0 = parity;
        while n0 <= max_degree {
            let rest = max_degree - n0;
            for n1 in (0..=rest).step_by(2) {
                for n2 in (0..=(rest - n1)).step_by(2) {
                    for n3 in (0..=(rest - n1 - n2)).step_by(2) {
                        let occupations = [n0, n1, n2, n3];
                        let inner = JointInnerBasis::new(
                            occupations
                                .iter()
                                .enumerate()
                                .map(|(mode, &n)| (mode as u32, n)),
                            [],
                        )
                        .expect("valid occupations");
                        labels
                            .insert(JointOuterBasis::bosonic([(inner, 1)]).expect("bosonic label"));
                    }
                }
            }
            n0 += 2;
        }
        labels
    }
}

/// Occupations `[n₀, n₁, n₂, n₃]` of a joint inner label.
pub fn occupations_of(basis: &JointInnerBasis) -> [u32; 4] {
    let mut occupations = [0u32; 4];
    for (mode, n) in basis.bosons() {
        occupations[*mode as usize] = *n;
    }
    occupations
}

/// Total Hermite degree `n₀+n₁+n₂+n₃` of a joint inner label.
pub fn total_degree(basis: &JointInnerBasis) -> u32 {
    occupations_of(basis).iter().sum()
}

/// The `S₃`-symmetric 11-mode output window of the exact fixture
/// (`docs/fixtures/phi4_momentum_mehler.json`): each entry is a label and the
/// unnormalized product-Hermite occupations it is the sum of.
pub const S3_MODES: [(&str, &[[u32; 4]]); 11] = [
    ("1", &[[0, 0, 0, 0]]),
    ("He2(phi)", &[[2, 0, 0, 0]]),
    ("K2", &[[0, 2, 0, 0], [0, 0, 2, 0], [0, 0, 0, 2]]),
    ("He2(phi)K2", &[[2, 2, 0, 0], [2, 0, 2, 0], [2, 0, 0, 2]]),
    ("He4(phi)", &[[4, 0, 0, 0]]),
    ("He6(phi)", &[[6, 0, 0, 0]]),
    ("He4(phi)K2", &[[4, 2, 0, 0], [4, 0, 2, 0], [4, 0, 0, 2]]),
    ("K4", &[[0, 4, 0, 0], [0, 0, 4, 0], [0, 0, 0, 4]]),
    ("K22", &[[0, 2, 2, 0], [0, 2, 0, 2], [0, 0, 2, 2]]),
    ("He2(phi)K4", &[[2, 4, 0, 0], [2, 0, 4, 0], [2, 0, 0, 4]]),
    ("He2(phi)K22", &[[2, 2, 2, 0], [2, 2, 0, 2], [2, 0, 2, 2]]),
];

/// Mehler Gram weights `‖mode_i‖²` of [`S3_MODES`].
pub const S3_GRAMS: [f64; 11] = [
    1.0, 2.0, 6.0, 12.0, 24.0, 720.0, 144.0, 72.0, 12.0, 144.0, 24.0,
];

impl ScalarMomCont {
    /// The unnormalized-Hermite coefficient of output mode `j` in `h·(mode i)`.
    ///
    /// The input mode is a sum of `S₃`-related product Hermites, so its image is
    /// the sum of their images.  The output mode is a single function (not a
    /// sum), so its coefficient is read from one representative label; the
    /// `S₃`-related labels must agree, and that agreement is asserted.
    pub fn s3_entry(&self, input: usize, output: usize) -> f64 {
        let support: Vec<([u32; 4], f64)> = S3_MODES[input]
            .1
            .iter()
            .map(|&occupations| (occupations, 1.0))
            .collect();
        let column = self.hermite_apply(&support).expect("finite Mehler action");
        let coefficients: Vec<f64> = S3_MODES[output]
            .1
            .iter()
            .map(|occupations| column.get(occupations).copied().unwrap_or(0.0))
            .collect();
        let first = coefficients[0];
        debug_assert!(
            coefficients
                .iter()
                .all(|&coefficient| (coefficient - first).abs() < 1e-10),
            "S3 symmetry broken at mode {}: {coefficients:?}",
            S3_MODES[output].0
        );
        first
    }

    /// The full `11 × 3` exact mode table `cols[input][output]`.
    pub fn s3_columns(&self) -> [[f64; 11]; 3] {
        let mut columns = [[0.0_f64; 11]; 3];
        for (input, column) in columns.iter_mut().enumerate() {
            for (output, entry) in column.iter_mut().enumerate() {
                *entry = self.s3_entry(input, output);
            }
        }
        columns
    }

    /// `⟨h⟩`, `⟨h²⟩ − ⟨h⟩²` and the squared norm outside the three-mode window
    /// `{1, He₂(φ), K₂}` for the seed `1`, in the unnormalized Hermite table.
    pub fn seed_moments(&self) -> (f64, f64, f64) {
        let columns = self.s3_columns();
        let mean = columns[0][0];
        let variance = columns[0]
            .iter()
            .zip(S3_GRAMS)
            .skip(1)
            .map(|(coefficient, gram)| coefficient * coefficient * gram)
            .sum();
        let outside = columns[0]
            .iter()
            .zip(S3_GRAMS)
            .skip(3)
            .map(|(coefficient, gram)| coefficient * coefficient * gram)
            .sum();
        (mean, variance, outside)
    }

    /// The `3 × 3` window matrix in unnormalized Hermite coordinates.
    pub fn window_matrix(&self) -> [[f64; 3]; 3] {
        let columns = self.s3_columns();
        let mut matrix = [[0.0_f64; 3]; 3];
        for (input, column) in columns.iter().enumerate() {
            for output in 0..3 {
                matrix[output][input] = column[output];
            }
        }
        matrix
    }
}

/// COMPARISON ONLY — frozen decoupled static-jet fibre
/// (`BookProof/Phi4/ChapterScalarJet.lean`): `½ p_φ² + ½ Σ_r k_r² + U(φ)`.
///
/// It has the same diagonal expectations as [`ScalarMomCont`] but no
/// continuous momentum–field coupling `½|k|²φ²`, so it is a reproducible
/// contrast benchmark, never the primary model.
pub fn frozen_jet_comparison() -> InnerExpr {
    let model = ScalarMomCont::unit();
    let h = model.hamiltonian();
    // Remove ½ Σ_r q_r² q₀² and restore the free ½ Σ_r k_r² = ½ Σ_r (He₂(k_r)+1).
    let mut terms = match h {
        InnerExpr::Sum(terms) => terms,
        _ => unreachable!("h_cont is built as a sum"),
    };
    terms.remove(1); // the continuous gradient block
    let q0 = InnerExpr::coordinate(PHI_MODE);
    let mut free = InnerExpr::Scalar(Complex64::new(0.0, 0.0));
    for r in MOMENTUM_MODES {
        let qr = InnerExpr::coordinate(r);
        free = sum(vec![free, scaled(product(vec![qr.clone(), qr]), 0.5)]);
        free = sum(vec![free, InnerExpr::Scalar(Complex64::new(0.5, 0.0))]);
    }
    let _ = q0;
    sum(vec![InnerExpr::Sum(terms), free])
}

/// Radial ball mass of the Mehler-vacuum seed's momentum-space density.
///
/// The seed occupies `He_0` in every momentum mode.  The Mehler–Hermite basis
/// functions are `g_n(q) = He_n(q) e^{-q²/4}` (`docs/PHI4_ANALYTIC_PLAN.md`), so
/// in the dimensionless Mehler variable `q_r = k_r / width_k` the seed's density
/// is `|g_0(q)|² = e^{-|q|²/2}` — unit variance per component, *not* the
/// `e^{-|q|²}` an amplitude of `e^{-q²/2}` would give — and its radial density is
/// `√(2/π) t² e^{-t²/2}`. This returns the integral of that density from `0` to
/// `radius_over_width` by a fixed 8192-panel Simpson rule, i.e. the fraction of
/// the seed's `k`-space weight inside the ball `|k| < width_k · radius_over_width`.
///
/// The fraction is also the mass fraction of the full `φ²|ψ|²` weight, because
/// the seed factorises into a `φ` factor and a `k` factor and the `φ` factor
/// cancels between numerator and denominator.
pub fn vacuum_momentum_ball_mass(radius_over_width: f64) -> f64 {
    assert!(radius_over_width >= 0.0, "radius is nonnegative");
    let panels = 8192usize;
    let h = radius_over_width / panels as f64;
    let density = |t: f64| (2.0 / std::f64::consts::PI).sqrt() * t * t * (-0.5 * t * t).exp();
    let mut total = density(0.0) + density(radius_over_width);
    for i in 1..panels {
        let weight = if i % 2 == 1 { 4.0 } else { 2.0 };
        total += weight * density(i as f64 * h);
    }
    total * h / 3.0
}

/// Largest ball radius, on a `1e-6` grid of the Mehler width, whose `k`-space
/// weight is at most `tolerance`; returned in momentum units together with the
/// ball mass at that radius.
///
/// The seed is a Gaussian, so **every** positive radius carries weight: this is
/// the effective support radius the dispersion floor can use, never an exact
/// vanishing radius. At `tolerance = 1e-3` on the unit model it gives
/// `radius ≈ 0.155876` with mass `≈ 9.99984e-4`.
pub fn vacuum_momentum_support_radius(width_k: f64, tolerance: f64) -> (f64, f64) {
    assert!(width_k > 0.0, "positive Mehler width");
    assert!(tolerance > 0.0 && tolerance < 1.0, "tolerance in (0, 1)");
    let (mut lo, mut hi) = (0.0_f64, 2.0_f64);
    // `hi = 2` already carries most of the weight, so the bracket holds.
    for _ in 0..80 {
        let mid = 0.5 * (lo + hi);
        if vacuum_momentum_ball_mass(mid) <= tolerance {
            lo = mid;
        } else {
            hi = mid;
        }
    }
    let grid = 1e6;
    let units = (lo * grid).floor() / grid;
    (width_k * units, vacuum_momentum_ball_mass(units))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn vacuum_momentum_support_is_a_monotone_effective_radius() {
        assert!(vacuum_momentum_ball_mass(0.0).abs() < 1e-15);
        assert!(vacuum_momentum_ball_mass(8.0) > 0.999_999);
        let mut previous = 0.0;
        for step in 1..=200 {
            let mass = vacuum_momentum_ball_mass(step as f64 * 0.02);
            assert!(mass > previous, "ball mass must increase with radius");
            previous = mass;
        }
        let (radius, fraction) = vacuum_momentum_support_radius(1.0, 1e-3);
        assert!((radius - 0.155_876).abs() < 1e-9, "unit radius {radius}");
        assert!(
            fraction <= 1e-3,
            "fraction {fraction} exceeds the tolerance"
        );
        // The literal is the value the Simpson-bisection path produces on this
        // source; the `1e-9` tolerance keeps a rebuild's last-digit move green.
        assert!((fraction - 9.999_841_228_128_614e-4).abs() < 1e-9);
        let (wide, wide_fraction) = vacuum_momentum_support_radius(1.5, 1e-3);
        assert!((wide - 1.5 * radius).abs() < 1e-9, "width scaling {wide}");
        assert!((wide_fraction - fraction).abs() < 1e-12);
    }

    /// The exact `11 × 3` table of `docs/phi4_momentum_nested.cdb`
    /// (CHECK `eleven-mode-s3-columns`).
    const EXPECTED_COLUMNS: [[f64; 11]; 3] = [
        [
            17.0 / 8.0,
            19.0 / 8.0,
            1.0 / 2.0,
            1.0 / 2.0,
            1.0 / 4.0,
            0.0,
            0.0,
            0.0,
            0.0,
            0.0,
            0.0,
        ],
        [
            19.0 / 4.0,
            125.0 / 8.0,
            1.0,
            5.0 / 2.0,
            35.0 / 8.0,
            1.0 / 4.0,
            1.0 / 2.0,
            0.0,
            0.0,
            0.0,
            0.0,
        ],
        [
            3.0,
            3.0,
            33.0 / 8.0,
            35.0 / 8.0,
            0.0,
            0.0,
            1.0 / 4.0,
            1.0 / 2.0,
            1.0,
            1.0 / 2.0,
            1.0,
        ],
    ];

    fn close(actual: f64, expected: f64) -> bool {
        (actual - expected).abs() < 1e-12
    }

    #[test]
    fn eleven_mode_s3_columns_match_the_exact_fixture() {
        let model = ScalarMomCont::unit();
        let columns = model.s3_columns();
        for input in 0..3 {
            for output in 0..11 {
                assert!(
                    close(columns[input][output], EXPECTED_COLUMNS[input][output]),
                    "column {} mode {} ({}): got {}, expected {}",
                    input,
                    output,
                    S3_MODES[output].0,
                    columns[input][output],
                    EXPECTED_COLUMNS[input][output]
                );
            }
        }
    }

    #[test]
    fn seed_moments_match_the_fixture() {
        let (mean, variance, outside) = ScalarMomCont::unit().seed_moments();
        assert!(close(mean, 17.0 / 8.0), "mean {mean}");
        assert!(close(variance, 553.0 / 32.0), "variance {variance}");
        assert!(close(outside, 9.0 / 2.0), "outside {outside}");
    }

    #[test]
    fn window_matrix_is_hermitian_in_the_physical_gram() {
        let window = ScalarMomCont::unit().window_matrix();
        let gram = [1.0, 2.0, 6.0];
        for i in 0..3 {
            for j in 0..3 {
                let left = gram[i] * window[i][j];
                let right = window[j][i] * gram[j];
                assert!(close(left, right), "({i},{j}) {left} vs {right}");
            }
        }
        assert!(close(window[0][0], 17.0 / 8.0));
        assert!(close(window[1][0], 19.0 / 8.0));
        assert!(close(window[0][1], 19.0 / 4.0));
        assert!(close(window[2][0], 1.0 / 2.0));
        assert!(close(window[0][2], 3.0));
    }

    #[test]
    fn odd_seed_column_matches_the_fixture() {
        let model = ScalarMomCont::unit();
        let column = model
            .hermite_apply(&[([1, 0, 0, 0], 1.0)])
            .expect("finite action");
        // 59/8 He1(φ) + 27/8 He3(φ) + 1/4 He5(φ)
        //   + 3/2 He1(φ)K2 + 1/2 He3(φ)K2.
        assert!(close(column[&[1, 0, 0, 0]], 59.0 / 8.0));
        assert!(close(column[&[3, 0, 0, 0]], 27.0 / 8.0));
        assert!(close(column[&[5, 0, 0, 0]], 1.0 / 4.0));
        for r in MOMENTUM_MODES {
            let mut occupations = [1, 0, 0, 0];
            occupations[r as usize] = 2;
            assert!(close(column[&occupations], 3.0 / 2.0), "{occupations:?}");
            occupations[0] = 3;
            assert!(close(column[&occupations], 1.0 / 2.0), "{occupations:?}");
        }
        // φ ↦ −φ parity: no even-φ output survives an odd seed.
        for (occupations, coefficient) in &column {
            assert!(
                occupations[0] % 2 == 1 || *coefficient == 0.0,
                "even output {occupations:?} = {coefficient}"
            );
        }
    }

    #[test]
    fn frozen_jet_comparison_drops_the_momentum_coupling() {
        let model = ScalarMomCont::unit();
        let columns = model.s3_columns();
        let variance: f64 = columns[0]
            .iter()
            .zip(S3_GRAMS)
            .skip(1)
            .map(|(c, g)| c * c * g)
            .sum();
        // The jet comparison's seed image: same diagonal, no He₂(φ)K₂ coupling.
        let jet = frozen_jet_comparison();
        let input = model.hermite_state(&[([0, 0, 0, 0], 1.0)]);
        let image = jet.apply(&input, ActionLimits::default()).unwrap();
        let mut jet_variance = 0.0;
        let mut coupling = 0.0;
        for (basis, amplitude) in &image {
            let occupations = occupations_of(basis);
            let norm = occupation_norm(&occupations).sqrt();
            let coefficient = amplitude.re / norm;
            if occupations != [0, 0, 0, 0] {
                jet_variance += coefficient * coefficient * norm * norm;
            }
            if occupations == [2, 2, 0, 0]
                || occupations == [2, 0, 2, 0]
                || occupations == [2, 0, 0, 2]
            {
                coupling += coefficient;
            }
        }
        assert!(
            close(variance - jet_variance, 51.0 / 4.0),
            "{variance} {jet_variance}"
        );
        // The seed column carries the He₂(φ)K₂ coupling 1/2; the jet fibre has none.
        assert!(close(columns[0][3], 1.0 / 2.0));
        assert!(coupling == 0.0, "jet coupling {coupling}");
    }

    #[test]
    fn outer_quadratic_ordering_enclosure() {
        let model = ScalarMomCont::unit();
        let inner = model.inner_basis([0, 0, 0, 0]).unwrap();
        let empty = crate::exact_inner::NestedVector::new();
        assert!(
            model
                .hamiltonian()
                .d_gamma(&empty, ActionLimits::default())
                .unwrap()
                .is_empty(),
            "the outer vacuum is annihilated"
        );

        // Inner shift cI lifts to c N_out: 0, c, 2c on n = 0, 1, 2 excitations.
        let shift = InnerExpr::Scalar(Complex64::new(0.7, 0.0));
        for n in 0..3 {
            let mut outer = crate::exact_inner::NestedVector::new();
            if n >= 1 {
                outer.insert(
                    JointOuterBasis::bosonic([(inner.clone(), 1)]).unwrap(),
                    Complex64::new(1.0, 0.0),
                );
            }
            if n == 2 {
                outer.insert(
                    JointOuterBasis::bosonic([(inner.clone(), 2)]).unwrap(),
                    Complex64::new(1.0, 0.0),
                );
            }
            let image = shift.d_gamma(&outer, ActionLimits::default()).unwrap();
            for (basis, amplitude) in &image {
                let expected = 0.7 * basis.particle_number() as f64;
                assert!(close(amplitude.re, expected), "n={n} {basis:?}");
            }
            if n == 0 {
                assert!(image.is_empty());
            }
        }

        // dΓ(B)² ≠ dΓ(B²) at n = 2: the inner product must be formed first.
        let b = InnerExpr::coordinate(PHI_MODE);
        let mut two = crate::exact_inner::NestedVector::new();
        two.insert(
            JointOuterBasis::bosonic([(inner.clone(), 2)]).unwrap(),
            Complex64::new(1.0, 0.0),
        );
        let once = b.d_gamma(&two, ActionLimits::default()).unwrap();
        let squared_lift = b.d_gamma(&once, ActionLimits::default()).unwrap();
        let lifted_square = InnerExpr::Product(vec![b.clone(), b.clone()])
            .d_gamma(&two, ActionLimits::default())
            .unwrap();
        let difference: f64 = squared_lift
            .iter()
            .map(|(basis, amplitude)| {
                let other = lifted_square.get(basis).copied().unwrap_or_default();
                (amplitude - other).norm()
            })
            .sum();
        assert!(
            difference > 1e-9,
            "cross-particle defect vanished: {difference}"
        );
    }

    #[test]
    fn phase_rotation_conjugates_the_hamiltonian() {
        // h' = U h U† must satisfy h' (Uψ) = U (h ψ) on a non-vacuum seed, so
        // the change-of-basis control transports the operator and the state
        // together rather than changing either one alone.
        use crate::exact_inner::{JointInnerBasis, NestedVector};

        let theta = [0.7, 0.3, -0.45, 1.1];
        let model = ScalarMomCont::unit();
        let (q, p) = phase_rotated_quadratures(theta);
        let h = model.hamiltonian();
        let rotated = model.hamiltonian_with(&q, &p);

        let support = [([1, 0, 0, 0], 1.0)];
        let inner = model.hermite_state(&support);
        let expected = phase_rotate_inner(
            &h.apply(&inner, ActionLimits::default())
                .expect("finite action"),
            theta,
        );
        let actual = rotated
            .apply(&phase_rotate_inner(&inner, theta), ActionLimits::default())
            .expect("finite action");
        let mut labels: std::collections::BTreeSet<&JointInnerBasis> = expected.keys().collect();
        labels.extend(actual.keys());
        let defect: f64 = labels
            .into_iter()
            .map(|label| {
                let left = expected.get(label).copied().unwrap_or_default();
                let right = actual.get(label).copied().unwrap_or_default();
                (left - right).norm_sqr()
            })
            .sum::<f64>()
            .sqrt();
        assert!(defect < 1e-12, "conjugation defect {defect}");

        // The outer lift transports the seed the same way.
        let nested: NestedVector = model.one_particle(&support);
        let rotated_seed = phase_rotate_nested(&nested, theta);
        let expect_phase = occupation_phase(&[1, 0, 0, 0], theta);
        assert!(rotated_seed.values().all(|amplitude| {
            (amplitude - expect_phase * nested.values().next().unwrap()).norm() < 1e-15
        }));
    }

    #[test]
    fn change_of_basis_changes_the_window_operator_matrix() {
        // The null control is a basis change, not an invariance of the written
        // tree: transporting `h -> U h U†` with `theta != 0` changes the
        // projected operator inside the declared window, while the P12 suite's
        // exact response stays zero because the seed is transported with it.
        let theta = [0.0, 0.3, -0.45, 1.1];
        let model = ScalarMomCont::unit();
        let window = ScalarMomCont::window_labels_of_parity(8, 1);
        let (quadratures, momenta) = phase_rotated_quadratures(theta);
        let h = model.hamiltonian();
        let rotated = model.hamiltonian_with(&quadratures, &momenta);

        // One column of `P h P` per window label, projected onto the window
        // exactly as the suite's dense window reference does.
        let columns = |operator: &InnerExpr| {
            window
                .iter()
                .map(|label| {
                    let image = operator
                        .d_gamma(
                            &NestedVector::from([(label.clone(), Complex64::new(1.0, 0.0))]),
                            ActionLimits::default(),
                        )
                        .expect("finite action");
                    let projected: BTreeMap<JointOuterBasis, Complex64> = image
                        .into_iter()
                        .filter(|(target, _)| window.contains(target))
                        .collect();
                    projected
                })
                .collect::<Vec<_>>()
        };
        let base = columns(&h);
        let transported = columns(&rotated);

        // Frobenius norm of `P h' P - P h P`: the scalar the P12 record stores as
        // `operator_matrix_difference` (78.616 on this window, so a floor of 50
        // pins a substantial change without pinning its digits).
        let mut squared = 0.0;
        for (base_column, transported_column) in base.iter().zip(transported.iter()) {
            let mut labels: BTreeSet<&JointOuterBasis> = base_column.keys().collect();
            labels.extend(transported_column.keys());
            for label in labels {
                let left = base_column.get(label).copied().unwrap_or_default();
                let right = transported_column.get(label).copied().unwrap_or_default();
                squared += (left - right).norm_sqr();
            }
        }
        let difference = squared.sqrt();
        assert!(
            difference > 50.0,
            "the transported operator must differ inside the window, got {difference}"
        );
    }

    /// `Q4`/`Q8`: the closed-form continuous Mehler–Hermite convolutions and
    /// their Plancherel norms are bound to the Cadabra2 record emitted by
    /// `docs/phi4_momentum_nested.cdb` section 7.
    #[test]
    fn continuous_mehler_convolution_matches_fixture() {
        let path = concat!(
            env!("CARGO_MANIFEST_DIR"),
            "/../docs/fixtures/phi4_momentum_convolution.json"
        );
        let text = std::fs::read_to_string(path).expect("convolution fixture is checked in");
        let record: serde_json::Value = serde_json::from_str(&text).expect("fixture JSON");
        assert_eq!(
            record["schema"].as_str(),
            Some("phi4-momentum-convolution/v1")
        );
        let pairs = record["pairs"].as_array().expect("pairs");
        assert_eq!(pairs.len(), 5, "five certified continuous pairs");
        for pair in pairs {
            let read = |key: &str| -> [u32; 3] {
                let values = pair[key].as_array().expect(key);
                std::array::from_fn(|r| values[r].as_u64().expect("occupation") as u32)
            };
            let alpha = read("alpha");
            let beta = read("beta");
            let rational = |text: &str| -> f64 {
                match text.split_once('/') {
                    Some((numerator, denominator)) => {
                        numerator.parse::<f64>().expect("numerator")
                            / denominator.parse::<f64>().expect("denominator")
                    }
                    None => text.parse().expect("rational"),
                }
            };
            for sample in pair["samples"].as_array().expect("samples") {
                let q: [f64; 3] = std::array::from_fn(|r| {
                    rational(sample["q"][r].as_str().expect("rational string"))
                });
                let expected = sample["value"].as_f64().expect("value");
                let actual = continuous_mehler_convolution(alpha, beta, q).expect("covered pair");
                assert!(
                    (actual - expected).abs() <= 1e-12 * (1.0 + expected.abs()),
                    "Ψ_{alpha:?},{beta:?}({q:?}): got {actual}, fixture {expected}"
                );
            }
            let expected_norm = pair["plancherel_float"].as_f64().expect("norm");
            let actual_norm =
                continuous_mehler_convolution_norm(alpha, beta).expect("covered pair");
            assert!(
                (actual_norm - expected_norm).abs() <= 1e-12 * (1.0 + expected_norm.abs()),
                "Plancherel norm for {alpha:?}*{beta:?}: got {actual_norm}, fixture {expected_norm}"
            );
        }
        assert_eq!(
            record["mutation_control"]["name"].as_str(),
            Some("drop-cross-coordinate-factor")
        );
    }

    /// The closed forms are not just fitted to the fixture: each one-dimensional
    /// convolution is checked against a continuous Simpson quadrature of
    /// `∫ He_a(p) He_b(Q−p) e^{−(p²+(Q−p)²)/4} dp` on a truncated real line whose
    /// Gaussian tail is far below `1e-12`.
    #[test]
    fn continuous_mehler_convolution_matches_numerical_integration() {
        let limit = 40.0;
        let steps = 400_000usize;
        let h = 2.0 * limit / steps as f64;
        let integrate = |a: u32, b: u32, q: f64| -> f64 {
            let integrand =
                |p: f64| mehler_factor(a, p).unwrap() * mehler_factor(b, q - p).unwrap();
            (0..=steps)
                .map(|i| {
                    let p = -limit + i as f64 * h;
                    let weight = if i == 0 || i == steps {
                        1.0
                    } else if i % 2 == 1 {
                        4.0
                    } else {
                        2.0
                    };
                    weight * integrand(p)
                })
                .sum::<f64>()
                * h
                / 3.0
        };
        for (a, b) in [(0, 0), (0, 1), (0, 2), (2, 2)] {
            for q in [-2.3, -0.7, 0.0, 0.4, 1.7] {
                let closed = convolution_factor(a, b, q).expect("covered pair");
                let numeric = integrate(a, b, q);
                assert!(
                    (closed - numeric).abs() <= 1e-9 * (1.0 + closed.abs()),
                    "1D convolution ({a},{b}) at {q}: closed {closed}, numeric {numeric}"
                );
            }
        }
    }

    /// `R6a`: the 3×3 `Ψ` overlap Gram `G[i][j] = ∫ Ψ_i Ψ_j d³Q` over the even
    /// seed, the even quadratic excitation and the first odd excitation. The
    /// entries are bound to `cdb` section 7b, the even/odd zeros are exact by
    /// parity, and the leading minors certify positive definiteness.
    #[test]
    fn continuous_overlap_gram_is_parity_block_diagonal() {
        let path = concat!(
            env!("CARGO_MANIFEST_DIR"),
            "/../docs/fixtures/phi4_momentum_convolution.json"
        );
        let text = std::fs::read_to_string(path).expect("convolution fixture is checked in");
        let record: serde_json::Value = serde_json::from_str(&text).expect("fixture JSON");
        let gram = &record["overlap_gram"];
        let pairs = gram["pairs"].as_array().expect("gram pairs");
        assert_eq!(pairs.len(), 3, "three pairs span the overlap Gram");
        let read = |pair: &serde_json::Value, side: usize| -> [u32; 3] {
            let values = pair[side].as_array().expect("pair side");
            std::array::from_fn(|r| values[r].as_u64().expect("occupation") as u32)
        };
        let mut live = [[0.0f64; 3]; 3];
        for (i, left) in pairs.iter().enumerate() {
            for (j, right) in pairs.iter().enumerate() {
                let actual = continuous_mehler_overlap(
                    read(left, 0),
                    read(left, 1),
                    read(right, 0),
                    read(right, 1),
                )
                .expect("covered overlap");
                let expected = gram["entries_float"][i][j].as_f64().expect("gram entry");
                assert!(
                    (actual - expected).abs() <= 1e-12 * (1.0 + expected.abs()),
                    "G[{i}][{j}]: got {actual}, fixture {expected}"
                );
                live[i][j] = actual;
            }
        }
        // Even/odd entries vanish exactly, so the Gram is parity block diagonal.
        assert_eq!(live[0][2], 0.0);
        assert_eq!(live[1][2], 0.0);
        assert_eq!(live[0][1], live[1][0]);
        assert!(live[2][2] > 0.0, "the odd packet has positive norm");
        let even_minor = live[0][0] * live[1][1] - live[0][1] * live[1][0];
        assert!(
            live[0][0] > 0.0 && even_minor > 0.0,
            "the even block is definite"
        );
        let determinant = live[0][0] * (live[1][1] * live[2][2] - live[1][2] * live[2][1])
            - live[0][1] * (live[1][0] * live[2][2] - live[1][2] * live[2][0])
            + live[0][2] * (live[1][0] * live[2][1] - live[1][1] * live[2][0]);
        assert!(
            determinant > 0.0,
            "the Gram is positive definite, det {determinant}"
        );
        let expected = gram["determinant_float"].as_f64().expect("determinant");
        assert!(
            (determinant - expected).abs() <= 1e-12 * (1.0 + expected.abs()),
            "determinant: got {determinant}, fixture {expected}"
        );
    }

    /// `R6a`: the localized quartic Gram is symmetric, positive definite and
    /// bound to `cdb` section 2b. The completed form on the exchange chain is
    /// evaluated in `fock_sirk` (it needs the ladder algebra), against the same
    /// record's `completed_chain` entries.
    #[test]
    fn localized_quartic_gram_is_positive_definite() {
        let path = concat!(
            env!("CARGO_MANIFEST_DIR"),
            "/../docs/fixtures/phi4_localized_quartic_gram.json"
        );
        let text = std::fs::read_to_string(path).expect("quartic-gram fixture is checked in");
        let record: serde_json::Value = serde_json::from_str(&text).expect("fixture JSON");
        assert_eq!(
            record["schema"].as_str(),
            Some("phi4-localized-quartic-gram/v1")
        );
        let gram = localized_quartic_gram(1.0);
        assert_eq!(gram[0][1], gram[1][0], "the Gram is symmetric");
        for j in 0..2 {
            for k in 0..2 {
                let expected = record["entries_float"][j][k].as_f64().expect("gram entry");
                assert!(
                    (gram[j][k] - expected).abs() <= 1e-12 * (1.0 + expected.abs()),
                    "W[{j}][{k}]: got {}, fixture {expected}",
                    gram[j][k]
                );
            }
        }
        assert!(gram[0][0] > 0.0);
        let determinant = gram[0][0] * gram[1][1] - gram[0][1] * gram[1][0];
        let expected = record["determinant_float"].as_f64().expect("determinant");
        assert!(
            determinant > 0.0 && (determinant - expected).abs() <= 1e-12 * (1.0 + expected.abs()),
            "determinant: got {determinant}, fixture {expected}"
        );
        // λ scales the Gram linearly.
        let doubled = localized_quartic_gram(2.0);
        assert!((doubled[1][1] - 2.0 * gram[1][1]).abs() <= 1e-12 * gram[1][1].abs());
    }

    #[test]
    fn widths_are_the_physical_mehler_scales() {
        // Scaling the reference Gaussian must leave the unit-width model intact
        // and change the physical gradient coupling when width_k ≠ 1.
        let unit = ScalarMomCont::unit();
        let wide = ScalarMomCont::with_parameters(1.0, 1.0, 1.0, 1.5);
        let (mean_unit, _, _) = unit.seed_moments();
        let (mean_wide, _, _) = wide.seed_moments();
        assert!(close(mean_unit, 17.0 / 8.0));
        assert!(
            (mean_wide - mean_unit).abs() > 1e-3,
            "width_k must change the continuous gradient energy: {mean_wide}"
        );
    }
}
