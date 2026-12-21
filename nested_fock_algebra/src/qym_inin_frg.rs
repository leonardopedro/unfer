//! Center-of-mass real-time in-in FRG helpers for the continuous-momentum
//! Yang–Mills fibre (`YN11`).
//!
//! The regulated one-particle Hamiltonian adds an `SO(3) × SU(N_c)`-invariant
//! mass term inside `h_QYM^cont`:
//!
//! ```text
//!   Δh_κ^CS = (κ² / 2) Σ_{j,a} A_{j a}²
//!   Δh_κ^G  = (κ² / 2) Σ_{j,a} A_{j a}² Π_{r=0..2} exp(-α q_{k_r}²),
//! ```
//!
//! with `α = width_k² / κ²` and `q = a† + a` the unit-width Mehler ladder.
//! The Gaussian momentum factor uses the closed-form Mehler matrix elements
//! from [`crate::phi4_inin_frg::gaussian_mehler_matrix`], so no momentum grid
//! and no quadrature enters.
//!
//! This module also carries the one-loop pure-Yang–Mills running coupling
//! `β(g) = -(11 N_c / 48π²) g³` and a finite-weight translation-averaged
//! ensemble ([`QymDensityMix`]) mirroring Lean's `DensityMix`: the spatial
//! translation `U(a) = exp(i a · k)` acts as a phase multiplication on the
//! continuous momentum coordinate, and a finite convex mixture of translated
//! copies has the same expectation on every translation-invariant observable.
//! A literal continuous-`L²` position-diagonal integral remains non-trace-class
//! and is never used.
//!
//! Strictly a benchmark / effective-theory check on the continuous fibre.  No
//! claim is made about the open Clay / Osterwalder–Schrader 4D continuum mass
//! gap, and no truncated Ritz value is a continuum glueball mass.

use crate::exact_inner::{ActionError, ActionLimits, InnerExpr, NestedVector};
use crate::phi4_inin_frg::gaussian_mehler_matrix;
use crate::yang_mills_momentum::{SPATIAL, YangMillsMomCont, field_mode, k_mode};
use num_complex::Complex64;
use std::collections::BTreeMap;
use std::f64::consts::PI;

/// One-loop pure Yang–Mills beta function
/// `β(g) = -(11 N_c / 48π²) g³`.
pub fn qym_one_loop_beta(g: f64, n_color: u32) -> f64 {
    -(11.0 * n_color as f64) / (48.0 * PI * PI) * g.powi(3)
}

/// Exact one-loop running coupling from `(g0, mu0)` to `mu`:
/// `1/g(μ)² = 1/g0² + (11 N_c / 24π²) ln(μ / μ0)`.
pub fn qym_one_loop_coupling(g0: f64, mu0: f64, mu: f64, n_color: u32) -> f64 {
    assert!(g0 > 0.0, "g0 must be positive");
    assert!(mu0 > 0.0 && mu > 0.0, "scales must be positive");
    let inverse_sq = 1.0 / (g0 * g0)
        + (11.0 * n_color as f64) / (24.0 * PI * PI) * (mu / mu0).ln();
    assert!(inverse_sq > 0.0, "one-loop running coupling hit a Landau pole");
    inverse_sq.sqrt().recip()
}

/// Classical RK4 step of `dg / d ln μ = β(g)` with `β` the one-loop formula.
pub fn qym_one_loop_rk4_step(g: f64, step: f64, n_color: u32) -> f64 {
    let f = |x: f64| qym_one_loop_beta(x, n_color);
    let k1 = f(g);
    let k2 = f(g + 0.5 * step * k1);
    let k3 = f(g + 0.5 * step * k2);
    let k4 = f(g + step * k3);
    g + step / 6.0 * (k1 + 2.0 * k2 + 2.0 * k3 + k4)
}

/// Vacuum expectation of the Callan–Symanzik mass regulator
/// `Δh_κ^CS = (κ²/2) Σ_{j,a} A_{j,a}²`.
pub fn qym_cs_regulator_vacuum_shift(kappa: f64, n_color: u32, width_a: f64) -> f64 {
    assert!(kappa >= 0.0 && width_a > 0.0, "nonnegative kappa, positive width");
    0.5 * kappa * kappa * width_a * width_a * 3.0 * n_color as f64
}

/// Vacuum expectation of the Gaussian-regulated mass term
/// `Δh_κ^G = (κ²/2) Σ_{j,a} A_{j,a}² Π_{r=0..2} exp(-α q_{k_r}²)`.
pub fn qym_gaussian_regulator_vacuum_shift(
    kappa: f64,
    n_color: u32,
    width_a: f64,
    width_k: f64,
) -> f64 {
    assert!(kappa >= 0.0 && width_a > 0.0 && width_k > 0.0);
    if kappa == 0.0 {
        return 0.0;
    }
    let alpha = width_k * width_k / (kappa * kappa);
    let rho = 1.0 / (1.0 + 2.0 * alpha);
    0.5 * kappa * kappa
        * width_a
        * width_a
        * 3.0
        * n_color as f64
        * rho.powf(1.5)
}

fn field_square_sum(model: &YangMillsMomCont) -> InnerExpr {
    let wa2 = model.width_a * model.width_a;
    let mut terms = Vec::new();
    for j in 0..SPATIAL {
        for a in 0..model.n_color {
            let q = InnerExpr::coordinate(field_mode(j, a, model.n_color));
            terms.push(InnerExpr::Product(vec![
                InnerExpr::Scalar(Complex64::new(wa2, 0.0)),
                q.clone(),
                q,
            ]));
        }
    }
    InnerExpr::Sum(terms)
}

/// Apply a sparse one-particle map keyed by full occupation vectors, dropping
/// zero amplitudes.
fn add_amplitude(map: &mut BTreeMap<Vec<u32>, Complex64>, key: Vec<u32>, value: Complex64) {
    if value.norm() == 0.0 {
        return;
    }
    let entry = map.entry(key).or_insert_with(|| Complex64::new(0.0, 0.0));
    *entry += value;
    if entry.norm() == 0.0 {
        // Retained key with zero amplitude is harmless; pruning keeps the map
        // deterministic in size.
        *entry = Complex64::new(0.0, 0.0);
    }
}

fn nested_inner_product(a: &NestedVector, b: &NestedVector) -> Complex64 {
    let mut sum = Complex64::new(0.0, 0.0);
    for (label, value_a) in a {
        if let Some(value_b) = b.get(label) {
            sum += value_a.conj() * value_b;
        }
    }
    sum
}

impl YangMillsMomCont {
    /// Callan–Symanzik regulated Hamiltonian `h_κ^CS = h_cont + Δh_κ^CS`.
    pub fn hamiltonian_with_cs_regulator(&self, kappa: f64) -> InnerExpr {
        assert!(kappa >= 0.0, "kappa must be nonnegative");
        let base = self.hamiltonian();
        if kappa == 0.0 {
            return base;
        }
        let mass = field_square_sum(self)
            .scaled(Complex64::new(0.5 * kappa * kappa, 0.0));
        InnerExpr::Sum(vec![base, mass])
    }

    /// Gaussian-regulated Hamiltonian on a finite Mehler window.
    pub fn hamiltonian_with_gaussian_regulator(
        &self,
        kappa: f64,
    ) -> GaussianRegulatedYangMills {
        assert!(kappa >= 0.0, "kappa must be nonnegative");
        GaussianRegulatedYangMills {
            model: *self,
            kappa,
        }
    }
}

/// Gaussian-regulated inner Hamiltonian `h_κ^G = h_cont + Δh_κ^G` acting on
/// one-particle nested-Fock states.
#[derive(Clone, Copy, Debug)]
pub struct GaussianRegulatedYangMills {
    pub model: YangMillsMomCont,
    pub kappa: f64,
}

impl GaussianRegulatedYangMills {
    /// Apply `h_κ^G` to a one-particle nested-Fock state, keeping output
    /// occupations of total degree at most `max_degree`.
    pub fn apply(
        &self,
        input: &NestedVector,
        max_degree: u32,
        limits: ActionLimits,
    ) -> Result<NestedVector, ActionError> {
        let base = self.model.hamiltonian().d_gamma(input, limits)?;
        if self.kappa == 0.0 {
            return Ok(base);
        }
        let field_square = field_square_sum(&self.model);
        let field_image = field_square.d_gamma(input, limits)?;
        let alpha = self.model.width_k * self.model.width_k / (self.kappa * self.kappa);
        let matrix = gaussian_mehler_matrix(alpha, max_degree);
        let mut current = BTreeMap::new();
        for (label, amplitude) in &field_image {
            let Some(occupations) = self.model.occupations(label) else {
                return Err(ActionError::UnsupportedBasis);
            };
            add_amplitude(&mut current, occupations, *amplitude);
        }
        for r in 0..SPATIAL {
            let mode = k_mode(r) as usize;
            let mut next = BTreeMap::new();
            for (occupations, amplitude) in &current {
                let n = occupations[mode];
                if n as usize >= matrix.len() {
                    continue;
                }
                for (m, row) in matrix.iter().enumerate() {
                    let coefficient = row[n as usize];
                    if coefficient == 0.0 {
                        continue;
                    }
                    let mut output = occupations.clone();
                    output[mode] = m as u32;
                    add_amplitude(
                        &mut next,
                        output,
                        amplitude * Complex64::new(coefficient, 0.0),
                    );
                }
            }
            current = next;
        }
        let scale = 0.5 * self.kappa * self.kappa;
        let mut output = base;
        for (occupations, amplitude) in current {
            if occupations.iter().sum::<u32>() > max_degree {
                continue;
            }
            let label = self.model.one_particle_basis(&occupations);
            let contribution = amplitude * Complex64::new(scale, 0.0);
            *output.entry(label).or_insert_with(|| Complex64::new(0.0, 0.0)) += contribution;
        }
        Ok(output)
    }
}

/// Finite-weight diagonal density mixture mirroring Lean's `DensityMix`.
#[derive(Clone, Debug)]
pub struct QymDensityMix {
    pub weights: Vec<f64>,
    pub states: Vec<NestedVector>,
}

impl QymDensityMix {
    /// Construct a mixture and check that the weights are nonnegative and
    /// sum to one.
    pub fn new(weights: Vec<f64>, states: Vec<NestedVector>) -> Self {
        assert_eq!(weights.len(), states.len(), "weight and state counts differ");
        assert!(
            weights.iter().all(|w| *w >= 0.0 && w.is_finite()),
            "weights must be finite and nonnegative"
        );
        let total: f64 = weights.iter().sum();
        assert!((total - 1.0).abs() < 1e-12, "weights must sum to one, got {total}");
        Self { weights, states }
    }

    /// Weighted expectation `Σ_j w_j ⟪ψ_j, A ψ_j⟫`.
    pub fn expectation(&self, expr: &InnerExpr, limits: ActionLimits) -> Complex64 {
        let mut total = Complex64::new(0.0, 0.0);
        for (weight, state) in self.weights.iter().zip(&self.states) {
            let image = expr
                .d_gamma(state, limits)
                .expect("finite action on mixture state");
            total += Complex64::new(*weight, 0.0) * nested_inner_product(state, &image);
        }
        total
    }
}

fn matmul(a: &[Vec<Complex64>], b: &[Vec<Complex64>]) -> Vec<Vec<Complex64>> {
    let n = a.len();
    let mut out = vec![vec![Complex64::new(0.0, 0.0); n]; n];
    for i in 0..n {
        for k in 0..n {
            let aik = a[i][k];
            if aik.norm() == 0.0 {
                continue;
            }
            for j in 0..n {
                out[i][j] += aik * b[k][j];
            }
        }
    }
    out
}

fn matrix_add(a: &[Vec<Complex64>], b: &[Vec<Complex64>]) -> Vec<Vec<Complex64>> {
    a.iter()
        .zip(b)
        .map(|(row_a, row_b)| {
            row_a
                .iter()
                .zip(row_b)
                .map(|(x, y)| x + y)
                .collect()
        })
        .collect()
}

/// Matrix of the spatial-translation unitary `exp(i θ q)` on occupations
/// `0..=max_occ`, where `q = a† + a` is the unit-width Mehler coordinate.
pub fn translation_matrix(theta: f64, max_occ: u32) -> Vec<Vec<Complex64>> {
    let n = max_occ as usize + 1;
    // Generator i θ q in the occupation basis.
    let mut generator = vec![vec![Complex64::new(0.0, 0.0); n]; n];
    for col in 0..n {
        if col + 1 < n {
            let factor = ((col + 1) as f64).sqrt();
            generator[col + 1][col] += Complex64::new(0.0, theta * factor);
            generator[col][col + 1] += Complex64::new(0.0, theta * factor);
        }
    }
    let mut result = vec![vec![Complex64::new(0.0, 0.0); n]; n];
    for (i, row) in result.iter_mut().enumerate() {
        row[i] = Complex64::new(1.0, 0.0);
    }
    let mut power = generator.clone();
    for k in 1..=60 {
        let factorial = (1..=k).fold(1.0_f64, |acc, m| acc * m as f64);
        let scaled: Vec<Vec<Complex64>> = power
            .iter()
            .map(|row| {
                row.iter()
                    .map(|z| *z / Complex64::new(factorial, 0.0))
                    .collect()
            })
            .collect();
        let term_norm: f64 = scaled
            .iter()
            .flat_map(|row| row.iter())
            .map(|z| z.norm())
            .fold(0.0_f64, f64::max);
        result = matrix_add(&result, &scaled);
        if term_norm < 1e-18 {
            break;
        }
        power = matmul(&power, &generator);
    }
    result
}

/// Spatial translation `U(a) = exp(i a · k)` of a one-particle state, with
/// each momentum mode truncated at occupation `max_occ`.
pub fn translate_nested(
    model: &YangMillsMomCont,
    state: &NestedVector,
    shift: [f64; 3],
    max_occ: u32,
) -> NestedVector {
    let matrices: Vec<Vec<Vec<Complex64>>> = (0..SPATIAL)
        .map(|r| translation_matrix(shift[r as usize] * model.width_k, max_occ))
        .collect();
    let mut current: BTreeMap<Vec<u32>, Complex64> = BTreeMap::new();
    for (label, amplitude) in state {
        let Some(occupations) = model.occupations(label) else {
            continue;
        };
        add_amplitude(&mut current, occupations, *amplitude);
    }
    let mut output = NestedVector::new();
    for (occupations, amplitude) in current {
        let n = [occupations[0], occupations[1], occupations[2]];
        for m0 in 0..=max_occ as usize {
            let c0 = matrices[0][m0][n[0] as usize];
            if c0.norm() == 0.0 {
                continue;
            }
            for m1 in 0..=max_occ as usize {
                let c1 = matrices[1][m1][n[1] as usize];
                if c1.norm() == 0.0 {
                    continue;
                }
                for m2 in 0..=max_occ as usize {
                    let c2 = matrices[2][m2][n[2] as usize];
                    if c2.norm() == 0.0 {
                        continue;
                    }
                    let coefficient = amplitude * c0 * c1 * c2;
                    if coefficient.norm() < 1e-16 {
                        continue;
                    }
                    let mut translated = occupations.clone();
                    translated[0] = m0 as u32;
                    translated[1] = m1 as u32;
                    translated[2] = m2 as u32;
                    let label = model.one_particle_basis(&translated);
                    *output
                        .entry(label)
                        .or_insert_with(|| Complex64::new(0.0, 0.0)) += coefficient;
                }
            }
        }
    }
    output
}

/// Build a finite-weight translation mixture `Σ_j w_j |U(a_j) ψ⟩⟨U(a_j) ψ|`.
pub fn translation_mix(
    model: &YangMillsMomCont,
    state: &NestedVector,
    shifts: &[[f64; 3]],
    weights: &[f64],
    max_occ: u32,
) -> QymDensityMix {
    assert_eq!(shifts.len(), weights.len(), "shift and weight counts differ");
    let states = shifts
        .iter()
        .map(|shift| translate_nested(model, state, *shift, max_occ))
        .collect();
    QymDensityMix::new(weights.to_vec(), states)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::yang_mills_momentum::SU2_COLORS;

    fn vacuum(model: &YangMillsMomCont) -> NestedVector {
        let occupations = vec![0u32; model.num_coordinates()];
        NestedVector::from([(
            model.one_particle_basis(&occupations),
            Complex64::new(1.0, 0.0),
        )])
    }

    fn expectation(expr: &InnerExpr, state: &NestedVector) -> Complex64 {
        let image = expr
            .d_gamma(state, ActionLimits::default())
            .expect("finite action");
        nested_inner_product(state, &image)
    }

    #[test]
    fn one_loop_running_coupling_matches_rk4_flow() {
        for n_color in [SU2_COLORS, 8] {
            let g0 = 0.3_f64;
            let target = 4.0_f64;
            let steps = 400usize;
            let step = target.ln() / steps as f64;
            let mut g = g0;
            for _ in 0..steps {
                g = qym_one_loop_rk4_step(g, step, n_color);
            }
            let analytic = qym_one_loop_coupling(g0, 1.0, target, n_color);
            assert!(
                (g - analytic).abs() < 1e-10,
                "N={n_color}: RK4 {g} vs analytic {analytic}"
            );
            assert!(g < g0, "UV coupling must decrease (asymptotic freedom)");
            assert!(qym_one_loop_beta(g0, n_color) < 0.0);
            assert!(qym_one_loop_coupling(g0, 1.0, 0.5, n_color) > g0);
        }
    }

    #[test]
    fn translation_matrix_is_unitary_and_composes() {
        let u1 = translation_matrix(0.15, 6);
        let u2 = translation_matrix(-0.15, 6);
        let identity = matmul(&u1, &u2);
        for (i, row) in identity.iter().enumerate() {
            for (j, value) in row.iter().enumerate() {
                let expected = if i == j { 1.0 } else { 0.0 };
                assert!(
                    (*value - Complex64::new(expected, 0.0)).norm() < 1e-10,
                    "unitarity ({i},{j}) = {value}"
                );
            }
        }
        let composed = matmul(&translation_matrix(0.1, 6), &translation_matrix(0.05, 6));
        let direct = translation_matrix(0.15, 6);
        let defect: f64 = composed
            .iter()
            .zip(&direct)
            .flat_map(|(a, b)| a.iter().zip(b))
            .map(|(x, y)| (x - y).norm())
            .fold(0.0_f64, f64::max);
        assert!(defect < 1e-10, "composition defect {defect}");
    }

    #[test]
    fn cs_and_gaussian_regulators_have_analytic_vacuum_shifts() {
        let model = YangMillsMomCont::with_coupling(1.0);
        let vac = vacuum(&model);
        let base = expectation(&model.hamiltonian(), &vac).re;
        assert!((base - 153.0 / 8.0).abs() < 1e-9, "base vacuum {base}");
        let kappa = 1.3_f64;
        let cs = expectation(&model.hamiltonian_with_cs_regulator(kappa), &vac).re;
        let cs_shift = qym_cs_regulator_vacuum_shift(kappa, SU2_COLORS, model.width_a);
        assert!(
            (cs - base - cs_shift).abs() < 1e-8,
            "CS shift {} vs {cs_shift}",
            cs - base
        );
        let gaussian = GaussianRegulatedYangMills {
            model,
            kappa,
        };
        let image = gaussian
            .apply(&vac, 4, ActionLimits::default())
            .expect("gaussian action");
        let g_shift = image
            .get(&vac.keys().next().unwrap().clone())
            .copied()
            .unwrap_or_default()
            .re
            - base;
        let expected = qym_gaussian_regulator_vacuum_shift(
            kappa,
            SU2_COLORS,
            model.width_a,
            model.width_k,
        );
        assert!(
            (g_shift - expected).abs() < 1e-8,
            "Gaussian shift {g_shift} vs {expected}"
        );
        let zero = model.hamiltonian_with_gaussian_regulator(0.0);
        let zero_image = zero.apply(&vac, 4, ActionLimits::default()).expect("kappa 0");
        assert_eq!(zero_image, model.hamiltonian().d_gamma(&vac, ActionLimits::default()).unwrap());
    }
}
